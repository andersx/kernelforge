"""GPU kernels for local descriptors (float32 tensors); see kernelforge.kernels.local.

``kernel_full_symm_rfp_packed`` and ``PackedMatvec`` are the exception: they work in float64 on
unpadded descriptors in CPU memory (:func:`kernelforge.representations.packing.pack_local`).

``Z`` may hold atomic numbers or any per-atom integer labels: atoms are compared only
when their labels are equal.
"""

from __future__ import annotations

from typing import NamedTuple

import numpy as np
import torch
from numpy.typing import NDArray

from kernelforge.cuda import ext
from kernelforge.representations.packing import PackedLocal, contract_gradients

_m = ext("cuda_local_kernels")

kernel = _m.kernel
kernel_symm = _m.kernel_symm
kernel_symm_rfp = _m.kernel_symm_rfp
kernel_full_symm = _m.kernel_full_symm
kernel_full_symm_rfp = _m.kernel_full_symm_rfp
kernel_full_symm_rfp_packed = _m.kernel_full_symm_rfp_packed
compute_alpha_desc = _m.compute_alpha_desc
kernel_full_matvec = _m.kernel_full_matvec

__all__ = [
    "PackedMatvec",
    "compute_alpha_desc",
    "kernel",
    "kernel_full_matvec",
    "kernel_full_symm",
    "kernel_full_symm_rfp",
    "kernel_full_symm_rfp_packed",
    "kernel_symm",
    "kernel_symm_rfp",
]

#: Query atoms handled at once; bounds the (query atoms, training atoms) work arrays.
_QUERY_ATOMS = 4096


class _TrainAtoms(NamedTuple):
    """Training atoms with one label."""

    X: torch.Tensor
    alpha_desc: torch.Tensor
    weight: torch.Tensor  # alpha_E of the molecule
    sq_norm: torch.Tensor  # |x|^2
    x_dot_alpha: torch.Tensor  # x . alpha_desc


class PackedMatvec:
    """FP64 energies and gradients from the full kernel without forming it.

    The training set is kept on the GPU, so repeated calls (MD) only transfer the query
    descriptors; the query derivatives stay on the CPU.

    Parameters
    ----------
    X, Z, N : ndarray
        Training descriptors ``(sum(N), rep_size)``, labels and atom counts, as in
        :class:`~kernelforge.representations.packing.PackedLocal`.
    alpha_E : ndarray, shape (n,)
    alpha_desc : ndarray, shape (sum(N), rep_size)
        From :func:`kernelforge.representations.packing.compute_alpha_desc`.
    sigma : float
    device : str or torch.device, default "cuda"
    """

    def __init__(
        self,
        X: NDArray[np.float64],
        Z: NDArray[np.int32],
        N: NDArray[np.int32],
        alpha_E: NDArray[np.float64],
        alpha_desc: NDArray[np.float64],
        *,
        sigma: float,
        device: str | torch.device = "cuda",
    ) -> None:
        if not sigma > 0.0:
            msg = "sigma must be positive"
            raise ValueError(msg)
        if X.ndim != 2 or alpha_desc.shape != X.shape:
            msg = f"X {X.shape} and alpha_desc {alpha_desc.shape} must be 2-D and match"
            raise ValueError(msg)
        if Z.shape != (len(X),) or int(N.sum()) != len(X) or alpha_E.shape != N.shape:
            msg = "Z, N and alpha_E do not match the number of atoms and molecules in X"
            raise ValueError(msg)
        self.sigma = sigma
        self.device = torch.device(device)
        weights = np.repeat(alpha_E, N)
        self._rep_size = X.shape[1]
        self._train: dict[int, _TrainAtoms] = {}
        for label in np.unique(Z).tolist():
            atoms = np.flatnonzero(label == Z)
            x, a = self._to_device(X[atoms]), self._to_device(alpha_desc[atoms])
            self._train[label] = _TrainAtoms(
                x, a, self._to_device(weights[atoms]), (x * x).sum(1), (x * a).sum(1)
            )

    def _to_device(self, a: NDArray[np.generic]) -> torch.Tensor:
        return torch.from_numpy(np.ascontiguousarray(a)).to(self.device)

    @torch.no_grad()
    def __call__(self, query: PackedLocal) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """Energies ``(n,)`` and gradients ``dY = +dE/dR (sum(D),)`` of the query molecules."""
        if query.X.shape[1] != self._rep_size:
            msg = f"query descriptors have {query.X.shape[1]} features, expected {self._rep_size}"
            raise ValueError(msg)
        n_atoms = len(query.X)
        X = self._to_device(query.X)
        E_atom = torch.zeros(n_atoms, dtype=torch.float64, device=self.device)
        dE_dX = torch.zeros_like(X)
        for label, train in self._train.items():
            matches = np.flatnonzero(label == query.Z)
            for start in range(0, len(matches), _QUERY_ATOMS):
                atoms = self._to_device(matches[start : start + _QUERY_ATOMS])
                E_atom[atoms], dE_dX[atoms] = self._contract(X[atoms], train)
        molecule = np.repeat(np.arange(len(query.N)), query.N)
        E = np.bincount(molecule, weights=E_atom.cpu().numpy(), minlength=len(query.N))
        return E, contract_gradients(query, dE_dX.cpu().numpy())

    def _contract(self, x: torch.Tensor, train: _TrainAtoms) -> tuple[torch.Tensor, torch.Tensor]:
        """Atomic energies and their descriptor derivatives, with d = x_i - x_j.

        E_i = sum_j w_ij with w_ij = k_ij (alpha_E + d . alpha_desc_j / sigma^2), and
        dE_i/dx_i = sum_j (k_ij alpha_desc_j - w_ij d) / sigma^2.
        """
        inv_s2 = 1.0 / self.sigma**2
        dist2 = (x * x).sum(1)[:, None] + train.sq_norm - 2.0 * (x @ train.X.T)
        k = torch.exp(-0.5 * inv_s2 * dist2)
        w = k * (train.weight + inv_s2 * (x @ train.alpha_desc.T - train.x_dot_alpha))
        energy = w.sum(1)
        grad = inv_s2 * (k @ train.alpha_desc + w @ train.X - x * energy[:, None])
        return energy, grad
