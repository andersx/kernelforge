"""GPU kernels for local descriptors (float32 tensors); see kernelforge.kernels.local.

``kernel_full_symm_rfp_packed``, ``PackedBlocks`` and ``PackedMatvec`` are the exception: they work
in float64 on unpadded descriptors in CPU memory
(:func:`kernelforge.representations.packing.pack_local`), for energies with or without forces.
:func:`kernelforge.cuda.out_of_core.solve_packed` trains with them.

``Z`` may hold atomic numbers or any per-atom integer labels: atoms are compared only
when their labels are equal, unless ``label_weights`` couples different labels.
"""

from __future__ import annotations

import warnings
from collections.abc import Sequence
from typing import NamedTuple

import numpy as np
import torch
from numpy.typing import ArrayLike, NDArray

from kernelforge.cuda import _fp64, ext
from kernelforge.cuda.kernels._radial import Radial, check_radial, radial_change, radial_values
from kernelforge.representations.packing import PackedLocal, contract_gradients

_m = ext("cuda_local_kernels")

kernel = _m.kernel
kernel_symm = _m.kernel_symm
kernel_symm_rfp = _m.kernel_symm_rfp
kernel_full_symm = _m.kernel_full_symm
kernel_full_symm_rfp = _m.kernel_full_symm_rfp
compute_alpha_desc = _m.compute_alpha_desc
kernel_full_matvec = _m.kernel_full_matvec

__all__ = [
    "LabelWeights",
    "PackedBlocks",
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

#: Labels and the symmetric matrix of weights for pairs of atoms with these labels.
LabelWeights = tuple[Sequence[int], ArrayLike]

#: Query and training atoms compared at once; bound the work arrays (256 MB each).
_QUERY_ATOMS = 4096
_TRAIN_ATOMS = 8192


def _label_weights(
    weights: LabelWeights | None, labels: NDArray[np.int32]
) -> tuple[list[int], NDArray[np.float64]]:
    """Validated ``(names, matrix)``; empty if atoms interact only within their label."""
    if weights is None:
        return [], np.empty((0, 0))
    names = [int(name) for name in weights[0]]
    matrix = np.array(weights[1], dtype=np.float64)
    if matrix.shape != (len(names), len(names)) or len(set(names)) != len(names):
        msg = f"label_weights needs distinct labels and a square matrix, got {matrix.shape}"
        raise ValueError(msg)
    if not np.array_equal(matrix, matrix.T) or np.min(np.linalg.eigvalsh(matrix)) < -1e-12:
        msg = "the matrix of label_weights must be symmetric and positive semidefinite"
        raise ValueError(msg)
    missing = sorted(set(np.unique(labels).tolist()) - set(names))
    if missing:
        msg = f"label_weights has no entry for labels {missing}"
        raise ValueError(msg)
    return names, matrix


def _host_tensors(packed: PackedLocal) -> list[torch.Tensor]:
    with warnings.catch_warnings():  # read-only memory maps: the kernels only read them
        warnings.filterwarnings("ignore", message="The given NumPy array is not writable")
        return [torch.from_numpy(np.asarray(a)) for a in packed]


def kernel_full_symm_rfp_packed(
    X: torch.Tensor,
    dX: torch.Tensor,
    Z: torch.Tensor,
    N: torch.Tensor,
    D: torch.Tensor,
    *,
    sigma: float,
    radial: Radial = "gaussian",
    label_weights: LabelWeights | None = None,
    mantissa_bits: int = 55,
    chunk_bytes: int = 512 << 20,
    tile_cols: int = 4096,
) -> torch.Tensor:
    """FP64 symmetric local energy (+ force) kernel in RFP storage (TRANSR='N', UPLO='U').

    The first five arguments are the fields of a
    :class:`~kernelforge.representations.packing.PackedLocal` as CPU tensors; they are streamed to
    the current CUDA device in chunks. The derivatives may be Cartesian (``D = 3 N``) or projected
    on the internal degrees of freedom (``D = 3 N - 6``); ``D = 0`` gives the energy kernel.

    Parameters
    ----------
    X : torch.Tensor, shape (sum(N), rep_size), float64, CPU
    dX : torch.Tensor, shape (sum(N * D), rep_size), float64, CPU
        Derivatives ordered by molecule, atom, direction.
    Z : torch.Tensor, shape (sum(N),), int32, CPU
    N, D : torch.Tensor, shape (n,), int32, CPU
        Atoms and derivative directions per molecule.
    sigma, radial, label_weights
        As in :class:`PackedBlocks`.
    mantissa_bits : int, default 55
        Precision of the emulated (Ozaki) FP64 matrix products; 0 = native FP64, which is also
        used when the loaded cuBLAS is older than 13.7.
    chunk_bytes : int, default 512 MiB
        Descriptor data held on the GPU at a time (twice this amount when streaming).
    tile_cols : int, default 4096
        Order of the largest matrix product.

    Returns
    -------
    K_rfp : torch.Tensor, shape (M (M + 1) / 2,), float64, CUDA
        ``M = n + sum(D)``, energies first.
    """
    check_radial(radial, sigma)
    names, matrix = _label_weights(label_weights, Z.cpu().numpy())
    return _m.kernel_full_symm_rfp_packed(
        X,
        dX,
        Z,
        N,
        D,
        sigma=sigma,
        radial=radial,
        labels=names,
        label_weights=matrix.ravel().tolist(),
        mantissa_bits=mantissa_bits,
        chunk_bytes=chunk_bytes,
        tile_cols=tile_cols,
    )


class PackedBlocks:
    """The symmetric FP64 training kernel of packed local descriptors, one block at a time.

    Calling it as ``blocks(i, j, out)`` computes block (i, j), ``i >= j``, which makes it the
    ``block`` argument of :class:`~kernelforge.cuda.out_of_core.TiledCholesky`. Blocks consist of
    whole molecules, and their rows are grouped by molecule (its energy, then its derivatives);
    :meth:`group` and :meth:`ungroup` convert from and to the usual order, energies first.

    Parameters
    ----------
    packed : PackedLocal
        Cartesian or projected derivatives, or none for an energy kernel. The arrays stay in host
        memory and may be memory-mapped files.
    sigma : float
        Width of the Gaussian and the rational quadratic, or length scale of the Matern function.
    radial : {"gaussian", "matern52", "rational_quadratic"}, default "gaussian"
        ``exp(-r^2 / (2 sigma^2))``, ``(1 + s + s^2 / 3) exp(-s)`` with ``s = sqrt(5) r / sigma``,
        or ``1 / (1 + r^2 / (2 sigma^2))``.
    label_weights : tuple, optional
        ``(labels, matrix)``: atoms with labels ``labels[p]`` and ``labels[q]`` interact with weight
        ``matrix[p, q]``. By default atoms interact only if their labels are equal.
    tile_rows : int, default 4096
        Largest number of rows of a block (more only if a single molecule has more).
    mantissa_bits, chunk_bytes, tile_cols
        As in :func:`kernel_full_symm_rfp_packed`.
    """

    def __init__(
        self,
        packed: PackedLocal,
        *,
        sigma: float,
        radial: Radial = "gaussian",
        label_weights: LabelWeights | None = None,
        tile_rows: int = 4096,
        mantissa_bits: int = 55,
        chunk_bytes: int = 1 << 30,
        tile_cols: int = 4096,
    ) -> None:
        check_radial(radial, sigma)
        names, matrix = _label_weights(label_weights, packed.Z)
        rows = 1 + packed.D.astype(np.int64)
        mols, filled = [0], 0
        for r in rows.tolist():
            if mols[-1] > 0 and filled + r > tile_rows:
                mols.append(0)
                filled = 0
            mols[-1] += 1
            filled += r
        self._kernel = _m._PackedKernel(
            *_host_tensors(packed),
            mols,
            sigma=sigma,
            radial=radial,
            labels=names,
            label_weights=matrix.ravel().tolist(),
            mantissa_bits=mantissa_bits,
            chunk_bytes=chunk_bytes,
            tile_cols=tile_cols,
        )
        self.sizes: list[int] = self._kernel.block_rows
        # position in [energies; derivatives] of every row of the blocks
        n, start = len(rows), np.cumsum(rows) - rows
        self._order = np.arange(rows.sum()) + n - 1 - np.repeat(np.arange(n), rows)
        self._order[start] = np.arange(n)

    def __call__(self, i: int, j: int, out: torch.Tensor) -> None:
        """Write block (i, j) into ``out``; only the lower triangle of diagonal blocks is set."""
        self._kernel.block(i, j, out)

    def group(self, y: NDArray[np.float64]) -> NDArray[np.float64]:
        """Reorder ``[energies; derivatives]`` to the rows of the blocks."""
        return y[self._order]

    def ungroup(self, y: NDArray[np.float64]) -> NDArray[np.float64]:
        """Inverse of :meth:`group`."""
        out = np.empty_like(y)
        out[self._order] = y
        return out


class _ForceTotals(NamedTuple):
    """Sums over the training atoms j: centred descriptor x_j and a_j = alpha_desc."""

    a: torch.Tensor  # a_j
    xa: float  # x_j . a_j
    xa_x: torch.Tensor  # (x_j . a_j) x_j
    a_x: torch.Tensor  # a_j x_j^T, (rep_size, rep_size)


class _ForceAtoms(NamedTuple):
    a: torch.Tensor  # alpha_desc
    xa: torch.Tensor  # x . alpha_desc


class _Atoms(NamedTuple):
    """Training atoms on the GPU."""

    X: torch.Tensor  # relative to the mean
    sq_norm: torch.Tensor
    weight: torch.Tensor  # alpha_E of the molecule
    forces: _ForceAtoms | None


class _TrainChunk:
    """Some training atoms with one label: totals on the GPU, atoms there or loaded on demand."""

    def __init__(
        self,
        X: NDArray[np.float64],
        atoms: NDArray[np.int64],
        weight: NDArray[np.float64],
        alpha_desc: NDArray[np.float64] | None,
        device: torch.device,
        *,
        resident: bool,
    ) -> None:
        self._X, self._atoms, self._device = X, atoms, device
        self._weight = weight[atoms]
        self._alpha = None if alpha_desc is None else alpha_desc[atoms]
        x = X[atoms]
        self._host_mean = x.mean(axis=0)
        x = x - self._host_mean
        self.mean = self._to_device(self._host_mean)
        # The weights are large and nearly cancel, so sum them in extended precision.
        xl, wl = x.astype(np.longdouble), self._weight.astype(np.longdouble)
        self._xa = None
        self.total_weight, self.total_wx = float(wl.sum()), self._to_device(wl @ xl)
        self.force_totals: _ForceTotals | None = None
        if self._alpha is not None:
            xa = np.einsum("jf,jf->j", xl, self._alpha)
            self._xa = xa.astype(np.float64)
            self.force_totals = _ForceTotals(
                a=self._to_device(self._alpha.sum(axis=0, dtype=np.longdouble)),
                xa=float(xa.sum()),
                xa_x=self._to_device(xa @ xl),
                a_x=self._to_device(self._alpha).T @ self._to_device(x),
            )
        self._resident = self._load(x) if resident else None

    def _to_device(self, a: NDArray[np.generic]) -> torch.Tensor:
        return torch.from_numpy(np.ascontiguousarray(a, dtype=np.float64)).to(self._device)

    def _load(self, x: NDArray[np.float64]) -> _Atoms:
        X, forces = self._to_device(x), None
        if self._alpha is not None and self._xa is not None:
            forces = _ForceAtoms(self._to_device(self._alpha), self._to_device(self._xa))
        return _Atoms(X, (X * X).sum(1), self._to_device(self._weight), forces)

    def load(self) -> _Atoms:
        if self._resident is not None:
            return self._resident
        return self._load(self._X[self._atoms] - self._host_mean)


class PackedMatvec:
    """FP64 energies and gradients from the full kernel without forming it.

    The training set is kept on the GPU if it fits in ``gpu_bytes``, so repeated calls (MD) only
    transfer the query descriptors; otherwise it is streamed from host memory in every call. The
    query derivatives stay on the CPU.

    Parameters
    ----------
    X, Z, N : ndarray
        Training descriptors ``(sum(N), rep_size)`` (possibly a memory-mapped file), labels and atom
        counts, as in :class:`~kernelforge.representations.packing.PackedLocal`.
    alpha_E : ndarray, shape (n,)
    alpha_desc : ndarray, shape (sum(N), rep_size), or None
        From :func:`kernelforge.representations.packing.compute_alpha_desc`; None for a model
        trained on energies only.
    sigma, radial, label_weights
        As in :class:`PackedBlocks`.
    gpu_bytes : int, default 4 GiB
        Largest training set to keep on the GPU.
    device : str or torch.device, default "cuda"
    """

    def __init__(
        self,
        X: NDArray[np.float64],
        Z: NDArray[np.int32],
        N: NDArray[np.int32],
        alpha_E: NDArray[np.float64],
        alpha_desc: NDArray[np.float64] | None,
        *,
        sigma: float,
        radial: Radial = "gaussian",
        label_weights: LabelWeights | None = None,
        gpu_bytes: int = 4 << 30,
        device: str | torch.device = "cuda",
    ) -> None:
        check_radial(radial, sigma)
        if X.ndim != 2 or (alpha_desc is not None and alpha_desc.shape != X.shape):
            shape = None if alpha_desc is None else alpha_desc.shape
            msg = f"X {X.shape} and alpha_desc {shape} must be 2-D and match"
            raise ValueError(msg)
        if Z.shape != (len(X),) or int(N.sum()) != len(X) or alpha_E.shape != N.shape:
            msg = "Z, N and alpha_E do not match the number of atoms and molecules in X"
            raise ValueError(msg)
        self.sigma, self.radial = sigma, radial
        self.device = torch.device(device)
        self._rep_size = X.shape[1]
        self._names, self._matrix = _label_weights(label_weights, Z)
        zero = torch.zeros((), dtype=torch.float64)
        self._at_zero = tuple(float(v) for v in radial_values(zero, sigma, radial))
        weight = np.repeat(alpha_E, N)
        resident = X.nbytes * (1 if alpha_desc is None else 2) <= gpu_bytes
        self._train: dict[int, list[_TrainChunk]] = {}
        for label in np.unique(Z).tolist():
            atoms = np.flatnonzero(label == Z)
            self._train[label] = [
                _TrainChunk(
                    X,
                    atoms[start : start + _TRAIN_ATOMS],
                    weight,
                    alpha_desc,
                    self.device,
                    resident=resident,
                )
                for start in range(0, len(atoms), _TRAIN_ATOMS)
            ]

    def _pair_weight(self, query: int, train: int) -> float:
        if not self._names:
            return float(query == train)
        if query not in self._names:
            return 0.0
        return float(self._matrix[self._names.index(query), self._names.index(train)])

    @torch.no_grad()
    def __call__(self, query: PackedLocal) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """Energies ``(n,)`` and gradients ``dY = +dE/dR (sum(D),)`` of the query molecules.

        Queries packed without derivatives give energies only, which is faster.
        """
        if query.X.shape[1] != self._rep_size:
            msg = f"query descriptors have {query.X.shape[1]} features, expected {self._rep_size}"
            raise ValueError(msg)
        gradients = bool(query.D.any())
        E_atom = np.zeros(len(query.X))
        dE_dX = np.zeros(query.X.shape if gradients else (0, self._rep_size))
        for label in np.unique(query.Z).tolist():
            train = {t: self._pair_weight(label, t) for t in self._train}
            atoms = np.flatnonzero(label == query.Z)
            # one pass over the training set for as many query atoms as fit in 1 GB
            step = max(_QUERY_ATOMS, (1 << 30) // (8 * self._rep_size))
            for start in range(0, len(atoms), step):
                part = atoms[start : start + step]
                x = torch.from_numpy(np.ascontiguousarray(query.X[part])).to(self.device)
                energy = torch.zeros(len(part), dtype=torch.float64, device=self.device)
                grad = torch.zeros_like(x) if gradients else None
                for other, weight in train.items():
                    if weight != 0.0:
                        for chunk in self._train[other]:
                            self._add(x, chunk, weight, energy, grad)
                E_atom[part] = energy.cpu().numpy()
                if grad is not None:
                    dE_dX[part] = grad.cpu().numpy()
        molecule = np.repeat(np.arange(len(query.N)), query.N)
        E = np.bincount(molecule, weights=E_atom, minlength=len(query.N))
        return E, contract_gradients(query, dE_dX) if gradients else np.empty(0)

    def _add(
        self,
        x: torch.Tensor,
        chunk: _TrainChunk,
        weight: float,
        energy: torch.Tensor,
        grad: torch.Tensor | None,
    ) -> None:
        atoms = chunk.load()
        for start in range(0, len(x), _QUERY_ATOMS):
            part = slice(start, start + _QUERY_ATOMS)
            e, g = self._contract(x[part] - chunk.mean, atoms, chunk, grad is not None)
            energy[part] += weight * e
            if grad is not None and g is not None:
                grad[part] += weight * g

    def _contract(
        self, x: torch.Tensor, train: _Atoms, chunk: _TrainChunk, gradients: bool
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Atomic energies and their descriptor derivatives.

        With d = x_i - x_j, a_j = alpha_desc, w_j = alpha_E and g1, g2 from the radial function:

            E_i = sum_j k w_j + g1 (d . a_j)
            dE_i/dx_i = sum_j g1 a_j - (g1 w_j + g2 (d . a_j)) d

        The terms are large and nearly cancel. For similar atoms k is close to 1, and most of the
        rounding error comes from the same sums with k, g1 and g2 at zero distance. So that part is
        evaluated from sums over j prepared in advance, and only the change of the kernel with
        distance is summed here. Query atoms that are far from most training atoms (mean k below
        1/2) use the kernel directly, which is then the smaller factor.
        """
        dist2 = (x * x).sum(1)[:, None] + train.sq_norm - 2.0 * _fp64.product(x, train.X)
        r = dist2.clamp_min_(0.0).sqrt_()
        values = radial_values(r, self.sigma, self.radial)
        near = values[0].mean(1, keepdim=True) > 0.5
        k, g1, g2 = (
            torch.where(near, change, value)
            for change, value in zip(radial_change(r, self.sigma, self.radial), values, strict=True)
        )
        _, g1_0, g2_0 = self._at_zero

        # sums of the terms with the kernel's change, and (_0) with its value at zero distance
        terms, c = k * train.weight, g1 * train.weight
        energy_0 = x.new_full((len(x), 1), chunk.total_weight)
        c_0, cx_0 = g1_0 * energy_0, g1_0 * chunk.total_wx
        forces, t = train.forces, chunk.force_totals
        if forces is not None and t is not None:
            da, da_0 = x @ forces.a.T - forces.xa, x @ t.a[:, None] - t.xa
            terms, energy_0 = terms + g1 * da, energy_0 + g1_0 * da_0
            c, c_0 = c + g2 * da, c_0 + g2_0 * da_0
            cx_0 = cx_0 + g2_0 * (x @ t.a_x - t.xa_x)
        energy = (terms.sum(1, keepdim=True) + near * energy_0)[:, 0]
        if not gradients:
            return energy, None
        grad = c @ train.X - x * c.sum(1, keepdim=True)
        grad_0 = cx_0 - x * c_0
        if forces is not None and t is not None:
            grad, grad_0 = grad + g1 @ forces.a, grad_0 + g1_0 * t.a
        return energy, grad + near * grad_0
