"""sGDML-type kernels on the GPU: permutation-symmetrised, energies + forces, float64.

A kernel between inverse-distance descriptors, summed over the permutation symmetries of the
molecule as in sGDML (Chmiela et al., Nat. Commun. 9, 3887 (2018))::

    k(x, y) = sum_q phi(|x - y[perms[q]]|)
    "gaussian":  phi(r) = exp(-r^2 / (2 sigma^2))
    "matern52":  phi(r) = (1 + s + s^2 / 3) exp(-s),    s = sqrt(5) r / sigma

sGDML itself uses ``matern52`` and trains on forces only by default; these functions build the
energy + force kernel, with the block order, signs and RFP layout of
:mod:`kernelforge.cuda.kernels.global_`. The two kernels need different ``sigma``.

``dX`` may hold Cartesian derivatives (``D = 3 n_atoms``) or projected ones (``D = 3 n_atoms - 6``,
``U.T @ dX`` with ``U`` from :func:`kernelforge.representations.packing.internal_basis`).
``perms`` comes from :func:`kernelforge.representations.symmetry.pair_permutations`.
"""

from __future__ import annotations

import math
from typing import Literal, NamedTuple

import numpy as np
import torch

__all__ = ["Matvec", "compute_alpha_desc", "kernel_full_matvec", "kernel_full_symm_rfp"]

#: Elements of the largest (queries, training descriptors) work array in the matvec.
_MATVEC_ELEMENTS = 1 << 24

Radial = Literal["gaussian", "matern52"]


def _check(name: str, t: torch.Tensor, ndim: int) -> None:
    if not t.is_cuda or t.dtype != torch.float64 or t.dim() != ndim:
        msg = f"{name} must be a {ndim}-D float64 CUDA tensor"
        raise ValueError(msg)


def _check_set(X: torch.Tensor, dX: torch.Tensor, suffix: str = "") -> None:
    _check(f"X{suffix}", X, 2)
    _check(f"dX{suffix}", dX, 3)
    if (dX.shape[0], dX.shape[2]) != tuple(X.shape):
        msg = f"X{suffix} {tuple(X.shape)} and dX{suffix} {tuple(dX.shape)} do not match"
        raise ValueError(msg)


def _check_radial(radial: str, sigma: float) -> None:
    if radial not in ("gaussian", "matern52"):
        msg = f"radial must be 'gaussian' or 'matern52', got {radial!r}"
        raise ValueError(msg)
    if not sigma > 0.0:
        msg = "sigma must be positive"
        raise ValueError(msg)


def _group(perms: torch.Tensor | None, rep_size: int, device: torch.device) -> torch.Tensor:
    """Validate ``perms``; the kernel is symmetric only if they form a group."""
    if perms is None:
        return torch.arange(rep_size, device=device)[None]
    p = perms.to("cpu", torch.int64)
    if p.dim() != 2 or p.shape[1] != rep_size or len(p) == 0:
        msg = f"perms must have shape (n_perms, {rep_size}), got {tuple(p.shape)}"
        raise ValueError(msg)
    if not torch.equal(p.sort(dim=1).values, torch.arange(rep_size).expand_as(p)):
        msg = "every row of perms must be a permutation"
        raise ValueError(msg)
    members = {tuple(row) for row in p.tolist()}
    if len(members) != len(p) or any(tuple(r) not in members for q in p for r in p[:, q].tolist()):
        msg = "perms must be a group: distinct and closed under composition"
        raise ValueError(msg)
    return p.to(device)


def _radial(
    r: torch.Tensor, sigma: float, radial: Radial
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """``k``, ``g1`` and ``g2`` with ``dk/dx = -g1 d`` and ``d2k/dxdy = g1 I - g2 d d^T``."""
    if radial == "gaussian":
        k = torch.exp(-0.5 * (r / sigma) ** 2)
        return k, k / sigma**2, k / sigma**4
    a = math.sqrt(5.0) / sigma
    s = a * r
    e = torch.exp(-s)
    return (1 + s + s * s / 3) * e, a**2 / 3 * (1 + s) * e, a**4 / 3 * e


def _radial_change(
    r: torch.Tensor, sigma: float, radial: Radial
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """``k``, ``g1`` and ``g2`` of :func:`_radial` minus their values at ``r = 0``."""
    if radial == "gaussian":
        k = torch.expm1(-0.5 * (r / sigma) ** 2)
        return k, k / sigma**2, k / sigma**4
    a = math.sqrt(5.0) / sigma
    s = a * r
    e = torch.expm1(-s)
    t = s + s * s / 3
    return e + (e * t + t), a**2 / 3 * (e + (e * s + s)), a**4 / 3 * e


class _Totals(NamedTuple):
    """Sums over the training descriptors y_j (all permutations), with a_j = alpha_desc."""

    weight: float  # alpha_E
    ya: float  # y_j . a_j
    alpha: torch.Tensor  # a_j
    wy: torch.Tensor  # alpha_E y_j
    ya_y: torch.Tensor  # (y_j . a_j) y_j
    alpha_y: torch.Tensor  # a_j y_j^T


def _totals(
    Y: torch.Tensor, alpha_E: torch.Tensor, alpha_desc: torch.Tensor, group: torch.Tensor
) -> tuple[_Totals, torch.Tensor]:
    """Totals for unpermuted ``Y``, and ``y_j . a_j``, summed in extended precision."""
    y, w, a = (t.cpu().numpy().astype(np.longdouble) for t in (Y, alpha_E, alpha_desc))
    g, ya = group.cpu().numpy(), (y * a).sum(axis=1)

    def device(v: np.ndarray) -> torch.Tensor:
        return torch.from_numpy(v.astype(np.float64)).to(Y.device)

    outer = alpha_desc.T @ Y
    totals = _Totals(
        weight=float(len(g) * w.sum()),
        ya=float(len(g) * ya.sum()),
        alpha=device(a.sum(axis=0)[g].sum(axis=0)),
        wy=device((w @ y)[g].sum(axis=0)),
        ya_y=device((ya @ y)[g].sum(axis=0)),
        alpha_y=torch.stack([outer[p][:, p] for p in group]).sum(0),
    )
    return totals, device(ya)


class _RfpUpper:
    """Writes blocks of the upper triangle into RFP storage (TRANSR='N', UPLO='U')."""

    def __init__(self, n: int, device: torch.device) -> None:
        self.half = n // 2
        self.data = torch.zeros(n * (n + 1) // 2, dtype=torch.float64, device=device)
        self.columns = self.data.view(-1, n + 1 if n % 2 == 0 else n)

    def put(self, i0: int, j0: int, block: torch.Tensor) -> None:
        """Store ``block`` at row ``i0``, column ``j0``; entries below the diagonal are skipped."""
        rows, cols = block.shape
        split = min(max(self.half - j0, 0), cols)  # columns left of the middle are transposed
        for a, b in ((0, split), (split, cols)):
            if a == b:
                continue
            part, j = block[:, a:b], j0 + a
            if b <= split:
                first = j + self.half + 1
                view = self.columns[i0 : i0 + rows, first : first + b - a]
            else:
                view = self.columns[j - self.half : j - self.half + b - a, i0 : i0 + rows].T
            if i0 + rows - 1 > j:  # crosses the diagonal
                i = torch.arange(i0, i0 + rows, device=block.device)[: view.shape[0], None]
                keep = i <= torch.arange(j, j + b - a, device=block.device)
                part, keep = part[: view.shape[0]], keep[: view.shape[0]]
                part = torch.where(keep, part, view)
            view.copy_(part)


def kernel_full_symm_rfp(
    X: torch.Tensor,
    dX: torch.Tensor,
    *,
    sigma: float,
    perms: torch.Tensor | None = None,
    radial: Radial = "gaussian",
    tile_cols: int = 4096,
) -> torch.Tensor:
    """Symmetrised energy + force training kernel in RFP storage.

    Parameters
    ----------
    X : torch.Tensor, shape (n, rep_size), float64
    dX : torch.Tensor, shape (n, D, rep_size), float64
    sigma : float
        Gaussian width, or the Matern length scale (sGDML's ``sig``).
    perms : torch.Tensor, shape (n_perms, rep_size), optional
        Descriptor permutations, a group; none if omitted.
    radial : {"gaussian", "matern52"}, default "gaussian"
    tile_cols : int, default 4096
        Approximate rows and columns of the blocks computed at once.

    Returns
    -------
    K_rfp : torch.Tensor, shape (m (m + 1) / 2,)
        ``m = n (1 + D)``: energies first, then derivatives by molecule. Labels are
        ``[E; dY]`` with ``dY = -F`` (projected like ``dX``).
    """
    _check_set(X, dX)
    _check_radial(radial, sigma)
    n, dirs, rep = dX.shape
    group = _group(perms, rep, X.device)
    out = _RfpUpper(n * (1 + dirs), X.device)
    step = max(1, tile_cols // dirs)
    for j0 in range(0, n, step):
        Xj, Jj = X[j0 : j0 + step], dX[j0 : j0 + step]
        bj = len(Xj)
        for i0 in range(0, j0 + 1, step):
            Xi, Ji = X[i0 : i0 + step], dX[i0 : i0 + step]
            bi = len(Xi)
            EE = X.new_zeros(bi, bj)
            EF, FE = X.new_zeros(bi, bj, dirs), X.new_zeros(bi, dirs, bj)
            FF = X.new_zeros(bi, dirs, bj, dirs)
            for p in group:
                Jp = Jj[:, :, p]
                d = Xi[:, None] - Xj[None, :, p]
                k, g1, g2 = _radial(torch.linalg.vector_norm(d, dim=2), sigma, radial)
                u = torch.bmm(Ji, d.transpose(1, 2))  # J_i d, (bi, dirs, bj)
                v = torch.bmm(d.transpose(0, 1), Jp.transpose(1, 2)).transpose(0, 1)
                EE += k
                EF += g1[:, :, None] * v
                FE -= g1[:, None] * u
                G = (Ji.reshape(-1, rep) @ Jp.reshape(-1, rep).T).view(bi, dirs, bj, dirs)
                FF += G.mul_(g1[:, None, :, None])
                FF -= (g2[:, None] * u)[..., None] * v[:, None]
            out.put(i0, j0, EE)
            out.put(i0, n + j0 * dirs, EF.reshape(bi, bj * dirs))
            if i0 != j0:
                out.put(j0, n + i0 * dirs, FE.reshape(bi * dirs, bj).T)
            out.put(n + i0 * dirs, n + j0 * dirs, FF.reshape(bi * dirs, bj * dirs))
    return out.data


def compute_alpha_desc(dX: torch.Tensor, alpha_F: torch.Tensor) -> torch.Tensor:
    """Force weights ``(n D,)`` contracted to descriptor space, ``(n, rep_size)``."""
    _check("dX", dX, 3)
    _check("alpha_F", alpha_F, 1)
    if alpha_F.numel() != dX.shape[0] * dX.shape[1]:
        msg = f"alpha_F has {alpha_F.numel()} elements, dX {tuple(dX.shape)}"
        raise ValueError(msg)
    return torch.bmm(alpha_F.view(dX.shape[0], 1, dX.shape[1]), dX)[:, 0]


class Matvec:
    """Energies and gradients from the full kernel without forming it, for repeated calls (MD).

    The weights are large and nearly cancel. As in
    :class:`kernelforge.cuda.kernels.local.PackedMatvec`, the part of the sums with the kernel at
    zero distance therefore comes from totals over the training set, prepared once, and only the
    change of the kernel with distance is summed per query, unless most training descriptors are
    far away.

    Parameters
    ----------
    X : torch.Tensor, shape (n, rep_size), float64
        Training descriptors.
    alpha_E : torch.Tensor, shape (n,)
    alpha_desc : torch.Tensor, shape (n, rep_size)
        From :func:`compute_alpha_desc`.
    sigma, perms, radial
        As in :func:`kernel_full_symm_rfp`.
    """

    def __init__(
        self,
        X: torch.Tensor,
        alpha_E: torch.Tensor,
        alpha_desc: torch.Tensor,
        *,
        sigma: float,
        perms: torch.Tensor | None = None,
        radial: Radial = "gaussian",
    ) -> None:
        _check("X", X, 2)
        _check("alpha_E", alpha_E, 1)
        _check("alpha_desc", alpha_desc, 2)
        _check_radial(radial, sigma)
        if alpha_desc.shape != X.shape or len(alpha_E) != len(X):
            msg = "X, alpha_E and alpha_desc do not match"
            raise ValueError(msg)
        self.sigma, self.radial = sigma, radial
        group = _group(perms, X.shape[1], X.device)
        self._mean = X.mean(0)[group].mean(0)[group].amax(0)  # amax: identical in all copies
        X = X - self._mean
        self._totals, y_dot_w = _totals(X, alpha_E, alpha_desc, group)
        self._Y, self._W = (t[:, group].reshape(-1, X.shape[1]) for t in (X, alpha_desc))
        self._weight = alpha_E.repeat_interleave(len(group))
        self._y_dot_w = y_dot_w.repeat_interleave(len(group))
        self._at_zero = tuple(v.item() for v in _radial(X.new_zeros(()), sigma, radial))

    def __call__(self, X: torch.Tensor, dX: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Energies ``(n1,)`` and gradients ``(n1 D,)`` of the query descriptors."""
        _check_set(X, dX)
        if X.shape[1] != self._Y.shape[1]:
            msg = f"X has {X.shape[1]} features, expected {self._Y.shape[1]}"
            raise ValueError(msg)
        energies, gradients = [], []
        step = max(1, _MATVEC_ELEMENTS // len(self._Y))
        for x, J in zip(X.split(step), dX.split(step), strict=True):
            energy, grad = self._contract(x - self._mean)
            energies.append(energy)
            gradients.append(torch.bmm(J, grad[..., None]))
        return torch.cat(energies), torch.cat(gradients).flatten()

    def _contract(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Energies and descriptor derivatives of centred descriptors."""
        r = torch.cdist(x, self._Y, compute_mode="donot_use_mm_for_euclid_dist")
        values = _radial(r, self.sigma, self.radial)
        near = values[0].mean(1, keepdim=True) > 0.5
        k, g1, g2 = (
            torch.where(near, change, value)
            for change, value in zip(
                _radial_change(r, self.sigma, self.radial), values, strict=True
            )
        )
        dw = x @ self._W.T - self._y_dot_w  # (x - y) . w
        energy = k @ self._weight + (g1 * dw).sum(1)
        c = g1 * self._weight + g2 * dw
        grad = g1 @ self._W - c.sum(1, keepdim=True) * x + c @ self._Y

        # the same sums with k, g1 and g2 at zero distance
        t, (_, g1_0, g2_0) = self._totals, self._at_zero
        dw_0 = x @ t.alpha[:, None] - t.ya
        energy_0 = t.weight + g1_0 * dw_0
        c_0 = g1_0 * t.weight + g2_0 * dw_0
        cy_0 = g1_0 * t.wy + g2_0 * (x @ t.alpha_y - t.ya_y)
        energy = energy + (near * energy_0)[:, 0]
        return energy, grad + near * (g1_0 * t.alpha - c_0 * x + cy_0)


def kernel_full_matvec(
    X1: torch.Tensor,
    dX1: torch.Tensor,
    X2: torch.Tensor,
    alpha_E: torch.Tensor,
    alpha_desc: torch.Tensor,
    *,
    sigma: float,
    perms: torch.Tensor | None = None,
    radial: Radial = "gaussian",
) -> tuple[torch.Tensor, torch.Tensor]:
    """Energies ``(n1,)`` and gradients ``(n1 D,)`` without forming the kernel.

    ``dX1`` normally holds the Cartesian derivatives, also for a model trained on projected ones:
    only ``alpha_desc`` (from :func:`compute_alpha_desc`) depends on the projection.
    Use :class:`Matvec` to predict repeatedly with the same weights.
    """
    return Matvec(X2, alpha_E, alpha_desc, sigma=sigma, perms=perms, radial=radial)(X1, dX1)
