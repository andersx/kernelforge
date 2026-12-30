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
from typing import Literal

import torch

__all__ = ["compute_alpha_desc", "kernel_full_matvec", "kernel_full_symm_rfp"]

#: Elements of the largest (queries, training descriptors) work array in the matvec.
_MATVEC_ELEMENTS = 1 << 25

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
    """
    _check_set(X1, dX1, "1")
    _check("X2", X2, 2)
    _check("alpha_E", alpha_E, 1)
    _check("alpha_desc", alpha_desc, 2)
    _check_radial(radial, sigma)
    if X2.shape[1] != X1.shape[1] or alpha_desc.shape != X2.shape or len(alpha_E) != len(X2):
        msg = "X2, alpha_E, alpha_desc and X1 do not match"
        raise ValueError(msg)
    group = _group(perms, X1.shape[1], X1.device)
    Y, W = (t[:, group].reshape(-1, X1.shape[1]) for t in (X2, alpha_desc))
    a = alpha_E.repeat_interleave(len(group))
    y_dot_w = (Y * W).sum(1)
    energies, gradients = [], []
    for x, J in zip(*(t.split(max(1, _MATVEC_ELEMENTS // len(Y))) for t in (X1, dX1)), strict=True):
        r = torch.cdist(x, Y, compute_mode="donot_use_mm_for_euclid_dist")
        k, g1, g2 = _radial(r, sigma, radial)
        dw = x @ W.T - y_dot_w  # (x - y) . w
        energies.append(k @ a + (g1 * dw).sum(1))
        c = g1 * a + g2 * dw
        gradients.append(torch.bmm(J, (g1 @ W - c.sum(1, keepdim=True) * x + c @ Y)[..., None]))
    return torch.cat(energies), torch.cat(gradients).flatten()
