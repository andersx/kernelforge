"""GPU random Fourier features (float32); see kernelforge.rff.

Elemental functions take atomic numbers ``Z`` (zero-padded) and atom counts ``N`` plus
the ``elements`` list that orders the first axis of ``W`` / ``b``.
"""

from __future__ import annotations

from collections.abc import Sequence

import torch

from kernelforge.cuda import ext
from kernelforge.cuda._util import element_indices

_m = ext("cuda_rff")

features = _m.features
gramian_rfp = _m.gramian_rfp
full_gramian_rfp = _m.full_gramian_rfp
predict_energy = _m.predict_energy
predict_force = _m.predict_force

__all__ = [
    "features",
    "features_elemental",
    "full_gramian_elemental_rfp",
    "full_gramian_rfp",
    "gradient_elemental",
    "gramian_elemental_rfp",
    "gramian_rfp",
    "predict_energy",
    "predict_energy_elemental",
    "predict_force",
    "predict_force_elemental",
]

T = torch.Tensor


def features_elemental(X: T, Z: T, N: T, W: T, b: T, *, elements: Sequence[int]) -> T:
    """Per-element random Fourier features summed over atoms, shape (n_mol, D)."""
    return _m.features_elemental(X, element_indices(Z, elements), N, W, b)


def gradient_elemental(
    X: T, dX: T, Z: T, N: T, W: T, b: T, *, elements: Sequence[int], chunk_size: int = 64
) -> T:
    """Jacobian of the elemental features, shape (3 sum(N), D)."""
    return _m.gradient_elemental(
        X, dX, element_indices(Z, elements), N, W, b, chunk_size=chunk_size
    )


def gramian_elemental_rfp(
    X: T, Z: T, N: T, W: T, b: T, Y: T, *, elements: Sequence[int], chunk_size: int = 256
) -> tuple[T, T]:
    """Energy normal equations ``(A_rfp, rhs)`` with ``A`` in RFP storage (UPLO='U')."""
    return _m.gramian_elemental_rfp(
        X, element_indices(Z, elements), N, W, b, Y, chunk_size=chunk_size
    )


def full_gramian_elemental_rfp(
    X: T,
    dX: T,
    Z: T,
    N: T,
    W: T,
    b: T,
    Y: T,
    dY: T,
    *,
    elements: Sequence[int],
    energy_chunk: int = 256,
    gradient_chunk: int = 64,
) -> tuple[T, T]:
    """Energy + force normal equations ``(A_rfp, rhs)`` with ``A`` in RFP storage."""
    return _m.full_gramian_elemental_rfp(
        X, dX, element_indices(Z, elements), N, W, b, Y, dY,
        energy_chunk=energy_chunk, gradient_chunk=gradient_chunk,
    )  # fmt: skip


def predict_energy_elemental(
    X: T, Z: T, N: T, W: T, b: T, weights: T, *, elements: Sequence[int], chunk_size: int = 256
) -> T:
    """Energies ``Phi @ weights``, shape (n_mol,)."""
    return _m.predict_energy_elemental(
        X, element_indices(Z, elements), N, W, b, weights, chunk_size=chunk_size
    )


def predict_force_elemental(
    X: T,
    dX: T,
    Z: T,
    N: T,
    W: T,
    b: T,
    weights: T,
    *,
    elements: Sequence[int],
    chunk_size: int = 64,
) -> T:
    """Forces ``-G^T weights = -d(Phi . weights)/dR``, shape (3 sum(N),)."""
    return _m.predict_force_elemental(
        X, dX, element_indices(Z, elements), N, W, b, weights, chunk_size=chunk_size
    )
