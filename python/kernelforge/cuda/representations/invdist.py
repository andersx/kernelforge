"""GPU inverse-distance descriptors (float32); see kernelforge.representations.invdist."""

from __future__ import annotations

import torch

from kernelforge.cuda import ext

_m = ext("cuda_invdist_repr")

__all__ = ["generate", "generate_with_gradients"]


def generate(R: torch.Tensor, *, eps: float = 1e-12) -> torch.Tensor:
    """Descriptors ``1 / r_ij`` (i < j) for a batch ``R`` of shape (n_mol, n_atoms, 3)."""
    return _m.generate(R, int(R.shape[1]), eps=eps)


def generate_with_gradients(
    R: torch.Tensor, *, eps: float = 1e-12
) -> tuple[torch.Tensor, torch.Tensor]:
    """Descriptors and Jacobians ``dX`` (n_mol, 3 n_atoms, M).

    ``R`` has shape (n_mol, n_atoms, 3).
    """
    return _m.generate_with_gradients(R, int(R.shape[1]), eps=eps)
