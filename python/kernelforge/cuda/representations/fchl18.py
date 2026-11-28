"""GPU FCHL18 representations; see kernelforge.representations.fchl18."""

from __future__ import annotations

import torch

from kernelforge.cuda import ext
from kernelforge.cuda._util import atom_counts

_m = ext("cuda_fchl18_repr")

__all__ = ["generate"]


def generate(
    R: torch.Tensor, Z: torch.Tensor, N: torch.Tensor | None = None, *, cut_distance: float = 5.0
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """FCHL18 representations of a zero-padded batch.

    Parameters
    ----------
    R : torch.Tensor, shape (n_mol, max_size, 3), float32 or float64
    Z : torch.Tensor, shape (n_mol, max_size), int32, 0 for padding
    N : torch.Tensor, shape (n_mol,), int32, optional
        Atoms per molecule; inferred from ``Z`` when omitted.
    cut_distance : float, default 5.0

    Returns
    -------
    X : torch.Tensor, shape (n_mol, max_size, 5, max_size)
    N : torch.Tensor, shape (n_mol,), int32
    NN : torch.Tensor, shape (n_mol, max_size), int32
    """
    if N is None:
        N = atom_counts(Z)
    X, NN = _m.generate(R, Z, N, cut_distance=cut_distance)
    return X, N, NN
