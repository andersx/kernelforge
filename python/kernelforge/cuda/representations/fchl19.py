"""GPU FCHL19 descriptors for zero-padded batches; see kernelforge.representations.fchl19."""

from __future__ import annotations

from collections.abc import Sequence

import torch

from kernelforge.cuda import ext
from kernelforge.cuda._util import atom_counts, element_indices

_m = ext("cuda_fchl19_repr")

__all__ = ["generate", "generate_with_gradients"]

_DEFAULT_ELEMENTS = (1, 6, 7, 8, 16)


def _args(
    R: torch.Tensor, Z: torch.Tensor, N: torch.Tensor | None, elements: Sequence[int]
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, int]:
    if N is None:
        N = atom_counts(Z)
    return R, element_indices(Z, elements), N, len(elements)


def generate(
    R: torch.Tensor,
    Z: torch.Tensor,
    N: torch.Tensor | None = None,
    *,
    elements: Sequence[int] = _DEFAULT_ELEMENTS,
    **options: float | int | bool,
) -> torch.Tensor:
    """FCHL19 descriptors of a padded batch.

    Parameters
    ----------
    R : torch.Tensor, shape (n_mol, max_atoms, 3), float32 or float64
    Z : torch.Tensor, shape (n_mol, max_atoms), int32, 0 for padding
    N : torch.Tensor, shape (n_mol,), int32, optional (inferred from ``Z``)
    elements : sequence of int
    **options
        Basis options as in :func:`kernelforge.representations.fchl19.generate`
        (``nRs2, nRs3, nFourier, eta2, eta3, zeta, rcut, acut, two_body_decay,
        three_body_decay, three_body_weight``) plus ``deterministic``.

    Returns
    -------
    X : torch.Tensor, shape (n_mol, max_atoms, rep_size), matching ``R.dtype``
    """
    return _m.generate(*_args(R, Z, N, elements), **options)


def generate_with_gradients(
    R: torch.Tensor,
    Z: torch.Tensor,
    N: torch.Tensor | None = None,
    *,
    elements: Sequence[int] = _DEFAULT_ELEMENTS,
    **options: float | int | bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    """FCHL19 descriptors and Jacobians of a padded batch (see :func:`generate`)."""
    return _m.generate_with_gradients(*_args(R, Z, N, elements), **options)
