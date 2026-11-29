"""Helpers shared by the CUDA facades."""

from __future__ import annotations

import functools
from collections.abc import Sequence

import torch


@functools.cache
def _element_lut(elements: tuple[int, ...], device: torch.device) -> torch.Tensor:
    """Atomic number -> 0-based index in *elements* (-1 if absent), cached per device."""
    lut = torch.full((max(elements) + 1,), -1, dtype=torch.int32)
    lut[list(elements)] = torch.arange(len(elements), dtype=torch.int32)
    return lut.to(device)


def element_indices(Z: torch.Tensor, elements: Sequence[int]) -> torch.Tensor:
    """Map atomic numbers (0 = padding) to 0-based positions in ``elements`` (int32).

    Validation reads a value back to the host, so it is skipped while a CUDA graph is
    being captured (the warm-up call outside the graph validates the same inputs).
    Everything else stays on the device, so the call is capturable.
    """
    lut = _element_lut(tuple(int(e) for e in elements), Z.device)
    real = Z > 0
    if not torch.cuda.is_current_stream_capturing() and (
        bool((Z[real] >= lut.numel()).any()) or bool((lut[Z[real].long()] < 0).any())
    ):
        missing = sorted(set(Z[real].unique().tolist()) - set(elements))
        msg = f"atomic numbers {missing} are not in elements={list(elements)}"
        raise ValueError(msg)
    idx = lut[Z.long().clamp(max=lut.numel() - 1)]
    return torch.where(real, idx, torch.zeros_like(idx))


def atom_counts(Z: torch.Tensor) -> torch.Tensor:
    """Atoms per molecule from zero-padded atomic numbers (n_mol, max_atoms)."""
    return (Z > 0).sum(dim=1, dtype=torch.int32)
