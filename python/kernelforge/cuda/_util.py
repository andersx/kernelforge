"""Helpers shared by the CUDA facades."""

from __future__ import annotations

from collections.abc import Sequence

import torch


def element_indices(Z: torch.Tensor, elements: Sequence[int]) -> torch.Tensor:
    """Map atomic numbers (0 = padding) to 0-based positions in ``elements`` (int32)."""
    lut = torch.full((max(elements) + 1,), -1, dtype=torch.int32, device=Z.device)
    lut[torch.as_tensor(list(elements), device=Z.device, dtype=torch.long)] = torch.arange(
        len(elements), dtype=torch.int32, device=Z.device
    )
    real = Z > 0
    if bool((Z[real] >= lut.numel()).any()) or bool((lut[Z[real].long()] < 0).any()):
        missing = sorted(set(Z[real].unique().tolist()) - set(elements))
        msg = f"atomic numbers {missing} are not in elements={list(elements)}"
        raise ValueError(msg)
    out = torch.zeros_like(Z, dtype=torch.int32)
    out[real] = lut[Z[real].long()]
    return out


def atom_counts(Z: torch.Tensor) -> torch.Tensor:
    """Atoms per molecule from zero-padded atomic numbers (n_mol, max_atoms)."""
    return (Z > 0).sum(dim=1, dtype=torch.int32)
