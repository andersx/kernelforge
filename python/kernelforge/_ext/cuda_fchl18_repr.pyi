"""CUDA FCHL18 representations (private; use kernelforge.cuda.representations.fchl18)."""

import torch

def generate(
    R: torch.Tensor, Z: torch.Tensor, N: torch.Tensor, *, cut_distance: float = 5.0
) -> tuple[torch.Tensor, torch.Tensor]:
    """FCHL18 representations for a padded batch.

    All tensors on one CUDA device (float32 or float64).

    Parameters
    ----------
    R : torch.Tensor, shape (n, max_size, 3)
    Z : torch.Tensor, shape (n, max_size), int32
    N : torch.Tensor, shape (n,), int32
    cut_distance : float, default 5.0

    Returns
    -------
    X : torch.Tensor, shape (n, max_size, 5, max_size)
    NN : torch.Tensor, shape (n, max_size), int32
    """
