"""CUDA random Fourier features (private; use kernelforge.cuda.rff)."""

from collections.abc import Sequence

import torch

def _features_elemental_col_major(
    X: torch.Tensor, element_idx: torch.Tensor, N: torch.Tensor, W: torch.Tensor, b: torch.Tensor
) -> torch.Tensor:
    """Compute local elemental RFF features on GPU. Returns (D, nmol) col-major."""

def _gradient_elemental_col_major(
    X: torch.Tensor,
    dX: torch.Tensor,
    element_idx: torch.Tensor,
    N: torch.Tensor,
    W: torch.Tensor,
    b: torch.Tensor,
    *,
    chunk_size: int = 64,
) -> torch.Tensor:
    """Compute local elemental RFF gradient feature matrix G (D, total_naq) col-major on GPU."""

def _predict_force_elemental_cached_topology(
    X: torch.Tensor,
    dX: torch.Tensor,
    element_idx: torch.Tensor,
    N: torch.Tensor,
    W: torch.Tensor,
    b: torch.Tensor,
    weights: torch.Tensor,
    offsets: torch.Tensor,
    atom_maps: Sequence[torch.Tensor],
    row_meta: Sequence[torch.Tensor],
    total_rows_host: Sequence[int],
    total_grads: int,
    *,
    chunk_size: int = 64,
) -> torch.Tensor:
    """Compute local elemental RFF force predictions on GPU with cached topology."""

def features(X: torch.Tensor, W: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Compute global RFF features Z = sqrt(2/D) * cos(X @ W + b) on GPU."""

def features_elemental(
    X: torch.Tensor, element_idx: torch.Tensor, N: torch.Tensor, W: torch.Tensor, b: torch.Tensor
) -> torch.Tensor:
    """Compute local elemental RFF features on GPU. Returns (nmol, D) row-major."""

def full_gramian_elemental_rfp(
    X: torch.Tensor,
    dX: torch.Tensor,
    element_idx: torch.Tensor,
    N: torch.Tensor,
    W: torch.Tensor,
    b: torch.Tensor,
    Y: torch.Tensor,
    dY: torch.Tensor,
    *,
    energy_chunk: int = 256,
    gradient_chunk: int = 64,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute RFP-packed local elemental RFF energy+force normal equations."""

def full_gramian_rfp(
    X: torch.Tensor,
    dX: torch.Tensor,
    W: torch.Tensor,
    b: torch.Tensor,
    Y: torch.Tensor,
    dY: torch.Tensor,
    *,
    energy_chunk: int = 256,
    gradient_chunk: int = 64,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute RFP-packed full energy+force normal equations for global RFF training."""

def gradient_elemental(
    X: torch.Tensor,
    dX: torch.Tensor,
    element_idx: torch.Tensor,
    N: torch.Tensor,
    W: torch.Tensor,
    b: torch.Tensor,
    *,
    chunk_size: int = 64,
) -> torch.Tensor:
    """Compute local elemental RFF gradient feature matrix G (total_naq, D) on GPU."""

def gramian_elemental_rfp(
    X: torch.Tensor,
    element_idx: torch.Tensor,
    N: torch.Tensor,
    W: torch.Tensor,
    b: torch.Tensor,
    Y: torch.Tensor,
    *,
    chunk_size: int = 256,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute RFP-packed local elemental RFF energy-only normal equations."""

def gramian_rfp(
    X: torch.Tensor, W: torch.Tensor, b: torch.Tensor, Y: torch.Tensor, *, chunk_size: int = 256
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute RFP-packed Z.T @ Z and Z.T @ Y for energy-only RFF training."""

def predict_energy(
    X: torch.Tensor,
    W: torch.Tensor,
    b: torch.Tensor,
    weights: torch.Tensor,
    *,
    chunk_size: int = 256,
) -> torch.Tensor:
    """Compute energy predictions Z @ weights in chunks on GPU."""

def predict_energy_elemental(
    X: torch.Tensor,
    element_idx: torch.Tensor,
    N: torch.Tensor,
    W: torch.Tensor,
    b: torch.Tensor,
    weights: torch.Tensor,
    *,
    chunk_size: int = 256,
) -> torch.Tensor:
    """Compute local elemental RFF energy predictions on GPU."""

def predict_force(
    X: torch.Tensor,
    dX: torch.Tensor,
    W: torch.Tensor,
    b: torch.Tensor,
    weights: torch.Tensor,
    *,
    chunk_size: int = 64,
) -> torch.Tensor:
    """Forces F = -d(phi . weights)/dR = -G^T weights of the RFF energy model, in chunks on GPU."""

def predict_force_elemental(
    X: torch.Tensor,
    dX: torch.Tensor,
    element_idx: torch.Tensor,
    N: torch.Tensor,
    W: torch.Tensor,
    b: torch.Tensor,
    weights: torch.Tensor,
    *,
    chunk_size: int = 64,
) -> torch.Tensor:
    """Forces F = -d(phi . weights)/dR of the elemental RFF energy model, on GPU."""
