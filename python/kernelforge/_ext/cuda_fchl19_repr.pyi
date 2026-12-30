"""CUDA FCHL19 descriptors (private; use kernelforge.cuda.representations.fchl19)."""

import torch

def _generate_with_gradients_md_single(
    R: torch.Tensor,
    element_idx: torch.Tensor,
    N: torch.Tensor,
    n_elements: int,
    *,
    nRs2: int = 24,
    nRs3: int = 20,
    nFourier: int = 1,
    eta2: float = 0.32,
    eta3: float = 2.7,
    zeta: float = 3.141592653589793,
    rcut: float = 8.0,
    acut: float = 8.0,
    two_body_decay: float = 1.8,
    three_body_decay: float = 0.57,
    three_body_weight: float = 13.4,
    deterministic: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Generate FCHL19 ACSF representations and Jacobians on the GPU (float32 or float64) using an
    MD-oriented single-molecule gradient path.

    This specialized path is intended for ``nm == 1`` inference workloads.

    Returns
    -------
    (rep, grad)
        rep : torch.Tensor, shape (1, max_atoms, rep_size), matching ``R.dtype``, CUDA
        grad : torch.Tensor, shape (1, max_atoms, rep_size, max_atoms, 3), matching ``R.dtype``, CUDA
    """

def generate(
    R: torch.Tensor,
    element_idx: torch.Tensor,
    N: torch.Tensor,
    n_elements: int,
    *,
    nRs2: int = 24,
    nRs3: int = 20,
    nFourier: int = 1,
    eta2: float = 0.32,
    eta3: float = 2.7,
    zeta: float = 3.141592653589793,
    rcut: float = 8.0,
    acut: float = 8.0,
    two_body_decay: float = 1.8,
    three_body_decay: float = 0.57,
    three_body_weight: float = 13.4,
    deterministic: bool = False,
) -> torch.Tensor:
    """Generate FCHL19 ACSF representations on the GPU (float32 or float64).

    Parameters
    ----------
    R : torch.Tensor, shape (nm, max_atoms, 3), float32 or float64, CUDA
        Batched padded Cartesian coordinates.
    element_idx : torch.Tensor, shape (nm, max_atoms), int32, CUDA
        Element indices in [0, n_elements).  Padded slots may hold any value.
    N : torch.Tensor, shape (nm,), int32, CUDA
        Number of active atoms per molecule.
    n_elements : int
        Number of distinct element types.
    nRs2 : int, default 24
        Number of two-body radial basis functions.
    nRs3 : int, default 20
        Number of three-body radial basis functions.
    nFourier : int, default 1
        Number of Fourier (angular) harmonics.  nabasis = 2*nFourier.
    eta2 : float, default 0.32
        Two-body lognormal Gaussian width parameter.
    eta3 : float, default 2.7
        Three-body Gaussian width parameter.
    zeta : float, default pi
        Angular decay parameter.
    rcut : float, default 8.0
        Two-body cutoff radius (Angstrom).
    acut : float, default 8.0
        Three-body cutoff radius (Angstrom).
    two_body_decay : float, default 1.8
        Power-law decay exponent for two-body prefactor.
    three_body_decay : float, default 0.57
        Power-law decay exponent for three-body ATM denominator.
    three_body_weight : float, default 13.4
        Three-body weight; rescaled internally by sqrt(eta3/pi).
    deterministic : bool, default False
        Use sequential single-thread accumulation per atom for bit-for-bit determinism.

    Returns
    -------
    rep : torch.Tensor, shape (nm, max_atoms, rep_size), matching ``R.dtype``, CUDA
        Per-atom FCHL19 representations.  Padded slots (i >= N[m]) are zeroed.
        rep_size = n_elements*nRs2 + n_elements*(n_elements+1)//2 * nRs3 * 2*nFourier
    """

def generate_with_gradients(
    R: torch.Tensor,
    element_idx: torch.Tensor,
    N: torch.Tensor,
    n_elements: int,
    *,
    nRs2: int = 24,
    nRs3: int = 20,
    nFourier: int = 1,
    eta2: float = 0.32,
    eta3: float = 2.7,
    zeta: float = 3.141592653589793,
    rcut: float = 8.0,
    acut: float = 8.0,
    two_body_decay: float = 1.8,
    three_body_decay: float = 0.57,
    three_body_weight: float = 13.4,
    deterministic: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Generate FCHL19 ACSF representations and coordinate Jacobians on the GPU (float32 or float64).

    Returns
    -------
    (rep, grad)
        rep : torch.Tensor, shape (nm, max_atoms, rep_size), matching ``R.dtype``, CUDA
        grad : torch.Tensor, shape (nm, max_atoms, rep_size, max_atoms, 3), matching ``R.dtype``, CUDA
    """
