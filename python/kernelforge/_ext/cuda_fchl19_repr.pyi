"""GPU-accelerated FCHL19 ACSF representation generator (FP32).

Computes the FCHL19 representation for a batch of molecules in parallel on
the GPU.  The input tensors must already reside on a CUDA device.

The convention for Q (element indices), basis construction (Rs2/Rs3/Ts), and
three_body_weight normalisation is identical to the CPU ``fchl19_repr`` module."""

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
    """Generate FCHL19 ACSF representations and Jacobians on the GPU (FP32) using an
    MD-oriented single-molecule gradient path.

    This specialized path is intended for ``nm == 1`` inference workloads.

    Returns
    -------
    (rep, grad)
        rep : torch.Tensor, shape (1, max_atoms, rep_size), float32, CUDA
        grad : torch.Tensor, shape (1, max_atoms, rep_size, max_atoms, 3), float32, CUDA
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
    """Generate FCHL19 ACSF representations on the GPU (FP32).

    Parameters
    ----------
    coords : torch.Tensor, shape (nm, max_atoms, 3), float32, CUDA
        Batched padded Cartesian coordinates.
    Q : torch.Tensor, shape (nm, max_atoms), int32, CUDA
        Element indices in [0, nelements).  Padded slots may hold any value.
    N : torch.Tensor, shape (nm,), int32, CUDA
        Number of active atoms per molecule.
    nelements : int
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

    Returns
    -------
    rep : torch.Tensor, shape (nm, max_atoms, rep_size), float32, CUDA
        Per-atom FCHL19 representations.  Padded slots (i >= N[m]) are zeroed.
        rep_size = nelements*nRs2 + nelements*(nelements+1)//2 * nRs3 * 2*nFourier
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
    """Generate FCHL19 ACSF representations and coordinate Jacobians on the GPU (FP32).

    Returns
    -------
    (rep, grad)
        rep : torch.Tensor, shape (nm, max_atoms, rep_size), float32, CUDA
            grad : torch.Tensor, shape (nm, max_atoms, rep_size, max_atoms, 3), float32, CUDA
    """
