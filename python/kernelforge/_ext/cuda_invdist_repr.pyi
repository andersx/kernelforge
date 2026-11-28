"""CUDA inverse-distance descriptors (private; use kernelforge.cuda.representations.invdist)."""

import torch

def generate(R: torch.Tensor, n_atoms: int, *, eps: float = 9.999999960041972e-13) -> torch.Tensor:
    """Compute batched inverse-distance representation on GPU.

    Parameters
    ----------
    coords : torch.Tensor, shape (nm, n_atoms, 3), float32, CUDA
        Batched Cartesian coordinates.  All molecules must have the same n_atoms.
    n_atoms : int
        Number of atoms per molecule.
    eps : float, default 1e-6
        Distance floor: r is clamped to max(r, eps) before inversion.

    Returns
    -------
    X : torch.Tensor, shape (nm, M), float32, CUDA
        M = n_atoms*(n_atoms-1)//2.  Entry [m, p] = 1/r_{ij} for pair p=(i<j).
    """

def generate_with_gradients(
    R: torch.Tensor, n_atoms: int, *, eps: float = 9.999999960041972e-13
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute batched inverse-distance representation and Jacobian on GPU.

    Parameters
    ----------
    coords : torch.Tensor, shape (nm, n_atoms, 3), float32, CUDA
    n_atoms : int
    eps : float, default 1e-6

    Returns
    -------
    (X, dX) : tuple of torch.Tensor
        X  : (nm, M),    float32, CUDA
        dX : (nm, D, M), float32, CUDA    D = 3*n_atoms
        dX[m, 3*a+d, p] = d(1/r_ij)/d(R_{a,d}) for pair p=(i<j), atom a, dim d.
    """
