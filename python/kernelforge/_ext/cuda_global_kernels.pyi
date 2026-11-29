"""CUDA Gaussian kernels for global descriptors (private; use kernelforge.cuda.kernels.global_)."""

import torch

def kernel_full_matvec(
    X1: torch.Tensor,
    dX1: torch.Tensor,
    X2: torch.Tensor,
    alpha_E: torch.Tensor,
    alpha_desc: torch.Tensor,
    *,
    sigma: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Energies and forces from the combined kernel without forming it.

    All tensors on one CUDA device (float32).

    Parameters
    ----------
    X1 : torch.Tensor, shape (n1, M)
    dX1 : torch.Tensor, shape (n1, D, M)
    X2 : torch.Tensor, shape (n2, M)
    alpha_E : torch.Tensor, shape (n2,)
    alpha_desc : torch.Tensor, shape (n2, M)
    sigma : float

    Returns
    -------
    E : torch.Tensor, shape (n1,)
    dY : torch.Tensor, shape (n1 D,)
        The derivative rows of ``kernel_full`` applied to the coefficients (+d/dR1, flat,
        kernel_full row order). See *Signs* in docs/conventions.md for the forces.
    """

def kernel_full_symm(X: torch.Tensor, dX: torch.Tensor, *, sigma: float) -> torch.Tensor:
    """Symmetric energy + force kernel (global descriptors).

    All tensors on one CUDA device (float32).

    Parameters
    ----------
    X : torch.Tensor, shape (n, M)
    dX : torch.Tensor, shape (n, D, M)
    sigma : float

    Returns
    -------
    K : torch.Tensor, shape (n (1 + D), n (1 + D))
    """

def kernel_full_symm_rfp(X: torch.Tensor, dX: torch.Tensor, *, sigma: float) -> torch.Tensor:
    """Symmetric energy + force kernel in RFP storage (TRANSR='N', UPLO='U').

    All tensors on one CUDA device (float32).

    Parameters
    ----------
    X : torch.Tensor, shape (n, M)
    dX : torch.Tensor, shape (n, D, M)
    sigma : float

    Returns
    -------
    K_rfp : torch.Tensor
    """

def kernel_symm_rfp(X: torch.Tensor, *, sigma: float) -> torch.Tensor:
    """Symmetric Gaussian kernel in RFP storage (TRANSR='N', UPLO='U').

    All tensors on one CUDA device (float32).

    Parameters
    ----------
    X : torch.Tensor, shape (n, M)
    sigma : float

    Returns
    -------
    K_rfp : torch.Tensor, shape (n (n + 1) / 2,)
    """

def rfp_potrf(K_rfp: torch.Tensor, n: int, *, l2: float = 0.0, uplo: str = "U") -> int:
    """In-place Cholesky factorisation of ``K + l2 I`` in RFP storage.

    All tensors on one CUDA device (float32 or float64).

    Parameters
    ----------
    K_rfp : torch.Tensor, shape (n (n + 1) / 2,), float32 or float64
        Overwritten by the factor.
    n : int
    l2 : float
    uplo : {'U', 'L'}, default 'U'
        LAPACK flag; 'U' is the layout of every KernelForge RFP kernel.

    Returns
    -------
    info : int
        0 on success, > 0 if not positive definite.
    """

def rfp_potrs(L_rfp: torch.Tensor, B: torch.Tensor, *, uplo: str = "U") -> None:
    """Solve with a factor from ``py_rfp_potrf``; ``B`` is overwritten by the solution.

    All tensors on one CUDA device (float32 or float64).

    Parameters
    ----------
    L_rfp : torch.Tensor
    B : torch.Tensor, shape (n, nrhs)
    uplo : {'U', 'L'}, default 'U'

    Returns
    -------
    None
    """
