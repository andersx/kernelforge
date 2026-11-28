"""CUDA-accelerated Gaussian kernel functions for global molecular descriptors.

Mirrors the CPU ``global_kernels`` module but operates on CUDA (GPU) tensors.
All functions accept and return ``torch.Tensor`` objects on the same CUDA device.

Functions
---------
kernel_gaussian_full_symm(X, dX, sigma)
    Build the symmetric (N*(1+D))² energy+force kernel matrix for training.

kernel_gaussian_full_symm_rfp(X, dX, sigma)
    Build the energy+force kernel matrix directly in RFP packed format
    (TRANSR=N, UPLO=U).  No dense BIG×BIG intermediate is allocated.

kernel_gaussian_full_matvec(X_q, dX_q, X_t, alpha_E, alpha_desc_F, sigma)
    Contracted E+F inference using the J^T·alpha trick (no full K_test_train
    materialisation).

kernel_gaussian_symm_rfp(X, sigma)
    Build the energy-only N×N Gaussian kernel matrix in RFP packed format.

rfp_potrf(K_rfp, N, l2)
    Cholesky factorisation of an RFP matrix (with optional diagonal shift l2).
    Returns *info* (0 = success).

rfp_potrs(L_rfp, B)
    Triangular solve with Cholesky factor from rfp_potrf.  B is overwritten
    with the solution X."""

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
    F : torch.Tensor, shape (n1, D)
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
    """Solve with a factor from ``rfp_potrf``; ``B`` is overwritten by the solution.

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
