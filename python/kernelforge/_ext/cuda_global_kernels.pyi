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

def cublas_version() -> tuple[int, int, int]:
    """Return the runtime cuBLAS version as ``(major, minor, patch)``."""

def get_oz_mantissa_bits() -> int:
    """Return the default Ozaki-II mantissa precision on the current CUDA device (0 = automatic)."""

def oz_gemm(
    C: torch.Tensor,
    A: torch.Tensor,
    B: torch.Tensor,
    *,
    alpha: float = 1.0,
    beta: float = 0.0,
    mantissa_bits: int = 0,
) -> None:
    """C = alpha * A @ B.T + beta * C in place, with Ozaki-II emulated FP64."""

def oz_syrk(
    C: torch.Tensor,
    A: torch.Tensor,
    *,
    alpha: float = 1.0,
    beta: float = 0.0,
    mantissa_bits: int = 0,
) -> None:
    """Lower triangle of C = alpha * A @ A.T + beta * C in place."""

def oz_trsm(
    L: torch.Tensor, X: torch.Tensor, *, trans: bool = False, mantissa_bits: int = 0
) -> None:
    """Solve L Y = X (or L.T Y = X) for a lower triangular L, overwriting X with Y."""

def oz_potrf(A: torch.Tensor, *, mantissa_bits: int = 0) -> int:
    """Lower Cholesky factor in place; returns the order of the first bad minor, or 0."""

def oz_available() -> bool:
    """Return True if the build and loaded cuBLAS support Ozaki-II FP64 emulation (>= 13.7)."""

def release_oz_cache() -> None:
    """Release cached Ozaki-II workspace and scratch GPU memory on the current CUDA device."""

def rfp_potrf(
    K_rfp: torch.Tensor,
    n: int,
    *,
    l2: float = 0.0,
    uplo: str = "U",
    ozaki: bool | str = "auto",
    mantissa_bits: int | None = None,
    workspace_bytes: int = 0,
    mem_budget_bytes: int = 0,
) -> int:
    """In-place Cholesky factorisation of ``K + l2 I`` in RFP storage.

    All tensors on one CUDA device (float32 or float64).

    For ``float64`` tensors, ``ozaki='auto'`` (default) uses cuRFP's Ozaki-II
    FP64-emulated GEMM factorization when cuBLAS >= 13.7 (CUDA 13.4+) is loaded and
    ``n >= 1024``, falling back transparently to native FP64 otherwise.

    Parameters
    ----------
    K_rfp : torch.Tensor, shape (n (n + 1) / 2,), float32 or float64
        Overwritten by the factor.
    n : int
    l2 : float, default 0.0
    uplo : {'U', 'L'}, default 'U'
        LAPACK flag; 'U' is the layout of every KernelForge RFP kernel.
    ozaki : {'auto', True, False}, default 'auto'
        Select Ozaki-II FP64 emulation for float64 inputs.
    mantissa_bits : int or None, default None
        Mantissa precision for Ozaki-II (None = handle default, 0 = automatic,
        > 0 = fixed bits such as 55).
    workspace_bytes : int, default 0
        cuBLASLt emulation workspace size in bytes (0 = automatic).
    mem_budget_bytes : int, default 0
        Target total extra GPU memory in bytes when ``workspace_bytes == 0``.

    Returns
    -------
    info : int
        0 on success, > 0 if not positive definite.
    """

def rfp_potrf_oz(
    K_rfp: torch.Tensor,
    n: int,
    *,
    l2: float = 0.0,
    uplo: str = "U",
    mantissa_bits: int | None = None,
    workspace_bytes: int = 0,
    mem_budget_bytes: int = 0,
) -> int:
    """In-place FP64 Cholesky factorisation of ``K + l2 I`` in RFP storage using Ozaki-II.

    Requires a float64 CUDA tensor and cuBLAS >= 13.7 (CUDA 13.4+) at run time.

    Parameters
    ----------
    K_rfp : torch.Tensor, shape (n (n + 1) / 2,), float64
        Overwritten by the factor.
    n : int
    l2 : float, default 0.0
    uplo : {'U', 'L'}, default 'U'
    mantissa_bits : int or None, default None
        None = handle default, 0 = automatic dynamic precision, > 0 = fixed bits.
    workspace_bytes : int, default 0
    mem_budget_bytes : int, default 0

    Returns
    -------
    info : int
        0 on success, > 0 if not positive definite.
    """

def rfp_potrs(
    L_rfp: torch.Tensor,
    B: torch.Tensor,
    *,
    uplo: str = "U",
    ozaki: bool | str = "auto",
    min_rhs: int | None = None,
    mantissa_bits: int | None = None,
    workspace_bytes: int = 0,
    mem_budget_bytes: int = 0,
) -> None:
    """Solve with a factor from ``rfp_potrf``; ``B`` is overwritten by the solution.

    All tensors on one CUDA device (float32 or float64).

    Parameters
    ----------
    L_rfp : torch.Tensor
    B : torch.Tensor, shape (n, nrhs)
    uplo : {'U', 'L'}, default 'U'
    ozaki : {'auto', True, False}, default 'auto'
        Use Ozaki-II FP64 emulation for float64 inputs with many right-hand sides.
    min_rhs : int or None, default None
        Minimum number of right-hand sides for Ozaki-II solve (None = automatic).
    mantissa_bits : int or None, default None
    workspace_bytes : int, default 0
    mem_budget_bytes : int, default 0

    Returns
    -------
    None
    """

def rfp_potrs_oz(
    L_rfp: torch.Tensor,
    B: torch.Tensor,
    *,
    uplo: str = "U",
    min_rhs: int | None = None,
    mantissa_bits: int | None = None,
    workspace_bytes: int = 0,
    mem_budget_bytes: int = 0,
) -> None:
    """Solve with a float64 RFP Cholesky factor using Ozaki-II emulated GEMMs.

    ``B`` is overwritten by the solution. Below ``min_rhs`` right-hand sides
    (default automatic: 128 dynamic / 64 fixed; 0 = never) the native FP64 solve
    is used because it is faster for few right-hand sides.

    Parameters
    ----------
    L_rfp : torch.Tensor, float64
    B : torch.Tensor, shape (n, nrhs), float64
    uplo : {'U', 'L'}, default 'U'
    min_rhs : int or None, default None
    mantissa_bits : int or None, default None
    workspace_bytes : int, default 0
    mem_budget_bytes : int, default 0

    Returns
    -------
    None
    """

def set_oz_mantissa_bits(bits: int = 0) -> None:
    """Set default Ozaki-II mantissa precision on the current CUDA device (0 = automatic)."""
