"""CUDA Gaussian kernels for local descriptors (private; use kernelforge.cuda.kernels.local)."""

import torch

def _kernel_full_matvec_cached(
    X1: torch.Tensor,
    dX1: torch.Tensor,
    Z1: torch.Tensor,
    N1: torch.Tensor,
    X2: torch.Tensor,
    Z2: torch.Tensor,
    N2: torch.Tensor,
    alpha_E: torch.Tensor,
    alpha_desc: torch.Tensor,
    norms_t: torch.Tensor,
    S_adF: torch.Tensor,
    alpha_E_t: torch.Tensor,
    combined_t: torch.Tensor,
    sigma: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Cached variant of kernel_full_matvec for repeated inference.

    Compared to ``kernel_full_matvec``, this version accepts four
    precomputed training-side tensors (from ``precompute_train``) and avoids
    recomputing them on every call.  Significantly faster for MD simulations where
    the training set is fixed across all steps.

    Parameters
    ----------
    X1 : torch.Tensor, shape (n1, max_atoms1, rep), float32, CUDA
    dX1 : torch.Tensor, shape (n1, max_atoms1, rep, 3*max_atoms1), float32, CUDA
    Z1 : torch.Tensor, shape (n1, max_atoms1), int32, CUDA
    N1 : torch.Tensor, shape (n1,), int32, CUDA
    X2 : torch.Tensor, shape (n2, max_atoms2, rep), float32, CUDA
    Z2 : torch.Tensor, shape (n2, max_atoms2), int32, CUDA
    N2 : torch.Tensor, shape (n2,), int32, CUDA
    alpha_E : torch.Tensor, shape (n2,), float32, CUDA
    alpha_desc : torch.Tensor, shape (n2, max_atoms2, rep), float32, CUDA
    norms_t : torch.Tensor, shape (n2 * max_atoms2,), float32, CUDA
    S_adF : torch.Tensor, shape (n2 * max_atoms2,), float32, CUDA
    combined_t : torch.Tensor, shape (n2 * max_atoms2, rep), float32, CUDA
    sigma : float

    Returns
    -------
    E : torch.Tensor, shape (n1,), float32, CUDA
    dY : torch.Tensor, shape (naq1,), float32, CUDA
        The derivative rows of ``kernel_full`` applied to the coefficients (+d/dR1, flat,
        kernel_full row order). See *Signs* in docs/conventions.md for the forces.
    """

def _precompute_train(
    X2: torch.Tensor,
    Z2: torch.Tensor,
    N2: torch.Tensor,
    alpha_E: torch.Tensor,
    alpha_desc: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Precompute training-side constants for repeated inference (e.g. MD simulation).

    These three tensors are fixed as long as X2, alpha_E, and alpha_desc do not
    change.  Pass the returned tensors to ``kernel_full_matvec_cached``
    at every inference step to avoid recomputing them.

    Parameters
    ----------
    X2 : torch.Tensor, shape (n2, max_atoms2, rep), float32, CUDA
    Z2 : torch.Tensor, shape (n2, max_atoms2), int32, CUDA
    N2 : torch.Tensor, shape (n2,), int32, CUDA
    alpha_E : torch.Tensor, shape (n2,), float32, CUDA
    alpha_desc : torch.Tensor, shape (n2, max_atoms2, rep), float32, CUDA

    Returns
    -------
    norms_t : torch.Tensor, shape (n2 * max_atoms2,), float32, CUDA
        Precomputed squared norms ||X2[t]||^2.
    S_adF : torch.Tensor, shape (n2 * max_atoms2,), float32, CUDA
        Precomputed dot products X2[t] · alpha_desc[t].
    alpha_E_t : torch.Tensor, shape (n2 * max_atoms2,), float32, CUDA
        Atom-expanded energy dual coefficients alpha_E[mol(t)].
    combined_t : torch.Tensor, shape (n2 * max_atoms2, rep), float32, CUDA
        Precomputed combined matrix alpha_desc + alpha_E_t[t] * X2.
    """

def compute_alpha_desc(dX: torch.Tensor, N: torch.Tensor, alpha_F: torch.Tensor) -> torch.Tensor:
    """Project the derivative-row coefficients into descriptor space for ``kernel_full_matvec``.

    All tensors on one CUDA device (float32).

    Parameters
    ----------
    dX : torch.Tensor
    N : torch.Tensor, int32
    alpha_F : torch.Tensor, shape (3 sum(N),)
        Coefficients of the derivative rows (as in kernel_full).

    Returns
    -------
    alpha_desc : torch.Tensor, shape (n, max_atoms, rep_size)
    """

def kernel(
    X1: torch.Tensor,
    Z1: torch.Tensor,
    N1: torch.Tensor,
    X2: torch.Tensor,
    Z2: torch.Tensor,
    N2: torch.Tensor,
    *,
    sigma: float,
) -> torch.Tensor:
    """Local kernel between two sets.

    All tensors on one CUDA device (float32).

    Parameters
    ----------
    X1 : torch.Tensor, shape (n1, max_atoms, rep_size)
    Z1 : torch.Tensor, shape (n1, max_atoms), int32
    N1 : torch.Tensor, shape (n1,), int32
    X2 : torch.Tensor, shape (n2, max_atoms, rep_size)
    Z2 : torch.Tensor, shape (n2, max_atoms), int32
    N2 : torch.Tensor, shape (n2,), int32
    sigma : float

    Returns
    -------
    K : torch.Tensor, shape (n1, n2)
    """

def kernel_full_matvec(
    X1: torch.Tensor,
    dX1: torch.Tensor,
    Z1: torch.Tensor,
    N1: torch.Tensor,
    X2: torch.Tensor,
    Z2: torch.Tensor,
    N2: torch.Tensor,
    alpha_E: torch.Tensor,
    alpha_desc: torch.Tensor,
    *,
    sigma: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Energies and forces from the combined local kernel without forming it.

    All tensors on one CUDA device (float32).

    Parameters
    ----------
    X1 : torch.Tensor, shape (n1, max_atoms, rep_size)
    Z1 : torch.Tensor, shape (n1, max_atoms), int32
    N1 : torch.Tensor, shape (n1,), int32
    dX1 : torch.Tensor
    X2 : torch.Tensor, shape (n2, max_atoms, rep_size)
    Z2 : torch.Tensor, shape (n2, max_atoms), int32
    N2 : torch.Tensor, shape (n2,), int32
    alpha_E : torch.Tensor, shape (n2,)
    alpha_desc : torch.Tensor
    sigma : float

    Returns
    -------
    E : torch.Tensor, shape (n1,)
    dY : torch.Tensor, shape (3 sum(N1),)
        The derivative rows of ``kernel_full`` applied to the coefficients (+d/dR1, flat,
        kernel_full row order). See *Signs* in docs/conventions.md for the forces.
    """

def kernel_full_symm(
    X: torch.Tensor, dX: torch.Tensor, Z: torch.Tensor, N: torch.Tensor, *, sigma: float
) -> torch.Tensor:
    """Symmetric local energy + force kernel.

    All tensors on one CUDA device (float32).

    Parameters
    ----------
    X : torch.Tensor, shape (n, max_atoms, rep_size)
    Z : torch.Tensor, shape (n, max_atoms), int32
    N : torch.Tensor, shape (n,), int32
    dX : torch.Tensor, shape (n, max_atoms, rep_size, 3 max_atoms)
    sigma : float

    Returns
    -------
    K : torch.Tensor
    """

def kernel_full_symm_rfp(
    X: torch.Tensor, dX: torch.Tensor, Z: torch.Tensor, N: torch.Tensor, *, sigma: float
) -> torch.Tensor:
    """Symmetric local energy + force kernel in RFP storage (TRANSR='N', UPLO='U').

    All tensors on one CUDA device (float32).

    Parameters
    ----------
    X : torch.Tensor, shape (n, max_atoms, rep_size)
    Z : torch.Tensor, shape (n, max_atoms), int32
    N : torch.Tensor, shape (n,), int32
    dX : torch.Tensor
    sigma : float

    Returns
    -------
    K_rfp : torch.Tensor
    """

def kernel_full_symm_rfp_packed(
    X: torch.Tensor,
    dX: torch.Tensor,
    Z: torch.Tensor,
    N: torch.Tensor,
    D: torch.Tensor,
    *,
    sigma: float,
    mantissa_bits: int = 55,
    chunk_bytes: int = 536870912,
    tile_cols: int = 4096,
) -> torch.Tensor:
    """FP64 symmetric local energy + force kernel in RFP storage (TRANSR='N', UPLO='U').

    The inputs are CPU tensors without padding, as returned by
    ``kernelforge.representations.packing.pack_local``; they are streamed to the current CUDA
    device in chunks. The derivatives may be Cartesian (``D = 3 N``) or projected on the
    internal degrees of freedom (``D = 3 N - 6``).

    Parameters
    ----------
    X : torch.Tensor, shape (sum(N), rep_size), float64, CPU
    dX : torch.Tensor, shape (sum(N * D), rep_size), float64, CPU
        Derivatives ordered by molecule, atom, direction.
    Z : torch.Tensor, shape (sum(N),), int32, CPU
    N : torch.Tensor, shape (n,), int32, CPU
    D : torch.Tensor, shape (n,), int32, CPU
        Derivative directions per molecule.
    sigma : float
    mantissa_bits : int, default 55
        Precision of the emulated (Ozaki) FP64 matrix products; 0 = native FP64, which is also
        used when the loaded cuBLAS is older than 13.7.
    chunk_bytes : int, default 512 MiB
        Descriptor data held on the GPU at a time (twice this amount when streaming).
    tile_cols : int, default 4096
        Order of the largest matrix product.

    Returns
    -------
    K_rfp : torch.Tensor, shape (M (M + 1) / 2,), float64, CUDA
        ``M = n + sum(D)``, energies first.
    """

def kernel_symm(X: torch.Tensor, Z: torch.Tensor, N: torch.Tensor, *, sigma: float) -> torch.Tensor:
    """Symmetric local kernel.

    All tensors on one CUDA device (float32).

    Parameters
    ----------
    X : torch.Tensor, shape (n, max_atoms, rep_size)
    Z : torch.Tensor, shape (n, max_atoms), int32
    N : torch.Tensor, shape (n,), int32
    sigma : float

    Returns
    -------
    K : torch.Tensor, shape (n, n)
    """

def kernel_symm_rfp(
    X: torch.Tensor, Z: torch.Tensor, N: torch.Tensor, *, sigma: float
) -> torch.Tensor:
    """Symmetric local kernel in RFP storage (TRANSR='N', UPLO='U').

    All tensors on one CUDA device (float32).

    Parameters
    ----------
    X : torch.Tensor, shape (n, max_atoms, rep_size)
    Z : torch.Tensor, shape (n, max_atoms), int32
    N : torch.Tensor, shape (n,), int32
    sigma : float

    Returns
    -------
    K_rfp : torch.Tensor, shape (n (n + 1) / 2,)
    """
