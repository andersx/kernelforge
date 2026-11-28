"""CUDA-accelerated Gaussian kernel functions for local (FCHL19) molecular descriptors.

Mirrors the CPU ``local_kernels`` module but operates on CUDA (GPU) tensors.
All functions accept and return ``torch.Tensor`` objects on the same CUDA device.

Functions
---------
kernel_gaussian_full_symm(X, dX, Q, N, sigma)
    Build the symmetric (nm+naq)² energy+force kernel matrix for training.

compute_alpha_desc(dX, N, alpha_F)
    Precompute descriptor-space force weights for the J^T·alpha trick.

kernel_gaussian_full_matvec(X_q, dX_q, Q_q, N_q, X_t, Q_t, N_t, alpha_E, alpha_desc_F, sigma)
    Contracted E+F inference using the J^T·alpha trick (no K_test_train materialisation)."""

from collections.abc import Sequence

import torch

def _kernel_full_matvec_cached(
    X_q: torch.Tensor,
    dX_q: torch.Tensor,
    Q_q: torch.Tensor,
    N_q: torch.Tensor,
    X_t: torch.Tensor,
    Q_t: torch.Tensor,
    N_t: torch.Tensor,
    alpha_E: torch.Tensor,
    alpha_desc: torch.Tensor,
    norms_t: torch.Tensor,
    S_adF: torch.Tensor,
    alpha_E_t: torch.Tensor,
    combined_t: torch.Tensor,
    sigma: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Cached variant of kernel_gaussian_full_matvec for repeated inference.

    Compared to ``kernel_gaussian_full_matvec``, this version accepts four
    precomputed training-side tensors (from ``precompute_train``) and avoids
    recomputing them on every call.  Significantly faster for MD simulations where
    the training set is fixed across all steps.

    Parameters
    ----------
    X_q : torch.Tensor, shape (nm_q, max_atoms_q, rep), float32, CUDA
    dX_q : torch.Tensor, shape (nm_q, max_atoms_q, rep, 3*max_atoms_q), float32, CUDA
    Q_q : torch.Tensor, shape (nm_q, max_atoms_q), int32, CUDA
    N_q : torch.Tensor, shape (nm_q,), int32, CUDA
    X_t : torch.Tensor, shape (nm_t, max_atoms_t, rep), float32, CUDA
    Q_t : torch.Tensor, shape (nm_t, max_atoms_t), int32, CUDA
    N_t : torch.Tensor, shape (nm_t,), int32, CUDA
    alpha_E : torch.Tensor, shape (nm_t,), float32, CUDA
    alpha_desc : torch.Tensor, shape (nm_t, max_atoms_t, rep), float32, CUDA
    norms_t : torch.Tensor, shape (nm_t * max_atoms_t,), float32, CUDA
    S_adF : torch.Tensor, shape (nm_t * max_atoms_t,), float32, CUDA
    combined_t : torch.Tensor, shape (nm_t * max_atoms_t, rep), float32, CUDA
    sigma : float

    Returns
    -------
    E_pred : torch.Tensor, shape (nm_q,), float32, CUDA
    F_pred : torch.Tensor, shape (naq_q,), float32, CUDA  (flat Cartesian forces)
    """

def _kernel_full_matvec_cached_graph(
    X_q: torch.Tensor,
    dX_q: torch.Tensor,
    Q_q: torch.Tensor,
    N_q: torch.Tensor,
    X_t: torch.Tensor,
    Q_t: torch.Tensor,
    N_t: torch.Tensor,
    alpha_E: torch.Tensor,
    alpha_desc: torch.Tensor,
    norms_t: torch.Tensor,
    S_adF: torch.Tensor,
    alpha_E_t: torch.Tensor,
    combined_t: torch.Tensor,
    query_indices_by_group: Sequence[torch.Tensor],
    query_counts_by_group: Sequence[int],
    E_pred: torch.Tensor,
    F_pred: torch.Tensor,
    sigma: float,
) -> None:
    """Graph-capture-friendly cached matvec variant.

    This variant reuses caller-provided output tensors and precomputed per-element
    query index tensors, avoiding internal device-to-host synchronization so it can
    be captured inside a CUDA graph for repeated fixed-shape inference.
    """

def _kernel_full_matvec_cached_graph_with_offsets(
    X_q: torch.Tensor,
    dX_q: torch.Tensor,
    Q_q: torch.Tensor,
    N_q: torch.Tensor,
    offs_q: torch.Tensor,
    X_t: torch.Tensor,
    Q_t: torch.Tensor,
    N_t: torch.Tensor,
    alpha_E: torch.Tensor,
    alpha_desc: torch.Tensor,
    norms_t: torch.Tensor,
    S_adF: torch.Tensor,
    alpha_E_t: torch.Tensor,
    combined_t: torch.Tensor,
    query_indices_by_group: Sequence[torch.Tensor],
    query_counts_by_group: Sequence[int],
    E_pred: torch.Tensor,
    F_pred: torch.Tensor,
    sigma: float,
) -> None:
    """Graph-capture-friendly cached matvec variant with caller-provided query offsets.

    This avoids the remaining internal query-offset host synchronization so the
    full cached inference path can be captured and replayed safely.
    """

def _precompute_train(
    X_t: torch.Tensor,
    Q_t: torch.Tensor,
    N_t: torch.Tensor,
    alpha_E: torch.Tensor,
    alpha_desc: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Precompute training-side constants for repeated inference (e.g. MD simulation).

    These three tensors are fixed as long as X_t, alpha_E, and alpha_desc do not
    change.  Pass the returned tensors to ``kernel_gaussian_full_matvec_cached``
    at every inference step to avoid recomputing them.

    Parameters
    ----------
    X_t : torch.Tensor, shape (nm_t, max_atoms_t, rep), float32, CUDA
    Q_t : torch.Tensor, shape (nm_t, max_atoms_t), int32, CUDA
    N_t : torch.Tensor, shape (nm_t,), int32, CUDA
    alpha_E : torch.Tensor, shape (nm_t,), float32, CUDA
    alpha_desc : torch.Tensor, shape (nm_t, max_atoms_t, rep), float32, CUDA

    Returns
    -------
    norms_t : torch.Tensor, shape (nm_t * max_atoms_t,), float32, CUDA
        Precomputed squared norms ||X_t[t]||^2.
    S_adF : torch.Tensor, shape (nm_t * max_atoms_t,), float32, CUDA
        Precomputed dot products X_t[t] · alpha_desc[t].
    alpha_E_t : torch.Tensor, shape (nm_t * max_atoms_t,), float32, CUDA
        Atom-expanded energy dual coefficients alpha_E[mol(t)].
    combined_t : torch.Tensor, shape (nm_t * max_atoms_t, rep), float32, CUDA
        Precomputed combined matrix alpha_desc + alpha_E_t[t] * X_t.
    """

def compute_alpha_desc(dX: torch.Tensor, N: torch.Tensor, alpha: torch.Tensor) -> torch.Tensor:
    """Project force weights into descriptor space for ``kernel_full_matvec``.

    All tensors on one CUDA device (float32).

    Parameters
    ----------
    dX : torch.Tensor
    N : torch.Tensor, int32
    alpha : torch.Tensor, shape (3 sum(N),)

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
    F : torch.Tensor, shape (3 sum(N1),)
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
