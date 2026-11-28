"""Gaussian kernels for molecule-level (global) descriptors.

Inputs are ``X`` of shape ``(n, M)`` and, for derivative kernels, descriptor Jacobians
``dX`` of shape ``(n, D, M)`` with ``D = 3 n_atoms`` (see
:func:`kernelforge.representations.invdist.generate_with_gradients`). Set ``1`` indexes
the rows of the result (queries) and set ``2`` the columns (training data).
Hyperparameters are keyword-only, e.g. ``kernel(X1, X2, sigma=2.0)``.
"""

from kernelforge._ext.global_kernels import (
    compute_alpha_desc,
    kernel,
    kernel_full,
    kernel_full_matvec,
    kernel_full_symm,
    kernel_full_symm_rfp,
    kernel_hessian,
    kernel_hessian_matvec,
    kernel_hessian_symm,
    kernel_hessian_symm_rfp,
    kernel_jacobian,
    kernel_jacobian_t,
    kernel_jacobian_t_matvec,
    kernel_symm,
    kernel_symm_rfp,
)

__all__ = [
    "compute_alpha_desc",
    "kernel",
    "kernel_full",
    "kernel_full_matvec",
    "kernel_full_symm",
    "kernel_full_symm_rfp",
    "kernel_hessian",
    "kernel_hessian_matvec",
    "kernel_hessian_symm",
    "kernel_hessian_symm_rfp",
    "kernel_jacobian",
    "kernel_jacobian_t",
    "kernel_jacobian_t_matvec",
    "kernel_symm",
    "kernel_symm_rfp",
]
