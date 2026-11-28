"""The analytical FCHL18 kernel and its derivatives.

Scalar kernels take FCHL18 representations ``X, N, NN`` from
:func:`kernelforge.representations.fchl18.generate`. Derivative kernels take the
coordinate sets they differentiate as lists of per-molecule arrays ``R`` (n_i, 3) and
``Z`` (n_i,) and build the representations internally. Set ``1`` gives the rows of the
result, set ``2`` the columns; ``sigma`` and all hyperparameters are keyword-only and
share one set of defaults (qmllib's FCHL defaults, ``cut_start=1.0``).
"""

from kernelforge._ext.fchl18_kernel import (
    kernel,
    kernel_full,
    kernel_full_matvec,
    kernel_full_symm,
    kernel_full_symm_rfp,
    kernel_gradient,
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
    "kernel",
    "kernel_full",
    "kernel_full_matvec",
    "kernel_full_symm",
    "kernel_full_symm_rfp",
    "kernel_gradient",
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
