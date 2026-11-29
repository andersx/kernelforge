"""The analytical FCHL18 kernel and its derivatives.

Scalar kernels take FCHL18 representations ``X, N, NN`` from
:func:`kernelforge.representations.fchl18.generate`. Derivative kernels take the
coordinate sets they differentiate as lists of per-molecule arrays ``R`` (n_i, 3) and
``Z`` (n_i,) and build the representations internally. Set ``1`` gives the rows of the
result, set ``2`` the columns; ``sigma`` and all hyperparameters are keyword-only and
share one set of defaults (qmllib's FCHL defaults, ``cut_start=1.0``), available as
:data:`DEFAULT_PARAMS`.
"""

import math
from collections.abc import Mapping
from types import MappingProxyType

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

#: Keyword defaults shared by every FCHL18 kernel (CPU and ``kernelforge.cuda``), read-only.
#: The test suite checks them against the compiled signatures.
DEFAULT_PARAMS: Mapping[str, float | int | bool] = MappingProxyType(
    {
        "two_body_scaling": math.sqrt(8),
        "two_body_width": 0.2,
        "two_body_power": 4.0,
        "three_body_scaling": 1.6,
        "three_body_width": math.pi,
        "three_body_power": 2.0,
        "cut_start": 1.0,
        "cut_distance": 5.0,
        "fourier_order": 1,
        "use_atm": True,
        "use_alchemy": False,
        "alchemy_period_width": 1.6,
        "alchemy_group_width": 1.6,
    }
)

__all__ = [
    "DEFAULT_PARAMS",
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
