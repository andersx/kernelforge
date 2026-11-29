"""GPU FCHL18 kernels; same signatures and defaults as kernelforge.kernels.fchl18.

Every function additionally takes ``three_body_weight_mode`` (keyword-only):
``"product"`` (default, as in qmllib), ``"bond_norm_product"`` or ``"bond_norm_exp_sum"``.
The mode applies to that call only.
"""

from __future__ import annotations

import functools
from collections.abc import Callable
from typing import TypeVar

from kernelforge.cuda import ext
from kernelforge.kernels.fchl18 import DEFAULT_PARAMS

_m = ext("cuda_fchl18_kernel")

_MODES = {"product": 0, "bond_norm_product": 1, "bond_norm_exp_sum": 2}
R = TypeVar("R")


def _with_weight_mode(fn: Callable[..., R]) -> Callable[..., R]:
    @functools.wraps(fn)
    def wrapper(
        *args: object, three_body_weight_mode: str | int = "product", **kwargs: object
    ) -> R:
        mode = _MODES.get(three_body_weight_mode, three_body_weight_mode)  # type: ignore[arg-type]
        if mode not in _MODES.values():
            msg = (
                f"three_body_weight_mode must be one of {list(_MODES)}, "
                f"got {three_body_weight_mode!r}"
            )
            raise ValueError(msg)
        previous = _m._get_three_body_weight_mode()
        _m._set_three_body_weight_mode(int(mode))
        try:
            return fn(*args, **kwargs)
        finally:
            _m._set_three_body_weight_mode(previous)

    return wrapper


kernel = _with_weight_mode(_m.kernel)
kernel_matvec = _with_weight_mode(_m.kernel_matvec)
kernel_symm = _with_weight_mode(_m.kernel_symm)
kernel_symm_rfp = _with_weight_mode(_m.kernel_symm_rfp)
kernel_gradient = _with_weight_mode(_m.kernel_gradient)
kernel_jacobian = _with_weight_mode(_m.kernel_jacobian)
kernel_jacobian_t = _with_weight_mode(_m.kernel_jacobian_t)
kernel_hessian = _with_weight_mode(_m.kernel_hessian)
kernel_hessian_symm = _with_weight_mode(_m.kernel_hessian_symm)
kernel_hessian_symm_rfp = _with_weight_mode(_m.kernel_hessian_symm_rfp)
kernel_full = _with_weight_mode(_m.kernel_full)
kernel_full_symm = _with_weight_mode(_m.kernel_full_symm)
kernel_full_symm_rfp = _with_weight_mode(_m.kernel_full_symm_rfp)
kernel_full_matvec = _with_weight_mode(_m.kernel_full_matvec)
kernel_hessian_matvec = _with_weight_mode(_m.kernel_hessian_matvec)
kernel_jacobian_t_matvec = _with_weight_mode(_m.kernel_jacobian_t_matvec)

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
    "kernel_matvec",
    "kernel_symm",
    "kernel_symm_rfp",
]
