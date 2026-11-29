"""GPU kernels for local descriptors (float32 tensors); see kernelforge.kernels.local.

``Z`` may hold atomic numbers or any per-atom integer labels: atoms are compared only
when their labels are equal.
"""

from kernelforge.cuda import ext

_m = ext("cuda_local_kernels")

kernel = _m.kernel
kernel_symm = _m.kernel_symm
kernel_symm_rfp = _m.kernel_symm_rfp
kernel_full_symm = _m.kernel_full_symm
kernel_full_symm_rfp = _m.kernel_full_symm_rfp
compute_alpha_desc = _m.compute_alpha_desc
kernel_full_matvec = _m.kernel_full_matvec

__all__ = [
    "compute_alpha_desc",
    "kernel",
    "kernel_full_matvec",
    "kernel_full_symm",
    "kernel_full_symm_rfp",
    "kernel_symm",
    "kernel_symm_rfp",
]
