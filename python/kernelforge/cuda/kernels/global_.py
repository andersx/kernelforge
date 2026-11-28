"""GPU kernels for global descriptors (float32 tensors); see kernelforge.kernels.global_."""

from kernelforge.cuda import ext

_m = ext("cuda_global_kernels")

kernel_symm_rfp = _m.kernel_symm_rfp
kernel_full_symm = _m.kernel_full_symm
kernel_full_symm_rfp = _m.kernel_full_symm_rfp
kernel_full_matvec = _m.kernel_full_matvec

__all__ = ["kernel_full_matvec", "kernel_full_symm", "kernel_full_symm_rfp", "kernel_symm_rfp"]
