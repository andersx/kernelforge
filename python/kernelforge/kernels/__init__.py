"""Gaussian kernels and their derivatives.

* :mod:`kernelforge.kernels.global_` — molecule-level descriptors (e.g. inverse distances)
* :mod:`kernelforge.kernels.local` — atom-centred descriptors (e.g. FCHL19), element-matched
* :mod:`kernelforge.kernels.fchl18` — the analytical FCHL18 kernel

Every module uses the same names (see docs/conventions.md)::

    kernel, kernel_symm, kernel_symm_rfp              energy-energy
    kernel_jacobian    / kernel_jacobian_t            derivative on set 1 / set 2
    kernel_hessian(_symm(_rfp))                       force-force
    kernel_full(_symm(_rfp))                          [[K, J_t], [J, H]]
    *_matvec                                          predictions without forming the kernel
"""

from kernelforge.kernels import fchl18, global_, local

__all__ = ["fchl18", "global_", "local"]
