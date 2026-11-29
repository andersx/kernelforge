"""Dense and RFP linear algebra (Cholesky, least squares, RFP packing).

RFP (Rectangular Full Packed) arrays use LAPACK ``TRANSR='N', UPLO='U'``: the layout
produced by every ``*_symm_rfp`` kernel, so e.g.::

    K_rfp = kernels.global_.kernel_symm_rfp(X, sigma=2.0)
    alpha = linalg.solve_cholesky_rfp(K_rfp, y, l2=1e-8)

Numerical failures (e.g. a matrix that is not positive definite) raise
:class:`kernelforge.LinAlgError`; invalid arguments raise :class:`ValueError`.
"""

from kernelforge._errors import LinAlgError
from kernelforge._ext.linalg import (
    blas_info,
    condition_number,
    full_to_rfp,
    rfp_to_full,
    solve_cholesky,
    solve_cholesky_rfp,
    solve_qr,
    solve_svd,
)

__all__ = [
    "LinAlgError",
    "blas_info",
    "condition_number",
    "full_to_rfp",
    "rfp_to_full",
    "solve_cholesky",
    "solve_cholesky_rfp",
    "solve_qr",
    "solve_svd",
]
