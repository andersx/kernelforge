"""GPU least squares (cuSOLVER) and RFP Cholesky (cuRFP, incl. Ozaki-II FP64)."""

from kernelforge.cuda import ext

_ls = ext("cuda_linalg")
_g = ext("cuda_global_kernels")

solve_svd = _ls.solve_svd
solve_svdr = _ls.solve_svdr
solve_qr = _ls.solve_qr
solve_gels = _ls.solve_gels
rfp_potrf = _g.rfp_potrf
rfp_potrf_oz = _g.rfp_potrf_oz
rfp_potrs = _g.rfp_potrs
rfp_potrs_oz = _g.rfp_potrs_oz
oz_available = _g.oz_available
cublas_version = _g.cublas_version
set_oz_mantissa_bits = _g.set_oz_mantissa_bits
get_oz_mantissa_bits = _g.get_oz_mantissa_bits
release_oz_cache = _g.release_oz_cache

__all__ = [
    "cublas_version",
    "get_oz_mantissa_bits",
    "oz_available",
    "release_oz_cache",
    "rfp_potrf",
    "rfp_potrf_oz",
    "rfp_potrs",
    "rfp_potrs_oz",
    "set_oz_mantissa_bits",
    "solve_gels",
    "solve_qr",
    "solve_svd",
    "solve_svdr",
]
