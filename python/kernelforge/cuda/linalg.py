"""GPU least squares (cuSOLVER) and RFP Cholesky (cuRFP)."""

from kernelforge.cuda import ext

_ls = ext("cuda_linalg")
_g = ext("cuda_global_kernels")

solve_svd = _ls.solve_svd
solve_svdr = _ls.solve_svdr
solve_qr = _ls.solve_qr
solve_gels = _ls.solve_gels
rfp_potrf = _g.rfp_potrf
rfp_potrs = _g.rfp_potrs

__all__ = ["rfp_potrf", "rfp_potrs", "solve_gels", "solve_qr", "solve_svd", "solve_svdr"]
