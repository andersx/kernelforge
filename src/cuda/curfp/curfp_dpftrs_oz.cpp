/*
 * curfpDpftrsOz — solve with an RFP Cholesky factor using FP64-emulated (Ozaki) GEMMs.
 * See OzTri in curfp_oz_engine.h.
 *
 * Solve: L * (L^T * X) = B by recursive halving. Every off-diagonal update is a GEMM with an RFP
 * sub-block in place; the diagonal tiles are applied through their inverses (native TRTRI), or by
 * native DTRSM when trsm_mode is NATIVE or RECURSIVE.
 */
#include "cuda/curfp/curfp_oz_engine.h"

using namespace curfp_oz;

namespace {

// A zero on the diagonal of the factor: the tile inverse reports it
void check_tiles(OzTri &z) {
    if (z.native_tiles()) return;
    std::vector<int> h(z.ninfo);
    OZ_CU(cudaMemcpy(h.data(), z.dinfo, sizeof(int) * z.ninfo, cudaMemcpyDeviceToHost));
    for (int v : h)
        if (v != 0) throw OzError{CURFP_STATUS_EXECUTION_FAILED};
}

}  // namespace

extern "C" curfpStatus_t curfpDpftrsOz(
    curfpHandle_t handle, curfpOperation_t transr, curfpFillMode_t uplo, int n, int nrhs,
    const double *A, double *B, int ldb, const curfpOzOpts_t *opts
) {
    CURFP_CHECK_HANDLE(handle);
    if (n < 0 || nrhs < 0 || ldb < std::max(1, n)) return CURFP_STATUS_INVALID_VALUE;

    curfpOzOpts_t oo;
    curfpStatus_t ost = oz_opts(handle, opts, &oo);
    if (ost != CURFP_STATUS_SUCCESS) return ost;
    if (n == 0 || nrhs == 0) return CURFP_STATUS_SUCCESS;
    if (nrhs < auto_min_rhs(oo, 128, 64))
        return oz_native(handle, oo, [&] {
            return curfpDpftrs(handle, transr, uplo, n, nrhs, A, B, ldb);
        });
    if (oo.inner_nb == 0) oo.inner_nb = 512;
    if (oo.inner_nb < 0) return CURFP_STATUS_INVALID_VALUE;

    return oz_run<OzTri>(
        handle,
        oo,
        n,
        [&](OzTri &z) {
            z.L.init(transr, uplo, n, A);
            z.nb = std::min(oo.inner_nb, n);
            if (!z.native_tiles()) z.alloc_tiles();
            z.alloc_tmp(z.nb, nrhs);
        },
        [&](OzTri &z) {
            View X{B, ldb, n, nrhs, false};
            if (!z.native_tiles()) z.invert_tiles();
            z.solve_fwd(0, n, X);
            z.solve_bwd(0, n, X);
        },
        [](OzTri &z) { check_tiles(z); }
    );
}
