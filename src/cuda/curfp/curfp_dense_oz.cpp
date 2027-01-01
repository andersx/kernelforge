/* Dense products and triangular solves from Ozaki-emulated GEMMs. See curfp_dense_oz.h. */
#include "cuda/curfp/curfp_dense_oz.h"

#include "cuda/curfp/curfp_oz_engine.h"

namespace curfp_oz {

namespace {

constexpr int kSyrkTile = 4096;  // larger diagonal blocks are halved, with a GEMM below them
constexpr int kSolveTile = 512;  // diagonal tiles of the triangular solve, inverted natively

View view(const Dense &a) {
    return View{a.p, a.ld, a.m, a.n, a.row_major};
}

}  // namespace

curfpStatus_t dense_gemm(
    curfpHandle_t handle, const Dense &C, const Dense &A, const Dense &B, double alpha, double beta,
    int mantissa_bits
) {
    CURFP_CHECK_HANDLE(handle);
    curfpOzOpts_t o;
    dense_opts(handle, mantissa_bits, &o);
    return oz_run<OzCore>(
        handle,
        o,
        std::max({C.m, C.n, A.n}),
        [](OzCore &) {},
        [&](OzCore &z) { z.gemm(view(C), view(A), view(B), alpha, beta, CURFP_OZ_T_GEMM_OUTER); },
        [](OzCore &) {}
    );
}

curfpStatus_t dense_syrk(
    curfpHandle_t handle, const Dense &C, const Dense &A, double alpha, double beta,
    int mantissa_bits
) {
    CURFP_CHECK_HANDLE(handle);
    curfpOzOpts_t o;
    dense_opts(handle, mantissa_bits, &o);
    return oz_run<OzCore>(
        handle,
        o,
        std::max(A.m, A.n),
        [](OzCore &) {},
        [&](OzCore &z) {
            z.syrk_rec(
                view(C),
                view(A),
                alpha,
                beta,
                kSyrkTile,
                CURFP_OZ_T_GEMM_OUTER,
                CURFP_OZ_T_DIAG_OUTER
            );
        },
        [](OzCore &) {}
    );
}

curfpStatus_t dense_trsm(
    curfpHandle_t handle, const Dense &L, const Dense &X, bool trans, int mantissa_bits
) {
    CURFP_CHECK_HANDLE(handle);
    curfpOzOpts_t o;
    dense_opts(handle, mantissa_bits, &o);
    return oz_run<OzTri>(
        handle,
        o,
        std::max(X.m, X.n),
        [&](OzTri &z) {
            z.L.init_dense(view(L));
            z.nb = std::min(kSolveTile, L.n);
            z.alloc_tiles();
            z.alloc_tmp(z.nb, X.n);
        },
        [&](OzTri &z) {
            z.invert_tiles();
            if (trans)
                z.solve_bwd(0, L.n, view(X));
            else
                z.solve_fwd(0, L.n, view(X));
        },
        [](OzTri &z) { z.check_tiles(); }
    );
}

}  // namespace curfp_oz
