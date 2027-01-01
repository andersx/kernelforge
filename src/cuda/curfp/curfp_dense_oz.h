/*
 * Dense FP64 routines built from Ozaki-emulated GEMMs, on the engine of the RFP routines
 * (curfp_oz_engine.h): a dense lower triangle is an RFP layout with a single region. They share the
 * handle's workspace and scratch memory with curfpDpftrfOz. All calls are synchronous.
 *
 * mantissa_bits: 0 = automatic, > 0 = fixed, < 0 = the handle's setting.
 */
#ifndef CURFP_DENSE_OZ_H
#define CURFP_DENSE_OZ_H

#include "cuda/curfp/curfp.h"

namespace curfp_oz {

// An m x n matrix with contiguous columns, or contiguous rows if row_major, ld elements apart.
struct Dense {
    double *p;
    long ld;
    int m, n;
    bool row_major;
};

// C = alpha * A * B^T + beta * C
curfpStatus_t dense_gemm(
    curfpHandle_t handle, const Dense &C, const Dense &A, const Dense &B, double alpha, double beta,
    int mantissa_bits
);
// C = alpha * A * A^T + beta * C, lower triangle only
curfpStatus_t dense_syrk(
    curfpHandle_t handle, const Dense &C, const Dense &A, double alpha, double beta,
    int mantissa_bits
);
// X = L^-1 X, or L^-T X if trans, for a lower triangular L
curfpStatus_t dense_trsm(
    curfpHandle_t handle, const Dense &L, const Dense &X, bool trans, int mantissa_bits
);
// Lower triangle of A = L L^T, in place. info = order of the first bad leading minor, or 0.
curfpStatus_t dense_potrf(curfpHandle_t handle, const Dense &A, int *info, int mantissa_bits);

}  // namespace curfp_oz

#endif
