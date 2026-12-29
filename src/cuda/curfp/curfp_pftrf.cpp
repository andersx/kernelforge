/*
 * curfp{S,D}pftrf — Cholesky factorization in RFP format (single and double precision)
 *
 * Direct translation of LAPACK spftrf.f / dpftrf.f to CUDA using cuSOLVER (POTRF)
 * and cuBLAS (TRSM, SYRK).
 *
 * There are 8 RFP storage variants: N parity × transr × uplo.
 * Each variant performs: POTRF → TRSM → SYRK → POTRF on sub-blocks.
 */

#include "cuda/curfp/curfp_dpftrf_params.h"
#include "cuda/curfp/curfp_internal.h"
#include "cuda/curfp/curfp_traits.h"

#include <stdlib.h>

template <typename T>
static curfpStatus_t pftrf_impl(
    curfpHandle_t handle, curfpOperation_t transr, curfpFillMode_t uplo, int n, T *A, int *info
) {
    CURFP_CHECK_HANDLE(handle);
    if (n < 0) return CURFP_STATUS_INVALID_VALUE;
    if (!info) return CURFP_STATUS_INVALID_VALUE;
    *info = 0;
    if (n == 0) return CURFP_STATUS_SUCCESS;

    cublasHandle_t cb = handle->cublas;
    cusolverDnHandle_t cs = handle->cusolver;

    const int normaltransr = (transr == CURFP_OP_N);
    const int lower = (uplo == CURFP_FILL_MODE_LOWER);
    const int nisodd = (n % 2 != 0);

    int n1 = 0, n2 = 0, nk = 0;
    if (nisodd) {
        if (lower) {
            n2 = n / 2;
            n1 = n - n2;
        } else {
            n1 = n / 2;
            n2 = n - n1;
        }
    } else {
        nk = n / 2;
        n1 = nk;
        n2 = nk;
    }

    dpftrf_params_t p;
    get_dpftrf_params(nisodd, normaltransr, lower, n, n1, n2, nk, &p);

    const T one = T(1);
    const T mone = T(-1);

    /* --- Pre-allocate shared workspace for both POTRF calls ------------- */
    int lwork11 = 0, lwork22 = 0;
    CURFP_CHECK_CUSOLVER(
        CurfpBlas<T>::potrf_bufferSize(cs, p.fill11, p.dim11, A + p.off11, p.lda11, &lwork11)
    );
    CURFP_CHECK_CUSOLVER(
        CurfpBlas<T>::potrf_bufferSize(cs, p.fill22, p.dim22, A + p.off22, p.lda22, &lwork22)
    );
    int lwork = (lwork11 > lwork22) ? lwork11 : lwork22;
    if (lwork < 1) lwork = 1; /* cudaMalloc(0) is implementation-defined */

    cudaStream_t stream;
    CURFP_CHECK_CUBLAS(cublasGetStream(cb, &stream));
    CURFP_CHECK_CUSOLVER(cusolverDnSetStream(cs, stream));

    T *work = NULL;
    int *devInfo = NULL;
    CURFP_CHECK_CUDA(cudaMallocAsync((void **)&work, (size_t)lwork * sizeof(T), stream));
    CURFP_CHECK_CUDA(cudaMallocAsync((void **)&devInfo, 2 * sizeof(int), stream));

    curfpStatus_t st = CURFP_STATUS_SUCCESS;
    int h_info = 0;

/* Local error macros that jump to cleanup */
#define CHK_CS(expr)                         \
    do {                                     \
        cusolverStatus_t _s = (expr);        \
        if (_s != CUSOLVER_STATUS_SUCCESS) { \
            st = from_cusolver_status(_s);   \
            goto cleanup;                    \
        }                                    \
    } while (0)
#define CHK_CB(expr)                       \
    do {                                   \
        cublasStatus_t _s = (expr);        \
        if (_s != CUBLAS_STATUS_SUCCESS) { \
            st = from_cublas_status(_s);   \
            goto cleanup;                  \
        }                                  \
    } while (0)
#define CHK_CU(expr)                            \
    do {                                        \
        cudaError_t _e = (expr);                \
        if (_e != cudaSuccess) {                \
            st = CURFP_STATUS_EXECUTION_FAILED; \
            goto cleanup;                       \
        }                                       \
    } while (0)

    /* 1. POTRF on block 11 */
    CHK_CU(cudaMemsetAsync(devInfo, 0, sizeof(int), stream));
    CHK_CS(CurfpBlas<T>::potrf(cs, p.fill11, p.dim11, A + p.off11, p.lda11, work, lwork, devInfo));
    st = curfp_potrf_info(p.dim11, A + p.off11, p.lda11, devInfo, &h_info, stream);
    if (st != CURFP_STATUS_SUCCESS) goto cleanup;
    if (h_info != 0) {
        *info = h_info;
        goto cleanup;
    }

    /* 2. TRSM: solve triangular system to update off-diagonal block */
    CHK_CB(CurfpBlas<T>::trsm(
        cb,
        p.trsm_side,
        p.trsm_fill,
        p.trsm_op,
        CUBLAS_DIAG_NON_UNIT,
        p.trsm_m,
        p.trsm_n,
        &one,
        A + p.trsm_a_off,
        p.trsm_lda,
        A + p.trsm_b_off,
        p.trsm_ldb
    ));

    /* 3. SYRK: update block 22 using the solved off-diagonal */
    CHK_CB(CurfpBlas<T>::syrk(
        cb,
        p.syrk_fill,
        p.syrk_op,
        p.syrk_n,
        p.syrk_k,
        &mone,
        A + p.syrk_a_off,
        p.syrk_lda,
        &one,
        A + p.syrk_c_off,
        p.syrk_ldc
    ));

    /* 4. POTRF on block 22 (reuse work + devInfo) */
    CHK_CU(cudaMemsetAsync(devInfo, 0, sizeof(int), stream));
    CHK_CS(CurfpBlas<T>::potrf(cs, p.fill22, p.dim22, A + p.off22, p.lda22, work, lwork, devInfo));
    st = curfp_potrf_info(p.dim22, A + p.off22, p.lda22, devInfo, &h_info, stream);
    if (st != CURFP_STATUS_SUCCESS) goto cleanup;
    if (h_info != 0) {
        *info = h_info + p.info22_offset;
        goto cleanup;
    }

#undef CHK_CS
#undef CHK_CB
#undef CHK_CU

cleanup:
    cudaFreeAsync(work, stream);
    cudaFreeAsync(devInfo, stream);
    return st;
}

curfpStatus_t curfpSpftrf(
    curfpHandle_t handle, curfpOperation_t transr, curfpFillMode_t uplo, int n, float *A, int *info
) {
    return pftrf_impl<float>(handle, transr, uplo, n, A, info);
}

curfpStatus_t curfpDpftrf(
    curfpHandle_t handle, curfpOperation_t transr, curfpFillMode_t uplo, int n, double *A, int *info
) {
    return pftrf_impl<double>(handle, transr, uplo, n, A, info);
}
