#include "cuda/curfp/curfp_dense_oz.h"
#include "cuda/curfp/curfp_internal.h"

#include <stdlib.h>

curfpStatus_t curfpCreate(curfpHandle_t *handle) {
    if (!handle) return CURFP_STATUS_INVALID_VALUE;

    curfpContext *ctx = (curfpContext *)malloc(sizeof(curfpContext));
    if (!ctx) return CURFP_STATUS_ALLOC_FAILED;

    cublasStatus_t cs = cublasCreate(&ctx->cublas);
    if (cs != CUBLAS_STATUS_SUCCESS) {
        free(ctx);
        return from_cublas_status(cs);
    }

    cusolverStatus_t ss = cusolverDnCreate(&ctx->cusolver);
    if (ss != CUSOLVER_STATUS_SUCCESS) {
        cublasDestroy(ctx->cublas);
        free(ctx);
        return from_cusolver_status(ss);
    }

    ctx->oz_cache = NULL;
    ctx->oz_mantissa_bits = 0;
    *handle = ctx;
    return CURFP_STATUS_SUCCESS;
}

curfpStatus_t curfpDestroy(curfpHandle_t handle) {
    CURFP_CHECK_HANDLE(handle);
    curfp_oz_cache_free(handle->oz_cache);
    cublasDestroy(handle->cublas);
    cusolverDnDestroy(handle->cusolver);
    free(handle);
    return CURFP_STATUS_SUCCESS;
}

curfpStatus_t curfpSetStream(curfpHandle_t handle, cudaStream_t stream) {
    CURFP_CHECK_HANDLE(handle);
    CURFP_CHECK_CUBLAS(cublasSetStream(handle->cublas, stream));
    return CURFP_STATUS_SUCCESS;
}

curfpStatus_t curfpGetStream(curfpHandle_t handle, cudaStream_t *stream) {
    CURFP_CHECK_HANDLE(handle);
    if (!stream) return CURFP_STATUS_INVALID_VALUE;
    CURFP_CHECK_CUBLAS(cublasGetStream(handle->cublas, stream));
    return CURFP_STATUS_SUCCESS;
}

curfpStatus_t curfpGetCublasVersion(curfpHandle_t handle, int *version) {
    CURFP_CHECK_HANDLE(handle);
    if (!version) return CURFP_STATUS_INVALID_VALUE;
    CURFP_CHECK_CUBLAS(cublasGetVersion(handle->cublas, version));
    return CURFP_STATUS_SUCCESS;
}

curfpStatus_t curfpSetEmulationMode(
    curfpHandle_t handle, int enable, int eager, int mantissa_bits
) {
    CURFP_CHECK_HANDLE(handle);
#if defined(KF_CURFP_HAS_OZAKI) && KF_CURFP_HAS_OZAKI
    if (enable) {
        CURFP_CHECK_CUBLAS(cublasSetMathMode(handle->cublas, CUBLAS_FP64_EMULATED_FIXEDPOINT_MATH));
        CURFP_CHECK_CUBLAS(cublasSetEmulationStrategy(
            handle->cublas,
            eager ? CUBLAS_EMULATION_STRATEGY_EAGER : CUBLAS_EMULATION_STRATEGY_PERFORMANT
        ));
        CURFP_CHECK_CUSOLVER(
            cusolverDnSetMathMode(handle->cusolver, CUSOLVER_FP64_EMULATED_FIXEDPOINT_MATH)
        );
        CURFP_CHECK_CUSOLVER(cusolverDnSetEmulationStrategy(
            handle->cusolver,
            eager ? CUDA_EMULATION_STRATEGY_EAGER : CUDA_EMULATION_STRATEGY_PERFORMANT
        ));
        if (mantissa_bits > 0) {
            CURFP_CHECK_CUBLAS(cublasSetFixedPointEmulationMantissaControl(
                handle->cublas,
                CUDA_EMULATION_MANTISSA_CONTROL_FIXED
            ));
            CURFP_CHECK_CUBLAS(
                cublasSetFixedPointEmulationMaxMantissaBitCount(handle->cublas, mantissa_bits)
            );
            CURFP_CHECK_CUSOLVER(cusolverDnSetFixedPointEmulationMantissaControl(
                handle->cusolver,
                CUDA_EMULATION_MANTISSA_CONTROL_FIXED
            ));
            CURFP_CHECK_CUSOLVER(
                cusolverDnSetFixedPointEmulationMaxMantissaBitCount(handle->cusolver, mantissa_bits)
            );
        } else {
            CURFP_CHECK_CUBLAS(cublasSetFixedPointEmulationMantissaControl(
                handle->cublas,
                CUDA_EMULATION_MANTISSA_CONTROL_DYNAMIC
            ));
            CURFP_CHECK_CUSOLVER(cusolverDnSetFixedPointEmulationMantissaControl(
                handle->cusolver,
                CUDA_EMULATION_MANTISSA_CONTROL_DYNAMIC
            ));
        }
    } else {
        CURFP_CHECK_CUBLAS(cublasSetMathMode(handle->cublas, CUBLAS_DEFAULT_MATH));
        CURFP_CHECK_CUSOLVER(cusolverDnSetMathMode(handle->cusolver, CUSOLVER_DEFAULT_MATH));
    }
    return CURFP_STATUS_SUCCESS;
#else
    (void)enable;
    (void)eager;
    (void)mantissa_bits;
    return CURFP_STATUS_NOT_INITIALIZED;
#endif
}

#if !(defined(KF_CURFP_HAS_OZAKI) && KF_CURFP_HAS_OZAKI)
void curfp_oz_cache_free(void *cache) {
    (void)cache;
}

void curfpOzOptsDefault(curfpOzOpts_t *o) {
    if (!o) return;
    *o = curfpOzOpts_t{};
}

curfpStatus_t curfpOzReleaseCache(curfpHandle_t handle) {
    CURFP_CHECK_HANDLE(handle);
    return CURFP_STATUS_SUCCESS;
}

curfpStatus_t curfpOzGetCacheSize(curfpHandle_t handle, size_t *bytes) {
    CURFP_CHECK_HANDLE(handle);
    if (!bytes) return CURFP_STATUS_INVALID_VALUE;
    *bytes = 0;
    return CURFP_STATUS_SUCCESS;
}

curfpStatus_t curfpOzSetMantissaBits(curfpHandle_t handle, int bits) {
    CURFP_CHECK_HANDLE(handle);
    if (bits < 0) return CURFP_STATUS_INVALID_VALUE;
    handle->oz_mantissa_bits = bits;
    return CURFP_STATUS_SUCCESS;
}

curfpStatus_t curfpOzGetMantissaBits(curfpHandle_t handle, int *bits) {
    CURFP_CHECK_HANDLE(handle);
    if (!bits) return CURFP_STATUS_INVALID_VALUE;
    *bits = handle->oz_mantissa_bits;
    return CURFP_STATUS_SUCCESS;
}

curfpStatus_t curfpDpftrfOz(
    curfpHandle_t handle, curfpOperation_t transr, curfpFillMode_t uplo, int n, double *A,
    int *info, const curfpOzOpts_t *opts
) {
    CURFP_CHECK_HANDLE(handle);
    (void)transr;
    (void)uplo;
    (void)n;
    (void)A;
    (void)info;
    (void)opts;
    return CURFP_STATUS_NOT_INITIALIZED;
}

curfpStatus_t curfpDpftrsOz(
    curfpHandle_t handle, curfpOperation_t transr, curfpFillMode_t uplo, int n, int nrhs,
    const double *A, double *B, int ldb, const curfpOzOpts_t *opts
) {
    CURFP_CHECK_HANDLE(handle);
    (void)transr;
    (void)uplo;
    (void)n;
    (void)nrhs;
    (void)A;
    (void)B;
    (void)ldb;
    (void)opts;
    return CURFP_STATUS_NOT_INITIALIZED;
}

namespace curfp_oz {
curfpStatus_t dense_gemm(
    curfpHandle_t, const Dense &, const Dense &, const Dense &, double, double, int
) {
    return CURFP_STATUS_NOT_INITIALIZED;
}
curfpStatus_t dense_syrk(curfpHandle_t, const Dense &, const Dense &, double, double, int) {
    return CURFP_STATUS_NOT_INITIALIZED;
}
curfpStatus_t dense_trsm(curfpHandle_t, const Dense &, const Dense &, bool, int) {
    return CURFP_STATUS_NOT_INITIALIZED;
}
curfpStatus_t dense_potrf(curfpHandle_t, const Dense &, int *, int) {
    return CURFP_STATUS_NOT_INITIALIZED;
}
}  // namespace curfp_oz
#endif
