/*
 * Shared engine of the curfpD*Oz routines: device kernels, call set-up/clean-up, options and
 * per-handle state. See curfp_oz_engine.h.
 */
#include "cuda/curfp/curfp_dpftrf_params.h"
#include "cuda/curfp/curfp_oz_engine.h"

namespace {

__device__ __forceinline__ double &at(double *p, long ld, bool t, int i, int j) {
    return t ? p[j + (long)i * ld] : p[i + (long)j * ld];
}

// D(i,j) = [D(i,j) if keep] + alpha * S(i,j) for i >= j
__global__ void k_tri_axpy(
    double *Dp, long ldD, bool Dt, int c, const double *S, long ldS, double alpha, bool keep
) {
    for (int j = blockIdx.y; j < c; j += gridDim.y)
        for (int i = j + blockIdx.x * blockDim.x + threadIdx.x; i < c;
             i += gridDim.x * blockDim.x) {
            double &d = at(Dp, ldD, Dt, i, j);
            d = (keep ? d : 0.0) + alpha * S[i + (long)j * ldS];
        }
}

// D(i,j) = beta * D(i,j) + S(i,j) + S(j,i) for i >= j   (beta = 0 does not read D)
__global__ void k_tri_sym_add(
    double *Dp, long ldD, bool Dt, int c, const double *S, long ldS, double beta
) {
    for (int j = blockIdx.y; j < c; j += gridDim.y)
        for (int i = j + blockIdx.x * blockDim.x + threadIdx.x; i < c;
             i += gridDim.x * blockDim.x) {
            double &d = at(Dp, ldD, Dt, i, j);
            double v = S[i + (long)j * ldS] + S[j + (long)i * ldS];
            d = (beta == 0.0) ? v : beta * d + v;
        }
}

// W(i,j) = L(i,j) for i >= j; above the diagonal 0, or L(j,i) if sym   (W dense c x c)
__global__ void k_tri_to_dense(
    const double *Lp, long ldL, bool Lt, int c, double *W, long ldW, bool sym
) {
    for (int j = blockIdx.y; j < c; j += gridDim.y)
        for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < c; i += gridDim.x * blockDim.x) {
            double *q = const_cast<double *>(Lp);
            W[i + (long)j * ldW] =
                (i >= j) ? at(q, ldL, Lt, i, j) : (sym ? at(q, ldL, Lt, j, i) : 0.0);
        }
}

// X(i,j) = T(i,j)  (X: m x c view, T dense column-major m x c)
__global__ void k_dense_to_view(
    const double *T, long ldT, double *Xp, long ldX, bool Xt, int m, int c
) {
    if (Xt) {  // coalesce on the stored layout
        for (int i = blockIdx.y; i < m; i += gridDim.y)
            for (int j = blockIdx.x * blockDim.x + threadIdx.x; j < c; j += gridDim.x * blockDim.x)
                Xp[j + (long)i * ldX] = T[i + (long)j * ldT];
    } else {
        for (int j = blockIdx.y; j < c; j += gridDim.y)
            for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < m; i += gridDim.x * blockDim.x)
                Xp[i + (long)j * ldX] = T[i + (long)j * ldT];
    }
}

dim3 grid2(int fast, int slow) {
    return dim3(
        (unsigned)std::max(1, std::min((fast + 255) / 256, 64)),
        (unsigned)std::max(1, std::min(slow, 4096))
    );
}

}  // namespace

namespace curfp_oz {

void ozk_tri_axpy(View D, const double *S, long ldS, double alpha, cudaStream_t s) {
    k_tri_axpy<<<grid2(D.c, D.c), 256, 0, s>>>(D.p, D.ld, D.t, D.c, S, ldS, alpha, true);
    OZ_CU(cudaGetLastError());
}
void ozk_tri_set(View D, const double *S, long ldS, cudaStream_t s) {
    k_tri_axpy<<<grid2(D.c, D.c), 256, 0, s>>>(D.p, D.ld, D.t, D.c, S, ldS, 1.0, false);
    OZ_CU(cudaGetLastError());
}
void ozk_tri_sym_add(View D, const double *S, long ldS, double beta, cudaStream_t s) {
    k_tri_sym_add<<<grid2(D.c, D.c), 256, 0, s>>>(D.p, D.ld, D.t, D.c, S, ldS, beta);
    OZ_CU(cudaGetLastError());
}
void ozk_tri_to_dense(View L, double *W, long ldW, cudaStream_t s) {
    k_tri_to_dense<<<grid2(L.c, L.c), 256, 0, s>>>(L.p, L.ld, L.t, L.c, W, ldW, false);
    OZ_CU(cudaGetLastError());
}
void ozk_sym_to_dense(View T, double *W, long ldW, cudaStream_t s) {
    k_tri_to_dense<<<grid2(T.c, T.c), 256, 0, s>>>(T.p, T.ld, T.t, T.c, W, ldW, true);
    OZ_CU(cudaGetLastError());
}
void ozk_dense_to_view(const double *T, long ldT, View X, cudaStream_t s) {
    k_dense_to_view<<<X.t ? grid2(X.c, X.m) : grid2(X.m, X.c), 256, 0, s>>>(
        T,
        ldT,
        X.p,
        X.ld,
        X.t,
        X.m,
        X.c
    );
    OZ_CU(cudaGetLastError());
}

void Layout::init(curfpOperation_t transr, curfpFillMode_t uplo, int n_, const double *A_) {
    double *A = const_cast<double *>(A_);
    const int normaltransr = (transr == CURFP_OP_N), lower = (uplo == CURFP_FILL_MODE_LOWER),
              nisodd = (n_ % 2 != 0);
    int a = 0, b = 0, nk = 0;
    if (nisodd) {
        if (lower) {
            b = n_ / 2;
            a = n_ - b;
        } else {
            a = n_ / 2;
            b = n_ - a;
        }
    } else {
        nk = n_ / 2;
        a = nk;
        b = nk;
    }
    dpftrf_params_t p;
    get_dpftrf_params(nisodd, normaltransr, lower, n_, a, b, nk, &p);
    n = n_;
    n1 = p.dim11;
    r11 = View{A + p.off11, p.lda11, p.dim11, p.dim11, p.fill11 == CUBLAS_FILL_MODE_UPPER};
    r21 = View{A + p.trsm_b_off, p.trsm_ldb, p.dim22, p.dim11, p.trsm_side == CUBLAS_SIDE_LEFT};
    r22 = View{A + p.off22, p.lda22, p.dim22, p.dim22, p.fill22 == CUBLAS_FILL_MODE_UPPER};
}

curfpStatus_t oz_cache_get(curfpHandle_t handle, OzCache **out) {
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) return CURFP_STATUS_EXECUTION_FAILED;
    OzCache *cache = (OzCache *)handle->oz_cache;
    if (cache && cache->device != dev) {
        delete cache;
        cache = nullptr;
        handle->oz_cache = nullptr;
    }
    if (!cache) {
        cache = new OzCache;
        cache->device = dev;
        int prio_lo = 0, prio_hi = 0;  // the look-ahead stream gets the highest priority
        cudaDeviceGetStreamPriorityRange(&prio_lo, &prio_hi);
        if (cudaStreamCreateWithPriority(&cache->side, cudaStreamNonBlocking, prio_hi) !=
                cudaSuccess ||
            cudaEventCreateWithFlags(&cache->evA, cudaEventDisableTiming) != cudaSuccess ||
            cudaEventCreateWithFlags(&cache->evB, cudaEventDisableTiming) != cudaSuccess) {
            delete cache;
            return CURFP_STATUS_EXECUTION_FAILED;
        }
        handle->oz_cache = cache;
    }
    *out = cache;
    return CURFP_STATUS_SUCCESS;
}

OzMathGuard::OzMathGuard(cublasHandle_t cb_, cusolverDnHandle_t cs_) : cb(cb_), cs(cs_) {
    OZ_CB(cublasGetMathMode(cb, &bm));
    OZ_CB(cublasGetEmulationStrategy(cb, &strat));
    OZ_CB(cublasGetFixedPointEmulationMantissaControl(cb, &ctl));
    OZ_CB(cublasGetFixedPointEmulationMaxMantissaBitCount(cb, &maxbits));
    OZ_CB(cublasGetFixedPointEmulationMantissaBitOffset(cb, &off));
    OZ_CS(cusolverDnGetMathMode(cs, &sm));
    OZ_CS(cusolverDnGetEmulationStrategy(cs, &sstrat));
    OZ_CS(cusolverDnGetFixedPointEmulationMantissaControl(cs, &sctl));
    OZ_CS(cusolverDnGetFixedPointEmulationMaxMantissaBitCount(cs, &smaxbits));
    OZ_CS(cusolverDnGetFixedPointEmulationMantissaBitOffset(cs, &soff));
    OZ_CB(cublasSetMathMode(cb, CUBLAS_DEFAULT_MATH));
    OZ_CS(cusolverDnSetMathMode(cs, CUSOLVER_DEFAULT_MATH));
}
OzMathGuard::~OzMathGuard() {
    cublasSetMathMode(cb, bm);
    cublasSetEmulationStrategy(cb, strat);
    cublasSetFixedPointEmulationMantissaControl(cb, ctl);
    cublasSetFixedPointEmulationMaxMantissaBitCount(cb, maxbits);
    cublasSetFixedPointEmulationMantissaBitOffset(cb, off);
    cusolverDnSetMathMode(cs, sm);
    cusolverDnSetEmulationStrategy(cs, sstrat);
    cusolverDnSetFixedPointEmulationMantissaControl(cs, sctl);
    cusolverDnSetFixedPointEmulationMaxMantissaBitCount(cs, smaxbits);
    cusolverDnSetFixedPointEmulationMantissaBitOffset(cs, soff);
}

void set_blas_emulation(cublasHandle_t cb, const curfpOzOpts_t &o) {
    const bool fixed = o.mantissa_bits > 0;
    OZ_CB(cublasSetMathMode(cb, CUBLAS_FP64_EMULATED_FIXEDPOINT_MATH));
    OZ_CB(cublasSetEmulationStrategy(
        cb,
        o.eager ? CUBLAS_EMULATION_STRATEGY_EAGER : CUBLAS_EMULATION_STRATEGY_PERFORMANT
    ));
    OZ_CB(cublasSetFixedPointEmulationMantissaControl(
        cb,
        fixed ? CUDA_EMULATION_MANTISSA_CONTROL_FIXED : CUDA_EMULATION_MANTISSA_CONTROL_DYNAMIC
    ));
    if (fixed)
        OZ_CB(cublasSetFixedPointEmulationMaxMantissaBitCount(cb, o.mantissa_bits));
    else
        OZ_CB(cublasSetFixedPointEmulationMantissaBitOffset(cb, o.mantissa_bit_offset));
}
void set_solver_emulation(cusolverDnHandle_t cs, const curfpOzOpts_t &o) {
    const bool fixed = o.mantissa_bits > 0;
    OZ_CS(cusolverDnSetMathMode(cs, CUSOLVER_FP64_EMULATED_FIXEDPOINT_MATH));
    OZ_CS(cusolverDnSetEmulationStrategy(
        cs,
        o.eager ? CUDA_EMULATION_STRATEGY_EAGER : CUDA_EMULATION_STRATEGY_PERFORMANT
    ));
    OZ_CS(cusolverDnSetFixedPointEmulationMantissaControl(
        cs,
        fixed ? CUDA_EMULATION_MANTISSA_CONTROL_FIXED : CUDA_EMULATION_MANTISSA_CONTROL_DYNAMIC
    ));
    if (fixed)
        OZ_CS(cusolverDnSetFixedPointEmulationMaxMantissaBitCount(cs, o.mantissa_bits));
    else
        OZ_CS(cusolverDnSetFixedPointEmulationMantissaBitOffset(cs, o.mantissa_bit_offset));
}

void OzPool::raise(int dev) {
    OZ_CU(cudaDeviceGetMemPool(&pool, dev));
    OZ_CU(cudaMemPoolGetAttribute(pool, cudaMemPoolAttrReleaseThreshold, &old));
    uint64_t keep = UINT64_MAX;
    OZ_CU(cudaMemPoolSetAttribute(pool, cudaMemPoolAttrReleaseThreshold, &keep));
    set = true;
}

// Sizes and allocates the emulation workspace (one buffer from the current mempool, reused by every
// GEMM). Measured on an RTX 5070 Ti (cuBLAS 13.11, Cholesky): 1 GiB loses nothing up to n = 16384;
// above that, 2 GiB costs ~3% against 4 GiB, and 1 GiB needs GEMM splitting (~10%).
void oz_start(OzCore &z, OzCache *cache, int n, size_t scratch, size_t *wsb_out) {
    curfpOzOpts_t &o = z.o;
    const size_t GiB = (size_t)1 << 30;
    size_t wsb = o.workspace_bytes;
    if (wsb == 0) {
        if (o.mem_budget_bytes)
            wsb = std::min(
                std::max(o.mem_budget_bytes > scratch ? o.mem_budget_bytes - scratch : 0, GiB),
                4 * GiB
            );
        else
            wsb = n <= 16384 ? GiB : 2 * GiB;
        size_t fr = 0, tot = 0;
        OZ_CU(cudaMemGetInfo(&fr, &tot));
        fr += cache->lt.ws ? cache->lt.wsb : 0;  // a cached workspace would be reused
        size_t margin = (size_t)768 << 20;
        wsb = std::min(wsb, fr > margin ? fr - margin : 0);
        wsb &= ~(((size_t)64 << 20) - 1);
        // Without room for the workspace large GEMMs would silently run natively, ~10x slower
        if (o.emulate && n >= 1024 && wsb < ((size_t)128 << 20))
            throw OzError{CURFP_STATUS_ALLOC_FAILED};
    }
    if (!o.emulate) wsb = std::min(wsb, (size_t)64 << 20);
    bool small_ws = o.emulate && wsb < 2 * GiB && n > 16384;
    if (o.gemm_chunk_m < 0) o.gemm_chunk_m = small_ws ? 8192 : 0;
    if (o.gemm_chunk_k < 0) o.gemm_chunk_k = small_ws ? 4096 : 0;
    if (z.lt.ws && z.lt.wsb != wsb) {
        OZ_CU(cudaFreeAsync(z.lt.ws, z.s));
        z.lt.ws = nullptr;
    }
    z.lt.configure(
        z.s,
        o.emulate != 0,
        o.eager != 0,
        wsb,
        std::max(o.mantissa_bits, 0),
        o.mantissa_bit_offset
    );
    if (o.stats && o.emulate) {
        z.lt.nbits_cap = 1 << 16;
        OZ_CU(cudaMallocAsync((void **)&z.lt.d_bits, sizeof(int) * z.lt.nbits_cap, z.s));
        OZ_CU(cudaMemsetAsync(z.lt.d_bits, 0xff, sizeof(int) * z.lt.nbits_cap, z.s));
    }
    z.acquire_ws();
    *wsb_out = wsb;
}

void oz_stats(OzCore &z, size_t wsb, size_t scratch) {
    curfpOzStats_t *S = z.o.stats;
    z.prof.resolve(S);
    S->workspace_bytes = wsb;
    S->gemm_splits = z.gemm_splits;
    S->scratch_bytes = scratch;
    S->emu_bits_min = 1 << 30;
    S->emu_bits_max = -1;
    if (z.lt.d_bits && z.lt.nbits) {
        int cnt = std::min(z.lt.nbits, z.lt.nbits_cap);
        std::vector<int> b(cnt);
        OZ_CU(cudaMemcpy(b.data(), z.lt.d_bits, sizeof(int) * cnt, cudaMemcpyDeviceToHost));
        double wsum[CURFP_OZ_T_COUNT] = {}, bsum[CURFP_OZ_T_COUNT] = {};
        for (int i = 0; i < cnt; ++i) {
            int v = b[i];
            if (v <= 0) {
                S->emu_fallbacks++;
                continue;
            }
            S->emu_bits_min = std::min(S->emu_bits_min, v);
            S->emu_bits_max = std::max(S->emu_bits_max, v);
            if (i < (int)z.lt.call_info.size()) {
                int c = z.lt.call_info[i].first;
                wsum[c] += z.lt.call_info[i].second;
                bsum[c] += z.lt.call_info[i].second * v;
            }
        }
        for (int c = 0; c < CURFP_OZ_T_COUNT; ++c)
            S->emu_bits_avg[c] = wsum[c] > 0 ? bsum[c] / wsum[c] : 0;
    }
    if (S->emu_bits_max < 0) S->emu_bits_min = S->emu_bits_max = 0;
}

curfpStatus_t oz_opts(curfpHandle_t handle, const curfpOzOpts_t *opts, curfpOzOpts_t *out) {
    if (opts)
        *out = *opts;
    else
        curfpOzOptsDefault(out);
    if (out->mantissa_bits < 0) out->mantissa_bits = handle->oz_mantissa_bits;
    if (out->stats) memset(out->stats, 0, sizeof(*out->stats));
    if (out->diag_mode < CURFP_OZ_DIAG_SYRK_EMU || out->diag_mode > CURFP_OZ_DIAG_RECURSIVE ||
        out->trsm_mode < CURFP_OZ_TRSM_NATIVE || out->trsm_mode > CURFP_OZ_TRSM_FUSED)
        return CURFP_STATUS_INVALID_VALUE;
    return CURFP_STATUS_SUCCESS;
}

void dense_opts(curfpHandle_t handle, int mantissa_bits, curfpOzOpts_t *out) {
    curfpOzOptsDefault(out);
    out->mantissa_bits = mantissa_bits < 0 ? handle->oz_mantissa_bits : mantissa_bits;
    out->workspace_bytes = (size_t)1 << 30;
}

}  // namespace curfp_oz

extern "C" void curfpOzOptsDefault(curfpOzOpts_t *o) {
    if (!o) return;
    memset(o, 0, sizeof(*o));
    o->outer_nb = 4096;
    o->inner_nb = 0; /* auto */
    o->diag_mode = CURFP_OZ_DIAG_SYRK_EMU;
    o->diag_tile = 1024;
    o->trsm_mode = CURFP_OZ_TRSM_INVERSE;
    o->trsm_leaf = 256;
    o->inner_right = 1;
    o->emulate = 1;
    o->eager = 1;
    o->workspace_bytes = 0;
    o->mem_budget_bytes = 0;
    o->gemm_chunk_m = -1;
    o->gemm_chunk_k = -1;
    o->syrk_chunk_k = 4096;
    o->lookahead = 0;
    o->small_n = 0;
    o->mantissa_bits = -1; /* the handle's setting, automatic unless changed */
    o->mantissa_bit_offset = 0;
    o->min_rhs = -1; /* auto */
    o->stats = NULL;
}

// Free the per-handle cache (cuBLASLt handle, workspace, scratch buffers, side stream).
void curfp_oz_cache_free(void *cache) {
    delete (curfp_oz::OzCache *)cache;
}

extern "C" curfpStatus_t curfpOzReleaseCache(curfpHandle_t handle) {
    CURFP_CHECK_HANDLE(handle);
    curfp_oz_cache_free(handle->oz_cache);
    handle->oz_cache = nullptr;
    return CURFP_STATUS_SUCCESS;
}

extern "C" curfpStatus_t curfpOzGetCacheSize(curfpHandle_t handle, size_t *bytes) {
    CURFP_CHECK_HANDLE(handle);
    if (!bytes) return CURFP_STATUS_INVALID_VALUE;
    *bytes = 0;
    if (curfp_oz::OzCache *c = (curfp_oz::OzCache *)handle->oz_cache) {
        if (c->lt.ws) *bytes += c->lt.wsb;
        for (curfp_oz::OzBuf *b : c->bufs())
            *bytes += b->n;
    }
    return CURFP_STATUS_SUCCESS;
}

extern "C" curfpStatus_t curfpOzSetMantissaBits(curfpHandle_t handle, int bits) {
    CURFP_CHECK_HANDLE(handle);
    if (bits < 0) return CURFP_STATUS_INVALID_VALUE;
    handle->oz_mantissa_bits = bits;
    return CURFP_STATUS_SUCCESS;
}

extern "C" curfpStatus_t curfpOzGetMantissaBits(curfpHandle_t handle, int *bits) {
    CURFP_CHECK_HANDLE(handle);
    if (!bits) return CURFP_STATUS_INVALID_VALUE;
    *bits = handle->oz_mantissa_bits;
    return CURFP_STATUS_SUCCESS;
}
