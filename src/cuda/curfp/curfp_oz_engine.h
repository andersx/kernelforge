/*
 * Shared engine of the curfpD*Oz routines: FP64 linear algebra in RFP storage built from
 * large FP64-emulated GEMMs (cuBLASLt, Ozaki-II when cuBLAS >= 13.7 picks it).
 *
 *   View / Layout   strided views of RFP sub-blocks; every transr/uplo/parity becomes the same
 *                   logical lower triangle made of three dense regions
 *   LtGemm          cuBLASLt GEMM with a caller-owned workspace and cached algorithm choices
 *   OzCache         per-handle state kept between calls
 *   OzCore          GEMM (split when it cannot be emulated within the workspace), SYRK,
 *                   tile inverse, out-of-place panel products
 *   OzTri           recursive triangular solve / multiply / inverse on an RFP factor
 *   oz_run          common set-up, clean-up and statistics of one call
 *
 * Diagonal blocks share their storage square with the other RFP triangle, so they are only
 * written through triangle-aware operations. Nothing is unpacked to dense format.
 */
#ifndef CURFP_OZ_ENGINE_H
#define CURFP_OZ_ENGINE_H

#include "cuda/curfp/curfp_internal.h"

#include <cublasLt.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <algorithm>
#include <chrono>
#include <map>
#include <tuple>
#include <vector>

namespace curfp_oz {

// ---------------------------------------------------------------------------
// Views: a logical m x c block of L, stored normally (L(i,j) at p[i + j*ld]) or
// transposed (L(i,j) at p[j + i*ld]).
// ---------------------------------------------------------------------------
struct View {
    double *p;
    long ld;
    int m, c;
    bool t;
    View sub(int i, int j, int mm, int cc) const {
        View v = *this;
        v.p = t ? p + j + (long)i * ld : p + i + (long)j * ld;
        v.m = mm;
        v.c = cc;
        return v;
    }
    View T() const { return View{p, ld, c, m, !t}; }  // the transposed logical block, same storage
};

struct Layout {
    int n, n1;
    View r11, r21, r22;  // whole regions
    // Logical block L(i0:i0+m, j0:j0+c); must lie inside one region (i0 >= j0 side).
    View block(int i0, int j0, int m, int c) const {
        if (j0 >= n1) return r22.sub(i0 - n1, j0 - n1, m, c);
        if (i0 >= n1) return r21.sub(i0 - n1, j0, m, c);
        return r11.sub(i0, j0, m, c);
    }
    // The three regions for an RFP array (same parameter table as curfpDpftrf). For uplo = U the
    // views describe the lower triangle of the same symmetric matrix (or L = U^T for a factor).
    void init(curfpOperation_t transr, curfpFillMode_t uplo, int n_, const double *A);
    // A dense matrix, of which A is the lower triangle: a single region.
    void init_dense(View A) {
        n = n1 = A.c;
        r11 = A;
        r21 = r22 = A.sub(0, 0, 0, 0);
    }
};

// ---------------------------------------------------------------------------
// Small device kernels (curfp_oz_engine.cu). D, L, T are views of diagonal blocks, of which only
// the lower triangle is read or written; S and W are dense column-major scratch.
// ---------------------------------------------------------------------------
void ozk_tri_axpy(
    View D, const double *S, long ldS, double alpha, cudaStream_t s
);                                                                    // D += alpha * S
void ozk_tri_set(View D, const double *S, long ldS, cudaStream_t s);  // D  = S
void ozk_tri_sym_add(
    View D, const double *S, long ldS, double beta, cudaStream_t s
);                                                                   // D  = beta * D + S + S^T
void ozk_tri_to_dense(View L, double *W, long ldW, cudaStream_t s);  // W  = L, zero above
void ozk_sym_to_dense(View T, double *W, long ldW, cudaStream_t s);  // W  = T mirrored
void ozk_dense_to_view(const double *T, long ldT, View X, cudaStream_t s);  // X  = T (rectangular)

// ---------------------------------------------------------------------------
// Error plumbing
// ---------------------------------------------------------------------------
struct OzError {
    curfpStatus_t st;
};
inline void oz_fail(const char *what, int code, int line) {
    if (getenv("CURFP_OZ_DEBUG"))
        fprintf(stderr, "curfp Oz: %s failed (code %d) at line %d\n", what, code, line);
}
#define OZ_CB(x)                                   \
    do {                                           \
        cublasStatus_t s_ = (x);                   \
        if (s_ != CUBLAS_STATUS_SUCCESS) {         \
            oz_fail("cuBLAS", (int)s_, __LINE__);  \
            throw OzError{from_cublas_status(s_)}; \
        }                                          \
    } while (0)
#define OZ_CS(x)                                     \
    do {                                             \
        cusolverStatus_t s_ = (x);                   \
        if (s_ != CUSOLVER_STATUS_SUCCESS) {         \
            oz_fail("cuSOLVER", (int)s_, __LINE__);  \
            throw OzError{from_cusolver_status(s_)}; \
        }                                            \
    } while (0)
#define OZ_CU(x)                                                                \
    do {                                                                        \
        cudaError_t e_ = (x);                                                   \
        if (e_ != cudaSuccess) {                                                \
            oz_fail(cudaGetErrorString(e_), (int)e_, __LINE__);                 \
            throw OzError{                                                      \
                e_ == cudaErrorMemoryAllocation ? CURFP_STATUS_ALLOC_FAILED     \
                                                : CURFP_STATUS_EXECUTION_FAILED \
            };                                                                  \
        }                                                                       \
    } while (0)

// ---------------------------------------------------------------------------
// Profiler: CUDA event pairs per call, resolved at the end.
// ---------------------------------------------------------------------------
struct Prof {
    bool on = false;
    bool emulated = false;
    cudaStream_t s = 0;
    std::vector<std::pair<cudaEvent_t, cudaEvent_t>> ev;
    std::vector<int> cat;
    std::vector<double> evflops;
    std::vector<cudaEvent_t> pool;
    double flops[CURFP_OZ_T_COUNT] = {};
    int calls[CURFP_OZ_T_COUNT] = {};
    int cur = -1;

    cudaEvent_t get() {
        if (!pool.empty()) {
            cudaEvent_t e = pool.back();
            pool.pop_back();
            return e;
        }
        cudaEvent_t e;
        OZ_CU(cudaEventCreate(&e));
        return e;
    }
    cudaStream_t es = 0;  // stream of the open event pair
    void begin(int c, double fl, cudaStream_t st = 0) {
        flops[c] += fl;
        calls[c]++;
        if (!on) return;
        es = st ? st : s;
        cudaEvent_t a = get(), b = get();
        OZ_CU(cudaEventRecord(a, es));
        ev.push_back({a, b});
        cat.push_back(c);
        evflops.push_back(fl);
    }
    void end() {
        if (!on) return;
        OZ_CU(cudaEventRecord(ev.back().second, es));
    }
    void resolve(curfpOzStats_t *st) {
        for (int c = 0; c < CURFP_OZ_T_COUNT; ++c) {
            st->flops[c] = flops[c];
            st->calls[c] = calls[c];
        }
        if (!on) return;
        cudaStreamSynchronize(s);
        for (size_t i = 0; i < ev.size(); ++i) {
            float ms = 0;
            cudaEventElapsedTime(&ms, ev[i].first, ev[i].second);
            st->seconds[cat[i]] += ms * 1e-3;
            bool emu_cat = cat[i] != CURFP_OZ_T_POTRF && cat[i] != CURFP_OZ_T_TRSM &&
                           cat[i] != CURFP_OZ_T_TRTRI && cat[i] != CURFP_OZ_T_AUX;
            if (emulated && emu_cat && evflops[i] >= 4e10 && evflops[i] / (ms * 1e-3) < 1e12)
                st->emu_slow_calls++;
        }
    }
    ~Prof() {
        for (auto &e : ev) {
            cudaEventDestroy(e.first);
            cudaEventDestroy(e.second);
        }
        for (auto e : pool)
            cudaEventDestroy(e);
    }
};

// ---------------------------------------------------------------------------
// cuBLASLt GEMM with explicit workspace (no allocations inside cuBLAS).
// C = alpha * op(A) * op(B) + beta * C
// ---------------------------------------------------------------------------
struct LtGemm {
    cublasLtHandle_t lt = nullptr;
    cublasLtMatmulDesc_t desc[2][2] = {{nullptr, nullptr}, {nullptr, nullptr}};
    cublasLtEmulationDesc_t edesc = nullptr;
    cudaStream_t s = 0;
    void *ws = nullptr;
    size_t wsb = 0;
    bool emulate = true;
    int *d_bits = nullptr;  // profile: one slot per emulated call
    int nbits_cap = 0, nbits = 0;
    int cur_cat = 0;
    std::vector<std::pair<int, double>> call_info;  // (category, flops) per slot
    struct Algo {
        cublasLtMatmulAlgo_t algo;
        size_t ws;
    };
    std::map<std::tuple<int, int, int, int, int, long, long, long>, Algo> cache;

    int cfg_emu = -1, cfg_eager = -1, cfg_bits = -1, cfg_off = 0;
    size_t cache_wsb = 0;
    // Called at the start of every factorization: keeps the handle, descriptors and algorithm
    // cache from earlier calls when the configuration is unchanged.
    void configure(cudaStream_t stream, bool emu, bool eager, size_t wb, int bits, int off) {
        s = stream;
        wsb = wb;
        d_bits = nullptr;
        nbits = 0;
        nbits_cap = 0;
        call_info.clear();
        if (!lt) OZ_CB(cublasLtCreate(&lt));
        if (cfg_emu != (int)emu || cfg_eager != (int)eager || cfg_bits != bits || cfg_off != off) {
            destroy_descs();
            emulate = emu;
            init_descs(eager, bits, off);
            cfg_emu = emu;
            cfg_eager = eager;
            cfg_bits = bits;
            cfg_off = off;
            cache.clear();
        }
        if (cache_wsb != wb) {
            cache.clear();
            cache_wsb = wb;
        }
    }
    // bits > 0: fixed mantissa control with that many bits; bits == 0: dynamic, biased by off
    void init_descs(bool eager, int bits, int off) {
        if (emulate) {
            OZ_CB(cublasLtEmulationDescCreate(&edesc));
            cublasEmulationStrategy_t strat =
                eager ? CUBLAS_EMULATION_STRATEGY_EAGER : CUBLAS_EMULATION_STRATEGY_PERFORMANT;
            OZ_CB(cublasLtEmulationDescSetAttribute(
                edesc,
                CUBLASLT_EMULATION_DESC_STRATEGY,
                &strat,
                sizeof(strat)
            ));
            cudaEmulationMantissaControl ctl = bits > 0 ? CUDA_EMULATION_MANTISSA_CONTROL_FIXED
                                                        : CUDA_EMULATION_MANTISSA_CONTROL_DYNAMIC;
            OZ_CB(cublasLtEmulationDescSetAttribute(
                edesc,
                CUBLASLT_EMULATION_DESC_FIXEDPOINT_MANTISSA_CONTROL,
                &ctl,
                sizeof(ctl)
            ));
            if (bits > 0) {
                int32_t b = bits;
                OZ_CB(cublasLtEmulationDescSetAttribute(
                    edesc,
                    CUBLASLT_EMULATION_DESC_FIXEDPOINT_MAX_MANTISSA_BIT_COUNT,
                    &b,
                    sizeof(b)
                ));
            } else if (off) {
                int32_t o2 = off;
                OZ_CB(cublasLtEmulationDescSetAttribute(
                    edesc,
                    CUBLASLT_EMULATION_DESC_FIXEDPOINT_MANTISSA_BIT_OFFSET,
                    &o2,
                    sizeof(o2)
                ));
            }
        }
        for (int a = 0; a < 2; ++a)
            for (int b = 0; b < 2; ++b) {
                OZ_CB(cublasLtMatmulDescCreate(
                    &desc[a][b],
                    emulate ? CUBLAS_COMPUTE_64F_EMULATED_FIXEDPOINT : CUBLAS_COMPUTE_64F,
                    CUDA_R_64F
                ));
                cublasOperation_t ta = a ? CUBLAS_OP_T : CUBLAS_OP_N,
                                  tb = b ? CUBLAS_OP_T : CUBLAS_OP_N;
                OZ_CB(cublasLtMatmulDescSetAttribute(
                    desc[a][b],
                    CUBLASLT_MATMUL_DESC_TRANSA,
                    &ta,
                    sizeof(ta)
                ));
                OZ_CB(cublasLtMatmulDescSetAttribute(
                    desc[a][b],
                    CUBLASLT_MATMUL_DESC_TRANSB,
                    &tb,
                    sizeof(tb)
                ));
                if (emulate)
                    OZ_CB(cublasLtMatmulDescSetAttribute(
                        desc[a][b],
                        CUBLASLT_MATMUL_DESC_EMULATION_DESCRIPTOR,
                        &edesc,
                        sizeof(edesc)
                    ));
            }
    }
    // Must be called before d_bits is freed: the descriptors outlive the call and would otherwise
    // keep writing bit counts to its address.
    void detach_bits() {
        if (!d_bits) return;
        d_bits = nullptr;
        if (!edesc) return;
        int *none = nullptr;
        bool ok = cublasLtEmulationDescSetAttribute(
                      edesc,
                      CUBLASLT_EMULATION_DESC_FIXEDPOINT_MANTISSA_BIT_COUNT_POINTER,
                      &none,
                      sizeof(none)
                  ) == CUBLAS_STATUS_SUCCESS;
        for (int a = 0; a < 2; ++a)
            for (int b = 0; b < 2; ++b)
                ok = ok && cublasLtMatmulDescSetAttribute(
                               desc[a][b],
                               CUBLASLT_MATMUL_DESC_EMULATION_DESCRIPTOR,
                               &edesc,
                               sizeof(edesc)
                           ) == CUBLAS_STATUS_SUCCESS;
        if (!ok) destroy_descs();  // rebuilt by the next configure()
    }
    void destroy_descs() {
        for (int a = 0; a < 2; ++a)
            for (int b = 0; b < 2; ++b)
                if (desc[a][b]) {
                    cublasLtMatmulDescDestroy(desc[a][b]);
                    desc[a][b] = nullptr;
                }
        if (edesc) {
            cublasLtEmulationDescDestroy(edesc);
            edesc = nullptr;
        }
        cfg_emu = cfg_eager = -1;
    }
    void destroy() {
        destroy_descs();
        if (lt) {
            cublasLtDestroy(lt);
            lt = nullptr;
        }
        cache.clear();
    }
    static void make_layouts(
        bool ta, bool tb, int m, int n, int k, long lda, long ldb, long ldc,
        cublasLtMatrixLayout_t &la, cublasLtMatrixLayout_t &lb, cublasLtMatrixLayout_t &lc
    ) {
        OZ_CB(cublasLtMatrixLayoutCreate(&la, CUDA_R_64F, ta ? k : m, ta ? m : k, lda));
        OZ_CB(cublasLtMatrixLayoutCreate(&lb, CUDA_R_64F, tb ? n : k, tb ? k : n, ldb));
        OZ_CB(cublasLtMatrixLayoutCreate(&lc, CUDA_R_64F, m, n, ldc));
    }
    // Algorithm for this shape (heuristic on first use, cached afterwards)
    const Algo &find(bool ta, bool tb, int m, int n, int k, long lda, long ldb, long ldc) {
        auto key = std::make_tuple((int)ta, (int)tb, m, n, k, lda, ldb, ldc);
        auto it = cache.find(key);
        if (it != cache.end()) return it->second;
        cublasLtMatmulDesc_t d = desc[ta][tb];
        cublasLtMatrixLayout_t la, lb, lc;
        make_layouts(ta, tb, m, n, k, lda, ldb, ldc, la, lb, lc);
        cublasLtMatmulPreference_t pref;
        OZ_CB(cublasLtMatmulPreferenceCreate(&pref));
        OZ_CB(cublasLtMatmulPreferenceSetAttribute(
            pref,
            CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,
            &wsb,
            sizeof(wsb)
        ));
        uint32_t al = 8;  // RFP sub-blocks are only 8-byte aligned
        OZ_CB(cublasLtMatmulPreferenceSetAttribute(
            pref,
            CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_A_BYTES,
            &al,
            sizeof(al)
        ));
        OZ_CB(cublasLtMatmulPreferenceSetAttribute(
            pref,
            CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_B_BYTES,
            &al,
            sizeof(al)
        ));
        OZ_CB(cublasLtMatmulPreferenceSetAttribute(
            pref,
            CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_C_BYTES,
            &al,
            sizeof(al)
        ));
        OZ_CB(cublasLtMatmulPreferenceSetAttribute(
            pref,
            CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_D_BYTES,
            &al,
            sizeof(al)
        ));
        cublasLtMatmulHeuristicResult_t res;
        int nres = 0;
        cublasStatus_t hs =
            cublasLtMatmulAlgoGetHeuristic(lt, d, la, lb, lc, lc, pref, 1, &res, &nres);
        cublasLtMatmulPreferenceDestroy(pref);
        cublasLtMatrixLayoutDestroy(la);
        cublasLtMatrixLayoutDestroy(lb);
        cublasLtMatrixLayoutDestroy(lc);
        if (hs != CUBLAS_STATUS_SUCCESS || nres == 0) {
            if (getenv("CURFP_OZ_DEBUG"))
                fprintf(
                    stderr,
                    "curfp Oz: no cuBLASLt algo (status %d) for ta=%d tb=%d m=%d n=%d k=%d lda=%ld "
                    "ldb=%ld ldc=%ld emu=%d\n",
                    (int)hs,
                    (int)ta,
                    (int)tb,
                    m,
                    n,
                    k,
                    lda,
                    ldb,
                    ldc,
                    (int)emulate
                );
            throw OzError{CURFP_STATUS_EXECUTION_FAILED};
        }
        if (getenv("CURFP_OZ_DEBUG"))
            fprintf(
                stderr,
                "curfp Oz: m=%d n=%d k=%d workspace requested %zu of %zu\n",
                m,
                n,
                k,
                res.workspaceSize,
                wsb
            );
        return cache.emplace(key, Algo{res.algo, res.workspaceSize}).first->second;
    }
    // False when emulation is on but cuBLASLt can only offer a native algorithm for this (large)
    // shape within the workspace: an emulated algorithm always asks for workspace.
    bool fits(bool ta, bool tb, int m, int n, int k, long lda, long ldb, long ldc) {
        if (!emulate || std::min({m, n, k}) < 512 || 2.0 * m * n * k < 2e9) return true;
        return find(ta, tb, m, n, k, lda, ldb, ldc).ws > 0;
    }
    void run(
        bool ta, bool tb, int m, int n, int k, double alpha, const double *A, long lda,
        const double *B, long ldb, double beta, double *C, long ldc
    ) {
        if (m <= 0 || n <= 0) return;
        if (k <= 0) {  // pure scaling; only beta=0 or 1 is used here
            if (beta == 1.0) return;
            throw OzError{CURFP_STATUS_INVALID_VALUE};
        }
        cublasLtMatmulDesc_t d = desc[ta][tb];
        if (emulate && d_bits) {
            int *slot = d_bits + std::min(nbits, nbits_cap - 1);
            nbits++;
            if ((int)call_info.size() < nbits_cap) call_info.push_back({cur_cat, 2.0 * m * n * k});
            OZ_CB(cublasLtEmulationDescSetAttribute(
                edesc,
                CUBLASLT_EMULATION_DESC_FIXEDPOINT_MANTISSA_BIT_COUNT_POINTER,
                &slot,
                sizeof(slot)
            ));
            OZ_CB(cublasLtMatmulDescSetAttribute(
                d,
                CUBLASLT_MATMUL_DESC_EMULATION_DESCRIPTOR,
                &edesc,
                sizeof(edesc)
            ));
        }
        const Algo &al = find(ta, tb, m, n, k, lda, ldb, ldc);
        cublasLtMatrixLayout_t la, lb, lc;
        make_layouts(ta, tb, m, n, k, lda, ldb, ldc, la, lb, lc);
        cublasStatus_t st =
            cublasLtMatmul(lt, d, &alpha, A, la, B, lb, &beta, C, lc, C, lc, &al.algo, ws, wsb, s);
        cublasLtMatrixLayoutDestroy(la);
        cublasLtMatrixLayoutDestroy(lb);
        cublasLtMatrixLayoutDestroy(lc);
        OZ_CB(st);
    }
};

// ---------------------------------------------------------------------------
// State kept in the cuRFP handle between calls: the cuBLASLt handle and its algorithm cache,
// the emulation workspace, scratch buffers, and the look-ahead stream. Setting these up on every
// call cost ~20 ms, which dominated small factorizations. Freed by curfpOzReleaseCache or
// curfpDestroy.
// ---------------------------------------------------------------------------
struct OzBuf {
    void *p = nullptr;
    size_t n = 0;
};
struct OzCache {
    int device = -1;
    LtGemm lt;
    OzBuf diag, invW, tmp, trtri, potrf, dinfo, fuse;
    std::vector<OzBuf *> bufs() { return {&diag, &invW, &tmp, &trtri, &potrf, &dinfo, &fuse}; }
    cudaStream_t side = nullptr;
    cudaEvent_t evA = nullptr, evB = nullptr;
    ~OzCache() {
        cudaDeviceSynchronize();
        lt.destroy();
        if (lt.ws) cudaFreeAsync(lt.ws, 0);
        for (OzBuf *b : bufs())
            if (b->p) cudaFreeAsync(b->p, 0);
        cudaDeviceSynchronize();
        if (evA) cudaEventDestroy(evA);
        if (evB) cudaEventDestroy(evB);
        if (side) cudaStreamDestroy(side);
    }
};
// Grow-only buffer from the stream-ordered allocator
template <class T>
T *ensure(OzBuf &b, size_t bytes, cudaStream_t s) {
    if (b.n < bytes) {
        if (b.p) OZ_CU(cudaFreeAsync(b.p, s));
        b.p = nullptr;
        b.n = 0;
        OZ_CU(cudaMallocAsync(&b.p, bytes, s));
        b.n = bytes;
    }
    return (T *)b.p;
}

// Switch the plain cuBLAS / cuSOLVER routines of a handle to emulated FP64 with the precision and
// strategy of this call. The caller's settings are put back by OzMathGuard.
void set_blas_emulation(cublasHandle_t cb, const curfpOzOpts_t &o);
void set_solver_emulation(cusolverDnHandle_t cs, const curfpOzOpts_t &o);

// ---------------------------------------------------------------------------
// Building blocks shared by all routines
// ---------------------------------------------------------------------------
struct OzCore {
    OzCache &C;
    LtGemm &lt;
    explicit OzCore(OzCache &c) : C(c), lt(c.lt) {}
    curfpOzOpts_t o;
    Layout L;
    cublasHandle_t cb;
    cusolverDnHandle_t cs;
    cudaStream_t s;
    cudaStream_t cs_stream =
        0;  // the cuSOLVER handle's own stream, restored after side-stream calls
    Prof prof;

    // Emulation workspace lives in the device's current mempool, so it can be lent to cuBLAS (v2)
    // emulated SYRK/TRSM, which allocate from that same pool, and taken back afterwards.
    void release_ws() {
        if (lt.ws) {
            OZ_CU(cudaFreeAsync(lt.ws, s));
            lt.ws = nullptr;
        }
    }
    void acquire_ws() {
        if (!lt.ws && lt.wsb) OZ_CU(cudaMallocAsync(&lt.ws, lt.wsb, s));
    }

    double *tmp = nullptr;
    long tmp_rows = 0;  // row-chunk buffer for out-of-place products
    double *diag_scratch = nullptr;
    long diag_ld = 0;  // c x c scratch for diagonal tiles
    std::vector<char> trtri_hws;
    int *dinfo = nullptr;
    int ninfo = 0;  // slot [ninfo] is a scratch slot

    void alloc_tmp(int nb, long max_rows) {  // nb columns x up to 256 MB worth of rows
        tmp_rows =
            std::max<long>(1, std::min<long>(max_rows, std::max<long>(nb, (32l << 20) / nb)));
        tmp = ensure<double>(C.tmp, sizeof(double) * nb * (size_t)tmp_rows, s);
    }
    void alloc_diag(int c) {
        diag_ld = c;
        diag_scratch = ensure<double>(C.diag, sizeof(double) * c * (size_t)c, s);
    }

    // ---- GEMM on views: C(m x c) = alpha * A(m x k) * B(c x k)^T + beta * C -------------------
    // Large emulated GEMMs can be split into balanced chunks (rows <= gemm_chunk_m, inner dim <=
    // gemm_chunk_k), so that each fits a small (1 GiB) workspace instead of running natively.
    static int nchunks(int len, int maxlen) {
        return (maxlen > 0 && len > maxlen) ? (len + maxlen - 1) / maxlen : 1;
    }
    void gemm(View C, View A, View B, double alpha, double beta, int cat) {
        int m = C.m, k = A.c;
        int cm = nchunks(m, o.gemm_chunk_m), ck = nchunks(k, o.gemm_chunk_k);
        if (cm > 1 || ck > 1) {
            for (int a = 0; a < cm; ++a) {
                int r0 = (int)((long)m * a / cm), r1 = (int)((long)m * (a + 1) / cm);
                for (int b = 0; b < ck; ++b) {
                    int k0 = (int)((long)k * b / ck), k1 = (int)((long)k * (b + 1) / ck);
                    gemm1(
                        C.sub(r0, 0, r1 - r0, C.c),
                        A.sub(r0, k0, r1 - r0, k1 - k0),
                        B.sub(0, k0, B.m, k1 - k0),
                        alpha,
                        b ? 1.0 : beta,
                        cat
                    );
                }
            }
            return;
        }
        gemm1(C, A, B, alpha, beta, cat);
    }
    int gemm_splits = 0;
    static int half(int x) {
        int h = ((x / 2 + 255) / 256) * 256;
        return (h > 0 && h < x) ? h : x / 2;
    }
    void gemm1(View C, View A, View B, double alpha, double beta, int cat) {
        int m = C.m, c = C.c, k = A.c;
        if (m <= 0 || c <= 0 || k <= 0) return;
        bool ok = !C.t ? lt.fits(A.t, !B.t, m, c, k, A.ld, B.ld, C.ld)
                       : lt.fits(B.t, !A.t, c, m, k, B.ld, A.ld, C.ld);
        if (!ok) {  // the workspace is too small to emulate this shape: split the largest dimension
                    // and retry
            gemm_splits++;
            if (k >= m && k >= c) {
                int h = half(k);
                gemm1(C, A.sub(0, 0, m, h), B.sub(0, 0, B.m, h), alpha, beta, cat);
                gemm1(C, A.sub(0, h, m, k - h), B.sub(0, h, B.m, k - h), alpha, 1.0, cat);
            } else if (m >= c) {
                int h = half(m);
                gemm1(C.sub(0, 0, h, c), A.sub(0, 0, h, k), B, alpha, beta, cat);
                gemm1(C.sub(h, 0, m - h, c), A.sub(h, 0, m - h, k), B, alpha, beta, cat);
            } else {
                int h = half(c);
                gemm1(C.sub(0, 0, m, h), A, B.sub(0, 0, h, k), alpha, beta, cat);
                gemm1(C.sub(0, h, m, c - h), A, B.sub(h, 0, c - h, k), alpha, beta, cat);
            }
            return;
        }
        prof.begin(cat, 2.0 * m * c * k);
        lt.cur_cat = cat;
        if (!C.t)
            lt.run(A.t, !B.t, m, c, k, alpha, A.p, A.ld, B.p, B.ld, beta, C.p, C.ld);
        else  // C^T = alpha * B * A^T + beta * C^T
            lt.run(B.t, !A.t, c, m, k, alpha, B.p, B.ld, A.p, A.ld, beta, C.p, C.ld);
        prof.end();
    }

    // ---- D (lower) = alpha * A * A^T + beta * D by cublasDsyrk ----------------------------------
    void syrk(View D, View A, double alpha, double beta, bool emu, int cat) {
        const int kmax =
            o.syrk_chunk_k;  // bounds cuBLAS's internal emulation workspace (~1 GB at 4096 x 4096)
        if (emu && kmax > 0 && A.c > kmax) {
            for (int k0 = 0; k0 < A.c; k0 += kmax)
                syrk(
                    D,
                    A.sub(0, k0, A.m, std::min(kmax, A.c - k0)),
                    alpha,
                    k0 ? 1.0 : beta,
                    emu,
                    cat
                );
            return;
        }
        int c = D.c, k = A.c;
        if (emu) release_ws();
        prof.begin(cat, (double)c * c * k);
        cublasMath_t old;
        OZ_CB(cublasGetMathMode(cb, &old));
        if (emu)
            set_blas_emulation(cb, o);
        else
            OZ_CB(cublasSetMathMode(cb, CUBLAS_DEFAULT_MATH));
        cublasStatus_t st = cublasDsyrk(
            cb,
            D.t ? CUBLAS_FILL_MODE_UPPER : CUBLAS_FILL_MODE_LOWER,
            A.t ? CUBLAS_OP_T : CUBLAS_OP_N,
            c,
            k,
            &alpha,
            A.p,
            A.ld,
            &beta,
            D.p,
            D.ld
        );
        cublasSetMathMode(cb, old);
        OZ_CB(st);
        prof.end();
        if (emu) acquire_ws();
    }

    // D (c x c, lower) = alpha * A * A^T + beta * D for any c: off-diagonal halves by GEMM in
    // place, diagonal tiles (<= tile) by DSYRK
    void syrk_rec(View D, View A, double alpha, double beta, int tile, int cat_gemm, int cat_diag) {
        int c = D.c;
        if (c <= 0) return;
        if (c <= tile) {
            syrk(D, A, alpha, beta, o.emulate != 0, cat_diag);
            return;
        }
        int h = half(c);
        View A1 = A.sub(0, 0, h, A.c), A2 = A.sub(h, 0, c - h, A.c);
        syrk_rec(D.sub(0, 0, h, h), A1, alpha, beta, tile, cat_gemm, cat_diag);
        gemm(D.sub(h, 0, c - h, h), A2, A1, alpha, beta, cat_gemm);
        syrk_rec(D.sub(h, h, c - h, c - h), A2, alpha, beta, tile, cat_gemm, cat_diag);
    }

    // ---- triangular pieces ---------------------------------------------------------------------
    // trans = true: X := X * Lp^{-T};  trans = false: X := X * Lp^{-1}   (X is m x c)
    void trsm_native(View X, View Lp, bool emu, bool trans = true) {
        int m = X.m, c = X.c;
        if (m <= 0) return;
        if (emu) release_ws();
        prof.begin(CURFP_OZ_T_TRSM, (double)m * c * c);
        cublasMath_t old;
        OZ_CB(cublasGetMathMode(cb, &old));
        if (emu)
            set_blas_emulation(cb, o);
        else
            OZ_CB(cublasSetMathMode(cb, CUBLAS_DEFAULT_MATH));
        const double one = 1.0;
        cublasStatus_t st;
        cublasFillMode_t fill = Lp.t ? CUBLAS_FILL_MODE_UPPER : CUBLAS_FILL_MODE_LOWER;
        if (!X.t)
            st = cublasDtrsm(
                cb,
                CUBLAS_SIDE_RIGHT,
                fill,
                Lp.t == trans ? CUBLAS_OP_N : CUBLAS_OP_T,
                CUBLAS_DIAG_NON_UNIT,
                m,
                c,
                &one,
                Lp.p,
                Lp.ld,
                X.p,
                X.ld
            );
        else
            st = cublasDtrsm(
                cb,
                CUBLAS_SIDE_LEFT,
                fill,
                Lp.t == trans ? CUBLAS_OP_T : CUBLAS_OP_N,
                CUBLAS_DIAG_NON_UNIT,
                c,
                m,
                &one,
                Lp.p,
                Lp.ld,
                X.p,
                X.ld
            );
        cublasSetMathMode(cb, old);
        OZ_CB(st);
        prof.end();
        if (emu) acquire_ws();
    }
    // W = Lp^{-1} (dense lower, zero upper) by native TRTRI
    void make_inverse_to(
        View Lp, double *W, long ldW, cudaStream_t st = 0, int *info_out = nullptr
    ) {
        if (!st) st = s;
        int c = Lp.c;
        prof.begin(CURFP_OZ_T_AUX, 0, st);
        ozk_tri_to_dense(Lp, W, ldW, st);
        prof.end();
        prof.begin(CURFP_OZ_T_TRTRI, (double)c * c * c / 3.0, st);
        if (st != cs_stream) OZ_CS(cusolverDnSetStream(cs, st));
        size_t dws = 0, hws = 0;
        OZ_CS(cusolverDnXtrtri_bufferSize(
            cs,
            CUBLAS_FILL_MODE_LOWER,
            CUBLAS_DIAG_NON_UNIT,
            c,
            CUDA_R_64F,
            W,
            ldW,
            &dws,
            &hws
        ));
        void *dw = ensure<void>(C.trtri, std::max<size_t>(dws, 8), st);
        if (hws > trtri_hws.size()) trtri_hws.resize(hws);
        cusolverStatus_t e = cusolverDnXtrtri(
            cs,
            CUBLAS_FILL_MODE_LOWER,
            CUBLAS_DIAG_NON_UNIT,
            c,
            CUDA_R_64F,
            W,
            ldW,
            dw,
            dws,
            hws ? trtri_hws.data() : nullptr,
            hws,
            info_out ? info_out : dinfo + ninfo
        );
        if (st != cs_stream) cusolverDnSetStream(cs, cs_stream);
        OZ_CS(e);
        prof.end();
    }
    // X := In * Bm^T where In (m x kk) may contain X's own columns; computed in row chunks via tmp
    void apply_out_of_place(View X, View In, View Bm, int cat, double alpha = 1.0) {
        int m = X.m, c = X.c;
        for (int r0 = 0; r0 < m; r0 += (int)tmp_rows) {
            int r = std::min<int>((int)tmp_rows, m - r0);
            View Xc = X.sub(r0, 0, r, c);
            View T{tmp, r, r, c, false};
            gemm(T, In.sub(r0, 0, r, In.c), Bm, alpha, 0.0, cat);
            prof.begin(CURFP_OZ_T_AUX, 0);
            ozk_dense_to_view(tmp, r, Xc, s);
            prof.end();
        }
    }
};

// ---------------------------------------------------------------------------
// Recursive operations with an n x n lower-triangular RFP matrix. Ranges [i0, i1) start on a tile
// boundary; tiles are nb wide and restart at n1, so every off-diagonal block met by the recursion
// lies in one region. W holds the inverse of every diagonal tile (nb x nb each).
// ---------------------------------------------------------------------------
struct OzTri : OzCore {
    explicit OzTri(OzCache &c) : OzCore(c) {}
    Layout L;
    int nb = 0;
    double *W = nullptr;
    int catg = CURFP_OZ_T_GEMM_OUTER;

    int tiles1() const { return (L.n1 + nb - 1) / nb; }
    int ntiles() const { return tiles1() + (L.n - L.n1 + nb - 1) / nb; }
    int tile_of(int i) const { return i < L.n1 ? i / nb : tiles1() + (i - L.n1) / nb; }
    bool one_tile(int i0, int i1) const { return i1 - i0 <= nb && !(i0 < L.n1 && i1 > L.n1); }
    int split(int i0, int i1) const {
        if (i0 < L.n1 && i1 > L.n1) return L.n1;
        int t = (i1 - i0 + nb - 1) / nb;
        return i0 + ((t + 1) / 2) * nb;
    }
    View winv(int i0, int c) const {
        return View{W + (size_t)tile_of(i0) * nb * nb, nb, c, c, false};
    }
    void alloc_tiles() {
        int nt = ntiles();
        W = ensure<double>(C.invW, sizeof(double) * nt * (size_t)nb * nb, s);
        ninfo = nt;
        dinfo = ensure<int>(C.dinfo, sizeof(int) * (nt + 1), s);
        OZ_CU(cudaMemsetAsync(dinfo, 0, sizeof(int) * (nt + 1), s));
    }
    void invert_tiles() {
        int seg[3] = {0, L.n1, L.n};
        for (int g = 0; g < 2; ++g)
            for (int i0 = seg[g]; i0 < seg[g + 1]; i0 += nb) {
                int c = std::min(nb, seg[g + 1] - i0);
                make_inverse_to(L.block(i0, i0, c, c), winv(i0, c).p, nb, 0, dinfo + tile_of(i0));
            }
    }
    // A zero on the diagonal: the tile inverse reports it
    void check_tiles() {
        if (native_tiles()) return;
        std::vector<int> h(ninfo);
        OZ_CU(cudaMemcpy(h.data(), dinfo, sizeof(int) * ninfo, cudaMemcpyDeviceToHost));
        for (int v : h)
            if (v != 0) throw OzError{CURFP_STATUS_EXECUTION_FAILED};
    }
    bool native_tiles() const {
        return o.trsm_mode == CURFP_OZ_TRSM_NATIVE || o.trsm_mode == CURFP_OZ_TRSM_RECURSIVE;
    }

    // X := L[i0:i1, i0:i1]^{-1} * X     (X has i1 - i0 rows)
    void solve_fwd(int i0, int i1, View X) {
        if (one_tile(i0, i1)) {
            if (native_tiles())
                trsm_native(X.T(), L.block(i0, i0, X.m, X.m), false, true);
            else
                apply_out_of_place(X.T(), X.T(), winv(i0, X.m), CURFP_OZ_T_TRSM_GEMM);
            return;
        }
        int m = split(i0, i1), h = m - i0;
        View X1 = X.sub(0, 0, h, X.c), X2 = X.sub(h, 0, i1 - m, X.c);
        solve_fwd(i0, m, X1);
        gemm(X2, L.block(m, i0, i1 - m, h), X1.T(), -1.0, 1.0, catg);
        solve_fwd(m, i1, X2);
    }
    // X := L[i0:i1, i0:i1]^{-T} * X
    void solve_bwd(int i0, int i1, View X) {
        if (one_tile(i0, i1)) {
            if (native_tiles())
                trsm_native(X.T(), L.block(i0, i0, X.m, X.m), false, false);
            else
                apply_out_of_place(X.T(), X.T(), winv(i0, X.m).T(), CURFP_OZ_T_TRSM_GEMM);
            return;
        }
        int m = split(i0, i1), h = m - i0;
        View X1 = X.sub(0, 0, h, X.c), X2 = X.sub(h, 0, i1 - m, X.c);
        solve_bwd(m, i1, X2);
        gemm(X1, L.block(m, i0, i1 - m, h).T(), X2.T(), -1.0, 1.0, catg);
        solve_bwd(i0, m, X1);
    }
    // With M = L^{-1} already formed below the diagonal tiles and W its diagonal tiles:
    // B := alpha * M[i0:i1, i0:i1] * B
    void trmm_n(int i0, int i1, View B, double alpha) {
        if (one_tile(i0, i1)) {
            apply_out_of_place(B.T(), B.T(), winv(i0, B.m), CURFP_OZ_T_TRSM_GEMM, alpha);
            return;
        }
        int m = split(i0, i1), h = m - i0;
        View B1 = B.sub(0, 0, h, B.c), B2 = B.sub(h, 0, i1 - m, B.c);
        trmm_n(m, i1, B2, alpha);
        gemm(B2, L.block(m, i0, i1 - m, h), B1.T(), alpha, 1.0, catg);
        trmm_n(i0, m, B1, alpha);
    }
    // B := M[i0:i1, i0:i1]^T * B
    void trmm_t(int i0, int i1, View B) {
        if (one_tile(i0, i1)) {
            apply_out_of_place(B.T(), B.T(), winv(i0, B.m).T(), CURFP_OZ_T_TRSM_GEMM);
            return;
        }
        int m = split(i0, i1), h = m - i0;
        View B1 = B.sub(0, 0, h, B.c), B2 = B.sub(h, 0, i1 - m, B.c);
        trmm_t(i0, m, B1);
        gemm(B1, L.block(m, i0, i1 - m, h).T(), B2.T(), 1.0, 1.0, catg);
        trmm_t(m, i1, B2);
    }
};

// ---------------------------------------------------------------------------
// One call: cache, workspace, statistics, and restoring the caller's cuBLAS/cuSOLVER/pool state.
//   setup(z)  allocate scratch with ensure()      work(z)  the computation
//   done(z)   after the stream is synchronized, before the statistics are collected
// ---------------------------------------------------------------------------
curfpStatus_t oz_cache_get(curfpHandle_t handle, OzCache **out);

// Saves and restores the emulation settings of the handle's cuBLAS and cuSOLVER handles (they may
// be set by curfpSetEmulationMode). While active, plain cuBLAS/cuSOLVER calls run in native FP64.
struct OzMathGuard {
    cublasHandle_t cb;
    cusolverDnHandle_t cs;
    cublasMath_t bm;
    cublasEmulationStrategy_t strat;
    cudaEmulationMantissaControl ctl;
    int maxbits = 0, off = 0;
    cusolverMathMode_t sm;
    cudaEmulationStrategy_t sstrat;
    cudaEmulationMantissaControl_t sctl;
    int smaxbits = 0, soff = 0;
    OzMathGuard(cublasHandle_t cb_, cusolverDnHandle_t cs_);
    ~OzMathGuard();
};

void oz_start(OzCore &z, OzCache *cache, int n, size_t scratch, size_t *wsb_out);
void oz_stats(OzCore &z, size_t wsb, size_t scratch);
// Defaults, handle-wide bits, zeroed statistics; INVALID_VALUE for an unknown mode
curfpStatus_t oz_opts(curfpHandle_t handle, const curfpOzOpts_t *opts, curfpOzOpts_t *out);
// Options of the dense routines. They are called many times in a row with different shapes, so the
// workspace has one size; GEMMs too large for it are split.
void dense_opts(curfpHandle_t handle, int mantissa_bits, curfpOzOpts_t *out);

struct OzPool {  // keep lent-out workspace memory in the pool while we run; restore the policy
                 // after
    cudaMemPool_t pool = nullptr;
    uint64_t old = 0;
    bool set = false;
    void raise(int dev);
    ~OzPool() {
        if (set) cudaMemPoolSetAttribute(pool, cudaMemPoolAttrReleaseThreshold, &old);
    }
};

template <class Z, class Setup, class Work, class Done>
curfpStatus_t oz_run(
    curfpHandle_t handle, const curfpOzOpts_t &opts, int n, Setup setup, Work work, Done done
) {
    auto wall0 = std::chrono::steady_clock::now();
    OzCache *cache = nullptr;
    curfpStatus_t st = oz_cache_get(handle, &cache);
    if (st != CURFP_STATUS_SUCCESS) return st;
    Z z(*cache);
    z.o = opts;
    z.cb = handle->cublas;
    z.cs = handle->cusolver;
    CURFP_CHECK_CUBLAS(cublasGetStream(z.cb, &z.s));
    CURFP_CHECK_CUSOLVER(cusolverDnSetStream(z.cs, z.s));
    z.cs_stream = z.s;
    z.prof.on = (opts.stats != NULL);
    z.prof.emulated = (opts.emulate != 0);
    z.prof.s = z.s;
    {
        OzPool pool;
        try {
            OzMathGuard guard(z.cb, z.cs);
            setup(z);
            size_t scratch = 0, wsb = 0;
            for (OzBuf *b : cache->bufs())
                scratch += b->n;
            pool.raise(cache->device);
            oz_start(z, cache, n, scratch, &wsb);
            work(z);
            OZ_CU(cudaStreamSynchronize(z.s));
            done(z);
            if (z.o.stats) oz_stats(z, wsb, scratch);
        } catch (OzError &e) {
            st = e.st;
            // CUDA keeps the error until it is read; the launch check of a later call would report
            // it
            cudaGetLastError();
        }
        cudaStreamSynchronize(cache->side);
        cusolverDnSetStream(z.cs, z.cs_stream);
        if (int *bits = z.lt.d_bits) {
            z.lt.detach_bits();
            cudaFreeAsync(bits, z.s);
        }
        cudaStreamSynchronize(z.s);
        if (st != CURFP_STATUS_SUCCESS) {  // do not keep state from a failed call
            delete cache;
            handle->oz_cache = nullptr;
        }
    }
    cudaStreamSynchronize(z.s);  // releases what the pool kept beyond the caller's threshold
    if (opts.stats)
        opts.stats->total_seconds =
            std::chrono::duration<double>(std::chrono::steady_clock::now() - wall0).count();
    return st;
}

// Break-even number of right-hand sides against the native routine, measured on an RTX 5070 Ti at
// n = 2048 to 16384. Fixed precision (<= 63 bits) is cheaper than automatic, so it pays off
// earlier.
inline int auto_min_rhs(const curfpOzOpts_t &o, int automatic, int fixed) {
    if (o.min_rhs >= 0) return o.min_rhs;
    return (o.mantissa_bits > 0 && o.mantissa_bits <= 63) ? fixed : automatic;
}

// Run the native routine instead, in native FP64, synchronously and with the wall time reported
template <class F>
curfpStatus_t oz_native(curfpHandle_t handle, const curfpOzOpts_t &o, F f) {
    auto wall0 = std::chrono::steady_clock::now();
    cudaStream_t s;
    CURFP_CHECK_CUBLAS(cublasGetStream(handle->cublas, &s));
    CURFP_CHECK_CUSOLVER(cusolverDnSetStream(handle->cusolver, s));
    curfpStatus_t st;
    try {
        OzMathGuard guard(handle->cublas, handle->cusolver);
        st = f();
    } catch (OzError &e) {
        cudaGetLastError();
        return e.st;
    }
    CURFP_CHECK_CUDA(cudaStreamSynchronize(s));
    if (o.stats)
        o.stats->total_seconds =
            std::chrono::duration<double>(std::chrono::steady_clock::now() - wall0).count();
    return st;
}

}  // namespace curfp_oz

#endif
