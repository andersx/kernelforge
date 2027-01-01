// cuda_global_kernels.cu — GPU Gaussian kernel functions for global descriptors.
//
// Implements kernel_full_symm and kernel_full_matvec.
//
// Naming and structure mirror global_kernels.cpp.  Memory layout follows the
// cuBLAS column-major convention: a Python/numpy/torch (N, M) C-contiguous
// array is passed as a (M, N) column-major matrix.
//
// Two public functions in namespace kf:
//
//   kernel_full_symm
//       Builds the symmetric (N*(1+D))² training kernel matrix (both triangles).
//       Analogue of kf::kernel_full_symm on CPU.
//
//   kernel_full_matvec
//       Contracted energy+force prediction using the J^T·α trick.
//       Avoids materialising the full test×train kernel matrix.
//       Analogue of kf::kernel_full_matvec on CPU.

#include "common/rfp_index.hpp"
#include "cuda/curfp/curfp.h"
#include "cuda/kernels/global_kernels.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <mutex>

#include "cuda/common/cuda_check.cuh"
#include "cuda/common/device.cuh"
#include <cublas_v2.h>

// ============================================================================
// Per-device cuRFP handle (lazily initialised, mutex-guarded per device)
// ============================================================================

namespace {

constexpr int kMaxCurfpDevices = 64;
constexpr int kOzMinCublasVersion = 130700;  // cuBLAS 13.7 (CUDA 13.4+)

curfpHandle_t s_curfp[kMaxCurfpDevices] = {};
std::mutex s_curfp_mu[kMaxCurfpDevices];

int current_curfp_device() {
    int dev = 0;
    KF_CUDA_CHECK(cudaGetDevice(&dev));
    TORCH_CHECK(dev >= 0 && dev < kMaxCurfpDevices, "unsupported CUDA device index ", dev);
    return dev;
}

// Caller must hold s_curfp_mu[dev].
curfpHandle_t get_curfp_locked(int dev) {
    if (!s_curfp[dev]) {
        KF_CURFP_CHECK(curfpCreate(&s_curfp[dev]));
    }
    KF_CURFP_CHECK(curfpSetStream(s_curfp[dev], kf::cuda::current_stream()));
    return s_curfp[dev];
}

int get_cublas_version_locked(curfpHandle_t h) {
    int ver = 0;
    KF_CURFP_CHECK(curfpGetCublasVersion(h, &ver));
    return ver;
}

void require_oz_locked(curfpHandle_t h) {
#if !(defined(KF_CURFP_HAS_OZAKI) && KF_CURFP_HAS_OZAKI)
    (void)h;
    TORCH_CHECK(false, "Ozaki-II routines require building kernelforge with CUDA Toolkit >= 13.1");
#else
    const int ver = get_cublas_version_locked(h);
    if (ver < kOzMinCublasVersion) {
        const int major = ver / 10000;
        const int minor = (ver / 100) % 100;
        const int patch = ver % 100;
        TORCH_CHECK(
            false,
            "Ozaki-II routines require cuBLAS >= 13.7 (CUDA 13.4+), but cuBLAS ",
            major,
            ".",
            minor,
            ".",
            patch,
            " is loaded. Install a PyTorch build shipping CUDA >= 13.4 (e.g. cu135)."
        );
    }
#endif
}

// Release PyTorch's cached GPU memory if free VRAM + existing cuRFP Ozaki cache
// is smaller than the workspace + margin required by curfpD*Oz.
void ensure_oz_memory_locked(
    curfpHandle_t h, int N, size_t workspace_bytes, size_t mem_budget_bytes
) {
    constexpr size_t kGiB = static_cast<size_t>(1) << 30;
    const size_t default_ws = (N <= 16384) ? kGiB : (2 * kGiB);
    const size_t want = std::max({workspace_bytes, mem_budget_bytes, default_ws}) + kGiB;
    size_t free_b = 0, total_b = 0, cache_b = 0;
    KF_CUDA_CHECK(cudaMemGetInfo(&free_b, &total_b));
    KF_CURFP_CHECK(curfpOzGetCacheSize(h, &cache_b));
    if (free_b + cache_b < want) {
        c10::cuda::CUDACachingAllocator::emptyCache();
    }
}

void check_oz_status(curfpStatus_t st, const char *fn_name) {
    if (st == CURFP_STATUS_SUCCESS) return;
    if (st == CURFP_STATUS_ALLOC_FAILED) {
        TORCH_CHECK(
            false,
            fn_name,
            ": not enough free GPU memory for the Ozaki-II emulation workspace "
            "(try freeing GPU tensors, calling release_oz_cache(), or setting "
            "workspace_bytes / mem_budget_bytes)"
        );
    }
    TORCH_CHECK(false, fn_name, " failed with cuRFP status ", static_cast<int>(st));
}

}  // namespace

// ============================================================================
// CUDA device kernels (all file-static)
// ============================================================================

// compute_sqnorms_kernel
// norms[i] = ||X[:,i]||²   X is (M, N) col-major.
__global__ static void compute_sqnorms_kernel(const float *X, float *norms, int M, int N) {
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (col >= N) return;
    const float *x = X + (long long)col * M;
    float s = 0.0f;
    for (int i = 0; i < M; i++)
        s += x[i] * x[i];
    norms[col] = s;
}

// add_sym_norms_kernel
// G[a,b] += norms[a] + norms[b]   (symmetric, G is (N,N) col-major)
__global__ static void add_sym_norms_kernel(float *G, const float *norms, int N) {
    int a = blockIdx.x * blockDim.x + threadIdx.x;
    int b = blockIdx.y * blockDim.y + threadIdx.y;
    if (a >= N || b >= N) return;
    G[a + (long long)b * N] += norms[a] + norms[b];
}

// add_asym_norms_kernel
// G[a,b] += norms1[a] + norms2[b]   G is (N1,N2) col-major.
__global__ static void add_asym_norms_kernel(
    float *G, const float *norms1, const float *norms2, int N1, int N2
) {
    int a = blockIdx.x * blockDim.x + threadIdx.x;
    int b = blockIdx.y * blockDim.y + threadIdx.y;
    if (a >= N1 || b >= N2) return;
    G[a + (long long)b * N1] += norms1[a] + norms2[b];
}

// build_C_C4_kernel
// On entry:  G[a,b] = ||x_a - x_b||²
// On exit:   G[a,b]  = K[a,b] / sigma²  (= C)
//            C4[a,b] = K[a,b] / sigma⁴  (= C4)
__global__ static void build_C_C4_kernel(float *G, float *C4, float inv_s2, int N1, int N2) {
    int a = blockIdx.x * blockDim.x + threadIdx.x;
    int b = blockIdx.y * blockDim.y + threadIdx.y;
    if (a >= N1 || b >= N2) return;
    long long idx = a + (long long)b * N1;
    float k = expf(-0.5f * inv_s2 * G[idx]);
    G[idx] = k * inv_s2;
    C4[idx] = k * inv_s2 * inv_s2;
}

// build_C_kernel
// In-place: G[a,b] = exp(-0.5 * inv_s2 * G[a,b]) * inv_s2
__global__ static void build_C_kernel(float *G, float inv_s2, int N1, int N2) {
    int a = blockIdx.x * blockDim.x + threadIdx.x;
    int b = blockIdx.y * blockDim.y + threadIdx.y;
    if (a >= N1 || b >= N2) return;
    long long idx = a + (long long)b * N1;
    G[idx] = expf(-0.5f * inv_s2 * G[idx]) * inv_s2;
}

// extract_U_kernel
// U[g] = V1X2[g, g/D]   (diagonal self-projections, g = a*D+d, a = g/D)
// V1X2 is (ND, N) col-major; U[g] = element at row g, col g/D.
__global__ static void extract_U_kernel(const float *V1X2, float *U, int N, int D) {
    int g = blockIdx.x * blockDim.x + threadIdx.x;
    int ND = N * D;
    if (g >= ND) return;
    int a = g / D;
    U[g] = V1X2[g + (long long)a * ND];
}

// assemble_row_kernel
// Fills one block-row a of K_full (col-major) from precomputed C, C4, G_row, V1X2, U1.
// Launched with (a+1) blocks × min(D*D, 1024) threads per block.
// Stride loop handles D*D > 1024 (e.g. azobenzene: D=72, D*D=5184).
__global__ static void assemble_row_kernel(
    float *K_full,
    const float *G_row,  // row slice of G_batch starting at column a_start
    int G_lda,           // leading dimension of G_batch
    const float *V1X2,   // (ND, N) col-major
    const float *U1,     // (ND,)
    const float *C,      // (N, N) col-major
    const float *C4,     // (N, N) col-major
    float sigma2, int a, int N, int D, long long full_rows
) {
    int b = blockIdx.x;
    int DD = D * D;
    int ND = N * D;

    float c = C[a + (long long)b * N];
    float c4 = C4[a + (long long)b * N];

    /* K_EE[a,b] = K[a,b] */
    if (threadIdx.x == 0) K_full[a + (long long)b * full_rows] = c * sigma2;

    for (int tid = (int)threadIdx.x; tid < DD; tid += (int)blockDim.x) {
        int d1 = tid / D;
        int d2 = tid % D;
        int g1 = a * D + d1;
        int g2 = b * D + d2;

        float p = V1X2[g1 + (long long)b * ND] - U1[g1];
        float q = V1X2[g2 + (long long)a * ND] - U1[g2];

        float g = G_row[d1 + (long long)(b * D + d2) * G_lda];

        /* K_FE[N+g1, b] = C[a,b] * p */
        if (d2 == 0) K_full[(N + g1) + (long long)b * full_rows] = c * p;
        /* K_FE mirror [N+g2, a] — only when a > b */
        if (a > b && d1 == 0) K_full[(N + g2) + (long long)a * full_rows] = c * q;

        /* K_FF lower triangle */
        if (a > b || g1 >= g2)
            K_full[(N + g1) + (long long)(N + g2) * full_rows] = c * g + c4 * p * q;
    }
}

// rfp_index_lower_N
//
// Returns the 1-D index into a TRANSR=N, UPLO=U RFP buffer for element
// A[row, col] where row >= col (lower triangle).  n is the matrix dimension.
//
// Even n (nk = n/2, column stride = n+1):
//   j < nk  →  1 + i + j*(n+1)
//   j >= nk →  (j-nk) + (i-nk)*(n+1)
//
// Odd n (n1 = ceil(n/2), column stride = n):
//   j < n1  →  i + j*n
//   j >= n1 →  n + (j-n1) + (i-n1)*n
// assemble_rfp_row_kernel
//
// Like assemble_row_kernel but writes elements directly into the RFP
// packed buffer (TRANSR=N, UPLO=U) using rfp_index_lower_N.
// Only lower-triangle elements are stored; no mirror step is needed.
// Launched with (a+1) blocks × min(D*D, 1024) threads per block.
// Stride loop handles D*D > 1024 (e.g. azobenzene: D=72, D*D=5184).
__global__ static void assemble_rfp_row_kernel(
    float *K_rfp, const float *G_row, int G_lda, const float *V1X2, const float *U1, const float *C,
    const float *C4, float sigma2, int a, int N, int D, int BIG
) {
    int b = blockIdx.x;
    int DD = D * D;
    int ND = N * D;

    float c = C[a + (long long)b * N];
    float c4 = C4[a + (long long)b * N];

    /* K_EE[a, b]: a >= b always → lower triangle */
    if (threadIdx.x == 0) K_rfp[kf::rfp_index_upper(BIG, b, a)] = c * sigma2;

    for (int tid = (int)threadIdx.x; tid < DD; tid += (int)blockDim.x) {
        int d1 = tid / D;
        int d2 = tid % D;
        int g1 = a * D + d1;
        int g2 = b * D + d2;

        float p = V1X2[g1 + (long long)b * ND] - U1[g1];
        float q = V1X2[g2 + (long long)a * ND] - U1[g2];

        float g = G_row[d1 + (long long)(b * D + d2) * G_lda];

        /* K_FE[N+g1, b]: always lower triangle (N+g1 >= N > b) */
        if (d2 == 0) K_rfp[kf::rfp_index_upper(BIG, b, N + g1)] = c * p;

        /* K_FE[N+g2, a]: lower triangle, only when a > b */
        if (a > b && d1 == 0) K_rfp[kf::rfp_index_upper(BIG, a, N + g2)] = c * q;

        /* K_FF lower triangle: g1 >= g2 */
        if (a > b || g1 >= g2) K_rfp[kf::rfp_index_upper(BIG, N + g2, N + g1)] = c * g + c4 * p * q;
    }
}

// mirror_lower_to_upper_kernel
// For a (N_full × N_full) col-major matrix A, copies A[row,col] (row > col)
// to A[col,row], making A fully symmetric.
__global__ static void mirror_lower_to_upper_kernel(float *A, long long N_full) {
    long long col = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    long long row = (long long)blockIdx.y * blockDim.y + threadIdx.y;
    if (col >= N_full || row >= N_full || row <= col) return;
    A[col + row * N_full] = A[row + col * N_full];
}

// row_dot_kernel
// out[m] = A[m,:] · B[m,:]   (A, B are (N, M) row-major)
__global__ static void row_dot_kernel(float *out, const float *A, const float *B, int N, int M) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= N) return;
    float s = 0.0f;
    for (int k = 0; k < M; k++)
        s += A[(long long)row * M + k] * B[(long long)row * M + k];
    out[row] = s;
}

// build_W_combined_kernel
// W_combined[m*M + k] = alpha_E[m] * X_t[m*M + k] + alpha_desc_F[m*M + k]
// All three arrays are (N_t, M) row-major.
__global__ static void build_W_combined_kernel(
    float *W_combined, const float *X_t, const float *alpha_E, const float *alpha_desc_F, int N_t,
    int M
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N_t * M) return;
    int m = idx / M;
    W_combined[idx] = alpha_E[m] * X_t[idx] + alpha_desc_F[idx];
}

// build_weight_F_kernel
// weight_F[a + b*N_q] = C[a + b*N_q] * inv_s2 * (cross_F[a + b*N_q] - self_cross_F[b])
// All are (N_q, N_t) col-major; self_cross_F is (N_t,).
__global__ static void build_weight_F_kernel(
    float *weight_F, const float *C, const float *cross_F, const float *self_cross_F, float inv_s2,
    int N_q, int N_t
) {
    int a = blockIdx.x * blockDim.x + threadIdx.x;
    int b = blockIdx.y * blockDim.y + threadIdx.y;
    if (a >= N_q || b >= N_t) return;
    long long idx = a + (long long)b * N_q;
    weight_F[idx] = C[idx] * inv_s2 * (cross_F[idx] - self_cross_F[b]);
}

// subtract_scaled_cols_kernel
// G_full[m + a*M] -= combined[a] * X_q[m + a*M]
// G_full and X_q are (M, N_q) col-major; combined is (N_q,).
__global__ static void subtract_scaled_cols_kernel(
    float *G_full, const float *X_q, const float *combined, int M, int N_q
) {
    int m = blockIdx.x * blockDim.x + threadIdx.x;
    int a = blockIdx.y * blockDim.y + threadIdx.y;
    if (m >= M || a >= N_q) return;
    G_full[m + (long long)a * M] -= combined[a] * X_q[m + (long long)a * M];
}

// fused_energy_kernel
// E_pred[a] = sigma2 * (w_E[a] + sum_F[a])
// combined[a] = w_E[a] + sum_F[a]
__global__ static void fused_energy_kernel(
    float *E_pred, float *combined, const float *w_E, const float *sum_F, float sigma2, int N_q
) {
    int a = blockIdx.x * blockDim.x + threadIdx.x;
    if (a >= N_q) return;
    float c = w_E[a] + sum_F[a];
    combined[a] = c;
    E_pred[a] = sigma2 * c;
}

// ============================================================================
// RFP device kernels (fixed convention: TRANSR=N, UPLO=U)
// ============================================================================

// fill_ones_kernel — fills a float device vector with 1.0f
__global__ static void fill_ones_kernel(float *v, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) v[i] = 1.0f;
}

// apply_gaussian_rfp_kernel
//
// In-place: x → exp(-0.5 * inv_s2 * x)
__global__ static void apply_gaussian_rfp_kernel(float *K_rfp, float inv_s2, int nt) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= nt) return;
    K_rfp[i] = expf(-0.5f * inv_s2 * K_rfp[i]);
}

// add_l2_diag_rfp_kernel
// Adds l2 to the N diagonal elements K_rfp[i,i] in the packed RFP buffer.
// Diagonal index formula (TRANSR=N, UPLO=U):
//   Odd  N: i >= n1  →  (i-n2)*N + (i-n1)
//           else     →  i*N + i
//   Even N: i >= nk  →  (i-nk)*(N+2)
//           else     →  i*(N+2) + 1
template <typename T>
__global__ static void add_l2_diag_rfp_kernel(T *K_rfp, T l2, int N) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;

    long arf_idx;
    if (N & 1) {
        int n1 = N - N / 2;
        int n2 = N / 2;
        if (i >= n1)
            arf_idx = (long)(i - n2) * N + (i - n1);
        else
            arf_idx = (long)i * N + i;
    } else {
        int nk = N / 2;
        if (i >= nk)
            arf_idx = (long)(i - nk) * (N + 2);
        else
            arf_idx = (long)i * (N + 2) + 1;
    }
    K_rfp[arf_idx] += l2;
}

// add_l2_diag_rfp_upper_kernel
// TRANSR=N, UPLO=U diagonal indices (matches kf::rfp_index_upper / math.cpp).
template <typename T>
__global__ static void add_l2_diag_rfp_upper_kernel(T *K_rfp, T l2, int N) {
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= N) return;

    const int k = N / 2;
    const int stride = (N % 2 == 0) ? (N + 1) : N;
    long arf_idx;
    if (j >= k)
        arf_idx = (long)(j - k) * stride + j;
    else
        arf_idx = (long)j * stride + (j + k + 1);
    K_rfp[arf_idx] += l2;
}

// ============================================================================
// build_kernel_gpu_symm_lower
//
// Internal helper: fills the lower triangle of K_full (col-major) using
// batched SGEMM + assemble_row_kernel.  No mirror step — caller does that.
// ============================================================================

#define BUILD_BATCH 64

static void build_kernel_gpu_symm_lower(
    const float *d_X, const float *d_dXT, float *d_K_full, float sigma, int N, int M, int D
) {
    long long ND = (long long)N * D;
    long long full_rows = (long long)N * (1 + D);

    float inv_s2 = 1.0f / (sigma * sigma);
    float sigma2 = sigma * sigma;

    float *d_norms, *d_C, *d_C4, *d_V1X2, *d_U1, *d_G_batch;

    kf::cuda::DeviceAlloc d_norms_mem((size_t)N * sizeof(float));
    d_norms = d_norms_mem.as<std::remove_pointer_t<decltype(d_norms)>>();
    kf::cuda::DeviceAlloc d_C_mem((size_t)N * N * sizeof(float));
    d_C = d_C_mem.as<std::remove_pointer_t<decltype(d_C)>>();
    kf::cuda::DeviceAlloc d_C4_mem((size_t)N * N * sizeof(float));
    d_C4 = d_C4_mem.as<std::remove_pointer_t<decltype(d_C4)>>();
    kf::cuda::DeviceAlloc d_V1X2_mem(ND * N * sizeof(float));
    d_V1X2 = d_V1X2_mem.as<std::remove_pointer_t<decltype(d_V1X2)>>();
    kf::cuda::DeviceAlloc d_U1_mem(ND * sizeof(float));
    d_U1 = d_U1_mem.as<std::remove_pointer_t<decltype(d_U1)>>();
    {
        int brows = (N < BUILD_BATCH) ? N : BUILD_BATCH;
        d_G_batch = static_cast<decltype(d_G_batch)>(
            kf::cuda::device_malloc((long long)brows * D * ND * sizeof(float))
        );
    }

    const float one = 1.0f, neg2 = -2.0f, zero = 0.0f;

    /* Phase 1: squared distances → C, C4 */
    compute_sqnorms_kernel<<<(N + 255) / 256, 256, 0, kf::cuda::current_stream()>>>(
        d_X,
        d_norms,
        M,
        N
    );
    KF_CUBLAS_CHECK(cublasSgemm(
        kf::cuda::blas_handle(),
        CUBLAS_OP_T,
        CUBLAS_OP_N,
        N,
        N,
        M,
        &neg2,
        d_X,
        M,
        d_X,
        M,
        &zero,
        d_C,
        N
    ));
    {
        dim3 blk(16, 16);
        dim3 grd((N + 15) / 16, (N + 15) / 16);
        add_sym_norms_kernel<<<grd, blk, 0, kf::cuda::current_stream()>>>(d_C, d_norms, N);
        build_C_C4_kernel<<<grd, blk, 0, kf::cuda::current_stream()>>>(d_C, d_C4, inv_s2, N, N);
    }
    /* Zero K_full */
    kf::cuda::memset_async(d_K_full, 0, full_rows * full_rows * sizeof(float));

    /* Phase 2: V1X2 = dXT^T @ X, then U1 from diagonal */
    KF_CUBLAS_CHECK(cublasSgemm(
        kf::cuda::blas_handle(),
        CUBLAS_OP_T,
        CUBLAS_OP_N,
        (int)ND,
        N,
        M,
        &one,
        d_dXT,
        M,
        d_X,
        M,
        &zero,
        d_V1X2,
        (int)ND
    ));
    extract_U_kernel<<<((int)ND + 255) / 256, 256, 0, kf::cuda::current_stream()>>>(
        d_V1X2,
        d_U1,
        N,
        D
    );
    /* Phase 3: row-batched SGEMM + assemble */
    {
        int brows = (N < BUILD_BATCH) ? N : BUILD_BATCH;
        int DD = D * D;

        for (int a_start = 0; a_start < N; a_start += brows) {
            int a_end = a_start + brows;
            if (a_end > N) a_end = N;
            int n_rows = a_end - a_start;
            int n_cols = a_end * D;

            KF_CUBLAS_CHECK(cublasSgemm(
                kf::cuda::blas_handle(),
                CUBLAS_OP_T,
                CUBLAS_OP_N,
                n_rows * D,
                n_cols,
                M,
                &one,
                d_dXT + (long long)a_start * D * M,
                M,
                d_dXT,
                M,
                &zero,
                d_G_batch,
                n_rows * D
            ));

            for (int a = a_start; a < a_end; a++) {
                assemble_row_kernel<<<
                    a + 1,
                    (DD < 1024 ? DD : 1024),
                    0,
                    kf::cuda::current_stream()>>>(
                    d_K_full,
                    d_G_batch + (long long)(a - a_start) * D,
                    n_rows * D,
                    d_V1X2,
                    d_U1,
                    d_C,
                    d_C4,
                    sigma2,
                    a,
                    N,
                    D,
                    full_rows
                );
                KF_CUDA_LAUNCH_CHECK();
            }
        }
    }
    kf::cuda::device_free(d_G_batch);
}

// ============================================================================
// Public functions in namespace kf
// ============================================================================

namespace kf::cuda::global {

// ---------------------------------------------------------------------------
// kernel_full_symm
// ---------------------------------------------------------------------------
void kernel_full_symm(
    const float *d_X, const float *d_dXT, float *d_K_full, float sigma, int N, int M, int D
) {
    long long full_rows = (long long)N * (1 + D);

    /* Build lower triangle */
    build_kernel_gpu_symm_lower(d_X, d_dXT, d_K_full, sigma, N, M, D);

    /* Mirror lower → upper so K_full is fully symmetric */
    {
        dim3 blk(16, 16);
        dim3 grd(((int)full_rows + 15) / 16, ((int)full_rows + 15) / 16);
        mirror_lower_to_upper_kernel<<<grd, blk, 0, kf::cuda::current_stream()>>>(
            d_K_full,
            full_rows
        );
    }
}

// ---------------------------------------------------------------------------
// kernel_full_matvec
//
// Contracted inference:
//   C[a,b]          = K(x_q[a], x_t[b]) / sigma²
//   alpha_desc_F[b] = Σ_d J_t[b,d,:] * alpha_F[b,d]   (precomputed, (M,N_t) col-major)
//   W_combined[b,:] = alpha_E[b] * x_t[b] + alpha_desc_F[b]
//   self_cross_F[b] = x_t[b] · alpha_desc_F[b]
//   cross_F[a,b]    = x_q[a] · alpha_desc_F[b]
//   weight_F[a,b]   = C[a,b] / sigma² * (cross_F[a,b] - self_cross_F[b])
//   G_full[a]       = Σ_b C[a,b]*W_combined[b] + Σ_b weight_F[a,b]*x_t[b]
//                     - (w_E[a]+sum_F[a]) * x_q[a]
//   E_pred[a]       = sigma² * (w_E[a] + sum_F[a])
//   F_pred[a]       = -(dX_q[a]) @ G_full[a]
// ---------------------------------------------------------------------------
void kernel_full_matvec(
    const float *d_X_q, const float *d_dXT_q, const float *d_X_t, const float *d_alpha_E,
    const float *d_alpha_desc_F, float *d_E_pred, float *d_F_pred, float sigma, int N_q, int N_t,
    int M, int D
) {
    float inv_s2 = 1.0f / (sigma * sigma);
    float sigma2 = sigma * sigma;
    float neg2 = -2.0f;
    const float one = 1.0f, zero = 0.0f;

    /* Allocate all temporaries */
    float *d_norms_q, *d_norms_t, *d_C, *d_cross_F, *d_self_cross_F;
    float *d_weight_F, *d_w_E, *d_sum_F, *d_combined;
    float *d_W_combined, *d_G_full, *d_ones_t;

    kf::cuda::DeviceAlloc d_norms_q_mem((size_t)N_q * sizeof(float));
    d_norms_q = d_norms_q_mem.as<std::remove_pointer_t<decltype(d_norms_q)>>();
    kf::cuda::DeviceAlloc d_norms_t_mem((size_t)N_t * sizeof(float));
    d_norms_t = d_norms_t_mem.as<std::remove_pointer_t<decltype(d_norms_t)>>();
    kf::cuda::DeviceAlloc d_C_mem((long long)N_q * N_t * sizeof(float));
    d_C = d_C_mem.as<std::remove_pointer_t<decltype(d_C)>>();
    kf::cuda::DeviceAlloc d_cross_F_mem((long long)N_q * N_t * sizeof(float));
    d_cross_F = d_cross_F_mem.as<std::remove_pointer_t<decltype(d_cross_F)>>();
    kf::cuda::DeviceAlloc d_self_cross_F_mem((size_t)N_t * sizeof(float));
    d_self_cross_F = d_self_cross_F_mem.as<std::remove_pointer_t<decltype(d_self_cross_F)>>();
    kf::cuda::DeviceAlloc d_weight_F_mem((long long)N_q * N_t * sizeof(float));
    d_weight_F = d_weight_F_mem.as<std::remove_pointer_t<decltype(d_weight_F)>>();
    kf::cuda::DeviceAlloc d_w_E_mem((size_t)N_q * sizeof(float));
    d_w_E = d_w_E_mem.as<std::remove_pointer_t<decltype(d_w_E)>>();
    kf::cuda::DeviceAlloc d_sum_F_mem((size_t)N_q * sizeof(float));
    d_sum_F = d_sum_F_mem.as<std::remove_pointer_t<decltype(d_sum_F)>>();
    kf::cuda::DeviceAlloc d_combined_mem((size_t)N_q * sizeof(float));
    d_combined = d_combined_mem.as<std::remove_pointer_t<decltype(d_combined)>>();
    kf::cuda::DeviceAlloc d_W_combined_mem((long long)N_t * M * sizeof(float));
    d_W_combined = d_W_combined_mem.as<std::remove_pointer_t<decltype(d_W_combined)>>();
    kf::cuda::DeviceAlloc d_G_full_mem((long long)M * N_q * sizeof(float));
    d_G_full = d_G_full_mem.as<std::remove_pointer_t<decltype(d_G_full)>>();
    kf::cuda::DeviceAlloc d_ones_t_mem((size_t)N_t * sizeof(float));
    d_ones_t = d_ones_t_mem.as<std::remove_pointer_t<decltype(d_ones_t)>>();

    fill_ones_kernel<<<(N_t + 255) / 256, 256, 0, kf::cuda::current_stream()>>>(d_ones_t, N_t);
    KF_CUDA_LAUNCH_CHECK();

    /* Phase 1: squared norms */
    compute_sqnorms_kernel<<<(N_q + 255) / 256, 256, 0, kf::cuda::current_stream()>>>(
        d_X_q,
        d_norms_q,
        M,
        N_q
    );
    compute_sqnorms_kernel<<<(N_t + 255) / 256, 256, 0, kf::cuda::current_stream()>>>(
        d_X_t,
        d_norms_t,
        M,
        N_t
    );

    /* Phase 2: build C[N_q, N_t] = K[a,b]/sigma² (col-major) */
    /* C = -2 * X_q^T @ X_t  (CUBLAS: (N_q,N_t) = X_q^T[N_q,M] @ X_t[M,N_t]) */
    KF_CUBLAS_CHECK(cublasSgemm(
        kf::cuda::blas_handle(),
        CUBLAS_OP_T,
        CUBLAS_OP_N,
        N_q,
        N_t,
        M,
        &neg2,
        d_X_q,
        M,
        d_X_t,
        M,
        &zero,
        d_C,
        N_q
    ));
    {
        dim3 blk(16, 16);
        dim3 grd((N_q + 15) / 16, (N_t + 15) / 16);
        add_asym_norms_kernel<<<grd, blk, 0, kf::cuda::current_stream()>>>(
            d_C,
            d_norms_q,
            d_norms_t,
            N_q,
            N_t
        );
        build_C_kernel<<<grd, blk, 0, kf::cuda::current_stream()>>>(d_C, inv_s2, N_q, N_t);
    }
    /* Phase 3: self_cross_F[b] = x_t[b] · alpha_desc_F[b]
     * alpha_desc_F is (M, N_t) col-major = (N_t, M) row-major.
     * X_t same layout.  row_dot_kernel uses (N_t, M) row-major ordering. */
    /* Reinterpret alpha_desc_F (M, N_t) col-major as (N_t, M) row-major for row_dot */
    /* Element [b, k] in (N_t, M) row-major = alpha_desc_F_colmaj[k, b] = alpha_desc_F[k + b*M] */
    /* But alpha_desc_F is stored as (M, N_t) col-major: element [k, b] at k + b*M = same address */
    /* So the raw pointer layout (N_t*M floats) is identical whether read as (N_t,M) row-major
     * or (M,N_t) col-major — the index formula is the same (k + b*M). ✓ */
    /* X_t is (M, N_t) col-major; read as (N_t, M) row-major: element [b,k] at b*M+k = k+b*M. ✓ */
    row_dot_kernel<<<(N_t + 255) / 256, 256, 0, kf::cuda::current_stream()>>>(
        d_self_cross_F,
        d_X_t,
        d_alpha_desc_F,
        N_t,
        M
    );

    /* Phase 4: cross_F[a,b] = x_q[a] · alpha_desc_F[b]
     * cross_F[N_q, N_t] = X_q^T[N_q,M] @ alpha_desc_F[M,N_t]
     * cublasSgemm: (N_q, N_t) = X_q^T @ alpha_desc_F */
    KF_CUBLAS_CHECK(cublasSgemm(
        kf::cuda::blas_handle(),
        CUBLAS_OP_T,
        CUBLAS_OP_N,
        N_q,
        N_t,
        M,
        &one,
        d_X_q,
        M,
        d_alpha_desc_F,
        M,
        &zero,
        d_cross_F,
        N_q
    ));
    /* Phase 5: weight_F[a,b] = C[a,b]/sigma² * (cross_F[a,b] - self_cross_F[b]) */
    {
        dim3 blk(16, 16);
        dim3 grd((N_q + 15) / 16, (N_t + 15) / 16);
        build_weight_F_kernel<<<grd, blk, 0, kf::cuda::current_stream()>>>(
            d_weight_F,
            d_C,
            d_cross_F,
            d_self_cross_F,
            inv_s2,
            N_q,
            N_t
        );
    }

    /* Phase 6: w_E = C @ alpha_E,  sum_F = weight_F @ ones */
    KF_CUBLAS_CHECK(cublasSgemv(
        kf::cuda::blas_handle(),
        CUBLAS_OP_N,
        N_q,
        N_t,
        &one,
        d_C,
        N_q,
        d_alpha_E,
        1,
        &zero,
        d_w_E,
        1
    ));
    KF_CUBLAS_CHECK(cublasSgemv(
        kf::cuda::blas_handle(),
        CUBLAS_OP_N,
        N_q,
        N_t,
        &one,
        d_weight_F,
        N_q,
        d_ones_t,
        1,
        &zero,
        d_sum_F,
        1
    ));
    /* Phase 7: E_pred and combined */
    fused_energy_kernel<<<(N_q + 255) / 256, 256, 0, kf::cuda::current_stream()>>>(
        d_E_pred,
        d_combined,
        d_w_E,
        d_sum_F,
        sigma2,
        N_q
    );

    /* Phase 8: W_combined[b, k] = alpha_E[b] * X_t[b, k] + alpha_desc_F[b, k]
     * All (N_t, M) row-major layout (identical byte-layout as (M, N_t) col-major pointer) */
    {
        int total = N_t * M;
        build_W_combined_kernel<<<(total + 255) / 256, 256, 0, kf::cuda::current_stream()>>>(
            d_W_combined,
            d_X_t,
            d_alpha_E,
            d_alpha_desc_F,
            N_t,
            M
        );
    }

    /* Phase 9: G_full[M, N_q] = W_combined[M, N_t] @ C[N_t, N_q]^T (col-major)
     * G_full[k, a] = Σ_b W_combined[k, b] * C[a, b] ✓ */
    KF_CUBLAS_CHECK(cublasSgemm(
        kf::cuda::blas_handle(),
        CUBLAS_OP_N,
        CUBLAS_OP_T,
        M,
        N_q,
        N_t,
        &one,
        d_W_combined,
        M,
        d_C,
        N_q,
        &zero,
        d_G_full,
        M
    ));

    /* G_full += X_t[M, N_t] @ weight_F[N_q, N_t]^T */
    KF_CUBLAS_CHECK(cublasSgemm(
        kf::cuda::blas_handle(),
        CUBLAS_OP_N,
        CUBLAS_OP_T,
        M,
        N_q,
        N_t,
        &one,
        d_X_t,
        M,
        d_weight_F,
        N_q,
        &one,
        d_G_full,
        M
    ));
    /* G_full[:,a] -= combined[a] * X_q[:,a] */
    {
        dim3 blk(16, 16);
        dim3 grd((M + 15) / 16, (N_q + 15) / 16);
        subtract_scaled_cols_kernel<<<grd, blk, 0, kf::cuda::current_stream()>>>(
            d_G_full,
            d_X_q,
            d_combined,
            M,
            N_q
        );
    }
    /* Phase 10: F_pred[a] = dX_q[a] @ G_full[a]  (batched SGEMV). Like the CPU
     * kernel_full_matvec this is the kernel_full product (+dk/dR blocks); the model
     * turns it into physical forces.
     * dXT_q is (M, N_q*D) col-major → batch a at offset a*D*M, each (M,D) col-major, lda=M
     * G_full is (M, N_q) col-major → column a at a*M, stride M between batches
     * F_pred is (N_q*D) = (N_q, D) row-major → batch a at a*D, stride D */
    KF_CUBLAS_CHECK(cublasSgemvStridedBatched(
        kf::cuda::blas_handle(),
        CUBLAS_OP_T,
        M,
        D,
        &one,
        d_dXT_q,
        M,
        (long long)M * D,
        d_G_full,
        1,
        (long long)M,
        &zero,
        d_F_pred,
        1,
        (long long)D,
        N_q
    ));
    /* Cleanup */
}

// ---------------------------------------------------------------------------
// kernel_symm_rfp
//
// Build the energy-only (N×N) Gaussian kernel matrix in RFP packed format.
//
// Convention fixed to TRANSR=N, UPLO=U throughout.  The caller must pass d_K_rfp pointing to
// N*(N+1)/2 floats of device memory.
//
// Parameters (device pointers, cuBLAS col-major):
//   d_X    : (M, N) col-major — descriptor columns
//   d_K_rfp: (N*(N+1)/2,) — output RFP buffer (col-major, TRANSR=N, UPLO=U)
//   sigma  : Gaussian length-scale
//   N, M   : dimensions
// ---------------------------------------------------------------------------
void kernel_symm_rfp(const float *d_X, float *d_K_rfp, float sigma, int N, int M) {
    const int dev = current_curfp_device();
    std::lock_guard<std::mutex> lock(s_curfp_mu[dev]);
    curfpHandle_t h = get_curfp_locked(dev);

    float inv_s2 = 1.0f / (sigma * sigma);
    float neg2 = -2.0f;
    float zero = 0.0f;
    int nt = N * (N + 1) / 2;

    /* Allocate squared norms and a ones vector (freed after Phase 4 sync) */
    float *d_norms, *d_ones;
    kf::cuda::DeviceAlloc d_norms_mem((size_t)N * sizeof(float));
    d_norms = d_norms_mem.as<std::remove_pointer_t<decltype(d_norms)>>();
    kf::cuda::DeviceAlloc d_ones_mem((size_t)N * sizeof(float));
    d_ones = d_ones_mem.as<std::remove_pointer_t<decltype(d_ones)>>();

    /* Phase 1: d_norms[i] = ||X[:,i]||² */
    compute_sqnorms_kernel<<<(N + 255) / 256, 256, 0, kf::cuda::current_stream()>>>(
        d_X,
        d_norms,
        M,
        N
    );

    /* Phase 1b: fill d_ones with 1.0f (can overlap with sqnorms) */
    fill_ones_kernel<<<(N + 255) / 256, 256, 0, kf::cuda::current_stream()>>>(d_ones, N);

    /* Phase 2: d_K_rfp = -2 * X^T * X  (in RFP, TRANSR=N, UPLO=U, trans=T) */
    KF_CURFP_CHECK(curfpSsfrk(
        h,
        CURFP_OP_N,            /* transr = N */
        CURFP_FILL_MODE_UPPER, /* uplo   = U */
        CURFP_OP_T,            /* trans  = T: C = alpha * A^T * A + beta * C */
        N,
        M,
        &neg2,
        d_X,
        M, /* alpha=-2, A=(M,N) col-major, lda=M */
        &zero,
        d_K_rfp
    )); /* beta=0 */

    /* Phase 3: d_K_rfp[i,j] += norms[i] + norms[j]  (TRANSR=N, UPLO=U)
     * curfpSsfr2 computes C := alpha*x*y^T + alpha*y*x^T + C.
     * With x=d_norms, y=d_ones, alpha=1: C[i,j] += norms[i] + norms[j]. */
    {
        float one = 1.0f;
        KF_CURFP_CHECK(curfpSsfr2(
            h,
            CURFP_OP_N,            /* transr = N */
            CURFP_FILL_MODE_UPPER, /* uplo   = U */
            N,
            &one,
            d_norms,
            1,
            d_ones,
            1,
            d_K_rfp
        ));
    }

    /* Phase 4: d_K_rfp[i] = exp(-0.5 * inv_s2 * d_K_rfp[i]) */
    apply_gaussian_rfp_kernel<<<(nt + 255) / 256, 256, 0, kf::cuda::current_stream()>>>(
        d_K_rfp,
        inv_s2,
        nt
    );
}

// ---------------------------------------------------------------------------
// rfp_potrf
//
// Adds l2 to the diagonal of the RFP matrix (regularisation), then performs
// Cholesky factorisation in-place.
//
// Convention: TRANSR=N; uplo_upper selects UPLO=U vs UPLO=L.
// On exit d_K_rfp contains the Cholesky factor in the same RFP packing.
// *info: 0 = success, >0 = leading minor of order *info is not positive definite.
// ---------------------------------------------------------------------------
void rfp_potrf(float *d_K_rfp, int N, float l2, int *info, bool uplo_upper) {
    const int dev = current_curfp_device();
    std::lock_guard<std::mutex> lock(s_curfp_mu[dev]);
    curfpHandle_t h = get_curfp_locked(dev);

    /* Add l2 to diagonal */
    if (l2 != 0.0f && N > 0) {
        if (uplo_upper)
            add_l2_diag_rfp_upper_kernel<float>
                <<<(N + 255) / 256, 256, 0, kf::cuda::current_stream()>>>(d_K_rfp, l2, N);
        else
            add_l2_diag_rfp_kernel<float>
                <<<(N + 255) / 256, 256, 0, kf::cuda::current_stream()>>>(d_K_rfp, l2, N);
        KF_CUDA_LAUNCH_CHECK();
    }

    const curfpFillMode_t uplo = uplo_upper ? CURFP_FILL_MODE_UPPER : CURFP_FILL_MODE_LOWER;

    /* Cholesky factorisation in-place */
    KF_CURFP_CHECK(curfpSpftrf(
        h,
        CURFP_OP_N, /* transr = N */
        uplo,
        N,
        d_K_rfp,
        info
    ));
}

void rfp_potrf(double *d_K_rfp, int N, double l2, int *info, bool uplo_upper) {
    const int dev = current_curfp_device();
    std::lock_guard<std::mutex> lock(s_curfp_mu[dev]);
    curfpHandle_t h = get_curfp_locked(dev);

    if (l2 != 0.0 && N > 0) {
        if (uplo_upper)
            add_l2_diag_rfp_upper_kernel<double>
                <<<(N + 255) / 256, 256, 0, kf::cuda::current_stream()>>>(d_K_rfp, l2, N);
        else
            add_l2_diag_rfp_kernel<double>
                <<<(N + 255) / 256, 256, 0, kf::cuda::current_stream()>>>(d_K_rfp, l2, N);
        KF_CUDA_LAUNCH_CHECK();
    }

    const curfpFillMode_t uplo = uplo_upper ? CURFP_FILL_MODE_UPPER : CURFP_FILL_MODE_LOWER;

    KF_CURFP_CHECK(curfpDpftrf(
        h,
        CURFP_OP_N, /* transr = N */
        uplo,
        N,
        d_K_rfp,
        info
    ));
}

// ---------------------------------------------------------------------------
// rfp_potrf_oz
// ---------------------------------------------------------------------------
void rfp_potrf_oz(
    double *d_K_rfp, int N, double l2, int *info, bool uplo_upper, int mantissa_bits,
    size_t workspace_bytes, size_t mem_budget_bytes
) {
    const int dev = current_curfp_device();
    std::lock_guard<std::mutex> lock(s_curfp_mu[dev]);
    curfpHandle_t h = get_curfp_locked(dev);
    require_oz_locked(h);

    if (l2 != 0.0 && N > 0) {
        if (uplo_upper)
            add_l2_diag_rfp_upper_kernel<double>
                <<<(N + 255) / 256, 256, 0, kf::cuda::current_stream()>>>(d_K_rfp, l2, N);
        else
            add_l2_diag_rfp_kernel<double>
                <<<(N + 255) / 256, 256, 0, kf::cuda::current_stream()>>>(d_K_rfp, l2, N);
        KF_CUDA_LAUNCH_CHECK();
    }

    ensure_oz_memory_locked(h, N, workspace_bytes, mem_budget_bytes);

    curfpOzOpts_t opts;
    curfpOzOptsDefault(&opts);
    opts.mantissa_bits = mantissa_bits;
    opts.workspace_bytes = workspace_bytes;
    opts.mem_budget_bytes = mem_budget_bytes;

    const curfpFillMode_t uplo = uplo_upper ? CURFP_FILL_MODE_UPPER : CURFP_FILL_MODE_LOWER;
    check_oz_status(curfpDpftrfOz(h, CURFP_OP_N, uplo, N, d_K_rfp, info, &opts), "rfp_potrf_oz");
}

// ---------------------------------------------------------------------------
// rfp_potrs
//
// Triangular solve using the Cholesky factor produced by rfp_potrf.
// UPLO=L: (L * L^T) * X = B; UPLO=U: (U^T * U) * X = B.
// Overwrites d_B with the solution.
//
// d_B  : (N, nrhs) col-major device pointer, leading dimension N.
// Convention: TRANSR=N; uplo_upper must match rfp_potrf.
// ---------------------------------------------------------------------------
void rfp_potrs(const float *d_L_rfp, float *d_B, int N, int nrhs, bool uplo_upper) {
    const int dev = current_curfp_device();
    std::lock_guard<std::mutex> lock(s_curfp_mu[dev]);
    curfpHandle_t h = get_curfp_locked(dev);
    const curfpFillMode_t uplo = uplo_upper ? CURFP_FILL_MODE_UPPER : CURFP_FILL_MODE_LOWER;
    KF_CURFP_CHECK(curfpSpftrs(
        h,
        CURFP_OP_N, /* transr = N */
        uplo,
        N,
        nrhs,
        d_L_rfp,
        d_B,
        N
    ));
}

void rfp_potrs(const double *d_L_rfp, double *d_B, int N, int nrhs, bool uplo_upper) {
    const int dev = current_curfp_device();
    std::lock_guard<std::mutex> lock(s_curfp_mu[dev]);
    curfpHandle_t h = get_curfp_locked(dev);
    const curfpFillMode_t uplo = uplo_upper ? CURFP_FILL_MODE_UPPER : CURFP_FILL_MODE_LOWER;
    KF_CURFP_CHECK(curfpDpftrs(
        h,
        CURFP_OP_N, /* transr = N */
        uplo,
        N,
        nrhs,
        d_L_rfp,
        d_B,
        N
    ));
}

// ---------------------------------------------------------------------------
// rfp_potrs_oz
// ---------------------------------------------------------------------------
void rfp_potrs_oz(
    const double *d_L_rfp, double *d_B, int N, int nrhs, bool uplo_upper, int min_rhs,
    int mantissa_bits, size_t workspace_bytes, size_t mem_budget_bytes
) {
    const int dev = current_curfp_device();
    std::lock_guard<std::mutex> lock(s_curfp_mu[dev]);
    curfpHandle_t h = get_curfp_locked(dev);
    require_oz_locked(h);

    const int eff_min_rhs = (min_rhs >= 0) ? min_rhs : 48;
    if (nrhs >= eff_min_rhs) {
        ensure_oz_memory_locked(h, N, workspace_bytes, mem_budget_bytes);
    }

    curfpOzOpts_t opts;
    curfpOzOptsDefault(&opts);
    opts.min_rhs = min_rhs;
    opts.mantissa_bits = mantissa_bits;
    opts.workspace_bytes = workspace_bytes;
    opts.mem_budget_bytes = mem_budget_bytes;

    const curfpFillMode_t uplo = uplo_upper ? CURFP_FILL_MODE_UPPER : CURFP_FILL_MODE_LOWER;
    check_oz_status(
        curfpDpftrsOz(h, CURFP_OP_N, uplo, N, nrhs, d_L_rfp, d_B, N, &opts),
        "rfp_potrs_oz"
    );
}

// ---------------------------------------------------------------------------
// Dense Ozaki-II routines
// ---------------------------------------------------------------------------
namespace {

// Run f(handle) with the cuRFP handle of the current device and room for its workspace.
template <class F>
void with_oz_handle(const char *name, F f) {
    const int dev = current_curfp_device();
    std::lock_guard<std::mutex> lock(s_curfp_mu[dev]);
    curfpHandle_t h = get_curfp_locked(dev);
    require_oz_locked(h);
    ensure_oz_memory_locked(h, 0, 0, 0);
    check_oz_status(f(h), name);
}

}  // namespace

void oz_gemm(
    const curfp_oz::Dense &C, const curfp_oz::Dense &A, const curfp_oz::Dense &B, double alpha,
    double beta, int mantissa_bits
) {
    with_oz_handle("oz_gemm", [&](curfpHandle_t h) {
        return curfp_oz::dense_gemm(h, C, A, B, alpha, beta, mantissa_bits);
    });
}

void oz_syrk(
    const curfp_oz::Dense &C, const curfp_oz::Dense &A, double alpha, double beta, int mantissa_bits
) {
    with_oz_handle("oz_syrk", [&](curfpHandle_t h) {
        return curfp_oz::dense_syrk(h, C, A, alpha, beta, mantissa_bits);
    });
}

void oz_trsm(const curfp_oz::Dense &L, const curfp_oz::Dense &X, bool trans, int mantissa_bits) {
    with_oz_handle("oz_trsm", [&](curfpHandle_t h) {
        return curfp_oz::dense_trsm(h, L, X, trans, mantissa_bits);
    });
}

void oz_potrf(const curfp_oz::Dense &A, int *info, int mantissa_bits) {
    with_oz_handle("oz_potrf", [&](curfpHandle_t h) {
        return curfp_oz::dense_potrf(h, A, info, mantissa_bits);
    });
}

// ---------------------------------------------------------------------------
// Ozaki-II capability, precision and cache helpers
// ---------------------------------------------------------------------------
int cublas_version() {
    const int dev = current_curfp_device();
    std::lock_guard<std::mutex> lock(s_curfp_mu[dev]);
    curfpHandle_t h = get_curfp_locked(dev);
    return get_cublas_version_locked(h);
}

bool oz_available() {
#if defined(KF_CURFP_HAS_OZAKI) && KF_CURFP_HAS_OZAKI
    return cublas_version() >= kOzMinCublasVersion;
#else
    return false;
#endif
}

void set_oz_mantissa_bits(int bits) {
    TORCH_CHECK_VALUE(bits >= 0, "bits must be >= 0, got ", bits);
    const int dev = current_curfp_device();
    std::lock_guard<std::mutex> lock(s_curfp_mu[dev]);
    curfpHandle_t h = get_curfp_locked(dev);
    KF_CURFP_CHECK(curfpOzSetMantissaBits(h, bits));
}

int get_oz_mantissa_bits() {
    const int dev = current_curfp_device();
    std::lock_guard<std::mutex> lock(s_curfp_mu[dev]);
    curfpHandle_t h = get_curfp_locked(dev);
    int bits = 0;
    KF_CURFP_CHECK(curfpOzGetMantissaBits(h, &bits));
    return bits;
}

void release_oz_cache() {
    const int dev = current_curfp_device();
    std::lock_guard<std::mutex> lock(s_curfp_mu[dev]);
    if (s_curfp[dev]) {
        KF_CURFP_CHECK(curfpOzReleaseCache(s_curfp[dev]));
    }
}

// ---------------------------------------------------------------------------
// kernel_full_symm_rfp
//
// Build the symmetric energy+force kernel matrix K_full for training,
// stored directly in RFP packed format (TRANSR=N, UPLO=U).
//
// No dense BIG×BIG intermediate is allocated; assemble_rfp_row_kernel
// writes each lower-triangle element exactly once via rfp_index_lower_N.
// No mirror step is needed.
//
// Parameters (device pointers, cuBLAS col-major):
//   d_X      : (M, N)    — descriptor columns
//   d_dXT    : (M, N*D)  — Jacobian columns (dX[a,d,:] is column a*D+d)
//   d_K_rfp  : (BIG*(BIG+1)/2,) — output RFP buffer, BIG = N*(1+D)
//   sigma, N, M, D: dimensions
// ---------------------------------------------------------------------------
void kernel_full_symm_rfp(
    const float *d_X, const float *d_dXT, float *d_K_rfp, float sigma, int N, int M, int D
) {
    long long ND = (long long)N * D;
    int BIG = N * (1 + D);

    float inv_s2 = 1.0f / (sigma * sigma);
    float sigma2 = sigma * sigma;

    float *d_norms, *d_C, *d_C4, *d_V1X2, *d_U1, *d_G_batch;

    kf::cuda::DeviceAlloc d_norms_mem((size_t)N * sizeof(float));
    d_norms = d_norms_mem.as<std::remove_pointer_t<decltype(d_norms)>>();
    kf::cuda::DeviceAlloc d_C_mem((size_t)N * N * sizeof(float));
    d_C = d_C_mem.as<std::remove_pointer_t<decltype(d_C)>>();
    kf::cuda::DeviceAlloc d_C4_mem((size_t)N * N * sizeof(float));
    d_C4 = d_C4_mem.as<std::remove_pointer_t<decltype(d_C4)>>();
    kf::cuda::DeviceAlloc d_V1X2_mem(ND * N * sizeof(float));
    d_V1X2 = d_V1X2_mem.as<std::remove_pointer_t<decltype(d_V1X2)>>();
    kf::cuda::DeviceAlloc d_U1_mem(ND * sizeof(float));
    d_U1 = d_U1_mem.as<std::remove_pointer_t<decltype(d_U1)>>();
    {
        int brows = (N < BUILD_BATCH) ? N : BUILD_BATCH;
        d_G_batch = static_cast<decltype(d_G_batch)>(
            kf::cuda::device_malloc((long long)brows * D * ND * sizeof(float))
        );
    }

    const float one = 1.0f, neg2 = -2.0f, zero = 0.0f;

    /* Phase 1: squared distances → C, C4 */
    compute_sqnorms_kernel<<<(N + 255) / 256, 256, 0, kf::cuda::current_stream()>>>(
        d_X,
        d_norms,
        M,
        N
    );
    KF_CUBLAS_CHECK(cublasSgemm(
        kf::cuda::blas_handle(),
        CUBLAS_OP_T,
        CUBLAS_OP_N,
        N,
        N,
        M,
        &neg2,
        d_X,
        M,
        d_X,
        M,
        &zero,
        d_C,
        N
    ));
    {
        dim3 blk(16, 16);
        dim3 grd((N + 15) / 16, (N + 15) / 16);
        add_sym_norms_kernel<<<grd, blk, 0, kf::cuda::current_stream()>>>(d_C, d_norms, N);
        build_C_C4_kernel<<<grd, blk, 0, kf::cuda::current_stream()>>>(d_C, d_C4, inv_s2, N, N);
    }
    /* Phase 2: V1X2 = dXT^T @ X, then U1 from diagonal */
    KF_CUBLAS_CHECK(cublasSgemm(
        kf::cuda::blas_handle(),
        CUBLAS_OP_T,
        CUBLAS_OP_N,
        (int)ND,
        N,
        M,
        &one,
        d_dXT,
        M,
        d_X,
        M,
        &zero,
        d_V1X2,
        (int)ND
    ));
    extract_U_kernel<<<((int)ND + 255) / 256, 256, 0, kf::cuda::current_stream()>>>(
        d_V1X2,
        d_U1,
        N,
        D
    );
    /* Phase 3: row-batched SGEMM + scatter into RFP buffer */
    {
        int brows = (N < BUILD_BATCH) ? N : BUILD_BATCH;
        int DD = D * D;

        for (int a_start = 0; a_start < N; a_start += brows) {
            int a_end = a_start + brows;
            if (a_end > N) a_end = N;
            int n_rows = a_end - a_start;
            int n_cols = a_end * D;

            KF_CUBLAS_CHECK(cublasSgemm(
                kf::cuda::blas_handle(),
                CUBLAS_OP_T,
                CUBLAS_OP_N,
                n_rows * D,
                n_cols,
                M,
                &one,
                d_dXT + (long long)a_start * D * M,
                M,
                d_dXT,
                M,
                &zero,
                d_G_batch,
                n_rows * D
            ));

            for (int a = a_start; a < a_end; a++) {
                assemble_rfp_row_kernel<<<
                    a + 1,
                    (DD < 1024 ? DD : 1024),
                    0,
                    kf::cuda::current_stream()>>>(
                    d_K_rfp,
                    d_G_batch + (long long)(a - a_start) * D,
                    n_rows * D,
                    d_V1X2,
                    d_U1,
                    d_C,
                    d_C4,
                    sigma2,
                    a,
                    N,
                    D,
                    BIG
                );
                KF_CUDA_LAUNCH_CHECK();
            }
        }
    }
    kf::cuda::device_free(d_G_batch);
}

}  // namespace kf::cuda::global
