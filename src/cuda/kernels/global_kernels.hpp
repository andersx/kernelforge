// cuda_global_kernels.hpp — CUDA Gaussian kernel functions for global descriptors.
//
// Mirrors the CPU interface in global_kernels.hpp but operates entirely on GPU
// memory.  Callers must allocate device buffers; these functions do not manage
// host-device transfers.
//
// Naming follows global_kernels.hpp:
//   kernel_full_symm  — symmetric K_full for training
//   kernel_full_matvec — contracted inference (J^T·α trick)
//
// Memory layout convention (cuBLAS column-major throughout):
//   A numpy/torch (N, M) C-contiguous array has the same byte layout as a
//   cuBLAS column-major (M, N) matrix.  All d_* device pointers below follow
//   this convention: sizes are stated in the cuBLAS (rows, cols) sense.
#pragma once

#include "cuda/curfp/curfp_dense_oz.h"

#include <cstddef>

namespace kf::cuda::global {

// ---------------------------------------------------------------------------
// kernel_full_symm
//
// Build the symmetric energy+force kernel matrix K_full for training.
// Fills both triangles (lower via assemble_row_kernel, upper mirrored).
//
// Parameters (device pointers, cuBLAS col-major):
//   d_X    : (M, N) — descriptor columns
//   d_dXT  : (M, N*D) — Jacobian columns (dX[a,d,:] is column a*D+d)
//   d_K_full: (full, full) output, full = N*(1+D)
//   sigma  : Gaussian length-scale
//   N, M, D: dimensions
// ---------------------------------------------------------------------------
void kernel_full_symm(
    const float *d_X, const float *d_dXT, float *d_K_full, float sigma, int N, int M, int D
);

// ---------------------------------------------------------------------------
// kernel_full_matvec
//
// Contracted inference pass: compute E and F predictions without ever
// materialising the full test-train kernel matrix.  Uses the J^T·α trick:
//   alpha_desc_F[m, :] = Σ_d J_train[m,d,:] * alpha_F[m,d]   (precomputed)
//
// Parameters (device pointers, cuBLAS col-major):
//   d_X_q         : (M, N_q)   — query descriptors
//   d_dXT_q       : (M, N_q*D) — query Jacobian columns
//   d_X_t         : (M, N_t)   — training descriptors
//   d_alpha_E     : (N_t,)     — energy dual coefficients
//   d_alpha_desc_F: (M, N_t)   — contracted force weights (= J_t^T @ alpha_F)
//   d_E_pred      : (N_q,)     — energy predictions (output)
//   d_F_pred      : (N_q*D,)   — force predictions (N_q, D) row-major (output)
//   sigma, N_q, N_t, M, D: dimensions
// ---------------------------------------------------------------------------
void kernel_full_matvec(
    const float *d_X_q, const float *d_dXT_q, const float *d_X_t, const float *d_alpha_E,
    const float *d_alpha_desc_F, float *d_E_pred, float *d_F_pred, float sigma, int N_q, int N_t,
    int M, int D
);

// ---------------------------------------------------------------------------
// kernel_full_symm_rfp
//
// Build the symmetric energy+force kernel matrix K_full for training,
// stored directly in RFP packed format (TRANSR=N, UPLO=U).
// No dense BIG×BIG intermediate — each lower-triangle element is written
// once via rfp_index_lower_N; no mirror step needed.
//
// Parameters (device pointers, cuBLAS col-major):
//   d_X      : (M, N)              — descriptor columns
//   d_dXT    : (M, N*D)            — Jacobian columns
//   d_K_rfp  : (BIG*(BIG+1)/2,)   — output RFP buffer, BIG = N*(1+D)
//   sigma, N, M, D: dimensions
// ---------------------------------------------------------------------------
void kernel_full_symm_rfp(
    const float *d_X, const float *d_dXT, float *d_K_rfp, float sigma, int N, int M, int D
);

// ---------------------------------------------------------------------------
// kernel_symm_rfp
//
// Build the energy-only N×N Gaussian kernel matrix in RFP packed format.
// Convention: TRANSR=N, UPLO=U.
//
// Parameters (device pointers):
//   d_X    : (M, N) col-major — descriptor columns
//   d_K_rfp: (N*(N+1)/2,) — output RFP buffer
//   sigma  : Gaussian length-scale
//   N, M   : dimensions
// ---------------------------------------------------------------------------
void kernel_symm_rfp(const float *d_X, float *d_K_rfp, float sigma, int N, int M);

// ---------------------------------------------------------------------------
// rfp_potrf
//
// Adds l2 to the diagonal of a RFP matrix, then Cholesky-factorises in-place.
// On exit d_K_rfp holds the Cholesky factor in the same RFP packing.
// *info: 0 = success, >0 = matrix not positive definite (leading minor).
// Convention: TRANSR=N; uplo_upper=false → UPLO=L, true → UPLO=U.
// Overloads for float32 (curfpSpftrf) and float64 (curfpDpftrf).
// ---------------------------------------------------------------------------
void rfp_potrf(float *d_K_rfp, int N, float l2, int *info, bool uplo_upper = false);
void rfp_potrf(double *d_K_rfp, int N, double l2, int *info, bool uplo_upper = false);

// ---------------------------------------------------------------------------
// rfp_potrf_oz
//
// Adds l2 to the diagonal of a float64 RFP matrix, then Cholesky-factorises
// in-place using cuRFP's Ozaki-II FP64-emulated GEMMs (cuBLASLt).
// Requires building with CUDA >= 13.1 and runtime cuBLAS >= 13.7 (CUDA 13.4+).
// mantissa_bits: -1 = handle default (0 = automatic), 0 = automatic, >0 = fixed.
// workspace_bytes / mem_budget_bytes: 0 = automatic.
// ---------------------------------------------------------------------------
void rfp_potrf_oz(
    double *d_K_rfp, int N, double l2, int *info, bool uplo_upper = true, int mantissa_bits = -1,
    size_t workspace_bytes = 0, size_t mem_budget_bytes = 0
);

// ---------------------------------------------------------------------------
// rfp_potrs
//
// Triangular solve with Cholesky factor from rfp_potrf.
// UPLO=L: solves (L * L^T) * X = B; UPLO=U: solves (U^T * U) * X = B.
// Overwrites d_B in-place. d_B is (N, nrhs) col-major with leading dimension N.
// Convention: TRANSR=N; uplo_upper must match the factorisation.
// ---------------------------------------------------------------------------
void rfp_potrs(const float *d_L_rfp, float *d_B, int N, int nrhs, bool uplo_upper = false);
void rfp_potrs(const double *d_L_rfp, double *d_B, int N, int nrhs, bool uplo_upper = false);

// ---------------------------------------------------------------------------
// rfp_potrs_oz
//
// Triangular solve with a float64 RFP Cholesky factor using Ozaki-II emulated
// GEMMs (falls back to native curfpDpftrs when nrhs < min_rhs).
// min_rhs: -1 = automatic (128 dynamic / 64 fixed), 0 = never fall back.
// ---------------------------------------------------------------------------
void rfp_potrs_oz(
    const double *d_L_rfp, double *d_B, int N, int nrhs, bool uplo_upper = true, int min_rhs = -1,
    int mantissa_bits = -1, size_t workspace_bytes = 0, size_t mem_budget_bytes = 0
);

// ---------------------------------------------------------------------------
// Dense float64 routines built from Ozaki-II emulated GEMMs (see curfp_dense_oz.h). They need
// oz_available(); mantissa_bits = 0 is automatic.
// ---------------------------------------------------------------------------
void oz_gemm(  // C = alpha * A * B^T + beta * C
    const curfp_oz::Dense &C, const curfp_oz::Dense &A, const curfp_oz::Dense &B, double alpha,
    double beta, int mantissa_bits
);
void oz_syrk(  // lower triangle of C = alpha * A * A^T + beta * C
    const curfp_oz::Dense &C, const curfp_oz::Dense &A, double alpha, double beta, int mantissa_bits
);
void oz_trsm(  // X = L^-1 X, or L^-T X
    const curfp_oz::Dense &L, const curfp_oz::Dense &X, bool trans, int mantissa_bits
);
void oz_potrf(const curfp_oz::Dense &A, int *info, int mantissa_bits);

// ---------------------------------------------------------------------------
// Ozaki-II capability, precision and cache helpers (current CUDA device).
// ---------------------------------------------------------------------------
int cublas_version();
bool oz_available();
void set_oz_mantissa_bits(int bits);
int get_oz_mantissa_bits();
void release_oz_cache();

}  // namespace kf::cuda::global
