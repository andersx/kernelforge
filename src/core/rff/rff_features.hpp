#pragma once

#include <cstddef>

namespace kf::rff {

// Compute Random Fourier Features (basic):
//   Z[i, d] = sqrt(2/D) * cos(X[i,:] @ W[:,d] + b[d])
//
// X:  (N, rep_size) row-major - input features
// W:  (rep_size, D) row-major - random weight matrix
// b:  (D,) - random bias vector
// Z:  (N, D) row-major output
void features(
    const double *X, const double *W, const double *b, std::size_t N, std::size_t rep_size,
    std::size_t D, double *Z
);

// Gradient of RFF features w.r.t. atomic coordinates:
//   G[i*ncoords + g, d] = d(Z[i,d]) / d(coord_g)
//                       = -sqrt(2/D) * sin(z[d]) * (W^T @ dX[i])_{d,g}
//
// X:            (N, rep_size) row-major - input features
// dX_T:         (rep_size, N_total*ncoords) row-major - feature Jacobians (transposed)
//               Note: N_total >= N (may be larger for chunked calls)
// W:            (rep_size, D) row-major
// b:            (D,)
// ncoords:      number of coordinates per molecule (= 3 * natoms, same for all)
// dX_T_stride:  leading dimension of dX_T (= N_total * ncoords)
// G:            (N*ncoords, D) row-major output (transposed from old layout)
void gradient(
    const double *X, const double *dX_T, const double *W, const double *b, std::size_t N,
    std::size_t rep_size, std::size_t D, std::size_t ncoords, std::size_t dX_T_stride, double *G
);

// Combined energy+force feature matrix (stacked):
//   Z_full[0:N, :]         = features(X, W, b)         (N, D)
//   Z_full[N:N+N*ncoords, :] = gradient(X, dX_T, W, b) (N*ncoords, D)
//
// Z_full satisfies: Z_full^T @ Z_full = Z^T@Z + G@G^T
//
// dX_T:         (rep_size, N*ncoords) row-major - transposed feature Jacobians
// dX_T_stride:  leading dimension of dX_T (= N * ncoords)
// Z_full:       (N + N*ncoords, D) row-major output
void full(
    const double *X, const double *dX_T, const double *W, const double *b, std::size_t N,
    std::size_t rep_size, std::size_t D, std::size_t ncoords, std::size_t dX_T_stride,
    double *Z_full
);

// Chunked symmetric Gramian for energy-only RFF training:
//   A = Z^T @ Z,  rhs = Z^T @ Y
//
// X:          (N, rep_size) row-major
// W:          (rep_size, D) row-major
// b:          (D,)
// Y:          (N,) target energies
// chunk_size: molecules per chunk
// A:        (D, D) output - symmetric Gram matrix
// rhs:        (D,) output
void gramian(
    const double *X, const double *W, const double *b, const double *Y, std::size_t N,
    std::size_t rep_size, std::size_t D, std::size_t chunk_size, double *A, double *rhs
);

// Chunked symmetric Gramian for force-only RFF training:
//   A = G @ G^T,  rhs = G @ dY
//
// X:            (N, rep_size) row-major
// dX_T:         (rep_size, N*ncoords) row-major - transposed feature Jacobians
// W:            (rep_size, D) row-major
// b:            (D,)
// dY:            (N*ncoords,) gradient labels dE/dR (= -forces)
// ncoords:      coordinates per molecule (same for all)
// chunk_size:   molecules per chunk
// dX_T_stride:  leading dimension of dX_T (= N * ncoords)
// A:          (D, D) output - symmetric Gram matrix
// rhs:          (D,) output
void gradient_gramian(
    const double *X, const double *dX_T, const double *W, const double *b, const double *dY,
    std::size_t N, std::size_t rep_size, std::size_t D, std::size_t ncoords, std::size_t chunk_size,
    std::size_t dX_T_stride, double *A, double *rhs
);

// Chunked symmetric Gramian for energy+force RFF training:
//   A = Z^T@Z + G@G^T,  rhs = Z^T@Y + G@dY
//
// X:            (N, rep_size) row-major
// dX_T:         (rep_size, N*ncoords) row-major - transposed feature Jacobians
// W:            (rep_size, D) row-major
// b:            (D,)
// Y:            (N,) target energies
// dY:            (N*ncoords,) gradient labels dE/dR (= -forces)
// ncoords:      coordinates per molecule (same for all)
// energy_chunk: chunk size for energy loop
// gradient_chunk:  chunk size for the gradient loop
// dX_T_stride:  leading dimension of dX_T (= N * ncoords)
// A:          (D, D) output
// rhs:          (D,) output
void full_gramian(
    const double *X, const double *dX_T, const double *W, const double *b, const double *Y,
    const double *dY, std::size_t N, std::size_t rep_size, std::size_t D, std::size_t ncoords,
    std::size_t energy_chunk, std::size_t gradient_chunk, std::size_t dX_T_stride, double *A,
    double *rhs
);

// Chunked Gramian for energy-only RFF training, RFP-packed output:
//   A_rfp = pack_upper(Z^T @ Z),  rhs = Z^T @ Y
//
// A_rfp: 1D array of length D*(D+1)/2, TRANSR='N', UPLO='U'
// rhs:     (D,) output
void gramian_rfp(
    const double *X, const double *W, const double *b, const double *Y, std::size_t N,
    std::size_t rep_size, std::size_t D, std::size_t chunk_size, double *A_rfp, double *rhs
);

// Chunked Gramian for force-only RFF training, RFP-packed output:
//   A_rfp = pack_upper(G @ G^T),  rhs = G @ dY
//
// dX_T:        (rep_size, N*ncoords) row-major - transposed feature Jacobians
// dX_T_stride: leading dimension of dX_T (= N * ncoords)
// A_rfp:     1D array of length D*(D+1)/2, TRANSR='N', UPLO='U'
// rhs:         (D,) output
void gradient_gramian_rfp(
    const double *X, const double *dX_T, const double *W, const double *b, const double *dY,
    std::size_t N, std::size_t rep_size, std::size_t D, std::size_t ncoords, std::size_t chunk_size,
    std::size_t dX_T_stride, double *A_rfp, double *rhs
);

// Chunked Gramian for energy+force RFF training, RFP-packed output:
//   A_rfp = pack_upper(Z^T@Z + G@G^T),  rhs = Z^T@Y + G@dY
//
// dX_T:        (rep_size, N*ncoords) row-major - transposed feature Jacobians
// dX_T_stride: leading dimension of dX_T (= N * ncoords)
// A_rfp:     1D array of length D*(D+1)/2, TRANSR='N', UPLO='U'
// rhs:         (D,) output
void full_gramian_rfp(
    const double *X, const double *dX_T, const double *W, const double *b, const double *Y,
    const double *dY, std::size_t N, std::size_t rep_size, std::size_t D, std::size_t ncoords,
    std::size_t energy_chunk, std::size_t gradient_chunk, std::size_t dX_T_stride, double *A_rfp,
    double *rhs
);

}  // namespace kf::rff
