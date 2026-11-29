#pragma once

#include <cstddef>

namespace kf::rff {

// Compute element-stratified Random Fourier Features with per-molecule sum:
//   For each element e in [0, nelements):
//     Gather atoms of element e -> Xsort
//     Z_e = sqrt(2/D) * cos(Xsort @ W[e] + b[e])
//     For each molecule, sum Z_e rows belonging to that molecule into LZ
//
// X:         (nmol, max_atoms, rep_size) row-major - padded representations
// Q:         (nmol, max_atoms) row-major, int32 - element indices (0-indexed,
//            -1 for padding). Element e means W[e], b[e].
// sizes:     (nmol,) int32 - number of real atoms per molecule
// W:         (nelements, rep_size, D) row-major - per-element weight matrices
// b:         (nelements, D) row-major - per-element bias vectors
// LZ:        (nmol, D) row-major output - summed features per molecule
void features_elemental(
    const double *X, const int *Q, const int *sizes, const double *W, const double *b,
    std::size_t nmol, std::size_t max_atoms, std::size_t rep_size, std::size_t nelements,
    std::size_t D, double *LZ
);

// Compute gradient of element-stratified RFF features w.r.t. atomic coords.
//
// For each molecule i, atom j with element e:
//   z_j = X[i,j,:] @ W[e] + b[e]                        (D,)
//   dg[d, r] = -sin(z_j[d]) * sqrt(2/D) * W[e][r, d]   (D, rep_size)
//   G[:, g_start:g_start+3*natoms] += dg @ dX[i,j]
//
// X:       (nmol, max_atoms, rep_size) row-major
// dX:      (nmol, max_atoms, rep_size, max_atoms, 3) row-major
//          dX[i,j,r,k,xyz] = d(repr_r of atom j in mol i) / d(coord xyz of atom k)
// Q:       (nmol, max_atoms) row-major, int32, 0-indexed element indices, -1=pad
// sizes:   (nmol,) int32
// W:       (nelements, rep_size, D) row-major
// b:       (nelements, D) row-major
// ngrads:  3 * sum(sizes)
// G:       (D, ngrads) row-major output
//          G[d, g] = derivative of feature d w.r.t. gradient component g
void gradient_elemental(
    const double *X, const double *dX, const int *Q, const int *sizes, const double *W,
    const double *b, std::size_t nmol, std::size_t max_atoms, std::size_t rep_size,
    std::size_t nelements, std::size_t D, std::size_t ngrads, double *G
);

// Combined energy+force feature matrix (stacked), elemental version:
//   Z_full[0:nmol, :]          = features_elemental(...)  (nmol, D)
//   Z_full[nmol:nmol+ngrads, :] = gradient_elemental(...).T (ngrads, D)
//
// ngrads = 3 * sum(sizes)
// Z_full: (nmol + ngrads, D) row-major output
void full_elemental(
    const double *X, const double *dX, const int *Q, const int *sizes, const double *W,
    const double *b, std::size_t nmol, std::size_t max_atoms, std::size_t rep_size,
    std::size_t nelements, std::size_t D, std::size_t ngrads, double *Z_full
);

// Compute chunked Gramian for energy-only RFF training:
//   A = sum_chunks  LZ_chunk^T @ LZ_chunk   (D, D)
//   rhs  = sum_chunks  LZ_chunk^T @ Y_chunk     (D,)
//
// Calls features_elemental internally for each chunk, then accumulates
// via DSYRK and DGEMV.
//
// X, Q, sizes, W, b: same as features_elemental
// Y:          (nmol,) target energies
// chunk_size: number of molecules per chunk
// A:      (D, D) row-major output — symmetric Gram matrix
// rhs:       (D,) output — projection vector
void gramian_elemental(
    const double *X, const int *Q, const int *sizes, const double *W, const double *b,
    const double *Y, std::size_t nmol, std::size_t max_atoms, std::size_t rep_size,
    std::size_t nelements, std::size_t D, std::size_t chunk_size, double *A, double *rhs
);

// Compute chunked Gramian for force-only elemental RFF training:
//   A = G @ G^T,  rhs = G @ dY
//
// dY:          (ngrads_total,) gradient labels dE/dR (= -forces), ngrads_total = 3 * sum(sizes)
// chunk_size: number of molecules per chunk
// A:        (D, D) row-major output
// rhs:        (D,) output
void gradient_gramian_elemental(
    const double *X, const double *dX, const int *Q, const int *sizes, const double *W,
    const double *b, const double *dY, std::size_t nmol, std::size_t max_atoms,
    std::size_t rep_size, std::size_t nelements, std::size_t D, std::size_t chunk_size, double *A,
    double *rhs
);

// Compute chunked Gramian for energy+force RFF training.
//   A accumulates both energy and force contributions:
//     Energy: LZ^T @ LZ  (from features_elemental, chunked)
//     Forces: G @ G^T    (from gradient_elemental, chunked)
//   rhs accumulates both:
//     Energy: LZ^T @ Y
//     Gradients: G @ dY
//
// All inputs same as gramian_elemental plus:
// dX:           (nmol, max_atoms, rep_size, max_atoms, 3) row-major
// dY:            (ngrads_total,) gradient labels dE/dR (= -forces), ngrads_total = 3 * sum(sizes)
// energy_chunk: chunk size for energy loop
// gradient_chunk:  chunk size for the gradient loop
// A:        (D, D) row-major output
// rhs:         (D,) output
void full_gramian_elemental(
    const double *X, const double *dX, const int *Q, const int *sizes, const double *W,
    const double *b, const double *Y, const double *dY, std::size_t nmol, std::size_t max_atoms,
    std::size_t rep_size, std::size_t nelements, std::size_t D, std::size_t energy_chunk,
    std::size_t gradient_chunk, double *A, double *rhs
);

// Chunked Gramian for energy-only elemental RFF training, RFP-packed output:
//   A_rfp = pack_upper(Z^T @ Z),  rhs = Z^T @ Y
//
// A_rfp: 1D array of length D*(D+1)/2, TRANSR='N', UPLO='U'
void gramian_elemental_rfp(
    const double *X, const int *Q, const int *sizes, const double *W, const double *b,
    const double *Y, std::size_t nmol, std::size_t max_atoms, std::size_t rep_size,
    std::size_t nelements, std::size_t D, std::size_t chunk_size, double *A_rfp, double *rhs
);

// Chunked Gramian for force-only elemental RFF training, RFP-packed output:
//   A_rfp = pack_upper(G @ G^T),  rhs = G @ dY
//
// A_rfp: 1D array of length D*(D+1)/2, TRANSR='N', UPLO='U'
void gradient_gramian_elemental_rfp(
    const double *X, const double *dX, const int *Q, const int *sizes, const double *W,
    const double *b, const double *dY, std::size_t nmol, std::size_t max_atoms,
    std::size_t rep_size, std::size_t nelements, std::size_t D, std::size_t chunk_size,
    double *A_rfp, double *rhs
);

// Chunked Gramian for energy+force elemental RFF training, RFP-packed output:
//   A_rfp = pack_upper(Z^T@Z + G@G^T),  rhs = Z^T@Y + G@dY
//
// A_rfp: 1D array of length D*(D+1)/2, TRANSR='N', UPLO='U'
void full_gramian_elemental_rfp(
    const double *X, const double *dX, const int *Q, const int *sizes, const double *W,
    const double *b, const double *Y, const double *dY, std::size_t nmol, std::size_t max_atoms,
    std::size_t rep_size, std::size_t nelements, std::size_t D, std::size_t energy_chunk,
    std::size_t gradient_chunk, double *A_rfp, double *rhs
);

}  // namespace kf::rff
