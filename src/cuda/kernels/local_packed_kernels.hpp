#pragma once
// FP64 energy + force training kernel for local (FCHL19) descriptors, built out of core
// from packed descriptor derivatives in host memory.

#include <cstddef>

namespace kf::cuda::local {

struct PackedKernelOptions {
    // Upper bound for one block of descriptors + derivatives held on the GPU (two at a time).
    std::size_t chunk_bytes = std::size_t{512} << 20;
    // Columns of one matrix-product tile (one descriptor + D derivative columns per atom).
    int tile_cols = 4096;
    // Ozaki emulation of the FP64 matrix products: > 0 = fixed mantissa bits, 0 = native FP64.
    int mantissa_bits = 55;
};

// True if the build and the loaded cuBLAS can emulate FP64 matrix products (cuBLAS >= 13.7).
bool packed_kernel_can_emulate();

// Symmetric energy + force kernel in RFP storage (TRANSR='N', UPLO='U').
//
// Molecule m has N[m] atoms and D[m] derivative directions: D = 3 N for Cartesian forces,
// 3 N - 6 for forces projected on the internal degrees of freedom. The order of the result is
// BIG = nm + sum(D), energies first.
//
//   h_X  : (sum N, rep)       host, descriptors, molecule by molecule
//   h_dX : (sum N * D, rep)   host, derivatives by molecule, atom, direction
//   h_Z  : (sum N,)           host, atom labels; only atoms with equal labels interact
//   d_K_rfp : BIG (BIG + 1) / 2 doubles on the current device, overwritten
void kernel_full_symm_rfp_packed(
    const double *h_X, const double *h_dX, const int *h_Z, const int *h_N, const int *h_D,
    double *d_K_rfp, double sigma, int nm, int rep_size, const PackedKernelOptions &opts
);

}  // namespace kf::cuda::local
