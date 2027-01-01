#pragma once
// FP64 training kernels for local (FCHL19-type) descriptors, built out of core from packed
// descriptors (and their derivatives) in host memory.

#include <cstddef>
#include <memory>
#include <vector>

namespace kf::cuda::local {

enum class Radial : int {
    gaussian = 0,            // exp(-r^2 / (2 sigma^2))
    matern52 = 1,            // (1 + s + s^2 / 3) exp(-s), s = sqrt(5) r / sigma
    rational_quadratic = 2,  // 1 / (1 + r^2 / (2 sigma^2))
};

// Molecule m has N[m] atoms and D[m] derivative directions: 3 N for Cartesian forces, 3 N - 6 for
// forces projected on the internal degrees of freedom, 0 for energies only. All arrays are in host
// memory and must outlive the kernel.
struct PackedSet {
    const double *X;   // (sum N, rep_size), molecule by molecule
    const double *dX;  // (sum N * D, rep_size), by molecule, atom, direction
    const int *Z;      // (sum N,) atom labels
    const int *N, *D;  // (n_mol,)
    int n_mol, rep_size;
};

struct PackedKernelParams {
    double sigma = 1.0;
    Radial radial = Radial::gaussian;
    // Weight of atom pairs by label: a symmetric matrix over `labels`, row-major. If empty, atoms
    // interact only if their labels are equal, with weight 1.
    std::vector<int> labels;
    std::vector<double> label_weights;
};

struct PackedKernelOptions {
    // Upper bound for one chunk of descriptors + derivatives held on the GPU (two at a time).
    std::size_t chunk_bytes = std::size_t{512} << 20;
    // Columns of one matrix-product tile (one descriptor + D derivative columns per atom).
    int tile_cols = 4096;
    // Ozaki emulation of the FP64 matrix products: > 0 = fixed mantissa bits, 0 = native FP64.
    int mantissa_bits = 55;
};

// True if the build and the loaded cuBLAS can emulate FP64 matrix products (cuBLAS >= 13.7).
bool packed_kernel_can_emulate();

// The symmetric training kernel in blocks of whole molecules. The rows of a block are grouped by
// molecule: its energy, then its D derivatives.
class PackedKernel {
public:
    // `block_mols` holds the number of molecules of each block and sums to set.n_mol.
    PackedKernel(
        const PackedSet &set, const PackedKernelParams &params, const std::vector<int> &block_mols,
        const PackedKernelOptions &opts
    );
    ~PackedKernel();
    PackedKernel(const PackedKernel &) = delete;
    PackedKernel &operator=(const PackedKernel &) = delete;

    const std::vector<long long> &block_rows() const;

    // Block (i, j), i >= j, as a row-major block_rows[i] x block_rows[j] matrix on the device.
    // Of diagonal blocks only the lower triangle is set; the rest is zero.
    void block(int i, int j, double *d_out);

private:
    friend void
    kernel_full_symm_rfp_packed(const PackedSet &, const PackedKernelParams &, double *, const PackedKernelOptions &);
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

// The whole kernel in RFP storage (TRANSR='N', UPLO='U'), of order BIG = n_mol + sum(D), energies
// first. d_K_rfp holds BIG (BIG + 1) / 2 doubles on the current device and is overwritten.
void kernel_full_symm_rfp_packed(
    const PackedSet &set, const PackedKernelParams &params, double *d_K_rfp,
    const PackedKernelOptions &opts
);

}  // namespace kf::cuda::local
