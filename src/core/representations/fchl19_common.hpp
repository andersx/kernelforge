#pragma once
// Helpers shared by the FCHL19 implementations (fchl19_repr.cpp: optimised default
// basis; fchl19_variants.cpp: alternative two-/three-body basis functions).

#include "common/constants.hpp"

#include <cmath>
#include <cstddef>
#include <stdexcept>
#include <utility>
#include <vector>

namespace kf::fchl19 {

// Flat 2D indexing: (i, j) -> i*ncols + j
inline std::size_t idx2(std::size_t i, std::size_t j, std::size_t ncols) {
    return i * ncols + j;
}

// Gradient indexing: (i, feat, a, d) -> flat index for shape (natoms, rep_size, natoms, 3)
inline std::size_t gidx(
    std::size_t i, std::size_t feat, std::size_t a, std::size_t d, std::size_t rep_size,
    std::size_t natoms
) {
    return (((i * rep_size + feat) * natoms + a) * 3 + d);
}

// Symmetric pair index for elements p, q
inline std::size_t pair_index(std::size_t nelements, int p, int q) {
    if (p > q) std::swap(p, q);
    long long llp = p, llq = q, llN = static_cast<long long>(nelements);
    long long idx = -llp * (llp + 1) / 2 + llq + llN * llp;
    return static_cast<std::size_t>(idx);
}

// Half-cosine cutoff decay: 0.5*(cos(pi*r*invrc) + 1)
inline void decay_matrix(
    const std::vector<double> &rmat, double invrc, std::size_t natoms, std::vector<double> &out
) {
    out.resize(natoms * natoms);
    const double f = M_PI * invrc;
    for (std::size_t i = 0; i < natoms * natoms; ++i) {
        out[i] = 0.5 * (std::cos(f * rmat[i]) + 1.0);
    }
}

// Compute full pairwise distance matrix (natoms x natoms, row-major)
inline std::vector<double> pairwise_distances(const double *coords, std::size_t natoms) {
    if (natoms == 0) throw std::invalid_argument("natoms must be > 0");
    std::vector<double> D(natoms * natoms, 0.0);
    for (std::size_t i = 0; i < natoms; ++i) {
        const double *ri = &coords[3 * i];
        for (std::size_t j = i + 1; j < natoms; ++j) {
            const double *rj = &coords[3 * j];
            double dx = rj[0] - ri[0];
            double dy = rj[1] - ri[1];
            double dz = rj[2] - ri[2];
            double d = std::sqrt(dx * dx + dy * dy + dz * dz);
            D[idx2(i, j, natoms)] = d;
            D[idx2(j, i, natoms)] = d;
        }
    }
    return D;
}

}  // namespace kf::fchl19
