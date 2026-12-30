#pragma once
// Helpers shared by the FCHL19 implementations (fchl19_repr.cpp: optimised default
// basis; fchl19_variants.cpp: alternative two-/three-body basis functions).

#include "common/constants.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <stdexcept>
#include <utility>
#include <vector>

namespace kf::fchl19 {

// Rounding error of sin(theta) = ||e_ij x e_ik|| for a collinear triplet. The unit vectors come
// from differences of stored coordinates, so the error grows with the distance from the origin
// (coord_max: largest |coordinate| of the centre) relative to the bond lengths. At or below it
// the direction of the plane normal is noise, and the gradient of sin(o*theta), which has a
// cusp at 0 and pi, is set to zero (symmetric subgradient). Cosine harmonics T_o(cos theta)
// never divide by sin(theta) and need no threshold.
inline double sin_rounding_error(double coord_max, double invrij, double invrik) {
    return 2.0 * std::numeric_limits<double>::epsilon() * (3.0 + coord_max * (invrij + invrik));
}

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

// Cancellation-free sin(theta) = ||e_ij x e_ik|| for two unit vectors.
inline double sin_from_unit_vectors(
    double eij0, double eij1, double eij2, double eik0, double eik1, double eik2
) {
    const double cx = eij1 * eik2 - eij2 * eik1;
    const double cy = eij2 * eik0 - eij0 * eik2;
    const double cz = eij0 * eik1 - eij1 * eik0;
    return std::sqrt(cx * cx + cy * cy + cz * cz);
}

// Triplet angle geometry and gradients at center atom i with neighbors j, k.
// - dcos_{i,j,k}  = nabla_{i,j,k} cos(theta_i)   (C^inf, no 1/sin division)
// - gperp_{i,j,k} = nabla_{i,j,k} cos(theta_i) / sin(theta_i) = -nabla_{i,j,k} theta_i
//                   (computed from unit plane normal c / ||c||; zero if sin_i is rounding error)
struct TripletAngleGeom {
    double cos_i;
    double sin_i;
    double dcos_i0, dcos_i1, dcos_i2;
    double dcos_j0, dcos_j1, dcos_j2;
    double dcos_k0, dcos_k1, dcos_k2;
    double gperp_i0, gperp_i1, gperp_i2;
    double gperp_j0, gperp_j1, gperp_j2;
    double gperp_k0, gperp_k1, gperp_k2;
};

inline TripletAngleGeom compute_triplet_angle_geom(
    double eij0, double eij1, double eij2, double eik0, double eik1, double eik2, double invrij,
    double invrik, double coord_max
) {
    TripletAngleGeom g{};
    g.cos_i = std::max(-1.0, std::min(1.0, eij0 * eik0 + eij1 * eik1 + eij2 * eik2));
    const double cx = eij1 * eik2 - eij2 * eik1;
    const double cy = eij2 * eik0 - eij0 * eik2;
    const double cz = eij0 * eik1 - eij1 * eik0;
    g.sin_i = std::sqrt(cx * cx + cy * cy + cz * cz);

    // BAC-CAB identity:
    //   c x e_ij = e_ik - cos(theta_i) * e_ij
    //   e_ik x c = e_ij - cos(theta_i) * e_ik
    g.dcos_j0 = (cy * eij2 - cz * eij1) * invrij;
    g.dcos_j1 = (cz * eij0 - cx * eij2) * invrij;
    g.dcos_j2 = (cx * eij1 - cy * eij0) * invrij;

    g.dcos_k0 = (eik1 * cz - eik2 * cy) * invrik;
    g.dcos_k1 = (eik2 * cx - eik0 * cz) * invrik;
    g.dcos_k2 = (eik0 * cy - eik1 * cx) * invrik;

    g.dcos_i0 = -(g.dcos_j0 + g.dcos_k0);
    g.dcos_i1 = -(g.dcos_j1 + g.dcos_k1);
    g.dcos_i2 = -(g.dcos_j2 + g.dcos_k2);

    if (g.sin_i > sin_rounding_error(coord_max, invrij, invrik)) {
        const double inv_sin = 1.0 / g.sin_i;
        const double chx = cx * inv_sin;
        const double chy = cy * inv_sin;
        const double chz = cz * inv_sin;

        g.gperp_j0 = (chy * eij2 - chz * eij1) * invrij;
        g.gperp_j1 = (chz * eij0 - chx * eij2) * invrij;
        g.gperp_j2 = (chx * eij1 - chy * eij0) * invrij;

        g.gperp_k0 = (eik1 * chz - eik2 * chy) * invrik;
        g.gperp_k1 = (eik2 * chx - eik0 * chz) * invrik;
        g.gperp_k2 = (eik0 * chy - eik1 * chx) * invrik;

        g.gperp_i0 = -(g.gperp_j0 + g.gperp_k0);
        g.gperp_i1 = -(g.gperp_j1 + g.gperp_k1);
        g.gperp_i2 = -(g.gperp_j2 + g.gperp_k2);
    }
    return g;
}

// Evaluate odd-Fourier angular basis values via 2-step Chebyshev recurrence:
//   angular[2*l]     = ang_w[l] * cos((2*l+1)*theta) = ang_w[l] * T_{2*l+1}(cos_i)
//   angular[2*l + 1] = ang_w[l] * sin((2*l+1)*theta) = ang_w[l] * sin_i * U_{2*l}(cos_i)
inline void eval_odd_fourier_values(
    double cos_i, double sin_i, const std::vector<double> &ang_w, std::size_t nabasis,
    std::vector<double> &angular
) {
    const std::size_t n_harm = ang_w.size();
    const double two_c2 = 2.0 * (2.0 * cos_i * cos_i - 1.0);
    double T_prev = cos_i;
    double T_curr = cos_i;
    double U_prev = -1.0;
    double U_curr = 1.0;

    for (std::size_t l = 0; l < n_harm; ++l) {
        const double w = ang_w[l];
        angular[2 * l] = w * T_curr;
        if (2 * l + 1 < nabasis) {
            angular[2 * l + 1] = w * sin_i * U_curr;
        }
        const double T_next = two_c2 * T_curr - T_prev;
        const double U_next = two_c2 * U_curr - U_prev;
        T_prev = T_curr;
        T_curr = T_next;
        U_prev = U_curr;
        U_curr = U_next;
    }
}

// Evaluate odd-Fourier angular basis values and separated derivative coefficients:
//   even index (2*l):     nabla angular[2*l]     = d_angular[2*l]     * dcos
//   odd  index (2*l + 1): nabla angular[2*l + 1] = d_angular[2*l + 1] * gperp
inline void eval_odd_fourier_values_and_derivs(
    double cos_i, double sin_i, const std::vector<double> &ang_w, std::size_t nabasis,
    std::vector<double> &angular, std::vector<double> &d_angular
) {
    const std::size_t n_harm = ang_w.size();
    const double two_c2 = 2.0 * (2.0 * cos_i * cos_i - 1.0);
    double T_prev = cos_i;
    double T_curr = cos_i;
    double U_prev = -1.0;
    double U_curr = 1.0;

    for (std::size_t l = 0; l < n_harm; ++l) {
        const double o = static_cast<double>(2 * l + 1);
        const double w = ang_w[l];
        angular[2 * l] = w * T_curr;
        d_angular[2 * l] = w * o * U_curr;
        if (2 * l + 1 < nabasis) {
            angular[2 * l + 1] = w * sin_i * U_curr;
            d_angular[2 * l + 1] = -w * o * T_curr;
        }
        const double T_next = two_c2 * T_curr - T_prev;
        const double U_next = two_c2 * U_curr - U_prev;
        T_prev = T_curr;
        T_curr = T_next;
        U_prev = U_curr;
        U_curr = U_next;
    }
}

// Evaluate Chebyshev cosine series T_m(cos_i) and exact derivative wrt cos_i:
//   nabla angular[m] = d_angular[m] * dcos   (d_angular[m] = m * U_{m-1}(cos_i), no 1/sin!)
inline void eval_cosine_series_values_and_derivs(
    double cos_i, std::size_t nabasis, std::vector<double> &angular, std::vector<double> &d_angular
) {
    if (nabasis > 0) {
        angular[0] = 1.0;
        d_angular[0] = 0.0;
    }
    if (nabasis > 1) {
        angular[1] = cos_i;
        d_angular[1] = 1.0;
    }
    if (nabasis > 2) {
        const double two_cos = 2.0 * cos_i;
        double Um2 = 1.0;
        double Um1 = two_cos;
        for (std::size_t m = 2; m < nabasis; ++m) {
            angular[m] = two_cos * angular[m - 1] - angular[m - 2];
            d_angular[m] = static_cast<double>(m) * Um1;
            const double Um = two_cos * Um1 - Um2;
            Um2 = Um1;
            Um1 = Um;
        }
    }
}

// Translation-invariant Axilrod-Teller-Muto gradient using only relative unit vectors.
// atm = (1 + 3*cos_i*cos_j*cos_k) * invr_atm * three_body_weight
struct AtmGrad {
    double i0, i1, i2;
    double j0, j1, j2;
    double k0, k1, k2;
};

inline AtmGrad compute_atm_grad_rel(
    double eij0, double eij1, double eij2, double eik0, double eik1, double eik2, double ejk0,
    double ejk1, double ejk2, double invrij, double invrik, double invrjk, double cos_i,
    double cos_j, double cos_k, const TripletAngleGeom &ag, double three_body_decay,
    double three_body_weight, double invr_atm, double atm
) {
    const double atm_pref = 3.0 * invr_atm * three_body_weight;
    const double ci_w = atm_pref * cos_j * cos_k;
    const double cj_w = atm_pref * cos_k * cos_i;
    const double ck_w = atm_pref * cos_i * cos_j;

    // nabla cos(theta_j) where cos_j = (-e_ij) . e_jk
    const double dcosj_i0 = (ejk0 + cos_j * eij0) * invrij;
    const double dcosj_i1 = (ejk1 + cos_j * eij1) * invrij;
    const double dcosj_i2 = (ejk2 + cos_j * eij2) * invrij;
    const double dcosj_k0 = (-eij0 - cos_j * ejk0) * invrjk;
    const double dcosj_k1 = (-eij1 - cos_j * ejk1) * invrjk;
    const double dcosj_k2 = (-eij2 - cos_j * ejk2) * invrjk;
    const double dcosj_j0 = -(dcosj_i0 + dcosj_k0);
    const double dcosj_j1 = -(dcosj_i1 + dcosj_k1);
    const double dcosj_j2 = -(dcosj_i2 + dcosj_k2);

    // nabla cos(theta_k) where cos_k = e_ik . e_jk
    const double dcosk_i0 = (-ejk0 + cos_k * eik0) * invrik;
    const double dcosk_i1 = (-ejk1 + cos_k * eik1) * invrik;
    const double dcosk_i2 = (-ejk2 + cos_k * eik2) * invrik;
    const double dcosk_j0 = (-eik0 + cos_k * ejk0) * invrjk;
    const double dcosk_j1 = (-eik1 + cos_k * ejk1) * invrjk;
    const double dcosk_j2 = (-eik2 + cos_k * ejk2) * invrjk;
    const double dcosk_k0 = -(dcosk_i0 + dcosk_j0);
    const double dcosk_k1 = -(dcosk_i1 + dcosk_j1);
    const double dcosk_k2 = -(dcosk_i2 + dcosk_j2);

    // nabla ln((r_ij r_ik r_jk)^(-p)) * atm
    const double p_atm = three_body_decay * atm;
    const double dp_i0 = p_atm * (eij0 * invrij + eik0 * invrik);
    const double dp_i1 = p_atm * (eij1 * invrij + eik1 * invrik);
    const double dp_i2 = p_atm * (eij2 * invrij + eik2 * invrik);
    const double dp_j0 = p_atm * (-eij0 * invrij + ejk0 * invrjk);
    const double dp_j1 = p_atm * (-eij1 * invrij + ejk1 * invrjk);
    const double dp_j2 = p_atm * (-eij2 * invrij + ejk2 * invrjk);
    const double dp_k0 = p_atm * (-eik0 * invrik - ejk0 * invrjk);
    const double dp_k1 = p_atm * (-eik1 * invrik - ejk1 * invrjk);
    const double dp_k2 = p_atm * (-eik2 * invrik - ejk2 * invrjk);

    AtmGrad out;
    out.i0 = ci_w * ag.dcos_i0 + cj_w * dcosj_i0 + ck_w * dcosk_i0 + dp_i0;
    out.i1 = ci_w * ag.dcos_i1 + cj_w * dcosj_i1 + ck_w * dcosk_i1 + dp_i1;
    out.i2 = ci_w * ag.dcos_i2 + cj_w * dcosj_i2 + ck_w * dcosk_i2 + dp_i2;

    out.j0 = ci_w * ag.dcos_j0 + cj_w * dcosj_j0 + ck_w * dcosk_j0 + dp_j0;
    out.j1 = ci_w * ag.dcos_j1 + cj_w * dcosj_j1 + ck_w * dcosk_j1 + dp_j1;
    out.j2 = ci_w * ag.dcos_j2 + cj_w * dcosj_j2 + ck_w * dcosk_j2 + dp_j2;

    out.k0 = ci_w * ag.dcos_k0 + cj_w * dcosj_k0 + ck_w * dcosk_k0 + dp_k0;
    out.k1 = ci_w * ag.dcos_k1 + cj_w * dcosj_k1 + ck_w * dcosk_k1 + dp_k1;
    out.k2 = ci_w * ag.dcos_k2 + cj_w * dcosj_k2 + ck_w * dcosk_k2 + dp_k2;
    return out;
}

}  // namespace kf::fchl19
