// Own header
#include "core/representations/fchl19_repr.hpp"

#include "core/representations/fchl19_common.hpp"

// C++ standard library
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <stdexcept>
#include <unordered_map>
#include <vector>

// Third-party libraries
#include <omp.h>

// Project headers
#include "common/constants.hpp"

namespace kf {
namespace fchl19 {

// ==================== Helper Functions (file-local) ====================

// Compute the expected representation size per atom
std::size_t compute_rep_size(
    std::size_t nelements, std::size_t nbasis2, std::size_t nbasis3, std::size_t nabasis
) {
    const std::size_t two_body = nelements * nbasis2;
    const std::size_t n_pairs_symmetric = nelements * (nelements + 1) / 2;  // unordered pairs
    const std::size_t three_body = n_pairs_symmetric * nbasis3 * nabasis;
    return two_body + three_body;
}

// ==================== FCHL19 Representation Functions ====================

void generate_fchl_acsf(
    const double *coords, const int *nuclear_z, std::size_t natoms,
    const std::vector<int> &elements, const std::vector<double> &Rs2,
    const std::vector<double> &Rs3, const std::vector<double> &Ts, double eta2, double eta3,
    double zeta, double rcut, double acut, double two_body_decay, double three_body_decay,
    double three_body_weight, std::vector<double> &rep
) {
    const size_t nelements = elements.size();
    const size_t nbasis2 = Rs2.size();
    const size_t nbasis3 = Rs3.size();
    const size_t nabasis = Ts.size();
    if (nabasis % 2 != 0) throw std::invalid_argument("Ts.size() (nabasis) must be even");

    const size_t rep_size = compute_rep_size(nelements, nbasis2, nbasis3, nabasis);
    rep.assign(natoms * rep_size, 0.0);

    // Map Z -> element channel index [0..nelements)
    std::unordered_map<int, int> z2idx;
    z2idx.reserve(nelements * 2);
    for (size_t j = 0; j < nelements; ++j)
        z2idx[elements[j]] = static_cast<int>(j);

    std::vector<int> elem_of_atom(natoms, -1);
    for (size_t i = 0; i < natoms; ++i) {
        auto it = z2idx.find(nuclear_z[i]);
        if (it == z2idx.end())
            throw std::runtime_error("nuclear_z contains an element not present in elements");
        elem_of_atom[i] = it->second;  // 0-based
    }

    // Distances and decays
    const std::vector<double> D = pairwise_distances(coords, natoms);

    std::vector<double> rdecay2, rdecay3;
    decay_matrix(D, (rcut > 0 ? 1.0 / rcut : 0.0), natoms, rdecay2);
    decay_matrix(D, (acut > 0 ? 1.0 / acut : 0.0), natoms, rdecay3);

    // Precompute angular weights for harmonics o = 1,3,5,... (length nabasis/2)
    const size_t n_harm = nabasis / 2;
    std::vector<double> ang_w(n_harm);  // 2*exp(-0.5*(zeta*o)^2)
    for (size_t l = 0; l < n_harm; ++l) {
        const double t = zeta * static_cast<double>(2 * l + 1);
        ang_w[l] = 2.0 * std::exp(-0.5 * t * t);
    }

    // Precompute log(Rs2) and 1/Rs2
    std::vector<double> log_Rs2(nbasis2, 0.0);
    std::vector<double> inv_Rs2(nbasis2, 0.0);
    for (size_t k = 0; k < nbasis2; ++k) {
        if (Rs2[k] <= 0.0) throw std::invalid_argument("All Rs2 must be > 0");
        log_Rs2[k] = std::log(Rs2[k]);
        inv_Rs2[k] = 1.0 / Rs2[k];
    }

// ---------------- Two-body term ----------------
// Thread-local buffers + reduction (no locks needed)
#pragma omp parallel
    {
        std::vector<double> rep_local(natoms * rep_size, 0.0);

#pragma omp for schedule(dynamic) nowait
        for (long long ii = 0; ii < static_cast<long long>(natoms); ++ii) {
            const size_t i = static_cast<size_t>(ii);
            const int elem_i = elem_of_atom[i];
            for (size_t j = i + 1; j < natoms; ++j) {
                const int elem_j = elem_of_atom[j];
                const double rij = D[idx2(i, j, natoms)];
                if (rij > rcut) continue;

                const double rij2 = rij * rij;
                const double t = eta2 / std::max(rij2, kf::EPS);
                const double log1pt = std::log1p(t);
                const double sigma = std::sqrt(std::max(log1pt, 0.0));
                if (sigma < kf::EPS) continue;
                const double mu = std::log(rij) - 0.5 * log1pt;
                const double decay_ij = rdecay2[idx2(i, j, natoms)];
                const double inv_pref =
                    decay_ij / (sigma * kf::SQRT_2PI * std::pow(rij, two_body_decay));
                const double inv_sigma_sq = 1.0 / (sigma * sigma);

                const size_t ch_j = static_cast<size_t>(elem_j) * nbasis2;
                const size_t ch_i = static_cast<size_t>(elem_i) * nbasis2;

                for (size_t k = 0; k < nbasis2; ++k) {
                    const double dlog = log_Rs2[k] - mu;
                    const double g = std::exp(-0.5 * dlog * dlog * inv_sigma_sq);
                    const double val = inv_pref * g * inv_Rs2[k];
                    rep_local[idx2(i, ch_j + k, rep_size)] += val;
                    rep_local[idx2(j, ch_i + k, rep_size)] += val;
                }
            }
        }

// Reduce thread-local buffers into global rep
#pragma omp critical
        {
            for (size_t idx = 0; idx < natoms * rep_size; ++idx) {
                rep[idx] += rep_local[idx];
            }
        }
    }

    // ---------------- Three-body term ----------------
    const size_t three_offset = nelements * nbasis2;

#pragma omp parallel for schedule(dynamic)
    for (size_t i = 0; i < natoms; ++i) {
        // Thread-local angular buffer (avoid heap alloc per triplet)
        std::vector<double> angular(nabasis);

        const double *rb = &coords[3 * i];
        for (size_t j = 0; j + 1 < natoms; ++j) {
            if (j == i) continue;
            const double rij = D[idx2(i, j, natoms)];
            if (rij > acut) continue;
            const int elem_j = elem_of_atom[j];
            const double *ra = &coords[3 * j];

            // Precompute normalized edge vector eij = (A-B)/rij
            const double inv_rij = 1.0 / std::max(rij, kf::EPS);
            const double eij0 = (ra[0] - rb[0]) * inv_rij;
            const double eij1 = (ra[1] - rb[1]) * inv_rij;
            const double eij2 = (ra[2] - rb[2]) * inv_rij;

            for (size_t k = j + 1; k < natoms; ++k) {
                if (k == i) continue;
                const double rik = D[idx2(i, k, natoms)];
                if (rik > acut) continue;
                const int elem_k = elem_of_atom[k];
                const double *rc = &coords[3 * k];

                // Normalized edge vector eik = (C-B)/rik
                const double inv_rik = 1.0 / std::max(rik, kf::EPS);
                const double eik0 = (rc[0] - rb[0]) * inv_rik;
                const double eik1 = (rc[1] - rb[1]) * inv_rik;
                const double eik2 = (rc[2] - rb[2]) * inv_rik;

                // Normalized edge vector ejk = (C-A)/rjk
                const double rjk = D[idx2(j, k, natoms)];
                const double inv_rjk = 1.0 / std::max(rjk, kf::EPS);
                const double ejk0 = (rc[0] - ra[0]) * inv_rjk;
                const double ejk1 = (rc[1] - ra[1]) * inv_rjk;
                const double ejk2 = (rc[2] - ra[2]) * inv_rjk;

                // Cosines from dot products of normalized vectors (no acos needed)
                double cos_i = eij0 * eik0 + eij1 * eik1 + eij2 * eik2;
                cos_i = std::max(-1.0, std::min(1.0, cos_i));
                const double cos_j = -(eij0 * ejk0 + eij1 * ejk1 + eij2 * ejk2);  // dot(-eij, ejk)
                const double cos_k =
                    eik0 * ejk0 + eik1 * ejk1 + eik2 * ejk2;  // dot(eik, ejk) = dot(-eik, -ejk)

                // ATM factor
                const double denom = std::pow(std::max(rik * rij * rjk, kf::EPS), three_body_decay);
                const double ksi3 =
                    (1.0 + 3.0 * cos_i * cos_j * cos_k) * (three_body_weight / denom);

                // Angular basis via cross-product sin(theta) + Chebyshev recurrence
                const double sin_i = sin_from_unit_vectors(eij0, eij1, eij2, eik0, eik1, eik2);
                eval_odd_fourier_values(cos_i, sin_i, ang_w, nabasis, angular);

                // Element pair index and accumulation
                const size_t pair_idx = pair_index(nelements, elem_j, elem_k);
                const size_t base = three_offset + pair_idx * (nbasis3 * nabasis);

                const double decay_ij = rdecay3[idx2(i, j, natoms)];
                const double decay_ik = rdecay3[idx2(i, k, natoms)];
                const double rbar = 0.5 * (rij + rik);

                for (size_t l = 0; l < nbasis3; ++l) {
                    const double dr = rbar - Rs3[l];
                    const double radial_l = std::exp(-eta3 * dr * dr) * decay_ij * decay_ik;
                    const double scale = radial_l * ksi3;
                    const size_t z = base + l * nabasis;
                    double *dst = &rep[idx2(i, z, rep_size)];
                    for (size_t t = 0; t < nabasis; ++t)
                        dst[t] += angular[t] * scale;
                }
            }
        }
    }
}

// ##################################
// # FCHL19 REPRESENTATION JACOBIAN #
// ##################################

// Computes representation and its Jacobian wrt coordinates.
// rep:  shape (natoms, rep_size) in row-major (flattened to size natoms*rep_size)
// grad: shape (natoms, rep_size, natoms, 3) flattened to size natoms*rep_size*natoms*3
void generate_fchl_acsf_and_gradients(
    const double *coords, const int *nuclear_z, std::size_t natoms,
    const std::vector<int> &elements, const std::vector<double> &Rs2,
    const std::vector<double> &Rs3, const std::vector<double> &Ts, double eta2, double eta3,
    double zeta, double rcut, double acut, double two_body_decay, double three_body_decay,
    double three_body_weight, std::vector<double> &rep, std::vector<double> &grad
) {
    const size_t nelements = elements.size();
    const size_t nbasis2 = Rs2.size();
    const size_t nbasis3 = Rs3.size();
    const size_t nabasis = Ts.size();
    if (nabasis % 2 != 0) throw std::invalid_argument("Ts.size() (nabasis) must be even");
    const size_t rep_size = compute_rep_size(nelements, nbasis2, nbasis3, nabasis);

    rep.assign(natoms * rep_size, 0.0);
    grad.assign(natoms * rep_size * natoms * 3, 0.0);

    // Map Z->element index
    std::unordered_map<int, int> z2idx;
    z2idx.reserve(nelements * 2);
    for (size_t j = 0; j < nelements; ++j)
        z2idx[elements[j]] = (int)j;
    std::vector<int> elem_of_atom(natoms, -1);
    for (size_t i = 0; i < natoms; ++i) {
        auto it = z2idx.find(nuclear_z[i]);
        if (it == z2idx.end()) throw std::runtime_error("Unknown element in nuclear_z");
        elem_of_atom[i] = it->second;
    }

    // Distances and powers
    const std::vector<double> D = pairwise_distances(coords, natoms);
    std::vector<double> invD(natoms * natoms, 0.0), invD2(natoms * natoms, 0.0);
    for (size_t i = 0; i < natoms; ++i) {
        for (size_t j = i + 1; j < natoms; ++j) {
            const double rij = D[idx2(i, j, natoms)];
            const double rij2 = std::max(rij * rij, kf::EPS);
            const double invr = 1.0 / rij;
            const double invr2 = 1.0 / rij2;
            invD[idx2(i, j, natoms)] = invD[idx2(j, i, natoms)] = invr;
            invD2[idx2(i, j, natoms)] = invD2[idx2(j, i, natoms)] = invr2;
        }
    }

    // Decays
    std::vector<double> rdecay2, rdecay3;
    if (rcut > 0)
        decay_matrix(D, 1.0 / rcut, natoms, rdecay2);
    else
        rdecay2.assign(natoms * natoms, 1.0);
    if (acut > 0)
        decay_matrix(D, 1.0 / acut, natoms, rdecay3);
    else
        rdecay3.assign(natoms * natoms, 1.0);

    // Precompute log(Rs2) and 1/Rs2
    std::vector<double> log_Rs2(nbasis2), inv_Rs2(nbasis2);
    for (size_t k = 0; k < nbasis2; ++k) {
        if (Rs2[k] <= 0.0) throw std::invalid_argument("Rs2 must be >0");
        log_Rs2[k] = std::log(Rs2[k]);
        inv_Rs2[k] = 1.0 / Rs2[k];
    }

    // ---------------- Two-body: values + gradients ----------------
    const double inv_rcut = (rcut > 0.0) ? 1.0 / rcut : 0.0;
    for (size_t i = 0; i < natoms; ++i) {
        const int elem_i = elem_of_atom[i];
        for (size_t j = i + 1; j < natoms; ++j) {
            const int elem_j = elem_of_atom[j];
            const double rij = D[idx2(i, j, natoms)];
            if (rij > rcut) continue;
            const double rij2 = rij * rij;
            const double invr = invD[idx2(i, j, natoms)];
            const double invr2 = invD2[idx2(i, j, natoms)];
            const double s2 = std::log1p(eta2 * invr2);  // sigma^2
            const double sigma = std::sqrt(std::max(s2, 0.0));
            if (sigma < kf::EPS) continue;
            const double inv_s2 = 1.0 / s2;
            const double mu = std::log(rij) - 0.5 * s2;
            const double decay_ij = rdecay2[idx2(i, j, natoms)];
            const double scaling = std::pow(rij, -two_body_decay);
            const double inv_pref_common = 1.0 / (sigma * kf::SQRT_2PI);

            const double ddecay_dr =
                (rcut > 0.0) ? (-0.5 * M_PI * inv_rcut * std::sin(M_PI * rij * inv_rcut)) : 0.0;
            const double dscal_dr = -two_body_decay * scaling * invr;
            const double pref_dr_common = ddecay_dr * scaling + decay_ij * dscal_dr;
            const double decay_scaling = decay_ij * scaling;
            const double inv_r_r2_eta2_s2 = invr / ((rij2 + eta2) * s2);
            const double r2_2eta2 = rij2 + 2.0 * eta2;

            const double dx0 = coords[3 * i + 0] - coords[3 * j + 0];
            const double dx1 = coords[3 * i + 1] - coords[3 * j + 1];
            const double dx2 = coords[3 * i + 2] - coords[3 * j + 2];
            const double ux0 = dx0 * invr;
            const double ux1 = dx1 * invr;
            const double ux2 = dx2 * invr;

            const size_t ch_j = static_cast<size_t>(elem_j) * nbasis2;
            const size_t ch_i = static_cast<size_t>(elem_i) * nbasis2;

            for (size_t k = 0; k < nbasis2; ++k) {
                const double dk = log_Rs2[k] - mu;
                const double dk2_inv_s2 = dk * dk * inv_s2;
                const double g_k = (inv_pref_common * inv_Rs2[k]) * std::exp(-0.5 * dk2_inv_s2);
                const double val = decay_scaling * g_k;

                rep[idx2(i, ch_j + k, rep_size)] += val;
                rep[idx2(j, ch_i + k, rep_size)] += val;

                const double dg_dr =
                    g_k * (dk * r2_2eta2 - eta2 * (dk2_inv_s2 - 1.0)) * inv_r_r2_eta2_s2;
                const double dval_dr = pref_dr_common * g_k + decay_scaling * dg_dr;

                const double p0 = dval_dr * ux0;
                const double p1 = dval_dr * ux1;
                const double p2 = dval_dr * ux2;

                const size_t feat_i = ch_j + k;
                const size_t feat_j = ch_i + k;
                grad[gidx(i, feat_i, i, 0, rep_size, natoms)] += p0;
                grad[gidx(i, feat_i, j, 0, rep_size, natoms)] -= p0;
                grad[gidx(j, feat_j, j, 0, rep_size, natoms)] -= p0;
                grad[gidx(j, feat_j, i, 0, rep_size, natoms)] += p0;

                grad[gidx(i, feat_i, i, 1, rep_size, natoms)] += p1;
                grad[gidx(i, feat_i, j, 1, rep_size, natoms)] -= p1;
                grad[gidx(j, feat_j, j, 1, rep_size, natoms)] -= p1;
                grad[gidx(j, feat_j, i, 1, rep_size, natoms)] += p1;

                grad[gidx(i, feat_i, i, 2, rep_size, natoms)] += p2;
                grad[gidx(i, feat_i, j, 2, rep_size, natoms)] -= p2;
                grad[gidx(j, feat_j, j, 2, rep_size, natoms)] -= p2;
                grad[gidx(j, feat_j, i, 2, rep_size, natoms)] += p2;
            }
        }
    }

    // ---------------- Three-body: values + gradients ----------------
    const size_t three_offset = nelements * nbasis2;
    const size_t three_block_size = rep_size - three_offset;
    const double inv_acut = (acut > 0.0) ? 1.0 / acut : 0.0;
    const size_t n_harm = nabasis / 2;
    std::vector<double> ang_w(n_harm);
    for (size_t l = 0; l < n_harm; ++l) {
        const double t = zeta * static_cast<double>(2 * l + 1);
        ang_w[l] = 2.0 * std::exp(-0.5 * t * t);
    }

#pragma omp parallel for schedule(dynamic)
    for (size_t i = 0; i < natoms; ++i) {
        // per-center buffers for the 3-body block
        std::vector<double> atom_rep(three_block_size, 0.0);
        std::vector<double> atom_grad(three_block_size * natoms * 3, 0.0);
        // Pre-allocated scratch buffers (avoid heap alloc per triplet)
        std::vector<double> radial(nbasis3), d_radial(nbasis3);
        std::vector<double> angular(nabasis), d_angular(nabasis);

        const double *rb = &coords[3 * i];
        const double Bx = rb[0], By = rb[1], Bz = rb[2];
        const double coord_max = std::max({std::abs(Bx), std::abs(By), std::abs(Bz)});
        for (size_t j = 0; j + 1 < natoms; ++j) {
            if (j == i) continue;
            const double rij = D[idx2(i, j, natoms)];
            if (rij > acut) continue;
            const double invrij = invD[idx2(i, j, natoms)];
            const int elem_j = elem_of_atom[j];
            const double *ra = &coords[3 * j];
            const double Ax = ra[0], Ay = ra[1], Az = ra[2];

            // Normalized edge vector eij = (A-B)/rij
            const double eij0 = (Ax - Bx) * invrij;
            const double eij1 = (Ay - By) * invrij;
            const double eij2 = (Az - Bz) * invrij;

            const double decay_ij = rdecay3[idx2(i, j, natoms)];
            const double s_ij =
                (acut > 0.0) ? (0.5 * M_PI * inv_acut * std::sin(M_PI * rij * inv_acut)) : 0.0;
            const double d_ijd0 = s_ij * eij0;
            const double d_ijd1 = s_ij * eij1;
            const double d_ijd2 = s_ij * eij2;

            for (size_t k = j + 1; k < natoms; ++k) {
                if (k == i) continue;
                const double rik = D[idx2(i, k, natoms)];
                if (rik > acut) continue;
                const double invrik = invD[idx2(i, k, natoms)];
                const double invrjk = invD[idx2(j, k, natoms)];
                const int elem_k = elem_of_atom[k];
                const double *rc = &coords[3 * k];
                const double Cx = rc[0], Cy = rc[1], Cz = rc[2];

                // Normalized edge vectors
                const double eik0 = (Cx - Bx) * invrik;
                const double eik1 = (Cy - By) * invrik;
                const double eik2 = (Cz - Bz) * invrik;
                const double ejk0 = (Cx - Ax) * invrjk;
                const double ejk1 = (Cy - Ay) * invrjk;
                const double ejk2 = (Cz - Az) * invrjk;

                // Triplet angle geometry (cross-product sin_i, singularity-free dcos & gperp)
                const TripletAngleGeom ag = compute_triplet_angle_geom(
                    eij0,
                    eij1,
                    eij2,
                    eik0,
                    eik1,
                    eik2,
                    invrij,
                    invrik,
                    coord_max
                );
                const double cos_i = ag.cos_i;
                const double cos_j = -(eij0 * ejk0 + eij1 * ejk1 + eij2 * ejk2);
                const double cos_k = eik0 * ejk0 + eik1 * ejk1 + eik2 * ejk2;

                // Radial parts per Rs3 center
                for (size_t l = 0; l < nbasis3; ++l) {
                    const double rbar = 0.5 * (rij + rik) - Rs3[l];
                    const double base = std::exp(-eta3 * rbar * rbar);
                    d_radial[l] = base * eta3 * rbar;
                    radial[l] = base;
                }

                // Angular basis & separated derivative coefficients for all harmonics
                eval_odd_fourier_values_and_derivs(
                    cos_i,
                    ag.sin_i,
                    ang_w,
                    nabasis,
                    angular,
                    d_angular
                );

                // Decay and decay derivatives
                const double decay_ik = rdecay3[idx2(i, k, natoms)];
                const double s_ik =
                    (acut > 0.0) ? (0.5 * M_PI * inv_acut * std::sin(M_PI * rik * inv_acut)) : 0.0;
                const double d_ikd0 = s_ik * eik0;
                const double d_ikd1 = s_ik * eik1;
                const double d_ikd2 = s_ik * eik2;

                const double dec_i0 = d_ijd0 * decay_ik + decay_ij * d_ikd0;
                const double dec_i1 = d_ijd1 * decay_ik + decay_ij * d_ikd1;
                const double dec_i2 = d_ijd2 * decay_ik + decay_ij * d_ikd2;
                const double dec_j0 = -d_ijd0 * decay_ik;
                const double dec_j1 = -d_ijd1 * decay_ik;
                const double dec_j2 = -d_ijd2 * decay_ik;
                const double dec_k0 = -decay_ij * d_ikd0;
                const double dec_k1 = -decay_ij * d_ikd1;
                const double dec_k2 = -decay_ij * d_ikd2;

                // Translation-invariant ATM factor and gradient
                const double invr_atm = std::pow(invrij * invrjk * invrik, three_body_decay);
                const double atm =
                    (1.0 + 3.0 * cos_i * cos_j * cos_k) * invr_atm * three_body_weight;
                const AtmGrad atm_g = compute_atm_grad_rel(
                    eij0,
                    eij1,
                    eij2,
                    eik0,
                    eik1,
                    eik2,
                    ejk0,
                    ejk1,
                    ejk2,
                    invrij,
                    invrik,
                    invrjk,
                    cos_i,
                    cos_j,
                    cos_k,
                    ag,
                    three_body_decay,
                    three_body_weight,
                    invr_atm,
                    atm
                );

                // Element pair index
                const size_t pair_idx0 = pair_index(nelements, elem_j, elem_k);
                const size_t base = pair_idx0 * (nbasis3 * nabasis);

                const double decay_prod = decay_ij * decay_ik;
                const double atm_decay = atm * decay_prod;

                for (size_t l = 0; l < nbasis3; ++l) {
                    const double rad_l = radial[l];
                    const double d_rad_l = d_radial[l];
                    const double scale_val = rad_l * atm_decay;
                    const size_t z0 = base + l * nabasis;

                    // values
                    for (size_t aidx = 0; aidx < nabasis; ++aidx) {
                        atom_rep[z0 + aidx] += angular[aidx] * scale_val;
                    }

                    // radial + ATM + decay contribution multiplying angular[aidx]
                    const double dri0 = d_rad_l * (eij0 + eik0);
                    const double dri1 = d_rad_l * (eij1 + eik1);
                    const double dri2 = d_rad_l * (eij2 + eik2);
                    const double drj0 = -d_rad_l * eij0;
                    const double drj1 = -d_rad_l * eij1;
                    const double drj2 = -d_rad_l * eij2;
                    const double drk0 = -d_rad_l * eik0;
                    const double drk1 = -d_rad_l * eik1;
                    const double drk2 = -d_rad_l * eik2;

                    const double ci0 =
                        dri0 * atm_decay + rad_l * (atm_g.i0 * decay_prod + dec_i0 * atm);
                    const double ci1 =
                        dri1 * atm_decay + rad_l * (atm_g.i1 * decay_prod + dec_i1 * atm);
                    const double ci2 =
                        dri2 * atm_decay + rad_l * (atm_g.i2 * decay_prod + dec_i2 * atm);

                    const double cj0 =
                        drj0 * atm_decay + rad_l * (atm_g.j0 * decay_prod + dec_j0 * atm);
                    const double cj1 =
                        drj1 * atm_decay + rad_l * (atm_g.j1 * decay_prod + dec_j1 * atm);
                    const double cj2 =
                        drj2 * atm_decay + rad_l * (atm_g.j2 * decay_prod + dec_j2 * atm);

                    const double ck0 =
                        drk0 * atm_decay + rad_l * (atm_g.k0 * decay_prod + dec_k0 * atm);
                    const double ck1 =
                        drk1 * atm_decay + rad_l * (atm_g.k1 * decay_prod + dec_k1 * atm);
                    const double ck2 =
                        drk2 * atm_decay + rad_l * (atm_g.k2 * decay_prod + dec_k2 * atm);

                    for (size_t aidx = 0; aidx < nabasis; ++aidx) {
                        const double ang = angular[aidx];
                        const double dang_s = d_angular[aidx] * scale_val;
                        const bool is_cos = ((aidx & 1u) == 0u);
                        const double gi0 = dang_s * (is_cos ? ag.dcos_i0 : ag.gperp_i0) + ang * ci0;
                        const double gi1 = dang_s * (is_cos ? ag.dcos_i1 : ag.gperp_i1) + ang * ci1;
                        const double gi2 = dang_s * (is_cos ? ag.dcos_i2 : ag.gperp_i2) + ang * ci2;
                        const double gj0 = dang_s * (is_cos ? ag.dcos_j0 : ag.gperp_j0) + ang * cj0;
                        const double gj1 = dang_s * (is_cos ? ag.dcos_j1 : ag.gperp_j1) + ang * cj1;
                        const double gj2 = dang_s * (is_cos ? ag.dcos_j2 : ag.gperp_j2) + ang * cj2;
                        const double gk0 = dang_s * (is_cos ? ag.dcos_k0 : ag.gperp_k0) + ang * ck0;
                        const double gk1 = dang_s * (is_cos ? ag.dcos_k1 : ag.gperp_k1) + ang * ck1;
                        const double gk2 = dang_s * (is_cos ? ag.dcos_k2 : ag.gperp_k2) + ang * ck2;

                        const size_t feat = z0 + aidx;
                        atom_grad[(feat * natoms + i) * 3 + 0] += gi0;
                        atom_grad[(feat * natoms + j) * 3 + 0] += gj0;
                        atom_grad[(feat * natoms + k) * 3 + 0] += gk0;

                        atom_grad[(feat * natoms + i) * 3 + 1] += gi1;
                        atom_grad[(feat * natoms + j) * 3 + 1] += gj1;
                        atom_grad[(feat * natoms + k) * 3 + 1] += gk1;

                        atom_grad[(feat * natoms + i) * 3 + 2] += gi2;
                        atom_grad[(feat * natoms + j) * 3 + 2] += gj2;
                        atom_grad[(feat * natoms + k) * 3 + 2] += gk2;
                    }
                }
            }
        }

        // scatter into global rep/grad for center i (3-body block only)
        for (size_t off = 0; off < three_block_size; ++off) {
            rep[idx2(i, three_offset + off, rep_size)] += atom_rep[off];
        }
        for (size_t off = 0; off < three_block_size; ++off) {
            for (size_t a = 0; a < natoms; ++a) {
                for (size_t t = 0; t < 3; ++t) {
                    const double v = atom_grad[(off * natoms + a) * 3 + t];
                    if (v != 0.0) grad[gidx(i, three_offset + off, a, t, rep_size, natoms)] += v;
                }
            }
        }
    }
}

}  // namespace fchl19
}  // namespace kf
