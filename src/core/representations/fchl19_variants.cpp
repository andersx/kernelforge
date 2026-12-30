// Own header
#include "core/representations/fchl19_variants.hpp"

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
namespace fchl19::variants {

// ==================== String-to-enum conversion ====================

TwoBodyType two_body_type_from_string(const std::string &s) {
    if (s == "log_normal") return TwoBodyType::LogNormal;
    if (s == "gaussian_r") return TwoBodyType::GaussianR;
    if (s == "gaussian_log_r") return TwoBodyType::GaussianLogR;
    if (s == "gaussian_r_no_pow") return TwoBodyType::GaussianRNoPow;
    if (s == "bessel") return TwoBodyType::Bessel;
    throw std::invalid_argument("Unknown two_body_type: " + s);
}

ThreeBodyType three_body_type_from_string(const std::string &s) {
    if (s == "odd_fourier_rbar") return ThreeBodyType::OddFourier_Rbar;
    if (s == "cosine_rbar") return ThreeBodyType::CosineSeries_Rbar;
    if (s == "odd_fourier_split_r") return ThreeBodyType::OddFourier_SplitR;
    if (s == "cosine_split_r") return ThreeBodyType::CosineSeries_SplitR;
    if (s == "cosine_split_r_no_atm") return ThreeBodyType::CosineSeries_SplitR_NoATM;
    throw std::invalid_argument("Unknown three_body_type: " + s);
}

// ==================== Helper functions (file-local) ====================

// Map nuclear charges to element indices
static std::vector<int> build_elem_map(
    const int *nuclear_z, const std::vector<int> &elements, std::size_t natoms
) {
    std::unordered_map<int, int> z2idx;
    z2idx.reserve(elements.size() * 2);
    for (std::size_t j = 0; j < elements.size(); ++j)
        z2idx[elements[j]] = static_cast<int>(j);

    std::vector<int> elem_of_atom(natoms, -1);
    for (std::size_t i = 0; i < natoms; ++i) {
        auto it = z2idx.find(nuclear_z[i]);
        if (it == z2idx.end())
            throw std::runtime_error("nuclear_z contains an element not present in elements");
        elem_of_atom[i] = it->second;
    }
    return elem_of_atom;
}

// ==================== Rep size computation ====================

std::size_t compute_rep_size(
    std::size_t nelements, std::size_t nbasis2, std::size_t nbasis3, std::size_t nabasis,
    ThreeBodyType three_body_type, std::size_t nbasis3_minus
) {
    const std::size_t two_body = nelements * nbasis2;
    const std::size_t n_pairs = nelements * (nelements + 1) / 2;

    std::size_t three_body = 0;
    switch (three_body_type) {
        case ThreeBodyType::OddFourier_Rbar:
        case ThreeBodyType::CosineSeries_Rbar:
            three_body = n_pairs * nbasis3 * nabasis;
            break;
        case ThreeBodyType::OddFourier_SplitR:
        case ThreeBodyType::CosineSeries_SplitR:
        case ThreeBodyType::CosineSeries_SplitR_NoATM:
            if (nbasis3_minus == 0)
                throw std::invalid_argument("nbasis3_minus must be > 0 for SplitR variants");
            three_body = n_pairs * nbasis3 * nbasis3_minus * nabasis;
            break;
    }
    return two_body + three_body;
}

// ==================== Two-body forward implementations ====================

// T1: LogNormal (baseline FCHL19)
static void two_body_log_normal_forward(
    std::size_t natoms, std::size_t nbasis2, std::size_t nelements, const std::vector<double> &D,
    const std::vector<double> &rdecay2, const std::vector<double> &Rs2, double eta2,
    double two_body_decay, double rcut, const std::vector<int> &elem_of_atom, std::size_t rep_size,
    std::vector<double> &rep
) {
    // Precompute log(Rs2) and 1/Rs2
    std::vector<double> log_Rs2(nbasis2), inv_Rs2(nbasis2);
    for (std::size_t k = 0; k < nbasis2; ++k) {
        if (Rs2[k] <= 0.0) throw std::invalid_argument("All Rs2 must be > 0");
        log_Rs2[k] = std::log(Rs2[k]);
        inv_Rs2[k] = 1.0 / Rs2[k];
    }

#pragma omp parallel
    {
        std::vector<double> rep_local(natoms * rep_size, 0.0);

#pragma omp for schedule(dynamic) nowait
        for (long long ii = 0; ii < static_cast<long long>(natoms); ++ii) {
            const std::size_t i = static_cast<std::size_t>(ii);
            const int elem_i = elem_of_atom[i];
            for (std::size_t j = i + 1; j < natoms; ++j) {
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

                const std::size_t ch_j = static_cast<std::size_t>(elem_j) * nbasis2;
                const std::size_t ch_i = static_cast<std::size_t>(elem_i) * nbasis2;

                for (std::size_t k = 0; k < nbasis2; ++k) {
                    const double dlog = log_Rs2[k] - mu;
                    const double g = std::exp(-0.5 * dlog * dlog * inv_sigma_sq);
                    const double val = inv_pref * g * inv_Rs2[k];
                    rep_local[idx2(i, ch_j + k, rep_size)] += val;
                    rep_local[idx2(j, ch_i + k, rep_size)] += val;
                }
            }
        }

#pragma omp critical
        {
            for (std::size_t idx = 0; idx < natoms * rep_size; ++idx) {
                rep[idx] += rep_local[idx];
            }
        }
    }
}

// T2: Fixed-width Gaussian in r
static void two_body_gaussian_r_forward(
    std::size_t natoms, std::size_t nbasis2, std::size_t nelements, const std::vector<double> &D,
    const std::vector<double> &rdecay2, const std::vector<double> &Rs2, double eta2,
    double two_body_decay, double rcut, const std::vector<int> &elem_of_atom, std::size_t rep_size,
    std::vector<double> &rep
) {
#pragma omp parallel
    {
        std::vector<double> rep_local(natoms * rep_size, 0.0);

#pragma omp for schedule(dynamic) nowait
        for (long long ii = 0; ii < static_cast<long long>(natoms); ++ii) {
            const std::size_t i = static_cast<std::size_t>(ii);
            const int elem_i = elem_of_atom[i];
            for (std::size_t j = i + 1; j < natoms; ++j) {
                const int elem_j = elem_of_atom[j];
                const double rij = D[idx2(i, j, natoms)];
                if (rij > rcut) continue;

                const double decay_ij = rdecay2[idx2(i, j, natoms)];
                const double scaling = decay_ij / std::pow(rij, two_body_decay);

                const std::size_t ch_j = static_cast<std::size_t>(elem_j) * nbasis2;
                const std::size_t ch_i = static_cast<std::size_t>(elem_i) * nbasis2;

                for (std::size_t k = 0; k < nbasis2; ++k) {
                    const double dr = rij - Rs2[k];
                    const double val = scaling * std::exp(-eta2 * dr * dr);
                    rep_local[idx2(i, ch_j + k, rep_size)] += val;
                    rep_local[idx2(j, ch_i + k, rep_size)] += val;
                }
            }
        }

#pragma omp critical
        {
            for (std::size_t idx = 0; idx < natoms * rep_size; ++idx) {
                rep[idx] += rep_local[idx];
            }
        }
    }
}

// T3: Fixed-width Gaussian in ln(r)
static void two_body_gaussian_log_r_forward(
    std::size_t natoms, std::size_t nbasis2, std::size_t nelements, const std::vector<double> &D,
    const std::vector<double> &rdecay2, const std::vector<double> &Rs2, double eta2,
    double two_body_decay, double rcut, const std::vector<int> &elem_of_atom, std::size_t rep_size,
    std::vector<double> &rep
) {
    std::vector<double> log_Rs2(nbasis2);
    for (std::size_t k = 0; k < nbasis2; ++k) {
        if (Rs2[k] <= 0.0) throw std::invalid_argument("All Rs2 must be > 0");
        log_Rs2[k] = std::log(Rs2[k]);
    }

#pragma omp parallel
    {
        std::vector<double> rep_local(natoms * rep_size, 0.0);

#pragma omp for schedule(dynamic) nowait
        for (long long ii = 0; ii < static_cast<long long>(natoms); ++ii) {
            const std::size_t i = static_cast<std::size_t>(ii);
            const int elem_i = elem_of_atom[i];
            for (std::size_t j = i + 1; j < natoms; ++j) {
                const int elem_j = elem_of_atom[j];
                const double rij = D[idx2(i, j, natoms)];
                if (rij > rcut) continue;

                const double decay_ij = rdecay2[idx2(i, j, natoms)];
                const double scaling = decay_ij / std::pow(rij, two_body_decay);
                const double log_rij = std::log(rij);

                const std::size_t ch_j = static_cast<std::size_t>(elem_j) * nbasis2;
                const std::size_t ch_i = static_cast<std::size_t>(elem_i) * nbasis2;

                for (std::size_t k = 0; k < nbasis2; ++k) {
                    const double dlog = log_rij - log_Rs2[k];
                    const double val = scaling * std::exp(-eta2 * dlog * dlog);
                    rep_local[idx2(i, ch_j + k, rep_size)] += val;
                    rep_local[idx2(j, ch_i + k, rep_size)] += val;
                }
            }
        }

#pragma omp critical
        {
            for (std::size_t idx = 0; idx < natoms * rep_size; ++idx) {
                rep[idx] += rep_local[idx];
            }
        }
    }
}

// T4: Fixed-width Gaussian in r, no power-law decay
static void two_body_gaussian_r_no_pow_forward(
    std::size_t natoms, std::size_t nbasis2, std::size_t /* nelements */,
    const std::vector<double> &D, const std::vector<double> &rdecay2,
    const std::vector<double> &Rs2, double eta2, double /* two_body_decay */, double rcut,
    const std::vector<int> &elem_of_atom, std::size_t rep_size, std::vector<double> &rep
) {
#pragma omp parallel
    {
        std::vector<double> rep_local(natoms * rep_size, 0.0);

#pragma omp for schedule(dynamic) nowait
        for (long long ii = 0; ii < static_cast<long long>(natoms); ++ii) {
            const std::size_t i = static_cast<std::size_t>(ii);
            const int elem_i = elem_of_atom[i];
            for (std::size_t j = i + 1; j < natoms; ++j) {
                const int elem_j = elem_of_atom[j];
                const double rij = D[idx2(i, j, natoms)];
                if (rij > rcut) continue;

                const double decay_ij = rdecay2[idx2(i, j, natoms)];

                const std::size_t ch_j = static_cast<std::size_t>(elem_j) * nbasis2;
                const std::size_t ch_i = static_cast<std::size_t>(elem_i) * nbasis2;

                for (std::size_t k = 0; k < nbasis2; ++k) {
                    const double dr = rij - Rs2[k];
                    const double val = decay_ij * std::exp(-eta2 * dr * dr);
                    rep_local[idx2(i, ch_j + k, rep_size)] += val;
                    rep_local[idx2(j, ch_i + k, rep_size)] += val;
                }
            }
        }

#pragma omp critical
        {
            for (std::size_t idx = 0; idx < natoms * rep_size; ++idx) {
                rep[idx] += rep_local[idx];
            }
        }
    }
}

// T5: Radial Bessel basis
static void two_body_bessel_forward(
    std::size_t natoms, std::size_t nbasis2, std::size_t /* nelements */,
    const std::vector<double> &D, const std::vector<double> &rdecay2,
    const std::vector<double> & /* Rs2 */, double /* eta2 */, double /* two_body_decay */,
    double rcut, const std::vector<int> &elem_of_atom, std::size_t rep_size,
    std::vector<double> &rep
) {
    const double norm = std::sqrt(2.0 / rcut);
    const double pi_over_rcut = M_PI / rcut;

#pragma omp parallel
    {
        std::vector<double> rep_local(natoms * rep_size, 0.0);

#pragma omp for schedule(dynamic) nowait
        for (long long ii = 0; ii < static_cast<long long>(natoms); ++ii) {
            const std::size_t i = static_cast<std::size_t>(ii);
            const int elem_i = elem_of_atom[i];
            for (std::size_t j = i + 1; j < natoms; ++j) {
                const int elem_j = elem_of_atom[j];
                const double rij = D[idx2(i, j, natoms)];
                if (rij > rcut || rij < kf::EPS) continue;

                const double decay_ij = rdecay2[idx2(i, j, natoms)];
                const double inv_rij = 1.0 / rij;

                const std::size_t ch_j = static_cast<std::size_t>(elem_j) * nbasis2;
                const std::size_t ch_i = static_cast<std::size_t>(elem_i) * nbasis2;

                for (std::size_t k = 0; k < nbasis2; ++k) {
                    const double n_k = static_cast<double>(k + 1);
                    const double val =
                        decay_ij * norm * std::sin(n_k * pi_over_rcut * rij) * inv_rij;
                    rep_local[idx2(i, ch_j + k, rep_size)] += val;
                    rep_local[idx2(j, ch_i + k, rep_size)] += val;
                }
            }
        }

#pragma omp critical
        {
            for (std::size_t idx = 0; idx < natoms * rep_size; ++idx) {
                rep[idx] += rep_local[idx];
            }
        }
    }
}

// Dispatch two-body forward
static void two_body_forward(
    TwoBodyType type, std::size_t natoms, std::size_t nbasis2, std::size_t nelements,
    const std::vector<double> &D, const std::vector<double> &rdecay2,
    const std::vector<double> &Rs2, double eta2, double two_body_decay, double rcut,
    const std::vector<int> &elem_of_atom, std::size_t rep_size, std::vector<double> &rep
) {
    switch (type) {
        case TwoBodyType::LogNormal:
            two_body_log_normal_forward(
                natoms,
                nbasis2,
                nelements,
                D,
                rdecay2,
                Rs2,
                eta2,
                two_body_decay,
                rcut,
                elem_of_atom,
                rep_size,
                rep
            );
            break;
        case TwoBodyType::GaussianR:
            two_body_gaussian_r_forward(
                natoms,
                nbasis2,
                nelements,
                D,
                rdecay2,
                Rs2,
                eta2,
                two_body_decay,
                rcut,
                elem_of_atom,
                rep_size,
                rep
            );
            break;
        case TwoBodyType::GaussianLogR:
            two_body_gaussian_log_r_forward(
                natoms,
                nbasis2,
                nelements,
                D,
                rdecay2,
                Rs2,
                eta2,
                two_body_decay,
                rcut,
                elem_of_atom,
                rep_size,
                rep
            );
            break;
        case TwoBodyType::GaussianRNoPow:
            two_body_gaussian_r_no_pow_forward(
                natoms,
                nbasis2,
                nelements,
                D,
                rdecay2,
                Rs2,
                eta2,
                two_body_decay,
                rcut,
                elem_of_atom,
                rep_size,
                rep
            );
            break;
        case TwoBodyType::Bessel:
            two_body_bessel_forward(
                natoms,
                nbasis2,
                nelements,
                D,
                rdecay2,
                Rs2,
                eta2,
                two_body_decay,
                rcut,
                elem_of_atom,
                rep_size,
                rep
            );
            break;
    }
}

// ==================== Two-body gradient implementations ====================

// T1: LogNormal gradient (simplified exact derivative, no exp(s2)/pow(3/4))
static void two_body_log_normal_grad(
    std::size_t natoms, std::size_t nbasis2, const double *coords, const std::vector<double> &D,
    const std::vector<double> &rdecay2, const std::vector<double> &Rs2, double eta2,
    double two_body_decay, double rcut, const std::vector<int> &elem_of_atom, std::size_t rep_size,
    std::vector<double> &rep, std::vector<double> &grad
) {
    std::vector<double> log_Rs2(nbasis2), inv_Rs2(nbasis2);
    for (std::size_t k = 0; k < nbasis2; ++k) {
        if (Rs2[k] <= 0.0) throw std::invalid_argument("All Rs2 must be > 0");
        log_Rs2[k] = std::log(Rs2[k]);
        inv_Rs2[k] = 1.0 / Rs2[k];
    }

    const double inv_rcut = (rcut > 0.0) ? 1.0 / rcut : 0.0;

    for (std::size_t i = 0; i < natoms; ++i) {
        const int elem_i = elem_of_atom[i];
        for (std::size_t j = i + 1; j < natoms; ++j) {
            const int elem_j = elem_of_atom[j];
            const double rij = D[idx2(i, j, natoms)];
            if (rij > rcut) continue;
            const double rij2 = rij * rij;
            const double invr = 1.0 / rij;
            const double invr2 = invr * invr;
            const double s2 = std::log1p(eta2 * invr2);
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

            const double ux0 = (coords[3 * i + 0] - coords[3 * j + 0]) * invr;
            const double ux1 = (coords[3 * i + 1] - coords[3 * j + 1]) * invr;
            const double ux2 = (coords[3 * i + 2] - coords[3 * j + 2]) * invr;

            const std::size_t ch_j = static_cast<std::size_t>(elem_j) * nbasis2;
            const std::size_t ch_i = static_cast<std::size_t>(elem_i) * nbasis2;

            for (std::size_t k = 0; k < nbasis2; ++k) {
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

                const std::size_t feat_i = ch_j + k;
                const std::size_t feat_j = ch_i + k;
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
}

// T2: GaussianR gradient
static void two_body_gaussian_r_grad(
    std::size_t natoms, std::size_t nbasis2, const double *coords, const std::vector<double> &D,
    const std::vector<double> &rdecay2, const std::vector<double> &Rs2, double eta2,
    double two_body_decay, double rcut, const std::vector<int> &elem_of_atom, std::size_t rep_size,
    std::vector<double> &rep, std::vector<double> &grad
) {
    const double inv_rcut = (rcut > 0) ? 1.0 / rcut : 0.0;

    for (std::size_t i = 0; i < natoms; ++i) {
        const int elem_i = elem_of_atom[i];
        for (std::size_t j = i + 1; j < natoms; ++j) {
            const int elem_j = elem_of_atom[j];
            const double rij = D[idx2(i, j, natoms)];
            if (rij > rcut) continue;

            const double invr = 1.0 / rij;
            const double decay_ij = rdecay2[idx2(i, j, natoms)];
            const double rpow = std::pow(rij, -two_body_decay);

            const std::size_t ch_j = static_cast<std::size_t>(elem_j) * nbasis2;
            const std::size_t ch_i = static_cast<std::size_t>(elem_i) * nbasis2;

            // Compute values
            std::vector<double> vals(nbasis2);
            for (std::size_t k = 0; k < nbasis2; ++k) {
                const double dr = rij - Rs2[k];
                const double gauss = std::exp(-eta2 * dr * dr);
                vals[k] = decay_ij * rpow * gauss;
                rep[idx2(i, ch_j + k, rep_size)] += vals[k];
                rep[idx2(j, ch_i + k, rep_size)] += vals[k];
            }

            // Gradient: d/d(x_i_t)
            // dr/dx_i = (x_i - x_j)/r, so use dx = (x_i - x_j)
            for (int t = 0; t < 3; ++t) {
                const double dx = coords[3 * i + t] - coords[3 * j + t];  // x_i - x_j
                const double dx_over_r = dx * invr;                       // (x_i-x_j)/r = dr/dx_i

                const double ddecay_dr = -0.5 * M_PI * inv_rcut * std::sin(M_PI * rij * inv_rcut);
                const double ddecay = ddecay_dr * dx_over_r;

                // d(rpow)/dx_i = d(r^-p)/dr * dr/dx_i = -p * r^(-p-2) * dx
                const double drpow = -two_body_decay * std::pow(rij, -(two_body_decay + 2.0)) * dx;

                for (std::size_t k = 0; k < nbasis2; ++k) {
                    const double dr = rij - Rs2[k];
                    const double gauss = std::exp(-eta2 * dr * dr);

                    // d(gauss)/dx_i = d(gauss)/dr * dr/dx_i
                    //               = gauss * (-2*eta2*dr) * dx/r
                    const double dgauss = gauss * (-2.0 * eta2 * dr) * dx_over_r;

                    // Product rule: d(decay * rpow * gauss)/dx_i
                    const double part =
                        ddecay * rpow * gauss + decay_ij * drpow * gauss + decay_ij * rpow * dgauss;

                    std::size_t feat_i = ch_j + k;
                    std::size_t feat_j = ch_i + k;
                    grad[gidx(i, feat_i, i, (std::size_t)t, rep_size, natoms)] += part;
                    grad[gidx(i, feat_i, j, (std::size_t)t, rep_size, natoms)] -= part;
                    grad[gidx(j, feat_j, j, (std::size_t)t, rep_size, natoms)] -= part;
                    grad[gidx(j, feat_j, i, (std::size_t)t, rep_size, natoms)] += part;
                }
            }
        }
    }
}

// T3: GaussianLogR gradient
static void two_body_gaussian_log_r_grad(
    std::size_t natoms, std::size_t nbasis2, const double *coords, const std::vector<double> &D,
    const std::vector<double> &rdecay2, const std::vector<double> &Rs2, double eta2,
    double two_body_decay, double rcut, const std::vector<int> &elem_of_atom, std::size_t rep_size,
    std::vector<double> &rep, std::vector<double> &grad
) {
    const double inv_rcut = (rcut > 0) ? 1.0 / rcut : 0.0;

    std::vector<double> log_Rs2(nbasis2);
    for (std::size_t k = 0; k < nbasis2; ++k) {
        if (Rs2[k] <= 0.0) throw std::invalid_argument("All Rs2 must be > 0");
        log_Rs2[k] = std::log(Rs2[k]);
    }

    for (std::size_t i = 0; i < natoms; ++i) {
        const int elem_i = elem_of_atom[i];
        for (std::size_t j = i + 1; j < natoms; ++j) {
            const int elem_j = elem_of_atom[j];
            const double rij = D[idx2(i, j, natoms)];
            if (rij > rcut) continue;

            const double invr = 1.0 / rij;
            const double decay_ij = rdecay2[idx2(i, j, natoms)];
            const double rpow = std::pow(rij, -two_body_decay);
            const double log_rij = std::log(rij);

            const std::size_t ch_j = static_cast<std::size_t>(elem_j) * nbasis2;
            const std::size_t ch_i = static_cast<std::size_t>(elem_i) * nbasis2;

            // Compute values
            for (std::size_t k = 0; k < nbasis2; ++k) {
                const double dlog = log_rij - log_Rs2[k];
                const double gauss = std::exp(-eta2 * dlog * dlog);
                const double val = decay_ij * rpow * gauss;
                rep[idx2(i, ch_j + k, rep_size)] += val;
                rep[idx2(j, ch_i + k, rep_size)] += val;
            }

            // Gradient: dr/dx_i = (x_i - x_j)/r
            for (int t = 0; t < 3; ++t) {
                const double dx = coords[3 * i + t] - coords[3 * j + t];  // x_i - x_j
                const double dx_over_r = dx * invr;

                const double ddecay_dr = -0.5 * M_PI * inv_rcut * std::sin(M_PI * rij * inv_rcut);
                const double ddecay = ddecay_dr * dx_over_r;
                const double drpow = -two_body_decay * std::pow(rij, -(two_body_decay + 2.0)) * dx;

                for (std::size_t k = 0; k < nbasis2; ++k) {
                    const double dlog = log_rij - log_Rs2[k];
                    const double gauss = std::exp(-eta2 * dlog * dlog);

                    // d(gauss)/dx_i = gauss * (-2*eta2*dlog) * d(log_r)/dx_i
                    // d(log_r)/dx_i = (x_i-x_j)/r^2
                    const double dgauss = gauss * (-2.0 * eta2 * dlog) * dx * invr * invr;

                    const double part =
                        ddecay * rpow * gauss + decay_ij * drpow * gauss + decay_ij * rpow * dgauss;

                    std::size_t feat_i = ch_j + k;
                    std::size_t feat_j = ch_i + k;
                    grad[gidx(i, feat_i, i, (std::size_t)t, rep_size, natoms)] += part;
                    grad[gidx(i, feat_i, j, (std::size_t)t, rep_size, natoms)] -= part;
                    grad[gidx(j, feat_j, j, (std::size_t)t, rep_size, natoms)] -= part;
                    grad[gidx(j, feat_j, i, (std::size_t)t, rep_size, natoms)] += part;
                }
            }
        }
    }
}

// T4: GaussianRNoPow gradient
static void two_body_gaussian_r_no_pow_grad(
    std::size_t natoms, std::size_t nbasis2, const double *coords, const std::vector<double> &D,
    const std::vector<double> &rdecay2, const std::vector<double> &Rs2, double eta2,
    double /* two_body_decay */, double rcut, const std::vector<int> &elem_of_atom,
    std::size_t rep_size, std::vector<double> &rep, std::vector<double> &grad
) {
    const double inv_rcut = (rcut > 0) ? 1.0 / rcut : 0.0;

    for (std::size_t i = 0; i < natoms; ++i) {
        const int elem_i = elem_of_atom[i];
        for (std::size_t j = i + 1; j < natoms; ++j) {
            const int elem_j = elem_of_atom[j];
            const double rij = D[idx2(i, j, natoms)];
            if (rij > rcut) continue;

            const double invr = 1.0 / rij;
            const double decay_ij = rdecay2[idx2(i, j, natoms)];

            const std::size_t ch_j = static_cast<std::size_t>(elem_j) * nbasis2;
            const std::size_t ch_i = static_cast<std::size_t>(elem_i) * nbasis2;

            for (std::size_t k = 0; k < nbasis2; ++k) {
                const double dr = rij - Rs2[k];
                const double gauss = std::exp(-eta2 * dr * dr);
                const double val = decay_ij * gauss;
                rep[idx2(i, ch_j + k, rep_size)] += val;
                rep[idx2(j, ch_i + k, rep_size)] += val;
            }

            for (int t = 0; t < 3; ++t) {
                const double dx = coords[3 * i + t] - coords[3 * j + t];  // x_i - x_j
                const double dx_over_r = dx * invr;

                const double ddecay_dr = -0.5 * M_PI * inv_rcut * std::sin(M_PI * rij * inv_rcut);
                const double ddecay = ddecay_dr * dx_over_r;

                for (std::size_t k = 0; k < nbasis2; ++k) {
                    const double dr = rij - Rs2[k];
                    const double gauss = std::exp(-eta2 * dr * dr);
                    const double dgauss = gauss * (-2.0 * eta2 * dr) * dx_over_r;

                    // No rpow term: d(decay * gauss)/dx_i
                    const double part = ddecay * gauss + decay_ij * dgauss;

                    std::size_t feat_i = ch_j + k;
                    std::size_t feat_j = ch_i + k;
                    grad[gidx(i, feat_i, i, (std::size_t)t, rep_size, natoms)] += part;
                    grad[gidx(i, feat_i, j, (std::size_t)t, rep_size, natoms)] -= part;
                    grad[gidx(j, feat_j, j, (std::size_t)t, rep_size, natoms)] -= part;
                    grad[gidx(j, feat_j, i, (std::size_t)t, rep_size, natoms)] += part;
                }
            }
        }
    }
}

// T5: Bessel gradient
static void two_body_bessel_grad(
    std::size_t natoms, std::size_t nbasis2, const double *coords, const std::vector<double> &D,
    const std::vector<double> &rdecay2, const std::vector<double> & /* Rs2 */, double /* eta2 */,
    double /* two_body_decay */, double rcut, const std::vector<int> &elem_of_atom,
    std::size_t rep_size, std::vector<double> &rep, std::vector<double> &grad
) {
    const double norm = std::sqrt(2.0 / rcut);
    const double pi_over_rcut = M_PI / rcut;
    const double inv_rcut = (rcut > 0) ? 1.0 / rcut : 0.0;

    for (std::size_t i = 0; i < natoms; ++i) {
        const int elem_i = elem_of_atom[i];
        for (std::size_t j = i + 1; j < natoms; ++j) {
            const int elem_j = elem_of_atom[j];
            const double rij = D[idx2(i, j, natoms)];
            if (rij > rcut || rij < kf::EPS) continue;

            const double invr = 1.0 / rij;
            const double invr2 = invr * invr;
            const double decay_ij = rdecay2[idx2(i, j, natoms)];

            const std::size_t ch_j = static_cast<std::size_t>(elem_j) * nbasis2;
            const std::size_t ch_i = static_cast<std::size_t>(elem_i) * nbasis2;

            // Values
            for (std::size_t k = 0; k < nbasis2; ++k) {
                const double n_k = static_cast<double>(k + 1);
                const double sval = std::sin(n_k * pi_over_rcut * rij);
                const double val = decay_ij * norm * sval * invr;
                rep[idx2(i, ch_j + k, rep_size)] += val;
                rep[idx2(j, ch_i + k, rep_size)] += val;
            }

            // Gradient: dr/dx_i = (x_i - x_j)/r
            for (int t = 0; t < 3; ++t) {
                const double dx = coords[3 * i + t] - coords[3 * j + t];  // x_i - x_j
                const double dx_over_r = dx * invr;

                const double ddecay_dr = -0.5 * M_PI * inv_rcut * std::sin(M_PI * rij * inv_rcut);
                const double ddecay = ddecay_dr * dx_over_r;

                for (std::size_t k = 0; k < nbasis2; ++k) {
                    const double n_k = static_cast<double>(k + 1);
                    const double arg = n_k * pi_over_rcut * rij;
                    const double sval = std::sin(arg);
                    const double cval = std::cos(arg);
                    const double bessel_val = norm * sval * invr;

                    // d(sin(n*pi*r/rc)/r) / dr = (n*pi/rc * cos(arg) * r - sin(arg)) / r^2
                    //                           = n*pi/rc * cos(arg)/r - sin(arg)/r^2
                    const double dbessel_dr =
                        norm * (n_k * pi_over_rcut * cval * invr - sval * invr2);
                    const double dbessel = dbessel_dr * dx_over_r;

                    const double part = ddecay * bessel_val + decay_ij * dbessel;

                    std::size_t feat_i = ch_j + k;
                    std::size_t feat_j = ch_i + k;
                    grad[gidx(i, feat_i, i, (std::size_t)t, rep_size, natoms)] += part;
                    grad[gidx(i, feat_i, j, (std::size_t)t, rep_size, natoms)] -= part;
                    grad[gidx(j, feat_j, j, (std::size_t)t, rep_size, natoms)] -= part;
                    grad[gidx(j, feat_j, i, (std::size_t)t, rep_size, natoms)] += part;
                }
            }
        }
    }
}

// Dispatch two-body gradient
static void two_body_grad(
    TwoBodyType type, std::size_t natoms, std::size_t nbasis2, const double *coords,
    const std::vector<double> &D, const std::vector<double> &rdecay2,
    const std::vector<double> &Rs2, double eta2, double two_body_decay, double rcut,
    const std::vector<int> &elem_of_atom, std::size_t rep_size, std::vector<double> &rep,
    std::vector<double> &grad
) {
    switch (type) {
        case TwoBodyType::LogNormal:
            two_body_log_normal_grad(
                natoms,
                nbasis2,
                coords,
                D,
                rdecay2,
                Rs2,
                eta2,
                two_body_decay,
                rcut,
                elem_of_atom,
                rep_size,
                rep,
                grad
            );
            break;
        case TwoBodyType::GaussianR:
            two_body_gaussian_r_grad(
                natoms,
                nbasis2,
                coords,
                D,
                rdecay2,
                Rs2,
                eta2,
                two_body_decay,
                rcut,
                elem_of_atom,
                rep_size,
                rep,
                grad
            );
            break;
        case TwoBodyType::GaussianLogR:
            two_body_gaussian_log_r_grad(
                natoms,
                nbasis2,
                coords,
                D,
                rdecay2,
                Rs2,
                eta2,
                two_body_decay,
                rcut,
                elem_of_atom,
                rep_size,
                rep,
                grad
            );
            break;
        case TwoBodyType::GaussianRNoPow:
            two_body_gaussian_r_no_pow_grad(
                natoms,
                nbasis2,
                coords,
                D,
                rdecay2,
                Rs2,
                eta2,
                two_body_decay,
                rcut,
                elem_of_atom,
                rep_size,
                rep,
                grad
            );
            break;
        case TwoBodyType::Bessel:
            two_body_bessel_grad(
                natoms,
                nbasis2,
                coords,
                D,
                rdecay2,
                Rs2,
                eta2,
                two_body_decay,
                rcut,
                elem_of_atom,
                rep_size,
                rep,
                grad
            );
            break;
    }
}

// ==================== Three-body forward (A1 baseline only for now) ====================

// A1: OddFourier + Rbar + ATM (ported from existing fchl19_repr.cpp)
static void three_body_a1_forward(
    std::size_t natoms, std::size_t nelements, std::size_t nbasis2, std::size_t nbasis3,
    std::size_t nabasis, const double *coords, const std::vector<double> &D,
    const std::vector<double> &rdecay3, const std::vector<double> &Rs3, double eta3, double zeta,
    double acut, double three_body_decay, double three_body_weight,
    const std::vector<int> &elem_of_atom, std::size_t rep_size, std::vector<double> &rep
) {
    const std::size_t three_offset = nelements * nbasis2;
    const std::size_t n_harm = nabasis / 2;

    // Precompute angular weights
    std::vector<double> ang_w(n_harm);
    for (std::size_t l = 0; l < n_harm; ++l) {
        const double t = zeta * static_cast<double>(2 * l + 1);
        ang_w[l] = 2.0 * std::exp(-0.5 * t * t);
    }

#pragma omp parallel for schedule(dynamic)
    for (std::size_t i = 0; i < natoms; ++i) {
        std::vector<double> angular(nabasis);

        const double *rb = &coords[3 * i];
        for (std::size_t j = 0; j + 1 < natoms; ++j) {
            if (j == i) continue;
            const double rij = D[idx2(i, j, natoms)];
            if (rij > acut) continue;
            const int elem_j = elem_of_atom[j];
            const double *ra = &coords[3 * j];

            const double inv_rij = 1.0 / std::max(rij, kf::EPS);
            const double eij0 = (ra[0] - rb[0]) * inv_rij;
            const double eij1 = (ra[1] - rb[1]) * inv_rij;
            const double eij2 = (ra[2] - rb[2]) * inv_rij;

            for (std::size_t k = j + 1; k < natoms; ++k) {
                if (k == i) continue;
                const double rik = D[idx2(i, k, natoms)];
                if (rik > acut) continue;
                const int elem_k = elem_of_atom[k];
                const double *rc = &coords[3 * k];

                const double inv_rik = 1.0 / std::max(rik, kf::EPS);
                const double eik0 = (rc[0] - rb[0]) * inv_rik;
                const double eik1 = (rc[1] - rb[1]) * inv_rik;
                const double eik2 = (rc[2] - rb[2]) * inv_rik;

                const double rjk = D[idx2(j, k, natoms)];
                const double inv_rjk = 1.0 / std::max(rjk, kf::EPS);
                const double ejk0 = (rc[0] - ra[0]) * inv_rjk;
                const double ejk1 = (rc[1] - ra[1]) * inv_rjk;
                const double ejk2 = (rc[2] - ra[2]) * inv_rjk;

                double cos_i = eij0 * eik0 + eij1 * eik1 + eij2 * eik2;
                cos_i = std::max(-1.0, std::min(1.0, cos_i));
                const double cos_j = -(eij0 * ejk0 + eij1 * ejk1 + eij2 * ejk2);
                const double cos_k = eik0 * ejk0 + eik1 * ejk1 + eik2 * ejk2;

                // ATM factor
                const double denom = std::pow(std::max(rik * rij * rjk, kf::EPS), three_body_decay);
                const double ksi3 =
                    (1.0 + 3.0 * cos_i * cos_j * cos_k) * (three_body_weight / denom);

                // Angular basis via cross-product sin(theta) + Chebyshev recurrence
                const double sin_i = sin_from_unit_vectors(eij0, eij1, eij2, eik0, eik1, eik2);
                eval_odd_fourier_values(cos_i, sin_i, ang_w, nabasis, angular);

                const std::size_t pair_idx = pair_index(nelements, elem_j, elem_k);
                const std::size_t base = three_offset + pair_idx * (nbasis3 * nabasis);

                const double decay_ij = rdecay3[idx2(i, j, natoms)];
                const double decay_ik = rdecay3[idx2(i, k, natoms)];
                const double rbar = 0.5 * (rij + rik);

                for (std::size_t l = 0; l < nbasis3; ++l) {
                    const double dr = rbar - Rs3[l];
                    const double radial_l = std::exp(-eta3 * dr * dr) * decay_ij * decay_ik;
                    const double scale = radial_l * ksi3;
                    const std::size_t z = base + l * nabasis;
                    double *dst = &rep[idx2(i, z, rep_size)];
                    for (std::size_t t = 0; t < nabasis; ++t)
                        dst[t] += angular[t] * scale;
                }
            }
        }
    }
}

// A2: CosineSeries + Rbar + ATM
// Angular basis: A[m] = cos(m * theta_i), m = 0, 1, ..., nabasis-1
// dA[m]/d(cos_theta) = -m * sin(m * theta_i)  (chain rule via Chebyshev)
static void three_body_a2_forward(
    std::size_t natoms, std::size_t nelements, std::size_t nbasis2, std::size_t nbasis3,
    std::size_t nabasis, const double *coords, const std::vector<double> &D,
    const std::vector<double> &rdecay3, const std::vector<double> &Rs3, double eta3, double acut,
    double three_body_decay, double three_body_weight, const std::vector<int> &elem_of_atom,
    std::size_t rep_size, std::vector<double> &rep
) {
    const std::size_t three_offset = nelements * nbasis2;

#pragma omp parallel for schedule(dynamic)
    for (std::size_t i = 0; i < natoms; ++i) {
        std::vector<double> angular(nabasis);

        const double *rb = &coords[3 * i];
        for (std::size_t j = 0; j + 1 < natoms; ++j) {
            if (j == i) continue;
            const double rij = D[idx2(i, j, natoms)];
            if (rij > acut) continue;
            const int elem_j = elem_of_atom[j];
            const double *ra = &coords[3 * j];

            const double inv_rij = 1.0 / std::max(rij, kf::EPS);
            const double eij0 = (ra[0] - rb[0]) * inv_rij;
            const double eij1 = (ra[1] - rb[1]) * inv_rij;
            const double eij2 = (ra[2] - rb[2]) * inv_rij;

            for (std::size_t k = j + 1; k < natoms; ++k) {
                if (k == i) continue;
                const double rik = D[idx2(i, k, natoms)];
                if (rik > acut) continue;
                const int elem_k = elem_of_atom[k];
                const double *rc = &coords[3 * k];

                const double inv_rik = 1.0 / std::max(rik, kf::EPS);
                const double eik0 = (rc[0] - rb[0]) * inv_rik;
                const double eik1 = (rc[1] - rb[1]) * inv_rik;
                const double eik2 = (rc[2] - rb[2]) * inv_rik;

                const double rjk = D[idx2(j, k, natoms)];
                const double inv_rjk = 1.0 / std::max(rjk, kf::EPS);
                const double ejk0 = (rc[0] - ra[0]) * inv_rjk;
                const double ejk1 = (rc[1] - ra[1]) * inv_rjk;
                const double ejk2 = (rc[2] - ra[2]) * inv_rjk;

                double cos_i = eij0 * eik0 + eij1 * eik1 + eij2 * eik2;
                cos_i = std::max(-1.0, std::min(1.0, cos_i));
                const double cos_j = -(eij0 * ejk0 + eij1 * ejk1 + eij2 * ejk2);
                const double cos_k = eik0 * ejk0 + eik1 * ejk1 + eik2 * ejk2;

                // ATM factor
                const double denom = std::pow(std::max(rik * rij * rjk, kf::EPS), three_body_decay);
                const double ksi3 =
                    (1.0 + 3.0 * cos_i * cos_j * cos_k) * (three_body_weight / denom);

                // Cosine series angular basis via Chebyshev recurrence
                // T_0(x)=1, T_1(x)=x, T_n(x)=2x*T_{n-1} - T_{n-2}
                if (nabasis > 0) angular[0] = 1.0;
                if (nabasis > 1) angular[1] = cos_i;
                for (std::size_t m = 2; m < nabasis; ++m) {
                    angular[m] = 2.0 * cos_i * angular[m - 1] - angular[m - 2];
                }

                const std::size_t pair_idx = pair_index(nelements, elem_j, elem_k);
                const std::size_t base = three_offset + pair_idx * (nbasis3 * nabasis);

                const double decay_ij = rdecay3[idx2(i, j, natoms)];
                const double decay_ik = rdecay3[idx2(i, k, natoms)];
                const double rbar = 0.5 * (rij + rik);

                for (std::size_t l = 0; l < nbasis3; ++l) {
                    const double dr = rbar - Rs3[l];
                    const double radial_l = std::exp(-eta3 * dr * dr) * decay_ij * decay_ik;
                    const double scale = radial_l * ksi3;
                    const std::size_t z = base + l * nabasis;
                    double *dst = &rep[idx2(i, z, rep_size)];
                    for (std::size_t t = 0; t < nabasis; ++t)
                        dst[t] += angular[t] * scale;
                }
            }
        }
    }
}

// A3: OddFourier + SplitR + ATM
// Same angular as A1 but radial uses r_plus = rij+rik and r_minus = |rij-rik|
static void three_body_a3_forward(
    std::size_t natoms, std::size_t nelements, std::size_t nbasis2, std::size_t nbasis3,
    std::size_t nbasis3_minus, std::size_t nabasis, const double *coords,
    const std::vector<double> &D, const std::vector<double> &rdecay3,
    const std::vector<double> &Rs3, const std::vector<double> &Rs3_minus, double eta3,
    double eta3_minus, double zeta, double acut, double three_body_decay, double three_body_weight,
    const std::vector<int> &elem_of_atom, std::size_t rep_size, std::vector<double> &rep
) {
    const std::size_t three_offset = nelements * nbasis2;
    const std::size_t n_harm = nabasis / 2;

    // Precompute angular weights (same as A1)
    std::vector<double> ang_w(n_harm);
    for (std::size_t l = 0; l < n_harm; ++l) {
        const double t = zeta * static_cast<double>(2 * l + 1);
        ang_w[l] = 2.0 * std::exp(-0.5 * t * t);
    }

#pragma omp parallel for schedule(dynamic)
    for (std::size_t i = 0; i < natoms; ++i) {
        std::vector<double> angular(nabasis);

        const double *rb = &coords[3 * i];
        for (std::size_t j = 0; j + 1 < natoms; ++j) {
            if (j == i) continue;
            const double rij = D[idx2(i, j, natoms)];
            if (rij > acut) continue;
            const int elem_j = elem_of_atom[j];
            const double *ra = &coords[3 * j];

            const double inv_rij = 1.0 / std::max(rij, kf::EPS);
            const double eij0 = (ra[0] - rb[0]) * inv_rij;
            const double eij1 = (ra[1] - rb[1]) * inv_rij;
            const double eij2 = (ra[2] - rb[2]) * inv_rij;

            for (std::size_t k = j + 1; k < natoms; ++k) {
                if (k == i) continue;
                const double rik = D[idx2(i, k, natoms)];
                if (rik > acut) continue;
                const int elem_k = elem_of_atom[k];
                const double *rc = &coords[3 * k];

                const double inv_rik = 1.0 / std::max(rik, kf::EPS);
                const double eik0 = (rc[0] - rb[0]) * inv_rik;
                const double eik1 = (rc[1] - rb[1]) * inv_rik;
                const double eik2 = (rc[2] - rb[2]) * inv_rik;

                const double rjk = D[idx2(j, k, natoms)];
                const double inv_rjk = 1.0 / std::max(rjk, kf::EPS);
                const double ejk0 = (rc[0] - ra[0]) * inv_rjk;
                const double ejk1 = (rc[1] - ra[1]) * inv_rjk;
                const double ejk2 = (rc[2] - ra[2]) * inv_rjk;

                double cos_i = eij0 * eik0 + eij1 * eik1 + eij2 * eik2;
                cos_i = std::max(-1.0, std::min(1.0, cos_i));
                const double cos_j = -(eij0 * ejk0 + eij1 * ejk1 + eij2 * ejk2);
                const double cos_k = eik0 * ejk0 + eik1 * ejk1 + eik2 * ejk2;

                // ATM factor
                const double denom = std::pow(std::max(rik * rij * rjk, kf::EPS), three_body_decay);
                const double ksi3 =
                    (1.0 + 3.0 * cos_i * cos_j * cos_k) * (three_body_weight / denom);

                // OddFourier angular basis (cross-product sin_i + Chebyshev)
                const double sin_i = sin_from_unit_vectors(eij0, eij1, eij2, eik0, eik1, eik2);
                eval_odd_fourier_values(cos_i, sin_i, ang_w, nabasis, angular);

                const std::size_t pair_idx = pair_index(nelements, elem_j, elem_k);
                const std::size_t base =
                    three_offset + pair_idx * (nbasis3 * nbasis3_minus * nabasis);

                const double decay_ij = rdecay3[idx2(i, j, natoms)];
                const double decay_ik = rdecay3[idx2(i, k, natoms)];
                const double r_plus = rij + rik;
                const double r_minus = std::abs(rij - rik);

                for (std::size_t l1 = 0; l1 < nbasis3; ++l1) {
                    const double dp = r_plus - Rs3[l1];
                    const double phi_p = std::exp(-eta3 * dp * dp);
                    for (std::size_t l2 = 0; l2 < nbasis3_minus; ++l2) {
                        const double dm = r_minus - Rs3_minus[l2];
                        const double phi_m = std::exp(-eta3_minus * dm * dm);
                        const double radial = phi_p * phi_m * decay_ij * decay_ik;
                        const double scale = radial * ksi3;
                        const std::size_t z = base + (l1 * nbasis3_minus + l2) * nabasis;
                        double *dst = &rep[idx2(i, z, rep_size)];
                        for (std::size_t t = 0; t < nabasis; ++t)
                            dst[t] += angular[t] * scale;
                    }
                }
            }
        }
    }
}

// A4: CosineSeries + SplitR + ATM
static void three_body_a4_forward(
    std::size_t natoms, std::size_t nelements, std::size_t nbasis2, std::size_t nbasis3,
    std::size_t nbasis3_minus, std::size_t nabasis, const double *coords,
    const std::vector<double> &D, const std::vector<double> &rdecay3,
    const std::vector<double> &Rs3, const std::vector<double> &Rs3_minus, double eta3,
    double eta3_minus, double acut, double three_body_decay, double three_body_weight,
    const std::vector<int> &elem_of_atom, std::size_t rep_size, std::vector<double> &rep
) {
    const std::size_t three_offset = nelements * nbasis2;

#pragma omp parallel for schedule(dynamic)
    for (std::size_t i = 0; i < natoms; ++i) {
        std::vector<double> angular(nabasis);

        const double *rb = &coords[3 * i];
        for (std::size_t j = 0; j + 1 < natoms; ++j) {
            if (j == i) continue;
            const double rij = D[idx2(i, j, natoms)];
            if (rij > acut) continue;
            const int elem_j = elem_of_atom[j];
            const double *ra = &coords[3 * j];

            const double inv_rij = 1.0 / std::max(rij, kf::EPS);
            const double eij0 = (ra[0] - rb[0]) * inv_rij;
            const double eij1 = (ra[1] - rb[1]) * inv_rij;
            const double eij2 = (ra[2] - rb[2]) * inv_rij;

            for (std::size_t k = j + 1; k < natoms; ++k) {
                if (k == i) continue;
                const double rik = D[idx2(i, k, natoms)];
                if (rik > acut) continue;
                const int elem_k = elem_of_atom[k];
                const double *rc = &coords[3 * k];

                const double inv_rik = 1.0 / std::max(rik, kf::EPS);
                const double eik0 = (rc[0] - rb[0]) * inv_rik;
                const double eik1 = (rc[1] - rb[1]) * inv_rik;
                const double eik2 = (rc[2] - rb[2]) * inv_rik;

                const double rjk = D[idx2(j, k, natoms)];
                const double inv_rjk = 1.0 / std::max(rjk, kf::EPS);
                const double ejk0 = (rc[0] - ra[0]) * inv_rjk;
                const double ejk1 = (rc[1] - ra[1]) * inv_rjk;
                const double ejk2 = (rc[2] - ra[2]) * inv_rjk;

                double cos_i = eij0 * eik0 + eij1 * eik1 + eij2 * eik2;
                cos_i = std::max(-1.0, std::min(1.0, cos_i));
                const double cos_j = -(eij0 * ejk0 + eij1 * ejk1 + eij2 * ejk2);
                const double cos_k = eik0 * ejk0 + eik1 * ejk1 + eik2 * ejk2;

                // ATM factor
                const double denom = std::pow(std::max(rik * rij * rjk, kf::EPS), three_body_decay);
                const double ksi3 =
                    (1.0 + 3.0 * cos_i * cos_j * cos_k) * (three_body_weight / denom);

                // Cosine series angular basis (Chebyshev)
                if (nabasis > 0) angular[0] = 1.0;
                if (nabasis > 1) angular[1] = cos_i;
                for (std::size_t m = 2; m < nabasis; ++m)
                    angular[m] = 2.0 * cos_i * angular[m - 1] - angular[m - 2];

                const std::size_t pair_idx = pair_index(nelements, elem_j, elem_k);
                const std::size_t base =
                    three_offset + pair_idx * (nbasis3 * nbasis3_minus * nabasis);

                const double decay_ij = rdecay3[idx2(i, j, natoms)];
                const double decay_ik = rdecay3[idx2(i, k, natoms)];
                const double r_plus = rij + rik;
                const double r_minus = std::abs(rij - rik);

                for (std::size_t l1 = 0; l1 < nbasis3; ++l1) {
                    const double dp = r_plus - Rs3[l1];
                    const double phi_p = std::exp(-eta3 * dp * dp);
                    for (std::size_t l2 = 0; l2 < nbasis3_minus; ++l2) {
                        const double dm = r_minus - Rs3_minus[l2];
                        const double phi_m = std::exp(-eta3_minus * dm * dm);
                        const double radial = phi_p * phi_m * decay_ij * decay_ik;
                        const double scale = radial * ksi3;
                        const std::size_t z = base + (l1 * nbasis3_minus + l2) * nabasis;
                        double *dst = &rep[idx2(i, z, rep_size)];
                        for (std::size_t t = 0; t < nabasis; ++t)
                            dst[t] += angular[t] * scale;
                    }
                }
            }
        }
    }
}

// A5: CosineSeries + SplitR, ATM factor = 1
static void three_body_a5_forward(
    std::size_t natoms, std::size_t nelements, std::size_t nbasis2, std::size_t nbasis3,
    std::size_t nbasis3_minus, std::size_t nabasis, const double *coords,
    const std::vector<double> &D, const std::vector<double> &rdecay3,
    const std::vector<double> &Rs3, const std::vector<double> &Rs3_minus, double eta3,
    double eta3_minus, double acut, double three_body_weight, const std::vector<int> &elem_of_atom,
    std::size_t rep_size, std::vector<double> &rep
) {
    const std::size_t three_offset = nelements * nbasis2;

#pragma omp parallel for schedule(dynamic)
    for (std::size_t i = 0; i < natoms; ++i) {
        std::vector<double> angular(nabasis);

        const double *rb = &coords[3 * i];
        for (std::size_t j = 0; j + 1 < natoms; ++j) {
            if (j == i) continue;
            const double rij = D[idx2(i, j, natoms)];
            if (rij > acut) continue;
            const int elem_j = elem_of_atom[j];
            const double *ra = &coords[3 * j];

            const double inv_rij = 1.0 / std::max(rij, kf::EPS);
            const double eij0 = (ra[0] - rb[0]) * inv_rij;
            const double eij1 = (ra[1] - rb[1]) * inv_rij;
            const double eij2 = (ra[2] - rb[2]) * inv_rij;

            for (std::size_t k = j + 1; k < natoms; ++k) {
                if (k == i) continue;
                const double rik = D[idx2(i, k, natoms)];
                if (rik > acut) continue;
                const int elem_k = elem_of_atom[k];
                const double *rc = &coords[3 * k];

                const double inv_rik = 1.0 / std::max(rik, kf::EPS);
                const double eik0 = (rc[0] - rb[0]) * inv_rik;
                const double eik1 = (rc[1] - rb[1]) * inv_rik;
                const double eik2 = (rc[2] - rb[2]) * inv_rik;

                double cos_i = eij0 * eik0 + eij1 * eik1 + eij2 * eik2;
                cos_i = std::max(-1.0, std::min(1.0, cos_i));

                // Cosine series angular basis (Chebyshev)
                if (nabasis > 0) angular[0] = 1.0;
                if (nabasis > 1) angular[1] = cos_i;
                for (std::size_t m = 2; m < nabasis; ++m)
                    angular[m] = 2.0 * cos_i * angular[m - 1] - angular[m - 2];

                const std::size_t pair_idx = pair_index(nelements, elem_j, elem_k);
                const std::size_t base =
                    three_offset + pair_idx * (nbasis3 * nbasis3_minus * nabasis);

                const double decay_ij = rdecay3[idx2(i, j, natoms)];
                const double decay_ik = rdecay3[idx2(i, k, natoms)];
                const double r_plus = rij + rik;
                const double r_minus = std::abs(rij - rik);

                for (std::size_t l1 = 0; l1 < nbasis3; ++l1) {
                    const double dp = r_plus - Rs3[l1];
                    const double phi_p = std::exp(-eta3 * dp * dp);
                    for (std::size_t l2 = 0; l2 < nbasis3_minus; ++l2) {
                        const double dm = r_minus - Rs3_minus[l2];
                        const double phi_m = std::exp(-eta3_minus * dm * dm);
                        const double radial = phi_p * phi_m * decay_ij * decay_ik;
                        const double scale = radial * three_body_weight;
                        const std::size_t z = base + (l1 * nbasis3_minus + l2) * nabasis;
                        double *dst = &rep[idx2(i, z, rep_size)];
                        for (std::size_t t = 0; t < nabasis; ++t)
                            dst[t] += angular[t] * scale;
                    }
                }
            }
        }
    }
}

// Dispatch three-body forward
static void three_body_forward(
    ThreeBodyType type, std::size_t natoms, std::size_t nelements, std::size_t nbasis2,
    std::size_t nbasis3, std::size_t nabasis, const double *coords, const std::vector<double> &D,
    const std::vector<double> &rdecay3, const std::vector<double> &Rs3,
    const std::vector<double> &Rs3_minus, double eta3, double eta3_minus, double zeta, double acut,
    double three_body_decay, double three_body_weight, const std::vector<int> &elem_of_atom,
    std::size_t rep_size, std::vector<double> &rep
) {
    const std::size_t nbasis3_minus = Rs3_minus.size();
    switch (type) {
        case ThreeBodyType::OddFourier_Rbar:
            three_body_a1_forward(
                natoms,
                nelements,
                nbasis2,
                nbasis3,
                nabasis,
                coords,
                D,
                rdecay3,
                Rs3,
                eta3,
                zeta,
                acut,
                three_body_decay,
                three_body_weight,
                elem_of_atom,
                rep_size,
                rep
            );
            break;
        case ThreeBodyType::CosineSeries_Rbar:
            three_body_a2_forward(
                natoms,
                nelements,
                nbasis2,
                nbasis3,
                nabasis,
                coords,
                D,
                rdecay3,
                Rs3,
                eta3,
                acut,
                three_body_decay,
                three_body_weight,
                elem_of_atom,
                rep_size,
                rep
            );
            break;
        case ThreeBodyType::OddFourier_SplitR:
            three_body_a3_forward(
                natoms,
                nelements,
                nbasis2,
                nbasis3,
                nbasis3_minus,
                nabasis,
                coords,
                D,
                rdecay3,
                Rs3,
                Rs3_minus,
                eta3,
                eta3_minus,
                zeta,
                acut,
                three_body_decay,
                three_body_weight,
                elem_of_atom,
                rep_size,
                rep
            );
            break;
        case ThreeBodyType::CosineSeries_SplitR:
            three_body_a4_forward(
                natoms,
                nelements,
                nbasis2,
                nbasis3,
                nbasis3_minus,
                nabasis,
                coords,
                D,
                rdecay3,
                Rs3,
                Rs3_minus,
                eta3,
                eta3_minus,
                acut,
                three_body_decay,
                three_body_weight,
                elem_of_atom,
                rep_size,
                rep
            );
            break;
        case ThreeBodyType::CosineSeries_SplitR_NoATM:
            three_body_a5_forward(
                natoms,
                nelements,
                nbasis2,
                nbasis3,
                nbasis3_minus,
                nabasis,
                coords,
                D,
                rdecay3,
                Rs3,
                Rs3_minus,
                eta3,
                eta3_minus,
                acut,
                three_body_weight,
                elem_of_atom,
                rep_size,
                rep
            );
            break;
    }
}

// ==================== Three-body gradient (A1 baseline only for now) ====================

// A1: OddFourier + Rbar + ATM gradient
static void three_body_a1_grad(
    std::size_t natoms, std::size_t nelements, std::size_t nbasis2, std::size_t nbasis3,
    std::size_t nabasis, const double *coords, const std::vector<double> &D,
    const std::vector<double> & /* D2 */, const std::vector<double> &invD,
    const std::vector<double> & /* invD2 */, const std::vector<double> &rdecay3,
    const std::vector<double> &Rs3, double eta3, double zeta, double acut, double three_body_decay,
    double three_body_weight, const std::vector<int> &elem_of_atom, std::size_t rep_size,
    std::vector<double> &rep, std::vector<double> &grad
) {
    const std::size_t three_offset = nelements * nbasis2;
    const std::size_t three_block_size = rep_size - three_offset;
    const double inv_acut = (acut > 0.0) ? 1.0 / acut : 0.0;
    const std::size_t n_harm = nabasis / 2;
    std::vector<double> ang_w(n_harm);
    for (std::size_t l = 0; l < n_harm; ++l) {
        const double t = zeta * static_cast<double>(2 * l + 1);
        ang_w[l] = 2.0 * std::exp(-0.5 * t * t);
    }

#pragma omp parallel for schedule(dynamic)
    for (std::size_t i = 0; i < natoms; ++i) {
        std::vector<double> atom_rep(three_block_size, 0.0);
        std::vector<double> atom_grad(three_block_size * natoms * 3, 0.0);
        std::vector<double> radial(nbasis3), d_radial(nbasis3);
        std::vector<double> angular(nabasis), d_angular(nabasis);

        const double *rb = &coords[3 * i];
        const double Bx = rb[0], By = rb[1], Bz = rb[2];
        const double coord_max = std::max({std::abs(Bx), std::abs(By), std::abs(Bz)});
        for (std::size_t j = 0; j + 1 < natoms; ++j) {
            if (j == i) continue;
            const double rij = D[idx2(i, j, natoms)];
            if (rij > acut) continue;
            const double invrij = invD[idx2(i, j, natoms)];
            const int elem_j = elem_of_atom[j];
            const double *ra = &coords[3 * j];
            const double Ax = ra[0], Ay = ra[1], Az = ra[2];

            const double eij0 = (Ax - Bx) * invrij;
            const double eij1 = (Ay - By) * invrij;
            const double eij2 = (Az - Bz) * invrij;

            const double decay_ij = rdecay3[idx2(i, j, natoms)];
            const double s_ij =
                (acut > 0.0) ? (0.5 * M_PI * inv_acut * std::sin(M_PI * rij * inv_acut)) : 0.0;
            const double d_ijd0 = s_ij * eij0;
            const double d_ijd1 = s_ij * eij1;
            const double d_ijd2 = s_ij * eij2;

            for (std::size_t k = j + 1; k < natoms; ++k) {
                if (k == i) continue;
                const double rik = D[idx2(i, k, natoms)];
                if (rik > acut) continue;
                const double invrik = invD[idx2(i, k, natoms)];
                const double invrjk = invD[idx2(j, k, natoms)];
                const int elem_k = elem_of_atom[k];
                const double *rc = &coords[3 * k];
                const double Cx = rc[0], Cy = rc[1], Cz = rc[2];

                const double eik0 = (Cx - Bx) * invrik;
                const double eik1 = (Cy - By) * invrik;
                const double eik2 = (Cz - Bz) * invrik;
                const double ejk0 = (Cx - Ax) * invrjk;
                const double ejk1 = (Cy - Ay) * invrjk;
                const double ejk2 = (Cz - Az) * invrjk;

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

                for (std::size_t l = 0; l < nbasis3; ++l) {
                    const double rbar = 0.5 * (rij + rik) - Rs3[l];
                    const double base = std::exp(-eta3 * rbar * rbar);
                    d_radial[l] = base * eta3 * rbar;
                    radial[l] = base;
                }

                eval_odd_fourier_values_and_derivs(
                    cos_i,
                    ag.sin_i,
                    ang_w,
                    nabasis,
                    angular,
                    d_angular
                );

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

                const std::size_t pair_idx0 = pair_index(nelements, elem_j, elem_k);
                const std::size_t base = pair_idx0 * (nbasis3 * nabasis);
                const double decay_prod = decay_ij * decay_ik;
                const double atm_decay = atm * decay_prod;

                for (std::size_t l = 0; l < nbasis3; ++l) {
                    const double rad_l = radial[l];
                    const double d_rad_l = d_radial[l];
                    const double scale_val = rad_l * atm_decay;
                    const std::size_t z0 = base + l * nabasis;

                    for (std::size_t aidx = 0; aidx < nabasis; ++aidx) {
                        atom_rep[z0 + aidx] += angular[aidx] * scale_val;
                    }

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

                    for (std::size_t aidx = 0; aidx < nabasis; ++aidx) {
                        const double ang = angular[aidx];
                        const double dang_s = d_angular[aidx] * scale_val;
                        const bool is_cos = ((aidx & 1u) == 0u);
                        const std::size_t feat = z0 + aidx;

                        atom_grad[(feat * natoms + i) * 3 + 0] +=
                            dang_s * (is_cos ? ag.dcos_i0 : ag.gperp_i0) + ang * ci0;
                        atom_grad[(feat * natoms + j) * 3 + 0] +=
                            dang_s * (is_cos ? ag.dcos_j0 : ag.gperp_j0) + ang * cj0;
                        atom_grad[(feat * natoms + k) * 3 + 0] +=
                            dang_s * (is_cos ? ag.dcos_k0 : ag.gperp_k0) + ang * ck0;

                        atom_grad[(feat * natoms + i) * 3 + 1] +=
                            dang_s * (is_cos ? ag.dcos_i1 : ag.gperp_i1) + ang * ci1;
                        atom_grad[(feat * natoms + j) * 3 + 1] +=
                            dang_s * (is_cos ? ag.dcos_j1 : ag.gperp_j1) + ang * cj1;
                        atom_grad[(feat * natoms + k) * 3 + 1] +=
                            dang_s * (is_cos ? ag.dcos_k1 : ag.gperp_k1) + ang * ck1;

                        atom_grad[(feat * natoms + i) * 3 + 2] +=
                            dang_s * (is_cos ? ag.dcos_i2 : ag.gperp_i2) + ang * ci2;
                        atom_grad[(feat * natoms + j) * 3 + 2] +=
                            dang_s * (is_cos ? ag.dcos_j2 : ag.gperp_j2) + ang * cj2;
                        atom_grad[(feat * natoms + k) * 3 + 2] +=
                            dang_s * (is_cos ? ag.dcos_k2 : ag.gperp_k2) + ang * ck2;
                    }
                }
            }
        }

        // scatter into global rep/grad
        for (std::size_t off = 0; off < three_block_size; ++off) {
            rep[idx2(i, three_offset + off, rep_size)] += atom_rep[off];
        }
        for (std::size_t off = 0; off < three_block_size; ++off) {
            for (std::size_t a = 0; a < natoms; ++a) {
                for (std::size_t t = 0; t < 3; ++t) {
                    const double v = atom_grad[(off * natoms + a) * 3 + t];
                    if (v != 0.0) grad[gidx(i, three_offset + off, a, t, rep_size, natoms)] += v;
                }
            }
        }
    }
}

// ==================== Three-body gradient helpers (A2-A5) ====================

// A2 gradient: CosineSeries_Rbar + ATM
static void three_body_a2_grad(
    std::size_t natoms, std::size_t nelements, std::size_t nbasis2, std::size_t nbasis3,
    std::size_t nabasis, const double *coords, const std::vector<double> &D,
    const std::vector<double> & /* D2 */, const std::vector<double> &invD,
    const std::vector<double> & /* invD2 */, const std::vector<double> &rdecay3,
    const std::vector<double> &Rs3, double eta3, double acut, double three_body_decay,
    double three_body_weight, const std::vector<int> &elem_of_atom, std::size_t rep_size,
    std::vector<double> &rep, std::vector<double> &grad
) {
    const std::size_t three_offset = nelements * nbasis2;
    const std::size_t three_block_size = rep_size - three_offset;
    const double inv_acut = (acut > 0.0) ? 1.0 / acut : 0.0;

#pragma omp parallel for schedule(dynamic)
    for (std::size_t i = 0; i < natoms; ++i) {
        std::vector<double> atom_rep(three_block_size, 0.0);
        std::vector<double> atom_grad(three_block_size * natoms * 3, 0.0);
        std::vector<double> radial(nbasis3), d_radial(nbasis3);
        std::vector<double> angular(nabasis), d_angular(nabasis);

        const double *rb = &coords[3 * i];
        const double Bx = rb[0], By = rb[1], Bz = rb[2];
        const double coord_max = std::max({std::abs(Bx), std::abs(By), std::abs(Bz)});

        for (std::size_t j = 0; j + 1 < natoms; ++j) {
            if (j == i) continue;
            const double rij = D[idx2(i, j, natoms)];
            if (rij > acut) continue;
            const double invrij = invD[idx2(i, j, natoms)];
            const int elem_j = elem_of_atom[j];
            const double *ra = &coords[3 * j];
            const double Ax = ra[0], Ay = ra[1], Az = ra[2];

            const double eij0 = (Ax - Bx) * invrij;
            const double eij1 = (Ay - By) * invrij;
            const double eij2 = (Az - Bz) * invrij;
            const double decay_ij = rdecay3[idx2(i, j, natoms)];
            const double s_ij =
                (acut > 0.0) ? (0.5 * M_PI * inv_acut * std::sin(M_PI * rij * inv_acut)) : 0.0;
            const double d_ijd0 = s_ij * eij0;
            const double d_ijd1 = s_ij * eij1;
            const double d_ijd2 = s_ij * eij2;

            for (std::size_t k = j + 1; k < natoms; ++k) {
                if (k == i) continue;
                const double rik = D[idx2(i, k, natoms)];
                if (rik > acut) continue;
                const double invrik = invD[idx2(i, k, natoms)];
                const double invrjk = invD[idx2(j, k, natoms)];
                const int elem_k = elem_of_atom[k];
                const double *rc = &coords[3 * k];
                const double Cx = rc[0], Cy = rc[1], Cz = rc[2];

                const double eik0 = (Cx - Bx) * invrik;
                const double eik1 = (Cy - By) * invrik;
                const double eik2 = (Cz - Bz) * invrik;
                const double ejk0 = (Cx - Ax) * invrjk;
                const double ejk1 = (Cy - Ay) * invrjk;
                const double ejk2 = (Cz - Az) * invrjk;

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

                eval_cosine_series_values_and_derivs(cos_i, nabasis, angular, d_angular);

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

                const double decay_prod = decay_ij * decay_ik;
                const double atm_decay = atm * decay_prod;

                const std::size_t pair_idx = pair_index(nelements, elem_j, elem_k);
                const std::size_t base = pair_idx * (nbasis3 * nabasis);

                for (std::size_t l = 0; l < nbasis3; ++l) {
                    const double rbar = 0.5 * (rij + rik) - Rs3[l];
                    const double rad_base = std::exp(-eta3 * rbar * rbar);
                    radial[l] = rad_base;
                    d_radial[l] = rad_base * eta3 * rbar;
                }

                for (std::size_t l = 0; l < nbasis3; ++l) {
                    const double rad_l = radial[l];
                    const double d_rad_l = d_radial[l];
                    const double scale_val = rad_l * atm_decay;
                    const std::size_t z0 = base + l * nabasis;

                    for (std::size_t aidx = 0; aidx < nabasis; ++aidx)
                        atom_rep[z0 + aidx] += angular[aidx] * scale_val;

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

                    for (std::size_t aidx = 0; aidx < nabasis; ++aidx) {
                        const double ang = angular[aidx];
                        const double dang_s = d_angular[aidx] * scale_val;
                        const std::size_t feat = z0 + aidx;

                        atom_grad[(feat * natoms + i) * 3 + 0] += dang_s * ag.dcos_i0 + ang * ci0;
                        atom_grad[(feat * natoms + j) * 3 + 0] += dang_s * ag.dcos_j0 + ang * cj0;
                        atom_grad[(feat * natoms + k) * 3 + 0] += dang_s * ag.dcos_k0 + ang * ck0;

                        atom_grad[(feat * natoms + i) * 3 + 1] += dang_s * ag.dcos_i1 + ang * ci1;
                        atom_grad[(feat * natoms + j) * 3 + 1] += dang_s * ag.dcos_j1 + ang * cj1;
                        atom_grad[(feat * natoms + k) * 3 + 1] += dang_s * ag.dcos_k1 + ang * ck1;

                        atom_grad[(feat * natoms + i) * 3 + 2] += dang_s * ag.dcos_i2 + ang * ci2;
                        atom_grad[(feat * natoms + j) * 3 + 2] += dang_s * ag.dcos_j2 + ang * cj2;
                        atom_grad[(feat * natoms + k) * 3 + 2] += dang_s * ag.dcos_k2 + ang * ck2;
                    }
                }
            }
        }

        for (std::size_t off = 0; off < three_block_size; ++off)
            rep[idx2(i, three_offset + off, rep_size)] += atom_rep[off];
        for (std::size_t off = 0; off < three_block_size; ++off)
            for (std::size_t a = 0; a < natoms; ++a)
                for (std::size_t t = 0; t < 3; ++t) {
                    const double v = atom_grad[(off * natoms + a) * 3 + t];
                    if (v != 0.0) grad[gidx(i, three_offset + off, a, t, rep_size, natoms)] += v;
                }
    }
}

// Helper: gradient of SplitR radial basis wrt rij, rik
// r_plus = rij + rik, r_minus = |rij - rik| (exact derivative; symmetric subgradient 0 at diff=0)
struct SplitRRadGrad {
    double d_phi_d_rij;
    double d_phi_d_rik;
};

static inline SplitRRadGrad splitr_radial_grad(
    double rij, double rik, double Rs3_plus, double Rs3_minus_val, double eta3, double eta3_minus,
    double phi_p, double phi_m
) {
    const double dp = rij + rik - Rs3_plus;
    const double diff = rij - rik;
    const double abs_diff = std::abs(diff);
    const double dm = abs_diff - Rs3_minus_val;
    const double sign_ij = (diff > 0.0) ? 1.0 : ((diff < 0.0) ? -1.0 : 0.0);

    const double dphi_p_dp = phi_p * (-2.0 * eta3 * dp);
    const double dphi_m_dm = phi_m * (-2.0 * eta3_minus * dm);

    SplitRRadGrad g;
    g.d_phi_d_rij = dphi_p_dp * phi_m + phi_p * dphi_m_dm * sign_ij;
    g.d_phi_d_rik = dphi_p_dp * phi_m - phi_p * dphi_m_dm * sign_ij;
    return g;
}

// A3 gradient: OddFourier_SplitR + ATM
static void three_body_a3_grad(
    std::size_t natoms, std::size_t nelements, std::size_t nbasis2, std::size_t nbasis3,
    std::size_t nbasis3_minus, std::size_t nabasis, const double *coords,
    const std::vector<double> &D, const std::vector<double> & /* D2 */,
    const std::vector<double> &invD, const std::vector<double> & /* invD2 */,
    const std::vector<double> &rdecay3, const std::vector<double> &Rs3,
    const std::vector<double> &Rs3_minus, double eta3, double eta3_minus, double zeta, double acut,
    double three_body_decay, double three_body_weight, const std::vector<int> &elem_of_atom,
    std::size_t rep_size, std::vector<double> &rep, std::vector<double> &grad
) {
    const std::size_t three_offset = nelements * nbasis2;
    const std::size_t three_block_size = rep_size - three_offset;
    const double inv_acut = (acut > 0.0) ? 1.0 / acut : 0.0;
    const std::size_t n_harm = nabasis / 2;

    std::vector<double> ang_w(n_harm);
    for (std::size_t l = 0; l < n_harm; ++l) {
        const double t = zeta * static_cast<double>(2 * l + 1);
        ang_w[l] = 2.0 * std::exp(-0.5 * t * t);
    }

#pragma omp parallel for schedule(dynamic)
    for (std::size_t i = 0; i < natoms; ++i) {
        std::vector<double> atom_rep(three_block_size, 0.0);
        std::vector<double> atom_grad(three_block_size * natoms * 3, 0.0);
        std::vector<double> angular(nabasis), d_angular(nabasis);

        const double *rb = &coords[3 * i];
        const double Bx = rb[0], By = rb[1], Bz = rb[2];
        const double coord_max = std::max({std::abs(Bx), std::abs(By), std::abs(Bz)});

        for (std::size_t j = 0; j + 1 < natoms; ++j) {
            if (j == i) continue;
            const double rij = D[idx2(i, j, natoms)];
            if (rij > acut) continue;
            const double invrij = invD[idx2(i, j, natoms)];
            const int elem_j = elem_of_atom[j];
            const double *ra = &coords[3 * j];
            const double Ax = ra[0], Ay = ra[1], Az = ra[2];

            const double eij0 = (Ax - Bx) * invrij;
            const double eij1 = (Ay - By) * invrij;
            const double eij2 = (Az - Bz) * invrij;
            const double decay_ij = rdecay3[idx2(i, j, natoms)];
            const double s_ij =
                (acut > 0.0) ? (0.5 * M_PI * inv_acut * std::sin(M_PI * rij * inv_acut)) : 0.0;
            const double d_ijd0 = s_ij * eij0;
            const double d_ijd1 = s_ij * eij1;
            const double d_ijd2 = s_ij * eij2;

            for (std::size_t k = j + 1; k < natoms; ++k) {
                if (k == i) continue;
                const double rik = D[idx2(i, k, natoms)];
                if (rik > acut) continue;
                const double invrik = invD[idx2(i, k, natoms)];
                const double invrjk = invD[idx2(j, k, natoms)];
                const int elem_k = elem_of_atom[k];
                const double *rc = &coords[3 * k];
                const double Cx = rc[0], Cy = rc[1], Cz = rc[2];

                const double eik0 = (Cx - Bx) * invrik;
                const double eik1 = (Cy - By) * invrik;
                const double eik2 = (Cz - Bz) * invrik;
                const double ejk0 = (Cx - Ax) * invrjk;
                const double ejk1 = (Cy - Ay) * invrjk;
                const double ejk2 = (Cz - Az) * invrjk;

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

                eval_odd_fourier_values_and_derivs(
                    cos_i,
                    ag.sin_i,
                    ang_w,
                    nabasis,
                    angular,
                    d_angular
                );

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
                const double decay_prod = decay_ij * decay_ik;

                const std::size_t pair_idx = pair_index(nelements, elem_j, elem_k);
                const std::size_t base = pair_idx * (nbasis3 * nbasis3_minus * nabasis);

                for (std::size_t l1 = 0; l1 < nbasis3; ++l1) {
                    const double dp = rij + rik - Rs3[l1];
                    const double phi_p = std::exp(-eta3 * dp * dp);
                    for (std::size_t l2 = 0; l2 < nbasis3_minus; ++l2) {
                        const double dm = std::abs(rij - rik) - Rs3_minus[l2];
                        const double phi_m_base = std::exp(-eta3_minus * dm * dm);
                        const double phi_val = phi_p * phi_m_base;
                        const double radial_val = phi_val * decay_prod;
                        const double scale_val = radial_val * atm;
                        const std::size_t z0 = base + (l1 * nbasis3_minus + l2) * nabasis;

                        for (std::size_t aidx = 0; aidx < nabasis; ++aidx)
                            atom_rep[z0 + aidx] += angular[aidx] * scale_val;

                        const SplitRRadGrad srg = splitr_radial_grad(
                            rij,
                            rik,
                            Rs3[l1],
                            Rs3_minus[l2],
                            eta3,
                            eta3_minus,
                            phi_p,
                            phi_m_base
                        );
                        const double drad_drij = srg.d_phi_d_rij * decay_prod;
                        const double drad_drik = srg.d_phi_d_rik * decay_prod;

                        // nabla_i rij = -eij, nabla_j rij = +eij; nabla_i rik = -eik, nabla_k rik =
                        // +eik
                        const double drad_i0 = -drad_drij * eij0 - drad_drik * eik0;
                        const double drad_i1 = -drad_drij * eij1 - drad_drik * eik1;
                        const double drad_i2 = -drad_drij * eij2 - drad_drik * eik2;
                        const double drad_j0 = drad_drij * eij0;
                        const double drad_j1 = drad_drij * eij1;
                        const double drad_j2 = drad_drij * eij2;
                        const double drad_k0 = drad_drik * eik0;
                        const double drad_k1 = drad_drik * eik1;
                        const double drad_k2 = drad_drik * eik2;

                        const double ci0 =
                            (drad_i0 + phi_val * dec_i0) * atm + radial_val * atm_g.i0;
                        const double ci1 =
                            (drad_i1 + phi_val * dec_i1) * atm + radial_val * atm_g.i1;
                        const double ci2 =
                            (drad_i2 + phi_val * dec_i2) * atm + radial_val * atm_g.i2;
                        const double cj0 =
                            (drad_j0 + phi_val * dec_j0) * atm + radial_val * atm_g.j0;
                        const double cj1 =
                            (drad_j1 + phi_val * dec_j1) * atm + radial_val * atm_g.j1;
                        const double cj2 =
                            (drad_j2 + phi_val * dec_j2) * atm + radial_val * atm_g.j2;
                        const double ck0 =
                            (drad_k0 + phi_val * dec_k0) * atm + radial_val * atm_g.k0;
                        const double ck1 =
                            (drad_k1 + phi_val * dec_k1) * atm + radial_val * atm_g.k1;
                        const double ck2 =
                            (drad_k2 + phi_val * dec_k2) * atm + radial_val * atm_g.k2;

                        for (std::size_t aidx = 0; aidx < nabasis; ++aidx) {
                            const double ang = angular[aidx];
                            const double dang_s = d_angular[aidx] * scale_val;
                            const bool is_cos = ((aidx & 1u) == 0u);
                            const std::size_t feat = z0 + aidx;

                            atom_grad[(feat * natoms + i) * 3 + 0] +=
                                dang_s * (is_cos ? ag.dcos_i0 : ag.gperp_i0) + ang * ci0;
                            atom_grad[(feat * natoms + j) * 3 + 0] +=
                                dang_s * (is_cos ? ag.dcos_j0 : ag.gperp_j0) + ang * cj0;
                            atom_grad[(feat * natoms + k) * 3 + 0] +=
                                dang_s * (is_cos ? ag.dcos_k0 : ag.gperp_k0) + ang * ck0;

                            atom_grad[(feat * natoms + i) * 3 + 1] +=
                                dang_s * (is_cos ? ag.dcos_i1 : ag.gperp_i1) + ang * ci1;
                            atom_grad[(feat * natoms + j) * 3 + 1] +=
                                dang_s * (is_cos ? ag.dcos_j1 : ag.gperp_j1) + ang * cj1;
                            atom_grad[(feat * natoms + k) * 3 + 1] +=
                                dang_s * (is_cos ? ag.dcos_k1 : ag.gperp_k1) + ang * ck1;

                            atom_grad[(feat * natoms + i) * 3 + 2] +=
                                dang_s * (is_cos ? ag.dcos_i2 : ag.gperp_i2) + ang * ci2;
                            atom_grad[(feat * natoms + j) * 3 + 2] +=
                                dang_s * (is_cos ? ag.dcos_j2 : ag.gperp_j2) + ang * cj2;
                            atom_grad[(feat * natoms + k) * 3 + 2] +=
                                dang_s * (is_cos ? ag.dcos_k2 : ag.gperp_k2) + ang * ck2;
                        }
                    }
                }
            }
        }

        for (std::size_t off = 0; off < three_block_size; ++off)
            rep[idx2(i, three_offset + off, rep_size)] += atom_rep[off];
        for (std::size_t off = 0; off < three_block_size; ++off)
            for (std::size_t a = 0; a < natoms; ++a)
                for (std::size_t t = 0; t < 3; ++t) {
                    const double v = atom_grad[(off * natoms + a) * 3 + t];
                    if (v != 0.0) grad[gidx(i, three_offset + off, a, t, rep_size, natoms)] += v;
                }
    }
}

// A4 gradient: CosineSeries_SplitR + ATM
static void three_body_a4_grad(
    std::size_t natoms, std::size_t nelements, std::size_t nbasis2, std::size_t nbasis3,
    std::size_t nbasis3_minus, std::size_t nabasis, const double *coords,
    const std::vector<double> &D, const std::vector<double> & /* D2 */,
    const std::vector<double> &invD, const std::vector<double> & /* invD2 */,
    const std::vector<double> &rdecay3, const std::vector<double> &Rs3,
    const std::vector<double> &Rs3_minus, double eta3, double eta3_minus, double acut,
    double three_body_decay, double three_body_weight, const std::vector<int> &elem_of_atom,
    std::size_t rep_size, std::vector<double> &rep, std::vector<double> &grad
) {
    const std::size_t three_offset = nelements * nbasis2;
    const std::size_t three_block_size = rep_size - three_offset;
    const double inv_acut = (acut > 0.0) ? 1.0 / acut : 0.0;

#pragma omp parallel for schedule(dynamic)
    for (std::size_t i = 0; i < natoms; ++i) {
        std::vector<double> atom_rep(three_block_size, 0.0);
        std::vector<double> atom_grad(three_block_size * natoms * 3, 0.0);
        std::vector<double> angular(nabasis), d_angular(nabasis);

        const double *rb = &coords[3 * i];
        const double Bx = rb[0], By = rb[1], Bz = rb[2];
        const double coord_max = std::max({std::abs(Bx), std::abs(By), std::abs(Bz)});

        for (std::size_t j = 0; j + 1 < natoms; ++j) {
            if (j == i) continue;
            const double rij = D[idx2(i, j, natoms)];
            if (rij > acut) continue;
            const double invrij = invD[idx2(i, j, natoms)];
            const int elem_j = elem_of_atom[j];
            const double *ra = &coords[3 * j];
            const double Ax = ra[0], Ay = ra[1], Az = ra[2];

            const double eij0 = (Ax - Bx) * invrij;
            const double eij1 = (Ay - By) * invrij;
            const double eij2 = (Az - Bz) * invrij;
            const double decay_ij = rdecay3[idx2(i, j, natoms)];
            const double s_ij =
                (acut > 0.0) ? (0.5 * M_PI * inv_acut * std::sin(M_PI * rij * inv_acut)) : 0.0;
            const double d_ijd0 = s_ij * eij0;
            const double d_ijd1 = s_ij * eij1;
            const double d_ijd2 = s_ij * eij2;

            for (std::size_t k = j + 1; k < natoms; ++k) {
                if (k == i) continue;
                const double rik = D[idx2(i, k, natoms)];
                if (rik > acut) continue;
                const double invrik = invD[idx2(i, k, natoms)];
                const double invrjk = invD[idx2(j, k, natoms)];
                const int elem_k = elem_of_atom[k];
                const double *rc = &coords[3 * k];
                const double Cx = rc[0], Cy = rc[1], Cz = rc[2];

                const double eik0 = (Cx - Bx) * invrik;
                const double eik1 = (Cy - By) * invrik;
                const double eik2 = (Cz - Bz) * invrik;
                const double ejk0 = (Cx - Ax) * invrjk;
                const double ejk1 = (Cy - Ay) * invrjk;
                const double ejk2 = (Cz - Az) * invrjk;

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

                eval_cosine_series_values_and_derivs(cos_i, nabasis, angular, d_angular);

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
                const double decay_prod = decay_ij * decay_ik;

                const std::size_t pair_idx = pair_index(nelements, elem_j, elem_k);
                const std::size_t base = pair_idx * (nbasis3 * nbasis3_minus * nabasis);

                for (std::size_t l1 = 0; l1 < nbasis3; ++l1) {
                    const double dp = rij + rik - Rs3[l1];
                    const double phi_p = std::exp(-eta3 * dp * dp);
                    for (std::size_t l2 = 0; l2 < nbasis3_minus; ++l2) {
                        const double dm = std::abs(rij - rik) - Rs3_minus[l2];
                        const double phi_m_base = std::exp(-eta3_minus * dm * dm);
                        const double phi_val = phi_p * phi_m_base;
                        const double radial_val = phi_val * decay_prod;
                        const double scale_val = radial_val * atm;
                        const std::size_t z0 = base + (l1 * nbasis3_minus + l2) * nabasis;

                        for (std::size_t aidx = 0; aidx < nabasis; ++aidx)
                            atom_rep[z0 + aidx] += angular[aidx] * scale_val;

                        const SplitRRadGrad srg = splitr_radial_grad(
                            rij,
                            rik,
                            Rs3[l1],
                            Rs3_minus[l2],
                            eta3,
                            eta3_minus,
                            phi_p,
                            phi_m_base
                        );
                        const double drad_drij = srg.d_phi_d_rij * decay_prod;
                        const double drad_drik = srg.d_phi_d_rik * decay_prod;

                        const double drad_i0 = -drad_drij * eij0 - drad_drik * eik0;
                        const double drad_i1 = -drad_drij * eij1 - drad_drik * eik1;
                        const double drad_i2 = -drad_drij * eij2 - drad_drik * eik2;
                        const double drad_j0 = drad_drij * eij0;
                        const double drad_j1 = drad_drij * eij1;
                        const double drad_j2 = drad_drij * eij2;
                        const double drad_k0 = drad_drik * eik0;
                        const double drad_k1 = drad_drik * eik1;
                        const double drad_k2 = drad_drik * eik2;

                        const double ci0 =
                            (drad_i0 + phi_val * dec_i0) * atm + radial_val * atm_g.i0;
                        const double ci1 =
                            (drad_i1 + phi_val * dec_i1) * atm + radial_val * atm_g.i1;
                        const double ci2 =
                            (drad_i2 + phi_val * dec_i2) * atm + radial_val * atm_g.i2;
                        const double cj0 =
                            (drad_j0 + phi_val * dec_j0) * atm + radial_val * atm_g.j0;
                        const double cj1 =
                            (drad_j1 + phi_val * dec_j1) * atm + radial_val * atm_g.j1;
                        const double cj2 =
                            (drad_j2 + phi_val * dec_j2) * atm + radial_val * atm_g.j2;
                        const double ck0 =
                            (drad_k0 + phi_val * dec_k0) * atm + radial_val * atm_g.k0;
                        const double ck1 =
                            (drad_k1 + phi_val * dec_k1) * atm + radial_val * atm_g.k1;
                        const double ck2 =
                            (drad_k2 + phi_val * dec_k2) * atm + radial_val * atm_g.k2;

                        for (std::size_t aidx = 0; aidx < nabasis; ++aidx) {
                            const double ang = angular[aidx];
                            const double dang_s = d_angular[aidx] * scale_val;
                            const std::size_t feat = z0 + aidx;

                            atom_grad[(feat * natoms + i) * 3 + 0] +=
                                dang_s * ag.dcos_i0 + ang * ci0;
                            atom_grad[(feat * natoms + j) * 3 + 0] +=
                                dang_s * ag.dcos_j0 + ang * cj0;
                            atom_grad[(feat * natoms + k) * 3 + 0] +=
                                dang_s * ag.dcos_k0 + ang * ck0;

                            atom_grad[(feat * natoms + i) * 3 + 1] +=
                                dang_s * ag.dcos_i1 + ang * ci1;
                            atom_grad[(feat * natoms + j) * 3 + 1] +=
                                dang_s * ag.dcos_j1 + ang * cj1;
                            atom_grad[(feat * natoms + k) * 3 + 1] +=
                                dang_s * ag.dcos_k1 + ang * ck1;

                            atom_grad[(feat * natoms + i) * 3 + 2] +=
                                dang_s * ag.dcos_i2 + ang * ci2;
                            atom_grad[(feat * natoms + j) * 3 + 2] +=
                                dang_s * ag.dcos_j2 + ang * cj2;
                            atom_grad[(feat * natoms + k) * 3 + 2] +=
                                dang_s * ag.dcos_k2 + ang * ck2;
                        }
                    }
                }
            }
        }

        for (std::size_t off = 0; off < three_block_size; ++off)
            rep[idx2(i, three_offset + off, rep_size)] += atom_rep[off];
        for (std::size_t off = 0; off < three_block_size; ++off)
            for (std::size_t a = 0; a < natoms; ++a)
                for (std::size_t t = 0; t < 3; ++t) {
                    const double v = atom_grad[(off * natoms + a) * 3 + t];
                    if (v != 0.0) grad[gidx(i, three_offset + off, a, t, rep_size, natoms)] += v;
                }
    }
}

// A5 gradient: CosineSeries_SplitR_NoATM (ATM factor = 1, weight = three_body_weight)
static void three_body_a5_grad(
    std::size_t natoms, std::size_t nelements, std::size_t nbasis2, std::size_t nbasis3,
    std::size_t nbasis3_minus, std::size_t nabasis, const double *coords,
    const std::vector<double> &D, const std::vector<double> & /* D2 */,
    const std::vector<double> &invD, const std::vector<double> & /* invD2 */,
    const std::vector<double> &rdecay3, const std::vector<double> &Rs3,
    const std::vector<double> &Rs3_minus, double eta3, double eta3_minus, double acut,
    double three_body_weight, const std::vector<int> &elem_of_atom, std::size_t rep_size,
    std::vector<double> &rep, std::vector<double> &grad
) {
    const std::size_t three_offset = nelements * nbasis2;
    const std::size_t three_block_size = rep_size - three_offset;
    const double inv_acut = (acut > 0.0) ? 1.0 / acut : 0.0;

#pragma omp parallel for schedule(dynamic)
    for (std::size_t i = 0; i < natoms; ++i) {
        std::vector<double> atom_rep(three_block_size, 0.0);
        std::vector<double> atom_grad(three_block_size * natoms * 3, 0.0);
        std::vector<double> angular(nabasis), d_angular(nabasis);

        const double *rb = &coords[3 * i];
        const double Bx = rb[0], By = rb[1], Bz = rb[2];
        const double coord_max = std::max({std::abs(Bx), std::abs(By), std::abs(Bz)});

        for (std::size_t j = 0; j + 1 < natoms; ++j) {
            if (j == i) continue;
            const double rij = D[idx2(i, j, natoms)];
            if (rij > acut) continue;
            const double invrij = invD[idx2(i, j, natoms)];
            const int elem_j = elem_of_atom[j];
            const double *ra = &coords[3 * j];
            const double Ax = ra[0], Ay = ra[1], Az = ra[2];

            const double eij0 = (Ax - Bx) * invrij;
            const double eij1 = (Ay - By) * invrij;
            const double eij2 = (Az - Bz) * invrij;
            const double decay_ij = rdecay3[idx2(i, j, natoms)];
            const double s_ij =
                (acut > 0.0) ? (0.5 * M_PI * inv_acut * std::sin(M_PI * rij * inv_acut)) : 0.0;
            const double d_ijd0 = s_ij * eij0;
            const double d_ijd1 = s_ij * eij1;
            const double d_ijd2 = s_ij * eij2;

            for (std::size_t k = j + 1; k < natoms; ++k) {
                if (k == i) continue;
                const double rik = D[idx2(i, k, natoms)];
                if (rik > acut) continue;
                const double invrik = invD[idx2(i, k, natoms)];
                const int elem_k = elem_of_atom[k];
                const double *rc = &coords[3 * k];
                const double Cx = rc[0], Cy = rc[1], Cz = rc[2];

                const double eik0 = (Cx - Bx) * invrik;
                const double eik1 = (Cy - By) * invrik;
                const double eik2 = (Cz - Bz) * invrik;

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

                eval_cosine_series_values_and_derivs(ag.cos_i, nabasis, angular, d_angular);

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
                const double decay_prod = decay_ij * decay_ik;

                const std::size_t pair_idx = pair_index(nelements, elem_j, elem_k);
                const std::size_t base = pair_idx * (nbasis3 * nbasis3_minus * nabasis);

                for (std::size_t l1 = 0; l1 < nbasis3; ++l1) {
                    const double dp = rij + rik - Rs3[l1];
                    const double phi_p = std::exp(-eta3 * dp * dp);
                    for (std::size_t l2 = 0; l2 < nbasis3_minus; ++l2) {
                        const double dm = std::abs(rij - rik) - Rs3_minus[l2];
                        const double phi_m_base = std::exp(-eta3_minus * dm * dm);
                        const double phi_val = phi_p * phi_m_base;
                        const double radial_val = phi_val * decay_prod;
                        const std::size_t z0 = base + (l1 * nbasis3_minus + l2) * nabasis;

                        for (std::size_t aidx = 0; aidx < nabasis; ++aidx)
                            atom_rep[z0 + aidx] += angular[aidx] * radial_val * three_body_weight;

                        const SplitRRadGrad srg = splitr_radial_grad(
                            rij,
                            rik,
                            Rs3[l1],
                            Rs3_minus[l2],
                            eta3,
                            eta3_minus,
                            phi_p,
                            phi_m_base
                        );
                        const double drad_drij = srg.d_phi_d_rij * decay_prod;
                        const double drad_drik = srg.d_phi_d_rik * decay_prod;

                        const double total_drad_i0 =
                            -drad_drij * eij0 - drad_drik * eik0 + phi_val * dec_i0;
                        const double total_drad_i1 =
                            -drad_drij * eij1 - drad_drik * eik1 + phi_val * dec_i1;
                        const double total_drad_i2 =
                            -drad_drij * eij2 - drad_drik * eik2 + phi_val * dec_i2;
                        const double total_drad_j0 = drad_drij * eij0 + phi_val * dec_j0;
                        const double total_drad_j1 = drad_drij * eij1 + phi_val * dec_j1;
                        const double total_drad_j2 = drad_drij * eij2 + phi_val * dec_j2;
                        const double total_drad_k0 = drad_drik * eik0 + phi_val * dec_k0;
                        const double total_drad_k1 = drad_drik * eik1 + phi_val * dec_k1;
                        const double total_drad_k2 = drad_drik * eik2 + phi_val * dec_k2;

                        const double w = three_body_weight;
                        const double w_rad = w * radial_val;

                        for (std::size_t aidx = 0; aidx < nabasis; ++aidx) {
                            const double ang = angular[aidx];
                            const double dang_s = d_angular[aidx] * w_rad;
                            const std::size_t feat = z0 + aidx;

                            atom_grad[(feat * natoms + i) * 3 + 0] +=
                                dang_s * ag.dcos_i0 + w * ang * total_drad_i0;
                            atom_grad[(feat * natoms + j) * 3 + 0] +=
                                dang_s * ag.dcos_j0 + w * ang * total_drad_j0;
                            atom_grad[(feat * natoms + k) * 3 + 0] +=
                                dang_s * ag.dcos_k0 + w * ang * total_drad_k0;

                            atom_grad[(feat * natoms + i) * 3 + 1] +=
                                dang_s * ag.dcos_i1 + w * ang * total_drad_i1;
                            atom_grad[(feat * natoms + j) * 3 + 1] +=
                                dang_s * ag.dcos_j1 + w * ang * total_drad_j1;
                            atom_grad[(feat * natoms + k) * 3 + 1] +=
                                dang_s * ag.dcos_k1 + w * ang * total_drad_k1;

                            atom_grad[(feat * natoms + i) * 3 + 2] +=
                                dang_s * ag.dcos_i2 + w * ang * total_drad_i2;
                            atom_grad[(feat * natoms + j) * 3 + 2] +=
                                dang_s * ag.dcos_j2 + w * ang * total_drad_j2;
                            atom_grad[(feat * natoms + k) * 3 + 2] +=
                                dang_s * ag.dcos_k2 + w * ang * total_drad_k2;
                        }
                    }
                }
            }
        }

        for (std::size_t off = 0; off < three_block_size; ++off)
            rep[idx2(i, three_offset + off, rep_size)] += atom_rep[off];
        for (std::size_t off = 0; off < three_block_size; ++off)
            for (std::size_t a = 0; a < natoms; ++a)
                for (std::size_t t = 0; t < 3; ++t) {
                    const double v = atom_grad[(off * natoms + a) * 3 + t];
                    if (v != 0.0) grad[gidx(i, three_offset + off, a, t, rep_size, natoms)] += v;
                }
    }
}

// Dispatch three-body gradient
static void three_body_grad(
    ThreeBodyType type, std::size_t natoms, std::size_t nelements, std::size_t nbasis2,
    std::size_t nbasis3, std::size_t nabasis, const double *coords, const std::vector<double> &D,
    const std::vector<double> &D2, const std::vector<double> &invD,
    const std::vector<double> &invD2, const std::vector<double> &rdecay3,
    const std::vector<double> &Rs3, const std::vector<double> &Rs3_minus, double eta3,
    double eta3_minus, double zeta, double acut, double three_body_decay, double three_body_weight,
    const std::vector<int> &elem_of_atom, std::size_t rep_size, std::vector<double> &rep,
    std::vector<double> &grad
) {
    const std::size_t nbasis3_minus = Rs3_minus.size();
    switch (type) {
        case ThreeBodyType::OddFourier_Rbar:
            three_body_a1_grad(
                natoms,
                nelements,
                nbasis2,
                nbasis3,
                nabasis,
                coords,
                D,
                D2,
                invD,
                invD2,
                rdecay3,
                Rs3,
                eta3,
                zeta,
                acut,
                three_body_decay,
                three_body_weight,
                elem_of_atom,
                rep_size,
                rep,
                grad
            );
            break;
        case ThreeBodyType::CosineSeries_Rbar:
            three_body_a2_grad(
                natoms,
                nelements,
                nbasis2,
                nbasis3,
                nabasis,
                coords,
                D,
                D2,
                invD,
                invD2,
                rdecay3,
                Rs3,
                eta3,
                acut,
                three_body_decay,
                three_body_weight,
                elem_of_atom,
                rep_size,
                rep,
                grad
            );
            break;
        case ThreeBodyType::OddFourier_SplitR:
            three_body_a3_grad(
                natoms,
                nelements,
                nbasis2,
                nbasis3,
                nbasis3_minus,
                nabasis,
                coords,
                D,
                D2,
                invD,
                invD2,
                rdecay3,
                Rs3,
                Rs3_minus,
                eta3,
                eta3_minus,
                zeta,
                acut,
                three_body_decay,
                three_body_weight,
                elem_of_atom,
                rep_size,
                rep,
                grad
            );
            break;
        case ThreeBodyType::CosineSeries_SplitR:
            three_body_a4_grad(
                natoms,
                nelements,
                nbasis2,
                nbasis3,
                nbasis3_minus,
                nabasis,
                coords,
                D,
                D2,
                invD,
                invD2,
                rdecay3,
                Rs3,
                Rs3_minus,
                eta3,
                eta3_minus,
                acut,
                three_body_decay,
                three_body_weight,
                elem_of_atom,
                rep_size,
                rep,
                grad
            );
            break;
        case ThreeBodyType::CosineSeries_SplitR_NoATM:
            three_body_a5_grad(
                natoms,
                nelements,
                nbasis2,
                nbasis3,
                nbasis3_minus,
                nabasis,
                coords,
                D,
                D2,
                invD,
                invD2,
                rdecay3,
                Rs3,
                Rs3_minus,
                eta3,
                eta3_minus,
                acut,
                three_body_weight,
                elem_of_atom,
                rep_size,
                rep,
                grad
            );
            break;
    }
}

// ==================== Public API ====================

void generate(
    const double *coords, const int *nuclear_z, std::size_t natoms,
    const std::vector<int> &elements, const std::vector<double> &Rs2,
    const std::vector<double> &Rs3, const std::vector<double> &Rs3_minus, double eta2, double eta3,
    double eta3_minus, double zeta, double rcut, double acut, double two_body_decay,
    double three_body_decay, double three_body_weight, TwoBodyType two_body_type,
    ThreeBodyType three_body_type, int nabasis, std::vector<double> &rep
) {
    const std::size_t nelements = elements.size();
    const std::size_t nbasis2 = Rs2.size();
    const std::size_t nbasis3 = Rs3.size();
    const std::size_t nab = static_cast<std::size_t>(nabasis);

    const std::size_t rep_size =
        compute_rep_size(nelements, nbasis2, nbasis3, nab, three_body_type, Rs3_minus.size());
    rep.assign(natoms * rep_size, 0.0);

    const std::vector<int> elem_of_atom = build_elem_map(nuclear_z, elements, natoms);

    // Distances and decays
    const std::vector<double> D = pairwise_distances(coords, natoms);
    std::vector<double> rdecay2, rdecay3;
    decay_matrix(D, (rcut > 0 ? 1.0 / rcut : 0.0), natoms, rdecay2);
    decay_matrix(D, (acut > 0 ? 1.0 / acut : 0.0), natoms, rdecay3);

    // Two-body
    two_body_forward(
        two_body_type,
        natoms,
        nbasis2,
        nelements,
        D,
        rdecay2,
        Rs2,
        eta2,
        two_body_decay,
        rcut,
        elem_of_atom,
        rep_size,
        rep
    );

    // Three-body
    if (three_body_weight != 0.0) {
        three_body_forward(
            three_body_type,
            natoms,
            nelements,
            nbasis2,
            nbasis3,
            nab,
            coords,
            D,
            rdecay3,
            Rs3,
            Rs3_minus,
            eta3,
            eta3_minus,
            zeta,
            acut,
            three_body_decay,
            three_body_weight,
            elem_of_atom,
            rep_size,
            rep
        );
    }
}

void generate_and_gradients(
    const double *coords, const int *nuclear_z, std::size_t natoms,
    const std::vector<int> &elements, const std::vector<double> &Rs2,
    const std::vector<double> &Rs3, const std::vector<double> &Rs3_minus, double eta2, double eta3,
    double eta3_minus, double zeta, double rcut, double acut, double two_body_decay,
    double three_body_decay, double three_body_weight, TwoBodyType two_body_type,
    ThreeBodyType three_body_type, int nabasis, std::vector<double> &rep, std::vector<double> &grad
) {
    const std::size_t nelements = elements.size();
    const std::size_t nbasis2 = Rs2.size();
    const std::size_t nbasis3 = Rs3.size();
    const std::size_t nab = static_cast<std::size_t>(nabasis);

    const std::size_t rep_size =
        compute_rep_size(nelements, nbasis2, nbasis3, nab, three_body_type, Rs3_minus.size());
    rep.assign(natoms * rep_size, 0.0);
    grad.assign(natoms * rep_size * natoms * 3, 0.0);

    const std::vector<int> elem_of_atom = build_elem_map(nuclear_z, elements, natoms);

    // Distances and derived quantities
    const std::vector<double> D = pairwise_distances(coords, natoms);
    std::vector<double> D2(natoms * natoms, 0.0), invD(natoms * natoms, 0.0),
        invD2(natoms * natoms, 0.0);
    for (std::size_t i = 0; i < natoms; ++i) {
        for (std::size_t j = i + 1; j < natoms; ++j) {
            double rij = D[idx2(i, j, natoms)];
            double rij2 = std::max(rij * rij, kf::EPS);
            double invr = 1.0 / rij;
            double invr2 = 1.0 / rij2;
            D2[idx2(i, j, natoms)] = D2[idx2(j, i, natoms)] = rij2;
            invD[idx2(i, j, natoms)] = invD[idx2(j, i, natoms)] = invr;
            invD2[idx2(i, j, natoms)] = invD2[idx2(j, i, natoms)] = invr2;
        }
    }

    std::vector<double> rdecay2, rdecay3;
    if (rcut > 0)
        decay_matrix(D, 1.0 / rcut, natoms, rdecay2);
    else
        rdecay2.assign(natoms * natoms, 1.0);
    if (acut > 0)
        decay_matrix(D, 1.0 / acut, natoms, rdecay3);
    else
        rdecay3.assign(natoms * natoms, 1.0);

    // Two-body (values + gradients)
    two_body_grad(
        two_body_type,
        natoms,
        nbasis2,
        coords,
        D,
        rdecay2,
        Rs2,
        eta2,
        two_body_decay,
        rcut,
        elem_of_atom,
        rep_size,
        rep,
        grad
    );

    // Three-body (values + gradients)
    if (three_body_weight != 0.0) {
        three_body_grad(
            three_body_type,
            natoms,
            nelements,
            nbasis2,
            nbasis3,
            nab,
            coords,
            D,
            D2,
            invD,
            invD2,
            rdecay3,
            Rs3,
            Rs3_minus,
            eta3,
            eta3_minus,
            zeta,
            acut,
            three_body_decay,
            three_body_weight,
            elem_of_atom,
            rep_size,
            rep,
            grad
        );
    }
}

}  // namespace fchl19::variants
}  // namespace kf
