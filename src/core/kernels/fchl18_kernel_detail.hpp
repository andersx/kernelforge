#pragma once
// Internal helpers shared by the FCHL18 CPU kernel translation units
// (fchl18_scalar.cpp, fchl18_gradient.cpp, fchl18_hessian.cpp).
// Not part of the public interface: include core/kernels/fchl18_kernel.hpp instead.

#include "core/kernels/fchl18_alchemy.hpp"
#include "core/representations/fchl18_repr.hpp"
#include "common/rfp_utils.hpp"
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <vector>
#include <omp.h>

#include "core/kernels/fchl18_kernel.hpp"

namespace kf::fchl18 {

struct AtomData {
    int n_neigh;
    std::vector<double> ksi;
    std::vector<double> cosp;
    std::vector<double> sinp;
};

struct AtomDataGrad {
    int n_neigh;
    std::vector<double> ksi;
    std::vector<double> cosp;
    std::vector<double> sinp;
    // Gradients: d(ksi[k])/dR[alpha,mu]  layout: [k * na3 + alpha*3 + mu]
    std::vector<double> dksi;
    // d(cosp[p,m,neigh])/dR[alpha,mu]    layout: [flat_idx * na3 + alpha*3 + mu]
    std::vector<double> dcosp;
    std::vector<double> dsinp;
    // Neighbour slot k -> atom index in molecule A (built once, reused for dri).
    std::vector<int> nbr_atom_idx;
};

struct GradBSide {
    std::vector<int> z_to_idx;
    std::vector<int> idx_to_z;
    int pmax = 0;
    std::vector<AtomData> adB;
    std::vector<double> ss_B;
    std::vector<double> s_prefactor;
    std::vector<double> pd;
    int emax = 0;
    bool use_alchemy = false;
    double true_distance_scale = 0.0;
    double true_angular_scale = 0.0;
    double inv_sigma2 = 0.0;
};

// Optional phase timers for KF_HESS_PHASE=1.
struct HessPhaseAccum {
    std::atomic<double> cache_build{0.0};
    std::atomic<double> pair_grad{0.0};
    std::atomic<double> pair_cross{0.0};
    std::atomic<double> pair_accum{0.0};
    std::atomic<double> pair_mismatch{0.0};
    std::atomic<long long> n_matched{0};
    std::atomic<long long> n_mismatch{0};
};

inline bool hess_phase_enabled() {
    static const bool on = [] {
        const char *e = std::getenv("KF_HESS_PHASE");
        return e && e[0] == '1';
    }();
    return on;
}

inline double hess_now() {
    using clock = std::chrono::steady_clock;
    return std::chrono::duration<double>(clock::now().time_since_epoch()).count();
}

inline void hess_phase_add(std::atomic<double> &slot, double dt) {
    double cur = slot.load(std::memory_order_relaxed);
    while (!slot.compare_exchange_weak(cur, cur + dt, std::memory_order_relaxed)) {
    }
}

// Fast integer power: x^n for small non-negative integer n.
inline double ipow(double x, int n) {
    double r = 1.0;
    for (; n > 0; --n)
        r *= x;
    return r;
}

// Generalised power: uses ipow when exponent is a small integer, std::pow otherwise.
inline double fast_pow(double x, double p) {
    const int ip = static_cast<int>(p);
    if (static_cast<double>(ip) == p && ip >= 0 && ip <= 16) return ipow(x, ip);
    return std::pow(x, p);
}

// Cosine-based cutoff damping function.
// Returns 1 below rl=cut_start*cut_distance, 0 above cut_distance,
// and a smooth quintic interpolant in between.
inline double cut_function(double r, double cut_start, double cut_distance) {
    const double ru = cut_distance;
    const double rl = cut_start * cut_distance;

    if (r >= ru) return 0.0;
    if (r <= rl) return 1.0;

    const double x = (ru - r) / (ru - rl);
    return 10.0 * x * x * x - 15.0 * x * x * x * x + 6.0 * x * x * x * x * x;
}

// clamp to [-1, 1]
inline double clamp11(double x) {
    return x < -1.0 ? -1.0 : (x > 1.0 ? 1.0 : x);
}

// Derivative of cut_function w.r.t. r.
inline double cut_function_deriv(double r, double cut_start, double cut_distance) {
    const double ru = cut_distance;
    const double rl = cut_start * cut_distance;

    if (r >= ru || r <= rl) return 0.0;

    const double x = (ru - r) / (ru - rl);
    const double dxdr = -1.0 / (ru - rl);
    // f(x) = 10x^3 - 15x^4 + 6x^5  =>  df/dx = 30x^2 - 60x^3 + 30x^4
    const double dfdx = 30.0 * x * x - 60.0 * x * x * x + 30.0 * x * x * x * x;
    return dfdx * dxdr;
}

// Derivative of fast_pow(r, p) w.r.t. r: p * r^(p-1)
inline double fast_pow_deriv(double r, double p) {
    if (p == 0.0) return 0.0;
    return p * fast_pow(r, p - 1.0);
}

inline HessPhaseAccum g_hess_phase;

double get_angular_norm2(double t_width);

std::vector<int> invert_z_to_idx(const std::vector<int> &z_to_idx, int pmax);

std::vector<AtomData> precompute_atom_data(
    const double *x,  // (nm, max_size, 5, max_size) row-major
    const int *n,     // (nm) atom counts
    const int *nn,    // (nm * max_size) neighbour counts
    int nm, int max_size, double two_body_power, double cut_start, double cut_distance,
    double three_body_power, int order, int pmax,
    const int *z_to_idx,  // compact element map (size 256)
    bool use_atm
);

std::vector<double> compute_self_scalars(
    const double *x,  // (nm, max_size, 5, max_size)
    const int *n,     // (nm)
    const std::vector<AtomData> &ad, int nm, int max_size, int order, int pmax, double t_width,
    double d_width, double ang_norm2, double distance_scale, double angular_scale,
    bool use_alchemy = false, const double *pd = nullptr, int emax = 0,
    const int *idx_to_z = nullptr
);

std::vector<AtomDataGrad> precompute_atom_data_grad(
    const double *x,     // (max_size, 5, max_size) for one molecule
    const int *n_vec,    // {n_atoms_A}
    const int *nn_flat,  // (max_size) neighbour counts
    int n_atoms_A, int max_size, const double *coords_A, const int *z_A, double two_body_power,
    double cut_start, double cut_distance, double three_body_power, int order, int pmax,
    const int *z_to_idx, bool use_atm, bool parallel_atoms
);

// Overload that also accepts dri1 (d(ri)/dR for each neighbour slot i of atom 1)
// and adds the dG/dR contribution.
// dri1 layout: [neigh_slot * na3 + alpha*3 + mu]  (same as dksi1)
// Hot path (called per atom pair by the gradient and Hessian kernels): defined
// inline here so both translation units can inline it.
inline double scalar_noalchemy_and_grad_full(
    const double *x1_chan, int max_size1, int n1, const double *ksi1, const double *dksi1,
    const double *dri1, const double *cos1, const double *sin1, const double *dcos1,
    const double *dsin1, const double *x2_chan, int max_size2, int n2, const double *ksi2,
    const double *cos2, const double *sin2, double d_width, int order, int pmax,
    const double *s_prefactor, double distance_scale, double angular_scale, int n_atoms_A,
    std::vector<double> &ds_dR, bool use_alchemy = false, const double *pd = nullptr,
    int emax = 0, const int *idx_to_z = nullptr
) {
    // No-alchemy: centrals must match. Alchemy: scale by pd(Zc1,Zc2) (R-independent).
    const int Z1 = static_cast<int>(x1_chan[1 * max_size1 + 0]);
    const int Z2 = static_cast<int>(x2_chan[1 * max_size2 + 0]);
    const double pd_central =
        use_alchemy ? pd_lookup(pd, emax, Z1, Z2) : (Z1 == Z2 ? 1.0 : 0.0);
    if (pd_central == 0.0) {
        ds_dR.assign(static_cast<std::size_t>(n_atoms_A) * 3, 0.0);
        return 0.0;
    }

    const std::size_t na3 = static_cast<std::size_t>(n_atoms_A) * 3;
    ds_dR.assign(na3, 0.0);

    const double inv_width = -1.0 / (4.0 * d_width * d_width);
    const double maxgausdist2 = (8.0 * d_width) * (8.0 * d_width);

    double aadist = 1.0;

    // Layout helpers (order and max_size are invariant in the hot loops).
    const std::size_t ord = static_cast<std::size_t>(order);
    const std::size_t ms1 = static_cast<std::size_t>(max_size1);
    const std::size_t ms2 = static_cast<std::size_t>(max_size2);

    for (int i = 1; i < n1; ++i) {
        const int Zi = static_cast<int>(x1_chan[1 * max_size1 + i]);
        const double ri = x1_chan[i];
        const std::size_t i_na3 = static_cast<std::size_t>(i) * na3;

        for (int j = 1; j < n2; ++j) {
            const int Zj = static_cast<int>(x2_chan[1 * max_size2 + j]);
            const double pd_ij =
                use_alchemy ? pd_lookup(pd, emax, Zi, Zj) : (Zi == Zj ? 1.0 : 0.0);
            if (pd_ij == 0.0) continue;

            const double rj = x2_chan[j];
            const double dr = ri - rj;
            const double r2 = dr * dr;
            if (r2 >= maxgausdist2) continue;

            // Fold pd_ij into G (constant w.r.t. R).
            const double G = std::exp(r2 * inv_width) * pd_ij;
            const double dG_dri = G * 2.0 * dr * inv_width;

            // Angular scalar. Alchemy crosses element channels with pd(Zp1,Zp2).
            double angular = 0.0;
            if (order == 1 || order == 2) {
                if (!use_alchemy) {
                    for (int p = 0; p < pmax; ++p) {
                        const std::size_t base1 = static_cast<std::size_t>(p) * ord * ms1 + i;
                        const std::size_t base2 = static_cast<std::size_t>(p) * ord * ms2 + j;
                        angular += (cos1[base1] * cos2[base2] + sin1[base1] * sin2[base2]) *
                                   s_prefactor[0];
                    }
                } else {
                    for (int p1 = 0; p1 < pmax; ++p1) {
                        const std::size_t base1 = static_cast<std::size_t>(p1) * ord * ms1 + i;
                        const double c1 = cos1[base1];
                        const double s1v = sin1[base1];
                        if (c1 == 0.0 && s1v == 0.0) continue;
                        const int Zp1 = idx_to_z[p1];
                        for (int p2 = 0; p2 < pmax; ++p2) {
                            const double pd_pp = pd_lookup(pd, emax, Zp1, idx_to_z[p2]);
                            if (pd_pp == 0.0) continue;
                            const std::size_t base2 = static_cast<std::size_t>(p2) * ord * ms2 + j;
                            angular += (c1 * cos2[base2] + s1v * sin2[base2]) * pd_pp * s_prefactor[0];
                        }
                    }
                }
            } else {
                for (int m = 0; m < order; m += 2) {
                    double ang_m = 0.0;
                    if (!use_alchemy) {
                        for (int p = 0; p < pmax; ++p) {
                            const std::size_t i1 = static_cast<std::size_t>(p) * ord * ms1 +
                                                   static_cast<std::size_t>(m) * ms1 +
                                                   static_cast<std::size_t>(i);
                            const std::size_t i2 = static_cast<std::size_t>(p) * ord * ms2 +
                                                   static_cast<std::size_t>(m) * ms2 +
                                                   static_cast<std::size_t>(j);
                            ang_m += cos1[i1] * cos2[i2] + sin1[i1] * sin2[i2];
                        }
                    } else {
                        for (int p1 = 0; p1 < pmax; ++p1) {
                            const std::size_t i1 = static_cast<std::size_t>(p1) * ord * ms1 +
                                                   static_cast<std::size_t>(m) * ms1 +
                                                   static_cast<std::size_t>(i);
                            const double c1 = cos1[i1];
                            const double s1v = sin1[i1];
                            if (c1 == 0.0 && s1v == 0.0) continue;
                            const int Zp1 = idx_to_z[p1];
                            for (int p2 = 0; p2 < pmax; ++p2) {
                                const double pd_pp = pd_lookup(pd, emax, Zp1, idx_to_z[p2]);
                                if (pd_pp == 0.0) continue;
                                const std::size_t i2 = static_cast<std::size_t>(p2) * ord * ms2 +
                                                       static_cast<std::size_t>(m) * ms2 +
                                                       static_cast<std::size_t>(j);
                                ang_m += (c1 * cos2[i2] + s1v * sin2[i2]) * pd_pp;
                            }
                        }
                    }
                    angular += ang_m * s_prefactor[m];
                }
            }

            const double W_ksi = ksi1[i] * ksi2[j];
            const double W = W_ksi * distance_scale + angular * angular_scale;
            aadist += G * W;

            const double G_dist = G * distance_scale;
            const double G_ang = G * angular_scale;
            const double ksi2_j = ksi2[j];

            // Gradient: loop (p,m) outer so cos2/sin2 load once; amu inner.
            // Two-body (ksi + distance) contribution.
#ifdef _OPENMP
    #pragma omp simd
#endif
            for (std::size_t amu = 0; amu < na3; ++amu) {
                const double dG_dR = dG_dri * dri1[i_na3 + amu];
                const double dW_ksi = dksi1[i_na3 + amu] * ksi2_j;
                ds_dR[amu] += dG_dR * W + G_dist * dW_ksi;
            }

            // Angular gradient contribution (active Fourier modes only).
            if (order == 1 || order == 2) {
                const double sp0 = s_prefactor[0];
                if (!use_alchemy) {
                    for (int p = 0; p < pmax; ++p) {
                        const std::size_t base1 = static_cast<std::size_t>(p) * ord * ms1 + i;
                        const std::size_t base2 = static_cast<std::size_t>(p) * ord * ms2 + j;
                        const double c2_0 = cos2[base2];
                        const double s2_0 = sin2[base2];
                        const std::size_t fi0 = base1 * na3;
#ifdef _OPENMP
    #pragma omp simd
#endif
                        for (std::size_t amu = 0; amu < na3; ++amu) {
                            ds_dR[amu] += G_ang * sp0 *
                                          (dcos1[fi0 + amu] * c2_0 + dsin1[fi0 + amu] * s2_0);
                        }
                    }
                } else {
                    for (int p1 = 0; p1 < pmax; ++p1) {
                        const std::size_t base1 = static_cast<std::size_t>(p1) * ord * ms1 + i;
                        const std::size_t fi0 = base1 * na3;
                        const int Zp1 = idx_to_z[p1];
                        for (int p2 = 0; p2 < pmax; ++p2) {
                            const double pd_pp = pd_lookup(pd, emax, Zp1, idx_to_z[p2]);
                            if (pd_pp == 0.0) continue;
                            const std::size_t base2 = static_cast<std::size_t>(p2) * ord * ms2 + j;
                            const double c2_0 = cos2[base2] * pd_pp;
                            const double s2_0 = sin2[base2] * pd_pp;
#ifdef _OPENMP
    #pragma omp simd
#endif
                            for (std::size_t amu = 0; amu < na3; ++amu) {
                                ds_dR[amu] += G_ang * sp0 *
                                              (dcos1[fi0 + amu] * c2_0 + dsin1[fi0 + amu] * s2_0);
                            }
                        }
                    }
                }
            } else {
                for (int m = 0; m < order; m += 2) {
                    const double spf = s_prefactor[m];
                    if (!use_alchemy) {
                        for (int p = 0; p < pmax; ++p) {
                            const std::size_t i1 = static_cast<std::size_t>(p) * ord * ms1 +
                                                   static_cast<std::size_t>(m) * ms1 +
                                                   static_cast<std::size_t>(i);
                            const std::size_t i2 = static_cast<std::size_t>(p) * ord * ms2 +
                                                   static_cast<std::size_t>(m) * ms2 +
                                                   static_cast<std::size_t>(j);
                            const double c2 = cos2[i2];
                            const double s2 = sin2[i2];
                            const std::size_t fi = i1 * na3;
                            for (std::size_t amu = 0; amu < na3; ++amu) {
                                ds_dR[amu] +=
                                    G_ang * spf * (dcos1[fi + amu] * c2 + dsin1[fi + amu] * s2);
                            }
                        }
                    } else {
                        for (int p1 = 0; p1 < pmax; ++p1) {
                            const std::size_t i1 = static_cast<std::size_t>(p1) * ord * ms1 +
                                                   static_cast<std::size_t>(m) * ms1 +
                                                   static_cast<std::size_t>(i);
                            const std::size_t fi = i1 * na3;
                            const int Zp1 = idx_to_z[p1];
                            for (int p2 = 0; p2 < pmax; ++p2) {
                                const double pd_pp = pd_lookup(pd, emax, Zp1, idx_to_z[p2]);
                                if (pd_pp == 0.0) continue;
                                const std::size_t i2 = static_cast<std::size_t>(p2) * ord * ms2 +
                                                       static_cast<std::size_t>(m) * ms2 +
                                                       static_cast<std::size_t>(j);
                                const double c2 = cos2[i2] * pd_pp;
                                const double s2 = sin2[i2] * pd_pp;
                                for (std::size_t amu = 0; amu < na3; ++amu) {
                                    ds_dR[amu] += G_ang * spf *
                                                  (dcos1[fi + amu] * c2 + dsin1[fi + amu] * s2);
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    // Central pd scale (constant w.r.t. R).
    if (pd_central != 1.0) {
        aadist *= pd_central;
        for (std::size_t amu = 0; amu < na3; ++amu)
            ds_dR[amu] *= pd_central;
    }
    return aadist;
}

GradBSide build_grad_b_side(
    const double *x2, const int *n2, const int *nn2, int nm2, int max_size2,
    std::vector<int> z_to_idx, int pmax, double sigma, double two_body_scaling,
    double two_body_width, double two_body_power, double three_body_scaling,
    double three_body_width, double three_body_power, double cut_start, double cut_distance,
    int fourier_order, bool use_atm, bool use_alchemy = false,
    double alchemy_period_width = 1.6, double alchemy_group_width = 1.6
);

int build_element_map_zlists_and_repr(
    const std::vector<std::vector<int>> &z_lists, const double *x2, const int *n2, const int *nn2,
    int nm2, int max_size2, std::vector<int> &z_to_idx
);

void gradient_one_A_against_B(
    const double *coords_A, const int *z_A, int n_atoms_A, const double *x2, const int *n2,
    const int *nn2, int nm2, int max_size2, const GradBSide &B, double two_body_width,
    double two_body_power, double three_body_power, double cut_start, double cut_distance,
    int fourier_order, bool use_atm, bool parallel_over_B, double *grad_out
);

}  // namespace kf::fchl18
