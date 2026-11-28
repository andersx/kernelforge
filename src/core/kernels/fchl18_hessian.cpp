// FCHL18 second-derivative kernels and matvec inference: hessian, full, *_matvec.
#include "common/rfp_index.hpp"
#include "core/kernels/fchl18_kernel_detail.hpp"

namespace kf {
namespace fchl18 {

// =============================================================================
// Cross-Hessian of the FCHL18 scalar product s(i,j) w.r.t. R_A and R_B.
//
// Computes H[α*3+μ, β*3+ν] = d²s(i,j) / dR_A[α,μ] dR_B[β,ν]
//
// Restriction: cut_function == 1 everywhere (cut_distance=1e6 or cut_start>=1).
// ATM is supported via AtomDataGrad (first derivatives of atm in three-body
// Fourier). Under the inactive-cutoff factorization,
// V(p,q) = ksi_A[p]*ksi_B[q]*d_scale + angular_A[p]*angular_B[q]*a_scale, so
// d²V/dR_A dR_B = 0 and only three terms survive:
//
//   Term 1: dG/dr_p * d(r_p)/dR_A * dV/dR_B
//   Term 2: dG/dr_q * d(r_q)/dR_B * dV/dR_A
//   Term 3: d²G/dr_p dr_q * d(r_p)/dR_A * d(r_q)/dR_B * V
//
// where G = exp(γ*(r_p-r_q)²), γ = -1/(4*w²).
//
// Inputs:
//   x1_chan : (5, max_size1) atom-channel block for atom i (A-side)
//   x2_chan : (5, max_size2) atom-channel block for atom j (B-side)
//   adi     : AtomDataGrad for atom i (ksi, cosp, sinp, dksi, dcosp, dsinp)
//   adj     : AtomDataGrad for atom j (same)
//   dri_i   : d(r_ik)/dR_A[α,μ]  layout [k*na3_A + α*3 + μ]
//   dri_j   : d(r_jq)/dR_B[β,ν]  layout [q*na3_B + β*3 + ν]
//   hess    : output (n_atoms_A*3, n_atoms_B*3), accumulated (not zeroed here)
// =============================================================================
static void scalar_noalchemy_cross_hessian(
    const double *x1_chan, int max_size1, int n1, const double *x2_chan, int max_size2, int n2,
    const AtomDataGrad &adi, const double *dri_i, const AtomDataGrad &adj, const double *dri_j,
    double d_width, int order, int pmax, const double *s_prefactor, double distance_scale,
    double angular_scale, int n_atoms_A, int n_atoms_B,
    std::vector<double> &hess,  // (n_atoms_A*3, n_atoms_B*3) accumulated
    bool use_alchemy = false, const double *pd = nullptr, int emax = 0,
    const int *idx_to_z = nullptr
) {
    // No-alchemy: central atoms must have the same nuclear charge (matches Fortran
    // scalar_noalchemy). Alchemy: scale by pd(Zc1,Zc2) (R-independent).
    const int Z1 = static_cast<int>(x1_chan[1 * max_size1 + 0]);
    const int Z2 = static_cast<int>(x2_chan[1 * max_size2 + 0]);
    const double pd_central = use_alchemy ? pd_lookup(pd, emax, Z1, Z2) : (Z1 == Z2 ? 1.0 : 0.0);
    if (pd_central == 0.0) return;

    const double inv_width = -1.0 / (4.0 * d_width * d_width);  // = γ
    const double maxgausdist2 = (8.0 * d_width) * (8.0 * d_width);

    const int na3A = n_atoms_A * 3;
    const int na3B = n_atoms_B * 3;

    auto cos1_idx = [&](int p, int m, int neigh) -> std::size_t {
        return static_cast<std::size_t>(p) * order * max_size1 +
               static_cast<std::size_t>(m) * max_size1 + neigh;
    };
    auto cos2_idx = [&](int p, int m, int neigh) -> std::size_t {
        return static_cast<std::size_t>(p) * order * max_size2 +
               static_cast<std::size_t>(m) * max_size2 + neigh;
    };

    // ---- Pack per-neighbour data into contiguous channel vectors --------------
    //
    // V(p,q)       = Σ_c Avec_raw[p][c] * Bvec_w[q][c]
    // dV/dR_A      = Σ_c Ar[p][amu][c]  * Bvec_w[q][c]
    // dV/dR_B      = Σ_c Br[q][bnu][c]  * Avec_w[p][c]
    // d²V/dRA dRB  = Σ_c Arw[p][amu][c] * Br[q][bnu][c]
    //
    // with channels c = 0 (ksi) and c = 1 + 2*(m*pmax + pp) + {0 (cos), 1 (sin)}, and
    // weights wc[0] = distance_scale, wc[c>0] = s_prefactor[m] * angular_scale.
    // The B-side gradients are stored channel-major (BrT[q][c][bnu]) so the inner loops over
    // bnu are contiguous and vectorisable.
    const int C = 1 + 2 * order * pmax;
    thread_local std::vector<double> wc, Ar, Arw, BrT, Avec_raw, Avec_w, Bvec_w, dV_dRA, dV_dRB;
    wc.assign(C, 0.0);
    wc[0] = distance_scale;
    for (int m = 0; m < order; ++m)
        for (int pp = 0; pp < pmax; ++pp) {
            const int k = 1 + 2 * (m * pmax + pp);
            wc[k] = wc[k + 1] = s_prefactor[m] * angular_scale;
        }

    Ar.resize(static_cast<std::size_t>(n1) * na3A * C);
    Arw.resize(Ar.size());
    Avec_raw.resize(static_cast<std::size_t>(n1) * C);
    Avec_w.resize(Avec_raw.size());
    for (int p = 1; p < n1; ++p) {
        double *ar_raw = &Avec_raw[static_cast<std::size_t>(p) * C];
        ar_raw[0] = adi.ksi[p];
        for (int m = 0; m < order; ++m)
            for (int pp = 0; pp < pmax; ++pp) {
                const int k = 1 + 2 * (m * pmax + pp);
                const std::size_t fi = cos1_idx(pp, m, p);
                ar_raw[k] = adi.cosp[fi];
                ar_raw[k + 1] = adi.sinp[fi];
            }
        for (int c = 0; c < C; ++c)
            Avec_w[static_cast<std::size_t>(p) * C + c] = ar_raw[c] * wc[c];

        for (int amu = 0; amu < na3A; ++amu) {
            double *ar = &Ar[(static_cast<std::size_t>(p) * na3A + amu) * C];
            double *arw = &Arw[(static_cast<std::size_t>(p) * na3A + amu) * C];
            ar[0] = adi.dksi[static_cast<std::size_t>(p) * na3A + amu];
            for (int m = 0; m < order; ++m)
                for (int pp = 0; pp < pmax; ++pp) {
                    const int k = 1 + 2 * (m * pmax + pp);
                    const std::size_t fi = cos1_idx(pp, m, p);
                    ar[k] = adi.dcosp[fi * na3A + amu];
                    ar[k + 1] = adi.dsinp[fi * na3A + amu];
                }
            for (int c = 0; c < C; ++c)
                arw[c] = ar[c] * wc[c];
        }
    }

    BrT.resize(static_cast<std::size_t>(n2) * C * na3B);
    Bvec_w.resize(static_cast<std::size_t>(n2) * C);
    for (int q = 1; q < n2; ++q) {
        double *bw = &Bvec_w[static_cast<std::size_t>(q) * C];
        bw[0] = adj.ksi[q] * wc[0];
        for (int m = 0; m < order; ++m)
            for (int pp = 0; pp < pmax; ++pp) {
                const int k = 1 + 2 * (m * pmax + pp);
                const std::size_t fi = cos2_idx(pp, m, q);
                bw[k] = adj.cosp[fi] * wc[k];
                bw[k + 1] = adj.sinp[fi] * wc[k + 1];
            }
        double *bt = &BrT[static_cast<std::size_t>(q) * C * na3B];
        for (int bnu = 0; bnu < na3B; ++bnu) {
            bt[bnu] = adj.dksi[static_cast<std::size_t>(q) * na3B + bnu];
            for (int m = 0; m < order; ++m)
                for (int pp = 0; pp < pmax; ++pp) {
                    const int k = 1 + 2 * (m * pmax + pp);
                    const std::size_t fi = cos2_idx(pp, m, q);
                    bt[static_cast<std::size_t>(k) * na3B + bnu] = adj.dcosp[fi * na3B + bnu];
                    bt[static_cast<std::size_t>(k + 1) * na3B + bnu] = adj.dsinp[fi * na3B + bnu];
                }
        }
    }

    // Alchemy: cross element channels of the angular term with pd(Zp1,Zp2). The channel
    // mixing is linear and acts only on the B side:
    //   Bmix[(m,p1,t)] = sum_p2 pd(Zp1,Zp2) * B[(m,p2,t)]
    // (wc depends only on m, so applying it before/after mixing is equivalent). Since
    // V, dV/dR_A use Bvec_w and dV/dR_B, d2V use BrT, mixing those two arrays suffices.
    if (use_alchemy && pmax > 1) {
        thread_local std::vector<double> PP, tmp_bw, tmp_bt;
        PP.assign(static_cast<std::size_t>(pmax) * pmax, 0.0);
        for (int p1 = 0; p1 < pmax; ++p1)
            for (int p2 = 0; p2 < pmax; ++p2)
                PP[static_cast<std::size_t>(p1) * pmax + p2] =
                    pd_lookup(pd, emax, idx_to_z[p1], idx_to_z[p2]);
        tmp_bw.resize(static_cast<std::size_t>(C));
        tmp_bt.resize(static_cast<std::size_t>(C) * na3B);
        for (int q = 1; q < n2; ++q) {
            double *bw = &Bvec_w[static_cast<std::size_t>(q) * C];
            double *bt = &BrT[static_cast<std::size_t>(q) * C * na3B];
            std::copy(bw, bw + C, tmp_bw.begin());
            std::copy(bt, bt + static_cast<std::size_t>(C) * na3B, tmp_bt.begin());
            for (int m = 0; m < order; ++m) {
                for (int t = 0; t < 2; ++t) {
                    for (int p1 = 0; p1 < pmax; ++p1) {
                        const int k1 = 1 + 2 * (m * pmax + p1) + t;
                        double s = 0.0;
                        double *dst = bt + static_cast<std::size_t>(k1) * na3B;
                        for (int bnu = 0; bnu < na3B; ++bnu)
                            dst[bnu] = 0.0;
                        for (int p2 = 0; p2 < pmax; ++p2) {
                            const double w = PP[static_cast<std::size_t>(p1) * pmax + p2];
                            if (w == 0.0) continue;
                            const int k2 = 1 + 2 * (m * pmax + p2) + t;
                            s += w * tmp_bw[static_cast<std::size_t>(k2)];
                            const double *src = &tmp_bt[static_cast<std::size_t>(k2) * na3B];
#pragma omp simd
                            for (int bnu = 0; bnu < na3B; ++bnu)
                                dst[bnu] += w * src[bnu];
                        }
                        bw[k1] = s;
                    }
                }
            }
        }
    }

    dV_dRA.resize(na3A);
    dV_dRB.resize(na3B);
    double *const hess_p = hess.data();

    for (int p = 1; p < n1; ++p) {
        const int Zp = static_cast<int>(x1_chan[1 * max_size1 + p]);
        const double rp = x1_chan[p];  // channel 0
        const double *ar_raw = &Avec_raw[static_cast<std::size_t>(p) * C];
        const double *aw = &Avec_w[static_cast<std::size_t>(p) * C];

        for (int q = 1; q < n2; ++q) {
            const int Zq = static_cast<int>(x2_chan[1 * max_size2 + q]);
            const double pd_pq = use_alchemy ? pd_lookup(pd, emax, Zp, Zq) : (Zp == Zq ? 1.0 : 0.0);
            if (pd_pq == 0.0) continue;

            const double rq = x2_chan[q];
            const double dr = rp - rq;
            const double r2 = dr * dr;
            if (r2 >= maxgausdist2) continue;

            // Fold pd(Zp,Zq) and the central pd (both R-independent) into G; every hess
            // term is linear in G, so this equals scaling the final result by pd_central.
            const double G = std::exp(r2 * inv_width) * pd_pq * pd_central;
            const double dG_drp = G * 2.0 * dr * inv_width;   //  G * 2γδ
            const double dG_drq = -G * 2.0 * dr * inv_width;  // -G * 2γδ
            // d²G / drp drq = G * 2γ * (2γδ² - 1)
            const double d2G_drpq = G * 2.0 * inv_width * (-2.0 * inv_width * r2 - 1.0);

            const double *bw = &Bvec_w[static_cast<std::size_t>(q) * C];
            const double *BrTq = &BrT[static_cast<std::size_t>(q) * C * na3B];
            const double *drq = dri_j + static_cast<std::size_t>(q) * na3B;

            double V = 0.0;
            for (int c = 0; c < C; ++c)
                V += ar_raw[c] * bw[c];

            // dV/dR_A[amu]
            for (int amu = 0; amu < na3A; ++amu) {
                const double *ar = &Ar[(static_cast<std::size_t>(p) * na3A + amu) * C];
                double s = 0.0;
                for (int c = 0; c < C; ++c)
                    s += ar[c] * bw[c];
                dV_dRA[amu] = s;
            }
            // dV/dR_B[bnu]
            {
                double *dB = dV_dRB.data();
                for (int bnu = 0; bnu < na3B; ++bnu)
                    dB[bnu] = 0.0;
                for (int c = 0; c < C; ++c) {
                    const double a = aw[c];
                    const double *bt = BrTq + static_cast<std::size_t>(c) * na3B;
#pragma omp simd
                    for (int bnu = 0; bnu < na3B; ++bnu)
                        dB[bnu] += a * bt[bnu];
                }
            }

            // Accumulate the four product-rule terms into hess[amu, bnu]:
            //   dG/dR_A * dV/dR_B + dG/dR_B * dV/dR_A + d²G/(drp drq) * drp/dRA * drq/dRB * V
            //   + G * d²V/dR_A dR_B
            for (int amu = 0; amu < na3A; ++amu) {
                const double drp_dRA = dri_i[static_cast<std::size_t>(p) * na3A + amu];
                const double k1 = dG_drp * drp_dRA;
                const double k2 = dG_drq * dV_dRA[amu] + d2G_drpq * drp_dRA * V;
                double *hrow = hess_p + static_cast<std::size_t>(amu) * na3B;
                const double *dB = dV_dRB.data();
#pragma omp simd
                for (int bnu = 0; bnu < na3B; ++bnu)
                    hrow[bnu] += k1 * dB[bnu] + k2 * drq[bnu];

                const double *arw = &Arw[(static_cast<std::size_t>(p) * na3A + amu) * C];
                for (int c = 0; c < C; ++c) {
                    const double s = G * arw[c];
                    const double *bt = BrTq + static_cast<std::size_t>(c) * na3B;
#pragma omp simd
                    for (int bnu = 0; bnu < na3B; ++bnu)
                        hrow[bnu] += s * bt[bnu];
                }
            }
        }
    }
}

// =============================================================================
// Hessian helpers: per-molecule cache + pair kernel (hoisted across many pairs).
// =============================================================================
struct HessMolSide {
    int n_atoms = 0;
    int max_size = 0;
    std::vector<double> x_mol;
    std::vector<int> nn_mol;
    std::vector<int> z_centre;  // central-atom Z per atom
    // atoms_by_z[Z] = atom indices with central nuclear charge Z (Z in 0..255).
    std::vector<std::vector<int>> atoms_by_z;
    std::vector<int> present_z;  // distinct Z values with at least one atom
    std::vector<AtomDataGrad> ad;
    std::vector<std::vector<double>> dri;
    std::vector<double> ss;
    std::vector<std::vector<double>> dss;
};

struct HessSharedParams {
    std::vector<int> z_to_idx;
    int pmax = 0;
    std::vector<double> s_prefactor;
    double true_distance_scale = 0.0;
    double true_angular_scale = 0.0;
    double inv_sigma2 = 0.0;
    double two_body_width = 0.0;
    int fourier_order = 0;
    // Periodic-table alchemy (empty / unused when use_alchemy == false).
    std::vector<double> pd;
    std::vector<int> idx_to_z;
    int emax = 0;
    bool use_alchemy = false;
};

static void build_dri_from_ad(
    const std::vector<AtomDataGrad> &ad, const double *x_mol, int n_atoms, int max_size,
    std::vector<std::vector<double>> &dri_out
) {
    const int na3 = n_atoms * 3;
    const std::size_t atom_stride = static_cast<std::size_t>(5) * max_size;
    dri_out.resize(static_cast<std::size_t>(n_atoms));
    for (int i = 0; i < n_atoms; ++i) {
        const AtomDataGrad &adi = ad[static_cast<std::size_t>(i)];
        const int n_neigh = adi.n_neigh;
        dri_out[static_cast<std::size_t>(i)].assign(static_cast<std::size_t>(n_neigh) * na3, 0.0);

        const double *atom_chan = x_mol + static_cast<std::size_t>(i) * atom_stride;
        const double *dist_chan = atom_chan;
        const double *xc = atom_chan + 2 * max_size;
        const double *yc = atom_chan + 3 * max_size;
        const double *zc = atom_chan + 4 * max_size;

        for (int k = 1; k < n_neigh; ++k) {
            const double r = dist_chan[k];
            if (r < 1e-14) continue;
            const int k_atom = adi.nbr_atom_idx[static_cast<std::size_t>(k)];
            if (k_atom < 0) continue;
            const double inv_r = 1.0 / r;
            const double dxk = xc[k], dyk = yc[k], dzk = zc[k];

            const std::size_t base_k = static_cast<std::size_t>(k) * na3 + k_atom * 3;
            const std::size_t base_i = static_cast<std::size_t>(k) * na3 + i * 3;
            auto &dri = dri_out[static_cast<std::size_t>(i)];
            dri[base_k + 0] = dxk * inv_r;
            dri[base_k + 1] = dyk * inv_r;
            dri[base_k + 2] = dzk * inv_r;
            dri[base_i + 0] = -dxk * inv_r;
            dri[base_i + 1] = -dyk * inv_r;
            dri[base_i + 2] = -dzk * inv_r;
        }
    }
}

static HessMolSide build_hess_mol_side(
    const double *coords, const int *z, int n_atoms, const HessSharedParams &P,
    double two_body_power, double three_body_power, double cut_start, double cut_distance,
    bool use_atm, bool parallel_atoms
) {
    HessMolSide S;
    S.n_atoms = n_atoms;
    S.max_size = n_atoms;
    kf::fchl18::generate_fchl18(coords, z, n_atoms, S.max_size, cut_distance, S.x_mol, S.nn_mol);

    const std::size_t atom_stride0 = static_cast<std::size_t>(5) * S.max_size;
    S.z_centre.resize(static_cast<std::size_t>(n_atoms));
    S.atoms_by_z.assign(256, {});
    S.present_z.clear();
    for (int i = 0; i < n_atoms; ++i) {
        const int zi = static_cast<int>(
            S.x_mol[static_cast<std::size_t>(i) * atom_stride0 + 1 * S.max_size + 0]
        );
        S.z_centre[static_cast<std::size_t>(i)] = zi;
        if (zi >= 0 && zi < 256) {
            if (S.atoms_by_z[static_cast<std::size_t>(zi)].empty()) S.present_z.push_back(zi);
            S.atoms_by_z[static_cast<std::size_t>(zi)].push_back(i);
        }
    }

    const std::vector<int> n_vec = {n_atoms};
    S.ad = precompute_atom_data_grad(
        S.x_mol.data(),
        n_vec.data(),
        S.nn_mol.data(),
        n_atoms,
        S.max_size,
        coords,
        z,
        two_body_power,
        cut_start,
        cut_distance,
        three_body_power,
        P.fourier_order,
        P.pmax,
        P.z_to_idx.data(),
        use_atm,
        parallel_atoms
    );

    build_dri_from_ad(S.ad, S.x_mol.data(), n_atoms, S.max_size, S.dri);

    const int na3 = n_atoms * 3;
    const std::size_t atom_stride = static_cast<std::size_t>(5) * S.max_size;
    S.ss.assign(static_cast<std::size_t>(n_atoms), 0.0);
    S.dss.resize(static_cast<std::size_t>(n_atoms));

    for (int i = 0; i < n_atoms; ++i) {
        const AtomDataGrad &adi = S.ad[static_cast<std::size_t>(i)];
        const double *x1_chan = S.x_mol.data() + static_cast<std::size_t>(i) * atom_stride;
        std::vector<double> ds_tmp;
        S.ss[static_cast<std::size_t>(i)] = scalar_noalchemy_and_grad_full(
            x1_chan,
            S.max_size,
            adi.n_neigh,
            adi.ksi.data(),
            adi.dksi.data(),
            S.dri[static_cast<std::size_t>(i)].data(),
            adi.cosp.data(),
            adi.sinp.data(),
            adi.dcosp.data(),
            adi.dsinp.data(),
            x1_chan,
            S.max_size,
            adi.n_neigh,
            adi.ksi.data(),
            adi.cosp.data(),
            adi.sinp.data(),
            P.two_body_width,
            P.fourier_order,
            P.pmax,
            P.s_prefactor.data(),
            P.true_distance_scale,
            P.true_angular_scale,
            n_atoms,
            ds_tmp,
            P.use_alchemy,
            P.use_alchemy ? P.pd.data() : nullptr,
            P.emax,
            P.use_alchemy ? P.idx_to_z.data() : nullptr
        );
        S.dss[static_cast<std::size_t>(i)].resize(static_cast<std::size_t>(na3));
        for (int q = 0; q < na3; ++q)
            S.dss[static_cast<std::size_t>(i)][static_cast<std::size_t>(q)] =
                2.0 * ds_tmp[static_cast<std::size_t>(q)];
    }
    return S;
}

static HessSharedParams build_hess_shared(
    const std::vector<std::vector<int>> &z_lists, double sigma, double two_body_scaling,
    double three_body_scaling, double three_body_width, double two_body_width, int fourier_order,
    bool use_alchemy = false, double alchemy_period_width = 1.6, double alchemy_group_width = 1.6
) {
    HessSharedParams P;
    P.use_alchemy = use_alchemy;
    P.emax = kAlchemyEmaxDefault;
    P.true_distance_scale = two_body_scaling / 16.0;
    P.true_angular_scale = three_body_scaling / std::sqrt(8.0);
    P.inv_sigma2 = 0.5 / (sigma * sigma);
    P.two_body_width = two_body_width;
    P.fourier_order = fourier_order;

    // Element map from nuclear charges only (neighbours are same-molecule atoms).
    P.z_to_idx.assign(256, -1);
    std::vector<int> present;
    for (const auto &zl : z_lists) {
        for (int z : zl) {
            if (z > 0 && z < 256 && P.z_to_idx[static_cast<std::size_t>(z)] < 0) {
                P.z_to_idx[static_cast<std::size_t>(z)] = static_cast<int>(present.size());
                present.push_back(z);
            }
        }
    }
    P.pmax = static_cast<int>(present.size());
    P.idx_to_z = invert_z_to_idx(P.z_to_idx, P.pmax);
    if (use_alchemy) {
        P.pd = build_periodic_table_pd(P.emax, alchemy_period_width, alchemy_group_width);
    }

    const double ang_norm2 = get_angular_norm2(three_body_width);
    const double pi = 4.0 * std::atan(1.0);
    const double g1 = std::sqrt(2.0 * pi) / ang_norm2;
    P.s_prefactor.resize(static_cast<std::size_t>(fourier_order));
    for (int m = 0; m < fourier_order; ++m) {
        const double mf = static_cast<double>(m + 1);
        P.s_prefactor[static_cast<std::size_t>(m)] =
            g1 * std::exp(-(three_body_width * mf) * (three_body_width * mf) / 2.0);
    }
    return P;
}

// Core pair kernel using precomputed molecule sides.
// Matching-Z atom pairs take the expensive cross-hessian path; mismatched-Z
// pairs only need the self-gradient outer product (qmllib convention).
static void hessian_pair_from_sides(
    const HessMolSide &A, const HessMolSide &B, const HessSharedParams &P, double *hess_out
) {
    const int na3A = A.n_atoms * 3;
    const int na3B = B.n_atoms * 3;
    const std::size_t hess_size = static_cast<std::size_t>(na3A) * na3B;
    std::memset(hess_out, 0, sizeof(double) * hess_size);
    if (P.pmax == 0) return;

    const std::size_t atom_stride_A = static_cast<std::size_t>(5) * A.max_size;
    const std::size_t atom_stride_B = static_cast<std::size_t>(5) * B.max_size;

    thread_local std::vector<double> dsij_dRA, dsij_dRB, Hij;
    dsij_dRA.resize(static_cast<std::size_t>(na3A));
    dsij_dRB.resize(static_cast<std::size_t>(na3B));
    if (Hij.size() < hess_size) Hij.resize(hess_size);

    const bool phase = hess_phase_enabled();
    const double *pd_ptr = P.use_alchemy ? P.pd.data() : nullptr;
    const int *idx_to_z_ptr = P.use_alchemy ? P.idx_to_z.data() : nullptr;

    auto add_mismatched_outer = [&](int i, int j) {
        const double t0 = phase ? hess_now() : 0.0;
        const std::vector<double> &dssA = A.dss[static_cast<std::size_t>(i)];
        const std::vector<double> &dssB = B.dss[static_cast<std::size_t>(j)];
        const double kij = std::exp(
            -(A.ss[static_cast<std::size_t>(i)] + B.ss[static_cast<std::size_t>(j)]) * P.inv_sigma2
        );
        const double c4 = kij * P.inv_sigma2 * P.inv_sigma2;
        for (int amu = 0; amu < na3A; ++amu) {
            const double ga = c4 * dssA[static_cast<std::size_t>(amu)];
            double *row = hess_out + static_cast<std::size_t>(amu) * na3B;
            for (int bnu = 0; bnu < na3B; ++bnu)
                row[bnu] += ga * dssB[static_cast<std::size_t>(bnu)];
        }
        if (phase) {
            hess_phase_add(g_hess_phase.pair_mismatch, hess_now() - t0);
            g_hess_phase.n_mismatch.fetch_add(1, std::memory_order_relaxed);
        }
    };

    auto add_matched_cross = [&](int i, int j) {
        const AtomDataGrad &adi = A.ad[static_cast<std::size_t>(i)];
        const AtomDataGrad &adj = B.ad[static_cast<std::size_t>(j)];
        const double *x1_chan = A.x_mol.data() + static_cast<std::size_t>(i) * atom_stride_A;
        const double *x2_chan = B.x_mol.data() + static_cast<std::size_t>(j) * atom_stride_B;
        const std::vector<double> &dssA = A.dss[static_cast<std::size_t>(i)];
        const std::vector<double> &dssB = B.dss[static_cast<std::size_t>(j)];

        const double t_g0 = phase ? hess_now() : 0.0;
        const double sij = scalar_noalchemy_and_grad_full(
            x1_chan,
            A.max_size,
            adi.n_neigh,
            adi.ksi.data(),
            adi.dksi.data(),
            A.dri[static_cast<std::size_t>(i)].data(),
            adi.cosp.data(),
            adi.sinp.data(),
            adi.dcosp.data(),
            adi.dsinp.data(),
            x2_chan,
            B.max_size,
            adj.n_neigh,
            adj.ksi.data(),
            adj.cosp.data(),
            adj.sinp.data(),
            P.two_body_width,
            P.fourier_order,
            P.pmax,
            P.s_prefactor.data(),
            P.true_distance_scale,
            P.true_angular_scale,
            A.n_atoms,
            dsij_dRA,
            P.use_alchemy,
            pd_ptr,
            P.emax,
            idx_to_z_ptr
        );
        scalar_noalchemy_and_grad_full(
            x2_chan,
            B.max_size,
            adj.n_neigh,
            adj.ksi.data(),
            adj.dksi.data(),
            B.dri[static_cast<std::size_t>(j)].data(),
            adj.cosp.data(),
            adj.sinp.data(),
            adj.dcosp.data(),
            adj.dsinp.data(),
            x1_chan,
            A.max_size,
            adi.n_neigh,
            adi.ksi.data(),
            adi.cosp.data(),
            adi.sinp.data(),
            P.two_body_width,
            P.fourier_order,
            P.pmax,
            P.s_prefactor.data(),
            P.true_distance_scale,
            P.true_angular_scale,
            B.n_atoms,
            dsij_dRB,
            P.use_alchemy,
            pd_ptr,
            P.emax,
            idx_to_z_ptr
        );
        const double t_g1 = phase ? hess_now() : 0.0;

        const double kij = std::exp(
            -(A.ss[static_cast<std::size_t>(i)] + B.ss[static_cast<std::size_t>(j)] - 2.0 * sij) *
            P.inv_sigma2
        );
        const double coeff = kij * P.inv_sigma2;

        std::memset(Hij.data(), 0, sizeof(double) * hess_size);
        scalar_noalchemy_cross_hessian(
            x1_chan,
            A.max_size,
            adi.n_neigh,
            x2_chan,
            B.max_size,
            adj.n_neigh,
            adi,
            A.dri[static_cast<std::size_t>(i)].data(),
            adj,
            B.dri[static_cast<std::size_t>(j)].data(),
            P.two_body_width,
            P.fourier_order,
            P.pmax,
            P.s_prefactor.data(),
            P.true_distance_scale,
            P.true_angular_scale,
            A.n_atoms,
            B.n_atoms,
            Hij,
            P.use_alchemy,
            pd_ptr,
            P.emax,
            idx_to_z_ptr
        );
        const double t_x1 = phase ? hess_now() : 0.0;

        for (int amu = 0; amu < na3A; ++amu) {
            const double gA = -dssA[static_cast<std::size_t>(amu)] +
                              2.0 * dsij_dRA[static_cast<std::size_t>(amu)];
            const std::size_t row = static_cast<std::size_t>(amu) * na3B;
            for (int bnu = 0; bnu < na3B; ++bnu) {
                const double gB = -dssB[static_cast<std::size_t>(bnu)] +
                                  2.0 * dsij_dRB[static_cast<std::size_t>(bnu)];
                hess_out[row + bnu] += coeff * (P.inv_sigma2 * gA * gB + 2.0 * Hij[row + bnu]);
            }
        }
        if (phase) {
            hess_phase_add(g_hess_phase.pair_grad, t_g1 - t_g0);
            hess_phase_add(g_hess_phase.pair_cross, t_x1 - t_g1);
            hess_phase_add(g_hess_phase.pair_accum, hess_now() - t_x1);
            g_hess_phase.n_matched.fetch_add(1, std::memory_order_relaxed);
        }
    };

    if (P.use_alchemy) {
        // Alchemy: every central pair (i,j) goes through the full cross-hessian
        // (pd_central == 0 pairs reduce to the outer-product term internally).
        for (int i = 0; i < A.n_atoms; ++i)
            for (int j = 0; j < B.n_atoms; ++j)
                add_matched_cross(i, j);
        return;
    }

    for (int za : A.present_z) {
        const std::vector<int> &atoms_A = A.atoms_by_z[static_cast<std::size_t>(za)];
        const std::vector<int> &atoms_B = B.atoms_by_z[static_cast<std::size_t>(za)];
        if (atoms_B.empty()) continue;
        for (int i : atoms_A)
            for (int j : atoms_B)
                add_matched_cross(i, j);
    }

    for (int za : A.present_z) {
        const std::vector<int> &atoms_A = A.atoms_by_z[static_cast<std::size_t>(za)];
        for (int zb : B.present_z) {
            if (zb == za) continue;
            const std::vector<int> &atoms_B = B.atoms_by_z[static_cast<std::size_t>(zb)];
            for (int i : atoms_A)
                for (int j : atoms_B)
                    add_mismatched_outer(i, j);
        }
    }
}

// =============================================================================
// Public API: kernel_gaussian_hessian
// =============================================================================
void kernel_gaussian_hessian(
    const double *coords_A, const int *z_A, const double *coords_B, const int *z_B, int n_atoms_A,
    int n_atoms_B, double sigma, double two_body_scaling, double two_body_width,
    double two_body_power, double three_body_scaling, double three_body_width,
    double three_body_power, double cut_start, double cut_distance, int fourier_order, bool use_atm,
    double *hess_out,  // (n_atoms_A*3, n_atoms_B*3) row-major OUT
    bool use_alchemy, double alchemy_period_width, double alchemy_group_width
) {
    if (!hess_out) throw std::invalid_argument("hess_out is null");
    if (sigma <= 0.0) throw std::invalid_argument("sigma must be > 0");
    if (n_atoms_A <= 0 || n_atoms_B <= 0) throw std::invalid_argument("n_atoms must be > 0");

    const std::vector<int> z_A_vec(z_A, z_A + n_atoms_A);
    const std::vector<int> z_B_vec(z_B, z_B + n_atoms_B);
    const std::vector<std::vector<int>> z_lists = {z_A_vec, z_B_vec};
    HessSharedParams P = build_hess_shared(
        z_lists,
        sigma,
        two_body_scaling,
        three_body_scaling,
        three_body_width,
        two_body_width,
        fourier_order,
        use_alchemy,
        alchemy_period_width,
        alchemy_group_width
    );

    // Single-pair call: parallelise atom precompute on each side.
    HessMolSide sideA = build_hess_mol_side(
        coords_A,
        z_A,
        n_atoms_A,
        P,
        two_body_power,
        three_body_power,
        cut_start,
        cut_distance,
        use_atm,
        /*parallel_atoms=*/true
    );
    HessMolSide sideB = build_hess_mol_side(
        coords_B,
        z_B,
        n_atoms_B,
        P,
        two_body_power,
        three_body_power,
        cut_start,
        cut_distance,
        use_atm,
        /*parallel_atoms=*/true
    );
    hessian_pair_from_sides(sideA, sideB, P, hess_out);
}

// =============================================================================
// Public API: kernel_gaussian_hessian_rect
//
// Batch Hessian over many A × B molecule pairs.
// H_out layout (D_A, D_B) with molecule blocks:
//   rows [atom_offset_A[i], atom_offset_A[i+1]) × cols [atom_offset_B[j], ...)
// Hoists per-molecule AtomDataGrad / self-scalars once.
// =============================================================================
void kernel_gaussian_hessian_rect(
    const std::vector<std::vector<double>> &coords_A_list,
    const std::vector<std::vector<int>> &z_A_list,
    const std::vector<std::vector<double>> &coords_B_list,
    const std::vector<std::vector<int>> &z_B_list, double sigma, double two_body_scaling,
    double two_body_width, double two_body_power, double three_body_scaling,
    double three_body_width, double three_body_power, double cut_start, double cut_distance,
    int fourier_order, bool use_atm,
    double *H_out,  // (D_A, D_B) row-major OUT
    bool use_alchemy, double alchemy_period_width, double alchemy_group_width
) {
    if (!H_out) throw std::invalid_argument("H_out is null");
    if (sigma <= 0.0) throw std::invalid_argument("sigma must be > 0");
    const int N_A = static_cast<int>(coords_A_list.size());
    const int N_B = static_cast<int>(coords_B_list.size());
    if (N_A == 0 || N_B == 0) throw std::invalid_argument("hessian_rect: empty molecule list");
    if (static_cast<int>(z_A_list.size()) != N_A || static_cast<int>(z_B_list.size()) != N_B)
        throw std::invalid_argument("coords/z list size mismatch");

    std::vector<int> off_A(static_cast<std::size_t>(N_A) + 1, 0);
    std::vector<int> off_B(static_cast<std::size_t>(N_B) + 1, 0);
    for (int i = 0; i < N_A; ++i) {
        const int na = static_cast<int>(z_A_list[static_cast<std::size_t>(i)].size());
        if (na <= 0) throw std::invalid_argument("n_atoms must be > 0");
        off_A[static_cast<std::size_t>(i) + 1] = off_A[static_cast<std::size_t>(i)] + na * 3;
    }
    for (int j = 0; j < N_B; ++j) {
        const int nb = static_cast<int>(z_B_list[static_cast<std::size_t>(j)].size());
        if (nb <= 0) throw std::invalid_argument("n_atoms must be > 0");
        off_B[static_cast<std::size_t>(j) + 1] = off_B[static_cast<std::size_t>(j)] + nb * 3;
    }
    const int D_A = off_A[static_cast<std::size_t>(N_A)];
    const int D_B = off_B[static_cast<std::size_t>(N_B)];
    std::memset(H_out, 0, sizeof(double) * static_cast<std::size_t>(D_A) * D_B);

    std::vector<std::vector<int>> z_all = z_A_list;
    z_all.insert(z_all.end(), z_B_list.begin(), z_B_list.end());
    HessSharedParams P = build_hess_shared(
        z_all,
        sigma,
        two_body_scaling,
        three_body_scaling,
        three_body_width,
        two_body_width,
        fourier_order,
        use_alchemy,
        alchemy_period_width,
        alchemy_group_width
    );
    if (P.pmax == 0) return;

    std::vector<HessMolSide> sides_A(static_cast<std::size_t>(N_A));
    std::vector<HessMolSide> sides_B(static_cast<std::size_t>(N_B));

    // Precompute all molecules once (parallel over molecules).
#ifdef _OPENMP
    #pragma omp parallel for schedule(dynamic)
#endif
    for (int i = 0; i < N_A + N_B; ++i) {
        if (i < N_A) {
            sides_A[static_cast<std::size_t>(i)] = build_hess_mol_side(
                coords_A_list[static_cast<std::size_t>(i)].data(),
                z_A_list[static_cast<std::size_t>(i)].data(),
                static_cast<int>(z_A_list[static_cast<std::size_t>(i)].size()),
                P,
                two_body_power,
                three_body_power,
                cut_start,
                cut_distance,
                use_atm,
                /*parallel_atoms=*/false
            );
        } else {
            const int j = i - N_A;
            sides_B[static_cast<std::size_t>(j)] = build_hess_mol_side(
                coords_B_list[static_cast<std::size_t>(j)].data(),
                z_B_list[static_cast<std::size_t>(j)].data(),
                static_cast<int>(z_B_list[static_cast<std::size_t>(j)].size()),
                P,
                two_body_power,
                three_body_power,
                cut_start,
                cut_distance,
                use_atm,
                /*parallel_atoms=*/false
            );
        }
    }

#ifdef _OPENMP
    #pragma omp parallel for collapse(2) schedule(dynamic)
#endif
    for (int i = 0; i < N_A; ++i) {
        for (int j = 0; j < N_B; ++j) {
            const int na3A = sides_A[static_cast<std::size_t>(i)].n_atoms * 3;
            const int na3B = sides_B[static_cast<std::size_t>(j)].n_atoms * 3;
            std::vector<double> block(static_cast<std::size_t>(na3A) * na3B, 0.0);
            hessian_pair_from_sides(
                sides_A[static_cast<std::size_t>(i)],
                sides_B[static_cast<std::size_t>(j)],
                P,
                block.data()
            );
            const int r0 = off_A[static_cast<std::size_t>(i)];
            const int c0 = off_B[static_cast<std::size_t>(j)];
            for (int amu = 0; amu < na3A; ++amu) {
                for (int bnu = 0; bnu < na3B; ++bnu) {
                    H_out[static_cast<std::size_t>(r0 + amu) * D_B + (c0 + bnu)] =
                        block[static_cast<std::size_t>(amu) * na3B + bnu];
                }
            }
        }
    }
}

// =============================================================================
// Public API: kernel_gaussian_hessian_symm_blocks
//
// Symmetric batch: fills (D, D) using lower-triangle pairs + mirror.
// Diagonal blocks are symmetrised.
// =============================================================================
void kernel_gaussian_hessian_symm_blocks(
    const std::vector<std::vector<double>> &coords_list,
    const std::vector<std::vector<int>> &z_list, double sigma, double two_body_scaling,
    double two_body_width, double two_body_power, double three_body_scaling,
    double three_body_width, double three_body_power, double cut_start, double cut_distance,
    int fourier_order, bool use_atm,
    double *H_out,  // (D, D) row-major OUT
    bool use_alchemy, double alchemy_period_width, double alchemy_group_width
) {
    if (!H_out) throw std::invalid_argument("H_out is null");
    if (sigma <= 0.0) throw std::invalid_argument("sigma must be > 0");
    const int nm = static_cast<int>(coords_list.size());
    if (nm == 0) throw std::invalid_argument("hessian_symm_blocks: empty molecule list");
    if (static_cast<int>(z_list.size()) != nm)
        throw std::invalid_argument("coords/z list size mismatch");

    std::vector<int> offset(static_cast<std::size_t>(nm) + 1, 0);
    for (int a = 0; a < nm; ++a) {
        const int na = static_cast<int>(z_list[static_cast<std::size_t>(a)].size());
        if (na <= 0) throw std::invalid_argument("n_atoms must be > 0");
        offset[static_cast<std::size_t>(a) + 1] = offset[static_cast<std::size_t>(a)] + na * 3;
    }
    const int D = offset[static_cast<std::size_t>(nm)];
    std::memset(H_out, 0, sizeof(double) * static_cast<std::size_t>(D) * D);

    HessSharedParams P = build_hess_shared(
        z_list,
        sigma,
        two_body_scaling,
        three_body_scaling,
        three_body_width,
        two_body_width,
        fourier_order,
        use_alchemy,
        alchemy_period_width,
        alchemy_group_width
    );
    if (P.pmax == 0) return;

    std::vector<HessMolSide> sides(static_cast<std::size_t>(nm));
#ifdef _OPENMP
    #pragma omp parallel for schedule(dynamic)
#endif
    for (int a = 0; a < nm; ++a) {
        sides[static_cast<std::size_t>(a)] = build_hess_mol_side(
            coords_list[static_cast<std::size_t>(a)].data(),
            z_list[static_cast<std::size_t>(a)].data(),
            static_cast<int>(z_list[static_cast<std::size_t>(a)].size()),
            P,
            two_body_power,
            three_body_power,
            cut_start,
            cut_distance,
            use_atm,
            /*parallel_atoms=*/false
        );
    }

#ifdef _OPENMP
    #pragma omp parallel for collapse(2) schedule(dynamic)
#endif
    for (int a = 0; a < nm; ++a) {
        for (int b = 0; b < nm; ++b) {
            if (b > a) continue;

            const int na3A = sides[static_cast<std::size_t>(a)].n_atoms * 3;
            const int na3B = sides[static_cast<std::size_t>(b)].n_atoms * 3;
            std::vector<double> block(static_cast<std::size_t>(na3A) * na3B, 0.0);
            hessian_pair_from_sides(
                sides[static_cast<std::size_t>(a)],
                sides[static_cast<std::size_t>(b)],
                P,
                block.data()
            );

            const int r0 = offset[static_cast<std::size_t>(a)];
            const int c0 = offset[static_cast<std::size_t>(b)];

            if (a == b) {
                for (int amu = 0; amu < na3A; ++amu) {
                    for (int bnu = 0; bnu < na3B; ++bnu) {
                        double v;
                        if (amu == bnu) {
                            v = block[static_cast<std::size_t>(amu) * na3B + bnu];
                        } else {
                            v = 0.5 * (block[static_cast<std::size_t>(amu) * na3B + bnu] +
                                       block[static_cast<std::size_t>(bnu) * na3B + amu]);
                        }
                        H_out[static_cast<std::size_t>(r0 + amu) * D + (c0 + bnu)] = v;
                        H_out[static_cast<std::size_t>(c0 + bnu) * D + (r0 + amu)] = v;
                    }
                }
            } else {
                for (int amu = 0; amu < na3A; ++amu) {
                    for (int bnu = 0; bnu < na3B; ++bnu) {
                        const double v = block[static_cast<std::size_t>(amu) * na3B + bnu];
                        H_out[static_cast<std::size_t>(r0 + amu) * D + (c0 + bnu)] = v;
                        H_out[static_cast<std::size_t>(c0 + bnu) * D + (r0 + amu)] = v;
                    }
                }
            }
        }
    }
}

// =============================================================================
// Public API: kernel_gaussian_hessian_symm_rfp_blocks
//
// Same work as hessian_symm_blocks, but writes the upper triangle straight into
// RFP-packed storage (no dense D×D temporary).
// =============================================================================
void kernel_gaussian_hessian_symm_rfp_blocks(
    const std::vector<std::vector<double>> &coords_list,
    const std::vector<std::vector<int>> &z_list, double sigma, double two_body_scaling,
    double two_body_width, double two_body_power, double three_body_scaling,
    double three_body_width, double three_body_power, double cut_start, double cut_distance,
    int fourier_order, bool use_atm,
    double *rfp_out,  // D*(D+1)/2 OUT
    bool use_alchemy, double alchemy_period_width, double alchemy_group_width
) {
    if (!rfp_out) throw std::invalid_argument("rfp_out is null");
    if (sigma <= 0.0) throw std::invalid_argument("sigma must be > 0");
    const int nm = static_cast<int>(coords_list.size());
    if (nm == 0) throw std::invalid_argument("hessian_symm_rfp_blocks: empty molecule list");
    if (static_cast<int>(z_list.size()) != nm)
        throw std::invalid_argument("coords/z list size mismatch");

    std::vector<int> offset(static_cast<std::size_t>(nm) + 1, 0);
    for (int a = 0; a < nm; ++a) {
        const int na = static_cast<int>(z_list[static_cast<std::size_t>(a)].size());
        if (na <= 0) throw std::invalid_argument("n_atoms must be > 0");
        offset[static_cast<std::size_t>(a) + 1] = offset[static_cast<std::size_t>(a)] + na * 3;
    }
    const std::size_t BIG = static_cast<std::size_t>(offset[static_cast<std::size_t>(nm)]);
    std::memset(rfp_out, 0, sizeof(double) * (BIG * (BIG + 1) / 2));

    HessSharedParams P = build_hess_shared(
        z_list,
        sigma,
        two_body_scaling,
        three_body_scaling,
        three_body_width,
        two_body_width,
        fourier_order,
        use_alchemy,
        alchemy_period_width,
        alchemy_group_width
    );
    if (P.pmax == 0) return;

    const double t_cache0 = hess_phase_enabled() ? hess_now() : 0.0;
    std::vector<HessMolSide> sides(static_cast<std::size_t>(nm));
#ifdef _OPENMP
    #pragma omp parallel for schedule(dynamic)
#endif
    for (int a = 0; a < nm; ++a) {
        sides[static_cast<std::size_t>(a)] = build_hess_mol_side(
            coords_list[static_cast<std::size_t>(a)].data(),
            z_list[static_cast<std::size_t>(a)].data(),
            static_cast<int>(z_list[static_cast<std::size_t>(a)].size()),
            P,
            two_body_power,
            three_body_power,
            cut_start,
            cut_distance,
            use_atm,
            /*parallel_atoms=*/false
        );
    }
    if (hess_phase_enabled()) hess_phase_add(g_hess_phase.cache_build, hess_now() - t_cache0);

    std::vector<std::pair<int, int>> pairs;
    pairs.reserve(static_cast<std::size_t>(nm) * (nm + 1) / 2);
    for (int a = nm - 1; a >= 0; --a)
        for (int b = 0; b <= a; ++b)
            pairs.emplace_back(a, b);
    const std::ptrdiff_t npairs = static_cast<std::ptrdiff_t>(pairs.size());

#ifdef _OPENMP
    #pragma omp parallel for schedule(dynamic)
#endif
    for (std::ptrdiff_t pidx = 0; pidx < npairs; ++pidx) {
        const int a = pairs[static_cast<std::size_t>(pidx)].first;
        const int b = pairs[static_cast<std::size_t>(pidx)].second;

        const int na3A = sides[static_cast<std::size_t>(a)].n_atoms * 3;
        const int na3B = sides[static_cast<std::size_t>(b)].n_atoms * 3;
        std::vector<double> block(static_cast<std::size_t>(na3A) * na3B, 0.0);
        hessian_pair_from_sides(
            sides[static_cast<std::size_t>(a)],
            sides[static_cast<std::size_t>(b)],
            P,
            block.data()
        );

        const int r0 = offset[static_cast<std::size_t>(a)];
        const int c0 = offset[static_cast<std::size_t>(b)];

        if (a == b) {
            for (int amu = 0; amu < na3A; ++amu) {
                const std::size_t row = static_cast<std::size_t>(r0 + amu);
                for (int bnu = 0; bnu <= amu; ++bnu) {
                    const std::size_t col = static_cast<std::size_t>(c0 + bnu);
                    double val;
                    if (amu == bnu) {
                        val = block[static_cast<std::size_t>(amu) * na3B + bnu];
                    } else {
                        val = 0.5 * (block[static_cast<std::size_t>(amu) * na3B + bnu] +
                                     block[static_cast<std::size_t>(bnu) * na3B + amu]);
                    }
                    rfp_out[kf::rfp_index_upper(BIG, col, row)] = val;
                }
            }
        } else {
            for (int amu = 0; amu < na3A; ++amu) {
                const std::size_t row = static_cast<std::size_t>(r0 + amu);
                for (int bnu = 0; bnu < na3B; ++bnu) {
                    const std::size_t col = static_cast<std::size_t>(c0 + bnu);
                    rfp_out[kf::rfp_index_upper(BIG, col, row)] =
                        block[static_cast<std::size_t>(amu) * na3B + bnu];
                }
            }
        }
    }
}

// =============================================================================
// Contracted inference matvec kernels (no full H/J matrix materialisation)
// =============================================================================

void kernel_gaussian_hessian_matvec(
    const std::vector<std::vector<double>> &coords_A_list,
    const std::vector<std::vector<int>> &z_A_list,
    const std::vector<std::vector<double>> &coords_B_list,
    const std::vector<std::vector<int>> &z_B_list, const double *alpha_F, double sigma,
    double two_body_scaling, double two_body_width, double two_body_power,
    double three_body_scaling, double three_body_width, double three_body_power, double cut_start,
    double cut_distance, int fourier_order, bool use_atm, double *F_out, bool use_alchemy,
    double alchemy_period_width, double alchemy_group_width
) {
    if (!F_out) throw std::invalid_argument("F_out is null");
    if (sigma <= 0.0) throw std::invalid_argument("sigma must be > 0");
    const int N_A = static_cast<int>(coords_A_list.size());
    const int N_B = static_cast<int>(coords_B_list.size());
    if (N_A == 0 || N_B == 0) throw std::invalid_argument("hessian_matvec: empty molecule list");
    if (static_cast<int>(z_A_list.size()) != N_A || static_cast<int>(z_B_list.size()) != N_B)
        throw std::invalid_argument("coords/z list size mismatch");

    std::vector<int> off_A(static_cast<std::size_t>(N_A) + 1, 0);
    for (int i = 0; i < N_A; ++i) {
        const int na = static_cast<int>(z_A_list[static_cast<std::size_t>(i)].size());
        if (na <= 0) throw std::invalid_argument("n_atoms must be > 0");
        off_A[static_cast<std::size_t>(i) + 1] = off_A[static_cast<std::size_t>(i)] + na * 3;
    }
    const int D_A = off_A[static_cast<std::size_t>(N_A)];

    std::vector<int> off_B(static_cast<std::size_t>(N_B) + 1, 0);
    for (int j = 0; j < N_B; ++j) {
        const int nb = static_cast<int>(z_B_list[static_cast<std::size_t>(j)].size());
        if (nb <= 0) throw std::invalid_argument("n_atoms must be > 0");
        off_B[static_cast<std::size_t>(j) + 1] = off_B[static_cast<std::size_t>(j)] + nb * 3;
    }
    const int D_B = off_B[static_cast<std::size_t>(N_B)];

    std::vector<std::vector<int>> z_all = z_A_list;
    z_all.insert(z_all.end(), z_B_list.begin(), z_B_list.end());
    HessSharedParams P = build_hess_shared(
        z_all,
        sigma,
        two_body_scaling,
        three_body_scaling,
        three_body_width,
        two_body_width,
        fourier_order,
        use_alchemy,
        alchemy_period_width,
        alchemy_group_width
    );
    if (P.pmax == 0) return;

    std::vector<HessMolSide> sides_A(static_cast<std::size_t>(N_A));
    std::vector<HessMolSide> sides_B(static_cast<std::size_t>(N_B));

#ifdef _OPENMP
    #pragma omp parallel for schedule(dynamic)
#endif
    for (int i = 0; i < N_A + N_B; ++i) {
        if (i < N_A) {
            sides_A[static_cast<std::size_t>(i)] = build_hess_mol_side(
                coords_A_list[static_cast<std::size_t>(i)].data(),
                z_A_list[static_cast<std::size_t>(i)].data(),
                static_cast<int>(z_A_list[static_cast<std::size_t>(i)].size()),
                P,
                two_body_power,
                three_body_power,
                cut_start,
                cut_distance,
                use_atm,
                /*parallel_atoms=*/false
            );
        } else {
            const int j = i - N_A;
            sides_B[static_cast<std::size_t>(j)] = build_hess_mol_side(
                coords_B_list[static_cast<std::size_t>(j)].data(),
                z_B_list[static_cast<std::size_t>(j)].data(),
                static_cast<int>(z_B_list[static_cast<std::size_t>(j)].size()),
                P,
                two_body_power,
                three_body_power,
                cut_start,
                cut_distance,
                use_atm,
                /*parallel_atoms=*/false
            );
        }
    }

#ifdef _OPENMP
    #pragma omp parallel for collapse(2) schedule(dynamic)
#endif
    for (int i = 0; i < N_A; ++i) {
        for (int j = 0; j < N_B; ++j) {
            const int na3A = sides_A[static_cast<std::size_t>(i)].n_atoms * 3;
            const int na3B = sides_B[static_cast<std::size_t>(j)].n_atoms * 3;
            std::vector<double> block(static_cast<std::size_t>(na3A) * na3B, 0.0);
            hessian_pair_from_sides(
                sides_A[static_cast<std::size_t>(i)],
                sides_B[static_cast<std::size_t>(j)],
                P,
                block.data()
            );
            const int r0 = off_A[static_cast<std::size_t>(i)];
            const int c0 = off_B[static_cast<std::size_t>(j)];
            for (int amu = 0; amu < na3A; ++amu) {
                double acc = 0.0;
                for (int bnu = 0; bnu < na3B; ++bnu) {
                    acc += block[static_cast<std::size_t>(amu) * na3B + bnu] *
                           alpha_F[static_cast<std::size_t>(c0 + bnu)];
                }
#ifdef _OPENMP
    #pragma omp atomic
#endif
                F_out[r0 + amu] += acc;
            }
        }
    }
}

void kernel_gaussian_jacobian_matvec(
    const std::vector<std::vector<double>> &coords_A_list,
    const std::vector<std::vector<int>> &z_A_list, const double *x2, const int *n2, const int *nn2,
    int nm2, int max_size2, const double *alpha_E, double sigma, double two_body_scaling,
    double two_body_width, double two_body_power, double three_body_scaling,
    double three_body_width, double three_body_power, double cut_start, double cut_distance,
    int fourier_order, bool use_atm, double *F_out, bool use_alchemy, double alchemy_period_width,
    double alchemy_group_width
) {
    if (!F_out) throw std::invalid_argument("F_out is null");
    if (sigma <= 0.0) throw std::invalid_argument("sigma must be > 0");
    const int N_A = static_cast<int>(coords_A_list.size());
    if (N_A == 0) throw std::invalid_argument("jacobian_matvec: empty query set");
    if (static_cast<int>(z_A_list.size()) != N_A)
        throw std::invalid_argument("coords_A_list and z_A_list size mismatch");

    std::vector<int> atom_offset(static_cast<std::size_t>(N_A) + 1, 0);
    for (int i = 0; i < N_A; ++i) {
        const int na = static_cast<int>(z_A_list[static_cast<std::size_t>(i)].size());
        if (na <= 0) throw std::invalid_argument("n_atoms_A must be > 0");
        atom_offset[static_cast<std::size_t>(i) + 1] =
            atom_offset[static_cast<std::size_t>(i)] + na * 3;
    }

    std::vector<int> z_to_idx;
    const int pmax =
        build_element_map_zlists_and_repr(z_A_list, x2, n2, nn2, nm2, max_size2, z_to_idx);

    GradBSide B = build_grad_b_side(
        x2,
        n2,
        nn2,
        nm2,
        max_size2,
        std::move(z_to_idx),
        pmax,
        sigma,
        two_body_scaling,
        two_body_width,
        two_body_power,
        three_body_scaling,
        three_body_width,
        three_body_power,
        cut_start,
        cut_distance,
        fourier_order,
        use_atm,
        use_alchemy,
        alchemy_period_width,
        alchemy_group_width
    );

#ifdef _OPENMP
    const bool parallel_over_B = (nm2 >= N_A) && (nm2 >= omp_get_max_threads());
    const bool parallel_over_A = !parallel_over_B && (N_A >= omp_get_max_threads());
#else
    const bool parallel_over_A = false;
    const bool parallel_over_B = true;
#endif

#ifdef _OPENMP
    #pragma omp parallel for schedule(dynamic) if (parallel_over_A)
#endif
    for (int i = 0; i < N_A; ++i) {
        const int na_i = static_cast<int>(z_A_list[static_cast<std::size_t>(i)].size());
        std::vector<double> grad(static_cast<std::size_t>(na_i) * 3 * nm2, 0.0);

        gradient_one_A_against_B(
            coords_A_list[static_cast<std::size_t>(i)].data(),
            z_A_list[static_cast<std::size_t>(i)].data(),
            na_i,
            x2,
            n2,
            nn2,
            nm2,
            max_size2,
            B,
            two_body_width,
            two_body_power,
            three_body_power,
            cut_start,
            cut_distance,
            fourier_order,
            use_atm,
            parallel_over_B,
            grad.data()
        );

        const int flat0 = atom_offset[static_cast<std::size_t>(i)];
        for (int alpha = 0; alpha < na_i; ++alpha) {
            for (int mu = 0; mu < 3; ++mu) {
                const int row = flat0 + alpha * 3 + mu;
                double acc = 0.0;
                for (int b = 0; b < nm2; ++b) {
                    acc += alpha_E[static_cast<std::size_t>(b)] *
                           grad[static_cast<std::size_t>(alpha) * 3 * nm2 + mu * nm2 + b];
                }
#ifdef _OPENMP
    #pragma omp atomic
#endif
                F_out[row] += acc;
            }
        }
    }
}

void kernel_gaussian_jacobian_t_matvec(
    const std::vector<std::vector<double>> &coords_B_list,
    const std::vector<std::vector<int>> &z_B_list, const double *x_A, const int *n_A,
    const int *nn_A, int nm_A, int max_size_A, const double *alpha_F, double sigma,
    double two_body_scaling, double two_body_width, double two_body_power,
    double three_body_scaling, double three_body_width, double three_body_power, double cut_start,
    double cut_distance, int fourier_order, bool use_atm, double *E_out, bool use_alchemy,
    double alchemy_period_width, double alchemy_group_width
) {
    if (!E_out) throw std::invalid_argument("E_out is null");
    if (sigma <= 0.0) throw std::invalid_argument("sigma must be > 0");
    const int N_B = static_cast<int>(coords_B_list.size());
    if (N_B == 0) throw std::invalid_argument("jacobian_t_matvec: empty training set");
    if (static_cast<int>(z_B_list.size()) != N_B)
        throw std::invalid_argument("coords_B_list and z_B_list size mismatch");

    std::vector<int> off_B(static_cast<std::size_t>(N_B) + 1, 0);
    for (int j = 0; j < N_B; ++j) {
        const int nb = static_cast<int>(z_B_list[static_cast<std::size_t>(j)].size());
        if (nb <= 0) throw std::invalid_argument("n_atoms must be > 0");
        off_B[static_cast<std::size_t>(j) + 1] = off_B[static_cast<std::size_t>(j)] + nb * 3;
    }
    const int D_B = off_B[static_cast<std::size_t>(N_B)];
    (void)D_B;

    for (int j = 0; j < N_B; ++j) {
        const int nb = static_cast<int>(z_B_list[static_cast<std::size_t>(j)].size());
        const int c0 = off_B[static_cast<std::size_t>(j)];
        std::vector<double> grad(static_cast<std::size_t>(nb) * 3 * nm_A, 0.0);

        kernel_gaussian_gradient(
            coords_B_list[static_cast<std::size_t>(j)].data(),
            z_B_list[static_cast<std::size_t>(j)].data(),
            x_A,
            n_A,
            nn_A,
            nb,
            nm_A,
            max_size_A,
            sigma,
            two_body_scaling,
            two_body_width,
            two_body_power,
            three_body_scaling,
            three_body_width,
            three_body_power,
            cut_start,
            cut_distance,
            fourier_order,
            use_atm,
            grad.data(),
            use_alchemy,
            alchemy_period_width,
            alchemy_group_width
        );

        for (int i = 0; i < nm_A; ++i) {
            double acc = 0.0;
            for (int alpha = 0; alpha < nb; ++alpha) {
                for (int mu = 0; mu < 3; ++mu) {
                    acc += alpha_F[static_cast<std::size_t>(c0 + alpha * 3 + mu)] *
                           grad[static_cast<std::size_t>(alpha) * 3 * nm_A + mu * nm_A + i];
                }
            }
            E_out[i] += acc;
        }
    }
}

}  // namespace fchl18
}  // namespace kf
