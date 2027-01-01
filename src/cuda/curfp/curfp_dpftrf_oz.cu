/*
 * curfpDpftrfOz — double-blocked left-looking Cholesky in RFP format with
 * Ozaki-scheme FP64 emulated GEMMs (cuBLASLt, CUBLAS_COMPUTE_64F_EMULATED_FIXEDPOINT,
 * dynamic mantissa control; cuBLAS >= 13.7 uses Ozaki-II where it pays off).
 *
 * Algorithm (after OSLA, Algorithm 2, adapted to RFP storage):
 *
 *   for each outer block column J = [j0, j1)              (width outer_nb)
 *       A(j0:n, J) -= A(j0:n, 0:j0) * A(J, 0:j0)^T          big emulated GEMM (+ diag update)
 *       for each inner panel P = [p0, p1) in J            (width inner_nb)
 *           A(p0:n, P) -= A(p0:n, j0:p0) * A(P, j0:p0)^T    emulated GEMM (+ diag update)
 *           A(P, P)     = chol(A(P, P))                     native DPOTRF
 *           A(p1:n, P)  = A(p1:n, P) * L(P,P)^-T            TRSM (decomposed into emulated GEMMs)
 *
 * RFP layout: for every transr/uplo/parity, the lower-triangular factor L of the
 * full n x n matrix lives in three dense regions -- L11 (n1 x n1), L21 (n2 x n1),
 * L22 (n2 x n2) -- each stored either normally or transposed inside the RFP array
 * (derived from the same parameter table the original curfpDpftrf uses). Block
 * boundaries are aligned to n1, so every block is a strided dense matrix inside one
 * region. Diagonal blocks share their storage tile with the *other* RFP triangle,
 * so they are only ever written through triangle-aware operations (SYRK, POTRF, or
 * a lower-triangle add from a scratch buffer). Nothing is unpacked to dense format.
 * The GEMM, SYRK and tile-inverse building blocks are in curfp_oz_engine.h.
 */

#include "cuda/curfp/curfp_dense_oz.h"
#include "cuda/curfp/curfp_oz_engine.h"

using namespace curfp_oz;

namespace {

struct Oz : OzCore {
    explicit Oz(OzCache &c) : OzCore(c) {}
    Layout L;
    double *inv_W = nullptr;  // nb x nb inverse (INVERSE mode)
    double *potrf_work = nullptr;
    int potrf_lwork = 0;
    int info_slot = 0;
    std::vector<int> panel_p0;

    // ---- diagonal block update: D (lower) -= sum_seg A_seg A_seg^T -----------------------------
    // D = view of the c x c diagonal block; segs = column segments (views c x k_i) of the rows of D
    void diag_update(View D, const std::vector<View> &segs, int cat) {
        int c = D.c;
        if (c <= 0 || segs.empty()) return;
        int mode = o.diag_mode;
        if (mode == CURFP_OZ_DIAG_SYRK_EMU || mode == CURFP_OZ_DIAG_SYRK_NATIVE) {
            for (auto &A : segs)
                syrk(D, A, -1.0, 1.0, mode == CURFP_OZ_DIAG_SYRK_EMU && o.emulate, cat);
            return;
        }
        if (mode == CURFP_OZ_DIAG_RECURSIVE && c > o.diag_tile) {
            int hh = ((c / 2 + 255) / 256) * 256;
            if (hh >= c) hh = c / 2;
            std::vector<View> s1, s2;
            for (auto &A : segs) {
                s1.push_back(A.sub(0, 0, hh, A.c));
                s2.push_back(A.sub(hh, 0, c - hh, A.c));
            }
            for (size_t i = 0; i < segs.size(); ++i)
                gemm(D.sub(hh, 0, c - hh, hh), s2[i], s1[i], -1.0, 1.0, cat);
            diag_update(D.sub(0, 0, hh, hh), s1, cat);
            diag_update(D.sub(hh, hh, c - hh, c - hh), s2, cat);
            return;
        }
        int tile = (mode == CURFP_OZ_DIAG_TILED) ? std::min(o.diag_tile, c) : c;
        for (int q0 = 0; q0 < c; q0 += tile) {
            int tq = std::min(tile, c - q0);
            // diagonal tile via GEMM into scratch + lower-triangular add
            View S{diag_scratch, diag_ld, tq, tq, false};
            for (size_t i = 0; i < segs.size(); ++i) {
                View Aq = segs[i].sub(q0, 0, tq, segs[i].c);
                gemm(S, Aq, Aq, 1.0, i ? 1.0 : 0.0, cat);
            }
            View Dq = D.sub(q0, q0, tq, tq);
            prof.begin(CURFP_OZ_T_AUX, 0);
            ozk_tri_axpy(Dq, diag_scratch, diag_ld, -1.0, s);
            prof.end();
            // strictly-below-diagonal tiles of D in this tile column: in-place GEMM
            int rb = c - q0 - tq;
            if (rb > 0)
                for (auto &A : segs)
                    gemm(
                        D.sub(q0 + tq, q0, rb, tq),
                        A.sub(q0 + tq, 0, rb, A.c),
                        A.sub(q0, 0, tq, A.c),
                        -1.0,
                        1.0,
                        cat
                    );
        }
    }

    // Column segments [k0,k1) split at n1, as views of rows [r0, r0+m)
    std::vector<View> kseg(int r0, int m, int k0, int k1) {
        std::vector<View> v;
        int n1 = L.n1;
        if (k0 < n1 && k1 > n1) {
            v.push_back(L.block(r0, k0, m, n1 - k0));
            v.push_back(L.block(r0, n1, m, k1 - n1));
        } else if (k1 > k0) {
            v.push_back(L.block(r0, k0, m, k1 - k0));
        }
        return v;
    }
    // Row segments [r0, r1) split at n1
    std::vector<std::pair<int, int>> rseg(int r0, int r1) {
        std::vector<std::pair<int, int>> v;
        if (r0 < L.n1 && r1 > L.n1) {
            v.push_back({r0, L.n1});
            v.push_back({L.n1, r1});
        } else if (r1 > r0)
            v.push_back({r0, r1});
        return v;
    }

    // A(c0:n, [c0,c1)) -= A(c0:n, [k0,k1)) * A([c0,c1), [k0,k1))^T
    void update(int c0, int c1, int k0, int k1, int cat_gemm, int cat_diag) {
        if (k1 <= k0) return;
        int w = c1 - c0;
        std::vector<View> top = kseg(c0, w, k0, k1);  // A([c0,c1), K)
        diag_update(L.block(c0, c0, w, w), top, cat_diag);
        for (auto rs : rseg(c1, L.n)) {
            int m = rs.second - rs.first;
            std::vector<View> lhs = kseg(rs.first, m, k0, k1);
            View C = L.block(rs.first, c0, m, w);
            for (size_t i = 0; i < lhs.size(); ++i)
                gemm(C, lhs[i], top[i], -1.0, 1.0, cat_gemm);
        }
    }

    // ---- triangular solves: X(m x c) := X * Lp^{-T} --------------------------------------------
    void trsm_rec(View X, View Lp) {
        int c = X.c;
        if (c <= o.trsm_leaf) {
            trsm_native(X, Lp, false);
            return;
        }
        int h = ((c / 2 + 63) / 64) * 64;
        if (h >= c) h = c / 2;
        View X1 = X.sub(0, 0, X.m, h), X2 = X.sub(0, h, X.m, c - h);
        trsm_rec(X1, Lp.sub(0, 0, h, h));
        gemm(X2, X1, Lp.sub(h, 0, c - h, h), -1.0, 1.0, CURFP_OZ_T_TRSM_GEMM);
        trsm_rec(X2, Lp.sub(h, h, c - h, c - h));
    }
    // INVERSE mode, step 1: inv_W = Lp^{-1} (dense lower, zero upper)
    void make_inverse(View Lp) { make_inverse_to(Lp, inv_W, Lp.c); }
    // INVERSE mode, step 2: X := X * W^T, out of place in row chunks
    void apply_inverse(View X) {
        View W{inv_W, X.c, X.c, X.c, false};
        apply_out_of_place(X, X, W, CURFP_OZ_T_TRSM_GEMM);
    }
    void potrf(View D, int p0, cudaStream_t st = 0) {
        if (!st) st = s;
        int c = D.c;
        prof.begin(CURFP_OZ_T_POTRF, (double)c * c * c / 3.0, st);
        panel_p0.push_back(p0);
        if (st != cs_stream) OZ_CS(cusolverDnSetStream(cs, st));
        cusolverStatus_t e = cusolverDnDpotrf(
            cs,
            D.t ? CUBLAS_FILL_MODE_UPPER : CUBLAS_FILL_MODE_LOWER,
            c,
            D.p,
            D.ld,
            potrf_work,
            potrf_lwork,
            dinfo + info_slot++
        );
        if (st != cs_stream) cusolverDnSetStream(cs, cs_stream);
        OZ_CS(e);
        prof.end();
    }

    void panel_trsm(int p0, int p1) {
        int pb = p1 - p0;
        View Lp = L.block(p0, p0, pb, pb);
        if (o.trsm_mode == CURFP_OZ_TRSM_INVERSE) {
            if (p1 >= L.n) return;
            make_inverse(Lp);
        }
        for (auto rs : rseg(p1, L.n)) {
            View X = L.block(rs.first, p0, rs.second - rs.first, pb);
            switch (o.trsm_mode) {
                case CURFP_OZ_TRSM_NATIVE:
                    trsm_native(X, Lp, false);
                    break;
                case CURFP_OZ_TRSM_EMU:
                    trsm_native(X, Lp, o.emulate);
                    break;
                case CURFP_OZ_TRSM_RECURSIVE:
                    trsm_rec(X, Lp);
                    break;
                case CURFP_OZ_TRSM_INVERSE:
                    apply_inverse(X);
                    break;
            }
        }
    }

    // FUSED mode: one inner panel (diag update, potrf, then fused update+solve of the rows below)
    double *fuse_B = nullptr;  // nb x outer_nb scratch: [ -W L_P,prev | W ]
    void fused_panel(int j0, int p0, int p1) {
        int pb = p1 - p0, k = p0 - j0;
        if (k > 0)
            diag_update(L.block(p0, p0, pb, pb), kseg(p0, pb, j0, p0), CURFP_OZ_T_DIAG_INNER);
        potrf(L.block(p0, p0, pb, pb), p0);
        if (p1 >= L.n) return;
        long ldB = std::min(o.inner_nb, L.n);  // as allocated
        make_inverse_to(
            L.block(p0, p0, pb, pb),
            fuse_B + (long)k * ldB,
            ldB
        );  // W at columns [k, k+pb)
        View W{fuse_B + (long)k * ldB, ldB, pb, pb, false};
        if (k > 0) {  // Z = -W * L_P,prev  ->  columns [0, k)
            View LP = L.block(p0, j0, pb, k);
            View LPt{LP.p, LP.ld, LP.c, LP.m, !LP.t};  // transposed view (k x pb)
            gemm(View{fuse_B, ldB, pb, k, false}, W, LPt, -1.0, 0.0, CURFP_OZ_T_TRSM_GEMM);
        }
        View Bm{fuse_B, ldB, pb, k + pb, false};
        for (auto rs : rseg(p1, L.n)) {
            int m = rs.second - rs.first;
            apply_out_of_place(
                L.block(rs.first, p0, m, pb),
                L.block(rs.first, j0, m, k + pb),
                Bm,
                CURFP_OZ_T_GEMM_INNER
            );
        }
    }

    // Outer blocks aligned to n1
    std::vector<std::pair<int, int>> outer_blocks() {
        std::vector<std::pair<int, int>> b;
        int seg[3] = {0, L.n1, L.n};
        for (int sgi = 0; sgi < 2; ++sgi)
            for (int j0 = seg[sgi]; j0 < seg[sgi + 1]; j0 += o.outer_nb)
                b.push_back({j0, std::min(j0 + o.outer_nb, seg[sgi + 1])});
        return b;
    }

    // Diagonal tile of panel [p0,p1): POTRF, then its inverse if rows remain below (INVERSE mode)
    void tile(int p0, int p1, cudaStream_t st) {
        View D = L.block(p0, p0, p1 - p0, p1 - p0);
        potrf(D, p0, st);
        if (p1 < L.n) make_inverse_to(D, inv_W, D.c, st);
    }
    void solve_below(int p0, int p1) {
        if (p1 >= L.n) return;
        for (auto rs : rseg(p1, L.n))
            apply_inverse(L.block(rs.first, p0, rs.second - rs.first, p1 - p0));
    }
    // Right-looking inner loop with look-ahead: after panel p is solved, the next panel's columns
    // are updated first; its native POTRF + TRTRI then run on a second stream while the emulated
    // update of the rest of the block proceeds on the main stream.
    void block_lookahead(int j0, int j1) {
        int nb = o.inner_nb;
        tile(j0, std::min(j0 + nb, j1), s);
        for (int p0 = j0; p0 < j1; p0 += nb) {
            int p1 = std::min(p0 + nb, j1);
            if (p0 != j0) OZ_CU(cudaStreamWaitEvent(s, C.evB, 0));
            solve_below(p0, p1);
            if (p1 >= j1) break;
            int q1 = std::min(p1 + nb, j1);
            update(p1, q1, p0, p1, CURFP_OZ_T_GEMM_INNER, CURFP_OZ_T_DIAG_INNER);
            OZ_CU(cudaEventRecord(C.evA, s));
            OZ_CU(cudaStreamWaitEvent(C.side, C.evA, 0));
            tile(p1, q1, C.side);
            OZ_CU(cudaEventRecord(C.evB, C.side));
            update(q1, j1, p0, p1, CURFP_OZ_T_GEMM_INNER, CURFP_OZ_T_DIAG_INNER);
        }
    }

    void factor() {
        bool la = o.lookahead && o.inner_right && o.trsm_mode == CURFP_OZ_TRSM_INVERSE;
        for (auto J : outer_blocks()) {
            int j0 = J.first, j1 = J.second;
            update(j0, j1, 0, j0, CURFP_OZ_T_GEMM_OUTER, CURFP_OZ_T_DIAG_OUTER);
            if (la) {
                block_lookahead(j0, j1);
                continue;
            }
            for (int p0 = j0; p0 < j1; p0 += o.inner_nb) {
                int p1 = std::min(p0 + o.inner_nb, j1);
                if (o.trsm_mode == CURFP_OZ_TRSM_FUSED) {
                    fused_panel(j0, p0, p1);
                    continue;
                }
                if (!o.inner_right)
                    update(p0, p1, j0, p0, CURFP_OZ_T_GEMM_INNER, CURFP_OZ_T_DIAG_INNER);
                potrf(L.block(p0, p0, p1 - p0, p1 - p0), p0);
                panel_trsm(p0, p1);
                // right-looking: A(p1:n, [p1,j1)) -= A(p1:n, P) * A([p1,j1), P)^T
                if (o.inner_right)
                    update(p1, j1, p0, p1, CURFP_OZ_T_GEMM_INNER, CURFP_OZ_T_DIAG_INNER);
            }
        }
    }
};

curfpStatus_t factor(curfpHandle_t handle, const Layout &L, int *info, curfpOzOpts_t oo) {
    const int n = L.n;
    // Panel width: measured on an RTX 5070 Ti, 512 is 4-7% faster up to n = 12288 (less native
    // POTRF/TRTRI work); 1024 is 2-3% faster from n = 24576 (wider emulated GEMMs).
    if (oo.inner_nb == 0) oo.inner_nb = n <= 12288 ? 512 : 1024;
    if (oo.outer_nb <= 0 || oo.inner_nb <= 0 || oo.trsm_leaf <= 0 || oo.diag_tile <= 0)
        return CURFP_STATUS_INVALID_VALUE;
    if (oo.inner_nb > oo.outer_nb) oo.inner_nb = oo.outer_nb;
    if (oo.trsm_mode == CURFP_OZ_TRSM_FUSED)
        oo.inner_right = 0;  // fused update+solve is left-looking

    auto setup = [&](Oz &z) {
        const curfpOzOpts_t &o = z.o;
        z.L = L;
        int nb = std::min(o.inner_nb, n);
        int diag_c = 0;
        if (o.diag_mode == CURFP_OZ_DIAG_GEMM_TRI) diag_c = std::min(o.outer_nb, n);
        if (o.diag_mode == CURFP_OZ_DIAG_TILED || o.diag_mode == CURFP_OZ_DIAG_RECURSIVE)
            diag_c = std::min(o.diag_tile, n);
        if (diag_c) z.alloc_diag(diag_c);
        if (o.trsm_mode == CURFP_OZ_TRSM_FUSED) {
            z.fuse_B = ensure<double>(
                z.C.fuse,
                sizeof(double) * nb * (size_t)std::min(o.outer_nb, n),
                z.s
            );
            z.alloc_tmp(nb, n);
        }
        if (o.trsm_mode == CURFP_OZ_TRSM_INVERSE) {
            z.inv_W = ensure<double>(z.C.invW, sizeof(double) * nb * (size_t)nb, z.s);
            z.alloc_tmp(nb, n);
        }
        int lw = 0;
        OZ_CS(cusolverDnDpotrf_bufferSize(
            z.cs,
            CUBLAS_FILL_MODE_LOWER,
            nb,
            L.r11.p,
            std::max(nb, 1),
            &lw
        ));
        z.potrf_lwork = std::max(lw, 1);
        z.potrf_work = ensure<double>(z.C.potrf, sizeof(double) * z.potrf_lwork, z.s);
        z.ninfo = 0;  // exact number of diagonal panels; slot [ninfo] is a scratch slot for TRTRI
        for (auto J : z.outer_blocks())
            z.ninfo += (J.second - J.first + o.inner_nb - 1) / o.inner_nb;
        z.dinfo = ensure<int>(z.C.dinfo, sizeof(int) * (z.ninfo + 1), z.s);
        OZ_CU(cudaMemsetAsync(z.dinfo, 0, sizeof(int) * (z.ninfo + 1), z.s));
    };
    auto work = [&](Oz &z) { z.factor(); };
    auto done = [&](Oz &z) {  // info: first failing panel
        std::vector<int> h(z.info_slot);
        if (z.info_slot)
            OZ_CU(cudaMemcpy(h.data(), z.dinfo, sizeof(int) * z.info_slot, cudaMemcpyDeviceToHost));
        for (int i = 0; i < z.info_slot; ++i)
            if (h[i] != 0) {
                *info = z.panel_p0[i] + h[i];
                break;
            }
        // cuSOLVER can report a failure late or not at all: check the diagonal of the factor as
        // well
        const View D[2] = {z.L.r11, z.L.r22};
        const int at[2] = {0, z.L.n1};
        for (int g = 0; g < 2; ++g) {
            int first = 0;
            if (D[g].c == 0) continue;
            OZ_CU(cudaMemsetAsync(z.dinfo, 0, sizeof(int), z.s));
            curfpStatus_t e = curfp_potrf_info(D[g].c, D[g].p, D[g].ld, z.dinfo, &first, z.s);
            if (e != CURFP_STATUS_SUCCESS) throw OzError{e};
            if (first > 0 && (*info == 0 || at[g] + first < *info)) *info = at[g] + first;
            if (first > 0) break;
        }
    };
    return oz_run<Oz>(handle, oo, n, setup, work, done);
}

}  // namespace

curfpStatus_t curfp_oz::dense_potrf(
    curfpHandle_t handle, const Dense &A, int *info, int mantissa_bits
) {
    CURFP_CHECK_HANDLE(handle);
    *info = 0;
    curfpOzOpts_t oo;
    dense_opts(handle, mantissa_bits, &oo);
    Layout L;
    L.init_dense(View{A.p, A.ld, A.m, A.n, A.row_major});
    return factor(handle, L, info, oo);
}

extern "C" curfpStatus_t curfpDpftrfOz(
    curfpHandle_t handle, curfpOperation_t transr, curfpFillMode_t uplo, int n, double *A,
    int *info, const curfpOzOpts_t *opts
) {
    CURFP_CHECK_HANDLE(handle);
    if (n < 0 || !info) return CURFP_STATUS_INVALID_VALUE;
    *info = 0;

    curfpOzOpts_t oo;
    curfpStatus_t ost = oz_opts(handle, opts, &oo);
    if (ost != CURFP_STATUS_SUCCESS) return ost;
    if (n == 0) return CURFP_STATUS_SUCCESS;

    // ---- small n: the original routine with cuBLAS/cuSOLVER emulation switched on is faster ----
    if (n < oo.small_n) {
        return oz_native(handle, oo, [&] {
            if (oo.emulate) {
                set_blas_emulation(handle->cublas, oo);
                set_solver_emulation(handle->cusolver, oo);
            }
            return curfpDpftrf(handle, transr, uplo, n, A, info);
        });
    }

    Layout L;
    L.init(transr, uplo, n, A);
    return factor(handle, L, info, oo);
}
