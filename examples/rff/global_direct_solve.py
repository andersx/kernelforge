"""
RFF energy regression via direct design-matrix solve (DGELSD).

Instead of forming the D_rff×D_rff normal equations
  (Z^T Z + l2*I) @ w = Z^T E_train
this script solves the N_train×D_rff least-squares system
  min||Z_train @ w - E_train||_2
directly with DGELSD (divide-and-conquer SVD via linalg.solve_svd).

For N_train < D_rff (underdetermined), DGELSD returns the minimum-norm solution,
which implicitly regularises without an explicit l2 term.  The condition number
of Z^T Z (1-norm) is printed for comparison with the normal-equations path.

Dataset: ethanol MD17, inverse-distance representation (M=36, ncoords=27).
"""

import time

import numpy as np

from kernelforge import linalg
from kernelforge._ext.rff import features, gramian_rfp
from kernelforge.datasets import load_md17_ethanol_raw
from kernelforge.representations import invdist as invdist_repr

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
N_TRAIN = 1000
N_TEST = 200
D_RFF = 500
SIGMA = 20.0
L2 = 1e-10  # used only for the normal-equations reference solve
SEED = 42


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------
def load_data(n_train: int, n_test: int):
    data = load_md17_ethanol_raw()
    n_total = n_train + n_test

    R = data["R"][:n_total]
    E = data["E"][:n_total].ravel()

    X_list = []
    for r in R:
        x, _ = invdist_repr.generate_with_gradients(r)
        X_list.append(x)

    X = np.array(X_list, dtype=np.float64)

    return X[:n_train], X[n_train:], E[:n_train], E[n_train:]


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    print("=" * 65)
    print("RFF: direct design-matrix solve via DGELSD (solve_svd)")
    print("=" * 65)
    print(f"  N_train={N_TRAIN}  N_test={N_TEST}  D_rff={D_RFF}  sigma={SIGMA}")

    # ------------------------------------------------------------------
    # 1. Load data
    # ------------------------------------------------------------------
    t0 = time.perf_counter()
    X_tr, X_te, E_tr, E_te = load_data(N_TRAIN, N_TEST)
    print(f"\n[1] Data loaded in {time.perf_counter() - t0:.2f}s")

    # ------------------------------------------------------------------
    # 2. Random Fourier feature weights
    # ------------------------------------------------------------------
    rng = np.random.default_rng(SEED)
    rep_size = X_tr.shape[1]
    W = rng.standard_normal((rep_size, D_RFF)) / SIGMA
    b = rng.uniform(0.0, 2.0 * np.pi, D_RFF)

    # ------------------------------------------------------------------
    # 3. Build Z_train  (N_train × D_rff)
    # ------------------------------------------------------------------
    t0 = time.perf_counter()
    Z_tr = features(X_tr, W, b)  # (N_train, D_rff)
    print(f"\n[2] Z_train built in {time.perf_counter() - t0:.3f}s  shape={Z_tr.shape}")

    # ------------------------------------------------------------------
    # 4. Condition number of Z^T Z (for reference)
    # ------------------------------------------------------------------
    t0 = time.perf_counter()
    ZtZ = Z_tr.T @ Z_tr
    cond = linalg.condition_number(ZtZ)
    del ZtZ
    print(
        f"\n[3] cond_1(Z^T Z) = {cond:.3e}  (1-norm; computed in {time.perf_counter() - t0:.3f}s)"
    )

    # ------------------------------------------------------------------
    # 5. Direct solve: min||Z_tr @ w - E_tr||_2  via DGELSD
    #    For N_train < D_rff this is underdetermined → minimum-norm solution
    # ------------------------------------------------------------------
    t0 = time.perf_counter()
    w_svd = linalg.solve_svd(Z_tr, E_tr, rcond=1e-8)
    print(f"\n[4] solve_svd in {time.perf_counter() - t0:.3f}s  ||w||={np.linalg.norm(w_svd):.4f}")

    # ------------------------------------------------------------------
    # 6. Reference solve via normal equations + Cholesky (RFP)
    # ------------------------------------------------------------------
    t0 = time.perf_counter()
    ZtZ_rfp, ZtY = gramian_rfp(X_tr, W, b, E_tr)
    w_cho = linalg.solve_cholesky_rfp(ZtZ_rfp, ZtY, l2=L2)
    del ZtZ_rfp
    print(
        f"[5] solve_cholesky_rfp in {time.perf_counter() - t0:.3f}s  ||w||={np.linalg.norm(w_cho):.4f}"
    )

    # ------------------------------------------------------------------
    # 7. Test predictions
    # ------------------------------------------------------------------
    Z_te = features(X_te, W, b)

    E_te_svd = Z_te @ w_svd
    E_te_cho = Z_te @ w_cho

    # Centre — RFF doesn't learn the absolute energy offset
    def centred_mae(pred, ref):
        return float(np.mean(np.abs((pred - pred.mean()) - (ref - ref.mean()))))

    mae_svd = centred_mae(E_te_svd, E_te)
    mae_cho = centred_mae(E_te_cho, E_te)

    print("\n[6] Test MAE (centred energies)")
    print(f"    solve_svd  (direct):         {mae_svd:.4f} kcal/mol")
    print(f"    solve_cholesky_rfp (normal eqs):  {mae_cho:.4f} kcal/mol")
    print("\n" + "=" * 65 + "\nDone.\n" + "=" * 65)


if __name__ == "__main__":
    main()
