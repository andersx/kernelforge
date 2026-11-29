"""
RFF regression with combined energy + force training — predict both.

Trains simultaneously on energies and forces by stacking energy and force
feature rows into a single "full" design matrix Z_full (N*(1+ncoords), D_rff):

  Z_full[:N,  :] = Phi    (energy features, from rff.features)
  Z_full[N:,  :] = G^T    (gradient features, from rff.gradient, transposed; G = +dPhi/dR)

The combined normal equations are:
  (Z_full^T Z_full + l2*I) @ w = Z_full^T y_train
  where y_train = [E_train; dY_train] with dY = dE/dR = -F

  Note: Z_full^T Z_full = Phi^T Phi + G G^T

Predictions from the single weight vector w:
  Energies: Phi_test @ w          (= rff.features(X_test) @ w)
  Forces  : -G_test^T @ w         (= -rff.gradient(X_test,...).T @ w)
  Combined: Z_full_test @ w       (= rff.full(X_test, ...) @ w = [E; -F])

RFF functions used
------------------
  Training (normal eqs, RFP): rff.full_gramian_rfp  ->  (A_rfp, rhs)
  Predict E + F              : rff.full                    ->  Z_full (N_test*(1+ncoords), D_rff)

Dataset: ethanol MD17, inverse-distance representation (M=36, ncoords=27).
"""

import time

import numpy as np

from kernelforge import ModelScore, linalg
from kernelforge._ext.rff import full, full_gramian_rfp
from kernelforge.datasets import load_md17_ethanol_raw
from kernelforge.representations import invdist as invdist_repr

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
N_TRAIN = 1000
N_TEST = 200
D_RFF = 2048  # number of random Fourier features
SIGMA = 3.0  # Gaussian kernel length-scale
L2 = 1e-6  # L2 regularisation
SEED = 42


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------
def load_data(n_train: int, n_test: int):
    """Return representations, combined labels for n_train + n_test structures."""
    data = load_md17_ethanol_raw()
    n_total = n_train + n_test

    R = data["R"][:n_total]
    E = data["E"][:n_total].ravel()  # (n_total,)
    F = data["F"][:n_total].reshape(n_total, -1)  # (n_total, ncoords=27)

    X_list, dX_list = [], []
    for r in R:
        x, dx = invdist_repr.generate_with_gradients(r)
        X_list.append(x)
        dX_list.append(dx)

    X = np.array(X_list, dtype=np.float64)  # (n_total, M=36)
    dX = np.array(dX_list, dtype=np.float64)  # (n_total, ncoords=27, M=36)
    ncoords = dX.shape[1]  # Cartesian degrees of freedom

    # Combined labels: energies concatenated with flattened forces
    y_tr = np.concatenate([E[:n_train], F[:n_train].ravel()])  # (N_train*(1+ncoords),)
    y_te = np.concatenate([E[n_train:], F[n_train:].ravel()])  # (N_test *(1+ncoords),)

    return (
        X[:n_train],
        dX[:n_train],
        X[n_train:],
        dX[n_train:],
        y_tr,
        y_te,
        E[:n_train],
        E[n_train:],
        F[:n_train],
        F[n_train:],
        ncoords,
    )


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    print("=" * 65)
    print("RFF: energy + force training  ->  predict energies + forces")
    print("=" * 65)
    print(f"  N_train={N_TRAIN}  N_test={N_TEST}  D_rff={D_RFF}  sigma={SIGMA}  l2={L2}")

    # ------------------------------------------------------------------
    # 1. Load data
    # ------------------------------------------------------------------
    t0 = time.perf_counter()
    (X_tr, dX_tr, X_te, dX_te, _y_tr, _y_te, E_tr, E_te, F_tr, F_te, ncoords) = load_data(
        N_TRAIN, N_TEST
    )
    print(f"\n[1] Data loaded in {time.perf_counter() - t0:.2f}s")
    rep_size = X_tr.shape[1]
    BIG_tr = N_TRAIN * (1 + ncoords)
    BIG_te = N_TEST * (1 + ncoords)
    print(f"    M={rep_size}  ncoords={ncoords}  BIG_train={BIG_tr}  BIG_test={BIG_te}")

    # ------------------------------------------------------------------
    # 2. Random Fourier feature weights
    #    W ~ N(0, 1/sigma^2)  shape (M, D_rff)
    #    b ~ Uniform(0, 2pi)  shape (D_rff,)
    # ------------------------------------------------------------------
    rng = np.random.default_rng(SEED)
    W = rng.standard_normal((rep_size, D_RFF)) / SIGMA
    b = rng.uniform(0.0, 2.0 * np.pi, D_RFF)

    # ------------------------------------------------------------------
    # 3. Build combined energy + force normal equations  —  RFP packed
    #    A_rfp : 1D array, length D_rff*(D_rff+1)//2
    #    rhs   : 1D array, length D_rff
    # ------------------------------------------------------------------
    t0 = time.perf_counter()
    A_rfp, rhs = full_gramian_rfp(X_tr, dX_tr, W, b, E_tr, -F_tr.ravel())  # dY = -F
    print(f"\n[2] Normal equations (energy+force, RFP) built in {time.perf_counter() - t0:.3f}s")
    print(f"    A_rfp length={len(A_rfp)}  ({len(A_rfp) * 8 / 1024**2:.1f} MB)")
    assert len(A_rfp) == D_RFF * (D_RFF + 1) // 2

    # ------------------------------------------------------------------
    # 4. Solve  w = (Z_full^T Z_full + l2*I)^{-1} Z_full^T y_train
    # ------------------------------------------------------------------
    t0 = time.perf_counter()
    w = linalg.solve_cholesky_rfp(A_rfp, rhs, l2=L2)
    del A_rfp
    print(f"\n[3] Cholesky solve in {time.perf_counter() - t0:.3f}s")
    print(f"    w: shape={w.shape}  ||w||={np.linalg.norm(w):.4f}")

    # ------------------------------------------------------------------
    # 5. Training error  —  recompute Z_full_tr @ w
    # ------------------------------------------------------------------
    Z_full_tr = full(X_tr, dX_tr, W, b)  # (N_train*(1+ncoords), D_rff)
    y_tr_pred = Z_full_tr @ w
    E_tr_pred = y_tr_pred[:N_TRAIN]
    F_tr_pred = -y_tr_pred[N_TRAIN:].reshape(N_TRAIN, ncoords)
    train_mae_E = np.mean(np.abs(E_tr_pred - E_tr))
    train_mae_F = np.mean(np.abs(F_tr_pred - F_tr))
    _fit = ModelScore.from_predictions(E_tr, E_tr_pred)
    slope_E_tr, intercept_E_tr = _fit.slope, _fit.intercept
    _fit = ModelScore.from_predictions(F_tr, F_tr_pred)
    slope_F_tr, intercept_F_tr = _fit.slope, _fit.intercept
    print("\n[4] Training MAE")
    print(
        f"    Energy : {train_mae_E:.6f} kcal/mol   slope={slope_E_tr:.4f}  intercept={intercept_E_tr:.4f}"
    )
    print(
        f"    Force  : {train_mae_F:.6f} kcal/(mol*A)  slope={slope_F_tr:.4f}  intercept={intercept_F_tr:.4f}"
    )

    # ------------------------------------------------------------------
    # 6. Test prediction  —  Z_full_te @ w gives [E_pred; -F_pred_flat]
    # ------------------------------------------------------------------
    t0 = time.perf_counter()
    Z_full_te = full(X_te, dX_te, W, b)  # (N_test*(1+ncoords), D_rff)
    y_te_pred = Z_full_te @ w  # (N_test*(1+ncoords),)
    print(f"\n[5] Prediction in {time.perf_counter() - t0:.3f}s")

    # ------------------------------------------------------------------
    # 7. Evaluation
    # ------------------------------------------------------------------
    E_te_pred = y_te_pred[:N_TEST]
    F_te_pred = -y_te_pred[N_TEST:].reshape(N_TEST, ncoords)

    E_te_pred_c = E_te_pred - E_te_pred.mean()
    E_te_c = E_te - E_te.mean()
    test_mae_E = np.mean(np.abs(E_te_pred_c - E_te_c))
    test_mae_F = np.mean(np.abs(F_te_pred - F_te))
    _fit = ModelScore.from_predictions(E_te_c, E_te_pred_c)
    slope_E_te, intercept_E_te = _fit.slope, _fit.intercept
    _fit = ModelScore.from_predictions(F_te, F_te_pred)
    slope_F_te, intercept_F_te = _fit.slope, _fit.intercept

    print("\n[6] Test results")
    print(
        f"    Energy MAE (centred): {test_mae_E:.4f} kcal/mol"
        f"  slope={slope_E_te:.4f}  intercept={intercept_E_te:.4f}"
    )
    print(
        f"    Force  MAE          : {test_mae_F:.4f} kcal/(mol*A)"
        f"  slope={slope_F_te:.4f}  intercept={intercept_F_te:.4f}"
    )

    print("\n" + "=" * 65 + "\nDone.\n" + "=" * 65)


if __name__ == "__main__":
    main()
