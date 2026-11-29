"""
RFF regression with energy-only training — predict both energies and forces.

Trains on energies alone using random Fourier features (RFF), which approximate
the Gaussian kernel via the Bochner / Rahimi-Recht mapping:

  z(x) = sqrt(2/D) * cos(W^T x + b),   W ~ N(0, 1/sigma^2),  b ~ Uniform(0, 2pi)

The normal equations for energy training are:
  (Phi^T Phi + l2*I) @ w = Phi^T (E_train - mean)
where Phi (N_train, D_rff) is the RFF feature matrix. The mean training energy is
subtracted first: the features cannot represent a large constant offset.

Predictions:
  Energies: Phi(x_test) @ w + mean
  Forces  : -dPhi/dR_test^T @ w  =  -G(x_test).T @ w
             where G = rff.gradient (D_rff, N_test*ncoords) = +dPhi/dR.

RFF functions used
------------------
  Training (normal eqs, RFP): rff.gramian_rfp  ->  (A_rfp, rhs)
  Predict energies           : rff.features          ->  Z (N_test, D_rff)
  Predict forces             : rff.gradient          ->  G (D_rff, N_test*ncoords)

Dataset: ethanol MD17, inverse-distance representation (M=36, ncoords=27).
"""

import time

import numpy as np

from kernelforge import ModelScore, linalg
from kernelforge._ext.rff import features, gradient, gramian_rfp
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
    """Return representations, energies, and forces for n_train + n_test structures."""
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

    return (
        X[:n_train],
        dX[:n_train],
        X[n_train:],
        dX[n_train:],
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
    print("RFF: energy-only training  ->  predict energies + forces")
    print("=" * 65)
    print(f"  N_train={N_TRAIN}  N_test={N_TEST}  D_rff={D_RFF}  sigma={SIGMA}  l2={L2}")

    # ------------------------------------------------------------------
    # 1. Load data
    # ------------------------------------------------------------------
    t0 = time.perf_counter()
    (X_tr, _dX_tr, X_te, dX_te, E_tr, E_te, _F_tr, F_te, ncoords) = load_data(N_TRAIN, N_TEST)
    print(f"\n[1] Data loaded in {time.perf_counter() - t0:.2f}s")
    rep_size = X_tr.shape[1]
    print(f"    M={rep_size}  ncoords={ncoords}")

    # ------------------------------------------------------------------
    # 2. Random Fourier feature weights
    #    W ~ N(0, 1/sigma^2)  shape (M, D_rff)
    #    b ~ Uniform(0, 2pi)  shape (D_rff,)
    # ------------------------------------------------------------------
    rng = np.random.default_rng(SEED)
    W = rng.standard_normal((rep_size, D_RFF)) / SIGMA
    b = rng.uniform(0.0, 2.0 * np.pi, D_RFF)

    # ------------------------------------------------------------------
    # 3. Build training normal equations  —  RFP packed
    #    A_rfp  : 1D array, length D_rff*(D_rff+1)//2
    #    rhs      : 1D array, length D_rff
    # ------------------------------------------------------------------
    t0 = time.perf_counter()
    E_mean = E_tr.mean()
    A_rfp, rhs = gramian_rfp(X_tr, W, b, E_tr - E_mean)
    print(f"\n[2] Normal equations (energy, RFP) built in {time.perf_counter() - t0:.3f}s")
    print(f"    A_rfp length={len(A_rfp)}  ({len(A_rfp) * 8 / 1024**2:.1f} MB)")
    assert len(A_rfp) == D_RFF * (D_RFF + 1) // 2

    # ------------------------------------------------------------------
    # 4. Solve  w = (Z^T Z + l2*I)^{-1} Z^T E_train
    # ------------------------------------------------------------------
    t0 = time.perf_counter()
    w = linalg.solve_cholesky_rfp(A_rfp, rhs, l2=L2)
    del A_rfp
    print(f"\n[3] Cholesky solve in {time.perf_counter() - t0:.3f}s")
    print(f"    w: shape={w.shape}  ||w||={np.linalg.norm(w):.4f}")

    # ------------------------------------------------------------------
    # 5. Training error  —  recompute Z_tr @ w
    # ------------------------------------------------------------------
    Z_tr = features(X_tr, W, b)  # (N_train, D_rff)
    E_tr_pred = Z_tr @ w + E_mean
    train_mae = np.mean(np.abs(E_tr_pred - E_tr))
    _fit = ModelScore.from_predictions(E_tr, E_tr_pred)
    slope_E_tr, intercept_E_tr = _fit.slope, _fit.intercept
    print(
        f"\n[4] Training MAE (energy): {train_mae:.6f} kcal/mol"
        f"  slope={slope_E_tr:.4f}  intercept={intercept_E_tr:.4f}"
    )

    # ------------------------------------------------------------------
    # 6. Test prediction — energies
    # ------------------------------------------------------------------
    t0 = time.perf_counter()
    Z_te = features(X_te, W, b)  # (N_test, D_rff)
    E_te_pred = Z_te @ w + E_mean  # (N_test,)
    print(f"\n[5] Energy prediction in {time.perf_counter() - t0:.4f}s")

    # ------------------------------------------------------------------
    # 7. Test prediction — forces via -G^T @ w
    #    G = rff.gradient = +dPhi/dR, shape (D_rff, N_test*ncoords)
    #    F_pred = -G^T @ w  shape (N_test*ncoords,)
    # ------------------------------------------------------------------
    t0 = time.perf_counter()
    G_te = gradient(X_te, dX_te, W, b)  # (D_rff, N_test*ncoords)
    F_te_pred = -(G_te.T @ w).reshape(N_TEST, ncoords)
    print(f"    Force  prediction  in {time.perf_counter() - t0:.4f}s")

    # ------------------------------------------------------------------
    # 8. Evaluation
    # ------------------------------------------------------------------
    # Centred energies, as in the other examples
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
    print("    (Forces are predicted as gradients of the RFF energy model.)")

    print("\n" + "=" * 65 + "\nDone.\n" + "=" * 65)


if __name__ == "__main__":
    main()
