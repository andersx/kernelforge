"""
KRR with combined energy + force training -- predict both energies and forces.

Trains simultaneously on energies and forces using the full combined kernel,
which fuses the scalar, Jacobian, and Hessian blocks into a single BIG x BIG
system (BIG = N*(1+ncoords)):

  K_full[0:N, 0:N]   = scalar   (energy-energy)
  K_full[N:,  0:N]   = jacobian (force-energy)
  K_full[0:N, N:]    = jac_t    (energy-force)
  K_full[N:,  N:]    = hessian  (force-force)

Kernel usage
------------
  Training kernel :  kernel_full_symm_rfp  -- full combined, symmetric, RFP
  Training error  :  derived from normal equations  (no extra allocation)
  Predict E + F   :  kernel_full            -- full combined, asymmetric
                     shape (N_test*(1+ncoords), N_train*(1+ncoords))

The prediction kernel applied to alpha gives:
  y_pred[:N_test]    = predicted energies
  y_pred[N_test:]    = minus the predicted forces (dE/dR, flattened)

Dataset: ethanol MD17, inverse-distance representation (M=36, ncoords=27).
"""

import time

import numpy as np

from kernelforge import ModelScore, linalg
from kernelforge.datasets import load_md17_ethanol_raw
from kernelforge.kernels.global_ import kernel_full, kernel_full_symm_rfp
from kernelforge.representations import invdist as invdist_repr

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
N_TRAIN = 1000
N_TEST = 200
SIGMA = 3.0
L2 = 1e-8


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------
def load_data(n_train: int, n_test: int):
    """Return representations, combined labels for n_train + n_test structures."""
    data = load_md17_ethanol_raw()
    n_total = n_train + n_test

    R = data["R"][:n_total]
    E = data["E"][:n_total].ravel()  # (n_total,)
    F = data["F"][:n_total].reshape(n_total, -1)  # (n_total, D=27)

    X_list, dX_list = [], []
    for r in R:
        x, dx = invdist_repr.generate_with_gradients(r)
        X_list.append(x)
        dX_list.append(dx)

    X = np.array(X_list, dtype=np.float64)  # (n_total, M=36)
    dX = np.array(dX_list, dtype=np.float64)  # (n_total, ncoords=27, M=36)
    D = dX.shape[1]  # ncoords (Cartesian degrees of freedom)

    # Combined labels: energies concatenated with flattened forces
    # Labels [E; -F]: kernel_full's force rows are +dk/dR, and F = -dE/dR.
    y_tr = np.concatenate([E[:n_train], -F[:n_train].ravel()])  # (N_train*(1+ncoords),)
    y_te = np.concatenate([E[n_train:], -F[n_train:].ravel()])  # (N_test *(1+ncoords),)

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
        D,
    )


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    print("=" * 65)
    print("KRR: energy + force training  ->  predict energies + forces")
    print("=" * 65)
    print(f"  N_train={N_TRAIN}  N_test={N_TEST}  sigma={SIGMA}  l2={L2}")

    # ------------------------------------------------------------------
    # 1. Load data
    # ------------------------------------------------------------------
    t0 = time.perf_counter()
    (X_tr, dX_tr, X_te, dX_te, y_tr, _y_te, E_tr, E_te, F_tr, F_te, D) = load_data(N_TRAIN, N_TEST)
    print(f"\n[1] Data loaded in {time.perf_counter() - t0:.2f}s")
    BIG_tr = N_TRAIN * (1 + D)  # D = ncoords
    BIG_te = N_TEST * (1 + D)
    print(f"    M={X_tr.shape[1]}  ncoords={D}  BIG_train={BIG_tr}  BIG_test={BIG_te}")

    # ------------------------------------------------------------------
    # 2. Build training kernel  —  full combined, symmetric, RFP packed
    # ------------------------------------------------------------------
    t0 = time.perf_counter()
    K_rfp = kernel_full_symm_rfp(X_tr, dX_tr, sigma=SIGMA)
    print(f"\n[2] Training kernel (full, RFP) built in {time.perf_counter() - t0:.3f}s")
    print(f"    K_rfp length={len(K_rfp)}  ({len(K_rfp) * 8 / 1024**2:.1f} MB)")
    assert len(K_rfp) == BIG_tr * (BIG_tr + 1) // 2

    # ------------------------------------------------------------------
    # 3. Solve  alpha = (K + l2*I)^{-1} y_train
    # ------------------------------------------------------------------
    t0 = time.perf_counter()
    alpha = linalg.solve_cholesky_rfp(K_rfp, y_tr, l2=L2)
    del K_rfp  # free ~3 GB RFP buffer
    print(f"\n[3] Cholesky solve in {time.perf_counter() - t0:.3f}s")
    print(f"    alpha: shape={alpha.shape}  ||alpha||={np.linalg.norm(alpha):.4f}")

    # ------------------------------------------------------------------
    # 4. Training error  --  derived from the normal equations (no extra allocation)
    #    We solved (K + l2*I) @ alpha = y, so K @ alpha = y - l2*alpha exactly.
    # ------------------------------------------------------------------
    y_tr_pred = y_tr - L2 * alpha  # K @ alpha = y - l2*alpha
    E_tr_pred = y_tr_pred[:N_TRAIN]
    F_tr_pred = -y_tr_pred[N_TRAIN:].reshape(N_TRAIN, D)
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
    # 5. Test prediction  --  asymmetric full combined kernel
    #    K_pred shape: (BIG_te, BIG_tr)
    # ------------------------------------------------------------------
    t0 = time.perf_counter()
    K_pred = kernel_full(X_te, dX_te, X_tr, dX_tr, sigma=SIGMA)  # (BIG_te, BIG_tr)
    y_te_pred = K_pred @ alpha  # (BIG_te,)
    del K_pred
    print(f"\n[5] Prediction kernel built in {time.perf_counter() - t0:.3f}s")

    # ------------------------------------------------------------------
    # 6. Evaluation
    # ------------------------------------------------------------------
    E_te_pred = y_te_pred[:N_TEST]
    F_te_pred = -y_te_pred[N_TEST:].reshape(N_TEST, D)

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
