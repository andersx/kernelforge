"""Integration test for FCHL18 kernel-ridge regression on QM7b.

Mirrors the structure of old_code/test_fchl_scalar.py but uses the kernelforge
FCHL18 C++ implementation.  Requires the QM7b dataset cached at
~/.kernelforge/datasets/qm7b_complete.npz (auto-downloaded by load_qm7b_raw).

Run with:
    pytest -m integration tests/kernels/fchl18/test_integration.py

Hyperparameters
---------------
Tuned via ablation + grid search on QM7b (see FCHL18_TUNING.md).
Key changes from original defaults:
  - fourier_order=1   (order=2 gives identical accuracy, 20% slower)
  - use_atm=False     (ATM factor hurts accuracy on QM7b)
  - two_body_power=4.5, three_body_power=3.0  (Round 2 2D grid optimum)
  - two_body_scaling=2.5, three_body_scaling=1.5  (Round 3 ratio scan optimum)
"""

from typing import TypedDict

import numpy as np
import pytest

from kernelforge.datasets import load_qm7b_raw
from kernelforge.kernels import fchl18 as kernel_mod
from kernelforge.representations import fchl18 as repr_mod


class _KernelArgs(TypedDict):
    two_body_width: float
    two_body_scaling: float
    two_body_power: float
    three_body_width: float
    three_body_scaling: float
    three_body_power: float
    cut_start: float
    cut_distance: float
    fourier_order: int
    use_atm: bool


# Tuned hyperparameters (see FCHL18_TUNING.md, Round 4 best)
KERNEL_ARGS: _KernelArgs = {
    "two_body_width": 0.1,
    "two_body_scaling": 2.5,
    "two_body_power": 4.5,
    "three_body_width": 3.0,
    "three_body_scaling": 1.5,
    "three_body_power": 3.0,
    "cut_start": 0.5,
    "cut_distance": 1e6,
    "fourier_order": 1,
    "use_atm": False,
}


@pytest.mark.slow
@pytest.mark.integration
def test_krr_fchl18_qm7b():
    """KRR on QM7b energies with FCHL18: test MAE below 1.5 kcal/mol (200 molecules)."""

    n_points = 200
    max_size = 23  # largest QM7b molecule has 23 atoms
    sigma = 2.5
    llambda = 1e-8

    # ------------------------------------------------------------------
    # Load data
    # ------------------------------------------------------------------
    data = load_qm7b_raw()
    R_all = data["R"][:n_points]  # array of (n_atoms, 3) arrays
    z_all = data["z"][:n_points]  # array of int32 arrays
    E_all = data["E"][:n_points]  # (n_points,) energies in kcal/mol

    coords_list = list(R_all)
    z_list = [zi.astype(np.int32) for zi in z_all]
    properties = np.array(E_all, dtype=np.float64)

    # ------------------------------------------------------------------
    # Generate FCHL18 representations
    # ------------------------------------------------------------------
    x, n, nn = repr_mod.generate(
        coords_list,
        z_list,
        max_size=max_size,
        cut_distance=KERNEL_ARGS["cut_distance"],
    )

    assert x.shape == (n_points, max_size, 5, max_size)
    assert n.shape == (n_points,)
    assert nn.shape == (n_points, max_size)
    assert np.all(np.isfinite(x[x < 1e99])), "Representation contains non-finite values"

    # ------------------------------------------------------------------
    # Shuffle with fixed seed (matching old test)
    # ------------------------------------------------------------------
    rng = np.random.default_rng(666)
    perm = rng.permutation(n_points)
    x = x[perm]
    n = n[perm]
    nn = nn[perm]
    properties = properties[perm]

    # ------------------------------------------------------------------
    # Train / test split (67 / 33)
    # ------------------------------------------------------------------
    n_test = n_points // 3
    n_train = n_points - n_test

    x_train = x[:n_train]
    n_train_arr = n[:n_train]
    nn_train = nn[:n_train]
    y_train = properties[:n_train]

    x_test = x[n_train:]
    n_test_arr = n[n_train:]
    nn_test = nn[n_train:]
    y_test = properties[n_train:]

    # ------------------------------------------------------------------
    # Build symmetric kernel (train x train)
    # ------------------------------------------------------------------
    K_sym = kernel_mod.kernel_symm(
        x_train,
        n_train_arr,
        nn_train,
        sigma=sigma,
        **KERNEL_ARGS,
    )
    assert K_sym.shape == (n_train, n_train)
    assert not np.any(np.isnan(K_sym)), "Symmetric kernel contains NaN"

    # ------------------------------------------------------------------
    # Verify symmetric kernel matches asymmetric self-kernel
    # ------------------------------------------------------------------
    K_asym = kernel_mod.kernel(
        x_train,
        n_train_arr,
        nn_train,
        x_train,
        n_train_arr,
        nn_train,
        sigma=sigma,
        **KERNEL_ARGS,
    )
    assert K_asym.shape == (n_train, n_train)
    assert not np.any(np.isnan(K_asym)), "Asymmetric kernel contains NaN"
    np.testing.assert_allclose(
        K_sym,
        K_asym,
        rtol=1e-10,
        atol=1e-12,
        err_msg="Symmetric kernel does not match asymmetric self-kernel",
    )

    # ------------------------------------------------------------------
    # Solve KRR: (K + lambda*I) alpha = y
    # ------------------------------------------------------------------
    K_reg = K_sym.copy()
    K_reg[np.diag_indices_from(K_reg)] += llambda
    alpha = np.linalg.solve(K_reg, y_train)

    # ------------------------------------------------------------------
    # Predict on test set
    # ------------------------------------------------------------------
    K_test = kernel_mod.kernel(
        x_test,
        n_test_arr,
        nn_test,
        x_train,
        n_train_arr,
        nn_train,
        sigma=sigma,
        **KERNEL_ARGS,
    )
    assert K_test.shape == (n_test, n_train)
    assert not np.any(np.isnan(K_test)), "Test kernel contains NaN"

    y_pred = K_test @ alpha

    # ------------------------------------------------------------------
    # Check MAE (same criterion as old_code/test_fchl_scalar.py)
    # ------------------------------------------------------------------
    mae = np.mean(np.abs(y_test - y_pred))

    assert mae < 1.5, (
        f"FCHL18 KRR MAE = {mae:.3f} kcal/mol — expected < 1.5 kcal/mol with 200 molecules"
    )
