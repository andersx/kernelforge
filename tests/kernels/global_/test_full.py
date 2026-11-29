"""Tests for kernel_full, kernel_full_symm and kernel_full_symm_rfp.

Verifies each sub-block of the full combined energy+force kernel against the
corresponding standalone sub-kernel functions, using inverse-distance representations
of perturbed conformers of a bundled 9-atom molecule.

Full kernel layout (N1*(1+D1)) x (N2*(1+D2)):
  K_full[0:N1,  0:N2]  = scalar kernel   (energy-energy)
  K_full[0:N1,  N2:]   = jacobian_t       (energy-force)
  K_full[N1:,   0:N2]  = jacobian          (force-energy)
  K_full[N1:,   N2:]   = hessian           (force-force)
"""

import numpy as np

from kernelforge import linalg
from kernelforge.datasets import load_small_mols_mini
from kernelforge.kernels.global_ import (
    kernel,
    kernel_full,
    kernel_full_symm,
    kernel_full_symm_rfp,
    kernel_hessian,
    kernel_jacobian,
    kernel_jacobian_t,
)
from kernelforge.representations import invdist as invdist_repr

# ---------------------------------------------------------------------------
# Data: seeded conformers of one bundled molecule
# ---------------------------------------------------------------------------


def _load_ethanol(n: int):
    """X (n, M) and dX (n, D, M) for n conformers of a bundled 9-atom molecule.

    The block-consistency tests only need realistic geometries, so they use
    seeded perturbations of a small_mols_mini molecule instead of downloading MD17.
    """
    train, _ = load_small_mols_mini(n_train=76)
    R0 = train.coords[75]  # C4OH... (9 atoms, D = 27, M = 36)
    rng = np.random.default_rng(n)
    X_list, dX_list = [], []
    for _ in range(n):
        x, dx = invdist_repr.generate_with_gradients(R0 + 0.05 * rng.standard_normal(R0.shape))
        X_list.append(x)
        dX_list.append(dx)
    return np.array(X_list, dtype=np.float64), np.array(dX_list, dtype=np.float64)


def test_full_asymm_blocks():
    """Each sub-block of kernel_full matches the standalone kernel (N1 != N2)."""
    N1, N2 = 5, 7
    sigma = 2.0
    X1, dX1 = _load_ethanol(N1)
    X2, dX2 = _load_ethanol(N2)

    K_full = kernel_full(X1, dX1, X2, dX2, sigma=sigma)

    np.testing.assert_allclose(
        K_full[:N1, :N2], kernel(X1, X2, sigma=sigma), rtol=1e-12, atol=1e-12
    )
    np.testing.assert_allclose(
        K_full[N1:, :N2], kernel_jacobian(X1, dX1, X2, sigma=sigma), rtol=1e-12, atol=1e-12
    )
    np.testing.assert_allclose(
        K_full[:N1, N2:], kernel_jacobian_t(X1, X2, dX2, sigma=sigma), rtol=1e-12, atol=1e-12
    )
    np.testing.assert_allclose(
        K_full[N1:, N2:], kernel_hessian(X1, dX1, X2, dX2, sigma=sigma), rtol=1e-12, atol=1e-12
    )


def test_full_asymm_tile_consistency():
    """A tile size that does not divide N gives the same result as the default."""
    X1, dX1 = _load_ethanol(10)
    X2, dX2 = _load_ethanol(10)

    K_ref = kernel_full(X1, dX1, X2, dX2, sigma=1.5, tile_B=None)
    K_tiled = kernel_full(X1, dX1, X2, dX2, sigma=1.5, tile_B=3)

    np.testing.assert_allclose(K_tiled, K_ref, rtol=1e-14, atol=1e-14)


def test_full_symm_matches_asymm():
    """kernel_full_symm == kernel_full(X, X) on every block it fills.

    The symm kernel fills the scalar / jacobian / jacobian_t blocks fully and only the
    lower triangle of the hessian block.
    """
    N = 8
    sigma = 2.0
    X, dX = _load_ethanol(N)
    D = dX.shape[1]

    K_asymm = kernel_full(X, dX, X, dX, sigma=sigma)
    K_symm = kernel_full_symm(X, dX, sigma=sigma)

    np.testing.assert_allclose(K_symm[:N, :], K_asymm[:N, :], rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(K_symm[N:, :N], K_asymm[N:, :N], rtol=1e-12, atol=1e-12)
    rows, cols = np.tril_indices(N * D)
    np.testing.assert_allclose(
        K_symm[N + rows, N + cols], K_asymm[N + rows, N + cols], rtol=1e-12, atol=1e-12
    )


def test_full_symm_rfp_matches_full_symm():
    """Unpacked kernel_full_symm_rfp matches the lower triangle of kernel_full_symm."""
    N = 5
    X, dX = _load_ethanol(N)
    BIG = N * (1 + dX.shape[1])

    K_symm = kernel_full_symm(X, dX, sigma=2.0)
    K_rfp = kernel_full_symm_rfp(X, dX, sigma=2.0)

    assert K_rfp.shape == (BIG * (BIG + 1) // 2,)
    rows, cols = np.tril_indices(BIG)
    np.testing.assert_allclose(
        linalg.rfp_to_full(K_rfp, BIG)[rows, cols], K_symm[rows, cols], rtol=1e-12, atol=1e-12
    )


def test_full_symm_rfp_tile_consistency():
    """A tile size that does not divide N gives the same RFP output as the default."""
    X, dX = _load_ethanol(8)

    K_ref = kernel_full_symm_rfp(X, dX, sigma=1.5, tile_B=None)
    K_tiled = kernel_full_symm_rfp(X, dX, sigma=1.5, tile_B=3)

    np.testing.assert_allclose(K_tiled, K_ref, rtol=1e-14, atol=1e-14)
