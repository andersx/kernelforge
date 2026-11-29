import numpy as np
from numpy.typing import NDArray

from kernelforge.kernels import global_ as _kernels
from tests._fd import fd_jacobian


def test_formula_matches_numpy_reference() -> None:
    rng = np.random.default_rng(1)

    N1, N2 = 2, 3
    N = 2
    D = 3 * N
    M = 3  # any M works; choose small for clarity

    X1 = rng.normal(size=(N1, M))
    dX1 = rng.normal(size=(N1, D, M))
    X2 = rng.normal(size=(N2, M))
    sigma = 0.5
    inv_s2 = 1.0 / (sigma * sigma)

    K = _kernels.kernel_jacobian(X1, dX1, X2, sigma=sigma)

    # NumPy reference implementation
    # For each pair (a,b): compute weight vector w_ab then project via Jacobian transpose
    # Weight: w_ab = (kernel_value / sigma²) * displacement_vector
    # Result: Jacobian_transpose times w_ab gives the kernel derivative block
    K_ref = np.zeros_like(K)
    for a in range(N1):
        x1 = X1[a]
        J = dX1[a]  # (D, M)
        for b in range(N2):
            diff = X2[b] - x1
            sq = float(diff @ diff)
            k_ab = np.exp(-0.5 * inv_s2 * sq)
            w_ab = (k_ab * inv_s2) * diff
            K_ref[a * D : (a + 1) * D, b] = J @ w_ab

    np.testing.assert_allclose(K, K_ref, rtol=1e-12, atol=1e-12)


def test_finite_difference_linearized_feature_model() -> None:
    """FD check with a linearized feature model x1_a(r) = x1_a + dX1_a^T r.

    k_ab(r) = exp(-||x1_a(r) - x2_b||^2 / (2 sigma^2)); its gradient at r = 0 is column b of
    the (a) block of kernel_jacobian.
    """
    rng = np.random.default_rng(2)
    N1, N2, M, D = 1, 2, 5, 9
    X1 = rng.normal(size=(N1, M))
    dX1 = rng.normal(size=(N1, D, M))
    X2 = rng.normal(size=(N2, M))
    sigma = 0.8

    K = _kernels.kernel_jacobian(X1, dX1, X2, sigma=sigma)

    def k_row(r: NDArray[np.float64]) -> NDArray[np.float64]:
        return _kernels.kernel(X1 + (dX1[0].T @ r)[None, :], X2, sigma=sigma)[0]

    np.testing.assert_allclose(K, fd_jacobian(k_row, np.zeros(D), 1e-6), rtol=2e-4, atol=5e-6)


def test_jacobian_t_equals_jacobian_transposed() -> None:
    """Test jacobian_t(X2, X1, dX1, s) == jacobian(X1, dX1, X2, s).T (s=sigma)."""
    rng = np.random.default_rng(11)

    N1, N2 = 3, 4
    N = 2
    D = 3 * N
    M = 5

    X1 = rng.normal(size=(N1, M))
    dX1 = rng.normal(size=(N1, D, M))
    X2 = rng.normal(size=(N2, M))
    dX2 = rng.normal(size=(N2, D, M))
    sigma = 0.8

    # Compute K: (N1*D, N2) with Jacobians on X1 side
    K = _kernels.kernel_jacobian(X1, dX1, X2, sigma=sigma)

    # Compute K_t: (N2, N1*D) with Jacobians on X2 side (swapping X1<->X2, dX1<->dX2)
    K_t = _kernels.kernel_jacobian_t(X2, X1, dX1, sigma=sigma)

    # K_t should equal K.T
    assert K.shape == (N1 * D, N2)
    assert K_t.shape == (N2, N1 * D)
    np.testing.assert_allclose(K_t, K.T, rtol=1e-12, atol=1e-12)
