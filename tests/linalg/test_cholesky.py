import numpy as np
import pytest

from kernelforge import LinAlgError, linalg


def _spd(n: int, seed: int) -> np.ndarray:
    A = np.random.default_rng(seed).standard_normal((n, n))
    return A.T @ A + 1e-6 * np.eye(n)


@pytest.mark.parametrize("l2", [0.0, 0.5])
def test_solve_cholesky_residual(l2: float) -> None:
    """(K + l2 I) alpha = y, without modifying K or y."""
    K = _spd(6, 42)
    y = np.random.default_rng(1).standard_normal(6)
    K0, y0 = K.copy(), y.copy()

    alpha = linalg.solve_cholesky(K, y, l2=l2)

    np.testing.assert_allclose((K0 + l2 * np.eye(6)) @ alpha, y0, rtol=1e-10, atol=1e-12)
    np.testing.assert_array_equal(K, K0)
    np.testing.assert_array_equal(y, y0)


@pytest.mark.parametrize("l2", [0.0, 1e-6])
def test_solve_cholesky_rfp_residual(l2: float) -> None:
    """solve_cholesky_rfp on a kernel_symm_rfp kernel solves (K + l2 I) alpha = y."""
    from kernelforge.kernels.global_ import kernel_symm_rfp

    n = 20
    rng = np.random.default_rng(42)
    X = rng.standard_normal((n, 5))
    y = rng.standard_normal(n)
    K_rfp = kernel_symm_rfp(X, sigma=1.0)
    K = linalg.rfp_to_full(K_rfp, n)

    alpha = linalg.solve_cholesky_rfp(K_rfp, y, l2=l2)

    assert alpha.shape == (n,)
    np.testing.assert_allclose((K + l2 * np.eye(n)) @ alpha, y, rtol=1e-6, atol=1e-8)


def test_not_positive_definite_raises_linalg_error() -> None:
    K = np.diag([1.0, -1.0, 2.0])
    y = np.ones(3)

    with pytest.raises(LinAlgError):
        linalg.solve_cholesky(K, y)
    with pytest.raises(LinAlgError):
        linalg.solve_cholesky_rfp(linalg.full_to_rfp(K), y)
