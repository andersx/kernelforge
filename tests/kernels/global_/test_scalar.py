import numpy as np
import pytest
from numpy.typing import NDArray

from kernelforge import linalg
from kernelforge.kernels import global_ as _kernels


def _ref_kernel(
    X1: NDArray[np.float64], X2: NDArray[np.float64], sigma: float
) -> NDArray[np.float64]:
    """Pure NumPy reference: K[i, j] = exp(-||X1[i] - X2[j]||^2 / (2 sigma^2))."""
    d2 = ((X1[:, None, :] - X2[None, :, :]) ** 2).sum(axis=-1)
    result: NDArray[np.float64] = np.exp(-d2 / (2.0 * sigma**2))
    return result


def test_kernel_symm_against_numpy() -> None:
    rng = np.random.default_rng(1)
    X = rng.normal(size=(4, 2))
    sigma = 1.291

    K = _kernels.kernel_symm(X, sigma=sigma)

    # kernel_symm fills the lower triangle (incl. diagonal)
    i, j = np.tril_indices(X.shape[0])
    np.testing.assert_allclose(K[i, j], _ref_kernel(X, X, sigma)[i, j], rtol=1e-12, atol=1e-12)


def test_kernel_asymm_against_numpy() -> None:
    rng = np.random.default_rng(42)
    X1 = rng.normal(size=(5, 3))
    X2 = rng.normal(size=(7, 3))

    K = _kernels.kernel(X1, X2, sigma=1.0)

    assert K.shape == (5, 7)
    np.testing.assert_allclose(K, _ref_kernel(X1, X2, 1.0), rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("n", [5, 32])  # odd / even RFP layouts
def test_kernel_symm_rfp_matches_packed_reference(n: int) -> None:
    """kernel_symm_rfp == full_to_rfp(reference kernel) in the default TRANSR='N', UPLO='U'."""
    rng = np.random.default_rng(0)
    X = rng.standard_normal((n, 5))
    sigma = 1.5

    K_rfp = _kernels.kernel_symm_rfp(X, sigma=sigma)

    assert K_rfp.shape == (n * (n + 1) // 2,)
    np.testing.assert_allclose(
        K_rfp, linalg.full_to_rfp(_ref_kernel(X, X, sigma)), rtol=1e-12, atol=1e-12
    )
