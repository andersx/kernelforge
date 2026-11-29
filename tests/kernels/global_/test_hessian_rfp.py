"""kernel_hessian_symm_rfp: RFP (TRANSR='N', UPLO='U') packing of kernel_hessian_symm."""

import numpy as np
import pytest

from kernelforge import linalg
from kernelforge.kernels.global_ import kernel_hessian_symm, kernel_hessian_symm_rfp


@pytest.mark.parametrize(("N", "M", "D"), [(5, 8, 6), (3, 4, 5)])  # BIG = 30 (even), 15 (odd)
def test_rfp_values_match_full(N: int, M: int, D: int) -> None:
    rng = np.random.default_rng(42)
    X = rng.standard_normal((N, M))
    dX = rng.standard_normal((N, D, M))
    sigma = 1.0

    H_full = kernel_hessian_symm(X, dX, sigma=sigma)
    H_rfp = kernel_hessian_symm_rfp(X, dX, sigma=sigma)

    BIG = N * D
    assert H_rfp.shape == (BIG * (BIG + 1) // 2,)
    # kernel_hessian_symm fills only the lower triangle; rfp_to_full returns both.
    rows, cols = np.tril_indices(BIG)
    np.testing.assert_allclose(
        linalg.rfp_to_full(H_rfp, BIG)[rows, cols], H_full[rows, cols], rtol=1e-10, atol=1e-12
    )


def test_rfp_with_tile_parameter() -> None:
    rng = np.random.default_rng(3)
    N, M, D = 10, 6, 9
    X = rng.standard_normal((N, M))
    dX = rng.standard_normal((N, D, M))
    sigma = 1.5

    H1 = kernel_hessian_symm_rfp(X, dX, sigma=sigma)
    H2 = kernel_hessian_symm_rfp(X, dX, sigma=sigma, tile_B=4)
    H3 = kernel_hessian_symm_rfp(X, dX, sigma=sigma, tile_B=16)

    np.testing.assert_allclose(H1, H2, rtol=1e-12, atol=1e-14)
    np.testing.assert_allclose(H1, H3, rtol=1e-12, atol=1e-14)
