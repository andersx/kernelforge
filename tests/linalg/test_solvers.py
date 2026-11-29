"""Least-squares solvers and condition number against NumPy."""

import numpy as np
import pytest

from kernelforge import LinAlgError, linalg


@pytest.mark.parametrize("shape", [(8, 5), (5, 8)])  # over- and underdetermined
def test_solve_qr_matches_lstsq(shape: tuple[int, int]) -> None:
    """Least squares (overdetermined) / minimum-norm solution (underdetermined)."""
    rng = np.random.default_rng(0)
    A = rng.standard_normal(shape)
    y = rng.standard_normal(shape[0])
    A0, y0 = A.copy(), y.copy()

    x = linalg.solve_qr(A, y)

    np.testing.assert_allclose(x, np.linalg.lstsq(A0, y0, rcond=None)[0], rtol=1e-10, atol=1e-12)
    np.testing.assert_array_equal(A, A0)
    np.testing.assert_array_equal(y, y0)


def test_solve_qr_rank_deficient_raises_linalg_error() -> None:
    # An exactly zero column gives an exactly zero R diagonal under every LAPACK; a merely
    # rank-deficient matrix (e.g. all ones) leaves a rounding-sized pivot on OpenBLAS.
    A = np.array([[1.0, 0.0, 2.0], [0.0, 0.0, 1.0], [3.0, 0.0, 1.0], [1.0, 0.0, 0.0]])
    with pytest.raises(LinAlgError):
        linalg.solve_qr(A, np.ones(4))


def test_solve_svd_rank_deficient_matches_pinv() -> None:
    """Rank-deficient A: the minimum-norm least-squares solution pinv(A) @ y."""
    rng = np.random.default_rng(1)
    A = rng.standard_normal((7, 3)) @ rng.standard_normal((3, 5))  # rank 3
    y = rng.standard_normal(7)

    x = linalg.solve_svd(A, y, rcond=1e-10)

    np.testing.assert_allclose(x, np.linalg.pinv(A, rcond=1e-10) @ y, rtol=1e-9, atol=1e-11)


def test_condition_number_matches_numpy() -> None:
    """Documented as the 1-norm condition number of A."""
    A = np.random.default_rng(2).standard_normal((6, 6))

    np.testing.assert_allclose(linalg.condition_number(A), np.linalg.cond(A, 1), rtol=1e-10)


def test_condition_number_singular_is_huge() -> None:
    # inf with MKL; OpenBLAS returns ~1.8e308 and Accelerate ~1.8e9 for the same matrix
    # (their LU does not report the zero pivot), so only "huge" is portable. Regression:
    # Accelerate's estimate was sometimes garbage (cond 3e-5, cp312 macOS wheel test).
    assert linalg.condition_number(np.diag([1.0, 0.0, 2.0])) > 1e8
