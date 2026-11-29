"""Global matvec kernels (the J^T alpha trick) against dense kernel @ vector."""

import numpy as np
import pytest

from kernelforge.kernels import global_ as _kernels

# (N_q, N_t, M, D): single query (the prediction case) and a general batch
SIZES = [(1, 10, 5, 3), (3, 15, 6, 4)]


def _data(N_q: int, N_t: int, M: int, D: int, seed: int) -> tuple[np.ndarray, ...]:
    rng = np.random.default_rng(seed)
    X_q = rng.normal(size=(N_q, M))
    dX_q = rng.normal(size=(N_q, D, M))
    X_t = rng.normal(size=(N_t, M))
    dX_t = rng.normal(size=(N_t, D, M))
    alpha_E = rng.normal(size=N_t)
    alpha_F = rng.normal(size=N_t * D)  # flat, one coefficient per training coordinate
    return X_q, dX_q, X_t, dX_t, alpha_E, alpha_F


def test_compute_alpha_desc_matches_einsum() -> None:
    rng = np.random.default_rng(42)
    dX = rng.normal(size=(3, 4, 5))
    alpha = rng.normal(size=3 * 4)

    result = _kernels.compute_alpha_desc(dX, alpha)

    np.testing.assert_allclose(
        result, np.einsum("ndm,nd->nm", dX, alpha.reshape(3, 4)), rtol=1e-13, atol=1e-15
    )


@pytest.mark.parametrize(("N_q", "N_t", "M", "D"), SIZES)
def test_hessian_matvec_matches_dense(N_q: int, N_t: int, M: int, D: int) -> None:
    X_q, dX_q, X_t, dX_t, _, alpha_F = _data(N_q, N_t, M, D, seed=123)
    sigma = 0.7

    H = _kernels.kernel_hessian(X_q, dX_q, X_t, dX_t, sigma=sigma)
    alpha_desc = _kernels.compute_alpha_desc(dX_t, alpha_F)
    F = _kernels.kernel_hessian_matvec(X_q, dX_q, X_t, alpha_desc, sigma=sigma)

    assert F.shape == (N_q * D,)
    np.testing.assert_allclose(F, H @ alpha_F, rtol=1e-10, atol=1e-12)


@pytest.mark.parametrize(("N_q", "N_t", "M", "D"), SIZES)
def test_jacobian_t_matvec_matches_dense(N_q: int, N_t: int, M: int, D: int) -> None:
    X_q, _, X_t, dX_t, _, alpha_F = _data(N_q, N_t, M, D, seed=42)
    sigma = 0.7

    K_jt = _kernels.kernel_jacobian_t(X_q, X_t, dX_t, sigma=sigma)
    alpha_desc = _kernels.compute_alpha_desc(dX_t, alpha_F)
    E = _kernels.kernel_jacobian_t_matvec(X_q, X_t, alpha_desc, sigma=sigma)

    assert E.shape == (N_q,)
    np.testing.assert_allclose(E, K_jt @ alpha_F.ravel(), rtol=1e-10, atol=1e-12)


@pytest.mark.parametrize(("N_q", "N_t", "M", "D"), SIZES)
def test_full_matvec_matches_dense(N_q: int, N_t: int, M: int, D: int) -> None:
    X_q, dX_q, X_t, dX_t, alpha_E, alpha_F = _data(N_q, N_t, M, D, seed=7)
    sigma = 0.7

    K_full = _kernels.kernel_full(X_q, dX_q, X_t, dX_t, sigma=sigma)
    pred = K_full @ np.concatenate([alpha_E, alpha_F.ravel()])
    alpha_desc = _kernels.compute_alpha_desc(dX_t, alpha_F)
    E, F = _kernels.kernel_full_matvec(X_q, dX_q, X_t, alpha_E, alpha_desc, sigma=sigma)

    assert E.shape == (N_q,)
    assert F.shape == (N_q * D,)
    np.testing.assert_allclose(E, pred[:N_q], rtol=1e-9, atol=1e-11)
    np.testing.assert_allclose(F, pred[N_q:], rtol=1e-9, atol=1e-11)
