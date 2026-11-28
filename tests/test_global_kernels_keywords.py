"""Verify global_kernels accepts the public X/dX keyword names."""

from __future__ import annotations

import numpy as np
import pytest
from numpy.typing import NDArray

from kernelforge.kernels import global_ as gk


def _dataset(
    n1: int,
    n2: int,
    d: int,
    *,
    seed: int,
) -> tuple[
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.float64],
]:
    rng = np.random.default_rng(seed)
    x1 = rng.normal(size=(n1, d)).astype(np.float64)
    x2 = rng.normal(size=(n2, d)).astype(np.float64)
    dx1 = rng.normal(size=(n1, d, d)).astype(np.float64)
    dx2 = rng.normal(size=(n2, d, d)).astype(np.float64)
    return x1, x2, dx1, dx2


@pytest.fixture(scope="module")
def data() -> tuple[
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.float64],
]:
    return _dataset(3, 4, 5, seed=0)


def test_keyword_names_match_positional(data: tuple) -> None:
    x1, x2, dx1, dx2 = data
    sigma = 1.25

    k_pos = gk.kernel(x1, x2, sigma=sigma)
    k_kw = gk.kernel(X1=x1, X2=x2, sigma=sigma)
    np.testing.assert_array_equal(k_kw, k_pos)

    ks_pos = gk.kernel_symm(x1, sigma=sigma)
    ks_kw = gk.kernel_symm(X=x1, sigma=sigma)
    np.testing.assert_array_equal(ks_kw, ks_pos)

    j_pos = gk.kernel_jacobian(x1, dx1, x2, sigma=sigma)
    j_kw = gk.kernel_jacobian(X1=x1, dX1=dx1, X2=x2, sigma=sigma)
    np.testing.assert_array_equal(j_kw, j_pos)

    jt_pos = gk.kernel_jacobian_t(x1, x2, dx2, sigma=sigma)
    jt_kw = gk.kernel_jacobian_t(X1=x1, X2=x2, dX2=dx2, sigma=sigma)
    np.testing.assert_array_equal(jt_kw, jt_pos)

    h_pos = gk.kernel_hessian(x1, dx1, x2, dx2, sigma=sigma)
    h_kw = gk.kernel_hessian(X1=x1, dX1=dx1, X2=x2, dX2=dx2, sigma=sigma)
    np.testing.assert_array_equal(h_kw, h_pos)

    f_pos = gk.kernel_full(x1, dx1, x2, dx2, sigma=sigma)
    f_kw = gk.kernel_full(X1=x1, dX1=dx1, X2=x2, dX2=dx2, sigma=sigma)
    np.testing.assert_array_equal(f_kw, f_pos)

    alpha = np.random.default_rng(1).normal(size=(x2.shape[0], dx2.shape[1])).astype(np.float64)
    alpha_desc = gk.compute_alpha_desc(dX=dx2, alpha=alpha)
    alpha_desc_pos = gk.compute_alpha_desc(dx2, alpha)
    np.testing.assert_array_equal(alpha_desc, alpha_desc_pos)

    e_pos = gk.kernel_jacobian_t_matvec(x1, x2, alpha_desc, sigma=sigma)
    e_kw = gk.kernel_jacobian_t_matvec(X1=x1, X2=x2, alpha_desc=alpha_desc, sigma=sigma)
    np.testing.assert_allclose(e_kw, e_pos)

    alpha_e = np.random.default_rng(2).normal(size=x2.shape[0]).astype(np.float64)
    ef_pos = gk.kernel_full_matvec(x1, dx1, x2, alpha_e, alpha_desc, sigma=sigma)
    ef_kw = gk.kernel_full_matvec(
        X1=x1,
        dX1=dx1,
        X2=x2,
        alpha_desc=alpha_desc,
        alpha_E=alpha_e,
        sigma=sigma,
    )
    np.testing.assert_allclose(ef_kw[0], ef_pos[0])
    np.testing.assert_allclose(ef_kw[1], ef_pos[1])

    f_pos = gk.kernel_hessian_matvec(x1, dx1, x2, alpha_desc, sigma=sigma)
    f_kw = gk.kernel_hessian_matvec(
        X1=x1,
        dX1=dx1,
        X2=x2,
        alpha_desc=alpha_desc,
        sigma=sigma,
    )
    np.testing.assert_allclose(f_kw, f_pos)

    # Symmetric / RFP variants
    ksr_pos = gk.kernel_symm_rfp(x1, sigma=sigma)
    ksr_kw = gk.kernel_symm_rfp(X=x1, sigma=sigma)
    np.testing.assert_array_equal(ksr_kw, ksr_pos)

    hs_pos = gk.kernel_hessian_symm(x1, dx1, sigma=sigma)
    hs_kw = gk.kernel_hessian_symm(X=x1, dX=dx1, sigma=sigma)
    np.testing.assert_array_equal(hs_kw, hs_pos)

    hsr_pos = gk.kernel_hessian_symm_rfp(x1, dx1, sigma=sigma)
    hsr_kw = gk.kernel_hessian_symm_rfp(X=x1, dX=dx1, sigma=sigma)
    np.testing.assert_array_equal(hsr_kw, hsr_pos)

    fs_pos = gk.kernel_full_symm(x1, dx1, sigma=sigma)
    fs_kw = gk.kernel_full_symm(X=x1, dX=dx1, sigma=sigma)
    np.testing.assert_array_equal(fs_kw, fs_pos)

    fsr_pos = gk.kernel_full_symm_rfp(x1, dx1, sigma=sigma)
    fsr_kw = gk.kernel_full_symm_rfp(X=x1, dX=dx1, sigma=sigma)
    np.testing.assert_array_equal(fsr_kw, fsr_pos)
