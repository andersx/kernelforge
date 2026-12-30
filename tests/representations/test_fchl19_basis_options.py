"""FCHL19 two-body / three-body basis variants (``two_body_type`` / ``three_body_type``).

The default combination (log_normal + odd_fourier_rbar) is covered by test_fchl19.py; each
other variant is checked for its layout (size, matching ``rep_size``), translation
invariance, generate() == generate_with_gradients(), a non-zero three-body block, and the
analytic gradient against central finite differences.
"""

from typing import Any

import numpy as np
import pytest

from kernelforge.representations import fchl19 as _m
from tests._fd import fd_jacobian

# Asymmetric CH2-like geometry, avoids accidental cancellations
COORDS_CH2 = np.array(
    [[0.00, 0.00, 0.00], [1.10, 0.00, 0.00], [-0.20, 0.95, 0.15]],
    dtype=np.float64,
)
Z_CH2 = np.array([6, 1, 1], dtype=np.int32)

SMALL_KW: dict[str, Any] = {
    "elements": [1, 6],
    "nRs2": 4,
    "nRs3": 3,
    "nFourier": 1,
    "eta2": 0.32,
    "eta3": 2.7,
    "zeta": np.pi,
    "rcut": 5.0,
    "acut": 5.0,
    "two_body_decay": 1.3,
    "three_body_decay": 0.8,
    "three_body_weight": 2.5,
}
N_COSINE = 4
NRS3_MINUS = 3

# variant id -> (two_body_type, three_body_type, extra kwargs, angular basis size, radial
# three-body basis size)
_FOURIER = 2 * SMALL_KW["nFourier"]
_NRS3 = SMALL_KW["nRs3"]
VARIANTS: dict[str, tuple[str, str, dict[str, Any], int, int]] = {
    "gaussian_r": ("gaussian_r", "odd_fourier_rbar", {}, _FOURIER, _NRS3),
    "gaussian_log_r": ("gaussian_log_r", "odd_fourier_rbar", {}, _FOURIER, _NRS3),
    "gaussian_r_no_pow": ("gaussian_r_no_pow", "odd_fourier_rbar", {}, _FOURIER, _NRS3),
    "bessel": ("bessel", "odd_fourier_rbar", {}, _FOURIER, _NRS3),
    "cosine_rbar": ("log_normal", "cosine_rbar", {"nCosine": N_COSINE}, N_COSINE, _NRS3),
    "odd_fourier_split_r": (
        "log_normal",
        "odd_fourier_split_r",
        {"nRs3_minus": NRS3_MINUS},
        _FOURIER,
        _NRS3 * NRS3_MINUS,
    ),
    "cosine_split_r": (
        "log_normal",
        "cosine_split_r",
        {"nCosine": N_COSINE, "nRs3_minus": NRS3_MINUS},
        N_COSINE,
        _NRS3 * NRS3_MINUS,
    ),
    "cosine_split_r_no_atm": (
        "log_normal",
        "cosine_split_r_no_atm",
        {"nCosine": N_COSINE, "nRs3_minus": NRS3_MINUS},
        N_COSINE,
        _NRS3 * NRS3_MINUS,
    ),
}


@pytest.mark.parametrize("variant", list(VARIANTS))
def test_basis_variant(variant: str) -> None:
    two_body, three_body, extra, n_angular, n_radial3 = VARIANTS[variant]
    kw: dict[str, Any] = {
        **SMALL_KW,
        "two_body_type": two_body,
        "three_body_type": three_body,
        **extra,
    }
    n_el = len(kw["elements"])
    two_body_size = n_el * kw["nRs2"]

    rep, grad = _m.generate_with_gradients(COORDS_CH2, Z_CH2, **kw)

    # layout
    expected = two_body_size + n_el * (n_el + 1) // 2 * n_radial3 * n_angular
    assert rep.shape == (len(Z_CH2), expected)
    rep_size_kw: dict[str, Any] = {
        k: kw[k] for k in ("nRs2", "nRs3", "nFourier", "three_body_type")
    }
    rep_size_kw.update({k: v for k, v in extra.items() if k in ("nRs3_minus", "nCosine")})
    assert _m.rep_size(n_el, **rep_size_kw) == expected
    assert grad.shape == (*rep.shape, COORDS_CH2.size)
    assert np.linalg.norm(rep[:, two_body_size:]) > 0.0

    # generate() agrees with generate_with_gradients()
    np.testing.assert_allclose(_m.generate(COORDS_CH2, Z_CH2, **kw), rep, rtol=1e-12, atol=1e-14)

    # translation invariance
    shifted = _m.generate(COORDS_CH2 + np.array([7.3, -2.1, 5.0]), Z_CH2, **kw)
    np.testing.assert_allclose(shifted, rep, rtol=1e-10, atol=1e-12)

    # analytic gradient vs central differences; grad[:, :, c] = d rep / d R.ravel()[c]
    fd = np.moveaxis(fd_jacobian(lambda c: _m.generate(c, Z_CH2, **kw), COORDS_CH2, 1e-6), 0, -1)
    np.testing.assert_allclose(grad, fd, rtol=5e-6, atol=5e-8)


def test_variants_higher_fourier_collinear_and_cutoff_boundary() -> None:
    """Regression tests for A3 nFourier>1, A2/A4 near-collinear, and SplitR rij==acut no-NaN."""
    # 1. A3 (odd_fourier_split_r) with nFourier=2 and zeta=0.5 (tests missing harmonic order o)
    kw_a3: dict[str, Any] = {
        **SMALL_KW,
        "nFourier": 2,
        "zeta": 0.5,
        "three_body_type": "odd_fourier_split_r",
        "nRs3_minus": NRS3_MINUS,
    }
    rep_a3, grad_a3 = _m.generate_with_gradients(COORDS_CH2, Z_CH2, **kw_a3)
    np.testing.assert_allclose(
        _m.generate(COORDS_CH2, Z_CH2, **kw_a3), rep_a3, rtol=1e-13, atol=1e-14
    )
    fd_a3 = np.moveaxis(
        fd_jacobian(lambda c: _m.generate(c, Z_CH2, **kw_a3), COORDS_CH2, 1e-6), 0, -1
    )
    np.testing.assert_allclose(grad_a3, fd_a3, rtol=1e-7, atol=1e-8)

    # 2. A2 (cosine_rbar) on near-collinear geometry (no 1/sin division)
    bend = np.deg2rad(1e-4)
    coords_lin = np.array(
        [[0.0, 0.0, 0.0], [1.1, 0.0, 0.0], [-1.1 * np.cos(bend), 1.1 * np.sin(bend), 0.0]],
        dtype=np.float64,
    )
    kw_a2: dict[str, Any] = {
        **SMALL_KW,
        "three_body_type": "cosine_rbar",
        "nCosine": N_COSINE,
    }
    _, grad_a2 = _m.generate_with_gradients(coords_lin, Z_CH2, **kw_a2)
    fd_a2 = np.moveaxis(
        fd_jacobian(lambda c: _m.generate(c, Z_CH2, **kw_a2), coords_lin, 1e-6), 0, -1
    )
    np.testing.assert_allclose(grad_a2, fd_a2, rtol=1e-7, atol=1e-8)

    # 3. A3/A4 at exact cutoff boundary rij == acut: must stay finite (no 0/0 NaN)
    coords_cut = np.array([[0.0, 0.0, 0.0], [5.0, 0.0, 0.0], [0.0, 1.2, 0.0]], dtype=np.float64)
    for tbt, extra in (
        ("odd_fourier_split_r", {"nRs3_minus": NRS3_MINUS}),
        ("cosine_split_r", {"nCosine": N_COSINE, "nRs3_minus": NRS3_MINUS}),
    ):
        kw_c: dict[str, Any] = {**SMALL_KW, "three_body_type": tbt, **extra}
        rep_c, grad_c = _m.generate_with_gradients(coords_cut, Z_CH2, **kw_c)
        assert np.all(np.isfinite(rep_c))
        assert np.all(np.isfinite(grad_c))
