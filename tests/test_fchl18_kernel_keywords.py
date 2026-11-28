"""Verify fchl18_kernel accepts the public X/N/NN/Z keyword names."""

from __future__ import annotations

from typing import TypedDict

import numpy as np
from numpy.typing import NDArray

from kernelforge.kernels import fchl18 as fk
from kernelforge.representations import fchl18 as repr_mod

WATER_COORDS = np.array(
    [[0.000, 0.000, 0.119], [0.000, 0.757, -0.477], [0.000, -0.757, -0.477]],
    dtype=np.float64,
)
WATER_Z = np.array([8, 1, 1], dtype=np.int32)

AMMONIA_COORDS = np.array(
    [
        [0.000, 0.000, 0.116],
        [0.000, 0.939, -0.271],
        [0.813, -0.469, -0.271],
        [-0.813, -0.469, -0.271],
    ],
    dtype=np.float64,
)
AMMONIA_Z = np.array([7, 1, 1, 1], dtype=np.int32)

SIGMA = 2.5


class _KernelArgs(TypedDict):
    two_body_scaling: float
    two_body_width: float
    two_body_power: float
    three_body_scaling: float
    three_body_width: float
    three_body_power: float
    cut_start: float
    cut_distance: float
    fourier_order: int
    use_atm: bool


# Scalar / gradient / jacobian defaults
KERNEL_KW: _KernelArgs = {
    "two_body_scaling": 2.0,
    "two_body_width": 0.1,
    "two_body_power": 6.0,
    "three_body_scaling": 2.0,
    "three_body_width": 3.0,
    "three_body_power": 3.0,
    "cut_start": 0.5,
    "cut_distance": 1e6,
    "fourier_order": 2,
    "use_atm": True,
}

# Hessian / full defaults (match binding defaults)
HESSIAN_KW: _KernelArgs = {
    "two_body_scaling": 2.0,
    "two_body_width": 0.1,
    "two_body_power": 6.0,
    "three_body_scaling": 2.0,
    "three_body_width": 3.0,
    "three_body_power": 3.0,
    "cut_start": 1.0,
    "cut_distance": 1e6,
    "fourier_order": 1,
    "use_atm": False,
}


def _make_repr(
    coords_list: list[NDArray[np.float64]],
    z_list: list[NDArray[np.int32]],
) -> tuple[NDArray[np.float64], NDArray[np.int32], NDArray[np.int32]]:
    max_size = max(len(z) for z in z_list)
    return repr_mod.generate(coords_list, z_list, max_size=max_size, cut_distance=1e6)


def test_fchl18_keyword_names_match_positional() -> None:
    coords_a = [WATER_COORDS, AMMONIA_COORDS]
    zs_a = [WATER_Z, AMMONIA_Z]
    coords_b = [AMMONIA_COORDS, WATER_COORDS]
    zs_b = [AMMONIA_Z, WATER_Z]

    x1, n1, nn1 = _make_repr(coords_a, zs_a)
    x2, n2, nn2 = _make_repr(coords_b, zs_b)

    k_pos = fk.kernel(x1, n1, nn1, x2, n2, nn2, sigma=SIGMA, **KERNEL_KW)
    k_kw = fk.kernel(
        x1,
        n1,
        nn1,
        x2,
        n2,
        nn2,
        sigma=SIGMA,
        **KERNEL_KW,
    )
    np.testing.assert_array_equal(k_kw, k_pos)

    ks_pos = fk.kernel_symm(x1, n1, nn1, sigma=SIGMA, **KERNEL_KW)
    ks_kw = fk.kernel_symm(x1, n1, nn1, sigma=SIGMA, **KERNEL_KW)
    np.testing.assert_array_equal(ks_kw, ks_pos)

    rfp_pos = fk.kernel_symm_rfp(*_make_repr(coords_a, zs_a), sigma=SIGMA, **KERNEL_KW)
    rfp_kw = fk.kernel_symm_rfp(
        *_make_repr(coords_a, zs_a),
        sigma=SIGMA,
        **KERNEL_KW,
    )
    np.testing.assert_array_equal(rfp_kw, rfp_pos)

    g_pos = fk.kernel_gradient(WATER_COORDS, WATER_Z, x2, n2, nn2, sigma=SIGMA, **KERNEL_KW)
    g_kw = fk.kernel_gradient(
        WATER_COORDS,
        WATER_Z,
        x2,
        n2,
        nn2,
        sigma=SIGMA,
        **KERNEL_KW,
    )
    np.testing.assert_array_equal(g_kw, g_pos)

    j_pos = fk.kernel_jacobian(coords_a, zs_a, x2, n2, nn2, sigma=SIGMA, **KERNEL_KW)
    j_kw = fk.kernel_jacobian(
        coords_a,
        zs_a,
        x2,
        n2,
        nn2,
        sigma=SIGMA,
        **KERNEL_KW,
    )
    np.testing.assert_array_equal(j_kw, j_pos)

    jt_pos = fk.kernel_jacobian_t(x2, n2, nn2, coords_a, zs_a, sigma=SIGMA, **KERNEL_KW)
    jt_kw = fk.kernel_jacobian_t(
        x2,
        n2,
        nn2,
        coords_a,
        zs_a,
        sigma=SIGMA,
        **KERNEL_KW,
    )
    np.testing.assert_array_equal(jt_kw, jt_pos)

    h_pos = fk.kernel_hessian(coords_a, zs_a, coords_b, zs_b, sigma=SIGMA, **HESSIAN_KW)
    h_kw = fk.kernel_hessian(
        coords_a,
        zs_a,
        coords_b,
        zs_b,
        sigma=SIGMA,
        **HESSIAN_KW,
    )
    np.testing.assert_array_equal(h_kw, h_pos)

    hs_pos = fk.kernel_hessian_symm(coords_a, zs_a, sigma=SIGMA, **HESSIAN_KW)
    hs_kw = fk.kernel_hessian_symm(
        coords_a,
        zs_a,
        sigma=SIGMA,
        **HESSIAN_KW,
    )
    np.testing.assert_array_equal(hs_kw, hs_pos)

    hsr_pos = fk.kernel_hessian_symm_rfp(coords_a, zs_a, sigma=SIGMA, **HESSIAN_KW)
    hsr_kw = fk.kernel_hessian_symm_rfp(
        coords_a,
        zs_a,
        sigma=SIGMA,
        **HESSIAN_KW,
    )
    np.testing.assert_array_equal(hsr_kw, hsr_pos)

    f_pos = fk.kernel_full(coords_a, zs_a, coords_b, zs_b, sigma=SIGMA, **HESSIAN_KW)
    f_kw = fk.kernel_full(
        coords_a,
        zs_a,
        coords_b,
        zs_b,
        sigma=SIGMA,
        **HESSIAN_KW,
    )
    np.testing.assert_array_equal(f_kw, f_pos)

    fs_pos = fk.kernel_full_symm(coords_a, zs_a, sigma=SIGMA, **HESSIAN_KW)
    fs_kw = fk.kernel_full_symm(
        coords_a,
        zs_a,
        sigma=SIGMA,
        **HESSIAN_KW,
    )
    np.testing.assert_array_equal(fs_kw, fs_pos)

    fsr_pos = fk.kernel_full_symm_rfp(coords_a, zs_a, sigma=SIGMA, **HESSIAN_KW)
    fsr_kw = fk.kernel_full_symm_rfp(
        coords_a,
        zs_a,
        sigma=SIGMA,
        **HESSIAN_KW,
    )
    np.testing.assert_array_equal(fsr_kw, fsr_pos)
