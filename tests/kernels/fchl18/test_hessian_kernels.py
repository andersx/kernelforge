"""Tests for kernel_hessian_symm and kernel_hessian_symm_rfp.

kernel_hessian_symm exploits H(A,B) = H(B,A)^T: only the lower triangle of molecule
blocks is computed, then mirrored. It must equal kernel_hessian(mols, mols) (which is
FD-checked in test_hessian.py) and be exactly symmetric.
"""

from typing import Any

import numpy as np
import pytest

from kernelforge import linalg
from kernelforge.kernels import fchl18 as kernel_mod

# ---------------------------------------------------------------------------
# Molecule definitions
# ---------------------------------------------------------------------------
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

METHANE_COORDS = np.array(
    [
        [0.000, 0.000, 0.000],
        [0.629, 0.629, 0.629],
        [-0.629, -0.629, 0.629],
        [-0.629, 0.629, -0.629],
        [0.629, -0.629, -0.629],
    ],
    dtype=np.float64,
)
METHANE_Z = np.array([6, 1, 1, 1, 1], dtype=np.int32)

HF_COORDS = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 0.917]], dtype=np.float64)
HF_Z = np.array([1, 9], dtype=np.int32)

SIGMA = 2.5
KERNEL_ARGS: dict[str, Any] = {
    "two_body_scaling": 2.5,
    "two_body_width": 0.1,
    "two_body_power": 4.5,
    "three_body_scaling": 1.5,
    "three_body_width": 3.0,
    "three_body_power": 3.0,
    "cut_start": 1.0,
    "cut_distance": 1e6,
    "fourier_order": 1,
    "use_atm": False,
}

CASES: dict[str, tuple[list, list, dict[str, Any]]] = {
    "default-3-mols": (
        [WATER_COORDS, HF_COORDS, METHANE_COORDS],
        [WATER_Z, HF_Z, METHANE_Z],
        {},
    ),
    "use_atm": ([WATER_COORDS, AMMONIA_COORDS], [WATER_Z, AMMONIA_Z], {"use_atm": True}),
    "active_cutoff": (
        [WATER_COORDS, AMMONIA_COORDS],
        [WATER_Z, AMMONIA_Z],
        {"cut_start": 0.5, "cut_distance": 2.0},
    ),
}

# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("case", list(CASES))
def test_hessian_symm_matches_asymm(case: str) -> None:
    """kernel_hessian_symm == kernel_hessian(mols, mols) and is bit-for-bit symmetric."""
    mols, zs, overrides = CASES[case]
    args = {**KERNEL_ARGS, **overrides}

    H_symm = kernel_mod.kernel_hessian_symm(mols, zs, sigma=SIGMA, **args)
    H_asym = kernel_mod.kernel_hessian(mols, zs, mols, zs, sigma=SIGMA, **args)

    np.testing.assert_array_equal(H_symm, H_symm.T)
    np.testing.assert_allclose(H_symm, H_asym, rtol=1e-10, atol=1e-12)


def test_hessian_symm_matches_rfp():
    """kernel_hessian_symm_rfp unpacks to the kernel_hessian_symm matrix."""
    coords = [WATER_COORDS, AMMONIA_COORDS]
    zs = [WATER_Z, AMMONIA_Z]
    D = (3 + 4) * 3
    BIG = D

    H_full = kernel_mod.kernel_hessian_symm(coords, zs, sigma=SIGMA, **KERNEL_ARGS)
    rfp = kernel_mod.kernel_hessian_symm_rfp(coords, zs, sigma=SIGMA, **KERNEL_ARGS)

    H_unpack = linalg.rfp_to_full(rfp, BIG)

    np.testing.assert_allclose(
        H_full,
        H_unpack,
        rtol=1e-12,
        atol=1e-14,
        err_msg="hessian_symm full != hessian_symm_rfp unpacked",
    )
