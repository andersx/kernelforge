"""Tests for the FCHL18 full combined energy+force kernels:
  - kernel_full
  - kernel_full_symm
  - kernel_full_symm_rfp

Block layout for kernel_full:
  K[0:N_A,   0:N_B ]  scalar   K[a,b]
  K[0:N_A,   N_B:  ]  jac_t    dK/dR_B
  K[N_A:,    0:N_B ]  jac      dK/dR_A
  K[N_A:,    N_B:  ]  hessian  d²K/dR_A dR_B

The base hyperparameters use use_atm=False and cut_start=1.0 (inactive cutoff); the
parametrized cases switch on ATM, periodic-table alchemy or an active cutoff.
"""

from typing import Any

import numpy as np
import pytest

from kernelforge import linalg
from kernelforge.kernels import fchl18 as kernel_mod
from kernelforge.representations import fchl18 as repr_mod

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

VARIANTS: dict[str, dict[str, Any]] = {
    "default": {},
    "use_atm": {"use_atm": True},
    "alchemy": {"use_alchemy": True, "alchemy_period_width": 1.6, "alchemy_group_width": 1.6},
    "active_cutoff": {"cut_start": 0.5, "cut_distance": 2.0},
}


def _args(variant: str) -> dict[str, Any]:
    return {**KERNEL_ARGS, **VARIANTS[variant]}


def _make_repr(coords_list, z_list, cut_distance=1e6):
    max_size = max(len(z) for z in z_list)
    return repr_mod.generate(coords_list, z_list, max_size=max_size, cut_distance=cut_distance)


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("variant", ["default", "use_atm", "alchemy"])
def test_full_blocks_match_standalone(variant: str) -> None:
    """All four blocks of kernel_full match kernel / jacobian / jacobian_t / hessian."""
    args = _args(variant)
    coords_A, z_A = [WATER_COORDS, HF_COORDS], [WATER_Z, HF_Z]
    coords_B, z_B = [AMMONIA_COORDS, METHANE_COORDS], [AMMONIA_Z, METHANE_Z]
    N_A, N_B = 2, 2
    D_A, D_B = (3 + 2) * 3, (4 + 5) * 3

    K = kernel_mod.kernel_full(coords_A, z_A, coords_B, z_B, sigma=SIGMA, **args)

    assert K.shape == (N_A + D_A, N_B + D_B)
    if variant != "default":  # the switch reaches the full kernel
        K_base = kernel_mod.kernel_full(coords_A, z_A, coords_B, z_B, sigma=SIGMA, **KERNEL_ARGS)
        assert not np.allclose(K, K_base)
    x_A, n_A, nn_A = _make_repr(coords_A, z_A)
    x_B, n_B, nn_B = _make_repr(coords_B, z_B)
    blocks = {
        "scalar": (
            K[:N_A, :N_B],
            kernel_mod.kernel(x_A, n_A, nn_A, x_B, n_B, nn_B, sigma=SIGMA, **args),
        ),
        "jacobian": (
            K[N_A:, :N_B],
            kernel_mod.kernel_jacobian(coords_A, z_A, x_B, n_B, nn_B, sigma=SIGMA, **args),
        ),
        "jacobian_t": (
            K[:N_A, N_B:],
            kernel_mod.kernel_jacobian_t(x_A, n_A, nn_A, coords_B, z_B, sigma=SIGMA, **args),
        ),
        "hessian": (
            K[N_A:, N_B:],
            kernel_mod.kernel_hessian(coords_A, z_A, coords_B, z_B, sigma=SIGMA, **args),
        ),
    }
    for name, (got, want) in blocks.items():
        np.testing.assert_allclose(got, want, rtol=1e-12, atol=1e-14, err_msg=name)


@pytest.mark.parametrize("variant", ["default", "use_atm", "active_cutoff"])
def test_full_symm_and_rfp_match_asymm(variant: str) -> None:
    """kernel_full_symm == kernel_full(mols, mols), is exactly symmetric, and the RFP
    variant unpacks to it."""
    args = _args(variant)
    coords, zs = [WATER_COORDS, AMMONIA_COORDS], [WATER_Z, AMMONIA_Z]
    BIG = 2 + (3 + 4) * 3  # odd

    K_symm = kernel_mod.kernel_full_symm(coords, zs, sigma=SIGMA, **args)
    K_asym = kernel_mod.kernel_full(coords, zs, coords, zs, sigma=SIGMA, **args)
    rfp = kernel_mod.kernel_full_symm_rfp(coords, zs, sigma=SIGMA, **args)

    np.testing.assert_array_equal(K_symm, K_symm.T)
    np.testing.assert_allclose(K_symm, K_asym, rtol=1e-10, atol=1e-12)
    assert rfp.shape == (BIG * (BIG + 1) // 2,)
    np.testing.assert_allclose(linalg.rfp_to_full(rfp, BIG), K_symm, rtol=1e-12, atol=1e-14)


def test_full_symm_rfp_single_mol() -> None:
    """Single molecule (even RFP size 1 + 9 = 10): RFP unpacks to kernel_full_symm."""
    BIG = 1 + 3 * 3
    K_full = kernel_mod.kernel_full_symm([WATER_COORDS], [WATER_Z], sigma=SIGMA, **KERNEL_ARGS)
    rfp = kernel_mod.kernel_full_symm_rfp([WATER_COORDS], [WATER_Z], sigma=SIGMA, **KERNEL_ARGS)

    np.testing.assert_allclose(linalg.rfp_to_full(rfp, BIG), K_full, rtol=1e-12, atol=1e-14)
