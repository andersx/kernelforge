"""Tests for the analytical gradient of the FCHL18 kernel.

kernel_gaussian_gradient returns G[alpha, mu, b] = dK[A,b] / dR_A[alpha, mu]
where R_A are Cartesian coordinates of the query molecule A, alpha indexes its
atoms, mu in {0,1,2} = {x,y,z}, and b indexes training molecules.

The tests compare the analytical gradient to a central-difference numerical
gradient computed directly from kernel_gaussian.
"""

import numpy as np
import pytest

from kernelforge.kernels import fchl18 as kernel_mod
from kernelforge.representations import fchl18 as repr_mod
from tests._fd import fd_jacobian

# ---------------------------------------------------------------------------
# Small molecule definitions
# ---------------------------------------------------------------------------

# Water: O H H  (coordinates in Angstrom)
WATER_COORDS = np.array(
    [
        [0.000, 0.000, 0.119],
        [0.000, 0.757, -0.477],
        [0.000, -0.757, -0.477],
    ],
    dtype=np.float64,
)
WATER_Z = np.array([8, 1, 1], dtype=np.int32)

# Methane: C H H H H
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

# Ammonia: N H H H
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

# HF: hydrogen fluoride (asymmetric diatomic — avoids sort-order-swap artefact in numerical grad)
H2_COORDS = np.array(
    [
        [0.0, 0.0, 0.0],
        [0.0, 0.0, 0.917],
    ],
    dtype=np.float64,
)
H2_Z = np.array([1, 9], dtype=np.int32)


def _make_repr(coords_list, z_list, max_size=8, cut_distance=1e6):
    """Generate FCHL18 representations for a list of molecules."""
    return repr_mod.generate(coords_list, z_list, max_size=max_size, cut_distance=cut_distance)


def _numerical_gradient(coords_A, z_A, x2, n2, nn2, kernel_args, eps=1e-4):
    """Central-difference numerical gradient dK[A,b]/dR_A[alpha,mu].

    Returns array of shape (n_atoms_A, 3, nm2).
    """

    def k_row(coords):
        x, n, nn = _make_repr([coords], [z_A])
        return kernel_mod.kernel(x, n, nn, x2, n2, nn2, **kernel_args)[0]

    return fd_jacobian(k_row, coords_A, eps).reshape(coords_A.shape[0], 3, x2.shape[0])


def _analytical_gradient(coords_A, z_A, x2, n2, nn2, kernel_args):
    """Call the analytical gradient function."""
    return kernel_mod.kernel_gradient(coords_A, z_A, x2, n2, nn2, **kernel_args)


# ---------------------------------------------------------------------------
# Helper: run one gradient check scenario
# ---------------------------------------------------------------------------
def _check_gradient(
    coords_A, z_A, training_coords, training_z, kernel_args, eps=1e-4, rtol=1e-4, atol=1e-6
):
    max_size = max(len(z_A), max(len(z) for z in training_z))

    # Build training representations
    x2, n2, nn2 = _make_repr(training_coords, training_z, max_size=max_size, cut_distance=1e6)

    grad_ana = _analytical_gradient(coords_A, z_A, x2, n2, nn2, kernel_args)
    grad_num = _numerical_gradient(coords_A, z_A, x2, n2, nn2, kernel_args, eps=eps)

    assert grad_ana.shape == grad_num.shape, (
        f"Shape mismatch: analytical {grad_ana.shape} vs numerical {grad_num.shape}"
    )

    np.testing.assert_allclose(
        grad_ana,
        grad_num,
        rtol=rtol,
        atol=atol,
        err_msg=(
            f"Gradient mismatch.\n"
            f"  max abs diff = {np.max(np.abs(grad_ana - grad_num)):.3e}\n"
            f"  max rel diff = "
            f"{np.max(np.abs((grad_ana - grad_num) / (np.abs(grad_num) + 1e-12))):.3e}"
        ),
    )


# ---------------------------------------------------------------------------
# Test cases
# ---------------------------------------------------------------------------

KERNEL_ARGS_DEFAULT = {
    "sigma": 2.5,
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

KERNEL_ARGS_TUNED = {
    "sigma": 2.5,
    "two_body_scaling": 2.5,
    "two_body_width": 0.1,
    "two_body_power": 4.5,
    "three_body_scaling": 1.5,
    "three_body_width": 3.0,
    "three_body_power": 3.0,
    "cut_start": 0.5,
    "cut_distance": 1e6,
    "fourier_order": 1,
    "use_atm": False,
}


KERNEL_ARGS_ACTIVE_CUTOFF = {
    **KERNEL_ARGS_TUNED,
    "cut_start": 0.5,
    "cut_distance": 2.0,  # smooth cutoff region 1.0-2.0 Å spans the intramolecular distances
}

FD_CASES = {
    # query, training set, hyperparameters
    "water-default": (
        (WATER_COORDS, WATER_Z),
        ([WATER_COORDS, AMMONIA_COORDS], [WATER_Z, AMMONIA_Z]),
        KERNEL_ARGS_DEFAULT,
    ),
    "ammonia-tuned": (
        (AMMONIA_COORDS, AMMONIA_Z),
        ([WATER_COORDS, METHANE_COORDS, AMMONIA_COORDS], [WATER_Z, METHANE_Z, AMMONIA_Z]),
        KERNEL_ARGS_TUNED,
    ),
    "hf-fourier1-atm": (
        (H2_COORDS, H2_Z),
        ([H2_COORDS, WATER_COORDS], [H2_Z, WATER_Z]),
        {**KERNEL_ARGS_DEFAULT, "fourier_order": 1},
    ),
    "water-active-cutoff": (
        (WATER_COORDS, WATER_Z),
        ([WATER_COORDS, AMMONIA_COORDS], [WATER_Z, AMMONIA_Z]),
        KERNEL_ARGS_ACTIVE_CUTOFF,
    ),
}


@pytest.mark.parametrize("case", list(FD_CASES))
def test_gradient_matches_finite_differences(case: str) -> None:
    (coords_A, z_A), (training_coords, training_z), kernel_args = FD_CASES[case]
    _check_gradient(coords_A, z_A, training_coords, training_z, kernel_args)
