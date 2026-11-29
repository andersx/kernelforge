"""Tests for the analytical Hessian kernel of FCHL18.

kernel_gaussian_hessian returns the contracted block matrix
  H[row, col] = d²K[A,B] / dR_A[flat_row] dR_B[flat_col]
where flat_row = atom_alpha*3 + mu,  flat_col = atom_beta*3 + nu.

The base hyperparameters use use_atm=False and cut_distance=1e6 (cutoff inactive);
the parametrized cases switch on ATM and/or an active cutoff.
Numerical Hessians are computed via double central differences on
kernel_gaussian with eps=5e-3 (found to be reliable in practice).

Additional tests verify the chain:
  Hessian = d/dR_B (Jacobian)
i.e. the analytic Hessian matches central differences of
kernel_gaussian_gradient with respect to B-side coordinates.
"""

from typing import Any

import numpy as np
import pytest

from kernelforge.kernels import fchl18 as kernel_mod
from kernelforge.representations import fchl18 as repr_mod
from tests._fd import fd_jacobian, fd_mixed

# ---------------------------------------------------------------------------
# Small molecule definitions (same as in test_fchl18_gradient.py)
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

# HF: asymmetric diatomic
HF_COORDS = np.array(
    [[0.0, 0.0, 0.0], [0.0, 0.0, 0.917]],
    dtype=np.float64,
)
HF_Z = np.array([1, 9], dtype=np.int32)

# Kernel hyperparameters
KERNEL_ARGS: dict[str, Any] = {
    "two_body_width": 0.1,
    "two_body_scaling": 2.5,
    "two_body_power": 4.5,
    "three_body_width": 3.0,
    "three_body_scaling": 1.5,
    "three_body_power": 3.0,
    "cut_start": 1.0,
    "cut_distance": 1e6,
    "fourier_order": 1,
    "use_atm": False,
}
SIGMA = 2.5


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_repr(coords_list, z_list, cut_distance=1e6):
    max_size = max(len(z) for z in z_list)
    return repr_mod.generate(coords_list, z_list, max_size=max_size, cut_distance=cut_distance)


def _analytical_hessian(coords_A_list, z_A_list, coords_B_list, z_B_list, kernel_args, sigma):
    """Call kernel_gaussian_hessian and return (D_A, D_B) array."""
    return kernel_mod.kernel_hessian(
        coords_A_list,
        z_A_list,
        coords_B_list,
        z_B_list,
        sigma=sigma,
        **kernel_args,
    )


def _numerical_hessian(coords_A, z_A, coords_B, z_B, kernel_args, sigma, eps=5e-3):
    """Double central-difference Hessian d^2 K(A, B) / (dR_A dR_B), shape (3 n_A, 3 n_B)."""
    cut = kernel_args["cut_distance"]

    def K(ca, cb):
        xa, na_arr, nna = _make_repr([ca], [z_A], cut_distance=cut)
        xb, nb_arr, nnb = _make_repr([cb], [z_B], cut_distance=cut)
        return kernel_mod.kernel(xa, na_arr, nna, xb, nb_arr, nnb, sigma=sigma, **kernel_args)[0, 0]

    return fd_mixed(K, coords_A, coords_B, eps)


def _check_hessian(
    coords_A, z_A, coords_B, z_B, kernel_args, sigma, eps=5e-3, rtol=1e-3, atol=1e-4
):
    H_ana = _analytical_hessian([coords_A], [z_A], [coords_B], [z_B], kernel_args, sigma)
    H_num = _numerical_hessian(coords_A, z_A, coords_B, z_B, kernel_args, sigma, eps=eps)

    assert H_ana.shape == H_num.shape, (
        f"Shape mismatch: analytical {H_ana.shape} vs numerical {H_num.shape}"
    )

    np.testing.assert_allclose(
        H_ana,
        H_num,
        rtol=rtol,
        atol=atol,
        err_msg=(
            f"Hessian mismatch.\n"
            f"  max abs diff = {np.max(np.abs(H_ana - H_num)):.3e}\n"
            f"  max rel diff = {np.max(np.abs((H_ana - H_num) / (np.abs(H_num) + 1e-12))):.3e}"
        ),
    )


ACTIVE_CUTOFF = {"cut_start": 0.5, "cut_distance": 2.0}  # transition 1.0-2.0 Å


def _assert_switch_is_active(coords_A, z_A, coords_B, z_B, overrides: dict[str, Any]) -> None:
    """The non-default hyperparameters must actually change the Hessian."""
    if not overrides:
        return
    args = {**KERNEL_ARGS, **overrides}
    H = _analytical_hessian([coords_A], [z_A], [coords_B], [z_B], args, SIGMA)
    H_base = _analytical_hessian([coords_A], [z_A], [coords_B], [z_B], KERNEL_ARGS, SIGMA)
    assert not np.allclose(H, H_base, rtol=1e-6, atol=1e-8)


def _numerical_hessian_from_jacobian(coords_A, z_A, coords_B, z_B, kernel_args, sigma, eps=5e-3):
    """Hessian by central differences of the analytical gradient wrt R_B, shape (3 n_A, 3 n_B).

    ``kernel_gradient(coords_A, z_A, x_B, ...)`` is dK(A, B)/dR_A, shape (n_A, 3, 1).
    """
    cut = kernel_args["cut_distance"]

    def grad_A(cb):
        x_B, n_B, nn_B = _make_repr([cb], [z_B], cut_distance=cut)
        g = kernel_mod.kernel_gradient(
            coords_A, z_A, x_B, n_B, nn_B, sigma=sigma, **kernel_args
        )  # (n_A, 3, 1)
        return g[:, :, 0].ravel()

    return fd_jacobian(grad_A, coords_B, eps).T


def _check_hessian_vs_jacobian(
    coords_A, z_A, coords_B, z_B, kernel_args, sigma, eps=5e-3, rtol=5e-4, atol=1e-6
):
    """Check analytic Hessian == central-difference of Jacobian (gradient) wrt R_B."""
    H_ana = _analytical_hessian([coords_A], [z_A], [coords_B], [z_B], kernel_args, sigma)
    H_num = _numerical_hessian_from_jacobian(
        coords_A, z_A, coords_B, z_B, kernel_args, sigma, eps=eps
    )

    assert H_ana.shape == H_num.shape, (
        f"Shape mismatch: analytical {H_ana.shape} vs numerical {H_num.shape}"
    )

    np.testing.assert_allclose(
        H_ana,
        H_num,
        rtol=rtol,
        atol=atol,
        err_msg=(
            f"Hessian != d/dR_B(Jacobian).\n"
            f"  max abs diff = {np.max(np.abs(H_ana - H_num)):.3e}\n"
            f"  max rel diff = "
            f"{np.max(np.abs((H_ana - H_num) / (np.abs(H_num) + 1e-12))):.3e}"
        ),
    )


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

# Double central differences of the scalar kernel: fully independent of the gradient code.
DOUBLE_FD_CASES = {
    "water-ammonia": (WATER_COORDS, WATER_Z, AMMONIA_COORDS, AMMONIA_Z, {}, 5e-3),
    "water-ammonia-active-cutoff": (
        WATER_COORDS,
        WATER_Z,
        AMMONIA_COORDS,
        AMMONIA_Z,
        ACTIVE_CUTOFF,
        1e-4,
    ),
}


@pytest.mark.parametrize("case", list(DOUBLE_FD_CASES))
def test_hessian_matches_double_fd(case: str) -> None:
    coords_A, z_A, coords_B, z_B, overrides, eps = DOUBLE_FD_CASES[case]
    _assert_switch_is_active(coords_A, z_A, coords_B, z_B, overrides)
    _check_hessian(coords_A, z_A, coords_B, z_B, {**KERNEL_ARGS, **overrides}, SIGMA, eps=eps)


# Central differences of the analytic gradient w.r.t. R_B (the gradient is FD-checked in
# test_gradient.py): cheap enough to cover the ATM and combined cases.
JACOBIAN_FD_CASES = {
    "hf-water": (HF_COORDS, HF_Z, WATER_COORDS, WATER_Z, {}, 5e-3),
    # small eps: the y-coordinate of N in ammonia has high curvature near the C3v axis
    "water-ammonia-use-atm": (
        WATER_COORDS,
        WATER_Z,
        AMMONIA_COORDS,
        AMMONIA_Z,
        {"use_atm": True},
        1e-4,
    ),
    "water-water-use-atm-active-cutoff": (
        WATER_COORDS,
        WATER_Z,
        WATER_COORDS,
        WATER_Z,
        {"use_atm": True, **ACTIVE_CUTOFF},
        1e-4,
    ),
}


@pytest.mark.parametrize("case", list(JACOBIAN_FD_CASES))
def test_hessian_equals_jacobian_derivative(case: str) -> None:
    coords_A, z_A, coords_B, z_B, overrides, eps = JACOBIAN_FD_CASES[case]
    _assert_switch_is_active(coords_A, z_A, coords_B, z_B, overrides)
    _check_hessian_vs_jacobian(
        coords_A, z_A, coords_B, z_B, {**KERNEL_ARGS, **overrides}, SIGMA, eps=eps
    )


def test_hessian_transpose_symmetry_batch():
    """H(A, B) == H(B, A).T for batch of two molecules on each side."""
    coords_A = [WATER_COORDS, HF_COORDS]
    z_A = [WATER_Z, HF_Z]
    coords_B = [AMMONIA_COORDS, METHANE_COORDS]
    z_B = [AMMONIA_Z, METHANE_Z]

    H_AB = kernel_mod.kernel_hessian(
        coords_A,
        z_A,
        coords_B,
        z_B,
        sigma=SIGMA,
        **KERNEL_ARGS,
    )
    H_BA = kernel_mod.kernel_hessian(
        coords_B,
        z_B,
        coords_A,
        z_A,
        sigma=SIGMA,
        **KERNEL_ARGS,
    )
    np.testing.assert_allclose(
        H_AB,
        H_BA.T,
        rtol=1e-10,
        atol=1e-12,
        err_msg=f"batch H(A,B) != H(B,A).T: max abs diff = {np.max(np.abs(H_AB - H_BA.T)):.3e}",
    )
