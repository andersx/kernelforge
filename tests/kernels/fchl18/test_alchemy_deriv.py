"""FCHL18 periodic-table alchemy for gradient / Jacobian / Hessian kernels."""

from __future__ import annotations

from typing import TypedDict

import numpy as np

from kernelforge.kernels import fchl18 as fchl18_kernel
from kernelforge.representations import fchl18 as fchl18_repr
from tests._fd import fd_jacobian


class _KernelParams(TypedDict):
    sigma: float
    two_body_scaling: float
    three_body_scaling: float
    two_body_width: float
    three_body_width: float
    two_body_power: float
    three_body_power: float
    cut_start: float
    cut_distance: float
    fourier_order: int
    use_atm: bool


class _AlchemyParams(TypedDict):
    use_alchemy: bool
    alchemy_period_width: float
    alchemy_group_width: float


KP: _KernelParams = {
    "sigma": 2.5,
    "two_body_scaling": float(np.sqrt(8)),
    "three_body_scaling": 1.6,
    "two_body_width": 0.2,
    "three_body_width": float(np.pi),
    "two_body_power": 4.0,
    "three_body_power": 2.0,
    "cut_start": 0.5,
    "cut_distance": 5.0,
    "fourier_order": 1,
    "use_atm": True,
}
ALCH: _AlchemyParams = {
    "use_alchemy": True,
    "alchemy_period_width": 1.6,
    "alchemy_group_width": 1.6,
}
WATER = np.array([[0.0, 0.0, 0.119], [0.0, 0.757, -0.477], [0.0, -0.757, -0.477]], dtype=np.float64)
WATER_Z = np.array([8, 1, 1], dtype=np.int32)
# Asymmetric diatomic; O/F coupling makes alchemy visible.
HF = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 0.917]], dtype=np.float64)
HF_Z = np.array([9, 1], dtype=np.int32)

MAX_SIZE = 4


def _repr(coords: list[np.ndarray], z: list[np.ndarray]) -> tuple:
    return fchl18_repr.generate(coords, z, max_size=MAX_SIZE, cut_distance=KP["cut_distance"])


def _hf_repr() -> tuple:
    return _repr([HF], [HF_Z])


def test_gradient_alchemy_fd_vs_symm() -> None:
    """Central FD of K_symm([water(R), HF])[0, 1] (alchemy on) vs analytical gradient."""
    x2, n2, nn2 = _hf_repr()
    g = fchl18_kernel.kernel_gradient(WATER, WATER_Z, x2, n2, nn2, **KP, **ALCH)
    g_off = fchl18_kernel.kernel_gradient(WATER, WATER_Z, x2, n2, nn2, **KP)
    assert g.shape == (3, 3, 1)
    assert not np.allclose(g, g_off)  # alchemy reaches the gradient path

    def k01(w: np.ndarray) -> float:
        X, N, NN = _repr([w, HF], [WATER_Z, HF_Z])
        return fchl18_kernel.kernel_symm(X, N, NN, **KP, **ALCH)[0, 1]

    g_fd = fd_jacobian(k01, WATER, 1e-4).reshape(3, 3, 1)
    np.testing.assert_allclose(g, g_fd, rtol=1e-4, atol=1e-7)


def test_jacobian_alchemy_matches_gradient() -> None:
    x2, n2, nn2 = _hf_repr()
    g = fchl18_kernel.kernel_gradient(WATER, WATER_Z, x2, n2, nn2, **KP, **ALCH)
    J = fchl18_kernel.kernel_jacobian([WATER], [WATER_Z], x2, n2, nn2, **KP, **ALCH)
    np.testing.assert_allclose(J, g.reshape(9, 1), rtol=1e-10, atol=1e-12)


def test_hessian_alchemy_fd_of_jacobian() -> None:
    """FD (w.r.t. HF coords) of the alchemy Jacobian vs alchemy Hessian, water vs HF."""
    H = fchl18_kernel.kernel_hessian([WATER], [WATER_Z], [HF], [HF_Z], **KP, **ALCH)
    H_off = fchl18_kernel.kernel_hessian([WATER], [WATER_Z], [HF], [HF_Z], **KP)
    assert H.shape == (9, 6)
    assert not np.allclose(H, H_off)  # alchemy reaches the hessian path

    def jac_col(hf: np.ndarray) -> np.ndarray:
        x2, n2, nn2 = _repr([hf], [HF_Z])
        return fchl18_kernel.kernel_jacobian([WATER], [WATER_Z], x2, n2, nn2, **KP, **ALCH)[:, 0]

    np.testing.assert_allclose(H, fd_jacobian(jac_col, HF, 1e-4).T, rtol=1e-3, atol=1e-6)


def test_jacobian_t_alchemy_is_transpose_of_jacobian() -> None:
    """With alchemy on, jacobian(A,A) == jacobian_t(A,A).T."""
    coords = [WATER, HF]
    zs = [WATER_Z, HF_Z]
    x, n, nn = _repr(coords, zs)
    J = fchl18_kernel.kernel_jacobian(coords, zs, x, n, nn, **KP, **ALCH)
    Jt = fchl18_kernel.kernel_jacobian_t(x, n, nn, coords, zs, **KP, **ALCH)
    np.testing.assert_allclose(J, Jt.T, rtol=1e-10, atol=1e-12)


def test_rfp_alchemy_unpacks_to_dense() -> None:
    """Scalar / Hessian / full symm RFP with alchemy unpack to the dense symm kernels."""
    from kernelforge import linalg

    coords = [WATER, HF]
    zs = [WATER_Z, HF_Z]
    x, n, nn = _repr(coords, zs)

    # Scalar RFP
    K = fchl18_kernel.kernel_symm(x, n, nn, **KP, **ALCH)
    rfp = fchl18_kernel.kernel_symm_rfp(x, n, nn, **KP, **ALCH)
    nm = len(coords)
    np.testing.assert_allclose(linalg.rfp_to_full(rfp, nm), K, rtol=1e-12, atol=1e-14)

    # Hessian RFP
    H = fchl18_kernel.kernel_hessian_symm(coords, zs, **KP, **ALCH)
    H_rfp = fchl18_kernel.kernel_hessian_symm_rfp(coords, zs, **KP, **ALCH)
    D = H.shape[0]
    np.testing.assert_allclose(linalg.rfp_to_full(H_rfp, D), H, rtol=1e-12, atol=1e-14)

    # Full EF RFP
    Kf = fchl18_kernel.kernel_full_symm(coords, zs, **KP, **ALCH)
    Kf_rfp = fchl18_kernel.kernel_full_symm_rfp(coords, zs, **KP, **ALCH)
    big = Kf.shape[0]
    np.testing.assert_allclose(linalg.rfp_to_full(Kf_rfp, big), Kf, rtol=1e-12, atol=1e-14)
