from typing import Any, TypedDict

import numpy as np
from numpy.typing import NDArray

from kernelforge.representations import fchl19 as _fchl
from kernelforge.representations.fchl19 import generate, generate_with_gradients
from tests._fd import fd_jacobian


class FCHL19Params(TypedDict, total=False):
    """Optional parameters for generate_fchl_acsf."""

    elements: list[int]
    nRs2: int
    nRs3: int
    nFourier: int
    eta2: float
    eta3: float
    zeta: float
    rcut: float
    acut: float
    two_body_decay: float
    three_body_decay: float
    three_body_weight: float


def _call_generate(
    coords: NDArray[np.float64],
    nuclear_z: NDArray[np.int32],
    **kwargs: Any,
) -> NDArray[np.float64]:
    """
    Wrapper to call the extension using named args, handling either arg order
    (coords first or nuclear_z first) depending on how it was compiled.
    """
    fn = _fchl.generate
    coords_typed = np.asarray(coords, dtype=np.float64)
    nuclear_z_typed = np.asarray(nuclear_z, dtype=np.int32)

    try:
        # Our binding signature: (coords, nuclear_z, ...)
        result: NDArray[np.float64] = fn(coords_typed, nuclear_z_typed, **kwargs)
        return result
    except TypeError:
        # Fallback if someone compiled as (nuclear_z, coords, ...)
        result2: NDArray[np.float64] = fn(
            nuclear_z_typed,  # ty: ignore[invalid-argument-type]
            coords_typed,  # ty: ignore[invalid-argument-type]
            **kwargs,
        )
        return result2


def _descr_size(n_elements: int, nRs2: int, nRs3: int, nFourier: int) -> int:
    # Matches the code in the binding:
    return n_elements * nRs2 + (n_elements * (n_elements + 1)) * nRs3 * nFourier


def test_shape_with_explicit_basis_sizes_and_elements() -> None:
    coords = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [2.0, 0.0, 0.0]], dtype=np.float64)
    Z = np.array([6, 1, 1], dtype=np.int32)  # CHH

    elements = [1, 6]  # only H and C
    nRs2, nRs3, nFourier = 3, 2, 2
    rep = _call_generate(
        coords,
        Z,
        elements=elements,
        nRs2=nRs2,
        nRs3=nRs3,
        nFourier=nFourier,
        eta2=0.32,
        eta3=2.7,
        zeta=np.pi,
        rcut=8.0,
        acut=8.0,
        two_body_decay=1.8,
        three_body_decay=0.57,
        three_body_weight=13.4,
    )

    expected_rep_size = _descr_size(len(elements), nRs2, nRs3, nFourier)
    assert rep.shape == (coords.shape[0], expected_rep_size)


def test_three_body_zeroing_block_when_weight_zero() -> None:
    # Geometry with angles so 3-body term would be nonzero when enabled
    coords = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.5, 0.8, 0.0]], dtype=np.float64)
    Z = np.array([1, 1, 1], dtype=np.int32)
    elements = [1]
    nRs2, nRs3, nFourier = 4, 3, 2

    # With three_body_weight = 0 => 3-body block should be exactly zero
    rep_zero = _call_generate(
        coords,
        Z,
        elements=elements,
        nRs2=nRs2,
        nRs3=nRs3,
        nFourier=nFourier,
        eta2=0.5,
        eta3=1.5,
        zeta=np.pi,
        rcut=6.0,
        acut=6.0,
        two_body_decay=1.0,
        three_body_decay=1.0,
        three_body_weight=0.0,
    )

    # With a positive weight => 3-body block should generally be non-zero
    rep_pos = _call_generate(
        coords,
        Z,
        elements=elements,
        nRs2=nRs2,
        nRs3=nRs3,
        nFourier=nFourier,
        eta2=0.5,
        eta3=1.5,
        zeta=np.pi,
        rcut=6.0,
        acut=6.0,
        two_body_decay=1.0,
        three_body_decay=1.0,
        three_body_weight=1.0,
    )

    two_body_size = len(elements) * nRs2
    # Check 3-body block all zeros when weight=0
    assert np.allclose(rep_zero[:, two_body_size:], 0.0, atol=1e-14)
    # And for the positive-weight case, at least some entries are non-zero
    assert np.linalg.norm(rep_pos[:, two_body_size:]) > 0.0


def test_analytic_grad_matches_finite_difference() -> None:
    # small CH2-like geometry (asymmetric to avoid accidental cancellations)
    coords = np.array(
        [[0.00, 0.00, 0.00], [1.10, 0.00, 0.00], [-0.20, 0.95, 0.15]],  # C  # H  # H
        dtype=np.float64,
    )
    Z = np.array([6, 1, 1], dtype=np.int32)

    kw: FCHL19Params = {
        "elements": [1, 6],
        "nRs2": 4,
        "nRs3": 3,
        "nFourier": 1,  # keep tiny for speed
        "eta2": 0.32,
        "eta3": 2.7,
        "zeta": np.pi,
        "rcut": 5.0,
        "acut": 5.0,
        "two_body_decay": 1.3,
        "three_body_decay": 0.8,
        "three_body_weight": 2.5,
    }

    rep, grad = generate_with_gradients(coords, Z, **kw)

    # generate() and generate_with_gradients() share the representation
    np.testing.assert_allclose(generate(coords, Z, **kw), rep, rtol=1e-12, atol=1e-14)
    assert grad.shape == (*rep.shape, coords.size)

    # grad[:, :, c] is d rep / d coords.ravel()[c]
    fd_grad = np.moveaxis(fd_jacobian(lambda c: generate(c, Z, **kw), coords, 1e-6), 0, -1)

    # Compare analytic vs FD. Use slightly looser tolerances than for exact equality.
    # With smooth functions and h=1e-6, these tolerances are typically comfortable.
    np.testing.assert_allclose(grad, fd_grad, rtol=5e-6, atol=5e-8)


def test_translation_invariance_and_zero_grad_under_uniform_shift() -> None:
    # two atoms; translation of all atoms should not change rep,
    # and gradient wrt a *uniform* shift of all atoms should sum to ~0
    coords = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]], dtype=np.float64)
    Z = np.array([1, 1], dtype=np.int32)

    kw: FCHL19Params = {
        "elements": [1],
        "nRs2": 4,
        "nRs3": 2,
        "nFourier": 1,
        "eta2": 0.4,
        "eta3": 1.6,
        "zeta": np.pi,
        "rcut": 4.0,
        "acut": 4.0,
        "two_body_decay": 1.0,
        "three_body_decay": 1.0,
        "three_body_weight": 1.0,
    }

    rep1, grad1 = generate_with_gradients(coords, Z, **kw)

    shift = np.array([+3.2, -1.1, +0.7])
    rep2, _ = generate_with_gradients(coords + shift, Z, **kw)

    np.testing.assert_allclose(rep1, rep2, rtol=1e-12, atol=1e-14)

    # For a uniform translation, sum over atoms of d(rep)/d(coords) ≈ 0 (per feature and direction)
    summed = grad1.sum(axis=2)  # shape: (n, rep_size, 3)
    np.testing.assert_allclose(summed, 0.0, rtol=1e-9, atol=1e-10)


def _fd4_jacobian(
    coords: NDArray[np.float64],
    Z: NDArray[np.int32],
    kw: dict[str, Any],
    h: float = 1e-4,
) -> NDArray[np.float64]:
    """4th-order central finite-difference Jacobian matching generate_with_gradients layout."""
    na = coords.shape[0]
    rep0 = generate(coords, Z, **kw)
    fd = np.zeros((*rep0.shape, coords.size), dtype=np.float64)
    flat_c = coords.ravel()
    for c in range(coords.size):
        vals = []
        for s in (-2.0, -1.0, 1.0, 2.0):
            cp = flat_c.copy()
            cp[c] += s * h
            vals.append(generate(cp.reshape(na, 3), Z, **kw))
        fd[:, :, c] = (vals[0] - 8.0 * vals[1] + 8.0 * vals[2] - vals[3]) / (12.0 * h)
    return fd


def test_analytic_grad_near_collinear_and_exact_collinear() -> None:
    """Near-collinear triplets retain FP64 gradient accuracy without 1e-10 clamp artifacts."""
    Z = np.array([6, 8, 8], dtype=np.int32)
    kw: dict[str, Any] = {
        "elements": [6, 8],
        "nRs2": 8,
        "nRs3": 6,
        "nFourier": 2,
        "eta2": 0.32,
        "eta3": 2.7,
        "zeta": 0.6,
        "rcut": 6.0,
        "acut": 6.0,
        "two_body_decay": 1.8,
        "three_body_decay": 0.57,
        "three_body_weight": 13.4,
    }

    # Bent by 1e-3 deg and 1e-4 deg: both cos(o*theta) and sin(o*theta) match 4th-order FD
    # (before the cross-product fix, 1e-3 deg had 14% error and 1e-4 deg had 99% error).
    # Cosine harmonics (rep ~ O(10)) use h=1e-4 to stay above eps/h FD roundoff, while
    # sine harmonics (rep ~ O(bend)) use h << bend to stay away from the collinearity cusp.
    r = 1.16
    n2 = len(kw["elements"]) * kw["nRs2"]
    for bend_deg, h_sin in ((1e-3, 1e-6), (1e-4, 2e-7)):
        bend = np.deg2rad(bend_deg)
        coords_near = np.array(
            [[0.0, 0.0, 0.0], [r, 0.0, 0.0], [-r * np.cos(bend), r * np.sin(bend), 0.0]],
            dtype=np.float64,
        )
        rep, grad = generate_with_gradients(coords_near, Z, **kw)
        np.testing.assert_allclose(generate(coords_near, Z, **kw), rep, rtol=1e-13, atol=1e-14)

        fd_cos = _fd4_jacobian(coords_near, Z, kw, h=1e-4)
        np.testing.assert_allclose(grad[:, :n2], fd_cos[:, :n2], rtol=1e-10, atol=1e-10)
        np.testing.assert_allclose(grad[:, n2::2], fd_cos[:, n2::2], rtol=1e-7, atol=1e-9)

        fd_sin = _fd4_jacobian(coords_near, Z, kw, h=h_sin)
        np.testing.assert_allclose(
            grad[:, n2 + 1 :: 2], fd_sin[:, n2 + 1 :: 2], rtol=1e-10, atol=1e-11
        )

    # Exact 180 deg collinearity: finite everywhere (no NaN/Inf)
    coords_lin = np.array([[0.0, 0.0, 0.0], [r, 0.0, 0.0], [-r, 0.0, 0.0]], dtype=np.float64)
    rep_lin, grad_lin = generate_with_gradients(coords_lin, Z, **kw)
    assert np.all(np.isfinite(rep_lin))
    assert np.all(np.isfinite(grad_lin))


def test_analytic_grad_higher_fourier_harmonics_and_large_translation() -> None:
    """nFourier > 1 matches generate() and 4th-order FD, and is invariant under large shifts."""
    coords = np.array(
        [[0.00, 0.00, 0.00], [1.10, 0.05, -0.02], [-0.20, 0.95, 0.15], [0.40, -0.75, 0.85]],
        dtype=np.float64,
    )
    Z = np.array([6, 1, 1, 8], dtype=np.int32)
    kw: dict[str, Any] = {
        "elements": [1, 6, 8],
        "nRs2": 6,
        "nRs3": 4,
        "nFourier": 3,
        "eta2": 0.32,
        "eta3": 2.7,
        "zeta": 0.5,
        "rcut": 6.0,
        "acut": 6.0,
        "two_body_decay": 1.8,
        "three_body_decay": 0.57,
        "three_body_weight": 13.4,
    }

    rep, grad = generate_with_gradients(coords, Z, **kw)
    np.testing.assert_allclose(generate(coords, Z, **kw), rep, rtol=1e-13, atol=1e-14)
    fd = _fd4_jacobian(coords, Z, kw, h=1e-4)
    np.testing.assert_allclose(grad, fd, rtol=1e-10, atol=1e-10)

    # Large translation invariance (compare shifted coords vs shifted-back coords so FP64
    # coordinate quantization cancels out, isolating algorithm translation invariance)
    shift = np.array([1.0e6, -2.5e6, 3.0e6], dtype=np.float64)
    coords_shifted = coords + shift
    coords_unshifted = coords_shifted - shift
    rep_u, grad_u = generate_with_gradients(coords_unshifted, Z, **kw)
    rep_s, grad_s = generate_with_gradients(coords_shifted, Z, **kw)
    np.testing.assert_allclose(rep_s, rep_u, rtol=1e-12, atol=1e-13)
    np.testing.assert_allclose(grad_s, grad_u, rtol=1e-12, atol=1e-13)


def test_collinear_gradient_is_not_rounding_noise() -> None:
    """Away from the origin, coordinate rounding must not pick a bending direction."""
    axis = np.array([2.0, -1.0, 2.0]) / 3.0
    line = np.outer([0.0, 1.16, -1.56], axis)
    Z = np.array([6, 8, 7], dtype=np.int32)
    n2 = 3 * 24  # two-body features, then alternating cos and sin harmonics
    for shift in np.random.default_rng(0).normal(size=(20, 3)) * 100.0:
        _, grad = generate_with_gradients(line + shift, Z, elements=[6, 7, 8])
        np.testing.assert_allclose(grad[0, n2 + 1 :: 2], 0.0, atol=1e-12)

    # A real bend of 1e-9 rad is still resolved near the origin: d sin(theta) is not small.
    normal = np.array([1.0, 2.0, 0.0]) / np.sqrt(5.0)
    bent = line + 1e-9 * np.outer([0.0, 1.0, 0.0], normal)
    _, grad = generate_with_gradients(bent, Z, elements=[6, 7, 8])
    assert np.max(np.abs(grad[0, n2 + 1 :: 2])) > 1e-3
