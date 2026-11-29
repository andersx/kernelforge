"""Global (molecule-level) random Fourier features: features, gradients, Gramians (dense + RFP)."""

from collections.abc import Callable
from typing import Any

import numpy as np
import pytest

from kernelforge._ext.rff import (
    features,
    full,
    full_gramian,
    full_gramian_rfp,
    gradient,
    gradient_gramian,
    gradient_gramian_rfp,
    gramian,
    gramian_rfp,
)
from tests.rff._reference import rff_features_numpy, rff_gradient_numpy, rfp_to_full_np

CHUNKS = (1, 5, 1000)


def _data(N: int, rep_size: int, D: int, ncoords: int = 6, seed: int = 0) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    return {
        "X": rng.normal(size=(N, rep_size)),
        "dX": rng.normal(size=(N, ncoords, rep_size)),
        "W": rng.normal(size=(rep_size, D)),
        "b": rng.uniform(0, 2 * np.pi, size=(D,)),
        "Y": rng.normal(size=(N,)),
        "dY": rng.normal(size=(N * ncoords,)),
    }


def _check_array(got: np.ndarray, want: np.ndarray, tol: float) -> None:
    assert got.dtype == np.float64
    assert got.flags["C_CONTIGUOUS"]
    assert got.shape == want.shape
    np.testing.assert_allclose(got, want, rtol=tol, atol=tol)


# ---------------------------------------------------------------------------
# Features, gradient, full
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("N", "rep_size", "D", "tol"),
    [(1, 1, 1, 1e-12), (500, 1, 1, 1e-12), (100, 200, 500, 1e-6)],  # large: BLAS reordering
    ids=["one_sample", "rep1_D1", "large"],
)
def test_features_match_reference(N: int, rep_size: int, D: int, tol: float) -> None:
    d = _data(N, rep_size, D)
    _check_array(features(d["X"], d["W"], d["b"]), rff_features_numpy(d["X"], d["W"], d["b"]), tol)


def test_fortran_order_input_accepted() -> None:
    d = _data(20, 30, 50)
    X, W = np.asfortranarray(d["X"]), np.asfortranarray(d["W"])
    np.testing.assert_allclose(
        features(X, W, d["b"]), rff_features_numpy(d["X"], d["W"], d["b"]), rtol=1e-12
    )


@pytest.mark.parametrize(
    ("N", "rep_size", "D", "ncoords", "tol"),
    [(1, 10, 20, 12, 1e-12), (50, 100, 200, 60, 1e-6)],
    ids=["one_molecule", "large"],
)
def test_gradient_matches_reference(
    N: int, rep_size: int, D: int, ncoords: int, tol: float
) -> None:
    d = _data(N, rep_size, D, ncoords)
    G = gradient(d["X"], d["dX"], d["W"], d["b"])
    _check_array(G, rff_gradient_numpy(d["X"], d["dX"], d["W"], d["b"]), tol)


def test_gradient_finite_difference() -> None:
    """G[:, i*ncoords + g] = dZ[i]/dX[i] . dX[i, g] (central differences of features)."""
    d = _data(3, 8, 16, ncoords=6, seed=11)
    X, dX, W, b = d["X"], d["dX"], d["W"], d["b"]
    G = gradient(X, dX, W, b)
    eps = 1e-5
    for i in range(X.shape[0]):
        for g in range(dX.shape[1]):
            Xp, Xm = X.copy(), X.copy()
            Xp[i] += eps * dX[i, g]
            Xm[i] -= eps * dX[i, g]
            fd = (features(Xp, W, b)[i] - features(Xm, W, b)[i]) / (2 * eps)
            np.testing.assert_allclose(G[:, i * dX.shape[1] + g], fd, rtol=1e-5, atol=1e-5)


def test_full_stacks_features_and_gradient() -> None:
    """full = [features; gradient^T]."""
    d = _data(6, 8, 15)
    Z_full = full(d["X"], d["dX"], d["W"], d["b"])
    N = d["X"].shape[0]
    assert Z_full.shape == (N + d["dY"].size, 15)
    np.testing.assert_allclose(Z_full[:N], features(d["X"], d["W"], d["b"]), rtol=1e-12)
    np.testing.assert_allclose(
        Z_full[N:], gradient(d["X"], d["dX"], d["W"], d["b"]).T, rtol=1e-12, atol=1e-12
    )


# ---------------------------------------------------------------------------
# Gramians (normal equations), for every chunk size
# ---------------------------------------------------------------------------


def _reference_gramians(d: dict[str, np.ndarray]) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    Z = features(d["X"], d["W"], d["b"])
    G = gradient(d["X"], d["dX"], d["W"], d["b"])
    return {
        "gramian": (Z.T @ Z, Z.T @ d["Y"]),
        "gradient_gramian": (G @ G.T, G @ d["dY"]),
        "full_gramian": (Z.T @ Z + G @ G.T, Z.T @ d["Y"] + G @ d["dY"]),
    }


def _gramian_calls(d: dict[str, np.ndarray], c: int) -> dict[str, Callable[..., Any]]:
    """Each dense/RFP Gramian as a function of itself, with chunk size c."""
    X, dX, W, b, Y, dY = (d[k] for k in ("X", "dX", "W", "b", "Y", "dY"))
    return {
        "gramian": lambda fn: fn(X, W, b, Y, chunk_size=c),
        "gradient_gramian": lambda fn: fn(X, dX, W, b, dY, chunk_size=c),
        "full_gramian": lambda fn: fn(
            X, dX, W, b, Y, dY, energy_chunk=c, gradient_chunk=max(c // 2, 1)
        ),
    }


DENSE = {"gramian": gramian, "gradient_gramian": gradient_gramian, "full_gramian": full_gramian}
RFP = {
    "gramian": gramian_rfp,
    "gradient_gramian": gradient_gramian_rfp,
    "full_gramian": full_gramian_rfp,
}


@pytest.mark.parametrize("name", list(DENSE))
def test_gramian_matches_direct(name: str) -> None:
    """A = Zᵀ Z (+ G Gᵀ), rhs = Zᵀ Y (+ G dY) for every chunk size."""
    d = _data(12, 10, 20)
    A_ref, rhs_ref = _reference_gramians(d)[name]
    for c in CHUNKS:
        A, rhs = _gramian_calls(d, c)[name](DENSE[name])
        np.testing.assert_allclose(A, A_ref, rtol=1e-10, atol=1e-10, err_msg=f"chunk {c}")
        np.testing.assert_allclose(rhs, rhs_ref, rtol=1e-10, atol=1e-10, err_msg=f"chunk {c}")


@pytest.mark.parametrize("name", list(RFP))
def test_gramian_rfp_matches_dense(name: str) -> None:
    """The RFP variant unpacks to the dense Gramian, for odd and even D and every chunk size."""
    for D in (9, 10):
        d = _data(12, 8, D)
        A_dense, rhs_dense = _gramian_calls(d, 4)[name](DENSE[name])
        for c in CHUNKS:
            A_rfp, rhs = _gramian_calls(d, c)[name](RFP[name])
            assert A_rfp.shape == (D * (D + 1) // 2,)
            np.testing.assert_allclose(rfp_to_full_np(A_rfp, D), A_dense, rtol=1e-12, atol=1e-12)
            np.testing.assert_allclose(rhs, rhs_dense, rtol=1e-12, atol=1e-12)


# ---------------------------------------------------------------------------
# Input validation
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("case", ["X_ndim", "dX_ndim", "Y_shape", "dY_shape"])
def test_bad_input_raises(case: str) -> None:
    d = _data(5, 8, 15)
    X, dX, W, b, Y, dY = (d[k] for k in ("X", "dX", "W", "b", "Y", "dY"))
    call, match = {
        "X_ndim": (lambda: features(X[0], W, b), "X must be 2D"),
        "dX_ndim": (lambda: gradient(X, dX[:, 0], W, b), "dX must be 3D"),
        "Y_shape": (lambda: gramian(X, W, b, np.append(Y, 0.0)), r"Y\.shape"),
        "dY_shape": (lambda: full_gramian(X, dX, W, b, Y, np.append(dY, 0.0)), r"dY\.shape"),
    }[case]
    with pytest.raises(ValueError, match=match):
        call()
