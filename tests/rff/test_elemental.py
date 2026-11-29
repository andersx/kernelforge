"""Elemental (per-atom, per-element) random Fourier features: features, gradients, Gramians."""

from collections.abc import Callable
from typing import Any

import numpy as np
import pytest

from kernelforge._ext.rff import (
    features_elemental,
    full_elemental,
    full_gramian_elemental,
    full_gramian_elemental_rfp,
    gradient_elemental,
    gradient_gramian_elemental,
    gradient_gramian_elemental_rfp,
    gramian_elemental,
    gramian_elemental_rfp,
)
from tests.rff._reference import rff_features_elemental_numpy, rfp_to_full_np

CHUNKS = (1, 5, 1000)


def _data(
    nmol: int,
    sizes: tuple[int, int],
    rep_size: int,
    D: int,
    nel: int,
    seed: int = 0,
    q: Callable[[np.random.Generator, int, int], np.ndarray] | None = None,
) -> dict[str, Any]:
    """Padded X (nmol, max_atoms, rep), dX (nmol, max_atoms, rep, max_atoms, 3), Q, W, b, Y, F.

    Molecule sizes are drawn from ``sizes`` (inclusive); ``q(rng, i, n)`` picks element indices.
    """
    rng = np.random.default_rng(seed)
    n_atoms = [int(n) for n in rng.integers(sizes[0], sizes[1] + 1, size=nmol)]
    max_atoms = max(n_atoms)
    X = np.zeros((nmol, max_atoms, rep_size))
    dX = np.zeros((nmol, max_atoms, rep_size, max_atoms, 3))
    Q = []
    for i, n in enumerate(n_atoms):
        X[i, :n] = rng.normal(size=(n, rep_size))
        dX[i, :n, :, :n] = rng.normal(size=(n, rep_size, n, 3))
        Q.append((q(rng, i, n) if q else rng.integers(0, nel, size=n)).astype(np.int32))
    return {
        "X": X,
        "dX": dX,
        "Q": Q,
        "W": rng.normal(size=(nel, rep_size, D)),
        "b": rng.uniform(0, 2 * np.pi, size=(nel, D)),
        "Y": rng.normal(size=nmol),
        "F": rng.normal(size=3 * sum(n_atoms)),
    }


def _gradient_reference(d: dict[str, Any]) -> np.ndarray:
    """G (D, 3 * total_atoms) with G = +sqrt(2/D) sin(z) W^T dX, i.e. minus dLZ/dR."""
    X, dX, Q, W, b = d["X"], d["dX"], d["Q"], d["W"], d["b"]
    D, rep_size = W.shape[2], W.shape[1]
    G = np.zeros((D, 3 * sum(len(q) for q in Q)))
    col = 0
    for i, q in enumerate(Q):
        n = len(q)
        for j, e in enumerate(q):
            dg = np.sqrt(2.0 / D) * np.sin(X[i, j] @ W[e] + b[e])[:, None] * W[e].T
            G[:, col : col + 3 * n] += dg @ dX[i, j, :, :n, :].reshape(rep_size, 3 * n)
        col += 3 * n
    return G


def _check_array(got: np.ndarray, want: np.ndarray, tol: float) -> None:
    assert got.dtype == np.float64
    assert got.flags["C_CONTIGUOUS"]
    assert got.shape == want.shape
    np.testing.assert_allclose(got, want, rtol=tol, atol=tol)


def _even_odd_elements(rng: np.random.Generator, i: int, n: int) -> np.ndarray:
    """Elements {0, 1} in even molecules, {1, 2} in odd ones."""
    return rng.integers(0, 2, size=n) + (i % 2)


FEATURE_CASES: dict[str, tuple[tuple[Any, ...], dict[str, Any]]] = {
    "small": ((5, (2, 6), 10, 20, 2), {}),
    "large": ((200, (5, 30), 200, 500, 5), {}),  # BLAS reordering: relaxed tolerance
    "single_element": ((10, (2, 7), 20, 40, 1), {}),
    "element_absent": ((6, (2, 4), 15, 30, 3), {"q": _even_odd_elements}),
    "single_atom_mols": ((15, (1, 1), 10, 20, 3), {}),
}


@pytest.mark.parametrize("case", list(FEATURE_CASES))
def test_features_match_reference(case: str) -> None:
    args, kw = FEATURE_CASES[case]
    d = _data(*args, **kw)
    got = features_elemental(d["X"], d["Q"], d["W"], d["b"])
    want = rff_features_elemental_numpy(d["X"], d["Q"], d["W"], d["b"])
    _check_array(got, want, 1e-6 if case == "large" else 1e-12)


GRADIENT_CASES = {
    "small": (3, (2, 4), 5, 10, 2),
    "large": (10, (6, 8), 50, 100, 4),
    "single_element": (3, (3, 4), 10, 15, 1),
}


@pytest.mark.parametrize("case", list(GRADIENT_CASES))
def test_gradient_matches_reference(case: str) -> None:
    d = _data(*GRADIENT_CASES[case])
    got = gradient_elemental(d["X"], d["dX"], d["Q"], d["W"], d["b"])
    _check_array(got, _gradient_reference(d), 1e-6 if case == "large" else 1e-12)


def test_gradient_finite_difference() -> None:
    """gradient_elemental returns minus the derivative of the features (opposite to global
    ``gradient``): G[:, col(i, a, c)] = -dLZ[i]/dR[a, c] with dR moving X[i] along dX[i, ..., a, c].
    """
    d = _data(3, (2, 4), 6, 12, 2, seed=5)
    X, dX, Q, W, b = d["X"], d["dX"], d["Q"], d["W"], d["b"]
    G = gradient_elemental(X, dX, Q, W, b)
    eps = 1e-6
    col = 0
    for i, q in enumerate(Q):
        for a in range(len(q)):
            for c in range(3):
                Xp, Xm = X.copy(), X.copy()
                Xp[i] += eps * dX[i, :, :, a, c]
                Xm[i] -= eps * dX[i, :, :, a, c]
                fd = (features_elemental(Xp, Q, W, b)[i] - features_elemental(Xm, Q, W, b)[i]) / (
                    2 * eps
                )
                np.testing.assert_allclose(G[:, col + 3 * a + c], -fd, rtol=1e-6, atol=1e-7)
        col += 3 * len(q)


def test_full_stacks_features_and_gradient() -> None:
    """full_elemental = [features_elemental; gradient_elemental^T]."""
    d = _data(6, (2, 4), 8, 15, 2)
    X, dX, Q, W, b = d["X"], d["dX"], d["Q"], d["W"], d["b"]
    Z_full = full_elemental(X, dX, Q, W, b)
    assert Z_full.shape == (6 + d["F"].size, 15)
    np.testing.assert_allclose(Z_full[:6], features_elemental(X, Q, W, b), rtol=1e-12)
    np.testing.assert_allclose(
        Z_full[6:], gradient_elemental(X, dX, Q, W, b).T, rtol=1e-12, atol=1e-12
    )


# ---------------------------------------------------------------------------
# Gramians (normal equations), for every chunk size
# ---------------------------------------------------------------------------


def _gramian_calls(d: dict[str, Any], c: int) -> dict[str, Callable[..., Any]]:
    X, dX, Q, W, b, Y, F = (d[k] for k in ("X", "dX", "Q", "W", "b", "Y", "F"))
    return {
        "gramian": lambda fn: fn(X, Q, W, b, Y, chunk_size=c),
        "gradient_gramian": lambda fn: fn(X, dX, Q, W, b, F, chunk_size=c),
        "full_gramian": lambda fn: fn(
            X, dX, Q, W, b, Y, F, energy_chunk=c, force_chunk=max(c // 2, 1)
        ),
    }


DENSE = {
    "gramian": gramian_elemental,
    "gradient_gramian": gradient_gramian_elemental,
    "full_gramian": full_gramian_elemental,
}
RFP = {
    "gramian": gramian_elemental_rfp,
    "gradient_gramian": gradient_gramian_elemental_rfp,
    "full_gramian": full_gramian_elemental_rfp,
}


@pytest.mark.parametrize("name", list(DENSE))
def test_gramian_matches_direct(name: str) -> None:
    """A = Zᵀ Z (+ G Gᵀ), rhs = Zᵀ Y (+ G F) for every chunk size."""
    d = _data(12, (2, 5), 10, 20, 3)
    Z = features_elemental(d["X"], d["Q"], d["W"], d["b"])
    G = gradient_elemental(d["X"], d["dX"], d["Q"], d["W"], d["b"])
    A_ref, rhs_ref = {
        "gramian": (Z.T @ Z, Z.T @ d["Y"]),
        "gradient_gramian": (G @ G.T, G @ d["F"]),
        "full_gramian": (Z.T @ Z + G @ G.T, Z.T @ d["Y"] + G @ d["F"]),
    }[name]
    for c in CHUNKS:
        A, rhs = _gramian_calls(d, c)[name](DENSE[name])
        np.testing.assert_allclose(A, A_ref, rtol=1e-10, atol=1e-10, err_msg=f"chunk {c}")
        np.testing.assert_allclose(rhs, rhs_ref, rtol=1e-10, atol=1e-10, err_msg=f"chunk {c}")


@pytest.mark.parametrize("name", list(RFP))
def test_gramian_rfp_matches_dense(name: str) -> None:
    """The RFP variant unpacks to the dense Gramian, for odd and even D and every chunk size."""
    for D in (9, 10):
        d = _data(10, (2, 4), 8, D, 2)
        A_dense, rhs_dense = _gramian_calls(d, 3)[name](DENSE[name])
        for c in CHUNKS:
            A_rfp, rhs = _gramian_calls(d, c)[name](RFP[name])
            assert A_rfp.shape == (D * (D + 1) // 2,)
            np.testing.assert_allclose(rfp_to_full_np(A_rfp, D), A_dense, rtol=1e-12, atol=1e-12)
            np.testing.assert_allclose(rhs, rhs_dense, rtol=1e-12, atol=1e-12)


# ---------------------------------------------------------------------------
# Input validation
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("case", "match"),
    [("X_ndim", "X must be 3D"), ("Q_length", r"len\(Q\) must equal X\.shape\[0\]")],
)
def test_bad_input_raises(case: str, match: str) -> None:
    d = _data(5, (2, 3), 10, 20, 2)
    X = d["X"][0] if case == "X_ndim" else d["X"]
    Q = d["Q"][:1] if case == "Q_length" else d["Q"]
    with pytest.raises(ValueError, match=match):
        features_elemental(X, Q, d["W"], d["b"])
