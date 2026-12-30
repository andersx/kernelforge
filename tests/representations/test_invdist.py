import numpy as np
import pytest

from kernelforge.representations import invdist
from tests._fd import fd_jacobian, fd_jacobian_batched
from tests._geometries import HARD


def _strict_upper_pairs(N: int) -> list[tuple[int, int]]:
    """[(0,1), (0,2), ..., (N-2,N-1)]"""
    return [(i, j) for i in range(N) for j in range(i + 1, N)]


def test_shapes_and_ordering_and_sparsity() -> None:
    rng = np.random.default_rng(42)
    N = 5
    # well-separated random coords to avoid tiny distances
    R = rng.normal(size=(N, 3)) * 0.4 + np.arange(N)[:, None] * np.array([2.0, 0.0, 0.0])

    x_only = invdist.generate(R)
    x, J = invdist.generate_with_gradients(R)

    M = invdist.n_pairs(N)
    assert x_only.shape == (M,)
    assert x.shape == (M,)
    assert J.shape == (3 * N, M)
    assert np.allclose(x_only, x)

    # Ordering: columns correspond to strict upper-triangle pairs
    pairs = _strict_upper_pairs(N)
    for p, (i, j) in enumerate(pairs):
        # nonzero atoms should be exactly i and j
        col = J[:, p].reshape(N, 3)
        nz_atoms = np.where(np.any(np.abs(col) > 0, axis=1))[0]
        assert set(nz_atoms.tolist()) == {i, j}

        # Conservation (translation invariance): sum of per-atom grads is ~0
        assert np.allclose(col.sum(axis=0), 0.0, atol=1e-12)


def test_jacobian_central_difference() -> None:
    N = 5
    rng = np.random.default_rng(123)
    # Spread atoms to avoid small r; linear ramp helps conditioning
    base = np.arange(N)[:, None] * np.array([1.5, 0.7, -0.6])
    R = base + rng.normal(scale=0.2, size=(N, 3))

    x, J = invdist.generate_with_gradients(R)

    M = invdist.n_pairs(N)
    assert x.shape == (M,)
    assert J.shape == (3 * N, M)

    # Row c of J is d x / d R.ravel()[c]
    np.testing.assert_allclose(J, fd_jacobian(invdist.generate, R, 1e-6), rtol=2e-4, atol=5e-6)


def test_eps_stability_no_nan_inf() -> None:
    rng = np.random.default_rng(7)
    N = 4
    R = rng.normal(size=(N, 3)) * 1e-9  # nearly coincident (stress eps path)
    # Use a reasonable eps to avoid division by zero
    x, J = invdist.generate_with_gradients(R, eps=1e-8)
    assert np.isfinite(x).all()
    assert np.isfinite(J).all()


@pytest.mark.parametrize("name", HARD)
def test_jacobian_of_hard_geometries(name: str) -> None:
    R, _ = HARD[name]
    x, J = invdist.generate_with_gradients(R)
    fd = fd_jacobian_batched(invdist.generate, R, 0.01 / np.max(x))
    np.testing.assert_allclose(J, fd, atol=1e-11 * np.max(np.abs(fd)), rtol=0)
