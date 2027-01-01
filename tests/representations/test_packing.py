"""Projection on internal motions and unpadded packing of local descriptors."""

from __future__ import annotations

import numpy as np
import pytest

from kernelforge.datasets import load_small_mols_mini
from kernelforge.representations import fchl19
from kernelforge.representations.packing import internal_basis, pack_local

ELEMENTS = [1, 6, 7, 8]


def test_internal_basis_spans_all_descriptor_derivatives() -> None:
    """U is orthonormal and loses nothing: an invariant descriptor has no rigid component."""
    train, _ = load_small_mols_mini(n_train=3)
    for R, Z in zip(train.coords, train.z, strict=True):
        U = internal_basis(R)
        assert U.shape == (3 * len(Z), 3 * len(Z) - 6)
        np.testing.assert_allclose(U.T @ U, np.eye(U.shape[1]), atol=1e-12)
        _, dX = fchl19.generate_with_gradients(R, Z, elements=ELEMENTS)
        J = dX.reshape(-1, 3 * len(Z))
        np.testing.assert_allclose(J @ U @ U.T, J, atol=1e-11)


@pytest.mark.parametrize(
    "R", [np.zeros((1, 3)), np.eye(3)[:2], np.outer([0.0, 1.0, 2.5], [1.0, 2.0, 3.0])]
)
def test_internal_basis_rejects_molecules_without_six_rigid_motions(R: np.ndarray) -> None:
    with pytest.raises(ValueError, match="non-linear"):
        internal_basis(R)


def test_pack_local_order_and_projection() -> None:
    rng = np.random.default_rng(0)
    X = [rng.normal(size=(n, 5)) for n in (3, 4)]
    dX = [rng.normal(size=(n, 5, n, 3)) for n in (3, 4)]
    U = [rng.normal(size=(3 * n, 2)) for n in (3, 4)]
    packed = pack_local(X, dX, [[1, 6, 1], [6, 1, 8, 1]], U)
    np.testing.assert_array_equal(packed.N, [3, 4])
    np.testing.assert_array_equal(packed.D, [2, 2])
    # Molecule 1, atom 2, direction 1 follows the 3 * 2 rows of molecule 0.
    np.testing.assert_allclose(packed.dX[6 + 2 * 2 + 1], dX[1][2].reshape(5, 12) @ U[1][:, 1])
    cartesian = pack_local(X, dX, [[1, 6, 1], [6, 1, 8, 1]])
    np.testing.assert_array_equal(cartesian.D, [9, 12])
    np.testing.assert_array_equal(cartesian.dX[9 + 4], dX[0][1].reshape(5, 9)[:, 4])


def test_pack_local_rejects_mismatched_input() -> None:
    X, dX = [np.zeros((3, 5))], [np.zeros((3, 5, 9))]
    with pytest.raises(ValueError, match="same, non-zero number"):
        pack_local(X, dX, [])
    with pytest.raises(ValueError, match="do not match"):
        pack_local(X, [np.zeros((3, 5, 6))], [[1, 1, 1]])
    with pytest.raises(ValueError, match="U has 6 rows"):
        pack_local(X, dX, [[1, 1, 1]], [np.zeros((6, 2))])


def test_pack_local_without_derivatives() -> None:
    packed = pack_local([np.ones((3, 5)), np.ones((2, 5))], None, [[1, 6, 1], [1, 1]])
    assert packed.X.shape == (5, 5)
    assert packed.dX.shape == (0, 5)
    np.testing.assert_array_equal(packed.D, [0, 0])
    with pytest.raises(ValueError, match="U needs"):
        pack_local([np.ones((3, 5))], None, [[1, 1, 1]], [np.ones((9, 3))])
