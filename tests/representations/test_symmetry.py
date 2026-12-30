"""Permutation symmetries from the bond graph."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import pytest

from kernelforge.representations import invdist
from kernelforge.representations.symmetry import atom_permutations, pair_permutations


def _benzene() -> tuple[np.ndarray, np.ndarray]:
    angle = np.arange(6) * np.pi / 3
    ring = np.stack([np.cos(angle), np.sin(angle), np.zeros(6)], axis=1)
    return np.concatenate([1.39 * ring, 2.48 * ring]), np.repeat([6, 1], 6)


def _ethanol() -> tuple[np.ndarray, np.ndarray]:
    R = [
        [-1.17, -0.40, 0.00],
        [0.05, 0.54, 0.00],
        [1.22, -0.23, 0.00],
        [-2.09, 0.19, 0.00],
        [-1.16, -1.04, 0.88],
        [-1.16, -1.04, -0.88],
        [0.03, 1.18, 0.88],
        [0.03, 1.18, -0.88],
        [1.98, 0.35, 0.00],
    ]
    return np.array(R), np.array([6, 6, 8, 1, 1, 1, 1, 1, 1])


@pytest.mark.parametrize(("molecule", "order"), [(_benzene, 12), (_ethanol, 12)])
def test_atom_permutations(
    molecule: Callable[[], tuple[np.ndarray, np.ndarray]], order: int
) -> None:
    """Benzene has the 12 of a hexagon; ethanol 3! (methyl) times 2! (methylene)."""
    pytest.importorskip("rdkit")
    R, Z = molecule()
    perms = atom_permutations(R, Z)
    assert perms.shape == (order, len(Z))
    np.testing.assert_array_equal(perms[0], np.arange(len(Z)))
    assert (Z[perms] == Z).all()
    group = {tuple(p) for p in perms.tolist()}
    assert len(group) == order
    assert all(tuple(p[q]) in group for p in perms for q in perms)
    bonded = np.linalg.norm(R[:, None] - R[None], axis=2) < 1.7
    for p in perms:
        np.testing.assert_array_equal(bonded[np.ix_(p, p)], bonded)
    with pytest.raises(ValueError, match="max_perms"):
        atom_permutations(R, Z, max_perms=order - 1)


def test_pair_permutations_relabel_the_descriptor() -> None:
    R = np.random.default_rng(0).normal(size=(6, 3)) * 2
    perms = np.array([np.arange(6), [3, 1, 0, 2, 5, 4], [5, 4, 3, 2, 1, 0]])
    X = invdist.generate(R)
    for p, pairs in zip(perms, pair_permutations(perms), strict=True):
        np.testing.assert_allclose(X[pairs], invdist.generate(R[p]), rtol=1e-14)
    assert pair_permutations([[0, 1], [1, 0]]).tolist() == [[0]]  # not the same row twice
    with pytest.raises(ValueError, match="permutations"):
        pair_permutations([[0, 0, 1]])
