"""Tests for the FCHL18 representation layout (kernelforge.representations.fchl18).

The FCHL18 kernels rely on this layout: per atom, a (5, max_size) block of neighbour
distances, nuclear charges and displacement vectors, sorted by distance with the atom
itself first and 1e100 padding after the n_neighbors real entries.
"""

import numpy as np
import pytest

from kernelforge.representations import fchl18 as repr_mod

# Toy molecules (H2O-like, CH4-like)


def _water_like(seed=0):
    rng = np.random.default_rng(seed)
    coords = np.array(
        [
            [0.0, 0.0, 0.0],  # O
            [0.96, 0.0, 0.0],  # H
            [-0.24, 0.93, 0.0],  # H
        ],
        dtype=np.float64,
    )
    coords += rng.standard_normal((3, 3)) * 0.05
    Z = np.array([8, 1, 1], dtype=np.int32)
    return coords, Z


def _methane_like(seed=0):
    rng = np.random.default_rng(seed)
    coords = np.array(
        [
            [0.0, 0.0, 0.0],
            [0.63, 0.63, 0.63],
            [-0.63, -0.63, 0.63],
            [-0.63, 0.63, -0.63],
            [0.63, -0.63, -0.63],
        ],
        dtype=np.float64,
    )
    coords += rng.standard_normal((5, 3)) * 0.05
    Z = np.array([6, 1, 1, 1, 1], dtype=np.int32)
    return coords, Z


def test_repr_self_at_index_0():
    """For every real atom, the first neighbour (index 0) is the atom itself:
    distance=0, same Z, displacement=(0,0,0)."""
    coords, Z = _water_like()
    x, n, _nn = repr_mod.generate([coords], [Z], max_size=10, cut_distance=8.0)
    na = int(n[0])
    for i in range(na):
        assert x[0, i, 0, 0] == pytest.approx(0.0, abs=1e-12)  # self-distance
        assert int(x[0, i, 1, 0]) == int(Z[i])  # self-Z
        assert x[0, i, 2, 0] == pytest.approx(0.0, abs=1e-12)  # dx
        assert x[0, i, 3, 0] == pytest.approx(0.0, abs=1e-12)  # dy
        assert x[0, i, 4, 0] == pytest.approx(0.0, abs=1e-12)  # dz


def test_repr_distances_sorted():
    """Neighbours must be sorted by increasing distance for each atom."""
    coords, Z = _methane_like()
    x, n, nn = repr_mod.generate([coords], [Z], max_size=10, cut_distance=8.0)
    na = int(n[0])
    for i in range(na):
        nn_i = int(nn[0, i])
        dists = x[0, i, 0, :nn_i]
        assert np.all(dists[:-1] <= dists[1:]), f"distances not sorted for atom {i}"


def test_repr_translation_invariance():
    """Shifting all atoms by the same vector must not change the representation."""
    coords, Z = _water_like(seed=7)
    shift = np.array([3.14, -2.72, 1.41])

    x1, n1, nn1 = repr_mod.generate([coords], [Z], max_size=10, cut_distance=6.0)
    x2, _n2, _nn2 = repr_mod.generate([coords + shift], [Z], max_size=10, cut_distance=6.0)

    # Distances (channel 0) must be identical
    np.testing.assert_allclose(x1[0, :, 0, :], x2[0, :, 0, :], atol=1e-10)
    # Nuclear charges (channel 1) identical
    np.testing.assert_allclose(x1[0, :, 1, :], x2[0, :, 1, :], atol=1e-10)
    # Displacements may differ by the shift but the norms (== distances) are the same
    for i in range(int(n1[0])):
        for k in range(int(nn1[0, i])):
            d1 = np.linalg.norm(x1[0, i, 2:5, k])
            d2 = np.linalg.norm(x2[0, i, 2:5, k])
            assert abs(d1 - d2) < 1e-10


def test_repr_nn_consistency_and_padding():
    """n_neighbors[a, i] slots hold finite distances, the rest (and padded atoms) 1e100."""
    mols = [_water_like(), _methane_like()]
    coords_list = [c for c, _ in mols]
    z_list = [z for _, z in mols]
    x, n, nn = repr_mod.generate(coords_list, z_list, max_size=10, cut_distance=8.0)
    for a in range(len(mols)):
        for i in range(int(n[a])):
            nn_i = int(nn[a, i])
            assert np.all(x[a, i, 0, :nn_i] < 1e99), f"mol {a} atom {i}: non-finite distance"
            assert np.all(x[a, i, 0, nn_i:] > 1e99), f"mol {a} atom {i}: missing padding"
        for i in range(int(n[a]), 10):  # slots beyond n_atoms
            assert x[a, i, 0, 0] == pytest.approx(1e100)
