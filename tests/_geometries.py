"""Geometries where derivatives of distance-based descriptors are most likely to go wrong."""

from __future__ import annotations

import numpy as np


def _line(*x: float) -> np.ndarray:
    return np.array([[v, 0.0, 0.0] for v in x])


_ACETYLENE = _line(-1.66, -0.60, 0.60, 1.66)
_ANGLES = np.arange(6) * np.pi / 3
_RING = np.stack([np.cos(_ANGLES), np.sin(_ANGLES), np.zeros(6)], axis=1)
_WATER = np.array([[0.0, 0.0, 0.0], [0.96, 0.0, 0.0], [-0.24, 0.93, 0.0]])
_TETRAHEDRON = np.array([[1, 1, 1], [1, -1, -1], [-1, 1, -1], [-1, -1, 1]]) / np.sqrt(3)

#: Name -> (coordinates, one permutation of equivalent atoms).
HARD: dict[str, tuple[np.ndarray, list[int]]] = {
    "diatomic": (_line(0.0, 0.74), [1, 0]),
    "linear": (_line(-1.16, 0.0, 1.16), [2, 1, 0]),
    "linear, four atoms": (_ACETYLENE, [3, 2, 1, 0]),
    "almost linear": (
        _ACETYLENE + 1e-5 * np.array([[0, 0, 0], [0, 0, 0], [0, 0, 0], [0, 1, 0]]),
        [3, 2, 1, 0],
    ),
    "planar hexagon": (
        np.concatenate([1.39 * _RING, 2.48 * _RING]),
        [1, 2, 3, 4, 5, 0, 7, 8, 9, 10, 11, 6],
    ),
    "tetrahedral": (np.concatenate([np.zeros((1, 3)), 1.09 * _TETRAHEDRON]), [0, 2, 1, 3, 4]),
    "short bond": (np.array([[0.0, 0.0, 0.0], [0.3, 0.0, 0.0], [1.2, 0.8, 0.3]]), [0, 1, 2]),
    "distant atom": (np.concatenate([_WATER, [[100.0, 3.0, 2.0]]]), [0, 2, 1, 3]),
    "far from the origin": (_WATER + 1e4, [0, 2, 1]),
}
