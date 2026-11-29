"""Central finite differences shared by the derivative tests."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
from numpy.typing import ArrayLike, NDArray


def fd_jacobian(
    f: Callable[[NDArray[np.float64]], ArrayLike], x: ArrayLike, eps: float = 1e-4
) -> NDArray[np.float64]:
    """d f(x) / d x by central differences, shape ``(x.size, *f(x).shape)``.

    Row ``k`` is the derivative with respect to ``x.ravel()[k]``; *f* receives an
    array shaped like *x*.
    """
    x = np.array(x, dtype=np.float64)
    rows = []
    for k in range(x.size):
        xp, xm = x.copy(), x.copy()
        xp.flat[k] += eps
        xm.flat[k] -= eps
        rows.append((np.asarray(f(xp), np.float64) - np.asarray(f(xm), np.float64)) / (2 * eps))
    return np.stack(rows)


def fd_mixed(
    f: Callable[[NDArray[np.float64], NDArray[np.float64]], ArrayLike],
    a: ArrayLike,
    b: ArrayLike,
    eps: float = 5e-3,
) -> NDArray[np.float64]:
    """d^2 f(a, b) / (da db) by central differences, shape ``(a.size, b.size, *f.shape)``."""
    b = np.array(b, dtype=np.float64)
    cols = []
    for k in range(b.size):
        bp, bm = b.copy(), b.copy()
        bp.flat[k] += eps
        bm.flat[k] -= eps
        cols.append(
            (
                fd_jacobian(lambda x, bp=bp: f(x, bp), a, eps)
                - fd_jacobian(lambda x, bm=bm: f(x, bm), a, eps)
            )
            / (2 * eps)
        )
    return np.stack(cols, axis=1)
