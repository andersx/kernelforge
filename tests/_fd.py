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


def fd_jacobian_batched(
    f: Callable[[NDArray[np.float64]], ArrayLike], x: ArrayLike, eps: float
) -> NDArray[np.float64]:
    """Like :func:`fd_jacobian` with an 8th-order stencil, for errors near machine precision.

    *f* is called once with all displaced points, shape ``(8 x.size, *x.shape)``, and returns
    one value or array for each. *eps* is rounded to a power of two, so that the displaced
    coordinates are exact also far from the origin.
    """
    eps = 2.0 ** round(np.log2(eps))
    x = np.array(x, dtype=np.float64)
    steps = np.array([4, 3, 2, 1, -1, -2, -3, -4])
    weights = np.array([-1 / 280, 4 / 105, -1 / 5, 4 / 5, -4 / 5, 1 / 5, -4 / 105, 1 / 280])
    unit = np.eye(x.size).reshape(x.size, 1, *x.shape)
    points = x + eps * steps.reshape(-1, *[1] * x.ndim) * unit
    values = np.asarray(f(points.reshape(-1, *x.shape)), np.float64)
    return np.einsum("s,ks...->k...", weights, values.reshape(x.size, 8, *values.shape[1:])) / eps
