"""Input normalisation shared by the representation facades."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from numpy.typing import ArrayLike, NDArray


def as_molecule_lists(
    R: Sequence[ArrayLike] | NDArray[np.float64], Z: Sequence[ArrayLike] | NDArray[np.int32]
) -> tuple[list[NDArray[np.float64]], list[NDArray[np.int32]]]:
    """Return per-molecule ``(n_i, 3)`` coordinates and ``(n_i,)`` atomic numbers.

    Accepts either lists of per-molecule arrays or zero-padded arrays
    ``R (n_mol, max_atoms, 3)`` / ``Z (n_mol, max_atoms)`` (padding has ``Z == 0``).
    """
    if isinstance(Z, np.ndarray) and Z.ndim == 2:
        R_arr = np.asarray(R, dtype=np.float64)
        if R_arr.shape[:2] != Z.shape or R_arr.shape[2] != 3:
            msg = (
                f"R shape {R_arr.shape} does not match Z shape {Z.shape} "
                "(expected (n_mol, max_atoms, 3))"
            )
            raise ValueError(msg)
        n = (Z > 0).sum(axis=1)
        return (
            [np.ascontiguousarray(R_arr[i, : n[i]]) for i in range(len(n))],
            [np.ascontiguousarray(Z[i, : n[i]], dtype=np.int32) for i in range(len(n))],
        )
    R_list = [np.asarray(r, dtype=np.float64) for r in R]
    Z_list = [np.asarray(z, dtype=np.int32) for z in Z]
    if len(R_list) != len(Z_list):
        msg = f"R has {len(R_list)} molecules but Z has {len(Z_list)}"
        raise ValueError(msg)
    return R_list, Z_list
