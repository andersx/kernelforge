"""FCHL18 representations (sorted neighbour lists), used with the FCHL18 kernels."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from numpy.typing import ArrayLike, NDArray

from kernelforge._ext import fchl18_repr as _ext
from kernelforge.representations._common import as_molecule_lists

__all__ = ["generate"]


def generate(
    R: Sequence[ArrayLike] | NDArray[np.float64],
    Z: Sequence[ArrayLike] | NDArray[np.int32],
    *,
    max_size: int | None = None,
    cut_distance: float = 5.0,
) -> tuple[NDArray[np.float64], NDArray[np.int32], NDArray[np.int32]]:
    """FCHL18 representations for a batch of molecules.

    Parameters
    ----------
    R : list of (n_i, 3) arrays, or array (n_mol, max_atoms, 3) zero-padded
        Cartesian coordinates (Angstrom).
    Z : list of (n_i,) int arrays, or array (n_mol, max_atoms) with 0 for padding
        Atomic numbers.
    max_size : int, optional
        Padding dimension of the output; defaults to the largest molecule.
    cut_distance : float, default 5.0
        Neighbour cutoff radius (Angstrom).

    Returns
    -------
    X : ndarray, shape (n_mol, max_size, 5, max_size)
    N : ndarray, shape (n_mol,), int32
        Atoms per molecule.
    NN : ndarray, shape (n_mol, max_size), int32
        Neighbours (within ``cut_distance``, including self) per atom.
    """
    R_list, Z_list = as_molecule_lists(R, Z)
    return _ext.generate(R_list, Z_list, max_size=max_size, cut_distance=cut_distance)
