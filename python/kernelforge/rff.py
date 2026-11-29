"""Random Fourier feature (RFF) approximations of the Gaussian kernel.

Global functions take molecule descriptors ``X`` (n, rep_size) and optional
Jacobians ``dX`` (n, n_coords, rep_size), with ``W`` (rep_size, D) and ``b`` (D,).

The ``*_elemental`` functions use per-element weights ``W`` (n_elements, rep_size, D),
``b`` (n_elements, D) on atom-centred descriptors ``X`` (n_mol, max_atoms, rep_size),
and take atomic numbers ``Z`` plus the ``elements`` list that defines the order of the
first axis of ``W`` / ``b`` — the same convention as the local kernels.

``*_gramian`` functions return the normal equations ``(A, rhs)`` of the least-squares
problem; ``*_rfp`` variants return ``A`` in RFP packed storage for
:func:`kernelforge.linalg.solve_cholesky_rfp`.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from numpy.typing import ArrayLike, NDArray

from kernelforge._ext import rff as _ext
from kernelforge._ext.rff import (
    features,
    full,
    full_gramian,
    full_gramian_rfp,
    gradient,
    gradient_gramian,
    gradient_gramian_rfp,
    gramian,
    gramian_rfp,
)

__all__ = [
    "element_indices",
    "features",
    "features_elemental",
    "full",
    "full_elemental",
    "full_gramian",
    "full_gramian_elemental",
    "full_gramian_elemental_rfp",
    "full_gramian_rfp",
    "gradient",
    "gradient_elemental",
    "gradient_gramian",
    "gradient_gramian_elemental",
    "gradient_gramian_elemental_rfp",
    "gradient_gramian_rfp",
    "gramian",
    "gramian_elemental",
    "gramian_elemental_rfp",
    "gramian_rfp",
]

F64 = NDArray[np.float64]
ZLike = Sequence[ArrayLike] | NDArray[np.int32]


def element_indices(
    Z: Sequence[ArrayLike] | NDArray[np.int32], elements: Sequence[int]
) -> list[NDArray[np.int32]]:
    """Map atomic numbers to 0-based positions in ``elements``, one array per molecule.

    ``Z`` is a list of per-molecule arrays or a zero-padded (n_mol, max_atoms) array.
    """
    lut = np.full(max(max(elements), 0) + 1, -1, dtype=np.int32)
    lut[np.asarray(elements, dtype=np.int64)] = np.arange(len(elements), dtype=np.int32)
    if isinstance(Z, np.ndarray) and Z.ndim == 2:
        rows = [z[z > 0] for z in Z]
    else:
        rows = [np.asarray(z) for z in Z]
    out = []
    for row in rows:
        z = np.asarray(row, dtype=np.int64)
        if z.size and (int(z.max()) >= lut.size or bool((lut[z] < 0).any())):
            missing = sorted(set(z.tolist()) - set(elements))
            msg = f"atomic numbers {missing} are not in elements={list(elements)}"
            raise ValueError(msg)
        out.append(np.ascontiguousarray(lut[z], dtype=np.int32))
    return out


def features_elemental(X: F64, Z: ZLike, W: F64, b: F64, *, elements: Sequence[int]) -> F64:
    """Per-element random Fourier features summed over atoms.

    Parameters
    ----------
    X : ndarray, shape (n_mol, max_atoms, rep_size)
        Atom-centred descriptors (padded).
    Z : list of (n_i,) int arrays, or (n_mol, max_atoms) array with 0 for padding
        Atomic numbers.
    W : ndarray, shape (n_elements, rep_size, D)
    b : ndarray, shape (n_elements, D)
        Per-element random weights; axis 0 follows ``elements``.
    elements : sequence of int
        Atomic numbers indexing the first axis of ``W`` / ``b``.

    Returns
    -------
    Phi : ndarray, shape (n_mol, D)
    """
    return _ext.features_elemental(X, element_indices(Z, elements), W, b)


def gradient_elemental(
    X: F64, dX: F64, Z: ZLike, W: F64, b: F64, *, elements: Sequence[int]
) -> F64:
    """Jacobian of the elemental features with respect to the coordinates.

    Parameters
    ----------
    X : ndarray, shape (n_mol, max_atoms, rep_size)
        Atom-centred descriptors (padded).
    dX : ndarray, shape (n_mol, max_atoms, rep_size, max_atoms, 3)
    Z : list of (n_i,) int arrays, or (n_mol, max_atoms) array with 0 for padding
        Atomic numbers.
    W : ndarray, shape (n_elements, rep_size, D)
    b : ndarray, shape (n_elements, D)
        Per-element random weights; axis 0 follows ``elements``.
    elements : sequence of int
        Atomic numbers indexing the first axis of ``W`` / ``b``.

    Returns
    -------
    G : ndarray, shape (D, 3 sum(n_atoms))
    """
    return _ext.gradient_elemental(X, dX, element_indices(Z, elements), W, b)


def full_elemental(X: F64, dX: F64, Z: ZLike, W: F64, b: F64, *, elements: Sequence[int]) -> F64:
    """Stacked elemental features and Jacobians.

    Parameters
    ----------
    X : ndarray, shape (n_mol, max_atoms, rep_size)
        Atom-centred descriptors (padded).
    dX : ndarray, shape (n_mol, max_atoms, rep_size, max_atoms, 3)
    Z : list of (n_i,) int arrays, or (n_mol, max_atoms) array with 0 for padding
        Atomic numbers.
    W : ndarray, shape (n_elements, rep_size, D)
    b : ndarray, shape (n_elements, D)
        Per-element random weights; axis 0 follows ``elements``.
    elements : sequence of int
        Atomic numbers indexing the first axis of ``W`` / ``b``.

    Returns
    -------
    Phi_full : ndarray, shape (n_mol + 3 sum(n_atoms), D)
    """
    return _ext.full_elemental(X, dX, element_indices(Z, elements), W, b)


def gramian_elemental(
    X: F64,
    Z: ZLike,
    W: F64,
    b: F64,
    Y: F64,
    *,
    elements: Sequence[int],
    chunk_size: int | None = None,
) -> tuple[F64, F64]:
    """Normal equations for energies.

    Parameters
    ----------
    X : ndarray, shape (n_mol, max_atoms, rep_size)
        Atom-centred descriptors (padded).
    Z : list of (n_i,) int arrays, or (n_mol, max_atoms) array with 0 for padding
        Atomic numbers.
    W : ndarray, shape (n_elements, rep_size, D)
    b : ndarray, shape (n_elements, D)
        Per-element random weights; axis 0 follows ``elements``.
    Y : ndarray, shape (n_mol,)
        Energies.
    elements : sequence of int
        Atomic numbers indexing the first axis of ``W`` / ``b``.
    chunk_size : int, optional
        Rows per GEMM chunk (default: library choice).

    Returns
    -------
    A : ndarray, shape (D, D)
    rhs : ndarray, shape (D,)
    """
    kw = {k: v for k, v in (("chunk_size", chunk_size),) if v is not None}
    return _ext.gramian_elemental(X, element_indices(Z, elements), W, b, Y, **kw)


def gradient_gramian_elemental(
    X: F64,
    dX: F64,
    Z: ZLike,
    W: F64,
    b: F64,
    dY: F64,
    *,
    elements: Sequence[int],
    chunk_size: int | None = None,
) -> tuple[F64, F64]:
    """Normal equations for gradient labels ``dY = dE/dR``.

    Parameters
    ----------
    X : ndarray, shape (n_mol, max_atoms, rep_size)
        Atom-centred descriptors (padded).
    dX : ndarray, shape (n_mol, max_atoms, rep_size, max_atoms, 3)
    Z : list of (n_i,) int arrays, or (n_mol, max_atoms) array with 0 for padding
        Atomic numbers.
    W : ndarray, shape (n_elements, rep_size, D)
    b : ndarray, shape (n_elements, D)
        Per-element random weights; axis 0 follows ``elements``.
    dY : ndarray, shape (3 sum(n_atoms),)
        Gradient labels dE/dR (flattened); for the energy model ``Phi . w``
        these are minus the forces.
    elements : sequence of int
        Atomic numbers indexing the first axis of ``W`` / ``b``.
    chunk_size : int, optional
        Rows per GEMM chunk (default: library choice).

    Returns
    -------
    A : ndarray, shape (D, D)
    rhs : ndarray, shape (D,)
    """
    kw = {k: v for k, v in (("chunk_size", chunk_size),) if v is not None}
    return _ext.gradient_gramian_elemental(X, dX, element_indices(Z, elements), W, b, dY, **kw)


def full_gramian_elemental(
    X: F64,
    dX: F64,
    Z: ZLike,
    W: F64,
    b: F64,
    Y: F64,
    dY: F64,
    *,
    elements: Sequence[int],
    energy_chunk: int | None = None,
    gradient_chunk: int | None = None,
) -> tuple[F64, F64]:
    """Normal equations for joint energy + force training.

    Parameters
    ----------
    X : ndarray, shape (n_mol, max_atoms, rep_size)
        Atom-centred descriptors (padded).
    dX : ndarray, shape (n_mol, max_atoms, rep_size, max_atoms, 3)
    Z : list of (n_i,) int arrays, or (n_mol, max_atoms) array with 0 for padding
        Atomic numbers.
    W : ndarray, shape (n_elements, rep_size, D)
    b : ndarray, shape (n_elements, D)
        Per-element random weights; axis 0 follows ``elements``.
    Y : ndarray, shape (n_mol,)
        Energies.
    dY : ndarray, shape (3 sum(n_atoms),)
        Gradient labels dE/dR (flattened); for the energy model ``Phi . w``
        these are minus the forces.
    elements : sequence of int
        Atomic numbers indexing the first axis of ``W`` / ``b``.
    energy_chunk : int, optional
        Rows per GEMM chunk (default: library choice).
    gradient_chunk : int, optional
        Rows per GEMM chunk (default: library choice).

    Returns
    -------
    A : ndarray, shape (D, D)
    rhs : ndarray, shape (D,)
    """
    kw = {
        k: v
        for k, v in (
            ("energy_chunk", energy_chunk),
            ("gradient_chunk", gradient_chunk),
        )
        if v is not None
    }
    return _ext.full_gramian_elemental(X, dX, element_indices(Z, elements), W, b, Y, dY, **kw)


def gramian_elemental_rfp(
    X: F64,
    Z: ZLike,
    W: F64,
    b: F64,
    Y: F64,
    *,
    elements: Sequence[int],
    chunk_size: int | None = None,
) -> tuple[F64, F64]:
    """Normal equations for energies, matrix in RFP storage.

    Parameters
    ----------
    X : ndarray, shape (n_mol, max_atoms, rep_size)
        Atom-centred descriptors (padded).
    Z : list of (n_i,) int arrays, or (n_mol, max_atoms) array with 0 for padding
        Atomic numbers.
    W : ndarray, shape (n_elements, rep_size, D)
    b : ndarray, shape (n_elements, D)
        Per-element random weights; axis 0 follows ``elements``.
    Y : ndarray, shape (n_mol,)
        Energies.
    elements : sequence of int
        Atomic numbers indexing the first axis of ``W`` / ``b``.
    chunk_size : int, optional
        Rows per GEMM chunk (default: library choice).

    Returns
    -------
    A_rfp : ndarray, shape (D (D + 1) / 2,)
    rhs : ndarray, shape (D,)
    """
    kw = {k: v for k, v in (("chunk_size", chunk_size),) if v is not None}
    return _ext.gramian_elemental_rfp(X, element_indices(Z, elements), W, b, Y, **kw)


def gradient_gramian_elemental_rfp(
    X: F64,
    dX: F64,
    Z: ZLike,
    W: F64,
    b: F64,
    dY: F64,
    *,
    elements: Sequence[int],
    chunk_size: int | None = None,
) -> tuple[F64, F64]:
    """Normal equations for gradient labels ``dY = dE/dR``, matrix in RFP storage.

    Parameters
    ----------
    X : ndarray, shape (n_mol, max_atoms, rep_size)
        Atom-centred descriptors (padded).
    dX : ndarray, shape (n_mol, max_atoms, rep_size, max_atoms, 3)
    Z : list of (n_i,) int arrays, or (n_mol, max_atoms) array with 0 for padding
        Atomic numbers.
    W : ndarray, shape (n_elements, rep_size, D)
    b : ndarray, shape (n_elements, D)
        Per-element random weights; axis 0 follows ``elements``.
    dY : ndarray, shape (3 sum(n_atoms),)
        Gradient labels dE/dR (flattened); for the energy model ``Phi . w``
        these are minus the forces.
    elements : sequence of int
        Atomic numbers indexing the first axis of ``W`` / ``b``.
    chunk_size : int, optional
        Rows per GEMM chunk (default: library choice).

    Returns
    -------
    A_rfp : ndarray, shape (D (D + 1) / 2,)
    rhs : ndarray, shape (D,)
    """
    kw = {k: v for k, v in (("chunk_size", chunk_size),) if v is not None}
    return _ext.gradient_gramian_elemental_rfp(X, dX, element_indices(Z, elements), W, b, dY, **kw)


def full_gramian_elemental_rfp(
    X: F64,
    dX: F64,
    Z: ZLike,
    W: F64,
    b: F64,
    Y: F64,
    dY: F64,
    *,
    elements: Sequence[int],
    energy_chunk: int | None = None,
    gradient_chunk: int | None = None,
) -> tuple[F64, F64]:
    """Normal equations for energy + force training, matrix in RFP storage.

    Parameters
    ----------
    X : ndarray, shape (n_mol, max_atoms, rep_size)
        Atom-centred descriptors (padded).
    dX : ndarray, shape (n_mol, max_atoms, rep_size, max_atoms, 3)
    Z : list of (n_i,) int arrays, or (n_mol, max_atoms) array with 0 for padding
        Atomic numbers.
    W : ndarray, shape (n_elements, rep_size, D)
    b : ndarray, shape (n_elements, D)
        Per-element random weights; axis 0 follows ``elements``.
    Y : ndarray, shape (n_mol,)
        Energies.
    dY : ndarray, shape (3 sum(n_atoms),)
        Gradient labels dE/dR (flattened); for the energy model ``Phi . w``
        these are minus the forces.
    elements : sequence of int
        Atomic numbers indexing the first axis of ``W`` / ``b``.
    energy_chunk : int, optional
        Rows per GEMM chunk (default: library choice).
    gradient_chunk : int, optional
        Rows per GEMM chunk (default: library choice).

    Returns
    -------
    A_rfp : ndarray, shape (D (D + 1) / 2,)
    rhs : ndarray, shape (D,)
    """
    kw = {
        k: v
        for k, v in (
            ("energy_chunk", energy_chunk),
            ("gradient_chunk", gradient_chunk),
        )
        if v is not None
    }
    return _ext.full_gramian_elemental_rfp(X, dX, element_indices(Z, elements), W, b, Y, dY, **kw)
