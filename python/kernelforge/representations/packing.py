"""Unpadded local descriptors, with derivatives optionally projected on internal motions.

A molecule of ``n`` atoms has ``3 n`` Cartesian derivatives, but rigid translations and
rotations change neither the energy nor an invariant descriptor. :func:`internal_basis` returns
an orthonormal basis ``U (3 n, 3 n - 6)`` of the remaining directions. Training on the projected
gradients ``U.T @ dY`` gives the same model as training on ``dY`` at the same ``l2``, from a
smaller kernel; the weights are mapped back with ``alpha_F = U @ alpha_projected``.

:func:`pack_local` prepares the input of
:func:`kernelforge.cuda.kernels.local.kernel_full_symm_rfp_packed` and
:class:`kernelforge.cuda.kernels.local.PackedMatvec`; :func:`compute_alpha_desc` and
:func:`contract_gradients` apply the packed derivatives and their transpose.
"""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from typing import NamedTuple

import numpy as np
from numpy.typing import ArrayLike, NDArray

__all__ = [
    "PackedLocal",
    "compute_alpha_desc",
    "contract_gradients",
    "internal_basis",
    "pack_local",
]

#: Molecules whose second principal extent is below this fraction of the first are linear.
_LINEAR_TOL = 1e-6


class PackedLocal(NamedTuple):
    """Local descriptors of a set of molecules without padding."""

    X: NDArray[np.float64]  #: Descriptors, ``(sum(N), rep_size)``.
    #: Derivatives by molecule, atom, direction, ``(sum(N D), rep_size)``.
    dX: NDArray[np.float64]  # noqa: N815
    Z: NDArray[np.int32]  #: Atom labels, ``(sum(N),)``.
    N: NDArray[np.int32]  #: Atoms per molecule.
    D: NDArray[np.int32]  #: Derivative directions per molecule; 0 without derivatives.


def internal_basis(R: ArrayLike) -> NDArray[np.float64]:
    """Orthonormal basis of the motions that are neither translation nor rotation.

    Parameters
    ----------
    R : array_like, shape (n_atoms, 3)

    Returns
    -------
    U : ndarray, shape (3 n_atoms, 3 n_atoms - 6)
        Rows are ordered by atom, then x/y/z. The basis within the subspace is arbitrary.

    Raises
    ------
    ValueError
        If the molecule is linear or has fewer than three atoms (it does not have six rigid
        motions).
    """
    coords = np.asarray(R, dtype=np.float64)
    if coords.ndim != 2 or coords.shape[1] != 3:
        msg = f"R must have shape (n_atoms, 3), got {coords.shape}"
        raise ValueError(msg)
    n = len(coords)
    centred = coords - coords.mean(axis=0) if n else coords
    extents = np.linalg.svd(centred, compute_uv=False) if n >= 3 else np.zeros(2)
    if extents[1] <= _LINEAR_TOL * extents[0]:
        msg = "projected forces need non-linear molecules with at least three atoms"
        raise ValueError(msg)
    axes = np.eye(3)
    translations = np.tile(axes, (n, 1))
    rotations = np.stack([np.cross(axis, centred).ravel() for axis in axes], axis=1)
    q, _ = np.linalg.qr(np.hstack([translations, rotations]), mode="complete")
    return np.ascontiguousarray(q[:, 6:])


def pack_local(
    X: Sequence[NDArray[np.float64]],
    dX: Sequence[NDArray[np.float64]] | None,
    Z: Sequence[ArrayLike],
    U: Sequence[NDArray[np.float64]] | None = None,
) -> PackedLocal:
    """Concatenate per-molecule local descriptors and derivatives, optionally projected.

    Parameters
    ----------
    X : sequence of ndarray, shape (n_atoms, rep_size)
    dX : sequence of ndarray, shape (n_atoms, rep_size, 3 n_atoms) or (n_atoms, rep_size, n_atoms, 3)
        As returned by :func:`kernelforge.representations.fchl19.generate_with_gradients`. None
        packs the descriptors alone (``D = 0``), for models and predictions without forces.
    Z : sequence of array_like, shape (n_atoms,)
    U : sequence of ndarray, shape (3 n_atoms, D), optional
        Directions to differentiate along, e.g. from :func:`internal_basis`; the Cartesian
        axes if omitted.
    """  # noqa: E501
    n_mol = len(X)
    if n_mol == 0 or any(len(a) != n_mol for a in (dX, Z, U) if a is not None):
        msg = "X, dX, Z (and U) must hold the same, non-zero number of molecules"
        raise ValueError(msg)
    n_atoms = [len(x) for x in X]
    if dX is None:
        if U is not None:
            msg = "U needs the derivatives dX"
            raise ValueError(msg)
        return PackedLocal(
            X=np.concatenate(X).astype(np.float64, copy=False),
            dX=np.empty((0, X[0].shape[1])),
            Z=np.concatenate([np.asarray(z, dtype=np.int32) for z in Z]),
            N=np.array(n_atoms, dtype=np.int32),
            D=np.zeros(n_mol, dtype=np.int32),
        )
    n_dirs = [3 * n for n in n_atoms] if U is None else [u.shape[1] for u in U]
    rep_size = X[0].shape[1]
    n_rows = sum(n * d for n, d in zip(n_atoms, n_dirs, strict=True))
    out = np.empty((n_rows, rep_size), dtype=np.float64)
    row = 0
    for m, (n, d) in enumerate(zip(n_atoms, n_dirs, strict=True)):
        if X[m].shape != (n, rep_size) or dX[m].size != n * rep_size * 3 * n:
            msg = f"molecule {m}: X {X[m].shape} and dX {dX[m].shape} do not match"
            raise ValueError(msg)
        if U is not None and U[m].shape[0] != 3 * n:
            msg = f"molecule {m}: U has {U[m].shape[0]} rows, expected {3 * n}"
            raise ValueError(msg)
        jac = dX[m].reshape(n, rep_size, 3 * n)
        block = out[row : row + n * d].reshape(n, d, rep_size)
        block[:] = np.swapaxes(jac if U is None else jac @ U[m], 1, 2)
        row += n * d
    return PackedLocal(
        X=np.concatenate(X).astype(np.float64, copy=False),
        dX=out,
        Z=np.concatenate([np.asarray(z, dtype=np.int32) for z in Z]),
        N=np.array(n_atoms, dtype=np.int32),
        D=np.array(n_dirs, dtype=np.int32),
    )


def _blocks(packed: PackedLocal) -> Iterator[tuple[slice, slice, NDArray[np.float64]]]:
    """Per molecule: atom range, direction range and derivatives ``(n_atoms, D, rep_size)``."""
    atom = direction = row = 0
    for n, d in zip(packed.N.tolist(), packed.D.tolist(), strict=True):
        block = packed.dX[row : row + n * d].reshape(n, d, packed.dX.shape[1])
        yield slice(atom, atom + n), slice(direction, direction + d), block
        atom, direction, row = atom + n, direction + d, row + n * d


def compute_alpha_desc(packed: PackedLocal, alpha_F: NDArray[np.float64]) -> NDArray[np.float64]:
    """Force weights in descriptor space, ``(sum(N), rep_size)``.

    ``alpha_F (sum(D),)`` are the weights of the derivative rows for the directions in
    ``packed``: projected derivatives take the projected weights as they are.
    """
    if alpha_F.shape != (int(packed.D.sum()),):
        msg = f"alpha_F must have shape ({int(packed.D.sum())},), got {alpha_F.shape}"
        raise ValueError(msg)
    out = np.empty_like(packed.X)
    for atoms, directions, jac in _blocks(packed):
        out[atoms] = alpha_F[directions] @ jac
    return out


def contract_gradients(packed: PackedLocal, dE_dX: NDArray[np.float64]) -> NDArray[np.float64]:
    """Chain rule: gradients along the packed directions, ``(sum(D),)``.

    ``dE_dX (sum(N), rep_size)`` are the derivatives of the energies with respect to the
    descriptors.
    """
    if dE_dX.shape != packed.X.shape:
        msg = f"dE_dX must have shape {packed.X.shape}, got {dE_dX.shape}"
        raise ValueError(msg)
    out = np.empty(int(packed.D.sum()), dtype=np.float64)
    for atoms, directions, jac in _blocks(packed):
        out[directions] = (jac @ dE_dX[atoms][:, :, None]).sum(axis=0)[:, 0]
    return out
