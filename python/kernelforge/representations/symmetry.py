"""Permutation symmetries of a molecule from its bond graph.

Relabelling identical atoms does not change the energy. :func:`atom_permutations` finds the
relabellings that also keep the bonds (the automorphisms of the molecular graph) with RDKit, and
:func:`pair_permutations` turns them into permutations of the inverse-distance descriptor for the
symmetrised kernels in :mod:`kernelforge.cuda.kernels.sgdml`.

RDKit is optional: ``pip install 'kernelforge[symmetry]'``.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike, NDArray

__all__ = ["atom_permutations", "pair_permutations"]


def atom_permutations(R: ArrayLike, Z: ArrayLike, *, max_perms: int = 1000) -> NDArray[np.int64]:
    """Permutations of identical atoms that preserve the bonds.

    Bonds are perceived from interatomic distances and bond orders are ignored, so the two
    Kekule structures of benzene, for example, are equivalent. Permutations need not be
    rotations: exchanging two hydrogens of a methyl group is included.

    Parameters
    ----------
    R : array_like, shape (n_atoms, 3)
        One geometry (Angstrom) with its usual bonds, e.g. a relaxed or typical structure.
    Z : array_like, shape (n_atoms,)
        Atomic numbers.
    max_perms : int, default 1000
        Largest group accepted.

    Returns
    -------
    perms : ndarray, shape (n_perms, n_atoms)
        A group, the identity first. ``R[perms[q]]`` is the relabelled geometry.

    Raises
    ------
    ValueError
        If the shapes do not match or there are more than ``max_perms`` permutations.
    """
    try:
        from rdkit import Chem
        from rdkit.Chem import rdDetermineBonds
    except ImportError as err:
        msg = "atom_permutations needs RDKit: pip install 'kernelforge[symmetry]'"
        raise ImportError(msg) from err

    coords, numbers = np.asarray(R, dtype=np.float64), np.asarray(Z)
    n = len(numbers)
    if numbers.ndim != 1 or coords.shape != (n, 3) or n == 0:
        msg = (
            f"R must have shape (n_atoms, 3) and Z (n_atoms,), got {coords.shape}, {numbers.shape}"
        )
        raise ValueError(msg)
    mol = Chem.RWMol()
    conformer = Chem.Conformer(n)
    for i, (number, xyz) in enumerate(zip(numbers.tolist(), coords.tolist(), strict=True)):
        atom = Chem.Atom(number)
        atom.SetNoImplicit(True)
        mol.AddAtom(atom)
        conformer.SetAtomPosition(i, xyz)
    mol.AddConformer(conformer)
    rdDetermineBonds.DetermineConnectivity(mol)
    matches = mol.GetSubstructMatches(mol, uniquify=False, maxMatches=max_perms + 1)
    if len(matches) > max_perms:
        msg = f"more than max_perms={max_perms} permutations"
        raise ValueError(msg)
    return np.array(sorted(matches), dtype=np.int64)  # the identity sorts first


def pair_permutations(perms: ArrayLike) -> NDArray[np.int64]:
    """Descriptor permutations that correspond to atom permutations.

    Parameters
    ----------
    perms : array_like, shape (n_perms, n_atoms)

    Returns
    -------
    pairs : ndarray, shape (n_perms, n_atoms (n_atoms - 1) / 2)
        ``generate(R)[pairs[q]]`` equals ``generate(R[perms[q]])`` for
        :func:`kernelforge.representations.invdist.generate`.
        Two atoms have a single pair and always give one row.
    """
    p = np.asarray(perms, dtype=np.int64)
    if p.ndim != 2 or not (np.sort(p, axis=1) == np.arange(p.shape[1])).all():
        msg = "perms must have shape (n_perms, n_atoms) and hold permutations"
        raise ValueError(msg)
    n = p.shape[1]
    i, j = np.triu_indices(n, 1)  # the pair order of invdist
    index = np.zeros((n, n), dtype=np.int64)
    index[i, j] = index[j, i] = np.arange(len(i))
    pairs = index[p[:, i], p[:, j]]
    return pairs[:1] if n == 2 else pairs  # swapping two atoms leaves their only pair alone
