"""Inverse-distance descriptors ``x_k = 1 / r_ij`` (strict upper triangle, i < j).

Used with the global kernels (:mod:`kernelforge.kernels.global_`); all molecules
must have the same number of atoms. ``generate_with_gradients`` returns ``dX`` in
the ``(n_mol, 3 n_atoms, M)`` layout the global derivative kernels expect.
"""

from kernelforge._ext.invdist_repr import generate, generate_with_gradients, n_pairs, pair_index

__all__ = ["generate", "generate_with_gradients", "n_pairs", "pair_index"]
