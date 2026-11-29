"""Gaussian kernels for atom-centred (local) descriptors.

A molecule-molecule kernel is the sum of atom-atom Gaussians over pairs of atoms with
the same atomic number. Each set is passed as ``X, [dX,] Z, N``:

* ``X`` (n, max_atoms, rep_size) padded descriptors (e.g. FCHL19),
* ``dX`` (n, max_atoms, rep_size, 3 max_atoms) descriptor Jacobians (derivative kernels),
* ``Z`` (n, max_atoms) int32 atomic numbers, 0 for padding,
* ``N`` (n,) int32 atom counts.

Set ``1`` gives the rows (queries) and set ``2`` the columns (training data); ``sigma``
is keyword-only. Forces are flattened over real atoms: ``3 * sum(N)`` entries.
"""

from kernelforge._ext.local_kernels import (
    compute_alpha_desc,
    kernel,
    kernel_full,
    kernel_full_matvec,
    kernel_full_symm,
    kernel_full_symm_rfp,
    kernel_hessian,
    kernel_hessian_matvec,
    kernel_hessian_symm,
    kernel_hessian_symm_rfp,
    kernel_jacobian,
    kernel_jacobian_t,
    kernel_jacobian_t_matvec,
    kernel_matvec,
    kernel_symm,
    kernel_symm_rfp,
)

__all__ = [
    "compute_alpha_desc",
    "kernel",
    "kernel_full",
    "kernel_full_matvec",
    "kernel_full_symm",
    "kernel_full_symm_rfp",
    "kernel_hessian",
    "kernel_hessian_matvec",
    "kernel_hessian_symm",
    "kernel_hessian_symm_rfp",
    "kernel_jacobian",
    "kernel_jacobian_t",
    "kernel_jacobian_t_matvec",
    "kernel_matvec",
    "kernel_symm",
    "kernel_symm_rfp",
]
