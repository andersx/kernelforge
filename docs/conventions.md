# KernelForge conventions

This document is the single source of truth for naming, argument order, array
layouts and error handling across the C++, CUDA and Python layers. New code must
follow it; reviews should point here instead of re-litigating style.

## Notation

| Symbol | Meaning | Type / shape |
|---|---|---|
| `R` | Cartesian coordinates (Å) | `(n_mol, max_atoms, 3)` padded, or a list of `(n_i, 3)` |
| `Z` | Atomic numbers (always atomic numbers, never element indices) | int32, `(n_mol, max_atoms)` padded with 0, or a list of `(n_i,)` |
| `N` | Atom count per molecule | int32 `(n_mol,)` |
| `n_atoms` | Atom count of a single molecule | `int` |
| `X` | Descriptors | global: `(n, rep_size)`; local: `(n_mol, max_atoms, rep_size)` |
| `dX` | Descriptor Jacobians dX/dR | global: `(n, n_coords, rep_size)`; local: `(n_mol, max_atoms, rep_size, max_atoms, 3)` |
| `D` | Derivative directions per molecule in packed (unpadded) inputs: `3 N`, or `3 N - 6` for projected forces | int32 `(n_mol,)` |
| `NN` | Neighbour count per atom (FCHL18 only) | int32 `(n_mol, max_atoms)` |
| `sigma` | Gaussian kernel width; kernels compute `exp(-‖x−y‖² / (2σ²))` | `float` |
| `l2` | Ridge / Tikhonov regularisation added to the diagonal | `float` |
| `alpha` | Regression weights in the kernel's own space | `(n,)` or `(n·n_coords,)` |
| `alpha_E`, `alpha_F` | Energy / force regression weights | `(n_mol,)`, `(3·ΣN,)` |
| `alpha_desc` | Force weights projected to descriptor space (`compute_alpha_desc`, from the flat force coefficients) | shape of `X` |
| `elements` | Sorted list of atomic numbers that defines the element channels | `list[int]` |

The pre-scaled exponent `-1/(2σ²)` is an implementation detail and is never part
of a public signature.

## Two-set functions

Functions that compare a *query* set with a *training/reference* set use suffix
`1` for the query (rows of the result) and `2` for the training set (columns).
Arguments are **grouped per set**, then hyperparameters:

```
kernel_jacobian(X1, dX1, Z1, N1, X2, Z2, N2, *, sigma)
```

* `X_q` / `X_t`, `coords_A` / `coords_B`, `*_train` / `*_test` are not used.
* Hyperparameters are **keyword-only** (after `*`).
* Symmetric functions (`*_symm`) take a single unsuffixed set: `X, dX, Z, N`.

## Function names

Inside a module the family is implied by the module path, so names are not
repeated: `kernelforge.kernels.local.kernel_hessian_matvec`, not
`kernel_gaussian_local_hessian_matvec`.

```
kernel[_jacobian | _jacobian_t | _hessian | _full][_symm][_rfp][_matvec]
```

| Name | Derivative | Result shape (global; local analogous) |
|---|---|---|
| `kernel` | none | `(n1, n2)` |
| `kernel_jacobian` | w.r.t. set **1** coordinates | `(n1·n_coords, n2)` |
| `kernel_jacobian_t` | w.r.t. set **2** coordinates | `(n1, n2·n_coords)` |
| `kernel_hessian` | w.r.t. both | `(n1·n_coords, n2·n_coords)` |
| `kernel_full` | energy + force blocks `[[K, J_t], [J, H]]` | `(n1(1+n_coords), n2(1+n_coords))` |
| `*_symm` | set 1 = set 2, only the needed triangle computed | square |
| `*_rfp` | symmetric result in RFP packed format | `(n(n+1)/2,)` |
| `*_matvec` | contracted with weights, never materialising the kernel | predictions |

Representations expose `generate(R, Z, *, …)` and `generate_with_gradients(R, Z, *, …)`.

### Signs

Every derivative kernel returns the **plain derivative of the kernel**, `+∂k/∂R`:
`kernel_jacobian`, `kernel_jacobian_t`, `kernel_hessian`, `kernel_gradient` (FCHL18),
their `_matvec` forms and the off-diagonal blocks of `kernel_full`, on CPU and CUDA,
for global, local and FCHL18 kernels alike. Physical forces are `F = -∂E/∂R`, so one
rule covers every training mode: **fit energies `E` and gradients `dY = -F`; the energy
rows give `E`, the derivative rows give `-F`.**

| Trained on (labels) | Energy | Forces |
|---|---|---|
| energies: `kernel_symm @ alpha = E` | `kernel(X, X_tr) @ alpha` | `-kernel_jacobian(X, dX, X_tr) @ alpha` |
| forces: `kernel_hessian_symm @ alpha = -F` | `kernel_jacobian_t(X, X_tr, dX_tr) @ alpha` + const | `-kernel_hessian(X, dX, X_tr, dX_tr) @ alpha` |
| both: `kernel_full_symm @ alpha = [E; -F]` | `(kernel_full(...) @ alpha)[:n]` | `-(kernel_full(...) @ alpha)[n:]` |

The same holds for random Fourier features, global and elemental, CPU and CUDA:
`gradient` / `gradient_elemental` and the gradient rows of `full` / `full_elemental` are
`+∂Φ/∂R`, so for `E = Φ·w` the forces are `-Gᵀw` in every training mode, and the Gramians
(`gradient_gramian*`, `full_gramian*`) take gradient labels `dY = ∂E/∂R = -F` (and a
`gradient_chunk` size), not forces. The CUDA `predict_force` / `predict_force_elemental` return the force itself,
`-∂(Φ·w)/∂R`. Every model is tested to predict `F = -∂E/∂R` exactly and to reproduce
its training labels (`tests/models/test_forces_are_energy_gradients.py`).

### Force or gradient?

"Force" in a name means the physical force `-∂E/∂R`: models' `fit(forces=...)` and
`predict`, `training_mode="force_only"`, CUDA `rff.predict_force*`. Kernel and RFF
functions work with derivatives (`+∂/∂R`): their derivative-row inputs and outputs are
named `dY` (RFF Gramian labels, matvec results), and `alpha_F` is just the block of
coefficients that multiplies the derivative rows.

### Layout of force vectors

Force coefficients and forces are flat vectors in the row order of `kernel_full`'s force
block: molecule by molecule, atom by atom, x/y/z — shape `(n D,)` for global kernels and
`(3 sum(N),)` for local and FCHL18. That holds for every `alpha` / `alpha_F` input
(`compute_alpha_desc`, `*_matvec`) and every force output (`kernel_hessian_matvec`,
`kernel_full_matvec`, models' `predict`), CPU and CUDA.

### Condition numbers

`linalg.condition_number` is the 1-norm condition number `‖A‖₁‖A⁻¹‖₁` (LAPACK estimate);
there is no other condition number in the API.

## RFP packed storage

All RFP producers and consumers (CPU and CUDA) use one layout:
**TRANSR = 'N', UPLO = 'U' in LAPACK (column-major) terms**, which is the
lower triangle of the row-major (NumPy) matrix. `linalg.full_to_rfp` /
`linalg.rfp_to_full` default to exactly this layout, so
`linalg.rfp_to_full(kernel_symm_rfp(X), n)` round-trips without arguments.

## Packed local descriptors

`representations.packing.pack_local` stores local descriptors without padding, molecule by
molecule: `X (sum(N), rep_size)` and `dX (sum(N D), rep_size)` ordered by atom, then derivative
direction. Directions are Cartesian (`D = 3 N`) or, with `U = internal_basis(R)`, the
`3 N - 6` internal ones. A kernel built from projected derivatives is `Bᵀ K B` with
`B = diag(I, U_1, U_2, …)`; labels are `Uᵀ dY` and weights map back with `alpha_F = U alpha`.
With `dX=None` only the descriptors are packed (`D = 0`), for models of energies alone.

`cuda.kernels.local` has FP64 kernels for this layout. `radial` selects, with `r = |x - y|`:

| `radial` | `k(r)` |
|---|---|
| `"gaussian"` | `exp(-r² / (2 sigma²))` |
| `"matern52"` | `(1 + s + s²/3) exp(-s)`, `s = √5 r / sigma` |
| `"rational_quadratic"` | `1 / (1 + r² / (2 sigma²))` |

`label_weights = (labels, matrix)` multiplies the kernel of two atoms by a weight that depends on
their labels, e.g. to couple chemically similar elements. The matrix must be symmetric and positive
semidefinite. Without it, atoms interact only if their labels are equal.

## Out-of-core training

`cuda.out_of_core.solve_packed` trains on packed descriptors when the kernel does not fit on the
GPU. `PackedBlocks` computes the kernel in blocks of whole molecules, and `TiledCholesky` factors it
block column by block column with the factor in host memory, `4 m²` bytes for `m` labels, or in a
file (`storage_dir`). Within blocks, rows are grouped by molecule (its energy, then its
derivatives); `solve_packed` takes labels and returns weights in the usual order `[E; dY]`.
`TiledCholesky` accepts any symmetric matrix given by a `block(i, j, out)` function. The
factorization uses emulated FP64 products where `cuda.linalg.oz_available()`, and native FP64
otherwise.

## sGDML kernel

`cuda.kernels.sgdml` follows the global-kernel conventions with the kernel summed over
permutations of the training descriptor. It is Gaussian by default; with `radial="matern52"`,
sGDML's own kernel, `sigma` is sGDML's `sig` and not a Gaussian width. `perms` are descriptor permutations `(n_perms, rep_size)` that form a group, with
`X[perms[q]] = generate(R[atom_perms[q]])` (`representations.symmetry`).

## dtypes and devices

* CPU: `float64` arrays and `int32` integer arrays, C-contiguous. Inputs are
  converted (`forcecast`) only for dtype, never silently for layout of outputs.
* CUDA: `torch.Tensor` on a single CUDA device (`kernel_full_symm_rfp_packed`
  streams its inputs from CPU tensors instead). Outputs are allocated with the
  input tensor's options (same device). Each function documents its precision.
  Non-contiguous inputs are rejected with a clear error.

## Errors

| Situation | Python exception | C++ |
|---|---|---|
| Invalid argument (shape, dtype, value range) | `ValueError` | `throw std::invalid_argument` / `TORCH_CHECK_VALUE` |
| Numerical failure (e.g. LAPACK `info > 0`) | `kernelforge.LinAlgError` (subclass of `RuntimeError`) | `throw kf::LinAlgError` |
| CUDA runtime / cuBLAS / cuSOLVER failure | `RuntimeError` | `KF_CUDA_CHECK` / `KF_CUBLAS_CHECK` (throw, never `abort()`) |

## C++

* Namespaces: `kf::<domain>` for CPU code, `kf::cuda::<domain>` for CUDA code.
* Names follow the public API: the core function behind `kernels.local.kernel_symm`
  is `kf::local::kernel_symm`, the CUDA one `kf::cuda::local::kernel_symm`
  (internal variants add a descriptive suffix: `kernel_hessian_symm_blocks`,
  `kernel_full_matvec_cached`). The binding wrapper that converts arrays/tensors is
  `py_<public name>` (`py_kernel_symm`), with internal linkage where it is only
  used in one file. No `_py` / `_cu` / `_cuda` / `kernel_gaussian_` names.
* Core sources (`src/core`, `src/cuda`) never include pybind11. Bindings never
  contain numerical kernels.
* Headers: `.hpp` (C++), `.cuh` (CUDA device code), `.h` only for the cuRFP C API.
  `#pragma once`. Includes are relative to `src/`: `#include "core/kernels/global_kernels.hpp"`.
* BLAS/LAPACK integers are `blas_int` (`int64_t` under ILP64).
* Ownership is RAII: aligned buffers, BLAS thread-count changes and CUDA
  allocations are scoped objects, never paired raw calls.
* Every compute binding releases the GIL.
* Formatting: clang-format (Google, 4-space indent, 100 columns) for `.cpp/.hpp/.cu/.cuh`.

## Python

* Docstrings: NumPy style everywhere (pybind docstrings, facades, models).
* Public modules declare `__all__`; private helpers start with `_` and are not
  imported across modules.
* Library code logs through `logging.getLogger("kernelforge")`; only `cli/` prints.
* Type annotations are required; `ty` is the type checker.
