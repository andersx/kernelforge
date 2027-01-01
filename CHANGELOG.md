# Changelog

All notable changes to this project are documented here
(format: [Keep a Changelog](https://keepachangelog.com/en/1.1.0/)).

## Unreleased

### Added

- `kernelforge.cuda.out_of_core`: kernel regression with training kernels larger than GPU memory.
  `solve_packed` trains on packed local descriptors (energies, or energies and forces) with separate
  regularisation of the energies; `TiledCholesky` factors any matrix given block by block.
  The factor is kept in host memory, or in a file with `storage_dir`.
- `kernelforge.cuda.kernels.local.PackedBlocks`: the packed FP64 kernel one block at a time.
- The packed FP64 kernel and `PackedMatvec` support energies without forces, Matern-5/2 and
  rational-quadratic radial functions (`radial`), and coupling between different atom labels
  (`label_weights`). `PackedMatvec` streams training sets that do not fit on the GPU.
- `radial="rational_quadratic"` for the sGDML-type kernels.

## 2.0.1 — 2026-11-30

### Fixed

- The 2.0.0 release published the CUDA companion as `kernelforge-cuda` 2.0.1.dev0, so
  `pip install 'kernelforge[cuda]==2.0.0'` could not resolve (it requires
  `kernelforge-cuda==2.0.0`). The torch pin dirtied the source tree before the build, and
  setuptools-scm then reported the next dev version. The companion's version is now fixed
  from the clean checkout, and the publish job refuses to upload unless every file carries
  the release tag's version.

## 2.0.0 — 2026-11-29

A clean-break release: one naming and calling convention across CPU and GPU
(`docs/conventions.md`), a package layout by domain, and fixes for bugs found
while recording golden outputs of every v1 function. There are **no
compatibility aliases**; the migration table below lists every v1 function and
its replacement (it is generated from the golden-test mapping by
`tools/gen_migration_table.py`, so every row is verified against v1 output).

### Changed (breaking)

- **Package layout.** Compiled modules are private (`kernelforge._ext.*`). Public
  modules: `kernelforge.kernels.{global_,local,fchl18}`,
  `kernelforge.representations.{fchl18,fchl19,invdist}`, `kernelforge.rff`
  (was `kitchen_sinks`), `kernelforge.linalg` (was `kernelmath`), and the GPU
  mirror `kernelforge.cuda.*` with the same function names.
  `kernelforge.datasets`, `kernelforge.ase`, `kernelforge.cli` are new.
- **Names.** `kernel[_jacobian|_jacobian_t|_hessian|_full][_symm][_rfp][_matvec]`
  inside the module namespace (`kernel_gaussian_*` → `kernel_*`,
  `kernel_gaussian_rect` → `kernel`); representations expose `generate` /
  `generate_with_gradients`; RFF functions drop the `rff_` prefix and `_symm`.
- **Arguments.** Grouped per set (`X1, dX1, Z1, N1, X2, ...`); hyperparameters
  keyword-only; `Q`/`nuclear_z` → `Z` (atomic numbers), `coords` → `R`,
  `X_q`/`X_t` → `X1`/`X2`, `regularize` → `l2`, `alpha_desc_F` → `alpha_desc`.
- **`jacobian` / `jacobian_t`** mean the derivative on set 1 / set 2 everywhere
  (local kernels had them swapped; CUDA FCHL18 `jacobian_t` was the transpose).
- **RFP** storage is LAPACK `TRANSR='N', UPLO='U'` on CPU and GPU (CUDA used
  `'L'`); `full_to_rfp` / `rfp_to_full` take explicit LAPACK flags.
- **fchl19v2 merged into fchl19.** The basis options are keyword arguments of
  `representations.fchl19.generate`; the defaults reproduce v1 FCHL19 exactly.
- **Errors.** Invalid input raises `ValueError` (CPU and CUDA); numerical
  failure raises `kernelforge.LinAlgError` (a `RuntimeError`). CUDA errors raise
  instead of aborting the interpreter.
- **Model files.** `save()` writes format 2 (no pickled objects; loaded with
  `allow_pickle=False`, constructor parameters stored as JSON). v1 model files
  are refused; re-train and save with 2.0. `kernelforge.models.load_model(path)`
  loads any model.
- **CUDA FCHL18** three-body weight mode is a per-call keyword
  (`three_body_weight_mode=`) instead of the global
  `set_three_body_weight_mode`.
- `kernelforge-cuda` requires the torch minor version it was built against and
  must match the `kernelforge` version (checked at import). Published
  `kernelforge` wheels pin `kernelforge[cuda]` to exactly the companion released
  from the same tag (`packaging/pin_cuda_extra.py`, applied in `release.yml`);
  the source tree stays unpinned so `uv lock` resolves.
- Model files moved: `models/krr.py` → `local_krr.py`, `models/rff.py` →
  `local_rff.py` (class names unchanged). `kernelforge.cli`'s dataset loaders
  moved to `kernelforge.datasets`.
- **`kernelcli`.** Hyperparameter flags default to the chosen model's own
  defaults (previously `--sigma 20 --l2 1e-8` for every model); a flag the
  chosen model does not take is an error instead of being ignored. `--solver`
  is split into `--krr-solver {cholesky,eigh,cg}` and
  `--rff-solver {cholesky,svd,qr,gels,svdr}`.
- **Derivative signs.** `kernels.local.kernel_jacobian` returns `+∂k/∂R1` like every
  other derivative kernel (v1's local `kernel_gaussian_jacobian_t` returned
  `-∂k/∂R1`), and `kernelforge.cuda.kernels.global_.kernel_full_matvec` returns the
  `kernel_full` product like the CPU function (v1 CUDA returned its negative
  forces). The elemental RFF gradients (`rff.gradient_elemental` and the gradient
  rows / right-hand sides of `full_elemental` and the elemental Gramians, CPU and CUDA)
  return `+∂Φ/∂R` like the global ones (v1: `-∂Φ/∂R`). The RFF Gramians
  (`gradient_gramian*`, `full_gramian*`, CPU and CUDA) name their labels `dY` (v1: `F`)
  and their chunk size `gradient_chunk` (v1: `force_chunk`): they are gradient labels
  `∂E/∂R = -F` for an energy model `Φ·w`, not forces. CUDA `rff.predict_force` returns
  the force `-∂(Φ·w)/∂R` like `predict_force_elemental` (v1: `+∂(Φ·w)/∂R`). The RFF
  Gramians return `(A, rhs)` / `(A_rfp, rhs)`. See the *Signs* section of
  `docs/conventions.md`.
- **One sign rule for every model.** All models fit energies `E` and gradients
  `dY = -F`, so the energy is `Kα` / `Φ·w` and the forces are minus the derivative
  rows in every training mode. Force-only KRR models previously fitted
  `kernel_hessian_symm @ α = F` (their `α` changes sign; predictions are unchanged).
  The examples and notebooks follow the same rule.
- **Flat force vectors everywhere.** The global matvecs take and return flat vectors
  like the local and FCHL18 ones: `kernels.global_.compute_alpha_desc(dX, alpha_F)` takes
  `alpha_F` of shape `(n D,)` (v1: `alpha`, `(n, D)`; the CPU local function also renames
  `alpha` → `alpha_F`, as the CUDA one already called it), and `kernel_hessian_matvec` /
  `kernel_full_matvec` (CPU and CUDA) return the derivative rows flat, `(n1 D,)` (v1: `(n1, D)`).
  `CudaGlobalKRRModel` energy+force predictions are flat like every other model's
  (v1: `(n, D)`).
- **`kernelbench`.** Benchmark names follow the 2.0 function names
  (`global_kernel_gaussian_symm` → `global_kernel_symm`, `rff_gramian_symm_rfp`
  → `rff_gramian_rfp`, …). Local Jacobian benchmarks are named after the 2.0
  function they call (v1 `local_kernel_gaussian_jacobian` is now
  `local_kernel_jacobian_t`).

### Added

- `kernelforge.datasets`: checksummed, atomic downloads (`$KERNELFORGE_DATA_DIR`),
  `Dataset` splits for rMD17, QM7b, QM9 and the bundled `small_mols_mini`.
- `BaseModel.supports_forces`, `get_params()`, `ModelScore.from_predictions`,
  `models.registry`; `kernelmd` loads CPU models too.
- Library logging via `logging.getLogger("kernelforge")`; `-v/--verbose` on the CLIs.
- CUDA models take `device=` (`"cuda"`, `"cuda:<i>"` or a `torch.device`), saved
  with the model; `load(path, **overrides)` / `load_model(path, **overrides)`
  replace saved parameters, e.g. `device="cuda:0"`. `kernelcli` / `kernelmd`
  gain `--device`.
- `CudaLocalKRRModel` / `CudaLocalRFFModel` validate `solver`, `preprocessing`,
  `gels_variant` and the tolerance / rank arguments at construction
  (`ValueError`); the choices are the `Literal` aliases `KRRSolver`,
  `Preprocessing`, `RFFSolver`, `GelsVariant`.
- `kernelforge.cuda.is_available()` / `require_cuda()`.
- `kernelforge.kernels.fchl18.DEFAULT_PARAMS`: the read-only keyword defaults
  shared by every FCHL18 kernel (CPU and CUDA), checked against the bindings.
- Test suite reorganised and cut from ~1600 to ~880 tests (shape-only, duplicate and
  per-model copies of generic tests removed; one independent check per function kept;
  validation tests per module; CUDA-vs-CPU and ASE tests now run in CI on bundled data).
  The full suite, slow and integration tests included, runs in under a minute.
- `examples/notebooks/`: six notebooks rewritten for the 2.0 API (the seven old
  ones imported modules removed before 1.0), loading data through
  `kernelforge.datasets`; a `notebooks` extra and `make test-notebooks` run them.
- CUDA kernels and representations can be captured in `torch.cuda.graph`
  (tested for global kernels, the full matvec, invdist and FCHL19).

### Fixed (bugs present in 1.2.0)

- `kernelmath.full_to_rfp` default layout did not match `rfp_to_full`.
- `CudaLocalRFFModel` force / energy+force training crashed for molecules of
  different sizes.
- `CudaLocalRFFModel.save` dropped `svdr_rank`, `svdr_p`, `svdr_niters`.
- Energy-only models refused to score forces and could not drive the ASE
  calculator although they predict forces.
- Default `elements` list was shared between model instances.
- `kernelbench` RFF gradient/full Gramian benchmarks crashed (wrong axis).
- CUDA `curfp` RFP Cholesky did not support `UPLO='U'`; a dead
  `fill_rfp_diag_kernel` had a wrong index formula.
- CUDA FCHL18 model left the extension's global weight mode changed.
- `LocalKRRModel` / `LocalRFFModel` computed and stored training-set FCHL19
  gradients in `energy_only` mode, which never uses them (QM7b, 5000 molecules:
  >24 GB peak → 4 GB; smaller model files).
- `kernelcli --solver eigh --cuda --regressor rff` silently used Cholesky.
- `kernels.fchl18.kernel_hessian` aborted the Python process on invalid input (e.g.
  `sigma <= 0`): the error was thrown inside an OpenMP loop. It now raises `ValueError`.
- `kernels.local.compute_alpha_desc` did not check the length of `alpha` and read past
  the buffer when it was too short; it now raises `ValueError`.
- `linalg.condition_number` returned the infinity-norm condition number; it now returns
  the documented 1-norm one.
- `linalg.condition_number` of an exactly singular matrix returned a meaningless value
  below 1 on macOS (`3e-5` for `diag(1, 0, 2)`): the LAPACK wrappers were compiled with
  `-ffast-math`, which let clang drop the `inf` / NaN handling. They are now compiled
  without it, and a failed estimate returns `inf`.
- `kernelforge-cuda` 1.2.0 wheels were compiled against torch 2.15 but accepted any
  `torch>=2.2` (CI installed torch 2.14 next to an isolated build that fetched 2.15).
  2.0.0 builds against the torch it pins, and the release workflow checks the two match.
- Models predicted the wrong sign for their indirectly learned quantity:
  forces of energy-only `GlobalKRRModel` / `CudaGlobalKRRModel`, and energies of
  force-only `GlobalRFFModel`, `CudaGlobalRFFModel`, `FCHL18KRRModel` and
  `CudaFCHL18KRRModel`. `CudaGlobalRFFModel` energy+force energies were negated.
  Energy-only `CudaLocalKRRModel` / `CudaLocalRFFModel` returned zero forces. MD with
  any of these was wrong. Every model now predicts `F = -∂E/∂R` in every mode
  (tested by finite differences), and `CudaGlobalRFFModel` predicts forces after
  energy-only training too. The example scripts had the same sign errors.
- `GlobalRFFModel` / `CudaGlobalRFFModel` energy+force training fitted the energies
  and `+F` in one system, so the energy rows fought the force rows (MD17 ethanol, 300
  training structures: test energy MAE 0.76 → 0.62 kcal/mol). They now fit
  `[E; -F]` like the KRR models; `examples/rff/global_energy_and_force.py` had the same
  bug, `examples/rff/global_force_only.py` predicted negated energies, and
  `examples/rff/global_energy_only.py` negated forces and fitted raw (uncentred)
  energies. A new test checks that every model reproduces its training labels.
- CI downloaded MD17 in unmarked tests; 84 tests silently skipped when data was
  not cached.

### Performance

- CUDA kernels run on torch's current stream and allocate scratch through the
  caching allocator; per-stage timing synchronises only at DEBUG log level.
- FCHL19 gradients avoid copy loops (≈7× faster).

### Migration table





#### `kernelforge.cuda_fchl18_kernel`

| v1 | v2 (`kernelforge.` …) | Argument changes / notes |
|---|---|---|
| `kernel_gaussian_full_matvec` | `cuda.kernels.fchl18.kernel_full_matvec` | `coords1` → `R1`; `coords2` → `R2` |
| `kernel_gaussian_full_symm_rfp` | `cuda.kernels.fchl18.kernel_full_symm_rfp` | `coords` → `R` |
| `kernel_gaussian_full_symm` | `cuda.kernels.fchl18.kernel_full_symm` | `coords` → `R` |
| `kernel_gaussian_full` | `cuda.kernels.fchl18.kernel_full` | `coords1` → `R1`; `coords2` → `R2` |
| `kernel_gaussian_gradient` | `cuda.kernels.fchl18.kernel_gradient` | `coords1` → `R1`; `coords2` → `R2` |
| `kernel_gaussian_hessian_matvec` | `cuda.kernels.fchl18.kernel_hessian_matvec` | `coords1` → `R1`; `coords2` → `R2` |
| `kernel_gaussian_hessian_symm_rfp` | `cuda.kernels.fchl18.kernel_hessian_symm_rfp` | `coords` → `R` |
| `kernel_gaussian_hessian_symm` | `cuda.kernels.fchl18.kernel_hessian_symm` | `coords` → `R` |
| `kernel_gaussian_hessian` | `cuda.kernels.fchl18.kernel_hessian` | `coords1` → `R1`; `coords2` → `R2` |
| `kernel_gaussian_jacobian_t_matvec` | `cuda.kernels.fchl18.kernel_jacobian_t_matvec` | `X_test` → `X1`; `N_test` → `N1`; `NN_test` → `NN1`; `X_train` → `X2`; `N_train` → `N2`; `NN_train` → `NN2`; `coords_train` → `R2`; `Z_train` → `Z2` |
| `kernel_gaussian_jacobian_t` | `cuda.kernels.fchl18.kernel_jacobian_t` | `X1` → `X2`; `X2` → `X1`; `N1` → `N2`; `N2` → `N1`; `NN1` → `NN2`; `NN2` → `NN1`; `coords1` → `R2`; `Z1` → `Z2` |
| `kernel_gaussian_jacobian` | `cuda.kernels.fchl18.kernel_jacobian` | `coords1` → `R1`; `coords2` → `R2` |
| `kernel_gaussian_matvec` | `cuda.kernels.fchl18.kernel_matvec` |  |
| `kernel_gaussian_symm_rfp` | `cuda.kernels.fchl18.kernel_symm_rfp` |  |
| `kernel_gaussian_symm` | `cuda.kernels.fchl18.kernel_symm` |  |
| `kernel_gaussian` | `cuda.kernels.fchl18.kernel` |  |

#### `kernelforge.cuda_global_kernels`

| v1 | v2 (`kernelforge.` …) | Argument changes / notes |
|---|---|---|
| `kernel_gaussian_full_matvec` | `cuda.kernels.global_.kernel_full_matvec` | `X_q` → `X1`; `dX_q` → `dX1`; `X_t` → `X2`; `alpha_desc_F` → `alpha_desc`; flat kernel_full derivative rows (+dk/dR) as on CPU (v1 CUDA: negated, (n1, D)) |
| `kernel_gaussian_full_symm_rfp` | `cuda.kernels.global_.kernel_full_symm_rfp` |  |
| `kernel_gaussian_full_symm` | `cuda.kernels.global_.kernel_full_symm` |  |
| `kernel_gaussian_symm_rfp` | `cuda.kernels.global_.kernel_symm_rfp` |  |

#### `kernelforge.cuda_local_kernels`

| v1 | v2 (`kernelforge.` …) | Argument changes / notes |
|---|---|---|
| `compute_alpha_desc` | `cuda.kernels.local.compute_alpha_desc` |  |
| `kernel_gaussian_full_matvec` | `cuda.kernels.local.kernel_full_matvec` | `X_q` → `X1`; `dX_q` → `dX1`; `Q_q` → `Z1`; `N_q` → `N1`; `X_t` → `X2`; `Q_t` → `Z2`; `N_t` → `N2`; `alpha_desc_F` → `alpha_desc` |
| `kernel_gaussian_full_symm_rfp` | `cuda.kernels.local.kernel_full_symm_rfp` | `Q` → `Z` |
| `kernel_gaussian_full_symm` | `cuda.kernels.local.kernel_full_symm` | `Q` → `Z` |
| `kernel_gaussian_rect` | `cuda.kernels.local.kernel` | `X_q` → `X1`; `Q_q` → `Z1`; `N_q` → `N1`; `X_t` → `X2`; `Q_t` → `Z2`; `N_t` → `N2` |
| `kernel_gaussian_symm_rfp` | `cuda.kernels.local.kernel_symm_rfp` | `Q` → `Z` |
| `kernel_gaussian_symm` | `cuda.kernels.local.kernel_symm` | `Q` → `Z` |

#### `kernelforge.cuda_rff_features`

| v1 | v2 (`kernelforge.` …) | Argument changes / notes |
|---|---|---|
| `rff_features_elemental` | `rff.features_elemental` | `Q` → `element_idx`; public version takes atomic numbers `Z` + `elements` (not indices) |
| `rff_features` | `cuda.rff.features` |  |
| `rff_full_gramian_elemental_rfp` | `rff.full_gramian_elemental_rfp` | `F` → `dY`; `force_chunk` → `gradient_chunk`; `Q` → `element_idx`; public version takes atomic numbers `Z` + `elements` (not indices); +dPhi/dR like the global gradient (v1 returned -dPhi/dR) |
| `rff_full_gramian_symm_rfp` | `cuda.rff.full_gramian_rfp` | `F` → `dY`; `force_chunk` → `gradient_chunk` |
| `rff_gradient_elemental` | `rff.gradient_elemental` | `Q` → `element_idx`; public version takes atomic numbers `Z` + `elements` (not indices); +dPhi/dR like the global gradient (v1 returned -dPhi/dR) |
| `rff_gramian_elemental_rfp` | `rff.gramian_elemental_rfp` | `Q` → `element_idx`; public version takes atomic numbers `Z` + `elements` (not indices) |
| `rff_gramian_symm_rfp` | `cuda.rff.gramian_rfp` |  |
| `rff_predict_energy` | `cuda.rff.predict_energy` |  |
| `rff_predict_force` | `cuda.rff.predict_force` | returns the force -d(phi . w)/dR like predict_force_elemental (v1: +d(phi . w)/dR) |

#### `kernelforge.cuda_solvers`

| v1 | v2 (`kernelforge.` …) | Argument changes / notes |
|---|---|---|
| `cuda_solve_gels` | `cuda.linalg.solve_gels` | `Z` → `A`; `z_col_major` → `col_major` |
| `cuda_solve_qr` | `cuda.linalg.solve_qr` | `Z` → `A`; `z_col_major` → `col_major` |
| `cuda_solve_svd` | `cuda.linalg.solve_svd` | `Z` → `A`; `z_col_major` → `col_major` |
| `cuda_solve_svdr` | `cuda.linalg.solve_svdr` | `Z` → `A`; `z_col_major` → `col_major` |

#### `kernelforge.fchl18_kernel`

| v1 | v2 (`kernelforge.` …) | Argument changes / notes |
|---|---|---|
| `kernel_gaussian_full_matvec` | `kernels.fchl18.kernel_full_matvec` | `coords_A_list` → `R1`; `Z_A_list` → `Z1`; `coords_B_list` → `R2`; `Z_B_list` → `Z2` |
| `kernel_gaussian_full_symm_rfp` | `kernels.fchl18.kernel_full_symm_rfp` | `coords_list` → `R`; `Z_list` → `Z` |
| `kernel_gaussian_full_symm` | `kernels.fchl18.kernel_full_symm` | `coords_list` → `R`; `Z_list` → `Z` |
| `kernel_gaussian_full` | `kernels.fchl18.kernel_full` | `coords_A_list` → `R1`; `Z_A_list` → `Z1`; `coords_B_list` → `R2`; `Z_B_list` → `Z2` |
| `kernel_gaussian_gradient` | `kernels.fchl18.kernel_gradient` | `coords_A` → `R`; `Z_A` → `Z` |
| `kernel_gaussian_hessian_matvec` | `kernels.fchl18.kernel_hessian_matvec` | `coords_A_list` → `R1`; `Z_A_list` → `Z1`; `coords_B_list` → `R2`; `Z_B_list` → `Z2` |
| `kernel_gaussian_hessian_symm_rfp` | `kernels.fchl18.kernel_hessian_symm_rfp` | `coords_list` → `R`; `Z_list` → `Z` |
| `kernel_gaussian_hessian_symm` | `kernels.fchl18.kernel_hessian_symm` | `coords_list` → `R`; `Z_list` → `Z` |
| `kernel_gaussian_hessian` | `kernels.fchl18.kernel_hessian` | `coords_A_list` → `R1`; `Z_A_list` → `Z1`; `coords_B_list` → `R2`; `Z_B_list` → `Z2` |
| `kernel_gaussian_jacobian_t_matvec` | `kernels.fchl18.kernel_jacobian_t_matvec` | `coords_train_list` → `R2`; `Z_train_list` → `Z2`; `X_test` → `X1`; `N_test` → `N1`; `NN_test` → `NN1` |
| `kernel_gaussian_jacobian_t` | `kernels.fchl18.kernel_jacobian_t` | `coords_train_list` → `R2`; `Z_train_list` → `Z2`; `X_test` → `X1`; `N_test` → `N1`; `NN_test` → `NN1` |
| `kernel_gaussian_jacobian` | `kernels.fchl18.kernel_jacobian` | `coords_A_list` → `R1`; `Z_A_list` → `Z1` |
| `kernel_gaussian_symm_rfp` | `kernels.fchl18.kernel_symm_rfp` |  |
| `kernel_gaussian_symm` | `kernels.fchl18.kernel_symm` |  |
| `kernel_gaussian` | `kernels.fchl18.kernel` |  |

#### `kernelforge.fchl18_repr`

| v1 | v2 (`kernelforge.` …) | Argument changes / notes |
|---|---|---|
| `generate` | `representations.fchl18.generate` | `coords_list` → `R`; `nuclear_z_list` → `Z` |

#### `kernelforge.fchl19_repr`

| v1 | v2 (`kernelforge.` …) | Argument changes / notes |
|---|---|---|
| `compute_rep_size` | `representations.fchl19.rep_size` |  |
| `generate_fchl_acsf_and_gradients` | `representations.fchl19.generate_with_gradients` | `coords` → `R`; `nuclear_z` → `Z` |
| `generate_fchl_acsf` | `representations.fchl19.generate` | `coords` → `R`; `nuclear_z` → `Z` |

#### `kernelforge.fchl19v2_repr`

| v1 | v2 (`kernelforge.` …) | Argument changes / notes |
|---|---|---|
| `compute_rep_size` | `representations.fchl19.rep_size` |  |
| `generate_and_gradients` | `representations.fchl19.generate_with_gradients` | `coords` → `R`; `nuclear_z` → `Z` |
| `generate` | `representations.fchl19.generate` | `coords` → `R`; `nuclear_z` → `Z`; fchl19v2 merged into fchl19 (basis options are keyword arguments) |

#### `kernelforge.global_kernels`

| v1 | v2 (`kernelforge.` …) | Argument changes / notes |
|---|---|---|
| `kernel_gaussian_compute_alpha_desc` | `kernels.global_.compute_alpha_desc` | `alpha` → `alpha_F`; alpha_F is the flat (n D,) vector, like the local function |
| `kernel_gaussian_full_matvec` | `kernels.global_.kernel_full_matvec` | `X_q` → `X1`; `dX_q` → `dX1`; `X_t` → `X2`; `alpha_desc_F` → `alpha_desc`; returns the flat (n1 D,) product, like the local and FCHL18 matvecs |
| `kernel_gaussian_full_symm_rfp` | `kernels.global_.kernel_full_symm_rfp` |  |
| `kernel_gaussian_full_symm` | `kernels.global_.kernel_full_symm` |  |
| `kernel_gaussian_full` | `kernels.global_.kernel_full` |  |
| `kernel_gaussian_hessian_matvec` | `kernels.global_.kernel_hessian_matvec` | `X_q` → `X1`; `dX_q` → `dX1`; `X_t` → `X2`; returns the flat (n1 D,) product, like the local and FCHL18 matvecs |
| `kernel_gaussian_hessian_symm_rfp` | `kernels.global_.kernel_hessian_symm_rfp` |  |
| `kernel_gaussian_hessian_symm` | `kernels.global_.kernel_hessian_symm` |  |
| `kernel_gaussian_hessian` | `kernels.global_.kernel_hessian` |  |
| `kernel_gaussian_jacobian_t_matvec` | `kernels.global_.kernel_jacobian_t_matvec` | `X_q` → `X1`; `X_t` → `X2` |
| `kernel_gaussian_jacobian_t` | `kernels.global_.kernel_jacobian_t` |  |
| `kernel_gaussian_jacobian` | `kernels.global_.kernel_jacobian` |  |
| `kernel_gaussian_symm_rfp` | `kernels.global_.kernel_symm_rfp` |  |
| `kernel_gaussian_symm` | `kernels.global_.kernel_symm` |  |
| `kernel_gaussian` | `kernels.global_.kernel` |  |

#### `kernelforge.invdist_repr`

| v1 | v2 (`kernelforge.` …) | Argument changes / notes |
|---|---|---|
| `inverse_distance_upper_and_jacobian` | `representations.invdist.generate_with_gradients` |  |
| `inverse_distance_upper` | `representations.invdist.generate` |  |
| `num_pairs` | `representations.invdist.n_pairs` | `N` → `n_atoms` |
| `pair_to_index` | `representations.invdist.pair_index` | `N` → `n_atoms` |

#### `kernelforge.kernelmath`

| v1 | v2 (`kernelforge.` …) | Argument changes / notes |
|---|---|---|
| `cho_solve_rfp` | `linalg.solve_cholesky_rfp` | no longer overwrites K_rfp (overwrite_K) |
| `condition_number_ge` | `linalg.condition_number` | 1-norm condition number as documented (v1 returned the inf-norm one) |
| `full_to_rfp` | `linalg.full_to_rfp` | uplo is a LAPACK flag |
| `get_blas_info` | `linalg.blas_info` |  |
| `rfp_to_full` | `linalg.rfp_to_full` | `ARF` → `A_rfp`; uplo is a LAPACK flag |
| `solve_cholesky` | `linalg.solve_cholesky` | `regularize` → `l2` |
| `solve_qr` | `linalg.solve_qr` |  |
| `solve_svd` | `linalg.solve_svd` |  |

#### `kernelforge.kitchen_sinks`

| v1 | v2 (`kernelforge.` …) | Argument changes / notes |
|---|---|---|
| `rff_features_elemental` | `rff.features_elemental` | `Q` → `element_idx`; public version takes atomic numbers `Z` + `elements` (not indices) |
| `rff_features` | `rff.features` |  |
| `rff_full_elemental` | `rff.full_elemental` | `Q` → `element_idx`; public version takes atomic numbers `Z` + `elements` (not indices); +dPhi/dR like the global gradient (v1 returned -dPhi/dR) |
| `rff_full_gramian_elemental_rfp` | `rff.full_gramian_elemental_rfp` | `F` → `dY`; `force_chunk` → `gradient_chunk`; `Q` → `element_idx`; public version takes atomic numbers `Z` + `elements` (not indices); +dPhi/dR like the global gradient (v1 returned -dPhi/dR) |
| `rff_full_gramian_elemental` | `rff.full_gramian_elemental` | `F` → `dY`; `force_chunk` → `gradient_chunk`; `Q` → `element_idx`; public version takes atomic numbers `Z` + `elements` (not indices); +dPhi/dR like the global gradient (v1 returned -dPhi/dR) |
| `rff_full_gramian_symm_rfp` | `rff.full_gramian_rfp` | `F` → `dY`; `force_chunk` → `gradient_chunk` |
| `rff_full_gramian_symm` | `rff.full_gramian` | `F` → `dY`; `force_chunk` → `gradient_chunk` |
| `rff_full` | `rff.full` |  |
| `rff_gradient_elemental` | `rff.gradient_elemental` | `Q` → `element_idx`; public version takes atomic numbers `Z` + `elements` (not indices); +dPhi/dR like the global gradient (v1 returned -dPhi/dR) |
| `rff_gradient_gramian_elemental_rfp` | `rff.gradient_gramian_elemental_rfp` | `F` → `dY`; `force_chunk` → `gradient_chunk`; `Q` → `element_idx`; public version takes atomic numbers `Z` + `elements` (not indices); +dPhi/dR like the global gradient (v1 returned -dPhi/dR) |
| `rff_gradient_gramian_elemental` | `rff.gradient_gramian_elemental` | `F` → `dY`; `force_chunk` → `gradient_chunk`; `Q` → `element_idx`; public version takes atomic numbers `Z` + `elements` (not indices); +dPhi/dR like the global gradient (v1 returned -dPhi/dR) |
| `rff_gradient_gramian_symm_rfp` | `rff.gradient_gramian_rfp` | `F` → `dY`; `force_chunk` → `gradient_chunk` |
| `rff_gradient_gramian_symm` | `rff.gradient_gramian` | `F` → `dY`; `force_chunk` → `gradient_chunk` |
| `rff_gradient` | `rff.gradient` |  |
| `rff_gramian_elemental_rfp` | `rff.gramian_elemental_rfp` | `Q` → `element_idx`; public version takes atomic numbers `Z` + `elements` (not indices) |
| `rff_gramian_elemental` | `rff.gramian_elemental` | `Q` → `element_idx`; public version takes atomic numbers `Z` + `elements` (not indices) |
| `rff_gramian_symm_rfp` | `rff.gramian_rfp` |  |
| `rff_gramian_symm` | `rff.gramian` |  |

#### `kernelforge.local_kernels`

| v1 | v2 (`kernelforge.` …) | Argument changes / notes |
|---|---|---|
| `kernel_gaussian_full_symm_rfp` | `kernels.local.kernel_full_symm_rfp` | `Q` → `Z`; `Q1` → `Z1`; `Q2` → `Z2` |
| `kernel_gaussian_full_symm` | `kernels.local.kernel_full_symm` | `Q` → `Z`; `Q1` → `Z1`; `Q2` → `Z2` |
| `kernel_gaussian_full` | `kernels.local.kernel_full` | `Q` → `Z`; `Q1` → `Z1`; `Q2` → `Z2` |
| `kernel_gaussian_hessian_symm_rfp` | `kernels.local.kernel_hessian_symm_rfp` | `Q` → `Z`; `Q1` → `Z1`; `Q2` → `Z2` |
| `kernel_gaussian_hessian_symm` | `kernels.local.kernel_hessian_symm` | `Q` → `Z`; `Q1` → `Z1`; `Q2` → `Z2` |
| `kernel_gaussian_hessian` | `kernels.local.kernel_hessian` | `Q` → `Z`; `Q1` → `Z1`; `Q2` → `Z2` |
| `kernel_gaussian_jacobian_t` | `kernels.local.kernel_jacobian` | `Q` → `Z`; `Q1` → `Z1`; `Q2` → `Z2`; returns +dK/dR1 like every other derivative kernel (v1: -dK/dR1) |
| `kernel_gaussian_jacobian` | `kernels.local.kernel_jacobian_t` | `Q` → `Z`; `Q1` → `Z1`; `Q2` → `Z2` |
| `kernel_gaussian_local_compute_alpha_desc` | `kernels.local.compute_alpha_desc` | `dX2` → `dX`; `N2` → `N`; `alpha` → `alpha_F`; unused Z argument removed |
| `kernel_gaussian_local_full_matvec` | `kernels.local.kernel_full_matvec` | `Q` → `Z`; `Q1` → `Z1`; `Q2` → `Z2`; `alpha_desc_F` → `alpha_desc` |
| `kernel_gaussian_local_hessian_matvec` | `kernels.local.kernel_hessian_matvec` | `Q` → `Z`; `Q1` → `Z1`; `Q2` → `Z2` |
| `kernel_gaussian_local_jacobian_t_matvec` | `kernels.local.kernel_jacobian_t_matvec` | `Q` → `Z`; `Q1` → `Z1`; `Q2` → `Z2` |
| `kernel_gaussian_local_matvec` | `kernels.local.kernel_matvec` | `Q` → `Z`; `Q1` → `Z1`; `Q2` → `Z2`; `alpha_E` → `alpha` |
| `kernel_gaussian_symm_rfp` | `kernels.local.kernel_symm_rfp` | `Q` → `Z`; `Q1` → `Z1`; `Q2` → `Z2` |
| `kernel_gaussian_symm` | `kernels.local.kernel_symm` | `Q` → `Z`; `Q1` → `Z1`; `Q2` → `Z2` |
| `kernel_gaussian` | `kernels.local.kernel` | `Q` → `Z`; `Q1` → `Z1`; `Q2` → `Z2` |


## 1.2.0

### Packaging

- Drop CPython **3.10**; require **3.11+** (aligned with torch 2.15 / CUDA wheels)
- Remove unused conditional `typing-extensions` dependency
- CUDA companion wheels extended to CPython **3.15** (with torch ≥ 2.15)
- CPU and CUDA wheels both target CPython **3.11–3.15**
- Conda-forge recipe fixes for CUDA `pin_compatible` / Azure builds

### Datasets / CLI

- QM9 characterized loader (`load_qm9_raw_data`) and `kernelcli --dataset qm9`

## 1.1.0

### FCHL18

- Periodic-table alchemy for CPU and CUDA (scalar, Jacobian, Hessian, full, matvec)
- ATM enabled in force / energy-and-force models (documented default; no longer forced off)
- Default `fourier_order=1` to match QML / qmllib
- CPU and CUDA matvec APIs for energy / Jacobian / Hessian / full inference
- CUDA FCHL18 defaults to float64 end-to-end; GPU float64 RFP Cholesky (`rfp_potrf` / `rfp_potrs`)
- Energy-only scoring via scalar + Jacobian-transpose matvec when `compute_forces=False`
- Train-side CUDA workspace reuse with content fingerprinting; fused full-matvec path
- Large CUDA FCHL18 kernel speedups and peak-memory reductions (scalar / jac / hess)

### Models / API

- `compute_energy` / `compute_forces` honored across CPU and CUDA KRR / RFF / FCHL18 paths
- CUDA local / global KRR skip expensive force work when forces are not requested
- Expanded `kernelbench` coverage for public kernel APIs

### Packaging / tooling

- CUDA companion build C++20 fix; cibuildwheel / CI / pre-commit / ruff / ty pin sync

## 1.0.0

First stable release.

### Packaging

- CPU wheels (`kernelforge`): Linux + macOS for CPython **3.10–3.15**
- CUDA companion (`kernelforge-cuda`): Linux manylinux for CPython **3.11–3.14**
- `kernelforge[cuda]` pulls the companion on Linux for Python 3.11–3.14

### Highlights since 0.3.x

- ASE molecular dynamics / optimization via `kernelmd` and model calculators
- CUDA packaging split: CPU `kernelforge` + companion `kernelforge-cuda` on PyPI
- CUDA `force_only` for local/global KRR and RFF models
- FCHL18 CUDA KRR: full float32 path with GPU `rfp_potrf` (`uplo=U`)
- CLI: `--cuda`, `--dtype float32|float64` (FCHL18), force-only modes
