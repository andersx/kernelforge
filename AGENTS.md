# KernelForge — Agent Instructions

## Build & Install

Always use the Makefile. Never invoke CMake or pip directly.

### Linux (recommended: MKL + ILP64)

```bash
source /opt/intel/oneapi/setvars.sh   # must be run first to enable MKL
make install-linux-mkl-ilp64
```

Other Linux targets: `install-linux-openblas-ilp64`, `install-linux-ilp64`, `install-linux`

### Linux with CUDA (optional)

Requires a CUDA toolkit, a GPU driver, and PyTorch discoverable by CMake.
The Makefile passes `-DKF_WITH_CUDA=ON` (CUDA is off by default for CPU builds):

```bash
source /opt/intel/oneapi/setvars.sh
make install-linux-mkl-ilp64-cuda
```

PyPI layout (CUDA companion wheels built on GHA ``build-wheels-cuda``):

- `kernelforge` — CPU wheels (`-DKF_WITH_CUDA=OFF`)
- `kernelforge-cuda` — Linux companion on PyPI that installs `cuda_*.so` into `kernelforge/_ext/`
  (release wheels: **CPython 3.11–3.15** manylinux; same as CPU). Each wheel requires the
  torch minor version it was built against (`packaging/kernelforge-cuda/pin_torch.py`), and
  `kernelforge.cuda` refuses a companion whose version differs from `kernelforge`.
  Both packages are released together from one tag. `pyproject.toml` keeps the `cuda` extra
  unversioned (so `uv lock` resolves); `release.yml` pins it to `==<version>` with
  `packaging/pin_cuda_extra.py`. A manual `workflow_dispatch` of `release.yml` only builds and
  checks unless `publish` is set.
- `pip install 'kernelforge[cuda]'` — pulls `torch` + `kernelforge-cuda` on Linux
  (default-index torch may be CPU-only; install a CUDA torch build for GPU)

Local smoke: `make demo-cuda-wheels`. Metadata lives in
`packaging/kernelforge-cuda/pyproject.toml`.

### macOS (recommended: ILP64)

Requires Homebrew LLVM and OpenMP:

```bash
brew install llvm libomp
make install-macos-ilp64
```

The Makefile hard-codes `/opt/homebrew/opt/llvm/bin/clang{++}` as the compiler.

---

## Testing

```bash
make test           # full suite
make test-fast      # what CI runs: -m "not slow and not integration"
make test-cuda      # GPU tests (auto-skipped without a CUDA device)
make test-notebooks # execute examples/notebooks/ (install with EXTRAS=...,notebooks)
```

Markers (`pyproject.toml`): `integration` (downloads datasets), `slow`, `cuda`.
Tests mirror the package: `tests/{kernels/{global_,local,fchl18},representations,rff,linalg,
models,cli,ase,cuda}/`. `tests/regression/` replays recorded v1 outputs through the v1→v2
mapping in `tests/regression/api_map.py` — every public function must stay covered there.
Any test that needs downloaded data must be marked `integration` (use
`tests/_data.py` / `kernelforge.datasets`, never read `~/.kernelforge` directly).
When adding new functionality, add a corresponding test.

What a test is for (the suite was cut from ~1600 to ~880 tests with no coverage loss; keep
it that way): one independent check per function (NumPy reference, finite differences
via `tests/_fd.py`, an identity such as `jacobian_t == jacobian.T`, or CUDA vs CPU in
`tests/cuda/`), plus regression tests for specific bugs. Generic model behaviour is tested
once for every model (`tests/models/test_save_load.py`,
`test_forces_are_energy_gradients.py`), input validation once per module
(`test_validation.py`). Don't add shape-only, "runs without error" or per-model copies of
those; prefer bundled data (`load_small_mols_mini`) over downloads.

---

## Code Quality

Run all checks before committing:

```bash
make check          # format + lint + typecheck
```

Individual targets:

| Command          | Tool              | Scope                             |
|------------------|-------------------|-----------------------------------|
| `make format`    | ruff + clang-format | auto-fixes Python and C++ (incl. `.cu`/`.cuh`) |
| `make lint`      | ruff              | lint-only, no auto-fix            |
| `make typecheck` | ty                | Python type checking              |
| `make tidy`      | clang-tidy        | C++ static analysis               |

Pre-commit hooks run automatically on `git commit` and auto-fix some issues (ruff, clang-format).
CI gates: `make check` (code-quality workflow) and `make test` (ci workflow) must both pass on every PR.

---

## Git & GitHub Workflow

- **Never commit directly to `master`**. Always work on a new branch.
- Before creating a branch, pull the latest `master`: `git pull origin master`
- Open a PR for all changes. CI must pass before merging.
- Pre-commit hooks must pass. Run `make check` and `make test` locally before pushing.
- **Never add AI / agent co-author trailers** (or equivalent attribution) to commits or
  PRs. This includes Cursor, Claude, Copilot, ChatGPT, and similar tools — no
  `Co-authored-by: …`, commit trailers, PR body credits, or other agent branding in
  git history or GitHub metadata. Commits and PRs are authored by the human only.

---

## Architecture Overview

Conventions for names, argument order, shapes, RFP layout and errors are in
[`docs/conventions.md`](docs/conventions.md) — read it before adding or changing an API.

The library is a Python package (`kernelforge`) backed by C++ extension modules built with
pybind11 + scikit-build-core. Compiled modules are private (`kernelforge._ext.*`); users
import the public Python modules, which re-export them with `__all__` and docstrings.

### Layout

| Path | Contents |
|------|----------|
| `src/common/` | Shared headers: `blas_int.hpp` (`blas_int`), `blas_config.hpp` (`BlasThreadGuard`), `aligned_alloc64.hpp` (`AlignedBuffer`), `rfp_index.hpp`, `errors.hpp` (`check_lapack`), `constants.hpp` |
| `src/core/{kernels,representations,rff,linalg}/` | Pure C++ implementations (no pybind11), namespaces `kf::<domain>` |
| `src/cuda/{common,kernels,representations,rff,linalg,curfp}/` | CUDA implementations (`kf::cuda::<domain>`); `common/` has the throwing `KF_CUDA_CHECK` macros and stream helpers |
| `src/bindings/{cpu,cuda}/` | pybind11 modules; `binding_utils.hpp` holds the shared validation / NumPy / torch helpers |
| `cmake/` | BLAS / Torch detection and the `kf_add_cpp_module` / `kf_add_cuda_module` helpers |
| `python/kernelforge/_ext/` | Compiled modules + their `.pyi` stubs |
| `python/kernelforge/{kernels,representations}/`, `rff.py`, `linalg.py` | Public CPU API |
| `python/kernelforge/cuda/` | Public GPU API (same names; torch tensors) |
| `python/kernelforge/models/` | `fit`/`predict`/`score`/`save`/`load` models (CPU + CUDA) and `registry.py` |
| `python/kernelforge/datasets/` | Checksummed dataset downloads; `small_mols_mini` as package data |
| `python/kernelforge/ase/` | `KernelForgeCalculator`, `run_md` (`kernelforge[ase]`) |
| `python/kernelforge/cli/` | `kernelcli` (`train.py`), `kernelmd` (`md.py`), `kernelbench` (`bench.py`, `@benchmark` registry) |

### Module groups

| Public module | Compiled module(s) | Purpose |
|---------------|--------------------|---------|
| `kernels.global_` | `_ext.global_kernels` | Gaussian kernels on molecule-level descriptors (scalar, Jacobian, Hessian, full energy+force; RFP and matvec variants) |
| `kernels.local` | `_ext.local_kernels` | The same for atom-centred descriptors (`X, Z, N` per set) |
| `kernels.fchl18` | `_ext.fchl18_kernel` | FCHL18 analytical kernel suite |
| `representations.{fchl18,fchl19,invdist}` | `_ext.fchl18_repr`, `_ext.fchl19_repr`, `_ext.invdist_repr` | `generate` / `generate_with_gradients` |
| `rff` | `_ext.rff` | Random Fourier features (global and elemental) |
| `linalg` | `_ext.linalg` | Cholesky / QR / SVD solvers, RFP conversion, `blas_info()`; failures raise `kernelforge.LinAlgError` |
| `cuda.*` | `_ext.cuda_*` | Torch-backed GPU versions; required by the `Cuda*Model` classes |

---

## C++ Conventions

- **Standard**: C++17 for CPU code; CUDA modules build as C++20 (set per target in
  `kf_add_cuda_module`).
- **BLAS integer type**: Always use `blas_int` (`src/common/blas_int.hpp`), never plain `int`
  for BLAS/LAPACK calls. This resolves to `int64_t` under ILP64 and `int` under LP64.
- **Memory / threads**: `kf::AlignedBuffer` instead of raw aligned alloc/free;
  `kf::BlasThreadGuard` instead of manual BLAS thread save/restore; `kf::check_lapack` for
  LAPACK `info`.
- **Errors**: invalid input → `std::invalid_argument` (CPU) / `TORCH_CHECK_VALUE` (CUDA), both
  `ValueError` in Python; numerical failure → `LinAlgError` / `RuntimeError`. Never `abort()`.
- **CUDA**: launch on `at::cuda::getCurrentCUDAStream()`, allocate scratch through the torch
  caching allocator, check launches with `KF_CUDA_LAUNCH_CHECK`, release the GIL in bindings
  (`call_guard`), guard the device via `kf::cuda::bindings::entry()`. No
  `cudaDeviceSynchronize` except where the host reads a device value.
- **Names**: C++ functions use the public names (`kf::local::kernel_symm`,
  `kf::cuda::fchl18::kernel_hessian`); binding wrappers are `py_<public name>`. See
  `docs/conventions.md`.
- **Formatting**: clang-format enforces Google style, 4-space indent, 100-char line limit. Run
  `make format-cpp` or let the pre-commit hook handle it.
- **Static analysis**: `make tidy` runs clang-tidy. Magic-number and pointer-arithmetic warnings are
  suppressed for BLAS code (configured in `.clang-tidy`).

### Adding a new extension module

1. `src/core/<domain>/<name>.{cpp,hpp}` — implementation (no pybind11)
2. `src/bindings/cpu/<name>.cpp` — `PYBIND11_MODULE` definition (release the GIL, validate with
   `binding_utils.hpp`)
3. `CMakeLists.txt`: `kf_add_cpp_module(<name> SOURCES ... BINDINGS ...)` (or `kf_add_cuda_module`)
4. `python/kernelforge/_ext/<name>.pyi` — stub matching the bindings exactly (CUDA stubs:
   `uv run python tools/gen_stubs.py <module>`)
5. Public facade in `python/kernelforge/...` with `__all__` and NumPy-style docstrings
6. Tests, and an entry per public function in `tests/regression/api_map.py` if it replaces v1 API

---

## Python Conventions

- **Type annotations**: Required on all functions (ruff `ANN` rules enforced). Use `numpy.ndarray`
  for arrays; follow existing `.pyi` stubs for dtype conventions.
- **Type checker**: `ty` (Astral). Not mypy. Run with `make typecheck`.
- **Formatter/linter**: `ruff` (see `pyproject.toml` pin). Run `make format` to auto-fix,
  `make lint` to check. `examples/` is linted too (relaxed rules).
- **No print in library code** (ruff `T20`): log to `logging.getLogger("kernelforge")`;
  per-stage timings go through `models._utils.StageTimer` (DEBUG level only). Only
  `kernelforge/cli/` prints.
- **Path handling**: Use `pathlib.Path`, not `os.path` (ruff `PTH` rule enforced).
- **Uppercase variable names** (`X`, `K`, `Z`, `N`) are intentional in scientific code — ruff rules
  N802/N803/N806 are suppressed.
- **`.pyi` stubs**: Keep in sync with C++ bindings. When modifying `src/bindings/**`, update the
  corresponding `.pyi` file.
- **Models**: constructor arguments are stored as same-named attributes (they are saved by
  `BaseModel.save` via `get_params()`); fitted state goes in `_arrays_to_save` as plain arrays.
