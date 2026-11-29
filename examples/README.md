# KernelForge examples

Run any script from the repository root, e.g.

```bash
uv run python examples/models/small_mols_local_krr.py
```

Datasets are downloaded on first use by `kernelforge.datasets` and cached in
`$KERNELFORGE_DATA_DIR` (default `~/.kernelforge/datasets`); `small_mols_mini` ships
with the package. Scripts named `cuda_*` / `bench_cuda_*` and the `Cuda*Model`
examples need the CUDA extensions (`pip install 'kernelforge[cuda]'`).

| Folder | What it shows |
|---|---|
| `models/` | The high-level model API (`fit` / `predict` / `score` / `save` / `load`) on QM7b and the bundled small-molecule set. **Start here.** |
| `global/` | Global (inverse-distance) Gaussian KRR written directly against `kernelforge.kernels.global_` and `kernelforge.linalg`: energy-only, force-only and energy+force training on MD17 ethanol; a large RFP kernel; a qmllib parity check. |
| `local/` | The same three training modes with atom-centred FCHL19 descriptors and `kernelforge.kernels.local`. |
| `fchl18/` | FCHL18 analytical kernels (`kernelforge.kernels.fchl18`), the same training modes, qmllib cross-checks and a CUDA matvec benchmark. |
| `rff/` | Random Fourier features (`kernelforge.rff`): global (`global_*`) and elemental/local (`local_*`) variants, plus a direct normal-equations solve. |
| `md/` | Molecular dynamics and geometry optimisation with ASE (`pip install 'kernelforge[ase]'`) on rMD17 molecules, and a trajectory → SDF converter (needs RDKit). |
| `notebooks/` | Worked derivations with plots (see below). |

## Notebooks

Install the `notebooks` extra (`make install ... EXTRAS=test,dev,ase,notebooks`), then
open them in Jupyter or run them all with `make test-notebooks`. Each loads its data
through `kernelforge.datasets` and runs in under a minute on a laptop CPU.

| Notebook | What it shows |
|---|---|
| `01_global_krr_energy_and_forces` | Global KRR on inverse distances: energy training (forces from `kernel_jacobian`) and GDML-style force training (`kernel_hessian_symm`, energies from `kernel_jacobian_t`). |
| `02_local_fchl19_energy` | Local FCHL19 KRR trained on energies; forces from the local `kernel_jacobian`. |
| `03_local_fchl19_force_training` | Local FCHL19 KRR trained on forces with the local Hessian kernel. |
| `04_qm7b_models` | QM7b with padded descriptors: the low-level kernels and `LocalKRRModel` give the same predictions. |
| `05_sgdml_permutation_symmetry` | sGDML-style kernels symmetrised over ethanol's permutation group (found from the bond graph); exact permutation invariance and better accuracy. |
| `06_gdml_hessian_from_scratch` | The force kernel derived and implemented in NumPy, checked against `kernel_hessian` (Gaussian) and finite differences (Matérn-5/2). |

Outputs are not committed (the `nbstripout` pre-commit hook strips them).
