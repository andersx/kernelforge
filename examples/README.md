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
| `notebooks/` | Older exploratory notebooks (see below). |

## Notebooks

The notebooks in `notebooks/` predate the 1.0 API (they import the long-removed
`kernelforge._kernels` / `kernelforge._fchl19` modules and kernels such as
`rbf_hessian_full_tiled_gemm` or a Matérn-5/2 assembler that no longer exist) and do
not run as-is. They are kept for reference only; outputs are stripped (an
`nbstripout` pre-commit hook keeps it that way).
