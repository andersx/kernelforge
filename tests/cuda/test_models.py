"""CUDA models (``kernelforge.models.Cuda*Model``) against their CPU counterparts.

Save/load round trips and ``F = -dE/dR`` are checked for every model in ``tests/models``;
here each CUDA model must predict what the CPU model predicts, plus the CUDA-only options
(alternative solvers, PCA, reduced precision, ``predict_torch``). All data is bundled.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, TypeVar

import numpy as np
import pytest
import torch

from kernelforge import models
from kernelforge._ext import cuda_invdist_repr
from kernelforge.datasets import Dataset, load_small_mols_mini
from kernelforge.models.base import BaseModel

EL = [1, 6, 7, 8]
SMALL = {"nRs2": 6, "nRs3": 4}
MODES = ("energy_only", "force_only", "energy_and_force")
M = TypeVar("M", bound=BaseModel)


def _var() -> tuple[Dataset, Dataset]:
    """Molecules of different sizes and compositions."""
    return load_small_mols_mini(n_train=12, n_test=4)


def _fixed(n_train: int = 12, n_test: int = 3) -> tuple[Dataset, Dataset]:
    """Noisy conformers of one molecule (global models need a fixed atom count)."""
    tr, _ = load_small_mols_mini(n_train=4)
    rng = np.random.default_rng(0)
    R, Z = tr.coords[3], tr.z[3]

    def make(n: int) -> Dataset:
        coords = [R + 0.05 * rng.standard_normal(R.shape) for _ in range(n)]
        forces = [rng.standard_normal(R.shape) for _ in range(n)]
        return Dataset(coords, [Z] * n, rng.standard_normal(n), forces)

    return make(n_train), make(n_test)


# name -> (shared kwargs, data, relative tolerance of CUDA (float32 kernels) vs CPU)
CASES: dict[str, tuple[dict[str, Any], str, float]] = {
    "LocalKRRModel": (
        {"sigma": 2.0, "l2": 1e-3, "elements": EL, "repr_params": SMALL},
        "var",
        3e-3,
    ),
    "LocalRFFModel": (
        # d_rff below n_train (12) keeps the float32 normal equations well conditioned;
        # with d_rff=64 GPU summation noise occasionally exceeded the tolerance.
        {"sigma": 2.0, "l2": 1e-3, "elements": EL, "repr_params": SMALL, "d_rff": 8, "seed": 3},
        "var",
        1e-2,
    ),
    "FCHL18KRRModel": ({"sigma": 2.5, "l2": 1e-8}, "var", 1e-8),
    "GlobalKRRModel": ({"sigma": 1.3, "l2": 1e-3}, "fixed", 1e-1),
    "GlobalRFFModel": ({"sigma": 1.3, "l2": 1e-3, "d_rff": 8, "seed": 3}, "fixed", 1e-3),
}


def _fit(model: M, tr: Dataset, mode: str) -> M:
    model.fit(
        tr.coords,
        tr.z,
        energies=None if mode == "force_only" else tr.energies,
        forces=None if mode == "energy_only" else tr.forces,
    )
    return model


def _assert_close(got: np.ndarray, ref: np.ndarray, tol: float) -> None:
    """|got - ref| within ``tol`` of the reference's spread (energies) or magnitude (forces)."""
    got, ref = np.ravel(got), np.ravel(ref)
    scale = max(float(np.ptp(ref)), float(np.abs(ref - ref.mean()).max()), 1e-12)
    np.testing.assert_allclose(got, ref, rtol=0, atol=tol * scale)


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("name", list(CASES))
def test_matches_cpu(name: str, mode: str) -> None:
    kw, kind, tol = CASES[name]
    tr, te = _var() if kind == "var" else _fixed()
    cpu = _fit(getattr(models, name)(**kw), tr, mode)
    gpu = _fit(getattr(models, f"Cuda{name}")(**kw), tr, mode)
    E_cpu, F_cpu = cpu.predict(te.coords, te.z)
    E_gpu, F_gpu = gpu.predict(te.coords, te.z)
    _assert_close(E_gpu, E_cpu, tol)
    _assert_close(F_gpu, F_cpu, tol)
    # The energy-only predict path is separate code (CPU float64 for some models).
    E_only, F_none = gpu.predict(te.coords, te.z, compute_forces=False)
    assert np.size(F_none) == 0
    _assert_close(E_only, E_cpu, tol)


SOLVER_CASES = [
    ("CudaLocalKRRModel", {"solver": "cg", "preprocessing": "none"}, "energy_and_force"),
    ("CudaLocalKRRModel", {"solver": "cg", "preprocessing": "diagonal_scale"}, "energy_only"),
    (
        "CudaLocalKRRModel",
        {"solver": "eigh", "preprocessing": "diagonal_scale"},
        "energy_and_force",
    ),
    ("CudaLocalRFFModel", {"solver": "qr"}, "energy_and_force"),
    ("CudaLocalRFFModel", {"solver": "svd", "d_rff": 8}, "energy_only"),  # m >= n needs d_rff <= 12
]


@pytest.mark.parametrize(
    ("name", "options", "mode"),
    SOLVER_CASES,
    ids=[f"{n}-{'-'.join(map(str, o.values()))}-{m}" for n, o, m in SOLVER_CASES],
)
def test_solver_variants(name: str, options: dict[str, Any], mode: str) -> None:
    """Each alternative GPU solver agrees with the default Cholesky solve."""
    kw = dict(CASES[name.removeprefix("Cuda")][0])
    kw.update({k: v for k, v in options.items() if k == "d_rff"})
    solver_kw = {k: v for k, v in options.items() if k != "d_rff"}
    if solver_kw.get("solver") == "cg":
        solver_kw.update(cg_rtol=1e-6, cg_max_iter=4000)
    tr, te = _var()
    cls = getattr(models, name)
    ref = _fit(cls(**kw, solver="cholesky"), tr, mode).predict(te.coords, te.z)
    got = _fit(cls(**kw, **solver_kw), tr, mode).predict(te.coords, te.z)
    for g, r in zip(got, ref, strict=True):
        _assert_close(g, r, 5e-2)


def test_local_rff_pca(tmp_path: Path) -> None:
    """PCA compression (centred, whitened) fits, predicts and survives save/load."""
    kw: dict[str, Any] = {
        **CASES["LocalRFFModel"][0],
        "n_pca": 4,
        "pca_center": True,
        "pca_whiten": True,
    }
    tr, te = _var()
    model = _fit(models.CudaLocalRFFModel(**kw), tr, "energy_and_force")
    assert model._rep_size == 4
    E, F = model.predict(te.coords, te.z)
    assert np.all(np.isfinite(E))
    assert np.all(np.isfinite(F))
    model.save(tmp_path / "pca.npz")
    E2, F2 = models.CudaLocalRFFModel.load(tmp_path / "pca.npz").predict(te.coords, te.z)
    np.testing.assert_allclose(E2, E, rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(F2, F, rtol=1e-5, atol=1e-5)


def test_local_rff_pca_n_pca_too_large_raises() -> None:
    tr, _ = _var()
    kw: dict[str, Any] = {**CASES["LocalRFFModel"][0], "n_pca": 9999}
    model = models.CudaLocalRFFModel(**kw)
    with pytest.raises(ValueError, match="n_pca"):
        model.fit(tr.coords, tr.z, energies=tr.energies)


def test_global_rff_variable_atom_count_raises() -> None:
    rng = np.random.default_rng(0)
    coords = [rng.standard_normal((5, 3)), rng.standard_normal((6, 3))]
    z = [np.ones(5, dtype=np.int32), np.ones(6, dtype=np.int32)]
    with pytest.raises(ValueError, match="same atom count"):
        models.CudaGlobalRFFModel(d_rff=32).fit(coords, z, energies=np.array([1.0, 2.0]))


def test_global_krr_predict_torch() -> None:
    """``predict_torch`` on precomputed CUDA descriptors equals ``predict`` (energies
    baseline-subtracted, as ``_predict``); energy-only models refuse it."""
    tr, te = _fixed()
    model = _fit(models.CudaGlobalKRRModel(**CASES["GlobalKRRModel"][0]), tr, "energy_and_force")
    _, F_np = model.predict(te.coords, te.z)
    E_raw, _ = model._predict(te.coords, te.z)

    R = torch.from_numpy(np.stack(te.coords).astype(np.float32)).cuda()
    X, dX = cuda_invdist_repr.generate_with_gradients(R, R.shape[1], eps=model.eps)
    E_t, F_t = model.predict_torch(X, dX)
    assert E_t.is_cuda
    assert F_t.is_cuda
    np.testing.assert_allclose(E_t.cpu().numpy(), E_raw, rtol=1e-4, atol=1e-4)
    np.testing.assert_allclose(F_t.cpu().numpy().ravel(), np.ravel(F_np), rtol=1e-4, atol=1e-4)

    energy_only = _fit(models.CudaGlobalKRRModel(**CASES["GlobalKRRModel"][0]), tr, "energy_only")
    with pytest.raises(RuntimeError, match="energy_and_force"):
        energy_only.predict_torch(X, dX)


def test_global_krr_n100_tight_sigma() -> None:
    """N=100, sigma=1.0 energy+force: once produced NaN with a float32 solve."""
    tr, te = _fixed(n_train=100, n_test=5)
    model = _fit(models.CudaGlobalKRRModel(sigma=1.0, l2=1e-4), tr, "energy_and_force")
    E, F = model.predict(te.coords, te.z)
    assert np.all(np.isfinite(E))
    assert np.all(np.isfinite(F))


@pytest.mark.parametrize("dtype_kw", [{"dtype": "float32"}, {"infer_dtype": "float32"}])
def test_fchl18_reduced_precision(dtype_kw: dict[str, str], tmp_path: Path) -> None:
    """float32 training or inference agrees loosely with float64 and survives save/load."""
    tr, te = _var()
    kw: dict[str, Any] = {"sigma": 2.5, "l2": 1e-4}
    E64, _ = _fit(models.CudaFCHL18KRRModel(**kw), tr, "energy_only").predict(te.coords, te.z)
    model = _fit(models.CudaFCHL18KRRModel(**kw, **dtype_kw), tr, "energy_only")
    E32, F32 = model.predict(te.coords, te.z)
    _assert_close(E32, E64, 5e-2)

    model.save(tmp_path / "m.npz")
    loaded = models.CudaFCHL18KRRModel.load(tmp_path / "m.npz")
    assert isinstance(loaded, models.CudaFCHL18KRRModel)
    assert (loaded.dtype, loaded.infer_dtype) == (model.dtype, model.infer_dtype)
    E_l, F_l = loaded.predict(te.coords, te.z)
    _assert_close(E_l, E32, 1e-4)
    _assert_close(F_l, F32, 1e-4)


def test_fchl18_fp32_requires_rfp() -> None:
    tr, _ = _var()
    model = models.CudaFCHL18KRRModel(dtype="float32", use_rfp=False)
    with pytest.raises(ValueError, match="use_rfp"):
        model.fit(tr.coords[:1], tr.z[:1], energies=np.zeros(1))
