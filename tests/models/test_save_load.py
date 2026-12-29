"""Model persistence: every model round-trips through save/load without pickle."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest

from kernelforge import models
from kernelforge.datasets import Dataset, load_small_mols_mini
from kernelforge.models.base import BaseModel
from kernelforge.models.registry import MODEL_CLASSES, get_model_class, load_model

EL = [1, 6, 7, 8]
SMALL = {"nRs2": 6, "nRs3": 4}


def _var() -> tuple[Dataset, Dataset]:
    return load_small_mols_mini(n_train=12, n_test=4)


def _fixed() -> tuple[Dataset, Dataset]:
    """Conformers of one molecule (global models need a fixed atom count), labelled with a
    harmonic pair potential so that the forces are exactly -dE/dR."""
    tr, _ = load_small_mols_mini(n_train=4)
    rng = np.random.default_rng(0)
    R0, Z = tr.coords[3], tr.z[3]
    iu = np.triu_indices(len(Z), 1)

    def dist(R: np.ndarray) -> np.ndarray:
        return np.linalg.norm(R[:, None] - R[None], axis=-1)

    d0 = dist(R0)

    def make(n: int) -> Dataset:
        coords = [R0 + 0.05 * rng.standard_normal(R0.shape) for _ in range(n)]
        energies, forces = [], []
        for R in coords:
            d = dist(R)
            np.fill_diagonal(d, 1.0)
            g = 2 * (d - d0)  # dE/dd for E = sum_{i<j} (d_ij - d0_ij)^2
            np.fill_diagonal(g, 0.0)
            energies.append(np.sum((d - d0)[iu] ** 2))
            forces.append(-np.sum((g / d)[..., None] * (R[:, None] - R[None]), axis=1))
        return Dataset(coords, [Z] * n, np.array(energies), forces)

    return make(12), make(3)


CASES: dict[str, tuple[dict[str, Any], str]] = {
    "LocalKRRModel": ({"sigma": 2.0, "l2": 1e-8, "elements": EL, "repr_params": SMALL}, "var"),
    "LocalRFFModel": (
        {"sigma": 2.0, "l2": 1e-8, "elements": EL, "repr_params": SMALL, "d_rff": 64, "seed": 3},
        "var",
    ),
    "FCHL18KRRModel": ({"sigma": 2.5, "l2": 1e-8}, "var"),
    "GlobalKRRModel": ({"sigma": 1.3, "l2": 1e-8}, "fixed"),
    "GlobalRFFModel": ({"sigma": 1.3, "l2": 1e-8, "d_rff": 64, "seed": 3}, "fixed"),
    "CudaLocalKRRModel": (
        {"sigma": 2.0, "l2": 1e-3, "elements": EL, "repr_params": SMALL, "solver": "cholesky"},
        "var",
    ),
    "CudaLocalRFFModel": (
        {"sigma": 2.0, "l2": 1e-3, "elements": EL, "repr_params": SMALL, "d_rff": 64, "seed": 3},
        "var",
    ),
    "CudaFCHL18KRRModel": ({"sigma": 2.5, "l2": 1e-8}, "var"),
    "CudaGlobalKRRModel": ({"sigma": 1.3, "l2": 1e-3}, "fixed"),
    "CudaGlobalRFFModel": ({"sigma": 1.3, "l2": 1e-3, "d_rff": 64, "seed": 3}, "fixed"),
}


def _params() -> list[Any]:
    out = []
    for name in MODEL_CLASSES:
        marks = [pytest.mark.cuda] if name.startswith("Cuda") else []
        out.extend(
            pytest.param(name, mode, id=f"{name}-{mode}", marks=marks)
            for mode in ("energy_only", "force_only", "energy_and_force")
        )
    return out


def _fit(name: str, mode: str) -> tuple[BaseModel, Dataset]:
    kw, kind = CASES[name]
    tr, te = _var() if kind == "var" else _fixed()
    model = get_model_class(name)(**kw)
    model.fit(
        tr.coords,
        tr.z,
        energies=None if mode == "force_only" else tr.energies,
        forces=None if mode == "energy_only" else tr.forces,
    )
    return model, te


def test_registry_covers_every_model() -> None:
    exported = {
        n for n in dir(models) if n.endswith("Model") and isinstance(getattr(models, n), type)
    }
    assert exported == set(MODEL_CLASSES)


@pytest.mark.parametrize(("name", "mode"), _params())
def test_round_trip(name: str, mode: str, tmp_path: Path) -> None:
    model, te = _fit(name, mode)
    E, F = model.predict(te.coords, te.z)
    path = tmp_path / "model.npz"
    model.save(path)

    with np.load(path, allow_pickle=False) as data:  # nothing pickled
        assert str(data["model_class"]) == name
        for key in data.files:
            _ = data[key]

    for loaded in (load_model(path), type(model).load(path)):
        assert type(loaded) is type(model)
        assert loaded.get_params() == model.get_params()
        assert loaded.training_mode_ == mode
        E2, F2 = loaded.predict(te.coords, te.z)
        # Saved state is exact; predictions still differ run to run by float32 atomics
        # (CUDA) or OpenMP reduction order (CPU), so compare relative to the scale.
        rel = 1e-4 if name.startswith("Cuda") else 1e-10
        for new, old in ((E2, E), (F2, F)):
            np.testing.assert_allclose(
                new, old, rtol=0, atol=rel * max(float(np.max(np.abs(old), initial=0)), 1)
            )
    assert model.supports_forces == (F.size > 0)


def test_load_wrong_class_raises(tmp_path: Path) -> None:
    model, _ = _fit("GlobalKRRModel", "energy_only")
    model.save(tmp_path / "m.npz")
    with pytest.raises(ValueError, match="holds a GlobalKRRModel, not a GlobalRFFModel"):
        models.GlobalRFFModel.load(tmp_path / "m.npz")


def test_load_v1_file_raises(tmp_path: Path) -> None:
    np.savez(tmp_path / "old.npz", model_class="GlobalKRRModel", params="{}", sigma=1.0)
    with pytest.raises(ValueError, match="format 1"):
        load_model(tmp_path / "old.npz")


def test_load_foreign_file_raises(tmp_path: Path) -> None:
    np.savez(tmp_path / "x.npz", a=np.zeros(3))
    with pytest.raises(ValueError, match="not a kernelforge model file"):
        load_model(tmp_path / "x.npz")


def test_score_forces_for_energy_only_model() -> None:
    """Energy-only models predict forces (gradient of the energy model) and can score them."""
    model, te = _fit("GlobalKRRModel", "energy_only")
    scores = model.score(te.coords, te.z, energies=te.energies, forces=te.forces)
    assert set(scores) == {"energy", "force"}
    E, F = model.predict(te.coords, te.z)
    assert te.energies is not None
    assert te.forces is not None
    F_ref = np.concatenate([np.ravel(f) for f in te.forces])
    assert scores["energy"].mae == pytest.approx(np.mean(np.abs(E - te.energies)), rel=1e-10)
    assert scores["force"].mae == pytest.approx(np.mean(np.abs(F - F_ref)), rel=1e-10)


def test_load_overrides_parameters(tmp_path: Path) -> None:
    model, _ = _fit("GlobalKRRModel", "energy_only")
    model.save(tmp_path / "m")  # save() adds the .npz extension
    assert load_model(tmp_path / "m.npz", eps=1e-10).get_params()["eps"] == 1e-10
    with pytest.raises(ValueError, match="no parameter"):
        load_model(tmp_path / "m.npz", devise="cuda:0")


CUDA_MODELS = [n for n in MODEL_CLASSES if n.startswith("Cuda")]


@pytest.mark.cuda
@pytest.mark.parametrize("name", CUDA_MODELS)
def test_cuda_device_parameter(name: str, tmp_path: Path) -> None:
    """``device`` accepts strings and torch.device, is saved, and can be overridden on load."""
    import torch

    kw, kind = CASES[name]
    tr, te = _var() if kind == "var" else _fixed()
    cls: Any = get_model_class(name)
    assert cls(**kw).device == "cuda"
    model = cls(**kw, device=torch.device("cuda", 0))
    assert model.get_params()["device"] == "cuda:0"
    model.fit(tr.coords, tr.z, energies=tr.energies, forces=tr.forces)
    E, _ = model.predict(te.coords, te.z)
    model.save(tmp_path / "m.npz")
    loaded = load_model(tmp_path / "m.npz", device="cuda")
    assert loaded.get_params()["device"] == "cuda"
    E2, _ = loaded.predict(te.coords, te.z)
    np.testing.assert_allclose(E2, E, rtol=0, atol=1e-4 * max(np.abs(E).max(), 1))


@pytest.mark.cuda
@pytest.mark.parametrize("device", ["cpu", "cuda:99", "not-a-device"])
def test_cuda_device_rejected(device: str) -> None:
    with pytest.raises(ValueError, match="device"):
        models.CudaGlobalKRRModel(device=device)


@pytest.mark.cuda
@pytest.mark.parametrize("name", CUDA_MODELS)
def test_cuda_model_on_second_gpu(name: str, tmp_path: Path) -> None:
    """A model on cuda:1 allocates there, and loads back onto cuda:0 with an override."""
    import torch

    if torch.cuda.device_count() < 2:
        pytest.skip("needs 2 GPUs")
    kw, kind = CASES[name]
    tr, te = _var() if kind == "var" else _fixed()
    before = torch.cuda.memory_allocated(1)
    cls: Any = get_model_class(name)
    model = cls(**kw, device="cuda:1")
    model.fit(tr.coords, tr.z, energies=tr.energies, forces=tr.forces)
    assert torch.cuda.memory_allocated(1) > before
    E, _ = model.predict(te.coords, te.z)
    model.save(tmp_path / "m.npz")
    E0, _ = load_model(tmp_path / "m.npz", device="cuda:0").predict(te.coords, te.z)
    np.testing.assert_allclose(E0, E, rtol=0, atol=1e-4 * max(np.abs(E).max(), 1))
