"""kernelmd model loading (the MD run itself is covered in tests/ase/)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from kernelforge.cli.md import _load_model
from kernelforge.datasets import load_small_mols_mini
from kernelforge.models import CudaLocalKRRModel, LocalKRRModel

KW: dict[str, Any] = {
    "sigma": 2.0,
    "l2": 1e-6,
    "elements": [1, 6, 7, 8],
    "repr_params": {"nRs2": 6, "nRs3": 4},
}


def test_device_rejected_for_cpu_model(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    tr, _ = load_small_mols_mini(n_train=6)
    LocalKRRModel(**KW).fit(tr.coords, tr.z, energies=tr.energies).save(tmp_path / "m.npz")
    assert isinstance(_load_model(tmp_path / "m.npz", "auto"), LocalKRRModel)
    with pytest.raises(SystemExit):
        _load_model(tmp_path / "m.npz", "auto", device="cuda:0")
    assert "--device only applies to CUDA models" in capsys.readouterr().err


@pytest.mark.cuda
def test_device_override_for_cuda_model(tmp_path: Path) -> None:
    tr, _ = load_small_mols_mini(n_train=6)
    model = CudaLocalKRRModel(**KW, solver="cholesky")
    model.fit(tr.coords, tr.z, energies=tr.energies).save(tmp_path / "m.npz")
    loaded = _load_model(tmp_path / "m.npz", "cuda-local-krr", device="cuda:0")
    assert loaded.get_params()["device"] == "cuda:0"
