"""KernelForgeCalculator and run_md() with a CPU model on bundled small_mols_mini data."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest

pytest.importorskip("ase", reason="ASE not installed")

import ase.units  # after importorskip
from ase import Atoms

from kernelforge.ase.calculator import KernelForgeCalculator
from kernelforge.ase.md import run_md
from kernelforge.datasets import load_small_mols_mini
from kernelforge.models import LocalKRRModel

KCAL_MOL_TO_EV = ase.units.kcal / ase.units.mol


@pytest.fixture(scope="module")
def fitted() -> tuple[LocalKRRModel, Atoms]:
    """LocalKRRModel trained on energies + forces (kcal/mol), and one held-out molecule."""
    tr, te = load_small_mols_mini(n_train=30, n_test=1)
    model = LocalKRRModel(sigma=20.0, l2=1e-6, elements=[1, 6, 7, 8])
    model.fit(tr.coords, tr.z, energies=tr.energies, forces=tr.forces)
    return model, Atoms(numbers=te.z[0], positions=te.coords[0])


def _md(model: LocalKRRModel, atoms: Atoms, **kw: Any) -> list[Atoms]:
    opts: dict[str, Any] = {
        "n_steps": 20,
        "dt": 0.5,
        "temperature": 300.0,
        "trajectory_file": None,
        "traj_interval": 5,
        "logfile": None,
        "units": "kcal/mol",
        "seed": 0,
    }
    return run_md(model, atoms, **{**opts, **kw})


@pytest.mark.parametrize(
    ("units", "factor"), [("kcal/mol", KCAL_MOL_TO_EV), ("eV", 1.0)], ids=["kcal_mol", "eV"]
)
def test_calculator_units(fitted: tuple, units: str, factor: float) -> None:
    """Energies (eV) and forces (eV/Å, shape (n_atoms, 3)) are the model's, converted."""
    model, atoms = fitted
    atoms = atoms.copy()
    atoms.calc = KernelForgeCalculator(model, units=units)
    E, F = model.predict([atoms.get_positions()], [atoms.get_atomic_numbers()])
    assert atoms.get_potential_energy() == pytest.approx(float(E[0]) * factor, rel=1e-10)
    np.testing.assert_allclose(atoms.get_forces(), F.reshape(-1, 3) * factor, rtol=1e-10)


def test_calculator_rejects_unusable_models() -> None:
    with pytest.raises(RuntimeError, match="fitted"):
        KernelForgeCalculator(LocalKRRModel())

    class _NoForces:  # e.g. CudaGlobalRFFModel trained on energies only
        is_fitted_ = True
        supports_forces = False

    with pytest.raises(RuntimeError, match="does not predict forces"):
        KernelForgeCalculator(_NoForces())  # type: ignore[ty:invalid-argument-type]


def test_run_md_nve_energy_conservation(fitted: tuple, tmp_path: Path) -> None:
    """NVE: one frame per interval (plus frame 0), total energy drift < 0.1 eV in 20 steps."""
    model, atoms = fitted
    log = tmp_path / "nve.log"
    traj = tmp_path / "nve.traj"
    frames = _md(model, atoms, trajectory_file=traj, logfile=log, log_interval=1, seed=1)
    assert len(frames) == 20 // 5 + 1
    assert traj.exists()
    e_tot = [float(ln.split()[4]) for ln in log.read_text().splitlines() if ln[0] != "#"]
    assert len(e_tot) == 21
    assert abs(e_tot[-1] - e_tot[0]) < 0.1


def test_run_md_langevin_returns_frames(fitted: tuple, tmp_path: Path) -> None:
    model, atoms = fitted
    frames = _md(
        model, atoms, logfile=tmp_path / "nvt.log", seed=3, ensemble="nvt-langevin", friction=0.01
    )
    assert len(frames) == 20 // 5 + 1


def test_run_md_velocity_init(fitted: tuple) -> None:
    """temperature=None keeps the (zero) momenta; a temperature has zero COM momentum."""
    model, atoms = fitted
    frames = _md(model, atoms, n_steps=0, temperature=None)
    np.testing.assert_array_equal(frames[0].get_momenta(), 0.0)
    frames = _md(model, atoms, n_steps=0, seed=7)
    momenta = frames[0].get_momenta()
    assert np.abs(momenta).max() > 0
    np.testing.assert_allclose(momenta.sum(axis=0), 0.0, atol=1e-10)


def test_run_md_invalid_ensemble(fitted: tuple) -> None:
    model, atoms = fitted
    with pytest.raises(ValueError, match="ensemble"):
        _md(model, atoms, ensemble="nvt-nose-hoover")


@pytest.mark.slow
def test_kernelmd_cli(fitted: tuple, tmp_path: Path) -> None:
    """kernelmd: save a model, write a .xyz, run 10 steps, check the outputs."""
    from ase.io import write

    model, atoms = fitted
    model.save(tmp_path / "model.npz")
    write(str(tmp_path / "start.xyz"), atoms)
    traj, log = tmp_path / "out.extxyz", tmp_path / "out.log"
    result = subprocess.run(  # noqa: S603
        [
            sys.executable,
            "-m",
            "kernelforge.cli.md",
            "--model",
            str(tmp_path / "model.npz"),
            "--structure",
            str(tmp_path / "start.xyz"),
            "--steps",
            "10",
            "--dt",
            "0.5",
            "--temperature",
            "300",
            "--output",
            str(traj),
            "--interval",
            "5",
            "--logfile",
            str(log),
        ],
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert result.returncode == 0, f"kernelmd failed:\n{result.stderr}"
    assert traj.exists()
    assert log.exists()
