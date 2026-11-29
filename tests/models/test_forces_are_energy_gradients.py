"""Every model, in every training mode, predicts forces that are minus its energy gradient.

This is the physical contract MD relies on (F = -dE/dR). It is checked against central
differences of the model's own energy predictions, so it catches a wrong sign or a
missing term in any of the indirect predictions (forces of energy-only models, energies
of force-only models), which a parity test against reference data only does loosely.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from kernelforge.models.base import BaseModel
from kernelforge.models.registry import MODEL_CLASSES, get_model_class
from tests._fd import fd_jacobian
from tests.models.test_save_load import CASES, _fixed, _var

MODES = ("energy_only", "force_only", "energy_and_force")


def _params() -> list[Any]:
    out = []
    for name in MODEL_CLASSES:
        marks = [pytest.mark.cuda] if name.startswith("Cuda") else []
        out += [pytest.param(name, m, id=f"{name}-{m}", marks=marks) for m in MODES]
    return out


@pytest.mark.parametrize(("name", "mode"), _params())
def test_forces_are_minus_energy_gradient(name: str, mode: str) -> None:
    kw, kind = CASES[name]
    tr, te = _var() if kind == "var" else _fixed()
    model: BaseModel = get_model_class(name)(**kw)
    model.fit(
        tr.coords,
        tr.z,
        energies=None if mode == "force_only" else tr.energies,
        forces=None if mode == "energy_only" else tr.forces,
    )
    if not model.supports_forces:
        pytest.skip(f"{name} does not predict forces in {mode} mode")

    R, Z = te.coords[0], te.z[0]
    E_full, F = model.predict([R], [Z])

    def energy(r: np.ndarray) -> float:
        E, _ = model.predict([r], [Z], compute_forces=False)
        return float(E[0])

    cuda = name.startswith("Cuda")  # float32 kernels: coarser step, looser tolerance
    # The energy-only predict path (compute_forces=False) gives the same energy as the full
    # energy+force path. CUDA: float32 solves at l2=1e-3 differ between paths by ~1e-3.
    np.testing.assert_allclose(
        energy(R), E_full[0], rtol=0, atol=(2e-2 if cuda else 1e-8) * max(abs(E_full[0]), 1)
    )
    dE = fd_jacobian(energy, R, eps=1e-2 if cuda else 1e-4)
    scale = max(np.abs(dE).max(), 1e-8)
    np.testing.assert_allclose(
        np.ravel(F), -dE.ravel(), rtol=0, atol=(5e-2 if cuda else 1e-4) * scale
    )
