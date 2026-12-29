"""Every model, in every training mode, predicts forces that are minus its energy gradient,
and reproduces the labels it was trained on.

The first is the physical contract MD relies on (F = -dE/dR). It is checked against central
differences of the model's own energy predictions, so it catches a wrong sign or a
missing term in any of the indirect predictions (forces of energy-only models, energies
of force-only models), which a parity test against reference data only does loosely.

The second catches labels fitted with the wrong relative sign (e.g. energies and +F in
one system), which still gives a self-consistent F = -dE/dR model but a bad fit.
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
    scale = max(float(np.max(np.abs(dE))), 1e-8)
    np.testing.assert_allclose(
        np.ravel(F), -dE.ravel(), rtol=0, atol=(5e-2 if cuda else 1e-4) * scale
    )


@pytest.mark.parametrize(("name", "mode"), _params())
def test_fit_reproduces_training_labels(name: str, mode: str) -> None:
    """At small l2 every model interpolates its training labels, through ``predict`` and
    through the stored training predictions, with slope ~1 for each trained quantity.
    CUDA models run in float32 at l2=1e-3, which shrinks the fit (slopes 0.7-1)."""
    kw, kind = CASES[name]
    if "d_rff" in kw:  # enough features to interpolate a few hundred force labels
        kw = {**kw, "d_rff": 2048}
    tr, _ = _var() if kind == "var" else _fixed()
    model: BaseModel = get_model_class(name)(**kw)
    E = None if mode == "force_only" else tr.energies
    F = None if mode == "energy_only" else tr.forces
    model.fit(tr.coords, tr.z, energies=E, forces=F)
    if F is not None and not model.supports_forces:
        pytest.skip(f"{name} does not predict forces in {mode} mode")

    scores = {
        "predict": model.score(tr.coords, tr.z, energies=E, forces=F),
        "stored": model._compute_train_score(),
    }
    lo, hi = (0.6, 1.1) if name.startswith("Cuda") else (0.99, 1.01)
    for path, score in scores.items():
        assert set(score) == {k for k, v in (("energy", E), ("force", F)) if v is not None}
        for quantity, s in score.items():
            assert lo < s.slope < hi, f"{path} {quantity}: {s}"
