"""Model behaviour the generic tests (save/load, forces = -dE/dR, golden replay) do not cover."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest

from kernelforge.kernels import global_ as global_kernels
from kernelforge.kernels import local as local_kernels
from kernelforge.models import (
    FCHL18KRRModel,
    GlobalKRRModel,
    GlobalRFFModel,
    LocalKRRModel,
)
from kernelforge.models.registry import get_model_class
from kernelforge.models.representations import compute_fchl19, compute_invdist
from tests.models.test_save_load import CASES, _fixed, _var

# Equivalence tests use a well-conditioned l2: with 1e-8 the coefficients are huge and BLAS
# summation order (OpenBLAS / Accelerate vs MKL) shows up at 1e-7..1e-5 of the result.
_WELL_CONDITIONED_LOCAL: dict[str, Any] = {**CASES["LocalKRRModel"][0], "l2": 1e-3}


def _slow_predict(model: Any, coords: list, z: list) -> tuple:
    """Prediction (baseline-subtracted) from full kernel matrices: K @ alpha."""
    n_test = len(coords)
    alpha = model._alpha
    if isinstance(model, LocalKRRModel):
        X, dX, Q, _, N = compute_fchl19(
            coords, z, model.elements, with_gradients=True, repr_params=model.repr_params
        )
        assert dX is not None
        train = (model._X_tr, model._dX_tr, model._Q_tr, model._N_tr)
        if model.training_mode_ == "force_only":
            F = -(local_kernels.kernel_hessian(X, dX, Q, N, *train, sigma=model.sigma) @ alpha)
            E = local_kernels.kernel_jacobian_t(X, Q, N, *train, sigma=model.sigma) @ alpha
            return E, F
        y = local_kernels.kernel_full(X, dX, Q, N, *train, sigma=model.sigma) @ alpha
        return y[:n_test], -y[n_test:]
    X, dX = compute_invdist(coords, model.eps, with_gradients=True)
    assert dX is not None
    if model.training_mode_ == "force_only":
        K_hess = global_kernels.kernel_hessian(X, dX, model._X_tr, model._dX_tr, sigma=model.sigma)
        K_jt = global_kernels.kernel_jacobian_t(X, model._X_tr, model._dX_tr, sigma=model.sigma)
        return K_jt @ alpha, -(K_hess @ alpha).ravel()
    y = global_kernels.kernel_full(X, dX, model._X_tr, model._dX_tr, sigma=model.sigma) @ alpha
    return y[:n_test], -y[n_test:]


@pytest.mark.parametrize("name", ["LocalKRRModel", "GlobalKRRModel"])
@pytest.mark.parametrize("mode", ["force_only", "energy_and_force"])
def test_fast_path_matches_full_kernel(name: str, mode: str, tmp_path: Path) -> None:
    """The alpha_desc (J^T alpha) fast path equals K @ alpha, and survives save/load."""
    kw, kind = CASES[name]
    # Well-conditioned l2: with 1e-8 the coefficients are huge and BLAS summation order
    # (OpenBLAS / Accelerate vs MKL) shows up at 1e-7 of the result.
    kw = {**kw, "l2": 1e-3}
    tr, te = _var() if kind == "var" else _fixed()
    model: Any = get_model_class(name)(**kw)
    model.fit(
        tr.coords,
        tr.z,
        energies=tr.energies if mode == "energy_and_force" else None,
        forces=tr.forces,
    )
    assert model._alpha_desc is not None
    E_fast, F_fast = model._predict(te.coords, te.z)
    E_slow, F_slow = _slow_predict(model, te.coords, te.z)
    for fast, slow in ((E_fast, E_slow), (F_fast, F_slow)):
        np.testing.assert_allclose(fast, slow, rtol=0, atol=1e-7 * np.abs(slow).max())

    model.save(tmp_path / "m.npz")
    assert type(model).load(tmp_path / "m.npz")._alpha_desc is not None


def test_unfitted_and_unlabelled_raise() -> None:
    tr, _ = _var()
    model = LocalKRRModel(**_WELL_CONDITIONED_LOCAL)
    with pytest.raises(RuntimeError, match="not fitted"):
        model.predict(tr.coords, tr.z)
    with pytest.raises(ValueError, match=r"energies.*forces"):
        model.fit(tr.coords, tr.z)


def test_force_layouts_equivalent() -> None:
    """Forces as a list of (n_atoms, 3), a (n_mols, n_atoms, 3) or a (n_mols, 3 n_atoms) array."""
    tr, te = _fixed()
    assert tr.forces is not None
    stacked = np.stack(tr.forces)
    layouts = [tr.forces, stacked, stacked.reshape(len(stacked), -1)]
    preds = []
    for forces in layouts:
        model = LocalKRRModel(**_WELL_CONDITIONED_LOCAL)
        model.fit(tr.coords, tr.z, energies=tr.energies, forces=forces)
        preds.append(model.predict(te.coords, te.z))
    for E, F in preds[1:]:  # equal up to OpenMP reduction order
        for got, ref in ((E, preds[0][0]), (F, preds[0][1])):
            np.testing.assert_allclose(
                got, ref, rtol=0, atol=1e-8 * float(np.max(np.abs(ref)))
            )  # OpenBLAS thread-reduction noise ~1e-9


@pytest.mark.parametrize("cls", [GlobalKRRModel, GlobalRFFModel])
def test_global_models_reject_variable_atom_count(cls: type) -> None:
    rng = np.random.default_rng(0)
    coords = [rng.standard_normal((5, 3)), rng.standard_normal((6, 3))]
    z_list = [np.ones(5, dtype=np.int32), np.ones(6, dtype=np.int32)]
    with pytest.raises(ValueError, match="same atom count"):
        cls(sigma=1.0, l2=1e-6).fit(coords, z_list, energies=np.array([1.0, 2.0]))


def test_fchl18_force_kernel_params_resolved() -> None:
    """Force training keeps use_atm, clamps cut_start >= 1, and fills in partial kernel_params.

    Partial ``kernel_params`` once left ``use_atm`` unset for the Hessian/full kernels.
    """
    tr, _ = _var()
    assert tr.forces is not None
    full = {"use_atm": True, "cut_start": 0.5, "cut_distance": 5.0, "fourier_order": 1}
    model = FCHL18KRRModel(sigma=2.5, l2=1e-3, kernel_params=full)
    model.fit(tr.coords[:6], tr.z[:6], forces=tr.forces[:6])
    assert model._kp_fit["use_atm"] is True
    assert model._kp_fit["cut_start"] >= 1.0

    partial = {"fourier_order": 1, "cut_distance": 5.0}
    model = FCHL18KRRModel(sigma=2.5, l2=1e-3, kernel_params=partial)
    model.fit(tr.coords[:6], tr.z[:6], forces=tr.forces[:6])
    assert model._kp_fit["use_atm"] is True
