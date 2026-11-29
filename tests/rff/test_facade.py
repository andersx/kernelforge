"""kernelforge.rff elemental wrappers: atomic numbers + ``elements`` -> compiled index API."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from kernelforge import rff
from kernelforge._ext import rff as _ext
from kernelforge.datasets import load_small_mols_mini
from kernelforge.models.representations import compute_fchl19

ELEMENTS = [1, 6, 7, 8]
D = 16


@pytest.fixture(scope="module")
def data() -> dict[str, Any]:
    tr, _ = load_small_mols_mini(n_train=4)
    X, dX, _, _, _ = compute_fchl19(
        tr.coords, tr.z, ELEMENTS, with_gradients=True, repr_params={"nRs2": 4, "nRs3": 3}
    )
    assert dX is not None
    assert tr.energies is not None
    assert tr.forces is not None
    rng = np.random.default_rng(0)
    rep = X.shape[2]
    return {
        "X": X,
        "dX": dX.reshape(*X.shape, X.shape[1], 3),
        "Z": tr.z,
        "W": rng.standard_normal((len(ELEMENTS), rep, D)),
        "b": rng.uniform(0, 2 * np.pi, (len(ELEMENTS), D)),
        "Y": np.asarray(tr.energies, dtype=np.float64),
        "dY": -np.concatenate([np.asarray(f).ravel() for f in tr.forces]),
    }


CASES = {
    "features_elemental": ("X",),
    "gradient_elemental": ("X", "dX"),
    "full_elemental": ("X", "dX"),
    "gramian_elemental": ("X", "Y"),
    "gramian_elemental_rfp": ("X", "Y"),
    "gradient_gramian_elemental": ("X", "dX", "dY"),
    "gradient_gramian_elemental_rfp": ("X", "dX", "dY"),
    "full_gramian_elemental": ("X", "dX", "Y", "dY"),
    "full_gramian_elemental_rfp": ("X", "dX", "Y", "dY"),
}


@pytest.mark.parametrize("name", list(CASES))
def test_wrapper_matches_compiled(name: str, data: dict[str, Any]) -> None:
    inputs = CASES[name]
    rep = [data[k] for k in inputs if k in ("X", "dX")]
    targets = [data[k] for k in inputs if k in ("Y", "dY")]
    idx = rff.element_indices(data["Z"], ELEMENTS)
    got = getattr(rff, name)(*rep, data["Z"], data["W"], data["b"], *targets, elements=ELEMENTS)
    want = getattr(_ext, name)(*rep, idx, data["W"], data["b"], *targets)
    for g, w in zip(
        got if isinstance(got, tuple) else (got,),
        want if isinstance(want, tuple) else (want,),
        strict=True,
    ):
        np.testing.assert_array_equal(g, w)


def test_padded_z_matches_list() -> None:
    padded = np.array([[8, 1, 1, 0], [6, 1, 0, 0]], dtype=np.int32)
    as_list = [np.array([8, 1, 1]), np.array([6, 1])]
    for a, b in zip(
        rff.element_indices(padded, ELEMENTS), rff.element_indices(as_list, ELEMENTS), strict=True
    ):
        np.testing.assert_array_equal(a, b)
    np.testing.assert_array_equal(rff.element_indices(as_list, ELEMENTS)[0], [3, 0, 0])


def test_unknown_element_raises() -> None:
    with pytest.raises(ValueError, match=r"atomic numbers \[16\] are not in elements"):
        rff.element_indices([np.array([1, 16])], ELEMENTS)
