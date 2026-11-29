"""Golden-output regression tests against the v1.2.0 reference outputs.

Replays every call recorded by ``capture_golden.py`` through ``api_map.resolve`` and
compares the result with the stored v1.2.0 output.  This guards the 2.0 cleanup
(renames, argument reordering, refactors) against silent numerical changes.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from tests.regression import api_map

GOLDEN_DIR = Path(__file__).parent / "golden"

# (rtol, atol relative to max|ref|) by category.  Measured run-to-run noise of the
# v1.2.0 build (3 replays, OpenMP reductions on CPU, atomics on GPU):
#   float64 CPU/GPU 1e-15 | float32 GPU 3e-7 | CPU models 1e-15 | CUDA models 1e-3.
# Tolerances leave headroom for legitimate summation-order changes during refactors.
# The goldens were recorded with MKL; CI replays them with OpenBLAS (Linux) and
# Accelerate (macOS). Kernels agree to ~1e-12 across vendors, but model fits go through
# linear solves whose conditioning amplifies BLAS rounding (measured: 5e-7 of max|ref|
# for LocalRFFModel energy+force on macOS), so CPU models get a looser tolerance.
TOL_F64 = (1e-10, 1e-12)
TOL_F32 = (1e-5, 1e-6)
TOL_MODEL_CPU = (1e-4, 1e-6)
TOL_MODEL_CUDA = (5e-3, 1e-3)


def _cases() -> list[Any]:
    params = []
    for meta_path in sorted(GOLDEN_DIR.glob("*.json")):
        meta = json.loads(meta_path.read_text())
        module = meta["module"]
        marks = [pytest.mark.cuda] if module.startswith("cuda") else []
        for call in meta["calls"]:
            cid = f"{module}::{call['fn']}.{call['case']}"
            params.append(pytest.param(module, call, id=cid, marks=marks))
    return params


_NPZ: dict[str, Any] = {}


def _npz(module: str) -> Any:
    if module not in _NPZ:
        _NPZ[module] = np.load(GOLDEN_DIR / f"{module}.npz", allow_pickle=False)
    return _NPZ[module]


def _load(module: str, desc: dict[str, Any]) -> Any:
    kind = desc["kind"]
    if kind == "scalar":
        return desc["value"]
    if kind == "array":
        return np.array(_npz(module)[desc["key"]])
    if kind == "tensor":
        import torch

        arr = np.array(_npz(module)[desc["key"]])
        return torch.from_numpy(arr).to(getattr(torch, desc["dtype"])).cuda()
    items = [_load(module, d) for d in desc["items"]]
    return items if kind == "list" else tuple(items)


def _to_numpy(x: Any) -> Any:
    if hasattr(x, "detach") and hasattr(x, "cpu"):
        return x.detach().cpu().numpy()
    if isinstance(x, (list, tuple)):
        return type(x)(_to_numpy(v) for v in x)
    return x


def _tol(module: str, ref: np.ndarray) -> tuple[float, float]:
    if module == "models":
        return TOL_MODEL_CPU
    if module == "cuda_models":
        return TOL_MODEL_CUDA
    return TOL_F32 if ref.dtype == np.float32 else TOL_F64


def _compare(module: str, got: Any, ref: Any, path: str = "out") -> None:
    if got is api_map.UNCOMPARABLE:  # a documented v1 bug fix (see api_map._V1_MODEL_BUGS)
        return
    if isinstance(ref, (list, tuple)):
        assert isinstance(got, (list, tuple)), f"{path}: expected sequence, got {type(got)}"
        assert len(got) == len(ref), f"{path}: length {len(got)} != {len(ref)}"
        for i, (g, r) in enumerate(zip(got, ref, strict=True)):
            _compare(module, g, r, f"{path}[{i}]")
        return
    if isinstance(ref, np.ndarray):
        g = np.asarray(got)
        assert g.shape == ref.shape, f"{path}: shape {g.shape} != {ref.shape}"
        if ref.dtype.kind in "iub":
            np.testing.assert_array_equal(g, ref, err_msg=path)
            return
        rtol, atol = _tol(module, ref)
        scale = float(np.max(np.abs(ref))) if ref.size else 1.0
        np.testing.assert_allclose(g, ref, rtol=rtol, atol=atol * max(scale, 1.0), err_msg=path)
        return
    if isinstance(ref, float):
        assert got == pytest.approx(ref, rel=1e-9, abs=1e-12), path
        return
    assert got == ref, f"{path}: {got!r} != {ref!r}"


@pytest.mark.parametrize(("module", "call"), _cases())
def test_golden(module: str, call: dict[str, Any]) -> None:
    # v1 defaults are passed explicitly so default changes in 2.0 do not mask
    # (or fake) numerical differences.
    kwargs = {
        **call.get("v1_defaults", {}),
        **{k: _load(module, d) for k, d in call["args"].items()},
    }
    thunk, transform = api_map.resolve(module, call["fn"], call["case"], kwargs)
    got = transform(_to_numpy(thunk()))
    ref = _load(module, call["out"])
    ref = _to_numpy(ref)
    _compare(module, got, ref)
