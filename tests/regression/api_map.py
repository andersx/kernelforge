"""Map recorded v1.2.0 calls onto the current kernelforge API.

Every golden call was recorded as ``(module, fn, case, kwargs)`` against the v1 API
(see ``capture_golden.py``).  :func:`resolve` turns one recorded call into a
zero-argument callable against the *current* API plus an output transform, so a
rename / argument reorder / layout change is expressed here exactly once.  This
table is also the source for the CHANGELOG migration guide.
"""

from __future__ import annotations

import importlib
import json
from collections.abc import Callable
from typing import Any

Thunk = Callable[[], Any]


def _identity(out: Any) -> Any:
    return out


def _v1_call(module: str, fn: str, kwargs: dict[str, Any]) -> Thunk:
    f = getattr(importlib.import_module(f"kernelforge._ext.{module}"), fn)
    return lambda: f(**kwargs)


def _rfp_potrf_solve(module: str, kwargs: dict[str, Any], uplo: str) -> Thunk:
    mod = importlib.import_module(f"kernelforge._ext.{module}")

    def run() -> Any:
        K = kwargs["K_rfp"].clone()
        info = mod.rfp_potrf(K, kwargs["N"], l2=kwargs["l2"], uplo=uplo)
        rhs = kwargs["_rhs"].clone()
        mod.rfp_potrs(K, rhs, uplo=uplo)
        return (info, K, rhs)

    return run


def _model_fit_predict(kwargs: dict[str, Any], cls_name: str, mode: str) -> Thunk:
    import kernelforge.models as models

    def run() -> Any:
        cls = getattr(models, cls_name)
        m = cls(**json.loads(kwargs["ctor"]))
        m.fit(
            kwargs["coords_train"],
            kwargs["z_train"],
            energies=None if mode == "force_only" else kwargs["energies"],
            forces=None if mode == "energy_only" else kwargs["forces"],
        )
        out = m.predict(kwargs["coords_test"], kwargs["z_test"])
        out = out if isinstance(out, tuple) else (out,)
        import numpy as np

        return tuple(np.asarray(o) for o in out if o is not None)

    return run


def resolve(
    module: str, fn: str, case: str, kwargs: dict[str, Any]
) -> tuple[Thunk, Callable[[Any], Any]]:
    """Return (thunk, output_transform) reproducing a recorded v1 call."""
    if module in ("models", "cuda_models"):
        return _model_fit_predict(kwargs, fn, case), _identity
    if module == "cuda_global_kernels" and fn == "rfp_potrf":
        return _rfp_potrf_solve(module, kwargs, uplo=case.removeprefix("uplo_")), _identity
    if module == "kernelmath" and fn == "cho_solve_rfp":
        kwargs = {**kwargs, "K_rfp": kwargs["K_rfp"].copy()}  # overwritten in place
    return _v1_call(module, fn, kwargs), _identity
