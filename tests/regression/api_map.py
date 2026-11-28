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


# ---------------------------------------------------------------------------
# v1 -> v2 table.  Each entry: new callable path, parameter renames (old -> new),
# optional kwarg transform and output transform.  Doubles as the migration guide.
# ---------------------------------------------------------------------------

_SWAP_UPLO = {"U": "L", "L": "U", "u": "L", "l": "U"}


def _uplo_v1_to_v2(kw: dict[str, Any]) -> dict[str, Any]:
    """v1 full_to_rfp/rfp_to_full flipped UPLO for C order; v2 takes LAPACK flags."""
    if "uplo" in kw:
        kw = {**kw, "uplo": _SWAP_UPLO[kw["uplo"]]}
    return kw


class V2:
    def __init__(
        self,
        target: str,
        rename: dict[str, str] | None = None,
        kw: Callable[[dict[str, Any]], dict[str, Any]] | None = None,
        out: Callable[[Any], Any] | None = None,
        note: str = "",
    ) -> None:
        self.target, self.rename, self.kw, self.out, self.note = (
            target,
            rename or {},
            kw,
            out,
            note,
        )

    def thunk(self, kwargs: dict[str, Any]) -> Thunk:
        module, fn = self.target.rsplit(".", 1)
        f = getattr(importlib.import_module(module), fn)
        kw = {self.rename.get(k, k): v for k, v in kwargs.items()}
        if self.kw is not None:
            kw = self.kw(kw)
        return lambda: f(**kw)


V2_MAP: dict[str, V2] = {
    "kernelmath.solve_cholesky": V2("kernelforge.linalg.solve_cholesky", {"regularize": "l2"}),
    "kernelmath.cho_solve_rfp": V2(
        "kernelforge.linalg.solve_cholesky_rfp", note="no longer overwrites K_rfp (overwrite_K)"
    ),
    "kernelmath.full_to_rfp": V2(
        "kernelforge.linalg.full_to_rfp", kw=_uplo_v1_to_v2, note="uplo is a LAPACK flag"
    ),
    "kernelmath.rfp_to_full": V2(
        "kernelforge.linalg.rfp_to_full",
        {"ARF": "A_rfp"},
        kw=_uplo_v1_to_v2,
        note="uplo is a LAPACK flag",
    ),
    "kernelmath.solve_qr": V2("kernelforge.linalg.solve_qr"),
    "kernelmath.solve_svd": V2("kernelforge.linalg.solve_svd"),
    "kernelmath.condition_number_ge": V2("kernelforge.linalg.condition_number"),
    "kernelmath.get_blas_info": V2("kernelforge.linalg.blas_info"),
}


def resolve(
    module: str, fn: str, case: str, kwargs: dict[str, Any]
) -> tuple[Thunk, Callable[[Any], Any]]:
    """Return (thunk, output_transform) reproducing a recorded v1 call."""
    if module in ("models", "cuda_models"):
        return _model_fit_predict(kwargs, fn, case), _identity
    if module == "cuda_global_kernels" and fn == "rfp_potrf":
        return _rfp_potrf_solve(module, kwargs, uplo=case.removeprefix("uplo_")), _identity
    entry = V2_MAP.get(f"{module}.{fn}")
    if entry is not None:
        return entry.thunk(kwargs), entry.out or _identity
    return _v1_call(module, fn, kwargs), _identity
