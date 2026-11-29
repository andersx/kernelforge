"""Capture golden outputs for every public kernelforge function.

Run this ONCE against the pre-2.0 (v1.2.0) code base to record reference outputs::

    <baseline-venv>/bin/python tests/regression/capture_golden.py --out tests/regression/golden

For every function declared in the v1 ``.pyi`` stubs it builds keyword arguments
from a per-module *context* of consistent, seeded inputs (matching by parameter
name), calls the function, and stores inputs + outputs in ``golden/<module>.npz``
with call metadata in ``golden/<module>.json``.  ``test_golden.py`` replays the
stored inputs through the current API (via ``api_map.py``) and compares.

Functions that cannot be called automatically are listed in the JSON under
``"skipped"`` with a reason, so coverage gaps are explicit.
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import importlib
import json
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np

STUB_DIR_DEFAULT = Path(__file__).resolve().parents[2] / "python" / "kernelforge"

# ---------------------------------------------------------------------------
# Deterministic synthetic molecules
# ---------------------------------------------------------------------------


def make_molecules(
    seed: int, sizes: list[int], elements: list[int]
) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """Random but physically sane molecules (min interatomic distance 0.9 Å)."""
    rng = np.random.default_rng(seed)
    coords_list, z_list = [], []
    for n in sizes:
        pts: list[np.ndarray] = []
        while len(pts) < n:
            p = rng.uniform(-1.6, 1.6, size=3)
            if all(np.linalg.norm(p - q) > 0.9 for q in pts):
                pts.append(p)
        coords_list.append(np.asarray(pts, dtype=np.float64))
        z = rng.choice(elements, size=n).astype(np.int32)
        z[0] = elements[-1]  # ensure heavy atom present
        z_list.append(z)
    return coords_list, z_list


def pad(coords_list: list[np.ndarray], z_list: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    nm = len(coords_list)
    m = max(len(z) for z in z_list)
    R = np.zeros((nm, m, 3))
    Z = np.zeros((nm, m), dtype=np.int32)
    for i, (c, z) in enumerate(zip(coords_list, z_list, strict=True)):
        R[i, : len(z)] = c
        Z[i, : len(z)] = z
    return R, Z


ELEMENTS = [1, 6, 8]
SMALL_FCHL19 = {"nRs2": 4, "nRs3": 3}


def _rng(seed: int) -> np.random.Generator:
    return np.random.default_rng(seed)


# ---------------------------------------------------------------------------
# Contexts (named, consistent inputs per module) — built with the v1 API
# ---------------------------------------------------------------------------


def ctx_invdist_global() -> dict[str, Any]:
    from kernelforge.models.global_krr import _build_repr

    c1, _ = make_molecules(1, [4] * 3, ELEMENTS)
    c2, _ = make_molecules(2, [4] * 4, ELEMENTS)
    X1, dX1 = _build_repr(c1, 1e-12, with_gradients=True)
    X2, dX2 = _build_repr(c2, 1e-12, with_gradients=True)
    return {"X1": X1, "dX1": dX1, "X2": X2, "dX2": dX2}


def ctx_global_kernels() -> dict[str, Any]:
    from kernelforge import global_kernels as gk

    c = ctx_invdist_global()
    n2, D, _ = c["dX2"].shape
    r = _rng(11)
    alpha_F = r.normal(size=(n2, D))
    alpha_desc = gk.kernel_gaussian_compute_alpha_desc(c["dX2"], alpha_F)
    c.update(
        X=c["X2"],
        dX=c["dX2"],
        sigma=1.3,
        alpha=alpha_F,
        X_q=c["X1"],
        dX_q=c["dX1"],
        X_t=c["X2"],
        alpha_desc=alpha_desc,
        alpha_desc_F=alpha_desc,
        alpha_E=r.normal(size=n2),
    )
    return c


def ctx_local_fchl19() -> dict[str, Any]:
    from kernelforge.models.representations import compute_fchl19

    c1, z1 = make_molecules(3, [3, 5, 4], ELEMENTS)
    c2, z2 = make_molecules(4, [4, 3, 5, 4], ELEMENTS)
    X1, dX1, Q1, Qr1, N1 = compute_fchl19(c1, z1, ELEMENTS, True, SMALL_FCHL19)
    X2, dX2, Q2, Qr2, N2 = compute_fchl19(c2, z2, ELEMENTS, True, SMALL_FCHL19)
    return {
        "coords1": c1, "z1": z1, "coords2": c2, "z2": z2,
        "X1": X1, "dX1": dX1, "Q1": Q1, "Qidx1": Qr1, "N1": N1,
        "X2": X2, "dX2": dX2, "Q2": Q2, "Qidx2": Qr2, "N2": N2,
    }  # fmt: skip


def ctx_local_kernels() -> dict[str, Any]:
    from kernelforge import local_kernels as lk

    c = ctx_local_fchl19()
    r = _rng(12)
    alpha_F = r.normal(size=3 * int(c["N2"].sum()))
    alpha_desc = lk.kernel_gaussian_local_compute_alpha_desc(c["dX2"], c["Q2"], c["N2"], alpha_F)
    c.update(
        X=c["X2"], dX=c["dX2"], Q=c["Q2"], N=c["N2"], sigma=2.0,
        alpha=alpha_F, alpha_desc=alpha_desc, alpha_desc_F=alpha_desc,
        alpha_E=r.normal(size=len(c["N2"])),
    )  # fmt: skip
    return c


def ctx_fchl18() -> dict[str, Any]:
    from kernelforge import fchl18_repr

    c1, z1 = make_molecules(5, [3, 4, 2], ELEMENTS)
    c2, z2 = make_molecules(6, [4, 3, 4, 2], ELEMENTS)
    X1, N1, NN1 = fchl18_repr.generate(c1, z1, max_size=4, cut_distance=5.0)
    X2, N2, NN2 = fchl18_repr.generate(c2, z2, max_size=4, cut_distance=5.0)
    r = _rng(13)
    return {
        "X1": X1, "N1": N1, "NN1": NN1, "X2": X2, "N2": N2, "NN2": NN2,
        "X": X2, "N": N2, "NN": NN2,
        "coords_A": c1[1], "Z_A": z1[1],
        "coords_A_list": c1, "Z_A_list": z1, "coords_B_list": c2, "Z_B_list": z2,
        "coords_list": c2, "Z_list": z2,
        "coords_train_list": c2, "Z_train_list": z2,
        "X_test": X1, "N_test": N1, "NN_test": NN1,
        "alpha_E": r.normal(size=len(c2)),
        "alpha_F": r.normal(size=3 * sum(len(z) for z in z2)),
        "sigma": 2.5,
        # CUDA-style padded coordinates
        "coords1": pad(c1, z1)[0], "Z1": pad(c1, z1)[1],
        "coords2": pad(c2, z2)[0], "Z2": pad(c2, z2)[1],
        "coords": pad(c2, z2)[0], "Z": pad(c2, z2)[1],
        "X_train": X2, "N_train": N2, "NN_train": NN2,
        "coords_train": pad(c2, z2)[0], "Z_train": pad(c2, z2)[1],
        "alpha": r.normal(size=len(c2)),
    }  # fmt: skip


def ctx_fchl18_repr() -> dict[str, Any]:
    c, z = make_molecules(7, [3, 5, 4], ELEMENTS)
    return {"coords_list": c, "nuclear_z_list": z, "max_size": 5}


def ctx_fchl19_repr() -> dict[str, Any]:
    c, z = make_molecules(8, [5], ELEMENTS)
    return {
        "coords": c[0], "nuclear_z": z[0], "elements": ELEMENTS,
        "nelements": 3, "nbasis2": 24, "nbasis3": 20, "nabasis": 2,
    }  # fmt: skip


def ctx_invdist() -> dict[str, Any]:
    c, _ = make_molecules(9, [5], ELEMENTS)
    return {"R": c[0], "N": 5, "i": 1, "j": 3}


def ctx_kernelmath() -> dict[str, Any]:
    from kernelforge import kernelmath

    r = _rng(14)
    B = r.normal(size=(6, 6))
    K = B @ B.T + 6 * np.eye(6)
    A = r.normal(size=(8, 5))
    return {
        "K": K, "y": r.normal(size=6), "regularize": 1e-6, "l2": 1e-6,
        "K_rfp": kernelmath.full_to_rfp(K, uplo="L"), "ARF": kernelmath.full_to_rfp(K), "n": 6,
        "A": A, "y_ls": r.normal(size=8),
    }  # fmt: skip


def ctx_kitchen_sinks() -> dict[str, Any]:
    r = _rng(15)
    n, ncoords, rep, D, nel = 6, 9, 5, 16, 3
    sizes = [3, 2, 4, 3]
    m = max(sizes)
    Xe = np.zeros((len(sizes), m, rep))
    dXe = np.zeros((len(sizes), m, rep, m, 3))
    Q = []
    for i, s in enumerate(sizes):
        Xe[i, :s] = r.normal(size=(s, rep))
        dXe[i, :s, :, :s, :] = r.normal(size=(s, rep, s, 3))
        Q.append(r.integers(0, nel, size=s).astype(np.int32))
    return {
        "global": {
            "X": r.normal(size=(n, rep)), "dX": r.normal(size=(n, ncoords, rep)),
            "W": r.normal(size=(rep, D)), "b": r.uniform(0, 2 * np.pi, size=D),
            "Y": r.normal(size=n), "F": r.normal(size=n * ncoords),
        },
        "elemental": {
            "X": Xe, "dX": dXe, "Q": Q,
            "W": r.normal(size=(nel, rep, D)), "b": r.uniform(0, 2 * np.pi, size=(nel, D)),
            "Y": r.normal(size=len(sizes)), "F": r.normal(size=3 * sum(sizes)),
        },
    }  # fmt: skip


# ---------------------------------------------------------------------------
# Stub parsing and auto-calling
# ---------------------------------------------------------------------------


def stub_signatures(stub: Path) -> dict[str, list[tuple[str, bool]]]:
    """Map function name -> [(param, has_default)] from a .pyi stub."""
    tree = ast.parse(stub.read_text())
    out: dict[str, list[tuple[str, bool]]] = {}
    for node in tree.body:
        if isinstance(node, ast.FunctionDef):
            a = node.args
            nd = len(a.args) - len(a.defaults)
            params = [(x.arg, i >= nd) for i, x in enumerate(a.args)]
            params += [
                (x.arg, d is not None) for x, d in zip(a.kwonlyargs, a.kw_defaults, strict=True)
            ]
            out[node.name] = params
    return out


class Store:
    """Accumulates arrays (npz) and call metadata (json) for one module."""

    def __init__(self) -> None:
        self.arrays: dict[str, np.ndarray] = {}
        self._by_hash: dict[tuple[str, tuple[int, ...], bytes], str] = {}
        self.calls: list[dict[str, Any]] = []
        self.skipped: dict[str, str] = {}

    def _array(self, key: str, arr: np.ndarray) -> str:
        """Store arr once per unique content; return the npz key holding it."""
        arr = np.ascontiguousarray(arr)
        h = (arr.dtype.str, arr.shape, hashlib.sha256(arr.tobytes()).digest())
        if h not in self._by_hash:
            self._by_hash[h] = key
            self.arrays[key] = arr
        return self._by_hash[h]

    def _put(self, key: str, value: Any) -> Any:
        """Store value, returning a JSON description."""
        torch = sys.modules.get("torch")
        if torch is not None and isinstance(value, torch.Tensor):
            k = self._array(key, value.detach().cpu().numpy())
            return {"kind": "tensor", "key": k, "dtype": str(value.dtype).removeprefix("torch.")}
        if isinstance(value, np.ndarray):
            return {"kind": "array", "key": self._array(key, value)}
        if (
            isinstance(value, (list, tuple))
            and value
            and all(
                isinstance(v, np.ndarray) or (torch is not None and isinstance(v, torch.Tensor))
                for v in value
            )
        ):
            kind = "list" if isinstance(value, list) else "tuple"
            return {
                "kind": kind,
                "items": [self._put(f"{key}.{i}", v) for i, v in enumerate(value)],
            }
        if isinstance(value, tuple):
            return {
                "kind": "tuple",
                "items": [self._put(f"{key}.{i}", v) for i, v in enumerate(value)],
            }
        if isinstance(value, (bool, int, float, str)) or value is None:
            return {"kind": "scalar", "value": value}
        if isinstance(value, (np.integer, np.floating)):
            return {"kind": "scalar", "value": value.item()}
        if isinstance(value, list):
            return {"kind": "scalar", "value": value}
        msg = f"unsupported value type {type(value)} for {key}"
        raise TypeError(msg)

    def record(self, fn: str, case: str, kwargs: dict[str, Any], out: Any, **meta: Any) -> None:
        cid = f"{fn}.{case}"
        args = {k: self._put(f"{cid}.in.{k}", v) for k, v in kwargs.items()}
        self.calls.append(
            {"fn": fn, "case": case, "args": args, "out": self._put(f"{cid}.out", out), **meta}
        )


def to_device(ctx: dict[str, Any], dtype_f: Any) -> dict[str, Any]:
    """Convert numpy context to CUDA tensors (floats -> dtype_f, ints -> int32)."""
    import torch

    def conv(v: Any) -> Any:
        if isinstance(v, np.ndarray):
            t = torch.from_numpy(np.ascontiguousarray(v))
            t = t.to(dtype_f) if v.dtype.kind == "f" else t.to(torch.int32)
            return t.cuda()
        return v

    return {k: conv(v) for k, v in ctx.items()}


def auto_call(
    store: Store,
    mod: Any,
    sigs: dict[str, list[tuple[str, bool]]],
    ctx: dict[str, Any],
    fn: str,
    case: str = "default",
    extra: dict[str, Any] | None = None,
    alias: dict[str, str] | None = None,
    call: Callable[[Callable[..., Any], dict[str, Any]], Any] | None = None,
    **meta: Any,
) -> None:
    params = sigs[fn]
    alias = alias or {}
    extra = extra or {}
    kwargs: dict[str, Any] = {}
    for p, has_default in params:
        src = alias.get(p, p)
        if p in extra:
            kwargs[p] = extra[p]
        elif src in ctx:
            kwargs[p] = ctx[src]
        elif not has_default:
            store.skipped[f"{fn}.{case}"] = f"no context value for required param {p!r}"
            return
    f = getattr(mod, fn)
    try:
        out = call(f, kwargs) if call else f(**kwargs)
    except Exception as e:  # noqa: BLE001 — record and continue
        store.skipped[f"{fn}.{case}"] = f"raised {type(e).__name__}: {e}"
        return
    store.record(fn, case, kwargs, out, **meta)


# ---------------------------------------------------------------------------
# Per-module capture plans
# ---------------------------------------------------------------------------

FCHL18_VARIANTS: dict[str, dict[str, Any]] = {
    "default": {},
    "atm_on": {"use_atm": True},
    "atm_off": {"use_atm": False},
    "alchemy": {"use_alchemy": True},
    "nondefault": {"two_body_power": 4.0, "three_body_width": 2.0, "cut_start": 0.8,
                   "cut_distance": 4.0, "fourier_order": 2},
}  # fmt: skip


def plan_cpu(stub_dir: Path) -> dict[str, Store]:
    stores: dict[str, Store] = {}

    def run(modname: str, ctx: dict[str, Any], body: Callable[..., None] | None = None) -> None:
        mod = importlib.import_module(f"kernelforge.{modname}")
        sigs = stub_signatures(stub_dir / f"{modname}.pyi")
        st = stores.setdefault(modname, Store())
        if body is not None:
            body(st, mod, sigs, ctx)
        else:
            for fn in sigs:
                auto_call(st, mod, sigs, ctx, fn)

    run("global_kernels", ctx_global_kernels())
    run("local_kernels", ctx_local_kernels())

    def fchl18_body(st: Store, mod: Any, sigs: Any, ctx: dict[str, Any]) -> None:
        for fn in sigs:
            for case, extra in FCHL18_VARIANTS.items():
                auto_call(st, mod, sigs, ctx, fn, case=case, extra=extra)

    run("fchl18_kernel", ctx_fchl18(), fchl18_body)
    run("fchl18_repr", ctx_fchl18_repr())

    def fchl19_body(st: Store, mod: Any, sigs: Any, ctx: dict[str, Any]) -> None:
        for fn in sigs:
            auto_call(st, mod, sigs, ctx, fn)
            if fn != "compute_rep_size":
                auto_call(st, mod, sigs, ctx, fn, case="small", extra=dict(SMALL_FCHL19))

    run("fchl19_repr", ctx_fchl19_repr(), fchl19_body)

    def fchl19v2_body(st: Store, mod: Any, sigs: Any, ctx: dict[str, Any]) -> None:
        auto_call(st, mod, sigs, ctx, "compute_rep_size")
        variants = {
            "default": {},
            "small": dict(SMALL_FCHL19),
            "minus": {"nRs3_minus": 3, **SMALL_FCHL19},
            "cosine": {"nCosine": 2, **SMALL_FCHL19},
        }
        for fn in ("generate", "generate_and_gradients"):
            for case, extra in variants.items():
                auto_call(st, mod, sigs, ctx, fn, case=case, extra=extra)

    run("fchl19v2_repr", ctx_fchl19_repr(), fchl19v2_body)
    run("invdist_repr", ctx_invdist())

    def kernelmath_body(st: Store, mod: Any, sigs: Any, ctx: dict[str, Any]) -> None:
        inplace = {"cho_solve_rfp": "K_rfp"}
        for fn in sigs:
            if fn == "get_blas_info":
                continue
            if fn in inplace:
                key = inplace[fn]

                def call(f: Callable[..., Any], kw: dict[str, Any], key: str = key) -> Any:
                    kw = {**kw, key: kw[key].copy()}
                    return f(**kw)

                auto_call(st, mod, sigs, ctx, fn, call=call)
            else:
                alias = {"K": "K", "A": "K"} if fn == "condition_number_ge" else None
                if fn in ("full_to_rfp", "condition_number_ge"):
                    alias = {"A": "K"}
                if fn in ("solve_qr", "solve_svd"):
                    alias = {"y": "y_ls"}
                auto_call(st, mod, sigs, ctx, fn, alias=alias)
        st.skipped["get_blas_info.default"] = "environment-dependent string; smoke-tested only"

    run("kernelmath", ctx_kernelmath(), kernelmath_body)

    def ks_body(st: Store, mod: Any, sigs: Any, ctx: dict[str, Any]) -> None:
        for fn in sigs:
            sub = ctx["elemental"] if "elemental" in fn else ctx["global"]
            auto_call(st, mod, sigs, sub, fn)

    run("kitchen_sinks", ctx_kitchen_sinks(), ks_body)
    return stores


def plan_cuda(stub_dir: Path) -> dict[str, Store]:
    import torch

    stores: dict[str, Store] = {}

    def run(modname: str, ctx: dict[str, Any], body: Callable[..., None] | None = None) -> None:
        try:
            mod = importlib.import_module(f"kernelforge.{modname}")
        except ImportError as e:
            print(f"  {modname}: not importable ({e})")
            return
        sigs = stub_signatures(stub_dir / f"{modname}.pyi")
        st = stores.setdefault(modname, Store())
        if body is not None:
            body(st, mod, sigs, ctx)
        else:
            for fn in sigs:
                auto_call(st, mod, sigs, ctx, fn)

    f32, f64 = torch.float32, torch.float64

    # -- global (float32) --------------------------------------------------
    g = ctx_global_kernels()
    run("cuda_global_kernels", to_device(dict(g), f32), _cuda_global_body)

    # -- local (float32) ---------------------------------------------------
    lc = ctx_local_kernels()
    lctx = to_device(lc, f32)
    lctx.update(
        X_q=lctx["X1"], dX_q=lctx["dX1"], Q_q=lctx["Q1"], N_q=lctx["N1"],
        X_t=lctx["X2"], Q_t=lctx["Q2"], N_t=lctx["N2"],
        alpha_F=lctx["alpha"],
    )  # fmt: skip
    run("cuda_local_kernels", lctx, _cuda_local_body)

    # -- fchl18 (float64 default; also float32) -------------------------------
    fc = ctx_fchl18()
    fc_np = {k: v for k, v in fc.items() if isinstance(v, np.ndarray)}
    for dt, tag in ((f64, "f64"), (f32, "f32")):
        dctx = to_device(fc_np, dt)
        dctx["sigma"] = fc["sigma"]

        def body(st: Store, mod: Any, sigs: Any, ctx: dict[str, Any], tag: str = tag) -> None:
            for fn in sigs:
                if fn in ("set_three_body_weight_mode", "get_three_body_weight_mode"):
                    continue
                for case, extra in FCHL18_VARIANTS.items():
                    alias = {"alpha": "alpha_E"} if fn == "kernel_gaussian_matvec" else None
                    c = ctx
                    if fn == "kernel_gaussian_gradient":  # single query molecule only
                        c = {
                            **ctx,
                            **{k: ctx[k][1:2] for k in ("X1", "N1", "NN1", "coords1", "Z1")},
                        }
                    auto_call(st, mod, sigs, c, fn, case=f"{tag}.{case}", extra=extra, alias=alias)

        run("cuda_fchl18_kernel", dctx, body)

    # -- fchl18 repr -------------------------------------------------------
    rc = ctx_fchl18_repr()
    R, Z = pad(rc["coords_list"], rc["nuclear_z_list"])
    N = np.array([len(z) for z in rc["nuclear_z_list"]], dtype=np.int32)
    for dt, tag in ((f64, "f64"), (f32, "f32")):
        rctx = to_device({"coords": R, "Z": Z, "N": N}, dt)

        def rbody(st: Store, mod: Any, sigs: Any, ctx: dict[str, Any], tag: str = tag) -> None:
            for fn in sigs:
                auto_call(st, mod, sigs, ctx, fn, case=tag)

        run("cuda_fchl18_repr", rctx, rbody)

    # -- fchl19 repr (element indices) --------------------------------------
    c1 = lc["coords1"]
    R1, Z1 = pad(c1, lc["z1"])
    elem_idx = {e: i for i, e in enumerate(ELEMENTS)}
    Qidx = np.zeros_like(Z1)
    for i, z in enumerate(lc["z1"]):
        Qidx[i, : len(z)] = [elem_idx[int(v)] for v in z]
    fctx = to_device({"coords": R1, "Q": Qidx, "N": lc["N1"]}, f32)
    fctx["nelements"] = len(ELEMENTS)

    def f19body(st: Store, mod: Any, sigs: Any, ctx: dict[str, Any]) -> None:
        for fn in sigs:
            if fn.endswith("_md_single"):
                one = {"coords": ctx["coords"][:1], "Q": ctx["Q"][:1], "N": ctx["N"][:1],
                       "nelements": ctx["nelements"]}  # fmt: skip
                auto_call(st, mod, sigs, one, fn, extra={**SMALL_FCHL19, "deterministic": False})
                continue
            auto_call(st, mod, sigs, ctx, fn, extra={"deterministic": True})
            auto_call(
                st, mod, sigs, ctx, fn, case="small", extra={**SMALL_FCHL19, "deterministic": True}
            )

    run("cuda_fchl19_repr", fctx, f19body)

    # -- invdist -----------------------------------------------------------
    cg, _ = make_molecules(1, [4] * 3, ELEMENTS)
    ictx = to_device({"coords": np.stack(cg)}, f32)
    ictx["n_atoms"] = 4
    run("cuda_invdist_repr", ictx)

    # -- rff ---------------------------------------------------------------
    ks = ctx_kitchen_sinks()
    gl = to_device(ks["global"], f32)
    el = ks["elemental"]
    Ns = np.array([len(q) for q in el["Q"]], dtype=np.int32)
    Qpad = np.zeros(el["X"].shape[:2], dtype=np.int32)
    for i, q in enumerate(el["Q"]):
        Qpad[i, : len(q)] = q
    elc = to_device({**{k: v for k, v in el.items() if k != "Q"}, "Q": Qpad, "N": Ns}, f32)
    r = _rng(16)
    gl["weights"] = torch.from_numpy(r.normal(size=gl["W"].shape[1])).float().cuda()
    elc["weights"] = torch.from_numpy(r.normal(size=elc["W"].shape[2])).float().cuda()

    def rffbody(st: Store, mod: Any, sigs: Any, ctx: dict[str, Any]) -> None:
        for fn in sigs:
            if fn.endswith("_cached_topology"):
                st.skipped[f"{fn}.default"] = (
                    "internal topology cache inputs; covered by model goldens"
                )
                continue
            sub = elc if "elemental" in fn else gl
            auto_call(st, mod, sigs, sub, fn)

    run("cuda_rff_features", {}, rffbody)

    # -- solvers -----------------------------------------------------------
    r = _rng(17)
    A = r.normal(size=(12, 6))
    sctx = to_device({"Z": A, "y": r.normal(size=12)}, f32)

    def solvbody(st: Store, mod: Any, sigs: Any, ctx: dict[str, Any]) -> None:
        for fn in sigs:
            extra = {"k": 3, "p": 2} if fn == "cuda_solve_svdr" else None
            auto_call(st, mod, sigs, ctx, fn, extra=extra)

    run("cuda_solvers", sctx, solvbody)
    return stores


def _cuda_global_body(st: Store, mod: Any, sigs: Any, ctx: dict[str, Any]) -> None:
    import torch

    for fn in sigs:
        if fn in ("rfp_potrf", "rfp_potrs"):
            continue
        auto_call(st, mod, sigs, ctx, fn)
    # In-place RFP Cholesky: factor + solve a float64 SPD matrix in both UPLO conventions.
    from kernelforge import kernelmath

    r = _rng(18)
    B = r.normal(size=(7, 7))
    K = B @ B.T + 7 * np.eye(7)
    y = r.normal(size=(7, 1))
    for uplo, pack in (("L", "U"), ("U", "L")):  # C-order swap, see test_cuda_rfp_potrf.py
        K_rfp = torch.from_numpy(kernelmath.full_to_rfp(K, uplo=pack)).cuda()
        rhs = torch.from_numpy(y.copy()).cuda()

        def call(f: Callable[..., Any], kw: dict[str, Any], uplo: str = uplo) -> Any:
            Kc = kw["K_rfp"].clone()
            info = f(Kc, kw["N"], l2=kw["l2"], uplo=uplo)
            rc = kw["_rhs"].clone()
            mod.rfp_potrs(Kc, rc, uplo=uplo)
            return (info, Kc, rc)

        sigs_p = {"rfp_potrf": [("K_rfp", False), ("N", False), ("l2", True), ("_rhs", False)]}
        auto_call(
            st, mod, sigs_p, {"K_rfp": K_rfp, "N": 7, "l2": 1e-3, "_rhs": rhs}, "rfp_potrf",
            case=f"uplo_{uplo}", call=call,
        )  # fmt: skip


def _cuda_local_body(st: Store, mod: Any, sigs: Any, ctx: dict[str, Any]) -> None:
    for fn in sigs:
        if fn.startswith("kernel_gaussian_full_matvec_cached") or fn == "precompute_train":
            continue
        if fn == "compute_alpha_desc":
            auto_call(st, mod, sigs, {**ctx, "dX": ctx["dX2"], "N": ctx["N2"]}, fn)
            continue
        auto_call(st, mod, sigs, ctx, fn)
    # precompute_train -> cached matvec chain (graph variants are covered by model goldens)
    try:
        pre = mod.precompute_train(
            ctx["X_t"], ctx["Q_t"], ctx["N_t"], ctx["alpha_E"], ctx["alpha_desc"]
        )
    except Exception as e:  # noqa: BLE001
        st.skipped["precompute_train.default"] = f"raised {type(e).__name__}: {e}"
        return
    st.record(
        "precompute_train", "default",
        {k: ctx[k] for k in ("X_t", "Q_t", "N_t", "alpha_E", "alpha_desc")}, pre,
    )  # fmt: skip
    norms_t, S_adF, alpha_E_t, combined_t = pre
    cctx = {
        **ctx,
        "norms_t": norms_t,
        "S_adF": S_adF,
        "alpha_E_t": alpha_E_t,
        "combined_t": combined_t,
    }
    auto_call(st, mod, sigs, cctx, "kernel_gaussian_full_matvec_cached")
    for fn in (
        "kernel_gaussian_full_matvec_cached_graph",
        "kernel_gaussian_full_matvec_cached_graph_with_offsets",
    ):
        st.skipped[f"{fn}.default"] = "requires CUDA-graph grouping state; covered by model goldens"


# ---------------------------------------------------------------------------
# Model goldens
# ---------------------------------------------------------------------------


def synthetic_labels(
    coords_list: list[np.ndarray], z_list: list[np.ndarray]
) -> tuple[np.ndarray, list[np.ndarray]]:
    """Smooth pair potential E = sum_ij sqrt(Zi Zj) exp(-r_ij); F = -dE/dR."""
    E, F = [], []
    for R, Z in zip(coords_list, z_list, strict=True):
        e = 0.0
        f = np.zeros_like(R)
        for i in range(len(Z)):
            for j in range(i + 1, len(Z)):
                d = R[i] - R[j]
                r = np.linalg.norm(d)
                c = np.sqrt(Z[i] * Z[j])
                v = c * np.exp(-r)
                e += v
                g = -v * d / r  # dE/dR_i
                f[i] -= g
                f[j] += g
        E.append(e)
        F.append(f)
    return np.array(E), F


MODEL_SPECS: list[tuple[str, dict[str, Any], str]] = [
    # (class name, ctor kwargs, dataset: "fixed" (global) or "var")
    ("LocalKRRModel", {"sigma": 2.0, "l2": 1e-8, "elements": ELEMENTS,
                       "repr_params": SMALL_FCHL19}, "var"),
    ("LocalRFFModel", {"sigma": 2.0, "l2": 1e-8, "elements": ELEMENTS, "repr_params": SMALL_FCHL19,
                       "d_rff": 64, "seed": 3}, "var"),
    ("FCHL18KRRModel", {"sigma": 2.5, "l2": 1e-8}, "var"),
    ("GlobalKRRModel", {"sigma": 1.3, "l2": 1e-8}, "fixed"),
    ("GlobalRFFModel", {"sigma": 1.3, "l2": 1e-8, "d_rff": 64, "seed": 3}, "fixed"),
]  # fmt: skip

CUDA_MODEL_SPECS: list[tuple[str, dict[str, Any], str]] = [
    ("CudaLocalKRRModel", {"sigma": 2.0, "l2": 1e-6, "elements": ELEMENTS,
                           "repr_params": SMALL_FCHL19, "solver": "cholesky"}, "var"),
    # v1.2.0 bug: CudaLocalRFFModel force paths crash for variable-size molecules
    # ("size mismatch ... vec (90)"); baseline captured on fixed-size data only.
    ("CudaLocalRFFModel", {"sigma": 2.0, "l2": 1e-3, "elements": ELEMENTS,
                           "repr_params": SMALL_FCHL19, "d_rff": 64, "seed": 3}, "fixed"),
    ("CudaFCHL18KRRModel", {"sigma": 2.5, "l2": 1e-8}, "var"),
    ("CudaGlobalKRRModel", {"sigma": 1.3, "l2": 1e-6}, "fixed"),
    # float32 RFF normal equations are ill-conditioned at l2=1e-6 (D_rff > n_train):
    # use a regularisation at which float32 summation order cannot move the result.
    ("CudaGlobalRFFModel", {"sigma": 1.3, "l2": 1e-3, "d_rff": 64, "seed": 3}, "fixed"),
]  # fmt: skip


def plan_models(specs: list[tuple[str, dict[str, Any], str]]) -> Store:
    import kernelforge.models as models

    st = Store()
    data = {
        "var": (make_molecules(20, [3, 4, 5, 4, 3, 5, 4, 4], ELEMENTS),
                make_molecules(21, [4, 3, 5], ELEMENTS)),
        "fixed": (make_molecules(22, [4] * 8, ELEMENTS), make_molecules(23, [4] * 3, ELEMENTS)),
    }  # fmt: skip
    for name, kw, ds in specs:
        (ctr, ztr), (cte, zte) = data[ds]
        Etr, Ftr = synthetic_labels(ctr, ztr)
        for mode in ("energy_only", "force_only", "energy_and_force"):
            cls = getattr(models, name)
            try:
                m = cls(**kw)
                m.fit(
                    ctr, ztr,
                    energies=None if mode == "force_only" else Etr,
                    forces=None if mode == "energy_only" else Ftr,
                )  # fmt: skip
                out = m.predict(cte, zte)
            except Exception as e:  # noqa: BLE001
                st.skipped[f"{name}.{mode}"] = f"raised {type(e).__name__}: {e}"
                continue
            out = tuple(o for o in (out if isinstance(out, tuple) else (out,)))
            st.record(
                name, mode,
                {"coords_train": ctr, "z_train": ztr, "energies": Etr, "forces": Ftr,
                 "coords_test": cte, "z_test": zte, "ctor": json.dumps(kw)},
                tuple(np.asarray(o) for o in out if o is not None),
            )  # fmt: skip
    return st


# ---------------------------------------------------------------------------


def save(stores: dict[str, Store], out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, st in stores.items():
        arrays: dict[str, Any] = st.arrays
        np.savez_compressed(out_dir / f"{name}.npz", **arrays)
        meta = {"module": name, "calls": st.calls, "skipped": st.skipped}
        (out_dir / f"{name}.json").write_text(json.dumps(meta, indent=1, sort_keys=True) + "\n")
        n_ok, n_skip = len(st.calls), len(st.skipped)
        print(f"  {name:24s} {n_ok:4d} calls  {n_skip:3d} skipped")
        for k, why in st.skipped.items():
            print(f"      SKIP {k}: {why[:140]}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--stubs", type=Path, default=STUB_DIR_DEFAULT)
    ap.add_argument("--no-cuda", action="store_true")
    args = ap.parse_args()

    import kernelforge

    print(f"kernelforge {kernelforge.__version__} from {Path(kernelforge.__file__).parent}")
    stores = plan_cpu(args.stubs)
    stores["models"] = plan_models(MODEL_SPECS)
    if not args.no_cuda:
        import torch

        if torch.cuda.is_available():
            print(f"torch {torch.__version__} on {torch.cuda.get_device_name(0)}")
            stores.update(plan_cuda(args.stubs))
            stores["cuda_models"] = plan_models(CUDA_MODEL_SPECS)
    save(stores, args.out)


if __name__ == "__main__":
    main()
