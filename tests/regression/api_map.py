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


def _negate(out: Any) -> Any:
    """2.0 returns the plain derivative +dK/dR where v1 returned -dK/dR."""
    return -out


def _transpose_A(kw: dict[str, Any]) -> dict[str, Any]:
    """v1 condition_number returned cond_inf(A) = cond_1(A.T); replay on A.T."""
    import numpy as np

    return {**kw, "A": np.ascontiguousarray(np.asarray(kw["A"]).T)}


def _flat_alpha(kw: dict[str, Any]) -> dict[str, Any]:
    """v1 global compute_alpha_desc took alpha as (n, D); 2.0 takes the flat (n D,) alpha_F."""
    return {**kw, "alpha_F": kw["alpha_F"].reshape(-1)}


def _forces_2d(f: Callable[..., Any], kw: dict[str, Any]) -> Any:
    """v1 global matvecs returned forces as (n1, D); 2.0 returns the flat (n1 D,) vector."""
    out = f(**kw)
    n1 = kw["X1"].shape[0]
    if isinstance(out, tuple):
        return (out[0], out[1].reshape(n1, -1))
    return out.reshape(n1, -1)


def _forces_2d_negated(f: Callable[..., Any], kw: dict[str, Any]) -> Any:
    """CUDA v1 additionally returned the negated force block."""
    E, F = _forces_2d(f, kw)
    return (E, -F)


_RFF_DY = {"F": "dY", "force_chunk": "gradient_chunk"}  # force labels -> dE/dR labels


def _neg_F_input(kw: dict[str, Any]) -> dict[str, Any]:
    """2.0 elemental RFF gradients are +dPhi/dR (v1: -dPhi/dR); the Gram matrix is
    sign-invariant and v1's right-hand side equals 2.0's with dY = -F."""
    return {**kw, "dY": -kw["dY"]}


def _full_elemental_v1(f: Callable[..., Any], kw: dict[str, Any]) -> Any:
    """v1 force rows of full_elemental were -dPhi/dR; negate rows n_mol: of the 2.0 output."""
    out = f(**kw).copy()
    out[kw["X"].shape[0] :] *= -1.0
    return out


def _rfp_u_to_l(out: Any) -> Any:
    """2.0 CUDA global/local/RFF RFP outputs use UPLO='U' (v1: 'L'); repack for comparison."""
    import numpy as np

    from kernelforge import linalg

    def conv(a: Any) -> Any:
        a = np.asarray(a)
        if a.ndim != 1:
            return a
        n = int((np.sqrt(8 * a.size + 1) - 1) / 2)
        full = linalg.rfp_to_full(a.astype(np.float64), n, uplo="U")
        return linalg.full_to_rfp(full, uplo="L").astype(a.dtype)

    if isinstance(out, tuple):
        return (conv(out[0]), *out[1:])
    return conv(out)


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


class _Uncomparable:
    """Marks an output whose v1 value cannot be reconstructed from the 2.0 output."""

    def __repr__(self) -> str:
        return "UNCOMPARABLE"


UNCOMPARABLE = _Uncomparable()


def _neg_e(out: Any) -> Any:
    return (-out[0], *out[1:])


def _neg_f(out: Any) -> Any:
    return (out[0], -out[1], *out[2:])


def _zero_f(out: Any) -> Any:
    import numpy as np

    return (out[0], np.zeros_like(out[1]), *out[2:])


def _no_f(out: Any) -> Any:
    import numpy as np

    return (out[0], np.empty(0, dtype=out[1].dtype), *out[2:])


#: v1 model bugs fixed in 2.0 (CHANGELOG "Fixed"): maps 2.0 (E, F) predictions onto what
#: v1 returned, so the goldens still check everything else about these models.
_V1_MODEL_BUGS: dict[tuple[str, str], Callable[[Any], Any]] = {
    # v1 returned +dE/dR as the force of energy-only global KRR models.
    ("GlobalKRRModel", "energy_only"): _neg_f,
    ("CudaGlobalKRRModel", "energy_only"): _neg_f,
    # v1 returned the negated energy of force-trained models.
    ("GlobalRFFModel", "force_only"): _neg_e,
    ("CudaGlobalRFFModel", "force_only"): _neg_e,
    # v1 fitted energies and +F in one system (a wrong relative sign), so its weights,
    # energies and forces all differ from the fixed fit.
    ("GlobalRFFModel", "energy_and_force"): lambda out: tuple(UNCOMPARABLE for _ in out),
    ("CudaGlobalRFFModel", "energy_and_force"): lambda out: tuple(UNCOMPARABLE for _ in out),
    ("FCHL18KRRModel", "force_only"): _neg_e,
    ("CudaFCHL18KRRModel", "force_only"): _neg_e,
    # v1 returned zero forces (CUDA local) or none (CUDA global RFF) for energy-only models.
    ("CudaLocalKRRModel", "energy_only"): _zero_f,
    ("CudaLocalRFFModel", "energy_only"): _zero_f,
    ("CudaGlobalRFFModel", "energy_only"): _no_f,
    # v1 returned energy+force predictions of this model as (n, D), not the flat
    # (3 * total_atoms,) layout of predict() everywhere else.
    ("CudaGlobalKRRModel", "energy_and_force"): lambda out: (
        out[0],
        out[1].reshape(len(out[0]), -1),
        *out[2:],
    ),
}


# ---------------------------------------------------------------------------
# v1 -> v2 table.  Each entry: new callable path, parameter renames (old -> new),
# optional kwarg transform and output transform.  Doubles as the migration guide.
# ---------------------------------------------------------------------------

#: v1 -> v2 argument names of the CUDA local-kernel bindings (private cached paths too).
_CUDA_LOCAL_ARGS = {
    "X_q": "X1",
    "dX_q": "dX1",
    "Q_q": "Z1",
    "N_q": "N1",
    "X_t": "X2",
    "Q_t": "Z2",
    "N_t": "N2",
    "alpha_desc_F": "alpha_desc",
}

_SWAP_UPLO = {"U": "L", "L": "U", "u": "L", "l": "U"}


def _uplo_v1_to_v2(kw: dict[str, Any]) -> dict[str, Any]:
    """v1 full_to_rfp/rfp_to_full flipped UPLO for C order; v2 takes LAPACK flags."""
    if "uplo" in kw:
        kw = {**kw, "uplo": _SWAP_UPLO[kw["uplo"]]}
    return kw


def _rep_size_kw(kw: dict[str, Any]) -> dict[str, Any]:
    """v1 compute_rep_size(nelements, nbasis2, nbasis3, nabasis) -> v2 rep_size(n_elements, ...)."""
    out = {"n_elements": kw["nelements"], "nRs2": kw["nbasis2"], "nRs3": kw["nbasis3"]}
    tbt = kw.get("three_body_type", "odd_fourier_rbar")
    if tbt in ("odd_fourier_rbar", "odd_fourier_split_r"):
        out["nFourier"] = kw["nabasis"] // 2
    else:
        out["nCosine"] = kw["nabasis"]
    if "three_body_type" in kw:
        out["three_body_type"] = tbt
    if kw.get("nbasis3_minus"):
        out["nRs3_minus"] = kw["nbasis3_minus"]
    return out


def _fchl18_symm_rfp_from_coords(f: Callable[..., Any], kw: dict[str, Any]) -> Any:
    """v1 kernel_gaussian_symm_rfp took coordinates and built the representation with the
    kernel's cut_distance; v2 kernel_symm_rfp takes the representation."""
    from kernelforge.representations import fchl18

    R, Z = kw.pop("coords_list"), kw.pop("Z_list")
    X, N, NN = fchl18.generate(R, Z, cut_distance=kw["cut_distance"])
    return f(X, N, NN, **kw)


class V2:
    def __init__(
        self,
        target: str,
        rename: dict[str, str] | None = None,
        kw: Callable[[dict[str, Any]], dict[str, Any]] | None = None,
        out: Callable[[Any], Any] | None = None,
        note: str = "",
        call: Callable[[Callable[..., Any], dict[str, Any]], Any] | None = None,
    ) -> None:
        self.target, self.rename, self.kw, self.out, self.note = (
            target,
            rename or {},
            kw,
            out,
            note,
        )
        self.call = call

    def thunk(self, kwargs: dict[str, Any]) -> Thunk:
        module, fn = self.target.rsplit(".", 1)
        f = getattr(importlib.import_module(module), fn)
        kw = {self.rename.get(k, k): v for k, v in kwargs.items()}
        if self.kw is not None:
            kw = self.kw(kw)
        if self.call is not None:
            call = self.call
            return lambda: call(f, kw)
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
    "kernelmath.condition_number_ge": V2(
        "kernelforge.linalg.condition_number",
        kw=_transpose_A,
        note="1-norm condition number as documented (v1 returned the inf-norm one)",
    ),
    "kernelmath.get_blas_info": V2("kernelforge.linalg.blas_info"),
    # --- representations ---------------------------------------------------
    "invdist_repr.inverse_distance_upper": V2("kernelforge.representations.invdist.generate"),
    "invdist_repr.inverse_distance_upper_and_jacobian": V2(
        "kernelforge.representations.invdist.generate_with_gradients"
    ),
    "invdist_repr.num_pairs": V2("kernelforge.representations.invdist.n_pairs", {"N": "n_atoms"}),
    "invdist_repr.pair_to_index": V2(
        "kernelforge.representations.invdist.pair_index", {"N": "n_atoms"}
    ),
    "fchl18_repr.generate": V2(
        "kernelforge.representations.fchl18.generate",
        {"coords_list": "R", "nuclear_z_list": "Z"},
    ),
    "fchl19_repr.generate_fchl_acsf": V2(
        "kernelforge.representations.fchl19.generate", {"coords": "R", "nuclear_z": "Z"}
    ),
    "fchl19_repr.generate_fchl_acsf_and_gradients": V2(
        "kernelforge.representations.fchl19.generate_with_gradients",
        {"coords": "R", "nuclear_z": "Z"},
    ),
    "fchl19_repr.compute_rep_size": V2(
        "kernelforge.representations.fchl19.rep_size", kw=_rep_size_kw
    ),
    "fchl19v2_repr.generate": V2(
        "kernelforge.representations.fchl19.generate",
        {"coords": "R", "nuclear_z": "Z"},
        note="fchl19v2 merged into fchl19 (basis options are keyword arguments)",
    ),
    "fchl19v2_repr.generate_and_gradients": V2(
        "kernelforge.representations.fchl19.generate_with_gradients",
        {"coords": "R", "nuclear_z": "Z"},
    ),
    "fchl19v2_repr.compute_rep_size": V2(
        "kernelforge.representations.fchl19.rep_size", kw=_rep_size_kw
    ),
    # --- global kernels ---------------------------------------------------
    "global_kernels.kernel_gaussian_symm": V2("kernelforge.kernels.global_.kernel_symm"),
    "global_kernels.kernel_gaussian_symm_rfp": V2("kernelforge.kernels.global_.kernel_symm_rfp"),
    "global_kernels.kernel_gaussian": V2("kernelforge.kernels.global_.kernel"),
    "global_kernels.kernel_gaussian_jacobian": V2("kernelforge.kernels.global_.kernel_jacobian"),
    "global_kernels.kernel_gaussian_jacobian_t": V2(
        "kernelforge.kernels.global_.kernel_jacobian_t"
    ),
    "global_kernels.kernel_gaussian_hessian": V2("kernelforge.kernels.global_.kernel_hessian"),
    "global_kernels.kernel_gaussian_hessian_symm": V2(
        "kernelforge.kernels.global_.kernel_hessian_symm"
    ),
    "global_kernels.kernel_gaussian_hessian_symm_rfp": V2(
        "kernelforge.kernels.global_.kernel_hessian_symm_rfp"
    ),
    "global_kernels.kernel_gaussian_full": V2("kernelforge.kernels.global_.kernel_full"),
    "global_kernels.kernel_gaussian_full_symm": V2("kernelforge.kernels.global_.kernel_full_symm"),
    "global_kernels.kernel_gaussian_full_symm_rfp": V2(
        "kernelforge.kernels.global_.kernel_full_symm_rfp"
    ),
    "global_kernels.kernel_gaussian_compute_alpha_desc": V2(
        "kernelforge.kernels.global_.compute_alpha_desc",
        {"alpha": "alpha_F"},
        kw=_flat_alpha,
        note="alpha_F is the flat (n D,) vector, like the local function",
    ),
    "global_kernels.kernel_gaussian_hessian_matvec": V2(
        "kernelforge.kernels.global_.kernel_hessian_matvec",
        {"X_q": "X1", "dX_q": "dX1", "X_t": "X2"},
        call=_forces_2d,
        note="returns the flat (n1 D,) product, like the local and FCHL18 matvecs",
    ),
    "global_kernels.kernel_gaussian_jacobian_t_matvec": V2(
        "kernelforge.kernels.global_.kernel_jacobian_t_matvec", {"X_q": "X1", "X_t": "X2"}
    ),
    "global_kernels.kernel_gaussian_full_matvec": V2(
        "kernelforge.kernels.global_.kernel_full_matvec",
        {"X_q": "X1", "dX_q": "dX1", "X_t": "X2", "alpha_desc_F": "alpha_desc"},
        call=_forces_2d,
        note="returns the flat (n1 D,) product, like the local and FCHL18 matvecs",
    ),
    # --- local kernels (args grouped per set; local jacobian/jacobian_t names swapped) ---
    "local_kernels.kernel_gaussian_symm": V2(
        "kernelforge.kernels.local.kernel_symm", {"Q": "Z", "Q1": "Z1", "Q2": "Z2"}
    ),
    "local_kernels.kernel_gaussian_symm_rfp": V2(
        "kernelforge.kernels.local.kernel_symm_rfp", {"Q": "Z", "Q1": "Z1", "Q2": "Z2"}
    ),
    "local_kernels.kernel_gaussian": V2(
        "kernelforge.kernels.local.kernel", {"Q": "Z", "Q1": "Z1", "Q2": "Z2"}
    ),
    "local_kernels.kernel_gaussian_jacobian_t": V2(
        "kernelforge.kernels.local.kernel_jacobian",
        {"Q": "Z", "Q1": "Z1", "Q2": "Z2"},
        out=_negate,
        note="returns +dK/dR1 like every other derivative kernel (v1: -dK/dR1)",
    ),
    "local_kernels.kernel_gaussian_jacobian": V2(
        "kernelforge.kernels.local.kernel_jacobian_t", {"Q": "Z", "Q1": "Z1", "Q2": "Z2"}
    ),
    "local_kernels.kernel_gaussian_hessian": V2(
        "kernelforge.kernels.local.kernel_hessian", {"Q": "Z", "Q1": "Z1", "Q2": "Z2"}
    ),
    "local_kernels.kernel_gaussian_hessian_symm": V2(
        "kernelforge.kernels.local.kernel_hessian_symm", {"Q": "Z", "Q1": "Z1", "Q2": "Z2"}
    ),
    "local_kernels.kernel_gaussian_hessian_symm_rfp": V2(
        "kernelforge.kernels.local.kernel_hessian_symm_rfp", {"Q": "Z", "Q1": "Z1", "Q2": "Z2"}
    ),
    "local_kernels.kernel_gaussian_full": V2(
        "kernelforge.kernels.local.kernel_full", {"Q": "Z", "Q1": "Z1", "Q2": "Z2"}
    ),
    "local_kernels.kernel_gaussian_full_symm": V2(
        "kernelforge.kernels.local.kernel_full_symm", {"Q": "Z", "Q1": "Z1", "Q2": "Z2"}
    ),
    "local_kernels.kernel_gaussian_full_symm_rfp": V2(
        "kernelforge.kernels.local.kernel_full_symm_rfp", {"Q": "Z", "Q1": "Z1", "Q2": "Z2"}
    ),
    "local_kernels.kernel_gaussian_local_compute_alpha_desc": V2(
        "kernelforge.kernels.local.compute_alpha_desc",
        {"dX2": "dX", "N2": "N", "alpha": "alpha_F"},
        kw=lambda kw: {k: v for k, v in kw.items() if k != "Q2"},
        note="unused Z argument removed",
    ),
    "local_kernels.kernel_gaussian_local_hessian_matvec": V2(
        "kernelforge.kernels.local.kernel_hessian_matvec", {"Q": "Z", "Q1": "Z1", "Q2": "Z2"}
    ),
    "local_kernels.kernel_gaussian_local_matvec": V2(
        "kernelforge.kernels.local.kernel_matvec",
        {"Q": "Z", "Q1": "Z1", "Q2": "Z2", "alpha_E": "alpha"},
    ),
    "local_kernels.kernel_gaussian_local_jacobian_t_matvec": V2(
        "kernelforge.kernels.local.kernel_jacobian_t_matvec", {"Q": "Z", "Q1": "Z1", "Q2": "Z2"}
    ),
    "local_kernels.kernel_gaussian_local_full_matvec": V2(
        "kernelforge.kernels.local.kernel_full_matvec",
        {"Q": "Z", "Q1": "Z1", "Q2": "Z2", "alpha_desc_F": "alpha_desc"},
    ),
    # --- FCHL18 kernels (CPU) ---
    "fchl18_kernel.kernel_gaussian": V2("kernelforge.kernels.fchl18.kernel", {}),
    "fchl18_kernel.kernel_gaussian_symm": V2("kernelforge.kernels.fchl18.kernel_symm", {}),
    "fchl18_kernel.kernel_gaussian_symm_rfp": V2(
        "kernelforge.kernels.fchl18.kernel_symm_rfp", {}, call=_fchl18_symm_rfp_from_coords
    ),
    "fchl18_kernel.kernel_gaussian_gradient": V2(
        "kernelforge.kernels.fchl18.kernel_gradient", {"coords_A": "R", "Z_A": "Z"}
    ),
    "fchl18_kernel.kernel_gaussian_jacobian": V2(
        "kernelforge.kernels.fchl18.kernel_jacobian", {"coords_A_list": "R1", "Z_A_list": "Z1"}
    ),
    "fchl18_kernel.kernel_gaussian_jacobian_t": V2(
        "kernelforge.kernels.fchl18.kernel_jacobian_t",
        {
            "coords_train_list": "R2",
            "Z_train_list": "Z2",
            "X_test": "X1",
            "N_test": "N1",
            "NN_test": "NN1",
        },
    ),
    "fchl18_kernel.kernel_gaussian_hessian": V2(
        "kernelforge.kernels.fchl18.kernel_hessian",
        {"coords_A_list": "R1", "Z_A_list": "Z1", "coords_B_list": "R2", "Z_B_list": "Z2"},
    ),
    "fchl18_kernel.kernel_gaussian_hessian_symm": V2(
        "kernelforge.kernels.fchl18.kernel_hessian_symm", {"coords_list": "R", "Z_list": "Z"}
    ),
    "fchl18_kernel.kernel_gaussian_hessian_symm_rfp": V2(
        "kernelforge.kernels.fchl18.kernel_hessian_symm_rfp", {"coords_list": "R", "Z_list": "Z"}
    ),
    "fchl18_kernel.kernel_gaussian_full": V2(
        "kernelforge.kernels.fchl18.kernel_full",
        {"coords_A_list": "R1", "Z_A_list": "Z1", "coords_B_list": "R2", "Z_B_list": "Z2"},
    ),
    "fchl18_kernel.kernel_gaussian_full_symm": V2(
        "kernelforge.kernels.fchl18.kernel_full_symm", {"coords_list": "R", "Z_list": "Z"}
    ),
    "fchl18_kernel.kernel_gaussian_full_symm_rfp": V2(
        "kernelforge.kernels.fchl18.kernel_full_symm_rfp", {"coords_list": "R", "Z_list": "Z"}
    ),
    "fchl18_kernel.kernel_gaussian_full_matvec": V2(
        "kernelforge.kernels.fchl18.kernel_full_matvec",
        {"coords_A_list": "R1", "Z_A_list": "Z1", "coords_B_list": "R2", "Z_B_list": "Z2"},
    ),
    "fchl18_kernel.kernel_gaussian_hessian_matvec": V2(
        "kernelforge.kernels.fchl18.kernel_hessian_matvec",
        {"coords_A_list": "R1", "Z_A_list": "Z1", "coords_B_list": "R2", "Z_B_list": "Z2"},
    ),
    "fchl18_kernel.kernel_gaussian_jacobian_t_matvec": V2(
        "kernelforge.kernels.fchl18.kernel_jacobian_t_matvec",
        {
            "coords_train_list": "R2",
            "Z_train_list": "Z2",
            "X_test": "X1",
            "N_test": "N1",
            "NN_test": "NN1",
        },
    ),
    # --- random Fourier features (kitchen_sinks -> rff; elemental Q -> element_idx) ---
    "kitchen_sinks.rff_features": V2("kernelforge._ext.rff.features", {}),
    "kitchen_sinks.rff_gradient": V2("kernelforge._ext.rff.gradient", {}),
    "kitchen_sinks.rff_full": V2("kernelforge._ext.rff.full", {}),
    "kitchen_sinks.rff_gramian_symm": V2("kernelforge._ext.rff.gramian", {}),
    "kitchen_sinks.rff_gradient_gramian_symm": V2("kernelforge._ext.rff.gradient_gramian", _RFF_DY),
    "kitchen_sinks.rff_full_gramian_symm": V2("kernelforge._ext.rff.full_gramian", _RFF_DY),
    "kitchen_sinks.rff_gramian_symm_rfp": V2("kernelforge._ext.rff.gramian_rfp", {}),
    "kitchen_sinks.rff_gradient_gramian_symm_rfp": V2(
        "kernelforge._ext.rff.gradient_gramian_rfp", _RFF_DY
    ),
    "kitchen_sinks.rff_full_gramian_symm_rfp": V2("kernelforge._ext.rff.full_gramian_rfp", _RFF_DY),
    "kitchen_sinks.rff_features_elemental": V2(
        "kernelforge._ext.rff.features_elemental", {"Q": "element_idx"}
    ),
    "kitchen_sinks.rff_gradient_elemental": V2(
        "kernelforge._ext.rff.gradient_elemental",
        {"Q": "element_idx"},
        out=_negate,
        note="+dPhi/dR like the global gradient (v1 returned -dPhi/dR)",
    ),
    "kitchen_sinks.rff_full_elemental": V2(
        "kernelforge._ext.rff.full_elemental",
        {"Q": "element_idx"},
        call=_full_elemental_v1,
        note="+dPhi/dR like the global gradient (v1 returned -dPhi/dR)",
    ),
    "kitchen_sinks.rff_gramian_elemental": V2(
        "kernelforge._ext.rff.gramian_elemental", {"Q": "element_idx"}
    ),
    "kitchen_sinks.rff_gradient_gramian_elemental": V2(
        "kernelforge._ext.rff.gradient_gramian_elemental",
        {**_RFF_DY, "Q": "element_idx"},
        kw=_neg_F_input,
        note="+dPhi/dR like the global gradient (v1 returned -dPhi/dR)",
    ),
    "kitchen_sinks.rff_full_gramian_elemental": V2(
        "kernelforge._ext.rff.full_gramian_elemental",
        {**_RFF_DY, "Q": "element_idx"},
        kw=_neg_F_input,
        note="+dPhi/dR like the global gradient (v1 returned -dPhi/dR)",
    ),
    "kitchen_sinks.rff_gramian_elemental_rfp": V2(
        "kernelforge._ext.rff.gramian_elemental_rfp", {"Q": "element_idx"}
    ),
    "kitchen_sinks.rff_gradient_gramian_elemental_rfp": V2(
        "kernelforge._ext.rff.gradient_gramian_elemental_rfp",
        {**_RFF_DY, "Q": "element_idx"},
        kw=_neg_F_input,
        note="+dPhi/dR like the global gradient (v1 returned -dPhi/dR)",
    ),
    "kitchen_sinks.rff_full_gramian_elemental_rfp": V2(
        "kernelforge._ext.rff.full_gramian_elemental_rfp",
        {**_RFF_DY, "Q": "element_idx"},
        kw=_neg_F_input,
        note="+dPhi/dR like the global gradient (v1 returned -dPhi/dR)",
    ),
    # --- CUDA modules (private _ext names; public facades in kernelforge.cuda) ---
    "cuda_fchl18_kernel.set_three_body_weight_mode": V2(
        "kernelforge._ext.cuda_fchl18_kernel._set_three_body_weight_mode"
    ),
    "cuda_fchl18_kernel.get_three_body_weight_mode": V2(
        "kernelforge._ext.cuda_fchl18_kernel._get_three_body_weight_mode"
    ),
    "cuda_fchl18_kernel.kernel_gaussian": V2("kernelforge._ext.cuda_fchl18_kernel.kernel"),
    "cuda_fchl18_kernel.kernel_gaussian_matvec": V2(
        "kernelforge._ext.cuda_fchl18_kernel.kernel_matvec"
    ),
    "cuda_fchl18_kernel.kernel_gaussian_symm": V2(
        "kernelforge._ext.cuda_fchl18_kernel.kernel_symm"
    ),
    "cuda_fchl18_kernel.kernel_gaussian_symm_rfp": V2(
        "kernelforge._ext.cuda_fchl18_kernel.kernel_symm_rfp"
    ),
    "cuda_fchl18_kernel.kernel_gaussian_jacobian": V2(
        "kernelforge._ext.cuda_fchl18_kernel.kernel_jacobian", {"coords1": "R1", "coords2": "R2"}
    ),
    "cuda_fchl18_kernel.kernel_gaussian_jacobian_t": V2(
        "kernelforge._ext.cuda_fchl18_kernel.kernel_jacobian_t",
        {
            "X1": "X2",
            "X2": "X1",
            "N1": "N2",
            "N2": "N1",
            "NN1": "NN2",
            "NN2": "NN1",
            "coords1": "R2",
            "Z1": "Z2",
        },
    ),
    "cuda_fchl18_kernel.kernel_gaussian_gradient": V2(
        "kernelforge._ext.cuda_fchl18_kernel.kernel_gradient", {"coords1": "R1", "coords2": "R2"}
    ),
    "cuda_fchl18_kernel.kernel_gaussian_hessian": V2(
        "kernelforge._ext.cuda_fchl18_kernel.kernel_hessian", {"coords1": "R1", "coords2": "R2"}
    ),
    "cuda_fchl18_kernel.kernel_gaussian_hessian_symm": V2(
        "kernelforge._ext.cuda_fchl18_kernel.kernel_hessian_symm", {"coords": "R"}
    ),
    "cuda_fchl18_kernel.kernel_gaussian_hessian_symm_rfp": V2(
        "kernelforge._ext.cuda_fchl18_kernel.kernel_hessian_symm_rfp", {"coords": "R"}
    ),
    "cuda_fchl18_kernel.kernel_gaussian_full": V2(
        "kernelforge._ext.cuda_fchl18_kernel.kernel_full", {"coords1": "R1", "coords2": "R2"}
    ),
    "cuda_fchl18_kernel.kernel_gaussian_full_symm": V2(
        "kernelforge._ext.cuda_fchl18_kernel.kernel_full_symm", {"coords": "R"}
    ),
    "cuda_fchl18_kernel.kernel_gaussian_full_symm_rfp": V2(
        "kernelforge._ext.cuda_fchl18_kernel.kernel_full_symm_rfp", {"coords": "R"}
    ),
    "cuda_fchl18_kernel.kernel_gaussian_full_matvec": V2(
        "kernelforge._ext.cuda_fchl18_kernel.kernel_full_matvec", {"coords1": "R1", "coords2": "R2"}
    ),
    "cuda_fchl18_kernel.kernel_gaussian_hessian_matvec": V2(
        "kernelforge._ext.cuda_fchl18_kernel.kernel_hessian_matvec",
        {"coords1": "R1", "coords2": "R2"},
    ),
    "cuda_fchl18_kernel.kernel_gaussian_jacobian_t_matvec": V2(
        "kernelforge._ext.cuda_fchl18_kernel.kernel_jacobian_t_matvec",
        {
            "X_test": "X1",
            "N_test": "N1",
            "NN_test": "NN1",
            "X_train": "X2",
            "N_train": "N2",
            "NN_train": "NN2",
            "coords_train": "R2",
            "Z_train": "Z2",
        },
    ),
    "cuda_global_kernels.kernel_gaussian_full_symm": V2(
        "kernelforge._ext.cuda_global_kernels.kernel_full_symm"
    ),
    "cuda_global_kernels.kernel_gaussian_full_symm_rfp": V2(
        "kernelforge._ext.cuda_global_kernels.kernel_full_symm_rfp", out=_rfp_u_to_l
    ),
    "cuda_global_kernels.kernel_gaussian_full_matvec": V2(
        "kernelforge._ext.cuda_global_kernels.kernel_full_matvec",
        {"X_q": "X1", "dX_q": "dX1", "X_t": "X2", "alpha_desc_F": "alpha_desc"},
        call=_forces_2d_negated,
        note="flat kernel_full derivative rows (+dk/dR) as on CPU (v1 CUDA: negated, (n1, D))",
    ),
    "cuda_global_kernels.kernel_gaussian_symm_rfp": V2(
        "kernelforge._ext.cuda_global_kernels.kernel_symm_rfp", out=_rfp_u_to_l
    ),
    "cuda_local_kernels.kernel_gaussian_full_symm": V2(
        "kernelforge._ext.cuda_local_kernels.kernel_full_symm", {"Q": "Z"}
    ),
    "cuda_local_kernels.kernel_gaussian_full_symm_rfp": V2(
        "kernelforge._ext.cuda_local_kernels.kernel_full_symm_rfp", {"Q": "Z"}, out=_rfp_u_to_l
    ),
    "cuda_local_kernels.kernel_gaussian_symm": V2(
        "kernelforge._ext.cuda_local_kernels.kernel_symm", {"Q": "Z"}
    ),
    "cuda_local_kernels.kernel_gaussian_symm_rfp": V2(
        "kernelforge._ext.cuda_local_kernels.kernel_symm_rfp", {"Q": "Z"}, out=_rfp_u_to_l
    ),
    "cuda_local_kernels.kernel_gaussian_rect": V2(
        "kernelforge._ext.cuda_local_kernels.kernel",
        {"X_q": "X1", "Q_q": "Z1", "N_q": "N1", "X_t": "X2", "Q_t": "Z2", "N_t": "N2"},
    ),
    "cuda_local_kernels.compute_alpha_desc": V2(
        "kernelforge._ext.cuda_local_kernels.compute_alpha_desc"
    ),
    "cuda_local_kernels.kernel_gaussian_full_matvec": V2(
        "kernelforge._ext.cuda_local_kernels.kernel_full_matvec",
        {
            "X_q": "X1",
            "dX_q": "dX1",
            "Q_q": "Z1",
            "N_q": "N1",
            "X_t": "X2",
            "Q_t": "Z2",
            "N_t": "N2",
            "alpha_desc_F": "alpha_desc",
        },
    ),
    "cuda_local_kernels.precompute_train": V2(
        "kernelforge._ext.cuda_local_kernels._precompute_train", _CUDA_LOCAL_ARGS
    ),
    "cuda_local_kernels.kernel_gaussian_full_matvec_cached": V2(
        "kernelforge._ext.cuda_local_kernels._kernel_full_matvec_cached", _CUDA_LOCAL_ARGS
    ),
    "cuda_fchl18_repr.generate": V2("kernelforge._ext.cuda_fchl18_repr.generate", {"coords": "R"}),
    "cuda_fchl19_repr.generate_fchl_acsf": V2(
        "kernelforge._ext.cuda_fchl19_repr.generate",
        {"coords": "R", "Q": "element_idx", "nelements": "n_elements"},
    ),
    "cuda_fchl19_repr.generate_fchl_acsf_and_gradients": V2(
        "kernelforge._ext.cuda_fchl19_repr.generate_with_gradients",
        {"coords": "R", "Q": "element_idx", "nelements": "n_elements"},
    ),
    "cuda_fchl19_repr.generate_fchl_acsf_and_gradients_md_single": V2(
        "kernelforge._ext.cuda_fchl19_repr._generate_with_gradients_md_single",
        {"coords": "R", "Q": "element_idx", "nelements": "n_elements"},
    ),
    "cuda_invdist_repr.inverse_distance_upper": V2(
        "kernelforge._ext.cuda_invdist_repr.generate", {"coords": "R"}
    ),
    "cuda_invdist_repr.inverse_distance_upper_and_jacobian": V2(
        "kernelforge._ext.cuda_invdist_repr.generate_with_gradients", {"coords": "R"}
    ),
    "cuda_rff_features.rff_features": V2("kernelforge._ext.cuda_rff.features"),
    "cuda_rff_features.rff_gramian_symm_rfp": V2(
        "kernelforge._ext.cuda_rff.gramian_rfp", out=_rfp_u_to_l
    ),
    "cuda_rff_features.rff_full_gramian_symm_rfp": V2(
        "kernelforge._ext.cuda_rff.full_gramian_rfp", _RFF_DY, out=_rfp_u_to_l
    ),
    "cuda_rff_features.rff_predict_energy": V2("kernelforge._ext.cuda_rff.predict_energy"),
    "cuda_rff_features.rff_predict_force": V2(
        "kernelforge._ext.cuda_rff.predict_force",
        out=_negate,
        note="returns the force -d(phi . w)/dR like predict_force_elemental (v1: +d(phi . w)/dR)",
    ),
    "cuda_rff_features.rff_features_elemental": V2(
        "kernelforge._ext.cuda_rff.features_elemental", {"Q": "element_idx"}
    ),
    "cuda_rff_features.rff_features_elemental_col_major": V2(
        "kernelforge._ext.cuda_rff._features_elemental_col_major", {"Q": "element_idx"}
    ),
    "cuda_rff_features.rff_gradient_elemental": V2(
        "kernelforge._ext.cuda_rff.gradient_elemental",
        {"Q": "element_idx"},
        out=_negate,
        note="+dPhi/dR like the global gradient (v1 returned -dPhi/dR)",
    ),
    "cuda_rff_features.rff_gradient_elemental_col_major": V2(
        "kernelforge._ext.cuda_rff._gradient_elemental_col_major",
        {"Q": "element_idx"},
        out=_negate,
        note="+dPhi/dR like the global gradient (v1 returned -dPhi/dR)",
    ),
    "cuda_rff_features.rff_gramian_elemental_rfp": V2(
        "kernelforge._ext.cuda_rff.gramian_elemental_rfp", {"Q": "element_idx"}, out=_rfp_u_to_l
    ),
    "cuda_rff_features.rff_predict_energy_elemental": V2(
        "kernelforge._ext.cuda_rff.predict_energy_elemental", {"Q": "element_idx"}
    ),
    "cuda_rff_features.rff_full_gramian_elemental_rfp": V2(
        "kernelforge._ext.cuda_rff.full_gramian_elemental_rfp",
        {**_RFF_DY, "Q": "element_idx"},
        out=_rfp_u_to_l,
        kw=_neg_F_input,
        note="+dPhi/dR like the global gradient (v1 returned -dPhi/dR)",
    ),
    "cuda_rff_features.rff_predict_force_elemental": V2(
        "kernelforge._ext.cuda_rff.predict_force_elemental", {"Q": "element_idx"}
    ),
    "cuda_rff_features.rff_predict_force_elemental_cached_topology": V2(
        "kernelforge._ext.cuda_rff._predict_force_elemental_cached_topology", {"Q": "element_idx"}
    ),
    "cuda_solvers.cuda_solve_svd": V2(
        "kernelforge._ext.cuda_linalg.solve_svd", {"Z": "A", "z_col_major": "col_major"}
    ),
    "cuda_solvers.cuda_solve_svdr": V2(
        "kernelforge._ext.cuda_linalg.solve_svdr", {"Z": "A", "z_col_major": "col_major"}
    ),
    "cuda_solvers.cuda_solve_qr": V2(
        "kernelforge._ext.cuda_linalg.solve_qr", {"Z": "A", "z_col_major": "col_major"}
    ),
    "cuda_solvers.cuda_solve_gels": V2(
        "kernelforge._ext.cuda_linalg.solve_gels", {"Z": "A", "z_col_major": "col_major"}
    ),
}


# CUDA functions whose RFP output was UPLO='L' in v1 and is UPLO='U' in 2.0.
_CUDA_RFP_LOWER_IN_V1 = {
    ("cuda_global_kernels", "kernel_gaussian_symm_rfp"),
    ("cuda_global_kernels", "kernel_gaussian_full_symm_rfp"),
    ("cuda_local_kernels", "kernel_gaussian_symm_rfp"),
    ("cuda_local_kernels", "kernel_gaussian_full_symm_rfp"),
    ("cuda_rff_features", "rff_gramian_symm_rfp"),
    ("cuda_rff_features", "rff_full_gramian_symm_rfp"),
    ("cuda_rff_features", "rff_gramian_elemental_rfp"),
    ("cuda_rff_features", "rff_full_gramian_elemental_rfp"),
}


def resolve(
    module: str, fn: str, case: str, kwargs: dict[str, Any]
) -> tuple[Thunk, Callable[[Any], Any]]:
    """Return (thunk, output_transform) reproducing a recorded v1 call."""
    if module in ("models", "cuda_models"):
        return _model_fit_predict(kwargs, fn, case), _V1_MODEL_BUGS.get((fn, case), _identity)
    if module == "cuda_global_kernels" and fn == "rfp_potrf":
        return _rfp_potrf_solve(module, kwargs, uplo=case.removeprefix("uplo_")), _identity
    entry = V2_MAP.get(f"{module}.{fn}")
    if entry is not None:
        return entry.thunk(kwargs), entry.out or _identity
    return _v1_call(module, fn, kwargs), _identity
