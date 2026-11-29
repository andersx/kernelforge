"""kernelcli — command-line interface for testing kernelforge ML potentials.

Supports four datasets (rMD17, QM7b, QM9, small_mols_mini), KRR/RFF regressors,
three representations (FCHL19, FCHL18, invdist), and three training modes
(energy_only, force_only, energy_and_force).  ``--cuda`` selects GPU models
when built (invdist / FCHL19 / FCHL18).

Usage examples::

    kernelcli --dataset rmd17_ethanol --regressor krr --representation fchl19 \\
              --mode energy_and_force --n-train 200 --n-test 200 --split 1

    kernelcli --dataset qm7b --regressor rff --mode energy_only \\
              --n-train 1000 --n-test 500 --sigma 10.0 --d-rff 2048

    kernelcli --dataset qm9 --regressor krr --mode energy_only \\
              --n-train 1000 --n-test 500 --split 1 --elements 1 6 7 8 9

    kernelcli --dataset small_mols_mini --regressor krr --representation fchl18 \\
              --mode energy_and_force --sigma 2.5 --l2 1e-4

    kernelcli --dataset small_mols_mini --representation fchl18 --cuda \\
              --mode energy_and_force --sigma 2.5 --l2 1e-4

GPU invdist (requires CUDA build)::

    kernelcli --dataset rmd17_ethanol --representation invdist \\
              --cuda --sigma 3.0 --l2 1e-5 --n-train 200 --n-test 200

Hyperparameter flags (``--sigma``, ``--l2``, ``--d-rff``, solver settings, ...) default
to the chosen model class's own defaults; a flag the chosen model does not take is an
error.  ``--krr-solver`` / ``--rff-solver`` select the CUDA local solvers.

Representation/kernel parameters can be overridden with ``--repr-param KEY=VALUE``
(repeatable).  For FCHL19 these map to ``repr_params``; for FCHL18 they map to
``kernel_params``.  Values are auto-cast to int, float, bool, or str::

    kernelcli --dataset rmd17_ethanol --repr-param rcut=6.0 --repr-param nRs2=32
    kernelcli --dataset rmd17_ethanol --representation fchl18 \\
              --repr-param cut_distance=8.0 --repr-param use_alchemy=true

Entry point registered as ``kernelcli`` in pyproject.toml.
"""

from __future__ import annotations

import argparse
import inspect
import time
import typing
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from kernelforge import datasets
from kernelforge.cli._common import add_verbose_argument, configure_logging
from kernelforge.models import (
    CudaFCHL18KRRModel,
    CudaGlobalKRRModel,
    CudaGlobalRFFModel,
    CudaLocalKRRModel,
    CudaLocalRFFModel,
    FCHL18KRRModel,
    GlobalKRRModel,
    GlobalRFFModel,
    LocalKRRModel,
    LocalRFFModel,
)
from kernelforge.models.base import BaseModel
from kernelforge.models.cuda_local_krr import KRRSolver, Preprocessing
from kernelforge.models.cuda_local_rff import GelsVariant, RFFSolver

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

VALID_DATASETS = ["qm7b", "qm9", "small_mols_mini"] + [
    f"rmd17_{m}" for m in datasets.RMD17_MOLECULES
]

#: (--cuda, --representation, --regressor) -> model class.
MODELS: dict[tuple[bool, str, str], type[BaseModel]] = {
    (False, "invdist", "krr"): GlobalKRRModel,
    (False, "invdist", "rff"): GlobalRFFModel,
    (False, "fchl19", "krr"): LocalKRRModel,
    (False, "fchl19", "rff"): LocalRFFModel,
    (False, "fchl18", "krr"): FCHL18KRRModel,
    (True, "invdist", "krr"): CudaGlobalKRRModel,
    (True, "invdist", "rff"): CudaGlobalRFFModel,
    (True, "fchl19", "krr"): CudaLocalKRRModel,
    (True, "fchl19", "rff"): CudaLocalRFFModel,
    (True, "fchl18", "krr"): CudaFCHL18KRRModel,
}

#: CLI dests passed to the model constructor under the same name when given.
#: Each defaults to None (or False for switches), meaning "use the model's default".
_MODEL_FLAGS = (
    "sigma",
    "l2",
    "d_rff",
    "seed",
    "elements",
    "max_size",
    "preprocessing",
    "spectral_rtol",
    "spectral_atol",
    "spectral_max_rank",
    "cg_rtol",
    "cg_atol",
    "cg_max_iter",
    "rcond",
    "gels_variant",
    "svdr_rank",
    "svdr_p",
    "svdr_niters",
    "n_pca",
    "pca_center",
    "pca_whiten",
    "dtype",
    "infer_dtype",
    "device",
)
#: Flags that also mean something outside the model (``--seed`` drives the QM7b split).
_NOT_ONLY_MODEL = frozenset({"seed"})


# ---------------------------------------------------------------------------
# Repr/kernel param parsing
# ---------------------------------------------------------------------------


def _parse_repr_params(raw: list[str] | None) -> dict[str, Any]:
    """Parse a list of ``KEY=VALUE`` strings into a typed dict.

    Values are cast in order: int -> float -> bool (true/false) -> str.

    Examples
    --------
    >>> _parse_repr_params(["nRs2=32", "rcut=6.0", "use_atm=false"])
    {'nRs2': 32, 'rcut': 6.0, 'use_atm': False}
    """
    if not raw:
        return {}
    result: dict[str, Any] = {}
    for item in raw:
        if "=" not in item:
            msg = f"--repr-param must be KEY=VALUE, got: {item!r}"
            raise ValueError(msg)
        key, _, val_str = item.partition("=")
        key = key.strip()
        val_str = val_str.strip()
        # Try int first, then float, then bool, then keep as str
        parsed: int | float | bool | str
        try:
            parsed = int(val_str)
        except ValueError:
            try:
                parsed = float(val_str)
            except ValueError:
                if val_str.lower() == "true":
                    parsed = True
                elif val_str.lower() == "false":
                    parsed = False
                else:
                    parsed = val_str
        result[key] = parsed
    return result


# ---------------------------------------------------------------------------
# Model factory
# ---------------------------------------------------------------------------


def _model_class(args: argparse.Namespace) -> type[BaseModel]:
    """The model class selected by --cuda / --representation / --regressor."""
    key = (bool(args.cuda), args.representation, args.regressor)
    if key not in MODELS:
        device = "CUDA" if args.cuda else "CPU"
        msg = (
            f"no {device} model for --representation {args.representation} "
            f"--regressor {args.regressor}"
        )
        raise ValueError(msg)
    return MODELS[key]


def _flag(dest: str) -> str:
    return "--" + dest.replace("_", "-")


def _model_kwargs(args: argparse.Namespace, cls: type[BaseModel]) -> dict[str, Any]:
    """Constructor arguments for *cls* from the flags the user set.

    Raises
    ------
    ValueError
        If a flag was given that *cls* does not take.
    """
    params = set(inspect.signature(cls.__init__).parameters) - {"self"}
    given: dict[str, tuple[str, Any]] = {}  # constructor name -> (flag, value)
    for dest in _MODEL_FLAGS:
        value = getattr(args, dest)
        if value is not None and value is not False:
            given[dest] = (_flag(dest), value)
    for regressor in ("krr", "rff"):
        solver = getattr(args, f"{regressor}_solver")
        if solver is None:
            continue
        if args.regressor != regressor:
            msg = f"{_flag(regressor + '_solver')} needs --regressor {regressor}"
            raise ValueError(msg)
        given["solver"] = (_flag(regressor + "_solver"), solver)
    repr_params = _parse_repr_params(args.repr_param)
    if repr_params:
        name = "kernel_params" if "kernel_params" in params else "repr_params"
        given[name] = ("--repr-param", repr_params)

    unused = sorted(flag for name, (flag, _) in given.items() if name not in params)
    unused = [f for f in unused if f.lstrip("-").replace("-", "_") not in _NOT_ONLY_MODEL]
    if unused:
        msg = f"{', '.join(unused)} not used by {cls.__name__}"
        raise ValueError(msg)
    return {name: value for name, (_, value) in given.items() if name in params}


def _build_model(
    args: argparse.Namespace,
    z_tr: list[NDArray[np.int32]],
    z_te: list[NDArray[np.int32]],
) -> BaseModel:
    """Construct the model selected by *args*.

    ``elements`` defaults to the elements of the training set and ``max_size`` to the
    largest molecule in train + test, for the models that take them.
    """
    cls = _model_class(args)
    kwargs = _model_kwargs(args, cls)
    params = inspect.signature(cls.__init__).parameters
    if "elements" in params and "elements" not in kwargs:
        kwargs["elements"] = sorted({int(z) for zi in z_tr for z in zi})
    if "max_size" in params and "max_size" not in kwargs:
        kwargs["max_size"] = max(len(z) for z in [*z_tr, *z_te])
    return cls(**kwargs)


# ---------------------------------------------------------------------------
# Output helpers
# ---------------------------------------------------------------------------


def _print_header(args: argparse.Namespace) -> None:
    print()
    print("=" * 62)
    print("  kernelcli — kernelforge model benchmark")
    print("=" * 62)
    print(f"  dataset        : {args.dataset}")
    print(f"  regressor      : {args.regressor.upper()}")
    print(f"  representation : {args.representation.upper()}")
    print(f"  device         : {'CUDA (GPU)' if args.cuda else 'CPU'}")
    print(f"  mode           : {args.mode}")
    if args.dataset.startswith("rmd17_"):
        print(f"  split          : {args.split}")
    for k, v in _parse_repr_params(args.repr_param).items():
        print(f"  repr-param     : {k}={v}")
    print("=" * 62)


def _print_model(model: BaseModel) -> None:
    print(f"\n[2] Model: {type(model).__name__}")
    for name, value in model.get_params().items():
        print(f"    {name:<16}: {value}")


def _print_data_summary(
    dataset: str,
    n_tr: int,
    n_te: int,
    z_tr: list[NDArray[np.int32]],
    E_tr: NDArray[np.float64],
) -> None:
    unique_z = sorted({int(z) for zi in z_tr for z in zi})
    sizes_tr = [len(z) for z in z_tr]
    print(f"\n[1] Dataset: {dataset}")
    print(f"    train / test    : {n_tr} / {n_te}")
    print(f"    elements (Z)    : {unique_z}")
    print(f"    atoms/mol (tr)  : {min(sizes_tr)}-{max(sizes_tr)}")
    print(f"    energy range(tr): {np.min(E_tr):.3f} .. {np.max(E_tr):.3f} kcal/mol")


# ---------------------------------------------------------------------------
# Argument parser
# ---------------------------------------------------------------------------

_MD = " Default: the model's."


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="kernelcli",
        description=(
            "kernelforge model testing CLI. Model hyperparameters default to the chosen "
            "model class's defaults."
        ),
    )
    add_verbose_argument(p)

    g = p.add_argument_group("data and model selection")
    g.add_argument("--dataset", required=True, choices=VALID_DATASETS, help="Dataset to use.")
    g.add_argument(
        "--regressor", default="krr", choices=["krr", "rff"], help="Regression method (krr)."
    )
    g.add_argument(
        "--representation",
        default="fchl19",
        choices=["fchl19", "fchl18", "invdist"],
        help="Molecular representation (fchl19).",
    )
    g.add_argument(
        "--mode",
        default="energy_and_force",
        choices=["energy_only", "force_only", "energy_and_force"],
        help="Training mode (energy_and_force).",
    )
    g.add_argument("--n-train", type=int, default=None, help="Number of training samples.")
    g.add_argument("--n-test", type=int, default=None, help="Number of test samples.")
    g.add_argument(
        "--split",
        type=int,
        default=1,
        choices=[1, 2, 3, 4, 5],
        help="Fold/split index (1-5) for rMD17 and QM9. Ignored for qm7b/small_mols_mini.",
    )
    g.add_argument(
        "--cuda",
        action="store_true",
        help=(
            "Use the GPU model for the representation/regressor: CudaGlobalKRRModel, "
            "CudaGlobalRFFModel, CudaLocalKRRModel, CudaLocalRFFModel or CudaFCHL18KRRModel. "
            "Requires the kernelforge-cuda extensions."
        ),
    )
    g.add_argument("--device", default=None, help="CUDA device, e.g. cuda:1 (--cuda only)." + _MD)
    g.add_argument(
        "--seed",
        type=int,
        default=None,
        help="RNG seed (RFF weights; QM7b split uses 42 if unset).",
    )
    g.add_argument("--save", default=None, metavar="PATH", help="Save fitted model to .npz file.")

    g = p.add_argument_group("hyperparameters")
    g.add_argument("--sigma", type=float, default=None, help="Kernel length-scale." + _MD)
    g.add_argument("--l2", type=float, default=None, help="L2 regularisation." + _MD)
    g.add_argument("--d-rff", type=int, default=None, help="RFF feature dimension." + _MD)
    g.add_argument(
        "--elements",
        type=int,
        nargs="+",
        default=None,
        metavar="Z",
        help="Element list for FCHL19, e.g. --elements 1 6 8. Default: the training set's.",
    )
    g.add_argument(
        "--max-size",
        type=int,
        default=None,
        help="FCHL18 max_size padding. Default: the largest molecule in train + test.",
    )
    g.add_argument(
        "--repr-param",
        action="append",
        default=None,
        metavar="KEY=VALUE",
        help=(
            "Override a representation or kernel parameter (repeatable). "
            "Values are auto-cast to int/float/bool/str. "
            "For FCHL19 (repr_params): nRs2, nRs3, nFourier, eta2, eta3, zeta, rcut, acut, "
            "two_body_decay, three_body_decay, three_body_weight. "
            "For FCHL18 (kernel_params): two_body_width, three_body_width, cut_distance, "
            "two_body_scaling, three_body_scaling, two_body_power, "
            "three_body_power, cut_start, fourier_order, use_atm, "
            "use_alchemy, alchemy_period_width, alchemy_group_width; "
            "with --cuda also three_body_weight_mode (0/1/2 or alias). "
            "Example: --repr-param rcut=6.0 --repr-param use_alchemy=true"
        ),
    )

    g = p.add_argument_group("CUDA local KRR (--cuda --representation fchl19 --regressor krr)")
    g.add_argument(
        "--krr-solver", default=None, choices=typing.get_args(KRRSolver), help="Solver." + _MD
    )
    g.add_argument(
        "--preprocessing",
        default=None,
        choices=typing.get_args(Preprocessing),
        help="Linear-system preprocessing." + _MD,
    )
    g.add_argument(
        "--spectral-rtol",
        type=float,
        default=None,
        help="Relative eigenvalue cutoff for --krr-solver eigh." + _MD,
    )
    g.add_argument(
        "--spectral-atol",
        type=float,
        default=None,
        help="Absolute eigenvalue cutoff for --krr-solver eigh." + _MD,
    )
    g.add_argument(
        "--spectral-max-rank",
        type=int,
        default=None,
        help="Rank cap for --krr-solver eigh." + _MD,
    )
    g.add_argument(
        "--cg-rtol", type=float, default=None, help="Relative residual tolerance for CG." + _MD
    )
    g.add_argument(
        "--cg-atol", type=float, default=None, help="Absolute residual tolerance for CG." + _MD
    )
    g.add_argument("--cg-max-iter", type=int, default=None, help="CG iteration cap." + _MD)

    g = p.add_argument_group("CUDA local RFF (--cuda --representation fchl19 --regressor rff)")
    g.add_argument(
        "--rff-solver", default=None, choices=typing.get_args(RFFSolver), help="Solver." + _MD
    )
    g.add_argument(
        "--rcond",
        type=float,
        default=None,
        help="SVD truncation threshold for --rff-solver svd (-1: eps heuristic)." + _MD,
    )
    g.add_argument(
        "--gels-variant",
        default=None,
        choices=typing.get_args(GelsVariant),
        help=(
            "Internal precision for --rff-solver gels (cusolverDn<variant>gels IRS): "
            "SS=single/single, SH=single/half, SB=single/bfloat16, SX=single/tf32." + _MD
        ),
    )
    g.add_argument(
        "--svdr-rank",
        type=int,
        default=None,
        help="Target rank k for --rff-solver svdr; k+p must be <= d_rff." + _MD,
    )
    g.add_argument(
        "--svdr-p", type=int, default=None, help="Oversampling p for --rff-solver svdr." + _MD
    )
    g.add_argument(
        "--svdr-niters",
        type=int,
        default=None,
        help="Power iterations for --rff-solver svdr." + _MD,
    )
    g.add_argument(
        "--n-pca", type=int, default=None, metavar="INT", help="Per-element PCA components."
    )
    g.add_argument("--pca-center", action="store_true", help="Center before PCA projection.")
    g.add_argument("--pca-whiten", action="store_true", help="Whiten PCA components.")

    g = p.add_argument_group("CUDA FCHL18 (--cuda --representation fchl18)")
    g.add_argument(
        "--dtype",
        default=None,
        choices=["float32", "float64"],
        help="Training precision (both use GPU rfp_potrf / rfp_potrs)." + _MD,
    )
    g.add_argument(
        "--infer-dtype",
        default=None,
        choices=["float32", "float64"],
        help="Inference precision, independent of --dtype; float32 is faster for MD." + _MD,
    )
    return p


# CUDA extensions each GPU model needs, for a clear error before any data is loaded.
_CUDA_EXTENSIONS: dict[str, tuple[str, ...]] = {
    "CudaGlobalKRRModel": ("cuda_global_kernels",),
    "CudaGlobalRFFModel": ("cuda_global_kernels", "cuda_rff"),
    "CudaLocalKRRModel": ("cuda_local_kernels", "cuda_fchl19_repr"),
    "CudaLocalRFFModel": ("cuda_local_kernels", "cuda_fchl19_repr", "cuda_rff"),
    "CudaFCHL18KRRModel": ("cuda_fchl18_kernel", "cuda_fchl18_repr"),
}


def _validate(args: argparse.Namespace, parser: argparse.ArgumentParser) -> None:
    """Validate cross-argument constraints (calls ``parser.error`` on failure)."""
    try:
        cls = _model_class(args)
        _model_kwargs(args, cls)
    except ValueError as e:
        parser.error(str(e))

    if args.cuda:
        import importlib.util

        from kernelforge.cuda import CUDA_EXT_HINT

        for mod in _CUDA_EXTENSIONS[cls.__name__]:
            if importlib.util.find_spec(f"kernelforge._ext.{mod}") is None:
                parser.error(f"{cls.__name__} requires {mod} (not built).\n{CUDA_EXT_HINT}")

    # CPU FCHL18 kernels take product three-body weights only; the key would reach them
    # as an unexpected keyword.
    if (
        args.representation == "fchl18"
        and not args.cuda
        and "three_body_weight_mode" in _parse_repr_params(args.repr_param)
    ):
        parser.error(
            "--repr-param three_body_weight_mode requires --cuda "
            "(CPU FCHL18 uses product weights only)."
        )

    if args.representation == "invdist" and args.dataset in ("qm7b", "qm9", "small_mols_mini"):
        parser.error(
            f"--representation invdist requires all molecules to have the same atom count. "
            f"Dataset '{args.dataset}' has variable-size molecules. Use an rMD17 dataset."
        )
    if args.dataset in ("qm7b", "qm9") and args.mode in ("force_only", "energy_and_force"):
        parser.error(
            f"{args.dataset.upper()} dataset has no forces. "
            f"Use --mode energy_only (got --mode {args.mode})."
        )
    if args.dataset == "small_mols_mini" and args.mode == "force_only":
        parser.error(
            "small_mols_mini training in force_only mode is not supported via kernelcli. "
            "Use energy_only or energy_and_force."
        )


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def run(args: argparse.Namespace) -> None:
    """Execute the full train / evaluate pipeline."""
    _print_header(args)

    # ------------------------------------------------------------------
    # 1. Load data
    # ------------------------------------------------------------------
    t0 = time.perf_counter()

    if args.dataset.startswith("rmd17_"):
        train, test = datasets.load_rmd17(
            args.dataset[len("rmd17_") :], args.split, n_train=args.n_train, n_test=args.n_test
        )
    elif args.dataset == "qm7b":
        train, test = datasets.load_qm7b(
            n_train=args.n_train or 5000,
            n_test=args.n_test or 2000,
            seed=42 if args.seed is None else args.seed,
        )
    elif args.dataset == "qm9":
        train, test = datasets.load_qm9(
            n_train=args.n_train or 1000, n_test=args.n_test or 500, split=args.split
        )
    else:  # small_mols_mini
        train, test = datasets.load_small_mols_mini(n_train=args.n_train, n_test=args.n_test)
    coords_tr, z_tr, E_tr, F_tr = train.coords, train.z, train.energies, train.forces
    coords_te, z_te, E_te, F_te = test.coords, test.z, test.energies, test.forces
    if E_tr is None or E_te is None:  # every supported dataset has energies
        msg = f"dataset {args.dataset!r} has no energies"
        raise ValueError(msg)

    load_time = time.perf_counter() - t0
    _print_data_summary(args.dataset, len(E_tr), len(E_te), z_tr, E_tr)
    print(f"    loaded in       : {load_time:.2f}s")

    # ------------------------------------------------------------------
    # 2. Build and fit the model
    # ------------------------------------------------------------------
    model = _build_model(args, z_tr, z_te)
    _print_model(model)

    fit_energies = E_tr if args.mode in ("energy_only", "energy_and_force") else None
    fit_forces = F_tr if args.mode in ("force_only", "energy_and_force") else None

    t0 = time.perf_counter()
    model.fit(coords_tr, z_tr, energies=fit_energies, forces=fit_forces)
    fit_time = time.perf_counter() - t0

    print(f"    fitted in       : {fit_time:.2f}s")
    print(f"    training_mode   : {model.training_mode_}")
    if len(model.baseline_elements_) > 0:
        baseline_str = "  ".join(
            f"Z{z}={e:.4f}"
            for z, e in zip(model.baseline_elements_, model.element_energies_, strict=True)
        )
        print(f"    element energies: {baseline_str}  kcal/mol")

    if "energy" in model.train_score_:
        print(f"    train energy    : {model.train_score_['energy']}")
    if "force" in model.train_score_:
        print(f"    train force     : {model.train_score_['force']}")

    # ------------------------------------------------------------------
    # 3. Score on the test set (energies unless force-only training — those
    #    energies are only defined up to a constant — and forces when the dataset
    #    has them and the model predicts them)
    # ------------------------------------------------------------------
    t0 = time.perf_counter()
    test_scores = model.score(
        coords_te,
        z_te,
        energies=E_te if args.mode != "force_only" else None,
        forces=F_te if F_te is not None and model.supports_forces else None,
    )
    score_time = time.perf_counter() - t0

    print(f"\n[3] Test set ({len(E_te)} molecules, scored in {score_time:.2f}s)")
    if "energy" in test_scores:
        print(f"    test  energy    : {test_scores['energy']}")
    if "force" in test_scores:
        print(f"    test  force     : {test_scores['force']}")

    # ------------------------------------------------------------------
    # 4. Optional save
    # ------------------------------------------------------------------
    if args.save is not None:
        save_path = Path(args.save)
        model.save(save_path)
        print(f"\n[4] Model saved to {save_path}")

    print("\n" + "=" * 62 + "\nDone.\n" + "=" * 62)


def main() -> None:
    """Entry point for the ``kernelcli`` command."""
    parser = _build_parser()
    args = parser.parse_args()
    _validate(args, parser)
    configure_logging(verbose=args.verbose)
    try:
        run(args)
    except ValueError as e:  # invalid hyperparameter values, reported by the model
        parser.exit(2, f"kernelcli: error: {e}\n")


if __name__ == "__main__":
    main()
