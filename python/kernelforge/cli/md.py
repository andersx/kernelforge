"""kernelmd — command-line interface for KernelForge MD simulations.

Usage
-----
    kernelmd --model model.npz --structure start.xyz --steps 5000 --dt 0.5 \\
             --temperature 300 --output traj.extxyz --interval 10

The model is loaded from a ``.npz`` file written by ``model.save()``.
The starting geometry can be any format that ASE can read (.xyz, .extxyz,
SDF, PDB, …).  The trajectory is written as extended-XYZ by default.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

from kernelforge.cli._common import add_verbose_argument, configure_logging

# ---------------------------------------------------------------------------
# Model loading
# ---------------------------------------------------------------------------


#: --model-class choices -> model class names (see kernelforge.models.registry).
_CLI_CLASS_MAP: dict[str, str] = {
    "local-krr": "LocalKRRModel",
    "local-rff": "LocalRFFModel",
    "fchl18-krr": "FCHL18KRRModel",
    "global-krr": "GlobalKRRModel",
    "global-rff": "GlobalRFFModel",
    "cuda-local-krr": "CudaLocalKRRModel",
    "cuda-local-rff": "CudaLocalRFFModel",
    "cuda-fchl18-krr": "CudaFCHL18KRRModel",
    "cuda-global-krr": "CudaGlobalKRRModel",
    "cuda-global-rff": "CudaGlobalRFFModel",
}


def _load_model(model_path: Path, model_class_arg: str, device: str | None = None) -> Any:  # noqa: ANN401
    """Load a saved KernelForge model from *model_path*.

    *model_class_arg* is ``'auto'`` (use the class recorded in the file) or a CLI
    name such as ``'cuda-local-krr'``, in which case the file must hold that class.
    *device* overrides the saved CUDA device (CUDA models only).
    """
    from kernelforge.models.registry import get_model_class, load_model

    if not model_path.exists():
        print(f"[kernelmd] ERROR: model file not found: {model_path}", file=sys.stderr)
        sys.exit(1)
    overrides = {} if device is None else {"device": device}
    try:
        if model_class_arg == "auto":
            model = load_model(model_path, **overrides)
        else:
            model = get_model_class(_CLI_CLASS_MAP[model_class_arg]).load(model_path, **overrides)
    except ValueError as e:
        reason = str(e)
        if device is not None and "no parameter" in reason:
            reason = "--device only applies to CUDA models"
        print(f"[kernelmd] ERROR: {reason}", file=sys.stderr)
        sys.exit(1)
    print(f"[kernelmd] Loaded {type(model).__name__} from {model_path}")
    return model


def _load_structure(structure_path: Path) -> object:
    """Load the initial geometry using ASE io.read."""
    try:
        from ase.io import read
    except ImportError as exc:
        msg = (
            "ASE is required for kernelmd. "
            "Install it with:  pip install 'kernelforge[ase]'  or  pip install ase"
        )
        raise ImportError(msg) from exc

    if not structure_path.exists():
        print(
            f"[kernelmd] ERROR: structure file not found: {structure_path}",
            file=sys.stderr,
        )
        sys.exit(1)

    atoms = read(str(structure_path))
    print(f"[kernelmd] Loaded structure: {len(atoms)} atoms ({structure_path.name})")
    return atoms


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="kernelmd",
        description="Run NVE molecular dynamics with a saved KernelForge model.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    add_verbose_argument(p)
    p.add_argument("--model", required=True, type=Path, help="Path to saved model (.npz).")
    p.add_argument(
        "--structure",
        required=True,
        type=Path,
        help="Initial geometry in any ASE-readable format (.xyz, .extxyz, SDF, …).",
    )
    p.add_argument("--steps", type=int, default=1000, help="Number of MD steps.")
    p.add_argument("--dt", type=float, default=0.5, help="Timestep in femtoseconds.")
    p.add_argument(
        "--temperature",
        type=float,
        default=300.0,
        help=(
            "Temperature (K) for Maxwell-Boltzmann velocity initialisation. "
            "Set to 0 to keep existing momenta."
        ),
    )
    p.add_argument(
        "--output",
        type=Path,
        default=Path("md.extxyz"),
        help="Trajectory output path (.extxyz or .traj).",
    )
    p.add_argument(
        "--interval",
        type=int,
        default=10,
        help="Save a trajectory frame every INTERVAL steps.",
    )
    p.add_argument(
        "--logfile",
        type=Path,
        default=Path("md.log"),
        help="Plain-text log file path (step, time, energies, temperature).",
    )
    p.add_argument(
        "--log-interval",
        type=int,
        default=10,
        help="Write a log entry every LOG_INTERVAL steps.",
    )
    p.add_argument(
        "--units",
        default="kcal/mol",
        choices=["kcal/mol", "eV"],
        help="Energy/force units used during model training.",
    )
    p.add_argument(
        "--model-class",
        default="auto",
        choices=["auto", *_CLI_CLASS_MAP],
        help="Model class to load ('auto' reads it from the model file).",
    )
    p.add_argument(
        "--device",
        default=None,
        help="CUDA device for CUDA models, e.g. 'cuda:1' (default: the one saved with the model).",
    )
    p.add_argument("--seed", type=int, default=42, help="Random seed for velocity initialisation.")
    p.add_argument(
        "--ensemble",
        default="nve",
        choices=["nve", "nvt-langevin"],
        help=(
            "MD ensemble.  'nve' (default): microcanonical NVE via VelocityVerlet. "
            "'nvt-langevin': canonical NVT via Langevin thermostat."
        ),
    )
    p.add_argument(
        "--friction",
        type=float,
        default=0.01,
        help="Langevin friction coefficient in fs⁻¹ (only used with --ensemble nvt-langevin).",
    )
    p.add_argument(
        "--equil",
        type=int,
        default=0,
        dest="n_equil",
        help="Number of silent equilibration steps before production.",
    )
    return p


def main() -> None:
    """Entry point for the ``kernelmd`` CLI command."""
    parser = _build_parser()
    args = parser.parse_args()
    configure_logging(verbose=args.verbose)

    model = _load_model(args.model, args.model_class, args.device)
    atoms = _load_structure(args.structure)

    temperature = args.temperature if args.temperature > 0 else None

    print(
        f"[kernelmd] {args.ensemble.upper()} MD: {args.steps} steps x {args.dt} fs"
        + (f" @ {temperature} K (Maxwell-Boltzmann init)" if temperature else "")
        + (f", friction={args.friction} fs⁻¹" if args.ensemble == "nvt-langevin" else "")
    )
    print(f"[kernelmd] Trajectory → {args.output}")
    print(f"[kernelmd] Log        → {args.logfile}")

    from kernelforge.ase.md import run_md

    frames = run_md(
        model=model,
        atoms=atoms,
        n_steps=args.steps,
        dt=args.dt,
        temperature=temperature,
        n_equil=args.n_equil,
        trajectory_file=args.output,
        traj_interval=args.interval,
        logfile=args.logfile,
        log_interval=args.log_interval,
        units=args.units,
        seed=args.seed,
        ensemble=args.ensemble,
        friction=args.friction,
    )

    # Write extxyz trajectory if the user asked for .extxyz output
    # (ASE Trajectory writes .traj binary; extxyz needs ase.io.write)
    if str(args.output).endswith(".extxyz"):
        try:
            from ase.io import write

            write(str(args.output), frames)
            print(f"[kernelmd] Wrote {len(frames)} frames to {args.output} (extxyz)")
        except Exception as exc:  # noqa: BLE001
            print(f"[kernelmd] WARNING: could not write extxyz: {exc}", file=sys.stderr)

    print(f"[kernelmd] Done.  {len(frames)} frames saved.")


if __name__ == "__main__":
    main()
