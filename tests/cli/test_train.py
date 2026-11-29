"""Tests for kernelforge.cli.train."""

from __future__ import annotations

import argparse
import importlib.util
import inspect
from pathlib import Path

import numpy as np
import pytest

from kernelforge.cli.train import (
    MODELS,
    _build_model,
    _build_parser,
    _parse_repr_params,
    _validate,
    run,
)
from kernelforge.models.registry import load_model

# ---------------------------------------------------------------------------
# Argument validation
# ---------------------------------------------------------------------------

REJECTED = [  # (argv, part of the error message)
    (("--representation", "fchl18", "--regressor", "rff"), "no CPU model"),
    (
        ("--representation", "fchl18", "--repr-param", "three_body_weight_mode=1"),
        "three_body_weight_mode requires --cuda",
    ),
    (("--representation", "invdist"), "same atom count"),  # small_mols_mini varies in size
    (("--dataset", "qm7b", "--mode", "force_only"), "has no forces"),
    (("--dataset", "qm9", "--mode", "energy_and_force"), "has no forces"),
    (("--mode", "force_only"), "force_only mode is not supported"),
    (
        (
            *("--dataset", "rmd17_ethanol", "--cuda", "--mode", "force_only"),
            *("--representation", "fchl18", "--regressor", "rff"),
        ),
        "no CUDA model",
    ),
    (("--representation", "fchl18", "--dtype", "float32"), "--dtype not used"),  # CUDA only
]

ACCEPTED = [
    (),  # fchl19 + krr
    ("--regressor", "rff"),
    ("--representation", "fchl18"),
    ("--dataset", "qm9", "--mode", "energy_only"),
    ("--representation", "fchl18", "--cuda", "--repr-param", "three_body_weight_mode=1"),
    ("--dataset", "rmd17_ethanol", "--cuda", "--mode", "force_only", "--representation", "fchl18"),
    ("--dataset", "rmd17_ethanol", "--cuda", "--mode", "force_only", "--regressor", "rff"),
    (
        *("--dataset", "qm7b", "--cuda", "--representation", "fchl18", "--mode", "energy_only"),
        *("--dtype", "float64", "--infer-dtype", "float32"),
    ),
]


def _parse(argv: tuple[str, ...]) -> tuple[argparse.Namespace, argparse.ArgumentParser]:
    parser = _build_parser()
    if "--dataset" not in argv:
        argv = ("--dataset", "small_mols_mini", *argv)
    return parser.parse_args(list(argv)), parser


@pytest.fixture
def cuda_built(monkeypatch: pytest.MonkeyPatch) -> None:
    """Pretend the CUDA extensions are built (validation only checks find_spec)."""
    monkeypatch.setattr(importlib.util, "find_spec", lambda _name: object())


@pytest.mark.usefixtures("cuda_built")
def test_validate_rejects(capsys: pytest.CaptureFixture[str]) -> None:
    for argv, message in REJECTED:
        args, parser = _parse(argv)
        try:
            _validate(args, parser)
        except SystemExit:
            pass
        else:
            pytest.fail(f"accepted {argv}")
        assert message in capsys.readouterr().err, argv


@pytest.mark.usefixtures("cuda_built")
def test_validate_accepts() -> None:
    for argv in ACCEPTED:
        args, parser = _parse(argv)
        _validate(args, parser)


# ---------------------------------------------------------------------------
# Model factory
# ---------------------------------------------------------------------------

Z_TR = [np.array([1, 6, 8, 1, 1, 1, 1, 1, 1], dtype=np.int32)] * 5


def _args(*argv: str) -> argparse.Namespace:
    return _build_parser().parse_args(["--dataset", "small_mols_mini", *argv])


def _default(cls: type, name: str) -> object:
    return inspect.signature(cls.__init__).parameters[name].default


@pytest.mark.parametrize(
    ("argv", "cls_name"),
    [
        ((), "LocalKRRModel"),
        (("--regressor", "rff"), "LocalRFFModel"),
        (("--representation", "fchl18"), "FCHL18KRRModel"),
        (("--representation", "invdist"), "GlobalKRRModel"),
        (("--representation", "invdist", "--regressor", "rff"), "GlobalRFFModel"),
    ],
)
def test_selects_cpu_model(argv: tuple[str, ...], cls_name: str) -> None:
    model = _build_model(_args(*argv), Z_TR, Z_TR)
    assert type(model).__name__ == cls_name
    args = _args(*argv)
    assert MODELS[(False, args.representation, args.regressor)].__name__ == cls_name


def test_unset_flags_use_model_defaults() -> None:
    from kernelforge.models import FCHL18KRRModel, LocalKRRModel

    model = _build_model(_args(), Z_TR, Z_TR)
    assert model.get_params()["sigma"] == _default(LocalKRRModel, "sigma")
    model = _build_model(_args("--representation", "fchl18"), Z_TR, Z_TR)
    assert model.get_params()["l2"] == _default(FCHL18KRRModel, "l2")


def test_flags_reach_the_model() -> None:
    argv = ("--regressor", "rff", "--sigma", "7", "--d-rff", "32", "--seed", "3")
    params = _build_model(_args(*argv), Z_TR, Z_TR).get_params()
    assert (params["sigma"], params["d_rff"], params["seed"]) == (7.0, 32, 3)
    # --seed also drives the QM7b split, so KRR models silently ignore it.
    _build_model(_args("--seed", "7"), Z_TR, Z_TR)


def test_auto_elements_and_max_size_with_overrides() -> None:
    assert _build_model(_args(), Z_TR, Z_TR).get_params()["elements"] == [1, 6, 8]
    model = _build_model(_args("--elements", "1", "6", "8", "16"), Z_TR, Z_TR)
    assert model.get_params()["elements"] == [1, 6, 8, 16]
    model = _build_model(_args("--representation", "fchl18"), Z_TR, Z_TR)
    assert model.get_params()["max_size"] == 9  # largest molecule in train + test
    model = _build_model(_args("--representation", "fchl18", "--max-size", "15"), Z_TR, Z_TR)
    assert model.get_params()["max_size"] == 15


def test_repr_param_maps_to_kernel_params_for_fchl18() -> None:
    model = _build_model(
        _args("--representation", "fchl18", "--repr-param", "cut_distance=6.0"), Z_TR, Z_TR
    )
    assert model.get_params()["kernel_params"] == {"cut_distance": 6.0}


@pytest.mark.parametrize(
    ("argv", "message"),
    [
        (("--d-rff", "64"), "--d-rff not used by LocalKRRModel"),
        (("--regressor", "rff", "--krr-solver", "cg"), "--krr-solver needs --regressor krr"),
        (("--representation", "fchl18", "--regressor", "rff"), "no CPU model"),
    ],
)
def test_rejects_flags_the_model_does_not_take(argv: tuple[str, ...], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        _build_model(_args(*argv), Z_TR, Z_TR)


@pytest.mark.cuda
def test_cuda_solvers_reach_the_models() -> None:
    model = _build_model(
        _args("--cuda", "--krr-solver", "cg", "--cg-max-iter", "5", "--device", "cuda:0"),
        Z_TR,
        Z_TR,
    )
    params = model.get_params()
    assert (params["solver"], params["cg_max_iter"], params["device"]) == ("cg", 5, "cuda:0")
    model = _build_model(_args("--cuda", "--regressor", "rff", "--rff-solver", "svd"), Z_TR, Z_TR)
    assert model.get_params()["solver"] == "svd"
    with pytest.raises(ValueError, match="cg_max_iter must be > 0"):
        _build_model(_args("--cuda", "--cg-max-iter", "0"), Z_TR, Z_TR)


# ---------------------------------------------------------------------------
# End-to-end run() on small_mols_mini (bundled, no downloads)
# ---------------------------------------------------------------------------


def test_run_fchl19_krr_energy_and_force(tmp_path: Path, capsys: pytest.CaptureFixture) -> None:
    save = tmp_path / "model.npz"
    args = _args(
        "--n-train", "10", "--n-test", "10", "--sigma", "20", "--l2", "1e-6",
        "--elements", "1", "6", "7", "8",
        "--repr-param", "rcut=6.0", "--repr-param", "nRs2=16",
        "--save", str(save),
    )  # fmt: skip
    run(args)
    out = capsys.readouterr().out
    assert "energy" in out
    assert "force" in out
    assert "repr-param" in out
    assert "Done" in out
    model = load_model(save)
    assert model.get_params()["elements"] == [1, 6, 7, 8]
    assert model.get_params()["repr_params"] == {"rcut": 6.0, "nRs2": 16}


def test_run_fchl18_krr_energy_only(capsys: pytest.CaptureFixture) -> None:
    args = _args(
        "--representation", "fchl18", "--mode", "energy_only",
        "--n-train", "10", "--n-test", "10", "--sigma", "2.5", "--l2", "1e-8",
        "--max-size", "25", "--repr-param", "cut_distance=6.0",
    )  # fmt: skip
    run(args)
    out = capsys.readouterr().out
    assert "energy" in out
    assert "repr-param" in out
    assert "Done" in out


# ---------------------------------------------------------------------------
# _parse_repr_params
# ---------------------------------------------------------------------------


def test_parse_repr_params_types() -> None:
    assert _parse_repr_params(None) == {}
    assert _parse_repr_params([]) == {}
    parsed = _parse_repr_params(
        ["nRs2=32", "rcut=6.0", "a=true", "b=True", "c=false", "d=False", "name=gaussian"]
    )
    assert parsed == {
        "nRs2": 32,
        "rcut": 6.0,
        "a": True,
        "b": True,
        "c": False,
        "d": False,
        "name": "gaussian",
    }
    assert [type(parsed[k]) for k in ("nRs2", "rcut", "a", "name")] == [int, float, bool, str]


def test_parse_repr_params_missing_equals_raises() -> None:
    with pytest.raises(ValueError, match="KEY=VALUE"):
        _parse_repr_params(["nRs2"])
