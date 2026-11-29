"""Tests for kernelforge.cli.train."""

from __future__ import annotations

import argparse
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
from kernelforge.datasets import load_small_mols_mini

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def small_mols_data():
    """Load a tiny slice of small_mols_mini for fast tests."""
    tr, te = load_small_mols_mini(n_train=10, n_test=10)
    return tr.coords, tr.z, tr.energies, tr.forces, te.coords, te.z, te.energies, te.forces


# ---------------------------------------------------------------------------
# Argument parser / validation
# ---------------------------------------------------------------------------


class TestValidation:
    def test_fchl18_rff_error(self):
        """FCHL18 + RFF should raise a parser error."""
        parser = _build_parser()
        args = parser.parse_args(
            ["--dataset", "small_mols_mini", "--representation", "fchl18", "--regressor", "rff"]
        )
        with pytest.raises(SystemExit):
            _validate(args, parser)

    def test_qm7b_force_only_error(self):
        """QM7b + force_only should raise a parser error."""
        parser = _build_parser()
        args = parser.parse_args(["--dataset", "qm7b", "--mode", "force_only"])
        with pytest.raises(SystemExit):
            _validate(args, parser)

    def test_qm7b_energy_and_force_error(self):
        """QM7b + energy_and_force should raise a parser error."""
        parser = _build_parser()
        args = parser.parse_args(["--dataset", "qm7b", "--mode", "energy_and_force"])
        with pytest.raises(SystemExit):
            _validate(args, parser)

    def test_qm9_force_only_error(self):
        """QM9 + force_only should raise a parser error."""
        parser = _build_parser()
        args = parser.parse_args(["--dataset", "qm9", "--mode", "force_only"])
        with pytest.raises(SystemExit):
            _validate(args, parser)

    def test_qm9_energy_and_force_error(self):
        """QM9 + energy_and_force should raise a parser error."""
        parser = _build_parser()
        args = parser.parse_args(["--dataset", "qm9", "--mode", "energy_and_force"])
        with pytest.raises(SystemExit):
            _validate(args, parser)

    def test_qm9_energy_only_passes(self):
        """QM9 + energy_only should validate."""
        parser = _build_parser()
        args = parser.parse_args(["--dataset", "qm9", "--mode", "energy_only"])
        _validate(args, parser)

    def test_small_mols_force_only_error(self):
        """small_mols_mini + force_only should raise a parser error."""
        parser = _build_parser()
        args = parser.parse_args(["--dataset", "small_mols_mini", "--mode", "force_only"])
        with pytest.raises(SystemExit):
            _validate(args, parser)

    def test_valid_fchl19_krr_passes(self):
        """Valid args should not raise."""
        parser = _build_parser()
        args = parser.parse_args(
            ["--dataset", "small_mols_mini", "--representation", "fchl19", "--regressor", "krr"]
        )
        _validate(args, parser)  # Should not raise

    def test_valid_fchl18_krr_passes(self):
        """FCHL18 + KRR is valid."""
        parser = _build_parser()
        args = parser.parse_args(
            ["--dataset", "small_mols_mini", "--representation", "fchl18", "--regressor", "krr"]
        )
        _validate(args, parser)  # Should not raise

    def test_fchl18_elements_rejected(self) -> None:
        """--elements is FCHL19-only."""
        parser = _build_parser()
        args = parser.parse_args(
            [
                "--dataset",
                "small_mols_mini",
                "--representation",
                "fchl18",
                "--elements",
                "1",
                "6",
                "8",
            ]
        )
        with pytest.raises(SystemExit):
            _validate(args, parser)

    def test_fchl18_three_body_weight_mode_requires_cuda(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """three_body_weight_mode is CUDA-only."""
        import importlib.util

        monkeypatch.setattr(importlib.util, "find_spec", lambda _name: object())
        parser = _build_parser()
        args = parser.parse_args(
            [
                "--dataset",
                "small_mols_mini",
                "--representation",
                "fchl18",
                "--repr-param",
                "three_body_weight_mode=1",
            ]
        )
        with pytest.raises(SystemExit):
            _validate(args, parser)
        args = parser.parse_args(
            [
                "--dataset",
                "small_mols_mini",
                "--representation",
                "fchl18",
                "--cuda",
                "--repr-param",
                "three_body_weight_mode=1",
            ]
        )
        _validate(args, parser)

    def test_valid_fchl19_rff_passes(self):
        """FCHL19 + RFF is valid."""
        parser = _build_parser()
        args = parser.parse_args(
            ["--dataset", "small_mols_mini", "--representation", "fchl19", "--regressor", "rff"]
        )
        _validate(args, parser)  # Should not raise

    def test_invalid_dataset_rejected(self):
        """Unknown dataset should be rejected by argparse."""
        parser = _build_parser()
        with pytest.raises(SystemExit):
            parser.parse_args(["--dataset", "not_a_dataset"])

    def test_split_choices(self):
        """--split must be 1-5."""
        parser = _build_parser()
        with pytest.raises(SystemExit):
            parser.parse_args(["--dataset", "rmd17_ethanol", "--split", "6"])

    def test_cuda_force_only_allowed_representations(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """--cuda --mode force_only is valid for invdist/fchl19/fchl18 (+ RFF where allowed)."""
        import importlib.util

        monkeypatch.setattr(importlib.util, "find_spec", lambda _name: object())
        parser = _build_parser()
        cases = [
            [
                "--dataset",
                "rmd17_ethanol",
                "--cuda",
                "--mode",
                "force_only",
                "--representation",
                "invdist",
            ],
            [
                "--dataset",
                "rmd17_ethanol",
                "--cuda",
                "--mode",
                "force_only",
                "--representation",
                "fchl19",
            ],
            [
                "--dataset",
                "rmd17_ethanol",
                "--cuda",
                "--mode",
                "force_only",
                "--representation",
                "fchl18",
            ],
            [
                "--dataset",
                "rmd17_ethanol",
                "--cuda",
                "--mode",
                "force_only",
                "--representation",
                "invdist",
                "--regressor",
                "rff",
            ],
            [
                "--dataset",
                "rmd17_ethanol",
                "--cuda",
                "--mode",
                "force_only",
                "--representation",
                "fchl19",
                "--regressor",
                "rff",
            ],
        ]
        for argv in cases:
            args = parser.parse_args(argv)
            _validate(args, parser)  # Should not raise

    def test_cuda_force_only_rff_fchl18_rejected(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """CUDA RFF + force_only is not supported with fchl18."""
        import importlib.util

        monkeypatch.setattr(importlib.util, "find_spec", lambda _name: object())
        parser = _build_parser()
        args = parser.parse_args(
            [
                "--dataset",
                "rmd17_ethanol",
                "--cuda",
                "--mode",
                "force_only",
                "--representation",
                "fchl18",
                "--regressor",
                "rff",
            ]
        )
        with pytest.raises(SystemExit):
            _validate(args, parser)

    def test_dtype_float32_requires_cuda_fchl18(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """--dtype float32 is only valid with --cuda --representation fchl18."""
        import importlib.util

        monkeypatch.setattr(importlib.util, "find_spec", lambda _name: object())
        parser = _build_parser()
        # without cuda
        args = parser.parse_args(
            [
                "--dataset",
                "qm7b",
                "--representation",
                "fchl18",
                "--mode",
                "energy_only",
                "--dtype",
                "float32",
            ]
        )
        with pytest.raises(SystemExit):
            _validate(args, parser)
        # cuda but wrong representation
        args = parser.parse_args(
            [
                "--dataset",
                "rmd17_ethanol",
                "--cuda",
                "--representation",
                "fchl19",
                "--dtype",
                "float32",
            ]
        )
        with pytest.raises(SystemExit):
            _validate(args, parser)
        # valid
        args = parser.parse_args(
            [
                "--dataset",
                "qm7b",
                "--cuda",
                "--representation",
                "fchl18",
                "--mode",
                "energy_only",
                "--dtype",
                "float32",
            ]
        )
        _validate(args, parser)

    def test_infer_dtype_float32_requires_cuda_fchl18(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Non-default --infer-dtype float32 is only valid with --cuda fchl18.

        Default ``float64`` is a no-op on the CPU path (ignored).
        """
        import importlib.util

        monkeypatch.setattr(importlib.util, "find_spec", lambda _name: object())
        parser = _build_parser()
        # without cuda: non-default infer_dtype rejected
        args = parser.parse_args(
            [
                "--dataset",
                "qm7b",
                "--representation",
                "fchl18",
                "--mode",
                "energy_only",
                "--infer-dtype",
                "float32",
            ]
        )
        with pytest.raises(SystemExit):
            _validate(args, parser)
        # cuda fchl18: both dtypes OK
        args = parser.parse_args(
            [
                "--dataset",
                "qm7b",
                "--cuda",
                "--representation",
                "fchl18",
                "--mode",
                "energy_only",
                "--dtype",
                "float64",
                "--infer-dtype",
                "float32",
            ]
        )
        _validate(args, parser)
        # default float64 without cuda is allowed (ignored by CPU model)
        args = parser.parse_args(
            [
                "--dataset",
                "qm7b",
                "--representation",
                "fchl18",
                "--mode",
                "energy_only",
            ]
        )
        _validate(args, parser)


# ---------------------------------------------------------------------------
# Model factory
# ---------------------------------------------------------------------------

Z_TR = [np.array([1, 6, 8, 1, 1, 1, 1, 1, 1], dtype=np.int32)] * 5


def _args(*argv: str) -> argparse.Namespace:
    return _build_parser().parse_args(["--dataset", "small_mols_mini", *argv])


class TestBuildModel:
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
    def test_selects_cpu_model(self, argv: tuple[str, ...], cls_name: str) -> None:
        model = _build_model(_args(*argv), Z_TR, Z_TR)
        assert type(model).__name__ == cls_name
        assert MODELS[(False, model_rep(argv), model_reg(argv))].__name__ == cls_name

    def test_unset_flags_use_model_defaults(self) -> None:
        from kernelforge.models import FCHL18KRRModel, LocalKRRModel

        model = _build_model(_args(), Z_TR, Z_TR)
        assert model.get_params()["sigma"] == inspect_default(LocalKRRModel, "sigma")
        model = _build_model(_args("--representation", "fchl18"), Z_TR, Z_TR)
        assert model.get_params()["l2"] == inspect_default(FCHL18KRRModel, "l2")

    def test_flags_reach_the_model(self) -> None:
        argv = ("--regressor", "rff", "--sigma", "7", "--d-rff", "32", "--seed", "3")
        params = _build_model(_args(*argv), Z_TR, Z_TR).get_params()
        assert (params["sigma"], params["d_rff"], params["seed"]) == (7.0, 32, 3)

    def test_auto_elements(self) -> None:
        model = _build_model(_args(), Z_TR, Z_TR)
        assert model.get_params()["elements"] == [1, 6, 8]

    def test_override_elements(self) -> None:
        model = _build_model(_args("--elements", "1", "6", "8", "16"), Z_TR, Z_TR)
        assert model.get_params()["elements"] == [1, 6, 8, 16]

    def test_auto_max_size(self) -> None:
        model = _build_model(_args("--representation", "fchl18"), Z_TR, Z_TR)
        assert model.get_params()["max_size"] == 9  # both z_tr and z_te have 9-atom molecules

    def test_override_max_size(self) -> None:
        model = _build_model(_args("--representation", "fchl18", "--max-size", "15"), Z_TR, Z_TR)
        assert model.get_params()["max_size"] == 15

    def test_repr_param_maps_to_kernel_params_for_fchl18(self) -> None:
        model = _build_model(
            _args("--representation", "fchl18", "--repr-param", "cut_distance=6.0"), Z_TR, Z_TR
        )
        assert model.get_params()["kernel_params"] == {"cut_distance": 6.0}

    @pytest.mark.parametrize(
        ("argv", "message"),
        [
            (("--d-rff", "64"), "--d-rff not used by LocalKRRModel"),
            (("--krr-solver", "cg"), "--krr-solver not used by LocalKRRModel"),
            (("--regressor", "rff", "--krr-solver", "cg"), "--krr-solver needs --regressor krr"),
            (("--rff-solver", "svd"), "--rff-solver needs --regressor rff"),
            (("--device", "cuda:0"), "--device not used by LocalKRRModel"),
            (("--representation", "fchl18", "--regressor", "rff"), "no CPU model"),
        ],
    )
    def test_rejects_flags_the_model_does_not_take(
        self, argv: tuple[str, ...], message: str
    ) -> None:
        with pytest.raises(ValueError, match=message):
            _build_model(_args(*argv), Z_TR, Z_TR)

    def test_seed_is_not_model_only(self) -> None:
        """--seed also drives the QM7b split, so KRR models silently ignore it."""
        _build_model(_args("--seed", "7"), Z_TR, Z_TR)

    @pytest.mark.cuda
    def test_cuda_solvers_reach_the_models(self) -> None:
        model = _build_model(
            _args("--cuda", "--krr-solver", "cg", "--cg-max-iter", "5", "--device", "cuda:0"),
            Z_TR,
            Z_TR,
        )
        params = model.get_params()
        assert (params["solver"], params["cg_max_iter"], params["device"]) == ("cg", 5, "cuda:0")
        model = _build_model(
            _args("--cuda", "--regressor", "rff", "--rff-solver", "svd"), Z_TR, Z_TR
        )
        assert model.get_params()["solver"] == "svd"

    @pytest.mark.cuda
    def test_cuda_models_validate_values(self) -> None:
        with pytest.raises(ValueError, match="cg_max_iter must be > 0"):
            _build_model(_args("--cuda", "--cg-max-iter", "0"), Z_TR, Z_TR)


def model_rep(argv: tuple[str, ...]) -> str:
    return argv[argv.index("--representation") + 1] if "--representation" in argv else "fchl19"


def model_reg(argv: tuple[str, ...]) -> str:
    return argv[argv.index("--regressor") + 1] if "--regressor" in argv else "krr"


def inspect_default(cls: type, name: str) -> object:
    import inspect

    return inspect.signature(cls.__init__).parameters[name].default


# ---------------------------------------------------------------------------
# End-to-end run() integration tests (small_mols_mini only — no downloads)
# ---------------------------------------------------------------------------


def _make_args(**overrides: object) -> argparse.Namespace:
    """Parsed defaults for a tiny small_mols_mini run, with attributes overridden."""
    args = _args("--n-train", "10", "--n-test", "10", "--sigma", "20", "--l2", "1e-6")
    for name, value in overrides.items():
        assert hasattr(args, name), name
        setattr(args, name, value)
    return args


@pytest.mark.slow
class TestRunIntegration:
    def test_krr_fchl19_energy_and_force(self, capsys):
        run(_make_args())
        out = capsys.readouterr().out
        assert "energy" in out
        assert "force" in out
        assert "Done" in out

    def test_krr_fchl19_energy_only(self, capsys):
        run(_make_args(mode="energy_only"))
        out = capsys.readouterr().out
        assert "energy" in out
        assert "Done" in out

    def test_rff_fchl19_energy_and_force(self, capsys):
        run(_make_args(regressor="rff", d_rff=64))
        out = capsys.readouterr().out
        assert "energy" in out
        assert "force" in out
        assert "Done" in out

    def test_krr_fchl18_energy_and_force(self, capsys):
        run(_make_args(representation="fchl18", sigma=2.5, l2=1e-4))
        out = capsys.readouterr().out
        assert "energy" in out
        assert "force" in out
        assert "Done" in out

    def test_krr_fchl18_energy_only(self, capsys):
        run(_make_args(representation="fchl18", mode="energy_only", sigma=2.5, l2=1e-8))
        out = capsys.readouterr().out
        assert "energy" in out
        assert "Done" in out

    def test_save_model(self, tmp_path, capsys):
        save_path = str(tmp_path / "test_model.npz")
        run(_make_args(save=save_path))
        assert Path(save_path).exists()
        capsys.readouterr()

    def test_elements_override(self, capsys):
        run(_make_args(elements=[1, 6, 7, 8]))
        out = capsys.readouterr().out
        assert "Done" in out

    def test_max_size_override(self, capsys):
        run(_make_args(representation="fchl18", sigma=2.5, l2=1e-4, max_size=25))
        out = capsys.readouterr().out
        assert "Done" in out


# ---------------------------------------------------------------------------
# _parse_repr_params
# ---------------------------------------------------------------------------


class TestParseReprParams:
    def test_empty(self):
        assert _parse_repr_params(None) == {}
        assert _parse_repr_params([]) == {}

    def test_int(self):
        assert _parse_repr_params(["nRs2=32"]) == {"nRs2": 32}
        assert isinstance(_parse_repr_params(["nRs2=32"])["nRs2"], int)

    def test_float(self):
        assert _parse_repr_params(["rcut=6.0"]) == {"rcut": 6.0}
        assert isinstance(_parse_repr_params(["rcut=6.0"])["rcut"], float)

    def test_bool_true(self):
        assert _parse_repr_params(["use_atm=true"]) == {"use_atm": True}
        assert _parse_repr_params(["use_atm=True"]) == {"use_atm": True}

    def test_bool_false(self):
        assert _parse_repr_params(["use_atm=false"]) == {"use_atm": False}
        assert _parse_repr_params(["use_atm=False"]) == {"use_atm": False}

    def test_str_fallback(self):
        result = _parse_repr_params(["name=gaussian"])
        assert result == {"name": "gaussian"}
        assert isinstance(result["name"], str)

    def test_multiple(self):
        result = _parse_repr_params(["nRs2=32", "rcut=6.0", "use_atm=false"])
        assert result == {"nRs2": 32, "rcut": 6.0, "use_atm": False}

    def test_missing_equals_raises(self):
        with pytest.raises(ValueError, match="KEY=VALUE"):
            _parse_repr_params(["nRs2"])

    def test_argparse_repr_param_flag(self):
        """--repr-param is parsed as a list by argparse."""
        parser = _build_parser()
        args = parser.parse_args(
            [
                "--dataset",
                "small_mols_mini",
                "--repr-param",
                "nRs2=32",
                "--repr-param",
                "rcut=6.0",
            ]
        )
        assert args.repr_param == ["nRs2=32", "rcut=6.0"]


# ---------------------------------------------------------------------------
# run() with repr_param
# ---------------------------------------------------------------------------


@pytest.mark.slow
class TestRunReprParam:
    def test_fchl19_repr_param_rcut(self, capsys):
        """FCHL19 with a custom rcut should run without error."""
        run(_make_args(repr_param=["rcut=6.0", "nRs2=16"]))
        out = capsys.readouterr().out
        assert "repr-param" in out
        assert "Done" in out

    def test_fchl18_repr_param_cut_distance(self, capsys):
        """FCHL18 kernel_params overridden via --repr-param."""
        run(
            _make_args(
                representation="fchl18",
                sigma=2.5,
                l2=1e-4,
                repr_param=["cut_distance=6.0"],
            )
        )
        out = capsys.readouterr().out
        assert "repr-param" in out
        assert "Done" in out
