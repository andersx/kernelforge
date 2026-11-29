"""kernels.fchl18.DEFAULT_PARAMS matches the keyword defaults compiled into every kernel."""

from __future__ import annotations

import re
from types import ModuleType
from typing import Any

import pytest

from kernelforge.kernels import fchl18

_DEFAULT = re.compile(r"(\w+): [^=,]+? = ([^,)]+)")


def _compiled_defaults(fn: object) -> dict[str, str]:
    signature = (fn.__doc__ or "").splitlines()[0]  # pybind11: "name(arg: type = default, ...)"
    return dict(_DEFAULT.findall(signature))


def _modules() -> list[ModuleType]:
    mods = [fchl18]
    try:
        from kernelforge.cuda.kernels import fchl18 as cuda_fchl18
    except ImportError:
        return mods
    return [*mods, cuda_fchl18]


@pytest.mark.parametrize("mod", _modules(), ids=lambda m: m.__name__)
def test_default_params_match_compiled_signatures(mod: ModuleType) -> None:
    kernels = [getattr(mod, n) for n in mod.__all__ if n.startswith("kernel")]
    assert kernels
    for fn in kernels:
        compiled = _compiled_defaults(fn)
        for name, value in fchl18.DEFAULT_PARAMS.items():
            assert name in compiled, f"{fn.__name__} has no {name}"
            assert compiled[name] == repr(value), (fn.__name__, name, compiled[name], value)


def test_default_params_are_read_only() -> None:
    params: Any = fchl18.DEFAULT_PARAMS
    with pytest.raises(TypeError):
        params["sigma"] = 1.0


def test_models_use_the_kernel_defaults() -> None:
    from kernelforge.models import FCHL18KRRModel

    assert FCHL18KRRModel().kernel_params == dict(fchl18.DEFAULT_PARAMS)
