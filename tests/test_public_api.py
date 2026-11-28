"""Every public module's __all__ resolves (catches stale re-exports after renames)."""

from __future__ import annotations

import importlib

import pytest

PUBLIC = [
    "kernelforge",
    "kernelforge.kernels",
    "kernelforge.kernels.global_",
    "kernelforge.kernels.local",
    "kernelforge.kernels.fchl18",
    "kernelforge.representations",
    "kernelforge.representations.fchl18",
    "kernelforge.representations.fchl19",
    "kernelforge.representations.invdist",
    "kernelforge.rff",
    "kernelforge.linalg",
    "kernelforge.datasets",
    "kernelforge.models.registry",
]
CUDA = [
    "kernelforge.cuda",
    "kernelforge.cuda.kernels.global_",
    "kernelforge.cuda.kernels.local",
    "kernelforge.cuda.kernels.fchl18",
    "kernelforge.cuda.representations.fchl18",
    "kernelforge.cuda.representations.fchl19",
    "kernelforge.cuda.representations.invdist",
    "kernelforge.cuda.rff",
    "kernelforge.cuda.linalg",
]


def _check(name: str) -> None:
    mod = importlib.import_module(name)
    exported = getattr(mod, "__all__", None)
    assert exported, f"{name} has no __all__"
    missing = [n for n in exported if not hasattr(mod, n)]
    assert not missing, f"{name}.__all__ names missing: {missing}"
    assert len(exported) == len(set(exported)), f"{name}.__all__ has duplicates"


@pytest.mark.parametrize("name", PUBLIC)
def test_all_resolves(name: str) -> None:
    _check(name)


@pytest.mark.cuda
@pytest.mark.parametrize("name", CUDA)
def test_cuda_all_resolves(name: str) -> None:
    _check(name)
