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
    "kernelforge.representations.packing",
    "kernelforge.representations.symmetry",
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
    "kernelforge.cuda.kernels.sgdml",
    "kernelforge.cuda.representations.fchl18",
    "kernelforge.cuda.representations.fchl19",
    "kernelforge.cuda.representations.invdist",
    "kernelforge.cuda.rff",
    "kernelforge.cuda.linalg",
    "kernelforge.cuda.out_of_core",
]


def _check(name: str) -> None:
    mod = importlib.import_module(name)
    exported = getattr(mod, "__all__", None)
    assert exported, f"{name} has no __all__"
    missing = [n for n in exported if not hasattr(mod, n)]
    assert not missing, f"{name}.__all__ names missing: {missing}"
    assert len(exported) == len(set(exported)), f"{name}.__all__ has duplicates"


def test_all_resolves() -> None:
    for name in PUBLIC:
        _check(name)


@pytest.mark.cuda
def test_cuda_all_resolves() -> None:
    for name in CUDA:
        _check(name)
