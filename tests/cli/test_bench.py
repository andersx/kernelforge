"""kernelbench registry (the benchmarks themselves need the MD17/QM7b downloads)."""

from __future__ import annotations

import pytest

from kernelforge.cli import bench


def test_every_suite_is_populated() -> None:
    for suite in bench.SUITE_ORDER:
        assert bench.SUITES[suite], suite
    assert set(bench.SUITES["all"]) == set(bench.BENCHMARKS)
    assert len(bench.SUITES["all"]) == len(set(bench.SUITES["all"]))


def test_registered_functions_are_callable() -> None:
    assert all(callable(fn) for fn in bench.BENCHMARKS.values())


def test_decorator_rejects_unknown_suite_and_duplicates() -> None:
    with pytest.raises(ValueError, match="unknown suite"):
        bench.benchmark("x", "no-such-suite")
    with pytest.raises(ValueError, match="duplicate benchmark"):
        bench.benchmark("ethanol_fchl19_repr", "representations")(lambda: (0.0, ""))


def test_benchmark_ids_carry_their_family_prefix() -> None:
    """IDs start with the family of their suite (rff_, global_, cuda_local_, ...)."""
    from kernelforge.cli.bench import _REGISTRY

    prefixes = {
        "global-rff": "rff_",
        "local-rff": "rff_",
        "global-kernels": "global_",
        "local-kernels": "local_",
        "cuda-global-kernels": "cuda_global_",
        "cuda-local-kernels": "cuda_local_",
        "fchl18": "fchl18_",
        "cuda-fchl18": "cuda_fchl18_",
    }
    bad = [
        (name, suite)
        for name, (_, suites) in _REGISTRY.items()
        for suite in suites
        if suite in prefixes and not name.startswith(prefixes[suite])
    ]
    assert not bad
