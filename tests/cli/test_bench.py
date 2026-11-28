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
