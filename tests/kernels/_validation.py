"""Shared check for the per-module input-validation tests.

Bad input must raise ``ValueError`` (docs/conventions.md); any other exception type
propagates and fails the test with its own traceback.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping

import pytest


def assert_all_raise_value_error(cases: Mapping[str, Callable[[], object]]) -> None:
    """Call every case; fail, naming each offender, unless all raise ``ValueError``."""
    silent = []
    for name, call in cases.items():
        try:
            call()
        except ValueError:
            continue
        silent.append(name)
    if silent:
        pytest.fail(f"no ValueError raised by: {silent}")


def assert_covers_public_api(cases: Mapping[str, object], public: list[str]) -> None:
    """Every public kernel must have a case, so new kernels cannot skip validation."""
    missing = sorted(n for n in public if n.startswith("kernel") and n not in cases)
    assert not missing, f"no validation case for: {missing}"
