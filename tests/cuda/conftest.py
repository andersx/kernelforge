"""Shared setup for the CUDA tests.

Every test in this directory is marked ``cuda``, so the root ``conftest.py`` skips it when
torch sees no CUDA device. When the CUDA extensions (or torch) are not installed at all the
modules are not collected, since they import the extensions at module level.
"""

from __future__ import annotations

from pathlib import Path

import pytest


def _extensions_importable() -> bool:
    try:
        from kernelforge.cuda import ext

        ext("cuda_global_kernels")
    except ImportError:
        return False
    return True


collect_ignore_glob = [] if _extensions_importable() else ["test_*.py"]

_HERE = Path(__file__).parent


@pytest.hookimpl(tryfirst=True)  # before the root conftest turns ``cuda`` into a skip
def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    for item in items:
        if _HERE in item.path.parents:
            item.add_marker(pytest.mark.cuda)
