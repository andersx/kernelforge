"""The release-time pin of the ``cuda`` extra (packaging/pin_cuda_extra.py)."""

from __future__ import annotations

import importlib.util
import re
import subprocess
import sys
from pathlib import Path
from types import ModuleType

import pytest

import kernelforge

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "packaging" / "pin_cuda_extra.py"


def _load() -> ModuleType:
    spec = importlib.util.spec_from_file_location("pin_cuda_extra", SCRIPT)
    assert spec is not None
    assert spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


_PINNED = re.compile(r'"kernelforge-cuda==([^;"]+)')


def _unpinned_pyproject() -> str:
    """pyproject.toml as committed. Release builds pin the extra before running the tests."""
    return _PINNED.sub('"kernelforge-cuda', (ROOT / "pyproject.toml").read_text())


def test_source_tree_is_unpinned() -> None:
    """The lock must resolve before the companion is on PyPI, so the committed tree stays
    unpinned; only a release build pins it, to exactly the version being built."""
    text = (ROOT / "pyproject.toml").read_text()
    pins = _PINNED.findall(text)
    if pins:
        assert pins == [kernelforge.__version__]
    else:
        assert '"kernelforge-cuda; ' in text


def test_pins_real_pyproject(tmp_path: Path) -> None:
    target = tmp_path / "pyproject.toml"
    target.write_text(_unpinned_pyproject())
    subprocess.run([sys.executable, str(SCRIPT), str(target), "2.0.0"], check=True)  # noqa: S603
    text = target.read_text()
    assert "\"kernelforge-cuda==2.0.0; sys_platform == 'linux'" in text
    assert '"kernelforge-cuda; ' not in text


@pytest.mark.parametrize(
    ("text", "version"),
    [
        ("x = [\"kernelforge-cuda>=1; os_name == 'posix'\"]", "2.0.0"),  # already constrained
        ('x = ["kernelforge-cuda", "kernelforge-cuda"]', "2.0.0"),  # ambiguous
        ('x = ["numpy"]', "2.0.0"),  # missing
        ('x = ["kernelforge-cuda"]', "2.0.1.dev3+gabc"),  # local version
    ],
)
def test_rejects(text: str, version: str) -> None:
    with pytest.raises(ValueError, match=r"."):
        _load().pin(text, version)


def test_pins_without_markers() -> None:
    assert _load().pin('x = ["kernelforge-cuda"]', "2.1.0") == 'x = ["kernelforge-cuda==2.1.0"]'
