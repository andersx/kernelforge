"""Docs, examples and library code use 2.0 names only.

Every v1 name that was renamed (the keys of ``tests/regression/api_map.py``) must not
appear in ``python/``, ``examples/``, ``docs/``, ``README.md`` or ``AGENTS.md``. The
CHANGELOG migration table is the one place that lists them.
"""

from __future__ import annotations

import importlib
import pkgutil
import re
from pathlib import Path

import kernelforge
from tests.regression.api_map import V2_MAP

ROOT = Path(__file__).resolve().parents[1]

#: Deliberate mentions: file -> names it may contain (with the reason in the file).
ALLOWED = {
    "docs/conventions.md": {"kernel_gaussian_local_hessian_matvec"},  # the "not this" example
}


def _current_names() -> set[str]:
    # Compiled modules from their stubs, so a CPU-only build sees the CUDA names too.
    names: set[str] = set()
    for stub in (ROOT / "python" / "kernelforge" / "_ext").glob("*.pyi"):
        names.add(stub.stem)
        names |= set(re.findall(r"^(?:def|class) (\w+)", stub.read_text(), flags=re.M))
    for info in pkgutil.walk_packages(kernelforge.__path__, "kernelforge."):
        try:
            names |= set(dir(importlib.import_module(info.name)))
        except ImportError:  # optional extras (CUDA, ASE) may be missing
            continue
    return names


def _stale_names() -> set[str]:
    old = {part for key in V2_MAP for part in key.split(".", 1)}
    return old - _current_names()


def _files() -> list[Path]:
    files = [ROOT / "README.md", ROOT / "AGENTS.md"]
    for folder, pattern in (
        ("python", "*.py"),
        ("examples", "*.py"),
        ("examples", "*.md"),
        ("examples", "*.ipynb"),
    ):
        files += sorted((ROOT / folder).rglob(pattern))
    files += sorted((ROOT / "docs").rglob("*.md"))
    return files


def test_no_v1_names_outside_the_changelog() -> None:
    stale = _stale_names()
    assert "kernel_gaussian" in stale  # the scan itself works
    pattern = re.compile(r"\b(" + "|".join(sorted(map(re.escape, stale))) + r")\b")
    hits = []
    for path in _files():
        rel = path.relative_to(ROOT).as_posix()
        allowed = ALLOWED.get(rel, set())
        for lineno, line in enumerate(path.read_text().splitlines(), 1):
            if line.lstrip().startswith(("@benchmark(", "def benchmark_")):
                continue  # kernelbench IDs are benchmark names (rff_features, ...), not API
            hits += [f"{rel}:{lineno}: {m}" for m in pattern.findall(line) if m not in allowed]
    assert not hits, "v1 names (see CHANGELOG migration table):\n" + "\n".join(hits)
