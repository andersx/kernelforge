"""Print the v1 -> v2 migration table (Markdown) from tests/regression/api_map.py.

    uv run python tools/gen_migration_table.py > /tmp/migration.md

The map is what the golden-output tests replay, so the table cannot drift from the code.
CUDA targets are shown under their public ``kernelforge.cuda.*`` names.
"""

from __future__ import annotations

import contextlib
import importlib
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tests" / "regression"))

from api_map import V2_MAP  # noqa: E402

FACADES = [
    "kernelforge.kernels.global_",
    "kernelforge.kernels.local",
    "kernelforge.kernels.fchl18",
    "kernelforge.representations.fchl18",
    "kernelforge.representations.fchl19",
    "kernelforge.representations.invdist",
    "kernelforge.rff",
    "kernelforge.linalg",
    "kernelforge.cuda.kernels.global_",
    "kernelforge.cuda.kernels.local",
    "kernelforge.cuda.kernels.fchl18",
    "kernelforge.cuda.representations.fchl18",
    "kernelforge.cuda.representations.fchl19",
    "kernelforge.cuda.representations.invdist",
    "kernelforge.cuda.rff",
    "kernelforge.cuda.linalg",
]


def _resolve(path: str) -> Any:  # noqa: ANN401
    module, _, name = path.rpartition(".")
    return getattr(importlib.import_module(module), name)


def _has(module: str, name: str) -> bool:
    try:
        return hasattr(importlib.import_module(module), name)
    except ImportError:
        return False


def _public_names() -> dict[int, str]:
    names: dict[int, str] = {}
    for mod_name in FACADES:
        try:
            mod = importlib.import_module(mod_name)
        except ImportError:
            continue
        for attr in getattr(mod, "__all__", []):
            obj = getattr(mod, attr)
            for target in (obj, getattr(obj, "__wrapped__", None)):
                if target is not None:
                    names.setdefault(id(target), f"{mod_name}.{attr}")
    return names


def main() -> None:
    public = _public_names()
    groups: dict[str, list[str]] = defaultdict(list)
    for old, v2 in V2_MAP.items():
        v1_module, _, v1_name = old.rpartition(".")
        if v1_name.startswith("_"):
            continue
        target, extra = v2.target, ""
        if "._ext." in target:
            with contextlib.suppress(ImportError, AttributeError):
                target = public.get(id(_resolve(target)), target)
        if "._ext." in target:
            name = target.rpartition(".")[2]
            same = [m for m in FACADES if m.startswith("kernelforge.rff") and _has(m, name)]
            if same and "element_idx" in v2.rename.values():
                target = f"{same[0]}.{name}"
                extra = "public version takes atomic numbers `Z` + `elements` (not indices)"
            else:
                continue  # internal entry points (used by the CUDA models)
        changes = [f"`{a}` → `{b}`" for a, b in v2.rename.items()]
        if extra:
            changes.append(extra)
        if v2.note:
            changes.append(v2.note)
        groups[v1_module].append(
            f"| `{v1_name}` | `{target.removeprefix('kernelforge.')}` | {'; '.join(changes)} |"
        )
    for module in sorted(groups):
        print(f"\n#### `kernelforge.{module}`\n")
        print("| v1 | v2 (`kernelforge.` …) | Argument changes / notes |")
        print("|---|---|---|")
        print("\n".join(sorted(set(groups[module]))))


if __name__ == "__main__":
    main()
