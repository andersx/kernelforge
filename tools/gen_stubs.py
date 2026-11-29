"""Generate .pyi stubs for compiled kernelforge._ext modules from their pybind11 signatures.

    uv run python tools/gen_stubs.py cuda_global_kernels cuda_local_kernels ...

Each function's first docstring line is the signature pybind11 renders; it is
normalised to plain Python types and written with the remaining docstring.
"""

from __future__ import annotations

import importlib
import re
import sys
from pathlib import Path

OUT = Path(__file__).resolve().parents[1] / "python" / "kernelforge" / "_ext"

TYPE_MAP = [
    (r"typing\.SupportsFloat \| typing\.SupportsIndex", "float"),
    (r"typing\.SupportsInt \| typing\.SupportsIndex", "int"),
    (
        r"collections\.abc\.Sequence\[typing\.SupportsInt \| typing\.SupportsIndex\]",
        "Sequence[int]",
    ),
    (r"typing\.SupportsFloat", "float"),
    (r"typing\.SupportsInt", "int"),
    (r"collections\.abc\.Sequence", "Sequence"),
    (r"\bstr\b", "str"),
]


def render(mod_name: str) -> str:
    mod = importlib.import_module(f"kernelforge._ext.{mod_name}")
    lines = [
        f'"""{(mod.__doc__ or mod_name).strip()}"""',
        "",
        "from collections.abc import Sequence",
        "",
        "import torch",
        "",
    ]
    for name in sorted(n for n in dir(mod) if not n.startswith("__")):
        fn = getattr(mod, name)
        doc = getattr(fn, "__doc__", None)
        if not callable(fn) or not doc:
            continue
        sig, _, body = doc.partition("\n")
        for pat, rep in TYPE_MAP:
            sig = re.sub(pat, rep, sig)
        body = body.strip()
        lines.append(f"def {sig}:")
        if body:
            lines.append(
                '    """' + body.replace('"""', "'''").replace("\n", "\n    ") + '\n    """'
            )
        else:
            lines.append("    ...")
        lines.append("")
    return "\n".join(lines)


def main() -> None:
    for name in sys.argv[1:]:
        (OUT / f"{name}.pyi").write_text(render(name))
        print("wrote", OUT / f"{name}.pyi")


if __name__ == "__main__":
    main()
