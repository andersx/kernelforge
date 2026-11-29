"""Pin the companion wheel's runtime torch requirement to the torch it is built against.

PyTorch's C++ ABI changes between minor versions, so a kernelforge-cuda wheel built
against torch X.Y only works with torch X.Y.*. Run this in the build environment
(after torch is installed, before building) to rewrite pyproject.toml's runtime
dependency ``torch>=...`` into ``torch>=X.Y,<X.(Y+1)``.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

import torch


def main() -> None:
    pyproject = Path(
        sys.argv[1] if len(sys.argv) > 1 else Path(__file__).with_name("pyproject.toml")
    )
    major, minor = (int(v) for v in torch.__version__.split("+")[0].split(".")[:2])
    pin = f'"torch>={major}.{minor},<{major}.{minor + 1}"'
    text = pyproject.read_text()
    head, sep, tail = text.partition("[project]")
    new_tail, n = re.subn(r'"torch[^"]*"', pin, tail, count=1)
    if n != 1:
        sys.exit(f"no torch dependency found in [project] of {pyproject}")
    pyproject.write_text(head + sep + new_tail)
    print(f"pinned runtime dependency to {pin} in {pyproject}")


if __name__ == "__main__":
    main()
