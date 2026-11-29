"""Pin the ``cuda`` extra of kernelforge to the companion built from the same tag.

The source tree keeps ``kernelforge-cuda`` unversioned so ``uv lock`` resolves before a
matching companion is on PyPI (and for dev versions that never will be). Release builds
run this first so the published wheels and sdist require exactly the companion released
alongside them:

    python packaging/pin_cuda_extra.py pyproject.toml 2.0.0

rewrites ``"kernelforge-cuda; <markers>"`` into ``"kernelforge-cuda==2.0.0; <markers>"``.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

_ENTRY = re.compile(r'"kernelforge-cuda(?P<spec>[^";]*)(?P<markers>;[^"]*)?"')
_VERSION = re.compile(r"^\d+(\.\d+)*([a-z]+\d+)?(\.post\d+)?(\.dev\d+)?$")


def pin(text: str, version: str) -> str:
    """Return ``text`` with the single ``kernelforge-cuda`` requirement pinned to ``version``."""
    if not _VERSION.match(version):
        msg = f"not a release version: {version!r}"
        raise ValueError(msg)
    matches = list(_ENTRY.finditer(text))
    if len(matches) != 1:
        msg = f"expected exactly one kernelforge-cuda requirement, found {len(matches)}"
        raise ValueError(msg)
    m = matches[0]
    if m["spec"].strip():
        msg = f"kernelforge-cuda is already constrained ({m['spec'].strip()!r})"
        raise ValueError(msg)
    pinned = f'"kernelforge-cuda=={version}{m["markers"] or ""}"'
    return text[: m.start()] + pinned + text[m.end() :]


def main() -> None:
    if len(sys.argv) != 3:  # noqa: PLR2004
        sys.exit("usage: pin_cuda_extra.py <pyproject.toml> <version>")
    path, version = Path(sys.argv[1]), sys.argv[2]
    try:
        path.write_text(pin(path.read_text(), version))
    except ValueError as exc:
        sys.exit(f"{path}: {exc}")
    print(f"pinned kernelforge-cuda=={version} in {path}")  # noqa: T201


if __name__ == "__main__":
    main()
