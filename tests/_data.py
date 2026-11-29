"""Shared test data. Tests that call these are marked ``integration`` (they may download)."""

from __future__ import annotations

from functools import cache
from typing import Any

import numpy as np


@cache
def rmd17_ethanol_npz() -> dict[str, Any]:
    """Raw arrays of rMD17 ethanol train split 1 (``coords``, ``nuclear_charges``, ...)."""
    from kernelforge.datasets import _download

    name = "rmd17_ethanol_train_01.npz"
    url = "https://raw.githubusercontent.com/andersx/rmd17-npz/master/rmd17-npz/" + name
    path = _download.fetch(url, name, sha256sum=_download.SHA256[name])
    with np.load(path, allow_pickle=True) as d:
        return {k: d[k] for k in d.files}
