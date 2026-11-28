"""KernelForge — fast kernels, random features and models for molecular machine learning.

Public API
----------
* :mod:`kernelforge.models` — scikit-learn-style KRR / RFF potentials (also re-exported here)
* :mod:`kernelforge.representations` — descriptors (FCHL19, FCHL18, inverse distances)
* :mod:`kernelforge.kernels` — Gaussian kernels and derivatives (``global_``, ``local``, ``fchl18``)
* :mod:`kernelforge.rff` — random Fourier features
* :mod:`kernelforge.linalg` — Cholesky / least-squares / RFP utilities
* :mod:`kernelforge.cuda` — GPU versions (requires the ``kernelforge-cuda`` package)

``KernelForgeCalculator`` and ``run_md`` (ASE integration) are imported lazily so ASE
stays optional.
"""

from __future__ import annotations

from importlib.metadata import PackageNotFoundError, version
from typing import TYPE_CHECKING, Any

try:
    __version__ = version("kernelforge")
except PackageNotFoundError:  # running from a source tree without installation
    __version__ = "unknown"

from kernelforge import kernels, linalg, representations, rff
from kernelforge._errors import LinAlgError
from kernelforge.models import (
    CudaFCHL18KRRModel,
    CudaGlobalKRRModel,
    CudaGlobalRFFModel,
    CudaLocalKRRModel,
    CudaLocalRFFModel,
    FCHL18KRRModel,
    GlobalKRRModel,
    GlobalRFFModel,
    LocalKRRModel,
    LocalRFFModel,
    ModelScore,
)

if TYPE_CHECKING:
    from kernelforge.ase.calculator import KernelForgeCalculator
    from kernelforge.ase.md import run_md

__all__ = [
    "CudaFCHL18KRRModel",
    "CudaGlobalKRRModel",
    "CudaGlobalRFFModel",
    "CudaLocalKRRModel",
    "CudaLocalRFFModel",
    "FCHL18KRRModel",
    "GlobalKRRModel",
    "GlobalRFFModel",
    "KernelForgeCalculator",
    "LinAlgError",
    "LocalKRRModel",
    "LocalRFFModel",
    "ModelScore",
    "__version__",
    "kernels",
    "linalg",
    "representations",
    "rff",
    "run_md",
]

_LAZY = {
    "KernelForgeCalculator": ("kernelforge.ase.calculator", "KernelForgeCalculator"),
    "run_md": ("kernelforge.ase.md", "run_md"),
}


def __getattr__(name: str) -> Any:  # noqa: ANN401
    if name in _LAZY:
        import importlib

        module, attr = _LAZY[name]
        value = getattr(importlib.import_module(module), attr)
        globals()[name] = value
        return value
    msg = f"module 'kernelforge' has no attribute {name!r}"
    raise AttributeError(msg)
