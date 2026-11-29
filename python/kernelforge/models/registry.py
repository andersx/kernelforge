"""Name -> class registry for the high-level models (used by load_model and the CLIs)."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from kernelforge.models.base import BaseModel

__all__ = ["MODEL_CLASSES", "get_model_class", "load_model"]

#: Every model class by name, in documentation order.
MODEL_CLASSES: tuple[str, ...] = (
    "LocalKRRModel",
    "LocalRFFModel",
    "FCHL18KRRModel",
    "GlobalKRRModel",
    "GlobalRFFModel",
    "CudaLocalKRRModel",
    "CudaLocalRFFModel",
    "CudaFCHL18KRRModel",
    "CudaGlobalKRRModel",
    "CudaGlobalRFFModel",
)


def get_model_class(name: str) -> type[BaseModel]:
    """Return the model class called *name* (``ValueError`` if unknown)."""
    if name not in MODEL_CLASSES:
        msg = f"unknown model class {name!r}; known: {', '.join(MODEL_CLASSES)}"
        raise ValueError(msg)
    import kernelforge.models

    return getattr(kernelforge.models, name)


def load_model(path: str | Path, **overrides: Any) -> BaseModel:  # noqa: ANN401
    """Load any model saved with ``model.save(path)``; the class is read from the file.

    ``overrides`` replace saved constructor parameters (e.g. ``device="cuda:0"``).
    """
    from kernelforge.models.base import BaseModel

    return BaseModel.load(path, **overrides)
