"""Availability checks and device handling shared by the CUDA models."""

from __future__ import annotations

from contextlib import AbstractContextManager
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import torch


def require(*extensions: str) -> None:
    """Raise ImportError (with install instructions) unless torch and *extensions* import.

    *extensions* are compiled module names such as ``"cuda_local_kernels"``; they are
    loaded through :func:`kernelforge.cuda.ext`, which also checks that they were built
    against the installed torch.
    """
    from kernelforge.cuda import CUDA_EXT_HINT, ext

    try:
        import torch  # noqa: F401
    except ImportError as e:
        msg = f"PyTorch is required for the CUDA models.\n{CUDA_EXT_HINT}"
        raise ImportError(msg) from e
    for name in extensions:
        ext(name)


def no_grad() -> AbstractContextManager[object]:
    """``torch.no_grad()``: predictions never need autograd history.

    (Not ``torch.inference_mode()``: the models build caches during predict that are
    also used outside it, e.g. by ``predict_torch``, which inference tensors forbid.)
    """
    import torch

    return torch.no_grad()


def check_device(device: str | torch.device) -> str:
    """Validate a CUDA model's ``device`` argument and return it as a string.

    Accepts ``"cuda"`` (the current device), ``"cuda:<i>"`` or a ``torch.device``. The
    string form is what ``get_params()`` returns, so saved models stay JSON-serialisable.

    Raises
    ------
    ValueError
        If *device* is not a CUDA device, or names a GPU that does not exist.
    """
    import torch

    try:
        dev = torch.device(device)
    except (RuntimeError, TypeError) as e:
        msg = f"invalid device {device!r}"
        raise ValueError(msg) from e
    if dev.type != "cuda":
        msg = f"CUDA models need a CUDA device, got {device!r}"
        raise ValueError(msg)
    if dev.index is not None and torch.cuda.is_available():
        count = torch.cuda.device_count()
        if dev.index >= count:
            msg = f"device {device!r} does not exist ({count} CUDA device(s) visible)"
            raise ValueError(msg)
    return str(dev)


def device_context(device: str) -> AbstractContextManager[object]:
    """Make *device* the current CUDA device.

    Inside it, ``tensor.cuda()``, ``device="cuda"`` and the extensions' scratch
    allocations all go to *device*, so model code needs no explicit device plumbing.
    """
    import torch

    return torch.cuda.device(torch.device(device))
