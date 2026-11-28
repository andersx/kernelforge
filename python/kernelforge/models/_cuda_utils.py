"""Availability checks shared by the CUDA models."""

from __future__ import annotations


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
