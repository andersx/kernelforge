"""GPU (CUDA + PyTorch) implementations of KernelForge kernels, descriptors and solvers.

Requires the ``kernelforge-cuda`` companion package (``pip install 'kernelforge[cuda]'``)
or a local build with ``make install-linux-mkl-ilp64-cuda``. Inputs and outputs are
``torch.Tensor`` objects on one CUDA device; work runs on PyTorch's current stream.

* :mod:`kernelforge.cuda.kernels` — ``global_``, ``local``, ``fchl18``
* :mod:`kernelforge.cuda.representations` — ``fchl18``, ``fchl19``, ``invdist``
* :mod:`kernelforge.cuda.rff` — random Fourier features
* :mod:`kernelforge.cuda.linalg` — least squares and RFP Cholesky
"""

from __future__ import annotations

import importlib
from types import ModuleType

__all__ = ["CUDA_EXT_HINT", "ext", "is_available", "require_cuda"]

CUDA_EXT_HINT = (
    "Install the CUDA extensions with:\n"
    "    pip install 'kernelforge[cuda]'          # Linux (companion wheel)\n"
    "    make install-linux-mkl-ilp64-cuda        # local monorepo build\n"
    "and a CUDA build of PyTorch with a compatible NVIDIA driver."
)


def _check_companion_version() -> None:
    from importlib.metadata import PackageNotFoundError, version

    try:
        cuda_version = version("kernelforge-cuda")
    except PackageNotFoundError:
        return  # monorepo build: extensions are part of this kernelforge install
    try:
        cpu_version = version("kernelforge")
    except PackageNotFoundError:
        return
    if cuda_version != cpu_version:
        msg = (
            f"kernelforge-cuda {cuda_version} does not match kernelforge {cpu_version}; "
            "install matching versions (pip install 'kernelforge[cuda]')."
        )
        raise ImportError(msg)


def _check_torch_version(mod: ModuleType) -> None:
    import torch

    built = str(getattr(mod, "__torch_build_version__", ""))
    have = torch.__version__.split("+")[0]
    if built and built.split(".")[:2] != have.split(".")[:2]:
        msg = (
            f"kernelforge CUDA extensions were built against torch {built} but torch {have} "
            "is installed; PyTorch's C++ ABI differs between minor versions. Install the "
            "kernelforge-cuda build matching your torch version (or rebuild)."
        )
        raise ImportError(msg)


_cache: dict[str, ModuleType] = {}


def ext(name: str) -> ModuleType:
    """Import a compiled CUDA module ``kernelforge._ext.<name>`` with a helpful error."""
    if name not in _cache:
        try:
            # torch must be imported first: it loads libtorch*.so, which the
            # extensions link against but do not locate on their own.
            import torch  # noqa: F401

            mod = importlib.import_module(f"kernelforge._ext.{name}")
        except ImportError as e:
            msg = f"{name} is not available.\n{CUDA_EXT_HINT}"
            raise ImportError(msg) from e
        _check_companion_version()
        _check_torch_version(mod)
        _cache[name] = mod
    return _cache[name]


def is_available() -> bool:
    """True if the CUDA extensions import and torch sees a CUDA device."""
    try:
        ext("cuda_global_kernels")
        import torch
    except ImportError:
        return False
    return bool(torch.cuda.is_available())


def require_cuda() -> None:
    """Raise ImportError (with installation hints) unless CUDA support is usable."""
    ext("cuda_global_kernels")
    import torch

    if not torch.cuda.is_available():
        msg = f"torch cannot see a CUDA device.\n{CUDA_EXT_HINT}"
        raise ImportError(msg)
