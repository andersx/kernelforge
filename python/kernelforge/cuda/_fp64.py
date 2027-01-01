"""Dense FP64 operations in place: emulated (Ozaki-II) where that is faster, else native.

Emulated matrix products make these operations several times faster on GPUs with slow native FP64,
such as GeForce cards; the results agree to rounding. They need cuBLAS 13.7 or later
(:func:`kernelforge.cuda.linalg.oz_available`).

Matrices are 2-D float64 CUDA tensors with contiguous rows or columns. ``bits`` is the precision of
the emulated products: a fixed number of mantissa bits such as 55, or 0 to let cuBLAS choose.
"""

from __future__ import annotations

import functools

import torch

from kernelforge.cuda import ext

_g = ext("cuda_global_kernels")

#: Smallest problems for which emulation pays off on an RTX 5070 Ti: matrix order, other dimension.
_MIN_PRODUCT = (384, 96)
_MIN_CHOLESKY = 3072
_MIN_SOLVE = (1024, 192)

#: Right-hand sides solved at once by the native triangular solve, which needs a copy of them.
_NATIVE_RHS = 8192


@functools.cache
def emulated() -> bool:
    """Whether the loaded cuBLAS can emulate FP64 products."""
    return bool(_g.oz_available())


def _pays_off(minimum: tuple[int, int], order: int, other: int) -> bool:
    return order >= minimum[0] and other >= minimum[1] and emulated()


def product(a: torch.Tensor, b: torch.Tensor, bits: int = 55) -> torch.Tensor:
    """``a @ b.T``."""
    if not _pays_off(_MIN_PRODUCT, min(len(a), len(b)), a.shape[1]):
        return a @ b.T
    c = a.new_empty(len(a), len(b))
    _g.oz_gemm(c, a, b, mantissa_bits=bits)
    return c


def subtract_product(c: torch.Tensor, a: torch.Tensor, b: torch.Tensor, bits: int) -> None:
    """``c -= a @ b.T``."""
    if _pays_off(_MIN_PRODUCT, min(c.shape), a.shape[1]):
        _g.oz_gemm(c, a, b, alpha=-1.0, beta=1.0, mantissa_bits=bits)
    else:
        c.addmm_(a, b.T, alpha=-1.0)


def subtract_gram(c: torch.Tensor, a: torch.Tensor, bits: int) -> None:
    """``c -= a @ a.T``; only the lower triangle of ``c`` is meaningful afterwards."""
    if _pays_off(_MIN_PRODUCT, len(c), a.shape[1]):
        _g.oz_syrk(c, a, alpha=-1.0, beta=1.0, mantissa_bits=bits)
    else:
        c.addmm_(a, a.T, alpha=-1.0)


def cholesky(a: torch.Tensor, bits: int) -> int:
    """Lower Cholesky factor in place; the order of the first bad leading minor, or 0."""
    if len(a) >= _MIN_CHOLESKY and emulated():
        return int(_g.oz_potrf(a, mantissa_bits=bits))
    factor, info = torch.linalg.cholesky_ex(a)
    a.copy_(factor)
    # cuSOLVER can report a failure one row late or not at all, so check the diagonal as well
    bad = (~(a.diagonal() > 0)).nonzero()
    return int(bad[0]) + 1 if len(bad) else int(info)


def solve_triangular(
    factor: torch.Tensor, x: torch.Tensor, bits: int, *, trans: bool = False
) -> None:
    """``x = L^-1 x``, or ``L^-T x``, for the lower triangle L of ``factor``."""
    if _pays_off(_MIN_SOLVE, len(x), x.shape[1]):
        _g.oz_trsm(factor, x, trans=trans, mantissa_bits=bits)
        return
    lower = factor.T if trans else factor
    for part in x.split(_NATIVE_RHS, dim=1):
        part.copy_(torch.linalg.solve_triangular(lower, part, upper=trans))
