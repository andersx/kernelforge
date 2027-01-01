"""Radial functions of the FP64 GPU kernels and their derivatives.

With ``d = x - y`` and ``r = |d|``, every function returns ``k``, ``g1`` and ``g2`` such that
``dk/dx = -g1 d`` and ``d2k/dxdy = g1 I - g2 d d^T``.
"""

from __future__ import annotations

import math
from typing import Literal

import torch

Radial = Literal["gaussian", "matern52", "rational_quadratic"]
Values = tuple[torch.Tensor, torch.Tensor, torch.Tensor]


def check_radial(radial: str, sigma: float) -> None:
    if radial not in ("gaussian", "matern52", "rational_quadratic"):
        msg = f"radial must be 'gaussian', 'matern52' or 'rational_quadratic', got {radial!r}"
        raise ValueError(msg)
    if not sigma > 0.0:
        msg = "sigma must be positive"
        raise ValueError(msg)


def radial_values(r: torch.Tensor, sigma: float, radial: Radial) -> Values:
    """``k``, ``g1`` and ``g2`` at distance ``r``."""
    if radial == "gaussian":
        k = torch.exp(-0.5 * (r / sigma) ** 2)
        return k, k / sigma**2, k / sigma**4
    if radial == "rational_quadratic":
        k = 1.0 / (1.0 + 0.5 * (r / sigma) ** 2)
        return k, (k / sigma) ** 2, 2.0 * k**3 / sigma**4
    a = math.sqrt(5.0) / sigma
    s = a * r
    e = torch.exp(-s)
    return (1 + s + s * s / 3) * e, a**2 / 3 * (1 + s) * e, a**4 / 3 * e


def radial_change(r: torch.Tensor, sigma: float, radial: Radial) -> Values:
    """:func:`radial_values` minus the values at ``r = 0``, without cancellation."""
    if radial == "gaussian":
        k = torch.expm1(-0.5 * (r / sigma) ** 2)
        return k, k / sigma**2, k / sigma**4
    if radial == "rational_quadratic":
        q = 0.5 * (r / sigma) ** 2
        k, change = 1.0 / (1.0 + q), -q / (1.0 + q)
        return change, change * (k + 1) / sigma**2, 2.0 * change * (k * k + k + 1) / sigma**4
    a = math.sqrt(5.0) / sigma
    s = a * r
    e = torch.expm1(-s)
    t = s + s * s / 3
    return e + (e * t + t), a**2 / 3 * (e + (e * s + s)), a**4 / 3 * e
