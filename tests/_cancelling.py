"""Kernel models whose large weights nearly cancel, as after training with little regularisation."""

from __future__ import annotations

from typing import NamedTuple

import numpy as np
from numpy.typing import NDArray


class Cancelling(NamedTuple):
    """One-atom molecules: descriptors, Jacobians ``(n, rep_size, 3)`` and weights."""

    x: NDArray[np.float64]
    dx: NDArray[np.float64]
    x_train: NDArray[np.float64]
    weight: NDArray[np.float64]
    alpha_desc: NDArray[np.float64]


def cancelling_model(spread: float, n_train: int = 2000, scale: float = 1e8) -> Cancelling:
    """Descriptors ``spread`` apart, away from the origin; weights of size *scale* summing to ~0."""
    rng = np.random.default_rng(0)
    centre = rng.normal(size=6) + 3.0
    alpha_E, alpha_desc = rng.normal(size=n_train), rng.normal(size=(n_train, 6))
    return Cancelling(
        x=centre + spread * rng.normal(size=(5, 6)),
        dx=rng.normal(size=(5, 6, 3)),
        x_train=centre + spread * rng.normal(size=(n_train, 6)),
        weight=scale * (alpha_E - alpha_E.mean()),
        alpha_desc=scale * (alpha_desc - alpha_desc.mean(axis=0)),
    )


def exact_prediction(m: Cancelling, sigma: float) -> tuple[NDArray, NDArray]:
    """Energies and gradients ``(n, 3)`` in extended precision, from direct differences."""
    d = m.x.astype(np.longdouble)[:, None] - m.x_train
    s2 = np.longdouble(sigma) ** 2
    k = np.exp(-(d * d).sum(2) / (2 * s2))
    w = k * (m.weight + (d * m.alpha_desc).sum(2) / s2)
    grad = (k[..., None] * m.alpha_desc - w[..., None] * d).sum(1) / s2
    return w.sum(1), np.einsum("nf,nfc->nc", grad, m.dx)
