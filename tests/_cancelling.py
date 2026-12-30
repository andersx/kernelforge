"""Kernel models whose large weights nearly cancel, as after training with little regularisation."""

from __future__ import annotations

from typing import NamedTuple

import numpy as np
from numpy.typing import ArrayLike, NDArray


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


def exact_prediction(
    m: Cancelling, sigma: float, perms: ArrayLike | None = None, radial: str = "gaussian"
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Energies and gradients ``(n, 3)``, from direct differences in extended precision.

    With *perms*, summed over these permutations of the training descriptors.
    """
    group = np.arange(m.x.shape[1])[None] if perms is None else np.asarray(perms)
    y, a = (v[:, group].reshape(-1, v.shape[1]) for v in (m.x_train, m.alpha_desc))
    weight = np.repeat(m.weight, len(group))
    d = m.x.astype(np.longdouble)[:, None] - y
    r2, s2 = (d * d).sum(2), np.longdouble(sigma) ** 2
    if radial == "gaussian":
        k = np.exp(-r2 / (2 * s2))
        g1, g2 = k / s2, k / s2**2
    else:
        c = np.sqrt(5 / s2)
        s = c * np.sqrt(r2)
        e = np.exp(-s)
        k, g1, g2 = (1 + s + s * s / 3) * e, c**2 / 3 * (1 + s) * e, c**4 / 3 * e
    da = (d * a).sum(2)
    grad = (g1[..., None] * a - (g1 * weight + g2 * da)[..., None] * d).sum(1)
    E, dY = (k * weight + g1 * da).sum(1), np.einsum("nf,nfc->nc", grad, m.dx)
    return E.astype(np.float64), dY.astype(np.float64)
