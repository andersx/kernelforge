"""sGDML-type energy + force kernel against automatic differentiation and its own matvec."""

from __future__ import annotations

import math

import numpy as np
import pytest
import torch

from kernelforge import linalg
from kernelforge.cuda.kernels import sgdml
from kernelforge.kernels import global_
from kernelforge.representations import invdist
from kernelforge.representations.packing import internal_basis
from kernelforge.representations.symmetry import pair_permutations
from tests._cancelling import cancelling_model, exact_prediction
from tests._fd import fd_jacobian_batched
from tests._geometries import HARD

SIGMA = 1.7
RADIAL: list[sgdml.Radial] = ["gaussian", "matern52"]
N_MOL, N_ATOMS = 5, 5
D = 3 * N_ATOMS
# atoms 0-2 permute freely, 3 and 4 swap: a group of 12
ATOM_PERMS = np.array(
    [
        [*p, *q]
        for p in ([0, 1, 2], [0, 2, 1], [1, 0, 2], [1, 2, 0], [2, 0, 1], [2, 1, 0])
        for q in ([3, 4], [4, 3])
    ]
)


def _block_diag(*blocks: np.ndarray) -> np.ndarray:
    return torch.block_diag(*(torch.as_tensor(b) for b in blocks)).numpy()


def _geometries(n: int, seed: int) -> np.ndarray:
    base = np.random.default_rng(1).normal(size=(N_ATOMS, 3)) * 2
    return base + 0.2 * np.random.default_rng(seed).normal(size=(n, N_ATOMS, 3))


def _descriptors(R: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    X, dX = zip(*(invdist.generate_with_gradients(r) for r in R), strict=True)
    return np.array(X), np.array(dX)


def _cuda(*arrays: np.ndarray) -> list[torch.Tensor]:
    return [torch.from_numpy(np.ascontiguousarray(a)).cuda() for a in arrays]


def _dense(K: torch.Tensor, n: int) -> np.ndarray:
    lower = np.tril(linalg.rfp_to_full(K.cpu().numpy(), n))
    return lower + np.tril(lower, -1).T


def _scalar(R1: torch.Tensor, R2: torch.Tensor, radial: sgdml.Radial) -> torch.Tensor:
    """The kernel of two geometries written out from its definition."""
    i, j = np.triu_indices(N_ATOMS, 1)
    x = 1 / (R1.view(-1, 3)[i] - R1.view(-1, 3)[j]).norm(dim=1)
    total = torch.zeros((), dtype=torch.float64)
    for p in ATOM_PERMS:
        R = R2.view(-1, 3)[p]
        d = x - 1 / (R[i] - R[j]).norm(dim=1)
        if radial == "gaussian":
            total = total + torch.exp(-(d @ d) / (2 * SIGMA**2))
        else:
            s = math.sqrt(5) / SIGMA * d.norm()
            total = total + (1 + s + s**2 / 3) * torch.exp(-s)
    return total


@pytest.mark.parametrize("radial", RADIAL)
@pytest.mark.parametrize("tile_cols", [4096, 30, 1])  # one block, blocks of 2, single molecules
def test_kernel_matches_autograd(tile_cols: int, radial: sgdml.Radial) -> None:
    R = _geometries(N_MOL, 2)
    X, dX = _descriptors(R)
    perms = torch.from_numpy(pair_permutations(ATOM_PERMS))
    K_rfp = sgdml.kernel_full_symm_rfp(
        *_cuda(X, dX), sigma=SIGMA, perms=perms, radial=radial, tile_cols=tile_cols
    )
    K = _dense(K_rfp, N_MOL * (1 + D))
    flat = torch.from_numpy(R.reshape(N_MOL, D))
    for a in range(N_MOL):
        for b in range(N_MOL):
            if a == b and radial == "matern52":
                continue  # the square root is not differentiable at zero distance
            H = torch.autograd.functional.hessian(
                lambda z: _scalar(z[:D], z[D:], radial), torch.cat([flat[a], flat[b]])
            )
            J = torch.autograd.functional.jacobian(
                lambda z: _scalar(z[:D], z[D:], radial), torch.cat([flat[a], flat[b]])
            )
            row, col = N_MOL + a * D, N_MOL + b * D
            np.testing.assert_allclose(
                K[a, b], _scalar(flat[a], flat[b], radial).item(), rtol=1e-12
            )
            np.testing.assert_allclose(K[row : row + D, b], J[:D].numpy(), atol=1e-11)
            np.testing.assert_allclose(K[a, col : col + D], J[D:].numpy(), atol=1e-11)
            np.testing.assert_allclose(
                K[row : row + D, col : col + D], H[:D, D:].numpy(), atol=1e-11
            )


def test_gaussian_without_permutations_is_the_global_kernel() -> None:
    X, dX = _descriptors(_geometries(N_MOL, 7))
    K = _dense(sgdml.kernel_full_symm_rfp(*_cuda(X, dX), sigma=SIGMA), N_MOL * (1 + D))
    lower = np.tril(global_.kernel_full_symm(X, dX, sigma=SIGMA))
    np.testing.assert_allclose(np.tril(K), lower, atol=1e-13)


def test_matern_same_geometry_without_permutations() -> None:
    """At zero distance only the ``5 / (3 sigma^2) J J^T`` term is left."""
    X, dX = _descriptors(_geometries(1, 3))
    K = _dense(sgdml.kernel_full_symm_rfp(*_cuda(X, dX), sigma=SIGMA, radial="matern52"), 1 + D)
    np.testing.assert_allclose(K[0], np.eye(1 + D)[0], atol=1e-14)
    np.testing.assert_allclose(K[1:, 1:], 5 / (3 * SIGMA**2) * dX[0] @ dX[0].T, atol=1e-14)


@pytest.mark.parametrize("radial", RADIAL)
@pytest.mark.parametrize("projected", [False, True])
def test_projection_and_matvec(projected: bool, radial: sgdml.Radial) -> None:
    """The projected kernel is ``B^T K B``; training rows of the matvec equal ``K @ alpha``."""
    R = _geometries(N_MOL, 4)
    X, dX = _descriptors(R)
    perms = torch.from_numpy(pair_permutations(ATOM_PERMS))
    U = [internal_basis(r) if projected else np.eye(D) for r in R]
    B = _block_diag(np.eye(N_MOL), *U)
    dP = np.array([u.T @ j for u, j in zip(U, dX, strict=True)])
    K = _dense(
        sgdml.kernel_full_symm_rfp(*_cuda(X, dX), sigma=SIGMA, perms=perms, radial=radial), len(B)
    )
    KP = _dense(
        sgdml.kernel_full_symm_rfp(*_cuda(X, dP), sigma=SIGMA, perms=perms, radial=radial),
        B.shape[1],
    )
    np.testing.assert_allclose(KP, B.T @ K @ B, atol=1e-12)

    alpha = np.random.default_rng(5).normal(size=B.shape[1])
    xt, jt, jp, aE, aF = _cuda(X, dX, dP, alpha[:N_MOL], alpha[N_MOL:])
    E, dY = sgdml.kernel_full_matvec(
        xt, jt, xt, aE, sgdml.compute_alpha_desc(jp, aF), sigma=SIGMA, perms=perms, radial=radial
    )
    expected = K @ (B @ alpha)
    np.testing.assert_allclose(torch.cat([E, dY]).cpu().numpy(), expected, atol=1e-11)


def test_rejects_permutations_that_are_not_a_group() -> None:
    X, dX = _descriptors(_geometries(2, 6))
    cycle = torch.from_numpy(pair_permutations(ATOM_PERMS[[0, 6]]))  # lacks its inverse
    with pytest.raises(ValueError, match="group"):
        sgdml.kernel_full_symm_rfp(*_cuda(X, dX), sigma=SIGMA, perms=cycle)


@pytest.mark.parametrize("radial", RADIAL)
@pytest.mark.parametrize("name", HARD)
def test_gradients_of_hard_geometries(name: str, radial: sgdml.Radial) -> None:
    """dY is the derivative of E at zero distance, at a relabelled and at a new geometry.

    The Matern kernel has only five derivatives at zero distance, which limits the accuracy of
    the finite differences there; it gets a smaller step and a looser tolerance.
    """
    R, swap = HARD[name]
    cycle = [list(range(len(R)))]
    while (power := [cycle[-1][i] for i in swap]) != cycle[0]:
        cycle.append(power)
    perms = torch.from_numpy(pair_permutations(cycle))
    rng = np.random.default_rng(8)
    shortest = 1 / np.max(invdist.generate(R))
    train = np.concatenate([R[None], R + 0.05 * shortest * rng.normal(size=(4, *R.shape))])
    X, dX = _descriptors(train)
    x, j, aE, aF = _cuda(X, dX, rng.normal(size=5), rng.normal(size=5 * R.size))
    weights = sgdml.compute_alpha_desc(j, aF)

    def model(R1: np.ndarray, sE: float, sF: float) -> tuple[np.ndarray, np.ndarray]:
        x1, j1 = _cuda(*_descriptors(R1))
        E, dY = sgdml.kernel_full_matvec(
            x1, j1, x, sE * aE, sF * weights, sigma=SIGMA, perms=perms, radial=radial
        )
        return E.cpu().numpy(), dY.cpu().numpy()

    step, tol = (0.01, 1e-8) if radial == "gaussian" else (0.0025, 1e-5)
    for sE, sF in ((1.0, 0.0), (0.0, 1.0)):
        size = np.abs(model(train, sE, sF)[1]).max()
        for query in (R, R[swap], R + 0.05 * shortest * rng.normal(size=R.shape)):
            fd = fd_jacobian_batched(
                lambda r, a=sE, b=sF: model(r, a, b)[0], query, step * shortest
            )
            np.testing.assert_allclose(model(query[None], sE, sF)[1], fd, atol=tol * size, rtol=0)


@pytest.mark.parametrize(
    ("radial", "spread", "sigma", "atol_E", "atol_dY"),
    [
        ("gaussian", 0.05, 20.0, 2e-7, 4e-8),  # kernel close to 1
        ("matern52", 0.05, 20.0, 2e-7, 4e-8),
        ("gaussian", 3.0, 0.3, 1e-12, 1e-11),  # and close to 0
        ("matern52", 3.0, 0.3, 1e-9, 1e-8),
    ],
)
def test_matvec_with_cancelling_weights(
    radial: sgdml.Radial, spread: float, sigma: float, atol_E: float, atol_dY: float
) -> None:
    m = cancelling_model(spread)
    perms = np.array([[0, 1, 2, 3, 4, 5], [1, 0, 2, 3, 5, 4]])
    x_train, weight, alpha_desc = _cuda(m.x_train, m.weight, m.alpha_desc)
    matvec = sgdml.Matvec(
        x_train, weight, alpha_desc, sigma=sigma, perms=torch.from_numpy(perms), radial=radial
    )
    E, dY = matvec(*_cuda(m.x, m.dx.transpose(0, 2, 1)))
    ref_E, ref_dY = exact_prediction(m, sigma, perms, radial)
    np.testing.assert_allclose(E.cpu().numpy(), ref_E, rtol=0, atol=atol_E)
    np.testing.assert_allclose(dY.cpu().numpy(), ref_dY.ravel(), rtol=0, atol=atol_dY)
