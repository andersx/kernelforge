"""Out-of-core training: kernel options, blocks, streamed prediction and the tiled Cholesky."""

from __future__ import annotations

import itertools
import math
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch

from kernelforge import LinAlgError, linalg
from kernelforge.cuda import _fp64
from kernelforge.cuda.kernels import local
from kernelforge.cuda.kernels.local import (
    LabelWeights,
    PackedBlocks,
    PackedMatvec,
    kernel_full_symm_rfp_packed,
)
from kernelforge.cuda.out_of_core import TiledCholesky, solve_packed
from kernelforge.representations.packing import PackedLocal, compute_alpha_desc

KW: dict[str, Any] = {"dtype": torch.float64, "device": "cuda"}
SIGMA = 2.5
WEIGHTS: LabelWeights = ([1, 6, 8], [[1.0, 0.0, 0.0], [0.0, 1.0, 0.6], [0.0, 0.6, 1.0]])
RADIALS = ["gaussian", "matern52", "rational_quadratic"]


@pytest.fixture(params=["native", "emulated"])
def backend(request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch) -> str:
    """Run everything in native FP64, or everything in emulated FP64 whatever its size."""
    if request.param == "native":
        monkeypatch.setattr(_fp64, "emulated", lambda: False)
    elif not _fp64.emulated():
        pytest.skip("cuBLAS cannot emulate FP64")
    monkeypatch.setattr(_fp64, "_MIN_PRODUCT", (1, 1))
    monkeypatch.setattr(_fp64, "_MIN_SOLVE", (1, 1))
    monkeypatch.setattr(_fp64, "_MIN_CHOLESKY", 1)
    return request.param


def _packed(forces: bool, n_mol: int = 9, rep: int = 7) -> PackedLocal:
    """Random molecules of different size; every label and some repeated atoms occur."""
    rng = np.random.default_rng(3)
    N = rng.integers(2, 6, size=n_mol).astype(np.int32)
    D = rng.integers(1, 5, size=n_mol).astype(np.int32) if forces else np.zeros_like(N)
    return PackedLocal(
        X=rng.normal(size=(N.sum(), rep)),
        dX=rng.normal(size=(int((N * D).sum()), rep)),
        Z=rng.choice([1, 6, 8], size=N.sum()).astype(np.int32),
        N=N,
        D=D,
    )


def _phi(d2: torch.Tensor, radial: str) -> torch.Tensor:
    """The radial functions as written in the documentation."""
    q = d2 / (2 * SIGMA**2)
    if radial == "gaussian":
        return torch.exp(-q)
    if radial == "rational_quadratic":
        return 1 / (1 + q)
    zero = d2 == 0
    s = math.sqrt(5) / SIGMA * torch.where(zero, torch.ones_like(d2), d2).sqrt()
    # its expansion at r = 0, where sqrt has no derivative
    return torch.where(zero, 1 - 5 * d2 / (6 * SIGMA**2), (1 + s + s**2 / 3) * torch.exp(-s))


def _reference(p: PackedLocal, radial: str, weights: LabelWeights | None) -> np.ndarray:
    """Dense kernel, energies first, by differentiating the energy kernel along the directions."""
    labels, matrix = weights or ([1, 6, 8], np.eye(3))
    index = [list(labels).index(z) for z in p.Z]
    W = torch.tensor(np.asarray(matrix))[index][:, index]
    X = torch.tensor(p.X)
    atoms = np.concatenate([[0], np.cumsum(p.N)])
    rows = np.concatenate([[0], np.cumsum(p.N * p.D)])
    first = len(p.N) + np.concatenate([[0], np.cumsum(p.D)])
    K = np.zeros((first[-1], first[-1]))
    for a, b in itertools.product(range(len(p.N)), repeat=2):
        sa, sb = slice(*atoms[a : a + 2]), slice(*atoms[b : b + 2])
        Ja, Jb = (
            torch.tensor(p.dX[rows[m] : rows[m + 1]]).view(p.N[m], p.D[m], p.X.shape[1])
            for m in (a, b)
        )
        da = int(p.D[a])

        def energy(t: torch.Tensor) -> torch.Tensor:
            xa = X[sa] + torch.einsum("d,idk->ik", t[:da], Ja)  # noqa: B023
            xb = X[sb] + torch.einsum("d,idk->ik", t[da:], Jb)  # noqa: B023
            d2 = ((xa[:, None] - xb[None]) ** 2).sum(-1)
            return (W[sa, sb] * _phi(d2, radial)).sum()  # noqa: B023

        t0 = torch.zeros(da + int(p.D[b]), dtype=torch.float64)
        K[a, b] = energy(t0)
        if len(t0) == 0:
            continue
        grad = torch.autograd.functional.jacobian(energy, t0)
        hess = torch.autograd.functional.hessian(energy, t0)
        fa, fb = slice(*first[a : a + 2]), slice(*first[b : b + 2])
        K[fa, b], K[a, fb], K[fa, fb] = grad[:da], grad[da:], hess[:da, da:]
    return K


OPTIONS = [{}, {"chunk_bytes": 1 << 10, "tile_cols": 9}]


@pytest.mark.parametrize("options", OPTIONS)
@pytest.mark.parametrize("weights", [None, WEIGHTS])
@pytest.mark.parametrize("radial", RADIALS)
@pytest.mark.parametrize("forces", [False, True])
def test_kernel_matches_autograd(
    forces: bool, radial: Any, weights: LabelWeights | None, options: dict[str, int]
) -> None:
    p = _packed(forces)
    ref = _reference(p, radial, weights)
    kw: dict[str, Any] = {"sigma": SIGMA, "radial": radial, "label_weights": weights, **options}
    K = kernel_full_symm_rfp_packed(*map(torch.from_numpy, p), **kw)
    K_full = linalg.rfp_to_full(K.cpu().numpy(), len(ref))
    np.testing.assert_allclose(np.tril(K_full), np.tril(ref), atol=1e-12)

    blocks = PackedBlocks(p, tile_rows=8 if forces else 3, **kw)
    assert len(blocks.sizes) > 2
    start = np.concatenate([[0], np.cumsum(blocks.sizes)])
    grouped = blocks.group(blocks.group(ref).T)
    for i in range(len(blocks.sizes)):
        for j in range(i + 1):
            out = torch.full((blocks.sizes[i], blocks.sizes[j]), float("nan"), **KW)
            blocks(i, j, out)
            expected = grouped[start[i] : start[i + 1], start[j] : start[j + 1]]
            np.testing.assert_allclose(
                out.cpu().numpy(), np.tril(expected) if i == j else expected, atol=1e-12
            )


@pytest.mark.parametrize("gpu_bytes", [0, 1 << 30])
@pytest.mark.parametrize("weights", [None, WEIGHTS])
@pytest.mark.parametrize("radial", RADIALS)
@pytest.mark.parametrize("forces", [False, True])
def test_matvec_is_kernel_times_weights(
    forces: bool,
    radial: Any,
    weights: LabelWeights | None,
    gpu_bytes: int,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(local, "_TRAIN_ATOMS", 5)
    monkeypatch.setattr(local, "_QUERY_ATOMS", 4)
    p = _packed(forces)
    K = _reference(p, radial, weights)
    n, alpha = len(p.N), np.random.default_rng(0).normal(size=len(K))
    alpha_desc = compute_alpha_desc(p, alpha[n:]) if forces else None
    matvec = PackedMatvec(
        p.X,
        p.Z,
        p.N,
        alpha[:n],
        alpha_desc,
        sigma=SIGMA,
        radial=radial,
        label_weights=weights,
        gpu_bytes=gpu_bytes,
    )
    np.testing.assert_allclose(np.concatenate(matvec(p)), K @ alpha, atol=1e-11)
    energies, none = matvec(p._replace(dX=p.dX[:0], D=np.zeros_like(p.D)))
    assert len(none) == 0
    np.testing.assert_allclose(energies, K[:n] @ alpha, atol=1e-11)


@pytest.mark.parametrize("forces", [False, True])
def test_solve_packed(forces: bool, backend: str) -> None:
    p = _packed(forces, n_mol=40, rep=30)
    K = _reference(p, "matern52", WEIGHTS)
    y = np.random.default_rng(1).normal(size=(len(K), 2))
    diagonal = np.full(len(K), 1e-3)
    diagonal[: len(p.N)] = 1e-2
    expected = np.linalg.solve(K + np.diag(diagonal), y)
    for labels, weights in ((y, expected), (y[:, 0], expected[:, 0])):
        alpha = solve_packed(
            p,
            labels,
            sigma=SIGMA,
            radial="matern52",
            label_weights=WEIGHTS,
            l2=1e-3 if forces else 1e-2,
            l2_energy=1e-2,
            tile_rows=30,
        )
        np.testing.assert_allclose(alpha, weights, rtol=1e-8)


def test_input_validation() -> None:
    p = _packed(False)
    for weights, match in [
        (([1, 6], np.eye(2)), "no entry for labels"),
        (([1, 6, 8], np.eye(2)), "square matrix"),
        (([1, 6, 8], [[1, 2, 0], [2, 1, 0], [0, 0, 1]]), "positive semidefinite"),
    ]:
        with pytest.raises(ValueError, match=match):
            PackedBlocks(p, sigma=1.0, label_weights=weights)
    with pytest.raises(ValueError, match="radial must be"):
        PackedBlocks(p, sigma=1.0, radial="cubic")  # ty: ignore[invalid-argument-type]
    blocks = PackedBlocks(p, sigma=1.0, tile_rows=4)
    with pytest.raises(ValueError, match="0 <= j <= i"):
        blocks(0, 1, torch.zeros(4, 4, **KW))
    with pytest.raises(ValueError, match="out must have shape"):
        blocks(1, 0, torch.zeros(4, 3, **KW))
    with pytest.raises(ValueError, match="y must have shape"):
        solve_packed(p, np.zeros(3), sigma=1.0, l2=1.0)


@pytest.mark.parametrize("bits", [0, 55])
@pytest.mark.parametrize("sizes", [[700], [1, 1], [1500, 1500, 1500, 200], [300, 1200, 7, 900]])
def test_cholesky_of_random_matrix(sizes: list[int], bits: int, backend: str) -> None:
    n = sum(sizes)
    g = torch.Generator("cuda").manual_seed(1)
    M = torch.rand(n, n, generator=g, **KW) - 0.5
    S = (M + M.T) / 2 + n / 4 * torch.eye(n, **KW)
    start = np.concatenate([[0], np.cumsum(sizes)])

    def block(i: int, j: int, out: torch.Tensor) -> None:
        b = S[start[i] : start[i + 1], start[j] : start[j + 1]]
        # the upper triangle of diagonal blocks must not be used
        out.copy_(torch.where(torch.ones_like(b).tril().bool(), b, float("nan")) if i == j else b)

    l2 = torch.linspace(0.5, 1.5, n, **KW)
    A = S + torch.diag(l2)
    with TiledCholesky(sizes, block, l2=l2, mantissa_bits=bits) as chol:
        for shape in ((n,), (n, 3), (n, 300)):
            B = torch.rand(shape, generator=g, **KW)
            B0 = B.clone()
            assert (A @ chol.solve(B) - B).abs().max().item() < 1e-12
            assert torch.equal(B, B0)


def test_cholesky_in_a_file(backend: str, tmp_path: Path) -> None:
    sizes, n = [700, 700, 500], 1900
    start = [0, 700, 1400, 1900]
    g = torch.Generator("cuda").manual_seed(3)
    M = torch.rand(n, n, generator=g, **KW)
    A = M @ M.T + n * torch.eye(n, **KW)

    def block(i: int, j: int, out: torch.Tensor) -> None:
        out.copy_(A[start[i] : start[i + 1], start[j] : start[j + 1]])

    B = torch.rand(n, 3, generator=g, **KW)
    with (
        TiledCholesky(sizes, block) as in_memory,
        TiledCholesky(sizes, block, margin_bytes=1 << 60, storage_dir=tmp_path) as in_file,
    ):
        torch.testing.assert_close(in_file.solve(B), in_memory.solve(B), rtol=1e-12, atol=0)
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("bad", [0, 255, 699, 700, 1899])
def test_cholesky_not_positive_definite(bad: int, backend: str) -> None:
    sizes, start = [700, 700, 500], [0, 700, 1400, 1900]
    d = torch.full((1900,), 2.0, **KW)
    d[bad] = -1.0
    S = torch.diag(d)

    def block(i: int, j: int, out: torch.Tensor) -> None:
        out.copy_(S[start[i] : start[i + 1], start[j] : start[j + 1]])

    with pytest.raises(LinAlgError) as error:
        TiledCholesky(sizes, block)
    assert error.value.args[1] == bad


def test_cholesky_checks_host_memory() -> None:
    with pytest.raises(MemoryError):
        TiledCholesky([8192] * 100, lambda *_: None)


def test_dense_operations_with_strided_and_transposed_views(backend: str) -> None:
    """Views into larger tensors, in both layouts, and sizes above the internal tiles."""
    g = torch.Generator("cuda").manual_seed(2)
    a, b, c = (torch.rand(s, generator=g, **KW) for s in ((900, 710), (710, 650), (900, 660)))
    a, b, c = a[:, 5:705], b[5:705], c[:, 7:657]
    expected = c - a @ b
    _fp64.subtract_product(c, a, b.T, 55)
    torch.testing.assert_close(c, expected, rtol=1e-13, atol=1e-13)
    torch.testing.assert_close(_fp64.product(a, b.T), a @ b, rtol=1e-13, atol=1e-13)

    n = 900
    gram = torch.zeros(n, n, **KW)
    _fp64.subtract_gram(gram, a, 55)
    torch.testing.assert_close(gram.tril(), -(a @ a.T).tril(), rtol=1e-13, atol=1e-13)
    factor = a @ a.T + n * torch.eye(n, **KW)
    matrix = factor.clone()
    assert _fp64.cholesky(factor, 55) == 0
    lower = factor.tril()
    torch.testing.assert_close(lower @ lower.T, matrix, rtol=1e-13, atol=1e-13)
    for trans in (False, True):
        for x in (torch.rand(n, 40, generator=g, **KW), torch.rand(40, n, generator=g, **KW).T):
            rhs = x.clone()
            _fp64.solve_triangular(factor, x, 55, trans=trans)
            product = (lower.T if trans else lower) @ x
            torch.testing.assert_close(product, rhs, rtol=1e-12, atol=1e-12)
