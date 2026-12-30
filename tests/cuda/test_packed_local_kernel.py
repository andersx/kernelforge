"""FP64 packed FCHL19 energy + force kernel and matvec against the CPU kernel."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest
import torch

from kernelforge import linalg
from kernelforge.cuda.kernels import local
from kernelforge.cuda.kernels.local import PackedMatvec, kernel_full_symm_rfp_packed
from kernelforge.datasets import load_small_mols_mini
from kernelforge.kernels import local as cpu_local
from kernelforge.representations import fchl19
from kernelforge.representations.packing import (
    PackedLocal,
    compute_alpha_desc,
    internal_basis,
    pack_local,
)
from tests._cancelling import cancelling_model, exact_prediction

SIGMA = 2.0
N_MOL = 12


def _block_diag(*blocks: np.ndarray) -> np.ndarray:
    return torch.block_diag(*(torch.as_tensor(b) for b in blocks)).numpy()


@pytest.fixture(scope="module")
def molecules() -> dict[str, Any]:
    """Molecules of different size, their packed descriptors and the CPU kernel."""
    train, _ = load_small_mols_mini(n_train=N_MOL)
    reps = [
        fchl19.generate_with_gradients(R, Z, elements=[1, 6, 7, 8])
        for R, Z in zip(train.coords, train.z, strict=True)
    ]
    X, dX = [r[0] for r in reps], [r[1] for r in reps]
    n_atoms = [len(z) for z in train.z]
    size, rep = max(n_atoms), X[0].shape[1]
    X_pad, Z_pad = np.zeros((N_MOL, size, rep)), np.zeros((N_MOL, size), dtype=np.int32)
    dX_pad = np.zeros((N_MOL, size, rep, 3 * size))
    for m, n in enumerate(n_atoms):
        X_pad[m, :n], Z_pad[m, :n] = X[m], train.z[m]
        dX_pad[m, :n, :, : 3 * n] = dX[m].reshape(n, rep, 3 * n)
    N = np.array(n_atoms, dtype=np.int32)
    K = cpu_local.kernel_full_symm(X_pad, dX_pad, Z_pad, N, sigma=SIGMA)
    return {"X": X, "dX": dX, "Z": train.z, "K": K, "U": [internal_basis(R) for R in train.coords]}


def _reference(m: dict[str, Any], projected: bool) -> tuple[PackedLocal, np.ndarray]:
    """Packed training set and its dense CPU kernel."""
    if not projected:
        return pack_local(m["X"], m["dX"], m["Z"]), m["K"]
    B = _block_diag(np.eye(N_MOL), *m["U"])
    return pack_local(m["X"], m["dX"], m["Z"], m["U"]), B.T @ m["K"] @ B


def _kernel(packed: PackedLocal, **options: int) -> np.ndarray:
    K = kernel_full_symm_rfp_packed(*map(torch.from_numpy, packed), sigma=SIGMA, **options)
    assert K.is_cuda
    return linalg.rfp_to_full(K.cpu().numpy(), N_MOL + int(packed.D.sum()))


@pytest.mark.parametrize("projected", [False, True])
@pytest.mark.parametrize(
    "options",
    [
        {},
        {"mantissa_bits": 0},
        {"chunk_bytes": 1 << 22, "tile_cols": 500},  # many chunks, also of a single molecule
        {"chunk_bytes": 1, "tile_cols": 1},
    ],
)
def test_matches_cpu(molecules: dict[str, Any], projected: bool, options: dict[str, int]) -> None:
    packed, K_ref = _reference(molecules, projected)
    K = _kernel(packed, **options)
    np.testing.assert_allclose(np.tril(K), np.tril(K_ref), rtol=0, atol=1e-13 * np.abs(K_ref).max())


@pytest.mark.parametrize("projected", [False, True])
def test_matvec_is_kernel_times_weights(
    molecules: dict[str, Any], projected: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(local, "_QUERY_ATOMS", 50)  # several query batches per label
    p, K_ref = _reference(molecules, projected)
    alpha = np.random.default_rng(0).normal(size=len(K_ref))
    alpha_desc = compute_alpha_desc(p, alpha[N_MOL:])
    matvec = PackedMatvec(p.X, p.Z, p.N, alpha[:N_MOL], alpha_desc, sigma=SIGMA)
    ref = K_ref @ alpha
    np.testing.assert_allclose(
        np.concatenate(matvec(p)), ref, rtol=0, atol=1e-12 * np.abs(ref).max()
    )


@pytest.mark.parametrize(
    ("spread", "sigma", "atol_E", "atol_dY"),
    [(0.05, 5.0, 1e-8, 1e-7), (3.0, 0.3, 1e-13, 3e-12)],  # k close to 1 and k close to 0
)
def test_matvec_with_cancelling_weights(
    spread: float, sigma: float, atol_E: float, atol_dY: float
) -> None:
    m = cancelling_model(spread)
    ones = np.ones(len(m.x_train), dtype=np.int32)
    query = pack_local(list(m.x[:, None]), list(m.dx[:, None]), [[1]] * len(m.x))
    E, dY = PackedMatvec(m.x_train, ones, ones, m.weight, m.alpha_desc, sigma=sigma)(query)
    ref_E, ref_dY = exact_prediction(m, sigma)
    np.testing.assert_allclose(E, ref_E.astype(float), rtol=0, atol=atol_E)
    np.testing.assert_allclose(dY, ref_dY.astype(float).ravel(), rtol=0, atol=atol_dY)


def test_matvec_ignores_labels_missing_from_training() -> None:
    p = pack_local([np.ones((3, 4))], [np.ones((3, 4, 9))], [[1, 1, 6]])
    matvec = PackedMatvec(p.X, p.Z, p.N, np.ones(1), p.X, sigma=1.0)
    E, dY = matvec(p._replace(Z=np.full(3, 8, dtype=np.int32)))
    np.testing.assert_array_equal(E, [0.0])
    np.testing.assert_array_equal(dY, np.zeros(9))


def test_validation() -> None:
    packed = pack_local([np.ones((3, 4))], [np.ones((3, 4, 9))], [[1, 1, 6]])
    X, dX, Z, N, D = map(torch.from_numpy, packed)
    for args, match in [
        ((X.cuda(), dX, Z, N, D), "X must be a CPU tensor"),
        ((X, dX.float(), Z, N, D), "dX must be"),
        ((X, dX[:-1], Z, N, D), r"sum\(N \* D\) rows"),
        ((X[:-1], dX, Z, N, D), r"sum\(N\) rows"),
        ((X, dX, Z, N, D[:0]), "one entry per molecule"),
    ]:
        with pytest.raises(ValueError, match=match):
            kernel_full_symm_rfp_packed(*args, sigma=1.0)
    with pytest.raises(ValueError, match="sigma"):
        kernel_full_symm_rfp_packed(X, dX, Z, N, D, sigma=0.0)
    with pytest.raises(ValueError, match="do not match the number"):
        PackedMatvec(packed.X, packed.Z, packed.N, np.ones(2), packed.X, sigma=1.0)
    with pytest.raises(ValueError, match="alpha_F must have shape"):
        compute_alpha_desc(packed, np.ones(3))
