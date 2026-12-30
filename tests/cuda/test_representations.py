"""CUDA representations (FCHL18, FCHL19, inverse distances) against the CPU float64 ones."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pytest
import torch

from kernelforge._ext import cuda_fchl18_repr, cuda_fchl19_repr, cuda_invdist_repr
from kernelforge.datasets import load_small_mols_mini
from kernelforge.representations import fchl18 as cpu_fchl18
from kernelforge.representations import fchl19 as cpu_fchl19
from kernelforge.representations import invdist as cpu_invdist

FCHL19_PARAMS: dict[str, Any] = {
    "nRs2": 24,
    "nRs3": 20,
    "nFourier": 1,
    "eta2": 0.32,
    "eta3": 2.7,
    "zeta": math.pi,
    "rcut": 8.0,
    "acut": 8.0,
    "two_body_decay": 1.8,
    "three_body_decay": 0.57,
    "three_body_weight": 13.4,
}
ELEMENTS = [1, 6, 7, 8]


def _fchl19_batch(
    coords_list: list[np.ndarray],
    z_list: list[np.ndarray],
    elements: list[int],
    dtype: np.dtype[Any] | type[np.floating[Any]] = np.float32,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Pad coordinates and element indices into (nm, max_atoms, ...) CUDA tensors."""
    idx = {z: i for i, z in enumerate(elements)}
    nm, max_atoms = len(z_list), max(len(z) for z in z_list)
    coords = np.zeros((nm, max_atoms, 3), dtype=dtype)
    Q = np.zeros((nm, max_atoms), dtype=np.int32)
    for m, (c, z) in enumerate(zip(coords_list, z_list, strict=True)):
        coords[m, : len(z)] = c
        Q[m, : len(z)] = [idx[int(zi)] for zi in z]
    N = np.array([len(z) for z in z_list], dtype=np.int32)
    return torch.from_numpy(coords).cuda(), torch.from_numpy(Q).cuda(), torch.from_numpy(N).cuda()


def test_fchl18_generate_matches_cpu() -> None:
    tr, _ = load_small_mols_mini(n_train=4)
    coords, zs = tr.coords, tr.z
    max_size = max(len(z) for z in zs)
    x_cpu, n_cpu, nn_cpu = cpu_fchl18.generate(coords, zs, max_size=max_size, cut_distance=5.0)

    R = np.zeros((len(zs), max_size, 3))
    Z = np.zeros((len(zs), max_size), dtype=np.int32)
    for i, (c, z) in enumerate(zip(coords, zs, strict=True)):
        R[i, : len(z)], Z[i, : len(z)] = c, z
    N = np.array([len(z) for z in zs], dtype=np.int32)
    x_gpu, nn_gpu = cuda_fchl18_repr.generate(
        torch.from_numpy(R).cuda(),
        torch.from_numpy(Z).cuda(),
        torch.from_numpy(N).cuda(),
        cut_distance=5.0,
    )

    np.testing.assert_array_equal(N, n_cpu)
    np.testing.assert_array_equal(nn_gpu.cpu().numpy(), nn_cpu)
    np.testing.assert_allclose(x_gpu.cpu().numpy(), x_cpu, rtol=1e-12, atol=1e-12)


def test_fchl19_generate_matches_cpu() -> None:
    """Padded variable-size batch: each molecule matches CPU; padded atom slots are zero."""
    tr, _ = load_small_mols_mini(n_train=20)
    rep = cuda_fchl19_repr.generate(
        *_fchl19_batch(tr.coords, tr.z, ELEMENTS), len(ELEMENTS), **FCHL19_PARAMS
    )
    rep = rep.cpu().numpy().astype(np.float64)
    assert len({len(z) for z in tr.z}) > 1
    for m, (c, z) in enumerate(zip(tr.coords, tr.z, strict=True)):
        ref = cpu_fchl19.generate(c, z, elements=ELEMENTS, **FCHL19_PARAMS)
        np.testing.assert_allclose(rep[m, : len(z)], ref, rtol=5e-4, atol=5e-5)
        assert np.all(rep[m, len(z) :] == 0.0)


def test_fchl19_generate_with_gradients_matches_cpu() -> None:
    tr, _ = load_small_mols_mini(n_train=10)
    rep, grad = cuda_fchl19_repr.generate_with_gradients(
        *_fchl19_batch(tr.coords, tr.z, ELEMENTS), len(ELEMENTS), **FCHL19_PARAMS
    )
    rep = rep.cpu().numpy().astype(np.float64)
    grad = grad.cpu().numpy().astype(np.float64)
    for m, (c, z) in enumerate(zip(tr.coords, tr.z, strict=True)):
        na = len(z)
        ref_rep, ref_grad = cpu_fchl19.generate_with_gradients(
            c, z, elements=ELEMENTS, **FCHL19_PARAMS
        )
        np.testing.assert_allclose(rep[m, :na], ref_rep, rtol=5e-4, atol=5e-5)
        np.testing.assert_allclose(
            grad[m, :na, :, :na], ref_grad.reshape(na, -1, na, 3), rtol=1e-3, atol=1e-4
        )
        assert np.all(rep[m, na:] == 0.0)
        assert np.all(grad[m, na:] == 0.0)
        assert np.all(grad[m, :, :, na:] == 0.0)


def test_fchl19_md_single_path_matches_default() -> None:
    """The single-molecule MD kernel (used for one-geometry predicts) equals the batched one."""
    tr, _ = load_small_mols_mini(n_train=4)
    c, z = tr.coords[3], tr.z[3]
    batch = _fchl19_batch([c], [z], ELEMENTS)
    ref_rep, ref_grad = cuda_fchl19_repr.generate_with_gradients(
        *batch, len(ELEMENTS), **FCHL19_PARAMS
    )
    rep, grad = cuda_fchl19_repr._generate_with_gradients_md_single(
        *batch, len(ELEMENTS), **FCHL19_PARAMS
    )
    torch.testing.assert_close(rep, ref_rep, rtol=2e-5, atol=2e-6)
    torch.testing.assert_close(grad, ref_grad, rtol=5e-4, atol=5e-5)


def test_fchl19_fp64_matches_cpu_and_is_deterministic() -> None:
    """FP64 GPU FCHL19 (generate, grad, md_single, nFourier>1, near-collinear) matches CPU FP64."""
    tr, _ = load_small_mols_mini(n_train=10)
    batch = _fchl19_batch(tr.coords, tr.z, ELEMENTS, dtype=np.float64)

    rep_fwd = cuda_fchl19_repr.generate(*batch, len(ELEMENTS), deterministic=True, **FCHL19_PARAMS)
    assert rep_fwd.dtype == torch.float64

    rep_g, grad_g = cuda_fchl19_repr.generate_with_gradients(
        *batch, len(ELEMENTS), deterministic=True, **FCHL19_PARAMS
    )
    assert rep_g.dtype == torch.float64
    assert grad_g.dtype == torch.float64
    torch.testing.assert_close(rep_fwd, rep_g, rtol=1e-13, atol=1e-14)

    # Bit-for-bit determinism across repeated calls
    rep_g2, grad_g2 = cuda_fchl19_repr.generate_with_gradients(
        *batch, len(ELEMENTS), deterministic=True, **FCHL19_PARAMS
    )
    assert torch.equal(rep_g, rep_g2)
    assert torch.equal(grad_g, grad_g2)

    rep_np = rep_g.cpu().numpy()
    grad_np = grad_g.cpu().numpy()
    for m, (c, z) in enumerate(zip(tr.coords, tr.z, strict=True)):
        na = len(z)
        ref_rep, ref_grad = cpu_fchl19.generate_with_gradients(
            c, z, elements=ELEMENTS, **FCHL19_PARAMS
        )
        np.testing.assert_allclose(rep_np[m, :na], ref_rep, rtol=1e-12, atol=1e-13)
        np.testing.assert_allclose(
            grad_np[m, :na, :, :na], ref_grad.reshape(na, -1, na, 3), rtol=1e-12, atol=1e-13
        )
        assert np.all(rep_np[m, na:] == 0.0)
        assert np.all(grad_np[m, na:] == 0.0)
        assert np.all(grad_np[m, :, :, na:] == 0.0)

    # Near-collinear CO2 + nFourier=2 + md_single in FP64
    bend = math.radians(1e-4)
    r = 1.16
    c_co2 = np.array(
        [[0.0, 0.0, 0.0], [r, 0.0, 0.0], [-r * math.cos(bend), r * math.sin(bend), 0.0]],
        dtype=np.float64,
    )
    z_co2 = np.array([6, 8, 8], dtype=np.int32)
    kw_hi: dict[str, Any] = {**FCHL19_PARAMS, "nRs2": 40, "nRs3": 20, "nFourier": 2, "zeta": 0.6}
    co2_batch = _fchl19_batch([c_co2], [z_co2], [6, 8], dtype=np.float64)
    ref_r, ref_g = cpu_fchl19.generate_with_gradients(c_co2, z_co2, elements=[6, 8], **kw_hi)
    gpu_r, gpu_g = cuda_fchl19_repr.generate_with_gradients(*co2_batch, 2, **kw_hi)
    md_r, md_g = cuda_fchl19_repr._generate_with_gradients_md_single(*co2_batch, 2, **kw_hi)
    np.testing.assert_allclose(gpu_r[0].cpu().numpy(), ref_r, rtol=1e-12, atol=1e-13)
    np.testing.assert_allclose(
        gpu_g[0].cpu().numpy(), ref_g.reshape(3, -1, 3, 3), rtol=1e-12, atol=1e-13
    )
    torch.testing.assert_close(md_r, gpu_r, rtol=1e-12, atol=1e-13)
    torch.testing.assert_close(md_g, gpu_g, rtol=1e-12, atol=1e-13)


@pytest.mark.parametrize(("dtype", "atol"), [(np.float32, 1e-4), (np.float64, 1e-12)])
def test_fchl19_collinear_gradient_is_not_rounding_noise(
    dtype: type[np.floating[Any]], atol: float
) -> None:
    """Away from the origin, coordinate rounding must not pick a bending direction."""
    line = np.outer([0.0, 1.16, -1.56], np.array([2.0, -1.0, 2.0]) / 3.0)
    shifts = np.random.default_rng(0).normal(size=(20, 3)) * 100.0
    z = np.array([6, 8, 7], dtype=np.int32)
    n2 = 3 * FCHL19_PARAMS["nRs2"]
    batch = _fchl19_batch([line + s for s in shifts], [z] * 20, [6, 7, 8], dtype=dtype)
    _, grad = cuda_fchl19_repr.generate_with_gradients(*batch, 3, **FCHL19_PARAMS)
    assert grad[:, 0, n2 + 1 :: 2].abs().max().item() < atol

    single = _fchl19_batch([line + shifts[0]], [z], [6, 7, 8], dtype=dtype)
    _, grad = cuda_fchl19_repr._generate_with_gradients_md_single(*single, 3, **FCHL19_PARAMS)
    assert grad[:, 0, n2 + 1 :: 2].abs().max().item() < atol


def _invdist_coords(nm: int = 8, n_atoms: int = 9) -> np.ndarray:
    return np.random.default_rng(42).uniform(0.5, 3.0, size=(nm, n_atoms, 3))


def test_invdist_generate_matches_cpu() -> None:
    R = _invdist_coords()
    X = cuda_invdist_repr.generate(
        torch.from_numpy(R.astype(np.float32)).cuda(), R.shape[1], eps=1e-6
    )
    ref = np.stack([cpu_invdist.generate(r, eps=1e-6) for r in R])
    np.testing.assert_allclose(X.cpu().numpy(), ref, rtol=0, atol=1e-5)


def test_invdist_generate_with_gradients_matches_cpu() -> None:
    R = _invdist_coords()
    X, dX = cuda_invdist_repr.generate_with_gradients(
        torch.from_numpy(R.astype(np.float32)).cuda(), R.shape[1], eps=1e-6
    )
    refs = [cpu_invdist.generate_with_gradients(r, eps=1e-6) for r in R]
    np.testing.assert_allclose(X.cpu().numpy(), np.stack([x for x, _ in refs]), rtol=0, atol=1e-5)
    np.testing.assert_allclose(
        dX.cpu().numpy(), np.stack([dx for _, dx in refs]), rtol=0, atol=1e-4
    )
