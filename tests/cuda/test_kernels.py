"""CUDA global and local Gaussian kernels against their CPU float64 counterparts.

The CUDA functions take the same arguments as ``kernelforge.kernels.{global_,local}`` (as
float32 / int32 CUDA tensors), so each case runs one function on both backends.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np
import pytest
import torch

from kernelforge import linalg
from kernelforge.cuda.kernels import global_ as cuda_global
from kernelforge.cuda.kernels import local as cuda_local
from kernelforge.kernels import global_ as cpu_global
from kernelforge.kernels import local as cpu_local


def _f32(a: np.ndarray) -> torch.Tensor:
    return torch.from_numpy(np.ascontiguousarray(a, dtype=np.float32)).cuda()


def _i32(a: np.ndarray) -> torch.Tensor:
    return torch.from_numpy(np.ascontiguousarray(a, dtype=np.int32)).cuda()


def _np(out: Any) -> Any:
    if isinstance(out, tuple):
        return tuple(_np(o) for o in out)
    return out.cpu().numpy().astype(np.float64).reshape(-1)


def _local_set(N: list[int], max_atoms: int, rep: int, seed: int) -> dict[str, np.ndarray]:
    """Padded local descriptors with repeated element labels; padding is zeroed."""
    rng = np.random.default_rng(seed)
    nm = len(N)
    X = rng.standard_normal((nm, max_atoms, rep))
    dX = rng.standard_normal((nm, max_atoms, rep, 3 * max_atoms))
    Q = rng.choice([1, 6, 8], size=(nm, max_atoms)).astype(np.int32)
    for m, na in enumerate(N):
        X[m, na:] = 0.0
        Q[m, na:] = 0
        dX[m, na:] = 0.0
        dX[m, :, :, 3 * na :] = 0.0
    return {"X": X, "dX": dX, "Q": Q, "N": np.asarray(N, dtype=np.int32)}


def _global_symm_rfp(n: int) -> tuple[Any, Any]:
    X = np.random.default_rng(n).standard_normal((n, 5))
    return cuda_global.kernel_symm_rfp(_f32(X), sigma=1.0), cpu_global.kernel_symm_rfp(X, sigma=1.0)


def _global_full(n: int, d: int, m: int, rfp: bool) -> tuple[Any, Any]:
    rng = np.random.default_rng(n + d + m)
    X, dX = rng.standard_normal((n, m)), rng.standard_normal((n, d, m))
    gpu = cuda_global.kernel_full_symm_rfp if rfp else cuda_global.kernel_full_symm
    cpu = cpu_global.kernel_full_symm_rfp if rfp else cpu_global.kernel_full_symm
    return gpu(_f32(X), _f32(dX), sigma=1.3), cpu(X, dX, sigma=1.3)


def _global_full_matvec() -> tuple[Any, Any]:
    rng = np.random.default_rng(1)
    X1, dX1 = rng.standard_normal((5, 6)), rng.standard_normal((5, 9, 6))
    X2, dX2 = rng.standard_normal((7, 6)), rng.standard_normal((7, 9, 6))
    alpha_E = rng.standard_normal(7)
    alpha_desc = cpu_global.compute_alpha_desc(dX2, rng.standard_normal((7, 9)))
    gpu = cuda_global.kernel_full_matvec(
        _f32(X1), _f32(dX1), _f32(X2), _f32(alpha_E), _f32(alpha_desc), sigma=2.0
    )
    return gpu, cpu_global.kernel_full_matvec(X1, dX1, X2, alpha_E, alpha_desc, sigma=2.0)


def _local_kernel() -> tuple[Any, Any]:
    s = _local_set([4, 3, 4, 2, 4], 4, 6, seed=0)
    X, Q, N = s["X"], s["Q"], s["N"]
    gpu = cuda_local.kernel(
        _f32(X[:2]), _i32(Q[:2]), _i32(N[:2]), _f32(X), _i32(Q), _i32(N), sigma=1.4
    )
    return gpu, cpu_local.kernel(X[:2], Q[:2], N[:2], X, Q, N, sigma=1.4)


def _local_symm(N: list[int], rfp: bool) -> tuple[Any, Any]:
    s = _local_set(N, 4, 7, seed=len(N))
    gpu = cuda_local.kernel_symm_rfp if rfp else cuda_local.kernel_symm
    cpu = cpu_local.kernel_symm_rfp if rfp else cpu_local.kernel_symm
    return (
        gpu(_f32(s["X"]), _i32(s["Q"]), _i32(s["N"]), sigma=1.7),
        cpu(s["X"], s["Q"], s["N"], sigma=1.7),
    )


def _local_full_symm(N: list[int], rfp: bool) -> tuple[Any, Any]:
    s = _local_set(N, 4, 6, seed=len(N))
    gpu = cuda_local.kernel_full_symm_rfp if rfp else cuda_local.kernel_full_symm
    cpu = cpu_local.kernel_full_symm_rfp if rfp else cpu_local.kernel_full_symm
    args = (s["X"], s["dX"], s["Q"], s["N"])
    return (
        gpu(_f32(args[0]), _f32(args[1]), _i32(args[2]), _i32(args[3]), sigma=1.4),
        cpu(*args, sigma=1.4),
    )


def _local_alpha_desc_and_matvec() -> tuple[dict[str, np.ndarray], np.ndarray, np.ndarray]:
    s = _local_set([4, 3, 4, 2], 4, 6, seed=1)
    rng = np.random.default_rng(2)
    return s, rng.standard_normal(int(3 * s["N"].sum())), rng.standard_normal(len(s["N"]))


def _local_alpha_desc() -> tuple[Any, Any]:
    s, alpha_F, _ = _local_alpha_desc_and_matvec()
    gpu = cuda_local.compute_alpha_desc(_f32(s["dX"]), _i32(s["N"]), _f32(alpha_F))
    return gpu, cpu_local.compute_alpha_desc(s["dX"], s["N"], alpha_F)


def _local_full_matvec() -> tuple[Any, Any]:
    s, alpha_F, alpha_E = _local_alpha_desc_and_matvec()
    X, dX, Q, N = s["X"], s["dX"], s["Q"], s["N"]
    alpha_desc = cpu_local.compute_alpha_desc(dX, N, alpha_F)
    gpu = cuda_local.kernel_full_matvec(
        _f32(X[:2]),
        _f32(dX[:2]),
        _i32(Q[:2]),
        _i32(N[:2]),
        _f32(X),
        _i32(Q),
        _i32(N),
        _f32(alpha_E),
        _f32(alpha_desc),
        sigma=1.4,
    )
    cpu = cpu_local.kernel_full_matvec(
        X[:2], dX[:2], Q[:2], N[:2], X, Q, N, alpha_E, alpha_desc, sigma=1.4
    )
    return gpu, cpu


# RFP sizes cover odd and even n (the packed layout differs); n=1 is the degenerate case.
CASES: dict[str, Callable[[], tuple[Any, Any]]] = {
    "global.kernel_symm_rfp-n1": lambda: _global_symm_rfp(1),
    "global.kernel_symm_rfp-n17": lambda: _global_symm_rfp(17),
    "global.kernel_symm_rfp-n32": lambda: _global_symm_rfp(32),
    "global.kernel_full_symm": lambda: _global_full(4, 6, 5, rfp=False),
    "global.kernel_full_symm_rfp-big6": lambda: _global_full(2, 2, 3, rfp=True),
    "global.kernel_full_symm_rfp-big25": lambda: _global_full(5, 4, 6, rfp=True),
    "global.kernel_full_matvec": _global_full_matvec,
    "local.kernel": _local_kernel,
    "local.kernel_symm": lambda: _local_symm([4, 4, 3, 4, 2, 4], rfp=False),
    "local.kernel_symm_rfp-nm7": lambda: _local_symm([4, 3, 4, 2, 4, 1, 3], rfp=True),
    "local.kernel_symm_rfp-nm8": lambda: _local_symm([4, 3, 4, 2, 4, 1, 3, 4], rfp=True),
    "local.kernel_full_symm": lambda: _local_full_symm([4, 3, 4, 2], rfp=False),
    "local.kernel_full_symm_rfp-big43": lambda: _local_full_symm([4, 3, 4, 2], rfp=True),
    "local.kernel_full_symm_rfp-big30": lambda: _local_full_symm([4, 3, 2], rfp=True),
    "local.kernel_full_matvec": _local_full_matvec,
    "local.compute_alpha_desc": _local_alpha_desc,
}


@pytest.mark.parametrize("case", list(CASES))
def test_matches_cpu(case: str) -> None:
    gpu, cpu = CASES[case]()
    got, ref = _np(gpu), cpu
    if not isinstance(got, tuple):
        got, ref = (got,), (ref,)
    for g, r in zip(got, ref, strict=True):
        r = np.asarray(r, dtype=np.float64).reshape(-1)
        scale = max(float(np.abs(r).max()), 1.0)
        np.testing.assert_allclose(g, r, rtol=1e-4, atol=1e-5 * scale)


@pytest.mark.parametrize("n", [7, 8])
def test_global_symm_rfp_norms_step(n: int) -> None:
    """Regression for the curfpSsfr2 norms-addition step.

    For X = I the squared distances are exactly 0 (diagonal) and 2 (off-diagonal), so
    K = 1 on the diagonal and exp(-1) elsewhere; zero or wrongly signed norms break that.
    """
    K_rfp = cuda_global.kernel_symm_rfp(torch.eye(n, dtype=torch.float32).cuda(), sigma=1.0)
    K = linalg.rfp_to_full(K_rfp.cpu().numpy().astype(np.float64), n)
    expected = np.full((n, n), np.exp(-1.0))
    np.fill_diagonal(expected, 1.0)
    np.testing.assert_allclose(K, expected, rtol=1e-5, atol=1e-5)
