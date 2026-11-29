"""CUDA FCHL18 kernels against the CPU float64 implementation.

``test_matches_cpu`` runs every public CUDA function in two configurations that between
them hit every compiled branch (three-body ATM term, Fourier order 1/2, periodic-table
alchemy); the float32 path is checked for a representative subset. The remaining tests are
regressions for workspace caches and the fused/unfused ``kernel_full_matvec`` paths.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np
import pytest
import torch

from kernelforge import linalg
from kernelforge.cuda.kernels import fchl18 as cuda_kernel
from kernelforge.kernels import fchl18 as cpu_kernel
from kernelforge.representations import fchl18 as repr_mod

WATER = np.array([[0.0, 0.0, 0.119], [0.0, 0.757, -0.477], [0.0, -0.757, -0.477]])
WATER_Z = np.array([8, 1, 1], dtype=np.int32)
WATER2 = WATER + np.array([[0.02, -0.01, 0.0], [0.0, 0.03, 0.01], [-0.01, 0.0, 0.02]])
HF = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 0.917]])
HF_Z = np.array([9, 1], dtype=np.int32)
AMMONIA = np.array(
    [
        [0.000, 0.000, 0.116],
        [0.000, 0.939, -0.271],
        [0.813, -0.469, -0.271],
        [-0.813, -0.469, -0.271],
    ]
)
AMMONIA_Z = np.array([7, 1, 1, 1], dtype=np.int32)
METHANE = np.array(
    [
        [0.000, 0.000, 0.000],
        [0.629, 0.629, 0.629],
        [-0.629, -0.629, 0.629],
        [-0.629, 0.629, -0.629],
        [0.629, -0.629, -0.629],
    ]
)
METHANE_Z = np.array([6, 1, 1, 1, 1], dtype=np.int32)

# Query side: 3 molecules (odd, for the RFP layouts); train side: 4 molecules, so the
# matvecs take the fused path (nm_train > nm_query). Pairs include Z_i != Z_j.
A_COORDS, A_Z = [WATER, HF, AMMONIA], [WATER_Z, HF_Z, AMMONIA_Z]
B_COORDS, B_Z = [AMMONIA, METHANE, WATER2, HF], [AMMONIA_Z, METHANE_Z, WATER_Z, HF_Z]

SIGMA = 2.5
BASE: dict[str, Any] = {
    "two_body_scaling": 2.0,
    "two_body_width": 0.1,
    "two_body_power": 6.0,
    "three_body_scaling": 2.0,
    "three_body_width": 3.0,
    "three_body_power": 3.0,
    "cut_start": 1.0,
    "cut_distance": 1e6,
}
ALCH: dict[str, Any] = {
    "use_alchemy": True,
    "alchemy_period_width": 1.6,
    "alchemy_group_width": 1.6,
}
ALCH_ODD: dict[str, Any] = {
    "use_alchemy": True,
    "alchemy_period_width": 0.9,
    "alchemy_group_width": 2.3,
}
ATM: dict[str, Any] = {**BASE, "fourier_order": 2, "use_atm": True}
CONFIGS: dict[str, dict[str, Any]] = {
    "plain": {**BASE, "fourier_order": 1, "use_atm": False},
    "atm_alchemy": {**ATM, **ALCH_ODD},
}


def _cu(a: np.ndarray, dtype: Any) -> torch.Tensor:
    return torch.from_numpy(np.ascontiguousarray(np.asarray(a, dtype=dtype))).cuda()


class Side:
    """One molecule set as CPU arrays plus padded CUDA tensors."""

    def __init__(
        self,
        coords: list[np.ndarray],
        zs: list[np.ndarray],
        dtype: torch.dtype = torch.float64,
        max_size: int | None = None,
    ) -> None:
        size = max_size or max(len(z) for z in zs)
        self.coords, self.zs, self.nm = coords, zs, len(zs)
        self.x_np, self.n_np, self.nn_np = repr_mod.generate(
            coords, zs, max_size=size, cut_distance=BASE["cut_distance"]
        )
        r = np.zeros((self.nm, size, 3))
        z = np.zeros((self.nm, size), dtype=np.int32)
        for i, (c, zi) in enumerate(zip(coords, zs, strict=True)):
            r[i, : len(zi)] = c
            z[i, : len(zi)] = zi
        fdt = np.float32 if dtype == torch.float32 else np.float64
        x = self.x_np
        if fdt is np.float32:  # padded slots hold huge sentinels; clip to the fp32 range
            x = np.where(np.abs(x) > np.finfo(np.float32).max, np.sign(x) * 1e30, x)
        self.fdt = fdt
        self.x, self.r = _cu(x, fdt), _cu(r, fdt)
        self.n, self.nn, self.z = (
            _cu(self.n_np, np.int32),
            _cu(self.nn_np, np.int32),
            _cu(z, np.int32),
        )
        self.D = int(3 * self.n_np.sum())

    @property
    def rep(self) -> tuple[torch.Tensor, ...]:
        return (self.x, self.n, self.nn)

    @property
    def rep_np(self) -> tuple[np.ndarray, ...]:
        return (self.x_np, self.n_np, self.nn_np)

    @property
    def full(self) -> tuple[torch.Tensor, ...]:
        return (self.x, self.n, self.nn, self.r, self.z)

    def alphas(self, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
        rng = np.random.default_rng(seed)
        return rng.standard_normal(self.nm), rng.standard_normal(self.D)


def _call(fn: str, dtype: torch.dtype, kp: dict[str, Any]) -> tuple[Any, Any]:
    """Run ``fn`` on CUDA and its CPU reference; return (cuda_out, cpu_out)."""
    a, b = Side(A_COORDS, A_Z, dtype), Side(B_COORDS, B_Z, dtype)
    aE, aF = b.alphas()
    aE_t, aF_t = _cu(aE, a.fdt), _cu(aF, a.fdt)
    g: Any = getattr(cuda_kernel, fn)
    c: Any = getattr(cpu_kernel, fn, None)  # kernel_matvec has no CPU twin
    kw: dict[str, Any] = {"sigma": SIGMA, **kp}
    calls: dict[str, Callable[[], tuple[Any, Any]]] = {
        "kernel": lambda: (g(*a.rep, *b.rep, **kw), c(*a.rep_np, *b.rep_np, **kw)),
        "kernel_matvec": lambda: (
            g(*a.rep, *b.rep, aE_t, **kw),
            cpu_kernel.kernel(*a.rep_np, *b.rep_np, **kw) @ aE,
        ),
        "kernel_symm": lambda: (g(*a.rep, **kw), c(*a.rep_np, **kw)),
        "kernel_symm_rfp": lambda: (g(*a.rep, **kw), c(*a.rep_np, **kw)),
        "kernel_jacobian": lambda: (
            g(*a.full, *b.rep, **kw),
            c(a.coords, a.zs, *b.rep_np, **kw),
        ),
        "kernel_jacobian_t": lambda: (
            g(*a.rep, *b.full, **kw),
            c(*a.rep_np, b.coords, b.zs, **kw),
        ),
        "kernel_jacobian_t_matvec": lambda: (
            g(*a.rep, *b.full, aF_t, **kw),
            c(*a.rep_np, b.coords, b.zs, aF, **kw),
        ),
        "kernel_gradient": lambda: (
            g(*Side([WATER], [WATER_Z], dtype).full, *b.rep, **kw),
            c(WATER, WATER_Z, *b.rep_np, **kw),
        ),
        "kernel_hessian": lambda: (
            g(*a.full, *b.full, **kw),
            c(a.coords, a.zs, b.coords, b.zs, **kw),
        ),
        "kernel_hessian_matvec": lambda: (
            g(*a.full, *b.full, aF_t, **kw),
            c(a.coords, a.zs, b.coords, b.zs, aF, **kw),
        ),
        "kernel_hessian_symm": lambda: (g(*a.full, **kw), c(a.coords, a.zs, **kw)),
        "kernel_hessian_symm_rfp": lambda: (g(*a.full, **kw), c(a.coords, a.zs, **kw)),
        "kernel_full": lambda: (
            g(*a.full, *b.full, **kw),
            c(a.coords, a.zs, b.coords, b.zs, **kw),
        ),
        "kernel_full_symm": lambda: (g(*a.full, **kw), c(a.coords, a.zs, **kw)),
        "kernel_full_symm_rfp": lambda: (g(*a.full, **kw), c(a.coords, a.zs, **kw)),
        "kernel_full_matvec": lambda: (
            g(*a.full, *b.full, aE_t, aF_t, **kw),
            c(a.coords, a.zs, b.coords, b.zs, aE, aF, **kw),
        ),
    }
    return calls[fn]()


def _assert_close(gpu: Any, cpu: Any, rtol: float, atol_rel: float) -> None:
    if not isinstance(gpu, tuple):
        gpu, cpu = (gpu,), (cpu,)
    for g, c in zip(gpu, cpu, strict=True):
        ref = np.asarray(c, dtype=np.float64)
        got = g.cpu().numpy().astype(np.float64).reshape(ref.shape)
        scale = max(float(np.abs(ref).max()), 1e-30)
        np.testing.assert_allclose(got, ref, rtol=rtol, atol=atol_rel * scale)


FUNCTIONS = [n for n in cuda_kernel.__all__ if n != "DEFAULT_PARAMS"]


@pytest.mark.parametrize("config", list(CONFIGS))
@pytest.mark.parametrize("fn", FUNCTIONS)
def test_matches_cpu(fn: str, config: str) -> None:
    gpu, cpu = _call(fn, torch.float64, CONFIGS[config])
    _assert_close(gpu, cpu, rtol=1e-9, atol_rel=1e-11)


@pytest.mark.parametrize(
    "fn", ["kernel", "kernel_matvec", "kernel_jacobian", "kernel_hessian", "kernel_full_matvec"]
)
def test_fp32_matches_cpu(fn: str) -> None:
    gpu, cpu = _call(fn, torch.float32, ATM)
    _assert_close(gpu, cpu, rtol=2e-4, atol_rel=1e-4)


def test_symm_rfp_odd_even_nm() -> None:
    """The RFP layout differs for even and odd n; cover both with 3 and 4 molecules."""
    for coords, zs in ((A_COORDS, A_Z), (B_COORDS, B_Z)):
        s = Side(coords, zs)
        dense = cuda_kernel.kernel_symm(*s.rep, sigma=SIGMA, **ATM).cpu().numpy()
        rfp = cuda_kernel.kernel_symm_rfp(*s.rep, sigma=SIGMA, **ATM).cpu().numpy()
        np.testing.assert_allclose(linalg.rfp_to_full(rfp, s.nm), dense, rtol=1e-12, atol=1e-14)


def test_jacobian_fourier_order_cache_invalidation() -> None:
    """Regression: the Jacobian workspace was keyed on X only, so fo=1 -> 2 with the same
    train tensors reused a stale Fourier cache (illegal memory access)."""
    q, b = Side([WATER], [WATER_Z]), Side(B_COORDS, B_Z)  # nm2 > nm1 arms the train cache
    for fo in (1, 2, 1, 2):
        kp: dict[str, Any] = {**ATM, "fourier_order": fo}
        J = cuda_kernel.kernel_jacobian(*q.full, *b.rep, sigma=SIGMA, **kp).cpu().numpy()
        J_cpu = cpu_kernel.kernel_jacobian([WATER], [WATER_Z], *b.rep_np, sigma=SIGMA, **kp)
        np.testing.assert_allclose(J, J_cpu, rtol=1e-9, atol=1e-11)


def test_hessian_fourier_order_cache_invalidation() -> None:
    """fo=1 -> 2 with the same train tensors must rebuild the Hessian Fourier caches."""
    q, b = Side([WATER], [WATER_Z]), Side(B_COORDS, B_Z)
    for fo in (1, 2, 1, 2):
        kp: dict[str, Any] = {**CONFIGS["plain"], "fourier_order": fo}
        H = cuda_kernel.kernel_hessian(*q.full, *b.full, sigma=SIGMA, **kp).cpu().numpy()
        H_cpu = cpu_kernel.kernel_hessian([WATER], [WATER_Z], B_COORDS, B_Z, sigma=SIGMA, **kp)
        np.testing.assert_allclose(H, H_cpu, rtol=1e-9, atol=1e-11)


def test_jacobian_inplace_geometry_cache_invalidation() -> None:
    """In-place X edits in a non-edge molecule must miss the train-side cache.

    Sparse edge-word fingerprints missed molecule 2 of a large padded batch; a full-buffer
    checksum must invalidate when that molecule's geometry changes.
    """
    n_train = 100
    q = Side([WATER], [WATER_Z], max_size=4)
    b = Side([WATER.copy() for _ in range(n_train)], [WATER_Z] * n_train, max_size=4)
    # Keep the same N/NN tensors across calls so a broken fingerprint cannot hide behind a
    # fresh allocation address (those pointers are part of the cache key).
    J0 = cuda_kernel.kernel_jacobian(*q.full, *b.rep, sigma=SIGMA, **ATM).cpu().numpy()

    mutated = [WATER.copy() for _ in range(n_train)]
    mutated[2][0, 0] += 0.15  # outside the old 32-sample edge lattice
    x_mut, _, _ = repr_mod.generate(mutated, b.zs, max_size=4, cut_distance=BASE["cut_distance"])
    b.x.copy_(_cu(x_mut, np.float64))

    J1 = cuda_kernel.kernel_jacobian(*q.full, *b.rep, sigma=SIGMA, **ATM).cpu().numpy()
    assert not np.allclose(J0, J1, rtol=1e-12, atol=1e-12)
    J1_cpu = cpu_kernel.kernel_jacobian(
        [WATER], [WATER_Z], x_mut, b.n_np, b.nn_np, sigma=SIGMA, **ATM
    )
    np.testing.assert_allclose(J1, J1_cpu, rtol=1e-9, atol=1e-11)


def _dense_full_matvec(a: Side, b: Side, aE: torch.Tensor, aF: torch.Tensor, kp: dict) -> Any:
    k = cuda_kernel.kernel_full(*a.full, *b.full, sigma=SIGMA, **kp)
    y = k @ torch.cat([aE, aF])
    return y[: a.nm], y[a.nm :]


def test_full_matvec_fused_alchemy_cache_invalidation() -> None:
    """Repeated fused calls on the same train set while toggling alchemy and its widths."""
    a, b = Side(A_COORDS[1:], A_Z[1:]), Side(B_COORDS, B_Z)
    aE, aF = (_cu(v, np.float64) for v in b.alphas(seed=4))
    for alch in (ALCH, {}, ALCH_ODD, ALCH, {}, ALCH):
        kp = {**BASE, "fourier_order": 1, "use_atm": True, **alch}
        e, f = cuda_kernel.kernel_full_matvec(*a.full, *b.full, aE, aF, sigma=SIGMA, **kp)
        e_ref, f_ref = _dense_full_matvec(a, b, aE, aF, kp)
        torch.testing.assert_close(e, e_ref, rtol=0, atol=1e-9)
        torch.testing.assert_close(f, f_ref, rtol=0, atol=1e-9)


def test_full_matvec_fused_equals_unfused() -> None:
    """The fused path (nm_train > nm_query) and the unfused one (query padded with copies so
    nm_query >= nm_train) give the same rows; ``compute_energy=False`` leaves F unchanged."""
    kp = {**BASE, "fourier_order": 1, "use_atm": True, **ALCH}
    b = Side(B_COORDS, B_Z)
    q, q_pad = Side([WATER2], [WATER_Z]), Side([WATER2] * 4, [WATER_Z] * 4)
    assert q.nm < b.nm <= q_pad.nm
    aE, aF = (_cu(v, np.float64) for v in b.alphas(seed=2))
    e_f, f_f = cuda_kernel.kernel_full_matvec(*q.full, *b.full, aE, aF, sigma=SIGMA, **kp)
    e_u, f_u = cuda_kernel.kernel_full_matvec(*q_pad.full, *b.full, aE, aF, sigma=SIGMA, **kp)
    torch.testing.assert_close(e_f, e_u[:1], rtol=0, atol=1e-9)
    torch.testing.assert_close(f_f, f_u[: q.D], rtol=0, atol=1e-9)
    _, f_no_e = cuda_kernel.kernel_full_matvec(
        *q.full, *b.full, aE, aF, sigma=SIGMA, compute_energy=False, **kp
    )
    torch.testing.assert_close(f_no_e, f_f, rtol=0, atol=1e-9)
