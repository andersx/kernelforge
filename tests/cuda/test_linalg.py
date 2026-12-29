"""CUDA least-squares solvers (cuSOLVER) and RFP Cholesky (cuRFP) against NumPy / CPU."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from kernelforge import linalg
from kernelforge.cuda import linalg as cuda_linalg


def _lstsq(Z: np.ndarray, y: np.ndarray, rcond: float | None = None) -> np.ndarray:
    return np.linalg.lstsq(Z.astype(np.float64), y.astype(np.float64), rcond=rcond)[0]


def _problem(m: int, n: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    return rng.standard_normal((m, n)).astype(np.float32), rng.standard_normal(m).astype(np.float32)


def _low_rank(m: int, n: int, r: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    Z = rng.standard_normal((m, r)) @ rng.standard_normal((r, n))
    return Z.astype(np.float32), rng.standard_normal(m).astype(np.float32)


SOLVERS = {
    "svd": lambda Z, y: cuda_linalg.solve_svd(Z, y, rcond=0.0),
    "qr": cuda_linalg.solve_qr,
    "gels": cuda_linalg.solve_gels,
}


@pytest.mark.parametrize("device", ["cpu", "cuda"])
@pytest.mark.parametrize("solver", list(SOLVERS))
def test_solver_matches_numpy(solver: str, device: str) -> None:
    """Full-rank overdetermined system; host and device tensor inputs."""
    Z, y = _problem(500, 100, seed=42)
    w = SOLVERS[solver](torch.from_numpy(Z).to(device), torch.from_numpy(y).to(device))
    np.testing.assert_allclose(w.cpu().numpy(), _lstsq(Z, y), rtol=1e-3, atol=1e-4)


def test_svd_rank_deficient_rcond() -> None:
    Z, y = _low_rank(300, 100, 20, seed=13)
    w = cuda_linalg.solve_svd(torch.from_numpy(Z), torch.from_numpy(y), rcond=1e-3)
    np.testing.assert_allclose(w.numpy(), _lstsq(Z, y, rcond=1e-3), rtol=1e-2, atol=1e-3)


@pytest.mark.parametrize("solver", ["gels", "svdr"])
def test_col_major_matches_row_major(solver: str) -> None:
    """``col_major=True`` takes Z as its (n, m) transpose and must give the same weights."""
    Z, y = _problem(300, 60, seed=31)
    kw = {"rcond": 0.0, "k": 40, "p": 10, "niters": 2} if solver == "svdr" else {}
    fn = getattr(cuda_linalg, f"solve_{solver}")
    w_row = fn(torch.from_numpy(Z), torch.from_numpy(y), col_major=False, **kw)
    w_col = fn(torch.from_numpy(Z.T.copy()), torch.from_numpy(y), col_major=True, **kw)
    np.testing.assert_allclose(w_col.numpy(), w_row.numpy(), rtol=1e-4, atol=1e-5)


def test_svdr_low_rank_exact_recovery() -> None:
    """Rank-15 matrix: k=30 (+ p=10 oversampling) recovers the truncated-SVD solution."""
    Z, y = _low_rank(500, 100, 15, seed=42)
    w = cuda_linalg.solve_svdr(
        torch.from_numpy(Z), torch.from_numpy(y), rcond=1e-3, k=30, p=10, niters=2
    )
    np.testing.assert_allclose(w.numpy(), _lstsq(Z, y, rcond=1e-3), rtol=5e-2, atol=1e-2)


def test_svdr_residual_competitive() -> None:
    Z, y = _problem(500, 80, seed=7)
    w = cuda_linalg.solve_svdr(
        torch.from_numpy(Z), torch.from_numpy(y), rcond=0.0, k=60, p=10, niters=2
    ).numpy()
    residual_ref = np.linalg.norm(Z @ _lstsq(Z, y) - y)
    assert np.linalg.norm(Z @ w - y) < residual_ref * 1.05 + 0.1


def test_svdr_invalid_k() -> None:
    Z, y = (torch.from_numpy(a) for a in _problem(200, 50, seed=0))
    with pytest.raises(Exception):
        cuda_linalg.solve_svdr(Z, y, rcond=0.0, k=51, p=0, niters=0)  # k > n
    with pytest.raises(Exception):
        cuda_linalg.solve_svdr(Z, y, rcond=0.0, k=45, p=10, niters=0)  # k + p > n


def _spd(n: int, seed: int = 0) -> np.ndarray:
    A = np.random.default_rng(seed).standard_normal((n, n))
    return A @ A.T + n * np.eye(n)


@pytest.mark.parametrize("dtype", [np.float32, np.float64], ids=["fp32", "fp64"])
@pytest.mark.parametrize("uplo", ["L", "U"])
@pytest.mark.parametrize("n", [7, 8])  # the RFP layout differs for odd and even n
def test_rfp_potrf_potrs_matches_numpy(n: int, uplo: str, dtype: type) -> None:
    """Pack with the same LAPACK ``uplo`` flag used to factor; solve a 2-column RHS
    (``nrhs > 1`` must respect the column-major layout)."""
    K = _spd(n)
    B = np.random.default_rng(11).standard_normal((n, 2))
    ref = np.linalg.solve(K + 1e-3 * np.eye(n), B)

    K_cuda = torch.from_numpy(linalg.full_to_rfp(K, uplo=uplo).astype(dtype)).cuda()
    rhs = torch.from_numpy(B.astype(dtype)).cuda().contiguous()
    assert cuda_linalg.rfp_potrf(K_cuda, n, l2=1e-3, uplo=uplo) == 0
    cuda_linalg.rfp_potrs(K_cuda, rhs, uplo=uplo)
    tol = 3e-3 if dtype == np.float32 else 1e-10
    np.testing.assert_allclose(rhs.cpu().numpy(), ref, rtol=tol, atol=tol)


def test_rfp_potrf_fp64_matches_cpu_cho_solve_rfp() -> None:
    n, l2 = 64, 1e-6
    K_rfp = linalg.full_to_rfp(_spd(n))
    y = np.arange(1, n + 1, dtype=np.float64)
    ref = linalg.solve_cholesky_rfp(K_rfp.copy(), y, l2=l2)

    K_cuda = torch.from_numpy(np.ascontiguousarray(K_rfp)).cuda()
    rhs = torch.from_numpy(y.copy()).cuda().unsqueeze(-1).contiguous()
    assert cuda_linalg.rfp_potrf(K_cuda, n, l2=l2, uplo="U") == 0
    cuda_linalg.rfp_potrs(K_cuda, rhs, uplo="U")
    np.testing.assert_allclose(rhs.squeeze(-1).cpu().numpy(), ref, rtol=1e-12, atol=1e-12)


# ---------------------------------------------------------------------------
# Ozaki-II emulated FP64 RFP Cholesky & triangular solve
# ---------------------------------------------------------------------------


def _spd_cuda_f64(n: int, seed: int = 0) -> torch.Tensor:
    g = torch.Generator(device="cuda").manual_seed(seed)
    A = torch.randn(n, n, generator=g, dtype=torch.float64, device="cuda")
    return A @ A.T / n + torch.eye(n, dtype=torch.float64, device="cuda")


def _pack_rfp_f64(S: torch.Tensor, uplo: str = "U") -> torch.Tensor:
    K_rfp = linalg.full_to_rfp(S.cpu().numpy(), uplo=uplo)
    return torch.from_numpy(np.ascontiguousarray(K_rfp, dtype=np.float64)).cuda()


def test_oz_version_and_validation() -> None:
    ver = cuda_linalg.cublas_version()
    assert isinstance(ver, tuple)
    assert len(ver) == 3
    assert all(isinstance(v, int) for v in ver)
    assert isinstance(cuda_linalg.oz_available(), bool)

    K32 = torch.ones(6, dtype=torch.float32, device="cuda")
    B32 = torch.ones(3, 1, dtype=torch.float32, device="cuda")
    assert cuda_linalg.rfp_potrf(K32.clone(), 3, l2=1.0, ozaki="auto") == 0

    with pytest.raises(ValueError, match="float64"):
        cuda_linalg.rfp_potrf(K32, 3, ozaki=True)
    with pytest.raises(ValueError, match="float64"):
        cuda_linalg.rfp_potrf_oz(K32, 3)
    with pytest.raises(ValueError, match="float64"):
        cuda_linalg.rfp_potrs(K32, B32, ozaki=True)
    with pytest.raises(ValueError, match="float64"):
        cuda_linalg.rfp_potrs_oz(K32, B32)

    K64 = torch.ones(6, dtype=torch.float64, device="cuda")
    with pytest.raises(ValueError, match="ozaki"):
        cuda_linalg.rfp_potrf(K64, 3, ozaki="invalid")
    with pytest.raises(ValueError, match="mantissa_bits"):
        cuda_linalg.rfp_potrf(K64, 3, mantissa_bits=-1)
    with pytest.raises(ValueError, match="workspace_bytes"):
        cuda_linalg.rfp_potrf(K64, 3, workspace_bytes=-1)
    with pytest.raises(ValueError, match="bits"):
        cuda_linalg.set_oz_mantissa_bits(-1)


@pytest.mark.parametrize("mantissa_bits", [None, 55], ids=["auto_bits", "55bits"])
@pytest.mark.parametrize("uplo", ["U", "L"])
@pytest.mark.parametrize("n", [7, 8, 1100, 1501])
def test_rfp_potrf_oz_and_potrs_oz_matches_native(
    n: int, uplo: str, mantissa_bits: int | None
) -> None:
    if not cuda_linalg.oz_available():
        pytest.skip(f"Ozaki-II requires cuBLAS >= 13.7 (loaded {cuda_linalg.cublas_version()})")

    l2 = 1e-4
    S = _spd_cuda_f64(n, seed=42)
    K_rfp = _pack_rfp_f64(S, uplo=uplo)

    ref_L = K_rfp.clone()
    assert cuda_linalg.rfp_potrf(ref_L, n, l2=l2, uplo=uplo, ozaki=False) == 0

    oz_L = K_rfp.clone()
    assert cuda_linalg.rfp_potrf_oz(oz_L, n, l2=l2, uplo=uplo, mantissa_bits=mantissa_bits) == 0
    torch.testing.assert_close(oz_L, ref_L, rtol=1e-10, atol=1e-10)

    S_reg = S + l2 * torch.eye(n, dtype=torch.float64, device="cuda")
    g = torch.Generator(device="cuda").manual_seed(7)
    for nrhs, min_rhs in [(1, None), (2, 0), (200, None)]:
        B = torch.randn(n, nrhs, generator=g, dtype=torch.float64, device="cuda")
        X = B.clone()
        cuda_linalg.rfp_potrs_oz(oz_L, X, uplo=uplo, min_rhs=min_rhs, mantissa_bits=mantissa_bits)
        resid = (S_reg @ X - B).abs().max().item()
        scale = max(1.0, B.abs().max().item())
        assert resid <= 1e-10 * scale


def test_rfp_potrf_auto_dispatch_matches_native() -> None:
    if not cuda_linalg.oz_available():
        pytest.skip(f"Ozaki-II requires cuBLAS >= 13.7 (loaded {cuda_linalg.cublas_version()})")

    n, l2 = 1100, 1e-5
    S = _spd_cuda_f64(n, seed=19)
    K_rfp = _pack_rfp_f64(S, uplo="U")
    K_auto = K_rfp.clone()
    K_native = K_rfp.clone()

    assert cuda_linalg.rfp_potrf(K_auto, n, l2=l2, uplo="U", ozaki="auto") == 0
    assert cuda_linalg.rfp_potrf(K_native, n, l2=l2, uplo="U", ozaki=False) == 0
    torch.testing.assert_close(K_auto, K_native, rtol=1e-10, atol=1e-10)

    g = torch.Generator(device="cuda").manual_seed(23)
    B = torch.randn(n, 160, generator=g, dtype=torch.float64, device="cuda")
    X_auto = B.clone()
    X_native = B.clone()
    cuda_linalg.rfp_potrs(K_auto, X_auto, uplo="U", ozaki="auto")
    cuda_linalg.rfp_potrs(K_native, X_native, uplo="U", ozaki=False)
    torch.testing.assert_close(X_auto, X_native, rtol=1e-10, atol=1e-10)


def test_rfp_potrf_oz_not_positive_definite() -> None:
    if not cuda_linalg.oz_available():
        pytest.skip(f"Ozaki-II requires cuBLAS >= 13.7 (loaded {cuda_linalg.cublas_version()})")

    n = 1100
    S = _spd_cuda_f64(n, seed=5)
    S[700, 700] = -1.0
    K_rfp = _pack_rfp_f64(S, uplo="U")

    assert cuda_linalg.rfp_potrf_oz(K_rfp.clone(), n, uplo="U") == 701
    assert cuda_linalg.rfp_potrf(K_rfp.clone(), n, uplo="U", ozaki=False) == 701


def test_oz_handle_controls_and_torch_cache_eviction() -> None:
    if not cuda_linalg.oz_available():
        pytest.skip(f"Ozaki-II requires cuBLAS >= 13.7 (loaded {cuda_linalg.cublas_version()})")

    prev = cuda_linalg.get_oz_mantissa_bits()
    try:
        cuda_linalg.set_oz_mantissa_bits(55)
        assert cuda_linalg.get_oz_mantissa_bits() == 55
        cuda_linalg.set_oz_mantissa_bits(0)
        assert cuda_linalg.get_oz_mantissa_bits() == 0
    finally:
        cuda_linalg.set_oz_mantissa_bits(prev)

    # Free cached Ozaki memory, occupy VRAM via PyTorch, allocate the matrix in a
    # separate small segment, verify OOM while pad is held, then release pad back
    # to PyTorch's cache and verify rfp_potrf_oz reclaims it instead of OOMing.
    cuda_linalg.release_oz_cache()
    torch.cuda.empty_cache()
    free_bytes = torch.cuda.mem_get_info()[0]
    pad = torch.empty(max(free_bytes - (700 << 20), 0), dtype=torch.uint8, device="cuda")

    n = 1200
    S = _spd_cuda_f64(n, seed=9)
    K_rfp = _pack_rfp_f64(S, uplo="U")
    with pytest.raises(RuntimeError, match="not enough free GPU memory"):
        cuda_linalg.rfp_potrf_oz(K_rfp.clone(), n, uplo="U")

    del pad  # now reserved in PyTorch's caching allocator, not free to CUDA driver
    assert cuda_linalg.rfp_potrf_oz(K_rfp, n, uplo="U") == 0
    cuda_linalg.release_oz_cache()
