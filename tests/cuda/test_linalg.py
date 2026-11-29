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
