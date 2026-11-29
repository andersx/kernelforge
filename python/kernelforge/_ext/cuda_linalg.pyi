"""CUDA least-squares solvers (private; use kernelforge.cuda.linalg)."""

import torch

def solve_gels(
    A: torch.Tensor, y: torch.Tensor, *, col_major: bool = False, variant: str = "SS"
) -> torch.Tensor:
    """Solve min_w ||A @ w - y||_2 via cusolverDn<variant>gels IRS (GPU, FP32 output).
    A is (m, n) float32 torch.Tensor, y is (m,) float32 torch.Tensor, m >= n.
    If col_major=True, A is (n, m) col-major (avoids internal transpose).
    variant selects the internal precision used by the IRS solver:
      'SS' — single/single (default)
      'SH' — single/half
      'SB' — single/bfloat16
      'SX' — single/tensorfloat32
    All variants produce float32 output.
    No rcond truncation — use solve_svd for rank-deficient systems.
    Returns w: (n,) float32 CPU tensor.
    """

def solve_qr(A: torch.Tensor, y: torch.Tensor, *, col_major: bool = False) -> torch.Tensor:
    """Solve min_w ||A @ w - y||_2 via QR (GPU, FP32).
    A is (m, n) float32 torch.Tensor, y is (m,) float32 torch.Tensor, m >= n.
    If col_major=True, A is (n, m) col-major (avoids internal transpose).
    Returns w: (n,) float32 CPU tensor.
    """

def solve_svd(
    A: torch.Tensor, y: torch.Tensor, *, rcond: float = 0.0, col_major: bool = False
) -> torch.Tensor:
    """Solve min_w ||A @ w - y||_2 via truncated SVD (GPU, FP32).
    A is (m, n) float32 torch.Tensor, y is (m,) float32 torch.Tensor.
    If col_major=True, A is (n, m) col-major (avoids internal transpose).
    rcond: singular values < rcond * S_max are treated as zero.
    rcond <= 0 uses machine-epsilon heuristic (numpy default).
    Returns w: (n,) float32 CPU tensor.
    """

def solve_svdr(
    A: torch.Tensor,
    y: torch.Tensor,
    *,
    rcond: float = 0.0,
    k: int,
    p: int = 10,
    niters: int = 2,
    col_major: bool = False,
) -> torch.Tensor:
    """Solve min_w ||A @ w - y||_2 via randomized truncated SVD (GPU, FP32).
    A is (m, n) float32 torch.Tensor, y is (m,) float32 torch.Tensor, m >= n.
    If col_major=True, A is (n, m) col-major (avoids internal transpose).
    k: target rank (1 <= k <= n); only the top-k singular triplets are computed.
    p: oversampling parameter (k+p <= n); default 10.
    niters: power iterations for accuracy; default 2.
    rcond: singular values < rcond * S_max are treated as zero.
    rcond <= 0 uses machine-epsilon heuristic.
    Returns w: (n,) float32 CPU tensor.
    """
