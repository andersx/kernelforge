import numpy as np
import pytest
from numpy.typing import NDArray

from kernelforge.kernels import global_ as _kernels


def ref_block(
    x1: NDArray[np.float64],
    J1: NDArray[np.float64],
    x2: NDArray[np.float64],
    J2: NDArray[np.float64],
    sigma: float,
) -> NDArray[np.float64]:
    """
    Reference NumPy implementation for one (a,b) block:
    H = (k/s^2) * J1 J2^T - (k/s^4) * (J1 d) (J2 d)^T
    with d = x1 - x2, k = exp(-||d||^2/(2 s^2))
    Shapes: x1(M,), J1(D1,M), x2(M,), J2(D2,M)
    Returns: (D1,D2)
    """
    s2 = sigma * sigma
    d = x1 - x2
    k = np.exp(-0.5 * (d @ d) / s2)
    term1 = (k / s2) * (J1 @ J2.T)
    v1 = J1 @ d
    v2 = J2 @ d
    term2 = (k / (s2 * s2)) * (np.outer(v1, v2))
    result: NDArray[np.float64] = term1 - term2
    return result


def assemble_ref_full(
    X1: NDArray[np.float64],
    dX1: NDArray[np.float64],
    X2: NDArray[np.float64],
    dX2: NDArray[np.float64],
    sigma: float,
) -> NDArray[np.float64]:
    """
    Assemble full ((N1*D1) x (N2*D2)) Hessian by looping in Python
    and calling the closed-form block above.
    """
    N1, _ = X1.shape
    N2, _ = X2.shape
    D1 = dX1.shape[1]
    D2 = dX2.shape[1]
    H = np.zeros((N1 * D1, N2 * D2), dtype=np.float64)
    for a in range(N1):
        x1 = X1[a]
        J1 = dX1[a]  # (D1,M)
        for b in range(N2):
            x2 = X2[b]
            J2 = dX2[b]  # (D2,M)
            H_block = ref_block(x1, J1, x2, J2, sigma)
            ra = a * D1
            cb = b * D2
            H[ra : ra + D1, cb : cb + D2] = H_block
    return H


@pytest.mark.parametrize(
    ("N1", "N2", "M", "D1", "D2"),
    [
        (2, 3, 5, 4, 3),
        (1, 1, 6, 5, 5),
    ],
)
def test_shapes_and_values(N1: int, N2: int, M: int, D1: int, D2: int) -> None:
    rng = np.random.default_rng(0)
    X1 = rng.normal(size=(N1, M))
    X2 = rng.normal(size=(N2, M))
    dX1 = rng.normal(size=(N1, D1, M))
    dX2 = rng.normal(size=(N2, D2, M))
    sigma = 0.7

    H = _kernels.kernel_hessian(X1, dX1, X2, dX2, sigma=sigma)
    assert H.shape == (N1 * D1, N2 * D2)
    assert np.isfinite(H).all()

    H_ref = assemble_ref_full(X1, dX1, X2, dX2, sigma)
    np.testing.assert_allclose(H, H_ref, rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("tile_B", [2, 7, None])  # partial last tile, tile > N2, auto
def test_various_tile_sizes(tile_B: int | None) -> None:
    rng = np.random.default_rng(1)
    N1, N2, M, D1, D2 = 2, 5, 8, 3, 4
    X1 = rng.normal(size=(N1, M))
    X2 = rng.normal(size=(N2, M))
    dX1 = rng.normal(size=(N1, D1, M))
    dX2 = rng.normal(size=(N2, D2, M))
    sigma = 0.9

    H = _kernels.kernel_hessian(X1, dX1, X2, dX2, sigma=sigma, tile_B=tile_B)

    H_ref = assemble_ref_full(X1, dX1, X2, dX2, sigma)
    np.testing.assert_allclose(H, H_ref, rtol=1e-12, atol=1e-12)


def test_hessian_symm_matches_reference() -> None:
    """kernel_hessian_symm fills the lower triangle of the reference H(X, X)."""
    rng = np.random.default_rng(4)
    N, M, D = 4, 6, 5
    X = rng.normal(size=(N, M))
    dX = rng.normal(size=(N, D, M))
    sigma = 1.3

    H = _kernels.kernel_hessian_symm(X, dX, sigma=sigma)

    rows, cols = np.tril_indices(N * D)
    H_ref = assemble_ref_full(X, dX, X, dX, sigma)
    np.testing.assert_allclose(H[rows, cols], H_ref[rows, cols], rtol=1e-12, atol=1e-12)
