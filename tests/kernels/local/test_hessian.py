"""Tests for the local (FCHL19) hessian kernels.

- kernel_hessian: finite differences of the scalar kernel under a linearized feature model
- kernel_hessian_symm: lower triangle of kernel_hessian(x, x)
- kernel_hessian_symm_rfp: unpacks to kernel_hessian_symm
"""

import numpy as np
import pytest
from numpy.typing import NDArray

from kernelforge import linalg
from kernelforge.kernels import local as fchl
from tests._fd import fd_mixed

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_hessian_dataset(
    nm: int,
    max_atoms: int,
    rep_size: int,
    n_species: int,
    seed: int,
) -> tuple:
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(nm, max_atoms, rep_size)).astype(np.float64)
    dx = rng.normal(size=(nm, max_atoms, rep_size, 3 * max_atoms)).astype(np.float64)
    q = rng.integers(0, n_species, size=(nm, max_atoms)).astype(np.int32)
    n = rng.integers(1, max_atoms + 1, size=(nm,)).astype(np.int32)
    return x, dx, q, n


def _naq(n: NDArray[np.int32], max_atoms: int) -> int:
    return int(3 * np.sum(np.clip(n, 0, max_atoms)))


def _displaced(x: NDArray[np.float64], dx: NDArray[np.float64], n: NDArray[np.int32], r):
    """Linearized features x[a, i] + dx[a, i, :, :3 n_a] @ r_a for displacements r (naq,)."""
    out = x.copy()
    off = 0
    for a in range(x.shape[0]):
        k = 3 * int(n[a])
        out[a, : n[a]] += np.einsum("irt,t->ir", dx[a, : n[a], :, :k], r[off : off + k])
        off += k
    return out


# ---------------------------------------------------------------------------
# Tests: kernel_hessian / kernel_hessian_symm
# ---------------------------------------------------------------------------


def test_hessian_matches_finite_differences() -> None:
    """kernel_hessian == d^2 sum(K) / (dR1 dR2) of the scalar kernel (padded molecules)."""
    rng = np.random.default_rng(5)
    max_atoms, rep_size, sigma = 3, 4, 1.5
    x1 = rng.normal(size=(1, max_atoms, rep_size))
    dx1 = rng.normal(size=(1, max_atoms, rep_size, 3 * max_atoms))
    x2 = rng.normal(size=(2, max_atoms, rep_size))
    dx2 = rng.normal(size=(2, max_atoms, rep_size, 3 * max_atoms))
    q1 = np.array([[1, 2, 1]], dtype=np.int32)
    q2 = np.array([[1, 1, 2], [2, 1, 9]], dtype=np.int32)
    n1 = np.array([3], dtype=np.int32)
    n2 = np.array([2, 3], dtype=np.int32)  # first molecule padded

    H = fchl.kernel_hessian(x1, dx1, q1, n1, x2, dx2, q2, n2, sigma=sigma)

    def k_sum(r1, r2):
        return fchl.kernel(
            _displaced(x1, dx1, n1, r1), q1, n1, _displaced(x2, dx2, n2, r2), q2, n2, sigma=sigma
        ).sum()

    H_fd = fd_mixed(k_sum, np.zeros(_naq(n1, max_atoms)), np.zeros(_naq(n2, max_atoms)), 1e-3)

    assert H.shape == H_fd.shape
    np.testing.assert_allclose(H, H_fd, rtol=1e-5, atol=1e-7)


def test_hessian_symm_matches_hessian() -> None:
    """kernel_hessian_symm fills the lower triangle of kernel_hessian(x, x)."""
    max_atoms, sigma = 4, 1.5
    x, dx, q, n = _make_hessian_dataset(4, max_atoms, 6, 3, 11)
    naq = _naq(n, max_atoms)

    H_symm = fchl.kernel_hessian_symm(x, dx, q, n, sigma=sigma)
    H = fchl.kernel_hessian(x, dx, q, n, x, dx, q, n, sigma=sigma)

    rows, cols = np.tril_indices(naq)
    np.testing.assert_allclose(H_symm[rows, cols], H[rows, cols], rtol=1e-10, atol=1e-10)


# ---------------------------------------------------------------------------
# Tests: kernel_hessian_symm_rfp
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("nm", [1, 3, 5])
def test_hessian_symm_rfp_matches_hessian_symm(nm: int) -> None:
    """Unpacking the RFP array reproduces the lower triangle of hessian_symm."""
    max_atoms, sigma = 5, 0.9
    x, dx, q, n = _make_hessian_dataset(nm, max_atoms, 8, 3, nm * 13)
    naq = _naq(n, max_atoms)

    H_symm = fchl.kernel_hessian_symm(x, dx, q, n, sigma=sigma)
    arf = fchl.kernel_hessian_symm_rfp(x, dx, q, n, sigma=sigma)

    assert arf.shape == (naq * (naq + 1) // 2,)
    rows, cols = np.tril_indices(naq)
    np.testing.assert_allclose(
        linalg.rfp_to_full(arf, naq)[rows, cols], H_symm[rows, cols], rtol=1e-10, atol=1e-10
    )


def test_hessian_symm_rfp_no_cross_molecule_matches() -> None:
    """With disjoint labels across molecules the off-diagonal blocks are zero and the
    diagonal blocks equal the single-molecule results."""
    max_atoms, rep_size = 4, 5
    rng = np.random.default_rng(7)
    nm = 2
    x = rng.normal(size=(nm, max_atoms, rep_size))
    dx = rng.normal(size=(nm, max_atoms, rep_size, 3 * max_atoms))
    n = np.full((nm,), max_atoms, dtype=np.int32)
    q = np.arange(nm * max_atoms, dtype=np.int32).reshape(nm, max_atoms)
    sigma = 1.0

    arf_full = fchl.kernel_hessian_symm_rfp(x, dx, q, n, sigma=sigma)
    arf_m0 = fchl.kernel_hessian_symm_rfp(x[0:1], dx[0:1], q[0:1], n[0:1], sigma=sigma)
    arf_m1 = fchl.kernel_hessian_symm_rfp(x[1:2], dx[1:2], q[1:2], n[1:2], sigma=sigma)

    naq0 = 3 * int(n[0])
    naq = naq0 + 3 * int(n[1])
    H_full = linalg.rfp_to_full(arf_full, naq)

    np.testing.assert_allclose(H_full[naq0:, :naq0], 0.0, atol=1e-14)
    np.testing.assert_allclose(
        H_full[:naq0, :naq0], linalg.rfp_to_full(arf_m0, naq0), rtol=1e-10, atol=1e-10
    )
    np.testing.assert_allclose(
        H_full[naq0:, naq0:], linalg.rfp_to_full(arf_m1, naq - naq0), rtol=1e-10, atol=1e-10
    )
