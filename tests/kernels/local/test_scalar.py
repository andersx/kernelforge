"""Tests for local scalar kernels: kernel, kernel_symm, kernel_symm_rfp.

The reference implementation is a naive Python loop over all atom pairs,
which is easy to verify by inspection.
"""

import numpy as np
import pytest
from numpy.typing import NDArray

from kernelforge.kernels import local as lk

# ---------------------------------------------------------------------------
# Reference (naive) implementations
# ---------------------------------------------------------------------------


def _ref_kernel_gaussian(
    x1: NDArray[np.float64],
    x2: NDArray[np.float64],
    q1: NDArray[np.int32],
    q2: NDArray[np.int32],
    n1: NDArray[np.int32],
    n2: NDArray[np.int32],
    sigma: float,
) -> NDArray[np.float64]:
    """Pure-Python reference: K[a,b] = sum_{j1,j2: q1[a,j1]==q2[b,j2]}
    exp(-||x1[a,j1]-x2[b,j2]||^2 / (2*sigma^2))"""
    nm1, max_atoms1, _rep = x1.shape
    nm2, max_atoms2, _ = x2.shape
    inv_2sigma2 = -1.0 / (2.0 * sigma * sigma)

    K = np.zeros((nm1, nm2), dtype=np.float64)
    for a in range(nm1):
        na = int(np.clip(n1[a], 0, max_atoms1))
        for b in range(nm2):
            nb = int(np.clip(n2[b], 0, max_atoms2))
            kab = 0.0
            for j1 in range(na):
                for j2 in range(nb):
                    if q1[a, j1] != q2[b, j2]:
                        continue
                    d = x1[a, j1, :] - x2[b, j2, :]
                    kab += float(np.exp(np.dot(d, d) * inv_2sigma2))
            K[a, b] = kab
    return K


def _ref_kernel_gaussian_symm(
    x: NDArray[np.float64],
    q: NDArray[np.int32],
    n: NDArray[np.int32],
    sigma: float,
) -> NDArray[np.float64]:
    """Symmetric variant: K[a,b] = K[b,a] via the same formula."""
    K_full = _ref_kernel_gaussian(x, x, q, q, n, n, sigma)
    # By construction K_full should already be symmetric; return it
    return K_full


def _ref_kernel_gaussian_symm_rfp(
    x: NDArray[np.float64],
    q: NDArray[np.int32],
    n: NDArray[np.int32],
    sigma: float,
) -> NDArray[np.float64]:
    """Pack upper triangle of the symmetric kernel into RFP format.
    TRANSR='N', UPLO='U': matches rfp_index_upper_N in the C++ code."""
    K = _ref_kernel_gaussian_symm(x, q, n, sigma)
    nm = K.shape[0]
    nt = nm * (nm + 1) // 2
    arf = np.zeros(nt, dtype=np.float64)

    k = nm // 2
    stride = (nm + 1) if (nm % 2 == 0) else nm

    for i in range(nm):
        for j in range(i, nm):  # upper triangle (i <= j)
            if j >= k:
                idx = (j - k) * stride + i
            else:
                idx = i * stride + (j + k + 1)
            arf[idx] = K[i, j]
    return arf


# ---------------------------------------------------------------------------
# Fixtures / helper data builders
# ---------------------------------------------------------------------------


def _make_dataset(
    nm1: int,
    nm2: int,
    max_atoms: int,
    rep_size: int,
    n_species: int,
    seed: int,
    *,
    n_min: int = 1,
) -> tuple[
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.int32],
    NDArray[np.int32],
    NDArray[np.int32],
    NDArray[np.int32],
]:
    """Return x1, x2, q1, q2, n1, n2 for an asymmetric test."""
    rng = np.random.default_rng(seed)
    species = np.arange(1, n_species + 1, dtype=np.int32)

    x1 = rng.standard_normal((nm1, max_atoms, rep_size))
    x2 = rng.standard_normal((nm2, max_atoms, rep_size))

    n1 = rng.integers(n_min, max_atoms + 1, size=nm1).astype(np.int32)
    n2 = rng.integers(n_min, max_atoms + 1, size=nm2).astype(np.int32)

    q1 = np.zeros((nm1, max_atoms), dtype=np.int32)
    q2 = np.zeros((nm2, max_atoms), dtype=np.int32)
    for a in range(nm1):
        q1[a, : n1[a]] = rng.choice(species, size=n1[a])
    for b in range(nm2):
        q2[b, : n2[b]] = rng.choice(species, size=n2[b])

    return (
        x1.astype(np.float64),
        x2.astype(np.float64),
        q1,
        q2,
        n1,
        n2,
    )


def _make_symm_dataset(
    nm: int,
    max_atoms: int,
    rep_size: int,
    n_species: int,
    seed: int,
    *,
    n_min: int = 1,
) -> tuple[NDArray[np.float64], NDArray[np.int32], NDArray[np.int32]]:
    """Return x, q, n for a symmetric test."""
    x1, _, q1, _, n1, _ = _make_dataset(nm, nm, max_atoms, rep_size, n_species, seed, n_min=n_min)
    return x1, q1, n1


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(("nm1", "nm2"), [(4, 5), (1, 1)])
def test_kernel_matches_reference(nm1: int, nm2: int) -> None:
    """kernel matches the naive reference (random species, padded molecules)."""
    max_atoms, rep_size, n_species = 6, 8, 3
    sigma = 2.5
    x1, x2, q1, q2, n1, n2 = _make_dataset(nm1, nm2, max_atoms, rep_size, n_species, 0)

    K = lk.kernel(x1, q1, n1, x2, q2, n2, sigma=sigma)

    assert K.shape == (nm1, nm2)
    np.testing.assert_allclose(
        K, _ref_kernel_gaussian(x1, x2, q1, q2, n1, n2, sigma), rtol=1e-12, atol=1e-13
    )


def test_kernel_zero_if_no_shared_species() -> None:
    """If the two sets have completely disjoint species, K must be zero."""
    nm = 3
    max_atoms, rep_size = 4, 6
    rng = np.random.default_rng(123)
    x1 = rng.standard_normal((nm, max_atoms, rep_size))
    x2 = rng.standard_normal((nm, max_atoms, rep_size))
    n1 = np.array([3, 2, 4], dtype=np.int32)
    n2 = np.array([4, 3, 2], dtype=np.int32)
    q1 = np.ones((nm, max_atoms), dtype=np.int32)
    q2 = np.full((nm, max_atoms), 5, dtype=np.int32)

    K = lk.kernel(x1, q1, n1, x2, q2, n2, sigma=1.0)

    np.testing.assert_array_equal(K, 0.0)


def test_kernel_symm_matches_reference() -> None:
    nm = 5
    sigma = 1.8
    x, q, n = _make_symm_dataset(nm, 6, 8, 3, 0)

    K = lk.kernel_symm(x, q, n, sigma=sigma)

    assert K.shape == (nm, nm)
    np.testing.assert_allclose(
        K, _ref_kernel_gaussian(x, x, q, q, n, n, sigma), rtol=1e-12, atol=1e-13
    )


@pytest.mark.parametrize("nm", [1, 6, 7])  # single molecule, even and odd RFP layouts
def test_kernel_symm_rfp_matches_reference(nm: int) -> None:
    """kernel_symm_rfp matches the reference packed upper triangle."""
    sigma = 1.5
    x, q, n = _make_symm_dataset(nm, 5, 7, 3, 13)

    arf = lk.kernel_symm_rfp(x, q, n, sigma=sigma)

    assert arf.shape == (nm * (nm + 1) // 2,)
    np.testing.assert_allclose(
        arf, _ref_kernel_gaussian_symm_rfp(x, q, n, sigma), rtol=1e-12, atol=1e-13
    )
