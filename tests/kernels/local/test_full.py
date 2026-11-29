"""Tests for the local (FCHL19) full combined energy+force kernels.

kernel_full sub-blocks must match the standalone scalar / jacobian / jacobian_t / hessian
kernels; kernel_full_symm and kernel_full_symm_rfp must match kernel_full(x, x).
"""

import numpy as np

from kernelforge import linalg
from kernelforge.kernels import local as fchl

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_dataset(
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


def test_full_blocks() -> None:
    """Every block of kernel_full matches the standalone kernel."""
    nm1, nm2 = 3, 4
    max_atoms, rep_size, n_species = 4, 7, 3
    sigma = 1.5
    x1, dx1, q1, n1 = _make_dataset(nm1, max_atoms, rep_size, n_species, 0)
    x2, dx2, q2, n2 = _make_dataset(nm2, max_atoms, rep_size, n_species, 1)
    naq1 = int(3 * np.sum(np.clip(n1, 0, max_atoms)))
    naq2 = int(3 * np.sum(np.clip(n2, 0, max_atoms)))

    K = fchl.kernel_full(x1, dx1, q1, n1, x2, dx2, q2, n2, sigma=sigma)

    assert K.shape == (nm1 + naq1, nm2 + naq2)
    blocks = {
        "scalar": (K[:nm1, :nm2], fchl.kernel(x1, q1, n1, x2, q2, n2, sigma=sigma)),
        "jacobian": (
            K[nm1:, :nm2],
            fchl.kernel_jacobian(x1, dx1, q1, n1, x2, q2, n2, sigma=sigma),
        ),
        "jacobian_t": (
            K[:nm1, nm2:],
            fchl.kernel_jacobian_t(x1, q1, n1, x2, dx2, q2, n2, sigma=sigma),
        ),
        "hessian": (
            K[nm1:, nm2:],
            fchl.kernel_hessian(x1, dx1, q1, n1, x2, dx2, q2, n2, sigma=sigma),
        ),
    }
    for name, (got, want) in blocks.items():
        np.testing.assert_allclose(got, want, rtol=1e-10, atol=1e-10, err_msg=name)


def test_full_symm_matches_asymm() -> None:
    """kernel_full_symm(x) equals kernel_full(x, x) element-wise."""
    max_atoms = 4
    x, dx, q, n = _make_dataset(4, max_atoms, 7, 3, 0)

    K_symm = fchl.kernel_full_symm(x, dx, q, n, sigma=1.5)
    K_asymm = fchl.kernel_full(x, dx, q, n, x, dx, q, n, sigma=1.5)

    np.testing.assert_allclose(K_symm, K_asymm, rtol=1e-10, atol=1e-10)


def test_full_symm_rfp_matches_asymm() -> None:
    """Unpacked kernel_full_symm_rfp equals kernel_full(x, x) element-wise."""
    nm, max_atoms = 4, 4
    x, dx, q, n = _make_dataset(nm, max_atoms, 7, 3, 0)
    BIG = nm + int(3 * np.sum(np.clip(n, 0, max_atoms)))

    arf = fchl.kernel_full_symm_rfp(x, dx, q, n, sigma=1.5)
    K_asymm = fchl.kernel_full(x, dx, q, n, x, dx, q, n, sigma=1.5)

    assert arf.shape == (BIG * (BIG + 1) // 2,)
    np.testing.assert_allclose(linalg.rfp_to_full(arf, BIG), K_asymm, rtol=1e-10, atol=1e-10)
