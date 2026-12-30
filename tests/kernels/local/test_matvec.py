"""Local (FCHL19) matvec kernels (the J^T alpha trick) against dense kernel @ vector."""

import numpy as np
import pytest
from numpy.typing import NDArray

from kernelforge.kernels import local as _kernels
from tests._cancelling import cancelling_model, exact_prediction

# (nm1, nm2, max_atoms, rep_size): single query (the prediction case) and a general batch
SIZES = [(1, 5, 5, 12), (3, 4, 6, 16)]


def _data(nm1: int, nm2: int, max_atoms: int, rep_size: int, seed: int) -> tuple:
    """Padded molecules (random n <= max_atoms) with overlapping random labels."""
    rng = np.random.default_rng(seed)
    x1 = rng.normal(size=(nm1, max_atoms, rep_size))
    dx1 = rng.normal(size=(nm1, max_atoms, rep_size, 3 * max_atoms))
    x2 = rng.normal(size=(nm2, max_atoms, rep_size))
    dx2 = rng.normal(size=(nm2, max_atoms, rep_size, 3 * max_atoms))
    q1 = rng.integers(1, 4, size=(nm1, max_atoms)).astype(np.int32)
    q2 = rng.integers(1, 4, size=(nm2, max_atoms)).astype(np.int32)
    n1 = rng.integers(1, max_atoms + 1, size=(nm1,)).astype(np.int32)
    n2 = rng.integers(1, max_atoms + 1, size=(nm2,)).astype(np.int32)
    return x1, dx1, q1, n1, x2, dx2, q2, n2


def _ref_alpha_desc(
    dx2: NDArray[np.float64], n2: NDArray[np.int32], alpha: NDArray[np.float64]
) -> NDArray[np.float64]:
    """alpha_desc[b, i] = dx2[b, i, :, :3 n_b] @ alpha[offs_b : offs_b + 3 n_b]."""
    out = np.zeros(dx2.shape[:3])
    off = 0
    for b in range(dx2.shape[0]):
        k = 3 * int(n2[b])
        out[b, : n2[b]] = dx2[b, : n2[b], :, :k] @ alpha[off : off + k]
        off += k
    return out


def test_compute_alpha_desc_matches_reference() -> None:
    rng = np.random.default_rng(42)
    _, _, _, _, _, dx2, _, n2 = _data(1, 3, 5, 16, seed=1)
    alpha = rng.normal(size=3 * int(n2.sum()))

    result = _kernels.compute_alpha_desc(dx2, n2, alpha)

    assert result.shape == dx2.shape[:3]
    np.testing.assert_allclose(result, _ref_alpha_desc(dx2, n2, alpha), rtol=1e-12, atol=1e-14)


@pytest.mark.parametrize(("nm1", "nm2", "max_atoms", "rep_size"), SIZES)
def test_kernel_matvec_matches_dense(nm1: int, nm2: int, max_atoms: int, rep_size: int) -> None:
    x1, _, q1, n1, x2, _, q2, n2 = _data(nm1, nm2, max_atoms, rep_size, seed=3)
    alpha = np.random.default_rng(4).normal(size=nm2)

    K = _kernels.kernel(x1, q1, n1, x2, q2, n2, sigma=1.0)
    E = _kernels.kernel_matvec(x1, q1, n1, x2, q2, n2, alpha, sigma=1.0)

    assert E.shape == (nm1,)
    np.testing.assert_allclose(E, K @ alpha, rtol=1e-10, atol=1e-12)


@pytest.mark.parametrize(("nm1", "nm2", "max_atoms", "rep_size"), SIZES)
def test_hessian_matvec_matches_dense(nm1: int, nm2: int, max_atoms: int, rep_size: int) -> None:
    x1, dx1, q1, n1, x2, dx2, q2, n2 = _data(nm1, nm2, max_atoms, rep_size, seed=456)
    alpha = np.random.default_rng(5).normal(size=3 * int(n2.sum()))

    H = _kernels.kernel_hessian(x1, dx1, q1, n1, x2, dx2, q2, n2, sigma=1.0)
    alpha_desc = _kernels.compute_alpha_desc(dx2, n2, alpha)
    F = _kernels.kernel_hessian_matvec(x1, dx1, q1, n1, x2, q2, n2, alpha_desc, sigma=1.0)

    assert F.shape == (3 * int(n1.sum()),)
    np.testing.assert_allclose(F, H @ alpha, rtol=1e-10, atol=1e-12)


def test_hessian_matvec_no_label_matches_is_zero() -> None:
    rng = np.random.default_rng(333)
    max_atoms, rep_size = 3, 4
    q1 = np.array([[0, 0, 0]], dtype=np.int32)
    q2 = np.array([[1, 1, 1], [2, 2, 2]], dtype=np.int32)
    n1 = np.array([3], dtype=np.int32)
    n2 = np.array([3, 3], dtype=np.int32)
    x1 = rng.normal(size=(1, max_atoms, rep_size))
    dx1 = rng.normal(size=(1, max_atoms, rep_size, 3 * max_atoms))
    x2 = rng.normal(size=(2, max_atoms, rep_size))
    alpha_desc = rng.normal(size=(2, max_atoms, rep_size))

    F = _kernels.kernel_hessian_matvec(x1, dx1, q1, n1, x2, q2, n2, alpha_desc, sigma=1.0)

    assert F.shape == (9,)
    np.testing.assert_allclose(F, 0.0, atol=1e-14)


@pytest.mark.parametrize(("nm1", "nm2", "max_atoms", "rep_size"), SIZES)
def test_jacobian_t_matvec_matches_dense(nm1: int, nm2: int, max_atoms: int, rep_size: int) -> None:
    x1, _, q1, n1, x2, dx2, q2, n2 = _data(nm1, nm2, max_atoms, rep_size, seed=42)
    alpha_f = np.random.default_rng(6).normal(size=3 * int(n2.sum()))

    K_jt = _kernels.kernel_jacobian_t(x1, q1, n1, x2, dx2, q2, n2, sigma=1.0)
    alpha_desc = _kernels.compute_alpha_desc(dx2, n2, alpha_f)
    E = _kernels.kernel_jacobian_t_matvec(x1, q1, n1, x2, q2, n2, alpha_desc, sigma=1.0)

    assert E.shape == (nm1,)
    np.testing.assert_allclose(E, K_jt @ alpha_f, rtol=1e-10, atol=1e-12)


@pytest.mark.parametrize(("nm1", "nm2", "max_atoms", "rep_size"), SIZES)
def test_full_matvec_matches_dense(nm1: int, nm2: int, max_atoms: int, rep_size: int) -> None:
    x1, dx1, q1, n1, x2, dx2, q2, n2 = _data(nm1, nm2, max_atoms, rep_size, seed=7)
    rng = np.random.default_rng(8)
    alpha_e = rng.normal(size=nm2)
    alpha_f = rng.normal(size=3 * int(n2.sum()))

    K_full = _kernels.kernel_full(x1, dx1, q1, n1, x2, dx2, q2, n2, sigma=1.0)
    pred = K_full @ np.concatenate([alpha_e, alpha_f])
    alpha_desc = _kernels.compute_alpha_desc(dx2, n2, alpha_f)
    E, F = _kernels.kernel_full_matvec(x1, dx1, q1, n1, x2, q2, n2, alpha_e, alpha_desc, sigma=1.0)

    assert E.shape == (nm1,)
    assert F.shape == (3 * int(n1.sum()),)
    np.testing.assert_allclose(E, pred[:nm1], rtol=1e-8, atol=1e-10)
    np.testing.assert_allclose(F, pred[nm1:], rtol=1e-8, atol=1e-10)


def test_energy_sums_with_cancelling_weights() -> None:
    """Weights of 1e8 that nearly cancel: a running total over all atoms is off by 1e-5."""
    m = cancelling_model(spread=0.05)
    n1, n2 = np.ones(len(m.x), np.int32), np.ones(len(m.x_train), np.int32)
    sets = (m.x[:, None], n1[:, None], n1, m.x_train[:, None], n2[:, None], n2)

    E = _kernels.kernel_matvec(*sets, m.weight, sigma=5.0)
    ref, _ = exact_prediction(m._replace(alpha_desc=0 * m.alpha_desc), 5.0)
    np.testing.assert_allclose(E, ref.astype(float), rtol=0, atol=4e-6)

    E, _ = _kernels.kernel_full_matvec(
        sets[0], m.dx[:, None], *sets[1:], m.weight, m.alpha_desc[:, None], sigma=5.0
    )
    ref, _ = exact_prediction(m, 5.0)
    np.testing.assert_allclose(E, ref.astype(float), rtol=0, atol=4e-6)
