"""Bad input to the local kernels raises ValueError."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np

from kernelforge.kernels import local as lk
from tests.kernels._validation import assert_all_raise_value_error, assert_covers_public_api

MAX_ATOMS, REP = 3, 4
_rng = np.random.default_rng(0)
x1 = _rng.normal(size=(2, MAX_ATOMS, REP))
x2 = _rng.normal(size=(3, MAX_ATOMS, REP))
dx1 = _rng.normal(size=(2, MAX_ATOMS, REP, 3 * MAX_ATOMS))
dx2 = _rng.normal(size=(3, MAX_ATOMS, REP, 3 * MAX_ATOMS))
q1 = np.ones((2, MAX_ATOMS), dtype=np.int32)
q2 = np.ones((3, MAX_ATOMS), dtype=np.int32)
n1 = np.full(2, MAX_ATOMS, dtype=np.int32)
n2 = np.full(3, MAX_ATOMS, dtype=np.int32)
ALPHA_DESC = _rng.normal(size=(3, MAX_ATOMS, REP))
ALPHA_E = _rng.normal(size=3)
NAQ2 = 3 * int(n2.sum())


def _sigma_cases(s: float) -> dict[str, Callable[[], object]]:
    return {
        "kernel": lambda: lk.kernel(x1, q1, n1, x2, q2, n2, sigma=s),
        "kernel_symm": lambda: lk.kernel_symm(x1, q1, n1, sigma=s),
        "kernel_symm_rfp": lambda: lk.kernel_symm_rfp(x1, q1, n1, sigma=s),
        "kernel_jacobian": lambda: lk.kernel_jacobian(x1, dx1, q1, n1, x2, q2, n2, sigma=s),
        "kernel_jacobian_t": lambda: lk.kernel_jacobian_t(x1, q1, n1, x2, dx2, q2, n2, sigma=s),
        "kernel_hessian": lambda: lk.kernel_hessian(x1, dx1, q1, n1, x2, dx2, q2, n2, sigma=s),
        "kernel_hessian_symm": lambda: lk.kernel_hessian_symm(x1, dx1, q1, n1, sigma=s),
        "kernel_hessian_symm_rfp": lambda: lk.kernel_hessian_symm_rfp(x1, dx1, q1, n1, sigma=s),
        "kernel_full": lambda: lk.kernel_full(x1, dx1, q1, n1, x2, dx2, q2, n2, sigma=s),
        "kernel_full_symm": lambda: lk.kernel_full_symm(x1, dx1, q1, n1, sigma=s),
        "kernel_full_symm_rfp": lambda: lk.kernel_full_symm_rfp(x1, dx1, q1, n1, sigma=s),
        "kernel_matvec": lambda: lk.kernel_matvec(x1, q1, n1, x2, q2, n2, ALPHA_E, sigma=s),
        "kernel_hessian_matvec": lambda: lk.kernel_hessian_matvec(
            x1, dx1, q1, n1, x2, q2, n2, ALPHA_DESC, sigma=s
        ),
        "kernel_jacobian_t_matvec": lambda: lk.kernel_jacobian_t_matvec(
            x1, q1, n1, x2, q2, n2, ALPHA_DESC, sigma=s
        ),
        "kernel_full_matvec": lambda: lk.kernel_full_matvec(
            x1, dx1, q1, n1, x2, q2, n2, ALPHA_E, ALPHA_DESC, sigma=s
        ),
    }


def test_nonpositive_sigma_raises() -> None:
    assert_covers_public_api(_sigma_cases(1.0), lk.__all__)
    for sigma in (0.0, -1.0):
        cases = _sigma_cases(sigma)
        assert_all_raise_value_error({f"{k}(sigma={sigma})": v for k, v in cases.items()})


def test_shape_mismatch_raises() -> None:
    s = 1.0
    assert_all_raise_value_error(
        {
            "kernel: rep size": lambda: lk.kernel(x1, q1, n1, x2[:, :, :3], q2, n2, sigma=s),
            "kernel: Z1 width": lambda: lk.kernel(x1, q1[:, :2], n1, x2, q2, n2, sigma=s),
            "kernel: N1 length": lambda: lk.kernel(x1, q1, n1[:1], x2, q2, n2, sigma=s),
            "kernel_symm: N length": lambda: lk.kernel_symm(x1, q1, n1[:1], sigma=s),
            "kernel_symm_rfp: Z rows": lambda: lk.kernel_symm_rfp(x1, q1[:1], n1, sigma=s),
            "jacobian: dX1 last dim": lambda: lk.kernel_jacobian(
                x1, dx1[..., :-1], q1, n1, x2, q2, n2, sigma=s
            ),
            "jacobian_t: dX2 last dim": lambda: lk.kernel_jacobian_t(
                x1, q1, n1, x2, dx2[..., :-1], q2, n2, sigma=s
            ),
            "hessian: dX2 last dim": lambda: lk.kernel_hessian(
                x1, dx1, q1, n1, x2, dx2[..., :-1], q2, n2, sigma=s
            ),
            "hessian_symm: dX count": lambda: lk.kernel_hessian_symm(x1, dx1[:1], q1, n1, sigma=s),
            "hessian_symm_rfp: dX rep size": lambda: lk.kernel_hessian_symm_rfp(
                x1, dx1[:, :, :3], q1, n1, sigma=s
            ),
            "full: dX1 last dim": lambda: lk.kernel_full(
                x1, dx1[..., :-1], q1, n1, x2, dx2, q2, n2, sigma=s
            ),
            "full_symm: dX last dim": lambda: lk.kernel_full_symm(
                x1, dx1[..., :-1], q1, n1, sigma=s
            ),
            "full_symm_rfp: dX last dim": lambda: lk.kernel_full_symm_rfp(
                x1, dx1[..., :-1], q1, n1, sigma=s
            ),
            # alpha_F must have length 3 sum(N); a too-long alpha_F keeps the call memory-safe.
            "compute_alpha_desc: alpha_F length": lambda: lk.compute_alpha_desc(
                dx2, n2, np.ones(NAQ2 + 1)
            ),
            "kernel_matvec: alpha length": lambda: lk.kernel_matvec(
                x1, q1, n1, x2, q2, n2, ALPHA_E[:2], sigma=s
            ),
            "hessian_matvec: alpha_desc rep size": lambda: lk.kernel_hessian_matvec(
                x1, dx1, q1, n1, x2, q2, n2, ALPHA_DESC[:, :, :3], sigma=s
            ),
            "jacobian_t_matvec: alpha_desc count": lambda: lk.kernel_jacobian_t_matvec(
                x1, q1, n1, x2, q2, n2, ALPHA_DESC[:2], sigma=s
            ),
            "full_matvec: alpha_E length": lambda: lk.kernel_full_matvec(
                x1, dx1, q1, n1, x2, q2, n2, ALPHA_E[:2], ALPHA_DESC, sigma=s
            ),
        }
    )
