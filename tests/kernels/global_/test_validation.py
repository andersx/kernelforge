"""Bad input to the global kernels raises ValueError."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np

from kernelforge.kernels import global_ as gk
from tests.kernels._validation import assert_all_raise_value_error, assert_covers_public_api

_rng = np.random.default_rng(0)
X1 = _rng.normal(size=(2, 4))
X2 = _rng.normal(size=(3, 4))
DX1 = _rng.normal(size=(2, 5, 4))
DX2 = _rng.normal(size=(3, 5, 4))
ALPHA_DESC = _rng.normal(size=(3, 4))
ALPHA_E = _rng.normal(size=3)


def _sigma_cases(s: float) -> dict[str, Callable[[], object]]:
    return {
        "kernel": lambda: gk.kernel(X1, X2, sigma=s),
        "kernel_symm": lambda: gk.kernel_symm(X1, sigma=s),
        "kernel_symm_rfp": lambda: gk.kernel_symm_rfp(X1, sigma=s),
        "kernel_jacobian": lambda: gk.kernel_jacobian(X1, DX1, X2, sigma=s),
        "kernel_jacobian_t": lambda: gk.kernel_jacobian_t(X1, X2, DX2, sigma=s),
        "kernel_hessian": lambda: gk.kernel_hessian(X1, DX1, X2, DX2, sigma=s),
        "kernel_hessian_symm": lambda: gk.kernel_hessian_symm(X1, DX1, sigma=s),
        "kernel_hessian_symm_rfp": lambda: gk.kernel_hessian_symm_rfp(X1, DX1, sigma=s),
        "kernel_full": lambda: gk.kernel_full(X1, DX1, X2, DX2, sigma=s),
        "kernel_full_symm": lambda: gk.kernel_full_symm(X1, DX1, sigma=s),
        "kernel_full_symm_rfp": lambda: gk.kernel_full_symm_rfp(X1, DX1, sigma=s),
        "kernel_hessian_matvec": lambda: gk.kernel_hessian_matvec(X1, DX1, X2, ALPHA_DESC, sigma=s),
        "kernel_jacobian_t_matvec": lambda: gk.kernel_jacobian_t_matvec(
            X1, X2, ALPHA_DESC, sigma=s
        ),
        "kernel_full_matvec": lambda: gk.kernel_full_matvec(
            X1, DX1, X2, ALPHA_E, ALPHA_DESC, sigma=s
        ),
    }


def test_nonpositive_sigma_raises() -> None:
    assert_covers_public_api(_sigma_cases(1.0), gk.__all__)
    for sigma in (0.0, -1.0):
        cases = _sigma_cases(sigma)
        assert_all_raise_value_error({f"{k}(sigma={sigma})": v for k, v in cases.items()})


def test_shape_mismatch_raises() -> None:
    s = 1.0
    assert_all_raise_value_error(
        {
            "kernel: X2 feature dim": lambda: gk.kernel(X1, X2[:, :3], sigma=s),
            "jacobian: X2 feature dim": lambda: gk.kernel_jacobian(X1, DX1, X2[:, :3], sigma=s),
            "jacobian: DX1 feature dim": lambda: gk.kernel_jacobian(X1, DX1[:, :, :3], X2, sigma=s),
            "jacobian: DX1 vs X1 count": lambda: gk.kernel_jacobian(X1[:1], DX1, X2, sigma=s),
            "jacobian_t: X2 feature dim": lambda: gk.kernel_jacobian_t(X1, X2[:, :3], DX2, sigma=s),
            "jacobian_t: DX2 feature dim": lambda: gk.kernel_jacobian_t(
                X1, X2, DX2[:, :, :3], sigma=s
            ),
            "jacobian_t: DX2 vs X2 count": lambda: gk.kernel_jacobian_t(X1, X2[:2], DX2, sigma=s),
            "hessian: X2 feature dim": lambda: gk.kernel_hessian(X1, DX1, X2[:, :3], DX2, sigma=s),
            "hessian: DX1 vs X1 count": lambda: gk.kernel_hessian(X1[:1], DX1, X2, DX2, sigma=s),
            "hessian: DX1 feature dim": lambda: gk.kernel_hessian(
                X1, DX1[:, :, :3], X2, DX2, sigma=s
            ),
            "hessian: DX2 vs X2 count": lambda: gk.kernel_hessian(X1, DX1, X2, DX2[:2], sigma=s),
            "hessian_symm: dX count": lambda: gk.kernel_hessian_symm(X1, DX1[:1], sigma=s),
            "hessian_symm_rfp: dX count": lambda: gk.kernel_hessian_symm_rfp(X1, DX1[:1], sigma=s),
            "full: DX2 count": lambda: gk.kernel_full(X1, DX1, X2, DX2[:2], sigma=s),
            "full_symm: dX feature dim": lambda: gk.kernel_full_symm(X1, DX1[:, :, :3], sigma=s),
            "full_symm_rfp: dX feature dim": lambda: gk.kernel_full_symm_rfp(
                X1, DX1[:, :, :3], sigma=s
            ),
            "compute_alpha_desc: alpha width": lambda: gk.compute_alpha_desc(
                DX2, _rng.normal(size=(3, 4))
            ),
            "hessian_matvec: alpha_desc count": lambda: gk.kernel_hessian_matvec(
                X1, DX1, X2, ALPHA_DESC[:2], sigma=s
            ),
            "jacobian_t_matvec: alpha_desc dim": lambda: gk.kernel_jacobian_t_matvec(
                X1, X2, ALPHA_DESC[:, :3], sigma=s
            ),
            "full_matvec: alpha_E length": lambda: gk.kernel_full_matvec(
                X1, DX1, X2, ALPHA_E[:2], ALPHA_DESC, sigma=s
            ),
        }
    )
