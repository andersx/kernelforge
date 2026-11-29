"""Bad input to the FCHL18 kernels raises ValueError."""

from __future__ import annotations

import subprocess
import sys
import textwrap
from collections.abc import Callable

import numpy as np

from kernelforge.kernels import fchl18 as fk
from kernelforge.representations import fchl18 as repr_mod
from tests.kernels._validation import assert_all_raise_value_error, assert_covers_public_api

WATER = np.array([[0.0, 0.0, 0.119], [0.0, 0.757, -0.477], [0.0, -0.757, -0.477]])
WATER_Z = np.array([8, 1, 1], dtype=np.int32)
HF = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 0.917]])
HF_Z = np.array([1, 9], dtype=np.int32)
R = [WATER, HF]
Z = [WATER_Z, HF_Z]
X, N, NN = repr_mod.generate(R, Z, max_size=3)
D = 3 * (3 + 2)

# kernel_hessian raises from inside an OpenMP parallel region, which aborts the
# interpreter instead of raising; it is checked in a child process below.
_ABORTS_IN_PROCESS = {"kernel_hessian"}


def _sigma_cases(s: float) -> dict[str, Callable[[], object]]:
    return {
        "kernel": lambda: fk.kernel(X, N, NN, X, N, NN, sigma=s),
        "kernel_symm": lambda: fk.kernel_symm(X, N, NN, sigma=s),
        "kernel_symm_rfp": lambda: fk.kernel_symm_rfp(X, N, NN, sigma=s),
        "kernel_gradient": lambda: fk.kernel_gradient(WATER, WATER_Z, X, N, NN, sigma=s),
        "kernel_jacobian": lambda: fk.kernel_jacobian(R, Z, X, N, NN, sigma=s),
        "kernel_jacobian_t": lambda: fk.kernel_jacobian_t(X, N, NN, R, Z, sigma=s),
        "kernel_hessian": lambda: fk.kernel_hessian(R, Z, R, Z, sigma=s),
        "kernel_hessian_symm": lambda: fk.kernel_hessian_symm(R, Z, sigma=s),
        "kernel_hessian_symm_rfp": lambda: fk.kernel_hessian_symm_rfp(R, Z, sigma=s),
        "kernel_full": lambda: fk.kernel_full(R, Z, R, Z, sigma=s),
        "kernel_full_symm": lambda: fk.kernel_full_symm(R, Z, sigma=s),
        "kernel_full_symm_rfp": lambda: fk.kernel_full_symm_rfp(R, Z, sigma=s),
        "kernel_hessian_matvec": lambda: fk.kernel_hessian_matvec(R, Z, R, Z, np.ones(D), sigma=s),
        "kernel_jacobian_t_matvec": lambda: fk.kernel_jacobian_t_matvec(
            X, N, NN, R, Z, np.ones(D), sigma=s
        ),
        "kernel_full_matvec": lambda: fk.kernel_full_matvec(
            R, Z, R, Z, np.ones(2), np.ones(D), sigma=s
        ),
    }


def test_nonpositive_sigma_raises() -> None:
    assert_covers_public_api(_sigma_cases(1.0), fk.__all__)
    for sigma in (0.0, -1.0):
        cases = {k: v for k, v in _sigma_cases(sigma).items() if k not in _ABORTS_IN_PROCESS}
        assert_all_raise_value_error({f"{k}(sigma={sigma})": v for k, v in cases.items()})


def test_kernel_hessian_nonpositive_sigma_raises() -> None:
    """kernel_hessian must raise ValueError for sigma <= 0 (run isolated: see above)."""
    code = textwrap.dedent(
        """
        import numpy as np
        from kernelforge.kernels import fchl18 as fk

        R = [np.array([[0.0, 0.0, 0.119], [0.0, 0.757, -0.477], [0.0, -0.757, -0.477]])]
        Z = [np.array([8, 1, 1], dtype=np.int32)]
        for sigma in (0.0, -1.0):
            try:
                fk.kernel_hessian(R, Z, R, Z, sigma=sigma)
            except ValueError:
                continue
            raise SystemExit(f"no ValueError for sigma={sigma}")
        """
    )
    proc = subprocess.run(  # noqa: S603 - fixed code, current interpreter
        [sys.executable, "-c", code], capture_output=True, text=True, check=False, timeout=120
    )
    assert proc.returncode == 0, (
        f"child exited with {proc.returncode}\nstdout: {proc.stdout}\nstderr: {proc.stderr}"
    )
