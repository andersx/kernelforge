"""Bad input to linalg raises ValueError (numerical failures are LinAlgError, see the
solver tests)."""

import numpy as np

from kernelforge import linalg
from tests.kernels._validation import assert_all_raise_value_error


def test_invalid_input_raises() -> None:
    assert_all_raise_value_error(
        {
            "solve_cholesky: non-square K": lambda: linalg.solve_cholesky(
                np.ones((3, 2)), np.ones(3)
            ),
            "solve_cholesky: y length": lambda: linalg.solve_cholesky(np.eye(3), np.ones(4)),
            "solve_cholesky_rfp: y length": lambda: linalg.solve_cholesky_rfp(
                np.ones(6), np.ones(4)
            ),
            "solve_cholesky_rfp: not a triangular number": lambda: linalg.solve_cholesky_rfp(
                np.ones(7), np.ones(3)
            ),
            "solve_qr: y length": lambda: linalg.solve_qr(np.ones((4, 3)), np.ones(3)),
            "solve_svd: y length": lambda: linalg.solve_svd(np.ones((4, 3)), np.ones(3)),
            "condition_number: non-square": lambda: linalg.condition_number(np.ones((3, 2))),
            "full_to_rfp: non-square": lambda: linalg.full_to_rfp(np.ones((3, 2))),
            "full_to_rfp: bad uplo": lambda: linalg.full_to_rfp(np.eye(3), uplo="X"),
            "rfp_to_full: length": lambda: linalg.rfp_to_full(np.zeros(16), 5),
            "rfp_to_full: bad transr": lambda: linalg.rfp_to_full(np.ones(6), 3, transr="X"),
        }
    )
