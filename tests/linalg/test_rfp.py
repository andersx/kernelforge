from typing import Literal

import numpy as np
import pytest
from numpy.typing import NDArray

from kernelforge import linalg

# `uplo` in these tests names the triangle in NumPy (row-major) indexing; linalg takes
# LAPACK (column-major) flags, which name the opposite triangle of a C-order array.
_LAPACK_UPLO = {"U": "L", "L": "U"}


def _sym_from_triangle(A: NDArray[np.float64], uplo: Literal["U", "L"]) -> NDArray[np.float64]:
    """Build a symmetric matrix from only one triangle of A (ignores the other)."""
    if uplo == "U":
        result: NDArray[np.float64] = np.triu(A) + np.triu(A, 1).T
    else:
        result = np.tril(A) + np.tril(A, -1).T
    return result


@pytest.mark.parametrize("n", [1, 4, 5])  # trivial, even and odd RFP layouts
@pytest.mark.parametrize("uplo", ["U", "L"])
@pytest.mark.parametrize("transr", ["N", "T"])
def test_roundtrip_uses_one_triangle(
    n: int, uplo: Literal["U", "L"], transr: Literal["N", "T"]
) -> None:
    """full -> RFP -> full keeps exactly the chosen triangle of a non-symmetric input."""
    A = np.ascontiguousarray(np.random.default_rng(123).standard_normal((n, n)))

    arf = linalg.full_to_rfp(A, uplo=_LAPACK_UPLO[uplo], transr=transr)
    B = linalg.rfp_to_full(arf, n=n, uplo=_LAPACK_UPLO[uplo], transr=transr)

    assert arf.shape == (n * (n + 1) // 2,)
    assert arf.flags["C_CONTIGUOUS"]
    assert B.shape == (n, n)
    assert B.flags["C_CONTIGUOUS"]
    tri = np.triu if uplo == "U" else np.tril
    np.testing.assert_allclose(tri(B), tri(A), rtol=1e-13, atol=1e-13)
    np.testing.assert_allclose(
        _sym_from_triangle(B, uplo), _sym_from_triangle(A, uplo), rtol=1e-13, atol=1e-13
    )
