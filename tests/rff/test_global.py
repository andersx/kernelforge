"""Global (molecule-level) random Fourier features: features, gradients, Gramians."""

import numpy as np
import pytest

from kernelforge._ext.rff import (
    features,
    full,
    full_gramian,
    gradient,
    gradient_gramian,
    gramian,
)
from tests.rff._reference import rff_features_numpy, rff_gradient_numpy


class TestFeatures:
    """Tests for the basic rff_features function."""

    def test_shape_and_dtype(self) -> None:
        """Output has correct shape and dtype."""
        rng = np.random.default_rng(42)
        N, rep_size, D = 50, 100, 200
        X = rng.normal(size=(N, rep_size))
        W = rng.normal(size=(rep_size, D))
        b = rng.uniform(0, 2 * np.pi, size=(D,))

        Z = features(X, W, b)

        assert Z.shape == (N, D)
        assert Z.dtype == np.float64

    def test_c_contiguous(self) -> None:
        """Output is C-contiguous."""
        rng = np.random.default_rng(42)
        N, rep_size, D = 10, 20, 30
        X = rng.normal(size=(N, rep_size))
        W = rng.normal(size=(rep_size, D))
        b = rng.uniform(0, 2 * np.pi, size=(D,))

        Z = features(X, W, b)
        assert Z.flags["C_CONTIGUOUS"]

    def test_matches_numpy_reference_small(self) -> None:
        """C++ result matches NumPy reference (small problem, exact match)."""
        rng = np.random.default_rng(123)
        N, rep_size, D = 20, 10, 50
        X = rng.normal(size=(N, rep_size))
        W = rng.normal(size=(rep_size, D))
        b = rng.uniform(0, 2 * np.pi, size=(D,))

        Z_cpp = features(X, W, b)
        Z_ref = rff_features_numpy(X, W, b)

        np.testing.assert_allclose(Z_cpp, Z_ref, rtol=1e-12, atol=1e-12)

    def test_matches_numpy_reference_large(self) -> None:
        """C++ result matches NumPy reference (large problem, relaxed for BLAS reordering)."""
        rng = np.random.default_rng(123)
        N, rep_size, D = 100, 200, 500
        X = rng.normal(size=(N, rep_size))
        W = rng.normal(size=(rep_size, D))
        b = rng.uniform(0, 2 * np.pi, size=(D,))

        Z_cpp = features(X, W, b)
        Z_ref = rff_features_numpy(X, W, b)

        # Relaxed tolerance: -ffast-math + threaded BLAS can reorder sums
        np.testing.assert_allclose(Z_cpp, Z_ref, rtol=1e-6, atol=1e-6)

    def test_values_bounded(self) -> None:
        """All values are in [-sqrt(2/D), sqrt(2/D)]."""
        rng = np.random.default_rng(0)
        N, rep_size, D = 200, 80, 500
        X = rng.normal(size=(N, rep_size))
        W = rng.normal(size=(rep_size, D))
        b = rng.uniform(0, 2 * np.pi, size=(D,))

        Z = features(X, W, b)
        bound = np.sqrt(2.0 / D)

        assert np.all(-bound - 1e-15 <= Z)
        assert np.all(bound + 1e-15 >= Z)

    @pytest.mark.parametrize(
        ("N", "rep_size", "D"),
        [
            (1, 1, 1),
            (1, 100, 500),
            (500, 1, 1),
            (10, 10, 10),
            pytest.param(1000, 200, 4000, marks=pytest.mark.slow),
        ],
    )
    def test_various_sizes(self, N: int, rep_size: int, D: int) -> None:
        """Works for various input sizes."""
        rng = np.random.default_rng(42)
        X = rng.normal(size=(N, rep_size))
        W = rng.normal(size=(rep_size, D))
        b = rng.uniform(0, 2 * np.pi, size=(D,))

        Z_cpp = features(X, W, b)
        Z_ref = rff_features_numpy(X, W, b)

        np.testing.assert_allclose(Z_cpp, Z_ref, rtol=1e-11, atol=1e-11)

    def test_single_sample(self) -> None:
        """Works for a single input sample."""
        rng = np.random.default_rng(7)
        rep_size, D = 50, 100
        X = rng.normal(size=(1, rep_size))
        W = rng.normal(size=(rep_size, D))
        b = rng.uniform(0, 2 * np.pi, size=(D,))

        Z = features(X, W, b)
        Z_ref = rff_features_numpy(X, W, b)

        assert Z.shape == (1, D)
        np.testing.assert_allclose(Z, Z_ref, rtol=1e-12, atol=1e-12)

    def test_fortran_order_input_accepted(self) -> None:
        """F-order input is automatically converted (forcecast)."""
        rng = np.random.default_rng(99)
        N, rep_size, D = 20, 30, 50
        X = np.asfortranarray(rng.normal(size=(N, rep_size)))
        W = np.asfortranarray(rng.normal(size=(rep_size, D)))
        b = rng.uniform(0, 2 * np.pi, size=(D,))

        Z = features(X, W, b)
        Z_ref = rff_features_numpy(np.ascontiguousarray(X), np.ascontiguousarray(W), b)

        np.testing.assert_allclose(Z, Z_ref, rtol=1e-12, atol=1e-12)

    def test_bad_dimensions_raise(self) -> None:
        """Wrong number of dimensions raises."""
        rng = np.random.default_rng(42)
        X = rng.normal(size=(10,))  # 1D instead of 2D
        W = rng.normal(size=(10, 20))
        b = rng.uniform(size=(20,))

        with pytest.raises(ValueError, match="X must be 2D"):
            features(X, W, b)


class TestGradient:
    """Tests for the global rff_gradient function."""

    def test_shape_and_dtype(self) -> None:
        """Output has correct shape (D, N*ncoords) and dtype."""
        rng = np.random.default_rng(42)
        N, rep_size, D, ncoords = 5, 10, 20, 9
        X = rng.normal(size=(N, rep_size))
        dX = rng.normal(size=(N, ncoords, rep_size))
        W = rng.normal(size=(rep_size, D))
        b = rng.uniform(0, 2 * np.pi, size=(D,))

        G = gradient(X, dX, W, b)

        assert G.shape == (D, N * ncoords)
        assert G.dtype == np.float64

    def test_c_contiguous(self) -> None:
        """Output is C-contiguous."""
        rng = np.random.default_rng(42)
        N, rep_size, D, ncoords = 3, 8, 15, 6
        X = rng.normal(size=(N, rep_size))
        dX = rng.normal(size=(N, ncoords, rep_size))
        W = rng.normal(size=(rep_size, D))
        b = rng.uniform(0, 2 * np.pi, size=(D,))

        G = gradient(X, dX, W, b)
        assert G.flags["C_CONTIGUOUS"]

    def test_matches_numpy_reference_small(self) -> None:
        """C++ matches NumPy reference (small problem)."""
        rng = np.random.default_rng(123)
        N, rep_size, D, ncoords = 4, 6, 12, 9
        X = rng.normal(size=(N, rep_size))
        dX = rng.normal(size=(N, ncoords, rep_size))
        W = rng.normal(size=(rep_size, D))
        b = rng.uniform(0, 2 * np.pi, size=(D,))

        G_cpp = gradient(X, dX, W, b)
        G_ref = rff_gradient_numpy(X, dX, W, b)

        np.testing.assert_allclose(G_cpp, G_ref, rtol=1e-12, atol=1e-12)

    def test_matches_numpy_reference_medium(self) -> None:
        """C++ matches NumPy reference (medium problem)."""
        rng = np.random.default_rng(456)
        N, rep_size, D, ncoords = 20, 50, 100, 30
        X = rng.normal(size=(N, rep_size))
        dX = rng.normal(size=(N, ncoords, rep_size))
        W = rng.normal(size=(rep_size, D))
        b = rng.uniform(0, 2 * np.pi, size=(D,))

        G_cpp = gradient(X, dX, W, b)
        G_ref = rff_gradient_numpy(X, dX, W, b)

        np.testing.assert_allclose(G_cpp, G_ref, rtol=1e-10, atol=1e-10)

    def test_matches_numpy_reference_large(self) -> None:
        """C++ matches NumPy reference (larger, relaxed tol for BLAS)."""
        rng = np.random.default_rng(789)
        N, rep_size, D, ncoords = 50, 100, 200, 60
        X = rng.normal(size=(N, rep_size))
        dX = rng.normal(size=(N, ncoords, rep_size))
        W = rng.normal(size=(rep_size, D))
        b = rng.uniform(0, 2 * np.pi, size=(D,))

        G_cpp = gradient(X, dX, W, b)
        G_ref = rff_gradient_numpy(X, dX, W, b)

        np.testing.assert_allclose(G_cpp, G_ref, rtol=1e-6, atol=1e-6)

    def test_finite_difference(self) -> None:
        """Gradient matches finite-difference on rff_features output."""
        rng = np.random.default_rng(11)
        N, rep_size, D, natoms = 3, 8, 16, 2
        ncoords = 3 * natoms
        X = rng.normal(size=(N, rep_size))
        W = rng.normal(size=(rep_size, D))
        b = rng.uniform(0, 2 * np.pi, size=(D,))
        # dX[i, r, g] = d(X[i, r]) / d(coord_g)
        # For finite difference: perturb X[i, r] by eps in direction g
        dX = rng.normal(size=(N, ncoords, rep_size))

        G_cpp = gradient(X, dX, W, b)

        # Finite-difference: perturb X in the direction of each coord
        # dZ/d(coord_g) ~ (Z(X + eps*dX[:,g]) - Z(X - eps*dX[:,g])) / (2*eps)
        eps = 1e-5
        for i in range(N):
            for g in range(ncoords):
                dX_ig = dX[i, g, :]  # (rep_size,) perturbation direction
                X_plus = X.copy()
                X_minus = X.copy()
                X_plus[i] += eps * dX_ig
                X_minus[i] -= eps * dX_ig

                Z_plus = features(X_plus, W, b)
                Z_minus = features(X_minus, W, b)

                fd_col = (Z_plus[i] - Z_minus[i]) / (2 * eps)  # (D,)
                np.testing.assert_allclose(G_cpp[:, i * ncoords + g], fd_col, rtol=1e-5, atol=1e-5)

    def test_single_molecule(self) -> None:
        """Works with N=1."""
        rng = np.random.default_rng(7)
        rep_size, D, ncoords = 10, 20, 12
        X = rng.normal(size=(1, rep_size))
        dX = rng.normal(size=(1, ncoords, rep_size))
        W = rng.normal(size=(rep_size, D))
        b = rng.uniform(0, 2 * np.pi, size=(D,))

        G_cpp = gradient(X, dX, W, b)
        G_ref = rff_gradient_numpy(X, dX, W, b)

        assert G_cpp.shape == (D, ncoords)
        np.testing.assert_allclose(G_cpp, G_ref, rtol=1e-12, atol=1e-12)

    def test_bad_dX_ndim_raises(self) -> None:
        """dX with wrong ndim raises."""
        rng = np.random.default_rng(42)
        N, rep_size, D = 5, 10, 20
        X = rng.normal(size=(N, rep_size))
        dX = rng.normal(size=(N, rep_size))  # 2D instead of 3D
        W = rng.normal(size=(rep_size, D))
        b = rng.uniform(size=(D,))

        with pytest.raises(ValueError, match="dX must be 3D"):
            gradient(X, dX, W, b)


class TestFull:
    """Tests for rff_full: combined energy+force feature matrix."""

    def test_shape_and_dtype(self) -> None:
        """Output shape is (N+N*ncoords, D) and dtype is float64."""
        rng = np.random.default_rng(42)
        N, rep_size, D, ncoords = 5, 10, 20, 9
        X = rng.normal(size=(N, rep_size))
        dX = rng.normal(size=(N, ncoords, rep_size))
        W = rng.normal(size=(rep_size, D))
        b = rng.uniform(0, 2 * np.pi, size=(D,))

        Z_full = full(X, dX, W, b)

        assert Z_full.shape == (N + N * ncoords, D)
        assert Z_full.dtype == np.float64

    def test_top_rows_match_rff_features(self) -> None:
        """Top N rows of Z_full equal rff_features output."""
        rng = np.random.default_rng(123)
        N, rep_size, D, ncoords = 6, 8, 15, 6
        X = rng.normal(size=(N, rep_size))
        dX = rng.normal(size=(N, ncoords, rep_size))
        W = rng.normal(size=(rep_size, D))
        b = rng.uniform(0, 2 * np.pi, size=(D,))

        Z_full = full(X, dX, W, b)
        Z = features(X, W, b)

        np.testing.assert_allclose(Z_full[:N], Z, rtol=1e-12, atol=1e-12)

    def test_bottom_rows_match_rff_gradient_transposed(self) -> None:
        """Bottom N*ncoords rows of Z_full equal G.T where G = rff_gradient."""
        rng = np.random.default_rng(456)
        N, rep_size, D, ncoords = 4, 6, 12, 9
        X = rng.normal(size=(N, rep_size))
        dX = rng.normal(size=(N, ncoords, rep_size))
        W = rng.normal(size=(rep_size, D))
        b = rng.uniform(0, 2 * np.pi, size=(D,))

        Z_full = full(X, dX, W, b)
        G = gradient(X, dX, W, b)  # (D, N*ncoords)

        np.testing.assert_allclose(Z_full[N:], G.T, rtol=1e-12, atol=1e-12)

    def test_gramian_identity(self) -> None:
        """Z_full^T @ Z_full = Z^T @ Z + G @ G^T."""
        rng = np.random.default_rng(789)
        N, rep_size, D, ncoords = 8, 10, 20, 9
        X = rng.normal(size=(N, rep_size))
        dX = rng.normal(size=(N, ncoords, rep_size))
        W = rng.normal(size=(rep_size, D))
        b = rng.uniform(0, 2 * np.pi, size=(D,))

        Z_full = full(X, dX, W, b)
        Z = features(X, W, b)
        G = gradient(X, dX, W, b)

        lhs = Z_full.T @ Z_full
        rhs = Z.T @ Z + G @ G.T

        np.testing.assert_allclose(lhs, rhs, rtol=1e-10, atol=1e-10)


class TestGramian:
    """Tests for the global rff_gramian_symm function."""

    def test_shapes_and_dtypes(self) -> None:
        """Output shapes and dtypes are correct."""
        rng = np.random.default_rng(42)
        N, rep_size, D = 20, 30, 50
        X = rng.normal(size=(N, rep_size))
        W = rng.normal(size=(rep_size, D))
        b = rng.uniform(0, 2 * np.pi, size=(D,))
        Y = rng.normal(size=(N,))

        ZtZ, ZtY = gramian(X, W, b, Y, chunk_size=7)

        assert ZtZ.shape == (D, D)
        assert ZtY.shape == (D,)
        assert ZtZ.dtype == np.float64
        assert ZtY.dtype == np.float64

    def test_gram_matrix_symmetric(self) -> None:
        """Gram matrix ZtZ is symmetric."""
        rng = np.random.default_rng(42)
        N, rep_size, D = 30, 20, 40
        X = rng.normal(size=(N, rep_size))
        W = rng.normal(size=(rep_size, D))
        b = rng.uniform(0, 2 * np.pi, size=(D,))
        Y = rng.normal(size=(N,))

        ZtZ, _ = gramian(X, W, b, Y, chunk_size=8)

        np.testing.assert_allclose(ZtZ, ZtZ.T, rtol=1e-14, atol=1e-14)

    def test_gram_matrix_positive_semidefinite(self) -> None:
        """Gram matrix ZtZ is PSD."""
        rng = np.random.default_rng(42)
        N, rep_size, D = 30, 20, 40
        X = rng.normal(size=(N, rep_size))
        W = rng.normal(size=(rep_size, D))
        b = rng.uniform(0, 2 * np.pi, size=(D,))
        Y = rng.normal(size=(N,))

        ZtZ, _ = gramian(X, W, b, Y, chunk_size=8)

        eigvals = np.linalg.eigvalsh(ZtZ)
        assert np.all(eigvals >= -1e-10)

    def test_matches_direct_computation(self) -> None:
        """Gramian matches Z.T @ Z and Z.T @ Y computed directly."""
        rng = np.random.default_rng(123)
        N, rep_size, D = 25, 15, 30
        X = rng.normal(size=(N, rep_size))
        W = rng.normal(size=(rep_size, D))
        b = rng.uniform(0, 2 * np.pi, size=(D,))
        Y = rng.normal(size=(N,))

        ZtZ_cpp, ZtY_cpp = gramian(X, W, b, Y, chunk_size=7)

        Z = features(X, W, b)
        ZtZ_ref = Z.T @ Z
        ZtY_ref = Z.T @ Y

        np.testing.assert_allclose(ZtZ_cpp, ZtZ_ref, rtol=1e-10, atol=1e-10)
        np.testing.assert_allclose(ZtY_cpp, ZtY_ref, rtol=1e-10, atol=1e-10)

    def test_chunk_size_invariance(self) -> None:
        """Different chunk sizes give identical results."""
        rng = np.random.default_rng(456)
        N, rep_size, D = 20, 10, 25
        X = rng.normal(size=(N, rep_size))
        W = rng.normal(size=(rep_size, D))
        b = rng.uniform(0, 2 * np.pi, size=(D,))
        Y = rng.normal(size=(N,))

        ref_gram, ref_proj = gramian(X, W, b, Y, chunk_size=1)
        g2, p2 = gramian(X, W, b, Y, chunk_size=5)
        g3, p3 = gramian(X, W, b, Y, chunk_size=20)
        g4, p4 = gramian(X, W, b, Y, chunk_size=1000)

        np.testing.assert_allclose(g2, ref_gram, rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(g3, ref_gram, rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(g4, ref_gram, rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(p2, ref_proj, rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(p3, ref_proj, rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(p4, ref_proj, rtol=1e-12, atol=1e-12)

    def test_bad_Y_shape_raises(self) -> None:
        """Y with wrong shape raises."""
        rng = np.random.default_rng(42)
        N, rep_size, D = 10, 15, 20
        X = rng.normal(size=(N, rep_size))
        W = rng.normal(size=(rep_size, D))
        b = rng.uniform(size=(D,))
        Y = rng.normal(size=(N + 1,))  # wrong

        with pytest.raises(ValueError, match=r"Y\.shape"):
            gramian(X, W, b, Y)


class TestFullGramian:
    """Tests for the global rff_full_gramian_symm function."""

    def test_shapes_and_dtypes(self) -> None:
        """Output shapes and dtypes are correct."""
        rng = np.random.default_rng(42)
        N, rep_size, D, ncoords = 8, 10, 20, 9
        X = rng.normal(size=(N, rep_size))
        dX = rng.normal(size=(N, ncoords, rep_size))
        W = rng.normal(size=(rep_size, D))
        b = rng.uniform(0, 2 * np.pi, size=(D,))
        Y = rng.normal(size=(N,))
        F = rng.normal(size=(N * ncoords,))

        ZtZ, ZtY = full_gramian(X, dX, W, b, Y, F, energy_chunk=3, force_chunk=2)

        assert ZtZ.shape == (D, D)
        assert ZtY.shape == (D,)
        assert ZtZ.dtype == np.float64
        assert ZtY.dtype == np.float64

    def test_symmetric(self) -> None:
        """Gram matrix is symmetric."""
        rng = np.random.default_rng(42)
        N, rep_size, D, ncoords = 10, 12, 25, 12
        X = rng.normal(size=(N, rep_size))
        dX = rng.normal(size=(N, ncoords, rep_size))
        W = rng.normal(size=(rep_size, D))
        b = rng.uniform(0, 2 * np.pi, size=(D,))
        Y = rng.normal(size=(N,))
        F = rng.normal(size=(N * ncoords,))

        ZtZ, _ = full_gramian(X, dX, W, b, Y, F, energy_chunk=3, force_chunk=2)

        np.testing.assert_allclose(ZtZ, ZtZ.T, rtol=1e-14, atol=1e-14)

    def test_matches_separate_energy_and_force(self) -> None:
        """Combined result equals energy gramian + force gramian computed separately."""
        rng = np.random.default_rng(123)
        N, rep_size, D, ncoords = 8, 10, 20, 9
        X = rng.normal(size=(N, rep_size))
        dX = rng.normal(size=(N, ncoords, rep_size))
        W = rng.normal(size=(rep_size, D))
        b = rng.uniform(0, 2 * np.pi, size=(D,))
        Y = rng.normal(size=(N,))
        F = rng.normal(size=(N * ncoords,))

        ZtZ_comb, ZtY_comb = full_gramian(X, dX, W, b, Y, F, energy_chunk=3, force_chunk=2)

        # Energy-only via rff_gramian_symm
        ZtZ_e, ZtY_e = gramian(X, W, b, Y, chunk_size=3)

        # Force contribution via rff_gradient
        G = gradient(X, dX, W, b)
        ZtZ_f = G @ G.T
        ZtY_f = G @ F

        np.testing.assert_allclose(ZtZ_comb, ZtZ_e + ZtZ_f, rtol=1e-10, atol=1e-10)
        np.testing.assert_allclose(ZtY_comb, ZtY_e + ZtY_f, rtol=1e-10, atol=1e-10)

    def test_chunk_sizes_dont_matter(self) -> None:
        """Different chunk sizes give same result."""
        rng = np.random.default_rng(456)
        N, rep_size, D, ncoords = 12, 8, 15, 6
        X = rng.normal(size=(N, rep_size))
        dX = rng.normal(size=(N, ncoords, rep_size))
        W = rng.normal(size=(rep_size, D))
        b = rng.uniform(0, 2 * np.pi, size=(D,))
        Y = rng.normal(size=(N,))
        F = rng.normal(size=(N * ncoords,))

        ref_gram, ref_proj = full_gramian(X, dX, W, b, Y, F, energy_chunk=1, force_chunk=1)
        g2, p2 = full_gramian(X, dX, W, b, Y, F, energy_chunk=5, force_chunk=3)
        g3, p3 = full_gramian(X, dX, W, b, Y, F, energy_chunk=100, force_chunk=100)

        np.testing.assert_allclose(g2, ref_gram, rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(p2, ref_proj, rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(g3, ref_gram, rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(p3, ref_proj, rtol=1e-12, atol=1e-12)

    def test_zero_forces_matches_energy_projection(self) -> None:
        """With zero forces, ZtY matches energy-only gramian projection."""
        rng = np.random.default_rng(789)
        N, rep_size, D, ncoords = 10, 12, 20, 9
        X = rng.normal(size=(N, rep_size))
        dX = rng.normal(size=(N, ncoords, rep_size))
        W = rng.normal(size=(rep_size, D))
        b = rng.uniform(0, 2 * np.pi, size=(D,))
        Y = rng.normal(size=(N,))
        F_zero = np.zeros(N * ncoords)

        _, ZtY_comb = full_gramian(X, dX, W, b, Y, F_zero, energy_chunk=4, force_chunk=3)
        _, ZtY_e = gramian(X, W, b, Y, chunk_size=4)

        # ZtZ includes G@G^T even with F=0; only ZtY should match
        np.testing.assert_allclose(ZtY_comb, ZtY_e, rtol=1e-12, atol=1e-12)

    def test_bad_F_shape_raises(self) -> None:
        """F with wrong shape raises."""
        rng = np.random.default_rng(42)
        N, rep_size, D, ncoords = 5, 8, 15, 6
        X = rng.normal(size=(N, rep_size))
        dX = rng.normal(size=(N, ncoords, rep_size))
        W = rng.normal(size=(rep_size, D))
        b = rng.uniform(size=(D,))
        Y = rng.normal(size=(N,))
        F = rng.normal(size=(N * ncoords + 1,))  # wrong

        with pytest.raises(ValueError, match=r"F\.shape"):
            full_gramian(X, dX, W, b, Y, F)


class TestGradientGramian:
    """Tests for rff_gradient_gramian_symm: force-only normal equations."""

    def test_shapes_and_dtypes(self) -> None:
        """Output shapes and dtypes are correct."""
        rng = np.random.default_rng(42)
        N, rep_size, D, ncoords = 8, 10, 20, 9
        X = rng.normal(size=(N, rep_size))
        dX = rng.normal(size=(N, ncoords, rep_size))
        W = rng.normal(size=(rep_size, D))
        b = rng.uniform(0, 2 * np.pi, size=(D,))
        F = rng.normal(size=(N * ncoords,))

        GtG, GtF = gradient_gramian(X, dX, W, b, F, chunk_size=3)

        assert GtG.shape == (D, D)
        assert GtF.shape == (D,)
        assert GtG.dtype == np.float64
        assert GtF.dtype == np.float64

    def test_symmetric(self) -> None:
        """GtG is symmetric."""
        rng = np.random.default_rng(42)
        N, rep_size, D, ncoords = 10, 12, 25, 6
        X = rng.normal(size=(N, rep_size))
        dX = rng.normal(size=(N, ncoords, rep_size))
        W = rng.normal(size=(rep_size, D))
        b = rng.uniform(0, 2 * np.pi, size=(D,))
        F = rng.normal(size=(N * ncoords,))

        GtG, _ = gradient_gramian(X, dX, W, b, F, chunk_size=4)

        np.testing.assert_allclose(GtG, GtG.T, rtol=1e-14, atol=1e-14)

    def test_matches_direct_computation(self) -> None:
        """GtG = G @ G.T and GtF = G @ F."""
        rng = np.random.default_rng(123)
        N, rep_size, D, ncoords = 6, 8, 15, 6
        X = rng.normal(size=(N, rep_size))
        dX = rng.normal(size=(N, ncoords, rep_size))
        W = rng.normal(size=(rep_size, D))
        b = rng.uniform(0, 2 * np.pi, size=(D,))
        F = rng.normal(size=(N * ncoords,))

        GtG_cpp, GtF_cpp = gradient_gramian(X, dX, W, b, F, chunk_size=3)
        G = gradient(X, dX, W, b)
        GtG_ref = G @ G.T
        GtF_ref = G @ F

        np.testing.assert_allclose(GtG_cpp, GtG_ref, rtol=1e-10, atol=1e-10)
        np.testing.assert_allclose(GtF_cpp, GtF_ref, rtol=1e-10, atol=1e-10)

    def test_chunk_invariance(self) -> None:
        """Different chunk sizes give identical results."""
        rng = np.random.default_rng(456)
        N, rep_size, D, ncoords = 10, 8, 15, 6
        X = rng.normal(size=(N, rep_size))
        dX = rng.normal(size=(N, ncoords, rep_size))
        W = rng.normal(size=(rep_size, D))
        b = rng.uniform(0, 2 * np.pi, size=(D,))
        F = rng.normal(size=(N * ncoords,))

        ref_g, ref_f = gradient_gramian(X, dX, W, b, F, chunk_size=1)
        g2, f2 = gradient_gramian(X, dX, W, b, F, chunk_size=5)
        g3, f3 = gradient_gramian(X, dX, W, b, F, chunk_size=1000)

        np.testing.assert_allclose(g2, ref_g, rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(f2, ref_f, rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(g3, ref_g, rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(f3, ref_f, rtol=1e-12, atol=1e-12)
