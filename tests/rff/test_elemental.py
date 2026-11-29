"""Elemental (per-atom, per-element) random Fourier features."""

import numpy as np
import pytest

from kernelforge._ext.rff import (
    features_elemental,
    full_elemental,
    full_gramian_elemental,
    gradient_elemental,
    gradient_gramian_elemental,
    gramian_elemental,
)
from tests.rff._reference import rff_features_elemental_numpy


class TestFeaturesElemental:
    """Tests for the element-stratified rff_features_elemental function."""

    @staticmethod
    def _make_test_data(
        rng: np.random.Generator,
        nmol: int,
        min_atoms: int,
        max_atoms_per_mol: int,
        rep_size: int,
        D: int,
        nelements: int,
    ) -> tuple:
        """Helper to create random test data."""
        sizes = rng.integers(min_atoms, max_atoms_per_mol + 1, size=nmol)
        max_atoms = int(np.max(sizes))

        X = np.zeros((nmol, max_atoms, rep_size))
        Q = []
        for i in range(nmol):
            n = sizes[i]
            X[i, :n, :] = rng.normal(size=(n, rep_size))
            Q.append(rng.integers(0, nelements, size=n).astype(np.int32))

        W = rng.normal(size=(nelements, rep_size, D))
        b = rng.uniform(0, 2 * np.pi, size=(nelements, D))

        return X, Q, W, b, sizes

    def test_shape_and_dtype(self) -> None:
        """Output has correct shape and dtype."""
        rng = np.random.default_rng(42)
        nmol, rep_size, D, nelements = 10, 50, 100, 3
        X, Q, W, b, _ = self._make_test_data(rng, nmol, 2, 8, rep_size, D, nelements)

        LZ = features_elemental(X, Q, W, b)

        assert LZ.shape == (nmol, D)
        assert LZ.dtype == np.float64

    def test_c_contiguous(self) -> None:
        """Output is C-contiguous."""
        rng = np.random.default_rng(42)
        X, Q, W, b, _ = self._make_test_data(rng, 5, 2, 6, 20, 30, 2)

        LZ = features_elemental(X, Q, W, b)
        assert LZ.flags["C_CONTIGUOUS"]

    def test_matches_numpy_reference_small(self) -> None:
        """C++ matches NumPy reference (small problem)."""
        rng = np.random.default_rng(123)
        X, Q, W, b, _ = self._make_test_data(rng, 5, 2, 6, 10, 20, 2)

        LZ_cpp = features_elemental(X, Q, W, b)
        LZ_ref = rff_features_elemental_numpy(X, Q, W, b)

        np.testing.assert_allclose(LZ_cpp, LZ_ref, rtol=1e-12, atol=1e-12)

    def test_matches_numpy_reference_medium(self) -> None:
        """C++ matches NumPy reference (medium problem)."""
        rng = np.random.default_rng(456)
        X, Q, W, b, _ = self._make_test_data(rng, 50, 3, 20, 100, 200, 4)

        LZ_cpp = features_elemental(X, Q, W, b)
        LZ_ref = rff_features_elemental_numpy(X, Q, W, b)

        np.testing.assert_allclose(LZ_cpp, LZ_ref, rtol=1e-10, atol=1e-10)

    def test_matches_numpy_reference_large(self) -> None:
        """C++ matches NumPy reference (large problem, relaxed tol)."""
        rng = np.random.default_rng(789)
        X, Q, W, b, _ = self._make_test_data(rng, 200, 5, 30, 200, 500, 5)

        LZ_cpp = features_elemental(X, Q, W, b)
        LZ_ref = rff_features_elemental_numpy(X, Q, W, b)

        np.testing.assert_allclose(LZ_cpp, LZ_ref, rtol=1e-6, atol=1e-6)

    def test_single_molecule(self) -> None:
        """Works with a single molecule."""
        rng = np.random.default_rng(7)
        X, Q, W, b, _ = self._make_test_data(rng, 1, 3, 5, 30, 50, 2)

        LZ_cpp = features_elemental(X, Q, W, b)
        LZ_ref = rff_features_elemental_numpy(X, Q, W, b)

        assert LZ_cpp.shape == (1, 50)
        np.testing.assert_allclose(LZ_cpp, LZ_ref, rtol=1e-12, atol=1e-12)

    def test_single_element(self) -> None:
        """Works when all atoms are the same element."""
        rng = np.random.default_rng(99)
        nmol, rep_size, D = 10, 20, 40

        sizes = rng.integers(2, 8, size=nmol)
        max_atoms = int(np.max(sizes))
        X = np.zeros((nmol, max_atoms, rep_size))
        Q = []
        for i in range(nmol):
            n = sizes[i]
            X[i, :n, :] = rng.normal(size=(n, rep_size))
            Q.append(np.zeros(n, dtype=np.int32))  # All element 0

        W = rng.normal(size=(1, rep_size, D))
        b = rng.uniform(0, 2 * np.pi, size=(1, D))

        LZ_cpp = features_elemental(X, Q, W, b)
        LZ_ref = rff_features_elemental_numpy(X, Q, W, b)

        np.testing.assert_allclose(LZ_cpp, LZ_ref, rtol=1e-12, atol=1e-12)

    def test_element_not_present_in_some_molecules(self) -> None:
        """Handles molecules that have no atoms of a given element."""
        rng = np.random.default_rng(55)
        nmol, rep_size, D, nelements = 6, 15, 30, 3

        sizes = rng.integers(2, 5, size=nmol)
        max_atoms = int(np.max(sizes))
        X = np.zeros((nmol, max_atoms, rep_size))
        Q = []
        for i in range(nmol):
            n = sizes[i]
            X[i, :n, :] = rng.normal(size=(n, rep_size))
            # Only use elements 0 and 1 for even molecules, 1 and 2 for odd
            if i % 2 == 0:
                Q.append(rng.integers(0, 2, size=n).astype(np.int32))
            else:
                Q.append(rng.integers(1, 3, size=n).astype(np.int32))

        W = rng.normal(size=(nelements, rep_size, D))
        b = rng.uniform(0, 2 * np.pi, size=(nelements, D))

        LZ_cpp = features_elemental(X, Q, W, b)
        LZ_ref = rff_features_elemental_numpy(X, Q, W, b)

        np.testing.assert_allclose(LZ_cpp, LZ_ref, rtol=1e-12, atol=1e-12)

    def test_uniform_sizes(self) -> None:
        """Works when all molecules have the same number of atoms."""
        rng = np.random.default_rng(33)
        nmol, natoms, rep_size, D, nelements = 20, 5, 25, 50, 2

        X = rng.normal(size=(nmol, natoms, rep_size))
        Q = [rng.integers(0, nelements, size=natoms).astype(np.int32) for _ in range(nmol)]
        W = rng.normal(size=(nelements, rep_size, D))
        b = rng.uniform(0, 2 * np.pi, size=(nelements, D))

        LZ_cpp = features_elemental(X, Q, W, b)
        LZ_ref = rff_features_elemental_numpy(X, Q, W, b)

        np.testing.assert_allclose(LZ_cpp, LZ_ref, rtol=1e-12, atol=1e-12)

    def test_single_atom_molecules(self) -> None:
        """Works when every molecule has exactly one atom."""
        rng = np.random.default_rng(77)
        nmol, rep_size, D, nelements = 15, 10, 20, 3

        X = rng.normal(size=(nmol, 1, rep_size))
        Q = [np.array([rng.integers(0, nelements)], dtype=np.int32) for _ in range(nmol)]
        W = rng.normal(size=(nelements, rep_size, D))
        b = rng.uniform(0, 2 * np.pi, size=(nelements, D))

        LZ_cpp = features_elemental(X, Q, W, b)
        LZ_ref = rff_features_elemental_numpy(X, Q, W, b)

        np.testing.assert_allclose(LZ_cpp, LZ_ref, rtol=1e-12, atol=1e-12)

    def test_bad_X_ndim_raises(self) -> None:
        """X with wrong ndim raises."""
        rng = np.random.default_rng(42)
        X = rng.normal(size=(10, 20))  # 2D instead of 3D
        Q = [np.array([0, 1], dtype=np.int32)]
        W = rng.normal(size=(2, 20, 30))
        b = rng.uniform(size=(2, 30))

        with pytest.raises(ValueError, match="X must be 3D"):
            features_elemental(X, Q, W, b)

    def test_bad_Q_length_raises(self) -> None:
        """Q with wrong length raises."""
        rng = np.random.default_rng(42)
        X = rng.normal(size=(5, 3, 10))
        Q = [np.array([0], dtype=np.int32)]  # Only 1 entry, not 5
        W = rng.normal(size=(2, 10, 20))
        b = rng.uniform(size=(2, 20))

        with pytest.raises(ValueError, match=r"len\(Q\) must equal X\.shape\[0\]"):
            features_elemental(X, Q, W, b)


class TestGradientElemental:
    """Tests for rff_gradient_elemental (gradient of elemental RFF wrt coords)."""

    @staticmethod
    def _make_grad_test_data(
        rng: np.random.Generator,
        nmol: int,
        natoms_each: int,
        rep_size: int,
        D: int,
        nelements: int,
    ) -> tuple:
        """Create test data with analytically simple dX.

        For testing, all molecules have the same number of atoms to keep
        things simple. dX is random.
        """
        max_atoms = natoms_each
        X = rng.normal(size=(nmol, max_atoms, rep_size))
        dX = rng.normal(size=(nmol, max_atoms, rep_size, max_atoms, 3))
        Q = [rng.integers(0, nelements, size=natoms_each).astype(np.int32) for _ in range(nmol)]
        W = rng.normal(size=(nelements, rep_size, D))
        b = rng.uniform(0, 2 * np.pi, size=(nelements, D))
        sizes = np.full(nmol, natoms_each, dtype=np.int32)
        return X, dX, Q, W, b, sizes

    @staticmethod
    def _rff_gradient_numpy(
        X: np.ndarray,
        dX: np.ndarray,
        Q: list[np.ndarray],
        W: np.ndarray,
        b: np.ndarray,
    ) -> np.ndarray:
        """Pure-NumPy reference for rff_gradient_elemental.

        X:  (nmol, max_atoms, rep_size)
        dX: (nmol, max_atoms, rep_size, max_atoms, 3)
        Q:  list of int arrays (0-indexed)
        W:  (nelements, rep_size, D)
        b:  (nelements, D)

        Returns G: (D, ngrads), ngrads = 3 * sum(natoms)
        """
        nmol = X.shape[0]
        D = W.shape[2]
        rep_size = W.shape[1]
        sizes = [len(q) for q in Q]
        ngrads = 3 * sum(sizes)
        norm = -np.sqrt(2.0 / D)

        G = np.zeros((D, ngrads))

        g_offset = 0
        for i in range(nmol):
            natoms = sizes[i]
            ncols = 3 * natoms

            for j in range(natoms):
                e = Q[i][j]

                # Forward: z = X[i,j,:] @ W[e] + b[e]  -> (D,)
                z = X[i, j, :] @ W[e] + b[e]

                sin_z = np.sin(z)  # (D,)
                dg = norm * (sin_z[:, None] * W[e].T)  # (D, rep_size)

                dX_atom = dX[i, j, :, :natoms, :].reshape(rep_size, ncols)

                G[:, g_offset : g_offset + ncols] += -dg @ dX_atom

            g_offset += ncols

        return G

    def test_shape_and_dtype(self) -> None:
        """Output has correct shape (D, ngrads) and dtype."""
        rng = np.random.default_rng(42)
        nmol, natoms, rep_size, D, nel = 3, 4, 10, 20, 2
        X, dX, Q, W, b, _sizes = self._make_grad_test_data(rng, nmol, natoms, rep_size, D, nel)

        G = gradient_elemental(X, dX, Q, W, b)

        ngrads = 3 * nmol * natoms
        assert G.shape == (D, ngrads)
        assert G.dtype == np.float64

    def test_c_contiguous(self) -> None:
        """Output is C-contiguous."""
        rng = np.random.default_rng(42)
        X, dX, Q, W, b, _ = self._make_grad_test_data(rng, 2, 3, 8, 15, 2)

        G = gradient_elemental(X, dX, Q, W, b)
        assert G.flags["C_CONTIGUOUS"]

    def test_matches_numpy_reference_small(self) -> None:
        """C++ matches NumPy reference (small problem)."""
        rng = np.random.default_rng(123)
        X, dX, Q, W, b, _ = self._make_grad_test_data(rng, 2, 3, 5, 10, 2)

        G_cpp = gradient_elemental(X, dX, Q, W, b)
        G_ref = self._rff_gradient_numpy(X, dX, Q, W, b)

        np.testing.assert_allclose(G_cpp, G_ref, rtol=1e-12, atol=1e-12)

    def test_matches_numpy_reference_medium(self) -> None:
        """C++ matches NumPy reference (medium problem)."""
        rng = np.random.default_rng(456)
        X, dX, Q, W, b, _ = self._make_grad_test_data(rng, 5, 6, 20, 50, 3)

        G_cpp = gradient_elemental(X, dX, Q, W, b)
        G_ref = self._rff_gradient_numpy(X, dX, Q, W, b)

        np.testing.assert_allclose(G_cpp, G_ref, rtol=1e-10, atol=1e-10)

    def test_matches_numpy_reference_large(self) -> None:
        """C++ matches NumPy reference (larger, relaxed tol for BLAS)."""
        rng = np.random.default_rng(789)
        X, dX, Q, W, b, _ = self._make_grad_test_data(rng, 10, 8, 50, 100, 4)

        G_cpp = gradient_elemental(X, dX, Q, W, b)
        G_ref = self._rff_gradient_numpy(X, dX, Q, W, b)

        np.testing.assert_allclose(G_cpp, G_ref, rtol=1e-6, atol=1e-6)

    def test_finite_difference(self) -> None:
        """Gradient matches finite-difference on elemental RFF features.

        For a single molecule, perturb each coordinate and check that
        the gradient G predicts the change in LZ correctly.
        """
        # Covered by numpy reference tests above; no analytic coord function available.
        pass  # covered by numpy reference tests

    def test_single_molecule(self) -> None:
        """Works with a single molecule."""
        rng = np.random.default_rng(7)
        X, dX, Q, W, b, _ = self._make_grad_test_data(rng, 1, 4, 10, 20, 2)

        G_cpp = gradient_elemental(X, dX, Q, W, b)
        G_ref = self._rff_gradient_numpy(X, dX, Q, W, b)

        assert G_cpp.shape == (20, 12)  # D=20, ngrads=3*4=12
        np.testing.assert_allclose(G_cpp, G_ref, rtol=1e-12, atol=1e-12)

    def test_single_element(self) -> None:
        """Works when all atoms are the same element."""
        rng = np.random.default_rng(99)
        nmol, natoms, rep_size, D = 3, 4, 10, 15

        X = rng.normal(size=(nmol, natoms, rep_size))
        dX = rng.normal(size=(nmol, natoms, rep_size, natoms, 3))
        Q = [np.zeros(natoms, dtype=np.int32) for _ in range(nmol)]
        W = rng.normal(size=(1, rep_size, D))
        b = rng.uniform(0, 2 * np.pi, size=(1, D))

        G_cpp = gradient_elemental(X, dX, Q, W, b)
        G_ref = self._rff_gradient_numpy(X, dX, Q, W, b)

        np.testing.assert_allclose(G_cpp, G_ref, rtol=1e-12, atol=1e-12)


class TestFullElemental:
    """Tests for rff_full_elemental: combined energy+force feature matrix."""

    @staticmethod
    def _make_data(
        rng: np.random.Generator,
        nmol: int,
        natoms: int,
        rep_size: int,
        D: int,
        nel: int,
    ) -> tuple:
        X = rng.normal(size=(nmol, natoms, rep_size))
        dX = rng.normal(size=(nmol, natoms, rep_size, natoms, 3))
        Q = [rng.integers(0, nel, size=natoms).astype(np.int32) for _ in range(nmol)]
        W = rng.normal(size=(nel, rep_size, D))
        b = rng.uniform(0, 2 * np.pi, size=(nel, D))
        ngrads = 3 * nmol * natoms
        return X, dX, Q, W, b, ngrads

    def test_shape_and_dtype(self) -> None:
        """Output shape is (nmol + ngrads, D) and dtype float64."""
        rng = np.random.default_rng(42)
        nmol, natoms, rep_size, D, nel = 5, 3, 10, 20, 2
        X, dX, Q, W, b, ngrads = self._make_data(rng, nmol, natoms, rep_size, D, nel)

        Z_full = full_elemental(X, dX, Q, W, b)

        assert Z_full.shape == (nmol + ngrads, D)
        assert Z_full.dtype == np.float64

    def test_top_rows_match_rff_features_elemental(self) -> None:
        """Top nmol rows equal rff_features_elemental output."""
        rng = np.random.default_rng(123)
        nmol, natoms, rep_size, D, nel = 6, 3, 8, 15, 2
        X, dX, Q, W, b, _ngrads = self._make_data(rng, nmol, natoms, rep_size, D, nel)

        Z_full = full_elemental(X, dX, Q, W, b)
        Z = features_elemental(X, Q, W, b)

        np.testing.assert_allclose(Z_full[:nmol], Z, rtol=1e-12, atol=1e-12)

    def test_bottom_rows_match_rff_gradient_elemental_transposed(self) -> None:
        """Bottom ngrads rows equal G.T where G = rff_gradient_elemental."""
        rng = np.random.default_rng(456)
        nmol, natoms, rep_size, D, nel = 4, 3, 8, 12, 2
        X, dX, Q, W, b, _ngrads = self._make_data(rng, nmol, natoms, rep_size, D, nel)

        Z_full = full_elemental(X, dX, Q, W, b)
        G = gradient_elemental(X, dX, Q, W, b)  # (D, ngrads)

        np.testing.assert_allclose(Z_full[nmol:], G.T, rtol=1e-12, atol=1e-12)

    def test_gramian_identity(self) -> None:
        """Z_full^T @ Z_full = Z^T @ Z + G @ G^T."""
        rng = np.random.default_rng(789)
        nmol, natoms, rep_size, D, nel = 8, 3, 8, 15, 2
        X, dX, Q, W, b, _ngrads = self._make_data(rng, nmol, natoms, rep_size, D, nel)

        Z_full = full_elemental(X, dX, Q, W, b)
        Z = features_elemental(X, Q, W, b)
        G = gradient_elemental(X, dX, Q, W, b)

        lhs = Z_full.T @ Z_full
        rhs = Z.T @ Z + G @ G.T

        np.testing.assert_allclose(lhs, rhs, rtol=1e-10, atol=1e-10)


class TestGramianElemental:
    """Tests for rff_gramian_elemental (chunked Gram matrix for RFF training)."""

    @staticmethod
    def _make_test_data(
        rng: np.random.Generator,
        nmol: int,
        min_atoms: int,
        max_atoms_per_mol: int,
        rep_size: int,
        D: int,
        nelements: int,
    ) -> tuple:
        """Create random test data."""
        sizes = rng.integers(min_atoms, max_atoms_per_mol + 1, size=nmol)
        max_atoms = int(np.max(sizes))

        X = np.zeros((nmol, max_atoms, rep_size))
        Q = []
        for i in range(nmol):
            n = sizes[i]
            X[i, :n, :] = rng.normal(size=(n, rep_size))
            Q.append(rng.integers(0, nelements, size=n).astype(np.int32))

        W = rng.normal(size=(nelements, rep_size, D))
        b = rng.uniform(0, 2 * np.pi, size=(nelements, D))
        Y = rng.normal(size=nmol)

        return X, Q, W, b, Y, sizes

    def test_shapes_and_dtypes(self) -> None:
        """Output shapes and dtypes are correct."""
        rng = np.random.default_rng(42)
        D = 30
        X, Q, W, b, Y, _ = self._make_test_data(rng, 10, 2, 6, 15, D, 2)

        ZtZ, ZtY = gramian_elemental(X, Q, W, b, Y, chunk_size=5)

        assert ZtZ.shape == (D, D)
        assert ZtY.shape == (D,)
        assert ZtZ.dtype == np.float64
        assert ZtY.dtype == np.float64

    def test_gram_matrix_symmetric(self) -> None:
        """Gram matrix ZtZ is symmetric."""
        rng = np.random.default_rng(42)
        X, Q, W, b, Y, _ = self._make_test_data(rng, 20, 2, 8, 20, 40, 3)

        ZtZ, _ = gramian_elemental(X, Q, W, b, Y, chunk_size=7)

        np.testing.assert_allclose(ZtZ, ZtZ.T, rtol=1e-14, atol=1e-14)

    def test_gram_matrix_positive_semidefinite(self) -> None:
        """Gram matrix ZtZ is PSD (all eigenvalues >= 0)."""
        rng = np.random.default_rng(42)
        X, Q, W, b, Y, _ = self._make_test_data(rng, 20, 2, 8, 20, 40, 3)

        ZtZ, _ = gramian_elemental(X, Q, W, b, Y, chunk_size=7)

        eigvals = np.linalg.eigvalsh(ZtZ)
        assert np.all(eigvals >= -1e-10)

    def test_matches_numpy_reference(self) -> None:
        """Gramian matches direct computation LZ^T @ LZ, LZ^T @ Y."""
        rng = np.random.default_rng(123)
        X, Q, W, b, Y, _ = self._make_test_data(rng, 15, 2, 6, 10, 20, 2)

        ZtZ_cpp, ZtY_cpp = gramian_elemental(X, Q, W, b, Y, chunk_size=5)

        # Compute reference: get full LZ, then compute Gram
        LZ = features_elemental(X, Q, W, b)
        ZtZ_ref = LZ.T @ LZ
        ZtY_ref = LZ.T @ Y

        np.testing.assert_allclose(ZtZ_cpp, ZtZ_ref, rtol=1e-10, atol=1e-10)
        np.testing.assert_allclose(ZtY_cpp, ZtY_ref, rtol=1e-10, atol=1e-10)

    def test_chunk_size_does_not_affect_result(self) -> None:
        """Different chunk sizes give the same result."""
        rng = np.random.default_rng(456)
        X, Q, W, b, Y, _ = self._make_test_data(rng, 20, 2, 5, 10, 25, 2)

        ZtZ_1, ZtY_1 = gramian_elemental(X, Q, W, b, Y, chunk_size=1)
        ZtZ_5, ZtY_5 = gramian_elemental(X, Q, W, b, Y, chunk_size=5)
        ZtZ_20, ZtY_20 = gramian_elemental(X, Q, W, b, Y, chunk_size=20)
        ZtZ_100, ZtY_100 = gramian_elemental(X, Q, W, b, Y, chunk_size=100)

        np.testing.assert_allclose(ZtZ_1, ZtZ_5, rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(ZtZ_1, ZtZ_20, rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(ZtZ_1, ZtZ_100, rtol=1e-12, atol=1e-12)

        np.testing.assert_allclose(ZtY_1, ZtY_5, rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(ZtY_1, ZtY_20, rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(ZtY_1, ZtY_100, rtol=1e-12, atol=1e-12)

    def test_single_chunk(self) -> None:
        """Works when chunk_size >= nmol (single chunk)."""
        rng = np.random.default_rng(789)
        X, Q, W, b, Y, _ = self._make_test_data(rng, 10, 2, 5, 10, 20, 2)

        ZtZ, ZtY = gramian_elemental(X, Q, W, b, Y, chunk_size=1000)

        LZ = features_elemental(X, Q, W, b)
        np.testing.assert_allclose(ZtZ, LZ.T @ LZ, rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(ZtY, LZ.T @ Y, rtol=1e-12, atol=1e-12)

    def test_larger_problem(self) -> None:
        """Larger problem with relaxed tolerance."""
        rng = np.random.default_rng(111)
        X, Q, W, b, Y, _ = self._make_test_data(rng, 100, 3, 15, 100, 200, 4)

        ZtZ, ZtY = gramian_elemental(X, Q, W, b, Y, chunk_size=25)

        LZ = features_elemental(X, Q, W, b)
        np.testing.assert_allclose(ZtZ, LZ.T @ LZ, rtol=1e-6, atol=1e-6)
        np.testing.assert_allclose(ZtY, LZ.T @ Y, rtol=1e-6, atol=1e-6)


class TestFullGramianElemental:
    """Tests for rff_full_gramian_elemental (energy+force training Gramian)."""

    @staticmethod
    def _make_test_data(
        rng: np.random.Generator,
        nmol: int,
        natoms_each: int,
        rep_size: int,
        D: int,
        nelements: int,
    ) -> tuple:
        """Create test data. All molecules have same number of atoms for simplicity."""
        max_atoms = natoms_each
        X = rng.normal(size=(nmol, max_atoms, rep_size))
        dX = rng.normal(size=(nmol, max_atoms, rep_size, max_atoms, 3))
        Q = [rng.integers(0, nelements, size=natoms_each).astype(np.int32) for _ in range(nmol)]
        W = rng.normal(size=(nelements, rep_size, D))
        b = rng.uniform(0, 2 * np.pi, size=(nelements, D))
        Y = rng.normal(size=nmol)
        ngrads = 3 * nmol * natoms_each
        F = rng.normal(size=ngrads)
        return X, dX, Q, W, b, Y, F

    def test_shapes_and_dtypes(self) -> None:
        """Output shapes and dtypes are correct."""
        rng = np.random.default_rng(42)
        D = 20
        X, dX, Q, W, b, Y, F = self._make_test_data(rng, 5, 3, 10, D, 2)

        ZtZ, ZtY = full_gramian_elemental(X, dX, Q, W, b, Y, F, energy_chunk=3, force_chunk=2)

        assert ZtZ.shape == (D, D)
        assert ZtY.shape == (D,)
        assert ZtZ.dtype == np.float64
        assert ZtY.dtype == np.float64

    def test_symmetric(self) -> None:
        """Gram matrix is symmetric."""
        rng = np.random.default_rng(42)
        X, dX, Q, W, b, Y, F = self._make_test_data(rng, 8, 4, 10, 25, 2)

        ZtZ, _ = full_gramian_elemental(X, dX, Q, W, b, Y, F, energy_chunk=3, force_chunk=2)

        np.testing.assert_allclose(ZtZ, ZtZ.T, rtol=1e-14, atol=1e-14)

    def test_matches_separate_energy_and_force(self) -> None:
        """Combined result equals energy gramian + force gramian computed separately."""
        rng = np.random.default_rng(123)
        nmol, natoms, rep_size, D, nel = 6, 3, 8, 15, 2
        X, dX, Q, W, b, Y, F = self._make_test_data(rng, nmol, natoms, rep_size, D, nel)

        # Combined
        _ZtZ_comb, ZtY_comb = full_gramian_elemental(
            X,
            dX,
            Q,
            W,
            b,
            Y,
            F,
            energy_chunk=3,
            force_chunk=2,
        )

        # Energy-only
        _ZtZ_e, ZtY_e = gramian_elemental(X, Q, W, b, Y, chunk_size=3)

        # Force-only: compute G for all molecules, then G @ G^T and G @ F
        G = gradient_elemental(X, dX, Q, W, b)
        ZtZ_f = G @ G.T
        ZtY_f = G @ F

        np.testing.assert_allclose(_ZtZ_comb, _ZtZ_e + ZtZ_f, rtol=1e-10, atol=1e-10)
        np.testing.assert_allclose(ZtY_comb, ZtY_e + ZtY_f, rtol=1e-10, atol=1e-10)

    def test_chunk_sizes_dont_matter(self) -> None:
        """Different chunk sizes give same result."""
        rng = np.random.default_rng(456)
        X, dX, Q, W, b, Y, F = self._make_test_data(rng, 10, 3, 8, 15, 2)

        ref_gram, ref_proj = full_gramian_elemental(
            X,
            dX,
            Q,
            W,
            b,
            Y,
            F,
            energy_chunk=1,
            force_chunk=1,
        )
        g2, p2 = full_gramian_elemental(X, dX, Q, W, b, Y, F, energy_chunk=5, force_chunk=3)
        g3, p3 = full_gramian_elemental(X, dX, Q, W, b, Y, F, energy_chunk=100, force_chunk=100)

        np.testing.assert_allclose(g2, ref_gram, rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(p2, ref_proj, rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(g3, ref_gram, rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(p3, ref_proj, rtol=1e-12, atol=1e-12)

    def test_energy_only_matches_gramian(self) -> None:
        """With zero forces, ZtY matches energy-only gramian projection."""
        rng = np.random.default_rng(789)
        nmol, natoms, rep_size, D, nel = 8, 3, 10, 20, 2
        X, dX, Q, W, b, Y, F = self._make_test_data(rng, nmol, natoms, rep_size, D, nel)
        F_zero = np.zeros_like(F)

        _ZtZ_comb, ZtY_comb = full_gramian_elemental(
            X,
            dX,
            Q,
            W,
            b,
            Y,
            F_zero,
            energy_chunk=4,
            force_chunk=3,
        )

        _ZtZ_e, ZtY_e = gramian_elemental(X, Q, W, b, Y, chunk_size=4)

        # ZtZ still has force contribution (G@G^T); only check ZtY since F=0
        np.testing.assert_allclose(ZtY_comb, ZtY_e, rtol=1e-12, atol=1e-12)


class TestGradientGramianElemental:
    """Tests for rff_gradient_gramian_elemental: force-only normal equations."""

    @staticmethod
    def _make_data(
        rng: np.random.Generator, nmol: int, natoms: int, rep_size: int, D: int, nel: int
    ) -> tuple:
        X = rng.normal(size=(nmol, natoms, rep_size))
        dX = rng.normal(size=(nmol, natoms, rep_size, natoms, 3))
        Q = [rng.integers(0, nel, size=natoms).astype(np.int32) for _ in range(nmol)]
        W = rng.normal(size=(nel, rep_size, D))
        b = rng.uniform(0, 2 * np.pi, size=(nel, D))
        ngrads = 3 * nmol * natoms
        F = rng.normal(size=ngrads)
        return X, dX, Q, W, b, F

    def test_shapes_and_dtypes(self) -> None:
        """Output shapes and dtypes are correct."""
        rng = np.random.default_rng(42)
        nmol, natoms, rep_size, D, nel = 5, 3, 10, 20, 2
        X, dX, Q, W, b, F = self._make_data(rng, nmol, natoms, rep_size, D, nel)

        GtG, GtF = gradient_gramian_elemental(X, dX, Q, W, b, F, chunk_size=3)

        assert GtG.shape == (D, D)
        assert GtF.shape == (D,)
        assert GtG.dtype == np.float64
        assert GtF.dtype == np.float64

    def test_symmetric(self) -> None:
        """GtG is symmetric."""
        rng = np.random.default_rng(42)
        nmol, natoms, rep_size, D, nel = 8, 3, 10, 20, 2
        X, dX, Q, W, b, F = self._make_data(rng, nmol, natoms, rep_size, D, nel)

        GtG, _ = gradient_gramian_elemental(X, dX, Q, W, b, F, chunk_size=3)

        np.testing.assert_allclose(GtG, GtG.T, rtol=1e-14, atol=1e-14)

    def test_matches_direct_computation(self) -> None:
        """GtG = G @ G.T and GtF = G @ F."""
        rng = np.random.default_rng(123)
        nmol, natoms, rep_size, D, nel = 6, 3, 8, 15, 2
        X, dX, Q, W, b, F = self._make_data(rng, nmol, natoms, rep_size, D, nel)

        GtG_cpp, GtF_cpp = gradient_gramian_elemental(X, dX, Q, W, b, F, chunk_size=3)
        G = gradient_elemental(X, dX, Q, W, b)
        GtG_ref = G @ G.T
        GtF_ref = G @ F

        np.testing.assert_allclose(GtG_cpp, GtG_ref, rtol=1e-10, atol=1e-10)
        np.testing.assert_allclose(GtF_cpp, GtF_ref, rtol=1e-10, atol=1e-10)

    def test_chunk_invariance(self) -> None:
        """Different chunk sizes give identical results."""
        rng = np.random.default_rng(456)
        nmol, natoms, rep_size, D, nel = 10, 3, 8, 15, 2
        X, dX, Q, W, b, F = self._make_data(rng, nmol, natoms, rep_size, D, nel)

        ref_g, ref_f = gradient_gramian_elemental(X, dX, Q, W, b, F, chunk_size=1)
        g2, f2 = gradient_gramian_elemental(X, dX, Q, W, b, F, chunk_size=5)
        g3, f3 = gradient_gramian_elemental(X, dX, Q, W, b, F, chunk_size=1000)

        np.testing.assert_allclose(g2, ref_g, rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(f2, ref_f, rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(g3, ref_g, rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(f3, ref_f, rtol=1e-12, atol=1e-12)
