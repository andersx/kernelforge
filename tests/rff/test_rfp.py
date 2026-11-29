"""RFP-packed Gramians (global and elemental) against their dense counterparts."""

import numpy as np

from kernelforge._ext.rff import (
    full_gramian,
    full_gramian_elemental,
    full_gramian_elemental_rfp,
    full_gramian_rfp,
    gradient_gramian,
    gradient_gramian_elemental,
    gradient_gramian_elemental_rfp,
    gradient_gramian_rfp,
    gramian,
    gramian_elemental,
    gramian_elemental_rfp,
    gramian_rfp,
)
from tests.rff._reference import rfp_to_full_np


class TestGramianRfp:
    """Tests for rff_gramian_symm_rfp: energy-only gramian in RFP storage."""

    def test_shape_and_dtype(self) -> None:
        """Output ZtZ_rfp has shape (D*(D+1)//2,) and dtype float64."""
        rng = np.random.default_rng(42)
        N, rep_size, D = 20, 15, 12
        X = rng.normal(size=(N, rep_size))
        W = rng.normal(size=(rep_size, D))
        b = rng.uniform(0, 2 * np.pi, size=(D,))
        Y = rng.normal(size=(N,))

        ZtZ_rfp, ZtY = gramian_rfp(X, W, b, Y, chunk_size=5)

        assert ZtZ_rfp.shape == (D * (D + 1) // 2,)
        assert ZtY.shape == (D,)
        assert ZtZ_rfp.dtype == np.float64
        assert ZtY.dtype == np.float64

    def test_rfp_matches_full_gramian(self) -> None:
        """Unpacked RFP gramian matches rff_gramian_symm output."""
        rng = np.random.default_rng(123)
        N, rep_size, D = 15, 10, 8
        X = rng.normal(size=(N, rep_size))
        W = rng.normal(size=(rep_size, D))
        b = rng.uniform(0, 2 * np.pi, size=(D,))
        Y = rng.normal(size=(N,))

        ZtZ_rfp, ZtY_rfp = gramian_rfp(X, W, b, Y, chunk_size=4)
        ZtZ_full, ZtY_full = gramian(X, W, b, Y, chunk_size=4)

        ZtZ_unpacked = rfp_to_full_np(ZtZ_rfp, D)
        np.testing.assert_allclose(ZtZ_unpacked, ZtZ_full, rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(ZtY_rfp, ZtY_full, rtol=1e-12, atol=1e-12)

    def test_chunk_invariance(self) -> None:
        """Different chunk sizes give same RFP output."""
        rng = np.random.default_rng(456)
        N, rep_size, D = 12, 8, 10
        X = rng.normal(size=(N, rep_size))
        W = rng.normal(size=(rep_size, D))
        b = rng.uniform(0, 2 * np.pi, size=(D,))
        Y = rng.normal(size=(N,))

        ref_rfp, ref_proj = gramian_rfp(X, W, b, Y, chunk_size=1)
        r2, p2 = gramian_rfp(X, W, b, Y, chunk_size=5)
        r3, p3 = gramian_rfp(X, W, b, Y, chunk_size=1000)

        np.testing.assert_allclose(r2, ref_rfp, rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(p2, ref_proj, rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(r3, ref_rfp, rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(p3, ref_proj, rtol=1e-12, atol=1e-12)


class TestGradientGramianRfp:
    """Tests for rff_gradient_gramian_symm_rfp: force-only gramian in RFP storage."""

    def test_shape_and_dtype(self) -> None:
        """Output GtG_rfp has shape (D*(D+1)//2,) and dtype float64."""
        rng = np.random.default_rng(42)
        N, rep_size, D, ncoords = 8, 10, 12, 6
        X = rng.normal(size=(N, rep_size))
        dX = rng.normal(size=(N, ncoords, rep_size))
        W = rng.normal(size=(rep_size, D))
        b = rng.uniform(0, 2 * np.pi, size=(D,))
        F = rng.normal(size=(N * ncoords,))

        GtG_rfp, GtF = gradient_gramian_rfp(X, dX, W, b, F, chunk_size=3)

        assert GtG_rfp.shape == (D * (D + 1) // 2,)
        assert GtF.shape == (D,)
        assert GtG_rfp.dtype == np.float64
        assert GtF.dtype == np.float64

    def test_rfp_matches_full_gradient_gramian(self) -> None:
        """Unpacked RFP matches rff_gradient_gramian_symm output."""
        rng = np.random.default_rng(123)
        N, rep_size, D, ncoords = 6, 8, 10, 6
        X = rng.normal(size=(N, rep_size))
        dX = rng.normal(size=(N, ncoords, rep_size))
        W = rng.normal(size=(rep_size, D))
        b = rng.uniform(0, 2 * np.pi, size=(D,))
        F = rng.normal(size=(N * ncoords,))

        GtG_rfp, GtF_rfp = gradient_gramian_rfp(X, dX, W, b, F, chunk_size=3)
        GtG_full, GtF_full = gradient_gramian(X, dX, W, b, F, chunk_size=3)

        GtG_unpacked = rfp_to_full_np(GtG_rfp, D)
        np.testing.assert_allclose(GtG_unpacked, GtG_full, rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(GtF_rfp, GtF_full, rtol=1e-12, atol=1e-12)

    def test_chunk_invariance(self) -> None:
        """Different chunk sizes give same RFP output."""
        rng = np.random.default_rng(456)
        N, rep_size, D, ncoords = 10, 8, 12, 6
        X = rng.normal(size=(N, rep_size))
        dX = rng.normal(size=(N, ncoords, rep_size))
        W = rng.normal(size=(rep_size, D))
        b = rng.uniform(0, 2 * np.pi, size=(D,))
        F = rng.normal(size=(N * ncoords,))

        ref_rfp, ref_f = gradient_gramian_rfp(X, dX, W, b, F, chunk_size=1)
        r2, f2 = gradient_gramian_rfp(X, dX, W, b, F, chunk_size=5)
        r3, f3 = gradient_gramian_rfp(X, dX, W, b, F, chunk_size=1000)

        np.testing.assert_allclose(r2, ref_rfp, rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(f2, ref_f, rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(r3, ref_rfp, rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(f3, ref_f, rtol=1e-12, atol=1e-12)


class TestFullGramianRfp:
    """Tests for rff_full_gramian_symm_rfp: energy+force gramian in RFP storage."""

    def test_shape_and_dtype(self) -> None:
        """Output ZtZ_rfp has shape (D*(D+1)//2,) and dtype float64."""
        rng = np.random.default_rng(42)
        N, rep_size, D, ncoords = 8, 10, 12, 6
        X = rng.normal(size=(N, rep_size))
        dX = rng.normal(size=(N, ncoords, rep_size))
        W = rng.normal(size=(rep_size, D))
        b = rng.uniform(0, 2 * np.pi, size=(D,))
        Y = rng.normal(size=(N,))
        F = rng.normal(size=(N * ncoords,))

        ZtZ_rfp, ZtY = full_gramian_rfp(X, dX, W, b, Y, F, energy_chunk=3, force_chunk=2)

        assert ZtZ_rfp.shape == (D * (D + 1) // 2,)
        assert ZtY.shape == (D,)
        assert ZtZ_rfp.dtype == np.float64
        assert ZtY.dtype == np.float64

    def test_rfp_matches_full_gramian(self) -> None:
        """Unpacked RFP matches rff_full_gramian_symm output."""
        rng = np.random.default_rng(123)
        N, rep_size, D, ncoords = 6, 8, 10, 6
        X = rng.normal(size=(N, rep_size))
        dX = rng.normal(size=(N, ncoords, rep_size))
        W = rng.normal(size=(rep_size, D))
        b = rng.uniform(0, 2 * np.pi, size=(D,))
        Y = rng.normal(size=(N,))
        F = rng.normal(size=(N * ncoords,))

        ZtZ_rfp, ZtY_rfp = full_gramian_rfp(
            X,
            dX,
            W,
            b,
            Y,
            F,
            energy_chunk=3,
            force_chunk=2,
        )
        ZtZ_full, ZtY_full = full_gramian(X, dX, W, b, Y, F, energy_chunk=3, force_chunk=2)

        ZtZ_unpacked = rfp_to_full_np(ZtZ_rfp, D)
        np.testing.assert_allclose(ZtZ_unpacked, ZtZ_full, rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(ZtY_rfp, ZtY_full, rtol=1e-12, atol=1e-12)

    def test_chunk_invariance(self) -> None:
        """Different chunk sizes give same RFP output."""
        rng = np.random.default_rng(456)
        N, rep_size, D, ncoords = 10, 8, 12, 6
        X = rng.normal(size=(N, rep_size))
        dX = rng.normal(size=(N, ncoords, rep_size))
        W = rng.normal(size=(rep_size, D))
        b = rng.uniform(0, 2 * np.pi, size=(D,))
        Y = rng.normal(size=(N,))
        F = rng.normal(size=(N * ncoords,))

        ref_rfp, ref_proj = full_gramian_rfp(
            X,
            dX,
            W,
            b,
            Y,
            F,
            energy_chunk=1,
            force_chunk=1,
        )
        r2, p2 = full_gramian_rfp(X, dX, W, b, Y, F, energy_chunk=5, force_chunk=3)
        r3, p3 = full_gramian_rfp(X, dX, W, b, Y, F, energy_chunk=100, force_chunk=100)

        np.testing.assert_allclose(r2, ref_rfp, rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(p2, ref_proj, rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(r3, ref_rfp, rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(p3, ref_proj, rtol=1e-12, atol=1e-12)


class TestGramianElementalRfp:
    """Tests for rff_gramian_elemental_rfp: energy-only elemental gramian in RFP."""

    @staticmethod
    def _make_data(
        rng: np.random.Generator, nmol: int, natoms: int, rep_size: int, D: int, nel: int
    ) -> tuple:
        X = rng.normal(size=(nmol, natoms, rep_size))
        Q = [rng.integers(0, nel, size=natoms).astype(np.int32) for _ in range(nmol)]
        W = rng.normal(size=(nel, rep_size, D))
        b = rng.uniform(0, 2 * np.pi, size=(nel, D))
        Y = rng.normal(size=nmol)
        return X, Q, W, b, Y

    def test_shape_and_dtype(self) -> None:
        """ZtZ_rfp has shape (D*(D+1)//2,) and dtype float64."""
        rng = np.random.default_rng(42)
        nmol, natoms, rep_size, D, nel = 10, 3, 10, 12, 2
        X, Q, W, b, Y = self._make_data(rng, nmol, natoms, rep_size, D, nel)

        ZtZ_rfp, ZtY = gramian_elemental_rfp(X, Q, W, b, Y, chunk_size=4)

        assert ZtZ_rfp.shape == (D * (D + 1) // 2,)
        assert ZtY.shape == (D,)
        assert ZtZ_rfp.dtype == np.float64
        assert ZtY.dtype == np.float64

    def test_rfp_matches_full_gramian(self) -> None:
        """Unpacked RFP matches rff_gramian_elemental output."""
        rng = np.random.default_rng(123)
        nmol, natoms, rep_size, D, nel = 8, 3, 8, 10, 2
        X, Q, W, b, Y = self._make_data(rng, nmol, natoms, rep_size, D, nel)

        ZtZ_rfp, ZtY_rfp = gramian_elemental_rfp(X, Q, W, b, Y, chunk_size=3)
        ZtZ_full, ZtY_full = gramian_elemental(X, Q, W, b, Y, chunk_size=3)

        ZtZ_unpacked = rfp_to_full_np(ZtZ_rfp, D)
        np.testing.assert_allclose(ZtZ_unpacked, ZtZ_full, rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(ZtY_rfp, ZtY_full, rtol=1e-12, atol=1e-12)

    def test_chunk_invariance(self) -> None:
        """Different chunk sizes give same RFP output."""
        rng = np.random.default_rng(456)
        nmol, natoms, rep_size, D, nel = 10, 3, 8, 10, 2
        X, Q, W, b, Y = self._make_data(rng, nmol, natoms, rep_size, D, nel)

        ref_rfp, ref_proj = gramian_elemental_rfp(X, Q, W, b, Y, chunk_size=1)
        r2, p2 = gramian_elemental_rfp(X, Q, W, b, Y, chunk_size=5)
        r3, p3 = gramian_elemental_rfp(X, Q, W, b, Y, chunk_size=1000)

        np.testing.assert_allclose(r2, ref_rfp, rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(p2, ref_proj, rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(r3, ref_rfp, rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(p3, ref_proj, rtol=1e-12, atol=1e-12)


class TestGradientGramianElementalRfp:
    """Tests for rff_gradient_gramian_elemental_rfp: force-only elemental gramian in RFP."""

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

    def test_shape_and_dtype(self) -> None:
        """GtG_rfp has shape (D*(D+1)//2,) and dtype float64."""
        rng = np.random.default_rng(42)
        nmol, natoms, rep_size, D, nel = 5, 3, 10, 12, 2
        X, dX, Q, W, b, F = self._make_data(rng, nmol, natoms, rep_size, D, nel)

        GtG_rfp, GtF = gradient_gramian_elemental_rfp(X, dX, Q, W, b, F, chunk_size=3)

        assert GtG_rfp.shape == (D * (D + 1) // 2,)
        assert GtF.shape == (D,)
        assert GtG_rfp.dtype == np.float64
        assert GtF.dtype == np.float64

    def test_rfp_matches_full_gradient_gramian(self) -> None:
        """Unpacked RFP matches rff_gradient_gramian_elemental output."""
        rng = np.random.default_rng(123)
        nmol, natoms, rep_size, D, nel = 6, 3, 8, 10, 2
        X, dX, Q, W, b, F = self._make_data(rng, nmol, natoms, rep_size, D, nel)

        GtG_rfp, GtF_rfp = gradient_gramian_elemental_rfp(X, dX, Q, W, b, F, chunk_size=3)
        GtG_full, GtF_full = gradient_gramian_elemental(X, dX, Q, W, b, F, chunk_size=3)

        GtG_unpacked = rfp_to_full_np(GtG_rfp, D)
        np.testing.assert_allclose(GtG_unpacked, GtG_full, rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(GtF_rfp, GtF_full, rtol=1e-12, atol=1e-12)

    def test_chunk_invariance(self) -> None:
        """Different chunk sizes give same RFP output."""
        rng = np.random.default_rng(456)
        nmol, natoms, rep_size, D, nel = 10, 3, 8, 10, 2
        X, dX, Q, W, b, F = self._make_data(rng, nmol, natoms, rep_size, D, nel)

        ref_rfp, ref_f = gradient_gramian_elemental_rfp(X, dX, Q, W, b, F, chunk_size=1)
        r2, f2 = gradient_gramian_elemental_rfp(X, dX, Q, W, b, F, chunk_size=5)
        r3, f3 = gradient_gramian_elemental_rfp(X, dX, Q, W, b, F, chunk_size=1000)

        np.testing.assert_allclose(r2, ref_rfp, rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(f2, ref_f, rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(r3, ref_rfp, rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(f3, ref_f, rtol=1e-12, atol=1e-12)


class TestFullGramianElementalRfp:
    """Tests for rff_full_gramian_elemental_rfp: energy+force elemental gramian in RFP."""

    @staticmethod
    def _make_data(
        rng: np.random.Generator, nmol: int, natoms: int, rep_size: int, D: int, nel: int
    ) -> tuple:
        X = rng.normal(size=(nmol, natoms, rep_size))
        dX = rng.normal(size=(nmol, natoms, rep_size, natoms, 3))
        Q = [rng.integers(0, nel, size=natoms).astype(np.int32) for _ in range(nmol)]
        W = rng.normal(size=(nel, rep_size, D))
        b = rng.uniform(0, 2 * np.pi, size=(nel, D))
        Y = rng.normal(size=nmol)
        ngrads = 3 * nmol * natoms
        F = rng.normal(size=ngrads)
        return X, dX, Q, W, b, Y, F

    def test_shape_and_dtype(self) -> None:
        """ZtZ_rfp has shape (D*(D+1)//2,) and dtype float64."""
        rng = np.random.default_rng(42)
        nmol, natoms, rep_size, D, nel = 5, 3, 10, 12, 2
        X, dX, Q, W, b, Y, F = self._make_data(rng, nmol, natoms, rep_size, D, nel)

        ZtZ_rfp, ZtY = full_gramian_elemental_rfp(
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

        assert ZtZ_rfp.shape == (D * (D + 1) // 2,)
        assert ZtY.shape == (D,)
        assert ZtZ_rfp.dtype == np.float64
        assert ZtY.dtype == np.float64

    def test_rfp_matches_full_gramian(self) -> None:
        """Unpacked RFP matches rff_full_gramian_elemental output."""
        rng = np.random.default_rng(123)
        nmol, natoms, rep_size, D, nel = 6, 3, 8, 10, 2
        X, dX, Q, W, b, Y, F = self._make_data(rng, nmol, natoms, rep_size, D, nel)

        ZtZ_rfp, ZtY_rfp = full_gramian_elemental_rfp(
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
        ZtZ_full, ZtY_full = full_gramian_elemental(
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

        ZtZ_unpacked = rfp_to_full_np(ZtZ_rfp, D)
        np.testing.assert_allclose(ZtZ_unpacked, ZtZ_full, rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(ZtY_rfp, ZtY_full, rtol=1e-12, atol=1e-12)

    def test_chunk_invariance(self) -> None:
        """Different chunk sizes give same RFP output."""
        rng = np.random.default_rng(456)
        nmol, natoms, rep_size, D, nel = 8, 3, 8, 10, 2
        X, dX, Q, W, b, Y, F = self._make_data(rng, nmol, natoms, rep_size, D, nel)

        ref_rfp, ref_proj = full_gramian_elemental_rfp(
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
        r2, p2 = full_gramian_elemental_rfp(X, dX, Q, W, b, Y, F, energy_chunk=5, force_chunk=3)
        r3, p3 = full_gramian_elemental_rfp(
            X,
            dX,
            Q,
            W,
            b,
            Y,
            F,
            energy_chunk=100,
            force_chunk=100,
        )

        np.testing.assert_allclose(r2, ref_rfp, rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(p2, ref_proj, rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(r3, ref_rfp, rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(p3, ref_proj, rtol=1e-12, atol=1e-12)
