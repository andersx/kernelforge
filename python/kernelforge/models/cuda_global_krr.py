"""CudaGlobalKRRModel: GPU-accelerated KRR using inverse-distance descriptors.

Architecture
------------
energy_and_force training:
  1. Build invdist X (N,M), dX (N,D,M) on GPU (float32) via cuda_invdist_repr.
  2. Call ``cuda_global_kernels.kernel_gaussian_full_symm_rfp`` (GPU, float32)
     to build K_full in RFP packed format (TRANSR=N, UPLO=L).
     BIG = N*(1+D); buffer size = BIG*(BIG+1)/2 floats (50% vs dense).
  3. Cholesky-factorize in-place with ``rfp_potrf`` (GPU, float32, cuSolver).
     Raises RuntimeError immediately if factorisation fails (info != 0).
  4. Triangular solve with ``rfp_potrs``.
  5. Pre-contract force coefficients on GPU:
     alpha_desc_F[n, m] = einsum('ndm,nd->nm', dX, alpha_F)
  6. Store X_train, alpha_E, alpha_desc_F as persistent float32 CUDA tensors.

energy_only training:
  1. Build invdist X (N,M) on GPU (float32) via cuda_invdist_repr.
  2. Call ``cuda_global_kernels.kernel_gaussian_symm_rfp`` (GPU, float32)
     to build the N*N kernel in RFP packed format.
  3. Cholesky-factorize in-place with ``cuda_global_kernels.rfp_potrf``
     (GPU, float32, cuSolver); fall back to CPU float64 if factorisation fails.
  4. Triangular solve with ``cuda_global_kernels.rfp_potrs``.
  5. Store X_train (float64) and alpha (float64) for CPU inference.

Inference:
  energy_and_force: ``cuda_global_kernels.kernel_gaussian_full_matvec`` (GPU).
  energy_only: ``global_kernels.kernel`` + Jacobian kernel (CPU).
"""

from __future__ import annotations

from typing import Any, cast

import numpy as np
from numpy.typing import NDArray

from .base import BaseModel, TrainingMode
from .global_krr import _build_repr  # CPU fallback for energy_only inference

# --------------------------------------------------------------------------
# Optional PyTorch import (needed for CUDA tensor operations)
# --------------------------------------------------------------------------
try:
    import torch as _torch  # noqa: F401

    _TORCH_AVAILABLE = True
except ImportError:
    _TORCH_AVAILABLE = False

# --------------------------------------------------------------------------
# CUDA extension import
# --------------------------------------------------------------------------
_CUDA_EXT_AVAILABLE = False
try:
    from kernelforge import linalg
    from kernelforge._ext import cuda_global_kernels as _ext

    _CUDA_EXT_AVAILABLE = True
except ImportError:
    pass

# --------------------------------------------------------------------------
# Optional GPU invdist repr
# --------------------------------------------------------------------------
_CUDA_INVDIST_AVAILABLE = False
try:
    from kernelforge._ext import cuda_invdist_repr as _cuda_invdist

    _CUDA_INVDIST_AVAILABLE = True
except ImportError:
    pass


def _require_cuda_ext() -> None:
    if not _CUDA_EXT_AVAILABLE:
        from kernelforge._cuda_hints import CUDA_EXT_HINT

        msg = f"cuda_global_kernels is not available.\n{CUDA_EXT_HINT}"
        raise ImportError(msg)


def _require_torch() -> None:
    if not _TORCH_AVAILABLE:
        msg = "PyTorch is required for CudaGlobalKRRModel.  pip install torch"
        raise ImportError(msg)


def _to_cuda(arr: NDArray[np.float32]) -> Any:  # noqa: ANN401
    """Return a contiguous float32 CUDA torch tensor from a numpy array."""
    import torch

    return torch.from_numpy(np.ascontiguousarray(arr, dtype=np.float32)).cuda()


def _compute_invdist_cuda(
    coords_list: list[NDArray[np.float64]],
    eps: float,
    with_gradients: bool,
) -> tuple[Any, Any]:
    """Build invdist X (and optionally dX) as float32 CUDA tensors.

    Falls back to CPU _build_repr + upload when cuda_invdist_repr is not
    available.  All molecules must have the same atom count.

    Returns
    -------
    X_cuda  : torch.Tensor (nm, M) float32 CUDA
    dX_cuda : torch.Tensor (nm, D, M) float32 CUDA, or None
    """
    import torch

    n_atoms_list = [len(c) for c in coords_list]
    if len(set(n_atoms_list)) > 1:
        msg = (
            "CudaGlobalKRRModel requires all molecules to have the same atom count. "
            f"Got: {sorted(set(n_atoms_list))}"
        )
        raise ValueError(msg)

    nm = len(coords_list)
    n_atoms = n_atoms_list[0]

    if _CUDA_INVDIST_AVAILABLE:
        coords_np = np.empty((nm, n_atoms, 3), dtype=np.float32)
        for i, c in enumerate(coords_list):
            coords_np[i] = c.astype(np.float32)
        coords_cuda = torch.from_numpy(coords_np).cuda()

        if with_gradients:
            X_cuda, dX_cuda = _cuda_invdist.inverse_distance_upper_and_jacobian(  # type: ignore[union-attr]
                coords_cuda, n_atoms, float(eps)
            )
            return X_cuda, dX_cuda
        else:
            X_cuda = _cuda_invdist.inverse_distance_upper(  # type: ignore[union-attr]
                coords_cuda, n_atoms, float(eps)
            )
            return X_cuda, None
    else:
        # CPU fallback: compute float64 then cast + upload
        X_np, dX_np = _build_repr(coords_list, eps, with_gradients=with_gradients)
        X_cuda = _to_cuda(X_np.astype(np.float32))
        dX_cuda = _to_cuda(dX_np.astype(np.float32)) if dX_np is not None else None
        return X_cuda, dX_cuda


class CudaGlobalKRRModel(BaseModel):
    """GPU-accelerated KRR model using inverse-distance global descriptors.

    Supports two training modes:

    ``energy_and_force``
        GPU float32 RFP kernel assembly (``kernel_gaussian_full_symm_rfp``)
        with in-place Cholesky via cuSolver (``rfp_potrf`` / ``rfp_potrs``).
        Uses 50% less VRAM than the equivalent dense matrix.  Raises
        ``RuntimeError`` immediately if the float32 factorisation fails.
        Inference runs entirely on GPU using the J^T·alpha contracted matvec.

    ``energy_only``
        GPU float32 RFP kernel assembly and in-place Cholesky solve via
        cuSolver (``rfp_potrf`` / ``rfp_potrs``).  Falls back to CPU float64
        if the float32 factorisation fails.  Inference uses the CPU
        ``global_kernels.kernel`` + Jacobian kernel path.

    **All molecules must have the same atom count.**

    Parameters
    ----------
    sigma : float
        Gaussian kernel length-scale.
    l2 : float
        L2 regularisation added to the kernel diagonal.
    eps : float
        Numerical floor for interatomic distances (default 1e-12).

    Examples
    --------
    >>> model = CudaGlobalKRRModel(sigma=3.0, l2=1e-8)
    >>> model.fit(coords_list, z_list, energies=E, forces=F)
    >>> E_pred, F_pred = model.predict(coords_test, z_test)
    >>> model.save("cuda_model.npz")
    >>> model2 = CudaGlobalKRRModel.load("cuda_model.npz")

    PyTorch interface (energy_and_force only, pre-computed float32 CUDA tensors):
    >>> E_t, F_t = model.predict_torch(X_te_cuda, dX_te_cuda)
    """

    def __init__(
        self,
        sigma: float = 3.0,
        l2: float = 1e-8,
        eps: float = 1e-12,
    ) -> None:
        _require_cuda_ext()
        _require_torch()
        self.sigma = sigma
        self.l2 = l2
        self.eps = eps
        self.is_fitted_ = False

    # ------------------------------------------------------------------
    # fit
    # ------------------------------------------------------------------

    def _fit(
        self,
        coords_list: list[NDArray[np.float64]],
        z_list: list[NDArray[np.int32]],
        energies: NDArray[np.float64] | None,
        forces: NDArray[np.float64] | None,
    ) -> None:
        import torch

        mode = self.training_mode_

        if mode not in ("energy_only", "force_only", "energy_and_force"):
            msg = (
                f"CudaGlobalKRRModel supports 'energy_only', 'force_only', and "
                f"'energy_and_force' training. Got '{mode}'."
            )
            raise NotImplementedError(msg)

        import time as _time

        def _t(label: str, t0: float) -> float:
            import torch as _tsync

            _tsync.cuda.synchronize()
            dt = _time.perf_counter() - t0
            print(f"  [CUDA-global] {label:<45s} {dt * 1000:8.2f} ms")
            return _time.perf_counter()

        t0 = _time.perf_counter()

        # ==================================================================
        # energy_only path
        # ==================================================================
        if mode == "energy_only":
            if energies is None:
                msg = "energies must be provided for energy_only mode"
                raise ValueError(msg)

            # Step 1: build invdist representation (no Jacobians needed)
            X_cuda, _ = _compute_invdist_cuda(coords_list, self.eps, with_gradients=False)
            N = len(coords_list)
            M = int(X_cuda.shape[1])
            self._n_train = N
            self._M = M
            t0 = _t("Step 1  build invdist repr (GPU)", t0)

            # Step 2: RFP kernel on GPU (float32)
            K_rfp = _ext.kernel_gaussian_symm_rfp(  # type: ignore[union-attr]
                X_cuda, float(self.sigma)
            )
            del X_cuda
            t0 = _t("Step 2  kernel_gaussian_symm_rfp (GPU)", t0)

            # Step 3: in-place Cholesky + triangular solve (GPU float32)
            info = _ext.rfp_potrf(K_rfp, N, float(self.l2))  # type: ignore[union-attr]
            if info != 0:
                # Float32 factorisation failed — fall back to CPU float64
                del K_rfp
                print(
                    f"  [CUDA-global] float32 RFP Cholesky failed (info={info}), "
                    f"falling back to CPU float64"
                )
                from kernelforge.kernels import global_ as global_kernels

                X_cpu, _ = _build_repr(coords_list, self.eps, with_gradients=False)
                K_rfp_cpu = global_kernels.kernel_symm_rfp(X_cpu, sigma=float(self.sigma))
                alpha_np: NDArray[np.float64] = linalg.solve_cholesky_rfp(
                    K_rfp_cpu, energies, l2=self.l2
                )
            else:
                rhs_gpu = (
                    torch.from_numpy(energies.astype(np.float32)).cuda().unsqueeze(-1)
                )  # (N, 1)
                _ext.rfp_potrs(K_rfp, rhs_gpu)  # type: ignore[union-attr]
                del K_rfp
                alpha_np = rhs_gpu.squeeze(-1).cpu().numpy().astype(np.float64)
                del rhs_gpu
                # Rebuild CPU float64 repr for the energy_only inference path.
                X_cpu, _ = _build_repr(coords_list, self.eps, with_gradients=False)
            t0 = _t("Step 3  rfp_potrf + rfp_potrs (GPU)", t0)

            # Store state for inference (CPU path) and save/load
            self._X_tr: NDArray[np.float64] = X_cpu
            self._alpha: NDArray[np.float64] = alpha_np
            self._y_train: NDArray[np.float64] = energies
            return

        # ==================================================================
        # force_only path (CPU Hessian kernels — no CUDA hessian_symm yet)
        # ==================================================================
        if mode == "force_only":
            if forces is None:
                msg = "forces must be provided for force_only mode"
                raise ValueError(msg)
            from kernelforge.kernels import global_ as global_kernels

            X_cpu, dX_cpu = _build_repr(coords_list, self.eps, with_gradients=True)
            if dX_cpu is None:
                msg = "dX is None in force_only mode — internal error"
                raise RuntimeError(msg)
            N = len(coords_list)
            M = int(X_cpu.shape[1])
            D = int(dX_cpu.shape[1])
            self._n_train = N
            self._M = M
            self._D = D
            t0 = _t("Step 1  build invdist repr (CPU f64)", t0)

            F_flat = forces.ravel()
            K_rfp = global_kernels.kernel_hessian_symm_rfp(X_cpu, dX_cpu, sigma=self.sigma)
            alpha_np = linalg.solve_cholesky_rfp(K_rfp, F_flat, l2=self.l2)
            alpha_desc = global_kernels.compute_alpha_desc(
                dX_cpu,
                alpha_np.reshape(N, D),
            )
            t0 = _t("Step 2  hessian_symm_rfp + cho_solve (CPU)", t0)

            self._X_tr = X_cpu
            self._dX_tr: NDArray[np.float64] | None = dX_cpu
            self._alpha = alpha_np
            self._alpha_desc: NDArray[np.float64] | None = alpha_desc
            self._y_train = F_flat
            return

        # ==================================================================
        # energy_and_force path
        # ==================================================================
        if energies is None:
            msg = "energies must be provided for energy_and_force mode"
            raise ValueError(msg)
        if forces is None:
            msg = "forces must be provided for energy_and_force mode"
            raise ValueError(msg)

        # ---- Step 1: build invdist representations (GPU, float32) ----
        X_cuda, dX_cuda = _compute_invdist_cuda(coords_list, self.eps, with_gradients=True)
        # X_cuda  : (N, M) float32 CUDA
        # dX_cuda : (N, D, M) float32 CUDA
        if dX_cuda is None:
            msg = "dX_cuda is None — internal error (with_gradients=True)"
            raise RuntimeError(msg)

        N = len(coords_list)
        M = int(X_cuda.shape[1])
        D = int(dX_cuda.shape[1])
        print(f"  [CUDA-global]   N={N}  M={M}  D={D}  BIG={N * (1 + D)}")
        self._n_train = N
        self._M = M
        self._D = D
        t0 = _t("Step 1  build invdist repr (GPU)", t0)

        # ---- Step 2: build K_full RFP on GPU (float32) ----
        BIG = N * (1 + D)
        K_rfp = _ext.kernel_gaussian_full_symm_rfp(  # type: ignore[union-attr]
            X_cuda, dX_cuda, float(self.sigma)
        )
        t0 = _t("Step 2  kernel_gaussian_full_symm_rfp (GPU)", t0)

        # ---- Step 3: GPU RFP Cholesky solve (float32) ----
        info = _ext.rfp_potrf(K_rfp, BIG, float(self.l2))  # type: ignore[union-attr]
        if info != 0:
            del K_rfp
            raise RuntimeError(
                f"rfp_potrf (energy_and_force): Cholesky factorization failed "
                f"(info={info}, leading minor of order {info} is not positive-definite). "
                f"Try increasing l2."
            )
        t0 = _t("Step 3a rfp_potrf (GPU)", t0)

        rhs_f32 = np.concatenate([energies, -forces.ravel()]).astype(np.float32)
        rhs_gpu = torch.from_numpy(rhs_f32).cuda().unsqueeze(-1)  # (BIG, 1)
        _ext.rfp_potrs(K_rfp, rhs_gpu)  # type: ignore[union-attr]
        del K_rfp
        alpha_gpu = rhs_gpu.squeeze(-1)
        del rhs_gpu
        t0 = _t("Step 3b rfp_potrs (GPU)", t0)

        # ---- Step 4: pre-contract force coefficients on GPU (float32) ----
        alpha_E_cuda = alpha_gpu[:N]
        alpha_F_cuda = alpha_gpu[N:].reshape(N, D)
        alpha_desc_F_cuda = torch.einsum("ndm,nd->nm", dX_cuda, alpha_F_cuda)
        del dX_cuda, alpha_F_cuda

        alpha_np = alpha_gpu.cpu().numpy().astype(np.float64)
        del alpha_gpu
        t0 = _t("Step 4  alpha_desc contraction (GPU)", t0)

        # ---- Step 5: store persistent CUDA tensors ----
        self._X_train_cuda: Any = X_cuda
        self._alpha_E_cuda: Any = alpha_E_cuda
        self._alpha_desc_F_cuda: Any = alpha_desc_F_cuda

        # For training score and save/load
        self._alpha = alpha_np
        self._y_train = np.concatenate([energies, -forces.ravel()]).astype(np.float64)

    # ------------------------------------------------------------------
    # predict
    # ------------------------------------------------------------------

    def _predict(
        self,
        coords_list: list[NDArray[np.float64]],
        z_list: list[NDArray[np.int32]],
        compute_energy: bool = True,
        compute_forces: bool = True,
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        n_test = len(coords_list)
        if not compute_energy and not compute_forces:
            return np.zeros(n_test, dtype=np.float64), np.empty(0, dtype=np.float64)
        if self.training_mode_ == "energy_only":
            return self._predict_energy_only(
                coords_list, z_list, compute_energy=compute_energy, compute_forces=compute_forces
            )
        if self.training_mode_ == "force_only":
            return self._predict_force_only(
                coords_list, z_list, compute_energy=compute_energy, compute_forces=compute_forces
            )
        return self._predict_energy_and_force(
            coords_list, z_list, compute_energy=compute_energy, compute_forces=compute_forces
        )

    def _predict_force_only(
        self,
        coords_list: list[NDArray[np.float64]],
        z_list: list[NDArray[np.int32]],
        compute_energy: bool = True,
        compute_forces: bool = True,
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """CPU inference matching GlobalKRRModel force_only (Hessian / J^T matvecs)."""
        from kernelforge.kernels import global_ as global_kernels

        n_test = len(coords_list)
        need_dX = compute_forces
        X_te, dX_te = _build_repr(coords_list, self.eps, with_gradients=need_dX)
        E_pred = np.zeros(n_test, dtype=np.float64)
        F_pred = np.empty(0, dtype=np.float64)
        if self._alpha_desc is not None:
            if compute_forces:
                if dX_te is None:
                    msg = "dX_te is None in force_only predict — internal error"
                    raise RuntimeError(msg)
                F_pred = global_kernels.kernel_hessian_matvec(
                    X_te,
                    dX_te,
                    self._X_tr,
                    self._alpha_desc,
                    sigma=self.sigma,
                ).ravel()
            if compute_energy:
                E_pred = -global_kernels.kernel_jacobian_t_matvec(
                    X_te,
                    self._X_tr,
                    self._alpha_desc,
                    sigma=self.sigma,
                )
        else:
            if self._dX_tr is None:
                msg = "dX_tr is None in force_only fallback — internal error"
                raise RuntimeError(msg)
            if compute_forces:
                if dX_te is None:
                    msg = "dX_te is None in force_only predict — internal error"
                    raise RuntimeError(msg)
                K_hess = global_kernels.kernel_hessian(
                    X_te,
                    dX_te,
                    self._X_tr,
                    self._dX_tr,
                    sigma=self.sigma,
                )
                F_pred = (K_hess @ self._alpha).ravel()
            if compute_energy:
                K_jt = global_kernels.kernel_jacobian_t(
                    X_te,
                    self._X_tr,
                    self._dX_tr,
                    sigma=self.sigma,
                )
                E_pred = -(K_jt @ self._alpha)
        return E_pred, F_pred

    def _predict_energy_only(
        self,
        coords_list: list[NDArray[np.float64]],
        z_list: list[NDArray[np.int32]],
        compute_energy: bool = True,
        compute_forces: bool = True,
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """CPU inference via kernel_gaussian + Jacobian kernel."""
        from kernelforge.kernels import global_ as global_kernels

        n_test = len(coords_list)
        X_te, dX_te = _build_repr(coords_list, self.eps, with_gradients=compute_forces)
        E_pred = np.zeros(n_test, dtype=np.float64)
        F_pred = np.empty(0, dtype=np.float64)
        if compute_energy:
            K_e = global_kernels.kernel(X_te, self._X_tr, sigma=float(self.sigma))
            E_pred = K_e @ self._alpha
        if compute_forces:
            if dX_te is None:
                msg = "dX_te is None in energy_only predict — internal error"
                raise RuntimeError(msg)
            K_jac = global_kernels.kernel_jacobian(
                X_te,
                dX_te,
                self._X_tr,
                sigma=float(self.sigma),
            )
            F_pred = (K_jac @ self._alpha).ravel()
        return E_pred, F_pred

    def _predict_energy_and_force(
        self,
        coords_list: list[NDArray[np.float64]],
        z_list: list[NDArray[np.int32]],
        compute_energy: bool = True,
        compute_forces: bool = True,
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        import time as _time

        import torch

        from kernelforge.kernels import global_ as global_kernels

        def _tp(label: str, t0: float) -> float:
            torch.cuda.synchronize()
            dt = _time.perf_counter() - t0
            print(f"  [predict] {label:<45s} {dt * 1000:8.2f} ms")
            return _time.perf_counter()

        n_test = len(coords_list)
        t0 = _time.perf_counter()

        if compute_forces:
            X_te_cuda, dX_te_cuda = _compute_invdist_cuda(
                coords_list, self.eps, with_gradients=True
            )
            if dX_te_cuda is None:
                msg = "dX_te_cuda is None — internal error"
                raise RuntimeError(msg)
            t0 = _tp("build invdist repr (GPU)", t0)

            E_cuda, F_cuda = _ext.kernel_gaussian_full_matvec(  # type: ignore[union-attr]
                X_te_cuda,
                dX_te_cuda,
                self._X_train_cuda,
                self._alpha_E_cuda,
                self._alpha_desc_F_cuda,
                float(self.sigma),
            )
            t0 = _tp("kernel_gaussian_full_matvec (GPU)", t0)

            E_pred = (
                E_cuda.cpu().numpy().astype(np.float64)
                if compute_energy
                else np.zeros(n_test, dtype=np.float64)
            )
            F_pred = F_cuda.cpu().numpy().astype(np.float64)
            return E_pred, F_pred

        # Energy without forces: scalar + jac_T (match full_matvec energy block).
        if not compute_energy:
            return np.zeros(n_test, dtype=np.float64), np.empty(0, dtype=np.float64)
        X_te, _ = _build_repr(coords_list, self.eps, with_gradients=False)
        X_tr = self._X_train_cuda.detach().cpu().numpy().astype(np.float64)
        alpha_E = self._alpha_E_cuda.detach().cpu().numpy().astype(np.float64)
        alpha_desc = self._alpha_desc_F_cuda.detach().cpu().numpy().astype(np.float64)
        E_pred = global_kernels.kernel(X_te, X_tr, sigma=float(self.sigma)) @ alpha_E
        E_pred = E_pred + global_kernels.kernel_jacobian_t_matvec(
            X_te,
            X_tr,
            alpha_desc,
            sigma=float(self.sigma),
        )
        t0 = _tp("EF energy-only (CPU scalar + jac_T)", t0)
        return E_pred, np.empty(0, dtype=np.float64)

    # ------------------------------------------------------------------
    # predict_torch — direct PyTorch tensor interface (energy_and_force only)
    # ------------------------------------------------------------------

    def predict_torch(
        self,
        X_te: Any,  # noqa: ANN401  # torch.Tensor (N_test, M) float32 CUDA
        dX_te: Any,  # noqa: ANN401  # torch.Tensor (N_test, D, M) float32 CUDA
    ) -> tuple[Any, Any]:
        """Predict E and F from pre-computed float32 CUDA tensors.

        Only available for models trained in ``energy_and_force`` mode.

        Accepts descriptor tensors already on GPU, bypassing invdist_repr and
        numpy conversions.  Returns float32 CUDA tensors.

        Note: returned energies are **baseline-subtracted** (same as ``_predict``).
        Forces are unaffected by the constant per-element baseline.

        Parameters
        ----------
        X_te : torch.Tensor, shape (N_test, M), float32 CUDA
        dX_te : torch.Tensor, shape (N_test, D, M), float32 CUDA

        Returns
        -------
        E_pred : torch.Tensor, shape (N_test,), float32 CUDA  (baseline-subtracted)
        F_pred : torch.Tensor, shape (N_test, D), float32 CUDA
        """
        if not self.is_fitted_:
            msg = "Model is not fitted. Call fit() first."
            raise RuntimeError(msg)
        if self.training_mode_ != "energy_and_force":
            msg = (
                "predict_torch is only available for energy_and_force models. "
                f"This model was trained in '{self.training_mode_}' mode."
            )
            raise RuntimeError(msg)

        return _ext.kernel_gaussian_full_matvec(  # type: ignore[union-attr]
            X_te,
            dX_te,
            self._X_train_cuda,
            self._alpha_E_cuda,
            self._alpha_desc_F_cuda,
            float(self.sigma),
        )

    # ------------------------------------------------------------------
    # Training score
    # ------------------------------------------------------------------

    def _training_labels_and_predictions(
        self,
    ) -> dict[str, tuple[NDArray[np.float64], NDArray[np.float64]]]:
        y_pred = self._y_train - self.l2 * self._alpha
        n = self._n_train
        if self.training_mode_ == "energy_only":
            return {"energy": (self._y_train, y_pred)}
        if self.training_mode_ == "force_only":
            return {"force": (self._y_train, y_pred)}
        # energy_and_force
        return {
            "energy": (self._y_train[:n], y_pred[:n]),
            # y_train[n:] = -F_train; undo sign for user-facing forces
            "force": (-self._y_train[n:], -y_pred[n:]),
        }

    # ------------------------------------------------------------------
    # Save / load
    # ------------------------------------------------------------------

    def _arrays_to_save(self) -> dict[str, object]:
        base: dict[str, object] = {
            "model_class": "CudaGlobalKRRModel",
            "training_mode": self.training_mode_,
            "sigma": self.sigma,
            "l2": self.l2,
            "eps": self.eps,
            "n_train": self._n_train,
            "M": self._M,
            "baseline_elements": self.baseline_elements_,
            "element_energies": self.element_energies_,
            "alpha": self._alpha,
            "y_train": self._y_train,
        }
        if self.training_mode_ == "energy_only":
            base["X_tr"] = self._X_tr  # float64, used for CPU inference
        elif self.training_mode_ == "force_only":
            base["D"] = self._D
            base["X_tr"] = self._X_tr
            base["dX_tr"] = self._dX_tr
            base["alpha_desc"] = self._alpha_desc
        else:
            # energy_and_force: store GPU inference state (float32 numpy copies)
            base["D"] = self._D
            base["X_train"] = self._X_train_cuda.cpu().numpy()
            base["alpha_E"] = self._alpha_E_cuda.cpu().numpy()
            base["alpha_desc_F"] = self._alpha_desc_F_cuda.cpu().numpy()
        return base

    def _load_from_arrays(self, data: np.lib.npyio.NpzFile) -> None:
        _require_cuda_ext()
        _require_torch()

        self.sigma = float(data["sigma"])
        self.l2 = float(data["l2"])
        self.eps = float(data["eps"]) if "eps" in data else 1e-12
        self.training_mode_: TrainingMode = cast(TrainingMode, str(data["training_mode"]))
        self.baseline_elements_ = data["baseline_elements"].astype(np.int32)
        self.element_energies_ = data["element_energies"].astype(np.float64)
        self._n_train = int(data["n_train"])
        self._M = int(data["M"])
        self._alpha = data["alpha"].astype(np.float64)
        self._y_train = (
            data["y_train"].astype(np.float64)
            if "y_train" in data
            else np.array([], dtype=np.float64)
        )

        if self.training_mode_ == "energy_only":
            self._X_tr = data["X_tr"].astype(np.float64)
        elif self.training_mode_ == "force_only":
            self._D = int(data["D"])
            self._X_tr = data["X_tr"].astype(np.float64)
            self._dX_tr = data["dX_tr"].astype(np.float64) if "dX_tr" in data else None
            self._alpha_desc = (
                data["alpha_desc"].astype(np.float64) if "alpha_desc" in data else None
            )
        else:
            # energy_and_force: reconstruct persistent CUDA tensors
            self._D = int(data["D"])
            X_train_np = data["X_train"].astype(np.float32)
            alpha_E_np = data["alpha_E"].astype(np.float32)
            alpha_desc_F_np = data["alpha_desc_F"].astype(np.float32)

            self._X_train_cuda = _to_cuda(X_train_np)
            self._alpha_E_cuda = _to_cuda(alpha_E_np)
            self._alpha_desc_F_cuda = _to_cuda(alpha_desc_F_np)
