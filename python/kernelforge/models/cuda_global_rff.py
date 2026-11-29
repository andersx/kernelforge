"""CudaGlobalRFFModel: GPU RFF using inverse-distance descriptors."""

from __future__ import annotations

import contextlib
from contextlib import AbstractContextManager
from typing import TYPE_CHECKING, Any

import numpy as np
from numpy.typing import NDArray

from kernelforge.cuda import ext

from ._cuda_utils import check_device, device_context, no_grad, require
from ._utils import StageTimer, logger
from .base import BaseModel

if TYPE_CHECKING:
    import torch
from .representations import compute_invdist

try:
    from kernelforge import linalg

    _rff_ext = ext("cuda_rff")
except ImportError:
    pass

with contextlib.suppress(ImportError):
    _kern_ext = ext("cuda_global_kernels")

_CUDA_INVDIST_AVAILABLE = False
try:
    _cuda_invdist = ext("cuda_invdist_repr")

    _CUDA_INVDIST_AVAILABLE = True
except ImportError:
    pass


def _require_cuda() -> None:
    require("cuda_rff", "cuda_global_kernels")


def _to_cuda(arr: NDArray[np.float32]) -> Any:  # noqa: ANN401
    import torch

    return torch.from_numpy(np.ascontiguousarray(arr, dtype=np.float32)).cuda()


def _compute_invdist_cuda(
    coords_list: list[NDArray[np.float64]],
    eps: float,
    with_gradients: bool = False,
) -> Any:  # noqa: ANN401
    import torch

    n_atoms_list = [len(c) for c in coords_list]
    if len(set(n_atoms_list)) > 1:
        msg = (
            "CudaGlobalRFFModel requires all molecules to have the same atom count. "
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
            return _cuda_invdist.generate_with_gradients(
                coords_cuda,
                n_atoms,
                eps=float(eps),
            )
        return _cuda_invdist.generate(
            coords_cuda,
            n_atoms,
            eps=float(eps),
        )

    X_np, dX_np = compute_invdist(coords_list, eps, with_gradients=with_gradients)
    X_cuda = _to_cuda(X_np.astype(np.float32))
    if with_gradients:
        if dX_np is None:
            msg = "dX is None in CUDA invdist fallback — internal error"
            raise RuntimeError(msg)
        return X_cuda, _to_cuda(dX_np.astype(np.float32))
    return X_cuda


class CudaGlobalRFFModel(BaseModel):
    """GPU Random Fourier Features model for inverse-distance global descriptors.

    Supports ``energy_only``, ``force_only``, and ``energy_and_force`` training.
    Energy and E+F accumulate normal equations on GPU in RFP packed format.
    Force-only uses the CPU gradient-gramian RFP path (no CUDA equivalent yet)
    and GPU predictors for inference.

    ``device`` (default ``"cuda"``) selects the CUDA device used for training and
    prediction; it is saved with the model and can be overridden on load with
    ``load(path, device=...)``.
    """

    def __init__(
        self,
        sigma: float = 3.0,
        l2: float = 1e-6,
        d_rff: int = 4096,
        seed: int = 42,
        eps: float = 1e-12,
        chunk_size: int = 256,
        device: str | torch.device = "cuda",
    ) -> None:
        self.sigma = sigma
        self.l2 = l2
        self.d_rff = d_rff
        self.seed = seed
        self.eps = eps
        self.chunk_size = chunk_size
        self.device = check_device(device)
        self.is_fitted_ = False

    def _fit(
        self,
        coords_list: list[NDArray[np.float64]],
        z_list: list[NDArray[np.int32]],
        energies: NDArray[np.float64] | None,
        forces: NDArray[np.float64] | None,
    ) -> None:
        _require_cuda()

        import torch

        _t = StageTimer("[CUDA-RFF]", cuda=True)

        mode = self.training_mode_
        if mode not in ("energy_only", "force_only", "energy_and_force"):
            msg = (
                "CudaGlobalRFFModel supports energy_only, force_only, and "
                "energy_and_force training."
            )
            raise NotImplementedError(msg)
        if mode in ("energy_only", "energy_and_force") and energies is None:
            msg = f"energies must be provided for {mode} mode"
            raise ValueError(msg)
        if mode in ("force_only", "energy_and_force") and forces is None:
            msg = f"forces must be provided for {mode} mode"
            raise ValueError(msg)
        F_flat: NDArray[np.float64] | None = forces.ravel() if forces is not None else None

        if mode in ("force_only", "energy_and_force"):
            X_cuda, dX_cuda = _compute_invdist_cuda(coords_list, self.eps, with_gradients=True)
        else:
            X_cuda = _compute_invdist_cuda(coords_list, self.eps)
            dX_cuda = None
        self._n_train = len(coords_list)
        self._M = int(X_cuda.shape[1])
        ncoords = int(dX_cuda.shape[1]) if dX_cuda is not None else 0
        logger.debug(
            f"[CUDA-RFF] N={self._n_train}  M={self._M}  d_rff={self.d_rff}  "
            f"ncoords={ncoords}  chunk_size={self.chunk_size}"
        )
        step1 = (
            "Step 1  build invdist repr + jacobian (GPU)"
            if mode in ("force_only", "energy_and_force")
            else "Step 1  build invdist repr (GPU)"
        )
        _t(step1)

        rng = np.random.default_rng(self.seed)
        W_np: NDArray[np.float32] = (
            rng.standard_normal((self._M, self.d_rff)) / self.sigma
        ).astype(np.float32)
        b_np: NDArray[np.float32] = rng.uniform(0.0, 2.0 * np.pi, self.d_rff).astype(np.float32)

        W_cuda = _to_cuda(W_np)
        b_cuda = _to_cuda(b_np)
        Y_cuda = _to_cuda(energies.astype(np.float32)) if energies is not None else None
        _t("Step 2  generate/upload RFF params + targets")

        self._f_train: NDArray[np.float64] = np.array([], dtype=np.float64)
        self._f_pred_train: NDArray[np.float64] = np.array([], dtype=np.float64)

        if mode == "force_only":
            if F_flat is None or dX_cuda is None:
                msg = "F_flat/dX missing in force_only fit — internal error"
                raise RuntimeError(msg)
            from kernelforge._ext import rff as _rff

            X_np = X_cuda.cpu().numpy().astype(np.float64)
            dX_np = dX_cuda.cpu().numpy().astype(np.float64)
            GtG_rfp, GtF = _rff.gradient_gramian_rfp(
                X_np,
                dX_np,
                W_np.astype(np.float64),
                b_np.astype(np.float64),
                F_flat,
            )
            _t("Step 3  gradient_gramian_rfp (CPU)")
            weights_np = linalg.solve_cholesky_rfp(GtG_rfp, GtF, l2=self.l2).astype(np.float32)
            weights_cuda = torch.from_numpy(weights_np).cuda().contiguous()
            _t("Step 4  solve_cholesky_rfp (CPU) + H2D weights")
            self._y_train = np.array([], dtype=np.float64)
            self._y_pred_train = np.array([], dtype=np.float64)
            f_pred_cuda = _rff_ext.predict_force(
                X_cuda,
                dX_cuda,
                W_cuda,
                b_cuda,
                weights_cuda,
                chunk_size=int(self.chunk_size),
            )
            self._f_train = F_flat
            # Force fits solve G^T w = F (energy -phi . w); predict_force is -G^T w.
            self._f_pred_train = -f_pred_cuda.cpu().numpy().astype(np.float64)
            _t("Step 5  train force prediction + D2H")
        elif mode == "energy_and_force":
            if F_flat is None or Y_cuda is None:
                msg = "F_flat/Y missing in energy_and_force fit — internal error"
                raise RuntimeError(msg)
            F_cuda = _to_cuda(F_flat.astype(np.float32))
            ZtZ_rfp, ZtY = _rff_ext.full_gramian_rfp(
                X_cuda,
                dX_cuda,
                W_cuda,
                b_cuda,
                Y_cuda,
                F_cuda,
                energy_chunk=int(self.chunk_size),
                gradient_chunk=int(self.chunk_size),
            )
            _t("Step 3  full_gramian_rfp (GPU, RFP)")
            rhs = ZtY.unsqueeze(-1)
            _t("Step 4a build RHS view")
            info = _kern_ext.rfp_potrf(ZtZ_rfp, int(self.d_rff), l2=float(self.l2))  # type: ignore[union-attr]
            if info != 0:
                msg = (
                    f"rfp_potrf (CudaGlobalRFFModel {mode}): Cholesky factorization failed "
                    f"(info={info}). Try increasing l2."
                )
                raise RuntimeError(msg)
            _kern_ext.rfp_potrs(ZtZ_rfp, rhs)  # type: ignore[union-attr]
            _t("Step 4b rfp_potrf + rfp_potrs (GPU)")
            weights_cuda = rhs.squeeze(-1).contiguous()
            y_pred_cuda = _rff_ext.predict_energy(
                X_cuda,
                W_cuda,
                b_cuda,
                weights_cuda,
                chunk_size=int(self.chunk_size),
            )
            _t("Step 5a train energy prediction (GPU)")
            f_pred_cuda = _rff_ext.predict_force(
                X_cuda,
                dX_cuda,
                W_cuda,
                b_cuda,
                weights_cuda,
                chunk_size=int(self.chunk_size),
            )
            self._f_train = F_flat
            # Force fits solve G^T w = F (energy -phi . w); predict_force is -G^T w.
            self._f_pred_train = -f_pred_cuda.cpu().numpy().astype(np.float64)
            _t("Step 5b train force prediction + D2H")
            assert energies is not None  # noqa: S101
            self._y_train = energies
            # Same convention as GlobalRFFModel: E = -(phi . w), F = G^T w = -dE/dR.
            self._y_pred_train = -y_pred_cuda.cpu().numpy().astype(np.float64)
            del F_cuda, ZtZ_rfp, ZtY, rhs
        else:
            if Y_cuda is None:
                msg = "Y_cuda is None in energy_only fit — internal error"
                raise RuntimeError(msg)
            ZtZ_rfp, ZtY = _rff_ext.gramian_rfp(
                X_cuda,
                W_cuda,
                b_cuda,
                Y_cuda,
                chunk_size=int(self.chunk_size),
            )
            _t("Step 3  gramian_rfp (GPU, RFP)")
            rhs = ZtY.unsqueeze(-1)
            _t("Step 4a build RHS view")
            info = _kern_ext.rfp_potrf(ZtZ_rfp, int(self.d_rff), l2=float(self.l2))  # type: ignore[union-attr]
            if info != 0:
                msg = (
                    f"rfp_potrf (CudaGlobalRFFModel {mode}): Cholesky factorization failed "
                    f"(info={info}). Try increasing l2."
                )
                raise RuntimeError(msg)
            _kern_ext.rfp_potrs(ZtZ_rfp, rhs)  # type: ignore[union-attr]
            _t("Step 4b rfp_potrf + rfp_potrs (GPU)")
            weights_cuda = rhs.squeeze(-1).contiguous()
            y_pred_cuda = _rff_ext.predict_energy(
                X_cuda,
                W_cuda,
                b_cuda,
                weights_cuda,
                chunk_size=int(self.chunk_size),
            )
            _t("Step 5a train energy prediction (GPU)")
            assert energies is not None  # noqa: S101
            self._y_train = energies
            self._y_pred_train = y_pred_cuda.cpu().numpy().astype(np.float64)
            del ZtZ_rfp, ZtY, rhs

        self._W_np = W_np
        self._b_np = b_np
        self._weights_np = weights_cuda.cpu().numpy().astype(np.float32)
        self._W_cuda = W_cuda
        self._b_cuda = b_cuda
        self._weights_cuda = weights_cuda
        _t("Step 6  D2H train outputs + store state")

        # Keep X only until training completes; prediction rebuilds descriptors.
        del X_cuda, dX_cuda, Y_cuda
        torch.cuda.synchronize()

    def _training_labels_and_predictions(
        self,
    ) -> dict[str, tuple[NDArray[np.float64], NDArray[np.float64]]]:
        if self.training_mode_ == "force_only":
            return {"force": (self._f_train, self._f_pred_train)}
        if self.training_mode_ == "energy_and_force":
            return {
                "energy": (self._y_train, self._y_pred_train),
                "force": (self._f_train, self._f_pred_train),
            }
        return {"energy": (self._y_train, self._y_pred_train)}

    def _device_context(self) -> AbstractContextManager[object]:
        return device_context(self.device)

    def _predict_context(self) -> AbstractContextManager[object]:
        return no_grad()

    def _predict(
        self,
        coords_list: list[NDArray[np.float64]],
        z_list: list[NDArray[np.int32]],
        compute_energy: bool = True,
        compute_forces: bool = True,
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        _require_cuda()

        _tp = StageTimer("[predict]", cuda=True)

        if self.training_mode_ not in ("energy_only", "force_only", "energy_and_force"):
            msg = (
                "CudaGlobalRFFModel supports energy_only, force_only, and "
                "energy_and_force prediction."
            )
            raise NotImplementedError(msg)

        need_gradients = compute_forces
        if need_gradients:
            X_cuda, dX_cuda = _compute_invdist_cuda(coords_list, self.eps, with_gradients=True)
            _tp("build invdist repr + jacobian (GPU)")
        else:
            X_cuda = _compute_invdist_cuda(coords_list, self.eps)
            dX_cuda = None
            _tp("build invdist repr (GPU)")
        if compute_energy:
            E_cuda = _rff_ext.predict_energy(
                X_cuda,
                self._W_cuda,
                self._b_cuda,
                self._weights_cuda,
                chunk_size=int(self.chunk_size),
            )
            _tp("predict_energy (GPU)")
            E_pred: NDArray[np.float64] = E_cuda.cpu().numpy().astype(np.float64)
            # predict_energy is phi . w and predict_force is -d(phi . w)/dR.
            # Energy-only training fits phi . w = E; force fits (force_only and
            # energy_and_force) fit G^T w = F, which makes the energy -(phi . w).
            if self.training_mode_ != "energy_only":
                E_pred = -E_pred
        else:
            E_pred = np.zeros(len(coords_list), dtype=np.float64)
        if need_gradients:
            F_cuda = _rff_ext.predict_force(
                X_cuda,
                dX_cuda,
                self._W_cuda,
                self._b_cuda,
                self._weights_cuda,
                chunk_size=int(self.chunk_size),
            )
            _tp("predict_force (GPU)")
            F_pred = F_cuda.cpu().numpy().astype(np.float64)
            if self.training_mode_ != "energy_only":
                F_pred = -F_pred  # the energy model is -(phi . w) after force training
        else:
            F_pred = np.empty(0, dtype=np.float64)
        _tp("D2H predictions")
        return E_pred, F_pred

    def _arrays_to_save(self) -> dict[str, object]:
        return {
            "weights": self._weights_cuda.cpu().numpy(),
            "W": self._W_cuda.cpu().numpy(),
            "b": self._b_cuda.cpu().numpy(),
            "n_train": self._n_train,
            "M": self._M,
            "y_train": self._y_train,
            "y_pred_train": self._y_pred_train,
            "f_train": getattr(self, "_f_train", np.array([], dtype=np.float64)),
            "f_pred_train": getattr(self, "_f_pred_train", np.array([], dtype=np.float64)),
        }

    def _load_from_arrays(self, data: np.lib.npyio.NpzFile) -> None:
        _require_cuda()
        self._n_train = int(data["n_train"])
        self._M = int(data["M"])
        self._y_train = data["y_train"].astype(np.float64)
        self._y_pred_train = data["y_pred_train"].astype(np.float64)
        self._f_train = data["f_train"].astype(np.float64)
        self._f_pred_train = data["f_pred_train"].astype(np.float64)

        self._W_np = data["W"].astype(np.float32)
        self._b_np = data["b"].astype(np.float32)
        self._weights_np = data["weights"].astype(np.float32)
        self._W_cuda = _to_cuda(self._W_np)
        self._b_cuda = _to_cuda(self._b_np)
        self._weights_cuda = _to_cuda(self._weights_np)
