"""CudaFCHL18KRRModel: GPU-accelerated FCHL18 analytical KRR."""

from __future__ import annotations

import contextlib
import json
from contextlib import AbstractContextManager
from typing import TYPE_CHECKING, Any, Literal

import numpy as np
from numpy.typing import NDArray

from kernelforge.cuda import ext
from kernelforge.kernels.fchl18 import DEFAULT_PARAMS

from ._cuda_utils import check_device, device_context, no_grad, require
from ._utils import logger
from .base import BaseModel, pack_ragged, unpack_ragged

if TYPE_CHECKING:
    import torch

# --------------------------------------------------------------------------
# Optional imports
# --------------------------------------------------------------------------

# The facade takes three_body_weight_mode per call (no thread-global state).
with contextlib.suppress(ImportError):
    from kernelforge.cuda.kernels import fchl18 as _cuda_kernel

with contextlib.suppress(ImportError):
    _cuda_repr = ext("cuda_fchl18_repr")

_DEFAULT_KERNEL_PARAMS: dict[str, Any] = {
    **DEFAULT_PARAMS,
    # 0=product, 1=bond_norm_product, 2=bond_norm_exp_sum (see cuda_fchl18_kernel)
    "three_body_weight_mode": 0,
}

_TB_WEIGHT_MODE_ALIASES: dict[str, int] = {
    "product": 0,
    "legacy": 0,
    "bond_norm_product": 1,
    "bond_norm": 1,
    "bond_norm_exp_sum": 2,
    "bond_norm_exp": 2,
    "exp_sum": 2,
}


def _normalize_three_body_weight_mode(value: str | int) -> int:
    if isinstance(value, str):
        key = value.strip().lower()
        if key not in _TB_WEIGHT_MODE_ALIASES:
            msg = (
                f"unknown three_body_weight_mode {value!r}; "
                f"expected one of {sorted(_TB_WEIGHT_MODE_ALIASES)} or 0/1/2"
            )
            raise ValueError(msg)
        return _TB_WEIGHT_MODE_ALIASES[key]
    mode = int(value)
    if mode not in (0, 1, 2):
        msg = f"three_body_weight_mode must be 0, 1, or 2, got {mode}"
        raise ValueError(msg)
    return mode


def _cuda_kernel_kwargs(kernel_params: dict[str, Any]) -> dict[str, Any]:
    """Keyword arguments for kernelforge.cuda.kernels.fchl18 calls (weight mode normalised)."""
    _require_cuda_kernel()
    kp = dict(kernel_params)
    kp["three_body_weight_mode"] = _normalize_three_body_weight_mode(
        kp.get("three_body_weight_mode", 0)
    )
    return kp


DtypeName = Literal["float32", "float64"]


def _check_dtype(name: str, value: str) -> DtypeName:
    if value not in ("float32", "float64"):
        msg = f"{name} must be 'float32' or 'float64', got {value!r}"
        raise ValueError(msg)
    return value


def _require_torch() -> None:
    require()


def _require_cuda_kernel() -> None:
    require("cuda_fchl18_kernel")


def _require_cuda_repr() -> None:
    require("cuda_fchl18_repr")


def _pad_coords_z(
    coords_list: list[NDArray[np.float64]],
    z_list: list[NDArray[np.int32]],
    max_size: int,
    np_dtype: type[np.floating[Any]],
) -> tuple[NDArray[np.floating[Any]], NDArray[np.int32], NDArray[np.int32]]:
    nm = len(coords_list)
    coords = np.zeros((nm, max_size, 3), dtype=np_dtype)
    z = np.zeros((nm, max_size), dtype=np.int32)
    n = np.zeros(nm, dtype=np.int32)
    for i, (c, zi) in enumerate(zip(coords_list, z_list, strict=True)):
        na = len(zi)
        if na > max_size:
            msg = f"molecule {i} has {na} atoms > max_size={max_size}"
            raise ValueError(msg)
        coords[i, :na, :] = np.asarray(c, dtype=np_dtype)
        z[i, :na] = np.asarray(zi, dtype=np.int32)
        n[i] = na
    return coords, z, n


def _to_cuda(arr: NDArray[np.floating[Any]], dtype: Any) -> Any:  # noqa: ANN401
    import torch

    return torch.from_numpy(np.ascontiguousarray(arr, dtype=dtype)).cuda()


def _to_cuda_i32(arr: NDArray[np.int32]) -> Any:  # noqa: ANN401
    import torch

    return torch.from_numpy(np.ascontiguousarray(arr, dtype=np.int32)).cuda()


class CudaFCHL18KRRModel(BaseModel):
    """GPU FCHL18 Kernel Ridge Regression.

    Training and inference precision are independent:

    - ``dtype`` (default ``"float64"``) is used to assemble the kernel and
      solve for ``alpha``.  With ``use_rfp=True`` the fit stays on GPU for
      both float32 and float64 (``rfp_potrf`` / ``rfp_potrs``, UPLO=U; for
      float64 with ``n >= 1024`` and cuBLAS >= 13.7, ``rfp_potrf`` uses
      Ozaki-II FP64 emulation automatically, falling back to native FP64
      otherwise).
      Dense ``np.linalg.solve`` is used when ``use_rfp=False`` (float64 only).
    - ``infer_dtype`` (default ``"float64"``) is used by ``predict`` / MD.
      Training tensors and ``alpha`` are cast once after fit and cached on
      the GPU.  Set ``infer_dtype="float32"`` for faster MD.  Outputs are
      still returned as float64 numpy arrays.

    Mirrors ``FCHL18KRRModel`` training modes:
      - ``energy_only``      — ``kernel_symm`` / ``_symm_rfp``
      - ``force_only``       — ``kernel_hessian_symm_rfp``
      - ``energy_and_force`` — ``kernel_full_symm_rfp``

    ``kernel_params`` may include ``use_alchemy`` (default ``False``),
    ``alchemy_period_width`` and ``alchemy_group_width`` (both default ``1.6``)
    to enable the periodic-table alchemical kernel (same semantics as the CPU
    ``FCHL18KRRModel``). The fused matvec prediction path (used when there are
    more training than query molecules) is alchemy-aware, so alchemy needs no
    unfused fallback.

    ``device`` (default ``"cuda"``) selects the CUDA device used for training and
    prediction; it is saved with the model and can be overridden on load with
    ``load(path, device=...)``.
    """

    def __init__(
        self,
        sigma: float = 2.5,
        l2: float = 1e-8,
        max_size: int = 23,
        kernel_params: dict[str, Any] | None = None,
        use_rfp: bool = True,
        dtype: DtypeName = "float64",
        infer_dtype: DtypeName = "float64",
        device: str | torch.device = "cuda",
    ) -> None:
        _require_torch()
        _require_cuda_kernel()
        _require_cuda_repr()
        self.sigma = sigma
        self.l2 = l2
        self.max_size = max_size
        self.use_rfp = use_rfp
        self.dtype: DtypeName = _check_dtype("dtype", dtype)
        self.infer_dtype: DtypeName = _check_dtype("infer_dtype", infer_dtype)
        self.device = check_device(device)
        self.kernel_params: dict[str, Any] = (
            kernel_params if kernel_params is not None else dict(_DEFAULT_KERNEL_PARAMS)
        )
        self.is_fitted_ = False

    @property
    def _np_dtype(self) -> type[np.floating[Any]]:
        return np.float32 if self.dtype == "float32" else np.float64

    @property
    def _torch_dtype(self) -> Any:  # noqa: ANN401
        import torch

        return torch.float32 if self.dtype == "float32" else torch.float64

    @property
    def _infer_np_dtype(self) -> type[np.floating[Any]]:
        return np.float32 if self.infer_dtype == "float32" else np.float64

    @property
    def _infer_torch_dtype(self) -> Any:  # noqa: ANN401
        import torch

        return torch.float32 if self.infer_dtype == "float32" else torch.float64

    def _generate_repr(
        self,
        coords_list: list[NDArray[np.float64]],
        z_list: list[NDArray[np.int32]],
        cut_distance: float,
        *,
        repr_dtype: DtypeName | None = None,
    ) -> tuple[Any, Any, Any, Any, Any]:
        """Return (x, n, nn, coords_pad, z_pad) as CUDA tensors."""
        import torch

        dtype = repr_dtype or self.dtype
        np_dtype = np.float32 if dtype == "float32" else np.float64
        torch_dtype = torch.float32 if dtype == "float32" else torch.float64
        coords_np, z_np, n_np = _pad_coords_z(coords_list, z_list, self.max_size, np_dtype)
        coords_t = _to_cuda(coords_np, np_dtype)
        z_t = _to_cuda_i32(z_np)
        n_t = _to_cuda_i32(n_np)
        x_t, nn_t = _cuda_repr.generate(coords_t, z_t, n_t, cut_distance=cut_distance)
        if x_t.dtype != torch_dtype:
            x_t = x_t.to(dtype=torch_dtype)
            coords_t = coords_t.to(dtype=torch_dtype)
        return x_t, n_t, nn_t, coords_t, z_t

    def _cache_infer_tensors(self) -> None:
        """Keep train tensors + alpha on GPU in ``infer_dtype`` for MD."""
        import torch

        torch_dtype = self._infer_torch_dtype
        self._x_tr_infer = self._x_tr.to(dtype=torch_dtype).contiguous()
        self._coords_tr_infer = self._coords_tr.to(dtype=torch_dtype).contiguous()
        alpha_np = np.ascontiguousarray(self._alpha, dtype=self._infer_np_dtype)
        self._alpha_infer = torch.from_numpy(alpha_np).cuda().contiguous()

    def _train_tensors_infer(self) -> tuple[Any, Any, Any, Any, Any]:
        """Training-set CUDA tensors in ``infer_dtype`` for GPU inference."""
        x = getattr(self, "_x_tr_infer", None)
        coords = getattr(self, "_coords_tr_infer", None)
        if x is None or coords is None:
            self._cache_infer_tensors()
            x = self._x_tr_infer
            coords = self._coords_tr_infer
        return (x, self._n_tr, self._nn_tr, coords, self._z_tr)

    def _solve_rfp_gpu(self, K_rfp: Any, y: NDArray[np.float64], n: int) -> NDArray[np.float64]:  # noqa: ANN401
        """GPU RFP Cholesky solve (FCHL18 packing: TRANSR=N, UPLO=U).

        Uses the dtype of ``K_rfp`` (float32 or float64). For ``float64`` with
        ``n >= 1024`` and cuBLAS >= 13.7, ``rfp_potrf`` automatically uses
        Ozaki-II emulated FP64 GEMMs, falling back to native FP64 otherwise.
        """
        import torch

        from kernelforge._ext import cuda_global_kernels as _gext

        if K_rfp.dtype == torch.float64:
            np_dt: type[np.floating[Any]] = np.float64
            torch_dt = torch.float64
            use_oz = n >= 1024 and bool(_gext.oz_available())
            logger.debug(
                "CudaFCHL18KRRModel._solve_rfp_gpu: n=%d dtype=float64 ozaki=%s",
                n,
                use_oz,
            )
        else:
            if K_rfp.dtype != torch.float32:
                K_rfp = K_rfp.float()
            np_dt = np.float32
            torch_dt = torch.float32
        rhs = (
            torch.from_numpy(np.ascontiguousarray(y, dtype=np_dt))
            .to(device="cuda", dtype=torch_dt)
            .unsqueeze(-1)
            .contiguous()
        )
        info = _gext.rfp_potrf(K_rfp, n, l2=float(self.l2), uplo="U")
        if info != 0:
            msg = (
                f"rfp_potrf (CudaFCHL18KRRModel, dtype={self.dtype}): "
                f"Cholesky factorization failed (info={info})"
            )
            raise RuntimeError(msg)
        _gext.rfp_potrs(K_rfp, rhs, uplo="U")
        return rhs.squeeze(-1).detach().cpu().numpy().astype(np.float64)

    def _fit(
        self,
        coords_list: list[NDArray[np.float64]],
        z_list: list[NDArray[np.int32]],
        energies: NDArray[np.float64] | None,
        forces: NDArray[np.float64] | None,
    ) -> None:
        mode = self.training_mode_

        if self.dtype == "float32" and not self.use_rfp:
            msg = "dtype='float32' requires use_rfp=True (GPU rfp_potrf path)"
            raise ValueError(msg)

        # Force/EF kernels need cut_start >= 1.0. Resolve documented defaults into
        # _kp_fit so partial kernel_params overrides do not leave use_atm unset.
        kp = dict(_DEFAULT_KERNEL_PARAMS)
        kp.update(self.kernel_params)
        if mode in ("force_only", "energy_and_force"):
            kp["cut_start"] = max(float(kp.get("cut_start", 1.0)), 1.0)

        cut_distance = float(kp.get("cut_distance", 5.0))
        x, n, nn, coords, z = self._generate_repr(coords_list, z_list, cut_distance)

        self._x_tr = x
        self._n_tr = n
        self._nn_tr = nn
        self._coords_tr = coords
        self._z_tr = z
        self._R_tr = [np.asarray(r, dtype=np.float64) for r in coords_list]
        self._Z_tr = [np.asarray(zi, dtype=np.int32) for zi in z_list]
        self._n_train = len(coords_list)
        self._kp_fit = kp

        kp_cuda = _cuda_kernel_kwargs(kp)

        if mode == "energy_only":
            if energies is None:
                raise ValueError("energies must be provided for energy_only mode")
            self._y_train = np.asarray(energies, dtype=np.float64)
            if self.use_rfp:
                K_rfp = _cuda_kernel.kernel_symm_rfp(x, n, nn, sigma=self.sigma, **kp_cuda)
                self._alpha = self._solve_rfp_gpu(K_rfp, self._y_train, self._n_train)
            else:
                K = _cuda_kernel.kernel_symm(x, n, nn, sigma=self.sigma, **kp_cuda)
                K_np = K.detach().cpu().numpy().astype(np.float64)
                K_np[np.diag_indices_from(K_np)] += self.l2
                self._alpha = np.linalg.solve(K_np, self._y_train)

        elif mode == "force_only":
            if forces is None:
                raise ValueError("forces must be provided for force_only mode")
            # Gradient labels: the Hessian rows are +d2k/dR dR'.
            dY = -np.asarray(forces, dtype=np.float64).ravel()
            self._y_train = dY
            K_rfp = _cuda_kernel.kernel_hessian_symm_rfp(
                x,
                n,
                nn,
                coords,
                z,
                sigma=self.sigma,
                **kp_cuda,
            )
            n_force = int(dY.shape[0])
            self._alpha = self._solve_rfp_gpu(K_rfp, dY, n_force)

        else:  # energy_and_force
            if energies is None:
                raise ValueError("energies must be provided for energy_and_force mode")
            if forces is None:
                raise ValueError("forces must be provided for energy_and_force mode")
            dY = -np.asarray(forces, dtype=np.float64)
            y_tr = np.concatenate([np.asarray(energies, dtype=np.float64), dY.ravel()])
            self._y_train = y_tr
            if self.use_rfp:
                K_rfp = _cuda_kernel.kernel_full_symm_rfp(
                    x,
                    n,
                    nn,
                    coords,
                    z,
                    sigma=self.sigma,
                    **kp_cuda,
                )
                self._alpha = self._solve_rfp_gpu(K_rfp, y_tr, int(y_tr.shape[0]))
            else:
                K = _cuda_kernel.kernel_full_symm(
                    x,
                    n,
                    nn,
                    coords,
                    z,
                    sigma=self.sigma,
                    **kp_cuda,
                )
                K_np = K.detach().cpu().numpy().astype(np.float64)
                K_np[np.diag_indices_from(K_np)] += self.l2
                self._alpha = np.linalg.solve(K_np, y_tr)

        self._cache_infer_tensors()

    def _training_labels_and_predictions(
        self,
    ) -> dict[str, tuple[NDArray[np.float64], NDArray[np.float64]]]:
        y_pred = self._y_train - self.l2 * self._alpha
        mode = self.training_mode_
        n = self._n_train
        if mode == "energy_only":
            return {"energy": (self._y_train, y_pred)}
        if mode == "force_only":  # y_train = -F
            return {"force": (-self._y_train, -y_pred)}
        return {
            "energy": (self._y_train[:n], y_pred[:n]),
            "force": (-self._y_train[n:], -y_pred[n:]),
        }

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
        mode = self.training_mode_
        kp = self._kp_fit
        kp_cuda = _cuda_kernel_kwargs(kp)
        cut_distance = float(kp.get("cut_distance", 5.0))
        n_test = len(coords_list)

        x_te, n_te, nn_te, coords_te, z_te = self._generate_repr(
            coords_list, z_list, cut_distance, repr_dtype=self.infer_dtype
        )
        x_tr, n_tr, nn_tr, coords_tr, z_tr = self._train_tensors_infer()
        alpha_t = getattr(self, "_alpha_infer", None)
        if alpha_t is None:
            self._cache_infer_tensors()
            alpha_t = self._alpha_infer

        if mode == "energy_only":
            if compute_energy:
                E_pred = (
                    _cuda_kernel.kernel_matvec(
                        x_te,
                        n_te,
                        nn_te,
                        x_tr,
                        n_tr,
                        nn_tr,
                        alpha_t,
                        sigma=self.sigma,
                        **kp_cuda,
                    )
                    .detach()
                    .cpu()
                    .numpy()
                    .astype(np.float64)
                )
            else:
                E_pred = np.zeros(n_test, dtype=np.float64)

            if compute_forces:
                # Per-molecule gradients keep peak GPU memory O(n_atoms * n_train).
                F_parts: list[NDArray[np.float64]] = []
                for i in range(n_test):
                    G = _cuda_kernel.kernel_gradient(
                        x_te[i : i + 1],
                        n_te[i : i + 1],
                        nn_te[i : i + 1],
                        coords_te[i : i + 1],
                        z_te[i : i + 1],
                        x_tr,
                        n_tr,
                        nn_tr,
                        sigma=self.sigma,
                        **kp_cuda,
                    )
                    F_parts.append(
                        -(G @ alpha_t).reshape(-1).detach().cpu().numpy().astype(np.float64)
                    )
                F_pred = np.concatenate(F_parts)
            else:
                F_pred = np.empty(0, dtype=np.float64)

        elif mode == "force_only":
            if compute_forces:
                F_pred = -(
                    _cuda_kernel.kernel_hessian_matvec(
                        x_te,
                        n_te,
                        nn_te,
                        coords_te,
                        z_te,
                        x_tr,
                        n_tr,
                        nn_tr,
                        coords_tr,
                        z_tr,
                        alpha_t,
                        sigma=self.sigma,
                        **kp_cuda,
                    )
                    .detach()
                    .cpu()
                    .numpy()
                    .astype(np.float64)
                )
            else:
                F_pred = np.empty(0, dtype=np.float64)
            if compute_energy:
                # Force training fits H alpha = -F, so E = J_t alpha up to a constant.
                E_pred = (
                    _cuda_kernel.kernel_jacobian_t_matvec(
                        x_te,
                        n_te,
                        nn_te,
                        x_tr,
                        n_tr,
                        nn_tr,
                        coords_tr,
                        z_tr,
                        alpha_t,
                        sigma=self.sigma,
                        **kp_cuda,
                    )
                    .detach()
                    .cpu()
                    .numpy()
                    .astype(np.float64)
                )
            else:
                E_pred = np.zeros(n_test, dtype=np.float64)

        else:  # energy_and_force
            alpha_E = alpha_t[: self._n_train]
            alpha_F = alpha_t[self._n_train :]
            if compute_forces:
                E_t, F_block = _cuda_kernel.kernel_full_matvec(
                    x_te,
                    n_te,
                    nn_te,
                    coords_te,
                    z_te,
                    x_tr,
                    n_tr,
                    nn_tr,
                    coords_tr,
                    z_tr,
                    alpha_E,
                    alpha_F,
                    sigma=self.sigma,
                    compute_energy=compute_energy,
                    **kp_cuda,
                )
                E_pred = (
                    E_t.detach().cpu().numpy().astype(np.float64)
                    if compute_energy
                    else np.zeros(n_test, dtype=np.float64)
                )
                F_pred = -F_block.detach().cpu().numpy().astype(np.float64)
            elif compute_energy:
                # Scalar + jacᵀ matvecs — skip Hessian work when forces are unused.
                E_ee = _cuda_kernel.kernel_matvec(
                    x_te,
                    n_te,
                    nn_te,
                    x_tr,
                    n_tr,
                    nn_tr,
                    alpha_E,
                    sigma=self.sigma,
                    **kp_cuda,
                )
                E_ef = _cuda_kernel.kernel_jacobian_t_matvec(
                    x_te,
                    n_te,
                    nn_te,
                    x_tr,
                    n_tr,
                    nn_tr,
                    coords_tr,
                    z_tr,
                    alpha_F,
                    sigma=self.sigma,
                    **kp_cuda,
                )
                E_pred = (E_ee + E_ef).detach().cpu().numpy().astype(np.float64)
                F_pred = np.empty(0, dtype=np.float64)
            else:
                E_pred = np.zeros(n_test, dtype=np.float64)
                F_pred = np.empty(0, dtype=np.float64)

        return E_pred, F_pred

    def _arrays_to_save(self) -> dict[str, object]:
        return {
            "kp_fit": json.dumps(self._kp_fit),
            "alpha": self._alpha,
            "y_train": self._y_train,
            "x_tr": self._x_tr.detach().cpu().numpy(),
            "n_tr": self._n_tr.detach().cpu().numpy(),
            "nn_tr": self._nn_tr.detach().cpu().numpy(),
            "coords_tr": self._coords_tr.detach().cpu().numpy(),
            "z_tr": self._z_tr.detach().cpu().numpy(),
            **pack_ragged(self._R_tr, "R_tr"),
            **pack_ragged(self._Z_tr, "Z_tr"),
        }

    def _load_from_arrays(self, data: np.lib.npyio.NpzFile) -> None:
        import torch

        _require_torch()
        _require_cuda_kernel()
        _require_cuda_repr()
        self._kp_fit = json.loads(str(data["kp_fit"]))
        self._alpha = data["alpha"].astype(np.float64)
        self._y_train = data["y_train"].astype(np.float64)
        self._x_tr = torch.from_numpy(np.ascontiguousarray(data["x_tr"])).cuda()
        self._n_tr = torch.from_numpy(np.ascontiguousarray(data["n_tr"].astype(np.int32))).cuda()
        self._nn_tr = torch.from_numpy(np.ascontiguousarray(data["nn_tr"].astype(np.int32))).cuda()
        self._coords_tr = torch.from_numpy(np.ascontiguousarray(data["coords_tr"])).cuda()
        self._z_tr = torch.from_numpy(np.ascontiguousarray(data["z_tr"].astype(np.int32))).cuda()
        self._R_tr = unpack_ragged(data, "R_tr")
        self._Z_tr = unpack_ragged(data, "Z_tr")
        self._n_train = len(self._R_tr)
        self._cache_infer_tensors()
