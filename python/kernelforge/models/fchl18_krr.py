"""FCHL18KRRModel: FCHL18 analytical Kernel Ridge Regression model."""

from __future__ import annotations

import json
from typing import Any, cast

import numpy as np
from numpy.typing import NDArray

from kernelforge import linalg
from kernelforge.kernels import fchl18 as fchl18_kernel
from kernelforge.representations import fchl18 as fchl18_repr

from .base import BaseModel, TrainingMode
from .representations import compute_fchl18

# Default FCHL18 kernel hyperparameters matching the examples
_DEFAULT_KERNEL_PARAMS: dict[str, Any] = {
    "two_body_scaling": np.sqrt(8),
    "three_body_scaling": 1.6,
    "two_body_width": 0.2,
    "three_body_width": np.pi,
    "two_body_power": 4.0,
    "three_body_power": 2.0,
    "cut_start": 1.0,
    "cut_distance": 5.0,
    "fourier_order": 1,
    "use_atm": True,
}


class FCHL18KRRModel(BaseModel):
    """Kernel Ridge Regression model using the FCHL18 analytical kernel.

    Supports three training modes (inferred automatically from inputs):
      - ``energy_only``      — train on energies, predict E + F via gradient kernel
      - ``force_only``       — train on forces,   predict F + E via Hessian kernel
      - ``energy_and_force`` — train on E + F jointly via the full combined kernel

    .. note::
        The FCHL18 Hessian / full kernels (used in ``force_only`` and
        ``energy_and_force`` modes) require ``cut_start >= 1.0``. This is
        enforced automatically when those modes are detected. ``use_atm``
        is honored from ``kernel_params`` (default ``True``).

    Parameters
    ----------
    sigma : float
        Gaussian kernel length-scale.
    l2 : float
        L2 regularisation strength. The Hessian kernel is only numerically
        PSD; values around 1e-4 are typically needed for Cholesky stability
        in force-only / energy+force modes.
    max_size : int
        Padding dimension for FCHL18 representations (must be >= max atoms
        in any molecule).
    kernel_params : dict, optional
        FCHL18 kernel hyperparameters. Overrides the defaults listed above.
        Periodic-table alchemy is enabled with ``use_alchemy=True`` (default
        ``False``); ``alchemy_period_width`` and ``alchemy_group_width`` (both
        default ``1.6``) set the Gaussian widths along periods and groups.

    Examples
    --------
    >>> model = FCHL18KRRModel(sigma=2.5, l2=1e-8, max_size=9)
    >>> model.fit(coords_list, z_list, energies=E, forces=F)
    >>> E_pred, F_pred = model.predict(coords_test, z_test)
    >>> model.save("fchl18_model.npz")
    >>> model2 = FCHL18KRRModel.load("fchl18_model.npz")
    """

    # Trained dual coefficients. Annotated explicitly so that the mixed
    # return types of the solvers (np.linalg.solve vs.
    # linalg.solve_cholesky_rfp) do not widen the inferred dtype union.
    _alpha: NDArray[np.float64]

    def __init__(
        self,
        sigma: float = 2.5,
        l2: float = 1e-8,
        max_size: int = 23,
        kernel_params: dict[str, Any] | None = None,
    ) -> None:
        self.sigma = sigma
        self.l2 = l2
        self.max_size = max_size
        self.kernel_params: dict[str, Any] = (
            kernel_params if kernel_params is not None else dict(_DEFAULT_KERNEL_PARAMS)
        )
        self.is_fitted_ = False

    # ------------------------------------------------------------------
    # Internal fit
    # ------------------------------------------------------------------

    def _fit(
        self,
        coords_list: list[NDArray[np.float64]],
        z_list: list[NDArray[np.int32]],
        energies: NDArray[np.float64] | None,
        forces: NDArray[np.float64] | None,
    ) -> None:
        mode = self.training_mode_

        # Force/EF kernels need cut_start >= 1.0 (soft-cutoff Hessian region).
        # Resolve documented defaults into _kp_fit so partial kernel_params overrides
        # (e.g. only use_alchemy) do not leave use_atm unset for hessian/full paths.
        kp = dict(_DEFAULT_KERNEL_PARAMS)
        kp.update(self.kernel_params)
        if mode in ("force_only", "energy_and_force"):
            kp["cut_start"] = max(float(kp.get("cut_start", 1.0)), 1.0)

        cut_distance = float(kp.get("cut_distance", 5.0))

        x, n_atoms, n_neighbors, coords_f64, z_f64 = compute_fchl18(
            coords_list, z_list, max_size=self.max_size, cut_distance=cut_distance
        )

        # Store training data for prediction
        self._x_tr = x
        self._n_tr = n_atoms
        self._nn_tr = n_neighbors
        self._R_tr = coords_f64  # raw coords needed for gradient/Hessian kernels
        self._Z_tr = z_f64
        self._n_train = len(coords_list)
        self._n_atoms_per_mol = n_atoms  # (n_train,) int32
        self._kp_fit = kp  # save resolved kernel params

        if mode == "energy_only":
            if energies is None:
                msg = "energies must be provided for energy_only mode"
                raise ValueError(msg)
            K_tr = fchl18_kernel.kernel_symm(
                x,
                n_atoms,
                n_neighbors,
                sigma=self.sigma,
                **kp,
            )
            K_tr[np.diag_indices_from(K_tr)] += self.l2
            self._y_train = energies
            # np.linalg.solve is stubbed as returning dtype[floating[Any]];
            # asarray is a no-op here but fixes up the declared dtype.
            self._alpha = np.asarray(np.linalg.solve(K_tr, energies), dtype=np.float64)

        elif mode == "force_only":
            if forces is None:
                msg = "forces must be provided for force_only mode"
                raise ValueError(msg)
            F_flat = forces.ravel()
            K_rfp = fchl18_kernel.kernel_hessian_symm_rfp(
                coords_f64,
                z_f64,
                sigma=self.sigma,
                **kp,
            )
            self._y_train = F_flat
            self._alpha = linalg.solve_cholesky_rfp(K_rfp, F_flat, l2=self.l2)

        else:  # energy_and_force
            if energies is None:
                msg = "energies must be provided for energy_and_force mode"
                raise ValueError(msg)
            if forces is None:
                msg = "forces must be provided for energy_and_force mode"
                raise ValueError(msg)
            # Forces stored with negated sign: full kernel uses +dK/dR convention
            F_neg = -forces  # (n_train, n_atoms*3)
            y_tr = np.concatenate([energies, F_neg.ravel()])
            K = fchl18_kernel.kernel_full_symm(coords_f64, z_f64, sigma=self.sigma, **kp)
            K[np.diag_indices_from(K)] += self.l2
            self._y_train = y_tr
            self._alpha = np.linalg.solve(K, y_tr)

    # ------------------------------------------------------------------
    # Training score (cheap path — no kernel evaluation needed)
    # ------------------------------------------------------------------

    def _training_labels_and_predictions(
        self,
    ) -> dict[str, tuple[NDArray[np.float64], NDArray[np.float64]]]:
        # y_pred_train = y_train - l2 * alpha  (from (K + l2·I)·alpha = y_train)
        y_pred = self._y_train - self.l2 * self._alpha
        mode = self.training_mode_
        n = self._n_train
        if mode == "energy_only":
            return {"energy": (self._y_train, y_pred)}
        elif mode == "force_only":
            return {"force": (self._y_train, y_pred)}
        else:  # energy_and_force — y_train = [E; -F.ravel()], undo sign on forces
            return {
                "energy": (self._y_train[:n], y_pred[:n]),
                "force": (-self._y_train[n:], -y_pred[n:]),
            }

    # ------------------------------------------------------------------
    # Internal predict
    # ------------------------------------------------------------------

    def _predict(
        self,
        coords_list: list[NDArray[np.float64]],
        z_list: list[NDArray[np.int32]],
        compute_energy: bool = True,
        compute_forces: bool = True,
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        mode = self.training_mode_
        kp = self._kp_fit
        cut_distance = float(kp.get("cut_distance", 5.0))

        n_test = len(coords_list)
        coords_te = [np.asarray(r, dtype=np.float64) for r in coords_list]
        z_te = [np.asarray(z, dtype=np.int32) for z in z_list]

        alpha = self._alpha

        if mode == "energy_only":
            if compute_energy:
                x_te, n_te, nn_te = fchl18_repr.generate(
                    coords_te,
                    z_te,
                    max_size=self.max_size,
                    cut_distance=cut_distance,
                )
                K_e = fchl18_kernel.kernel(
                    x_te,
                    n_te,
                    nn_te,
                    self._x_tr,
                    self._n_tr,
                    self._nn_tr,
                    sigma=self.sigma,
                    **kp,
                )
                E_pred = K_e @ alpha
            else:
                E_pred = np.zeros(n_test, dtype=np.float64)

            if compute_forces:
                # Per-molecule gradients keep peak memory O(n_atoms * n_train).
                F_parts = []
                for coords_A, z_A in zip(coords_te, z_te, strict=True):
                    G = fchl18_kernel.kernel_gradient(
                        coords_A,
                        z_A,
                        self._x_tr,
                        self._n_tr,
                        self._nn_tr,
                        sigma=self.sigma,
                        **kp,
                    )
                    F_parts.append(-(G @ alpha).ravel())
                F_pred = np.concatenate(F_parts)
            else:
                F_pred = np.empty(0, dtype=np.float64)

        elif mode == "force_only":
            if compute_forces:
                F_pred = fchl18_kernel.kernel_hessian_matvec(
                    coords_te,
                    z_te,
                    self._R_tr,
                    self._Z_tr,
                    alpha,
                    sigma=self.sigma,
                    **kp,
                )
            else:
                F_pred = np.empty(0, dtype=np.float64)

            if compute_energy:
                x_te, n_te, nn_te = fchl18_repr.generate(
                    coords_te,
                    z_te,
                    max_size=self.max_size,
                    cut_distance=cut_distance,
                )
                E_pred = fchl18_kernel.kernel_jacobian_t_matvec(
                    x_te,
                    n_te,
                    nn_te,
                    self._R_tr,
                    self._Z_tr,
                    alpha,
                    sigma=self.sigma,
                    **kp,
                )
            else:
                E_pred = np.zeros(n_test, dtype=np.float64)

        else:  # energy_and_force
            alpha_E = alpha[: self._n_train]
            alpha_F = alpha[self._n_train :]
            if compute_forces:
                E_pred, F_block = fchl18_kernel.kernel_full_matvec(
                    coords_te,
                    z_te,
                    self._R_tr,
                    self._Z_tr,
                    alpha_E,
                    alpha_F,
                    sigma=self.sigma,
                    compute_energy=compute_energy,
                    **kp,
                )
                # Negate back: training used -F as labels. Flat (sum(N_te)*3,).
                F_pred = -F_block
                if not compute_energy:
                    E_pred = np.zeros(n_test, dtype=np.float64)
            elif compute_energy:
                x_te, n_te, nn_te = fchl18_repr.generate(
                    coords_te,
                    z_te,
                    max_size=self.max_size,
                    cut_distance=cut_distance,
                )
                E_ee = (
                    fchl18_kernel.kernel(
                        x_te,
                        n_te,
                        nn_te,
                        self._x_tr,
                        self._n_tr,
                        self._nn_tr,
                        sigma=self.sigma,
                        **kp,
                    )
                    @ alpha_E
                )
                E_ef = fchl18_kernel.kernel_jacobian_t_matvec(
                    x_te,
                    n_te,
                    nn_te,
                    self._R_tr,
                    self._Z_tr,
                    alpha_F,
                    sigma=self.sigma,
                    **kp,
                )
                E_pred = E_ee + E_ef
                F_pred = np.empty(0, dtype=np.float64)
            else:
                E_pred = np.zeros(n_test, dtype=np.float64)
                F_pred = np.empty(0, dtype=np.float64)

        return E_pred, F_pred

    # ------------------------------------------------------------------
    # Save / load
    # ------------------------------------------------------------------

    def _arrays_to_save(self) -> dict[str, object]:
        # Serialize raw coord/charge lists as object arrays
        R_arr = np.empty(len(self._R_tr), dtype=object)
        Z_arr = np.empty(len(self._Z_tr), dtype=object)
        for i, (r, z) in enumerate(zip(self._R_tr, self._Z_tr, strict=True)):
            R_arr[i] = r
            Z_arr[i] = z

        return {
            "model_class": "FCHL18KRRModel",
            "training_mode": self.training_mode_,
            "sigma": self.sigma,
            "l2": self.l2,
            "max_size": self.max_size,
            "kernel_params": json.dumps(self.kernel_params),
            "kp_fit": json.dumps(self._kp_fit),
            "baseline_elements": self.baseline_elements_,
            "element_energies": self.element_energies_,
            "alpha": self._alpha,
            "y_train": self._y_train,
            "x_tr": self._x_tr,
            "n_tr": self._n_tr,
            "nn_tr": self._nn_tr,
            "R_tr": R_arr,
            "Z_tr": Z_arr,
        }

    def _load_from_arrays(self, data: np.lib.npyio.NpzFile) -> None:
        self.sigma = float(data["sigma"])
        self.l2 = float(data["l2"])
        self.max_size = int(data["max_size"])
        self.kernel_params = json.loads(str(data["kernel_params"]))
        self._kp_fit = json.loads(str(data["kp_fit"]))
        self.baseline_elements_ = data["baseline_elements"].astype(np.int32)
        self.element_energies_ = data["element_energies"].astype(np.float64)
        self.training_mode_: TrainingMode = cast(TrainingMode, str(data["training_mode"]))
        self._alpha = data["alpha"]
        self._y_train = data["y_train"] if "y_train" in data else np.array([], dtype=np.float64)
        self._x_tr = data["x_tr"]
        self._n_tr = data["n_tr"]
        self._nn_tr = data["nn_tr"]
        R_arr = data["R_tr"]
        Z_arr = data["Z_tr"]
        self._R_tr = [R_arr[i] for i in range(len(R_arr))]
        self._Z_tr = [Z_arr[i] for i in range(len(Z_arr))]
        self._n_train = len(self._R_tr)
