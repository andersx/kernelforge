"""Base class shared by all kernelforge high-level models."""

from __future__ import annotations

import inspect
import json
from abc import ABC, abstractmethod
from contextlib import AbstractContextManager, nullcontext
from dataclasses import dataclass
from pathlib import Path
from typing import Any, ClassVar, Literal

import numpy as np
from numpy.typing import NDArray

TrainingMode = Literal["energy_only", "force_only", "energy_and_force"]

#: Version of the ``.npz`` layout written by :meth:`BaseModel.save`.
#: 2 = kernelforge 2.x: constructor parameters as JSON, no pickled objects.
FORMAT_VERSION = 2


@dataclass
class ModelScore:
    """Regression statistics for a single predicted quantity.

    Attributes
    ----------
    mae:
        Mean absolute error in the same units as the training data.
    pearson_r:
        Pearson correlation coefficient between predictions and reference.
    slope:
        Slope of the linear fit  y_pred ~ slope * y_ref + intercept.
    intercept:
        Intercept of the same linear fit.
    """

    mae: float
    pearson_r: float
    slope: float
    intercept: float

    def __str__(self) -> str:
        return (
            f"MAE={self.mae:.4f}  r={self.pearson_r:.6f}  "
            f"slope={self.slope:.6f}  intercept={self.intercept:.4f}"
        )

    @classmethod
    def from_predictions(
        cls, y_ref: NDArray[np.floating], y_pred: NDArray[np.floating]
    ) -> ModelScore:
        """Score predictions against reference values (both flattened)."""
        return _compute_score(
            np.asarray(y_ref, dtype=np.float64), np.asarray(y_pred, dtype=np.float64)
        )


def _compute_score(y_ref: NDArray[np.float64], y_pred: NDArray[np.float64]) -> ModelScore:
    """Compute MAE, Pearson r, slope and intercept from flat reference/prediction arrays."""
    ref = y_ref.ravel()
    pred = y_pred.ravel()
    mae = float(np.mean(np.abs(pred - ref)))
    # Pearson r via corrcoef — [0,1] element of the 2x2 matrix
    r = float(np.corrcoef(ref, pred)[0, 1])
    # Linear fit: pred = slope * ref + intercept
    slope, intercept = np.polyfit(ref, pred, 1)
    return ModelScore(mae=mae, pearson_r=r, slope=float(slope), intercept=float(intercept))


class BaseModel(ABC):
    """Abstract base class for kernelforge high-level models.

    Subclasses must implement _fit and _predict.  This base class handles:
      - Training mode inference from which of energies/forces are provided
      - Input validation and dtype coercion
      - Per-element energy baseline subtraction before fit, restored after predict
      - The save/load interface: constructor parameters are stored as JSON and the
        fitted state as plain arrays (subclasses provide the latter)
    """

    #: Optional runtime requirements checked before loading a saved model (CUDA models
    #: override this to raise ImportError when the GPU extensions are missing).
    _requires: ClassVar[tuple[str, ...]] = ()

    @property
    def supports_forces(self) -> bool:
        """Whether :meth:`predict` returns forces for this fitted model.

        True for every model and training mode (energy-only models predict forces as
        the negative gradient of the energy model), except where a subclass overrides it.
        """
        _check_fitted(self)
        return True

    def _predict_context(self) -> AbstractContextManager[object]:
        """Context :meth:`predict` runs in (CUDA models disable autograd tracking)."""
        return nullcontext()

    def _device_context(self) -> AbstractContextManager[object]:
        """Context fit / predict / load run in (CUDA models select their ``device``)."""
        return nullcontext()

    def get_params(self) -> dict[str, Any]:
        """Constructor parameters of this model (scikit-learn style)."""
        names = list(inspect.signature(type(self).__init__).parameters)[1:]
        return {name: getattr(self, name) for name in names}

    # ------------------------------------------------------------------
    # Public interface
    # ------------------------------------------------------------------

    def fit(
        self,
        coords_list: list[NDArray[np.float64]],
        z_list: list[NDArray[np.int32]],
        energies: NDArray[np.float64] | None = None,
        forces: list[NDArray[np.float64]] | NDArray[np.float64] | None = None,
    ) -> BaseModel:
        """Train the model from raw coordinates and nuclear charges.

        The training mode is inferred automatically:
          - energies only  ->  energy_only
          - forces only    ->  force_only
          - both           ->  energy_and_force

        Forces must be physical forces F = -dE/dR (NOT gradients +dE/dR).
        The sign convention is handled internally.

        When energies are provided, a per-element energy baseline is fitted
        via linear regression (E ~ sum_z count(z) * e_z) and subtracted
        before training.  It is added back automatically at prediction time.

        Parameters
        ----------
        coords_list:
            List of N (n_atoms_i, 3) float64 coordinate arrays.
        z_list:
            List of N (n_atoms_i,) int32 nuclear charge arrays.
        energies:
            Shape (N,) float64 array of molecular energies.
        forces:
            Either a list of N (n_atoms_i, 3) force arrays, or a stacked
            ndarray of shape (N, n_atoms, 3).  Physical forces F = -dE/dR.

        Returns
        -------
        self
        """
        coords_list, z_list = _validate_geometry(coords_list, z_list)
        mode = _infer_mode(energies, forces)
        self.training_mode_: TrainingMode = mode

        E: NDArray[np.float64] | None = None
        F: NDArray[np.float64] | None = None

        if energies is not None:
            E = np.asarray(energies, dtype=np.float64).ravel()

        if forces is not None:
            F = _coerce_forces(forces)

        # Fit and subtract per-element energy baseline when energies are available.
        # For force-only training, store a zero baseline (no energies to regress).
        if E is not None:
            baseline_elements, element_energies = _fit_element_baseline(z_list, E)
            self.baseline_elements_: NDArray[np.int32] = baseline_elements
            self.element_energies_: NDArray[np.float64] = element_energies
            E = E - _build_composition_matrix(z_list, baseline_elements) @ element_energies
        else:
            self.baseline_elements_ = np.array([], dtype=np.int32)
            self.element_energies_ = np.array([], dtype=np.float64)

        with self._device_context():
            self._fit(coords_list, z_list, E, F)
            self.train_score_: dict[str, ModelScore] = self._compute_train_score()
        self.is_fitted_ = True
        return self

    def predict(
        self,
        coords_list: list[NDArray[np.float64]],
        z_list: list[NDArray[np.int32]],
        compute_energy: bool = True,
        compute_forces: bool = True,
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """Predict energies and forces for new structures.

        Parameters
        ----------
        coords_list:
            List of M (n_atoms_i, 3) coordinate arrays.
        z_list:
            List of M (n_atoms_i,) nuclear charge arrays.
        compute_energy:
            If False, skip the energy prediction and return a zero array for
            energies.  Useful for MD integrators (e.g. VelocityVerlet) that
            only need forces on most steps.
        compute_forces:
            If False, skip force prediction and return an empty force array.
            Useful for energy-only scoring / hyperparameter search.

        Returns
        -------
        energies : ndarray, shape (M,)
            Predicted molecular energies in the same units as training data.
            Zeros if *compute_energy* is False.
        forces : ndarray, shape (3 * total_atoms,)
            Predicted physical forces F = -dE/dR, flattened molecule by molecule
            (``forces[3*k : 3*k+3]`` is atom *k* in the concatenated order).
            Empty if *compute_forces* is False or the model does not predict forces
            (see :attr:`supports_forces`).
        """
        _check_fitted(self)
        coords_list, z_list = _validate_geometry(coords_list, z_list)

        with self._device_context(), self._predict_context():
            E_pred, F_pred = self._predict(
                coords_list,
                z_list,
                compute_energy=compute_energy,
                compute_forces=compute_forces,
            )

        # Restore the per-element energy baseline (only when energy is needed).
        if compute_energy and len(self.baseline_elements_) > 0:
            A_te = _build_composition_matrix(z_list, self.baseline_elements_)
            E_pred = E_pred + A_te @ self.element_energies_

        return E_pred, F_pred

    def score(
        self,
        coords_list: list[NDArray[np.float64]],
        z_list: list[NDArray[np.int32]],
        energies: NDArray[np.float64] | None = None,
        forces: list[NDArray[np.float64]] | NDArray[np.float64] | None = None,
    ) -> dict[str, ModelScore]:
        """Compute regression statistics against reference energies and/or forces.

        Calls :meth:`predict` internally and compares predictions to the
        provided reference values.  Pass ``energies``, ``forces``, or both;
        the returned dict contains a key for each quantity scored.

        Parameters
        ----------
        coords_list:
            List of M (n_atoms_i, 3) coordinate arrays.
        z_list:
            List of M (n_atoms_i,) nuclear charge arrays.
        energies:
            Reference energies, shape (M,).
        forces:
            Reference physical forces F = -dE/dR.  Either a list of
            (n_atoms_i, 3) arrays or a stacked (M, n_atoms*3) ndarray.

        Returns
        -------
        scores : dict with keys ``"energy"`` and/or ``"force"``
            Each value is a :class:`ModelScore` with ``mae``, ``pearson_r``,
            ``slope``, and ``intercept``.

        Raises
        ------
        ValueError
            If neither energies nor forces are provided.
        ValueError
            If forces are given but the model does not predict forces
            (:attr:`supports_forces` is False).
        """
        if energies is None and forces is None:
            msg = "At least one of `energies` or `forces` must be provided to score()."
            raise ValueError(msg)

        if forces is not None and not self.supports_forces:
            msg = f"Cannot score forces: this {type(self).__name__} does not predict forces."
            raise ValueError(msg)
        E_pred, F_pred = self.predict(
            coords_list,
            z_list,
            compute_energy=energies is not None,
            compute_forces=forces is not None,
        )
        scores: dict[str, ModelScore] = {}

        if energies is not None:
            E_ref = np.asarray(energies, dtype=np.float64).ravel()
            scores["energy"] = _compute_score(E_ref, E_pred)

        if forces is not None:
            F_ref = _coerce_forces(forces)
            scores["force"] = _compute_score(F_ref, F_pred)

        return scores

    def save(self, path: str | Path) -> None:
        """Save the trained model to a ``.npz`` file (no pickled objects).

        Parameters
        ----------
        path:
            Output file path. A ``.npz`` extension is added if absent.
        """
        _check_fitted(self)
        path = Path(path)
        if path.suffix != ".npz":
            path = path.with_suffix(".npz")
        from kernelforge import __version__

        arrays: dict[str, Any] = {
            **self._arrays_to_save(),
            "model_class": type(self).__name__,
            "format_version": FORMAT_VERSION,
            "kernelforge_version": __version__,
            "params": json.dumps(self.get_params()),
            "training_mode": self.training_mode_,
            "baseline_elements": self.baseline_elements_,
            "element_energies": self.element_energies_,
        }
        bad = [k for k, v in arrays.items() if v is None or np.asarray(v).dtype == object]
        if bad:
            msg = f"{type(self).__name__}._arrays_to_save returned non-array values: {bad}"
            raise TypeError(msg)
        np.savez(path, **arrays)

    @classmethod
    def load(cls, path: str | Path, **overrides: Any) -> BaseModel:  # noqa: ANN401
        """Load a trained model saved with :meth:`save`.

        Called on a concrete class, the file must hold that class; called as
        ``BaseModel.load`` (or via :func:`kernelforge.models.load_model`), the class
        is taken from the file.

        Parameters
        ----------
        path:
            The ``.npz`` file written by :meth:`save`.
        **overrides:
            Constructor parameters that replace the saved ones, e.g.
            ``device="cuda:0"`` to load a CUDA model saved on another GPU.

        Raises
        ------
        ValueError
            If the file is not a kernelforge 2.x model file, holds another class, or
            an override is not a constructor parameter of that class.
        ImportError
            If the model needs optional extensions (e.g. CUDA) that are not installed.
        """
        from kernelforge.models.registry import get_model_class

        path = Path(path)
        with np.load(path, allow_pickle=False) as data:
            if "model_class" not in data or "params" not in data:
                msg = f"{path} is not a kernelforge model file"
                raise ValueError(msg)
            version = int(data["format_version"]) if "format_version" in data else 1
            if version != FORMAT_VERSION:
                msg = (
                    f"{path} uses model file format {version}; this kernelforge reads "
                    f"format {FORMAT_VERSION}. Re-train and save the model with kernelforge 2."
                )
                raise ValueError(msg)
            stored = str(data["model_class"])
            target = get_model_class(stored)
            if cls is not BaseModel and target is not cls:
                msg = f"{path} holds a {stored}, not a {cls.__name__}"
                raise ValueError(msg)
            params = json.loads(str(data["params"]))
            unknown = sorted(set(overrides) - set(params))
            if unknown:
                msg = f"{stored} has no parameter(s) {', '.join(unknown)}"
                raise ValueError(msg)
            params.update(overrides)
            model = target(**params)  # validates parameters
            model.training_mode_ = cast_mode(str(data["training_mode"]))
            model.baseline_elements_ = data["baseline_elements"].astype(np.int32)
            model.element_energies_ = data["element_energies"].astype(np.float64)
            with model._device_context():
                model._load_from_arrays(data)
        model.is_fitted_ = True
        return model

    # ------------------------------------------------------------------
    # Abstract methods (implemented by subclasses)
    # ------------------------------------------------------------------

    @abstractmethod
    def _fit(
        self,
        coords_list: list[NDArray[np.float64]],
        z_list: list[NDArray[np.int32]],
        energies: NDArray[np.float64] | None,
        forces: NDArray[np.float64] | None,
    ) -> None:
        """Internal fit implementation. energies/forces are already coerced."""

    @abstractmethod
    def _predict(
        self,
        coords_list: list[NDArray[np.float64]],
        z_list: list[NDArray[np.int32]],
        compute_energy: bool = True,
        compute_forces: bool = True,
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """Internal predict. Returns (E_pred_baseline_subtracted, F_pred)."""

    @abstractmethod
    def _arrays_to_save(self) -> dict[str, object]:
        """Fitted state as numeric arrays/scalars for ``np.savez``.

        Constructor parameters, the training mode and the energy baseline are saved
        by :meth:`save` and must not be included. Ragged per-molecule data goes
        through :func:`pack_ragged`.
        """

    @abstractmethod
    def _load_from_arrays(self, data: np.lib.npyio.NpzFile) -> None:
        """Restore the fitted state on a freshly constructed model (see :meth:`load`)."""

    @abstractmethod
    def _training_labels_and_predictions(
        self,
    ) -> dict[str, tuple[NDArray[np.float64], NDArray[np.float64]]]:
        """Return (y_ref, y_pred) pairs for training data, keyed by quantity.

        Must be implemented by each subclass after _fit() stores the necessary
        state (y_train and alpha/weights).  Uses the identity:

            y_pred_train = y_train - l2 * alpha

        which follows from  (K + l2·I) @ alpha = y_train.

        Returns a dict with keys ``"energy"`` and/or ``"force"``, each
        mapping to a ``(y_ref, y_pred)`` tuple of flat float64 arrays.
        Both arrays are in baseline-subtracted units.
        """

    def _compute_train_score(self) -> dict[str, ModelScore]:
        """Compute training scores from stored labels and cheap predictions."""
        pairs = self._training_labels_and_predictions()
        return {k: _compute_score(ref, pred) for k, (ref, pred) in pairs.items()}


# ------------------------------------------------------------------
# Helpers
# ------------------------------------------------------------------


def cast_mode(value: str) -> TrainingMode:
    if value not in ("energy_only", "force_only", "energy_and_force"):
        msg = f"invalid training mode {value!r}"
        raise ValueError(msg)
    return value


def pack_ragged(arrays: list[NDArray[Any]], name: str) -> dict[str, NDArray[Any]]:
    """Store a list of arrays with a common trailing shape as ``{name}`` + ``{name}_offsets``."""
    offsets = np.cumsum([0] + [len(a) for a in arrays]).astype(np.int64)
    flat = np.concatenate(arrays) if arrays else np.zeros((0,))
    return {name: flat, f"{name}_offsets": offsets}


def unpack_ragged(data: np.lib.npyio.NpzFile, name: str) -> list[NDArray[Any]]:
    """Inverse of :func:`pack_ragged`."""
    flat, off = data[name], data[f"{name}_offsets"]
    return [flat[off[i] : off[i + 1]] for i in range(len(off) - 1)]


def _infer_mode(
    energies: NDArray[np.float64] | None,
    forces: object | None,
) -> TrainingMode:
    has_e = energies is not None
    has_f = forces is not None
    if has_e and has_f:
        return "energy_and_force"
    if has_e:
        return "energy_only"
    if has_f:
        return "force_only"
    msg = "At least one of `energies` or `forces` must be provided."
    raise ValueError(msg)


def _validate_geometry(
    coords_list: list[NDArray[np.float64]],
    z_list: list[NDArray[np.int32]],
) -> tuple[list[NDArray[np.float64]], list[NDArray[np.int32]]]:
    if len(coords_list) != len(z_list):
        msg = (
            f"coords_list and z_list must have the same length, "
            f"got {len(coords_list)} and {len(z_list)}"
        )
        raise ValueError(msg)
    coords_out = [np.asarray(r, dtype=np.float64) for r in coords_list]
    z_out = [np.asarray(z, dtype=np.int32) for z in z_list]
    return coords_out, z_out


def _coerce_forces(
    forces: list[NDArray[np.float64]] | NDArray[np.float64],
) -> NDArray[np.float64]:
    """Convert forces to a 2D array (n_mols, n_atoms*3)."""
    if isinstance(forces, np.ndarray):
        f = np.asarray(forces, dtype=np.float64)
        if f.ndim == 3:  # (n_mols, n_atoms, 3)
            return f.reshape(len(f), -1)
        if f.ndim == 2:  # already (n_mols, n_atoms*3)
            return f
        msg = f"forces ndarray must be 2D or 3D, got {f.ndim}D"
        raise ValueError(msg)
    # list of per-molecule arrays, each (n_atoms_i, 3) or (n_atoms_i*3,)
    rows = [np.asarray(fi, dtype=np.float64).ravel() for fi in forces]
    # Fixed-size: all rows same length → stack into 2D (n_mols, n_atoms*3)
    # Variable-size: rows differ → concatenate into 1D flat array
    if len({len(r) for r in rows}) == 1:
        return np.array(rows, dtype=np.float64)
    return np.concatenate(rows)


def _build_composition_matrix(
    z_list: list[NDArray[np.int32]],
    elements: NDArray[np.int32],
) -> NDArray[np.float64]:
    """Build a composition matrix A of shape (n_mols, n_elements).

    A[i, j] = number of atoms with nuclear charge elements[j] in molecule i.
    """
    n_mols = len(z_list)
    n_elem = len(elements)
    A = np.zeros((n_mols, n_elem), dtype=np.float64)
    for i, z in enumerate(z_list):
        for j, elem in enumerate(elements):
            A[i, j] = float(np.sum(z == elem))
    return A


def _fit_element_baseline(
    z_list: list[NDArray[np.int32]],
    energies: NDArray[np.float64],
) -> tuple[NDArray[np.int32], NDArray[np.float64]]:
    """Fit per-element atomic energy contributions via least squares.

    Solves  A @ e = energies  (no intercept) where A[i,j] is the count
    of element j in molecule i.  Returns the unique elements (sorted) and
    the fitted per-element energies.
    """
    elements: NDArray[np.int32] = np.array(
        np.unique(np.concatenate([z.astype(np.int32) for z in z_list])),
        dtype=np.int32,
    )
    A = _build_composition_matrix(z_list, elements)
    # rcond=None uses the default (machine-precision) cutoff for singular values
    e_raw, _residuals, _rank, _sv = np.linalg.lstsq(A, energies, rcond=None)
    return elements, np.array(e_raw, dtype=np.float64)


def _check_fitted(model: BaseModel) -> None:
    if not getattr(model, "is_fitted_", False):
        msg = f"{type(model).__name__} is not fitted yet. Call fit() first."
        raise RuntimeError(msg)
