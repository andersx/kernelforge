"""Molecular datasets used by the CLIs, examples and tests.

Downloads are cached under ``$KERNELFORGE_DATA_DIR`` (default
``~/.kernelforge/datasets``) and verified against known SHA-256 checksums.

* :func:`load_rmd17` — revised MD17 (energies + forces), fixed splits
* :func:`load_qm7b` — QM7b (energies), random split
* :func:`load_qm9` — characterised QM9 (energies), 5-fold CV splits
* :func:`load_small_mols_mini` — small bundled set (energies + forces), no download
* ``load_*_raw`` — the raw NPZ archives
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import cache
from importlib.resources import files
from typing import Any

import numpy as np
from numpy.typing import NDArray

from kernelforge.datasets._download import SHA256, DatasetDownloadError, cache_dir, fetch

__all__ = [
    "RMD17_MOLECULES",
    "Dataset",
    "DatasetDownloadError",
    "cache_dir",
    "load_md17_ethanol_raw",
    "load_qm7b",
    "load_qm7b_raw",
    "load_qm9",
    "load_qm9_raw",
    "load_rmd17",
    "load_small_mols_mini",
]

RMD17_MOLECULES = (
    "aspirin",
    "azobenzene",
    "benzene",
    "ethanol",
    "malonaldehyde",
    "naphthalene",
    "paracetamol",
    "salicylic",
    "toluene",
    "uracil",
)

_RMD17_URL = "https://raw.githubusercontent.com/andersx/rmd17-npz/master/rmd17-npz/"
_RELEASES = "https://github.com/andersx/kernelforge/releases/download/"


@dataclass(frozen=True)
class Dataset:
    """Molecules with optional labels; the input format of every model's ``fit``.

    ``forces`` are physical forces ``F = -dE/dR`` per molecule, shape (n_atoms, 3).
    """

    coords: list[NDArray[np.float64]]
    z: list[NDArray[np.int32]]
    energies: NDArray[np.float64] | None = None
    forces: list[NDArray[np.float64]] | None = None

    def __len__(self) -> int:
        return len(self.coords)

    def head(self, n: int | None) -> Dataset:
        """The first *n* molecules (all if *n* is None)."""
        if n is None:
            return self
        if n > len(self):
            msg = f"requested {n} molecules but the dataset has {len(self)}"
            raise ValueError(msg)
        return Dataset(
            self.coords[:n],
            self.z[:n],
            None if self.energies is None else self.energies[:n],
            None if self.forces is None else self.forces[:n],
        )


def _dataset(R: Any, z: Any, E: Any = None, F: Any = None) -> Dataset:  # noqa: ANN401
    return Dataset(
        [np.asarray(r, dtype=np.float64) for r in R],
        [np.asarray(zi, dtype=np.int32) for zi in z],
        None if E is None else np.asarray(E, dtype=np.float64),
        None if F is None else [np.asarray(f, dtype=np.float64) for f in F],
    )


# --- raw archives ---------------------------------------------------------------------


@cache
def load_md17_ethanol_raw() -> dict[str, NDArray[Any]]:
    """Original MD17 ethanol trajectory (555k structures): keys ``R, z, E, F``."""
    path = fetch(
        "https://sgdml.org/secure_proxy.php?file=data/npz/md17_ethanol.npz",
        "md17_ethanol.npz",
        sha256sum=SHA256["md17_ethanol.npz"],
    )
    with np.load(path, allow_pickle=True) as npz:
        return {k: npz[k] for k in ("R", "z", "E", "F")}


@cache
def load_qm7b_raw() -> dict[str, NDArray[Any]]:
    """QM7b (7211 molecules): keys ``R, z, N, E, features``."""
    path = fetch(
        _RELEASES + "dataset-qm7b-v1.0/qm7b_complete.npz",
        "qm7b_complete.npz",
        sha256sum=SHA256["qm7b_complete.npz"],
    )
    with np.load(path, allow_pickle=True) as npz:
        return {k: npz[k] for k in npz.files}


@cache
def load_qm9_raw() -> dict[str, NDArray[Any]]:
    """Characterised QM9 (130,831 molecules) with 5-fold ``train_idx`` / ``test_idx``."""
    path = fetch(
        _RELEASES + "dataset-qm9-v1.0/qm9_characterized.npz",
        "qm9_characterized.npz",
        sha256sum=SHA256["qm9_characterized.npz"],
    )
    with np.load(path, allow_pickle=True) as npz:
        return {k: npz[k] for k in npz.files}


# --- splits ----------------------------------------------------------------------------


def load_rmd17(
    molecule: str, split: int = 1, *, n_train: int | None = None, n_test: int | None = None
) -> tuple[Dataset, Dataset]:
    """Revised MD17 train/test split *split* (1-5) for *molecule* (see ``RMD17_MOLECULES``)."""
    if molecule not in RMD17_MOLECULES:
        msg = f"unknown rMD17 molecule {molecule!r}; choose from {RMD17_MOLECULES}"
        raise ValueError(msg)
    out = []
    for tag, n in (("train", n_train), ("test", n_test)):
        name = f"rmd17_{molecule}_{tag}_{split:02d}.npz"
        path = fetch(_RMD17_URL + name, name, sha256sum=SHA256.get(name))
        with np.load(path, allow_pickle=True) as raw:
            z = raw["nuclear_charges"]
            m = len(raw["energies"])
            ds = _dataset(raw["coords"], [z] * m, raw["energies"], raw["forces"])
        out.append(ds.head(n))
    return out[0], out[1]


def load_qm7b(*, n_train: int = 5000, n_test: int = 2000, seed: int = 0) -> tuple[Dataset, Dataset]:
    """QM7b random train/test split (energies only)."""
    data = load_qm7b_raw()
    n_total = len(data["E"])
    if n_train + n_test > n_total:
        msg = f"n_train + n_test = {n_train + n_test} exceeds the QM7b size ({n_total})"
        raise ValueError(msg)
    idx = np.random.default_rng(seed).permutation(n_total)
    tr, te = idx[:n_train], idx[n_train : n_train + n_test]
    return (
        _dataset(data["R"][tr], data["z"][tr], data["E"][tr]),
        _dataset(data["R"][te], data["z"][te], data["E"][te]),
    )


def load_qm9(*, n_train: int = 1000, n_test: int = 500, split: int = 1) -> tuple[Dataset, Dataset]:
    """Characterised QM9 with the embedded 5-fold CV split *split* (1-5); energies only."""
    data = load_qm9_raw()
    n_folds = int(np.asarray(data["n_folds"]).reshape(-1)[0])
    if not 1 <= split <= n_folds:
        msg = f"split must be in 1..{n_folds}, got {split}"
        raise ValueError(msg)
    tr = np.asarray(data["train_idx"][split - 1], dtype=np.int64)
    te = np.asarray(data["test_idx"][split - 1], dtype=np.int64)
    if n_train > len(tr) or n_test > len(te):
        msg = f"QM9 fold {split} has {len(tr)} train / {len(te)} test molecules"
        raise ValueError(msg)
    tr, te = tr[:n_train], te[:n_test]
    return (
        _dataset(data["R"][tr], data["z"][tr], data["E"][tr]),
        _dataset(data["R"][te], data["z"][te], data["E"][te]),
    )


def load_small_mols_mini(
    *, n_train: int | None = None, n_test: int | None = None
) -> tuple[Dataset, Dataset]:
    """Small bundled train/test set of small organic molecules (energies + forces)."""
    out = []
    for tag, n in (("train", n_train), ("test", n_test)):
        with (
            files("kernelforge.datasets._data")
            .joinpath(f"small_mols_mini_{tag}.npz")
            .open("rb") as fh,
            np.load(fh, allow_pickle=True) as d,
        ):
            ds = _dataset(d["coords"], d["nuclear_charges"], d["atomization_energy"], d["forces"])
        out.append(ds.head(n))
    return out[0], out[1]
