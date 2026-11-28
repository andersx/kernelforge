"""kernelforge.datasets: bundled data, splits and the download cache."""

from __future__ import annotations

import hashlib
import io
from pathlib import Path

import numpy as np
import pytest

from kernelforge import datasets
from kernelforge.datasets import _download


def test_small_mols_mini_full() -> None:
    train, test = datasets.load_small_mols_mini()
    assert (len(train), len(test)) == (1000, 595)


def test_small_mols_mini_sliced_dtypes() -> None:
    train, test = datasets.load_small_mols_mini(n_train=5, n_test=3)
    assert (len(train), len(test)) == (5, 3)
    assert train.energies is not None
    assert train.forces is not None
    assert train.energies.shape == (5,)
    assert train.coords[0].dtype == np.float64
    assert train.z[0].dtype == np.int32
    assert train.energies.dtype == np.float64
    assert train.forces[0].shape == train.coords[0].shape


def test_head_too_many_raises() -> None:
    with pytest.raises(ValueError, match="requested 99999"):
        datasets.load_small_mols_mini(n_train=99999)


def test_unknown_rmd17_molecule() -> None:
    with pytest.raises(ValueError, match="unknown rMD17 molecule"):
        datasets.load_rmd17("water")


def test_cache_dir_env_override(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("KERNELFORGE_DATA_DIR", str(tmp_path / "data"))
    assert datasets.cache_dir() == tmp_path / "data"
    assert (tmp_path / "data").is_dir()


def _serve(monkeypatch: pytest.MonkeyPatch, payload: bytes) -> list[str]:
    calls: list[str] = []

    def fake_urlopen(url: str, timeout: float) -> io.BytesIO:
        calls.append(url)
        return io.BytesIO(payload)

    monkeypatch.setattr(_download.urllib.request, "urlopen", fake_urlopen)
    return calls


def test_fetch_downloads_once_and_verifies(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("KERNELFORGE_DATA_DIR", str(tmp_path))
    payload = b"hello dataset"
    calls = _serve(monkeypatch, payload)
    digest = hashlib.sha256(payload).hexdigest()
    path = _download.fetch("https://example.invalid/a.npz", "a.npz", sha256sum=digest)
    assert path.read_bytes() == payload
    _download.fetch("https://example.invalid/a.npz", "a.npz", sha256sum=digest)
    assert len(calls) == 1  # second call served from the cache


def test_fetch_checksum_mismatch_leaves_no_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("KERNELFORGE_DATA_DIR", str(tmp_path))
    _serve(monkeypatch, b"corrupted")
    with pytest.raises(datasets.DatasetDownloadError, match="checksum mismatch"):
        _download.fetch("https://example.invalid/b.npz", "b.npz", sha256sum="0" * 64)
    assert list(tmp_path.iterdir()) == []


def test_fetch_network_error_is_typed(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("KERNELFORGE_DATA_DIR", str(tmp_path))

    def fail(url: str, timeout: float) -> io.BytesIO:
        raise OSError("no network")

    monkeypatch.setattr(_download.urllib.request, "urlopen", fail)
    with pytest.raises(datasets.DatasetDownloadError, match="no network"):
        _download.fetch("https://example.invalid/c.npz", "c.npz")
