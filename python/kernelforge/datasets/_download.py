"""Download-and-cache helper shared by all dataset loaders."""

from __future__ import annotations

import hashlib
import logging
import os
import tempfile
import urllib.request
from pathlib import Path

logger = logging.getLogger("kernelforge")

_TIMEOUT_S = 120


class DatasetDownloadError(OSError):
    """A dataset could not be downloaded or failed checksum verification."""


def cache_dir() -> Path:
    """Directory for downloaded datasets.

    $KERNELFORGE_DATA_DIR if set, else ~/.kernelforge/datasets. Created on demand.
    """
    root = Path(os.environ.get("KERNELFORGE_DATA_DIR", Path.home() / ".kernelforge" / "datasets"))
    root.mkdir(parents=True, exist_ok=True)
    return root


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def fetch(url: str, filename: str, *, sha256sum: str | None = None) -> Path:
    """Return the cached path of *filename*, downloading it from *url* if needed.

    The download is written to a temporary file and moved into place only after it
    completed (and, when *sha256sum* is given, matched the checksum), so an
    interrupted download never leaves a corrupt cache entry.
    """
    dest = cache_dir() / filename
    if dest.exists():
        if sha256sum is not None and sha256(dest) != sha256sum:
            msg = f"cached {dest} does not match its checksum; delete it to re-download"
            raise DatasetDownloadError(msg)
        return dest
    logger.info("downloading %s -> %s", url, dest)
    try:
        with urllib.request.urlopen(url, timeout=_TIMEOUT_S) as resp:
            data = resp.read()
    except OSError as e:  # URLError, HTTPError, timeouts
        msg = f"failed to download {url}: {e}"
        raise DatasetDownloadError(msg) from e
    with tempfile.NamedTemporaryFile(dir=dest.parent, delete=False, suffix=".part") as tmp:
        tmp.write(data)
        tmp_path = Path(tmp.name)
    if sha256sum is not None and sha256(tmp_path) != sha256sum:
        tmp_path.unlink()
        msg = f"checksum mismatch for {url}"
        raise DatasetDownloadError(msg)
    tmp_path.replace(dest)
    return dest


# Known checksums (files are loaded with allow_pickle=True, so verify what we load).
SHA256 = {
    "md17_ethanol.npz": "cfb7dbace0401f375556d2cc4802217bb5fa13db991d090f0a78c5277dcdbd8a",
    "qm7b_complete.npz": "943baf9b853fb80427b8d938511a1ae47bc98962d8a4fdf6aacfb0af68c1c96e",
    "qm9_characterized.npz": "528b0921d6f959dae4d0e823029ed00c169c90852d4ec942a97aefbf893bb51f",
    "rmd17_aspirin_test_01.npz": "a3c3b61e782d01e6dd649a126004903f7873e8e7ee5034135abfdb8873be711d",
    "rmd17_aspirin_test_02.npz": "445e26aa2253dcf7e8d9386785c4a9cea69f1e196f54fbd69a969c53177a1a9c",
    "rmd17_aspirin_test_03.npz": "818d5bbb8c8ff17bd049ab09e2614354b0a8a21a1cd5667bc13e934247162a36",
    "rmd17_aspirin_train_01.npz": "d460f0e43a1a9411b55cdcd9cdbeb9466ae62851ac91392516ab88e4ebc68143",
    "rmd17_aspirin_train_02.npz": "8a5699756e1a9c2bc30c22985cff03b45cb1eb36550941d742d8ce5abfac2d01",
    "rmd17_aspirin_train_03.npz": "9153827bb89e26d43e9e590d35d5572dd0b535a190a3486c320c75494aa94a7c",
    "rmd17_azobenzene_test_01.npz": "e83c87fe541a95e7349684e47294821ada708a780b59c469d3792588213cfc05",
    "rmd17_azobenzene_train_01.npz": "7a2ce543773f6cb7a2cccecbc37fd479781e27ec2d0bb4e5f9ecff8e404e5857",
    "rmd17_benzene_test_01.npz": "4aad4aa2f5ae6aa78d2d9f5da7cb285c97864cfbdf054b67de12a1429b249534",
    "rmd17_benzene_test_02.npz": "a6e4243266892db8877157e9aeee04a685869aab22dfa9b2da34a4947cc2ddca",
    "rmd17_benzene_test_03.npz": "ca3f8d62e0b1bf9416dbcce4d8898adef4dd6251a820705c844d79cf6a670b1a",
    "rmd17_benzene_test_04.npz": "795ec0c6c6511fbc543653d58d6a2250dc18ef39a0bb06a3ca29dba307d90d10",
    "rmd17_benzene_test_05.npz": "9824b627d03ec61924f3df027d6eb37e4edbeb6eac6e9db08cc004acd4e2836a",
    "rmd17_benzene_train_01.npz": "6e69deb5dc8663c2d2461cc50e522c74742acea7b4185da348fc08585a15cdc7",
    "rmd17_benzene_train_02.npz": "baa8b8448dbe2f9e9bd5958de9f89f46a63c6504c0c0c24f0e4ac0c0e76524fc",
    "rmd17_benzene_train_03.npz": "dcff45304807aba6666afeae17fdbc2e6833e720b111fb01e42a71b06e6e50f6",
    "rmd17_benzene_train_04.npz": "0eb0b571ae4c8fcf7fac2f90ad0d2aaf0820d031ee191f5508172b2a8a43f731",
    "rmd17_benzene_train_05.npz": "3bb6c8bb7650cf4768e740d9839d01f2f162c0c3fc3223598aeb4fcbb6c8500a",
    "rmd17_ethanol_test_01.npz": "c3594a0f93d5992e02f9eb671392fb2e5021b3fa4f902417886966d1e4f64e1e",
    "rmd17_ethanol_test_02.npz": "b3276f23d28d4588d008e19ad68e784278caf58e90c7139a11cd7e950b8d3eb4",
    "rmd17_ethanol_test_03.npz": "1ba5586225c0439d5880c4b860e5a84dde042f947b90667178bb6f819241c284",
    "rmd17_ethanol_test_04.npz": "1ec462b9333e7984ac97fefe66294ca51cceb64c8e4afd24d9d8124b81fa6fb0",
    "rmd17_ethanol_test_05.npz": "af80798e2c0b309b8ad65a5c539651089c3d7f8d0528686c4a74e2132ecc9a1f",
    "rmd17_ethanol_train_01.npz": "096946747b8d9dcfa042b44f8debbd3da387dfe1586b659e3be789cc4927316a",
    "rmd17_ethanol_train_02.npz": "b4bd8ed96ffaa31fe50634ab8705684151011033c3dd73927d61931fc8fda863",
    "rmd17_ethanol_train_03.npz": "26a3a378a63486cb8b127f0f4a8af861996a1759d59e9457288cf11d86967cae",
    "rmd17_ethanol_train_04.npz": "14796fc0c778e089292e514aee2592b8c4395f7ce4648c8aa22e19030421d0da",
    "rmd17_ethanol_train_05.npz": "fa8b76b36482fff572fc01f62120403c7e6678f5d13f302362e4c9e1cd57a8a6",
    "rmd17_malonaldehyde_test_01.npz": "147404574d4fe3204dea7eb3799426d264e36b7900012f27fd2d26a26832fdaf",
    "rmd17_malonaldehyde_train_01.npz": "95723385cdfd7f8446a84cdff607f14901e4c2b3949db7a965147dc5098d8ee1",
    "rmd17_naphthalene_test_01.npz": "80a19bca6aaa5cdf241007d6a7332e7b96a8e6ef362c1badcdb86a574ac3fe06",
    "rmd17_naphthalene_train_01.npz": "940f41110785fb0d3fa5feac68800cf4c68bd05fd55d563d3adacf5247d7688a",
    "rmd17_paracetamol_test_01.npz": "99e09ff10b54c55830c011c0959b643bede0512a89ae5b5b9a11e8abea9b3eaa",
    "rmd17_paracetamol_train_01.npz": "819513d42011a63773ff1baf61b06f9f0884370fbdb6539d6f11fc6cb580a0ba",
    "rmd17_salicylic_test_01.npz": "4a03f66c719d7684f39620b2bae6842613482a86cdd4e6f95115ae4d37f03cc0",
    "rmd17_salicylic_train_01.npz": "9f96d79ec7a66dec666dbba60307c083ede80ecc919e0c9513ad9accfe43b5c0",
    "rmd17_toluene_test_01.npz": "8a658b9bf1b7a5c1abaa03846ee6302725e02bdcd2ab720ef94da0be55625faa",
    "rmd17_toluene_train_01.npz": "24d0642f897a1da1fdc4dbdd0a9c2a7f6082dd88e02954b12896a45a7a5fbac7",
    "rmd17_uracil_test_01.npz": "ceda757f7670d97080ec3c28dfb559aeb8ca54f49e7f0da0682fa1eb5ac00907",
    "rmd17_uracil_train_01.npz": "e1d450430362e3bebdeea96b24501f5e56a5a8af1eb02d50cb763f48b51523cf",
}
