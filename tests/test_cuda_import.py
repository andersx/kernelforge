"""CUDA packaging regressions that only show up in a fresh interpreter."""

from __future__ import annotations

import subprocess
import sys

import pytest

pytestmark = pytest.mark.cuda


@pytest.mark.parametrize(
    "module",
    ["kernelforge.cuda.kernels.local", "kernelforge.models.cuda_local_krr", "kernelforge"],
)
def test_cuda_modules_import_without_torch_preloaded(module: str) -> None:
    """The extensions link libtorch; kernelforge must import torch before loading them."""
    code = (
        f"import {module}, sys\n"
        "from kernelforge.cuda import ext\n"
        "ext('cuda_local_kernels')\n"
        "import kernelforge.models.cuda_local_krr as m\n"
        "assert hasattr(m, '_ext'), 'CUDA extension silently unavailable'\n"
    )
    subprocess.run([sys.executable, "-c", code], check=True)  # noqa: S603 (constant input)


def test_cuda_fchl18_model_leaves_weight_mode_untouched() -> None:
    from kernelforge._ext import cuda_fchl18_kernel
    from kernelforge.datasets import load_small_mols_mini
    from kernelforge.models import CudaFCHL18KRRModel

    tr, te = load_small_mols_mini(n_train=6, n_test=2)
    model = CudaFCHL18KRRModel(
        sigma=2.5, l2=1e-8, kernel_params={"three_body_weight_mode": "bond_norm_product"}
    )
    model.fit(tr.coords, tr.z, energies=tr.energies, forces=tr.forces)
    model.predict(te.coords, te.z)
    assert cuda_fchl18_kernel._get_three_body_weight_mode() == 0
