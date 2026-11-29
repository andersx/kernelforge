"""High-level model API for kernelforge.

Provides scikit-learn-style classes for training, prediction, and
serialization of kernel and random Fourier feature ML potentials.

Classes
-------
LocalKRRModel
    FCHL19-based local Kernel Ridge Regression. Supports energy-only,
    force-only, and energy+force training modes.
LocalRFFModel
    FCHL19-based local Random Fourier Features regression. Same training
    modes as LocalKRRModel but solves a D_rff x D_rff system instead of N x N.
FCHL18KRRModel
    FCHL18 analytical Kernel Ridge Regression. Same training modes but uses
    the FCHL18 kernel which operates on raw Cartesian coordinates.
GlobalKRRModel
    Inverse-distance global KRR. Uses the upper-triangle inverse-distance
    representation (M = N*(N-1)/2) with global Gaussian kernels.
    Requires fixed atom count across all molecules.
GlobalRFFModel
    Inverse-distance global Random Fourier Features regression. Same as
    GlobalKRRModel but solves a D_rff x D_rff system instead of N x N.
CudaGlobalKRRModel
    GPU-accelerated KRR using inverse-distance descriptors and CUDA kernels.
    Training uses GPU float32 kernel assembly + GPU float64 Cholesky solve
    (via torch.linalg).  Inference uses the GPU J^T·alpha contracted matvec.
    Supports energy_and_force mode only.
    Requires CUDA + PyTorch at build time; raises ImportError if absent.
CudaGlobalRFFModel
    GPU-accelerated global RFF using inverse-distance descriptors. Currently
    supports energy-only training and prediction.
CudaLocalKRRModel
    GPU-accelerated KRR using FCHL19 local descriptors and CUDA kernels.
    Training uses GPU float32 local kernel assembly + GPU float64 Cholesky
    solve (via torch.linalg).  Inference uses the GPU J^T·alpha contracted
    matvec.  Supports energy_and_force mode only.
    Requires CUDA + PyTorch at build time; raises ImportError if absent.
CudaLocalRFFModel
    GPU-accelerated local RFF using FCHL19 descriptors and CUDA kernels.
CudaFCHL18KRRModel
    GPU-accelerated FCHL18 analytical KRR. Uses cuda_fchl18_repr and
    cuda_fchl18_kernel (scalar / hessian_rfp / full_rfp). Requires CUDA +
    PyTorch at build time; raises ImportError if absent.
ModelScore
    Dataclass returned by model.score() containing MAE, Pearson r, slope,
    and intercept for energy and/or force predictions.
"""

from .base import ModelScore as ModelScore
from .cuda_fchl18_krr import CudaFCHL18KRRModel as CudaFCHL18KRRModel
from .cuda_global_krr import CudaGlobalKRRModel as CudaGlobalKRRModel
from .cuda_global_rff import CudaGlobalRFFModel as CudaGlobalRFFModel
from .cuda_local_krr import CudaLocalKRRModel as CudaLocalKRRModel
from .cuda_local_rff import CudaLocalRFFModel as CudaLocalRFFModel
from .fchl18_krr import FCHL18KRRModel as FCHL18KRRModel
from .global_krr import GlobalKRRModel as GlobalKRRModel
from .global_rff import GlobalRFFModel as GlobalRFFModel
from .local_krr import LocalKRRModel as LocalKRRModel
from .local_rff import LocalRFFModel as LocalRFFModel
