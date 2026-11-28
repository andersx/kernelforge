"""KernelForge - Optimized kernels for machine learning."""

try:
    from importlib.metadata import PackageNotFoundError, version

    __version__ = version("kernelforge")
except PackageNotFoundError:
    __version__ = "unknown"

from ._errors import LinAlgError as LinAlgError
from ._ext.kitchen_sinks import (
    rff_features as rff_features,
)
from ._ext.kitchen_sinks import (
    rff_features_elemental as rff_features_elemental,
)
from ._ext.kitchen_sinks import (
    rff_full as rff_full,
)
from ._ext.kitchen_sinks import (
    rff_full_elemental as rff_full_elemental,
)
from ._ext.kitchen_sinks import (
    rff_full_gramian_elemental as rff_full_gramian_elemental,
)
from ._ext.kitchen_sinks import (
    rff_full_gramian_elemental_rfp as rff_full_gramian_elemental_rfp,
)
from ._ext.kitchen_sinks import (
    rff_full_gramian_symm as rff_full_gramian_symm,
)
from ._ext.kitchen_sinks import (
    rff_full_gramian_symm_rfp as rff_full_gramian_symm_rfp,
)
from ._ext.kitchen_sinks import (
    rff_gradient as rff_gradient,
)
from ._ext.kitchen_sinks import (
    rff_gradient_elemental as rff_gradient_elemental,
)
from ._ext.kitchen_sinks import (
    rff_gradient_gramian_elemental as rff_gradient_gramian_elemental,
)
from ._ext.kitchen_sinks import (
    rff_gradient_gramian_elemental_rfp as rff_gradient_gramian_elemental_rfp,
)
from ._ext.kitchen_sinks import (
    rff_gradient_gramian_symm as rff_gradient_gramian_symm,
)
from ._ext.kitchen_sinks import (
    rff_gradient_gramian_symm_rfp as rff_gradient_gramian_symm_rfp,
)
from ._ext.kitchen_sinks import (
    rff_gramian_elemental as rff_gramian_elemental,
)
from ._ext.kitchen_sinks import (
    rff_gramian_elemental_rfp as rff_gramian_elemental_rfp,
)
from ._ext.kitchen_sinks import (
    rff_gramian_symm as rff_gramian_symm,
)
from ._ext.kitchen_sinks import (
    rff_gramian_symm_rfp as rff_gramian_symm_rfp,
)
from .ase_calculator import KernelForgeCalculator as KernelForgeCalculator
from .md import run_md as run_md
from .models import CudaFCHL18KRRModel as CudaFCHL18KRRModel
from .models import CudaGlobalRFFModel as CudaGlobalRFFModel
from .models import CudaLocalRFFModel as CudaLocalRFFModel
from .models import FCHL18KRRModel as FCHL18KRRModel
from .models import GlobalKRRModel as GlobalKRRModel
from .models import GlobalRFFModel as GlobalRFFModel
from .models import LocalKRRModel as LocalKRRModel
from .models import LocalRFFModel as LocalRFFModel
