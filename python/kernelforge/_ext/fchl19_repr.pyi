from collections.abc import Sequence

import numpy as np
from numpy.typing import NDArray

def rep_size(
    n_elements: int,
    *,
    nRs2: int = 24,
    nRs3: int = 20,
    nFourier: int = 1,
    three_body_type: str = "odd_fourier_rbar",
    nRs3_minus: int = 0,
    nCosine: int = 0,
) -> int: ...
def generate(
    R: NDArray[np.float64],
    Z: NDArray[np.int32],
    *,
    elements: Sequence[int] = (1, 6, 7, 8, 16),
    nRs2: int = 24,
    nRs3: int = 20,
    nFourier: int = 1,
    eta2: float = 0.32,
    eta3: float = 2.7,
    zeta: float = 3.141592653589793,
    rcut: float = 8.0,
    acut: float = 8.0,
    two_body_decay: float = 1.8,
    three_body_decay: float = 0.57,
    three_body_weight: float = 13.4,
    two_body_type: str = "log_normal",
    three_body_type: str = "odd_fourier_rbar",
    nRs3_minus: int = 0,
    eta3_minus: float = 2.7,
    nCosine: int = 0,
) -> NDArray[np.float64]: ...
def generate_with_gradients(
    R: NDArray[np.float64],
    Z: NDArray[np.int32],
    *,
    elements: Sequence[int] = (1, 6, 7, 8, 16),
    nRs2: int = 24,
    nRs3: int = 20,
    nFourier: int = 1,
    eta2: float = 0.32,
    eta3: float = 2.7,
    zeta: float = 3.141592653589793,
    rcut: float = 8.0,
    acut: float = 8.0,
    two_body_decay: float = 1.8,
    three_body_decay: float = 0.57,
    three_body_weight: float = 13.4,
    two_body_type: str = "log_normal",
    three_body_type: str = "odd_fourier_rbar",
    nRs3_minus: int = 0,
    eta3_minus: float = 2.7,
    nCosine: int = 0,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]: ...
