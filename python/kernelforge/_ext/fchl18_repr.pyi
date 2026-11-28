from collections.abc import Sequence

import numpy as np
from numpy.typing import NDArray

def generate(
    R: Sequence[NDArray[np.float64]],
    Z: Sequence[NDArray[np.int32]],
    *,
    max_size: int | None = None,
    cut_distance: float = 5.0,
) -> tuple[NDArray[np.float64], NDArray[np.int32], NDArray[np.int32]]: ...
