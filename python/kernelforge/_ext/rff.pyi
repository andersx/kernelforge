from collections.abc import Sequence

import numpy as np
from numpy.typing import NDArray

F64 = NDArray[np.float64]
I32 = NDArray[np.int32]
Idx = Sequence[I32]

def features(X: F64, W: F64, b: F64) -> F64: ...
def gradient(X: F64, dX: F64, W: F64, b: F64) -> F64: ...
def full(X: F64, dX: F64, W: F64, b: F64) -> F64: ...
def gramian(X: F64, W: F64, b: F64, Y: F64, *, chunk_size: int = ...) -> tuple[F64, F64]: ...
def gradient_gramian(
    X: F64, dX: F64, W: F64, b: F64, dY: F64, *, chunk_size: int = ...
) -> tuple[F64, F64]: ...
def full_gramian(
    X: F64,
    dX: F64,
    W: F64,
    b: F64,
    Y: F64,
    dY: F64,
    *,
    energy_chunk: int = ...,
    gradient_chunk: int = ...,
) -> tuple[F64, F64]: ...
def gramian_rfp(X: F64, W: F64, b: F64, Y: F64, *, chunk_size: int = ...) -> tuple[F64, F64]: ...
def gradient_gramian_rfp(
    X: F64, dX: F64, W: F64, b: F64, dY: F64, *, chunk_size: int = ...
) -> tuple[F64, F64]: ...
def full_gramian_rfp(
    X: F64,
    dX: F64,
    W: F64,
    b: F64,
    Y: F64,
    dY: F64,
    *,
    energy_chunk: int = ...,
    gradient_chunk: int = ...,
) -> tuple[F64, F64]: ...
def features_elemental(X: F64, element_idx: Idx, W: F64, b: F64) -> F64: ...
def gradient_elemental(X: F64, dX: F64, element_idx: Idx, W: F64, b: F64) -> F64: ...
def full_elemental(X: F64, dX: F64, element_idx: Idx, W: F64, b: F64) -> F64: ...
def gramian_elemental(
    X: F64, element_idx: Idx, W: F64, b: F64, Y: F64, *, chunk_size: int = ...
) -> tuple[F64, F64]: ...
def gradient_gramian_elemental(
    X: F64, dX: F64, element_idx: Idx, W: F64, b: F64, dY: F64, *, chunk_size: int = ...
) -> tuple[F64, F64]: ...
def full_gramian_elemental(
    X: F64,
    dX: F64,
    element_idx: Idx,
    W: F64,
    b: F64,
    Y: F64,
    dY: F64,
    *,
    energy_chunk: int = ...,
    gradient_chunk: int = ...,
) -> tuple[F64, F64]: ...
def gramian_elemental_rfp(
    X: F64, element_idx: Idx, W: F64, b: F64, Y: F64, *, chunk_size: int = ...
) -> tuple[F64, F64]: ...
def gradient_gramian_elemental_rfp(
    X: F64, dX: F64, element_idx: Idx, W: F64, b: F64, dY: F64, *, chunk_size: int = ...
) -> tuple[F64, F64]: ...
def full_gramian_elemental_rfp(
    X: F64,
    dX: F64,
    element_idx: Idx,
    W: F64,
    b: F64,
    Y: F64,
    dY: F64,
    *,
    energy_chunk: int = ...,
    gradient_chunk: int = ...,
) -> tuple[F64, F64]: ...
