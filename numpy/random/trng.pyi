from os import PathLike
from typing import Literal, TypedDict, overload, type_check_only

import numpy as np
from numpy._typing import (
    NDArray,
    _ArrayLikeInt_co,
    _DTypeLikeInt,
    _DTypeLikeUInt,
    _ShapeLike,
)
from numpy.random._generator import Generator
from numpy.random._trng import (
    TRNG,
    EntropySourceError,
    _TRNGHardwareInfo,
    _TRNGSource,
)

__all__ = [
    "TRNG",
    "EntropySourceError",
    "available_sources",
    "default_trng",
    "hardware_info",
    "health_check",
    "integers",
    "random",
    "random_bytes",
    "random_uint64",
]

@type_check_only
class _TRNGHealthReport(TypedDict):
    passed: bool
    source: str
    resolved_source: str
    n_bytes: int
    shannon_entropy_per_byte: float
    min_entropy_per_byte: float
    ones_ratio: float
    monobit_p_value: float
    chi_square: float
    chi_square_p_value: float
    max_byte_run: int
    repetition_count_passed: bool
    adaptive_proportion_max: int
    adaptive_proportion_passed: bool
    continuous_health_failures: int

type _DevicePath = str | bytes | PathLike[str] | PathLike[bytes] | None

def available_sources() -> tuple[str, ...]: ...
def hardware_info() -> _TRNGHardwareInfo: ...
def default_trng(
    source: _TRNGSource | str | TRNG | Generator = ...,
    *,
    buffered: bool = ...,
    buffer_size: int = ...,
    device_path: _DevicePath = ...,
) -> Generator: ...
def random_bytes(
    n: int,
    *,
    source: _TRNGSource | str = ...,
    device_path: _DevicePath = ...,
) -> bytes: ...

@overload
def random_uint64(
    size: None = None,
    *,
    source: _TRNGSource | str = ...,
    device_path: _DevicePath = ...,
) -> int: ...
@overload
def random_uint64(
    size: _ShapeLike,
    *,
    source: _TRNGSource | str = ...,
    device_path: _DevicePath = ...,
) -> NDArray[np.uint64]: ...

@overload
def random(
    size: None = None,
    dtype: Literal["float64", "d", "f8"] | type[float] | np.dtype[np.float64] = ...,
    *,
    source: _TRNGSource | str = ...,
    device_path: _DevicePath = ...,
) -> float: ...
@overload
def random(
    size: _ShapeLike,
    dtype: Literal["float64", "d", "f8"] | type[float] | np.dtype[np.float64] = ...,
    *,
    source: _TRNGSource | str = ...,
    device_path: _DevicePath = ...,
) -> NDArray[np.float64]: ...
@overload
def random(
    size: None = None,
    dtype: Literal["float32", "f", "f4"] | np.dtype[np.float32] = ...,
    *,
    source: _TRNGSource | str = ...,
    device_path: _DevicePath = ...,
) -> np.float32: ...
@overload
def random(
    size: _ShapeLike,
    dtype: Literal["float32", "f", "f4"] | np.dtype[np.float32] = ...,
    *,
    source: _TRNGSource | str = ...,
    device_path: _DevicePath = ...,
) -> NDArray[np.float32]: ...

def integers(
    low: int | _ArrayLikeInt_co,
    high: int | _ArrayLikeInt_co | None = ...,
    size: _ShapeLike | None = ...,
    dtype: _DTypeLikeInt | _DTypeLikeUInt = ...,
    endpoint: bool = ...,
    *,
    source: _TRNGSource | str = ...,
    device_path: _DevicePath = ...,
) -> np.integer | NDArray[np.integer]: ...

def health_check(
    n_bytes: int = ...,
    *,
    source: _TRNGSource | str = ...,
    device_path: _DevicePath = ...,
) -> _TRNGHealthReport: ...
