from os import PathLike
from typing import Literal, TypedDict, type_check_only
from typing_extensions import disjoint_base

from numpy.random.bit_generator import BitGenerator, SeedlessSeedSequence

__all__ = ["TRNG", "EntropySourceError"]

type _TRNGSource = Literal["auto", "hybrid", "rdseed", "rdrand", "rndrrs", "rndr", "hwrng", "os"]

@type_check_only
class _TRNGInternal(TypedDict):
    source: str
    resolved_source: str
    buffered: bool
    buffer_size: int
    device_path: str | None

@type_check_only
class _TRNGState(TypedDict):
    bit_generator: str
    state: _TRNGInternal

@type_check_only
class _TRNGHardwareInfo(TypedDict):
    arch: str
    os_backend: str
    rdseed: bool
    rdrand: bool
    rndrrs: bool
    rndr: bool
    hwrng: bool
    os: bool
    default_source: str
    available_sources: tuple[str, ...]

class EntropySourceError(RuntimeError): ...

def _available_sources() -> tuple[str, ...]: ...
def _hardware_info() -> _TRNGHardwareInfo: ...

@disjoint_base
class TRNG(BitGenerator):
    def __init__(
        self,
        source: _TRNGSource | str = ...,
        *,
        buffered: bool = ...,
        buffer_size: int = ...,
        device_path: str | bytes | PathLike[str] | PathLike[bytes] | None = ...,
        seed: SeedlessSeedSequence | None = ...,
    ) -> None: ...
    @property
    def source(self) -> str: ...
    @property
    def resolved_source(self) -> str: ...
    @property
    def buffered(self) -> bool: ...
    @property
    def buffer_size(self) -> int: ...
    @property
    def device_path(self) -> str | None: ...
    @property
    def bytes_generated(self) -> int: ...
    @property
    def health_failures(self) -> int: ...
    @property
    def underflow_fallbacks(self) -> int: ...
    def clear_buffer(self) -> None: ...
    def random_bytes(self, n: int) -> bytes: ...
    def spawn(self, n_children: int) -> list[TRNG]: ...
    @property  # type: ignore[override]
    def state(self) -> _TRNGState: ...  # pyrefly: ignore[bad-override]
    @state.setter
    def state(self, value: _TRNGState) -> None: ...  # ty: ignore[incompatible-property-override]
