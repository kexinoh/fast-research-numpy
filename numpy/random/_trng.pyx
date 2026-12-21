#cython: binding=True

import os

from cpython.bytes cimport PyBytes_AS_STRING, PyBytes_FromStringAndSize
from libc.stdint cimport uint8_t, uint32_t, uint64_t

import numpy as np
cimport numpy as np

from ._common cimport uint64_to_double
from .bit_generator cimport BitGenerator, SeedlessSeedSequence

__all__ = ['TRNG', 'EntropySourceError']

np.import_array()


class EntropySourceError(RuntimeError):
    """Raised when a true random entropy source is unavailable or fails."""


EntropySourceError.__module__ = 'numpy.random.trng'


cdef extern from "src/trng/trng.h":
    enum:
        TRNG_DEFAULT_BUFFER_SIZE
        TRNG_MAX_BUFFER_SIZE

    ctypedef enum trng_source_t:
        TRNG_SOURCE_AUTO
        TRNG_SOURCE_HYBRID
        TRNG_SOURCE_RDSEED
        TRNG_SOURCE_RDRAND
        TRNG_SOURCE_RNDRRS
        TRNG_SOURCE_RNDR
        TRNG_SOURCE_HWRNG
        TRNG_SOURCE_OS

    ctypedef enum trng_status_t:
        TRNG_OK
        TRNG_ERR_UNSUPPORTED
        TRNG_ERR_DEVICE_OPEN
        TRNG_ERR_DEVICE_READ
        TRNG_ERR_HW_UNDERFLOW
        TRNG_ERR_OS_ENTROPY
        TRNG_ERR_HEALTH_STUCK
        TRNG_ERR_ALLOC
        TRNG_ERR_INVALID_ARG

    ctypedef struct trng_hw_caps_t:
        int has_rdseed
        int has_rdrand
        int has_rndrrs
        int has_rndr
        int has_hwrng
        int has_os
        const char *arch
        const char *os_backend

    struct s_trng_state:
        trng_source_t requested_source
        trng_source_t resolved_source
        trng_source_t hybrid_hw_source
        int buffered
        size_t buffer_capacity
        size_t buffer_pos
        size_t buffer_len
        uint64_t *buffer
        int has_uint32
        uint32_t uinteger
        int hwrng_fd
        char *device_path
        uint64_t bytes_generated
        uint64_t underflow_fallbacks
        uint64_t health_failures
        int last_error
        int allow_fallback
        uint64_t last_word
        int has_last_word
        int consecutive_repeats

    ctypedef s_trng_state trng_state

    void trng_detect_hw_caps(trng_hw_caps_t *caps) noexcept nogil
    trng_source_t trng_best_hardware_source(const trng_hw_caps_t *caps) noexcept nogil
    const char *trng_source_name(trng_source_t source) noexcept nogil
    const char *trng_status_message(int status) noexcept nogil

    int trng_init(trng_state *state, trng_source_t source, int buffered,
                  size_t buffer_size, const char *device_path) noexcept nogil
    void trng_cleanup(trng_state *state) noexcept nogil
    void trng_clear_buffer(trng_state *state) noexcept nogil
    uint64_t trng_next64(trng_state *state) noexcept nogil
    uint32_t trng_next32(trng_state *state) noexcept nogil
    int trng_fill_bytes(trng_state *state, uint8_t *out, size_t nbytes) noexcept nogil


_SOURCE_MAP = {
    'auto': TRNG_SOURCE_AUTO,
    'hybrid': TRNG_SOURCE_HYBRID,
    'rdseed': TRNG_SOURCE_RDSEED,
    'rdrand': TRNG_SOURCE_RDRAND,
    'rndrrs': TRNG_SOURCE_RNDRRS,
    'rndr': TRNG_SOURCE_RNDR,
    'hwrng': TRNG_SOURCE_HWRNG,
    'os': TRNG_SOURCE_OS,
}


cdef trng_source_t _parse_source(object source) except *:
    if not isinstance(source, str):
        raise TypeError(f"source must be a str, got {type(source).__name__}")
    key = source.strip().lower()
    if key not in _SOURCE_MAP:
        valid = ', '.join(sorted(_SOURCE_MAP))
        raise ValueError(f"unknown TRNG source {source!r}; expected one of: {valid}")
    return <trng_source_t>_SOURCE_MAP[key]


cdef bytes _normalize_device_path(object device_path, trng_source_t src):
    if device_path is None:
        return None
    if src not in (TRNG_SOURCE_HWRNG, TRNG_SOURCE_HYBRID):
        raise ValueError(
            "device_path is only valid when source is 'hwrng' or 'hybrid'"
        )
    path_str = os.fspath(device_path)
    if isinstance(path_str, str):
        path_bytes = os.fsencode(path_str)
    elif isinstance(path_str, bytes):
        path_bytes = path_str
    else:
        raise TypeError("device_path must be a str, bytes, or os.PathLike")
    if len(path_bytes) == 0:
        raise ValueError("device_path must not be empty")
    return path_bytes


cdef uint64_t trng_uint64(void *st) noexcept nogil:
    return trng_next64(<trng_state *>st)


cdef uint32_t trng_uint32(void *st) noexcept nogil:
    return trng_next32(<trng_state *>st)


cdef double trng_double(void *st) noexcept nogil:
    return uint64_to_double(trng_next64(<trng_state *>st))


def _available_sources():
    """Return a tuple of entropy source names available on this platform."""
    cdef trng_hw_caps_t caps
    trng_detect_hw_caps(&caps)
    sources = []
    if caps.has_rdseed:
        sources.append('rdseed')
    if caps.has_rndrrs:
        sources.append('rndrrs')
    if caps.has_rdrand:
        sources.append('rdrand')
    if caps.has_rndr:
        sources.append('rndr')
    if caps.has_hwrng:
        sources.append('hwrng')
    if caps.has_os:
        sources.append('os')
    if (caps.has_rdseed or caps.has_rndrrs or caps.has_rdrand or
            caps.has_rndr or caps.has_hwrng) and caps.has_os:
        sources.append('hybrid')
    return tuple(sources)


def _hardware_info():
    """Return a dict describing detected hardware and OS entropy capabilities."""
    cdef trng_hw_caps_t caps
    cdef trng_source_t best
    trng_detect_hw_caps(&caps)
    best = trng_best_hardware_source(&caps)
    return {
        'arch': caps.arch.decode('ascii'),
        'os_backend': caps.os_backend.decode('ascii'),
        'rdseed': bool(caps.has_rdseed),
        'rdrand': bool(caps.has_rdrand),
        'rndrrs': bool(caps.has_rndrrs),
        'rndr': bool(caps.has_rndr),
        'hwrng': bool(caps.has_hwrng),
        'os': bool(caps.has_os),
        'default_source': trng_source_name(best).decode('ascii'),
        'available_sources': _available_sources(),
    }


cdef class TRNG(BitGenerator):
    # the first line is used to populate `__text_signature__`
    """TRNG(source='auto', *, buffered=True, buffer_size=64, device_path=None, seed=None)\n--

    BitGenerator backed by a True Random Number Generator (hardware / OS entropy).

    Unlike deterministic pseudo-random bit generators such as `PCG64` or
    `SFC64`, `TRNG` draws non-deterministic random bits directly from physical
    hardware entropy instructions (``RDSEED``, ``RDRAND``, ``RNDRRS``,
    ``RNDR``), a hardware RNG device (``/dev/hwrng``), the operating system's
    cryptographic entropy pool (``getrandom``, ``arc4random_buf``,
    ``BCryptGenRandom``), or a defense-in-depth XOR hybrid of hardware and OS
    entropy.

    Parameters
    ----------
    source : {'auto', 'hybrid', 'rdseed', 'rdrand', 'rndrrs', 'rndr', 'hwrng', 'os'}, optional
        Entropy source to use. Default is ``'auto'``, which selects the
        highest-priority hardware entropy source available on the current CPU
        and falls back to the OS cryptographic entropy source.
        ``'hybrid'`` XOR-mixes hardware RNG output with OS entropy.
    buffered : bool, optional
        If True (default), refill an internal C buffer of ``buffer_size``
        64-bit words per backend call to amortize syscall overhead while
        erasing each consumed word immediately for forward secrecy. If False,
        every draw queries the entropy backend directly.
    buffer_size : int, optional
        Number of 64-bit words in the internal entropy buffer when
        ``buffered=True`` (default 64, i.e. 512 bytes; max 65536).
    device_path : str or os.PathLike, optional
        Custom device path when ``source`` is ``'hwrng'`` or ``'hybrid'``
        (defaults to ``'/dev/hwrng'`` on POSIX systems).
    seed : None or SeedlessSeedSequence, optional
        Must be ``None`` or a `SeedlessSeedSequence`. Passing a deterministic
        seed raises ``ValueError``.

    Notes
    -----
    `TRNG` runs a lightweight continuous stuck-output health monitor inspired
    by NIST SP 800-90B Section 4.4 (Repetition Count Test) on every 64-bit
    entropy word. If an identical 64-bit value repeats four consecutive times,
    a fault is recorded and `EntropySourceError` is raised.

    `TRNG` is fully compatible with `numpy.random.Generator`, enabling all
    NumPy random distributions to be driven directly by true hardware/OS
    entropy::

        >>> from numpy.random import Generator, TRNG
        >>> rng = Generator(TRNG())
        >>> rng.normal(size=5)  # doctest: +SKIP
    """

    cdef trng_state rng_state
    cdef bint _initialized

    def __cinit__(self):
        self._initialized = False
        self.rng_state.hwrng_fd = -1
        self.rng_state.buffer = NULL
        self.rng_state.device_path = NULL

    def __init__(self, source='auto', *, buffered=True,
                 buffer_size=TRNG_DEFAULT_BUFFER_SIZE,
                 device_path=None, seed=None):
        cdef trng_source_t src
        cdef int buf_flag
        cdef Py_ssize_t buf_sz
        cdef bytes dev_bytes = None
        cdef const char *dev_cstr = NULL
        cdef int rc

        if seed is not None and not isinstance(seed, SeedlessSeedSequence):
            raise ValueError(
                "TRNG is a non-deterministic true random number generator "
                "and does not accept a deterministic seed."
            )

        BitGenerator.__init__(self, SeedlessSeedSequence())

        src = _parse_source(source)
        buf_flag = 1 if bool(buffered) else 0
        if not isinstance(buffer_size, (int, np.integer)) or isinstance(buffer_size, bool):
            raise TypeError("buffer_size must be an integer")
        buf_sz = int(buffer_size)
        if buf_sz < 0 or buf_sz > TRNG_MAX_BUFFER_SIZE:
            raise ValueError(
                f"buffer_size must be between 0 and {TRNG_MAX_BUFFER_SIZE}, got {buf_sz}"
            )
        if buf_sz == 0:
            buf_flag = 0

        dev_bytes = _normalize_device_path(device_path, src)
        if dev_bytes is not None:
            dev_cstr = dev_bytes

        rc = trng_init(&self.rng_state, src, buf_flag, <size_t>buf_sz, dev_cstr)
        if rc != TRNG_OK:
            msg = trng_status_message(rc).decode('ascii')
            raise EntropySourceError(f"Failed to initialize TRNG ({source!r}): {msg}")

        self._initialized = True
        self._bitgen.state = <void *>&self.rng_state
        self._bitgen.next_uint64 = &trng_uint64
        self._bitgen.next_uint32 = &trng_uint32
        self._bitgen.next_double = &trng_double
        self._bitgen.next_raw = &trng_uint64

    def __dealloc__(self):
        if self._initialized:
            trng_cleanup(&self.rng_state)
            self._initialized = False

    def __repr__(self):
        return (
            f"{self.__class__.__name__}("
            f"source={self.source!r}, "
            f"resolved_source={self.resolved_source!r}, "
            f"buffered={self.buffered!r})"
        )

    @property
    def source(self):
        """Configured entropy source name."""
        return trng_source_name(self.rng_state.requested_source).decode('ascii')

    @property
    def resolved_source(self):
        """Active entropy backend resolved at initialization time."""
        cdef str base = trng_source_name(self.rng_state.resolved_source).decode('ascii')
        if self.rng_state.resolved_source == TRNG_SOURCE_HYBRID:
            hw = trng_source_name(self.rng_state.hybrid_hw_source).decode('ascii')
            return f"hybrid({hw}+os)"
        return base

    @property
    def buffered(self):
        """Whether internal entropy buffering is enabled."""
        return bool(self.rng_state.buffered)

    @property
    def buffer_size(self):
        """Internal entropy buffer capacity in 64-bit words."""
        return int(self.rng_state.buffer_capacity)

    @property
    def device_path(self):
        """Configured hardware RNG device path, if any."""
        if self.rng_state.device_path == NULL:
            return None
        return os.fsdecode(self.rng_state.device_path)

    @property
    def bytes_generated(self):
        """Total entropy bytes drawn from the underlying source by this instance."""
        with self.lock:
            return int(self.rng_state.bytes_generated)

    @property
    def health_failures(self):
        """Number of continuous health-check faults detected on this instance."""
        with self.lock:
            return int(self.rng_state.health_failures)

    @property
    def underflow_fallbacks(self):
        """Number of transient hardware underflow fallbacks to OS entropy (auto mode)."""
        with self.lock:
            return int(self.rng_state.underflow_fallbacks)

    def clear_buffer(self):
        """Securely zero and discard any buffered entropy."""
        with self.lock:
            trng_clear_buffer(&self.rng_state)

    def random_bytes(self, Py_ssize_t n):
        """
        random_bytes(n)

        Generate ``n`` true random bytes directly from the entropy source.

        Parameters
        ----------
        n : int
            Number of bytes to generate (must be non-negative).

        Returns
        -------
        out : bytes
            Freshly drawn random bytes.
        """
        cdef bytes result
        cdef uint8_t *buf_ptr
        cdef int rc = TRNG_OK

        if n < 0:
            raise ValueError("n must be non-negative")
        if n == 0:
            return b''

        result = PyBytes_FromStringAndSize(NULL, n)
        buf_ptr = <uint8_t *>PyBytes_AS_STRING(result)
        with self.lock:
            self.rng_state.last_error = TRNG_OK
            with nogil:
                rc = trng_fill_bytes(&self.rng_state, buf_ptr, <size_t>n)
        if rc != TRNG_OK:
            msg = trng_status_message(rc).decode('ascii')
            raise EntropySourceError(f"TRNG entropy generation failed: {msg}")
        return result

    def random_raw(self, size=None, output=True):
        """
        random_raw(size=None, output=True)

        Return raw unsigned 64-bit true random integers from the entropy source.
        """
        cdef int rc = TRNG_OK
        with self.lock:
            self.rng_state.last_error = TRNG_OK
            result = BitGenerator.random_raw(self, size=size, output=output)
            rc = self.rng_state.last_error
        if rc != TRNG_OK:
            msg = trng_status_message(rc).decode('ascii')
            raise EntropySourceError(f"TRNG entropy generation failed: {msg}")
        return result

    def spawn(self, int n_children):
        """
        spawn(n_children)

        Create ``n_children`` independent `TRNG` instances with the same
        entropy source configuration.
        """
        if n_children < 0:
            raise ValueError("n_children must be non-negative")
        return [
            type(self)(
                source=self.source,
                buffered=self.buffered,
                buffer_size=self.buffer_size if self.buffered else 0,
                device_path=self.device_path,
            )
            for _ in range(n_children)
        ]

    @property
    def state(self):
        """
        Get or set the TRNG configuration state.

        Because `TRNG` is non-deterministic, its state dictionary records only
        its configuration (source, buffering parameters, device path) and never
        exposes or replays buffered entropy bytes.
        """
        with self.lock:
            return {
                'bit_generator': self.__class__.__name__,
                'state': {
                    'source': self.source,
                    'resolved_source': self.resolved_source,
                    'buffered': self.buffered,
                    'buffer_size': self.buffer_size,
                    'device_path': self.device_path,
                },
            }

    @state.setter
    def state(self, value):
        cdef trng_state new_state
        cdef trng_source_t src
        cdef int buf_flag
        cdef Py_ssize_t buf_sz
        cdef bytes dev_bytes = None
        cdef const char *dev_cstr = NULL
        cdef int rc

        if not isinstance(value, dict):
            raise TypeError('state must be a dict')
        bitgen = value.get('bit_generator', '')
        if bitgen != self.__class__.__name__:
            raise ValueError(f'state must be for a {self.__class__.__name__} RNG')

        inner = value.get('state')
        if not isinstance(inner, dict):
            raise ValueError("state['state'] must be a dict")

        source = inner.get('source', 'auto')
        buffered = inner.get('buffered', True)
        buffer_size = inner.get('buffer_size', TRNG_DEFAULT_BUFFER_SIZE)
        device_path = inner.get('device_path', None)

        src = _parse_source(source)
        buf_flag = 1 if bool(buffered) else 0
        if not isinstance(buffer_size, (int, np.integer)) or isinstance(buffer_size, bool):
            raise TypeError("buffer_size must be an integer")
        buf_sz = int(buffer_size)
        if buf_sz < 0 or buf_sz > TRNG_MAX_BUFFER_SIZE:
            raise ValueError(
                f"buffer_size must be between 0 and {TRNG_MAX_BUFFER_SIZE}, got {buf_sz}"
            )
        if buf_sz == 0:
            buf_flag = 0

        dev_bytes = _normalize_device_path(device_path, src)
        if dev_bytes is not None:
            dev_cstr = dev_bytes

        rc = trng_init(&new_state, src, buf_flag, <size_t>buf_sz, dev_cstr)
        if rc != TRNG_OK:
            msg = trng_status_message(rc).decode('ascii')
            raise EntropySourceError(f"Failed to restore TRNG state ({source!r}): {msg}")

        with self.lock:
            if self._initialized:
                trng_cleanup(&self.rng_state)
            self.rng_state = new_state
            self._initialized = True
