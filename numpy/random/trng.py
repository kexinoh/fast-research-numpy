"""
===========================================
True Random Number Generation (``trng``)
===========================================

True random number generation backed by hardware entropy instructions
(``RDSEED``, ``RDRAND``, ``RNDRRS``, ``RNDR``), hardware RNG devices
(``/dev/hwrng``), the operating system's cryptographic entropy pool
(``getrandom``, ``arc4random_buf``, ``BCryptGenRandom``), or a hybrid XOR
combination of hardware and OS entropy.

Use ``default_trng()`` to construct a `~numpy.random.Generator` driven by
`TRNG` and access all NumPy random distributions with true entropy.
"""

import math

import numpy as np

from ._generator import Generator
from ._trng import TRNG, EntropySourceError, _available_sources, _hardware_info

__all__ = [
    'TRNG',
    'EntropySourceError',
    'available_sources',
    'default_trng',
    'hardware_info',
    'health_check',
    'integers',
    'random',
    'random_bytes',
    'random_uint64',
]


def available_sources():
    """Return a tuple of true random entropy sources available on this host.

    Returns
    -------
    sources : tuple of str
        Available source identifiers in priority order, such as
        ``('rdseed', 'rdrand', 'os', 'hybrid')``.
    """
    return _available_sources()


def hardware_info():
    """Return detected hardware and OS entropy capabilities for this platform.

    Returns
    -------
    info : dict
        Dictionary containing ``arch``, ``os_backend``, boolean capability
        flags (``rdseed``, ``rdrand``, ``rndrrs``, ``rndr``, ``hwrng``,
        ``os``), ``default_source``, and ``available_sources``.
    """
    return _hardware_info()


def default_trng(source='auto', *, buffered=True, buffer_size=64,
                 device_path=None):
    """Construct a `~numpy.random.Generator` backed by a `TRNG` BitGenerator.

    Parameters
    ----------
    source : str or TRNG or Generator, optional
        Entropy source name (``'auto'``, ``'hybrid'``, ``'rdseed'``,
        ``'rdrand'``, ``'rndrrs'``, ``'rndr'``, ``'hwrng'``, or ``'os'``).
        If an existing `TRNG` instance is passed, it is wrapped in a new
        `Generator`. If a `Generator` whose bit generator is already a `TRNG`
        is passed, it is returned directly.
    buffered : bool, optional
        Enable internal C entropy buffering (default True).
    buffer_size : int, optional
        Internal buffer size in 64-bit words when ``buffered=True``
        (default 64).
    device_path : str or os.PathLike, optional
        Custom hardware RNG device path for ``source='hwrng'`` or
        ``source='hybrid'``.

    Returns
    -------
    rng : Generator
        A `~numpy.random.Generator` drawing random bits from `TRNG`.
    """
    if isinstance(source, TRNG):
        return Generator(source)
    if isinstance(source, Generator):
        if isinstance(source.bit_generator, TRNG):
            return source
        raise TypeError(
            "Generator passed to default_trng must be backed by a TRNG "
            f"BitGenerator, got {type(source.bit_generator).__name__}"
        )
    return Generator(
        TRNG(
            source=source,
            buffered=buffered,
            buffer_size=buffer_size,
            device_path=device_path,
        )
    )


def random_bytes(n, *, source='auto', device_path=None):
    """Return ``n`` true random bytes directly from the entropy source.

    Parameters
    ----------
    n : int
        Number of random bytes to generate.
    source : str, optional
        Entropy source name (default ``'auto'``).
    device_path : str or os.PathLike, optional
        Custom hardware RNG device path for ``'hwrng'`` / ``'hybrid'``.

    Returns
    -------
    out : bytes
        Fresh true random bytes.
    """
    bg = TRNG(source=source, buffered=False, device_path=device_path)
    return bg.random_bytes(n)


def random_uint64(size=None, *, source='auto', device_path=None):
    """Return true random unsigned 64-bit integers.

    Parameters
    ----------
    size : int or tuple of ints, optional
        Output shape. If None (default), returns a single Python ``int``
        (matching ``BitGenerator.random_raw()``).
    source : str, optional
        Entropy source name (default ``'auto'``).
    device_path : str or os.PathLike, optional
        Custom hardware RNG device path for ``'hwrng'`` / ``'hybrid'``.

    Returns
    -------
    out : int or ndarray of uint64
        Drawn unsigned 64-bit values.
    """
    bg = TRNG(source=source, buffered=(size is not None), device_path=device_path)
    return bg.random_raw(size=size)


def random(size=None, dtype=np.float64, *, source='auto', device_path=None):
    """Return true random floats in the half-open interval ``[0.0, 1.0)``.

    Parameters
    ----------
    size : int or tuple of ints, optional
        Output shape. Default is None, returning a single float.
    dtype : dtype, optional
        Desired dtype of the result (``float64`` or ``float32``).
    source : str, optional
        Entropy source name (default ``'auto'``).
    device_path : str or os.PathLike, optional
        Custom hardware RNG device path for ``'hwrng'`` / ``'hybrid'``.

    Returns
    -------
    out : float or ndarray of floats
        Uniform true random samples in ``[0.0, 1.0)``.
    """
    rng = default_trng(
        source=source, buffered=(size is not None), device_path=device_path
    )
    return rng.random(size=size, dtype=dtype)


def integers(low, high=None, size=None, dtype=np.int64, endpoint=False, *,
             source='auto', device_path=None):
    """Return true random integers from ``low`` (inclusive) to ``high``.

    Parameters
    ----------
    low : int or array-like of ints
        Lowest (signed) integer to be drawn (or upper bound if ``high=None``).
    high : int or array-like of ints, optional
        One above the largest integer to be drawn (or inclusive when
        ``endpoint=True``).
    size : int or tuple of ints, optional
        Output shape.
    dtype : dtype, optional
        Desired integer dtype (default ``np.int64``).
    endpoint : bool, optional
        If True, sample from ``[low, high]`` instead of ``[low, high)``.
    source : str, optional
        Entropy source name (default ``'auto'``).
    device_path : str or os.PathLike, optional
        Custom hardware RNG device path for ``'hwrng'`` / ``'hybrid'``.

    Returns
    -------
    out : int or ndarray of ints
        Unbiased true random integer(s).
    """
    rng = default_trng(
        source=source, buffered=(size is not None), device_path=device_path
    )
    return rng.integers(
        low=low, high=high, size=size, dtype=dtype, endpoint=endpoint
    )


def _chi_square_p_value(stat, df):
    """Approximate upper-tail p-value for chi-square via Wilson-Hilferty."""
    if stat <= 0.0:
        return 1.0
    k = float(df)
    cube = (stat / k) ** (1.0 / 3.0)
    mean = 1.0 - 2.0 / (9.0 * k)
    std = math.sqrt(2.0 / (9.0 * k))
    z = (cube - mean) / std
    return 0.5 * math.erfc(z / math.sqrt(2.0))


def health_check(n_bytes=4096, *, source='auto', device_path=None):
    """Run statistical and NIST SP 800-90B-style health tests on a TRNG source.

    Draws ``n_bytes`` fresh bytes from the specified entropy source and evaluates:

    - Repetition Count Test (RCT): flags long runs of identical consecutive bytes.
    - Adaptive Proportion Test (APT): checks max byte frequency in 512-byte windows.
    - Monobit bit-frequency test (NIST SP 800-22 Section 2.1).
    - Byte-level Shannon entropy and min-entropy estimates (bits per byte).
    - Byte uniformity chi-square statistic (255 degrees of freedom).

    Parameters
    ----------
    n_bytes : int, optional
        Sample size in bytes (minimum 512, default 4096).
    source : str, optional
        Entropy source name (default ``'auto'``).
    device_path : str or os.PathLike, optional
        Custom hardware RNG device path for ``'hwrng'`` / ``'hybrid'``.

    Returns
    -------
    report : dict
        Health test report with ``passed`` boolean and detailed metrics.
    """
    if not isinstance(n_bytes, (int, np.integer)) or isinstance(n_bytes, bool):
        raise TypeError("n_bytes must be an integer")
    n_bytes = int(n_bytes)
    if n_bytes < 512:
        raise ValueError("n_bytes must be at least 512 for meaningful health checks")

    bg = TRNG(source=source, buffered=False, device_path=device_path)
    raw = bg.random_bytes(n_bytes)
    data = np.frombuffer(raw, dtype=np.uint8)

    # 1. NIST SP 800-90B Repetition Count Test (byte-level, H=4.0, alpha=2^-20 -> C=6)
    rct_cutoff = 6
    max_run = 1
    current_run = 1
    diffs = np.diff(data)
    if diffs.size > 0:
        for is_same in (diffs == 0):
            if is_same:
                current_run += 1
                if current_run > max_run:
                    max_run = current_run
            else:
                current_run = 1
    rct_passed = max_run < rct_cutoff

    # 2. NIST SP 800-90B Adaptive Proportion Test (W=512, byte alphabet)
    # Expected count of the first byte in remaining 511 bytes is ~2.0;
    # cutoff 16 has false-positive rate < 10^-9 for uniform bytes.
    apt_window = 512
    apt_cutoff = 16
    apt_max_count = 0
    for start in range(0, n_bytes - apt_window + 1, apt_window):
        window = data[start:start + apt_window]
        count = int(np.count_nonzero(window == window[0]))
        if count > apt_max_count:
            apt_max_count = count
    apt_passed = apt_max_count < apt_cutoff

    # 3. Byte histogram, Shannon entropy, min-entropy, chi-square
    counts = np.bincount(data, minlength=256).astype(np.float64)
    probs = counts / float(n_bytes)
    nonzero = probs[probs > 0.0]
    shannon_entropy = float(-np.sum(nonzero * np.log2(nonzero)))
    min_entropy = float(-math.log2(float(np.max(probs))))

    expected = float(n_bytes) / 256.0
    chi_square = float(np.sum(((counts - expected) ** 2) / expected))
    chi_square_p = float(_chi_square_p_value(chi_square, 255))

    # 4. Monobit frequency test (NIST SP 800-22 Section 2.1)
    n_bits = n_bytes * 8
    ones = int(np.unpackbits(data).sum())
    s_obs = abs(2 * ones - n_bits) / math.sqrt(float(n_bits))
    monobit_p = float(math.erfc(s_obs / math.sqrt(2.0)))
    monobit_passed = monobit_p >= 1e-4

    # Combined health verdict (conservative thresholds to avoid spurious failures
    # on healthy random sources while reliably catching broken/biased sources)
    entropy_passed = shannon_entropy >= 7.0 and min_entropy >= 4.0
    chi_square_passed = chi_square_p >= 1e-6

    passed = bool(
        rct_passed
        and apt_passed
        and monobit_passed
        and entropy_passed
        and chi_square_passed
        and bg.health_failures == 0
    )

    return {
        'passed': passed,
        'source': bg.source,
        'resolved_source': bg.resolved_source,
        'n_bytes': n_bytes,
        'shannon_entropy_per_byte': shannon_entropy,
        'min_entropy_per_byte': min_entropy,
        'ones_ratio': float(ones) / float(n_bits),
        'monobit_p_value': monobit_p,
        'chi_square': chi_square,
        'chi_square_p_value': chi_square_p,
        'max_byte_run': int(max_run),
        'repetition_count_passed': bool(rct_passed),
        'adaptive_proportion_max': int(apt_max_count),
        'adaptive_proportion_passed': bool(apt_passed),
        'continuous_health_failures': bg.health_failures,
    }
