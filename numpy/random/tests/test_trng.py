from concurrent.futures import ThreadPoolExecutor
import os
import pickle
import sys

import pytest

import numpy as np
from numpy.random import Generator, TRNG, trng
from numpy.random.bit_generator import BitGenerator, SeedlessSeedSequence
from numpy.random.trng import (
    EntropySourceError,
    available_sources,
    default_trng,
    hardware_info,
    health_check,
)
from numpy.testing import assert_equal


class TestTRNGCapabilities:
    def test_hardware_info_structure(self):
        info = hardware_info()
        assert isinstance(info, dict)
        for key in (
            'arch', 'os_backend', 'rdseed', 'rdrand', 'rndrrs',
            'rndr', 'hwrng', 'os', 'default_source', 'available_sources',
        ):
            assert key in info
        assert info['os'] is True
        assert 'os' in info['available_sources']
        assert info['default_source'] in info['available_sources']

    def test_available_sources(self):
        sources = available_sources()
        assert isinstance(sources, tuple)
        assert 'os' in sources
        assert len(sources) >= 1
        # Every reported available source should initialize cleanly
        for src in sources:
            bg = TRNG(source=src)
            val = bg.random_raw()
            assert isinstance(val, int)
            assert 0 <= val < (1 << 64)


class TestTRNGConstructionAndConfig:
    def test_default_construction(self):
        bg = TRNG()
        assert isinstance(bg, BitGenerator)
        assert isinstance(bg.seed_seq, SeedlessSeedSequence)
        assert bg.source == 'auto'
        assert bg.resolved_source in available_sources()
        assert bg.buffered is True
        assert bg.buffer_size == 64
        assert bg.device_path is None
        assert bg.health_failures == 0
        assert 'TRNG(' in repr(bg)

    def test_rejects_deterministic_seed(self):
        with pytest.raises(ValueError, match="does not accept a deterministic seed"):
            TRNG(seed=42)
        with pytest.raises(ValueError, match="does not accept a deterministic seed"):
            TRNG(seed=np.random.SeedSequence(123))
        # SeedlessSeedSequence is accepted
        bg = TRNG(seed=SeedlessSeedSequence())
        assert isinstance(bg.seed_seq, SeedlessSeedSequence)

    def test_invalid_arguments(self):
        with pytest.raises(ValueError, match="unknown TRNG source"):
            TRNG(source='not_a_real_source')
        with pytest.raises(TypeError, match="source must be a str"):
            TRNG(source=123)
        with pytest.raises(ValueError, match="buffer_size"):
            TRNG(buffer_size=-1)
        with pytest.raises(ValueError, match="buffer_size"):
            TRNG(buffer_size=100000)
        with pytest.raises(TypeError, match="buffer_size"):
            TRNG(buffer_size=True)
        with pytest.raises(ValueError, match="device_path is only valid"):
            TRNG(source='os', device_path='/dev/urandom')

    def test_unbuffered_and_custom_buffer(self):
        bg_unbuf = TRNG(source='os', buffered=False)
        assert bg_unbuf.buffered is False
        assert bg_unbuf.buffer_size == 0
        arr = bg_unbuf.random_raw(size=10)
        assert arr.shape == (10,)
        assert arr.dtype == np.uint64
        assert bg_unbuf.bytes_generated == 80

        bg_zero = TRNG(source='os', buffered=True, buffer_size=0)
        assert bg_zero.buffered is False

        bg_custom = TRNG(source='os', buffered=True, buffer_size=16)
        assert bg_custom.buffered is True
        assert bg_custom.buffer_size == 16
        _ = bg_custom.random_raw()
        # Refilled 16 uint64 words = 128 bytes
        assert bg_custom.bytes_generated == 128
        bg_custom.clear_buffer()
        _ = bg_custom.random_raw()
        # Buffer cleared, so next draw must refill another 128 bytes
        assert bg_custom.bytes_generated == 256

    def test_non_determinism(self):
        a = TRNG().random_bytes(32)
        b = TRNG().random_bytes(32)
        assert len(a) == 32
        assert len(b) == 32
        assert a != b

    def test_random_bytes_edge_cases(self):
        bg = TRNG()
        assert bg.random_bytes(0) == b''
        for n in (1, 7, 8, 9, 31, 32, 63, 64, 513, 4096):
            data = bg.random_bytes(n)
            assert isinstance(data, bytes)
            assert len(data) == n
        with pytest.raises(ValueError, match="non-negative"):
            bg.random_bytes(-1)

    @pytest.mark.skipif(sys.platform == 'win32', reason="POSIX device path test")
    def test_custom_device_path_and_stuck_fault_detection(self, tmp_path):
        # 1. Valid readable entropy stream via device_path
        bg = TRNG(source='hwrng', device_path='/dev/urandom', buffered=False)
        assert bg.resolved_source == 'hwrng'
        assert bg.device_path == '/dev/urandom'
        sample = bg.random_bytes(32)
        assert len(sample) == 32

        # 2. Hybrid mode mixing custom device with OS entropy
        bg_hybrid = TRNG(source='hybrid', device_path='/dev/urandom')
        assert bg_hybrid.resolved_source == 'hybrid(hwrng+os)'
        assert len(bg_hybrid.random_bytes(32)) == 32

        # 3. Missing device fails fast on init
        missing = tmp_path / 'does_not_exist_hwrng'
        with pytest.raises(EntropySourceError):
            TRNG(source='hwrng', device_path=missing)

        # 4. Stuck-at-constant hardware RNG is caught by continuous RCT monitor
        stuck_file = tmp_path / 'stuck_hwrng.bin'
        stuck_file.write_bytes(b'\xff' * 4096)
        bg_stuck = TRNG(source='hwrng', device_path=stuck_file, buffered=False)
        with pytest.raises(EntropySourceError, match="stuck entropy output"):
            bg_stuck.random_bytes(64)
        assert bg_stuck.health_failures >= 1

        # 5. Also caught via random_raw
        bg_stuck2 = TRNG(source='hwrng', device_path=stuck_file, buffered=True, buffer_size=8)
        with pytest.raises(EntropySourceError, match="stuck entropy output"):
            bg_stuck2.random_raw(size=8)
        assert bg_stuck2.health_failures >= 1


class TestTRNGGeneratorIntegration:
    @pytest.mark.parametrize('source', available_sources())
    def test_generator_distributions(self, source):
        rng = default_trng(source=source)
        assert isinstance(rng, Generator)
        assert isinstance(rng.bit_generator, TRNG)

        u = rng.random(1000)
        assert u.shape == (1000,)
        assert u.dtype == np.float64
        assert np.all((u >= 0.0) & (u < 1.0))

        u32 = rng.random(500, dtype=np.float32)
        assert u32.dtype == np.float32
        assert np.all((u32 >= 0.0) & (u32 < 1.0))

        ints = rng.integers(0, 100, size=500)
        assert ints.shape == (500,)
        assert np.all((ints >= 0) & (ints < 100))

        norm = rng.normal(loc=5.0, scale=2.0, size=2000)
        assert norm.shape == (2000,)
        assert abs(norm.mean() - 5.0) < 0.5

        gam = rng.gamma(2.0, 3.0, size=200)
        assert np.all(gam > 0.0)

        b = rng.bytes(64)
        assert isinstance(b, bytes)
        assert len(b) == 64

        perm = rng.permutation(np.arange(100))
        assert_equal(np.sort(perm), np.arange(100))
        assert not np.array_equal(perm, np.arange(100))

    def test_default_trng_passthrough(self):
        bg = TRNG(source='os')
        rng = default_trng(bg)
        assert rng.bit_generator is bg
        assert default_trng(rng) is rng

        pcg_rng = np.random.default_rng(123)
        with pytest.raises(TypeError, match="backed by a TRNG"):
            default_trng(pcg_rng)

    def test_spawn(self):
        bg = TRNG(source='os', buffered=True, buffer_size=32)
        children = bg.spawn(4)
        assert len(children) == 4
        for child in children:
            assert isinstance(child, TRNG)
            assert child is not bg
            assert child.source == 'os'
            assert child.buffer_size == 32

        rng = default_trng(source='os')
        child_rngs = rng.spawn(3)
        assert len(child_rngs) == 3
        draws = [c.bytes(32) for c in child_rngs]
        assert len(set(draws)) == 3

        with pytest.raises(ValueError, match="non-negative"):
            bg.spawn(-1)

    def test_pickle_and_state(self):
        bg = TRNG(source='os', buffered=True, buffer_size=32)
        _ = bg.random_raw(size=5)
        st = bg.state
        assert st['bit_generator'] == 'TRNG'
        assert st['state']['source'] == 'os'
        assert st['state']['buffered'] is True
        assert st['state']['buffer_size'] == 32

        # Pickle BitGenerator directly
        restored_bg = pickle.loads(pickle.dumps(bg))
        assert isinstance(restored_bg, TRNG)
        assert restored_bg.source == 'os'
        assert restored_bg.buffer_size == 32
        # Non-deterministic: restored instance never replays the same stream
        assert restored_bg.random_bytes(32) != bg.random_bytes(32)

        # Pickle Generator(TRNG)
        rng = default_trng(source='os')
        restored_rng = pickle.loads(pickle.dumps(rng))
        assert isinstance(restored_rng.bit_generator, TRNG)
        assert restored_rng.bytes(32) != rng.bytes(32)

        # Invalid state errors
        with pytest.raises(TypeError, match="state must be a dict"):
            bg.state = "invalid"
        with pytest.raises(ValueError, match="state must be for a TRNG"):
            bg.state = {'bit_generator': 'PCG64', 'state': {}}

    def test_ctypes_interface(self):
        bg = TRNG(source='os')
        iface = bg.ctypes
        val = iface.next_uint64(iface.state)
        assert isinstance(val, int)
        assert 0 <= val < (1 << 64)
        d = iface.next_double(iface.state)
        assert 0.0 <= d < 1.0

    def test_multithreaded_safety(self):
        rng = default_trng()

        def worker(_):
            return rng.bytes(64), rng.normal(size=128)

        with ThreadPoolExecutor(max_workers=8) as pool:
            results = list(pool.map(worker, range(32)))

        byte_samples = [r[0] for r in results]
        assert len(set(byte_samples)) == 32


class TestTRNGModuleHelpersAndHealthCheck:
    def test_convenience_functions(self):
        b = trng.random_bytes(48)
        assert isinstance(b, bytes)
        assert len(b) == 48

        u_scalar = trng.random_uint64()
        assert isinstance(u_scalar, int)
        u_arr = trng.random_uint64(size=(4, 5))
        assert u_arr.shape == (4, 5)
        assert u_arr.dtype == np.uint64

        f_scalar = trng.random()
        assert isinstance(f_scalar, float)
        assert 0.0 <= f_scalar < 1.0
        f_arr = trng.random(size=(3, 4), dtype=np.float32)
        assert f_arr.shape == (3, 4)
        assert f_arr.dtype == np.float32

        i_scalar = trng.integers(10, 20)
        assert 10 <= int(i_scalar) < 20
        i_arr = trng.integers(0, 10, size=(5, 5), endpoint=True)
        assert i_arr.shape == (5, 5)
        assert np.all((i_arr >= 0) & (i_arr <= 10))

    @pytest.mark.parametrize('source', available_sources())
    def test_health_check_passes_on_all_available_sources(self, source):
        report = health_check(n_bytes=8192, source=source)
        assert report['passed'] is True, report
        assert report['n_bytes'] == 8192
        assert report['shannon_entropy_per_byte'] > 7.5
        assert report['min_entropy_per_byte'] > 5.0
        assert 0.45 < report['ones_ratio'] < 0.55
        assert report['repetition_count_passed'] is True
        assert report['adaptive_proportion_passed'] is True
        assert report['continuous_health_failures'] == 0

    def test_health_check_validation(self):
        with pytest.raises(ValueError, match="at least 512"):
            health_check(n_bytes=128)
        with pytest.raises(TypeError, match="n_bytes must be an integer"):
            health_check(n_bytes=True)
