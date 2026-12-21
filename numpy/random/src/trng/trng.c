#include "trng.h"

#include <errno.h>
#include <stdlib.h>
#include <string.h>

#if defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#include <bcrypt.h>
#if defined(_MSC_VER)
#include <intrin.h>
#include <immintrin.h>
#endif
#else
#include <fcntl.h>
#include <unistd.h>
#if defined(__linux__)
#include <sys/syscall.h>
#if defined(__GLIBC__) && (__GLIBC__ > 2 || (__GLIBC__ == 2 && __GLIBC_MINOR__ >= 25))
#include <sys/random.h>
#define TRNG_HAS_GETRANDOM_HEADER 1
#endif
#if defined(__aarch64__)
#include <sys/auxv.h>
#ifndef HWCAP2_RNG
#define HWCAP2_RNG (1UL << 16)
#endif
#endif
#endif
#endif

#if (defined(__x86_64__) || defined(__i386__)) && (defined(__GNUC__) || defined(__clang__))
#include <cpuid.h>
#endif

#define TRNG_RDRAND_RETRIES 16
#define TRNG_RDSEED_RETRIES 128
#define TRNG_RNDR_RETRIES 64
#define TRNG_DEFAULT_HWRNG_PATH "/dev/hwrng"

static void trng_secure_zero(void *ptr, size_t len) {
    if (ptr == NULL || len == 0) {
        return;
    }
#if defined(_WIN32)
    SecureZeroMemory(ptr, len);
#elif defined(__GLIBC__) && (__GLIBC__ > 2 || (__GLIBC__ == 2 && __GLIBC_MINOR__ >= 25))
    explicit_bzero(ptr, len);
#else
    volatile unsigned char *p = (volatile unsigned char *)ptr;
    while (len--) {
        *p++ = 0;
    }
#endif
}

static char *trng_strdup(const char *s) {
    size_t len;
    char *copy;
    if (s == NULL) {
        return NULL;
    }
    len = strlen(s) + 1;
    copy = (char *)malloc(len);
    if (copy != NULL) {
        memcpy(copy, s, len);
    }
    return copy;
}

/* --------------------------------------------------------------------------
 * CPU hardware RNG instruction wrappers (runtime CPUID / HWCAP gated)
 * -------------------------------------------------------------------------- */

#if defined(__x86_64__) || defined(_M_X64)
static inline void trng_cpu_pause(void) {
#if defined(_MSC_VER)
    _mm_pause();
#else
    __asm__ volatile("pause" ::: "memory");
#endif
}

static int trng_hw_rdseed64(uint64_t *out) {
    int i;
    for (i = 0; i < TRNG_RDSEED_RETRIES; i++) {
#if defined(_MSC_VER)
        unsigned long long val = 0;
        if (_rdseed64_step(&val)) {
            *out = (uint64_t)val;
            return TRNG_OK;
        }
#else
        unsigned char ok = 0;
        uint64_t val = 0;
        __asm__ volatile(
            "rdseed %0; setc %1"
            : "=r"(val), "=qm"(ok)
            :
            : "cc"
        );
        if (ok) {
            *out = val;
            return TRNG_OK;
        }
#endif
        trng_cpu_pause();
    }
    return TRNG_ERR_HW_UNDERFLOW;
}

static int trng_hw_rdrand64(uint64_t *out) {
    int i;
    for (i = 0; i < TRNG_RDRAND_RETRIES; i++) {
#if defined(_MSC_VER)
        unsigned long long val = 0;
        if (_rdrand64_step(&val)) {
            *out = (uint64_t)val;
            return TRNG_OK;
        }
#else
        unsigned char ok = 0;
        uint64_t val = 0;
        __asm__ volatile(
            "rdrand %0; setc %1"
            : "=r"(val), "=qm"(ok)
            :
            : "cc"
        );
        if (ok) {
            *out = val;
            return TRNG_OK;
        }
#endif
        trng_cpu_pause();
    }
    return TRNG_ERR_HW_UNDERFLOW;
}

#elif defined(__i386__) || defined(_M_IX86)
static inline void trng_cpu_pause(void) {
#if defined(_MSC_VER)
    _mm_pause();
#else
    __asm__ volatile("pause" ::: "memory");
#endif
}

static int trng_hw_rdseed32(uint32_t *out) {
    int i;
    for (i = 0; i < TRNG_RDSEED_RETRIES; i++) {
#if defined(_MSC_VER)
        unsigned int val = 0;
        if (_rdseed32_step(&val)) {
            *out = (uint32_t)val;
            return TRNG_OK;
        }
#else
        unsigned char ok = 0;
        uint32_t val = 0;
        __asm__ volatile(
            "rdseed %0; setc %1"
            : "=r"(val), "=qm"(ok)
            :
            : "cc"
        );
        if (ok) {
            *out = val;
            return TRNG_OK;
        }
#endif
        trng_cpu_pause();
    }
    return TRNG_ERR_HW_UNDERFLOW;
}

static int trng_hw_rdrand32(uint32_t *out) {
    int i;
    for (i = 0; i < TRNG_RDRAND_RETRIES; i++) {
#if defined(_MSC_VER)
        unsigned int val = 0;
        if (_rdrand32_step(&val)) {
            *out = (uint32_t)val;
            return TRNG_OK;
        }
#else
        unsigned char ok = 0;
        uint32_t val = 0;
        __asm__ volatile(
            "rdrand %0; setc %1"
            : "=r"(val), "=qm"(ok)
            :
            : "cc"
        );
        if (ok) {
            *out = val;
            return TRNG_OK;
        }
#endif
        trng_cpu_pause();
    }
    return TRNG_ERR_HW_UNDERFLOW;
}

static int trng_hw_rdseed64(uint64_t *out) {
    uint32_t lo = 0, hi = 0;
    if (trng_hw_rdseed32(&lo) != TRNG_OK || trng_hw_rdseed32(&hi) != TRNG_OK) {
        return TRNG_ERR_HW_UNDERFLOW;
    }
    *out = ((uint64_t)hi << 32) | (uint64_t)lo;
    return TRNG_OK;
}

static int trng_hw_rdrand64(uint64_t *out) {
    uint32_t lo = 0, hi = 0;
    if (trng_hw_rdrand32(&lo) != TRNG_OK || trng_hw_rdrand32(&hi) != TRNG_OK) {
        return TRNG_ERR_HW_UNDERFLOW;
    }
    *out = ((uint64_t)hi << 32) | (uint64_t)lo;
    return TRNG_OK;
}
#else
static int trng_hw_rdseed64(uint64_t *out) {
    (void)out;
    return TRNG_ERR_UNSUPPORTED;
}

static int trng_hw_rdrand64(uint64_t *out) {
    (void)out;
    return TRNG_ERR_UNSUPPORTED;
}
#endif

#if defined(__aarch64__) && (defined(__GNUC__) || defined(__clang__))
static int trng_hw_rndrrs64(uint64_t *out) {
    int i;
    for (i = 0; i < TRNG_RNDR_RETRIES; i++) {
        uint64_t val = 0;
        uint32_t ok = 0;
        __asm__ volatile(
            "mrs %0, s3_3_c2_c4_1\n"
            "cset %w1, ne\n"
            : "=r"(val), "=r"(ok)
            :
            : "cc"
        );
        if (ok) {
            *out = val;
            return TRNG_OK;
        }
        __asm__ volatile("yield" ::: "memory");
    }
    return TRNG_ERR_HW_UNDERFLOW;
}

static int trng_hw_rndr64(uint64_t *out) {
    int i;
    for (i = 0; i < TRNG_RNDR_RETRIES; i++) {
        uint64_t val = 0;
        uint32_t ok = 0;
        __asm__ volatile(
            "mrs %0, s3_3_c2_c4_0\n"
            "cset %w1, ne\n"
            : "=r"(val), "=r"(ok)
            :
            : "cc"
        );
        if (ok) {
            *out = val;
            return TRNG_OK;
        }
        __asm__ volatile("yield" ::: "memory");
    }
    return TRNG_ERR_HW_UNDERFLOW;
}
#else
static int trng_hw_rndrrs64(uint64_t *out) {
    (void)out;
    return TRNG_ERR_UNSUPPORTED;
}

static int trng_hw_rndr64(uint64_t *out) {
    (void)out;
    return TRNG_ERR_UNSUPPORTED;
}
#endif

/* --------------------------------------------------------------------------
 * OS cryptographic entropy backend
 * -------------------------------------------------------------------------- */

static int trng_read_fd_exact(int fd, uint8_t *buf, size_t nbytes) {
    size_t done = 0;
    while (done < nbytes) {
#if defined(_WIN32)
        (void)fd;
        (void)buf;
        return TRNG_ERR_UNSUPPORTED;
#else
        ssize_t n = read(fd, buf + done, nbytes - done);
        if (n < 0) {
            if (errno == EINTR) {
                continue;
            }
            return TRNG_ERR_DEVICE_READ;
        }
        if (n == 0) {
            return TRNG_ERR_DEVICE_READ;
        }
        done += (size_t)n;
#endif
    }
    return TRNG_OK;
}

static int trng_os_fill_bytes(uint8_t *buf, size_t nbytes) {
    if (nbytes == 0) {
        return TRNG_OK;
    }
#if defined(_WIN32)
    size_t offset = 0;
    while (offset < nbytes) {
        ULONG chunk = (nbytes - offset > 0x7fffffffUL)
                          ? 0x7fffffffUL
                          : (ULONG)(nbytes - offset);
        NTSTATUS st = BCryptGenRandom(
            NULL, (PUCHAR)(buf + offset), chunk,
            BCRYPT_USE_SYSTEM_PREFERRED_RNG);
        if (st < 0) {
            return TRNG_ERR_OS_ENTROPY;
        }
        offset += chunk;
    }
    return TRNG_OK;
#elif defined(__APPLE__) || defined(__FreeBSD__) || defined(__OpenBSD__) || defined(__NetBSD__)
    arc4random_buf(buf, nbytes);
    return TRNG_OK;
#elif defined(__linux__)
    size_t done = 0;
    while (done < nbytes) {
        ssize_t n;
#if defined(TRNG_HAS_GETRANDOM_HEADER)
        n = getrandom(buf + done, nbytes - done, 0);
#elif defined(SYS_getrandom)
        n = syscall(SYS_getrandom, buf + done, nbytes - done, 0);
#else
        n = -1;
        errno = ENOSYS;
#endif
        if (n < 0) {
            if (errno == EINTR) {
                continue;
            }
            if (errno == ENOSYS) {
                /* Fallback to /dev/urandom on ancient kernels */
                int fd = open("/dev/urandom", O_RDONLY);
                int rc;
                if (fd < 0) {
                    return TRNG_ERR_OS_ENTROPY;
                }
                rc = trng_read_fd_exact(fd, buf + done, nbytes - done);
                close(fd);
                return (rc == TRNG_OK) ? TRNG_OK : TRNG_ERR_OS_ENTROPY;
            }
            return TRNG_ERR_OS_ENTROPY;
        }
        if (n == 0) {
            return TRNG_ERR_OS_ENTROPY;
        }
        done += (size_t)n;
    }
    return TRNG_OK;
#else
    int fd = open("/dev/urandom", O_RDONLY);
    int rc;
    if (fd < 0) {
        return TRNG_ERR_OS_ENTROPY;
    }
    rc = trng_read_fd_exact(fd, buf, nbytes);
    close(fd);
    return (rc == TRNG_OK) ? TRNG_OK : TRNG_ERR_OS_ENTROPY;
#endif
}

/* --------------------------------------------------------------------------
 * Hardware capability detection
 * -------------------------------------------------------------------------- */

static int trng_probe_hwrng_device(const char *path) {
#if defined(_WIN32)
    (void)path;
    return 0;
#else
    int fd;
    const char *p = (path != NULL && path[0] != '\0') ? path : TRNG_DEFAULT_HWRNG_PATH;
    fd = open(p, O_RDONLY | O_NONBLOCK);
    if (fd < 0) {
        return 0;
    }
    close(fd);
    return 1;
#endif
}

void trng_detect_hw_caps(trng_hw_caps_t *caps) {
    memset(caps, 0, sizeof(*caps));
    caps->has_os = 1;

#if defined(__x86_64__) || defined(_M_X64)
    caps->arch = "x86_64";
#elif defined(__i386__) || defined(_M_IX86)
    caps->arch = "x86";
#elif defined(__aarch64__) || defined(_M_ARM64)
    caps->arch = "aarch64";
#elif defined(__riscv)
    caps->arch = "riscv";
#else
    caps->arch = "unknown";
#endif

#if defined(_WIN32)
    caps->os_backend = "BCryptGenRandom";
#elif defined(__APPLE__) || defined(__FreeBSD__) || defined(__OpenBSD__) || defined(__NetBSD__)
    caps->os_backend = "arc4random_buf";
#elif defined(__linux__)
    caps->os_backend = "getrandom";
#else
    caps->os_backend = "urandom";
#endif

#if (defined(__x86_64__) || defined(__i386__)) && (defined(__GNUC__) || defined(__clang__))
    {
        unsigned int eax = 0, ebx = 0, ecx = 0, edx = 0;
        unsigned int max_leaf = __get_cpuid_max(0, NULL);
        if (max_leaf >= 1 && __get_cpuid(1, &eax, &ebx, &ecx, &edx)) {
            if ((ecx & (1u << 30)) != 0) {
                caps->has_rdrand = 1;
            }
        }
        if (max_leaf >= 7 && __get_cpuid_count(7, 0, &eax, &ebx, &ecx, &edx)) {
            if ((ebx & (1u << 18)) != 0) {
                caps->has_rdseed = 1;
            }
        }
    }
#elif (defined(_M_X64) || defined(_M_IX86)) && defined(_MSC_VER)
    {
        int regs[4] = {0, 0, 0, 0};
        __cpuid(regs, 0);
        int max_leaf = regs[0];
        if (max_leaf >= 1) {
            __cpuid(regs, 1);
            if (((unsigned int)regs[2] & (1u << 30)) != 0) {
                caps->has_rdrand = 1;
            }
        }
        if (max_leaf >= 7) {
            __cpuidex(regs, 7, 0);
            if (((unsigned int)regs[1] & (1u << 18)) != 0) {
                caps->has_rdseed = 1;
            }
        }
    }
#elif defined(__aarch64__) && defined(__linux__)
    {
        unsigned long hwcap2 = getauxval(AT_HWCAP2);
        if ((hwcap2 & HWCAP2_RNG) != 0) {
            caps->has_rndr = 1;
            caps->has_rndrrs = 1;
        }
    }
#endif

    caps->has_hwrng = trng_probe_hwrng_device(TRNG_DEFAULT_HWRNG_PATH);
}

trng_source_t trng_best_hardware_source(const trng_hw_caps_t *caps) {
    if (caps->has_rdseed) {
        return TRNG_SOURCE_RDSEED;
    }
    if (caps->has_rndrrs) {
        return TRNG_SOURCE_RNDRRS;
    }
    if (caps->has_rdrand) {
        return TRNG_SOURCE_RDRAND;
    }
    if (caps->has_rndr) {
        return TRNG_SOURCE_RNDR;
    }
    if (caps->has_hwrng) {
        return TRNG_SOURCE_HWRNG;
    }
    return TRNG_SOURCE_OS;
}

const char *trng_source_name(trng_source_t source) {
    switch (source) {
        case TRNG_SOURCE_AUTO:
            return "auto";
        case TRNG_SOURCE_HYBRID:
            return "hybrid";
        case TRNG_SOURCE_RDSEED:
            return "rdseed";
        case TRNG_SOURCE_RDRAND:
            return "rdrand";
        case TRNG_SOURCE_RNDRRS:
            return "rndrrs";
        case TRNG_SOURCE_RNDR:
            return "rndr";
        case TRNG_SOURCE_HWRNG:
            return "hwrng";
        case TRNG_SOURCE_OS:
            return "os";
        default:
            return "unknown";
    }
}

const char *trng_status_message(int status) {
    switch (status) {
        case TRNG_OK:
            return "ok";
        case TRNG_ERR_UNSUPPORTED:
            return "requested entropy source is not supported on this platform";
        case TRNG_ERR_DEVICE_OPEN:
            return "failed to open hardware RNG device";
        case TRNG_ERR_DEVICE_READ:
            return "failed to read entropy from hardware RNG device";
        case TRNG_ERR_HW_UNDERFLOW:
            return "hardware RNG entropy pool underflowed after maximum retries";
        case TRNG_ERR_OS_ENTROPY:
            return "failed to obtain cryptographic entropy from the operating system";
        case TRNG_ERR_HEALTH_STUCK:
            return "continuous health check failed: stuck entropy output detected";
        case TRNG_ERR_ALLOC:
            return "failed to allocate TRNG entropy buffer";
        case TRNG_ERR_INVALID_ARG:
            return "invalid TRNG configuration argument";
        default:
            return "unknown TRNG error";
    }
}

/* --------------------------------------------------------------------------
 * Continuous NIST SP 800-90B Repetition Count Health Monitor
 * -------------------------------------------------------------------------- */

static inline int trng_health_check_word(trng_state *state, uint64_t word) {
    if (state->has_last_word && word == state->last_word) {
        state->consecutive_repeats++;
        if (state->consecutive_repeats >= TRNG_STUCK_REPEAT_LIMIT) {
            state->health_failures++;
            state->last_error = TRNG_ERR_HEALTH_STUCK;
            return TRNG_ERR_HEALTH_STUCK;
        }
    } else {
        state->last_word = word;
        state->has_last_word = 1;
        state->consecutive_repeats = 0;
    }
    return TRNG_OK;
}

/* --------------------------------------------------------------------------
 * Source-specific block/word generation
 * -------------------------------------------------------------------------- */

static int trng_hw_fill_words(trng_state *state, trng_source_t hw_src,
                              uint64_t *dst, size_t nwords) {
    size_t i;
    int rc = TRNG_OK;

    switch (hw_src) {
        case TRNG_SOURCE_RDSEED:
            for (i = 0; i < nwords; i++) {
                rc = trng_hw_rdseed64(&dst[i]);
                if (rc != TRNG_OK) {
                    return rc;
                }
            }
            return TRNG_OK;
        case TRNG_SOURCE_RDRAND:
            for (i = 0; i < nwords; i++) {
                rc = trng_hw_rdrand64(&dst[i]);
                if (rc != TRNG_OK) {
                    return rc;
                }
            }
            return TRNG_OK;
        case TRNG_SOURCE_RNDRRS:
            for (i = 0; i < nwords; i++) {
                rc = trng_hw_rndrrs64(&dst[i]);
                if (rc != TRNG_OK) {
                    return rc;
                }
            }
            return TRNG_OK;
        case TRNG_SOURCE_RNDR:
            for (i = 0; i < nwords; i++) {
                rc = trng_hw_rndr64(&dst[i]);
                if (rc != TRNG_OK) {
                    return rc;
                }
            }
            return TRNG_OK;
        case TRNG_SOURCE_HWRNG:
            if (state->hwrng_fd < 0) {
                return TRNG_ERR_DEVICE_OPEN;
            }
            return trng_read_fd_exact(state->hwrng_fd, (uint8_t *)dst,
                                      nwords * sizeof(uint64_t));
        default:
            return TRNG_ERR_UNSUPPORTED;
    }
}

static int trng_fill_words(trng_state *state, uint64_t *dst, size_t nwords) {
    int rc = TRNG_OK;
    size_t i;

    if (nwords == 0) {
        return TRNG_OK;
    }

    if (state->resolved_source == TRNG_SOURCE_OS) {
        rc = trng_os_fill_bytes((uint8_t *)dst, nwords * sizeof(uint64_t));
    } else if (state->resolved_source == TRNG_SOURCE_HYBRID) {
        /* Defense-in-depth: XOR hardware TRNG output with OS kernel entropy */
        uint64_t stack_os[TRNG_DEFAULT_BUFFER_SIZE];
        uint64_t *os_buf = stack_os;
        int heap_alloc = 0;

        if (nwords > TRNG_DEFAULT_BUFFER_SIZE) {
            os_buf = (uint64_t *)malloc(nwords * sizeof(uint64_t));
            if (os_buf == NULL) {
                state->last_error = TRNG_ERR_ALLOC;
                return TRNG_ERR_ALLOC;
            }
            heap_alloc = 1;
        }

        rc = trng_hw_fill_words(state, state->hybrid_hw_source, dst, nwords);
        if (rc == TRNG_OK) {
            rc = trng_os_fill_bytes((uint8_t *)os_buf, nwords * sizeof(uint64_t));
        }
        if (rc == TRNG_OK) {
            for (i = 0; i < nwords; i++) {
                dst[i] ^= os_buf[i];
            }
        }
        trng_secure_zero(os_buf, nwords * sizeof(uint64_t));
        if (heap_alloc) {
            free(os_buf);
        }
    } else {
        rc = trng_hw_fill_words(state, state->resolved_source, dst, nwords);
        if (rc == TRNG_ERR_HW_UNDERFLOW && state->allow_fallback) {
            /* Transient hardware entropy underflow in AUTO mode: fall back to OS */
            state->underflow_fallbacks++;
            rc = trng_os_fill_bytes((uint8_t *)dst, nwords * sizeof(uint64_t));
        }
    }

    if (rc != TRNG_OK) {
        state->last_error = rc;
        trng_secure_zero(dst, nwords * sizeof(uint64_t));
        return rc;
    }

    for (i = 0; i < nwords; i++) {
        rc = trng_health_check_word(state, dst[i]);
        if (rc != TRNG_OK) {
            trng_secure_zero(dst, nwords * sizeof(uint64_t));
            return rc;
        }
    }

    state->bytes_generated += (uint64_t)(nwords * sizeof(uint64_t));
    return TRNG_OK;
}

/* --------------------------------------------------------------------------
 * Public lifecycle and generation API
 * -------------------------------------------------------------------------- */

int trng_init(trng_state *state, trng_source_t source, int buffered,
              size_t buffer_size, const char *device_path) {
    trng_hw_caps_t caps;
    trng_source_t resolved;
    trng_source_t hybrid_hw = TRNG_SOURCE_OS;

    memset(state, 0, sizeof(*state));
    state->hwrng_fd = -1;
    state->requested_source = source;
    state->buffered = buffered ? 1 : 0;

    if (state->buffered) {
        if (buffer_size == 0) {
            state->buffered = 0;
            state->buffer_capacity = 0;
        } else if (buffer_size > TRNG_MAX_BUFFER_SIZE) {
            state->last_error = TRNG_ERR_INVALID_ARG;
            return TRNG_ERR_INVALID_ARG;
        } else {
            state->buffer_capacity = buffer_size;
        }
    } else {
        state->buffer_capacity = 0;
    }

    trng_detect_hw_caps(&caps);

    if (source == TRNG_SOURCE_AUTO) {
        resolved = trng_best_hardware_source(&caps);
        state->allow_fallback = 1;
    } else if (source == TRNG_SOURCE_HYBRID) {
        if (device_path != NULL && device_path[0] != '\0') {
            hybrid_hw = TRNG_SOURCE_HWRNG;
        } else {
            hybrid_hw = trng_best_hardware_source(&caps);
        }
        if (hybrid_hw == TRNG_SOURCE_OS) {
            state->last_error = TRNG_ERR_UNSUPPORTED;
            return TRNG_ERR_UNSUPPORTED;
        }
        resolved = TRNG_SOURCE_HYBRID;
        state->hybrid_hw_source = hybrid_hw;
        state->allow_fallback = 0;
    } else {
        resolved = source;
        state->allow_fallback = 0;
        if (resolved == TRNG_SOURCE_RDSEED && !caps.has_rdseed) {
            state->last_error = TRNG_ERR_UNSUPPORTED;
            return TRNG_ERR_UNSUPPORTED;
        }
        if (resolved == TRNG_SOURCE_RDRAND && !caps.has_rdrand) {
            state->last_error = TRNG_ERR_UNSUPPORTED;
            return TRNG_ERR_UNSUPPORTED;
        }
        if (resolved == TRNG_SOURCE_RNDRRS && !caps.has_rndrrs) {
            state->last_error = TRNG_ERR_UNSUPPORTED;
            return TRNG_ERR_UNSUPPORTED;
        }
        if (resolved == TRNG_SOURCE_RNDR && !caps.has_rndr) {
            state->last_error = TRNG_ERR_UNSUPPORTED;
            return TRNG_ERR_UNSUPPORTED;
        }
    }

    state->resolved_source = resolved;

    if (device_path != NULL && device_path[0] != '\0') {
        state->device_path = trng_strdup(device_path);
        if (state->device_path == NULL) {
            state->last_error = TRNG_ERR_ALLOC;
            return TRNG_ERR_ALLOC;
        }
    }

    if (resolved == TRNG_SOURCE_HWRNG ||
        (resolved == TRNG_SOURCE_HYBRID && hybrid_hw == TRNG_SOURCE_HWRNG)) {
#if defined(_WIN32)
        trng_cleanup(state);
        state->last_error = TRNG_ERR_UNSUPPORTED;
        return TRNG_ERR_UNSUPPORTED;
#else
        const char *path = (state->device_path != NULL)
                               ? state->device_path
                               : TRNG_DEFAULT_HWRNG_PATH;
        int fd = open(path, O_RDONLY);
        if (fd < 0) {
            trng_cleanup(state);
            state->last_error = TRNG_ERR_DEVICE_OPEN;
            return TRNG_ERR_DEVICE_OPEN;
        }
        state->hwrng_fd = fd;
#endif
    }

    if (state->buffered && state->buffer_capacity > 0) {
        state->buffer = (uint64_t *)calloc(state->buffer_capacity, sizeof(uint64_t));
        if (state->buffer == NULL) {
            trng_cleanup(state);
            state->last_error = TRNG_ERR_ALLOC;
            return TRNG_ERR_ALLOC;
        }
    }

    state->last_error = TRNG_OK;
    return TRNG_OK;
}

void trng_clear_buffer(trng_state *state) {
    if (state->buffer != NULL && state->buffer_capacity > 0) {
        trng_secure_zero(state->buffer, state->buffer_capacity * sizeof(uint64_t));
    }
    state->buffer_pos = 0;
    state->buffer_len = 0;
    state->has_uint32 = 0;
    state->uinteger = 0;
}

void trng_cleanup(trng_state *state) {
    trng_clear_buffer(state);
    if (state->buffer != NULL) {
        free(state->buffer);
        state->buffer = NULL;
    }
    state->buffer_capacity = 0;
#if !defined(_WIN32)
    if (state->hwrng_fd >= 0) {
        close(state->hwrng_fd);
        state->hwrng_fd = -1;
    }
#endif
    if (state->device_path != NULL) {
        free(state->device_path);
        state->device_path = NULL;
    }
}

uint64_t trng_next64_slow(trng_state *state) {
    uint64_t val = 0;
    int rc;

    if (state->buffered && state->buffer != NULL && state->buffer_capacity > 0) {
        rc = trng_fill_words(state, state->buffer, state->buffer_capacity);
        if (rc != TRNG_OK) {
            state->buffer_pos = 0;
            state->buffer_len = 0;
            return 0;
        }
        state->buffer_len = state->buffer_capacity;
        state->buffer_pos = 1;
        val = state->buffer[0];
        state->buffer[0] = 0;
        return val;
    }

    rc = trng_fill_words(state, &val, 1);
    if (rc != TRNG_OK) {
        return 0;
    }
    return val;
}

int trng_fill_bytes(trng_state *state, uint8_t *out, size_t nbytes) {
    size_t full_words;
    size_t rem_bytes;
    int rc;

    if (nbytes == 0) {
        return TRNG_OK;
    }
    if (out == NULL) {
        state->last_error = TRNG_ERR_INVALID_ARG;
        return TRNG_ERR_INVALID_ARG;
    }

    full_words = nbytes / sizeof(uint64_t);
    rem_bytes = nbytes % sizeof(uint64_t);

    if (full_words > 0) {
        /* Copy via aligned chunk buffer to avoid unaligned uint64_t UB */
        uint64_t chunk[TRNG_DEFAULT_BUFFER_SIZE];
        size_t offset_bytes = 0;
        size_t words_left = full_words;

        while (words_left > 0) {
            size_t batch = (words_left > TRNG_DEFAULT_BUFFER_SIZE)
                               ? TRNG_DEFAULT_BUFFER_SIZE
                               : words_left;
            rc = trng_fill_words(state, chunk, batch);
            if (rc != TRNG_OK) {
                trng_secure_zero(chunk, sizeof(chunk));
                trng_secure_zero(out, nbytes);
                return rc;
            }
            memcpy(out + offset_bytes, chunk, batch * sizeof(uint64_t));
            offset_bytes += batch * sizeof(uint64_t);
            words_left -= batch;
        }
        trng_secure_zero(chunk, sizeof(chunk));
    }

    if (rem_bytes > 0) {
        uint64_t tail = 0;
        rc = trng_fill_words(state, &tail, 1);
        if (rc != TRNG_OK) {
            trng_secure_zero(out, nbytes);
            return rc;
        }
        memcpy(out + full_words * sizeof(uint64_t), &tail, rem_bytes);
        trng_secure_zero(&tail, sizeof(tail));
    }

    return TRNG_OK;
}
