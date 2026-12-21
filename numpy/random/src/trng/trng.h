#ifndef _RANDOMDGEN__TRNG_H_
#define _RANDOMDGEN__TRNG_H_

#include "numpy/npy_common.h"
#include <inttypes.h>
#include <stddef.h>
#include <stdint.h>

#define TRNG_DEFAULT_BUFFER_SIZE 64
#define TRNG_MAX_BUFFER_SIZE 65536
#define TRNG_STUCK_REPEAT_LIMIT 3

typedef enum {
    TRNG_SOURCE_AUTO = 0,
    TRNG_SOURCE_HYBRID = 1,
    TRNG_SOURCE_RDSEED = 2,
    TRNG_SOURCE_RDRAND = 3,
    TRNG_SOURCE_RNDRRS = 4,
    TRNG_SOURCE_RNDR = 5,
    TRNG_SOURCE_HWRNG = 6,
    TRNG_SOURCE_OS = 7
} trng_source_t;

typedef enum {
    TRNG_OK = 0,
    TRNG_ERR_UNSUPPORTED = -1,
    TRNG_ERR_DEVICE_OPEN = -2,
    TRNG_ERR_DEVICE_READ = -3,
    TRNG_ERR_HW_UNDERFLOW = -4,
    TRNG_ERR_OS_ENTROPY = -5,
    TRNG_ERR_HEALTH_STUCK = -6,
    TRNG_ERR_ALLOC = -7,
    TRNG_ERR_INVALID_ARG = -8
} trng_status_t;

typedef struct {
    int has_rdseed;
    int has_rdrand;
    int has_rndrrs;
    int has_rndr;
    int has_hwrng;
    int has_os;
    const char *arch;
    const char *os_backend;
} trng_hw_caps_t;

typedef struct s_trng_state {
    trng_source_t requested_source;
    trng_source_t resolved_source;
    trng_source_t hybrid_hw_source;
    int buffered;
    size_t buffer_capacity;
    size_t buffer_pos;
    size_t buffer_len;
    uint64_t *buffer;
    int has_uint32;
    uint32_t uinteger;
    int hwrng_fd;
    char *device_path;
    uint64_t bytes_generated;
    uint64_t underflow_fallbacks;
    uint64_t health_failures;
    int last_error;
    int allow_fallback;
    uint64_t last_word;
    int has_last_word;
    int consecutive_repeats;
} trng_state;

void trng_detect_hw_caps(trng_hw_caps_t *caps);
trng_source_t trng_best_hardware_source(const trng_hw_caps_t *caps);
const char *trng_source_name(trng_source_t source);
const char *trng_status_message(int status);

int trng_init(trng_state *state, trng_source_t source, int buffered,
              size_t buffer_size, const char *device_path);
void trng_cleanup(trng_state *state);
void trng_clear_buffer(trng_state *state);

uint64_t trng_next64_slow(trng_state *state);
int trng_fill_bytes(trng_state *state, uint8_t *out, size_t nbytes);

static inline uint64_t trng_next64(trng_state *state) {
    if (state->buffered && state->buffer != NULL &&
        state->buffer_pos < state->buffer_len) {
        size_t idx = state->buffer_pos++;
        uint64_t val = state->buffer[idx];
        /* Forward secrecy: erase consumed entropy from memory immediately */
        state->buffer[idx] = 0;
        return val;
    }
    return trng_next64_slow(state);
}

static inline uint32_t trng_next32(trng_state *state) {
    uint64_t next;
    if (state->buffered && state->has_uint32) {
        uint32_t val = state->uinteger;
        state->has_uint32 = 0;
        state->uinteger = 0;
        return val;
    }
    next = trng_next64(state);
    if (state->buffered) {
        state->has_uint32 = 1;
        state->uinteger = (uint32_t)(next >> 32);
    }
    return (uint32_t)(next & 0xffffffffu);
}

#endif
