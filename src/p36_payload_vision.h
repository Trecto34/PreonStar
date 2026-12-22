#ifndef P36_PAYLOAD_VISION_H
#define P36_PAYLOAD_VISION_H

/* Vision state block for the session payload (feature-gap #16).
 *
 * p36_session_save_payload appends this block after the layer data of an
 * image-conditioned session; p36_session_load_payload parses it when bytes
 * remain after the layer data.  Payloads without the block (every payload
 * written before this existed) end exactly at the layer data, so old files
 * keep loading unchanged and old readers reject new vision payloads with
 * their existing "trailing bytes" error instead of misreading them.
 *
 * Layout, all integers little-endian:
 *   u32  magic   (P36_PAYLOAD_VISION_MAGIC)
 *   u32  version (P36_PAYLOAD_VISION_VERSION)
 *   u32  count   (1..P36_PAYLOAD_VISION_MAX_SPANS)
 *   i32  rope_delta (the M-RoPE position offset the images introduced)
 *   per span, 48 bytes:
 *     u32 token_start, u32 token_count, u32 grid_width, u32 grid_height
 *     32  fingerprint (SHA-256 over the decoded image, same identity the
 *         live session keeps in p36_vision_span.embedding)
 *
 * The block carries identity metadata only, never embedding floats: a
 * restored session is extended through p36_session_sync_vision, which needs
 * embedding data only for images beyond the restored prefix.  The envelope
 * level (P36_KVSTORE_EXT_VISION in p36_kvstore.h) separately binds the file
 * to the mmproj identity and is verified by the caller against live inputs.
 *
 * The helpers are static inline so a model-free unit test can include this
 * header directly (tests/test_payload_vision.c); core_19_mtp_timing_report.inc
 * uses the same functions inside the engine unity build.  Return convention
 * matches the payload helpers in core_19: 0 = ok, 1 = error.
 */

#include <stdint.h>
#include <stdio.h>
#include <string.h>

#define P36_PAYLOAD_VISION_MAGIC       0x56363350u /* 'P' | '3' << 8 | '6' << 16 | 'V' << 24 */
#define P36_PAYLOAD_VISION_VERSION     1u
#define P36_PAYLOAD_VISION_MAX_SPANS   64u
#define P36_PAYLOAD_VISION_FIXED_BYTES 16u /* magic, version, count, rope_delta */
#define P36_PAYLOAD_VISION_SPAN_BYTES  48u /* 4 u32 position fields + fingerprint */

typedef struct {
    uint32_t token_start;
    uint32_t token_count;
    uint32_t grid_width;
    uint32_t grid_height;
    uint8_t fingerprint[32];
} p36_payload_vision_span;

typedef struct {
    int32_t rope_delta;
    uint32_t count;
    p36_payload_vision_span span[P36_PAYLOAD_VISION_MAX_SPANS];
} p36_payload_vision;

static inline void p36_pv_put32(uint8_t *p, uint32_t v) {
    p[0] = (uint8_t)v;
    p[1] = (uint8_t)(v >> 8);
    p[2] = (uint8_t)(v >> 16);
    p[3] = (uint8_t)(v >> 24);
}

static inline uint32_t p36_pv_get32(const uint8_t *p) {
    return (uint32_t)p[0] |
           ((uint32_t)p[1] << 8) |
           ((uint32_t)p[2] << 16) |
           ((uint32_t)p[3] << 24);
}

static inline uint64_t p36_payload_vision_bytes(const p36_payload_vision *v) {
    if (!v || v->count == 0 || v->count > P36_PAYLOAD_VISION_MAX_SPANS) return 0;
    return P36_PAYLOAD_VISION_FIXED_BYTES +
           (uint64_t)v->count * P36_PAYLOAD_VISION_SPAN_BYTES;
}

static inline void p36_payload_vision_err(char *err, size_t errlen, const char *msg) {
    if (err && errlen) snprintf(err, errlen, "%s", msg);
}

static inline int p36_payload_vision_write(FILE *fp, const p36_payload_vision *v,
                                           char *err, size_t errlen) {
    if (!fp || p36_payload_vision_bytes(v) == 0) {
        p36_payload_vision_err(err, errlen, "invalid vision state block write");
        return 1;
    }
    uint8_t fixed[P36_PAYLOAD_VISION_FIXED_BYTES] = {0};
    p36_pv_put32(fixed + 0, P36_PAYLOAD_VISION_MAGIC);
    p36_pv_put32(fixed + 4, P36_PAYLOAD_VISION_VERSION);
    p36_pv_put32(fixed + 8, v->count);
    p36_pv_put32(fixed + 12, (uint32_t)v->rope_delta);
    if (fwrite(fixed, 1, sizeof(fixed), fp) != sizeof(fixed)) {
        p36_payload_vision_err(err, errlen, "failed to write vision state block");
        return 1;
    }
    for (uint32_t i = 0; i < v->count; i++) {
        const p36_payload_vision_span *sp = &v->span[i];
        uint8_t rec[P36_PAYLOAD_VISION_SPAN_BYTES] = {0};
        p36_pv_put32(rec + 0, sp->token_start);
        p36_pv_put32(rec + 4, sp->token_count);
        p36_pv_put32(rec + 8, sp->grid_width);
        p36_pv_put32(rec + 12, sp->grid_height);
        memcpy(rec + 16, sp->fingerprint, 32);
        if (fwrite(rec, 1, sizeof(rec), fp) != sizeof(rec)) {
            p36_payload_vision_err(err, errlen, "failed to write vision state span");
            return 1;
        }
    }
    return 0;
}

/* Reads exactly one block of `bytes` bytes; anything else (short read, bad
 * magic/version/count, or a size that does not match the block layout) is an
 * error, so a payload with trailing garbage never restores vision state. */
static inline int p36_payload_vision_read(FILE *fp, uint64_t bytes,
                                          p36_payload_vision *v,
                                          char *err, size_t errlen) {
    if (!fp || !v) {
        p36_payload_vision_err(err, errlen, "invalid vision state block read");
        return 1;
    }
    memset(v, 0, sizeof(*v));
    if (bytes < P36_PAYLOAD_VISION_FIXED_BYTES) {
        p36_payload_vision_err(err, errlen, "truncated vision state block");
        return 1;
    }
    uint8_t fixed[P36_PAYLOAD_VISION_FIXED_BYTES];
    if (fread(fixed, 1, sizeof(fixed), fp) != sizeof(fixed)) {
        p36_payload_vision_err(err, errlen, "truncated vision state block");
        return 1;
    }
    if (p36_pv_get32(fixed + 0) != P36_PAYLOAD_VISION_MAGIC) {
        p36_payload_vision_err(err, errlen, "bad vision state block magic");
        return 1;
    }
    if (p36_pv_get32(fixed + 4) != P36_PAYLOAD_VISION_VERSION) {
        p36_payload_vision_err(err, errlen, "unsupported vision state block version");
        return 1;
    }
    v->count = p36_pv_get32(fixed + 8);
    v->rope_delta = (int32_t)p36_pv_get32(fixed + 12);
    if (v->count == 0 || v->count > P36_PAYLOAD_VISION_MAX_SPANS) {
        p36_payload_vision_err(err, errlen, "invalid vision state span count");
        return 1;
    }
    if (bytes != p36_payload_vision_bytes(v)) {
        p36_payload_vision_err(err, errlen, "vision state block size does not match its span count");
        return 1;
    }
    for (uint32_t i = 0; i < v->count; i++) {
        p36_payload_vision_span *sp = &v->span[i];
        uint8_t rec[P36_PAYLOAD_VISION_SPAN_BYTES];
        if (fread(rec, 1, sizeof(rec), fp) != sizeof(rec)) {
            p36_payload_vision_err(err, errlen, "truncated vision state span");
            return 1;
        }
        sp->token_start = p36_pv_get32(rec + 0);
        sp->token_count = p36_pv_get32(rec + 4);
        sp->grid_width = p36_pv_get32(rec + 8);
        sp->grid_height = p36_pv_get32(rec + 12);
        memcpy(sp->fingerprint, rec + 16, 32);
    }
    return 0;
}

#endif
