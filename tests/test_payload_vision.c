/* Model-free unit tests for the session-payload vision state block
 * (src/p36_payload_vision.h, feature-gap #16).  The block is appended after
 * the layer data of an image-conditioned session payload; these tests cover
 * the format helpers directly, without an engine:
 *
 *   T1  round-trip: write -> read restores every field, size accounting
 *   T2  negative rope_delta round-trips (int32 little-endian)
 *   T3  rejections: bad magic, bad version, count 0, count over the cap,
 *       truncated fixed part, truncated span record
 *   T4  size lie: the byte count must match the span count exactly, so
 *       trailing garbage after a valid block is rejected
 *   T5  back-compat shape: a payload with no block (zero remaining bytes)
 *       never reaches the reader — the caller only calls it when bytes
 *       remain; verify the reader refuses a zero-byte read cleanly
 *
 * The engine-level integration (p36_session_save_payload appending the
 * block, p36_session_load_payload restoring it) needs a live session and is
 * covered by review plus the fail-fast validation in
 * p36_session_restore_vision; old payloads end exactly at the layer data
 * (remaining == 0) and never enter the new branch.
 */
#define _POSIX_C_SOURCE 200809L
#include "../src/p36_payload_vision.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

static int g_fails, g_total;

#define CHECK(cond, msg) do { \
    g_total++; \
    if (!(cond)) { \
        fprintf(stderr, "FAIL: %s (%s:%d)\n", (msg), __FILE__, __LINE__); \
        g_fails++; \
    } \
} while (0)

static char g_dir[256];

static void make_dir(void) {
    snprintf(g_dir, sizeof(g_dir), "/tmp/p36-pv-test-%ld", (long)getpid());
    char cmd[600];
    snprintf(cmd, sizeof(cmd), "rm -rf '%s' && mkdir -p '%s'", g_dir, g_dir);
    if (system(cmd) != 0) { fprintf(stderr, "cannot create %s\n", g_dir); exit(2); }
}

static void remove_dir(void) {
    char cmd[600];
    snprintf(cmd, sizeof(cmd), "rm -rf '%s'", g_dir);
    if (system(cmd) != 0) { /* ignore */ }
}

static char *path_for(const char *name) {
    char *p = malloc(strlen(g_dir) + strlen(name) + 2);
    sprintf(p, "%s/%s", g_dir, name);
    return p;
}

static void make_vision(p36_payload_vision *v) {
    memset(v, 0, sizeof(*v));
    v->rope_delta = -33;
    v->count = 2;
    for (uint32_t k = 0; k < 2; k++) {
        v->span[k].token_start = 5u + k * 200u;
        v->span[k].token_count = 64u;
        v->span[k].grid_width = 8u;
        v->span[k].grid_height = 8u;
        for (int i = 0; i < 32; i++)
            v->span[k].fingerprint[i] = (uint8_t)(k * 32 + i);
    }
}

static void t1_roundtrip(void) {
    p36_payload_vision v, back;
    make_vision(&v);
    char *path = path_for("t1.bin");
    FILE *fp = fopen(path, "wb");
    char err[128] = {0};
    CHECK(fp && p36_payload_vision_write(fp, &v, err, sizeof(err)) == 0,
          "T1 write succeeds");
    if (fp) fclose(fp);
    CHECK(p36_payload_vision_bytes(&v) ==
          P36_PAYLOAD_VISION_FIXED_BYTES + 2u * P36_PAYLOAD_VISION_SPAN_BYTES,
          "T1 size accounting");

    fp = fopen(path, "rb");
    memset(&back, 0, sizeof(back));
    CHECK(fp && p36_payload_vision_read(fp, p36_payload_vision_bytes(&v),
                                        &back, err, sizeof(err)) == 0,
          "T1 read succeeds");
    CHECK(back.count == v.count && back.rope_delta == v.rope_delta,
          "T1 scalars round-trip");
    CHECK(memcmp(&back.span[0], &v.span[0], sizeof(v.span[0])) == 0 &&
          memcmp(&back.span[1], &v.span[1], sizeof(v.span[1])) == 0,
          "T1 span records round-trip");
    /* The read consumed exactly the block: nothing remains. */
    CHECK(fp && fgetc(fp) == EOF, "T1 read consumes exactly the block");
    if (fp) fclose(fp);
    free(path);
}

static void t2_negative_rope_delta(void) {
    p36_payload_vision v, back;
    make_vision(&v);
    v.rope_delta = -2147483647ll - 1; /* INT32_MIN */
    char *path = path_for("t2.bin");
    FILE *fp = fopen(path, "wb");
    char err[128] = {0};
    CHECK(fp && p36_payload_vision_write(fp, &v, err, sizeof(err)) == 0,
          "T2 write succeeds");
    if (fp) fclose(fp);
    fp = fopen(path, "rb");
    CHECK(fp && p36_payload_vision_read(fp, p36_payload_vision_bytes(&v),
                                        &back, err, sizeof(err)) == 0 &&
          back.rope_delta == v.rope_delta,
          "T2 INT32_MIN rope_delta round-trips");
    if (fp) fclose(fp);
    free(path);
}

/* Write a block, then corrupt it at `off` with `byte` before reading. */
static int read_corrupted(const char *name, const p36_payload_vision *v,
                          long off, uint8_t byte, uint64_t bytes_override,
                          char *err, size_t errlen) {
    char *path = path_for(name);
    FILE *fp = fopen(path, "wb");
    if (!fp) return -1;
    if (p36_payload_vision_write(fp, v, NULL, 0) != 0) { fclose(fp); return -1; }
    fclose(fp);
    if (off >= 0) {
        fp = fopen(path, "r+b");
        if (!fp) return -1;
        if (fseek(fp, off, SEEK_SET) != 0 || fputc(byte, fp) == EOF) {
            fclose(fp);
            return -1;
        }
        fclose(fp);
    }
    fp = fopen(path, "rb");
    if (!fp) return -1;
    p36_payload_vision back;
    uint64_t bytes = bytes_override ? bytes_override : p36_payload_vision_bytes(v);
    int rc = p36_payload_vision_read(fp, bytes, &back, err, errlen);
    fclose(fp);
    free(path);
    return rc;
}

static void t3_rejections(void) {
    p36_payload_vision v;
    char err[128];
    make_vision(&v);

    err[0] = '\0';
    CHECK(read_corrupted("t3a.bin", &v, 0, 0x00, 0, err, sizeof(err)) != 0 &&
          strstr(err, "magic") != NULL,
          "T3 bad magic rejected");

    err[0] = '\0';
    CHECK(read_corrupted("t3b.bin", &v, 4, 0x7F, 0, err, sizeof(err)) != 0 &&
          strstr(err, "version") != NULL,
          "T3 bad version rejected");

    err[0] = '\0';
    CHECK(read_corrupted("t3c.bin", &v, 8, 0x00, 0, err, sizeof(err)) != 0 &&
          strstr(err, "count") != NULL,
          "T3 zero count rejected");

    err[0] = '\0';
    CHECK(read_corrupted("t3d.bin", &v, 8, P36_PAYLOAD_VISION_MAX_SPANS + 1u,
                         0, err, sizeof(err)) != 0 &&
          strstr(err, "count") != NULL,
          "T3 over-cap count rejected");

    /* Truncated fixed part: claim fewer bytes than the fixed header. */
    err[0] = '\0';
    CHECK(read_corrupted("t3e.bin", &v, -1, 0, P36_PAYLOAD_VISION_FIXED_BYTES - 1u,
                         err, sizeof(err)) != 0 &&
          strstr(err, "truncated") != NULL,
          "T3 truncated fixed part rejected");

    /* Truncated span record: claim the fixed part plus one byte less than
     * the full block. */
    err[0] = '\0';
    CHECK(read_corrupted("t3f.bin", &v, -1, 0,
                         p36_payload_vision_bytes(&v) - 1u,
                         err, sizeof(err)) != 0,
          "T3 truncated span record rejected");
}

static void t4_size_lie(void) {
    p36_payload_vision v;
    char err[128];
    make_vision(&v);

    /* Claim more bytes than the block occupies (trailing garbage). */
    err[0] = '\0';
    CHECK(read_corrupted("t4a.bin", &v, -1, 0,
                         p36_payload_vision_bytes(&v) + 16u,
                         err, sizeof(err)) != 0 &&
          strstr(err, "size") != NULL,
          "T4 trailing garbage rejected");

    /* Claim fewer bytes than the block occupies. */
    err[0] = '\0';
    CHECK(read_corrupted("t4b.bin", &v, -1, 0,
                         p36_payload_vision_bytes(&v) - 48u,
                         err, sizeof(err)) != 0 &&
          strstr(err, "size") != NULL,
          "T4 short byte count rejected");
}

static void t5_zero_bytes(void) {
    p36_payload_vision v, back;
    char err[128] = {0};
    make_vision(&v);
    char *path = path_for("t5.bin");
    FILE *fp = fopen(path, "wb");
    CHECK(fp && p36_payload_vision_write(fp, &v, err, sizeof(err)) == 0,
          "T5 write succeeds");
    if (fp) fclose(fp);
    fp = fopen(path, "rb");
    /* A payload with no vision block never calls the reader (remaining == 0);
     * if it did, the read must fail cleanly rather than read garbage. */
    CHECK(fp && p36_payload_vision_read(fp, 0, &back, err, sizeof(err)) != 0,
          "T5 zero-byte read refused cleanly");
    if (fp) fclose(fp);

    /* NULL/empty vision structs are refused on write. */
    p36_payload_vision empty;
    memset(&empty, 0, sizeof(empty));
    fp = fopen(path, "wb");
    CHECK(fp && p36_payload_vision_write(fp, &empty, err, sizeof(err)) != 0,
          "T5 empty block write refused");
    if (fp) fclose(fp);
    CHECK(p36_payload_vision_bytes(&empty) == 0 &&
          p36_payload_vision_bytes(NULL) == 0,
          "T5 size of empty/NULL block is 0");
    free(path);
}

int main(void) {
    make_dir();
    t1_roundtrip();
    t2_negative_rope_delta();
    t3_rejections();
    t4_size_lie();
    t5_zero_bytes();
    remove_dir();
    if (g_fails) {
        fprintf(stderr, "test_payload_vision: %d/%d checks FAILED\n", g_fails, g_total);
        return 1;
    }
    printf("test_payload_vision: ok (%d checks)\n", g_total);
    return 0;
}
