/* Model-free unit tests for the KV checkpoint envelope version 2 and the
 * vision binding block (src/p36_kvstore.c, feature-gap #16):
 *
 *   T1  text-only v2 header round-trip through fill_header/read_header
 *   T2  legacy v1 back-compat: a hand-built v1 file loads, and touch_file
 *       preserves its version instead of upgrading it
 *   T3  vision-bound file round-trip: binding block parsed by read_header,
 *       cursor lands on the text, read_entry_file size accounting
 *   T4  p36_kvstore_vision_verify accepts an identical live binding
 *   T5  verify rejections: wrong mmproj, wrong image count, wrong image hash,
 *       wrong position metadata, wrong rope delta
 *   T6  malformed binding blocks are rejected (bad magic, bad version,
 *       truncated, too many images, legacy file carrying the flag)
 *   T7  read_entry_file rejects a file truncated inside the payload
 *   T8  touch_file on a vision-bound file preserves version, flags, block
 *   T9  p36_image_sha256_file matches the FIPS SHA-256 test vector
 *
 * Links p36_kvstore.o and p36_image.o only; the engine entry points they
 * reference are stubbed below and abort if a tested path ever calls them.
 */
#define _POSIX_C_SOURCE 200809L
#include "../src/p36_kvstore.h"
#include "../src/p36_image.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

/* ---- engine stubs (never called by the paths under test) ---- */

static void stub_unexpected(const char *name) {
    fprintf(stderr, "FAIL: unexpected engine call %s in a model-free test\n", name);
    exit(2);
}

char *p36_token_text(p36_engine *e, int token, size_t *len) {
    (void)e; (void)token; (void)len;
    stub_unexpected("p36_token_text");
    return NULL;
}
void p36_tokenize_rendered_chat(p36_engine *e, const char *text, p36_tokens *out) {
    (void)e; (void)text; (void)out;
    stub_unexpected("p36_tokenize_rendered_chat");
}
void p36_tokens_push(p36_tokens *tv, int token) {
    (void)tv; (void)token;
    stub_unexpected("p36_tokens_push");
}
void p36_tokens_free(p36_tokens *tv) { (void)tv; stub_unexpected("p36_tokens_free"); }
void p36_tokens_copy(p36_tokens *dst, const p36_tokens *src) {
    (void)dst; (void)src;
    stub_unexpected("p36_tokens_copy");
}
bool p36_tokens_starts_with(const p36_tokens *tokens, const p36_tokens *prefix) {
    (void)tokens; (void)prefix;
    stub_unexpected("p36_tokens_starts_with");
    return false;
}
int p36_engine_routed_quant_bits(p36_engine *e) {
    (void)e; stub_unexpected("p36_engine_routed_quant_bits");
    return 0;
}
int p36_engine_model_id(p36_engine *e) {
    (void)e; stub_unexpected("p36_engine_model_id");
    return 0;
}
const p36_tokens *p36_session_tokens(p36_session *s) {
    (void)s; stub_unexpected("p36_session_tokens");
    return NULL;
}
int p36_session_ctx(p36_session *s) {
    (void)s; stub_unexpected("p36_session_ctx");
    return 0;
}
void p36_session_invalidate(p36_session *s) {
    (void)s; stub_unexpected("p36_session_invalidate");
}
int p36_session_stage_payload(p36_session *s, p36_session_payload_file *out,
                              char *err, size_t errlen) {
    (void)s; (void)out; (void)err; (void)errlen;
    stub_unexpected("p36_session_stage_payload");
    return 1;
}
int p36_session_write_staged_payload(const p36_session_payload_file *payload,
                                     FILE *fp, char *err, size_t errlen) {
    (void)payload; (void)fp; (void)err; (void)errlen;
    stub_unexpected("p36_session_write_staged_payload");
    return 1;
}
void p36_session_payload_file_free(p36_session_payload_file *payload) {
    (void)payload;
    stub_unexpected("p36_session_payload_file_free");
}
int p36_session_load_payload(p36_session *s, FILE *fp, uint64_t payload_bytes,
                             char *err, size_t errlen) {
    (void)s; (void)fp; (void)payload_bytes; (void)err; (void)errlen;
    stub_unexpected("p36_session_load_payload");
    return 1;
}
bool p36_session_has_vision_state(const p36_session *s) {
    (void)s; stub_unexpected("p36_session_has_vision_state");
    return false;
}

/* ---- test harness ---- */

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
    snprintf(g_dir, sizeof(g_dir), "/tmp/p36-kvvision-test-%ld", (long)getpid());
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

static void put_u32(uint8_t *p, uint32_t v) { p36_kvstore_le_put32(p, v); }

/* A deterministic two-image binding. */
static void make_meta(p36_kvstore_vision_meta *m) {
    memset(m, 0, sizeof(*m));
    for (int i = 0; i < 32; i++) m->mmproj_sha[i] = (uint8_t)(0xA0 + i);
    m->rope_delta = 77;
    m->image_count = 2;
    for (uint32_t k = 0; k < 2; k++) {
        for (int i = 0; i < 32; i++)
            m->image[k].fingerprint[i] = (uint8_t)(k * 64 + i);
        m->image[k].token_start = 10u + k * 100u;
        m->image[k].token_count = 64u;
        m->image[k].grid_width = 8u;
        m->image[k].grid_height = 8u;
    }
}

/* Write a full checkpoint file: header (+ optional binding block), text,
 * payload bytes.  Returns the path (malloc'd). */
static char *write_checkpoint(const char *name, uint8_t version, uint8_t ext_flags,
                              const p36_kvstore_vision_meta *vision,
                              const char *text, uint32_t tokens,
                              uint64_t payload_bytes) {
    char *path = path_for(name);
    FILE *fp = fopen(path, "wb");
    if (!fp) { perror("fopen"); exit(2); }
    uint8_t h[P36_KVSTORE_FIXED_HEADER];
    p36_kvstore_fill_header_version(h, version, 1u, 4u, 1u, ext_flags,
                                    tokens, 0u, 4096u,
                                    1700000000ull, 1700000000ull, payload_bytes);
    uint8_t tb[4];
    put_u32(tb, (uint32_t)strlen(text));
    bool ok = fwrite(h, 1, sizeof(h), fp) == sizeof(h);
    if (ok && vision)
        ok = p36_kvstore_vision_write_block(fp, vision, NULL, 0);
    ok = ok && fwrite(tb, 1, sizeof(tb), fp) == sizeof(tb) &&
         fwrite(text, 1, strlen(text), fp) == strlen(text);
    for (uint64_t i = 0; ok && i < payload_bytes; i++)
        ok = fputc((int)(i & 0xFF), fp) != EOF;
    if (fclose(fp) != 0) ok = false;
    if (!ok) { fprintf(stderr, "cannot write %s\n", path); exit(2); }
    return path;
}

static void t1_header_roundtrip_v2(void) {
    const char *text = "hello kv envelope";
    char *path = write_checkpoint("t1.kv", P36_KVSTORE_VERSION, 0, NULL,
                                  text, 123u, 456u);
    FILE *fp = fopen(path, "rb");
    CHECK(fp != NULL, "T1 open");
    p36_kvstore_entry e = {0};
    uint32_t text_bytes = 0;
    bool ok = p36_kvstore_read_header(fp, &e, &text_bytes);
    CHECK(ok, "T1 read_header accepts v2");
    CHECK(e.version == P36_KVSTORE_VERSION, "T1 version recorded as 2");
    CHECK(!e.has_vision && e.vision_bytes == 0, "T1 no vision binding");
    CHECK(e.tokens == 123u && e.quant_bits == 4u && e.ctx_size == 4096u,
          "T1 scalar fields round-trip");
    CHECK(e.payload_bytes == 456u && e.created_at == 1700000000ull,
          "T1 64-bit fields round-trip");
    CHECK(text_bytes == strlen(text), "T1 text_bytes round-trip");
    char buf[64] = {0};
    CHECK(ok && fread(buf, 1, text_bytes, fp) == text_bytes &&
          memcmp(buf, text, text_bytes) == 0,
          "T1 cursor lands on the text after read_header");
    if (fp) fclose(fp);

    p36_kvstore_entry ef = {0};
    CHECK(p36_kvstore_read_entry_file(path, "0123456789012345678901234567890123456789", &ef),
          "T1 read_entry_file accepts v2 text-only file");
    CHECK(ef.file_size == P36_KVSTORE_FIXED_HEADER + 4u + strlen(text) + 456u,
          "T1 file size accounting");
    p36_kvstore_entry_free(&ef);
    free(path);
}

static void t2_legacy_v1_backcompat(void) {
    const char *text = "legacy text only";
    /* A v1 file is exactly what the old writer produced: same layout, version
     * byte 1, no binding block. */
    char *path = write_checkpoint("t2.kv", P36_KVSTORE_VERSION_LEGACY, 0, NULL,
                                  text, 50u, 64u);
    FILE *fp = fopen(path, "rb");
    CHECK(fp != NULL, "T2 open");
    p36_kvstore_entry e = {0};
    uint32_t text_bytes = 0;
    bool ok = fp && p36_kvstore_read_header(fp, &e, &text_bytes);
    CHECK(ok, "T2 read_header accepts legacy v1");
    CHECK(ok && e.version == P36_KVSTORE_VERSION_LEGACY, "T2 version recorded as 1");
    CHECK(ok && !e.has_vision, "T2 legacy file has no binding");
    if (fp) fclose(fp);

    p36_kvstore_entry ef = {0};
    CHECK(p36_kvstore_read_entry_file(path, "0123456789012345678901234567890123456789", &ef),
          "T2 read_entry_file accepts legacy v1");
    p36_kvstore_entry_free(&ef);

    /* touch_file must not upgrade the envelope version of an old file. */
    CHECK(p36_kvstore_touch_file(path, 7u), "T2 touch_file on v1");
    fp = fopen(path, "rb");
    p36_kvstore_entry e2 = {0};
    ok = fp && p36_kvstore_read_header(fp, &e2, &text_bytes);
    CHECK(ok && e2.version == P36_KVSTORE_VERSION_LEGACY,
          "T2 touch preserves the v1 version byte");
    CHECK(ok && e2.hits == 7u, "T2 touch updates hits");
    if (fp) fclose(fp);
    free(path);
}

static void t3_vision_roundtrip(void) {
    const char *text = "vision transcript";
    p36_kvstore_vision_meta m;
    make_meta(&m);
    char *path = write_checkpoint("t3.kv", P36_KVSTORE_VERSION,
                                  P36_KVSTORE_EXT_VISION, &m,
                                  text, 999u, 128u);
    FILE *fp = fopen(path, "rb");
    CHECK(fp != NULL, "T3 open");
    p36_kvstore_entry e = {0};
    uint32_t text_bytes = 0;
    bool ok = fp && p36_kvstore_read_header(fp, &e, &text_bytes);
    CHECK(ok, "T3 read_header parses the binding block");
    CHECK(ok && e.has_vision, "T3 has_vision set");
    CHECK(ok && e.vision_bytes == p36_kvstore_vision_block_bytes(&m),
          "T3 vision_bytes matches the serialized size");
    CHECK(ok && e.vision.image_count == 2u && e.vision.rope_delta == 77,
          "T3 binding scalars round-trip");
    CHECK(ok && memcmp(e.vision.mmproj_sha, m.mmproj_sha, 32) == 0,
          "T3 mmproj identity round-trips");
    CHECK(ok && memcmp(e.vision.image[1].fingerprint, m.image[1].fingerprint, 32) == 0 &&
          e.vision.image[1].token_start == m.image[1].token_start &&
          e.vision.image[1].grid_height == m.image[1].grid_height,
          "T3 per-image records round-trip");
    char buf[64] = {0};
    CHECK(ok && fread(buf, 1, text_bytes, fp) == text_bytes &&
          memcmp(buf, text, text_bytes) == 0,
          "T3 cursor lands on the text after the binding block");
    if (fp) fclose(fp);

    p36_kvstore_entry ef = {0};
    CHECK(p36_kvstore_read_entry_file(path, "0123456789012345678901234567890123456789", &ef),
          "T3 read_entry_file accepts a vision-bound file");
    CHECK(ef.has_vision &&
          ef.file_size == P36_KVSTORE_FIXED_HEADER + ef.vision_bytes + 4u +
                         strlen(text) + 128u,
          "T3 file size accounting includes the binding block");
    p36_kvstore_entry_free(&ef);
    free(path);
}

static void t4_verify_accept(void) {
    p36_kvstore_vision_meta a, b;
    make_meta(&a);
    make_meta(&b);
    char err[160] = {0};
    CHECK(p36_kvstore_vision_verify(&a, &b, err, sizeof(err)),
          "T4 identical bindings verify");
}

static void t5_verify_rejections(void) {
    p36_kvstore_vision_meta saved, live;
    char err[160];

    make_meta(&saved); make_meta(&live);
    live.mmproj_sha[0] ^= 0xFF;
    err[0] = '\0';
    CHECK(!p36_kvstore_vision_verify(&saved, &live, err, sizeof(err)) &&
          strstr(err, "vision projector") != NULL,
          "T5 wrong mmproj rejected with a clear error");

    make_meta(&saved); make_meta(&live);
    live.image_count = 1;
    err[0] = '\0';
    CHECK(!p36_kvstore_vision_verify(&saved, &live, err, sizeof(err)) &&
          strstr(err, "image count") != NULL,
          "T5 wrong image count rejected");

    make_meta(&saved); make_meta(&live);
    live.image[0].fingerprint[5] ^= 0x01;
    err[0] = '\0';
    CHECK(!p36_kvstore_vision_verify(&saved, &live, err, sizeof(err)) &&
          strstr(err, "image hash") != NULL,
          "T5 wrong image hash rejected");

    make_meta(&saved); make_meta(&live);
    live.image[1].token_start += 1;
    err[0] = '\0';
    CHECK(!p36_kvstore_vision_verify(&saved, &live, err, sizeof(err)) &&
          strstr(err, "position metadata") != NULL,
          "T5 wrong token_start rejected");

    make_meta(&saved); make_meta(&live);
    live.image[0].grid_width = 4;
    err[0] = '\0';
    CHECK(!p36_kvstore_vision_verify(&saved, &live, err, sizeof(err)) &&
          strstr(err, "position metadata") != NULL,
          "T5 wrong grid rejected");

    make_meta(&saved); make_meta(&live);
    live.rope_delta = 78;
    err[0] = '\0';
    CHECK(!p36_kvstore_vision_verify(&saved, &live, err, sizeof(err)) &&
          strstr(err, "rope delta") != NULL,
          "T5 wrong rope delta rejected");
}

static void t6_malformed_blocks(void) {
    const char *text = "x";
    p36_kvstore_vision_meta m;
    make_meta(&m);

    /* Bad block magic. */
    char *path = write_checkpoint("t6a.kv", P36_KVSTORE_VERSION,
                                  P36_KVSTORE_EXT_VISION, &m, text, 10u, 0u);
    FILE *fp = fopen(path, "r+b");
    CHECK(fp != NULL, "T6a open");
    if (fp) {
        CHECK(fseek(fp, P36_KVSTORE_FIXED_HEADER, SEEK_SET) == 0, "T6a seek");
        uint8_t bad[4] = {0xDE, 0xAD, 0xBE, 0xEF};
        CHECK(fwrite(bad, 1, 4, fp) == 4, "T6a corrupt magic");
        fclose(fp);
    }
    fp = fopen(path, "rb");
    p36_kvstore_entry e = {0};
    uint32_t text_bytes = 0;
    CHECK(!(fp && p36_kvstore_read_header(fp, &e, &text_bytes)),
          "T6 bad block magic rejected");
    if (fp) fclose(fp);
    free(path);

    /* Truncated block: header promises a binding, file ends inside it. */
    path = path_for("t6b.kv");
    fp = fopen(path, "wb");
    uint8_t h[P36_KVSTORE_FIXED_HEADER];
    p36_kvstore_fill_header_version(h, P36_KVSTORE_VERSION, 1u, 4u, 1u,
                                    P36_KVSTORE_EXT_VISION,
                                    10u, 0u, 4096u, 1ull, 1ull, 0ull);
    CHECK(fp && fwrite(h, 1, sizeof(h), fp) == sizeof(h) &&
          fwrite(h, 1, 10, fp) == 10, "T6b write truncated block");
    if (fp) fclose(fp);
    fp = fopen(path, "rb");
    memset(&e, 0, sizeof(e));
    CHECK(!(fp && p36_kvstore_read_header(fp, &e, &text_bytes)),
          "T6 truncated binding block rejected");
    if (fp) fclose(fp);
    free(path);

    /* Too many images. */
    path = path_for("t6c.kv");
    fp = fopen(path, "wb");
    uint8_t fixed[48] = {0};
    put_u32(fixed + 0, 0x3156564Bu);
    put_u32(fixed + 4, P36_KVSTORE_VISION_BLOCK_VERSION);
    put_u32(fixed + 44, P36_KVSTORE_VISION_MAX_IMAGES + 1u);
    CHECK(fp && fwrite(h, 1, sizeof(h), fp) == sizeof(h) &&
          fwrite(fixed, 1, sizeof(fixed), fp) == sizeof(fixed),
          "T6c write oversized image count");
    if (fp) fclose(fp);
    fp = fopen(path, "rb");
    memset(&e, 0, sizeof(e));
    CHECK(!(fp && p36_kvstore_read_header(fp, &e, &text_bytes)),
          "T6 oversized image count rejected");
    if (fp) fclose(fp);
    free(path);

    /* Legacy v1 file carrying the vision flag is malformed. */
    path = write_checkpoint("t6d.kv", P36_KVSTORE_VERSION_LEGACY,
                            P36_KVSTORE_EXT_VISION, NULL, text, 10u, 0u);
    fp = fopen(path, "rb");
    memset(&e, 0, sizeof(e));
    CHECK(!(fp && p36_kvstore_read_header(fp, &e, &text_bytes)),
          "T6 legacy file with the vision flag rejected");
    if (fp) fclose(fp);
    free(path);

    (void)m;
}

static void t7_truncated_payload(void) {
    const char *text = "payload truncation";
    p36_kvstore_vision_meta m;
    make_meta(&m);
    char *path = write_checkpoint("t7.kv", P36_KVSTORE_VERSION,
                                  P36_KVSTORE_EXT_VISION, &m, text, 10u, 1000u);
    /* Cut the file inside the payload, past the header, binding block and
     * text. */
    uint64_t keep = P36_KVSTORE_FIXED_HEADER +
                    p36_kvstore_vision_block_bytes(&m) + 4u +
                    strlen(text) + 500u;
    CHECK(truncate(path, (off_t)keep) == 0,
          "T7 truncate inside payload");
    p36_kvstore_entry e = {0};
    CHECK(!p36_kvstore_read_entry_file(path, "0123456789012345678901234567890123456789", &e),
          "T7 read_entry_file rejects a truncated payload");
    free(path);
}

static void t8_touch_preserves_vision_file(void) {
    const char *text = "touch vision";
    p36_kvstore_vision_meta m;
    make_meta(&m);
    char *path = write_checkpoint("t8.kv", P36_KVSTORE_VERSION,
                                  P36_KVSTORE_EXT_VISION |
                                  P36_KVSTORE_EXT_SESSION_TITLE, &m,
                                  text, 42u, 24u);
    CHECK(p36_kvstore_touch_file(path, 3u), "T8 touch vision-bound file");
    FILE *fp = fopen(path, "rb");
    p36_kvstore_entry e = {0};
    uint32_t text_bytes = 0;
    bool ok = fp && p36_kvstore_read_header(fp, &e, &text_bytes);
    CHECK(ok && e.version == P36_KVSTORE_VERSION, "T8 version preserved");
    CHECK(ok && e.hits == 3u, "T8 hits updated");
    CHECK(ok && (e.ext_flags & P36_KVSTORE_EXT_VISION) &&
          (e.ext_flags & P36_KVSTORE_EXT_SESSION_TITLE),
          "T8 ext flags preserved");
    CHECK(ok && e.has_vision &&
          memcmp(e.vision.mmproj_sha, m.mmproj_sha, 32) == 0 &&
          e.vision.image_count == m.image_count &&
          memcmp(e.vision.image[0].fingerprint, m.image[0].fingerprint, 32) == 0,
          "T8 binding block intact after touch");
    if (fp) fclose(fp);
    free(path);
}

static void t9_sha256_file_vector(void) {
    /* FIPS 180-2 example: SHA-256("abc") */
    static const uint8_t want[32] = {
        0xba, 0x78, 0x16, 0xbf, 0x8f, 0x01, 0xcf, 0xea,
        0x41, 0x41, 0x40, 0xde, 0x5d, 0xae, 0x22, 0x23,
        0xb0, 0x03, 0x61, 0xa3, 0x96, 0x17, 0x7a, 0x9c,
        0xb4, 0x10, 0xff, 0x61, 0xf2, 0x00, 0x15, 0xad
    };
    char *path = path_for("t9.bin");
    FILE *fp = fopen(path, "wb");
    CHECK(fp && fwrite("abc", 1, 3, fp) == 3, "T9 write vector file");
    if (fp) fclose(fp);
    uint8_t got[32];
    CHECK(p36_image_sha256_file(path, got) != 0, "T9 hash succeeds");
    CHECK(memcmp(got, want, 32) == 0, "T9 SHA-256 matches the FIPS vector");
    CHECK(p36_image_sha256_file("/nonexistent/p36-kvvision", got) == 0,
          "T9 missing file fails cleanly");
    free(path);
}

int main(void) {
    make_dir();
    t1_header_roundtrip_v2();
    t2_legacy_v1_backcompat();
    t3_vision_roundtrip();
    t4_verify_accept();
    t5_verify_rejections();
    t6_malformed_blocks();
    t7_truncated_payload();
    t8_touch_preserves_vision_file();
    t9_sha256_file_vector();
    remove_dir();
    if (g_fails) {
        fprintf(stderr, "test_kvstore_vision: %d/%d checks FAILED\n", g_fails, g_total);
        return 1;
    }
    printf("test_kvstore_vision: ok (%d checks)\n", g_total);
    return 0;
}
