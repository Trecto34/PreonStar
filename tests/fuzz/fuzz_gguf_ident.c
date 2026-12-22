/* Fuzz harness for GGUF header metadata reading/skipping matching
 * gguf_skip_value_depth / gguf_read_ident in src/server/server_17_read_http_request.inc. */
#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif

#include <ctype.h>
#include <limits.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef struct {
    char key[128];
    char arch[64];
    uint64_t width;
} gguf_ident;

static bool gguf_rd(FILE *f, void *p, size_t n) { return fread(p, 1, n, f) == n; }

static bool gguf_skip_value_depth(FILE *f, uint32_t t, int depth) {
    static const uint8_t size[13] = {1, 1, 2, 2, 4, 4, 4, 1, 0, 0, 8, 8, 8};
    if (t > 12 || depth > 8) return false;
    if (t == 8) {
        uint64_t n;
        if (!gguf_rd(f, &n, 8) || n > (uint64_t)INT64_MAX) return false;
        return fseeko(f, (off_t)n, SEEK_CUR) == 0;
    }
    if (t == 9) {
        uint32_t et;
        uint64_t n;
        if (!gguf_rd(f, &et, 4) || !gguf_rd(f, &n, 8) || et > 12) return false;
        if (et != 8 && et != 9) {
            if (size[et] == 0 || n > (uint64_t)INT64_MAX / size[et]) return false;
            return fseeko(f, (off_t)(n * size[et]), SEEK_CUR) == 0;
        }
        if (n > 1000000u) return false;
        for (uint64_t i = 0; i < n; i++)
            if (!gguf_skip_value_depth(f, et, depth + 1)) return false;
        return true;
    }
    return fseeko(f, size[t], SEEK_CUR) == 0;
}

static bool gguf_skip_value(FILE *f, uint32_t t) {
    return gguf_skip_value_depth(f, t, 0);
}

static void gguf_norm(char *dst, size_t cap, const char *src, size_t n) {
    size_t o = 0;
    for (size_t i = 0; i < n && o + 1 < cap; i++)
        if (isalnum((unsigned char)src[i])) dst[o++] = (char)tolower((unsigned char)src[i]);
    dst[o] = 0;
}

static bool gguf_read_ident_mem(const uint8_t *data, size_t size, gguf_ident *id) {
    memset(id, 0, sizeof(*id));
    if (!data || size == 0) return false;
    FILE *f = fmemopen((void *)data, size, "rb");
    if (!f) return false;
    uint32_t magic, ver;
    uint64_t nt, nk;
    bool ok = gguf_rd(f, &magic, 4) && magic == 0x46554747u && gguf_rd(f, &ver, 4) && ver >= 2 &&
              gguf_rd(f, &nt, 8) && gguf_rd(f, &nk, 8);
    char name[128] = "", base[128] = "";
    uint64_t emb = 0, proj = 0;
    char k[256];
    for (uint64_t i = 0; ok && i < nk; i++) {
        uint64_t kl;
        uint32_t t;
        if (!gguf_rd(f, &kl, 8) || kl >= sizeof(k) || !gguf_rd(f, k, kl) || !gguf_rd(f, &t, 4)) {
            ok = false;
            break;
        }
        k[kl] = 0;
        const size_t kn = strlen(k);
        char *sdst = !strcmp(k, "general.name") ? name : !strcmp(k, "general.basename") ? base
                   : !strcmp(k, "general.architecture") ? id->arch : NULL;
        if (t == 8 && sdst) {
            uint64_t n;
            char v[256];
            if (!gguf_rd(f, &n, 8) || n >= sizeof(v) || !gguf_rd(f, v, n)) { ok = false; break; }
            if (sdst == id->arch) snprintf(id->arch, sizeof(id->arch), "%.*s", (int)n, v);
            else gguf_norm(sdst, 128, v, n);
        } else if ((t == 4 || t == 10) &&
                   (!strcmp(k, "clip.vision.projection_dim") ||
                    (kn > 17 && !strcmp(k + kn - 17, ".embedding_length") && strncmp(k, "clip.", 5)))) {
            uint64_t v = 0;
            if (!gguf_rd(f, &v, t == 4 ? 4 : 8)) { ok = false; break; }
            if (k[0] == 'c') proj = v; else emb = v;
        } else {
            ok = gguf_skip_value(f, t);
        }
    }
    fclose(f);
    snprintf(id->key, sizeof(id->key), "%s", base[0] ? base : name);
    id->width = !strcmp(id->arch, "clip") ? proj : emb;
    return ok && id->arch[0];
}

int LLVMFuzzerTestOneInput(const uint8_t *data, size_t size) {
    gguf_ident id;
    (void)gguf_read_ident_mem(data, size, &id);
    return 0;
}

#ifdef FUZZ_STANDALONE
typedef struct {
    uint8_t buf[512];
    size_t len;
} gguf_seed;

static void put_u32(gguf_seed *s, uint32_t v) {
    memcpy(s->buf + s->len, &v, 4);
    s->len += 4;
}
static void put_u64(gguf_seed *s, uint64_t v) {
    memcpy(s->buf + s->len, &v, 8);
    s->len += 8;
}
static void put_str(gguf_seed *s, const char *str) {
    uint64_t n = strlen(str);
    put_u64(s, n);
    memcpy(s->buf + s->len, str, (size_t)n);
    s->len += (size_t)n;
}

static int run_file(const char *path) {
    FILE *fp = fopen(path, "rb");
    if (!fp) {
        perror(path);
        return 1;
    }
    if (fseek(fp, 0, SEEK_END) != 0) {
        fclose(fp);
        return 1;
    }
    long len = ftell(fp);
    if (len < 0) {
        fclose(fp);
        return 1;
    }
    rewind(fp);
    uint8_t *buf = len > 0 ? malloc((size_t)len) : NULL;
    if (len > 0 && !buf) {
        fclose(fp);
        return 1;
    }
    if (len > 0 && fread(buf, 1, (size_t)len, fp) != (size_t)len) {
        free(buf);
        fclose(fp);
        return 1;
    }
    fclose(fp);
    LLVMFuzzerTestOneInput(buf, (size_t)len);
    free(buf);
    return 0;
}

int main(int argc, char **argv) {
    if (argc > 1) {
        for (int i = 1; i < argc; i++) {
            if (run_file(argv[i]) != 0) return 1;
        }
        return 0;
    }

    /* Empty & truncated headers */
    LLVMFuzzerTestOneInput((const uint8_t *)"", 0);
    LLVMFuzzerTestOneInput((const uint8_t *)"GGUF", 4);

    /* Valid GGUF v3 header with arch, name, embedding_length, nested array & string skip */
    gguf_seed s = {.len = 0};
    put_u32(&s, 0x46554747u); /* GGUF */
    put_u32(&s, 3u);          /* version 3 */
    put_u64(&s, 0u);          /* n_tensors */
    put_u64(&s, 5u);          /* n_kv */
    put_str(&s, "general.architecture"); put_u32(&s, 8u); put_str(&s, "qwen35");
    put_str(&s, "general.name");         put_u32(&s, 8u); put_str(&s, "Qwen3.6-35B");
    put_str(&s, "qwen35.embedding_length"); put_u32(&s, 4u); put_u32(&s, 2048u);
    put_str(&s, "arr_str");              put_u32(&s, 9u); put_u32(&s, 8u); put_u64(&s, 2u);
    put_str(&s, "tok0"); put_str(&s, "tok1");
    put_str(&s, "scalar_u64");           put_u32(&s, 10u); put_u64(&s, 123456789ULL);
    LLVMFuzzerTestOneInput(s.buf, s.len);

    /* Clip arch + nested array + invalid type + huge string length */
    gguf_seed bad = {.len = 0};
    put_u32(&bad, 0x46554747u);
    put_u32(&bad, 3u);
    put_u64(&bad, 0u);
    put_u64(&bad, 3u);
    put_str(&bad, "general.architecture"); put_u32(&bad, 8u); put_str(&bad, "clip");
    put_str(&bad, "clip.vision.projection_dim"); put_u32(&bad, 10u); put_u64(&bad, 2048u);
    put_str(&bad, "bad_skip"); put_u32(&bad, 8u); put_u64(&bad, 0x7fffffffffffffffULL);
    LLVMFuzzerTestOneInput(bad.buf, bad.len);

    /* Huge array count (tests integer overflow guard in gguf_skip_value_depth) */
    gguf_seed ovf = {.len = 0};
    put_u32(&ovf, 0x46554747u);
    put_u32(&ovf, 3u);
    put_u64(&ovf, 0u);
    put_u64(&ovf, 1u);
    put_str(&ovf, "x"); put_u32(&ovf, 9u); put_u32(&ovf, 10u); put_u64(&ovf, 0x4000000000000000ULL);
    LLVMFuzzerTestOneInput(ovf.buf, ovf.len);

    puts("fuzz_gguf_ident: smoke ok");
    return 0;
}
#endif
