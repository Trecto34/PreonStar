/* Bit-exact host check of the LookAtMyQuant packed codecs (rtr*, lm4..8) and
 * their matvec path: FWHT + sign rotations, row scale, LoRA-16.
 *
 * Reads the golden container written by tests/lamq_codec.py, decodes the same
 * packed words in C and requires identical float32 outputs.  This is the
 * reference the Vulkan trellis/RHT kernels get validated against.
 *
 * Usage: tests/lamq_codec GOLDEN
 */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static const uint8_t *g_p;

static uint32_t rd_u32(void) { uint32_t v; memcpy(&v, g_p, 4); g_p += 4; return v; }
static float rd_f32(void) { float v; memcpy(&v, g_p, 4); g_p += 4; return v; }

static float h2f(uint16_t h) {
    uint32_t sign = (uint32_t)(h >> 15) << 31, e = (h >> 10) & 0x1f, m = h & 0x3ff, b;
    if (!e) {
        if (!m) { b = sign; }
        else {
            uint32_t ex = 127 - 15 + 1;
            while (!(m & 0x400)) { m <<= 1; ex--; }
            m &= 0x3ff;
            b = sign | (ex << 23) | (m << 13);
        }
    } else if (e == 31) {
        b = sign | 0x7f800000u | (m << 13);
    } else {
        b = sign | ((e - 15 + 127) << 23) | (m << 13);
    }
    float f;
    memcpy(&f, &b, 4);
    return f;
}

/* Same stage order as codec.py fwht_pow2_np; the trailing 1/sqrt(n) included. */
static void fwht(float *y, int n) {
    for (int h = 1; h < n; h <<= 1)
        for (int i = 0; i < n; i += h * 2)
            for (int j = 0; j < h; j++) {
                float a = y[i + j], b = y[i + j + h];
                y[i + j] = a + b;
                y[i + j + h] = a - b;
            }
    float inv = (float)(1.0 / sqrt((double)n));
    for (int i = 0; i < n; i++) y[i] *= inv;
}

static void decode_trellis(const uint32_t *codes, const uint16_t *scales, const float *lut,
                           int m, int n, int k, float *q) {
    int nw = n * k / 32;
    for (int r = 0; r < m; r++) {
        const uint32_t *w = codes + (size_t)r * nw;
        float sc = h2f(scales[r]);
        for (int i = 0; i < n; i++) {
            long bp = (long)(n - 1 - i) * k;
            int wi = (int)(bp >> 5), off = (int)(bp & 31);
            uint64_t u0 = wi < nw ? w[wi] : 0;
            uint64_t u1 = wi + 1 < nw ? w[wi + 1] : 0;
            uint32_t st = (uint32_t)(((u0 | (u1 << 32)) >> off) & 4095);
            q[(size_t)r * n + i] = lut[st] * sc;
        }
    }
}

static void decode_lm(const uint32_t *codes, const uint16_t *scales, const float *lut,
                      int m, int n, int k, float *q) {
    int nw = n * k / 32;
    for (int r = 0; r < m; r++) {
        const uint8_t *b = (const uint8_t *)(codes + (size_t)r * nw);
        const uint32_t *w = codes + (size_t)r * nw;
        float sc = h2f(scales[r]);
        for (int i = 0; i < n; i++) {
            uint32_t idx;
            if (k == 8) {
                idx = b[i];
            } else if (k == 4) {
                idx = (b[i >> 1] >> (4 * (i & 1))) & 15;
            } else if (k == 6) {
                const uint8_t *t = b + 3 * (i >> 2);
                uint32_t v = t[0] | ((uint32_t)t[1] << 8) | ((uint32_t)t[2] << 16);
                idx = (v >> (6 * (i & 3))) & 63;
            } else { /* 5 */
                long bp = (long)i * 5;
                int wi = (int)(bp >> 5), off = (int)(bp & 31);
                uint64_t u0 = wi < nw ? w[wi] : 0;
                uint64_t u1 = wi + 1 < nw ? w[wi + 1] : 0;
                idx = (uint32_t)(((u0 | (u1 << 32)) >> off) & 31);
            }
            q[(size_t)r * n + i] = lut[idx] * sc;
        }
    }
}

int main(int argc, char **argv) {
    if (argc != 2) { fprintf(stderr, "usage: %s GOLDEN\n", argv[0]); return 2; }
    FILE *f = fopen(argv[1], "rb");
    if (!f) { perror(argv[1]); return 2; }
    fseek(f, 0, SEEK_END);
    long sz = ftell(f);
    fseek(f, 0, SEEK_SET);
    uint8_t *buf = malloc((size_t)sz);
    if (!buf || fread(buf, 1, (size_t)sz, f) != (size_t)sz) { fprintf(stderr, "read failed\n"); return 2; }
    fclose(f);
    g_p = buf;

    if (sz < 16 || memcmp(g_p, "LAMQPAR1", 8)) { fprintf(stderr, "bad golden\n"); return 2; }
    g_p += 8;
    uint32_t version = rd_u32(), ncases = rd_u32();
    if (version != 1) { fprintf(stderr, "bad version\n"); return 2; }

    float *luts[8];
    for (int i = 0; i < 8; i++) {
        uint32_t count = rd_u32();
        luts[i] = malloc(count * 4);
        for (uint32_t j = 0; j < count; j++) luts[i][j] = rd_f32();
    }

    int fails = 0;
    for (uint32_t c = 0; c < ncases; c++) {
        char name[33] = {0};
        memcpy(name, g_p, 32);
        g_p += 32;
        uint32_t kind = rd_u32(), m = rd_u32(), n = rd_u32(), k = rd_u32();
        uint32_t flags = rd_u32(), rank = rd_u32();
        rd_u32(); rd_u32();

        int has_sout = flags & 1, has_sin = flags & 2, has_lora = flags & 4, has_rs = flags & 8,
            trellis = flags & 16;
        int nw = (int)(n * k / 32);

        uint32_t *codes = malloc((size_t)m * nw * 4);
        memcpy(codes, g_p, (size_t)m * nw * 4);
        g_p += (size_t)m * nw * 4;
        uint16_t *scales = malloc((size_t)m * 2);
        memcpy(scales, g_p, (size_t)m * 2);
        g_p += (size_t)m * 2;
        const int8_t *sin = NULL, *sout = NULL;
        if (has_sin) { sin = (const int8_t *)g_p; g_p += n; }
        if (has_sout) { sout = (const int8_t *)g_p; g_p += m; }
        float *x = malloc((size_t)n * 4);
        memcpy(x, g_p, (size_t)n * 4);
        g_p += (size_t)n * 4;
        float *lora_a = NULL, *lora_b = NULL;
        if (has_lora) {
            lora_a = malloc((size_t)rank * n * 4);
            lora_b = malloc((size_t)m * rank * 4);
            memcpy(lora_a, g_p, (size_t)rank * n * 4); g_p += (size_t)rank * n * 4;
            memcpy(lora_b, g_p, (size_t)m * rank * 4); g_p += (size_t)m * rank * 4;
        }
        float *rs = NULL;
        if (has_rs) { rs = malloc((size_t)m * 4); memcpy(rs, g_p, (size_t)m * 4); g_p += (size_t)m * 4; }
        uint32_t ylen = kind == 2 ? n : m;
        float *want = malloc((size_t)ylen * 4);
        memcpy(want, g_p, (size_t)ylen * 4);
        g_p += (size_t)ylen * 4;

        float *q = malloc((size_t)m * n * 4);
        const float *lut = trellis ? luts[4 + k - 1] : luts[k == 4 ? 0 : k == 5 ? 1 : k == 6 ? 2 : 3];
        if (trellis) decode_trellis(codes, scales, lut, (int)m, (int)n, (int)k, q);
        else decode_lm(codes, scales, lut, (int)m, (int)n, (int)k, q);

        float *y = calloc((size_t)(ylen > n ? ylen : n), 4);
        if (kind == 2) {
            fwht(q, (int)n);
            for (uint32_t i = 0; i < n; i++) y[i] = q[i];
            for (uint32_t i = 0; i < n; i++) y[i] *= sin[i];
        } else {
            float *xr = malloc((size_t)n * 4);
            for (uint32_t i = 0; i < n; i++) xr[i] = has_sin ? x[i] * (float)sin[i] : x[i];
            if (has_sin) fwht(xr, (int)n);
            for (uint32_t r = 0; r < m; r++) {
                float acc = 0.0f;
                const float *row = q + (size_t)r * n;
                for (uint32_t i = 0; i < n; i++) acc += xr[i] * row[i];
                y[r] = acc;
            }
            if (has_sout) {
                fwht(y, (int)m);
                for (uint32_t i = 0; i < m; i++) y[i] *= (float)sout[i];
            }
            if (has_rs)
                for (uint32_t i = 0; i < m; i++) y[i] *= rs[i];
            if (has_lora) {
                float *dx = calloc((size_t)rank, 4);
                for (uint32_t i = 0; i < n; i++)
                    for (uint32_t r = 0; r < rank; r++) dx[r] += x[i] * lora_a[(size_t)r * n + i];
                float *lv = calloc((size_t)m, 4);
                for (uint32_t r = 0; r < rank; r++)
                    for (uint32_t i = 0; i < m; i++) lv[i] += dx[r] * lora_b[(size_t)i * rank + r];
                for (uint32_t i = 0; i < m; i++) y[i] += lv[i];
                free(dx);
                free(lv);
            }
            free(xr);
        }

        int bad = memcmp(y, want, (size_t)ylen * 4) != 0;
        if (bad) {
            float maxd = 0.0f;
            int first = -1;
            for (uint32_t i = 0; i < ylen; i++) {
                float d = fabsf(y[i] - want[i]);
                if (d > maxd) maxd = d;
                if (first < 0 && y[i] != want[i]) first = (int)i;
            }
            printf("FAIL  %-28s m=%-5u n=%-5u k=%u  first[%d] %.9g vs %.9g  max|d|=%.3g\n",
                   name, m, n, k, first, y[first], want[first], maxd);
            fails++;
        } else {
            printf("PASS  %-28s m=%-5u n=%-5u k=%u%s%s%s%s\n", name, m, n, k,
                   has_sin ? " +rin" : "", has_sout ? " +rout" : "",
                   has_lora ? " +lora" : "", has_rs ? " +rs" : "");
        }
        free(codes); free(q); free(y); free(want); free(scales); free(x); free(lora_a); free(lora_b); free(rs);
    }

    for (int i = 0; i < 8; i++) free(luts[i]);
    free(buf);
    printf("%u cases, %d failed\n", ncases, fails);
    return fails != 0;
}
