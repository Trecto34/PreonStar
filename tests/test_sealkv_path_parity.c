/* SealKV kernels, CUDA against Vulkan: row store and block seal must match bit for bit, attention within f16 rounding.
 *   ./tests/test_sealkv_path_parity OUT                         writes OUT with the Vulkan kernels
 *   P36_CUDA_BACKEND=1 ./tests/test_sealkv_path_parity OUT cmp  compares the CUDA kernels with OUT */
#include "p36_gpu.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

enum { N = 1200, RING = 1488, SINK = 128, NH = 16, KVH = 2, HD = 256, MAXB = 1024 };

static uint64_t rng = 0x5EA1C0DEull;
static float gauss(void) {
    float s = 0;
    for (int i = 0; i < 12; i++) { rng = rng * 6364136223846793005ull + 1442695040888963407ull; s += (float)(rng >> 40) / 16777216.0f; }
    return s - 6.0f;
}
static p36_gpu_tensor *rnd(size_t n, float scale) {
    float *b = malloc(n * 4);
    for (size_t i = 0; i < n; i++) b[i] = gauss() * scale * (1.0f + (float)(i % 7));
    p36_gpu_tensor *t = p36_gpu_tensor_alloc(n * 4);
    if (!t || !p36_gpu_tensor_write(t, 0, b, n * 4)) exit(2);
    free(b);
    return t;
}

static FILE *f;
static int cmp, fail;
static void check(const char *name, const p36_gpu_tensor *t, size_t bytes, float tol) {
    unsigned char *a = malloc(bytes), *b = malloc(bytes);
    if (!p36_gpu_tensor_read(t, 0, a, bytes)) { fprintf(stderr, "read %s failed\n", name); exit(2); }
    if (!cmp) { fwrite(a, 1, bytes, f); free(a); free(b); return; }
    if (fread(b, 1, bytes, f) != bytes) { fprintf(stderr, "reference is short\n"); exit(2); }
    int bad;
    if (tol == 0) {
        size_t d = 0;
        for (size_t i = 0; i < bytes / 4; i++) d += ((uint32_t *)a)[i] != ((uint32_t *)b)[i];
        bad = d != 0;
        printf("%-14s %zu of %zu words differ %s\n", name, d, bytes / 4, bad ? "FAIL" : "PASS");
    } else {
        double e = 0, r = 0;
        for (size_t i = 0; i < bytes / 4; i++) { const double x = ((float *)a)[i], y = ((float *)b)[i]; e += (x - y) * (x - y); r += y * y; }
        const double rel = sqrt(e / r);
        bad = !(rel < tol);
        printf("%-14s rel_rms=%.2e %s\n", name, rel, bad ? "FAIL" : "PASS");
    }
    fail |= bad;
    free(a); free(b);
}

int main(int argc, char **argv) {
    if (argc < 2) { fprintf(stderr, "usage: %s FILE [cmp]\n", argv[0]); return 2; }
    cmp = argc > 2;
    f = fopen(argv[1], cmp ? "rb" : "wb");
    if (!f || !p36_gpu_init()) { fprintf(stderr, "setup failed\n"); return 2; }
    for (uint32_t kb = 4; kb >= 2; kb -= 2) {
        const uint32_t bits[2] = { kb, 2 }, blk_off = 1024 + (SINK + RING) * 256, nblk = (N - 256 - SINK) / 16;
        const uint32_t seal[3] = { SINK + nblk * 16, RING, SINK };
        p36_gpu_tensor *c[2], *kin = rnd(N * KVH * HD, 0.2f), *vin = rnd(N * KVH * HD, 0.5f);
        size_t cbytes[2];
        uint32_t hdr[1024] = { 0 };
        for (int i = 0; i < 1024; i++) {
            const uint32_t v = 0x3000u + (uint32_t)(i * 37 % 0x1200) + ((i & 1) ? 0x8000u : 0u); /* +-0.125 .. 2 */
            hdr[i >> 1] |= v << (16 * (i & 1));
        }
        for (int i = 512; i < 528; i++) hdr[i] = 0x9E3779B9u * (uint32_t)(i + 1);
        for (int r = 0; r < 2; r++) {
            cbytes[r] = 4u * (size_t)(blk_off + nblk * (16 * (16 * bits[r] + 4) + 68));
            c[r] = p36_gpu_tensor_alloc(cbytes[r]);
            if (!c[r] || !p36_gpu_tensor_write(c[r], 0, hdr, sizeof(hdr))) return 2;
        }
        int ok = p36_gpu_sealkv_store_tensor(c[0], c[1], kin, vin, 0, N, SINK, RING);
        for (int r = 0; r < 2; r++)
            ok = ok && p36_gpu_sealkv_seal_tensor(c[r], bits[r], 0, nblk, SINK, RING, 16 * bits[r] + 4,
                                                  16 * (16 * bits[r] + 4) + 68, blk_off);
        if (!ok) { fprintf(stderr, "store or seal failed\n"); return 1; }
        check(kb == 4 ? "K4 cache" : "K2 cache", c[0], cbytes[0], 0);
        check("V2 cache", c[1], cbytes[1], 0);
        static const uint32_t nt[] = { 1, 4, 32 };
        for (int t = 0; t < 3; t++) {
            const uint32_t M = nt[t];
            p36_gpu_tensor *q = rnd(M * NH * HD, 0.05f), *qg = rnd(M * NH * HD * 2, 0.3f), *iq = rnd(M * 4096, 0.1f);
            p36_gpu_tensor *kq = rnd(MAXB * 512, 0.1f), *ks = rnd(MAXB * 16, 0.1f);
            p36_gpu_tensor *sc = p36_gpu_tensor_alloc(M * MAXB * 4), *sel = p36_gpu_tensor_alloc(M * 512 * 4);
            p36_gpu_tensor *out = p36_gpu_tensor_alloc(M * NH * HD * 4);
            if (!p36_gpu_qsa_select_and_attn_tensor(out, sc, sel, iq, kq, ks, q, qg, c[0], c[1], N - M, M, MAXB, NH, KVH, HD,
                                                    kb == 4 ? 3 : 4, 4, 0, 0, M <= 4, seal)) {
                fprintf(stderr, "attention M=%u failed\n", M);
                return 1;
            }
            char name[32];
            snprintf(name, sizeof(name), "attention M=%u", M);
            check(name, out, M * NH * HD * 4, 2e-3f);
        }
    }
    fclose(f);
    p36_gpu_cleanup();
    return fail;
}
