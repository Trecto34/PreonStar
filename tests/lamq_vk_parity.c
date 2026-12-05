/* Step-2 gate: the LAMQ Vulkan kernels against the host reference oracle.
 *
 * Replays the same golden cases as tests/lamq_forward (tests/lamq_forward.py
 * writes them) through the GPU path, and compares each result with
 * p36_lamq_ref -- the CPU oracle that is itself bit-exact against the numpy
 * reference.  Cases the design keeps on the host (token embedding, PLE n-gram
 * rows, the BF16 head bucket) are compared host-reference against the numpy
 * golden instead, so every case still has to agree with something independent.
 *
 * Gate: max |diff| <= 1e-4 * max(1, max|want|) and cosine >= 0.999999.  Max
 * absolute difference leads because cosine alone hides localized errors at
 * these dimensions.
 *
 * usage: tests/lamq_vk_parity MODEL_DIR GOLDEN
 */
#include <inttypes.h>
#include <math.h>
#include <stdarg.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "p36_lamq_gpu.h"
#include "p36_lamq_ref.h"

#define MAX_DIM 8192

static int g_fail;
static int g_gpu_cases, g_cpu_cases;

static void fail(const char *fmt, ...) {
    va_list ap;
    va_start(ap, fmt);
    fprintf(stderr, "FAIL ");
    vfprintf(stderr, fmt, ap);
    fputc('\n', stderr);
    va_end(ap);
    g_fail++;
}

static double cosine(const float *a, const float *b, uint32_t n) {
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (uint32_t i = 0; i < n; i++) {
        dot += (double)a[i] * b[i];
        na += (double)a[i] * a[i];
        nb += (double)b[i] * b[i];
    }
    if (na == 0.0 || nb == 0.0) return dot == 0.0 ? 1.0 : 0.0;
    return dot / sqrt(na * nb);
}

static uint32_t rd_u32(const uint8_t **p) {
    uint32_t v;
    memcpy(&v, *p, 4);
    *p += 4;
    return v;
}

/* One packed row of a bucketed head pack, as a 1 x n matvec descriptor. */
typedef struct {
    uint32_t fmt, n;
    uint32_t codes_off, scale_off, s_in_off;
    uint32_t s_in_len;
} row_op;

static int head_row_op(const p36_lamq *m, uint32_t row, row_op *op) {
    uint32_t b, local;
    if (!p36_lamq_rows_locate(&m->head, row, &b, &local)) return 0;
    const p36_lamq_bucket *bk = &m->head.bucket[b];
    if (bk->fmt == P36_LAMQ_FMT_FP16) return 0; /* BF16 dense rows stay on the host */
    memset(op, 0, sizeof(*op));
    op->fmt = bk->fmt;
    op->n = m->head.n;
    op->codes_off = (uint32_t)(bk->codes - m->head.file) + local * bk->row_bytes;
    op->scale_off = (uint32_t)(bk->scales - m->head.file) + local * 2;
    op->s_in_len = m->head.n;
    if (bk->s_in) op->s_in_off = (uint32_t)((const uint8_t *)bk->s_in - m->head.file);
    return 1;
}

int main(int argc, char **argv) {
    if (argc != 3) {
        fprintf(stderr, "usage: %s MODEL_DIR GOLDEN\n", argv[0]);
        return 2;
    }
    char err[512];
    p36_lamq *m = NULL;
    if (!p36_lamq_open(&m, argv[1], err, sizeof(err))) {
        fprintf(stderr, "open %s failed: %s\n", argv[1], err);
        return 2;
    }
    FILE *f = fopen(argv[2], "rb");
    if (!f) {
        perror(argv[2]);
        p36_lamq_close(m);
        return 2;
    }
    fseek(f, 0, SEEK_END);
    long sz = ftell(f);
    fseek(f, 0, SEEK_SET);
    uint8_t *buf = malloc((size_t)sz);
    if (!buf || fread(buf, 1, (size_t)sz, f) != (size_t)sz) {
        fprintf(stderr, "read %s failed\n", argv[2]);
        return 2;
    }
    fclose(f);

    printf("uploading the container to Vulkan memory...\n");
    p36_lamq_gpu *g = NULL;
    if (!p36_lamq_gpu_upload(&g, m, 2, false, err, sizeof(err))) {
        fprintf(stderr, "upload failed: %s\n", err);
        p36_lamq_close(m);
        return 1;
    }

    const uint8_t *p = buf;
    if (sz < 16 || memcmp(p, "LAMQFWD1", 8)) {
        fprintf(stderr, "bad golden magic\n");
        return 2;
    }
    p += 8;
    const uint32_t version = rd_u32(&p), ncases = rd_u32(&p);
    if (version != 1) {
        fprintf(stderr, "bad golden version %u\n", version);
        return 2;
    }

    float *x = malloc(MAX_DIM * 4);
    float *want = malloc(MAX_DIM * 4);
    float *got = malloc(MAX_DIM * 4);
    p36_gpu_tensor *gx = p36_gpu_tensor_alloc(MAX_DIM * 4);
    p36_gpu_tensor *gy = p36_gpu_tensor_alloc(MAX_DIM * 4);
    if (!x || !want || !got || !gx || !gy) {
        fprintf(stderr, "out of memory for the runner\n");
        return 2;
    }

    for (uint32_t c = 0; c < ncases; c++) {
        char name[65] = {0};
        memcpy(name, p, 64);
        p += 64;
        const uint32_t kind = rd_u32(&p), layer = rd_u32(&p);
        const uint64_t arg0 = rd_u32(&p);
        const uint32_t arg1 = rd_u32(&p);
        const uint32_t n_in = rd_u32(&p), n_out = rd_u32(&p);
        memcpy(x, p, (size_t)n_in * 4);
        p += (size_t)n_in * 4;
        memcpy(want, p, (size_t)n_out * 4);
        p += (size_t)n_out * 4;

        const char *why = NULL;
        int on_gpu = 0;
        memset(got, 0, (size_t)n_out * 4);

        if (layer >= m->n_layers) {
            why = "layer out of range";
        } else if (kind == 0) { /* dense linear: full stage on the GPU */
            const int idx = p36_lamq_gpu_find_linear(g, layer, name);
            if (idx < 0) {
                why = "linear not found";
            } else if (!p36_gpu_tensor_write(gx, 0, x, (uint64_t)n_in * 4) ||
                       !p36_lamq_gpu_apply_linear(g, layer, (uint32_t)idx, gx, gy) ||
                       !p36_gpu_tensor_read(gy, 0, got, (uint64_t)n_out * 4)) {
                why = "GPU linear failed";
            } else {
                on_gpu = 1;
            }
        } else if (kind == 1) { /* expert side through the descriptor table */
            if (!p36_gpu_tensor_write(gx, 0, x, (uint64_t)n_in * 4) ||
                !p36_lamq_gpu_apply_expert(g, layer, (uint32_t)arg0, arg1, gx, gy) ||
                !p36_gpu_tensor_read(gy, 0, got, (uint64_t)n_out * 4)) {
                why = "GPU expert failed";
            } else {
                on_gpu = 1;
            }
        } else if (kind == 2 && arg1 == 1) { /* LM-head row decode on the GPU */
            row_op op;
            if (!head_row_op(m, (uint32_t)arg0, &op)) {
                why = NULL; /* BF16 bucket: host reference only */
            } else {
                /* Rows are stored in trellis order, so the row's own decode step
                 * is a rotation: W_row = fwht(q_row) * s_in, like the oracle. */
                p36_gpu_lamq_gemv_req req = {
                    .x = gy, .y = gx, .packed = g->head, .cold = g->head, .luts = g->luts,
                    .row_scale = g->head, .codes_off = op.codes_off,
                    .scale_off = op.scale_off, .row_scale_off = 0,
                    .lut_off = (uint64_t)m->lut_offset[op.fmt] * 4u,
                    .m = 1, .n = op.n, .k = p36_lamq_fmt_bits(op.fmt),
                    .trellis = op.fmt <= P36_LAMQ_FMT_RTR4, .buffer_id = 0,
                    .has_row_scale = 0, .decode_row = 1,
                };
                const int ok_gemv = p36_gpu_lamq_gemv(&req);
                const int ok_rot = ok_gemv && p36_gpu_lamq_rotate(gx, g->head, op.s_in_off, gy,
                                                                 op.n, 1, P36_GPU_LAMQ_ROT_OUT);
                const int ok_read =
                    ok_rot && p36_gpu_tensor_read(gy, 0, got, (uint64_t)n_out * 4);
                if (!ok_read) why = "GPU head row decode failed";
                else on_gpu = 1;
            }
        }

        /* Independent baseline: the host oracle.  It must match the numpy
         * golden, and on GPU cases the GPU result must match the oracle. */
        float *ref = malloc((size_t)n_out * 4);
        int have_ref = 0;
        if (!why) {
            if (kind == 0) {
                const p36_lamq_linear *lin = p36_lamq_linear_find(&m->layer[layer], name);
                have_ref = lin && p36_lamq_ref_linear(m, lin, x, ref);
            } else if (kind == 1) {
                const p36_lamq_side *s = arg1 == 0
                    ? &m->layer[layer].experts.expert[arg0].gu
                    : &m->layer[layer].experts.expert[arg0].dn;
                have_ref = p36_lamq_ref_expert_side(m, &m->layer[layer].experts, s, x, ref);
            } else if (kind == 2) {
                have_ref = p36_lamq_ref_rows_row(m, arg1 == 0 ? &m->embed : &m->head,
                                                 (uint32_t)arg0, ref);
            } else if (kind == 3) {
                uint8_t *raw = malloc(1 << 16);
                have_ref = p36_lamq_ref_ple_row(m, arg0, raw, 1 << 16, ref);
                free(raw);
            }
            if (!have_ref) why = "host reference failed";
        }
        if (why) {
            printf("FAIL  %-32s %s\n", name, why);
            g_fail++;
            free(ref);
            continue;
        }

        /* Oracle vs numpy golden (catches a broken loader binding) ... */
        double ref_maxd = 0.0, scale = 1.0;
        for (uint32_t i = 0; i < n_out; i++) {
            double d = fabs((double)ref[i] - want[i]);
            if (d > ref_maxd) ref_maxd = d;
            if (fabs((double)want[i]) > scale) scale = fabs((double)want[i]);
        }
        if (!(ref_maxd <= 1e-4 * scale)) {
            printf("FAIL  %-32s oracle vs golden: max|d|=%.3g rel=%.3g\n", name, ref_maxd,
                   ref_maxd / scale);
            g_fail++;
            free(ref);
            continue;
        }
        if (!on_gpu) {
            printf("host  %-32s n=%-5u oracle matches golden (kept on the CPU)\n", name, n_out);
            g_cpu_cases++;
            free(ref);
            continue;
        }

        /* ... and GPU vs oracle. */
        double maxd = 0.0;
        uint32_t first = 0;
        int have_first = 0;
        for (uint32_t i = 0; i < n_out; i++) {
            double d = fabs((double)got[i] - ref[i]);
            if (d > maxd) {
                maxd = d;
                if (!have_first) first = i, have_first = 1;
            }
        }
        const double cos = cosine(got, ref, n_out);
        /* NaN-safe: a NaN output must fail, and `nan > x` is false. */
        if (!(maxd <= 1e-4 * scale) || !(cos >= 0.999999)) {
            printf("FAIL  %-32s n=%-5u gpu vs oracle max|d|=%.3g rel=%.3g cos=%.8f\n", name,
                   n_out, maxd, maxd / scale, cos);
            printf("      first differing index %u: gpu %.9g oracle %.9g\n", first, got[first],
                   ref[first]);
            g_fail++;
        } else {
            printf("gpu   %-32s n=%-5u max|d|=%.3g rel=%.3g cos=%.8f\n", name, n_out, maxd,
                   maxd / scale, cos);
            g_gpu_cases++;
        }
        free(ref);
    }

    printf("\n%u cases: %d on GPU, %d host-only, %d failures\n", ncases, g_gpu_cases, g_cpu_cases,
           g_fail);
    p36_gpu_tensor_free(gx);
    p36_gpu_tensor_free(gy);
    p36_lamq_gpu_free(g);
    p36_lamq_close(m);
    return g_fail != 0;
}
