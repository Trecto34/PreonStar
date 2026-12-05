/* Loader-driven host forward check for the LookAtMyQuant container.
 *
 * Every case names something the *loader* resolved (a dense linear, one expert
 * side, an embedding/head row, a PLE row); tests/lamq_forward.py derives the
 * same result independently from the raw safetensors/meta files with numpy and
 * compares.  That is the check that catches a tensor bound under the wrong
 * name, a transposed shape, a row scale on the wrong tensor, a sign block read
 * from the wrong slab, or an nvfp4r block rotation applied the wrong way, all
 * before any Vulkan kernel exists.
 *
 * The gate is a tolerance, not equality: the reference accumulates with BLAS,
 * this code accumulates in input order, so the two agree to f32 rounding.
 * Max absolute difference leads the verdict; cosine alone is a weak check at
 * these dimensions (a 0.5 % weight error still scores 0.999995), so it is a
 * secondary guard rather than an alternative pass.
 *
 * usage: tests/lamq_forward MODEL_DIR GOLDEN
 */
#include <inttypes.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "p36_lamq_ref.h"

#define MAX_DIM 8192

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
        fclose(f);
        p36_lamq_close(m);
        return 2;
    }
    fclose(f);

    const uint8_t *p = buf;
    if (sz < 16 || memcmp(p, "LAMQFWD1", 8)) {
        fprintf(stderr, "bad golden magic\n");
        return 2;
    }
    p += 8;
    uint32_t version = rd_u32(&p), ncases = rd_u32(&p);
    if (version != 1) {
        fprintf(stderr, "bad golden version %u\n", version);
        return 2;
    }

    float *x = malloc(MAX_DIM * sizeof(float));
    float *y = malloc(MAX_DIM * sizeof(float));
    float *want = malloc(MAX_DIM * sizeof(float));
    uint8_t *raw = malloc(1 << 16);
    int fails = 0;

    for (uint32_t c = 0; c < ncases; c++) {
        char name[65] = {0};
        memcpy(name, p, 64);
        p += 64;
        uint32_t kind = rd_u32(&p), layer = rd_u32(&p);
        uint64_t arg0 = rd_u32(&p);
        uint32_t arg1 = rd_u32(&p);
        uint32_t n_in = rd_u32(&p), n_out = rd_u32(&p);
        memcpy(x, p, (size_t)n_in * 4);
        p += (size_t)n_in * 4;
        memcpy(want, p, (size_t)n_out * 4);
        p += (size_t)n_out * 4;

        const char *why = NULL;
        memset(y, 0, (size_t)n_out * sizeof(float));
        if (layer >= m->n_layers) {
            why = "layer out of range";
        } else if (kind == 0) { /* dense linear */
            const p36_lamq_linear *lin = p36_lamq_linear_find(&m->layer[layer], name);
            if (!lin) why = "linear not found";
            else if (lin->m != n_out || lin->n != n_in) why = "linear shape mismatch";
            else if (!p36_lamq_ref_linear(m, lin, x, y)) why = "linear apply failed";
        } else if (kind == 1) { /* expert side */
            const p36_lamq_expert *e = &m->layer[layer].experts.expert[arg0];
            const p36_lamq_side *side = arg1 == 0 ? &e->gu : &e->dn;
            if (side->rows != n_out || side->cols != n_in) why = "expert side shape mismatch";
            else if (!p36_lamq_ref_expert_side(m, &m->layer[layer].experts, side, x, y))
                why = "expert side apply failed";
        } else if (kind == 2) { /* embedding / LM-head row */
            const p36_lamq_rows *r = arg1 == 0 ? &m->embed : &m->head;
            if (r->n != n_out) why = "rows width mismatch";
            else if (!p36_lamq_ref_rows_row(m, r, (uint32_t)arg0, y)) why = "row lookup failed";
        } else if (kind == 3) { /* PLE n-gram row */
            if (m->ple.dim != n_out) why = "PLE width mismatch";
            else if (!p36_lamq_ref_ple_row(m, arg0, raw, 1 << 16, y)) why = "PLE row failed";
        } else {
            why = "unknown case kind";
        }

        if (why) {
            printf("FAIL  %-32s %s\n", name, why);
            fails++;
            continue;
        }
        double maxd = 0.0, scale = 1.0;
        uint32_t first = 0;
        int have_first = 0;
        for (uint32_t i = 0; i < n_out; i++) {
            double d = fabs((double)y[i] - want[i]);
            if (d > maxd) {
                maxd = d;
                if (!have_first) first = i, have_first = 1;
            }
            if (fabs((double)want[i]) > scale) scale = fabs((double)want[i]);
        }
        double cos = cosine(y, want, n_out);
        int bad = maxd > 1e-4 * scale || cos < 0.999999;
        if (bad) fails++;
        printf("%s  %-32s n_out=%-5u max|d|=%.3g rel=%.3g cos=%.8f%s\n",
               bad ? "FAIL" : "PASS", name, n_out, maxd, maxd / scale, cos,
               bad ? "" : "");
        if (bad) printf("      first differing index %u: got %.9g want %.9g\n", first, y[first], want[first]);
    }

    printf("%u cases, %d failed\n", ncases, fails);
    free(x);
    free(y);
    free(want);
    free(raw);
    free(buf);
    p36_lamq_close(m);
    return fails != 0;
}
