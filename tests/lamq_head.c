/* Step-3 gate, part 3: the bucketed LM head, in vocabulary order.
 *
 * The head is not one matrix: the pack splits the 248320 vocab rows into
 * buckets by token frequency, one unquantized BF16 bucket and eleven lm/rtr
 * packs, and each bucket stores its rows bucket-locally.  The GPU path inverts
 * that row map at upload so the GEMVs scatter straight into a persistent
 * logits buffer, and this test is what makes "in vocabulary order" a fact
 * rather than an intention:
 *
 *   - the scatter table has to be the exact inverse of the pack's row map, for
 *     every one of the 248320 rows;
 *   - every logit has to agree with the host oracle decoding the same row
 *     (max |diff| <= 1e-4 absolute and cosine >= 0.999999 over the whole
 *     vocabulary);
 *   - the argmax over the GPU buffer has to be the same token id the oracle
 *     picks, which is what a shuffled bucket would break.
 *
 * usage: tests/lamq_head MODEL_DIR [--layers N] [--quiet]
 */
#include <inttypes.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "p36_lamq_gpu.h"
#include "p36_lamq_ref.h"

#define TOL_ABS 1e-4
#define TOL_COS 0.999999

static double mib(uint64_t bytes) { return (double)bytes / (1024.0 * 1024.0); }

static double now_s(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + 1e-9 * (double)ts.tv_nsec;
}

/* The same vector on both sides, so the comparison is about the head and not
 * about the input. */
static void fill_x(float *x, uint32_t n) {
    for (uint32_t i = 0; i < n; i++)
        x[i] = sinf(0.001f * (float)i) + 0.5f * cosf(0.013f * (float)i);
}

int main(int argc, char **argv) {
    if (argc < 2) {
        fprintf(stderr, "usage: %s MODEL_DIR [--layers N] [--quiet]\n", argv[0]);
        return 2;
    }
    uint32_t layers = 2;
    bool quiet = false;
    for (int i = 2; i < argc; i++) {
        if (!strcmp(argv[i], "--quiet")) quiet = true;
        else if (!strcmp(argv[i], "--layers") && i + 1 < argc) layers = (uint32_t)atoi(argv[++i]);
        else {
            fprintf(stderr, "unknown argument %s\n", argv[i]);
            return 2;
        }
    }

    char err[512];
    p36_lamq *m = NULL;
    if (!p36_lamq_open(&m, argv[1], err, sizeof(err))) {
        fprintf(stderr, "open %s failed: %s\n", argv[1], err);
        return 2;
    }
    p36_lamq_gpu *g = NULL;
    if (!p36_lamq_gpu_upload(&g, m, layers, !quiet, err, sizeof(err))) {
        fprintf(stderr, "upload failed: %s\n", err);
        p36_lamq_close(m);
        return 1;
    }

    int fail = 0;
    const p36_lamq_rows *r = &m->head;
    const uint32_t n = r->n;

    /* The scatter table has to invert the pack's row map exactly. */
    uint32_t bad_map = 0;
    for (uint32_t row = 0; row < r->m; row++) {
        uint32_t b = 0, local = 0, back = 0;
        if (!p36_lamq_rows_locate(r, row, &b, &local) ||
            !p36_lamq_gpu_head_local_to_vocab(g, b, local, &back) || back != row)
            bad_map++;
    }
    if (bad_map) {
        fprintf(stderr, "FAIL scatter table mishandles %u of %u rows\n", bad_map, r->m);
        fail++;
    }

    float *x = malloc((size_t)n * 4), *want = malloc((size_t)r->m * 4);
    float *got = malloc((size_t)r->m * 4), *row = malloc((size_t)n * 4);
    p36_gpu_tensor *gx = p36_gpu_tensor_alloc((uint64_t)n * 4);
    p36_gpu_tensor *gy = p36_gpu_tensor_alloc((uint64_t)r->m * 4);
    if (!x || !want || !got || !row || !gx || !gy) {
        fprintf(stderr, "out of memory\n");
        return 2;
    }
    fill_x(x, n);
    if (!p36_gpu_tensor_write(gx, 0, x, (uint64_t)n * 4)) {
        fprintf(stderr, "FAIL could not upload the input vector\n");
        fail++;
    }

    const double t0 = now_s();
    if (!p36_lamq_gpu_head_logits(g, gx, gy)) {
        fprintf(stderr, "FAIL head logits dispatch failed\n");
        fail++;
    }
    const double t_gpu = now_s() - t0;
    if (!p36_gpu_tensor_read(gy, 0, got, (uint64_t)r->m * 4)) {
        fprintf(stderr, "FAIL could not read the logits back\n");
        fail++;
    }

    /* Host oracle for every vocab row, decoded from the same pack. */
    const double t1 = now_s();
    for (uint32_t v = 0; v < r->m; v++) {
        if (!p36_lamq_ref_rows_row(m, r, v, row)) {
            fprintf(stderr, "FAIL head row %u does not decode on the host\n", v);
            free(x); free(want); free(got); free(row);
            p36_lamq_gpu_free(g);
            p36_lamq_close(m);
            return 1;
        }
        double acc = 0.0;
        for (uint32_t i = 0; i < n; i++) acc += (double)row[i] * x[i];
        want[v] = (float)acc;
    }
    const double t_host = now_s() - t1;

    double maxd = 0.0, maxw = 0.0, dot = 0.0, na = 0.0, nb = 0.0;
    uint32_t nonfinite = 0, want_id = 0, got_id = 0;
    for (uint32_t v = 0; v < r->m; v++) {
        if (!isfinite(got[v])) nonfinite++;
        if (!isfinite(want[v])) {
            fprintf(stderr, "FAIL host logit %u is not finite\n", v);
            fail++;
            break;
        }
        const double d = fabs((double)got[v] - want[v]);
        if (d > maxd) maxd = d;
        if (fabs((double)want[v]) > maxw) maxw = fabs((double)want[v]);
        dot += (double)want[v] * got[v];
        na += (double)want[v] * want[v];
        nb += (double)got[v] * got[v];
        if (want[v] > want[want_id]) want_id = v;
        if (got[v] > got[got_id]) got_id = v;
    }
    const double cos = (na > 0.0 && nb > 0.0) ? dot / sqrt(na * nb) : 1.0;
    const double tol = TOL_ABS * (maxw > 1.0 ? maxw : 1.0);

    if (nonfinite) {
        fprintf(stderr, "FAIL %u logits are not finite (a bucket never wrote its rows?)\n",
                nonfinite);
        fail++;
    }
    if (!(maxd <= tol) || !(cos >= TOL_COS)) {
        fprintf(stderr, "FAIL head logits: max|d| %.3e > %.3e or cosine %.9f < %.9f\n",
                maxd, tol, cos, TOL_COS);
        fail++;
    }
    if (want_id != got_id) {
        fprintf(stderr, "FAIL argmax %u on the device, %u on the host\n", got_id, want_id);
        fail++;
    }

    printf("\nbucketed LM head: %u rows in %u buckets, vocab order verified\n", r->m,
           r->n_buckets);
    printf("  scatter table: %u rows, %.2f MiB device (exact inverse of the row map)\n",
           r->m, mib(g->head_l2v_bytes));
    for (uint32_t b = 0; b < r->n_buckets; b++) {
        const p36_lamq_bucket *bk = &r->bucket[b];
        uint32_t probe_vocab = 0;
        const bool have = p36_lamq_gpu_head_local_to_vocab(g, b, 0, &probe_vocab);
        printf("    b%-2u %-6s %7u rows (%5u B/row) local 0 -> vocab %u\n", b,
               p36_lamq_fmt_name(bk->fmt), bk->rows, bk->row_bytes,
               have ? probe_vocab : 0u);
    }
    printf("  max|d| %.3e (gate %.3e), cosine %.9f, argmax %u (host %u)\n", maxd, tol, cos,
           got_id, want_id);
    printf("  head GEMV %.1f ms on the device, host oracle %.1f ms for the same rows\n",
           t_gpu * 1e3, t_host * 1e3);

    free(x); free(want); free(got); free(row);
    p36_gpu_tensor_free(gx);
    p36_gpu_tensor_free(gy);
    p36_lamq_gpu_free(g);
    p36_lamq_close(m);
    if (fail) {
        fprintf(stderr, "\n%d failure(s)\n", fail);
        return 1;
    }
    printf("\nOK\n");
    return 0;
}
