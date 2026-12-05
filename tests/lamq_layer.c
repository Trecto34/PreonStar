/* Step-3 gate, part 4: every dense linear of a layer, dispatched by graph op
 * name.
 *
 * The loop must not know container sub-names or which heap a tensor landed on,
 * so it calls p36_lamq_gpu_apply_op(g, layer, "qkv", x, y) with the same op name
 * the bind table uses.  This walks the op table for a recurrent layer, the PLE
 * layer and a full-attention layer, runs each matmul on the device and compares
 * it with the host oracle that decodes the same descriptor -- rotation, f16 row
 * scale, stage-4 row scale and LoRA included.  Steering ops have to report
 * "not a matmul" and a name the layer does not define has to be an error, since
 * either one going unnoticed in the loop means a silently zeroed weight.
 *
 * usage: tests/lamq_layer MODEL_DIR [--layers N] [--ops 0,1,3] [--quiet]
 */
#include <inttypes.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "p36_lamq_gpu.h"
#include "p36_lamq_model.h"
#include "p36_lamq_ref.h"

#define MAX_DIM 16384
#define TOL_ABS 1e-4
#define TOL_COS 0.999999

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

static void fill_x(float *x, uint32_t n, uint32_t seed) {
    for (uint32_t i = 0; i < n; i++)
        x[i] = sinf(0.0017f * (float)(i + seed)) + 0.5f * cosf(0.011f * (float)i);
}

/* Same key formatting the binder uses, so the oracle decodes the tensor the op
 * named rather than the one whose name happens to be closest. */
static const p36_lamq_linear *resolve_linear(const p36_lamq *m, const p36_lamq_op *op,
                                             uint32_t layer) {
    char key[512];
    p36_lamq_op_key(op, layer, key, sizeof(key));
    return p36_lamq_linear_find(&m->layer[layer], key);
}

int main(int argc, char **argv) {
    if (argc < 2) {
        fprintf(stderr, "usage: %s MODEL_DIR [--layers N] [--ops 0,1,3] [--quiet]\n", argv[0]);
        return 2;
    }
    uint32_t layers = 4;
    bool quiet = false;
    uint32_t probe[16] = { 0, 1, 3 };
    uint32_t n_probe = 3;
    for (int i = 2; i < argc; i++) {
        if (!strcmp(argv[i], "--quiet")) quiet = true;
        else if (!strcmp(argv[i], "--layers") && i + 1 < argc) layers = (uint32_t)atoi(argv[++i]);
        else if (!strcmp(argv[i], "--ops") && i + 1 < argc) {
            n_probe = 0;
            char *list = argv[++i], *tok = strtok(list, ",");
            while (tok && n_probe < 16) {
                probe[n_probe++] = (uint32_t)atoi(tok);
                tok = strtok(NULL, ",");
            }
        } else {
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

    float *x = malloc(MAX_DIM * 4), *want = malloc(MAX_DIM * 4), *got = malloc(MAX_DIM * 4);
    p36_gpu_tensor *gx = p36_gpu_tensor_alloc(MAX_DIM * 4);
    p36_gpu_tensor *gy = p36_gpu_tensor_alloc(MAX_DIM * 4);
    if (!x || !want || !got || !gx || !gy) {
        fprintf(stderr, "out of memory\n");
        return 2;
    }

    int fail = 0;
    uint32_t applied = 0, steer = 0, worst_layer = 0;
    double worst = 0.0;
    const char *worst_op = "";

    for (uint32_t p = 0; p < n_probe; p++) {
        const uint32_t layer = probe[p];
        if (layer >= g->n_layers) {
            fprintf(stderr, "FAIL layer %u is not resident (%u uploaded)\n", layer, g->n_layers);
            fail++;
            continue;
        }
        uint32_t n_ops = 0;
        const p36_lamq_op *ops = p36_lamq_layer_ops(m, layer, &n_ops);
        printf("\nL%02u (%s): %u ops\n", layer, m->layer_type[layer] ? "full attention" : "gdn",
               n_ops);
        for (uint32_t i = 0; i < n_ops; i++) {
            const p36_lamq_op *op = &ops[i];
            if (op->from != P36_LAMQ_FROM_LINEAR) {
                const int rc = p36_lamq_gpu_apply_op(g, layer, op->op, gx, gy);
                if (rc != 0) {
                    fprintf(stderr, "FAIL L%02u %s: steering op answered %d, not 0\n", layer,
                            op->op, rc);
                    fail++;
                } else {
                    steer++;
                }
                continue;
            }
            const p36_lamq_linear *lin = resolve_linear(m, op, layer);
            if (!lin) {
                fprintf(stderr, "FAIL L%02u %s: no linear for the op key\n", layer, op->op);
                fail++;
                continue;
            }
            const uint32_t n = lin->n, mo = lin->m;
            if (n > MAX_DIM || mo > MAX_DIM) {
                fprintf(stderr, "FAIL L%02u %s: %ux%u exceeds the test buffers\n", layer, op->op,
                        mo, n);
                fail++;
                continue;
            }
            fill_x(x, n, layer * 131u + i);
            if (!p36_gpu_tensor_write(gx, 0, x, (uint64_t)n * 4)) {
                fprintf(stderr, "FAIL L%02u %s: input upload failed\n", layer, op->op);
                fail++;
                continue;
            }
            const int rc = p36_lamq_gpu_apply_op(g, layer, op->op, gx, gy);
            if (rc != 1) {
                fprintf(stderr, "FAIL L%02u %s: apply_op returned %d\n", layer, op->op, rc);
                fail++;
                continue;
            }
            if (!p36_gpu_tensor_read(gy, 0, got, (uint64_t)mo * 4)) {
                fprintf(stderr, "FAIL L%02u %s: output read failed\n", layer, op->op);
                fail++;
                continue;
            }
            if (!p36_lamq_ref_linear(m, lin, x, want)) {
                fprintf(stderr, "FAIL L%02u %s: the oracle could not decode it\n", layer, op->op);
                fail++;
                continue;
            }
            double maxd = 0.0, maxw = 0.0;
            for (uint32_t j = 0; j < mo; j++) {
                const double d = fabs((double)got[j] - want[j]);
                if (d > maxd) maxd = d;
                if (fabs((double)want[j]) > maxw) maxw = fabs((double)want[j]);
            }
            const double tol = TOL_ABS * (maxw > 1.0 ? maxw : 1.0);
            const double cos = cosine(want, got, mo);
            const bool bad = !(maxd <= tol) || !(cos >= TOL_COS);
            if (bad) fail++;
            if (maxd > worst) { worst = maxd; worst_op = op->op; worst_layer = layer; }
            printf("  %-14s %-6s %5ux%-5u lora %-2u rowscale %u  max|d| %.3e rel %.2e cos %.9f %s\n",
                   op->op, p36_lamq_fmt_name(lin->fmt), mo, n, lin->lora_rank,
                   lin->has_row_scale ? 1u : 0u, maxd, maxw > 0.0 ? maxd / maxw : 0.0, cos,
                   bad ? "FAIL" : "ok");
            applied++;
        }
        /* A name the layer does not define has to be an error, not a zero. */
        if (p36_lamq_gpu_apply_op(g, layer, "no_such_op", gx, gy) != -1) {
            fprintf(stderr, "FAIL L%02u an unknown op name did not fail\n", layer);
            fail++;
        }
    }

    printf("\n%u packed linears dispatched by op name, %u steering ops reported as such\n",
           applied, steer);
    printf("worst max|d| %.3e on L%02u %s; resident %.3f GiB\n", worst, worst_layer, worst_op,
           (double)g->resident_bytes / (1024.0 * 1024 * 1024));

    free(x); free(want); free(got);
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
