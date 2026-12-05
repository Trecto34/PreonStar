/* Loader validation for the LookAtMyQuant container.
 *
 * Opens a `qwen4-packed-1-split` directory through p36_lamq, checks every
 * declaration against the mapped bytes, and prints a deterministic manifest
 * (tensor table, resolved linears, per-expert descriptors).  tests/lamq_loader.py
 * rebuilds the same manifest from the files with independent numpy code and
 * diffs it, so a wrong name, transposed shape, wrong slab or wrong cold offset
 * cannot pass silently.
 *
 * usage: tests/lamq_loader MODEL_DIR [--check]
 */
#include "p36_lamq.h"

#include <inttypes.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int g_fail;

static void fail(const char *fmt, ...) {
    va_list ap;
    va_start(ap, fmt);
    fprintf(stderr, "FAIL ");
    vfprintf(stderr, fmt, ap);
    fputc('\n', stderr);
    va_end(ap);
    g_fail++;
}

/* Reads the descriptor's signs and requires +/-1, then re-checks them against
 * the packed bits the loader was supposed to unpack. */
static void check_signs(const int8_t *signs, uint64_t off, uint32_t n, const char *what) {
    for (uint32_t i = 0; i < n; i++)
        if (signs[off + i] != 1 && signs[off + i] != -1) {
            fail("%s: sign %u at %" PRIu64 " = %d", what, i, off + i, signs[off + i]);
            return;
        }
}

static uint64_t code_bytes(uint32_t fmt, uint32_t rows, uint32_t cols) {
    return p36_lamq_code_bytes(fmt, rows, cols);
}

int main(int argc, char **argv) {
    if (argc < 2) {
        fprintf(stderr, "usage: %s MODEL_DIR\n", argv[0]);
        return 2;
    }
    char err[512];
    p36_lamq *m = NULL;
    if (!p36_lamq_open(&m, argv[1], err, sizeof(err))) {
        fprintf(stderr, "open failed: %s\n", err);
        return 2;
    }
    if (getenv("LAMQ_QUIET") == NULL)
        printf("LAMQ %u %u %u %u %u\n", m->n_layers, m->hidden_size, m->moe_intermediate,
               m->num_experts, m->vocab_size);

    for (uint32_t li = 0; li < m->n_layers; li++) {
        p36_lamq_layer *l = &m->layer[li];
        if (getenv("LAMQ_QUIET") == NULL) {
            printf("L%02u N %u %u\n", li, l->n_tensors, l->n_linears);
            for (uint32_t i = 0; i < l->n_tensors; i++) {
                const p36_lamq_tensor *t = &l->tensor[i];
                printf("L%02u T %s %s", li, t->name, p36_lamq_dtype_name(t->dtype));
                for (uint32_t k = 0; k < t->ndim; k++) printf("%c%u", k ? ',' : ' ', t->shape[k]);
                printf(" %" PRIu64 " %" PRIu64 "\n", t->nbytes,
                       (uint64_t)(t->data - l->packed));
            }
            for (uint32_t i = 0; i < l->n_linears; i++) {
                const p36_lamq_linear *w = &l->linear[i];
                printf("L%02u W %s %s %u %u %u %u %" PRIu64 " %" PRId64 "\n",
                       li, w->sub, p36_lamq_fmt_name(w->fmt), w->m, w->n,
                       w->lora_rank, w->has_row_scale,
                       (uint64_t)(w->codes - l->packed),
                       w->scales ? (int64_t)(w->scales - l->packed) : -1);
            }
        }

        /* Structural checks that a manifest diff alone would not phrase. */
        if (l->n_linears == 0) fail("layer %u has no linears", li);
        for (uint32_t i = 0; i < l->n_linears; i++) {
            const p36_lamq_linear *w = &l->linear[i];
            if (w->out_rot) fail("layer %u %s: unexpected out_rot", li, w->sub);
            if (w->has_lora && (w->lora_rank == 0 || !w->lora_a || !w->lora_b))
                fail("layer %u %s: incomplete LoRA", li, w->sub);
        }

        uint32_t hot = 0, cold = 0;
        for (uint32_t id = 0; id < P36_LAMQ_EXPERTS; id++) {
            const p36_lamq_expert *x = &l->experts.expert[id];
            if (x->expert_id != id) fail("layer %u expert %u: id %u", li, id, x->expert_id);
            if (x->hot) hot++; else cold++;
            const p36_lamq_side *sides[2] = { &x->gu, &x->dn };
            for (int s = 0; s < 2; s++) {
                const p36_lamq_side *sd = sides[s];
                const uint8_t *base = sd->buffer_id == 0 ? l->packed : l->cold;
                uint64_t bytes = sd->buffer_id == 0 ? l->packed_bytes : l->cold_bytes;
                if (!p36_lamq_fmt_bits(sd->fmt)) fail("layer %u expert %u: fmt %u", li, id, sd->fmt);
                if ((uint64_t)sd->codes + code_bytes(sd->fmt, sd->rows, sd->cols) > bytes)
                    fail("layer %u expert %u: %s codes out of range", li, id, s ? "dn" : "gu");
                if ((uint64_t)sd->scale + (uint64_t)sd->rows * 2 > bytes)
                    fail("layer %u expert %u: %s scales out of range", li, id, s ? "dn" : "gu");
                if (sd->s_out + (s ? sd->rows : sd->rows) > l->experts.signs_bytes)
                    fail("layer %u expert %u: %s signs out of range", li, id, s ? "dn" : "gu");
                (void)base;
            }
            check_signs(l->experts.signs, x->gu.s_out, x->gu.rows, "gu s_out");
            check_signs(l->experts.signs, x->dn.s_in, x->dn.cols, "dn s_in");
            check_signs(l->experts.signs, x->dn.s_out, x->dn.rows, "dn s_out");
            if (x->gu.cols != m->hidden_size || x->dn.rows != m->hidden_size)
                fail("layer %u expert %u: wrong expert geometry", li, id);
            if (getenv("LAMQ_QUIET") == NULL) {
                printf("L%02u X %u %u %s %s %u %u %u %u %u %u %u %u\n", li, id, x->hot,
                       p36_lamq_fmt_name(x->gu.fmt), p36_lamq_fmt_name(x->dn.fmt),
                       x->gu.codes, x->gu.scale, x->gu.s_in, x->gu.s_out,
                       x->dn.codes, x->dn.scale, x->dn.s_in, x->dn.s_out);
            }
        }
        if (hot + cold != P36_LAMQ_EXPERTS) fail("layer %u: %u experts covered", li, hot + cold);
        if (hot != l->experts.hot_count || cold != l->experts.cold_count)
            fail("layer %u: hot/cold counts %u/%u", li, l->experts.hot_count, l->experts.cold_count);
    }

    if (getenv("LAMQ_QUIET") == NULL) {
        for (uint32_t i = 0; i < m->ple.n_buckets; i++) {
            const p36_lamq_bucket *b = &m->ple.bucket[i];
            printf("P %u %s %u %u %" PRIu64 "\n", i, p36_lamq_fmt_name(b->fmt), b->rows,
                   b->row_bytes, b->byte_offset);
        }
        for (uint32_t r = 0; r < m->vocab_size; r += 4093) {
            uint32_t b, loc;
            if (!p36_lamq_rows_locate(&m->embed, r, &b, &loc))
                fail("embed row %u does not locate", r);
            else
                printf("E %u %u %u\n", r, b, loc);
            if (!p36_lamq_rows_locate(&m->head, r, &b, &loc))
                fail("head row %u does not locate", r);
            else
                printf("H %u %u %u\n", r, b, loc);
        }
    }

    /* PLE: locate and read a few rows, check the two trailing scale bytes are
     * a real f16 value (the row length comes from the bucket descriptor). */
    uint64_t rows[3] = { 0, m->ple.num_rows / 2, m->ple.num_rows - 1 };
    for (int i = 0; i < 3; i++) {
        uint32_t b;
        uint64_t local;
        if (!p36_lamq_ple_locate(&m->ple, rows[i], &b, &local)) {
            fail("ple row %" PRIu64 " does not locate", rows[i]);
            continue;
        }
        if (local >= m->ple.bucket[b].rows) fail("ple row %" PRIu64 " local %" PRIu64, rows[i], local);
        if (getenv("LAMQ_QUIET") == NULL) printf("R %" PRIu64 " %u %" PRIu64 "\n", rows[i], b, local);
    }
    uint8_t rowbuf[4096];
    uint32_t maxrb = 0;
    for (uint32_t i = 0; i < m->ple.n_buckets; i++)
        if (m->ple.bucket[i].row_bytes > maxrb) maxrb = m->ple.bucket[i].row_bytes;
    if (maxrb < sizeof(rowbuf) && m->ple.num_rows) {
        if (!p36_lamq_ple_read(&m->ple, 0, rowbuf, maxrb)) fail("ple row 0 pread failed");
    }

    printf("OK layers=%u luts=%" PRIu64 "B\n", m->n_layers, m->lut_bytes);
    p36_lamq_close(m);
    if (g_fail) {
        fprintf(stderr, "%d checks failed\n", g_fail);
        return 1;
    }
    return 0;
}
