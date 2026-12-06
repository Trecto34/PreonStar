/* Greedy M=1 decode of the LAMQ container: the qwen4exp graph with the packed
 * weights supplied by the codec kernels.
 *
 * Stage order is the engine's (src/core/core_15_forward_tokens_cpu.inc +
 * src/vulkan/vk_15_qwen4.inc):
 *
 *   embed row -> 4 residual streams
 *   for each layer:
 *     [PLE on the PLE layer]  n-gram row, key/value projection, gate + conv
 *                             into every stream
 *     mix(attn)  hc_norm -> down -> hc_lo -> up -> hc_mean == block input
 *     GDN block or full-attention block -> pure block output
 *     hc_combine(x, block, inject)
 *     mix(ffn)   as above
 *     MoE block -> pure block output
 *     hc_combine(x, block, inject)
 *   mix(output) -> final hidden
 *   head GEMV -> logits in vocabulary order
 *
 * What is deliberately simple here, because this is the correctness loop:
 * the small f32/bf16 matvecs (router, shared-expert gate, GDN alpha/beta,
 * hyper-connection inject rows, the output mixer's down projection) run on the
 * host from the steering mirror, and the routed-expert sum is accumulated on
 * the host.  Per token that is ~30M host MACs and ~80 KB of traffic per layer,
 * against ~2.4 GB of weights the codec kernels stream; it is not where the time
 * goes, and it keeps the first loop's bug surface tiny.
 */

#include "p36_lamq_forward.h"

#include <math.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "p36_gpu.h"
#include "p36_lamq_ref.h"

#define Q4_HIDDEN 2048u
#define Q4_HC 4u
#define Q4_HC_DIM (Q4_HC * Q4_HIDDEN)
#define Q4_PLE_HEADS 16u
#define Q4_PLE_DIM 128u
#define Q4_PLE_NGRAM 3u
#define Q4_PLE_DIL 3u
#define Q4_PLE_HIST (3u * Q4_PLE_DIL)

#define Q4_HEAD 16u
#define Q4_HEAD_DIM 256u
#define Q4_KV_HEAD 2u
#define Q4_VALUE_DIM 256u

#define Q4_CONV_DIM 8192u
#define Q4_INNER 4096u
#define Q4_DT_RANK 32u
#define Q4_STATE 128u
#define Q4_GROUP 16u
#define Q4_CONV 4u

#define Q4_EXPERT 256u
#define Q4_TOP_K 8u
#define Q4_FF_EXP 512u

#define Q4_EPS 1.0e-6f

typedef struct {
    const void *data;
    uint64_t bytes;
    uint32_t rows, cols;
    uint8_t dtype;
} host_w;

struct p36_lamq_session {
    p36_lamq_gpu *g;
    const p36_lamq *m;
    p36_lamq_config cfg;
    uint32_t kv_cap, n_layers, ple_layer;
    uint32_t hidden, hc_dim;

    /* residual and block scratch */
    p36_gpu_tensor *x, *xn, *li, *lo, *inj, *gate, *norm, *blk, *emb;
    /* GDN, per layer */
    p36_gpu_tensor *qkv, *zg, *beta, *alpha, *conv, *q, *k, *v, *gb, *proj;
    p36_gpu_tensor *gdn_conv[P36_LAMQ_MAX_LAYERS], *gdn_state[P36_LAMQ_MAX_LAYERS];
    /* The conv kernel is read out of a map as f32; the pack stores it as bf16. */
    float *conv_w[P36_LAMQ_MAX_LAYERS];
    /* [dt_bias(32) | -exp(A_log)(32)] f32: the gate kernel wants ssm_a in the
     * reference's convention (-exp(A_log)), not the raw log. */
    float *gates_w[P36_LAMQ_MAX_LAYERS];
    /* attention, per layer */
    p36_gpu_tensor *qg, *ak, *av, *aq, *aout, *scores;
    p36_gpu_tensor *k_cache[P36_LAMQ_MAX_LAYERS], *v_cache[P36_LAMQ_MAX_LAYERS];
    /* PLE */
    p36_gpu_tensor *ple_stage, *ple_gate, *ple_value, *ple_gated, *ple_seq, *ple_state;
    /* MoE */
    p36_gpu_tensor *gu_out, *dn_all, *hd, *mid;
    /* head */
    p36_gpu_tensor *logits;
    float *logits_host;
    float *hx, *hxn, *hgate;   /* host side of the stream tensors */
    float *hmoe, *he, *hmid;
    uint8_t *ple_raw;
    uint32_t ple_eos;
    /* Hash constants stay exact integers: multipliers reach ~2.4e13 and offsets
     * ~8e7, far past float's 24-bit mantissa. */
    int64_t ple_mult[Q4_PLE_NGRAM];
    int64_t ple_off[Q4_PLE_HEADS], ple_vocab[Q4_PLE_HEADS];

    uint32_t hist[Q4_PLE_NGRAM];
    bool hist_valid;
    p36_lamq_session_stats stats;
};

static bool fail(char *err, size_t errlen, const char *fmt, ...) {
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(err, errlen, fmt, ap);
    va_end(ap);
    return false;
}

static double now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1e3 + (double)ts.tv_nsec / 1e6;
}

static p36_gpu_tensor *alloc_f32(uint32_t n, const char *what) {
    p36_gpu_tensor *t = p36_gpu_tensor_alloc((uint64_t)n * 4u);
    if (!t) fprintf(stderr, "lamq: out of memory for %s (%u floats)\n", what, n);
    return t;
}

static float bf16_to_f32(uint16_t h) {
    uint32_t u = (uint32_t)h << 16;
    float f;
    memcpy(&f, &u, 4);
    return f;
}

/* A steering tensor the loop reads on the host. */
static bool host_weight(const p36_lamq_session *s, const char *key, host_w *w,
                        char *err, size_t errlen) {
    const p36_lamq_gpu_steer *st = p36_lamq_gpu_steer_find(s->g, key);
    if (!st) return fail(err, errlen, "steering %s is not resident", key);
    const p36_lamq_tensor *t = p36_lamq_steering_find(s->m, key);
    if (!t) return fail(err, errlen, "steering %s is not in the container", key);
    uint64_t map_bytes = 0;
    const uint8_t *map = p36_lamq_gpu_steer_map(s->g, &map_bytes);
    if (!map || st->offset + st->bytes > map_bytes)
        return fail(err, errlen, "%s outside the steering buffer", key);
    w->data = map + st->offset;
    w->bytes = st->bytes;
    /* A widened entry holds f32 bytes; reporting the pack's bf16 here made
     * host_matvec read every other half-word (router and output mixer). */
    w->dtype = st->f32 ? P36_LAMQ_DT_F32 : t->dtype;
    w->rows = t->ndim >= 1 ? t->shape[0] : 0;
    w->cols = t->ndim >= 2 ? t->shape[1] : 0;
    /* A 1-D weight is a single output row. */
    if (!w->cols) { w->cols = w->rows; w->rows = 1; }
    return true;
}

/* Byte offset of a steering tensor inside the mirror, for the kernels that take
 * (map, size, offset) and expect one map for several weights. */
static bool steer_view(const p36_lamq_session *s, const char *key, const uint8_t **map,
                       uint64_t *map_bytes, uint64_t *off, uint64_t *bytes, char *err,
                       size_t errlen) {
    const p36_lamq_gpu_steer *st = p36_lamq_gpu_steer_find(s->g, key);
    if (!st) return fail(err, errlen, "steering %s is not resident", key);
    *map = p36_lamq_gpu_steer_map(s->g, map_bytes);
    if (!*map || st->offset + st->bytes > *map_bytes)
        return fail(err, errlen, "%s outside the steering buffer", key);
    *off = st->offset;
    *bytes = st->bytes;
    return true;
}

/* y[rows] = W[rows][cols] @ x, reading W as f32 or bf16. */
static bool host_matvec(const host_w *w, const float *x, float *y, uint32_t rows,
                        uint32_t cols) {
    if (w->rows < rows || w->cols != cols) return false;
    if (w->dtype == P36_LAMQ_DT_F32) {
        const float *p = w->data;
        for (uint32_t o = 0; o < rows; o++) {
            const float *row = p + (size_t)o * cols;
            double acc = 0.0;
            for (uint32_t i = 0; i < cols; i++) acc += (double)row[i] * x[i];
            y[o] = (float)acc;
        }
        return true;
    }
    if (w->dtype == P36_LAMQ_DT_BF16) {
        const uint16_t *p = w->data;
        for (uint32_t o = 0; o < rows; o++) {
            const uint16_t *row = p + (size_t)o * cols;
            double acc = 0.0;
            for (uint32_t i = 0; i < cols; i++) acc += (double)bf16_to_f32(row[i]) * x[i];
            y[o] = (float)acc;
        }
        return true;
    }
    return false;
}

/* Per-stage timers wait for the GPU so each bucket covers its own work.
 * Every wait is a submit + fence round trip (about 0.5-0.8 ms), so the
 * default run skips them and reports the real decode rate; the stage split
 * is only meaningful with P36_LAMQ_STAGE_SYNC set. */
static void stage_sync(void) {
    static int on = -1;
    if (on < 0) on = getenv("P36_LAMQ_STAGE_SYNC") != NULL;
    if (on) p36_gpu_synchronize();
}

/* ---- trap 4 ------------------------------------------------------------ */
static void stage_report(p36_lamq_session *s, uint32_t slot, const char *tag,
                         const p36_gpu_tensor *t, uint32_t n) {
    float *buf = malloc((size_t)n * 4u);
    if (!buf) return;
    if (!p36_gpu_tensor_read(t, 0, buf, (uint64_t)n * 4u)) {
        free(buf);
        return;
    }
    double sum = 0.0;
    float amin = buf[0], amax = buf[0];
    uint32_t bad = 0;
    for (uint32_t i = 0; i < n; i++) {
        const float v = buf[i];
        if (!isfinite(v)) bad++;
        else {
            sum += (double)v * v;
            if (v < amin) amin = v;
            if (v > amax) amax = v;
        }
    }
    const float amaxabs = fmaxf(fabsf(amin), fabsf(amax));
    if (amaxabs > s->stats.stage_absmax[slot]) s->stats.stage_absmax[slot] = amaxabs;
    s->stats.stage_bad[slot] += bad;
    printf("    %-22s n=%-5u rms %10.4f  min %10.4f  max %10.4f  nonfinite %u%s\n", tag, n,
           n ? sqrt(sum / (double)n) : 0.0, amin, amax, bad, bad ? "  <-- BAD" : "");
    free(buf);
}

static void stage_tensor(p36_lamq_session *s, uint32_t slot, const char *tag,
                         const p36_gpu_tensor *t, uint32_t n, bool trace) {
    s->stats.stage_ms[slot] += 0.0; /* timing is added by the caller */
    if (trace) stage_report(s, slot, tag, t, n);
}

/* ---- GDN alpha/beta from the steering mirror --------------------------- */
static bool gdn_alphas(p36_lamq_session *s, uint32_t layer, const float *xnorm,
                       char *err, size_t errlen) {
    char key[512];
    host_w w;
    float beta[Q4_DT_RANK], alpha[Q4_DT_RANK];
    snprintf(key, sizeof(key), "model.language_model.layers.%u.linear_attn.in_proj_b.weight", layer);
    if (!host_weight(s, key, &w, err, errlen)) return false;
    if (!host_matvec(&w, xnorm, beta, Q4_DT_RANK, Q4_HIDDEN))
        return fail(err, errlen, "L%02u in_proj_b shape %ux%u", layer, w.rows, w.cols);
    snprintf(key, sizeof(key), "model.language_model.layers.%u.linear_attn.in_proj_a.weight", layer);
    if (!host_weight(s, key, &w, err, errlen)) return false;
    if (!host_matvec(&w, xnorm, alpha, Q4_DT_RANK, Q4_HIDDEN))
        return fail(err, errlen, "L%02u in_proj_a shape %ux%u", layer, w.rows, w.cols);
    return p36_gpu_tensor_write(s->beta, 0, beta, sizeof(beta)) &&
           p36_gpu_tensor_write(s->alpha, 0, alpha, sizeof(alpha));
}

/* ---- hyper-connection mix --------------------------------------------- */
/* rt->norm = hc_mean(hc_norm(x), up(hc_lo(down(hc_norm(x))))) exactly as
 * p36_qwen4_mix_vulkan composes it, with `inject` when the graph's down has the
 * 4 extra rows (every layer, but not the output mixer). */
static bool hc_mix(p36_lamq_session *s, uint32_t layer, const char *norm_key,
                   const char *down_op, const char *up_op, bool inject,
                   char *err, size_t errlen) {
    host_w w;
    if (!host_weight(s, norm_key, &w, err, errlen)) return false;
    if (!p36_gpu_qwen4_hc_norm_tensor(s->xn, s->x, w.data, w.bytes, 0, 1, Q4_EPS))
        return fail(err, errlen, "%s: hc_norm failed", norm_key);

    /* Down: 256 packed rows from the container, 4 more from steering. */
    const uint32_t ld = inject ? 260u : 256u;
    p36_gpu_tensor *li_hi = p36_gpu_tensor_view(s->li, 0, 256u * 4u);
    if (!li_hi) return fail(err, errlen, "li view");
    const int pr = p36_lamq_gpu_apply_op(s->g, layer, down_op, s->xn, li_hi);
    if (li_hi) p36_gpu_tensor_free(li_hi);
    if (pr != 1) return fail(err, errlen, "%s: apply_op -> %d", down_op, pr);

    if (inject) {
        char key[512];
        const uint8_t *map;
        uint64_t map_bytes, off, bytes;
        snprintf(key, sizeof(key),
                 "model.language_model.layers.%u.%s.block_inject_weight.weight", layer,
                 strstr(norm_key, "mlp_hyper") ? "mlp_hyper_connection" : "attn_hyper_connection");
        if (!host_weight(s, key, &w, err, errlen)) return false;
        if (w.cols != Q4_HC_DIM || w.rows < Q4_HC)
            return fail(err, errlen, "L%02u inject is %ux%u, expected >=4x%u", layer, w.rows,
                        w.cols, Q4_HC_DIM);
        if (!steer_view(s, key, &map, &map_bytes, &off, &bytes, err, errlen)) return false;
        /* Rows 256..259 of li: the 4 inject rows run on the GPU, no host round trip. */
        p36_gpu_tensor *li_inj = p36_gpu_tensor_view(s->li, 256u * 4u, Q4_HC * 4u);
        if (!li_inj) return fail(err, errlen, "li inject view");
        const int mr = w.dtype == P36_LAMQ_DT_F32
            ? p36_gpu_matmul_f32_tensor(li_inj, map, map_bytes, off, Q4_HC_DIM, Q4_HC, s->xn, 1)
            : p36_gpu_matmul_bf16_scaled_tensor(li_inj, map, map_bytes, off, Q4_HC_DIM, Q4_HC,
                                                s->xn, 1, 1.0f);
        p36_gpu_tensor_free(li_inj);
        if (!mr) return fail(err, errlen, "L%02u inject matmul failed", layer);
    }

    if (!p36_gpu_qwen4_hc_lo_tensor(s->lo, inject ? s->inj : NULL, s->li, ld, 1))
        return fail(err, errlen, "L%02u hc_lo(ld=%u) failed", layer, ld);
    if (inject && getenv("P36_LAMQ_INJ_DEBUG")) {
        float iv[Q4_HC];
        if (p36_gpu_tensor_read(s->inj, 0, iv, sizeof(iv))) {
            printf("    inj L%02u:", layer);
            for (uint32_t j = 0; j < Q4_HC; j++) printf(" %8.3f(w %.3f)", iv[j], 2.0f / (1.0f + expf(-iv[j])));
            printf("\n");
        }
    }
    const int ur = p36_lamq_gpu_apply_op(s->g, layer, up_op, s->lo, s->gate);
    if (ur != 1) return fail(err, errlen, "%s: apply_op -> %d", up_op, ur);
    if (!p36_gpu_qwen4_hc_mean_tensor(s->norm, s->xn, s->gate, 1))
        return fail(err, errlen, "L%02u hc_mean failed", layer);
    return true;
}

/* ---- GDN (gated delta net) block -------------------------------------- */
static bool gdn_block(p36_lamq_session *s, uint32_t layer, bool trace, char *err,
                      size_t errlen) {
    float xnorm[Q4_HIDDEN];
    if (!p36_gpu_tensor_read(s->norm, 0, xnorm, sizeof(xnorm)))
        return fail(err, errlen, "L%02u norm read", layer);

    int rc = p36_lamq_gpu_apply_op(s->g, layer, "qkv", s->norm, s->qkv);
    if (rc != 1) return fail(err, errlen, "L%02u qkv -> %d", layer, rc);
    rc = p36_lamq_gpu_apply_op(s->g, layer, "z", s->norm, s->zg);
    if (rc != 1) return fail(err, errlen, "L%02u z -> %d", layer, rc);
    if (!gdn_alphas(s, layer, xnorm, err, errlen)) return false;
    stage_tensor(s, P36_LAMQ_STAGE_GDN, "gdn projections", s->qkv, Q4_CONV_DIM, trace);

    host_w w;
    char key[512];
    if (!s->conv_w[layer])
        return fail(err, errlen, "L%02u conv kernel was not staged", layer);
    if (!p36_gpu_recurrent_conv_silu_tensor(s->gdn_conv[layer], s->qkv, s->conv,
                                            s->conv_w[layer],
                                            (uint64_t)Q4_CONV_DIM * Q4_CONV * 4u, 0,
                                            Q4_CONV_DIM, Q4_CONV, 1))
        return fail(err, errlen, "L%02u conv_silu failed", layer);
    if (!s->gates_w[layer]) return fail(err, errlen, "L%02u gates were not staged", layer);
    if (!p36_gpu_delta_net_gates_tensor(s->gb, s->alpha, s->beta, s->gates_w[layer],
                                        (uint64_t)2u * Q4_DT_RANK * 4u, 0,
                                        (uint64_t)Q4_DT_RANK * 4u, Q4_DT_RANK, 1))
        return fail(err, errlen, "L%02u delta gates failed", layer);
    if (!p36_gpu_delta_qkv_l2_norm_interleaved_tensor(s->q, s->k, s->v, s->conv, Q4_DT_RANK, Q4_GROUP,
                                          Q4_STATE, Q4_CONV_DIM, 1, Q4_EPS))
        return fail(err, errlen, "L%02u delta qkv norm failed", layer);
    if (!p36_gpu_delta_net_decode_tensor(s->gdn_state[layer], s->q, s->k, s->v, s->gb,
                                         s->proj, Q4_DT_RANK, Q4_STATE, 1))
        return fail(err, errlen, "L%02u delta decode failed", layer);
    stage_tensor(s, P36_LAMQ_STAGE_GDN, "gdn delta", s->proj, Q4_INNER, trace);

    snprintf(key, sizeof(key), "model.language_model.layers.%u.linear_attn.norm.weight", layer);
    if (!host_weight(s, key, &w, err, errlen)) return false;
    if (!p36_gpu_rms_norm_weight_rows_tensor(s->proj, s->proj, w.data, w.bytes, 0, Q4_STATE,
                                             Q4_DT_RANK, Q4_EPS))
        return fail(err, errlen, "L%02u ssm norm failed", layer);
    if (!p36_gpu_qwen4_sigmoid_mul_tensor(s->proj, s->proj, s->zg, Q4_INNER))
        return fail(err, errlen, "L%02u gdn gate failed", layer);
    rc = p36_lamq_gpu_apply_op(s->g, layer, "ssm_out", s->proj, s->blk);
    if (rc != 1) return fail(err, errlen, "L%02u ssm_out -> %d", layer, rc);
    stage_tensor(s, P36_LAMQ_STAGE_GDN, "gdn out", s->blk, Q4_HIDDEN, trace);
    return true;
}

/* ---- full attention block --------------------------------------------- */
static bool attn_block(p36_lamq_session *s, uint32_t layer, uint32_t pos, bool trace,
                       char *err, size_t errlen) {
    host_w w;
    char key[512];
    int rc = p36_lamq_gpu_apply_op(s->g, layer, "attn_q", s->norm, s->qg);
    if (rc != 1) return fail(err, errlen, "L%02u attn_q -> %d", layer, rc);
    rc = p36_lamq_gpu_apply_op(s->g, layer, "attn_k", s->norm, s->ak);
    if (rc != 1) return fail(err, errlen, "L%02u attn_k -> %d", layer, rc);
    rc = p36_lamq_gpu_apply_op(s->g, layer, "attn_v", s->norm, s->av);
    if (rc != 1) return fail(err, errlen, "L%02u attn_v -> %d", layer, rc);

    /* q rows are [head][2*head_dim]: the second half is the output gate. */
    snprintf(key, sizeof(key), "model.language_model.layers.%u.self_attn.q_norm.weight", layer);
    if (!host_weight(s, key, &w, err, errlen)) return false;
    if (!p36_gpu_rms_norm_rope_qwen_rows_tensor(s->aq, s->qg, w.data, w.bytes, 0,
                                                Q4_HEAD_DIM * 2u, Q4_HEAD, pos, 1, Q4_EPS))
        return fail(err, errlen, "L%02u q norm+rope failed", layer);
    snprintf(key, sizeof(key), "model.language_model.layers.%u.self_attn.k_norm.weight", layer);
    if (!host_weight(s, key, &w, err, errlen)) return false;
    if (!p36_gpu_rms_norm_rope_qwen_rows_tensor(s->ak, s->ak, w.data, w.bytes, 0, Q4_HEAD_DIM,
                                                Q4_KV_HEAD, pos, 1, Q4_EPS))
        return fail(err, errlen, "L%02u k norm+rope failed", layer);
    if (!p36_gpu_attn_kv_store_tensor(s->k_cache[layer], s->v_cache[layer], s->ak, s->av, pos, 1,
                                      s->kv_cap, Q4_KV_HEAD * Q4_HEAD_DIM,
                                      Q4_KV_HEAD * Q4_VALUE_DIM, 0, 0,
                                      Q4_KV_HEAD * Q4_HEAD_DIM * 2u,
                                      Q4_KV_HEAD * Q4_VALUE_DIM * 2u))
        return fail(err, errlen, "L%02u kv store failed", layer);
    if (!p36_gpu_attn_decode_tensor(s->aout, s->aq, s->qg, s->k_cache[layer], s->v_cache[layer],
                                    s->scores, NULL, 0, 0, false, pos, 1, Q4_HEAD, Q4_KV_HEAD,
                                    Q4_HEAD_DIM, 0, 0, Q4_KV_HEAD * Q4_HEAD_DIM * 2u,
                                    Q4_KV_HEAD * Q4_VALUE_DIM * 2u))
        return fail(err, errlen, "L%02u attn decode failed", layer);
    stage_tensor(s, P36_LAMQ_STAGE_ATTN, "attn out", s->aout, Q4_INNER, trace);
    rc = p36_lamq_gpu_apply_op(s->g, layer, "attn_out", s->aout, s->blk);
    if (rc != 1) return fail(err, errlen, "L%02u attn_out -> %d", layer, rc);
    stage_tensor(s, P36_LAMQ_STAGE_ATTN, "attn proj", s->blk, Q4_HIDDEN, trace);
    return true;
}

/* ---- PLE (layer 1): n-gram rows, key/value, gate + dilated conv -------- */
static bool ple_block(p36_lamq_session *s, uint32_t layer, bool trace, char *err,
                      size_t errlen) {
    /* 2- and 3-gram rows ending at the current token; a missing or EOS
     * predecessor, and everything older, reads as the EOS id. */
    uint64_t ctx[Q4_PLE_NGRAM];
    bool cut = false;
    ctx[0] = s->hist[0];
    for (uint32_t k = 1; k < Q4_PLE_NGRAM; k++) {
        const bool have = s->hist_valid && s->hist[k] != UINT32_MAX;
        const uint32_t id = have ? s->hist[k] : s->ple_eos;
        cut = cut || !have || id == s->ple_eos;
        ctx[k] = cut ? s->ple_eos : id;
    }
    const uint32_t per_gram = Q4_PLE_HEADS / (Q4_PLE_NGRAM - 1u);
    float emb[(Q4_PLE_HEADS) * (Q4_PLE_DIM)];
    for (uint32_t n = 2; n <= Q4_PLE_NGRAM; n++) {
        /* Signed 64-bit like the reference (torch/numpy int64): the XOR can go
         * negative, and the modulo must then land in [0, vocab), not wrap as
         * unsigned. Multiply and XOR wrap the same in both views. */
        uint64_t hm = ctx[0] * (uint64_t)s->ple_mult[0];
        for (uint32_t j = 1; j < n; j++)
            hm ^= ctx[j] * (uint64_t)s->ple_mult[j];
        const int64_t mixed = (int64_t)hm;
        for (uint32_t gg = 0; gg < per_gram; gg++) {
            const uint32_t h = (n - 2u) * per_gram + gg;
            int64_t r = mixed % (int64_t)s->ple_vocab[h];
            if (r < 0) r += (int64_t)s->ple_vocab[h];
            const uint64_t row = (uint64_t)r + (uint64_t)s->ple_off[h];
            /* pread from NVMe + decode + rotate: the 6.25 GiB table for one
             * token's 16 rows. */
            if (!p36_lamq_ref_ple_row(s->m, row, s->ple_raw, 1u << 16,
                                      emb + h * Q4_PLE_DIM))
                return fail(err, errlen, "PLE row %llu did not decode",
                            (unsigned long long)row);
        }
    }
    if (!p36_gpu_tensor_write(s->ple_stage, 0, emb, sizeof(emb)))
        return fail(err, errlen, "PLE stage write");
    stage_tensor(s, P36_LAMQ_STAGE_PLE, "ple embedding", s->ple_stage, Q4_PLE_HEADS * Q4_PLE_DIM,
                 trace);

    int rc = p36_lamq_gpu_apply_op(s->g, layer, "ple_key", s->ple_stage, s->ple_gate);
    if (rc != 1) return fail(err, errlen, "L%02u ple_key -> %d", layer, rc);
    rc = p36_lamq_gpu_apply_op(s->g, layer, "ple_value", s->ple_stage, s->ple_value);
    if (rc != 1) return fail(err, errlen, "L%02u ple_value -> %d", layer, rc);

    const uint8_t *map = NULL;
    uint64_t map_bytes = 0, nk_off = 0, nk_bytes = 0, nq_off = 0, nq_bytes = 0, nc_off = 0,
             nc_bytes = 0, cw_off = 0, cw_bytes = 0;
    char key[512];
    snprintf(key, sizeof(key), "model.language_model.layers.%u.ple.norm_key.weight", layer);
    if (!steer_view(s, key, &map, &map_bytes, &nk_off, &nk_bytes, err, errlen)) return false;
    snprintf(key, sizeof(key), "model.language_model.layers.%u.ple.norm_query.weight", layer);
    if (!steer_view(s, key, &map, &map_bytes, &nq_off, &nq_bytes, err, errlen)) return false;
    snprintf(key, sizeof(key), "model.language_model.layers.%u.ple.norm_conv.weight", layer);
    if (!steer_view(s, key, &map, &map_bytes, &nc_off, &nc_bytes, err, errlen)) return false;
    snprintf(key, sizeof(key), "model.language_model.layers.%u.ple.conv1d.weight", layer);
    if (!steer_view(s, key, &map, &map_bytes, &cw_off, &cw_bytes, err, errlen)) return false;
    if (!p36_gpu_qwen4_ple_tensor(s->x, s->ple_gate, s->ple_value, s->ple_gated, s->ple_seq,
                                  s->ple_state, map, map_bytes, nk_off, nq_off, nc_off, cw_off,
                                  1, Q4_EPS))
        return fail(err, errlen, "L%02u ple gate/conv failed", layer);
    stage_tensor(s, P36_LAMQ_STAGE_PLE, "residual streams", s->x, Q4_HC_DIM, trace);
    return true;
}

/* ---- MoE block -------------------------------------------------------- */
/* y[rows] = W @ x for a steering matrix, on the GPU; y is a view the caller owns. */
static bool steer_matvec(const p36_lamq_session *s, const char *key, p36_gpu_tensor *y,
                         const p36_gpu_tensor *x, uint32_t rows, uint32_t cols, char *err,
                         size_t errlen) {
    host_w w;
    if (!host_weight(s, key, &w, err, errlen)) return false;
    if (w.rows < rows || w.cols != cols) return fail(err, errlen, "%s is %ux%u", key, w.rows, w.cols);
    const uint8_t *map;
    uint64_t map_bytes, off, bytes;
    if (!steer_view(s, key, &map, &map_bytes, &off, &bytes, err, errlen)) return false;
    const int ok = w.dtype == P36_LAMQ_DT_F32
        ? p36_gpu_matmul_f32_tensor(y, map, map_bytes, off, cols, rows, x, 1)
        : p36_gpu_matmul_bf16_scaled_tensor(y, map, map_bytes, off, cols, rows, x, 1, 1.0f);
    return ok || fail(err, errlen, "%s matmul failed", key);
}

static bool moe_block(p36_lamq_session *s, uint32_t layer, bool trace, char *err,
                      size_t errlen) {
    char key[512];
    /* Layout of dn_all: slots 0..7 are the routed down projections, slot 8 is
     * the shared expert's (ungated). hd holds the 256 router logits then the
     * shared gate scalar; the one readback of hd is the only sync before the
     * expert loop. */
    p36_gpu_tensor *shared_slot = p36_gpu_tensor_view(s->dn_all, Q4_TOP_K * Q4_HIDDEN * 4u,
                                                      Q4_HIDDEN * 4u);
    p36_gpu_tensor *router_v = p36_gpu_tensor_view(s->hd, 0, Q4_EXPERT * 4u);
    p36_gpu_tensor *sgate_v = p36_gpu_tensor_view(s->hd, Q4_EXPERT * 4u, 4u);
    if (!shared_slot || !router_v || !sgate_v) {
        p36_gpu_tensor_free(shared_slot);
        p36_gpu_tensor_free(router_v);
        p36_gpu_tensor_free(sgate_v);
        return fail(err, errlen, "L%02u moe view failed", layer);
    }
    int rc = p36_lamq_gpu_apply_op(s->g, layer, "shared_gate", s->norm, s->gate);
    if (rc != 1) return fail(err, errlen, "L%02u shared_gate -> %d", layer, rc);
    rc = p36_lamq_gpu_apply_op(s->g, layer, "shared_up", s->norm, s->mid);
    if (rc != 1) return fail(err, errlen, "L%02u shared_up -> %d", layer, rc);
    snprintf(key, sizeof(key), "model.language_model.layers.%u.mlp.gate.weight", layer);
    bool ok = steer_matvec(s, key, router_v, s->norm, Q4_EXPERT, Q4_HIDDEN, err, errlen);
    snprintf(key, sizeof(key), "model.language_model.layers.%u.mlp.shared_expert_gate.weight",
             layer);
    ok = ok && steer_matvec(s, key, sgate_v, s->norm, 1, Q4_HIDDEN, err, errlen);
    /* swiglu writes silu(gate) * up in place-of-gate; keep the two halves. */
    ok = ok && p36_gpu_swiglu_tensor(s->gate, s->gate, s->mid, Q4_FF_EXP, 0.0f, 1.0f);
    rc = ok ? p36_lamq_gpu_apply_op(s->g, layer, "shared_down", s->gate, shared_slot) : 0;
    if (!ok || rc != 1) {
        p36_gpu_tensor_free(shared_slot);
        p36_gpu_tensor_free(router_v);
        p36_gpu_tensor_free(sgate_v);
        return fail(err, errlen, "L%02u shared expert/router dispatch failed", layer);
    }
    p36_gpu_tensor_free(router_v);
    p36_gpu_tensor_free(sgate_v);
    p36_gpu_tensor_free(shared_slot);

    float hd[Q4_EXPERT + 1];
    if (!p36_gpu_tensor_read(s->hd, 0, hd, sizeof(hd)))
        return fail(err, errlen, "L%02u router read", layer);
    const float scalar = hd[Q4_EXPERT];
    float probs[Q4_EXPERT];
    memcpy(probs, hd, sizeof(probs));
    {
        float pmax = probs[0];
        for (uint32_t e = 1; e < Q4_EXPERT; e++) if (probs[e] > pmax) pmax = probs[e];
        double psum = 0.0;
        for (uint32_t e = 0; e < Q4_EXPERT; e++) {
            probs[e] = expf(probs[e] - pmax);
            psum += probs[e];
        }
        for (uint32_t e = 0; e < Q4_EXPERT; e++) probs[e] = (float)(probs[e] / psum);
    }
    uint32_t sel[Q4_TOP_K];
    float wts[Q4_TOP_K];
    {
        float pick[Q4_EXPERT];
        memcpy(pick, probs, sizeof(pick));
        double wsum = 0.0;
        for (uint32_t k = 0; k < Q4_TOP_K; k++) {
            uint32_t best = 0;
            for (uint32_t e = 1; e < Q4_EXPERT; e++) if (pick[e] > pick[best]) best = e;
            sel[k] = best;
            wts[k] = pick[best];
            wsum += wts[k];
            pick[best] = -1.0f;
        }
        /* norm_topk_prob: the reference divides by the selected sum. */
        if (s->cfg.norm_topk_prob && wsum > 0.0)
            for (uint32_t k = 0; k < Q4_TOP_K; k++) wts[k] = (float)(wts[k] / wsum);
    }
    if (trace) {
        printf("    %-22s", "moe router");
        for (uint32_t k = 0; k < Q4_TOP_K; k++) printf(" %u:%.4f", sel[k], wts[k]);
        printf("\n");
    }

    /* Routed experts stay on the GPU: silu(gate)*up into mid, and each down
     * projection lands in its own slot of dn_all. clamp 0 and weight 1 make
     * swiglu plain silu(g)*u. */
    float dn_all[(Q4_TOP_K + 1) * Q4_HIDDEN];
    for (uint32_t k = 0; k < Q4_TOP_K; k++) {
        const int g1 = p36_lamq_gpu_apply_expert(s->g, layer, sel[k], 0, s->norm, s->gu_out);
        if (g1 != 1) return fail(err, errlen, "L%02u expert %u gu -> %d", layer, sel[k], g1);
        p36_gpu_tensor *gate_v = p36_gpu_tensor_view(s->gu_out, 0, Q4_FF_EXP * 4u);
        p36_gpu_tensor *up_v = p36_gpu_tensor_view(s->gu_out, Q4_FF_EXP * 4u, Q4_FF_EXP * 4u);
        p36_gpu_tensor *slot = p36_gpu_tensor_view(s->dn_all, k * Q4_HIDDEN * 4u, Q4_HIDDEN * 4u);
        int sok = gate_v && up_v && slot &&
                  p36_gpu_swiglu_tensor(s->mid, gate_v, up_v, Q4_FF_EXP, 0.0f, 1.0f);
        p36_gpu_tensor_free(gate_v);
        p36_gpu_tensor_free(up_v);
        if (!sok) {
            p36_gpu_tensor_free(slot);
            return fail(err, errlen, "L%02u expert %u swiglu failed", layer, sel[k]);
        }
        const int d1 = p36_lamq_gpu_apply_expert(s->g, layer, sel[k], 1, s->mid, slot);
        p36_gpu_tensor_free(slot);
        if (d1 != 1) return fail(err, errlen, "L%02u expert %u dn -> %d", layer, sel[k], d1);
    }
    if (!p36_gpu_tensor_read(s->dn_all, 0, dn_all, sizeof(dn_all)))
        return fail(err, errlen, "L%02u expert dn read", layer);

    /* Same order as before: shared first, scaled by its gate, then the routed
     * experts in top-k order. */
    const float sg = 1.0f / (1.0f + expf(-scalar));
    for (uint32_t i = 0; i < Q4_HIDDEN; i++)
        s->hmoe[i] = sg * dn_all[Q4_TOP_K * Q4_HIDDEN + i];
    for (uint32_t k = 0; k < Q4_TOP_K; k++)
        for (uint32_t i = 0; i < Q4_HIDDEN; i++)
            s->hmoe[i] += wts[k] * dn_all[k * Q4_HIDDEN + i];
    if (!p36_gpu_tensor_write(s->blk, 0, s->hmoe, (uint64_t)Q4_HIDDEN * 4u))
        return fail(err, errlen, "L%02u moe write", layer);
    stage_tensor(s, P36_LAMQ_STAGE_MOE, "moe out", s->blk, Q4_HIDDEN, trace);
    return true;
}

/* The output mixer is the final norm: same hc_norm -> down -> hc_lo -> up ->
 * hc_mean composition, but its down/up live in steering as bf16 (256 rows, no
 * inject) instead of in the packed layer image. */
static bool hc_mix_output(p36_lamq_session *s, char *err, size_t errlen) {
    host_w norm_w, down, up;
    if (!host_weight(s, "model.language_model.hyper_connection_mixer.hc_norm.weight", &norm_w,
                     err, errlen)) return false;
    if (!host_weight(s, "model.language_model.hyper_connection_mixer.input_mix_weight_down.weight",
                     &down, err, errlen)) return false;
    if (!host_weight(s, "model.language_model.hyper_connection_mixer.input_mix_weight_up.weight",
                     &up, err, errlen)) return false;
    if (!p36_gpu_qwen4_hc_norm_tensor(s->xn, s->x, norm_w.data, norm_w.bytes, 0, 1, Q4_EPS))
        return fail(err, errlen, "output hc_norm failed");
    float xn[Q4_HC_DIM], li[256], lo[256], gt[Q4_HC_DIM];
    if (!p36_gpu_tensor_read(s->xn, 0, xn, sizeof(xn))) return fail(err, errlen, "xn read");
    if (!host_matvec(&down, xn, li, 256, Q4_HC_DIM))
        return fail(err, errlen, "output mixer down shape %ux%u", down.rows, down.cols);
    if (!p36_gpu_tensor_write(s->li, 0, li, sizeof(li))) return fail(err, errlen, "li write");
    if (!p36_gpu_qwen4_hc_lo_tensor(s->lo, NULL, s->li, 256, 1))
        return fail(err, errlen, "output hc_lo failed");
    if (!p36_gpu_tensor_read(s->lo, 0, lo, sizeof(lo))) return fail(err, errlen, "lo read");
    if (!host_matvec(&up, lo, gt, Q4_HC_DIM, 256))
        return fail(err, errlen, "output mixer up shape %ux%u", up.rows, up.cols);
    if (!p36_gpu_tensor_write(s->gate, 0, gt, sizeof(gt))) return fail(err, errlen, "gate write");
    if (!p36_gpu_qwen4_hc_mean_tensor(s->norm, s->xn, s->gate, 1))
        return fail(err, errlen, "output hc_mean failed");
    return true;
}

/* ---- entry points ----------------------------------------------------- */

static bool load_ple_params(p36_lamq_session *s, char *err, size_t errlen) {
    const char *keys[3] = {
        "model.language_model.layers.%u.ple.ple_embedding.layer_multipliers",
        "model.language_model.layers.%u.ple.ple_embedding.ngram_heads_offsets",
        "model.language_model.layers.%u.ple.ple_embedding.ngram_heads_vocab_sizes",
    };
    char key[512];
    int64_t *dst[3] = { s->ple_mult, s->ple_off, s->ple_vocab };
    const uint32_t want[3] = { Q4_PLE_NGRAM, Q4_PLE_HEADS, Q4_PLE_HEADS };
    for (int i = 0; i < 3; i++) {
        snprintf(key, sizeof(key), keys[i], (unsigned)s->ple_layer);
        const p36_lamq_gpu_steer *st = p36_lamq_gpu_steer_find(s->g, key);
        if (!st) return fail(err, errlen, "PLE parameter %s is not resident", key);
        const p36_lamq_tensor *t = p36_lamq_steering_find(s->m, key);
        if (!t) return fail(err, errlen, "PLE parameter %s is not in the container", key);
        if (t->nbytes < (uint64_t)want[i] * p36_lamq_dtype_size(t->dtype))
            return fail(err, errlen, "%s holds %llu bytes, need %u %s values", key,
                        (unsigned long long)t->nbytes, want[i], p36_lamq_dtype_name(t->dtype));
        uint64_t map_bytes = 0;
        const uint8_t *map = p36_lamq_gpu_steer_map(s->g, &map_bytes);
        if (!map || st->offset + st->bytes > map_bytes)
            return fail(err, errlen, "%s outside the steering buffer", key);
        /* The packer stores these as i64 (the hash constants are integers). */
        if (t->dtype == P36_LAMQ_DT_I64) {
            const int64_t *v = (const int64_t *)(map + st->offset);
            for (uint32_t j = 0; j < want[i]; j++) dst[i][j] = v[j];
        } else if (t->dtype == P36_LAMQ_DT_F32) {
            const float *f = (const float *)(map + st->offset);
            for (uint32_t j = 0; j < want[i]; j++) dst[i][j] = (int64_t)llroundf(f[j]);
        } else if (t->dtype == P36_LAMQ_DT_BF16) {
            const uint16_t *h = (const uint16_t *)(map + st->offset);
            for (uint32_t j = 0; j < want[i]; j++) dst[i][j] = (int64_t)llroundf(bf16_to_f32(h[j]));
        } else {
            return fail(err, errlen, "%s is %s", key, p36_lamq_dtype_name(t->dtype));
        }
    }
    return true;
}

bool p36_lamq_session_open(p36_lamq_session **out, p36_lamq_gpu *g, uint32_t kv_cap,
                           char *err, size_t errlen) {
    *out = NULL;
    if (!g || !g->m) return fail(err, errlen, "no resident container");
    p36_lamq_session *s = calloc(1, sizeof(*s));
    if (!s) return fail(err, errlen, "out of memory");
    s->g = g;
    s->m = g->m;
    s->n_layers = g->n_layers;
    s->kv_cap = kv_cap ? kv_cap : 64u;
    s->hidden = Q4_HIDDEN;
    s->hc_dim = Q4_HC_DIM;
    if (!p36_lamq_config_load(&s->cfg, g->m->dir, err, errlen)) {
        free(s);
        return false;
    }
    const int32_t ple = p36_lamq_ple_layer(g->m);
    s->ple_layer = ple < 0 ? UINT32_MAX : (uint32_t)ple;
    s->ple_eos = s->cfg.eos_token_id;
    s->hist[0] = s->hist[1] = s->hist[2] = UINT32_MAX;

    bool ok = true;
    s->x = alloc_f32(Q4_HC_DIM, "x");
    s->xn = alloc_f32(Q4_HC_DIM, "xn");
    s->gate = alloc_f32(Q4_HC_DIM, "gate");
    s->li = alloc_f32(260, "li");
    s->lo = alloc_f32(256, "lo");
    s->inj = alloc_f32(Q4_HC, "inj");
    s->norm = alloc_f32(Q4_HIDDEN, "norm");
    s->blk = alloc_f32(Q4_HIDDEN, "blk");
    s->emb = alloc_f32(Q4_HIDDEN, "emb");
    s->qkv = alloc_f32(Q4_CONV_DIM, "qkv");
    s->zg = alloc_f32(Q4_INNER, "z");
    s->beta = alloc_f32(Q4_DT_RANK, "beta");
    s->alpha = alloc_f32(Q4_DT_RANK, "alpha");
    s->conv = alloc_f32(Q4_CONV_DIM, "conv");
    /* q/k/v are all indexed [n_heads][state_dim] with n_heads = the value-head
     * count: the kernel groups them internally (conv holds the 2*16-head
     * q/k split, the tensors hold the per-head rows). */
    s->q = alloc_f32(Q4_INNER, "q");
    s->k = alloc_f32(Q4_INNER, "k");
    s->v = alloc_f32(Q4_INNER, "v");
    s->gb = alloc_f32(2u * Q4_DT_RANK, "gb");
    s->proj = alloc_f32(Q4_INNER, "proj");
    s->qg = alloc_f32(Q4_HEAD * Q4_HEAD_DIM * 2u, "qg");
    s->ak = alloc_f32(Q4_KV_HEAD * Q4_HEAD_DIM, "attn_k");
    s->av = alloc_f32(Q4_KV_HEAD * Q4_VALUE_DIM, "attn_v");
    s->aq = alloc_f32(Q4_HEAD * Q4_HEAD_DIM, "attn_q");
    s->aout = alloc_f32(Q4_HEAD * Q4_VALUE_DIM, "attn_out");
    s->scores = alloc_f32(Q4_HEAD * s->kv_cap, "scores");
    s->ple_stage = alloc_f32(Q4_PLE_HEADS * Q4_PLE_DIM, "ple_stage");
    s->ple_gate = alloc_f32(Q4_HC_DIM, "ple_gate");
    s->ple_value = alloc_f32(Q4_HIDDEN, "ple_value");
    s->ple_gated = alloc_f32(Q4_HC_DIM, "ple_gated");
    s->ple_seq = alloc_f32((Q4_PLE_HIST + 1u) * Q4_HC_DIM, "ple_seq");
    s->ple_state = alloc_f32(Q4_PLE_HIST * Q4_HC_DIM, "ple_state");
    s->gu_out = alloc_f32(2u * Q4_FF_EXP, "gu_out");
    s->dn_all = alloc_f32((Q4_TOP_K + 1) * Q4_HIDDEN, "dn_all");
    s->hd = alloc_f32(Q4_EXPERT + 1, "hd");
    s->mid = alloc_f32(Q4_FF_EXP, "mid");
    s->logits = alloc_f32(s->m->vocab_size, "logits");
    for (uint32_t i = 0; i < s->n_layers && ok; i++) {
        if (s->m->layer_type[i] == 1) {
            s->k_cache[i] = p36_gpu_tensor_alloc((uint64_t)s->kv_cap * Q4_KV_HEAD * Q4_HEAD_DIM * 2u);
            s->v_cache[i] = p36_gpu_tensor_alloc((uint64_t)s->kv_cap * Q4_KV_HEAD * Q4_VALUE_DIM * 2u);
            ok = s->k_cache[i] && s->v_cache[i];
        } else {
            s->gdn_conv[i] = alloc_f32(Q4_CONV_DIM * (Q4_CONV - 1u), "gdn conv state");
            s->gdn_state[i] = alloc_f32(Q4_DT_RANK * Q4_STATE * Q4_STATE, "gdn state");
            ok = s->gdn_conv[i] && s->gdn_state[i];
        }
    }
    s->logits_host = malloc((size_t)s->m->vocab_size * 4u);
    s->hx = malloc((size_t)Q4_HC_DIM * 4u);
    s->hxn = malloc((size_t)Q4_HC_DIM * 4u);
    s->hgate = malloc((size_t)Q4_HC_DIM * 4u);
    s->hmoe = malloc((size_t)Q4_HIDDEN * 4u);
    s->he = malloc((size_t)Q4_HIDDEN * 4u);
    s->hmid = malloc((size_t)Q4_FF_EXP * 4u);
    s->ple_raw = malloc(1u << 16);
    ok = ok && s->x && s->xn && s->gate && s->li && s->lo && s->inj && s->norm && s->blk &&
         s->emb && s->qkv && s->zg && s->beta && s->alpha && s->conv && s->q && s->k && s->v &&
         s->gb && s->proj && s->qg && s->ak && s->av && s->aq && s->aout && s->scores &&
         s->ple_stage && s->ple_gate && s->ple_value && s->ple_gated && s->ple_seq &&
         s->ple_state && s->gu_out && s->dn_all && s->hd && s->mid && s->logits && s->logits_host &&
         s->hx && s->hxn && s->hgate && s->hmoe && s->he && s->hmid && s->ple_raw;
    if (!ok) {
        p36_lamq_session_free(s);
        return fail(err, errlen, "out of memory allocating the decode scratch");
    }
    /* The recurrent states start at zero: no history for the first token. */
    if (s->ple_state) {
        const uint32_t n = Q4_PLE_HIST * Q4_HC_DIM;
        float *z = calloc(n, 4u);
        if (!z || !p36_gpu_tensor_write(s->ple_state, 0, z, (uint64_t)n * 4u)) {
            free(z);
            p36_lamq_session_free(s);
            return fail(err, errlen, "ple conv state zeroing failed");
        }
        free(z);
    }
    for (uint32_t i = 0; i < s->n_layers; i++) {
        if (s->gdn_conv[i]) {
            memset(s->he, 0, (size_t)Q4_HIDDEN * 4u);
            uint32_t done = 0;
            const uint32_t total = Q4_CONV_DIM * (Q4_CONV - 1u);
            float *zero = calloc(total, 4u);
            if (!zero || !p36_gpu_tensor_write(s->gdn_conv[i], 0, zero, (uint64_t)total * 4u)) {
                free(zero);
                p36_lamq_session_free(s);
                return fail(err, errlen, "gdn conv state zeroing failed");
            }
            free(zero);
            (void)done;
            const uint32_t sn = Q4_DT_RANK * Q4_STATE * Q4_STATE;
            float *z2 = calloc(sn, 4u);
            if (!z2 || !p36_gpu_tensor_write(s->gdn_state[i], 0, z2, (uint64_t)sn * 4u)) {
                free(z2);
                p36_lamq_session_free(s);
                return fail(err, errlen, "gdn state zeroing failed");
            }
            free(z2);
        }
    }
    /* conv1d is bf16 in the pack but the conv kernel reads f32 out of a map. */
    for (uint32_t i = 0; i < s->n_layers; i++) {
        if (!s->gdn_conv[i]) continue;
        char key[512];
        host_w w;
        snprintf(key, sizeof(key), "model.language_model.layers.%u.linear_attn.conv1d.weight", i);
        if (!host_weight(s, key, &w, err, errlen)) {
            p36_lamq_session_free(s);
            return false;
        }
        /* The pack stores it as [conv_dim][1][taps], which is the same linear
         * order the kernel reads: tap-major per channel. */
        if (w.bytes != (uint64_t)Q4_CONV_DIM * Q4_CONV * 2u) {
            p36_lamq_session_free(s);
            return fail(err, errlen, "L%02u conv kernel is %llu bytes, expected %u", i,
                        (unsigned long long)w.bytes, Q4_CONV_DIM * Q4_CONV * 2u);
        }
        float *dst = malloc((size_t)Q4_CONV_DIM * Q4_CONV * 4u);
        if (!dst) {
            p36_lamq_session_free(s);
            return fail(err, errlen, "out of memory staging the conv kernel");
        }
        if (w.dtype == P36_LAMQ_DT_F32)
            memcpy(dst, w.data, (size_t)Q4_CONV_DIM * Q4_CONV * 4u);
        else if (w.dtype == P36_LAMQ_DT_BF16 || w.dtype == P36_LAMQ_DT_F16) {
            const uint16_t *h = w.data;
            for (uint32_t j = 0; j < Q4_CONV_DIM * Q4_CONV; j++)
                dst[j] = w.dtype == P36_LAMQ_DT_BF16 ? bf16_to_f32(h[j]) : (float)h[j];
        } else {
            free(dst);
            p36_lamq_session_free(s);
            return fail(err, errlen, "L%02u conv kernel is %s", i,
                        p36_lamq_dtype_name(w.dtype));
        }
        s->conv_w[i] = dst;

        /* Gate weights: dt_bias as f32, A as -exp(A_log) (the reference's
         * A_exp_neg), which is what the gate kernel's `a` argument holds. */
        char dkey[512], akey[512];
        host_w dt, a;
        snprintf(dkey, sizeof(dkey), "model.language_model.layers.%u.linear_attn.dt_bias", i);
        snprintf(akey, sizeof(akey), "model.language_model.layers.%u.linear_attn.A_log", i);
        if (!host_weight(s, dkey, &dt, err, errlen) || !host_weight(s, akey, &a, err, errlen)) {
            p36_lamq_session_free(s);
            return false;
        }
        float *gw = malloc((size_t)2u * Q4_DT_RANK * 4u);
        if (!gw) {
            p36_lamq_session_free(s);
            return fail(err, errlen, "out of memory staging the gate weights");
        }
        for (uint32_t j = 0; j < Q4_DT_RANK; j++) {
            float dv, av;
            if (dt.dtype == P36_LAMQ_DT_F32) { dv = ((const float *)dt.data)[j]; av = ((const float *)a.data)[j]; }
            else {
                dv = bf16_to_f32(((const uint16_t *)dt.data)[j]);
                av = bf16_to_f32(((const uint16_t *)a.data)[j]);
            }
            gw[j] = dv;
            gw[Q4_DT_RANK + j] = -expf(av);
        }
        s->gates_w[i] = gw;
    }
    if (!load_ple_params(s, err, errlen)) {
        p36_lamq_session_free(s);
        return false;
    }
    *out = s;
    return true;
}

static void free_tensor(p36_gpu_tensor **t) {
    if (*t) {
        p36_gpu_tensor_free(*t);
        *t = NULL;
    }
}

void p36_lamq_session_free(p36_lamq_session *s) {
    if (!s) return;
    free_tensor(&s->x); free_tensor(&s->xn); free_tensor(&s->gate); free_tensor(&s->li);
    free_tensor(&s->lo); free_tensor(&s->inj); free_tensor(&s->norm); free_tensor(&s->blk);
    free_tensor(&s->emb);
    free_tensor(&s->qkv); free_tensor(&s->zg); free_tensor(&s->beta); free_tensor(&s->alpha);
    free_tensor(&s->conv); free_tensor(&s->q); free_tensor(&s->k); free_tensor(&s->v);
    free_tensor(&s->gb); free_tensor(&s->proj);
    free_tensor(&s->qg); free_tensor(&s->ak); free_tensor(&s->av); free_tensor(&s->aq);
    free_tensor(&s->aout); free_tensor(&s->scores);
    free_tensor(&s->ple_stage); free_tensor(&s->ple_gate); free_tensor(&s->ple_value);
    free_tensor(&s->ple_gated); free_tensor(&s->ple_seq); free_tensor(&s->ple_state);
    free_tensor(&s->gu_out); free_tensor(&s->dn_all); free_tensor(&s->hd); free_tensor(&s->mid);
    free_tensor(&s->logits);
    for (uint32_t i = 0; i < P36_LAMQ_MAX_LAYERS; i++) {
        free_tensor(&s->gdn_conv[i]);
        free_tensor(&s->gdn_state[i]);
        free_tensor(&s->k_cache[i]);
        free_tensor(&s->v_cache[i]);
    }
    for (uint32_t i = 0; i < P36_LAMQ_MAX_LAYERS; i++) {
        free(s->conv_w[i]);
        free(s->gates_w[i]);
    }
    free(s->logits_host); free(s->hx); free(s->hxn); free(s->hgate);
    free(s->hmoe); free(s->he); free(s->hmid); free(s->ple_raw);
    free(s);
}

const float *p36_lamq_logits(const p36_lamq_session *s) { return s ? s->logits_host : NULL; }
const p36_lamq_session_stats *p36_lamq_session_get_stats(const p36_lamq_session *s) {
    return s ? &s->stats : NULL;
}

bool p36_lamq_step(p36_lamq_session *s, uint32_t token, uint32_t pos, bool trace, char *err,
                   size_t errlen) {
    if (!s) return fail(err, errlen, "no session");
    if (pos >= s->kv_cap) return fail(err, errlen, "position %u past the %u cache", pos, s->kv_cap);
    double t0;

    /* Embedding: one row, decoded on the host, broadcast into 4 streams by the
     * combine kernel's no-inject mode. */
    t0 = now_ms();
    float row[Q4_HIDDEN];
    if (!p36_lamq_ref_rows_row(s->m, &s->m->embed, token, row))
        return fail(err, errlen, "embedding row %u did not decode", token);
    if (!p36_gpu_tensor_write(s->emb, 0, row, sizeof(row)))
        return fail(err, errlen, "embedding write");
    if (!p36_gpu_qwen4_hc_combine_tensor(s->x, s->emb, NULL, 1))
        return fail(err, errlen, "residual init failed");
    stage_tensor(s, P36_LAMQ_STAGE_EMBED, "embedding", s->emb, Q4_HIDDEN, trace);
    stage_sync();
    s->stats.stage_ms[P36_LAMQ_STAGE_EMBED] += now_ms() - t0;

    /* History for the PLE hashes, pushed before the layers run: hist[0] is the
     * current id (ple_block reads it), hist[1..2] the two before it. */
    s->hist[2] = s->hist[1];
    s->hist[1] = s->hist[0];
    s->hist[0] = token;
    s->hist_valid = true;

    for (uint32_t il = 0; il < s->n_layers; il++) {
        const bool show = trace && (il == 0 || il == s->ple_layer || il == 3);
        if (show) printf("  layer %u (%s)\n", il, s->m->layer_type[il] ? "full attn" : "gdn");

        if (il == s->ple_layer && !getenv("P36_LAMQ_NO_PLE")) {
            t0 = now_ms();
            if (!ple_block(s, il, show, err, errlen)) return false;
            stage_sync();
            s->stats.stage_ms[P36_LAMQ_STAGE_PLE] += now_ms() - t0;
        }

        char norm_key[512];
        snprintf(norm_key, sizeof(norm_key),
                 "model.language_model.layers.%u.attn_hyper_connection.hc_norm.weight", il);
        t0 = now_ms();
        if (!hc_mix(s, il, norm_key, "hc_attn_down", "hc_attn_up", true, err, errlen))
            return false;
        stage_sync();
        s->stats.stage_ms[P36_LAMQ_STAGE_MIX] += now_ms() - t0;
        if (show) stage_report(s, P36_LAMQ_STAGE_MIX, "hc mix (attn)", s->norm, Q4_HIDDEN);

        t0 = now_ms();
        const bool full = s->m->layer_type[il] == 1;
        if (!(full ? attn_block(s, il, pos, show, err, errlen)
                   : gdn_block(s, il, show, err, errlen)))
            return false;
        stage_sync();
        s->stats.stage_ms[full ? P36_LAMQ_STAGE_ATTN : P36_LAMQ_STAGE_GDN] += now_ms() - t0;
        if (getenv("P36_LAMQ_UNIT_INJ")) {
            float bx[Q4_HC_DIM], bb[Q4_HIDDEN];
            if (!p36_gpu_tensor_read(s->x, 0, bx, sizeof(bx)) ||
                !p36_gpu_tensor_read(s->blk, 0, bb, sizeof(bb)))
                return fail(err, errlen, "L%02u combine read", il);
            for (uint32_t st = 0; st < Q4_HC; st++)
                for (uint32_t i = 0; i < Q4_HIDDEN; i++) bx[st * Q4_HIDDEN + i] += bb[i];
            if (!p36_gpu_tensor_write(s->x, 0, bx, sizeof(bx)))
                return fail(err, errlen, "L%02u combine write", il);
        } else if (!p36_gpu_qwen4_hc_combine_tensor(s->x, s->blk, s->inj, 1))
            return fail(err, errlen, "L%02u combine failed", il);
        if (show) stage_report(s, P36_LAMQ_STAGE_GDN, "streams after block", s->x, Q4_HC_DIM);

        snprintf(norm_key, sizeof(norm_key),
                 "model.language_model.layers.%u.mlp_hyper_connection.hc_norm.weight", il);
        t0 = now_ms();
        if (!hc_mix(s, il, norm_key, "hc_ffn_down", "hc_ffn_up", true, err, errlen))
            return false;
        stage_sync();
        s->stats.stage_ms[P36_LAMQ_STAGE_MIX] += now_ms() - t0;
        if (show) stage_report(s, P36_LAMQ_STAGE_MIX, "hc mix (ffn)", s->norm, Q4_HIDDEN);

        t0 = now_ms();
        if (!moe_block(s, il, show, err, errlen)) return false;
        stage_sync();
        s->stats.stage_ms[P36_LAMQ_STAGE_MOE] += now_ms() - t0;
        if (getenv("P36_LAMQ_UNIT_INJ")) {
            float bx[Q4_HC_DIM], bb[Q4_HIDDEN];
            if (!p36_gpu_tensor_read(s->x, 0, bx, sizeof(bx)) ||
                !p36_gpu_tensor_read(s->blk, 0, bb, sizeof(bb)))
                return fail(err, errlen, "L%02u ffn read", il);
            for (uint32_t st = 0; st < Q4_HC; st++)
                for (uint32_t i = 0; i < Q4_HIDDEN; i++) bx[st * Q4_HIDDEN + i] += bb[i];
            if (!p36_gpu_tensor_write(s->x, 0, bx, sizeof(bx)))
                return fail(err, errlen, "L%02u ffn write", il);
        } else if (!p36_gpu_qwen4_hc_combine_tensor(s->x, s->blk, s->inj, 1))
            return fail(err, errlen, "L%02u ffn combine failed", il);
        if (show) stage_report(s, P36_LAMQ_STAGE_MOE, "streams after moe", s->x, Q4_HC_DIM);
    }

    t0 = now_ms();
    if (!hc_mix_output(s, err, errlen)) return false;
    stage_sync();
    s->stats.stage_ms[P36_LAMQ_STAGE_MIX] += now_ms() - t0;
    if (trace) stage_report(s, P36_LAMQ_STAGE_MIX, "final norm", s->norm, Q4_HIDDEN);

    t0 = now_ms();
    if (!p36_lamq_gpu_head_logits(s->g, s->norm, s->logits))
        return fail(err, errlen, "head GEMV failed");
    if (!p36_gpu_tensor_read(s->logits, 0, s->logits_host,
                             (uint64_t)s->m->vocab_size * 4u))
        return fail(err, errlen, "logit read failed");
    stage_sync();
    s->stats.stage_ms[P36_LAMQ_STAGE_HEAD] += now_ms() - t0;
    s->stats.steps++;
    return true;
}
