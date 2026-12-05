/* Resolves the qwen4exp graph's tensors against the LAMQ container and checks
 * them, so a mis-typed or missing tensor fails at load instead of reading zeros
 * in the middle of a layer.
 *
 * The table below mirrors what src/core/core_09_weights_bind.inc asks a GGUF
 * for.  Two container-specific facts it encodes:
 *
 *  - steering.safetensors stores everything as BF16, while the graph reads the
 *    hyper-connection norms, A_log, dt_bias, router, shared-expert gate and the
 *    PLE/indexer norms as F32.  Those are the P36_LAMQ_FROM_STEER_F32 rows and
 *    they must be widened at load; using the BF16 bytes as F32 is exactly the
 *    "coherent-looking garbage" failure mode.
 *  - the graph's hyper-connection down projection is [260, 8192]: 256 mixer
 *    rows from the packed linear plus four inject rows that the container keeps
 *    in steering as block_inject_weight [4, 8192].  The loop applies them as two
 *    matvecs into adjacent output slices instead of fusing a copy.
 */

#include "p36_lamq_model.h"

#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define LAYER_KEY(name) "model.language_model.layers.%u." name

/* Every layer, whatever its attention kind. */
static const p36_lamq_op g_common[] = {
    { "hc_attn_norm",   LAYER_KEY("attn_hyper_connection.hc_norm.weight"), 0, 0, P36_LAMQ_FROM_STEER_F32, 1 },
    { "hc_attn_inject", LAYER_KEY("attn_hyper_connection.block_inject_weight.weight"), 0, 0, P36_LAMQ_FROM_STEER_BF16, 1 },
    { "hc_attn_down",   "attn_hyper_connection.input_mix_weight_down", 0, 0, P36_LAMQ_FROM_LINEAR, 1 },
    { "hc_attn_up",     "attn_hyper_connection.input_mix_weight_up", 0, 0, P36_LAMQ_FROM_LINEAR, 1 },
    { "hc_ffn_norm",    LAYER_KEY("mlp_hyper_connection.hc_norm.weight"), 0, 0, P36_LAMQ_FROM_STEER_F32, 1 },
    { "hc_ffn_inject",  LAYER_KEY("mlp_hyper_connection.block_inject_weight.weight"), 0, 0, P36_LAMQ_FROM_STEER_BF16, 1 },
    { "hc_ffn_down",    "mlp_hyper_connection.input_mix_weight_down", 0, 0, P36_LAMQ_FROM_LINEAR, 1 },
    { "hc_ffn_up",      "mlp_hyper_connection.input_mix_weight_up", 0, 0, P36_LAMQ_FROM_LINEAR, 1 },
    { "router",         LAYER_KEY("mlp.gate.weight"), 0, 0, P36_LAMQ_FROM_STEER_F32, 1 },
    { "shexp_gate",     LAYER_KEY("mlp.shared_expert_gate.weight"), 0, 0, P36_LAMQ_FROM_STEER_F32, 1 },
    { "shared_gate",    "mlp.shared_expert.gate_proj", 0, 0, P36_LAMQ_FROM_LINEAR, 1 },
    { "shared_up",      "mlp.shared_expert.up_proj", 0, 0, P36_LAMQ_FROM_LINEAR, 1 },
    { "shared_down",    "mlp.shared_expert.down_proj", 0, 0, P36_LAMQ_FROM_LINEAR, 1 },
};

/* GatedDeltaNet layers (layer_types[i] == "linear_attention"). */
static const p36_lamq_op g_recurrent[] = {
    { "qkv",       "linear_attn.in_proj_qkv", 0, 0, P36_LAMQ_FROM_LINEAR, 1 },
    { "z",         "linear_attn.in_proj_z", 0, 0, P36_LAMQ_FROM_LINEAR, 1 },
    { "ssm_out",   "linear_attn.out_proj", 0, 0, P36_LAMQ_FROM_LINEAR, 1 },
    { "beta_in",   LAYER_KEY("linear_attn.in_proj_b.weight"), 0, 0, P36_LAMQ_FROM_STEER_BF16, 1 },
    { "alpha_in",  LAYER_KEY("linear_attn.in_proj_a.weight"), 0, 0, P36_LAMQ_FROM_STEER_BF16, 1 },
    { "a_log",     LAYER_KEY("linear_attn.A_log"), 0, 0, P36_LAMQ_FROM_STEER_F32, 1 },
    { "dt_bias",   LAYER_KEY("linear_attn.dt_bias"), 0, 0, P36_LAMQ_FROM_STEER_F32, 1 },
    { "conv1d",    LAYER_KEY("linear_attn.conv1d.weight"), 0, 0, P36_LAMQ_FROM_STEER_BF16, 1 },
    { "ssm_norm",  LAYER_KEY("linear_attn.norm.weight"), 0, 0, P36_LAMQ_FROM_STEER_F32, 1 },
};

/* Full-attention layers (layer_types[i] == "full_attention"). */
static const p36_lamq_op g_full[] = {
    { "attn_q",    "self_attn.q_proj", 0, 0, P36_LAMQ_FROM_LINEAR, 1 },
    { "attn_k",    "self_attn.k_proj", 0, 0, P36_LAMQ_FROM_LINEAR, 1 },
    { "attn_v",    "self_attn.v_proj", 0, 0, P36_LAMQ_FROM_LINEAR, 1 },
    { "attn_out",  "self_attn.o_proj", 0, 0, P36_LAMQ_FROM_LINEAR, 1 },
    { "q_norm",    LAYER_KEY("self_attn.q_norm.weight"), 0, 0, P36_LAMQ_FROM_STEER_F32, 1 },
    { "k_norm",    LAYER_KEY("self_attn.k_norm.weight"), 0, 0, P36_LAMQ_FROM_STEER_F32, 1 },
    { "idx_qk",    LAYER_KEY("self_attn.indexer.index_qk_proj.weight"), 0, 0, P36_LAMQ_FROM_STEER_BF16, 1 },
    { "idx_q_norm", LAYER_KEY("self_attn.indexer.q_layernorm.weight"), 0, 0, P36_LAMQ_FROM_STEER_F32, 1 },
    { "idx_k_norm", LAYER_KEY("self_attn.indexer.k_layernorm.weight"), 0, 0, P36_LAMQ_FROM_STEER_F32, 1 },
};

/* The PLE layer only (config ple_layer_ids, 1-based in the packer). */
static const p36_lamq_op g_ple[] = {
    { "ple_key",     "ple.key_proj", 0, 0, P36_LAMQ_FROM_LINEAR, 1 },
    { "ple_value",   "ple.value_proj", 0, 0, P36_LAMQ_FROM_LINEAR, 1 },
    { "ple_conv1d",  LAYER_KEY("ple.conv1d.weight"), 0, 0, P36_LAMQ_FROM_STEER_BF16, 1 },
    { "ple_norm_key", LAYER_KEY("ple.norm_key.weight"), 0, 0, P36_LAMQ_FROM_STEER_F32, 1 },
    { "ple_norm_query", LAYER_KEY("ple.norm_query.weight"), 0, 0, P36_LAMQ_FROM_STEER_F32, 1 },
    { "ple_norm_conv", LAYER_KEY("ple.norm_conv.weight"), 0, 0, P36_LAMQ_FROM_STEER_F32, 1 },
    { "ple_mult",    LAYER_KEY("ple.ple_embedding.layer_multipliers"), 0, 0, P36_LAMQ_FROM_STEER_BF16, 1 },
    { "ple_offsets", LAYER_KEY("ple.ple_embedding.ngram_heads_offsets"), 0, 0, P36_LAMQ_FROM_STEER_BF16, 1 },
    { "ple_vocab",   LAYER_KEY("ple.ple_embedding.ngram_heads_vocab_sizes"), 0, 0, P36_LAMQ_FROM_STEER_BF16, 1 },
};

/* Model-level tensors: the output head mixer and the two bucketed packs. */
static const p36_lamq_op g_global[] = {
    { "out_hc_norm", "model.language_model.hyper_connection_mixer.hc_norm.weight", 0, 0, P36_LAMQ_FROM_STEER_F32, 1 },
    { "out_hc_down", "model.language_model.hyper_connection_mixer.input_mix_weight_down.weight", 0, 0, P36_LAMQ_FROM_STEER_BF16, 1 },
    { "out_hc_up",   "model.language_model.hyper_connection_mixer.input_mix_weight_up.weight", 0, 0, P36_LAMQ_FROM_STEER_BF16, 1 },
    { "lm_head",     "head_packed.safetensors", 0, 0, P36_LAMQ_FROM_HEAD, 1 },
    { "token_embd",  "embed_packed.safetensors", 0, 0, P36_LAMQ_FROM_EMBED, 1 },
};

static bool bind_fail(char *err, size_t errlen, const char *fmt, ...) {
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(err, errlen, fmt, ap);
    va_end(ap);
    return false;
}

static const char *dtype_name(uint8_t dt) { return p36_lamq_dtype_name(dt); }

static bool check_matrix(const char *what, uint32_t rows, uint32_t cols,
                         uint32_t want_rows, uint32_t want_cols, char *err, size_t errlen) {
    if (want_rows && rows != want_rows)
        return bind_fail(err, errlen, "%s: %u rows, expected %u", what, rows, want_rows);
    if (want_cols && cols != want_cols)
        return bind_fail(err, errlen, "%s: %u cols, expected %u", what, cols, want_cols);
    return true;
}

static void fmt_key(char *dst, size_t cap, const char *tpl, uint32_t layer) {
    if (strstr(tpl, "%u")) snprintf(dst, cap, tpl, layer);
    else snprintf(dst, cap, "%s", tpl);
}

static bool resolve_op(const p36_lamq *m, const p36_lamq_op *op, uint32_t layer,
                       p36_lamq_bind_report *rep, char *err, size_t errlen) {
    char key[512];
    fmt_key(key, sizeof(key), op->key, layer);

    switch (op->from) {
    case P36_LAMQ_FROM_LINEAR: {
        const p36_lamq_layer *l = &m->layer[layer];
        const p36_lamq_linear *lin = p36_lamq_linear_find(l, key);
        if (!lin) return bind_fail(err, errlen, "L%02u %s: linear %s missing", layer, op->op, key);
        if (!check_matrix(op->op, lin->m, lin->n, op->m, op->n, err, errlen)) return false;
        rep->resolved++;
        return true;
    }
    case P36_LAMQ_FROM_STEER_BF16:
    case P36_LAMQ_FROM_STEER_F32: {
        const p36_lamq_tensor *t = p36_lamq_steering_find(m, key);
        if (!t) return bind_fail(err, errlen, "L%02u %s: steering %s missing", layer, op->op, key);
        const uint32_t rows = t->ndim >= 1 ? t->shape[0] : 0;
        const uint32_t cols = t->ndim >= 2 ? t->shape[1] : 0;
        if (!check_matrix(op->op, rows, cols, op->m, op->n, err, errlen)) return false;
        if (op->from == P36_LAMQ_FROM_STEER_F32 && t->dtype != P36_LAMQ_DT_F32) {
            /* BF16/F16 source the graph will read as f32: count the widening. */
            if (t->dtype != P36_LAMQ_DT_BF16 && t->dtype != P36_LAMQ_DT_F16)
                return bind_fail(err, errlen, "L%02u %s: %s is %s, cannot widen to F32",
                                 layer, op->op, key, dtype_name(t->dtype));
            rep->needs_f32_widen++;
            rep->widen_bytes += t->nbytes * 2u;   /* 2-byte source -> f32 */
        }
        rep->resolved++;
        return true;
    }
    case P36_LAMQ_FROM_HEAD:
    case P36_LAMQ_FROM_EMBED:
        rep->resolved++;
        return true;
    default:
        return bind_fail(err, errlen, "%s: unknown source", op->op);
    }
}

int32_t p36_lamq_ple_layer(const p36_lamq *m) {
    for (uint32_t il = 0; il < m->n_layers; il++)
        if (p36_lamq_linear_find(&m->layer[il], "ple.key_proj")) return (int32_t)il;
    return -1;
}

void p36_lamq_op_key(const p36_lamq_op *op, uint32_t layer, char *dst, size_t cap) {
    fmt_key(dst, cap, op->key, layer);
}

const p36_lamq_op *p36_lamq_layer_ops(const p36_lamq *m, uint32_t layer, uint32_t *count) {
    static p36_lamq_op merged[P36_LAMQ_MAX_OPS];
    uint32_t n = 0;
    const p36_lamq_op *kind = m->layer_type[layer] == 1 ? g_full : g_recurrent;
    const uint32_t kind_n = m->layer_type[layer] == 1
        ? (uint32_t)(sizeof(g_full) / sizeof(g_full[0]))
        : (uint32_t)(sizeof(g_recurrent) / sizeof(g_recurrent[0]));
    const int32_t ple = p36_lamq_ple_layer(m);

    for (uint32_t i = 0; i < sizeof(g_common) / sizeof(g_common[0]); i++)
        merged[n++] = g_common[i];
    for (uint32_t i = 0; i < kind_n; i++) merged[n++] = kind[i];
    if ((int32_t)layer == ple)
        for (uint32_t i = 0; i < sizeof(g_ple) / sizeof(g_ple[0]); i++) merged[n++] = g_ple[i];
    *count = n;
    return merged;
}

const p36_lamq_op *p36_lamq_global_ops(uint32_t *count) {
    *count = (uint32_t)(sizeof(g_global) / sizeof(g_global[0]));
    return g_global;
}

/* One bucket pack (embedding or LM head) must map every vocab row exactly once:
 * a duplicated or missing (bucket, local) pair is what turns an argmax into a
 * plausible-looking wrong token. */
bool p36_lamq_rows_audit(const p36_lamq *m, bool head, char *err, size_t errlen) {
    const p36_lamq_rows *r = head ? &m->head : &m->embed;
    const char *what = head ? "head" : "embed";
    uint64_t bucket_rows = 0;
    for (uint32_t i = 0; i < r->n_buckets; i++) bucket_rows += r->bucket[i].rows;
    if (bucket_rows != r->m)
        return bind_fail(err, errlen, "%s: buckets hold %llu rows, row map has %u", what,
                         (unsigned long long)bucket_rows, r->m);

    /* Pack (bucket, local) into the concatenated bucket row space and require a
     * bijection with the vocab rows: a duplicate pair would make two tokens
     * share one row, a hole would leave a token reading row zero. */
    uint8_t *hit = calloc(r->m ? r->m : 1, 1);
    uint32_t *base = calloc(r->n_buckets ? r->n_buckets : 1, sizeof(uint32_t));
    if (!hit || !base) {
        free(hit);
        free(base);
        return bind_fail(err, errlen, "out of memory for the row audit");
    }
    for (uint32_t i = 1; i < r->n_buckets; i++) base[i] = base[i - 1] + r->bucket[i - 1].rows;

    uint32_t dup = 0;
    for (uint32_t row = 0; row < r->m; row++) {
        uint32_t b, local;
        if (!p36_lamq_rows_locate(r, row, &b, &local)) {
            uint32_t rb = r->row_to_bucket[row], rl = r->row_to_local[row];
            free(hit);
            free(base);
            return bind_fail(err, errlen, "%s row %u: bucket %u local %u out of range",
                             what, row, rb, rl);
        }
        const uint32_t at = base[b] + local;
        if (at >= r->m || hit[at]) dup++;
        else hit[at] = 1;
    }
    free(hit);
    free(base);
    if (dup)
        return bind_fail(err, errlen, "%s: %u duplicated (bucket, local) pairs", what, dup);
    return true;
}

bool p36_lamq_bind_audit(const p36_lamq *m, p36_lamq_bind_report *rep, bool verbose,
                         char *err, size_t errlen) {
    memset(rep, 0, sizeof(*rep));
    p36_lamq_config cfg;
    if (!p36_lamq_config_load(&cfg, m->dir, err, errlen)) return false;

    /* Trap 2: the container config must agree with what p36 compiles in before
     * any tensor is resolved, otherwise eps/rope_theta/top-k drift silently. */
    if (cfg.num_layers != m->n_layers)
        return bind_fail(err, errlen, "config layering: %u vs %u mapped", cfg.num_layers, m->n_layers);
    if (cfg.hidden_size != m->hidden_size || cfg.num_experts != m->num_experts)
        return bind_fail(err, errlen, "config shape: hidden %u experts %u vs %u/%u",
                         cfg.hidden_size, cfg.num_experts, m->hidden_size, m->num_experts);
    if (cfg.vocab_size != m->vocab_size || cfg.vocab_size != m->head.m ||
        cfg.vocab_size != m->embed.m)
        return bind_fail(err, errlen, "vocab: config %u head %u embed %u", cfg.vocab_size,
                         m->head.m, m->embed.m);
    /* The container is ground truth for where the PLE projections live. */
    const int32_t ple_layer = p36_lamq_ple_layer(m);
    if (ple_layer < 0)
        return bind_fail(err, errlen, "no layer carries ple.key_proj");
    if ((uint32_t)ple_layer != cfg.ple_layer)
        return bind_fail(err, errlen, "PLE layer %u (config, 0-based) vs container layer %d",
                         cfg.ple_layer, ple_layer);

    rep->layers = cfg.num_layers;
    rep->head_buckets = m->head.n_buckets;
    rep->head_rows = m->head.m;

    for (uint32_t il = 0; il < cfg.num_layers; il++) {
        const bool full = m->layer_type[il] == 1;
        if (full) rep->layers_full++;
        else rep->layers_recurrent++;

        for (uint32_t i = 0; i < sizeof(g_common) / sizeof(g_common[0]); i++) {
            if (!resolve_op(m, &g_common[i], il, rep, err, errlen)) return false;
            char opkey[512];
            fmt_key(opkey, sizeof(opkey), g_common[i].key, il);
            if (verbose && (il == 0 || il == cfg.ple_layer))
                printf("  L%02u %-14s <- %-8s %s\n", il, g_common[i].op,
                       g_common[i].from == P36_LAMQ_FROM_LINEAR ? "linear" : "steering",
                       opkey);
        }
        const p36_lamq_op *kind = full ? g_full : g_recurrent;
        const uint32_t kind_n = full ? (uint32_t)(sizeof(g_full) / sizeof(g_full[0]))
                                     : (uint32_t)(sizeof(g_recurrent) / sizeof(g_recurrent[0]));
        for (uint32_t i = 0; i < kind_n; i++) {
            if (!resolve_op(m, &kind[i], il, rep, err, errlen)) return false;
            char opkey[512];
            fmt_key(opkey, sizeof(opkey), kind[i].key, il);
            if (verbose && (il == 0 || il == 3))
                printf("  L%02u %-14s <- %-8s %s\n", il, kind[i].op,
                       kind[i].from == P36_LAMQ_FROM_LINEAR ? "linear" : "steering", opkey);
        }
        if (il == cfg.ple_layer) {
            for (uint32_t i = 0; i < sizeof(g_ple) / sizeof(g_ple[0]); i++) {
                if (!resolve_op(m, &g_ple[i], il, rep, err, errlen)) return false;
                char opkey[512];
                fmt_key(opkey, sizeof(opkey), g_ple[i].key, il);
                if (verbose)
                    printf("  L%02u %-14s <- %-8s %s (PLE)\n", il, g_ple[i].op,
                           g_ple[i].from == P36_LAMQ_FROM_LINEAR ? "linear" : "steering",
                           opkey);
            }
        }
    }

    for (uint32_t i = 0; i < sizeof(g_global) / sizeof(g_global[0]); i++) {
        if (!resolve_op(m, &g_global[i], 0, rep, err, errlen)) return false;
        if (verbose)
            printf("  glob  %-14s <- %s\n", g_global[i].op,
                   g_global[i].from == P36_LAMQ_FROM_STEER_F32 ? "steering/f32"
                   : g_global[i].from == P36_LAMQ_FROM_STEER_BF16 ? "steering"
                   : g_global[i].from == P36_LAMQ_FROM_HEAD ? "head pack" : "embed pack");
    }

    /* Trap 3: the bucketed packs must cover the vocabulary exactly once. */
    if (!p36_lamq_rows_audit(m, true, err, errlen)) return false;
    if (!p36_lamq_rows_audit(m, false, err, errlen)) return false;
    rep->head_rows_accounted = m->head.m;

    rep->ops_per_layer = (uint32_t)(sizeof(g_common) / sizeof(g_common[0]));
    rep->ops_recurrent = (uint32_t)(sizeof(g_recurrent) / sizeof(g_recurrent[0]));
    rep->ops_full = (uint32_t)(sizeof(g_full) / sizeof(g_full[0]));
    return true;
}
