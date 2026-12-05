#ifndef P36_LAMQ_MODEL_H
#define P36_LAMQ_MODEL_H

/* The LAMQ container as a qwen4exp model: config, tensor resolution, and the
 * audited table the layer loop dispatches from.
 *
 * p36's qwen4exp graph expects a GGUF tensor table.  The container splits those
 * same tensors across three places, so the layer loop cannot just read pointers:
 *
 *   - quantized linears (q/k/v/o, GDN in/out projections, hyper-connection
 *     mixers, shared expert, PLE projections) live packed in the layer packs and
 *     are applied by the LAMQ codec kernels;
 *   - non-quantized tensors (hyper-connection norms, block inject gates, router,
 *     shared-expert gate, A_log, dt_bias, conv1d, GDN norms, indexer weights,
 *     PLE conv/norms/params, head mixer) live in steering.safetensors, which
 *     stores everything as BF16 while the graph reads several of them as F32;
 *   - token embedding and LM head are bucketed packs (embed stays on the host,
 *     the head runs through the per-bucket GEMV).
 *
 * p36_lamq_bind_audit() resolves every tensor the graph will ask for, checks its
 * shape and dtype against what the graph expects, and reports the ones that
 * need a BF16 -> F32 widening.  A missing or mis-typed tensor is a hard error:
 * that is the "silently reads zeros" failure mode this exists to prevent.
 */

#include <stdbool.h>
#include <stdint.h>

#include "p36_lamq.h"

#define P36_LAMQ_MAX_OPS 48

/* config.json (text_config), the fields p36's compile-time shape encodes. */
typedef struct {
    uint32_t hidden_size, num_layers, vocab_size, eos_token_id;
    uint32_t num_experts, num_experts_per_tok, moe_intermediate, shared_expert_intermediate;
    uint32_t num_attention_heads, num_kv_heads, head_dim;
    uint32_t linear_num_key_heads, linear_num_value_heads;
    uint32_t linear_key_head_dim, linear_value_head_dim, linear_conv_kernel;
    uint32_t indexer_n_heads, indexer_head_dim, indexer_kv_heads;
    uint32_t indexer_budget, indexer_compress;
    uint32_t hc_count, hc_lowrank, ngram_size, heads_per_ngram, ple_embed_dim;
    uint32_t ple_layer;      /* 0-based, derived from ple_layer_ids */
    uint32_t full_attn_interval;
    float rms_norm_eps, rope_theta, partial_rotary_factor;
    uint32_t mrope_section[3];
    bool mrope_interleaved, norm_topk_prob, tie_word_embeddings;
} p36_lamq_config;

bool p36_lamq_config_load(p36_lamq_config *cfg, const char *dir, char *err, size_t errlen);

/* Where a graph tensor comes from. */
typedef enum {
    P36_LAMQ_FROM_LINEAR,     /* packed safetensors image, LAMQ codec kernels */
    P36_LAMQ_FROM_STEER_BF16, /* steering.safetensors, used as BF16 */
    P36_LAMQ_FROM_STEER_F32,  /* steering.safetensors, must be widened to F32 */
    P36_LAMQ_FROM_HEAD,       /* bucketed LM head pack */
    P36_LAMQ_FROM_EMBED,      /* bucketed token embedding pack (host side) */
} p36_lamq_from;

typedef struct {
    const char *op;    /* graph-side name, e.g. "hc_attn_norm" */
    const char *key;   /* container key: linear sub-name or full steering key */
    uint32_t m, n;     /* [out, in] for matrices, [len, 1] for vectors; 0 = any */
    uint8_t from;      /* p36_lamq_from */
    uint8_t used;      /* every layer of this type must define it */
} p36_lamq_op;

typedef struct {
    uint32_t layers, layers_recurrent, layers_full;
    uint32_t ops_per_layer;                /* ops that apply to both layer kinds */
    uint32_t ops_recurrent, ops_full;      /* extra per-kind ops */
    uint32_t resolved;                     /* ops resolved across the model */
    uint32_t needs_f32_widen;              /* steering tensors read as F32 */
    uint64_t widen_bytes;                  /* their byte count before widening */
    uint32_t head_rows;                    /* vocab rows in the head pack */
    uint32_t head_buckets;
    uint64_t head_rows_accounted;          /* sum of per-bucket row counts */
} p36_lamq_bind_report;

/* Resolves every tensor the qwen4exp graph binds and validates it.  Prints the
 * audit when `verbose`. */
bool p36_lamq_bind_audit(const p36_lamq *m, p36_lamq_bind_report *rep, bool verbose,
                         char *err, size_t errlen);

/* The op table for one layer: the common ops, then the recurrent or
 * full-attention extras, then the PLE ops when this layer carries them.  The
 * entries keep their container-key templates; format them with
 * p36_lamq_op_key().  The buffer is static and is overwritten by the next call,
 * so copy anything that has to outlive it. */
const p36_lamq_op *p36_lamq_layer_ops(const p36_lamq *m, uint32_t layer, uint32_t *count);

/* Model-level ops: the output hyper-connection mixer and the two bucketed packs. */
const p36_lamq_op *p36_lamq_global_ops(uint32_t *count);

/* Container key for `op` on `layer`; 0 is the right layer for global ops. */
void p36_lamq_op_key(const p36_lamq_op *op, uint32_t layer, char *dst, size_t cap);

/* 0-based index of the layer carrying the PLE projections, or -1. */
int32_t p36_lamq_ple_layer(const p36_lamq *m);

/* Head/embed bucketed packs: proves the row maps cover the vocabulary exactly
 * once and that a vocab id lands in the bucket the pack declares. */
bool p36_lamq_rows_audit(const p36_lamq *m, bool head, char *err, size_t errlen);

#endif
