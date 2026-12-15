/* Inkling-2 engine init, scratch buffers and KV reservation.
 * Split out of core_inkling2.inc (textual include, order matters: see MAP.md). */
static bool p36_inkling2_init_engine(p36_engine *e) {
    const p36_model *m = &e->model;
    p36_inkling2_hparams *hp = xcalloc(1, sizeof(*hp));
    p36_inkling2_weights *w = xcalloc(1, sizeof(*w));
    e->ink_hparams = hp;
    e->ink_weights = w;

    p36_str arch = {0};
    model_get_string(m, "general.architecture", &arch);
    bool is_inkling2_arch = p36_streq(arch, "inkling2");

#define INK_GET_U32(suf, dst) do { \
    if (!model_get_u32(m, "inkling2_loop." suf, &(dst))) \
        model_get_u32(m, "inkling2." suf, &(dst)); \
} while (0)
#define INK_GET_F32(suf, dst) do { \
    if (!model_get_f32_compat(m, "inkling2_loop." suf, &(dst))) \
        model_get_f32_compat(m, "inkling2." suf, &(dst)); \
} while (0)

    uint32_t block_count = is_inkling2_arch ? 48u : 24u;
    INK_GET_U32("block_count", block_count);
    hp->n_embd = 2304;
    INK_GET_U32("embedding_length", hp->n_embd);
    hp->n_head = 24;
    hp->n_head_kv = 8;
    hp->n_head_dim = 128;
    INK_GET_U32("attention.key_length", hp->n_head_dim);
    hp->n_expert = 128;
    INK_GET_U32("expert_count", hp->n_expert);
    hp->n_expert_used = 8;
    INK_GET_U32("expert_used_count", hp->n_expert_used);
    hp->n_ff_exp = 1152;
    INK_GET_U32("expert_feed_forward_length", hp->n_ff_exp);
    hp->n_vocab_padded = 201024;
    INK_GET_U32("vocab_size", hp->n_vocab_padded);
    hp->n_vocab_unpadded = 200058;
    INK_GET_U32("vocab_size_unpadded", hp->n_vocab_unpadded);
    hp->n_swa = 1024;
    INK_GET_U32("attention.sliding_window", hp->n_swa);
    hp->n_relative = 16;
    INK_GET_U32("attention.relative_length", hp->n_relative);
    hp->n_relative_extent = 1024;
    INK_GET_U32("attention.relative_extent", hp->n_relative_extent);
    hp->n_conv = 4;
    INK_GET_U32("shortconv.l_cache", hp->n_conv);
    hp->attn_res_block_size = 6;
    INK_GET_U32("attn_res.block_size", hp->attn_res_block_size);
    hp->loop_start = 6;
    if (!model_get_u32(m, "inkling2_loop.loop.start", &hp->loop_start))
        model_get_u32(m, "inkling2.loop.core_start", &hp->loop_start);
    hp->loop_end = 18;
    if (!model_get_u32(m, "inkling2_loop.loop.end", &hp->loop_end))
        model_get_u32(m, "inkling2.loop.core_end", &hp->loop_end);
    hp->loop_count = 3;
    if (!model_get_u32(m, "inkling2_loop.loop.count", &hp->loop_count))
        model_get_u32(m, "inkling2.num_loops", &hp->loop_count);
    hp->loop_gate_rank = 64;
    INK_GET_U32("loop.gate_rank", hp->loop_gate_rank);

    hp->rms_eps = 1.0e-6f;
    INK_GET_F32("attention.layer_norm_rms_epsilon", hp->rms_eps);
    hp->qk_clip = 22.6274166f;
    INK_GET_F32("attention.qk_clip", hp->qk_clip);
    hp->rel_clip = 8.0f;
    INK_GET_F32("attention.relative_clip", hp->rel_clip);
    hp->log_scale_floor = 8192.0f;
    INK_GET_F32("attention.log_scale_floor", hp->log_scale_floor);
    hp->log_scale_alpha = 0.1f;
    INK_GET_F32("attention.log_scale_alpha", hp->log_scale_alpha);
    hp->situ_beta = 4.0f;
    INK_GET_F32("activation.situ_beta", hp->situ_beta);
    hp->situ_linear_beta = 25.0f;
    INK_GET_F32("activation.situ_linear_beta", hp->situ_linear_beta);
    hp->expert_weights_scale = 8.0f;
    INK_GET_F32("expert_weights_scale", hp->expert_weights_scale);
    hp->final_logit_softcapping = 30.0f;
    INK_GET_F32("final_logit_softcapping", hp->final_logit_softcapping);

#undef INK_GET_U32
#undef INK_GET_F32

    uint32_t n_core = hp->loop_count > 1 ? (hp->loop_end - hp->loop_start) : 0;
    uint32_t extra_core = n_core * (hp->loop_count > 1 ? (hp->loop_count - 1u) : 0u);
    if (is_inkling2_arch) {
        hp->n_logical_layer = block_count;
        hp->n_phys_layer = block_count - extra_core;
    } else {
        hp->n_phys_layer = block_count;
        hp->n_logical_layer = block_count + extra_core;
    }

    /* Read sliding_window_pattern array (or fallback to every 6th full-attn). */
    p36_array_ref pat;
    bool got_pat = model_get_array(m, "inkling2_loop.attention.sliding_window_pattern", &pat) ||
                   model_get_array(m, "inkling2.attention.sliding_window_pattern", &pat);
    if (got_pat && pat.len == hp->n_phys_layer && pat.type == GGUF_VALUE_BOOL) {
        p36_cursor c = cursor_at(m, pat.data_pos);
        for (uint32_t i = 0; i < hp->n_phys_layer; i++) {
            uint8_t b = 1;
            if (cursor_read(&c, &b, 1)) hp->is_swa[i] = (b != 0);
        }
    } else if (got_pat && pat.len == hp->n_logical_layer && pat.type == GGUF_VALUE_BOOL) {
        p36_cursor c = cursor_at(m, pat.data_pos);
        for (uint32_t il = 0; il < hp->n_logical_layer; il++) {
            uint8_t b = 1;
            if (!cursor_read(&c, &b, 1)) break;
            uint32_t ip;
            if (n_core > 0 && il >= hp->loop_start && il < hp->loop_start + n_core * hp->loop_count) {
                ip = hp->loop_start + ((il - hp->loop_start) % n_core);
            } else if (n_core > 0 && il >= hp->loop_start + n_core * hp->loop_count) {
                ip = hp->loop_end + (il - (hp->loop_start + n_core * hp->loop_count));
            } else {
                ip = il;
            }
            if (ip < P36_INK_MAX_PHYS) hp->is_swa[ip] = (b != 0);
        }
    } else {
        for (uint32_t i = 0; i < hp->n_phys_layer; i++) {
            hp->is_swa[i] = ((i % 6u) != 5u);
        }
    }

    w->token_embd = required_tensor(m, "token_embd.weight");
    w->token_embd_norm = required_tensor(m, "token_embd_norm.weight");
    w->output = required_tensor(m, "output.weight");
    w->output_norm = required_tensor(m, "output_norm.weight");
    w->output_res_query = required_tensor(m, "output_res_query.weight");
    w->loop_res_query = model_find_tensor(m, "loop_res_query.weight");
    w->loop_kv_res_query = model_find_tensor(m, "loop_kv_res_query.weight");

    /* Populate generic e->weights fields for helper compatibility. */
    e->weights.token_embd = w->token_embd;
    e->weights.output = w->output;
    e->weights.output_norm = w->output_norm;
    e->expert_weights_scale = hp->expert_weights_scale;

    for (uint32_t ip = 0; ip < hp->n_phys_layer; ip++) {
        p36_inkling2_layer_weights *l = &w->layer[ip];
        l->attn_q = required_tensorf(m, "blk.%u.attn_q.weight", ip);
        l->attn_k = required_tensorf(m, "blk.%u.attn_k.weight", ip);
        l->attn_v = required_tensorf(m, "blk.%u.attn_v.weight", ip);
        l->attn_output = required_tensorf(m, "blk.%u.attn_output.weight", ip);
        l->attn_gate = required_tensorf(m, "blk.%u.attn_gate.weight", ip);
        l->attn_q_clip = required_tensorf(m, "blk.%u.attn_q_clip.weight", ip);
        l->attn_sink_proj = required_tensorf(m, "blk.%u.attn_sink_proj.weight", ip);
        l->attn_rel = required_tensorf(m, "blk.%u.attn_rel.weight", ip);
        l->attn_rel_bias = required_tensorf(m, "blk.%u.attn_rel_bias.weight", ip);
        l->attn_rel_clip = required_tensorf(m, "blk.%u.attn_rel_clip.weight", ip);
        l->attn_k_conv = required_tensorf(m, "blk.%u.attn_k_conv.weight", ip);
        l->attn_v_conv = required_tensorf(m, "blk.%u.attn_v_conv.weight", ip);
        l->attn_post_conv = required_tensorf(m, "blk.%u.attn_post_conv.weight", ip);
        l->ffn_post_conv = required_tensorf(m, "blk.%u.ffn_post_conv.weight", ip);
        if (hp->is_swa[ip]) {
            l->attn_norm = required_tensorf(m, "blk.%u.attn_norm.weight", ip);
        } else {
            l->attn_q_inp_norm = required_tensorf(m, "blk.%u.attn_q_inp_norm.weight", ip);
            l->attn_k_inp_norm = required_tensorf(m, "blk.%u.attn_k_inp_norm.weight", ip);
            l->attn_v_inp_norm = required_tensorf(m, "blk.%u.attn_v_inp_norm.weight", ip);
            l->attn_k_conv_proj = required_tensorf(m, "blk.%u.attn_k_conv_proj.weight", ip);
            l->attn_v_conv_proj = required_tensorf(m, "blk.%u.attn_v_conv_proj.weight", ip);
        }
        if (ip > 0) {
            l->attn_res_query = required_tensorf(m, "blk.%u.attn_res_query.weight", ip);
        }
        l->ffn_res_query = required_tensorf(m, "blk.%u.ffn_res_query.weight", ip);
        l->ffn_norm = required_tensorf(m, "blk.%u.ffn_norm.weight", ip);
        l->ffn_gate_inp = required_tensorf(m, "blk.%u.ffn_gate_inp.weight", ip);
        l->exp_probs_b = tensor_by_namef(m, "blk.%u.exp_probs_b.bias", ip);
        l->ffn_gate_up_exps = required_tensorf(m, "blk.%u.ffn_gate_up_exps.weight", ip);
        l->ffn_gate_up_exps_scale = tensor_by_namef(m, "blk.%u.ffn_gate_up_exps.scale", ip);
        l->ffn_down_exps = required_tensorf(m, "blk.%u.ffn_down_exps.weight", ip);
        l->ffn_down_exps_scale = tensor_by_namef(m, "blk.%u.ffn_down_exps.scale", ip);

        if (hp->loop_count > 1 && ip >= hp->loop_start && ip < hp->loop_end) {
            l->loop_msg_query = tensor_by_namef(m, "blk.%u.loop_msg_query.weight", ip);
            static const char *const m_apex[4] = { "q_ctrl", "k_ctrl", "v_ctrl", "ffn_ctrl" };
            static const char *const m_pr[4]   = { "attn",   "k",      "v",      "mlp" };
            for (int k = 0; k < 4; k++) {
                char nm[96];
                snprintf(nm, sizeof(nm), "blk.%u.loop_%s_down.weight", ip, m_apex[k]);
                l->loop_down[k] = model_find_tensor(m, nm);
                if (!l->loop_down[k]) {
                    snprintf(nm, sizeof(nm), "blk.%u.loop_%s_down.weight", ip, m_pr[k]);
                    l->loop_down[k] = required_tensor(m, nm);
                }
                snprintf(nm, sizeof(nm), "blk.%u.loop_%s_forget.weight", ip, m_apex[k]);
                l->loop_forget[k] = model_find_tensor(m, nm);
                if (!l->loop_forget[k]) {
                    snprintf(nm, sizeof(nm), "blk.%u.loop_%s_forget.weight", ip, m_pr[k]);
                    l->loop_forget[k] = required_tensor(m, nm);
                }
                snprintf(nm, sizeof(nm), "blk.%u.loop_%s_gain.weight", ip, m_apex[k]);
                l->loop_gain[k] = model_find_tensor(m, nm);
                if (!l->loop_gain[k]) {
                    snprintf(nm, sizeof(nm), "blk.%u.loop_%s_gain.weight", ip, m_pr[k]);
                    l->loop_gain[k] = required_tensor(m, nm);
                }
            }
        }
    }
    e->routed_quant_bits = p36_quant_bits_from_type(w->layer[0].ffn_gate_up_exps->type);
#ifndef P36_NO_GPU
    /* IQ4_NL down experts re-laid out at upload so the decode kernel reads them in
     * DRAM-friendly order: bit-identical, +3.7% decode on MiniPlus-R2
     * (research/karpathy/evidence/raw/ink-moe-down-split-20261123).  Default on;
     * P36_INK_DOWN_SPLIT=0 keeps the GGUF layout.  Runs before prewarm. */
    const char *split_env = getenv("P36_INK_DOWN_SPLIT");
    if (!split_env || split_env[0] != '0') {
        uint32_t n_split = 0, n_iq4 = 0;
        for (uint32_t ip = 0; ip < hp->n_phys_layer; ip++) {
            const p36_tensor *t = w->layer[ip].ffn_down_exps;
            if (!t || t->type != P36_TENSOR_IQ4_NL || t->ndim < 3) continue;
            n_iq4++;
            n_split += (uint32_t)p36_gpu_inkling2_down_split_register(m->map, m->size, t->abs_offset, t->bytes,
                                                                     (uint32_t)t->dim[1], (uint32_t)t->dim[0]);
        }
        fprintf(stderr, "p36: Inkling IQ4_NL down experts in split layout: %u of %u tensors\n", n_split, n_iq4);
    }
    /* Same idea for gate_up Q4_K / IQ3_XXS (whole blocks, step-major): -7.7% / -2.6%
     * kernel time, bit-identical.  P36_INK_GU_STEPMAJOR=0 keeps the GGUF layout. */
    const char *gu_env = getenv("P36_INK_GU_STEPMAJOR");
    if (!gu_env || gu_env[0] != '0') {
        uint32_t n_sm = 0, n_cand = 0;
        for (uint32_t ip = 0; ip < hp->n_phys_layer; ip++) {
            const p36_tensor *t = w->layer[ip].ffn_gate_up_exps;
            if (!t || t->ndim < 3 || (t->type != P36_TENSOR_Q4_K && t->type != P36_TENSOR_IQ3_XXS)) continue;
            n_cand++;
            n_sm += (uint32_t)p36_gpu_inkling2_gate_up_sm_register(m->map, m->size, t->abs_offset, t->bytes,
                                                                  (uint32_t)t->dim[1], (uint32_t)t->dim[0], t->type);
        }
        fprintf(stderr, "p36: Inkling gate_up experts step-major: %u of %u Q4_K/IQ3_XXS tensors\n", n_sm, n_cand);
    }
#endif
    return true;
}

#ifndef P36_NO_GPU
typedef struct {
    uint32_t cap;
    p36_gpu_tensor *slab;              /* NULL for unaliased decode scratch; single aliased slab for prefill */
    p36_gpu_tensor *embed_stage;       /* host-visible [cap, D] f32 (prefill only; decode uses rt->embed_stage) */
    p36_gpu_tensor *embed_hidden;      /* [cap, D] f32 */
    p36_gpu_tensor *out_norm;          /* [cap, D] f32 */
    p36_gpu_tensor *cur;
    p36_gpu_tensor *ffn_inp;
    p36_gpu_tensor *prelude_cur;
    p36_gpu_tensor *blocks_normed;     /* [4, cap, n_embd] */
    p36_gpu_tensor *bank_normed;       /* [4, cap, n_embd] */
    p36_gpu_tensor *msg_buf;           /* [4, cap, n_embd] */
    p36_gpu_tensor *msg_view[4];
    p36_gpu_tensor *msg_view_12;       /* [2, cap, n_embd] view of slices 1..2 */
    p36_gpu_tensor *attn_in_buf;       /* [3, cap, n_embd] */
    p36_gpu_tensor *attn_in_view[3];
    p36_gpu_tensor *ctrl_in;           /* [cap, 2 * n_embd] */
    p36_gpu_tensor *ctrl_h_buf;        /* [3, cap, 64] contiguous */
    p36_gpu_tensor *ctrl_h[3];         /* 3x [cap, 64] views for parallel Q/K/V */
    p36_gpu_tensor *ctrl_out_buf;      /* [4, cap, n_embd] contiguous */
    p36_gpu_tensor *ctrl_out[4];       /* [cap, n_embd] views */
    p36_gpu_tensor *norm_buf;          /* [3, cap, n_embd] contiguous */
    p36_gpu_tensor *norm[3];           /* [cap, n_embd] views */
    p36_gpu_tensor *q8_buf;            /* [3, cap, q8_k(n_embd)] contiguous */
    p36_gpu_tensor *q8[3];             /* [cap, q8_k(n_embd)] views */
    p36_gpu_tensor *q_buf;             /* [cap, 3072] */
    p36_gpu_tensor *k_buf;             /* [cap, 1024] */
    p36_gpu_tensor *v_buf;             /* [cap, 1024] */
    p36_gpu_tensor *r_buf;             /* [cap, 384] */
    p36_gpu_tensor *sinks_buf;         /* [cap, 24] */
    p36_gpu_tensor *gate_buf;          /* [cap, 3072] */
    p36_gpu_tensor *k_dyn;             /* [cap, 32] */
    p36_gpu_tensor *v_dyn;             /* [cap, 32] */
    p36_gpu_tensor *attn_out;          /* [cap, 3072] */
    p36_gpu_tensor *wo_out;            /* [cap, 2304] */
    p36_gpu_tensor *swa_tmp_k;         /* [cap] KV rows, same format as kv_k/kv_v (prefill SWA staging) */
    p36_gpu_tensor *swa_tmp_v;         /* [cap] KV rows, same format as kv_k/kv_v (prefill SWA staging) */
    p36_gpu_tensor *router_logits;     /* [cap, 128] */
    p36_gpu_tensor *selected;          /* [cap, 8] u32 (host-visible) */
    p36_gpu_tensor *router_w;          /* [cap, 8] f32 */
    p36_gpu_tensor *moe_mid;           /* [cap * 8, 1152] */
    p36_gpu_tensor *moe_down;          /* [cap * 8, 2304] */
    p36_gpu_tensor *moe_out;           /* [cap, 2304] */
    p36_gpu_tensor *harm_h_p2;         /* [cap, 2304] Adaptive-Harmonic pass-1 output (NULL when off) */
    p36_gpu_tensor *harm_h_orb1;       /* [cap, 2304] Adaptive-Harmonic pass-2 output */
    p36_gpu_tensor *harm_b12_orb1;     /* [cap, 2304] raw b12 at pass 2, ip=12 */
    p36_gpu_tensor *harm_b12_orb2;     /* [cap, 2304] raw b12 at pass 5, ip=12 */
} p36_inkling2_scratch;

typedef struct {
    int32_t pool_slot;                 /* worker slot of this session when the engine runs as a pool client, else -1 */
    bool pool_more;                    /* set by the server before a prefill slice that is not the last one: the logits of this slice are not needed (pool pipelining) */
    bool logits_deferred;              /* the last prefill call skipped its logits: the session's logits are NOT valid */
    uint32_t prefill_cap;
    uint32_t full_kv_cap;
    uint32_t full_kv_init_cap;
    uint32_t full_kv_limit;
    uint32_t full_kv_layer_cap[P36_INK_MAX_LOGICAL];
    uint32_t swa_kv_cap;
    p36_gpu_tensor *kv_k[P36_INK_MAX_LOGICAL];
    p36_gpu_tensor *kv_v[P36_INK_MAX_LOGICAL];
    p36_gpu_tensor *conv_k[P36_INK_MAX_LOGICAL];
    p36_gpu_tensor *conv_v[P36_INK_MAX_LOGICAL];
    p36_gpu_tensor *conv_attn_post[P36_INK_MAX_LOGICAL];
    p36_gpu_tensor *conv_ffn_post[P36_INK_MAX_LOGICAL];
    bool is_swa_logical[P36_INK_MAX_LOGICAL];
    uint32_t n_logical;
    bool harm_share_cache;
    bool harm_in_thinking;
    int64_t harm_think_steps;
    double harm_ema_s3;
    bool harm_latched_orbit2;

    p36_inkling2_scratch decode;       /* permanent cap=1 (~0.3 MiB, zero false aliasing) */
    p36_inkling2_scratch prefill;      /* lazy aliased slab (freed on decode/reset) */
} p36_inkling2_runtime;

/* p36_ink_kv_mode() and p36_ink_kv_row_bytes() are defined in core_04_think_mode_for_context.inc. */

static inline uint64_t p36_ink_align256(uint64_t n) {
    return (n + 255ull) & ~255ull;
}

static void p36_inkling2_scratch_free(p36_inkling2_scratch *sc) {
    if (!sc) return;
    for (int i = 0; i < 4; i++) {
        p36_gpu_tensor_free(sc->msg_view[i]);
        p36_gpu_tensor_free(sc->ctrl_out[i]);
    }
    p36_gpu_tensor_free(sc->msg_view_12);
    for (int i = 0; i < 3; i++) {
        p36_gpu_tensor_free(sc->attn_in_view[i]);
        p36_gpu_tensor_free(sc->ctrl_h[i]);
        p36_gpu_tensor_free(sc->norm[i]);
        p36_gpu_tensor_free(sc->q8[i]);
    }
    p36_gpu_tensor_free(sc->embed_hidden);
    p36_gpu_tensor_free(sc->out_norm);
    p36_gpu_tensor_free(sc->cur);
    p36_gpu_tensor_free(sc->ffn_inp);
    p36_gpu_tensor_free(sc->prelude_cur);
    p36_gpu_tensor_free(sc->blocks_normed);
    p36_gpu_tensor_free(sc->bank_normed);
    p36_gpu_tensor_free(sc->msg_buf);
    p36_gpu_tensor_free(sc->attn_in_buf);
    p36_gpu_tensor_free(sc->ctrl_in);
    p36_gpu_tensor_free(sc->ctrl_h_buf);
    p36_gpu_tensor_free(sc->ctrl_out_buf);
    p36_gpu_tensor_free(sc->norm_buf);
    p36_gpu_tensor_free(sc->q8_buf);
    p36_gpu_tensor_free(sc->q_buf);
    p36_gpu_tensor_free(sc->k_buf);
    p36_gpu_tensor_free(sc->v_buf);
    p36_gpu_tensor_free(sc->r_buf);
    p36_gpu_tensor_free(sc->sinks_buf);
    p36_gpu_tensor_free(sc->gate_buf);
    p36_gpu_tensor_free(sc->k_dyn);
    p36_gpu_tensor_free(sc->v_dyn);
    p36_gpu_tensor_free(sc->attn_out);
    p36_gpu_tensor_free(sc->wo_out);
    p36_gpu_tensor_free(sc->swa_tmp_k);
    p36_gpu_tensor_free(sc->swa_tmp_v);
    p36_gpu_tensor_free(sc->router_logits);
    p36_gpu_tensor_free(sc->selected);
    p36_gpu_tensor_free(sc->router_w);
    p36_gpu_tensor_free(sc->moe_mid);
    p36_gpu_tensor_free(sc->moe_down);
    p36_gpu_tensor_free(sc->moe_out);
    p36_gpu_tensor_free(sc->harm_h_p2);
    p36_gpu_tensor_free(sc->harm_h_orb1);
    p36_gpu_tensor_free(sc->harm_b12_orb1);
    p36_gpu_tensor_free(sc->harm_b12_orb2);
    p36_gpu_tensor_free(sc->embed_stage);
    p36_gpu_tensor_free(sc->slab);
    memset(sc, 0, sizeof(*sc));
}

static bool p36_inkling2_scratch_init(p36_inkling2_scratch *sc, uint32_t cap, bool aliased) {
    memset(sc, 0, sizeof(*sc));
    const uint32_t D = 2304u;
    const uint32_t Q = 3072u;
    const uint32_t KV = 1024u;
    const uint64_t tok_embd_bytes = (uint64_t)cap * D * sizeof(float);
    const uint64_t q8_bytes = (uint64_t)cap * (D / 256u) * P36_VK_Q8_K_BYTES;
    const uint64_t h_slice_bytes = (uint64_t)cap * 64u * sizeof(float);
    const uint64_t q_bytes = (uint64_t)cap * Q * sizeof(float);
    const uint64_t kv_f32_bytes = (uint64_t)cap * KV * sizeof(float);
    const uint64_t kv_cache_bytes = (uint64_t)cap * p36_ink_kv_row_bytes();
    const uint64_t r_bytes = (uint64_t)cap * 384u * sizeof(float);
    const uint64_t sinks_bytes = (uint64_t)cap * 24u * sizeof(float);
    const uint64_t dyn_bytes = (uint64_t)cap * 32u * sizeof(float);
    const uint64_t rlog_bytes = (uint64_t)cap * 128u * sizeof(float);
    const uint64_t rw_bytes = (uint64_t)cap * 8u * sizeof(float);
    const uint64_t moe_mid_bytes = (uint64_t)cap * 8u * 1152u * sizeof(float);
    const uint64_t moe_down_bytes = (uint64_t)cap * 8u * D * sizeof(float);

    sc->cap = cap;
    sc->selected = p36_gpu_tensor_alloc((uint64_t)cap * 8u * sizeof(uint32_t));
    if (!sc->selected) goto fail;
    if (aliased) {
        sc->embed_stage = p36_gpu_tensor_alloc(tok_embd_bytes);
        if (!sc->embed_stage) goto fail;

        /* Region A: persistent across layers/passes within a forward call. */
        uint64_t off = 0;
        uint64_t o_cur = off;           off += p36_ink_align256(tok_embd_bytes);
        uint64_t o_prelude = off;       off += p36_ink_align256(tok_embd_bytes);
        uint64_t o_blocks = off;        off += p36_ink_align256(4u * tok_embd_bytes);
        uint64_t o_bank = off;          off += p36_ink_align256(4u * tok_embd_bytes);
        uint64_t o_ffn_inp = off;       off += p36_ink_align256(tok_embd_bytes);
        uint64_t reg_b = off;

        /* Region B: phase-aliased workspace.
         * - norm_buf[0..2] sits at reg_b (embed_hidden, out_norm, ctrl_in alias reg_b).
         * - q8_buf and msg_buf follow norm_buf (live through pre-attn & ctrl_ffn, dead during MoE).
         * - Sub-phase 1 (attn_in_buf + ctrl_out_buf + ctrl_h_buf) and Sub-phase 2 (Q/K/V/Attn/wo/swa_tmp)
         *   do not overlap and share b3.
         * - Sub-phase 3 (MoE: router_logits, router_w, moe_mid, moe_down, moe_out) starts right
         *   after norm[0] (reg_b + tok_embd_bytes), since norm[1..2]/q8/msg/attn are dead. */
        uint64_t o_norm = reg_b;
        uint64_t b1 = reg_b + p36_ink_align256(3u * tok_embd_bytes);
        uint64_t o_q8 = b1;             b1 += p36_ink_align256(3u * q8_bytes);
        uint64_t o_msg = b1;            b1 += p36_ink_align256(4u * tok_embd_bytes);
        uint64_t b3 = b1;

        uint64_t p1 = b3;
        uint64_t o_attn_in = p1;        p1 += p36_ink_align256(3u * tok_embd_bytes);
        uint64_t o_ctrl_out = p1;       p1 += p36_ink_align256(4u * tok_embd_bytes);
        uint64_t o_ctrl_h = p1;         p1 += p36_ink_align256(3u * h_slice_bytes);

        uint64_t p2 = b3;
        uint64_t o_q = p2;              p2 += p36_ink_align256(q_bytes);
        uint64_t o_k = p2;              p2 += p36_ink_align256(kv_f32_bytes);
        uint64_t o_v = p2;              p2 += p36_ink_align256(kv_f32_bytes);
        uint64_t o_r = p2;              p2 += p36_ink_align256(r_bytes);
        uint64_t o_sinks = p2;          p2 += p36_ink_align256(sinks_bytes);
        uint64_t o_gate = p2;           p2 += p36_ink_align256(q_bytes);
        uint64_t o_k_dyn = p2;          p2 += p36_ink_align256(dyn_bytes);
        uint64_t o_v_dyn = p2;          p2 += p36_ink_align256(dyn_bytes);
        uint64_t o_attn_out = p2;       p2 += p36_ink_align256(q_bytes);
        uint64_t o_wo_out = p2;         p2 += p36_ink_align256(tok_embd_bytes);
        uint64_t o_swa_k = p2;          p2 += p36_ink_align256(kv_cache_bytes);
        uint64_t o_swa_v = p2;          p2 += p36_ink_align256(kv_cache_bytes);

        uint64_t p3 = reg_b + p36_ink_align256(tok_embd_bytes);
        uint64_t o_rlog = p3;           p3 += p36_ink_align256(rlog_bytes);
        uint64_t o_rw = p3;             p3 += p36_ink_align256(rw_bytes);
        uint64_t o_moe_mid = p3;        p3 += p36_ink_align256(moe_mid_bytes);
        uint64_t o_moe_down = p3;       p3 += p36_ink_align256(moe_down_bytes);
        uint64_t o_moe_out = p3;        p3 += p36_ink_align256(tok_embd_bytes);

        uint64_t slab_bytes = p1;
        if (p2 > slab_bytes) slab_bytes = p2;
        if (p3 > slab_bytes) slab_bytes = p3;

        sc->slab = p36_gpu_tensor_alloc_scratch(slab_bytes);
        if (!sc->slab) goto fail;

        sc->cur = p36_gpu_tensor_view(sc->slab, o_cur, tok_embd_bytes);
        sc->prelude_cur = p36_gpu_tensor_view(sc->slab, o_prelude, tok_embd_bytes);
        sc->blocks_normed = p36_gpu_tensor_view(sc->slab, o_blocks, 4u * tok_embd_bytes);
        sc->bank_normed = p36_gpu_tensor_view(sc->slab, o_bank, 4u * tok_embd_bytes);
        sc->ffn_inp = p36_gpu_tensor_view(sc->slab, o_ffn_inp, tok_embd_bytes);

        sc->embed_hidden = p36_gpu_tensor_view(sc->slab, reg_b, tok_embd_bytes);
        sc->out_norm = p36_gpu_tensor_view(sc->slab, reg_b, tok_embd_bytes);
        sc->ctrl_in = p36_gpu_tensor_view(sc->slab, reg_b, 2u * tok_embd_bytes);
        sc->norm_buf = p36_gpu_tensor_view(sc->slab, o_norm, 3u * tok_embd_bytes);
        sc->q8_buf = p36_gpu_tensor_view(sc->slab, o_q8, 3u * q8_bytes);
        sc->msg_buf = p36_gpu_tensor_view(sc->slab, o_msg, 4u * tok_embd_bytes);

        sc->attn_in_buf = p36_gpu_tensor_view(sc->slab, o_attn_in, 3u * tok_embd_bytes);
        sc->ctrl_out_buf = p36_gpu_tensor_view(sc->slab, o_ctrl_out, 4u * tok_embd_bytes);
        sc->ctrl_h_buf = p36_gpu_tensor_view(sc->slab, o_ctrl_h, 3u * h_slice_bytes);

        sc->q_buf = p36_gpu_tensor_view(sc->slab, o_q, q_bytes);
        sc->k_buf = p36_gpu_tensor_view(sc->slab, o_k, kv_f32_bytes);
        sc->v_buf = p36_gpu_tensor_view(sc->slab, o_v, kv_f32_bytes);
        sc->r_buf = p36_gpu_tensor_view(sc->slab, o_r, r_bytes);
        sc->sinks_buf = p36_gpu_tensor_view(sc->slab, o_sinks, sinks_bytes);
        sc->gate_buf = p36_gpu_tensor_view(sc->slab, o_gate, q_bytes);
        sc->k_dyn = p36_gpu_tensor_view(sc->slab, o_k_dyn, dyn_bytes);
        sc->v_dyn = p36_gpu_tensor_view(sc->slab, o_v_dyn, dyn_bytes);
        sc->attn_out = p36_gpu_tensor_view(sc->slab, o_attn_out, q_bytes);
        sc->wo_out = p36_gpu_tensor_view(sc->slab, o_wo_out, tok_embd_bytes);
        sc->swa_tmp_k = p36_gpu_tensor_view(sc->slab, o_swa_k, kv_cache_bytes);
        sc->swa_tmp_v = p36_gpu_tensor_view(sc->slab, o_swa_v, kv_cache_bytes);

        sc->router_logits = p36_gpu_tensor_view(sc->slab, o_rlog, rlog_bytes);
        sc->router_w = p36_gpu_tensor_view(sc->slab, o_rw, rw_bytes);
        sc->moe_mid = p36_gpu_tensor_view(sc->slab, o_moe_mid, moe_mid_bytes);
        sc->moe_down = p36_gpu_tensor_view(sc->slab, o_moe_down, moe_down_bytes);
        sc->moe_out = p36_gpu_tensor_view(sc->slab, o_moe_out, tok_embd_bytes);
    } else {
        /* Separate tiny allocations for decode (cap=1, ~0.3 MiB total) so the
         * Vulkan hazard tracker never sees false aliasing between concurrent ops. */
        sc->embed_hidden = p36_gpu_tensor_alloc_scratch(tok_embd_bytes);
        sc->out_norm = p36_gpu_tensor_alloc_scratch(tok_embd_bytes);
        sc->cur = p36_gpu_tensor_alloc_scratch(tok_embd_bytes);
        sc->ffn_inp = p36_gpu_tensor_alloc_scratch(tok_embd_bytes);
        sc->prelude_cur = p36_gpu_tensor_alloc_scratch(tok_embd_bytes);
        sc->blocks_normed = p36_gpu_tensor_alloc_scratch(4u * tok_embd_bytes);
        sc->bank_normed = p36_gpu_tensor_alloc_scratch(4u * tok_embd_bytes);
        sc->msg_buf = p36_gpu_tensor_alloc_scratch(4u * tok_embd_bytes);
        sc->attn_in_buf = p36_gpu_tensor_alloc_scratch(3u * tok_embd_bytes);
        sc->ctrl_in = p36_gpu_tensor_alloc_scratch(2u * tok_embd_bytes);
        sc->ctrl_out_buf = p36_gpu_tensor_alloc_scratch(4u * tok_embd_bytes);
        sc->ctrl_h_buf = p36_gpu_tensor_alloc_scratch(3u * h_slice_bytes);
        sc->norm_buf = p36_gpu_tensor_alloc_scratch(3u * tok_embd_bytes);
        sc->q8_buf = p36_gpu_tensor_alloc_scratch(3u * q8_bytes);
        sc->q_buf = p36_gpu_tensor_alloc_scratch(q_bytes);
        sc->k_buf = p36_gpu_tensor_alloc_scratch(kv_f32_bytes);
        sc->v_buf = p36_gpu_tensor_alloc_scratch(kv_f32_bytes);
        sc->r_buf = p36_gpu_tensor_alloc_scratch(r_bytes);
        sc->sinks_buf = p36_gpu_tensor_alloc_scratch(sinks_bytes);
        sc->gate_buf = p36_gpu_tensor_alloc_scratch(q_bytes);
        sc->k_dyn = p36_gpu_tensor_alloc_scratch(dyn_bytes);
        sc->v_dyn = p36_gpu_tensor_alloc_scratch(dyn_bytes);
        sc->attn_out = p36_gpu_tensor_alloc_scratch(q_bytes);
        sc->wo_out = p36_gpu_tensor_alloc_scratch(tok_embd_bytes);
        sc->router_logits = p36_gpu_tensor_alloc_scratch(rlog_bytes);
        sc->router_w = p36_gpu_tensor_alloc_scratch(rw_bytes);
        sc->moe_mid = p36_gpu_tensor_alloc_scratch(moe_mid_bytes);
        sc->moe_down = p36_gpu_tensor_alloc_scratch(moe_down_bytes);
        sc->moe_out = p36_gpu_tensor_alloc_scratch(tok_embd_bytes);
    }

    if (!sc->embed_hidden || !sc->out_norm || !sc->cur || !sc->ffn_inp || !sc->prelude_cur ||
        !sc->blocks_normed || !sc->bank_normed || !sc->msg_buf || !sc->attn_in_buf ||
        !sc->ctrl_in || !sc->ctrl_out_buf || !sc->ctrl_h_buf || !sc->norm_buf || !sc->q8_buf ||
        !sc->q_buf || !sc->k_buf || !sc->v_buf || !sc->r_buf || !sc->sinks_buf ||
        !sc->gate_buf || !sc->k_dyn || !sc->v_dyn || !sc->attn_out || !sc->wo_out ||
        !sc->router_logits || !sc->router_w || !sc->moe_mid || !sc->moe_down || !sc->moe_out ||
        (aliased && (!sc->swa_tmp_k || !sc->swa_tmp_v))) {
        goto fail;
    }

    for (int i = 0; i < 4; i++) {
        sc->msg_view[i] = p36_gpu_tensor_view(sc->msg_buf, (uint64_t)i * tok_embd_bytes, tok_embd_bytes);
        sc->ctrl_out[i] = p36_gpu_tensor_view(sc->ctrl_out_buf, (uint64_t)i * tok_embd_bytes, tok_embd_bytes);
        if (!sc->msg_view[i] || !sc->ctrl_out[i]) goto fail;
    }
    sc->msg_view_12 = p36_gpu_tensor_view(sc->msg_buf, tok_embd_bytes, 2u * tok_embd_bytes);
    if (!sc->msg_view_12) goto fail;
    for (int i = 0; i < 3; i++) {
        sc->attn_in_view[i] = p36_gpu_tensor_view(sc->attn_in_buf, (uint64_t)i * tok_embd_bytes, tok_embd_bytes);
        sc->ctrl_h[i] = p36_gpu_tensor_view(sc->ctrl_h_buf, (uint64_t)i * h_slice_bytes, h_slice_bytes);
        sc->norm[i] = p36_gpu_tensor_view(sc->norm_buf, (uint64_t)i * tok_embd_bytes, tok_embd_bytes);
        sc->q8[i] = p36_gpu_tensor_view(sc->q8_buf, (uint64_t)i * q8_bytes, q8_bytes);
        if (!sc->attn_in_view[i] || !sc->ctrl_h[i] || !sc->norm[i] || !sc->q8[i]) goto fail;
    }
    if (g_p36_ink_harmonic_active) {
        sc->harm_h_p2     = p36_gpu_tensor_alloc(tok_embd_bytes);
        sc->harm_h_orb1   = p36_gpu_tensor_alloc(tok_embd_bytes);
        sc->harm_b12_orb1 = p36_gpu_tensor_alloc(tok_embd_bytes);
        sc->harm_b12_orb2 = p36_gpu_tensor_alloc(tok_embd_bytes);
        if (!sc->harm_h_p2 || !sc->harm_h_orb1 || !sc->harm_b12_orb1 || !sc->harm_b12_orb2) goto fail;
    }
    return true;

fail:
    p36_inkling2_scratch_free(sc);
    return false;
}

static bool p36_inkling2_vulkan_runtime_reserve_kv(p36_vulkan_runtime *rt,
                                                   uint32_t need,
                                                   uint32_t limit,
                                                   uint32_t rows) {
    if (!rt || !rt->ink || need > limit || rows > need) return false;
    p36_inkling2_runtime *ink = (p36_inkling2_runtime *)rt->ink;
    /* Full-attention KV uses 32-token contiguous blocks [slot>>5, kvh, slot&31]; align capacities to 32. */
    uint32_t need_blk = (need + 31u) & ~31u;
    uint32_t limit_blk = (limit + 31u) & ~31u;
    if (need_blk <= ink->full_kv_cap) return true;

    const uint64_t row_bytes = p36_ink_kv_row_bytes();
    uint32_t target_cap = p36_kv_next_cap(ink->full_kv_cap, need_blk, limit_blk);
    if (!target_cap) return false;
    target_cap = (target_cap + 31u) & ~31u;

    /* Free lazy prefill scratch and drain pools before growing KV to minimize peak UMA usage. */
    if (ink->prefill.cap != 0) {
        p36_gpu_synchronize();
        p36_inkling2_scratch_free(&ink->prefill);
    }
    p36_gpu_trim_scratch();

    /* Grow one full-attention layer at a time (peak extra RAM = 1 layer <= 128 MiB at 32k,
     * instead of all 8 layers = 1024 MiB). Existing KV rows remain intact on OOM. */
    uint32_t min_cap = UINT32_MAX;
    for (uint32_t il = 0; il < ink->n_logical; il++) {
        if (ink->is_swa_logical[il]) continue;
        if (ink->full_kv_layer_cap[il] >= need_blk) {
            if (ink->full_kv_layer_cap[il] < min_cap) min_cap = ink->full_kv_layer_cap[il];
            continue;
        }
        uint32_t try_cap = target_cap;
        p36_gpu_tensor *nk = p36_gpu_tensor_alloc_uninitialized((uint64_t)try_cap * row_bytes);
        p36_gpu_tensor *nv = nk ? p36_gpu_tensor_alloc_uninitialized((uint64_t)try_cap * row_bytes) : NULL;
        if ((!nk || !nv) && try_cap > need_blk) {
            p36_gpu_tensor_free(nk);
            p36_gpu_tensor_free(nv);
            p36_gpu_trim_scratch();
            try_cap = need_blk;
            nk = p36_gpu_tensor_alloc_uninitialized((uint64_t)try_cap * row_bytes);
            nv = nk ? p36_gpu_tensor_alloc_uninitialized((uint64_t)try_cap * row_bytes) : NULL;
        }
        if (!nk || !nv) {
            p36_gpu_tensor_free(nk);
            p36_gpu_tensor_free(nv);
            fprintf(stderr,
                    "p36: inkling2 KV cache OOM growing layer %u from %u to %u tokens (%.1f MiB needed)\n",
                    il, ink->full_kv_layer_cap[il], try_cap,
                    (double)(2ull * try_cap * row_bytes) / (1024.0 * 1024.0));
            return false;
        }
        if (rows > 0) {
            uint32_t copy_rows = (rows + 31u) & ~31u;
            if (copy_rows > ink->full_kv_layer_cap[il]) copy_rows = ink->full_kv_layer_cap[il];
            uint64_t copy_bytes = (uint64_t)copy_rows * row_bytes;
            if (!p36_gpu_tensor_copy(nk, 0, ink->kv_k[il], 0, copy_bytes) ||
                !p36_gpu_tensor_copy(nv, 0, ink->kv_v[il], 0, copy_bytes) ||
                !p36_gpu_synchronize()) {
                p36_gpu_tensor_free(nk);
                p36_gpu_tensor_free(nv);
                fprintf(stderr, "p36: inkling2 KV cache copy failed growing layer %u to %u tokens\n",
                        il, try_cap);
                return false;
            }
        }
        p36_gpu_tensor_free(ink->kv_k[il]);
        p36_gpu_tensor_free(ink->kv_v[il]);
        ink->kv_k[il] = nk;
        ink->kv_v[il] = nv;
        ink->full_kv_layer_cap[il] = try_cap;
        if (try_cap < min_cap) min_cap = try_cap;
    }
    if (min_cap != UINT32_MAX) ink->full_kv_cap = min_cap;
    return true;
}
#endif
