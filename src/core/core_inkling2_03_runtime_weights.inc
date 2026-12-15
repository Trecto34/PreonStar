/* Inkling-2 Vulkan runtime create/free, stage ranges, weight warm-up, embedding.
 * Split out of core_inkling2.inc (textual include, order matters: see MAP.md). */
#ifndef P36_NO_GPU
static bool p36_inkling2_vulkan_runtime_reset(p36_vulkan_runtime *rt) {
    p36_inkling2_runtime *ink = (p36_inkling2_runtime *)rt->ink;
    if (!ink) return false;
    rt->inp_q8_valid = false;
    if (ink->prefill.cap != 0) {
        p36_gpu_synchronize();
        p36_inkling2_scratch_free(&ink->prefill);
        p36_gpu_trim_scratch();
    }
    {
        bool any_grown = false;
        for (uint32_t il = 0; il < ink->n_logical; il++) {
            if (!ink->is_swa_logical[il] && ink->full_kv_layer_cap[il] > ink->full_kv_init_cap) {
                any_grown = true;
                break;
            }
        }
        if (any_grown) {
            const uint64_t kv_bytes = (uint64_t)ink->full_kv_init_cap * p36_ink_kv_row_bytes();
            p36_gpu_synchronize();
            for (uint32_t il = 0; il < ink->n_logical; il++) {
                if (ink->is_swa_logical[il] || ink->full_kv_layer_cap[il] <= ink->full_kv_init_cap) continue;
                p36_gpu_tensor_free(ink->kv_k[il]);
                p36_gpu_tensor_free(ink->kv_v[il]);
                ink->kv_k[il] = p36_gpu_tensor_alloc_uninitialized(kv_bytes);
                ink->kv_v[il] = p36_gpu_tensor_alloc_uninitialized(kv_bytes);
                if (!ink->kv_k[il] || !ink->kv_v[il]) return false;
                ink->full_kv_layer_cap[il] = ink->full_kv_init_cap;
            }
            ink->full_kv_cap = ink->full_kv_init_cap;
        }
    }
    for (uint32_t il = 0; il < ink->n_logical; il++) {
        if (!p36_gpu_tensor_zero(ink->conv_k[il]) ||
            !p36_gpu_tensor_zero(ink->conv_v[il]) ||
            !p36_gpu_tensor_zero(ink->conv_attn_post[il]) ||
            !p36_gpu_tensor_zero(ink->conv_ffn_post[il])) {
            return false;
        }
    }
    ink->harm_in_thinking = false;
    ink->harm_think_steps = 0;
    ink->harm_ema_s3 = 0.0;
    ink->harm_latched_orbit2 = false;
    return true;
}

static void p36_inkling2_vulkan_runtime_free(p36_vulkan_runtime *rt) {
    p36_inkling2_runtime *ink = (p36_inkling2_runtime *)rt->ink;
    if (ink) {
        for (uint32_t il = 0; il < ink->n_logical; il++) {
            p36_gpu_tensor_free(ink->kv_k[il]);
            p36_gpu_tensor_free(ink->kv_v[il]);
            p36_gpu_tensor_free(ink->conv_k[il]);
            p36_gpu_tensor_free(ink->conv_v[il]);
            p36_gpu_tensor_free(ink->conv_attn_post[il]);
            p36_gpu_tensor_free(ink->conv_ffn_post[il]);
        }
        p36_inkling2_scratch_free(&ink->decode);
        p36_inkling2_scratch_free(&ink->prefill);
        free(ink);
        rt->ink = NULL;
    }
    p36_gpu_tensor_free(rt->hidden);
    p36_gpu_tensor_free(rt->embed_stage[0]);
    p36_gpu_tensor_free(rt->embed_stage[1]);
    p36_gpu_tensor_free(rt->norm);
    p36_gpu_tensor_free(rt->last_h);
    p36_gpu_tensor_free(rt->logits);
    p36_gpu_tensor_free(rt->top2[0]);
    p36_gpu_tensor_free(rt->top2[1]);
    p36_gpu_tensor_free(rt->topk8);
    p36_gpu_tensor_free(rt->topk64);
    p36_gpu_tensor_free(rt->minp_pack);
    free(rt);
}

static p36_vulkan_runtime *p36_inkling2_vulkan_runtime_create(int ctx_size, uint32_t prefill_cap) {
    p36_vulkan_runtime *rt = xcalloc(1, sizeof(*rt));
    p36_inkling2_runtime *ink = xcalloc(1, sizeof(*ink));
    ink->pool_slot = -1;
    rt->ink = ink;
    if (prefill_cap < 1u) prefill_cap = 1u;
    if (prefill_cap > 4096u) prefill_cap = 4096u;
    rt->prefill_cap = prefill_cap;
    ink->prefill_cap = prefill_cap;
    ink->full_kv_limit = (uint32_t)ctx_size;
    uint32_t init_cap = (uint32_t)ctx_size < 2048u ? (uint32_t)ctx_size : 2048u;
    ink->full_kv_init_cap = (init_cap + 31u) & ~31u;
    ink->full_kv_cap = ink->full_kv_init_cap;
    ink->swa_kv_cap = 1024u;
    ink->harm_share_cache = g_p36_ink_share_cache;
    ink->n_logical = g_p36_ink_share_cache ? 24u : (g_p36_ink_n_logical ? g_p36_ink_n_logical : 48u);

    const uint32_t D = 2304u;
    const uint32_t KV = 1024u;

    /* Common rt buffers expected by p36 session/sampling (decode-sized embed_stage: 9 KiB each) */
    rt->embed_stage[0] = p36_gpu_tensor_alloc((uint64_t)D * sizeof(float));
    rt->embed_stage[1] = p36_gpu_tensor_alloc((uint64_t)D * sizeof(float));
    rt->last_h = p36_gpu_tensor_alloc_scratch((uint64_t)D * sizeof(float));
    rt->logits = p36_gpu_tensor_alloc((uint64_t)201024u * sizeof(float));
    rt->top2[0] = p36_gpu_tensor_alloc(2u * sizeof(uint32_t));
    rt->top2[1] = p36_gpu_tensor_alloc(2u * sizeof(uint32_t));
    rt->topk8 = p36_gpu_tensor_alloc(16u * sizeof(float));
    rt->topk64 = p36_gpu_tensor_alloc(128u * sizeof(float));
    rt->minp_pack = p36_gpu_tensor_alloc(((uint64_t)P36_N_VOCAB * 2u + 4u) * sizeof(uint32_t));
    if (!rt->embed_stage[0] || !rt->embed_stage[1] || !rt->last_h ||
        !rt->logits || !rt->top2[0] || !rt->top2[1] || !rt->topk8 || !rt->minp_pack) {
        goto fail;
    }

    /* Permanent decode scratch (cap=1, ~0.3 MiB); prefill scratch is allocated lazily on n_tok > 1. */
    if (!p36_inkling2_scratch_init(&ink->decode, 1u, false)) goto fail;

    /* Per-logical-layer KV cache (int8 or F16, see p36_ink_kv_row_bytes) and shortconv state (F32, 3 history slots). */
    uint32_t coda_start = (ink->n_logical > 12u) ? (ink->n_logical - 6u) : 18u;
    for (uint32_t il = 0; il < ink->n_logical; il++) {
        uint32_t ip;
        if (ink->n_logical <= 24u) ip = il;
        else if (il < 6u) ip = il;
        else if (il < coda_start) ip = 6u + ((il - 6u) % 12u);
        else ip = 18u + (il - coda_start);
        bool is_swa = ((ip % 6u) != 5u);
        ink->is_swa_logical[il] = is_swa;
        uint32_t cap = is_swa ? ink->swa_kv_cap : ink->full_kv_cap;
        if (!is_swa) ink->full_kv_layer_cap[il] = cap;
        uint64_t kv_bytes = (uint64_t)cap * p36_ink_kv_row_bytes();
        ink->kv_k[il] = p36_gpu_tensor_alloc_uninitialized(kv_bytes);
        ink->kv_v[il] = p36_gpu_tensor_alloc_uninitialized(kv_bytes);
        ink->conv_k[il] = p36_gpu_tensor_alloc(3u * KV * sizeof(float));
        ink->conv_v[il] = p36_gpu_tensor_alloc(3u * KV * sizeof(float));
        ink->conv_attn_post[il] = p36_gpu_tensor_alloc(3u * D * sizeof(float));
        ink->conv_ffn_post[il] = p36_gpu_tensor_alloc(3u * D * sizeof(float));
        if (!ink->kv_k[il] || !ink->kv_v[il] || !ink->conv_k[il] || !ink->conv_v[il] ||
            !ink->conv_attn_post[il] || !ink->conv_ffn_post[il]) {
            goto fail;
        }
    }

    if (!p36_inkling2_vulkan_runtime_reset(rt)) {
        fprintf(stderr, "p36: inkling2 runtime reset failed\n");
        goto fail;
    }
    return rt;

fail:
    fprintf(stderr, "p36: inkling2 runtime alloc failed (ctx=%d prefill=%u)\n", ctx_size, prefill_cap);
    p36_inkling2_vulkan_runtime_free(rt);
    return NULL;
}

/* Build the decode kernels' F16 loop-controller weights up front (byte sizes
 * match the decode wrappers' cache keys). Failure only means decode converts
 * lazily on first use. */
static bool p36_inkling2_stage_has_loop(const p36_inkling2_hparams *hp,
                                        uint32_t il_start, uint32_t il_end) {
    uint32_t loop_span = hp->loop_count * (hp->loop_end - hp->loop_start);
    uint32_t loop_logical_end = hp->loop_start + loop_span;
    return il_start < loop_logical_end && il_end > hp->loop_start;
}

static bool p36_inkling2_phys_layer_in_stage(const p36_inkling2_hparams *hp, uint32_t ip,
                                             uint32_t il_start, uint32_t il_end) {
    if (ip < hp->loop_start) {
        return ip >= il_start && ip < il_end;
    }
    if (ip < hp->loop_end) {
        return p36_inkling2_stage_has_loop(hp, il_start, il_end);
    }
    uint32_t shift = (hp->loop_count - 1u) * (hp->loop_end - hp->loop_start);
    uint32_t il = ip + shift;
    return il >= il_start && il < il_end;
}

static bool p36_inkling2_tensor_in_range(const p36_inkling2_hparams *hp, const p36_inkling2_weights *w,
                                         const p36_tensor *t, uint32_t s0, uint32_t s1) {
    if (t == w->token_embd || t == w->token_embd_norm) return s0 == 0u;
    if (t == w->output || t == w->output_norm || t == w->output_res_query) return s1 >= hp->n_logical_layer;
    if (t == w->loop_res_query || t == w->loop_kv_res_query) return p36_inkling2_stage_has_loop(hp, s0, s1);
    if (t->name.len > 4 && memcmp(t->name.ptr, "blk.", 4) == 0) {
        uint32_t ip = 0;
        uint64_t pos = 4;
        while (pos < t->name.len && t->name.ptr[pos] >= '0' && t->name.ptr[pos] <= '9') {
            ip = ip * 10u + (uint32_t)(t->name.ptr[pos] - '0');
            pos++;
        }
        if (pos > 4 && pos < t->name.len && t->name.ptr[pos] == '.' && ip < hp->n_phys_layer) {
            return p36_inkling2_phys_layer_in_stage(hp, ip, s0, s1);
        }
    }
    return false;
}

static bool p36_inkling2_tensor_in_stage(const p36_engine *e, const p36_tensor *t) {
    const p36_inkling2_hparams *hp = (const p36_inkling2_hparams *)e->ink_hparams;
    const p36_inkling2_weights *w = (const p36_inkling2_weights *)e->ink_weights;
    if (!hp || !w || e->stage_il_end <= e->stage_il_start) return true;
    const bool is_head = t == w->output || t == w->output_norm || t == w->output_res_query;
    if (is_head && e->stage_drop_head) return false;
    if (is_head && e->stage_keep_head) return true;
    if (p36_inkling2_tensor_in_range(hp, w, t, e->stage_il_start, e->stage_il_end)) return true;
    return e->stage_il2_end > e->stage_il2_start &&
           p36_inkling2_tensor_in_range(hp, w, t, e->stage_il2_start, e->stage_il2_end);
}

static void p36_inkling2_warm_f16_weights(const p36_engine *e) {
    const p36_inkling2_hparams *hp = (const p36_inkling2_hparams *)e->ink_hparams;
    const p36_inkling2_weights *w = (const p36_inkling2_weights *)e->ink_weights;
    if (!hp || !w || hp->loop_count <= 1) return;
    if (e->stage_il_end > e->stage_il_start && !p36_inkling2_stage_has_loop(hp, e->stage_il_start, e->stage_il_end)) return;
    const uint64_t dr = (uint64_t)hp->n_embd * hp->loop_gate_rank * sizeof(float);
    for (uint32_t ip = hp->loop_start; ip < hp->loop_end; ip++) {
        const p36_inkling2_layer_weights *l = &w->layer[ip];
        for (int k = 0; k < 4; k++) {
            if (!l->loop_down[k] || !l->loop_forget[k] || !l->loop_gain[k]) continue;
            p36_gpu_inkling2_f16_weight_warm(e->model.map, e->model.size, l->loop_down[k]->abs_offset, 2u * dr);
            p36_gpu_inkling2_f16_weight_warm(e->model.map, e->model.size, l->loop_forget[k]->abs_offset, dr);
            p36_gpu_inkling2_f16_weight_warm(e->model.map, e->model.size, l->loop_gain[k]->abs_offset, dr);
        }
    }
}

static bool p36_inkling2_embed_tokens_host(const p36_model *m, const p36_tensor *t,
                                           const int *tokens, uint32_t n_tok,
                                           uint32_t n_embd, uint32_t n_vocab,
                                           p36_gpu_tensor *dst) {
    float *p = p36_gpu_tensor_contents_named(dst, "submit_wait_embed_tokens");
    if (!p) return false;
    for (uint32_t i = 0; i < n_tok; i++) {
        if (tokens[i] < 0 || tokens[i] >= (int)n_vocab) return false;
        float *row = p + (uint64_t)i * n_embd;
        if (!p36_tensor_row_to_float(m, t, (uint64_t)tokens[i], row, n_embd)) return false;
        if (t->hadamard_inverse) p36_hadamard_inverse_host(row, n_embd);
    }
    return true;
}

static bool p36_inkling2_control_vk(const p36_model *m,
                                    const p36_inkling2_layer_weights *l,
                                    const p36_inkling2_hparams *hp,
                                    p36_inkling2_scratch *sc,
                                    p36_gpu_tensor *out,
                                    const p36_gpu_tensor *cur,
                                    const p36_gpu_tensor *msg,
                                    int mod,
                                    uint32_t n_tok) {
    bool down_ok;
    if (n_tok <= 4u) {
        down_ok = p36_gpu_inkling2_control_prep_down_batch_tensor(
                      sc->ctrl_h[0], m->map, m->size,
                      l->loop_down[mod]->abs_offset,
                      cur, msg, n_tok, hp->n_embd, hp->loop_gate_rank,
                      hp->n_embd, hp->n_embd, hp->loop_gate_rank) != 0;
        if (down_ok) {
            return p36_gpu_inkling2_control_gate_decode_batch_tensor(
                       out, m->map, m->size,
                       l->loop_forget[mod]->abs_offset,
                       l->loop_gain[mod]->abs_offset,
                       sc->ctrl_h[0], cur, msg,
                       n_tok, hp->n_embd, hp->loop_gate_rank,
                       hp->n_embd, hp->n_embd, hp->loop_gate_rank, hp->n_embd) != 0;
        }
        return false;
    } else {
        down_ok = p36_gpu_inkling2_control_prep_tensor(sc->ctrl_in, cur, msg, n_tok, hp->n_embd) &&
                  ((n_tok >= 16u && l->loop_down[mod]->type == P36_TENSOR_F32 && (hp->loop_gate_rank % 64u) == 0u)
                       ? (p36_gpu_inkling2_f32_gemm_tensor(sc->ctrl_h[0], m->map, m->size,
                                                           l->loop_down[mod]->abs_offset,
                                                           sc->ctrl_in, 2u * hp->n_embd, hp->loop_gate_rank, n_tok) != 0)
                       : p36_gpu_tensor_matmul_scaled(m, l->loop_down[mod], sc->ctrl_in, sc->ctrl_h[0],
                                                      2u * hp->n_embd, hp->loop_gate_rank, n_tok, 1.0f));
    }
    return down_ok &&
           p36_gpu_inkling2_control_gate_tensor(out, m->map, m->size,
                                                l->loop_forget[mod]->abs_offset,
                                                l->loop_gain[mod]->abs_offset,
                                                sc->ctrl_h[0], cur, msg,
                                                n_tok, hp->n_embd, hp->loop_gate_rank);
}

/* Row-descriptor forward.  One descriptor = one session's state (KV, conv
 * histories) plus the token rows that belong to it.  Single-session prefill or
 * decode passes ONE descriptor with n_tok rows; batched decode passes N
 * descriptors with one row each (row r = scratch row r).  Every op that only
 * reads weights runs once over all rows; the five ops that read or write
 * per-session state (conv_kv_store, clip_qr, attention + SWA commit,
 * attn_post conv, ffn_post conv) run once per descriptor. */
#define P36_INK_BATCH_MAX 4u

typedef struct {
    p36_inkling2_runtime *ink;  /* this session's KV + conv state */
    uint32_t pos0;              /* position of the descriptor's first row */
    uint32_t n_tok;             /* rows in this descriptor (1 in batched decode) */
    int ghost_of;               /* -1 = live row; >= 0 = E3 filler that mirrors row ghost_of */
} p36_ink_row;

/* Per-row views of the scratch buffers that the per-descriptor ops touch. */
enum {
    P36_INK_RV_Q, P36_INK_RV_K, P36_INK_RV_V, P36_INK_RV_R, P36_INK_RV_SINKS,
    P36_INK_RV_GATE, P36_INK_RV_KDYN, P36_INK_RV_VDYN, P36_INK_RV_ATTN_OUT,
    P36_INK_RV_WO_OUT, P36_INK_RV_CUR, P36_INK_RV_FFN_INP, P36_INK_RV_MOE_OUT,
    P36_INK_RV_COUNT
};

typedef struct {
    const p36_model *m;
    const p36_inkling2_hparams *hp;
    const p36_inkling2_weights *w;
    p36_inkling2_scratch *sc;
    const p36_ink_row *row;
    uint32_t n_row;
    uint32_t n_tok;                              /* scratch rows in use */
    p36_gpu_tensor *(*rv)[P36_INK_BATCH_MAX];    /* [P36_INK_RV_*][row]; used only when n_row > 1 */
    uint32_t n_core;
    uint32_t n_blocks;
    uint32_t prelude_n_blocks;
    uint32_t bank_n;
    bool skip_head;                              /* stop at n_logical_layer before the final mix and LM head (P36_STAGE_NO_HEAD) */
    void *pool;                                  /* p36_ink_pool of the engine, NULL = every layer runs here */
    p36_ink_harmonic_sidecar *harm;              /* Adaptive-Harmonic sidecar (NULL when off) */
} p36_ink_fwd;

static inline p36_gpu_tensor *p36_ink_rv(const p36_ink_fwd *f, p36_gpu_tensor *base,
                                         int kind, uint32_t r) {
    return f->n_row == 1u ? base : f->rv[kind][r];
}

/* E3 filler rows copy their live row's per-descriptor output, so the
 * row-parallel kernels see N finite rows and no session state is written twice. */
static bool p36_ink_ghost_copy(const p36_ink_fwd *f, p36_gpu_tensor *base, uint64_t row_bytes) {
    if (f->n_row <= 1u) return true;
    for (uint32_t r = 0; r < f->n_row; r++) {
        int src = f->row[r].ghost_of;
        if (src < 0) continue;
        if (!p36_gpu_tensor_copy(base, (uint64_t)r * row_bytes, base, (uint64_t)src * row_bytes, row_bytes))
            return false;
    }
    return true;
}

#define INK_CHK(expr, tag) do { if (!(expr)) { fprintf(stderr, "p36: inkling2 fail at %s (il=%u ip=%u n_tok=%u)\n", (tag), il, ip, n_tok); return false; } } while (0)
#endif
