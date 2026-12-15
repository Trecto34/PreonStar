/* Inkling-2 layer rows, stage rows, pool forward, forward_tokens.
 * Split out of core_inkling2.inc (textual include, order matters: see MAP.md). */
#ifndef P36_NO_GPU
static bool p36_inkling2_layer_rows(p36_ink_fwd *f, uint32_t il) {
    const p36_model *m = f->m;
    const p36_inkling2_hparams *hp = f->hp;
    const p36_inkling2_weights *w = f->w;
    p36_inkling2_scratch *sc = f->sc;
    const uint32_t n_tok = f->n_tok;
    const uint32_t n_core = f->n_core;
    const uint32_t D = hp->n_embd;
    const uint32_t Q = hp->n_head * hp->n_head_dim;
    const uint32_t KV = hp->n_head_kv * hp->n_head_dim;
    const uint32_t state_stride = sc->cap * D;
    const float inv_sqrt_5 = 1.0f / sqrtf(5.0f);
    const float inv_sqrt_9 = 1.0f / 3.0f;
    const float attn_scale = 1.0f / sqrtf((float)hp->n_head_dim);
    uint32_t n_blocks = f->n_blocks;
    uint32_t prelude_n_blocks = f->prelude_n_blocks;
    uint32_t bank_n = f->bank_n;

    uint32_t ip;
    int pass = -1;
    if (n_core > 0 && il >= hp->loop_start && il < hp->loop_start + n_core * hp->loop_count) {
        pass = (int)((il - hp->loop_start) / n_core);
        ip = hp->loop_start + ((il - hp->loop_start) % n_core);
    } else if (n_core > 0 && il >= hp->loop_start + n_core * hp->loop_count) {
        ip = hp->loop_end + (il - (hp->loop_start + n_core * hp->loop_count));
    } else {
        ip = il;
    }

    const p36_inkling2_layer_weights *l = &w->layer[ip];
    const bool is_swa = hp->is_swa[ip];
    const uint32_t cache_il = (f->harm && f->harm->share_cache) ? ip : il;

    /* Loop boundary handling */
    if (n_core > 0 && ip == hp->loop_start && pass >= 0) {
        if (pass == 0) {
            prelude_n_blocks = n_blocks;
            INK_CHK(p36_gpu_copy_f32_tensor(sc->prelude_cur, sc->cur, n_tok * D), "prelude_copy");
        } else {
            bank_n = 0;
            for (uint32_t bi = prelude_n_blocks + 1u; bi < n_blocks; bi++) {
                uint64_t src_off = (uint64_t)bi * state_stride * sizeof(float);
                uint64_t dst_off = (uint64_t)bank_n * state_stride * sizeof(float);
                INK_CHK(p36_gpu_tensor_copy(sc->bank_normed, dst_off, sc->blocks_normed, src_off,
                                            (uint64_t)n_tok * D * sizeof(float)), "bank_copy");
                bank_n++;
            }
            INK_CHK(p36_gpu_inkling2_mix_tensor(sc->bank_normed, sc->cur, m->map, m->size,
                                                0, 0, NULL, n_tok, D, 0, 1, 0, 0,
                                                state_stride, state_stride, bank_n), "bank_push");
            bank_n++;
            n_blocks = prelude_n_blocks;
            INK_CHK(p36_gpu_copy_f32_tensor(sc->cur, sc->prelude_cur, n_tok * D), "prelude_restore");
        }
    }

    /* Compute loop messages for pass > 0 */
    if (pass > 0) {
        if (l->loop_msg_query) {
            INK_CHK(p36_gpu_inkling2_mix_tensor(sc->bank_normed, sc->cur, m->map, m->size,
                                                l->loop_msg_query->abs_offset, l->loop_msg_query->bytes,
                                                sc->msg_buf, n_tok, D, bank_n, 0, 4, 0,
                                                state_stride, state_stride, 0xffffffffu), "loop_msg");
        } else {
            uint32_t row = 2u * (ip - hp->loop_start);
            INK_CHK(p36_gpu_inkling2_mix_tensor(sc->bank_normed, sc->cur, m->map, m->size,
                                                w->loop_res_query->abs_offset, w->loop_res_query->bytes,
                                                sc->msg_view[0], n_tok, D, bank_n, 0, 1, row,
                                                state_stride, state_stride, 0xffffffffu), "loop_msg0");
            INK_CHK(p36_gpu_inkling2_mix_tensor(sc->bank_normed, sc->cur, m->map, m->size,
                                                w->loop_res_query->abs_offset, w->loop_res_query->bytes,
                                                sc->msg_view[3], n_tok, D, bank_n, 0, 1, row + 1u,
                                                state_stride, state_stride, 0xffffffffu), "loop_msg3");
            INK_CHK(p36_gpu_inkling2_mix_tensor(sc->bank_normed, sc->cur, m->map, m->size,
                                                w->loop_kv_res_query->abs_offset, w->loop_kv_res_query->bytes,
                                                sc->msg_view_12, n_tok, D, bank_n, 0, 2, row,
                                                state_stride, state_stride, 0xffffffffu), "loop_msg12");
        }
    }

    /* Zero-copy inpSA: sc->cur is untouched until FFN mix overwrites sc->cur */
    p36_gpu_tensor *inp_sa_t = sc->cur;

    /* Depth-residual mix + loop control + RMSNorm + Q8_K for attention inputs */
    p36_gpu_tensor *n_in[3];
    p36_gpu_tensor *q8_in[3];
    if (is_swa && pass <= 0 && l->attn_res_query) {
        /* Fused mix + RMSNorm + Q8_K (1 dispatch instead of 3!) */
        INK_CHK(p36_gpu_inkling2_mix_norm_tensor(sc->blocks_normed, inp_sa_t, m->map, m->size,
                                                 l->attn_res_query->abs_offset, l->attn_res_query->bytes,
                                                 l->attn_norm->abs_offset,
                                                 sc->norm[0], sc->q8[0], n_tok, D, n_blocks, 1,
                                                 state_stride, hp->rms_eps), "attn_mix_norm_q8");
        n_in[0] = n_in[1] = n_in[2] = sc->norm[0];
        q8_in[0] = q8_in[1] = q8_in[2] = sc->q8[0];
    } else {
        p36_gpu_tensor *inp[3] = { inp_sa_t, inp_sa_t, inp_sa_t };
        if (l->attn_res_query) {
            uint32_t n_q = is_swa ? 1u : 3u;
            INK_CHK(p36_gpu_inkling2_mix_tensor(sc->blocks_normed, inp_sa_t, m->map, m->size,
                                                l->attn_res_query->abs_offset, l->attn_res_query->bytes,
                                                sc->attn_in_buf, n_tok, D, n_blocks, 1, n_q, 0,
                                                state_stride, state_stride, 0xffffffffu), "attn_mix");
            if (is_swa) {
                inp[0] = inp[1] = inp[2] = sc->attn_in_view[0];
            } else {
                inp[0] = sc->attn_in_view[0];
                inp[1] = sc->attn_in_view[1];
                inp[2] = sc->attn_in_view[2];
            }
        }
        if (pass > 0) {
            if (n_tok <= 4u) {
                /* Fused 3-way Q/K/V loop controllers (1..4 rows): 2 dispatches instead of 6! */
                uint32_t cur_str = is_swa ? 0u : state_stride;
                uint32_t h_str = sc->cap * 64u;
                const p36_gpu_tensor *ctrl_cur = is_swa ? inp[0] : sc->attn_in_buf;
                INK_CHK(p36_gpu_inkling2_control_prep_down3_batch_tensor(
                            sc->ctrl_h_buf, m->map, m->size,
                            l->loop_down[0]->abs_offset, l->loop_down[1]->abs_offset, l->loop_down[2]->abs_offset,
                            ctrl_cur, sc->msg_buf, n_tok, D, hp->loop_gate_rank,
                            cur_str, state_stride, h_str,
                            D, D, hp->loop_gate_rank), "ctrl_pd3");
                INK_CHK(p36_gpu_inkling2_control_gate3_decode_batch_tensor(
                            sc->ctrl_out_buf, m->map, m->size,
                            l->loop_forget[0]->abs_offset, l->loop_gain[0]->abs_offset,
                            l->loop_forget[1]->abs_offset, l->loop_gain[1]->abs_offset,
                            l->loop_forget[2]->abs_offset, l->loop_gain[2]->abs_offset,
                            sc->ctrl_h_buf, ctrl_cur, sc->msg_buf, n_tok, D, hp->loop_gate_rank,
                            cur_str, state_stride, h_str, state_stride,
                            D, D, hp->loop_gate_rank, D), "ctrl_g3");
                inp[0] = sc->ctrl_out[0];
                inp[1] = sc->ctrl_out[1];
                inp[2] = sc->ctrl_out[2];
            } else {
                for (int j = 0; j < 3; j++) {
                    INK_CHK(p36_inkling2_control_vk(m, l, hp, sc, sc->ctrl_out[j], inp[j], sc->msg_view[j], j, n_tok), "ctrl_qkv");
                    inp[j] = sc->ctrl_out[j];
                }
            }
        }
        if (is_swa && pass <= 0) {
            INK_CHK(p36_gpu_inkling2_rms_norm_q8k_tensor(sc->norm[0], sc->q8[0], inp[0],
                                                         m->map, m->size, l->attn_norm->abs_offset,
                                                         D, n_tok, hp->rms_eps), "attn_norm_q8_swa");
            n_in[0] = n_in[1] = n_in[2] = sc->norm[0];
            q8_in[0] = q8_in[1] = q8_in[2] = sc->q8[0];
        } else if (n_tok == 1u) {
            const p36_tensor *nw[3] = {
                is_swa ? l->attn_norm : l->attn_q_inp_norm,
                is_swa ? l->attn_norm : l->attn_k_inp_norm,
                is_swa ? l->attn_norm : l->attn_v_inp_norm,
            };
            p36_gpu_tensor *inp_base = (pass > 0) ? sc->ctrl_out_buf : sc->attn_in_buf;
            INK_CHK(p36_gpu_inkling2_rms_norm_q8k3_tensor(
                        sc->norm_buf, sc->q8_buf, inp_base, m->map, m->size,
                        nw[0]->abs_offset, nw[1]->abs_offset, nw[2]->abs_offset,
                        D, state_stride, sc->cap * (D / 256u), hp->rms_eps), "attn_norm_q8_3");
            for (int j = 0; j < 3; j++) {
                n_in[j] = sc->norm[j];
                q8_in[j] = sc->q8[j];
            }
        } else {
            const p36_tensor *nw[3] = {
                is_swa ? l->attn_norm : l->attn_q_inp_norm,
                is_swa ? l->attn_norm : l->attn_k_inp_norm,
                is_swa ? l->attn_norm : l->attn_v_inp_norm,
            };
            for (int j = 0; j < 3; j++) {
                INK_CHK(p36_gpu_inkling2_rms_norm_q8k_tensor(sc->norm[j], sc->q8[j], inp[j],
                                                             m->map, m->size, nw[j]->abs_offset,
                                                             D, n_tok, hp->rms_eps), "attn_norm_q8_3");
                n_in[j] = sc->norm[j];
                q8_in[j] = sc->q8[j];
            }
        }
    }

    /* Attention projections */
    bool fused_gate = false;
    if (n_tok <= 4u &&
        l->attn_q->type == P36_TENSOR_Q4_K && l->attn_k->type == P36_TENSOR_Q4_K &&
        l->attn_v->type == P36_TENSOR_Q4_K && l->attn_rel->type == P36_TENSOR_Q4_K &&
        p36_gpu_inkling2_qkv_rel_q4k_decode_batch_tensor(sc->q_buf, sc->k_buf, sc->v_buf, sc->r_buf,
                                                         m->map, m->size,
                                                         l->attn_q->abs_offset, l->attn_k->abs_offset,
                                                         l->attn_v->abs_offset, l->attn_rel->abs_offset,
                                                         q8_in[0], q8_in[1], q8_in[2],
                                                         n_tok, D, Q, KV, KV, hp->n_head * hp->n_relative,
                                                         (D / 256u) * 74u, Q, KV, KV, hp->n_head * hp->n_relative)) {
        /* Fused 0%-tail Q4_K decode: Q + K + V + rel in 1 dispatch! (-144 disp/tok) */
    } else if (n_tok == 1u &&
        l->attn_q->type == P36_TENSOR_Q6_K && l->attn_k->type == P36_TENSOR_Q6_K &&
        l->attn_v->type == P36_TENSOR_Q6_K && l->attn_rel->type == P36_TENSOR_Q6_K &&
        p36_gpu_inkling2_qkv_rel_q6k_decode_tensor(sc->q_buf, sc->k_buf, sc->v_buf, sc->r_buf,
                                                   m->map, m->size,
                                                   l->attn_q->abs_offset, l->attn_k->abs_offset,
                                                   l->attn_v->abs_offset, l->attn_rel->abs_offset,
                                                   q8_in[0], q8_in[1], q8_in[2],
                                                   D, Q, KV, KV, hp->n_head * hp->n_relative)) {
        /* Fused 0%-tail Q6_K decode: Q + K + V + rel in 1 dispatch! (-144 disp/tok) */
    } else {
        if (n_tok <= 4u &&
            l->attn_q->type == P36_TENSOR_Q8_0 && l->attn_gate->type == P36_TENSOR_Q8_0 &&
            p36_gpu_matmul_q8_0_f32b_pair_batch(sc->q_buf, sc->gate_buf, m->map, m->size,
                                                l->attn_q->abs_offset, l->attn_gate->abs_offset,
                                                n_in[0], n_tok, D, Q, Q, 1.0f, 1.0f, D, Q, Q)) {
            fused_gate = true;
        } else {
            INK_CHK(p36_gpu_tensor_matmul_q8_or_float_scaled(m, l->attn_q, n_in[0], q8_in[0], sc->q_buf, D, Q, n_tok, 1.0f), "attn_q");
        }
        if (n_tok <= 4u && n_in[1] == n_in[2] &&
            l->attn_k->type == P36_TENSOR_Q8_0 && l->attn_v->type == P36_TENSOR_Q8_0 &&
            p36_gpu_matmul_q8_0_f32b_pair_batch(sc->k_buf, sc->v_buf, m->map, m->size,
                                                l->attn_k->abs_offset, l->attn_v->abs_offset,
                                                n_in[1], n_tok, D, KV, KV, 1.0f, 1.0f, D, KV, KV)) {
            /* Fused Q8_0 pair: attn_k + attn_v on SWA pass 0 */
        } else {
            INK_CHK(p36_gpu_tensor_matmul_q8_or_float_scaled(m, l->attn_k, n_in[1], q8_in[1], sc->k_buf, D, KV, n_tok, 1.0f), "attn_k");
            INK_CHK(p36_gpu_tensor_matmul_q8_or_float_scaled(m, l->attn_v, n_in[2], q8_in[2], sc->v_buf, D, KV, n_tok, 1.0f), "attn_v");
        }
        INK_CHK(p36_gpu_tensor_matmul_q8_or_float_scaled(m, l->attn_rel, n_in[0], q8_in[0], sc->r_buf, D, hp->n_head * hp->n_relative, n_tok, 1.0f), "attn_rel");
    }
    if (fused_gate) {
        INK_CHK(p36_gpu_tensor_matmul_q8_or_float_scaled(m, l->attn_sink_proj, n_in[0], q8_in[0], sc->sinks_buf, D, hp->n_head, n_tok, 1.0f), "attn_sink");
    } else if (n_tok <= 4u &&
        l->attn_gate->type == P36_TENSOR_Q8_0 && l->attn_sink_proj->type == P36_TENSOR_Q8_0 &&
        p36_gpu_matmul_q8_0_f32b_pair_batch(sc->gate_buf, sc->sinks_buf, m->map, m->size,
                                            l->attn_gate->abs_offset, l->attn_sink_proj->abs_offset,
                                            n_in[0], n_tok, D, Q, hp->n_head,
                                            1.0f, 1.0f, D, Q, hp->n_head)) {
        /* Fused Q8_0 pair: attn_gate + attn_sink_proj in 1 dispatch! (-48 disp/tok) */
    } else {
        INK_CHK(p36_gpu_tensor_matmul_q8_or_float_scaled(m, l->attn_gate, n_in[0], q8_in[0], sc->gate_buf, D, Q, n_tok, 1.0f), "attn_gate");
        INK_CHK(p36_gpu_tensor_matmul_q8_or_float_scaled(m, l->attn_sink_proj, n_in[0], q8_in[0], sc->sinks_buf, D, hp->n_head, n_tok, 1.0f), "attn_sink");
    }
    if (!is_swa) {
        INK_CHK(p36_gpu_tensor_matmul_q8_or_float_scaled(m, l->attn_k_conv_proj, n_in[1], q8_in[1], sc->k_dyn, D, hp->n_conv * hp->n_head_kv, n_tok, 1.0f), "k_dyn");
        INK_CHK(p36_gpu_tensor_matmul_q8_or_float_scaled(m, l->attn_v_conv_proj, n_in[2], q8_in[2], sc->v_dyn, D, hp->n_conv * hp->n_head_kv, n_tok, 1.0f), "v_dyn");
    }

    /* Per-descriptor: K/V short-conv + KV store, Q/R clip, attention, SWA commit.
     * These read or write the session's own state at the session's own position. */
    const float kv_conv_scale = is_swa ? inv_sqrt_5 : inv_sqrt_9;
    const bool batch_clip = (n_tok >= 2u && n_tok <= 4u && f->n_row == n_tok);
    if (batch_clip) {
        uint32_t pos_arr[4] = { 0, 0, 0, 0 };
        for (uint32_t r = 0; r < n_tok; r++) {
            uint32_t src_r = (f->row[r].ghost_of >= 0) ? (uint32_t)f->row[r].ghost_of : r;
            pos_arr[r] = f->row[src_r].pos0;
        }
        INK_CHK(p36_gpu_inkling2_clip_qr_batch_tensor(sc->q_buf, sc->r_buf, m->map, m->size,
                                                      l->attn_q_clip->abs_offset, l->attn_q_clip->bytes,
                                                      l->attn_rel_clip->abs_offset, l->attn_rel_clip->bytes,
                                                      hp->n_head, n_tok, pos_arr, is_swa ? 0u : 1u,
                                                      hp->qk_clip, hp->rel_clip,
                                                      hp->log_scale_floor, hp->log_scale_alpha), "clip_qr_b");
    }
    for (uint32_t r = 0; r < f->n_row; r++) {
        const p36_ink_row *rd = &f->row[r];
        if (rd->ghost_of >= 0) continue;
        p36_inkling2_runtime *ink = rd->ink;
        const uint32_t rn = rd->n_tok;
        const uint32_t pos0 = rd->pos0;
        const uint32_t kv_cap = is_swa ? ink->swa_kv_cap : ink->full_kv_cap;
        p36_gpu_tensor *q_r = p36_ink_rv(f, sc->q_buf, P36_INK_RV_Q, r);
        p36_gpu_tensor *k_r = p36_ink_rv(f, sc->k_buf, P36_INK_RV_K, r);
        p36_gpu_tensor *v_r = p36_ink_rv(f, sc->v_buf, P36_INK_RV_V, r);
        p36_gpu_tensor *r_r = p36_ink_rv(f, sc->r_buf, P36_INK_RV_R, r);
        p36_gpu_tensor *sinks_r = p36_ink_rv(f, sc->sinks_buf, P36_INK_RV_SINKS, r);
        p36_gpu_tensor *gate_r = p36_ink_rv(f, sc->gate_buf, P36_INK_RV_GATE, r);
        p36_gpu_tensor *kdyn_r = p36_ink_rv(f, sc->k_dyn, P36_INK_RV_KDYN, r);
        p36_gpu_tensor *vdyn_r = p36_ink_rv(f, sc->v_dyn, P36_INK_RV_VDYN, r);
        p36_gpu_tensor *ao_r = p36_ink_rv(f, sc->attn_out, P36_INK_RV_ATTN_OUT, r);

        /* Fused K/V short-conv + K clip + V rmsnorm + F16 KV store (1 dispatch instead of 3!)
         * For SWA prefill (rn > 1), stage new chunk in swa_tmp_k/v so swa_kv_cap=1024
         * ring slots aren't overwritten before attn_prefill reads past keys. */
        const bool swa_stage = is_swa && (rn > 1u);
        INK_CHK(p36_gpu_inkling2_conv_kv_store_tensor(k_r, v_r, m->map, m->size,
                                                      l->attn_k_conv->abs_offset, l->attn_v_conv->abs_offset,
                                                      ink->conv_k[cache_il], ink->conv_v[cache_il],
                                                      is_swa ? NULL : kdyn_r, is_swa ? NULL : vdyn_r,
                                                      swa_stage ? sc->swa_tmp_k : ink->kv_k[cache_il],
                                                      swa_stage ? sc->swa_tmp_v : ink->kv_v[cache_il],
                                                      hp->n_head_kv, rn,
                                                      swa_stage ? 0u : pos0,
                                                      kv_cap,
                                                      swa_stage ? 2u : (is_swa ? 1u : 0u),
                                                      kv_conv_scale, hp->qk_clip), "conv_kv");

        /* Fused Q clip + R clip (1 dispatch instead of 2!) */
        if (!batch_clip) {
            INK_CHK(p36_gpu_inkling2_clip_qr_tensor(q_r, r_r, m->map, m->size,
                                                    l->attn_q_clip->abs_offset, l->attn_q_clip->bytes,
                                                    l->attn_rel_clip->abs_offset, l->attn_rel_clip->bytes,
                                                    hp->n_head, rn, pos0, is_swa ? 0u : 1u,
                                                    hp->qk_clip, hp->rel_clip,
                                                    hp->log_scale_floor, hp->log_scale_alpha), "clip_qr");
        }

        /* FlashAttention + fused sigmoid gate */
        if (!batch_clip) {
            INK_CHK(p36_gpu_inkling2_attn_tensor(ao_r, q_r, r_r,
                                                 m->map, m->size, l->attn_rel_bias->abs_offset, l->attn_rel_bias->bytes,
                                                 sinks_r, gate_r, ink->kv_k[cache_il], ink->kv_v[cache_il],
                                                 swa_stage ? sc->swa_tmp_k : NULL, swa_stage ? sc->swa_tmp_v : NULL,
                                                 hp->n_head, hp->n_head_kv, rn, pos0, kv_cap,
                                                 is_swa ? 1u : 0u, hp->n_relative_extent, attn_scale), "attn");
        }

        /* Commit staged SWA prefill K/V into the 1024-slot ring buffer */
        if (swa_stage) {
            /* Only the last swa_kv_cap rows of the chunk survive in the ring. For rn <= swa_kv_cap
             * (cnt == rn, src_off == 0) this is identical to the original commit. */
            uint32_t cnt = rn > ink->swa_kv_cap ? ink->swa_kv_cap : rn;
            uint32_t src_off = rn - cnt;
            uint32_t start = (pos0 + src_off) & (ink->swa_kv_cap - 1u);
            uint32_t first = ink->swa_kv_cap - start;
            if (first > cnt) first = cnt;
            uint64_t kv_row_bytes = p36_ink_kv_row_bytes();
            INK_CHK(p36_gpu_tensor_copy(ink->kv_k[cache_il], (uint64_t)start * kv_row_bytes,
                                        sc->swa_tmp_k, (uint64_t)src_off * kv_row_bytes, (uint64_t)first * kv_row_bytes), "swa_commit_k1");
            INK_CHK(p36_gpu_tensor_copy(ink->kv_v[cache_il], (uint64_t)start * kv_row_bytes,
                                        sc->swa_tmp_v, (uint64_t)src_off * kv_row_bytes, (uint64_t)first * kv_row_bytes), "swa_commit_v1");
            if (cnt > first) {
                uint32_t second = cnt - first;
                INK_CHK(p36_gpu_tensor_copy(ink->kv_k[cache_il], 0, sc->swa_tmp_k,
                                            (uint64_t)(src_off + first) * kv_row_bytes, (uint64_t)second * kv_row_bytes), "swa_commit_k2");
                INK_CHK(p36_gpu_tensor_copy(ink->kv_v[cache_il], 0, sc->swa_tmp_v,
                                            (uint64_t)(src_off + first) * kv_row_bytes, (uint64_t)second * kv_row_bytes), "swa_commit_v2");
            }
        }
    }
    if (batch_clip) {
        const p36_gpu_tensor *ck[4] = { NULL, NULL, NULL, NULL };
        const p36_gpu_tensor *cv[4] = { NULL, NULL, NULL, NULL };
        uint32_t pos_a[4] = { 0, 0, 0, 0 };
        uint32_t cap_a[4] = { 0, 0, 0, 0 };
        uint32_t amask = 0u;
        for (uint32_t r = 0; r < n_tok; r++) {
            const p36_ink_row *rd = &f->row[r];
            if (rd->ghost_of >= 0) continue;
            amask |= (1u << r);
            ck[r] = rd->ink->kv_k[cache_il];
            cv[r] = rd->ink->kv_v[cache_il];
            pos_a[r] = rd->pos0;
            cap_a[r] = is_swa ? rd->ink->swa_kv_cap : rd->ink->full_kv_cap;
        }
        INK_CHK(p36_gpu_inkling2_attn_decode_batch_tensor(
                    sc->attn_out, sc->q_buf, sc->r_buf,
                    m->map, m->size, l->attn_rel_bias->abs_offset, l->attn_rel_bias->bytes,
                    sc->sinks_buf, sc->gate_buf, ck, cv,
                    hp->n_head, hp->n_head_kv, n_tok, pos_a, cap_a, amask,
                    is_swa ? 1u : 0u, hp->n_relative_extent, attn_scale), "attn_dec_b");
    }
    INK_CHK(p36_ink_ghost_copy(f, sc->attn_out, (uint64_t)Q * sizeof(float)), "ghost_attn");

    /* Output projection */
    if (n_tok <= 4u && l->attn_output->type == P36_TENSOR_Q4_K &&
        p36_gpu_inkling2_wo_q4k_decode_batch_tensor(sc->wo_out, m->map, m->size,
                                                    l->attn_output->abs_offset, sc->attn_out, n_tok, Q, D, Q, D)) {
        /* Direct F32->Q4_K decode: eliminates 40 quantize_q8_k dispatches + barriers/tok */
    } else {
        INK_CHK(p36_gpu_tensor_matmul_scaled(m, l->attn_output, sc->attn_out, sc->wo_out, Q, D, n_tok, 1.0f), "attn_out");
    }

    /* Block residual boundary + attn_post_conv + FFN mix (+ optional ffn_norm) */
    if (n_tok == 1u) {
        /* n_tok == 1 implies exactly one descriptor (single-session decode). */
        p36_inkling2_runtime *ink = f->row[0].ink;
        bool is_boundary = ((ip % hp->attn_res_block_size) == 0u);
        uint32_t push_slot = is_boundary ? n_blocks : 0xffffffffu;
        uint32_t has_res = is_boundary ? 0u : 1u;
        INK_CHK(p36_gpu_inkling2_post_attn_mix_tensor(sc->blocks_normed, sc->wo_out, inp_sa_t,
                                                      m->map, m->size,
                                                      l->attn_post_conv->abs_offset, ink->conv_attn_post[cache_il],
                                                      sc->ffn_inp,
                                                      l->ffn_res_query->abs_offset, l->ffn_res_query->bytes,
                                                      l->ffn_norm->abs_offset, pass <= 0,
                                                      pass <= 0 ? sc->norm[0] : sc->cur,
                                                      D, n_blocks, state_stride, push_slot, has_res,
                                                      inv_sqrt_5, hp->rms_eps), "post_attn_mix");
        if (is_boundary) n_blocks++;
        if (pass > 0) {
            INK_CHK(p36_inkling2_control_vk(m, l, hp, sc, sc->ctrl_out[3], sc->cur, sc->msg_view[3], 3, 1u), "ctrl_ffn_1");
            INK_CHK(p36_gpu_inkling2_rms_norm_q8k_tensor(sc->norm[0], NULL, sc->ctrl_out[3], m->map, m->size,
                                                         l->ffn_norm->abs_offset, D, 1u, hp->rms_eps), "ffn_norm_1");
        }
    } else {
        const bool is_boundary = ((ip % hp->attn_res_block_size) == 0u);
        if (is_boundary) {
            INK_CHK(p36_gpu_inkling2_mix_tensor(sc->blocks_normed, inp_sa_t, m->map, m->size,
                                                0, 0, NULL, n_tok, D, 0, 1, 0, 0,
                                                state_stride, state_stride, n_blocks), "blk_push");
            n_blocks++;
        }
        for (uint32_t r = 0; r < f->n_row; r++) {
            const p36_ink_row *rd = &f->row[r];
            if (rd->ghost_of >= 0) continue;
            p36_gpu_tensor *ffn_r = p36_ink_rv(f, sc->ffn_inp, P36_INK_RV_FFN_INP, r);
            p36_gpu_tensor *wo_r = p36_ink_rv(f, sc->wo_out, P36_INK_RV_WO_OUT, r);
            p36_gpu_tensor *cur_r = p36_ink_rv(f, sc->cur, P36_INK_RV_CUR, r);
            if (is_boundary) {
                INK_CHK(p36_gpu_inkling2_conv_tensor(ffn_r, wo_r, m->map, m->size,
                                                     l->attn_post_conv->abs_offset, rd->ink->conv_attn_post[cache_il],
                                                     NULL, NULL, D, rd->n_tok, 0, 0, inv_sqrt_5), "post_conv_b");
            } else {
                INK_CHK(p36_gpu_inkling2_conv_tensor(ffn_r, wo_r, m->map, m->size,
                                                     l->attn_post_conv->abs_offset, rd->ink->conv_attn_post[cache_il],
                                                     NULL, cur_r, D, rd->n_tok, 0, 0, inv_sqrt_5), "post_conv");
            }
        }
        INK_CHK(p36_ink_ghost_copy(f, sc->ffn_inp, (uint64_t)D * sizeof(float)), "ghost_post_conv");
        if (pass <= 0) {
            INK_CHK(p36_gpu_inkling2_mix_norm_tensor(sc->blocks_normed, sc->ffn_inp, m->map, m->size,
                                                     l->ffn_res_query->abs_offset, l->ffn_res_query->bytes,
                                                     l->ffn_norm->abs_offset,
                                                     sc->norm[0], NULL, n_tok, D, n_blocks, 1,
                                                     state_stride, hp->rms_eps), "ffn_mix_norm");
        } else {
            INK_CHK(p36_gpu_inkling2_mix_tensor(sc->blocks_normed, sc->ffn_inp, m->map, m->size,
                                                l->ffn_res_query->abs_offset, l->ffn_res_query->bytes,
                                                sc->cur, n_tok, D, n_blocks, 1, 1, 0,
                                                state_stride, state_stride, 0xffffffffu), "ffn_mix");
            INK_CHK(p36_inkling2_control_vk(m, l, hp, sc, sc->ctrl_out[3], sc->cur, sc->msg_view[3], 3, n_tok), "ctrl_ffn");
            INK_CHK(p36_gpu_inkling2_rms_norm_q8k_tensor(sc->norm[0], NULL, sc->ctrl_out[3], m->map, m->size,
                                                         l->ffn_norm->abs_offset, D, n_tok, hp->rms_eps), "ffn_norm");
        }
    }

    /* MoE router + top-k + gate_up/SITU + down + ffn_post_conv + residual add */
    if (n_tok >= 16u && l->ffn_gate_inp->type == P36_TENSOR_F32 && (hp->n_expert % 64u) == 0u) {
        INK_CHK(p36_gpu_inkling2_f32_gemm_tensor(sc->router_logits, m->map, m->size,
                                                 l->ffn_gate_inp->abs_offset,
                                                 sc->norm[0], D, hp->n_expert, n_tok), "router_gemm");
    } else {
        INK_CHK(p36_gpu_tensor_matmul_scaled(m, l->ffn_gate_inp, sc->norm[0], sc->router_logits, D, hp->n_expert, n_tok, 1.0f), "router_mm");
    }
    INK_CHK(p36_gpu_inkling2_router_topk_tensor(sc->selected, sc->router_w, sc->router_logits,
                                                m->map, m->size,
                                                l->exp_probs_b ? l->exp_probs_b->abs_offset : 0,
                                                l->exp_probs_b != NULL,
                                                n_tok, hp->n_expert, hp->n_expert_used, hp->expert_weights_scale), "router_topk");
    /* The fused decode reduce+conv (n_tok == 1) reads the one descriptor's ffn_post
     * state; the multi-row path leaves conv_state unused and convolves per descriptor below. */
    if (m->is_bcq) {
        if (n_tok == 1u) {
            INK_CHK(p36_gpu_bcq_ink_moe_ffn(sc->cur, sc->norm[0], sc->selected, sc->router_w,
                                            ip, 1u, hp->n_expert_used,
                                            hp->situ_beta, hp->situ_linear_beta,
                                            m->map, m->size, l->ffn_post_conv->abs_offset,
                                            f->row[0].ink->conv_ffn_post[cache_il], sc->ffn_inp, inv_sqrt_5), "bcq_ink_moe_1");
        } else {
            INK_CHK(p36_gpu_bcq_ink_moe_ffn(sc->moe_out, sc->norm[0], sc->selected, sc->router_w,
                                            ip, n_tok, hp->n_expert_used,
                                            hp->situ_beta, hp->situ_linear_beta,
                                            NULL, 0, 0, NULL, NULL, 0.0f), "bcq_ink_moe");
            for (uint32_t r = 0; r < f->n_row; r++) {
                const p36_ink_row *rd = &f->row[r];
                if (rd->ghost_of >= 0) continue;
                p36_gpu_tensor *cur_r = p36_ink_rv(f, sc->cur, P36_INK_RV_CUR, r);
                p36_gpu_tensor *moe_r = p36_ink_rv(f, sc->moe_out, P36_INK_RV_MOE_OUT, r);
                p36_gpu_tensor *ffn_r = p36_ink_rv(f, sc->ffn_inp, P36_INK_RV_FFN_INP, r);
                INK_CHK(p36_gpu_inkling2_conv_tensor(cur_r, moe_r, m->map, m->size,
                                                     l->ffn_post_conv->abs_offset, rd->ink->conv_ffn_post[cache_il],
                                                     NULL, ffn_r, D, rd->n_tok, 0, 0, inv_sqrt_5), "conv_ffn_bcq");
            }
            INK_CHK(p36_ink_ghost_copy(f, sc->cur, (uint64_t)D * sizeof(float)), "ghost_conv_ffn_bcq");
        }
    } else if (n_tok >= 2u && n_tok <= 4u && f->n_row == n_tok) {
        p36_gpu_tensor *cs[4] = { NULL, NULL, NULL, NULL };
        for (uint32_t r = 0; r < n_tok; r++) {
            if (f->row[r].ghost_of < 0) cs[r] = f->row[r].ink->conv_ffn_post[cache_il];
        }
        INK_CHK(p36_gpu_inkling2_moe_ffn_decode_batch_tensor(
                    sc->cur, sc->moe_mid, sc->moe_down,
                    m->map, m->size,
                    l->ffn_gate_up_exps->abs_offset, l->ffn_gate_up_exps->type, l->ffn_gate_up_exps->bytes,
                    l->ffn_gate_up_exps_scale ? l->ffn_gate_up_exps_scale->abs_offset : 0,
                    l->ffn_gate_up_exps_scale != NULL,
                    l->ffn_down_exps->abs_offset, l->ffn_down_exps->type, l->ffn_down_exps->bytes,
                    l->ffn_down_exps_scale ? l->ffn_down_exps_scale->abs_offset : 0,
                    l->ffn_down_exps_scale != NULL,
                    l->ffn_post_conv->abs_offset, cs, sc->ffn_inp, inv_sqrt_5,
                    sc->norm[0], sc->selected, sc->router_w,
                    n_tok, D, hp->n_ff_exp, D, hp->n_expert, hp->n_expert_used,
                    hp->situ_beta, hp->situ_linear_beta), "moe_ffn_dec_b");
        INK_CHK(p36_ink_ghost_copy(f, sc->cur, (uint64_t)D * sizeof(float)), "ghost_conv_ffn");
    } else {
        INK_CHK(p36_gpu_inkling2_moe_ffn_tensor(n_tok == 1u ? sc->cur : sc->moe_out,
                                                sc->moe_mid, sc->moe_down,
                                                m->map, m->size,
                                                l->ffn_gate_up_exps->abs_offset, l->ffn_gate_up_exps->type, l->ffn_gate_up_exps->bytes,
                                                l->ffn_gate_up_exps_scale ? l->ffn_gate_up_exps_scale->abs_offset : 0,
                                                l->ffn_gate_up_exps_scale != NULL,
                                                l->ffn_down_exps->abs_offset, l->ffn_down_exps->type, l->ffn_down_exps->bytes,
                                                l->ffn_down_exps_scale ? l->ffn_down_exps_scale->abs_offset : 0,
                                                l->ffn_down_exps_scale != NULL,
                                                l->ffn_post_conv->abs_offset, f->row[0].ink->conv_ffn_post[cache_il], sc->ffn_inp, inv_sqrt_5,
                                                sc->norm[0], sc->selected, sc->router_w,
                                                n_tok, D, hp->n_ff_exp, D, hp->n_expert, hp->n_expert_used,
                                                hp->situ_beta, hp->situ_linear_beta), "moe_ffn");
        if (n_tok > 1u) {
            for (uint32_t r = 0; r < f->n_row; r++) {
                const p36_ink_row *rd = &f->row[r];
                if (rd->ghost_of >= 0) continue;
                p36_gpu_tensor *cur_r = p36_ink_rv(f, sc->cur, P36_INK_RV_CUR, r);
                p36_gpu_tensor *moe_r = p36_ink_rv(f, sc->moe_out, P36_INK_RV_MOE_OUT, r);
                p36_gpu_tensor *ffn_r = p36_ink_rv(f, sc->ffn_inp, P36_INK_RV_FFN_INP, r);
                INK_CHK(p36_gpu_inkling2_conv_tensor(cur_r, moe_r, m->map, m->size,
                                                     l->ffn_post_conv->abs_offset, rd->ink->conv_ffn_post[cache_il],
                                                     NULL, ffn_r, D, rd->n_tok, 0, 0, inv_sqrt_5), "conv_ffn");
            }
            INK_CHK(p36_ink_ghost_copy(f, sc->cur, (uint64_t)D * sizeof(float)), "ghost_conv_ffn");
        }
    }

    f->n_blocks = n_blocks;
    f->prelude_n_blocks = prelude_n_blocks;
    f->bank_n = bank_n;
    return true;
}

/* Embed (+ token_embd_norm), all logical layers, final mix_norm, LM head.
 * stage: host-visible [n_tok, D] embedding stage. */
/* Logical layers [il_start, il_end) of the forward.  il_start == 0 embeds the tokens first;
 * il_start > 0 expects the caller to have restored the cut state into f->sc (cur,
 * blocks_normed, f->n_blocks).  il_end == n_logical_layer runs the final mix, output norm and
 * LM head; il_end < n_logical_layer stops with the cut state left in f->sc.  A cut is legal
 * only where p36_inkling2_cut_legal() says so: the loop core's per-pass state (prelude_cur,
 * bank_normed, bank_n) is rebuilt inside the core and is never carried across a cut. */
static bool p36_inkling2_stage_rows(p36_ink_fwd *f,
                                    uint32_t il_start, uint32_t il_end,
                                    const int *tokens,
                                    const float *embeddings,
                                    p36_gpu_tensor *stage,
                                    p36_gpu_tensor *logits_out,
                                    bool logits_all_rows) {
    const p36_model *m = f->m;
    const p36_inkling2_hparams *hp = f->hp;
    const p36_inkling2_weights *w = f->w;
    p36_inkling2_scratch *sc = f->sc;
    const uint32_t n_tok = f->n_tok;
    const uint32_t D = hp->n_embd;
    const uint32_t state_stride = sc->cap * D;

    /* 1. Embed (host mmap row lookup — avoids 248.5 MiB GPU embedding copy) + token_embd_norm */
    if (il_start == 0) {
        uint32_t il = 0, ip = 0;
        if (embeddings) {
            /* Raw vision embeddings bypass token_embd_norm (matches llama-inkling2). */
            INK_CHK(p36_gpu_tensor_write(stage, 0, embeddings, (uint64_t)n_tok * D * sizeof(float)), "embed_write");
            INK_CHK(p36_gpu_copy_f32_tensor(sc->cur, stage, n_tok * D), "embed_copy_raw");
        } else {
            INK_CHK(p36_inkling2_embed_tokens_host(m, w->token_embd, tokens, n_tok, D, hp->n_vocab_padded, stage), "embed_tokens");
            INK_CHK(p36_gpu_copy_f32_tensor(sc->embed_hidden, stage, n_tok * D), "embed_copy");
            INK_CHK(p36_gpu_inkling2_rms_norm_q8k_tensor(sc->cur, NULL, sc->embed_hidden, m->map, m->size,
                                                         w->token_embd_norm->abs_offset, D, n_tok, hp->rms_eps), "tok_norm");
        }
    }

    if (il_start == 0) {
        f->n_blocks = 0;
        f->prelude_n_blocks = 0;
        f->bank_n = 0;
    }
    f->n_core = hp->loop_count > 1 ? (hp->loop_end - hp->loop_start) : 0;

    if (f->harm && il_start == 0u && il_end == hp->n_logical_layer && f->n_row == 1u &&
        hp->loop_count == 6u && f->n_core == 12u) {
        p36_ink_harmonic_sidecar *harm = f->harm;
        p36_inkling2_runtime *ink = f->row[0].ink;
        const uint32_t pos0 = f->row[0].pos0;
        const uint32_t core_start = hp->loop_start;   /* 6 */
        const uint32_t pass1_end  = core_start + 2u * f->n_core; /* 30 */
        const uint32_t pass2_end  = core_start + 3u * f->n_core; /* 42 */
        const uint32_t orb2_end   = core_start + 6u * f->n_core; /* 78 */
        const uint32_t b12_p2_il  = core_start + 2u * f->n_core + 6u; /* 36 (pass 2, ip=12) */
        const uint32_t b12_p5_il  = core_start + 5u * f->n_core + 6u; /* 72 (pass 5, ip=12) */
        const uint64_t tok_bytes  = (uint64_t)n_tok * D * sizeof(float);

        /* Prelude (0..5) + Pass 0 (6..17) + Pass 1 (18..29) */
        for (uint32_t il = 0u; il < pass1_end; il++) {
            if (!p36_inkling2_layer_rows(f, il)) return false;
        }
        if (!p36_gpu_copy_f32_tensor(sc->harm_h_p2, sc->cur, n_tok * D)) return false;

        /* Pass 2 (30..41), capturing raw b12 right before ip=12 (il=36) */
        for (uint32_t il = pass1_end; il < pass2_end; il++) {
            if (il == b12_p2_il) {
                if (!p36_gpu_copy_f32_tensor(sc->harm_b12_orb1, sc->cur, n_tok * D)) return false;
            }
            if (!p36_inkling2_layer_rows(f, il)) return false;
        }
        if (!p36_gpu_copy_f32_tensor(sc->harm_h_orb1, sc->cur, n_tok * D)) return false;

        /* Decide Orbit-1 halt (T=3) vs Orbit-2 escalation (T=6). */
        const bool is_decode = (n_tok == 1u && pos0 > 0u);
        bool run_orbit2 = true;
        if (harm->mode == P36_INK_HARM_PHASE_LATCH) {
            if (!is_decode) {
                ink->harm_in_thinking = p36_ink_harm_scan_phase(
                    harm, tokens, n_tok, ink->harm_in_thinking, pos0 > 0u);
                ink->harm_think_steps = 0;
                ink->harm_ema_s3 = 0.0;
                ink->harm_latched_orbit2 = false;
                run_orbit2 = false;
            } else {
                float *h2_buf = xmalloc(tok_bytes);
                float *h3_buf = xmalloc(tok_bytes);
                bool rok = p36_gpu_tensor_read(sc->harm_h_p2, 0, h2_buf, tok_bytes) &&
                           p36_gpu_tensor_read(sc->harm_h_orb1, 0, h3_buf, tok_bytes);
                if (!rok) { free(h2_buf); free(h3_buf); return false; }
                double num2 = 0.0, den2 = 0.0;
                for (uint32_t i = 0; i < D; i++) {
                    double d = (double)h3_buf[i] - (double)h2_buf[i];
                    num2 += d * d;
                    den2 += (double)h2_buf[i] * (double)h2_buf[i];
                }
                free(h2_buf); free(h3_buf);
                double s3 = sqrt(num2) / (sqrt(den2) + 1.0e-6);

                if (tokens) {
                    int tok = tokens[0];
                    if (tok == harm->think_enter_id) {
                        ink->harm_in_thinking = true;
                        ink->harm_think_steps = 0;
                        ink->harm_ema_s3 = 0.0;
                        ink->harm_latched_orbit2 = false;
                    } else if (p36_ink_harm_is_exit_token(harm, tok)) {
                        ink->harm_in_thinking = false;
                        ink->harm_think_steps = 0;
                        ink->harm_ema_s3 = 0.0;
                        ink->harm_latched_orbit2 = false;
                    }
                }
                if (ink->harm_in_thinking) {
                    ink->harm_think_steps++;
                    int64_t step = ink->harm_think_steps;
                    double ema = (step == 1) ? s3 : ((1.0 - (double)harm->ema_alpha) * ink->harm_ema_s3 + (double)harm->ema_alpha * s3);
                    ink->harm_ema_s3 = ema;
                    if (!ink->harm_latched_orbit2 && step >= (int64_t)harm->warmup_tokens) {
                        if (ema > (double)harm->tau3 ||
                            (harm->hard_latch_steps > 0 && step >= (int64_t)harm->hard_latch_steps)) {
                            ink->harm_latched_orbit2 = true;
                            harm->latched_reqs++;
                        }
                    }
                }
                run_orbit2 = (ink->harm_in_thinking && ink->harm_latched_orbit2);
                harm->decode_toks++;
                harm->s3_sum += s3;
                if (run_orbit2) harm->orbit2_toks++;
                else harm->orbit1_toks++;
            }
        } else if (harm->mode == P36_INK_HARM_ADAPTIVE) {
            if (!is_decode && !harm->adapt_prefill) {
                run_orbit2 = false;
            } else {
                float *h2_buf = xmalloc(tok_bytes);
                float *h3_buf = xmalloc(tok_bytes);
                bool rok = p36_gpu_tensor_read(sc->harm_h_p2, 0, h2_buf, tok_bytes) &&
                           p36_gpu_tensor_read(sc->harm_h_orb1, 0, h3_buf, tok_bytes);
                if (!rok) { free(h2_buf); free(h3_buf); return false; }
                bool any_act = false;
                double s3_last = 0.0;
                for (uint32_t t = 0; t < n_tok; t++) {
                    double num2 = 0.0, den2 = 0.0;
                    const float *a = h3_buf + (size_t)t * D;
                    const float *b = h2_buf + (size_t)t * D;
                    for (uint32_t i = 0; i < D; i++) {
                        double d = (double)a[i] - (double)b[i];
                        num2 += d * d;
                        den2 += (double)b[i] * (double)b[i];
                    }
                    s3_last = sqrt(num2) / (sqrt(den2) + 1.0e-6);
                    if (s3_last > (double)harm->tau3) any_act = true;
                }
                free(h2_buf); free(h3_buf);
                run_orbit2 = any_act;
                if (is_decode) {
                    harm->decode_toks++;
                    harm->s3_sum += s3_last;
                    if (run_orbit2) harm->orbit2_toks++;
                    else harm->orbit1_toks++;
                }
            }
        } else if (is_decode) {
            harm->decode_toks++;
            harm->orbit2_toks++;
        }

        if (!run_orbit2) {
            /* Fixed-Point Continuation Law: mirror Pass-2 KV & causal-shift ShortConv states into Passes 3, 4, 5. */
            if (!harm->share_cache) {
                const uint32_t KV = hp->n_head_kv * hp->n_head_dim;
                const uint32_t wph = (uint32_t)(p36_ink_kv_row_bytes() / (hp->n_head_kv * 4u));
                const uint32_t shift = (n_tok >= 3u) ? 3u : n_tok;
                for (uint32_t p_dst = 3u; p_dst < 6u; p_dst++) {
                    for (uint32_t off = 0u; off < f->n_core; off++) {
                        const uint32_t ip = core_start + off;
                        const uint32_t src_il = core_start + 2u * f->n_core + off;
                        const uint32_t dst_il = core_start + p_dst * f->n_core + off;
                        const bool swa = hp->is_swa[ip];
                        const uint32_t kv_cap = swa ? ink->swa_kv_cap : ink->full_kv_cap;
                        if (!p36_gpu_inkling2_harmonic_copy_kv_tensor(
                                ink->kv_k[src_il], ink->kv_v[src_il],
                                ink->kv_k[dst_il], ink->kv_v[dst_il],
                                hp->n_head_kv, n_tok, pos0, kv_cap, swa ? 1u : 0u, wph) ||
                            !p36_gpu_inkling2_harmonic_shift_conv_tensor(ink->conv_k[src_il], ink->conv_k[dst_il], KV, shift) ||
                            !p36_gpu_inkling2_harmonic_shift_conv_tensor(ink->conv_v[src_il], ink->conv_v[dst_il], KV, shift) ||
                            !p36_gpu_inkling2_harmonic_shift_conv_tensor(ink->conv_attn_post[src_il], ink->conv_attn_post[dst_il], D, shift) ||
                            !p36_gpu_inkling2_harmonic_shift_conv_tensor(ink->conv_ffn_post[src_il], ink->conv_ffn_post[dst_il], D, shift)) {
                            fprintf(stderr, "p36: inkling2 harmonic twin-copy failed (p=%u off=%u)\n", p_dst, off);
                            return false;
                        }
                    }
                }
            }
        } else {
            /* Orbit 2: Passes 3, 4, 5 (42..77), capturing raw b12 right before pass 5 ip=12 (il=72) */
            for (uint32_t il = pass2_end; il < orb2_end; il++) {
                if (il == b12_p5_il) {
                    if (!p36_gpu_copy_f32_tensor(sc->harm_b12_orb2, sc->cur, n_tok * D)) return false;
                }
                if (!p36_inkling2_layer_rows(f, il)) return false;
            }
            if (harm->has_weights) {
                float *h1_buf = xmalloc(tok_bytes);
                float *b1_buf = xmalloc(tok_bytes);
                float *h2_buf = xmalloc(tok_bytes);
                float *b2_buf = xmalloc(tok_bytes);
                float *ho_buf = xmalloc(tok_bytes);
                float *bo_buf = xmalloc(tok_bytes);
                bool ok = p36_gpu_copy_f32_tensor(sc->harm_h_p2, sc->cur, n_tok * D) &&
                          p36_gpu_tensor_read(sc->harm_h_orb1,   0, h1_buf, tok_bytes) &&
                          p36_gpu_tensor_read(sc->harm_b12_orb1, 0, b1_buf, tok_bytes) &&
                          p36_gpu_tensor_read(sc->harm_h_p2,     0, h2_buf, tok_bytes) &&
                          p36_gpu_tensor_read(sc->harm_b12_orb2, 0, b2_buf, tok_bytes);
                if (ok) {
                    for (uint32_t t = 0; t < n_tok; t++) {
                        const size_t off = (size_t)t * D;
                        p36_ink_harm_mix_token(harm, h1_buf + off, b1_buf + off,
                                               h2_buf + off, b2_buf + off,
                                               ho_buf + off, bo_buf + off);
                    }
                    const uint64_t blk2_off = 2ull * (uint64_t)state_stride * sizeof(float);
                    ok = p36_gpu_tensor_write(sc->harm_h_orb1,   0, ho_buf, tok_bytes) &&
                         p36_gpu_tensor_write(sc->harm_b12_orb1, 0, bo_buf, tok_bytes) &&
                         p36_gpu_tensor_copy(sc->cur, 0, sc->harm_h_orb1, 0, tok_bytes) &&
                         p36_gpu_tensor_copy(sc->blocks_normed, blk2_off, sc->harm_b12_orb1, 0, tok_bytes);
                }
                free(h1_buf); free(b1_buf); free(h2_buf); free(b2_buf);
                free(ho_buf); free(bo_buf);
                if (!ok) {
                    fprintf(stderr, "p36: inkling2 harmonic mix_orbit2 failed\n");
                    return false;
                }
            }
        }

        /* Coda (78..83) */
        for (uint32_t il = orb2_end; il < il_end; il++) {
            if (!p36_inkling2_layer_rows(f, il)) return false;
        }
    } else {
        for (uint32_t il = il_start; il < il_end; il++) {
            if (!p36_inkling2_layer_rows(f, il)) return false;
        }
    }

    /* Final fused depth-residual mix + output_norm (+ Q8_K on decode!) */
    if (il_end == hp->n_logical_layer && !f->skip_head) {
        uint32_t il = hp->n_logical_layer, ip = 0;
        p36_gpu_tensor *out_q8 = (n_tok == 1u && logits_out) ? sc->q8[0] : NULL;
        INK_CHK(p36_gpu_inkling2_mix_norm_tensor(sc->blocks_normed, sc->cur, m->map, m->size,
                                                 w->output_res_query->abs_offset, w->output_res_query->bytes,
                                                 w->output_norm->abs_offset,
                                                 sc->out_norm, out_q8, n_tok, D, f->n_blocks, 1,
                                                 state_stride, hp->rms_eps), "out_mix_norm");

        /* Final LM head projection + softcapping */
        if (logits_out) {
            p36_gpu_tensor *last = NULL;
            const p36_gpu_tensor *out_in = sc->out_norm;
            uint32_t rows = n_tok;
            if (!logits_all_rows && n_tok > 1u) {
                last = p36_gpu_tensor_view(sc->out_norm, (uint64_t)(n_tok - 1u) * D * sizeof(float), (uint64_t)D * sizeof(float));
                out_in = last;
                rows = 1u;
            }
            bool ok = out_in && (out_q8
                ? p36_gpu_tensor_matmul_q8_or_float_scaled(m, w->output, out_in, out_q8, logits_out,
                                                           D, hp->n_vocab_padded, 1u, 1.0f)
                : p36_gpu_tensor_matmul_scaled(m, w->output, out_in, logits_out,
                                               D, hp->n_vocab_padded, rows, 1.0f));
            p36_gpu_tensor_free(last);
            INK_CHK(ok, "lm_head");
            if (hp->final_logit_softcapping > 0.0f) {
                /* Rows are n_vocab_padded apart; cover every row's real
                 * vocab (the padded tail in between is capped harmlessly).
                 * rows == 1 is unchanged: exactly n_vocab_unpadded. */
                const uint32_t cap_n = (rows - 1u) * hp->n_vocab_padded + hp->n_vocab_unpadded;
                INK_CHK(p36_gpu_inkling2_softcap_tensor(logits_out, cap_n, hp->final_logit_softcapping), "softcap");
            }
        }
    }
    return true;
}

static bool p36_ink_pool_forward(p36_ink_fwd *f, const int *tokens, const float *embeddings, p36_gpu_tensor *stage,
                                 p36_gpu_tensor *logits_out, bool all_rows);

/* Full forward: every layer on this process, or the pool client when the engine has one. */
static bool p36_inkling2_forward_rows(p36_ink_fwd *f,
                                      const int *tokens,
                                      const float *embeddings,
                                      p36_gpu_tensor *stage,
                                      p36_gpu_tensor *logits_out,
                                      bool logits_all_rows) {
    if (f->pool) return p36_ink_pool_forward(f, tokens, embeddings, stage, logits_out, logits_all_rows);
    return p36_inkling2_stage_rows(f, 0u, f->hp->n_logical_layer, tokens, embeddings, stage,
                                   logits_out, logits_all_rows);
}

static bool p36_forward_tokens_inkling2_vulkan(p36_session *s,
                                               const int *tokens,
                                               const float *embeddings,
                                               uint32_t n_tok,
                                               uint32_t pos0,
                                               p36_gpu_tensor *logits_out,
                                               bool logits_all_rows) {
    p36_engine *e = s->engine;
    p36_vulkan_runtime *rt = (p36_vulkan_runtime *)s->runtime;
    p36_inkling2_runtime *ink = (p36_inkling2_runtime *)rt->ink;
    const p36_inkling2_hparams *hp = (const p36_inkling2_hparams *)e->ink_hparams;
    const p36_inkling2_weights *w = (const p36_inkling2_weights *)e->ink_weights;
    const p36_model *m = &e->model;

    if (!ink || !hp || !w || n_tok == 0 || n_tok > ink->prefill_cap) {
        fprintf(stderr, "p36: inkling2 fwd bad args n_tok=%u cap=%u\n", n_tok, ink ? ink->prefill_cap : 0u);
        return false;
    }
    if (pos0 + n_tok > ink->full_kv_cap) {
        if (!p36_inkling2_vulkan_runtime_reserve_kv(rt, pos0 + n_tok, ink->full_kv_limit, pos0)) {
            fprintf(stderr, "p36: inkling2 failed to grow full KV cache to %u\n", pos0 + n_tok);
            return false;
        }
    }
    p36_inkling2_scratch *sc;
    if (n_tok == 1u) {
        if (ink->prefill.cap != 0) {
            p36_gpu_synchronize();
            p36_inkling2_scratch_free(&ink->prefill);
            p36_gpu_trim_scratch();
        }
        sc = &ink->decode;
    } else {
        uint32_t want_cap = 64u;
        while (want_cap < n_tok && want_cap < ink->prefill_cap) want_cap <<= 1u;
        if (want_cap > ink->prefill_cap) want_cap = ink->prefill_cap;
        if (ink->prefill.cap < want_cap) {
            if (ink->prefill.cap != 0) {
                p36_gpu_synchronize();
                p36_inkling2_scratch_free(&ink->prefill);
                p36_gpu_trim_scratch();
            }
            if (!p36_inkling2_scratch_init(&ink->prefill, want_cap, true)) {
                fprintf(stderr, "p36: inkling2 prefill scratch alloc failed (cap=%u)\n", want_cap);
                return false;
            }
        }
        sc = &ink->prefill;
    }

    p36_gpu_tensor *stage;
    if (n_tok == 1u) {
        stage = rt->embed_stage[rt->embed_flip & 1u];
        rt->embed_flip ^= 1u;
    } else {
        stage = sc->embed_stage;
    }

    const p36_ink_row row = { ink, pos0, n_tok, -1 };
    p36_ink_fwd f = {
        .m = m, .hp = hp, .w = w, .sc = sc,
        .row = &row, .n_row = 1u, .n_tok = n_tok, .rv = NULL,
        .harm = (p36_ink_harmonic_sidecar *)e->ink_harmonic,
    };
    f.pool = e->pool;
    return p36_inkling2_forward_rows(&f, tokens, embeddings, stage, logits_out, logits_all_rows);
}

/* ---- Batched decode across sessions (E2/E3) ------------------------------
 * N sessions, one new token each, one forward: row r = items[r].  Weight-only
 * ops run once over the N rows; the per-session ops run per row against that
 * session's KV and conv state (p36_inkling2_layer_rows).  Uses the existing
 * multi-row kernels only, so numerics follow the prefill path, not the fused
 * single-row decode kernels.
 *   P36_INK_SESSION_BATCH=0  -> ordered single-session fallback
 *   P36_INK_BATCH_SPLIT=1    -> same driver, one live row per forward (the
 *                               other N-1 rows mirror it): row-independence oracle */
typedef struct {
    p36_inkling2_scratch sc;                              /* cap = P36_INK_BATCH_MAX, unaliased */
    p36_gpu_tensor *stage[2];                             /* host-visible [MAX, D] embed stage */
    uint32_t stage_flip;
    p36_gpu_tensor *logits;                               /* [MAX, n_vocab_padded] */
    p36_gpu_tensor *rv[P36_INK_RV_COUNT][P36_INK_BATCH_MAX];
} p36_ink_batch_state;
#endif
