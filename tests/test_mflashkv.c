#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif

#include "p36_mflashkv.h"

#include <assert.h>
#include <inttypes.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

static void fill_token_pattern(uint8_t *dst, uint32_t layer, uint32_t pos, uint32_t row_bytes, uint8_t tag) {
    uint64_t seed = ((uint64_t)layer * 1315423911ull) ^ ((uint64_t)pos * 2654435761ull) ^ ((uint64_t)tag << 56);
    for (uint32_t i = 0; i < row_bytes; i++) {
        seed = seed * 6364136223846793005ull + 1442695040888963407ull;
        dst[i] = (uint8_t)((seed >> 24) & 0xffu);
    }
    if (row_bytes >= 8u) {
        dst[0] = (uint8_t)(layer & 0xffu);
        dst[1] = (uint8_t)(tag);
        dst[2] = (uint8_t)(pos & 0xffu);
        dst[3] = (uint8_t)((pos >> 8) & 0xffu);
        dst[4] = (uint8_t)((pos >> 16) & 0xffu);
        dst[5] = (uint8_t)((pos >> 24) & 0xffu);
    }
}

static void verify_block_tok(const uint8_t *k_pool,
                             const uint8_t *v_pool,
                             uint32_t k_row_bytes,
                             uint32_t v_row_bytes,
                             uint32_t slot,
                             uint32_t layer,
                             uint32_t pos) {
    const uint32_t lane = pos & 3u;
    const uint32_t k_blk_bytes = 4u * k_row_bytes;
    const uint32_t v_blk_bytes = 4u * v_row_bytes;
    const uint8_t *got_k = k_pool + (size_t)slot * k_blk_bytes + (size_t)lane * k_row_bytes;
    const uint8_t *got_v = v_pool + (size_t)slot * v_blk_bytes + (size_t)lane * v_row_bytes;

    uint8_t exp_k[2048];
    uint8_t exp_v[2048];
    assert(k_row_bytes <= sizeof(exp_k));
    assert(v_row_bytes <= sizeof(exp_v));

    fill_token_pattern(exp_k, layer, pos, k_row_bytes, 0xA5u);
    fill_token_pattern(exp_v, layer, pos, v_row_bytes, 0x5Au);

    if (memcmp(got_k, exp_k, k_row_bytes) != 0) {
        fprintf(stderr, "K mismatch layer=%u pos=%u slot=%u lane=%u\n", layer, pos, slot, lane);
        abort();
    }
    if (memcmp(got_v, exp_v, v_row_bytes) != 0) {
        fprintf(stderr, "V mismatch layer=%u pos=%u slot=%u lane=%u\n", layer, pos, slot, lane);
        abort();
    }
}

static void test_slots_helper_and_page_sizes(void) {
    uint32_t s_min = p36_mflashkv_slots_for_mib(1u, 544u, 272u, 11u);
    assert(s_min == 11u * 520u);

    uint32_t s_big = p36_mflashkv_slots_for_mib(512u, 544u, 272u, 10u);
    assert(s_big > 10u * 520u);

    /* Q8/Q4: 4 * (544 + 272) = 3264 -> 4096 B page */
    p36_mflashkv_config cfg_q8q4 = {
        .n_layers = 2u,
        .max_blocks_per_layer = 64u,
        .k_row_bytes = 544u,
        .v_row_bytes = 272u,
        .pool_slots = 32u,
        .backing_path = NULL,
        .use_o_direct = true,
    };
    p36_mflashkv *kv1 = p36_mflashkv_create(&cfg_q8q4);
    assert(kv1 != NULL);
    assert(p36_mflashkv_page_bytes(kv1) == 4096u);
    assert(p36_mflashkv_pool_slots(kv1) == 32u);
    p36_mflashkv_destroy(kv1);

    /* F16/F16: 4 * (1024 + 1024) = 8192 -> 8192 B page */
    p36_mflashkv_config cfg_f16 = {
        .n_layers = 2u,
        .max_blocks_per_layer = 64u,
        .k_row_bytes = 1024u,
        .v_row_bytes = 1024u,
        .pool_slots = 32u,
        .backing_path = NULL,
        .use_o_direct = true,
    };
    p36_mflashkv *kv2 = p36_mflashkv_create(&cfg_f16);
    assert(kv2 != NULL);
    assert(p36_mflashkv_page_bytes(kv2) == 8192u);
    p36_mflashkv_destroy(kv2);
    printf("[PASS] test_slots_helper_and_page_sizes\n");
}

static void run_roundtrip_workload(uint32_t n_layers,
                                   uint32_t n_tokens,
                                   uint32_t pool_slots,
                                   uint32_t k_row_bytes,
                                   uint32_t v_row_bytes,
                                   const char *backing_path,
                                   bool use_o_direct,
                                   bool expect_o_direct) {
    const uint32_t max_blocks = (n_tokens + 3u) / 4u + 16u;
    p36_mflashkv_config cfg = {
        .n_layers = n_layers,
        .max_blocks_per_layer = max_blocks,
        .k_row_bytes = k_row_bytes,
        .v_row_bytes = v_row_bytes,
        .pool_slots = pool_slots,
        .backing_path = backing_path,
        .use_o_direct = use_o_direct,
    };

    p36_mflashkv *kv = p36_mflashkv_create(&cfg);
    assert(kv != NULL);

    p36_mflashkv_stats st;
    p36_mflashkv_get_stats(kv, &st);
#if defined(P36_HAVE_LIBURING) && P36_HAVE_LIBURING
    assert(st.using_io_uring == true);
#else
    assert(st.using_io_uring == false);
#endif
    if (expect_o_direct) {
        assert(st.using_o_direct == true);
    }

    uint8_t *k_pool = (uint8_t *)calloc((size_t)pool_slots * 4u, k_row_bytes);
    uint8_t *v_pool = (uint8_t *)calloc((size_t)pool_slots * 4u, v_row_bytes);
    assert(k_pool && v_pool);

    /* Prefill chunked (odd sizes to stress partial blocks) + decode 1 token at a time. */
    const uint32_t prefill_toks = n_tokens - 64u;
    uint8_t *stage_k = (uint8_t *)malloc(257u * k_row_bytes);
    uint8_t *stage_v = (uint8_t *)malloc(257u * v_row_bytes);
    assert(stage_k && stage_v);

    for (uint32_t l = 0; l < n_layers; l++) {
        uint32_t pos = 0u;
        while (pos < prefill_toks) {
            uint32_t chunk = (pos == 0u) ? 257u : 193u;
            if (chunk > prefill_toks - pos) chunk = prefill_toks - pos;
            for (uint32_t i = 0; i < chunk; i++) {
                fill_token_pattern(stage_k + (size_t)i * k_row_bytes, l, pos + i, k_row_bytes, 0xA5u);
                fill_token_pattern(stage_v + (size_t)i * v_row_bytes, l, pos + i, v_row_bytes, 0x5Au);
            }
            assert(p36_mflashkv_commit_rows(kv, l, pos, chunk, stage_k, stage_v, k_pool, v_pool));
            pos += chunk;
        }
    }

    /* Decode remaining 64 tokens across all layers one token at a time. */
    for (uint32_t t = 0; t < 64u; t++) {
        const uint32_t pos = prefill_toks + t;
        for (uint32_t l = 0; l < n_layers; l++) {
            fill_token_pattern(stage_k, l, pos, k_row_bytes, 0xA5u);
            fill_token_pattern(stage_v, l, pos, v_row_bytes, 0x5Au);
            assert(p36_mflashkv_commit_rows(kv, l, pos, 1u, stage_k, stage_v, k_pool, v_pool));
        }
    }

    /* Verify prepare_batch with n_tok = 64 AND n_tok = 1 across all layers, forcing reloads from NVMe. */
    uint32_t *sel_blk = (uint32_t *)calloc(64u * 512u, sizeof(uint32_t));
    uint32_t *slot_out = (uint32_t *)calloc(64u * P36_MFKV_SLOT_STRIDE, sizeof(uint32_t));
    assert(sel_blk && slot_out);

    const uint32_t n_total_full = n_tokens >> 2;
    for (uint32_t l = 0; l < n_layers; l++) {
        /* 64-token batch at the end of the sequence, sampling spread-out blocks across [0, n_total_full). */
        const uint32_t b_pos0 = n_tokens - 64u;
        for (uint32_t t = 0; t < 64u; t++) {
            const uint32_t n_valid = b_pos0 + t + 1u;
            const uint32_t n_full = n_valid >> 2;
            const uint32_t lim = n_full < 512u ? n_full : 512u;
            for (uint32_t b = 0; b < lim; b++) {
                /* Stride across the entire history to force cold disk reloads! */
                sel_blk[t * 512u + b] = ((b * 7u + l * 13u) % n_full);
            }
        }
        /* Keep unique blocks <= pool_slots by choosing a tighter stride when pool_slots is small. */
        if (pool_slots < 600u) {
            for (uint32_t t = 0; t < 64u; t++) {
                const uint32_t n_valid = b_pos0 + t + 1u;
                const uint32_t n_full = n_valid >> 2;
                const uint32_t lim = n_full < 512u ? n_full : 512u;
                const uint32_t span = (pool_slots > 32u) ? (pool_slots - 32u) : 16u;
                for (uint32_t b = 0; b < lim; b++) {
                    sel_blk[t * 512u + b] = ((b % span) * (n_full / span > 0u ? n_full / span : 1u)) % n_full;
                }
            }
        }

        assert(p36_mflashkv_prepare_batch(kv, l, b_pos0, 64u, sel_blk, slot_out, k_pool, v_pool));
        for (uint32_t t = 0; t < 64u; t++) {
            const uint32_t n_valid = b_pos0 + t + 1u;
            const uint32_t n_full = n_valid >> 2;
            const uint32_t lim = n_full < 512u ? n_full : 512u;
            for (uint32_t b = 0; b < lim; b++) {
                const uint32_t blk_id = sel_blk[t * 512u + b];
                const uint32_t slot = slot_out[t * P36_MFKV_SLOT_STRIDE + b];
                assert(slot < pool_slots);
                for (uint32_t lane = 0; lane < 4u; lane++) {
                    verify_block_tok(k_pool, v_pool, k_row_bytes, v_row_bytes, slot, l, blk_id * 4u + lane);
                }
            }
            if ((n_valid & 3u) != 0u) {
                const uint32_t tail_slot = slot_out[t * P36_MFKV_SLOT_STRIDE + 512u];
                assert(tail_slot < pool_slots);
                verify_block_tok(k_pool, v_pool, k_row_bytes, v_row_bytes, tail_slot, l, b_pos0 + t);
            } else {
                assert(slot_out[t * P36_MFKV_SLOT_STRIDE + 512u] == 0u);
            }
        }

        /* Also test n_tok = 1 at an evicted early block + incomplete tail block. */
        const uint32_t single_pos = n_tokens - 1u;
        const uint32_t single_full = (single_pos + 1u) >> 2;
        const uint32_t single_lim = single_full < 512u ? single_full : 512u;
        const uint32_t single_span = (pool_slots > 32u) ? (pool_slots - 32u) : 16u;
        for (uint32_t b = 0; b < single_lim; b++) {
            const uint32_t idx = (pool_slots < 600u) ? (b % single_span) : b;
            sel_blk[b] = (idx * (n_total_full / single_span > 0u ? n_total_full / single_span : 1u)) % n_total_full;
        }
        assert(p36_mflashkv_prepare_batch(kv, l, single_pos, 1u, sel_blk, slot_out, k_pool, v_pool));
        for (uint32_t b = 0; b < single_lim; b++) {
            const uint32_t blk_id = sel_blk[b];
            const uint32_t slot = slot_out[b];
            for (uint32_t lane = 0; lane < 4u; lane++) {
                verify_block_tok(k_pool, v_pool, k_row_bytes, v_row_bytes, slot, l, blk_id * 4u + lane);
            }
        }
        if (((single_pos + 1u) & 3u) != 0u) {
            const uint32_t tail_slot = slot_out[512];
            assert(tail_slot < pool_slots);
            verify_block_tok(k_pool, v_pool, k_row_bytes, v_row_bytes, tail_slot, l, single_pos);
        } else {
            assert(slot_out[512] == 0u);
        }
    }

    p36_mflashkv_get_stats(kv, &st);
    assert(st.disk_writes > 0u);
    assert(st.disk_reads > 0u);
    assert(st.evictions > 0u);
    assert(st.block_lookups == st.block_hits + st.block_misses);
    assert(st.block_lookups == st.pf_lookups + st.dec_lookups);
    assert(st.block_hits == st.pf_hits + st.dec_hits);
    assert(st.block_misses == st.pf_misses + st.dec_misses);
    p36_mflashkv_print_stats(kv, stdout);

    free(sel_blk);
    free(slot_out);
    free(stage_k);
    free(stage_v);
    free(k_pool);
    free(v_pool);
    p36_mflashkv_destroy(kv);
}

static void test_truncate_and_midblock_reload(void) {
    /* Small pool (16 slots) to guarantee block 1 is evicted to NVMe before rollback. */
    const uint32_t k_row = 544u;
    const uint32_t v_row = 272u;
    const uint32_t pool_slots = 16u;

    p36_mflashkv_config cfg = {
        .n_layers = 2u,
        .max_blocks_per_layer = 256u,
        .k_row_bytes = k_row,
        .v_row_bytes = v_row,
        .pool_slots = pool_slots,
        .backing_path = NULL,
        .use_o_direct = true,
    };
    p36_mflashkv *kv = p36_mflashkv_create(&cfg);
    assert(kv != NULL);

    uint8_t *k_pool = (uint8_t *)calloc((size_t)pool_slots * 4u, k_row);
    uint8_t *v_pool = (uint8_t *)calloc((size_t)pool_slots * 4u, v_row);
    uint8_t *stage_k = (uint8_t *)malloc(128u * k_row);
    uint8_t *stage_v = (uint8_t *)malloc(128u * v_row);
    assert(k_pool && v_pool && stage_k && stage_v);

    /* Write 128 tokens (32 blocks) to layers 0 and 1 -> blocks 0..15 are definitely evicted! */
    for (uint32_t l = 0; l < 2u; l++) {
        for (uint32_t i = 0; i < 128u; i++) {
            fill_token_pattern(stage_k + (size_t)i * k_row, l, i, k_row, 0xA5u);
            fill_token_pattern(stage_v + (size_t)i * v_row, l, i, v_row, 0x5Au);
        }
        assert(p36_mflashkv_commit_rows(kv, l, 0u, 128u, stage_k, stage_v, k_pool, v_pool));
    }

    /* Layer-specific rollback: truncate layer 1 to 6 tokens (block 0 full, block 1 keeps lanes 0,1 = pos 4,5). */
    p36_mflashkv_truncate_layer(kv, 1u, 6u);

    /* Write new tokens starting at mid-block pos0 = 6 (lane 2) for 6 tokens (pos 6..11) on layer 1.
     * Block 1 was evicted earlier, so commit_rows MUST reload block 1 from NVMe to preserve pos 4,5! */
    for (uint32_t i = 0; i < 6u; i++) {
        fill_token_pattern(stage_k + (size_t)i * k_row, 1u, 6u + i, k_row, 0xB1u);
        fill_token_pattern(stage_v + (size_t)i * v_row, 1u, 6u + i, v_row, 0x1Bu);
    }
    assert(p36_mflashkv_commit_rows(kv, 1u, 6u, 6u, stage_k, stage_v, k_pool, v_pool));

    /* Verify layer 1 blocks 0, 1, 2: pos 0..5 have original tag (0xA5/0x5A), pos 6..11 have new tag (0xB1/0x1B). */
    uint32_t sel_blk[512];
    uint32_t slot_out[P36_MFKV_SLOT_STRIDE];
    memset(sel_blk, 0, sizeof(sel_blk));
    sel_blk[0] = 0u;
    sel_blk[1] = 1u;
    sel_blk[2] = 2u;
    assert(p36_mflashkv_prepare_batch(kv, 1u, 11u, 1u, sel_blk, slot_out, k_pool, v_pool));

    /* Check pos 0..5 original */
    for (uint32_t p = 0; p < 6u; p++) {
        verify_block_tok(k_pool, v_pool, k_row, v_row, slot_out[p >> 2], 1u, p);
    }
    /* Check pos 6..11 new tag */
    for (uint32_t p = 6u; p < 12u; p++) {
        const uint32_t slot = slot_out[p >> 2];
        const uint32_t lane = p & 3u;
        uint8_t exp_k[544], exp_v[272];
        fill_token_pattern(exp_k, 1u, p, k_row, 0xB1u);
        fill_token_pattern(exp_v, 1u, p, v_row, 0x1Bu);
        assert(memcmp(k_pool + (size_t)slot * 4u * k_row + (size_t)lane * k_row, exp_k, k_row) == 0);
        assert(memcmp(v_pool + (size_t)slot * 4u * v_row + (size_t)lane * v_row, exp_v, v_row) == 0);
    }

    /* Layer 0 must still be completely intact at pos 120..127! */
    sel_blk[0] = 30u;
    sel_blk[1] = 31u;
    assert(p36_mflashkv_prepare_batch(kv, 0u, 7u, 1u, sel_blk, slot_out, k_pool, v_pool));
    for (uint32_t p = 120u; p < 124u; p++) {
        verify_block_tok(k_pool, v_pool, k_row, v_row, slot_out[0], 0u, p);
    }
    for (uint32_t p = 124u; p < 128u; p++) {
        verify_block_tok(k_pool, v_pool, k_row, v_row, slot_out[1], 0u, p);
    }

    /* Verify prepare_batch returns false when unique blocks exceed pool_slots. */
    uint32_t *big_sel = (uint32_t *)calloc(2u * 512u, sizeof(uint32_t));
    uint32_t *big_out = (uint32_t *)calloc(2u * P36_MFKV_SLOT_STRIDE, sizeof(uint32_t));
    assert(big_sel && big_out);
    for (uint32_t b = 0; b < 30u; b++) {
        big_sel[b] = b; /* 30 unique blocks > pool_slots (16) */
    }
    assert(p36_mflashkv_prepare_batch(kv, 0u, 127u, 1u, big_sel, big_out, k_pool, v_pool) == false);

    /* Verify full truncate + reset */
    p36_mflashkv_truncate(kv, 8u);
    p36_mflashkv_reset(kv);
    p36_mflashkv_stats st;
    p36_mflashkv_get_stats(kv, &st);
    assert(st.block_lookups == 0u);
    assert(st.disk_reads == 0u);

    free(big_sel);
    free(big_out);
    free(stage_k);
    free(stage_v);
    free(k_pool);
    free(v_pool);
    p36_mflashkv_destroy(kv);
    printf("[PASS] test_truncate_and_midblock_reload\n");
}

static void test_overlapped_prepare_commit_keep_pin(void) {
    /* Test overlapped prepare_batch -> commit_rows_keep_pin for both n_tok=1 decode
     * and n_tok=512 prefill, including mid-block eviction reload and Case D unreferenced blocks. */
    const uint32_t k_row = 544u;
    const uint32_t v_row = 272u;
    const uint32_t pool_slots = 600u; /* >= 513 -> exercises fast n_tok==1 path too */

    p36_mflashkv_config cfg = {
        .n_layers = 2u,
        .max_blocks_per_layer = 2048u,
        .k_row_bytes = k_row,
        .v_row_bytes = v_row,
        .pool_slots = pool_slots,
        .backing_path = NULL,
        .use_o_direct = true,
    };
    p36_mflashkv *kv = p36_mflashkv_create(&cfg);
    assert(kv != NULL);

    uint8_t *k_pool = (uint8_t *)calloc((size_t)pool_slots * 4u, k_row);
    uint8_t *v_pool = (uint8_t *)calloc((size_t)pool_slots * 4u, v_row);
    uint8_t *stage_k = (uint8_t *)malloc(512u * k_row);
    uint8_t *stage_v = (uint8_t *)malloc(512u * v_row);
    uint32_t *sel_blk = (uint32_t *)calloc(512u * 512u, sizeof(uint32_t));
    uint32_t *slot_out = (uint32_t *)calloc(512u * P36_MFKV_SLOT_STRIDE, sizeof(uint32_t));
    assert(k_pool && v_pool && stage_k && stage_v && sel_blk && slot_out);

    /* 1) Populate layer 0 up to 2,402 tokens (blocks 0..599 full + block 600 lanes 0,1)
     *    using normal commit_rows. */
    uint32_t pos = 0u;
    const uint32_t init_toks = 2402u;
    while (pos < init_toks) {
        uint32_t chunk = (init_toks - pos > 512u) ? 512u : (init_toks - pos);
        for (uint32_t i = 0; i < chunk; i++) {
            fill_token_pattern(stage_k + (size_t)i * k_row, 0u, pos + i, k_row, 0xA5u);
            fill_token_pattern(stage_v + (size_t)i * v_row, 0u, pos + i, v_row, 0x5Au);
        }
        assert(p36_mflashkv_commit_rows(kv, 0u, pos, chunk, stage_k, stage_v, k_pool, v_pool));
        pos += chunk;
    }

    /* 2) Force layer 0's partial block 600 AND early blocks to be evicted to NVMe by
     *    committing 2,400 tokens (600 blocks) on layer 1! */
    for (uint32_t p = 0u; p < 2400u; p += 400u) {
        for (uint32_t i = 0; i < 400u; i++) {
            fill_token_pattern(stage_k + (size_t)i * k_row, 1u, p + i, k_row, 0xA5u);
            fill_token_pattern(stage_v + (size_t)i * v_row, 1u, p + i, v_row, 0x5Au);
        }
        assert(p36_mflashkv_commit_rows(kv, 1u, p, 400u, stage_k, stage_v, k_pool, v_pool));
    }

    /* 3) Overlapped decode n_tok=1 at mid-block pos0=2402 (block 600, lane 2):
     *    Block 600 was evicted above! prepare_batch must reload block 600 (lanes 0,1)
     *    plus 512 historical blocks (many evicted -> radix sort + sliding window),
     *    then commit_rows_keep_pin writes lane 2 WITHOUT evicting any prepared slot. */
    for (uint32_t b = 0; b < 512u; b++) {
        sel_blk[b] = 511u - b; /* reverse order to exercise LBA sort */
    }
    assert(p36_mflashkv_prepare_batch(kv, 0u, 2402u, 1u, sel_blk, slot_out, k_pool, v_pool));

    fill_token_pattern(stage_k, 0u, 2402u, k_row, 0xA5u);
    fill_token_pattern(stage_v, 0u, 2402u, v_row, 0x5Au);
    assert(p36_mflashkv_commit_rows_keep_pin(kv, 0u, 2402u, 1u, stage_k, stage_v, k_pool, v_pool));

    for (uint32_t b = 0; b < 512u; b++) {
        const uint32_t blk_id = sel_blk[b];
        for (uint32_t lane = 0; lane < 4u; lane++) {
            verify_block_tok(k_pool, v_pool, k_row, v_row, slot_out[b], 0u, blk_id * 4u + lane);
        }
    }
    /* Tail block 600 must have preserved lanes 0,1 from NVMe reload AND lane 2 from commit! */
    verify_block_tok(k_pool, v_pool, k_row, v_row, slot_out[512], 0u, 2400u);
    verify_block_tok(k_pool, v_pool, k_row, v_row, slot_out[512], 0u, 2401u);
    verify_block_tok(k_pool, v_pool, k_row, v_row, slot_out[512], 0u, 2402u);

    /* 4) Overlapped decode n_tok=1 at fresh block pos0=2404 (Case C: block 601, lane 0).
     *    prepare_batch allocates & pins block 601; commit_rows_keep_pin populates lane 0. */
    fill_token_pattern(stage_k, 0u, 2403u, k_row, 0xA5u);
    fill_token_pattern(stage_v, 0u, 2403u, v_row, 0x5Au);
    assert(p36_mflashkv_commit_rows(kv, 0u, 2403u, 1u, stage_k, stage_v, k_pool, v_pool));

    for (uint32_t b = 0; b < 512u; b++) {
        sel_blk[b] = (b * 11u) % 601u;
    }
    assert(p36_mflashkv_prepare_batch(kv, 0u, 2404u, 1u, sel_blk, slot_out, k_pool, v_pool));
    fill_token_pattern(stage_k, 0u, 2404u, k_row, 0xA5u);
    fill_token_pattern(stage_v, 0u, 2404u, v_row, 0x5Au);
    assert(p36_mflashkv_commit_rows_keep_pin(kv, 0u, 2404u, 1u, stage_k, stage_v, k_pool, v_pool));
    verify_block_tok(k_pool, v_pool, k_row, v_row, slot_out[512], 0u, 2404u);

    /* 5) Overlapped prefill n_tok=512 starting at mid-block pos0=2405 (pos 2405..2916):
     *    - Only ~450 historical blocks selected across all 512 tokens so total unique blocks
     *      (historical + new blocks 601..729) stay <= pool_slots (600).
     *    - Deliberately leave some newly completed blocks (e.g. blocks 610..625) UNREFERENCED
     *      in sel_blk (Case D!) to verify commit_rows_keep_pin handles them without evicting
     *      any prepared slots. */
    for (uint32_t t = 0; t < 512u; t++) {
        const uint32_t n_valid = 2405u + t + 1u;
        const uint32_t n_full = n_valid >> 2;
        const uint32_t lim = (n_full < 512u) ? n_full : 512u;
        for (uint32_t b = 0; b < lim; b++) {
            /* Select from [0..400) so blocks 601..728 are NOT selected (Case D!) */
            sel_blk[t * 512u + b] = (b * 3u + (t & 7u)) % 400u;
        }
    }
    assert(p36_mflashkv_prepare_batch(kv, 0u, 2405u, 512u, sel_blk, slot_out, k_pool, v_pool));
    for (uint32_t i = 0; i < 512u; i++) {
        fill_token_pattern(stage_k + (size_t)i * k_row, 0u, 2405u + i, k_row, 0xA5u);
        fill_token_pattern(stage_v + (size_t)i * v_row, 0u, 2405u + i, v_row, 0x5Au);
    }
    assert(p36_mflashkv_commit_rows_keep_pin(kv, 0u, 2405u, 512u, stage_k, stage_v, k_pool, v_pool));

    /* Verify every slot in slot_out for t=0..511 */
    for (uint32_t t = 0; t < 512u; t++) {
        const uint32_t n_valid = 2405u + t + 1u;
        const uint32_t n_full = n_valid >> 2;
        const uint32_t lim = (n_full < 512u) ? n_full : 512u;
        for (uint32_t b = 0; b < lim; b++) {
            const uint32_t blk_id = sel_blk[t * 512u + b];
            const uint32_t slot = slot_out[t * P36_MFKV_SLOT_STRIDE + b];
            for (uint32_t lane = 0; lane < 4u; lane++) {
                verify_block_tok(k_pool, v_pool, k_row, v_row, slot, 0u, blk_id * 4u + lane);
            }
        }
        if ((n_valid & 3u) != 0u) {
            const uint32_t tail_slot = slot_out[t * P36_MFKV_SLOT_STRIDE + 512u];
            verify_block_tok(k_pool, v_pool, k_row, v_row, tail_slot, 0u, 2405u + t);
        }
    }

    /* Now verify Case D unreferenced blocks 601..728 are intact via a new prepare_batch! */
    for (uint32_t b = 0; b < 128u; b++) {
        sel_blk[b] = 601u + b;
    }
    for (uint32_t b = 128u; b < 512u; b++) {
        sel_blk[b] = b - 128u;
    }
    assert(p36_mflashkv_prepare_batch(kv, 0u, 2916u, 1u, sel_blk, slot_out, k_pool, v_pool));
    for (uint32_t b = 0; b < 128u; b++) {
        const uint32_t blk_id = 601u + b;
        for (uint32_t lane = 0; lane < 4u; lane++) {
            verify_block_tok(k_pool, v_pool, k_row, v_row, slot_out[b], 0u, blk_id * 4u + lane);
        }
    }

    free(sel_blk);
    free(slot_out);
    free(stage_k);
    free(stage_v);
    free(k_pool);
    free(v_pool);
    p36_mflashkv_destroy(kv);
    printf("[PASS] test_overlapped_prepare_commit_keep_pin\n");
}

static void test_sliding_window_and_concurrent_rw(void) {
    /* Force >512 cold NVMe misses (800 unique blocks = >3x the 256-slot DMA read pool)
     * in a single prepare_batch while dirty victims are evicted asynchronously in the
     * same io_uring ring, plus verify immediate read-after-async-write collision handling. */
    const uint32_t k_row = 544u;
    const uint32_t v_row = 272u;
    const uint32_t pool_slots = 900u;

    p36_mflashkv_config cfg = {
        .n_layers = 2u,
        .max_blocks_per_layer = 4096u,
        .k_row_bytes = k_row,
        .v_row_bytes = v_row,
        .pool_slots = pool_slots,
        .backing_path = NULL,
        .use_o_direct = true,
    };
    p36_mflashkv *kv = p36_mflashkv_create(&cfg);
    assert(kv != NULL);

    uint8_t *k_pool = (uint8_t *)calloc((size_t)pool_slots * 4u, k_row);
    uint8_t *v_pool = (uint8_t *)calloc((size_t)pool_slots * 4u, v_row);
    uint8_t *stage_k = (uint8_t *)malloc(512u * k_row);
    uint8_t *stage_v = (uint8_t *)malloc(512u * v_row);
    uint32_t *sel_blk = (uint32_t *)calloc(4u * 512u, sizeof(uint32_t));
    uint32_t *slot_out = (uint32_t *)calloc(4u * P36_MFKV_SLOT_STRIDE, sizeof(uint32_t));
    assert(k_pool && v_pool && stage_k && stage_v && sel_blk && slot_out);

    /* Commit 8,192 tokens (2,048 blocks) on layer 0 -> blocks 0..1,147 are on disk. */
    for (uint32_t pos = 0u; pos < 8192u; pos += 512u) {
        for (uint32_t i = 0; i < 512u; i++) {
            fill_token_pattern(stage_k + (size_t)i * k_row, 0u, pos + i, k_row, 0xA5u);
            fill_token_pattern(stage_v + (size_t)i * v_row, 0u, pos + i, v_row, 0x5Au);
        }
        assert(p36_mflashkv_commit_rows(kv, 0u, pos, 512u, stage_k, stage_v, k_pool, v_pool));
    }

    /* Leave 900 dirty resident blocks in RAM on layer 1 so evictions during prepare_batch
     * trigger async io_uring writes concurrently with our >512 sliding-window reads! */
    for (uint32_t pos = 0u; pos < 3600u; pos += 450u) {
        for (uint32_t i = 0; i < 450u; i++) {
            fill_token_pattern(stage_k + (size_t)i * k_row, 1u, pos + i, k_row, 0xA5u);
            fill_token_pattern(stage_v + (size_t)i * v_row, 1u, pos + i, v_row, 0x5Au);
        }
        assert(p36_mflashkv_commit_rows(kv, 1u, pos, 450u, stage_k, stage_v, k_pool, v_pool));
    }

    /* Select 800 unique cold blocks from layer 0 across 2 tokens (blocks 799 down to 0,
     * scrambled so both insertion sort and LSD radix sort are exercised). */
    for (uint32_t b = 0; b < 512u; b++) {
        sel_blk[0u * 512u + b] = 799u - b;
    }
    for (uint32_t b = 0; b < 288u; b++) {
        sel_blk[1u * 512u + b] = 287u - b;
    }
    for (uint32_t b = 288u; b < 512u; b++) {
        sel_blk[1u * 512u + b] = (b * 3u) % 800u;
    }
    assert(p36_mflashkv_prepare_batch(kv, 0u, 8190u, 2u, sel_blk, slot_out, k_pool, v_pool));

    for (uint32_t t = 0; t < 2u; t++) {
        for (uint32_t b = 0; b < 512u; b++) {
            const uint32_t blk_id = sel_blk[t * 512u + b];
            const uint32_t slot = slot_out[t * P36_MFKV_SLOT_STRIDE + b];
            for (uint32_t lane = 0; lane < 4u; lane++) {
                verify_block_tok(k_pool, v_pool, k_row, v_row, slot, 0u, blk_id * 4u + lane);
            }
        }
    }

    /* Also test exact write-read collision: select 512 blocks from layer 1 (including ones
     * just evicted & queued for write above) in reverse order via n_tok=1 fast path! */
    for (uint32_t b = 0; b < 512u; b++) {
        sel_blk[b] = 511u - b;
    }
    assert(p36_mflashkv_prepare_batch(kv, 1u, 3599u, 1u, sel_blk, slot_out, k_pool, v_pool));
    for (uint32_t b = 0; b < 512u; b++) {
        const uint32_t blk_id = sel_blk[b];
        for (uint32_t lane = 0; lane < 4u; lane++) {
            verify_block_tok(k_pool, v_pool, k_row, v_row, slot_out[b], 1u, blk_id * 4u + lane);
        }
    }

    /* All-hit fast n_tok=1 path (zero misses -> zero_miss_calls increments) */
    p36_mflashkv_stats st_before, st_after;
    p36_mflashkv_get_stats(kv, &st_before);
    assert(p36_mflashkv_prepare_batch(kv, 1u, 3599u, 1u, sel_blk, slot_out, k_pool, v_pool));
    p36_mflashkv_get_stats(kv, &st_after);
    assert(st_after.zero_miss_calls == st_before.zero_miss_calls + 1u);
    assert(st_after.disk_reads == st_before.disk_reads);
    assert(st_after.dec_hits == st_before.dec_hits + 512u);

    /* Test small <= 32 miss insertion sort path */
    for (uint32_t b = 0; b < 24u; b++) {
        sel_blk[b] = 899u - b;
    }
    assert(p36_mflashkv_prepare_batch(kv, 0u, 8191u, 1u, sel_blk, slot_out, k_pool, v_pool));
    for (uint32_t b = 0; b < 24u; b++) {
        for (uint32_t lane = 0; lane < 4u; lane++) {
            verify_block_tok(k_pool, v_pool, k_row, v_row, slot_out[b], 0u, sel_blk[b] * 4u + lane);
        }
    }

    p36_mflashkv_print_stats(kv, stdout);

    free(sel_blk);
    free(slot_out);
    free(stage_k);
    free(stage_v);
    free(k_pool);
    free(v_pool);
    p36_mflashkv_destroy(kv);
    printf("[PASS] test_sliding_window_and_concurrent_rw\n");
}

static void write_direct_tok(uint8_t *k_pool,
                             uint8_t *v_pool,
                             uint32_t k_row_bytes,
                             uint32_t v_row_bytes,
                             uint32_t slot,
                             uint32_t layer,
                             uint32_t pos) {
    const uint32_t lane = pos & 3u;
    const uint32_t k_blk_bytes = 4u * k_row_bytes;
    const uint32_t v_blk_bytes = 4u * v_row_bytes;
    fill_token_pattern(k_pool + (size_t)slot * k_blk_bytes + (size_t)lane * k_row_bytes, layer, pos, k_row_bytes, 0xA5u);
    fill_token_pattern(v_pool + (size_t)slot * v_blk_bytes + (size_t)lane * v_row_bytes, layer, pos, v_row_bytes, 0x5Au);
}

static void test_reserve_direct_slots_and_prepare(void) {
    const uint32_t k_row = 544u;
    const uint32_t v_row = 272u;
    const uint32_t pool_slots = 600u; /* >= 513 -> tests n_tok==1 fast path + general path */

    p36_mflashkv_config cfg = {
        .n_layers = 2u,
        .max_blocks_per_layer = 2048u,
        .k_row_bytes = k_row,
        .v_row_bytes = v_row,
        .pool_slots = pool_slots,
        .backing_path = NULL,
        .use_o_direct = true,
    };
    p36_mflashkv *kv = p36_mflashkv_create(&cfg);
    assert(kv != NULL);

    uint8_t *k_pool = (uint8_t *)calloc((size_t)pool_slots * 4u, k_row);
    uint8_t *v_pool = (uint8_t *)calloc((size_t)pool_slots * 4u, v_row);
    uint8_t *stage_k = (uint8_t *)malloc(512u * k_row);
    uint8_t *stage_v = (uint8_t *)malloc(512u * v_row);
    uint32_t *sel_blk = (uint32_t *)calloc(6u * 512u, sizeof(uint32_t));
    uint32_t *slot_out = (uint32_t *)calloc(6u * P36_MFKV_SLOT_STRIDE, sizeof(uint32_t));
    assert(k_pool && v_pool && stage_k && stage_v && sel_blk && slot_out);

    /* 1) Commit 2,402 tokens on layer 0 (blocks 0..599 full + block 600 lanes 0,1). */
    uint32_t pos = 0u;
    while (pos < 2402u) {
        uint32_t chunk = (2402u - pos > 512u) ? 512u : (2402u - pos);
        for (uint32_t i = 0; i < chunk; i++) {
            fill_token_pattern(stage_k + (size_t)i * k_row, 0u, pos + i, k_row, 0xA5u);
            fill_token_pattern(stage_v + (size_t)i * v_row, 0u, pos + i, v_row, 0x5Au);
        }
        assert(p36_mflashkv_commit_rows(kv, 0u, pos, chunk, stage_k, stage_v, k_pool, v_pool));
        pos += chunk;
    }

    /* 2) Evict ALL of layer 0 (including partial block 600) by committing 2,400 tokens on layer 1. */
    for (uint32_t p = 0u; p < 2400u; p += 400u) {
        for (uint32_t i = 0; i < 400u; i++) {
            fill_token_pattern(stage_k + (size_t)i * k_row, 1u, p + i, k_row, 0xA5u);
            fill_token_pattern(stage_v + (size_t)i * v_row, 1u, p + i, v_row, 0x5Au);
        }
        assert(p36_mflashkv_commit_rows(kv, 1u, p, 400u, stage_k, stage_v, k_pool, v_pool));
    }

    /* 3) Direct decode n_tok=1 at mid-block pos0=2402 (block 600, lane 2):
     *    reserve_direct_slots must reload block 600 (lanes 0,1) from NVMe, then
     *    prepare_batch reloads 512 evicted blocks without evicting dslots[0], and
     *    slot_out[512] must equal dslots[0]. */
    uint32_t dslots[8];
    assert(p36_mflashkv_reserve_direct_slots(kv, 0u, 2402u, 1u, dslots, 8u, k_pool, v_pool) == 1u);
    for (uint32_t b = 0; b < 512u; b++) {
        sel_blk[b] = 511u - b;
    }
    /* Simulated GPU Phase 2 writes lane 2 concurrently with prepare_batch Phase 3! */
    assert(p36_mflashkv_prepare_batch(kv, 0u, 2402u, 1u, sel_blk, slot_out, k_pool, v_pool));
    assert(slot_out[512] == dslots[0]);
    write_direct_tok(k_pool, v_pool, k_row, v_row, dslots[0], 0u, 2402u);
    verify_block_tok(k_pool, v_pool, k_row, v_row, slot_out[512], 0u, 2400u);
    verify_block_tok(k_pool, v_pool, k_row, v_row, slot_out[512], 0u, 2401u);
    verify_block_tok(k_pool, v_pool, k_row, v_row, slot_out[512], 0u, 2402u);

    /* 4) Direct decode n_tok=1 completing block 600 at pos0=2403 (lane 3), while
     *    sel_blk does NOT reference block 600 (selects 512..599 + 0..423, forcing misses):
     *    direct_pin must keep dslots[0] from being evicted during prepare_batch! */
    assert(p36_mflashkv_reserve_direct_slots(kv, 0u, 2403u, 1u, dslots, 8u, k_pool, v_pool) == 1u);
    for (uint32_t b = 0; b < 88u; b++) {
        sel_blk[b] = 512u + b; /* misses! */
    }
    for (uint32_t b = 88u; b < 512u; b++) {
        sel_blk[b] = b - 88u;
    }
    assert(p36_mflashkv_prepare_batch(kv, 0u, 2403u, 1u, sel_blk, slot_out, k_pool, v_pool));
    write_direct_tok(k_pool, v_pool, k_row, v_row, dslots[0], 0u, 2403u);
    for (uint32_t lane = 0; lane < 4u; lane++) {
        verify_block_tok(k_pool, v_pool, k_row, v_row, dslots[0], 0u, 2400u + lane);
    }

    /* 5) Direct MTP-verify n_tok=6 spanning 3 blocks (pos0=2407..2412 -> blocks 601, 602, 603):
     *    First commit tokens 2404..2406 (block 601 lanes 0,1,2) and evict block 601 to NVMe. */
    for (uint32_t i = 0; i < 3u; i++) {
        fill_token_pattern(stage_k + (size_t)i * k_row, 0u, 2404u + i, k_row, 0xA5u);
        fill_token_pattern(stage_v + (size_t)i * v_row, 0u, 2404u + i, v_row, 0x5Au);
    }
    assert(p36_mflashkv_commit_rows(kv, 0u, 2404u, 3u, stage_k, stage_v, k_pool, v_pool));
    for (uint32_t p = 0u; p < 2400u; p += 400u) {
        for (uint32_t i = 0; i < 400u; i++) {
            fill_token_pattern(stage_k + (size_t)i * k_row, 1u, p + i, k_row, 0xA5u);
            fill_token_pattern(stage_v + (size_t)i * v_row, 1u, p + i, v_row, 0x5Au);
        }
        assert(p36_mflashkv_commit_rows(kv, 1u, p, 400u, stage_k, stage_v, k_pool, v_pool));
    }

    assert(p36_mflashkv_reserve_direct_slots(kv, 0u, 2407u, 6u, dslots, 8u, k_pool, v_pool) == 3u);
    /* Deliberately exclude blocks 601, 602 from sel_blk while selecting 512 evicted blocks [0..511]
     * to verify direct_pin protects all 3 reserved slots during prepare_batch! */
    for (uint32_t t = 0; t < 6u; t++) {
        for (uint32_t b = 0; b < 512u; b++) {
            sel_blk[t * 512u + b] = b;
        }
    }
    assert(p36_mflashkv_prepare_batch(kv, 0u, 2407u, 6u, sel_blk, slot_out, k_pool, v_pool));
    /* Tail block for token t=5 (pos=2412) must be dslots[2] (block 603). */
    assert(slot_out[5u * P36_MFKV_SLOT_STRIDE + 512u] == dslots[2]);
    for (uint32_t t = 0; t < 6u; t++) {
        const uint32_t cur_pos = 2407u + t;
        const uint32_t blk_i = (cur_pos >> 2) - (2407u >> 2);
        write_direct_tok(k_pool, v_pool, k_row, v_row, dslots[blk_i], 0u, cur_pos);
    }

    /* Force eviction of layer 0 blocks 600..603 to NVMe via layer 1, then reload & verify all! */
    for (uint32_t p = 0u; p < 2400u; p += 400u) {
        for (uint32_t i = 0; i < 400u; i++) {
            fill_token_pattern(stage_k + (size_t)i * k_row, 1u, p + i, k_row, 0xA5u);
            fill_token_pattern(stage_v + (size_t)i * v_row, 1u, p + i, v_row, 0x5Au);
        }
        assert(p36_mflashkv_commit_rows(kv, 1u, p, 400u, stage_k, stage_v, k_pool, v_pool));
    }
    sel_blk[0] = 600u;
    sel_blk[1] = 601u;
    sel_blk[2] = 602u;
    for (uint32_t b = 3u; b < 512u; b++) {
        sel_blk[b] = b;
    }
    assert(p36_mflashkv_prepare_batch(kv, 0u, 2412u, 1u, sel_blk, slot_out, k_pool, v_pool));
    for (uint32_t p = 2400u; p < 2412u; p++) {
        const uint32_t idx_b = (p >> 2) - 600u;
        verify_block_tok(k_pool, v_pool, k_row, v_row, slot_out[idx_b], 0u, p);
    }
    verify_block_tok(k_pool, v_pool, k_row, v_row, slot_out[512], 0u, 2412u);

    free(sel_blk);
    free(slot_out);
    free(stage_k);
    free(stage_v);
    free(k_pool);
    free(v_pool);
    p36_mflashkv_destroy(kv);
    printf("[PASS] test_reserve_direct_slots_and_prepare\n");
}

static double run_cyclic_scan_policy(const char *policy) {
    if (policy) {
        setenv("P36_NVME_KV_POLICY", policy, 1);
    } else {
        unsetenv("P36_NVME_KV_POLICY");
    }

    const uint32_t n_layers = 10u;
    const uint32_t hot_blks = 180u;  /* 60% of 300-block/layer scan -> 1800 hot blocks total */
    const uint32_t cold_blks = 120u; /* 40% of 300-block/layer scan -> 1200 cold blocks/round */
    const uint32_t scan_blks = hot_blks + cold_blks; /* 300/layer -> 3000/round > pool_slots */
    const uint32_t n_rounds = 6u;
    /* Round 0: initial 1800 hot blocks across 10 layers (<= 2500 pool).
     * Round 1..6: 6 cyclic scan rounds of 180 hot (60%) + 120 cold (40%) = 3000/round > 2500 pool. */
    const uint32_t total_blks_per_layer = hot_blks + n_rounds * cold_blks; /* 900 */
    const uint32_t total_toks = total_blks_per_layer * 4u; /* 3600 */
    const uint32_t pool_slots = 2500u; /* 75% Protected = 1875 >= 1800 hot; 25% Probation = 625 */
    const uint32_t k_row = 544u;
    const uint32_t v_row = 272u;

    p36_mflashkv_config cfg = {
        .n_layers = n_layers,
        .max_blocks_per_layer = total_blks_per_layer + 128u,
        .k_row_bytes = k_row,
        .v_row_bytes = v_row,
        .pool_slots = pool_slots,
        .backing_path = NULL,
        .use_o_direct = true,
    };
    p36_mflashkv *kv = p36_mflashkv_create(&cfg);
    assert(kv != NULL);

    uint8_t *k_pool = (uint8_t *)calloc((size_t)pool_slots * 4u, k_row);
    uint8_t *v_pool = (uint8_t *)calloc((size_t)pool_slots * 4u, v_row);
    uint8_t *stage_k = (uint8_t *)malloc(512u * k_row);
    uint8_t *stage_v = (uint8_t *)malloc(512u * v_row);
    const uint32_t pf_tok = 32u;
    uint32_t *sel_blk = (uint32_t *)calloc((size_t)pf_tok * 512u, sizeof(uint32_t));
    uint32_t *slot_out = (uint32_t *)calloc((size_t)pf_tok * P36_MFKV_SLOT_STRIDE, sizeof(uint32_t));
    assert(k_pool && v_pool && stage_k && stage_v && sel_blk && slot_out);

    /* Populate all blocks across 10 layers (900 blocks/layer = 9000 blocks > 2500 pool). */
    for (uint32_t l = 0; l < n_layers; l++) {
        uint32_t pos = 0u;
        while (pos < total_toks) {
            uint32_t chunk = (total_toks - pos > 512u) ? 512u : (total_toks - pos);
            for (uint32_t i = 0; i < chunk; i++) {
                fill_token_pattern(stage_k + (size_t)i * k_row, l, pos + i, k_row, 0xA5u);
                fill_token_pattern(stage_v + (size_t)i * v_row, l, pos + i, v_row, 0x5Au);
            }
            assert(p36_mflashkv_commit_rows(kv, l, pos, chunk, stage_k, stage_v, k_pool, v_pool));
            pos += chunk;
        }
    }

    /* Warm the 1800-block hot working set (2 passes, <= 2500 pool so both policies retain all 1800). */
    const uint32_t hot_pos0 = 4u * hot_blks - 1u;
    for (uint32_t w = 0; w < 2u; w++) {
        for (uint32_t l = 0; l < n_layers; l++) {
            for (uint32_t b = 0; b < hot_blks; b++) {
                sel_blk[b] = b;
            }
            assert(p36_mflashkv_prepare_batch(kv, l, hot_pos0, 1u, sel_blk, slot_out, k_pool, v_pool));
            for (uint32_t b = 0; b < hot_blks; b++) {
                const uint32_t slot = slot_out[b];
                assert(slot < pool_slots);
                for (uint32_t lane = 0; lane < 4u; lane++) {
                    verify_block_tok(k_pool, v_pool, k_row, v_row, slot, l, sel_blk[b] * 4u + lane);
                }
            }
        }
    }

    p36_mflashkv_stats st_warm;
    p36_mflashkv_get_stats(kv, &st_warm);

    /* Run 6 cyclic prefill scan rounds (n_tok = 32 > 16) over all 10 layers. */
    const uint32_t scan_pos0 = 4u * scan_blks - 1u;
    for (uint32_t r = 0; r < n_rounds; r++) {
        for (uint32_t l = 0; l < n_layers; l++) {
            for (uint32_t t = 0; t < pf_tok; t++) {
                const uint32_t lim_t = (uint32_t)(((uint64_t)scan_pos0 + t + 1ull) >> 2);
                uint32_t *row = sel_blk + (size_t)t * 512u;
                for (uint32_t b = 0; b < hot_blks; b++) {
                    row[b] = b;
                }
                for (uint32_t b = 0; b < cold_blks; b++) {
                    row[hot_blks + b] = hot_blks + r * cold_blks + b;
                }
                for (uint32_t b = scan_blks; b < lim_t; b++) {
                    row[b] = b % hot_blks;
                }
            }
            assert(p36_mflashkv_prepare_batch(kv, l, scan_pos0, pf_tok, sel_blk, slot_out, k_pool, v_pool));
            for (uint32_t b = 0; b < scan_blks; b++) {
                const uint32_t blk_id = sel_blk[b];
                const uint32_t slot = slot_out[b];
                assert(slot < pool_slots);
                for (uint32_t lane = 0; lane < 4u; lane++) {
                    verify_block_tok(k_pool, v_pool, k_row, v_row, slot, l, blk_id * 4u + lane);
                }
            }
        }
    }

    /* Also commit 400 new tokens 1 token at a time on layer 0 (writing lanes 0..3 per block)
     * and verify all 1800 hot blocks remain Protected & hit 100% on the next round! */
    for (uint32_t t = 0; t < 400u; t++) {
        const uint32_t pos = total_toks + t;
        fill_token_pattern(stage_k, 0u, pos, k_row, 0xA5u);
        fill_token_pattern(stage_v, 0u, pos, v_row, 0x5Au);
        assert(p36_mflashkv_commit_rows(kv, 0u, pos, 1u, stage_k, stage_v, k_pool, v_pool));
    }

    p36_mflashkv_stats st_pre_check;
    p36_mflashkv_get_stats(kv, &st_pre_check);
    for (uint32_t l = 0; l < n_layers; l++) {
        for (uint32_t b = 0; b < hot_blks; b++) {
            sel_blk[b] = b;
        }
        assert(p36_mflashkv_prepare_batch(kv, l, hot_pos0, 1u, sel_blk, slot_out, k_pool, v_pool));
        for (uint32_t b = 0; b < hot_blks; b++) {
            const uint32_t slot = slot_out[b];
            assert(slot < pool_slots);
            for (uint32_t lane = 0; lane < 4u; lane++) {
                verify_block_tok(k_pool, v_pool, k_row, v_row, slot, l, sel_blk[b] * 4u + lane);
            }
        }
    }

    p36_mflashkv_stats st;
    p36_mflashkv_get_stats(kv, &st);
    p36_mflashkv_print_stats(kv, stdout);
    if (policy && strcmp(policy, "slru") == 0) {
        /* All 1800 hot blocks must survive both the 6 scan rounds AND the 100-block 1-tok commits! */
        assert(st.block_hits - st_pre_check.block_hits == (uint64_t)n_layers * hot_blks);
        assert(st.block_misses - st_pre_check.block_misses == 0u);
    }
    const uint64_t scan_lookups = st_pre_check.block_lookups - st_warm.block_lookups;
    const uint64_t scan_hits = st_pre_check.block_hits - st_warm.block_hits;
    const double hit_pct = scan_lookups ? (100.0 * (double)scan_hits / (double)scan_lookups) : 0.0;

    free(sel_blk);
    free(slot_out);
    free(stage_k);
    free(stage_v);
    free(k_pool);
    free(v_pool);
    p36_mflashkv_destroy(kv);
    return hit_pct;
}

static void test_slru_cyclic_scan_resistance(void) {
    const double lru_hit_pct = run_cyclic_scan_policy("lru");
    const double slru_hit_pct = run_cyclic_scan_policy("slru");
    unsetenv("P36_NVME_KV_POLICY");

    printf("Cyclic 10-layer scan (60%% hot / 40%% cold): LRU=%.1f%% vs SLRU=%.1f%%\n",
           lru_hit_pct, slru_hit_pct);
    assert(lru_hit_pct < 10.0);
    assert(slru_hit_pct > 40.0);
    assert(slru_hit_pct > lru_hit_pct + 30.0);
    printf("[PASS] test_slru_cyclic_scan_resistance\n");
}

int main(void) {
    printf("Testing p36_mflashkv (P36_HAVE_LIBURING=%d)...\n",
#if defined(P36_HAVE_LIBURING) && P36_HAVE_LIBURING
           1
#else
           0
#endif
    );

    test_slots_helper_and_page_sizes();
    test_truncate_and_midblock_reload();
    test_overlapped_prepare_commit_keep_pin();
    test_sliding_window_and_concurrent_rw();
    test_reserve_direct_slots_and_prepare();
    test_slru_cyclic_scan_resistance();

    /* Heavy 10-layer 16,384-token (4,096 blocks/layer = 40,960 blocks total) eviction & reload on real NVMe with O_DIRECT. */
    const char *nvme_path = ".p36-test-mflashkv.bin";
    printf("--- Q8/Q4 (4096 B page), 10 layers, 16,384 tokens, pool_slots=512, O_DIRECT on %s ---\n", nvme_path);
    run_roundtrip_workload(10u, 16384u, 512u, 544u, 272u, nvme_path, true, true);
    unlink(nvme_path);

    /* F16/F16 (8192 B page) test with buffered /tmp path (works on both tmpfs and disk). */
    const char *tmp_path = "/tmp/.p36-test-mflashkv-f16.bin";
    printf("--- F16/F16 (8192 B page), 4 layers, 2,049 tokens (odd tail), pool_slots=256, on %s ---\n", tmp_path);
    run_roundtrip_workload(4u, 2049u, 256u, 1024u, 1024u, tmp_path, true, false);
    unlink(tmp_path);

    /* Explicit buffered fallback check (use_o_direct = false). */
    printf("--- Buffered I/O check (use_o_direct=false), auto temp file ---\n");
    run_roundtrip_workload(2u, 1027u, 128u, 544u, 272u, NULL, false, false);

    printf("ALL MFLASHKV TESTS PASSED!\n");
    return 0;
}
