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
