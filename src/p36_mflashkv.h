#ifndef P36_MFLASHKV_H
#define P36_MFLASHKV_H

#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>

#ifdef __cplusplus
extern "C" {
#endif

#define P36_MFKV_BLK_TOKS 4u
#define P36_MFKV_MAX_LAYERS 16u
#define P36_MFKV_SLOT_STRIDE 513u /* 512 selected full blocks + 1 tail block slot */

typedef struct {
    uint32_t n_layers;
    uint32_t max_blocks_per_layer;
    uint32_t k_row_bytes;
    uint32_t v_row_bytes;
    uint32_t pool_slots;        /* number of 4-token slots in k_pool & v_pool */
    const char *backing_path;   /* NULL or empty => auto temp file in "." or "/var/tmp", unlinked */
    bool use_o_direct;          /* default true; auto-fallback to buffered if EINVAL */
} p36_mflashkv_config;

typedef struct {
    uint64_t block_lookups;
    uint64_t block_hits;
    uint64_t block_misses;
    uint64_t disk_reads;
    uint64_t disk_writes;
    uint64_t evictions;
    uint64_t read_bytes;
    uint64_t write_bytes;
    uint64_t read_ns;
    uint64_t write_ns;
    uint64_t prepare_calls;
    uint64_t zero_miss_calls;
    uint64_t pf_lookups, pf_hits, pf_misses, pf_read_ns;
    uint64_t dec_lookups, dec_hits, dec_misses, dec_read_ns;
    bool using_io_uring;
    bool using_o_direct;
} p36_mflashkv_stats;

typedef struct p36_mflashkv p36_mflashkv;

/* Helper to compute pool_slots from RAM budget in MiB (clamped to >= n_layers * 520). */
uint32_t p36_mflashkv_slots_for_mib(uint32_t ram_mib,
                                    uint32_t k_row_bytes,
                                    uint32_t v_row_bytes,
                                    uint32_t n_layers);

p36_mflashkv *p36_mflashkv_create(const p36_mflashkv_config *cfg);
void p36_mflashkv_destroy(p36_mflashkv *kv);
void p36_mflashkv_reset(p36_mflashkv *kv);

/* Truncate/rollback logical token count to `new_tokens` (invalidates blocks > new_tokens>>2,
 * keeps partial block <= new_tokens>>2 intact). */
void p36_mflashkv_truncate(p36_mflashkv *kv, uint32_t new_tokens);

/* Layer-specific truncate (useful for MTP layer rollback independently of trunk). */
void p36_mflashkv_truncate_layer(p36_mflashkv *kv, uint32_t layer, uint32_t new_tokens);

/* Commit newly produced KV rows [pos0, pos0 + n_tok) from contiguous staging buffers
 * (stage_k has n_tok * k_row_bytes, stage_v has n_tok * v_row_bytes) into LRU slots in
 * k_pool / v_pool. Newly completed 4-token blocks are flushed to NVMe (batched async via io_uring).
 * Note: if pos0 is mid-block (pos0 & 3 != 0) and that partial block was somehow evicted,
 * ensure its existing prefix lanes [0 .. pos0&3) are preserved. */
bool p36_mflashkv_commit_rows(p36_mflashkv *kv,
                              uint32_t layer,
                              uint32_t pos0,
                              uint32_t n_tok,
                              const uint8_t *stage_k,
                              const uint8_t *stage_v,
                              uint8_t *k_pool,
                              uint8_t *v_pool);

/* Like p36_mflashkv_commit_rows, but preserves the current pin_gen so slots pinned
 * by an immediately preceding p36_mflashkv_prepare_batch() (overlapped with GPU Q/K/V)
 * are never evicted while committing newly generated rows. */
bool p36_mflashkv_commit_rows_keep_pin(p36_mflashkv *kv,
                                       uint32_t layer,
                                       uint32_t pos0,
                                       uint32_t n_tok,
                                       const uint8_t *stage_k,
                                       const uint8_t *stage_v,
                                       uint8_t *k_pool,
                                       uint8_t *v_pool);

/* Pre-reserve and pin LRU slots for all blocks covered by [pos0, pos0 + n_tok)
 * (for direct GPU KV store into k_pool/v_pool without staging or Sync #2).
 * Writes the physical slot index for each block b in [pos0>>2 .. (pos0+n_tok-1)>>2]
 * into `slots_out[b - (pos0>>2)]` (caller provides at least (n_tok/4 + 2) entries).
 * If pos0 & 3 != 0 and the first block was evicted on disk, reloads it synchronously
 * so prefix lanes [0 .. pos0&3) are preserved before the GPU writes lanes [pos0&3..3].
 * Marks every reserved slot dirty=true, updates layer_valid_blocks, and pins them
 * with direct_pin so the immediately following p36_mflashkv_prepare_batch()
 * will NEVER evict or overwrite those slots.
 * Returns the number of blocks reserved (>0) on success, or 0 on error. */
uint32_t p36_mflashkv_reserve_direct_slots(p36_mflashkv *kv,
                                           uint32_t layer,
                                           uint32_t pos0,
                                           uint32_t n_tok,
                                           uint32_t *slots_out,
                                           uint32_t max_slots_out,
                                           uint8_t *k_pool,
                                           uint8_t *v_pool);

/* Given GPU-produced logical block indices `sel_blk` of shape [n_tok][512] for tokens
 * [pos0, pos0 + n_tok):
 * - Pins all referenced full blocks AND each token's incomplete tail block `(pos0+t+1)>>2` (when `(pos0+t+1)&3 != 0`).
 * - Fetches any non-resident referenced blocks from NVMe (LBA-sorted batched io_uring reads) into evicted LRU slots in k_pool/v_pool.
 * - Writes physical LRU slot indices into `slot_blk_out` of shape [n_tok][513], where:
 *     slot_blk_out[t * 513 + b] = physical slot for sel_blk[t * 512 + b] (for b < min((pos0+t+1)>>2, 512))
 *     slot_blk_out[t * 513 + 512] = physical slot for incomplete tail block `(pos0+t+1)>>2` (when `(pos0+t+1)&3 != 0`, else 0)
 * Returns false if unique blocks in this batch exceed pool_slots (caller should split n_tok into smaller sub-batches). */
bool p36_mflashkv_prepare_batch(p36_mflashkv *kv,
                                uint32_t layer,
                                uint32_t pos0,
                                uint32_t n_tok,
                                const uint32_t *sel_blk,
                                uint32_t *slot_blk_out,
                                uint8_t *k_pool,
                                uint8_t *v_pool);

void p36_mflashkv_get_stats(const p36_mflashkv *kv, p36_mflashkv_stats *out);
void p36_mflashkv_print_stats(const p36_mflashkv *kv, FILE *fp);
uint32_t p36_mflashkv_pool_slots(const p36_mflashkv *kv);
uint32_t p36_mflashkv_page_bytes(const p36_mflashkv *kv);

#ifdef __cplusplus
}
#endif

#endif /* P36_MFLASHKV_H */
