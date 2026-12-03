/* =========================================================================
 * BasinKV Phase 2 — Bounded-RAM L2 UMA Pool + O_DIRECT io_uring NVMe Pager
 * for Inkling-2-Mini (8 full-attention layers, blk32 Q4_1/Q8/F16 layout).
 *
 * Design:
 *  - Each full-attention layer owns a fixed pool of `pool_slots` blk32 slots
 *    in kv_k[il]/kv_v[il] plus a host-coherent GPU page table `l2p_gpu[f]`
 *    mapping logical blk32 -> physical slot (or -1 when cold on NVMe).
 *  - All GPU writes/reads to kv_k/kv_v/l2p happen while GPU is active; all
 *    CPU mutations to l2p/kv_k/kv_v happen strictly between GPU submissions
 *    (zero GPU/DMA data race).
 *  - Async io_uring O_DIRECT reads land in a 4 KiB-aligned bounce buffer while
 *    the GPU computes the current token (12.5 ms), then promote into L2 slots
 *    before the next token submits (soft-deadline: decode NEVER stalls on SSD).
 *  - Swap file is opened O_DIRECT and immediately unlinked so crash/exit
 *    always reclaims 100% of disk space automatically.
 * ========================================================================= */

#ifdef __linux__
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>
#ifdef P36_HAVE_IO_URING
#include <liburing.h>
#endif
#endif

#define P36_BASIN_MAX_FULL_LAYERS 8u
#define P36_BASIN_MAX_INFLIGHT_R  64u
#define P36_BASIN_MAX_INFLIGHT_W  256u

typedef struct {
    int      fd;
    bool     use_uring;
#ifdef P36_HAVE_IO_URING
    struct io_uring ring_r;
    struct io_uring ring_w;
#endif
    uint32_t n_full;
    uint32_t logical_of_full[P36_BASIN_MAX_FULL_LAYERS];
    int8_t   full_of_logical[P36_INK_MAX_LOGICAL];

    uint32_t pool_slots;       /* Fixed physical blk32 slots per full layer in GPU UMA */
    uint32_t max_blks;         /* Max logical blk32 capacity (ctx_limit / 32) */
    uint64_t blk_k_bytes;      /* Bytes per blk32 (all 8 KV heads) for K (and for V) */
    uint64_t disk_half_bytes;  /* 4096-aligned K (or V) size on disk */
    uint64_t disk_blk_bytes;   /* 2 * disk_half_bytes (40 KiB exact for Q4_1!) */

    p36_gpu_tensor *l2p_gpu[P36_BASIN_MAX_FULL_LAYERS];
    int32_t        *l2p_ptr[P36_BASIN_MAX_FULL_LAYERS];
    p36_gpu_tensor *sel_gpu[P36_BASIN_MAX_FULL_LAYERS]; /* [8, 256] u32 host-visible last decode sel */
    uint32_t       *sel_ptr[P36_BASIN_MAX_FULL_LAYERS];
    uint32_t        sel_n_far[P36_BASIN_MAX_FULL_LAYERS];
    p36_gpu_tensor *pf_sel_gpu; /* [64, 8, 256] u32 host-visible prefill super-tile sel (512 KiB) */
    uint32_t       *pf_sel_ptr;

    int32_t  *p2l[P36_BASIN_MAX_FULL_LAYERS];
    uint64_t *last_use[P36_BASIN_MAX_FULL_LAYERS];
    uint8_t  *on_disk[P36_BASIN_MAX_FULL_LAYERS];
    uint8_t  *inflight_r[P36_BASIN_MAX_FULL_LAYERS];
    uint32_t  free_hint[P36_BASIN_MAX_FULL_LAYERS];
    bool      any_evicted[P36_BASIN_MAX_FULL_LAYERS];
    uint32_t  pending_flush_blk[P36_BASIN_MAX_FULL_LAYERS]; /* UINT32_MAX if none */

    uint8_t  *bounce_r;
    uint32_t  r_f[P36_BASIN_MAX_INFLIGHT_R];
    uint32_t  r_b[P36_BASIN_MAX_INFLIGHT_R];
    uint8_t   r_busy[P36_BASIN_MAX_INFLIGHT_R];
    uint32_t  r_inflight_n;

    uint8_t  *bounce_w;
    uint32_t  w_inflight_n;
    uint8_t  *sync_buf; /* Single 4096-aligned disk_blk_bytes buffer for synchronous fallback/evict */

    uint64_t  tick;
    uint32_t  prefetch_cap;
    uint32_t  prefill_topk;
    bool      print_stats;

    uint64_t  stat_evicts;
    uint64_t  stat_writes;
    uint64_t  stat_reads;
    uint64_t  stat_hits;
    uint64_t  stat_misses;
    /* Selected far blocks the attention shader skipped because their slot was
     * not resident (l2p < 0).  A cold miss is a cache statistic; a drop is a
     * token that silently attended less context than the selector chose, so it
     * must be reported next to any quality number.  Decode and prefill are
     * counted apart: a prefill drop corrupts the prompt representation itself. */
    uint64_t  stat_drops;
    uint64_t  stat_pf_drops;
    /* Dense paged prefill (no sparse selection) attends resident blocks only, so every
     * evicted block below the near window is context the prompt pass never saw (D2).
     * Counted per layer, per chunk, per KV head. Must be 0 for any valid long-context run. */
    uint64_t  stat_pf_unserved;
    uint64_t  stat_pf_tile_reads; /* evicted blocks streamed through the staging tiles by dense prefill */

    /* Exact dense paged prefill (Q2): evicted blocks are streamed from NVMe in tiles of
     * P36_BASIN_PF_TILE blocks into these staging buffers (never into the pool, so
     * residency/eviction are untouched).  Allocated lazily on first evicted prefill and
     * freed with the pager.  stage_*[s] holds one block at s * blk_k_bytes, exactly like a
     * pool slot, so the paged kernel reads it through `tile_l2p` (block -> staging index).
     * `carry` holds the online-softmax state across the tile passes of one chunk. */
    p36_gpu_tensor *stage_k, *stage_v, *tile_l2p, *res_l2p, *carry;
    uint64_t        carry_bytes;
} p36_basin_nvme_pager;

#define P36_BASIN_PF_TILE 128u

static inline bool p36_basin_bs_get(const uint8_t *bs, uint32_t b) {
    return (bs[b >> 3u] & (uint8_t)(1u << (b & 7u))) != 0u;
}

static inline void p36_basin_bs_set(uint8_t *bs, uint32_t b) {
    bs[b >> 3u] |= (uint8_t)(1u << (b & 7u));
}

static inline void p36_basin_bs_clr(uint8_t *bs, uint32_t b) {
    bs[b >> 3u] &= (uint8_t)~(1u << (b & 7u));
}

static inline uint64_t p36_basin_align4k(uint64_t n) {
    return (n + 4095ull) & ~4095ull;
}

static inline uint64_t p36_basin_disk_off(const p36_basin_nvme_pager *pg, uint32_t f, uint32_t b) {
    return ((uint64_t)b * (uint64_t)pg->n_full + (uint64_t)f) * pg->disk_blk_bytes;
}

static void p36_basin_mkdir_p(const char *dir) {
    char tmp[1024];
    size_t len = strlen(dir);
    if (len == 0 || len >= sizeof(tmp)) return;
    memcpy(tmp, dir, len + 1);
    for (size_t i = 1; i < len; i++) {
        if (tmp[i] == '/') {
            tmp[i] = '\0';
            (void)mkdir(tmp, 0755);
            tmp[i] = '/';
        }
    }
    (void)mkdir(tmp, 0755);
}

static void p36_basin_nvme_drain_writes(p36_basin_nvme_pager *pg) {
    if (!pg || pg->w_inflight_n == 0u) return;
#ifdef P36_HAVE_IO_URING
    if (pg->use_uring) {
        /* Queued SQEs may not be submitted yet (queue_write drains when the bounce ring is
         * full, before the caller's submit_writes): waiting on them unsubmitted hangs. */
        io_uring_submit(&pg->ring_w);
        while (pg->w_inflight_n > 0u) {
            struct io_uring_cqe *cqe = NULL;
            int rc = io_uring_wait_cqe(&pg->ring_w, &cqe);
            if (rc < 0) break;
            io_uring_cqe_seen(&pg->ring_w, cqe);
            pg->w_inflight_n--;
        }
    }
#endif
}

static void p36_basin_nvme_drain_reads_sync(p36_basin_nvme_pager *pg) {
    if (!pg || pg->r_inflight_n == 0u) return;
#ifdef P36_HAVE_IO_URING
    if (pg->use_uring) {
        while (pg->r_inflight_n > 0u) {
            struct io_uring_cqe *cqe = NULL;
            int rc = io_uring_wait_cqe(&pg->ring_r, &cqe);
            if (rc < 0) break;
            uint32_t idx = (uint32_t)io_uring_cqe_get_data64(cqe);
            if (idx < P36_BASIN_MAX_INFLIGHT_R && pg->r_busy[idx]) {
                p36_basin_bs_clr(pg->inflight_r[pg->r_f[idx]], pg->r_b[idx]);
                pg->r_busy[idx] = 0u;
            }
            io_uring_cqe_seen(&pg->ring_r, cqe);
            pg->r_inflight_n--;
        }
    }
#endif
}

static void p36_basin_nvme_reset(p36_basin_nvme_pager *pg) {
    if (!pg) return;
    p36_basin_nvme_drain_reads_sync(pg);
    p36_basin_nvme_drain_writes(pg);
    const size_t bs_bytes = (size_t)((pg->max_blks + 7u) >> 3u);
    for (uint32_t f = 0u; f < pg->n_full; f++) {
        for (uint32_t b = 0u; b < pg->max_blks; b++) pg->l2p_ptr[f][b] = -1;
        for (uint32_t s = 0u; s < pg->pool_slots; s++) {
            pg->p2l[f][s] = -1;
            pg->last_use[f][s] = 0u;
        }
        memset(pg->on_disk[f], 0, bs_bytes);
        memset(pg->inflight_r[f], 0, bs_bytes);
        pg->free_hint[f] = 0u;
        pg->any_evicted[f] = false;
        pg->sel_n_far[f] = 0u;
        pg->pending_flush_blk[f] = UINT32_MAX;
    }
    pg->tick = 1u;
}

static void p36_basin_nvme_free(p36_basin_nvme_pager *pg) {
    if (!pg) return;
    if (pg->print_stats) {
        fprintf(stderr,
                "p36: basinkv-nvme stats: pool=%u blks/layer (%.1f MiB) evicts=%llu writes=%llu reads=%llu hits=%llu misses=%llu drops=%llu pf_drops=%llu pf_unserved=%llu pf_tile_reads=%llu\n",
                pg->pool_slots,
                (double)(2ull * pg->n_full * pg->pool_slots * pg->blk_k_bytes) / (1024.0 * 1024.0),
                (unsigned long long)pg->stat_evicts,
                (unsigned long long)pg->stat_writes,
                (unsigned long long)pg->stat_reads,
                (unsigned long long)pg->stat_hits,
                (unsigned long long)pg->stat_misses,
                (unsigned long long)pg->stat_drops,
                (unsigned long long)pg->stat_pf_drops,
                (unsigned long long)pg->stat_pf_unserved,
                (unsigned long long)pg->stat_pf_tile_reads);
    }
    p36_basin_nvme_drain_reads_sync(pg);
    p36_basin_nvme_drain_writes(pg);
#ifdef P36_HAVE_IO_URING
    if (pg->use_uring) {
        io_uring_queue_exit(&pg->ring_r);
        io_uring_queue_exit(&pg->ring_w);
    }
#endif
    if (pg->fd >= 0) close(pg->fd);
    p36_gpu_tensor_free(pg->stage_k);
    p36_gpu_tensor_free(pg->stage_v);
    p36_gpu_tensor_free(pg->tile_l2p);
    p36_gpu_tensor_free(pg->res_l2p);
    p36_gpu_tensor_free(pg->carry);
    for (uint32_t f = 0u; f < pg->n_full; f++) {
        p36_gpu_tensor_free(pg->l2p_gpu[f]);
        p36_gpu_tensor_free(pg->sel_gpu[f]);
        free(pg->p2l[f]);
        free(pg->last_use[f]);
        free(pg->on_disk[f]);
        free(pg->inflight_r[f]);
    }
    p36_gpu_tensor_free(pg->pf_sel_gpu);
    free(pg->bounce_r);
    free(pg->bounce_w);
    free(pg->sync_buf);
    free(pg);
}

static p36_basin_nvme_pager *p36_basin_nvme_create(const char *dir,
                                                   uint32_t    ctx_limit,
                                                   uint32_t    ram_mb,
                                                   uint32_t    prefetch_cap,
                                                   uint32_t    prefill_topk,
                                                   bool        print_stats,
                                                   const bool *is_swa_logical,
                                                   uint32_t    n_logical,
                                                   uint64_t    kv_row_bytes) {
    p36_basin_nvme_pager *pg = xcalloc(1, sizeof(*pg));
    pg->fd = -1;
    pg->prefetch_cap = prefetch_cap;
    pg->prefill_topk = prefill_topk;
    pg->print_stats = print_stats;
    for (uint32_t il = 0u; il < P36_INK_MAX_LOGICAL; il++) pg->full_of_logical[il] = -1;
    for (uint32_t il = 0u; il < n_logical && pg->n_full < P36_BASIN_MAX_FULL_LAYERS; il++) {
        if (!is_swa_logical[il]) {
            pg->full_of_logical[il] = (int8_t)pg->n_full;
            pg->logical_of_full[pg->n_full] = il;
            pg->n_full++;
        }
    }
    if (pg->n_full == 0u) goto fail;

    pg->blk_k_bytes = 32ull * kv_row_bytes;
    pg->disk_half_bytes = p36_basin_align4k(pg->blk_k_bytes);
    pg->disk_blk_bytes = 2ull * pg->disk_half_bytes;
    pg->max_blks = (ctx_limit + 31u) >> 5u;
    if (pg->max_blks < 256u) pg->max_blks = 256u;

    /* Compute fixed physical blk32 slots per full layer from RAM budget.
     * Minimum 256 slots (8,192 tok = ~80 MiB Q4_1) guarantees room for sinks + 1024 local + 1024 chunk + far cache. */
    uint64_t per_slot_all_layers = 2ull * (uint64_t)pg->n_full * pg->blk_k_bytes;
    uint64_t budget_bytes = (uint64_t)ram_mb * 1024ull * 1024ull;
    uint32_t slots = (uint32_t)(budget_bytes / per_slot_all_layers);
    if (slots < 256u) slots = 256u;
    if (slots > pg->max_blks) slots = pg->max_blks;
    pg->pool_slots = slots;

    p36_basin_mkdir_p(dir);
    char path[1024];
    snprintf(path, sizeof(path), "%s/p36_basinkv_%ld_%p.bin", dir, (long)getpid(), (void *)pg);
    pg->fd = open(path, O_CREAT | O_RDWR | O_TRUNC | O_DIRECT, 0600);
    if (pg->fd < 0) {
        fprintf(stderr, "p36: basinkv-nvme open(O_DIRECT) failed on %s: %s (retrying without O_DIRECT)\n",
                path, strerror(errno));
        pg->fd = open(path, O_CREAT | O_RDWR | O_TRUNC, 0600);
        if (pg->fd < 0) {
            fprintf(stderr, "p36: basinkv-nvme open failed on %s: %s\n", path, strerror(errno));
            goto fail;
        }
    }
    /* Unlink immediately so disk space is guaranteed reclaimed on exit or crash. */
    (void)unlink(path);

#ifdef P36_HAVE_IO_URING
    if (io_uring_queue_init(128, &pg->ring_r, 0) == 0) {
        if (io_uring_queue_init(384, &pg->ring_w, 0) == 0) {
            pg->use_uring = true;
        } else {
            io_uring_queue_exit(&pg->ring_r);
        }
    }
#endif

    if (posix_memalign((void **)&pg->bounce_r, 4096, (size_t)P36_BASIN_MAX_INFLIGHT_R * (size_t)pg->disk_blk_bytes) != 0 ||
        posix_memalign((void **)&pg->bounce_w, 4096, (size_t)P36_BASIN_MAX_INFLIGHT_W * (size_t)pg->disk_blk_bytes) != 0 ||
        posix_memalign((void **)&pg->sync_buf, 4096, (size_t)pg->disk_blk_bytes) != 0) {
        goto fail;
    }

    const size_t bs_bytes = (size_t)((pg->max_blks + 7u) >> 3u);
    for (uint32_t f = 0u; f < pg->n_full; f++) {
        pg->l2p_gpu[f] = p36_gpu_tensor_alloc((uint64_t)pg->max_blks * sizeof(int32_t));
        pg->sel_gpu[f] = p36_gpu_tensor_alloc(8ull * 256ull * sizeof(uint32_t));
        if (!pg->l2p_gpu[f] || !pg->sel_gpu[f]) goto fail;
        pg->l2p_ptr[f] = (int32_t *)p36_gpu_tensor_contents(pg->l2p_gpu[f]);
        pg->sel_ptr[f] = (uint32_t *)p36_gpu_tensor_contents(pg->sel_gpu[f]);
        if (!pg->l2p_ptr[f] || !pg->sel_ptr[f]) goto fail;
        pg->p2l[f] = xmalloc((size_t)pg->pool_slots * sizeof(int32_t));
        pg->last_use[f] = xcalloc(pg->pool_slots, sizeof(uint64_t));
        pg->on_disk[f] = xcalloc(bs_bytes, 1);
        pg->inflight_r[f] = xcalloc(bs_bytes, 1);
    }
    pg->pf_sel_gpu = p36_gpu_tensor_alloc(64ull * 8ull * 256ull * sizeof(uint32_t));
    if (!pg->pf_sel_gpu) goto fail;
    pg->pf_sel_ptr = (uint32_t *)p36_gpu_tensor_contents(pg->pf_sel_gpu);
    if (!pg->pf_sel_ptr) goto fail;

    p36_basin_nvme_reset(pg);
    fprintf(stderr,
            "p36: basinkv-nvme active: dir=%s io_uring=%d pool=%u blks/layer (%u tok, %.1f MiB KV) max_ctx=%u\n",
            dir, pg->use_uring ? 1 : 0, pg->pool_slots, pg->pool_slots * 32u,
            (double)(2ull * pg->n_full * pg->pool_slots * pg->blk_k_bytes) / (1024.0 * 1024.0),
            pg->max_blks * 32u);
    return pg;

fail:
    p36_basin_nvme_free(pg);
    return NULL;
}

/* Synchronous single-block flush used only if an un-flushed block must be evicted. */
static bool p36_basin_nvme_flush_sync(p36_basin_nvme_pager *pg,
                                      uint32_t              f,
                                      uint32_t              log_blk,
                                      uint32_t              phys_slot,
                                      p36_gpu_tensor       *kv_k,
                                      p36_gpu_tensor       *kv_v) {
    const uint8_t *kp = (const uint8_t *)p36_gpu_tensor_contents(kv_k);
    const uint8_t *vp = (const uint8_t *)p36_gpu_tensor_contents(kv_v);
    if (!kp || !vp) return false;
    memcpy(pg->sync_buf, kp + (uint64_t)phys_slot * pg->blk_k_bytes, (size_t)pg->blk_k_bytes);
    memcpy(pg->sync_buf + pg->disk_half_bytes, vp + (uint64_t)phys_slot * pg->blk_k_bytes, (size_t)pg->blk_k_bytes);
    off_t off = (off_t)p36_basin_disk_off(pg, f, log_blk);
    ssize_t n = pwrite(pg->fd, pg->sync_buf, (size_t)pg->disk_blk_bytes, off);
    if (n != (ssize_t)pg->disk_blk_bytes) return false;
    p36_basin_bs_set(pg->on_disk[f], log_blk);
    pg->stat_writes++;
    return true;
}

/* Allocate or reuse a physical slot for logical block `log_blk` in full layer `f`.
 * Any slot holding `ob < sink_blks` or `ob >= pin_from_blk` is pinned and never evicted. */
static int32_t p36_basin_nvme_alloc_slot(p36_basin_nvme_pager *pg,
                                         uint32_t              f,
                                         uint32_t              log_blk,
                                         uint32_t              sink_blks,
                                         uint32_t              pin_from_blk,
                                         p36_gpu_tensor       *kv_k,
                                         p36_gpu_tensor       *kv_v) {
    if (log_blk >= pg->max_blks) return -1;
    int32_t cur = pg->l2p_ptr[f][log_blk];
    if (cur >= 0) {
        pg->last_use[f][cur] = ++pg->tick;
        return cur;
    }

    /* 1. Fast path: grab next unused physical slot (preserves identity mapping up to pool_slots!). */
    if (pg->free_hint[f] < pg->pool_slots) {
        for (uint32_t s = pg->free_hint[f]; s < pg->pool_slots; s++) {
            if (pg->p2l[f][s] < 0) {
                pg->free_hint[f] = s + 1u;
                pg->l2p_ptr[f][log_blk] = (int32_t)s;
                pg->p2l[f][s] = (int32_t)log_blk;
                pg->last_use[f][s] = ++pg->tick;
                return (int32_t)s;
            }
        }
        pg->free_hint[f] = pg->pool_slots;
    }

    /* 2. LRU eviction over unpinned slots. */
    int32_t best_s = -1;
    uint64_t best_t = UINT64_MAX;
    for (uint32_t s = 0u; s < pg->pool_slots; s++) {
        int32_t ob = pg->p2l[f][s];
        if (ob < 0) {
            best_s = (int32_t)s;
            break;
        }
        if ((uint32_t)ob < sink_blks || (uint32_t)ob >= pin_from_blk) continue;
        if (pg->last_use[f][s] < best_t) {
            best_t = pg->last_use[f][s];
            best_s = (int32_t)s;
        }
    }
    if (best_s < 0) return -1;

    int32_t old_b = pg->p2l[f][best_s];
    if (old_b >= 0) {
        if (!p36_basin_bs_get(pg->on_disk[f], (uint32_t)old_b)) {
            if (!p36_basin_nvme_flush_sync(pg, f, (uint32_t)old_b, (uint32_t)best_s, kv_k, kv_v)) {
                return -1;
            }
        }
        pg->l2p_ptr[f][old_b] = -1;
        pg->any_evicted[f] = true;
        pg->stat_evicts++;
    }

    pg->l2p_ptr[f][log_blk] = best_s;
    pg->p2l[f][best_s] = (int32_t)log_blk;
    pg->last_use[f][best_s] = ++pg->tick;
    return best_s;
}

/* Queue async O_DIRECT write for a completed blk32 block (called when GPU is idle). */
static void p36_basin_nvme_queue_write(p36_basin_nvme_pager *pg,
                                       uint32_t              f,
                                       uint32_t              log_blk,
                                       p36_gpu_tensor       *kv_k,
                                       p36_gpu_tensor       *kv_v) {
    if (!pg || log_blk >= pg->max_blks) return;
    int32_t s = pg->l2p_ptr[f][log_blk];
    if (s < 0) return;

    if (pg->w_inflight_n >= P36_BASIN_MAX_INFLIGHT_W) {
        p36_basin_nvme_drain_writes(pg);
    }

    const uint8_t *kp = (const uint8_t *)p36_gpu_tensor_contents(kv_k);
    const uint8_t *vp = (const uint8_t *)p36_gpu_tensor_contents(kv_v);
    if (!kp || !vp) return;

    uint32_t wi = pg->w_inflight_n;
    uint8_t *dst = pg->bounce_w + (uint64_t)wi * pg->disk_blk_bytes;
    memcpy(dst, kp + (uint64_t)s * pg->blk_k_bytes, (size_t)pg->blk_k_bytes);
    memcpy(dst + pg->disk_half_bytes, vp + (uint64_t)s * pg->blk_k_bytes, (size_t)pg->blk_k_bytes);
    off_t off = (off_t)p36_basin_disk_off(pg, f, log_blk);

#ifdef P36_HAVE_IO_URING
    if (pg->use_uring) {
        struct io_uring_sqe *sqe = io_uring_get_sqe(&pg->ring_w);
        if (sqe) {
            io_uring_prep_write(sqe, pg->fd, dst, (unsigned)pg->disk_blk_bytes, (uint64_t)off);
            pg->w_inflight_n++;
            p36_basin_bs_set(pg->on_disk[f], log_blk);
            pg->stat_writes++;
            return;
        }
    }
#endif
    if (pwrite(pg->fd, dst, (size_t)pg->disk_blk_bytes, off) == (ssize_t)pg->disk_blk_bytes) {
        p36_basin_bs_set(pg->on_disk[f], log_blk);
        pg->stat_writes++;
    }
}

static void p36_basin_nvme_submit_writes(p36_basin_nvme_pager *pg) {
#ifdef P36_HAVE_IO_URING
    if (pg && pg->use_uring && pg->w_inflight_n > 0u) {
        io_uring_submit(&pg->ring_w);
    }
#else
    (void)pg;
#endif
}

/* Promote completed async NVMe reads into L2 GPU slots (non-blocking if !wait_all). */
static void p36_basin_nvme_promote_reads(p36_basin_nvme_pager *pg,
                                         bool                  wait_all,
                                         uint32_t              sink_blks,
                                         uint32_t              pin_from_blk,
                                         p36_gpu_tensor      **kv_k_all,
                                         p36_gpu_tensor      **kv_v_all) {
    if (!pg || pg->r_inflight_n == 0u) return;
#ifdef P36_HAVE_IO_URING
    if (!pg->use_uring) return;
    while (pg->r_inflight_n > 0u) {
        struct io_uring_cqe *cqe = NULL;
        int rc = wait_all ? io_uring_wait_cqe(&pg->ring_r, &cqe)
                          : io_uring_peek_cqe(&pg->ring_r, &cqe);
        if (rc != 0 || !cqe) break;
        uint32_t idx = (uint32_t)io_uring_cqe_get_data64(cqe);
        int res = cqe->res;
        io_uring_cqe_seen(&pg->ring_r, cqe);
        pg->r_inflight_n--;

        if (idx < P36_BASIN_MAX_INFLIGHT_R && pg->r_busy[idx]) {
            uint32_t f = pg->r_f[idx];
            uint32_t b = pg->r_b[idx];
            pg->r_busy[idx] = 0u;
            p36_basin_bs_clr(pg->inflight_r[f], b);
            if (res == (int)pg->disk_blk_bytes && pg->l2p_ptr[f][b] < 0) {
                uint32_t il = pg->logical_of_full[f];
                int32_t s = p36_basin_nvme_alloc_slot(pg, f, b, sink_blks, pin_from_blk,
                                                      kv_k_all[il], kv_v_all[il]);
                if (s >= 0) {
                    uint8_t *kp = (uint8_t *)p36_gpu_tensor_contents(kv_k_all[il]);
                    uint8_t *vp = (uint8_t *)p36_gpu_tensor_contents(kv_v_all[il]);
                    const uint8_t *src = pg->bounce_r + (uint64_t)idx * pg->disk_blk_bytes;
                    if (kp && vp) {
                        memcpy(kp + (uint64_t)s * pg->blk_k_bytes, src, (size_t)pg->blk_k_bytes);
                        memcpy(vp + (uint64_t)s * pg->blk_k_bytes, src + pg->disk_half_bytes, (size_t)pg->blk_k_bytes);
                    }
                    pg->stat_reads++;
                }
            }
        }
    }
#else
    (void)wait_all; (void)sink_blks; (void)pin_from_blk; (void)kv_k_all; (void)kv_v_all;
#endif
}

/* Count the (head, block) slots the sparse attention shader had to skip for
 * layer `f`.  The shader's block table is `sel_ptr` and it does `continue` when
 * `l2p[blk] < 0`, so this is exactly the set of context the selector chose and
 * the token did not see.  Call after the GPU sync to attribute the step that
 * just finished. */
static uint64_t p36_basin_nvme_count_drops(p36_basin_nvme_pager *pg, uint32_t f,
                                           uint32_t n_head_kv) {
    if (!pg || f >= pg->n_full) return 0u;
    uint32_t n_sel = pg->sel_n_far[f];
    if (n_sel == 0u) return 0u;
    if (n_sel > 256u) n_sel = 256u;
    uint64_t drops = 0u;
    for (uint32_t h = 0u; h < n_head_kv; h++) {
        const uint32_t *row = pg->sel_ptr[f] + (uint64_t)h * 256u;
        for (uint32_t i = 0u; i < n_sel; i++) {
            uint32_t b = row[i];
            if (b < pg->max_blks && pg->l2p_ptr[f][b] < 0) drops++;
        }
    }
    return drops;
}

/* Same accounting for the block-sparse prefill: `pf_sel_ptr` holds the per-tile
 * selection the prefill attention reads, so a cold entry there means 64 prompt
 * tokens lost that block during the forward pass itself. */
static uint64_t p36_basin_nvme_count_prefill_drops(p36_basin_nvme_pager *pg, uint32_t f,
                                                   uint32_t n_tiles, uint32_t n_head_kv,
                                                   uint32_t n_sel_far) {
    if (!pg || f >= pg->n_full || !pg->pf_sel_ptr) return 0u;
    if (n_tiles == 0u || n_sel_far == 0u) return 0u;
    if (n_tiles > 64u) n_tiles = 64u;
    if (n_sel_far > 256u) n_sel_far = 256u;
    uint64_t drops = 0u;
    for (uint32_t ti = 0u; ti < n_tiles; ti++) {
        const uint32_t *tile = pg->pf_sel_ptr + (uint64_t)ti * n_head_kv * 256u;
        for (uint32_t h = 0u; h < n_head_kv; h++) {
            const uint32_t *row = tile + (uint64_t)h * 256u;
            for (uint32_t i = 0u; i < n_sel_far; i++) {
                uint32_t b = row[i];
                if (b < pg->max_blks && pg->l2p_ptr[f][b] < 0) drops++;
            }
        }
    }
    return drops;
}

/* Read evicted blocks `blks[0..n)` of layer `f` from NVMe straight into the staging
 * buffers (kp/vp, one pool-slot-sized entry per index).  Synchronous: returns when every
 * read finished.  ok[i] = 1 if block i was read; a block that is not on disk or fails
 * to read stays 0 and the caller must not attend it.  Caller guarantees no async reads are
 * in flight on ring_r (all paths wait_all before returning) and that the GPU is idle. */
static void p36_basin_nvme_read_tile(p36_basin_nvme_pager *pg, uint32_t f,
                                     const uint32_t *blks, uint32_t n,
                                     uint8_t *kp, uint8_t *vp, uint8_t *ok) {
    p36_basin_nvme_drain_reads_sync(pg);
    if (pg->w_inflight_n > 0u) p36_basin_nvme_drain_writes(pg); /* reads must see durable data */
    for (uint32_t i = 0u; i < n; i++) ok[i] = 0u;
    for (uint32_t base = 0u; base < n; base += P36_BASIN_MAX_INFLIGHT_R) {
        uint32_t cnt = n - base < P36_BASIN_MAX_INFLIGHT_R ? n - base : P36_BASIN_MAX_INFLIGHT_R;
        uint32_t queued = 0u;
        for (uint32_t j = 0u; j < cnt; j++) {
            uint32_t i = base + j, b = blks[i];
            if (b >= pg->max_blks || pg->l2p_ptr[f][b] >= 0 || !p36_basin_bs_get(pg->on_disk[f], b)) continue;
            uint8_t *dst = pg->bounce_r + (uint64_t)j * pg->disk_blk_bytes;
#ifdef P36_HAVE_IO_URING
            if (pg->use_uring) {
                struct io_uring_sqe *sqe = io_uring_get_sqe(&pg->ring_r);
                if (sqe) {
                    io_uring_prep_read(sqe, pg->fd, dst, (unsigned)pg->disk_blk_bytes,
                                       p36_basin_disk_off(pg, f, b));
                    io_uring_sqe_set_data64(sqe, (uint64_t)j);
                    queued++;
                    continue;
                }
            }
#endif
            if (pread(pg->fd, dst, (size_t)pg->disk_blk_bytes,
                      (off_t)p36_basin_disk_off(pg, f, b)) == (ssize_t)pg->disk_blk_bytes)
                ok[i] = 1u;
        }
#ifdef P36_HAVE_IO_URING
        if (queued > 0u) {
            io_uring_submit(&pg->ring_r);
            for (uint32_t q = 0u; q < queued; q++) {
                struct io_uring_cqe *cqe = NULL;
                if (io_uring_wait_cqe(&pg->ring_r, &cqe) != 0 || !cqe) break;
                uint32_t j = (uint32_t)io_uring_cqe_get_data64(cqe);
                if (cqe->res == (int)pg->disk_blk_bytes && j < cnt) ok[base + j] = 1u;
                io_uring_cqe_seen(&pg->ring_r, cqe);
            }
        }
#endif
        for (uint32_t j = 0u; j < cnt; j++) {
            if (!ok[base + j]) continue;
            const uint8_t *src = pg->bounce_r + (uint64_t)j * pg->disk_blk_bytes;
            memcpy(kp + (uint64_t)(base + j) * pg->blk_k_bytes, src, (size_t)pg->blk_k_bytes);
            memcpy(vp + (uint64_t)(base + j) * pg->blk_k_bytes, src + pg->disk_half_bytes, (size_t)pg->blk_k_bytes);
        }
    }
}

/* Queue async (or sync when !use_uring) NVMe reads for cold blocks in `sel_ptr[f]`. */
static uint32_t p36_basin_nvme_prefetch_layer(p36_basin_nvme_pager *pg,
                                              uint32_t              f,
                                              uint32_t              n_head_kv,
                                              uint32_t              n_sel_far,
                                              uint32_t              max_fetch,
                                              bool                  sync_now,
                                              uint32_t              sink_blks,
                                              uint32_t              pin_from_blk,
                                              p36_gpu_tensor       *kv_k,
                                              p36_gpu_tensor       *kv_v) {
    if (!pg || n_sel_far == 0u || !pg->any_evicted[f]) return 0u;
    (void)sync_now;
    const uint32_t *sel = pg->sel_ptr[f];
    uint32_t queued = 0u;

    /* Ensure any pending NVMe writes are durable before reading from disk. */
    if (pg->w_inflight_n > 0u) p36_basin_nvme_drain_writes(pg);

    for (uint32_t i = 0u; i < n_sel_far; i++) {
        for (uint32_t h = 0u; h < n_head_kv; h++) {
            uint32_t b = sel[h * 256u + i];
            if (b >= pg->max_blks) continue;
            int32_t s = pg->l2p_ptr[f][b];
            if (s >= 0) {
                pg->last_use[f][s] = ++pg->tick;
                pg->stat_hits++;
                continue;
            }
            pg->stat_misses++;
            if (queued >= max_fetch) continue;
            if (!p36_basin_bs_get(pg->on_disk[f], b)) continue;
            if (p36_basin_bs_get(pg->inflight_r[f], b)) continue;

#ifdef P36_HAVE_IO_URING
            if (pg->use_uring && !sync_now) {
                int slot_idx = -1;
                for (uint32_t k = 0u; k < P36_BASIN_MAX_INFLIGHT_R; k++) {
                    if (!pg->r_busy[k]) { slot_idx = (int)k; break; }
                }
                if (slot_idx < 0) continue;
                struct io_uring_sqe *sqe = io_uring_get_sqe(&pg->ring_r);
                if (!sqe) continue;
                pg->r_busy[slot_idx] = 1u;
                pg->r_f[slot_idx] = f;
                pg->r_b[slot_idx] = b;
                p36_basin_bs_set(pg->inflight_r[f], b);
                uint8_t *dst = pg->bounce_r + (uint64_t)slot_idx * pg->disk_blk_bytes;
                io_uring_prep_read(sqe, pg->fd, dst, (unsigned)pg->disk_blk_bytes,
                                   p36_basin_disk_off(pg, f, b));
                io_uring_sqe_set_data64(sqe, (uint64_t)slot_idx);
                pg->r_inflight_n++;
                queued++;
                continue;
            }
            if (pg->use_uring && sync_now) {
                /* Batch into ring_r; caller calls promote_reads(wait_all=true). */
                int slot_idx = -1;
                for (uint32_t k = 0u; k < P36_BASIN_MAX_INFLIGHT_R; k++) {
                    if (!pg->r_busy[k]) { slot_idx = (int)k; break; }
                }
                if (slot_idx >= 0) {
                    struct io_uring_sqe *sqe = io_uring_get_sqe(&pg->ring_r);
                    if (sqe) {
                        pg->r_busy[slot_idx] = 1u;
                        pg->r_f[slot_idx] = f;
                        pg->r_b[slot_idx] = b;
                        p36_basin_bs_set(pg->inflight_r[f], b);
                        uint8_t *dst = pg->bounce_r + (uint64_t)slot_idx * pg->disk_blk_bytes;
                        io_uring_prep_read(sqe, pg->fd, dst, (unsigned)pg->disk_blk_bytes,
                                           p36_basin_disk_off(pg, f, b));
                        io_uring_sqe_set_data64(sqe, (uint64_t)slot_idx);
                        pg->r_inflight_n++;
                        queued++;
                        continue;
                    }
                }
            }
#endif
            /* Synchronous POSIX pread fallback */
            off_t off = (off_t)p36_basin_disk_off(pg, f, b);
            if (pread(pg->fd, pg->sync_buf, (size_t)pg->disk_blk_bytes, off) == (ssize_t)pg->disk_blk_bytes) {
                int32_t ns = p36_basin_nvme_alloc_slot(pg, f, b, sink_blks, pin_from_blk, kv_k, kv_v);
                if (ns >= 0) {
                    uint8_t *kp = (uint8_t *)p36_gpu_tensor_contents(kv_k);
                    uint8_t *vp = (uint8_t *)p36_gpu_tensor_contents(kv_v);
                    if (kp && vp) {
                        memcpy(kp + (uint64_t)ns * pg->blk_k_bytes, pg->sync_buf, (size_t)pg->blk_k_bytes);
                        memcpy(vp + (uint64_t)ns * pg->blk_k_bytes, pg->sync_buf + pg->disk_half_bytes, (size_t)pg->blk_k_bytes);
                    }
                    pg->stat_reads++;
                    queued++;
                }
            }
        }
    }
    return queued;
}

static void p36_basin_nvme_submit_reads(p36_basin_nvme_pager *pg) {
#ifdef P36_HAVE_IO_URING
    if (pg && pg->use_uring && pg->r_inflight_n > 0u) {
        io_uring_submit(&pg->ring_r);
    }
#else
    (void)pg;
#endif
}

/* Pull union of cold misses across all S prefill 64-token super-tiles (prioritizing
 * the final tile first so end-of-prompt needle queries are always resident for decode). */
static uint32_t p36_basin_nvme_prefetch_prefill(p36_basin_nvme_pager *pg,
                                                uint32_t              f,
                                                uint32_t              n_tiles,
                                                uint32_t              n_head_kv,
                                                uint32_t              n_sel_far,
                                                uint32_t              max_fetch,
                                                uint32_t              sink_blks,
                                                uint32_t              pin_from_blk,
                                                p36_gpu_tensor       *kv_k,
                                                p36_gpu_tensor       *kv_v) {
    if (!pg || !pg->pf_sel_ptr || n_tiles == 0u || n_sel_far == 0u || !pg->any_evicted[f]) return 0u;
    if (n_tiles > 64u) n_tiles = 64u;
    if (pg->w_inflight_n > 0u) p36_basin_nvme_drain_writes(pg);

    uint32_t queued = 0u;
    for (uint32_t ti = 0u; ti < n_tiles && queued < max_fetch; ti++) {
        uint32_t qt = n_tiles - 1u - ti; /* Last tile first */
        const uint32_t *tile_sel = pg->pf_sel_ptr + (uint64_t)qt * n_head_kv * 256u;
        for (uint32_t i = 0u; i < n_sel_far && queued < max_fetch; i++) {
            for (uint32_t h = 0u; h < n_head_kv && queued < max_fetch; h++) {
                uint32_t b = tile_sel[h * 256u + i];
                if (b >= pg->max_blks) continue;
                int32_t s = pg->l2p_ptr[f][b];
                if (s >= 0) {
                    pg->last_use[f][s] = ++pg->tick;
                    pg->stat_hits++;
                    continue;
                }
                pg->stat_misses++;
                if (!p36_basin_bs_get(pg->on_disk[f], b)) continue;
                if (p36_basin_bs_get(pg->inflight_r[f], b)) continue;

#ifdef P36_HAVE_IO_URING
                if (pg->use_uring) {
                    int slot_idx = -1;
                    for (uint32_t k = 0u; k < P36_BASIN_MAX_INFLIGHT_R; k++) {
                        if (!pg->r_busy[k]) { slot_idx = (int)k; break; }
                    }
                    if (slot_idx >= 0) {
                        struct io_uring_sqe *sqe = io_uring_get_sqe(&pg->ring_r);
                        if (sqe) {
                            pg->r_busy[slot_idx] = 1u;
                            pg->r_f[slot_idx] = f;
                            pg->r_b[slot_idx] = b;
                            p36_basin_bs_set(pg->inflight_r[f], b);
                            uint8_t *dst = pg->bounce_r + (uint64_t)slot_idx * pg->disk_blk_bytes;
                            io_uring_prep_read(sqe, pg->fd, dst, (unsigned)pg->disk_blk_bytes,
                                               p36_basin_disk_off(pg, f, b));
                            io_uring_sqe_set_data64(sqe, (uint64_t)slot_idx);
                            pg->r_inflight_n++;
                            queued++;
                            continue;
                        }
                    }
                }
#endif
                off_t off = (off_t)p36_basin_disk_off(pg, f, b);
                if (pread(pg->fd, pg->sync_buf, (size_t)pg->disk_blk_bytes, off) == (ssize_t)pg->disk_blk_bytes) {
                    int32_t ns = p36_basin_nvme_alloc_slot(pg, f, b, sink_blks, pin_from_blk, kv_k, kv_v);
                    if (ns >= 0) {
                        uint8_t *kp = (uint8_t *)p36_gpu_tensor_contents(kv_k);
                        uint8_t *vp = (uint8_t *)p36_gpu_tensor_contents(kv_v);
                        if (kp && vp) {
                            memcpy(kp + (uint64_t)ns * pg->blk_k_bytes, pg->sync_buf, (size_t)pg->blk_k_bytes);
                            memcpy(vp + (uint64_t)ns * pg->blk_k_bytes, pg->sync_buf + pg->disk_half_bytes, (size_t)pg->blk_k_bytes);
                        }
                        pg->stat_reads++;
                        queued++;
                    }
                }
            }
        }
    }
    return queued;
}
