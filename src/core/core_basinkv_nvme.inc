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
    uint32_t il_heads;         /* != 0 (head-fetch): disk block = per head [K_h V_h], one read per head */

    p36_gpu_tensor *l2p_gpu[P36_BASIN_MAX_FULL_LAYERS];
    int32_t        *l2p_ptr[P36_BASIN_MAX_FULL_LAYERS];
    p36_gpu_tensor *sel_gpu[P36_BASIN_MAX_FULL_LAYERS]; /* [8, 256] u32 host-visible last decode sel */
    uint32_t       *sel_ptr[P36_BASIN_MAX_FULL_LAYERS];
    uint32_t        sel_n_far[P36_BASIN_MAX_FULL_LAYERS];
    p36_gpu_tensor *pf_sel_gpu; /* [64, 8, 256] u32 host-visible prefill super-tile sel (512 KiB) */
    uint32_t       *pf_sel_ptr;

    int32_t  *p2l[P36_BASIN_MAX_FULL_LAYERS];
    uint64_t *last_use[P36_BASIN_MAX_FULL_LAYERS];
    /* --basinkv-head-fetch: a per-KV-head far cache for strict decode.  A pool slot is either a
     * whole block (p2l >= 0), free (-1), or a head slot (-2) whose position h (bytes h * hb of the
     * slot, exactly where head h of a whole block sits) holds head h of block hc_b[s*8+h].  The
     * GPU table: l2p[max_blks * (1 + h) + b] = head slot holding head h of block b, else -1.
     * Only the strict sparse decode kernel reads head slots; prefill turns them back into free
     * slots (p36_basin_nvme_demote_partial).  Their blocks are always on disk. */
    bool      head_fetch;
    bool      has_partial[P36_BASIN_MAX_FULL_LAYERS];  /* any head slot in layer f */
    int32_t  *hc_b[P36_BASIN_MAX_FULL_LAYERS];
    uint64_t *hc_use[P36_BASIN_MAX_FULL_LAYERS];
    uint32_t *hc_free[P36_BASIN_MAX_FULL_LAYERS];      /* [8][pool_slots] free head positions */
    uint32_t  hc_free_n[P36_BASIN_MAX_FULL_LAYERS][8];
    /* Speculative head prefetch (il_heads only): each strict layer also selects a wider top-k
     * into sel2; its not-yet-cached heads are read on ring_sp in the background while the GPU
     * runs, and installed into the head cache at that layer's next fetch.  Nothing is mapped
     * before its data has landed, so attention stays exact. */
#ifdef P36_HAVE_IO_URING
    struct io_uring ring_sp;
#endif
    bool      sp_ring_ok;
    p36_gpu_tensor *sel2_gpu[P36_BASIN_MAX_FULL_LAYERS];
    uint32_t *sel2_ptr[P36_BASIN_MAX_FULL_LAYERS];
    uint8_t  *spec_buf;                                    /* [n_full][256] x 2*hb */
    uint32_t  spec_b[P36_BASIN_MAX_FULL_LAYERS][256];
    uint8_t   spec_h[P36_BASIN_MAX_FULL_LAYERS][256];
    uint8_t   spec_st[P36_BASIN_MAX_FULL_LAYERS][256];   /* 1 in flight, 2 ok, 3 failed */
    uint32_t  spec_n[P36_BASIN_MAX_FULL_LAYERS], spec_inflight, spec_nsel;
    uint64_t  stat_spec_reads, stat_spec_installed;
    /* --basinkv-sticky C (E1, not exact; head-fetch only): per (layer, KV head) working set = the
     * last decode row.  Resident selected blocks enter freely, at most C evicted ones per step
     * (only those in the top-C row in sel2), and the most recently selected old entries fill the
     * rest, so SSD reads per token stay <= 8 * C per layer. */
    uint32_t  sticky_c, sw_step;
    uint16_t  sw_n[P36_BASIN_MAX_FULL_LAYERS][8];
    uint32_t  sw_b[P36_BASIN_MAX_FULL_LAYERS][8][256];   /* ascending */
    uint32_t  sw_t[P36_BASIN_MAX_FULL_LAYERS][8][256];   /* step last selected */
    uint64_t  stat_sticky_swaps, stat_sticky_over, stat_sticky_dup;
    uint64_t  stat_head_reads, stat_demotes, t_victim_ns;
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
    uint64_t  t_tile_ns, t_fetch_ns, t_sync_ns, n_fetch, n_fetch_miss; /* timing probe */
    uint64_t  stat_pf_tile_reads; /* evicted blocks streamed through the staging tiles by dense prefill */

    /* Exact dense paged prefill (Q2): evicted blocks are streamed from NVMe in tiles of
     * P36_BASIN_PF_TILE blocks into these staging buffers (never into the pool, so
     * residency/eviction are untouched).  Allocated lazily on first evicted prefill and
     * freed with the pager.  stage_*[s] holds one block at s * blk_k_bytes, exactly like a
     * pool slot, so the paged kernel reads it through `tile_l2p` (block -> staging index).
     * `carry` holds the online-softmax state across the tile passes of one chunk. */
    p36_gpu_tensor *stage_k, *stage_v, *tile_l2p, *res_l2p, *carry;
    uint64_t        carry_bytes;
    /* Exact sparse prefill under eviction: the chunk's selected blocks plus its near window are
     * gathered into sp_k/sp_v (pool-slot layout, up to P36_BASIN_SP_STAGE blocks) and the sparse
     * kernel reads them through sp_l2p.  Lazily allocated; 2 x 4096 x blk_k_bytes (160 MiB Q4_1). */
    p36_gpu_tensor *sp_k, *sp_v, *sp_l2p;
    uint32_t       *sp_list;
    uint8_t        *sp_ok;
    uint64_t        stat_pf_sp_reads, stat_pf_sp_fallback;
    /* Prefill read-ahead (P3): at each prefill chunk's pre-step the evicted blocks every full
     * layer will read (below the near window) are fixed, so their NVMe reads are queued at once
     * on ring_ra and complete while the GPU runs the earlier layers.  ra_q_* is the chunk's read
     * list in layer order; entry i lives in ra_buf slot i % P36_BASIN_RA_CAP, a sliding window
     * released as layers finish.  read_tile serves blocks from it instead of reading. */
#ifdef P36_HAVE_IO_URING
    struct io_uring ring_ra;
#endif
    bool      ra_ring_ok;
    uint8_t  *ra_buf, *ra_ready;          /* ready: 0 pending, 1 ok, 2 failed */
    int32_t  *ra_slot[P36_BASIN_MAX_FULL_LAYERS];
    uint32_t *ra_q_f, *ra_q_b;
    uint32_t  ra_q_n, ra_q_sub, ra_q_rel, ra_inflight, ra_q_cap;
    uint32_t  ra_layer_begin[P36_BASIN_MAX_FULL_LAYERS + 1u];
    uint64_t  stat_ra_hits, t_ra_wait_ns, t_ra_wait_f[P36_BASIN_MAX_FULL_LAYERS], ra_bytes, t_ra_first_ns, t_ra_chunk0_ns;
} p36_basin_nvme_pager;

#define P36_BASIN_RA_CAP      4096u  /* 160 MiB window of Q4_1 disk blocks */
#define P36_BASIN_RA_INFLIGHT 4096u
static void p36_basin_ra_stop(p36_basin_nvme_pager *pg);
static void p36_basin_spec_drop(p36_basin_nvme_pager *pg);

/* Pool block (K and V halves) <-> disk block.  Default: [K][V] at 0 and disk_half_bytes.
 * il_heads: [K_0 V_0][K_1 V_1]..., so one head's K+V is a single contiguous read. */
static void p36_basin_pack(const p36_basin_nvme_pager *pg, uint8_t *dst, const uint8_t *k, const uint8_t *v) {
    if (!pg->il_heads) {
        memcpy(dst, k, (size_t)pg->blk_k_bytes);
        memcpy(dst + pg->disk_half_bytes, v, (size_t)pg->blk_k_bytes);
        return;
    }
    const uint64_t hb = pg->blk_k_bytes / pg->il_heads;
    for (uint32_t h = 0u; h < pg->il_heads; h++) {
        memcpy(dst + 2u * h * hb, k + h * hb, (size_t)hb);
        memcpy(dst + 2u * h * hb + hb, v + h * hb, (size_t)hb);
    }
}

static void p36_basin_unpack(const p36_basin_nvme_pager *pg, const uint8_t *src, uint8_t *k, uint8_t *v) {
    if (!pg->il_heads) {
        memcpy(k, src, (size_t)pg->blk_k_bytes);
        memcpy(v, src + pg->disk_half_bytes, (size_t)pg->blk_k_bytes);
        return;
    }
    const uint64_t hb = pg->blk_k_bytes / pg->il_heads;
    for (uint32_t h = 0u; h < pg->il_heads; h++) {
        memcpy(k + h * hb, src + 2u * h * hb, (size_t)hb);
        memcpy(v + h * hb, src + 2u * h * hb + hb, (size_t)hb);
    }
}

#define P36_BASIN_PF_TILE 128u
#define P36_BASIN_SP_STAGE 4096u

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
    p36_basin_ra_stop(pg);
    p36_basin_spec_drop(pg);
    const size_t bs_bytes = (size_t)((pg->max_blks + 7u) >> 3u);
    for (uint32_t f = 0u; f < pg->n_full; f++) {
        for (uint64_t b = 0u; b < 9ull * pg->max_blks; b++) pg->l2p_ptr[f][b] = -1;
        for (uint32_t s = 0u; s < pg->pool_slots; s++) {
            pg->p2l[f][s] = -1;
            pg->last_use[f][s] = 0u;
        }
        for (uint64_t k = 0u; k < 8ull * pg->pool_slots; k++) pg->hc_b[f][k] = -1;
        memset(pg->hc_free_n[f], 0, sizeof pg->hc_free_n[f]);
        pg->has_partial[f] = false;
        memset(pg->on_disk[f], 0, bs_bytes);
        memset(pg->inflight_r[f], 0, bs_bytes);
        pg->free_hint[f] = 0u;
        pg->any_evicted[f] = false;
        pg->sel_n_far[f] = 0u;
        pg->pending_flush_blk[f] = UINT32_MAX;
    }
    memset(pg->sw_n, 0, sizeof pg->sw_n);
    pg->tick = 1u;
}

static uint64_t p36_basin_now_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ull + (uint64_t)ts.tv_nsec;
}

/* Reap read-ahead completions; wait for at least one when `wait` and any are in flight. */
static void p36_basin_ra_reap(p36_basin_nvme_pager *pg, bool wait) {
#ifdef P36_HAVE_IO_URING
    while (pg->ra_inflight > 0u) {
        struct io_uring_cqe *cqe = NULL;
        int rc = wait ? io_uring_wait_cqe(&pg->ring_ra, &cqe) : io_uring_peek_cqe(&pg->ring_ra, &cqe);
        if (rc != 0 || !cqe) return;
        uint32_t i = (uint32_t)io_uring_cqe_get_data64(cqe);
        pg->ra_ready[i % P36_BASIN_RA_CAP] = cqe->res == (int)pg->disk_blk_bytes ? 1u : 2u;
        io_uring_cqe_seen(&pg->ring_ra, cqe);
        pg->ra_inflight--;
        wait = false;
    }
#else
    (void)pg; (void)wait;
#endif
}

static void p36_basin_ra_submit_more(p36_basin_nvme_pager *pg) {
#ifdef P36_HAVE_IO_URING
    uint32_t queued = 0u;
    while (pg->ra_q_sub < pg->ra_q_n && pg->ra_q_sub - pg->ra_q_rel < P36_BASIN_RA_CAP &&
           pg->ra_inflight < P36_BASIN_RA_INFLIGHT) {
        struct io_uring_sqe *sqe = io_uring_get_sqe(&pg->ring_ra);
        if (!sqe) break;
        uint32_t i = pg->ra_q_sub++;
        pg->ra_ready[i % P36_BASIN_RA_CAP] = 0u;
        io_uring_prep_read(sqe, pg->fd, pg->ra_buf + (uint64_t)(i % P36_BASIN_RA_CAP) * pg->disk_blk_bytes,
                           (unsigned)pg->disk_blk_bytes, p36_basin_disk_off(pg, pg->ra_q_f[i], pg->ra_q_b[i]));
        io_uring_sqe_set_data64(sqe, (uint64_t)i);
        pg->ra_inflight++;
        queued++;
    }
    if (queued) io_uring_submit(&pg->ring_ra);
#else
    (void)pg;
#endif
}

/* Wait out every read-ahead read and forget the chunk's list (decode, reset, free). */
static void p36_basin_ra_stop(p36_basin_nvme_pager *pg) {
    if (!pg) return;
    while (pg->ra_inflight > 0u) p36_basin_ra_reap(pg, true);
    pg->ra_q_n = pg->ra_q_sub = pg->ra_q_rel = 0u;
}

/* Prefill chunk pre-step, after its slot allocations: queue reads of every evicted, on-disk
 * block below near_blk for every full layer.  Writes must be drained (they are, in the pre-step). */
static void p36_basin_ra_begin_chunk(p36_basin_nvme_pager *pg, uint32_t near_blk) {
    p36_basin_ra_stop(pg);
#ifdef P36_HAVE_IO_URING
    if (!pg->use_uring) return;
    bool any = false;
    for (uint32_t f = 0u; f < pg->n_full; f++) any |= pg->any_evicted[f];
    if (!any) return;
    if (!pg->ra_ring_ok) {
        if (io_uring_queue_init(P36_BASIN_RA_INFLIGHT, &pg->ring_ra, 0) != 0) return;
        pg->ra_ring_ok = true;
    }
    if (!pg->ra_buf) {
        if (posix_memalign((void **)&pg->ra_buf, 4096, (size_t)P36_BASIN_RA_CAP * pg->disk_blk_bytes) != 0) {
            pg->ra_buf = NULL;
            return;
        }
        pg->ra_ready = xcalloc(P36_BASIN_RA_CAP, 1);
        for (uint32_t f = 0u; f < pg->n_full; f++) pg->ra_slot[f] = xmalloc((size_t)pg->max_blks * sizeof(int32_t));
    }
    uint32_t lim = near_blk < pg->max_blks ? near_blk : pg->max_blks;
    uint32_t need = 0u;
    for (uint32_t f = 0u; f < pg->n_full; f++)
        for (uint32_t b = 0u; b < lim; b++)
            need += pg->l2p_ptr[f][b] < 0 && p36_basin_bs_get(pg->on_disk[f], b);
    if (need > pg->ra_q_cap) {
        free(pg->ra_q_f);
        free(pg->ra_q_b);
        pg->ra_q_f = xmalloc((size_t)need * sizeof(uint32_t));
        pg->ra_q_b = xmalloc((size_t)need * sizeof(uint32_t));
        pg->ra_q_cap = need;
    }
    uint32_t n = 0u;
    for (uint32_t f = 0u; f < pg->n_full; f++) {
        pg->ra_layer_begin[f] = n;
        for (uint32_t b = 0u; b < lim; b++) {
            if (pg->l2p_ptr[f][b] >= 0 || !p36_basin_bs_get(pg->on_disk[f], b)) continue;
            pg->ra_slot[f][b] = (int32_t)n;
            pg->ra_q_f[n] = f;
            pg->ra_q_b[n] = b;
            n++;
        }
    }
    pg->ra_layer_begin[pg->n_full] = n;
    pg->ra_q_n = n;
    p36_basin_ra_submit_more(pg);
#else
    (void)near_blk;
#endif
}

/* Read-ahead copy of block b of layer f, or NULL (not queued, outside the window, failed).
 * Layers are consumed in order: asking for layer f releases every earlier layer's entries. */
static const uint8_t *p36_basin_ra_get(p36_basin_nvme_pager *pg, uint32_t f, uint32_t b) {
    if (pg->ra_q_n == 0u || !pg->ra_slot[f]) return NULL;
    uint32_t i = (uint32_t)pg->ra_slot[f][b];
    if (i >= pg->ra_q_n || pg->ra_q_f[i] != f || pg->ra_q_b[i] != b) return NULL;
    uint64_t t0 = p36_basin_now_ns();
    uint32_t rel_to = pg->ra_layer_begin[f];
    while (pg->ra_q_rel < rel_to && pg->ra_q_rel < pg->ra_q_sub) {
        if (pg->ra_ready[pg->ra_q_rel % P36_BASIN_RA_CAP] == 0u) { p36_basin_ra_reap(pg, true); continue; }
        pg->ra_q_rel++;
    }
    if (pg->ra_q_rel < rel_to && pg->ra_q_sub <= pg->ra_q_rel) pg->ra_q_rel = pg->ra_q_sub = rel_to < pg->ra_q_n ? rel_to : pg->ra_q_n;
    p36_basin_ra_submit_more(pg);
    const uint8_t *res = NULL;
    if (i >= pg->ra_q_rel && i < pg->ra_q_sub) {
        while (pg->ra_ready[i % P36_BASIN_RA_CAP] == 0u && pg->ra_inflight > 0u) p36_basin_ra_reap(pg, true);
        if (pg->ra_ready[i % P36_BASIN_RA_CAP] == 1u) res = pg->ra_buf + (uint64_t)(i % P36_BASIN_RA_CAP) * pg->disk_blk_bytes;
    }
    uint64_t dt = p36_basin_now_ns() - t0;
    pg->t_ra_wait_ns += dt;
    pg->t_ra_wait_f[f] += dt;
    if (res) pg->stat_ra_hits++;
    return res;
}

static void p36_basin_nvme_print_stats(const p36_basin_nvme_pager *pg) {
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
        if (pg->head_fetch)
            fprintf(stderr, "p36: basinkv-nvme head-fetch: head_reads=%llu demotes=%llu victim=%.2fs spec_reads=%llu spec_installed=%llu\n",
                    (unsigned long long)pg->stat_head_reads, (unsigned long long)pg->stat_demotes, pg->t_victim_ns * 1e-9,
                    (unsigned long long)pg->stat_spec_reads, (unsigned long long)pg->stat_spec_installed);
        if (pg->sticky_c)
            fprintf(stderr, "p36: basinkv-nvme sticky: C=%u swaps=%llu over_cap=%llu dup=%llu\n", pg->sticky_c,
                    (unsigned long long)pg->stat_sticky_swaps, (unsigned long long)pg->stat_sticky_over,
                    (unsigned long long)pg->stat_sticky_dup);
        fprintf(stderr, "p36: basinkv-nvme read-ahead: served=%llu wait=%.2fs per-layer:",
                (unsigned long long)pg->stat_ra_hits, pg->t_ra_wait_ns * 1e-9);
        for (uint32_t f = 0u; f < pg->n_full; f++) fprintf(stderr, " %.1f", pg->t_ra_wait_f[f] * 1e-9);
        fprintf(stderr, "\n");
        fprintf(stderr, "p36: basinkv-nvme sparse-pf: staged_reads=%llu fallbacks=%llu\n",
                (unsigned long long)pg->stat_pf_sp_reads, (unsigned long long)pg->stat_pf_sp_fallback);
        fprintf(stderr, "p36: basinkv-nvme time: tile_read=%.2fs fetch=%.2fs (calls=%llu missblks=%llu) dec_sync=%.2fs\n",
                pg->t_tile_ns * 1e-9, pg->t_fetch_ns * 1e-9, (unsigned long long)pg->n_fetch,
                (unsigned long long)pg->n_fetch_miss, pg->t_sync_ns * 1e-9);
    }
}

static void p36_basin_nvme_free(p36_basin_nvme_pager *pg) {
    if (!pg) return;
    p36_basin_nvme_print_stats(pg);
    p36_basin_nvme_drain_reads_sync(pg);
    p36_basin_nvme_drain_writes(pg);
    p36_basin_ra_stop(pg);
    p36_basin_spec_drop(pg);
#ifdef P36_HAVE_IO_URING
    if (pg->ra_ring_ok) io_uring_queue_exit(&pg->ring_ra);
    if (pg->sp_ring_ok) io_uring_queue_exit(&pg->ring_sp);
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
    p36_gpu_tensor_free(pg->sp_k);
    p36_gpu_tensor_free(pg->sp_v);
    p36_gpu_tensor_free(pg->sp_l2p);
    free(pg->sp_list);
    free(pg->sp_ok);
    for (uint32_t f = 0u; f < pg->n_full; f++) {
        p36_gpu_tensor_free(pg->l2p_gpu[f]);
        p36_gpu_tensor_free(pg->sel_gpu[f]);
        p36_gpu_tensor_free(pg->sel2_gpu[f]);
        free(pg->p2l[f]);
        free(pg->last_use[f]);
        free(pg->hc_b[f]);
        free(pg->hc_use[f]);
        free(pg->hc_free[f]);
        free(pg->ra_slot[f]);
        free(pg->on_disk[f]);
        free(pg->inflight_r[f]);
    }
    p36_gpu_tensor_free(pg->pf_sel_gpu);
    free(pg->ra_buf);
    free(pg->spec_buf);
    free(pg->ra_ready);
    free(pg->ra_q_f);
    free(pg->ra_q_b);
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
    if (ram_mb == 0u) {
        /* P1 auto-size: hold the whole context in RAM when it fits, so the SSD is only used past RAM.
         * Keep 1.5 GiB of MemAvailable free for the rest of the runtime and the OS. */
        budget_bytes = (uint64_t)pg->max_blks * per_slot_all_layers;
        uint64_t avail = 0ull;
        FILE *mf = fopen("/proc/meminfo", "r");
        if (mf) {
            char line[128];
            unsigned long long kb;
            while (fgets(line, sizeof line, mf))
                if (sscanf(line, "MemAvailable: %llu kB", &kb) == 1) { avail = kb * 1024ull; break; }
            fclose(mf);
        }
        const uint64_t floor_b = 1536ull << 20;
        uint64_t cap = avail > floor_b ? avail - floor_b : 0ull;
        if (avail && budget_bytes > cap) budget_bytes = cap;
        fprintf(stderr, "basinkv-nvme: auto pool %.1f MiB (MemAvailable %.1f MiB)\n",
                (double)budget_bytes / 1048576.0, (double)avail / 1048576.0);
    }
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
        pg->l2p_gpu[f] = p36_gpu_tensor_alloc(9ull * pg->max_blks * sizeof(int32_t)); /* + 8 head tables */
        pg->sel_gpu[f] = p36_gpu_tensor_alloc(8ull * 256ull * sizeof(uint32_t));
        if (!pg->l2p_gpu[f] || !pg->sel_gpu[f]) goto fail;
        pg->l2p_ptr[f] = (int32_t *)p36_gpu_tensor_contents(pg->l2p_gpu[f]);
        pg->sel_ptr[f] = (uint32_t *)p36_gpu_tensor_contents(pg->sel_gpu[f]);
        if (!pg->l2p_ptr[f] || !pg->sel_ptr[f]) goto fail;
        pg->p2l[f] = xmalloc((size_t)pg->pool_slots * sizeof(int32_t));
        pg->last_use[f] = xcalloc(pg->pool_slots, sizeof(uint64_t));
        pg->hc_b[f] = xmalloc(8ull * pg->pool_slots * sizeof(int32_t));
        for (uint64_t k = 0u; k < 8ull * pg->pool_slots; k++) pg->hc_b[f][k] = -1;
        pg->hc_use[f] = xcalloc(8ull * pg->pool_slots, sizeof(uint64_t));
        pg->hc_free[f] = xmalloc(8ull * pg->pool_slots * sizeof(uint32_t));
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
    p36_basin_pack(pg, pg->sync_buf, kp + (uint64_t)phys_slot * pg->blk_k_bytes, vp + (uint64_t)phys_slot * pg->blk_k_bytes);
    off_t off = (off_t)p36_basin_disk_off(pg, f, log_blk);
    ssize_t n = pwrite(pg->fd, pg->sync_buf, (size_t)pg->disk_blk_bytes, off);
    if (n != (ssize_t)pg->disk_blk_bytes) return false;
    p36_basin_bs_set(pg->on_disk[f], log_blk);
    pg->stat_writes++;
    return true;
}

/* Allocate or reuse a physical slot for logical block `log_blk` in full layer `f`.
 * Any slot holding `ob < sink_blks` or `ob >= pin_from_blk` is pinned and never evicted. */
/* Head slot s back to a free slot: unmap its 8 head entries.  GPU must be idle. */
static void p36_basin_hc_clear_slot(p36_basin_nvme_pager *pg, uint32_t f, uint32_t s) {
    for (uint32_t h = 0u; h < 8u; h++) {
        int32_t b = pg->hc_b[f][s * 8u + h];
        if (b >= 0) pg->l2p_ptr[f][(uint64_t)pg->max_blks * (1u + h) + (uint32_t)b] = -1;
        pg->hc_b[f][s * 8u + h] = -1;
    }
    pg->p2l[f][s] = -1;
    if (s < pg->free_hint[f]) pg->free_hint[f] = s;
}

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
            if (pg->p2l[f][s] == -1) {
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
        if (ob == -1) {
            best_s = (int32_t)s;
            break;
        }
        if (ob >= 0 && ((uint32_t)ob < sink_blks || (uint32_t)ob >= pin_from_blk)) continue;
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
    } else if (old_b == -2) {
        p36_basin_hc_clear_slot(pg, f, (uint32_t)best_s);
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
    p36_basin_pack(pg, dst, kp + (uint64_t)s * pg->blk_k_bytes, vp + (uint64_t)s * pg->blk_k_bytes);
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
                        p36_basin_unpack(pg, src, kp + (uint64_t)s * pg->blk_k_bytes, vp + (uint64_t)s * pg->blk_k_bytes);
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
            if (b < pg->max_blks && pg->l2p_ptr[f][b] < 0 &&
                !(pg->head_fetch && pg->l2p_ptr[f][(uint64_t)pg->max_blks * (1u + h) + b] >= 0)) drops++;
        }
    }
    return drops;
}


/* Read evicted blocks `blks[0..n)` of layer `f` from NVMe straight into the staging
 * buffers (kp/vp, one pool-slot-sized entry per index).  Synchronous: returns when every
 * read finished.  ok[i] = 1 if block i was read; a block that is not on disk or fails
 * to read stays 0 and the caller must not attend it.  Caller guarantees no async reads are
 * in flight on ring_r (all paths wait_all before returning) and that the GPU is idle. */
static void p36_basin_nvme_read_tile_(p36_basin_nvme_pager *pg, uint32_t f,
                                      const uint32_t *blks, uint32_t n,
                                      uint8_t *kp, uint8_t *vp, uint8_t *ok);
static void p36_basin_nvme_read_tile(p36_basin_nvme_pager *pg, uint32_t f,
                                     const uint32_t *blks, uint32_t n,
                                     uint8_t *kp, uint8_t *vp, uint8_t *ok) {
    uint64_t t0 = p36_basin_now_ns();
    p36_basin_nvme_read_tile_(pg, f, blks, n, kp, vp, ok);
    pg->t_tile_ns += p36_basin_now_ns() - t0;
}

static void p36_basin_nvme_read_tile_(p36_basin_nvme_pager *pg, uint32_t f,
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
            const uint8_t *ra = p36_basin_ra_get(pg, f, b);
            if (ra) {
                p36_basin_unpack(pg, ra, kp + (uint64_t)i * pg->blk_k_bytes, vp + (uint64_t)i * pg->blk_k_bytes);
                ok[i] = 2u; /* served from read-ahead; the bounce copy below skips it */
                continue;
            }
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
            if (ok[base + j] != 1u) continue;
            const uint8_t *src = pg->bounce_r + (uint64_t)j * pg->disk_blk_bytes;
            p36_basin_unpack(pg, src, kp + (uint64_t)(base + j) * pg->blk_k_bytes, vp + (uint64_t)(base + j) * pg->blk_k_bytes);
        }
    }
}

/* Exact sparse prefill under eviction: gather every block the sparse prefill kernel will touch
 * (selection `pf_sel_ptr` [n_qtiles][n_head_kv][256], first n_sel per row, below near_blk; plus
 * the near window [near_blk, end_blk)) into sp_k/sp_v and map them in sp_l2p.  Resident blocks
 * are copied from the pool, evicted ones read from NVMe.  Same blocks, same data, same kernel as
 * the in-RAM run, so the result is identical to it.  GPU must be idle.  Returns false (caller runs
 * the dense paged path) when the set exceeds P36_BASIN_SP_STAGE or staging cannot be allocated. */
static bool p36_basin_nvme_stage_sparse(p36_basin_nvme_pager *pg, uint32_t f,
                                        uint32_t n_qtiles, uint32_t n_head_kv, uint32_t n_sel,
                                        uint32_t near_blk, uint32_t end_blk,
                                        const p36_gpu_tensor *kv_k, const p36_gpu_tensor *kv_v) {
    const uint32_t cap = pg->max_blks < P36_BASIN_SP_STAGE ? pg->max_blks : P36_BASIN_SP_STAGE;
    if (!pg->sp_k) {
        pg->sp_k = p36_gpu_tensor_alloc_uninitialized((uint64_t)cap * pg->blk_k_bytes);
        pg->sp_v = p36_gpu_tensor_alloc_uninitialized((uint64_t)cap * pg->blk_k_bytes);
        pg->sp_l2p = p36_gpu_tensor_alloc((uint64_t)pg->max_blks * sizeof(int32_t));
        pg->sp_list = malloc((size_t)cap * sizeof(uint32_t));
        pg->sp_ok = malloc(cap);
    }
    uint8_t *skp = pg->sp_k ? (uint8_t *)p36_gpu_tensor_contents(pg->sp_k) : NULL;
    uint8_t *svp = pg->sp_v ? (uint8_t *)p36_gpu_tensor_contents(pg->sp_v) : NULL;
    int32_t *l2p = pg->sp_l2p ? (int32_t *)p36_gpu_tensor_contents(pg->sp_l2p) : NULL;
    const uint8_t *kpool = (const uint8_t *)p36_gpu_tensor_contents((p36_gpu_tensor *)kv_k);
    const uint8_t *vpool = (const uint8_t *)p36_gpu_tensor_contents((p36_gpu_tensor *)kv_v);
    if (!skp || !svp || !l2p || !kpool || !vpool || !pg->sp_list || !pg->sp_ok) goto fallback;
    if (end_blk > pg->max_blks) end_blk = pg->max_blks;
    if (n_sel > 256u) n_sel = 256u;
    for (uint32_t i = 0u; i < pg->max_blks; i++) l2p[i] = -1;
    uint32_t n = 0u;
    for (uint32_t t = 0u; t < n_qtiles; t++)
        for (uint32_t h = 0u; h < n_head_kv; h++) {
            const uint32_t *row = pg->pf_sel_ptr + ((uint64_t)t * n_head_kv + h) * 256u;
            for (uint32_t k = 0u; k < n_sel; k++) {
                uint32_t b = row[k];
                if (b >= near_blk || b >= pg->max_blks || l2p[b] >= 0) continue;
                if (n == cap) goto fallback;
                l2p[b] = (int32_t)n;
                pg->sp_list[n++] = b;
            }
        }
    for (uint32_t b = near_blk; b < end_blk; b++) {
        if (n == cap) goto fallback;
        l2p[b] = (int32_t)n;
        pg->sp_list[n++] = b;
    }
    p36_basin_nvme_read_tile(pg, f, pg->sp_list, n, skp, svp, pg->sp_ok);
    for (uint32_t i = 0u; i < n; i++) {
        uint32_t b = pg->sp_list[i];
        int32_t s = pg->l2p_ptr[f][b];
        if (s >= 0) {
            memcpy(skp + (uint64_t)i * pg->blk_k_bytes, kpool + (uint64_t)s * pg->blk_k_bytes, (size_t)pg->blk_k_bytes);
            memcpy(svp + (uint64_t)i * pg->blk_k_bytes, vpool + (uint64_t)s * pg->blk_k_bytes, (size_t)pg->blk_k_bytes);
        } else if (pg->sp_ok[i]) {
            pg->stat_pf_sp_reads++;
        } else {
            l2p[b] = -1; /* not resident, not on disk: the kernel skips it */
            pg->stat_pf_unserved++;
        }
    }
    return true;
fallback:
    pg->stat_pf_sp_fallback++;
    return false;
}

/* Strict decode (Q3): make every block in this step's selection (`sel_ptr[f]`, n_sel per KV
 * head) resident before attention runs.  GPU must be idle.  Selected resident blocks are
 * touched first so the LRU never evicts one of them while making room; evicted ones are read
 * from NVMe and installed into fresh slots.  Returns the selected blocks still missing (pool
 * too small for the selection, or not on disk); the caller counts them as drops. */
/* Turn every head slot of layer f back into a free slot (prefill / dense decode read whole
 * blocks and never consult the head tables).  GPU must be idle. */
static void p36_basin_nvme_demote_partial(p36_basin_nvme_pager *pg, uint32_t f) {
    if (!pg || f >= pg->n_full || !pg->has_partial[f]) return;
    for (uint32_t s = 0u; s < pg->pool_slots; s++)
        if (pg->p2l[f][s] == -2) { p36_basin_hc_clear_slot(pg, f, s); pg->stat_demotes++; }
    memset(pg->hc_free_n[f], 0, sizeof pg->hc_free_n[f]);
    pg->has_partial[f] = false;
}

/* A head-cache position for head h of layer f: a free position of an existing head slot, else
 * the older of (a) head h's least recently used entry and (b) the least recently used unpinned
 * whole block (evicted and turned into a head slot).  Entries used at or after `step` belong to
 * this step's selection and are never taken.  Returns the slot, or -1. */
static int32_t p36_basin_hc_victim(p36_basin_nvme_pager *pg, uint32_t f, uint32_t h, uint64_t step,
                                   uint32_t sink_blks, uint32_t pin_from,
                                   p36_gpu_tensor *kv_k, p36_gpu_tensor *kv_v) {
    uint32_t *fs = pg->hc_free[f] + (uint64_t)h * pg->pool_slots;
    while (pg->hc_free_n[f][h] > 0u) {
        uint32_t s = fs[--pg->hc_free_n[f][h]];
        if (pg->p2l[f][s] == -2 && pg->hc_b[f][s * 8u + h] < 0) return (int32_t)s;
    }
    int32_t best_e = -1, best_b = -1;
    uint64_t te = UINT64_MAX, tb = UINT64_MAX;
    for (uint32_t s = 0u; s < pg->pool_slots; s++) {
        int32_t ob = pg->p2l[f][s];
        if (ob == -2) {
            uint64_t u = pg->hc_b[f][s * 8u + h] < 0 ? 0u : pg->hc_use[f][s * 8u + h];
            if (u < step && u < te) { te = u; best_e = (int32_t)s; }
        } else if (ob == -1) {
            if (tb > 0u) { tb = 0u; best_b = (int32_t)s; }
        } else if ((uint32_t)ob >= sink_blks && (uint32_t)ob < pin_from &&
                   pg->last_use[f][s] < step && pg->last_use[f][s] < tb) {
            tb = pg->last_use[f][s]; best_b = (int32_t)s;
        }
    }
    if (best_e >= 0 && (best_b < 0 || te <= tb)) {
        int32_t old = pg->hc_b[f][(uint32_t)best_e * 8u + h];
        if (old >= 0) pg->l2p_ptr[f][(uint64_t)pg->max_blks * (1u + h) + (uint32_t)old] = -1;
        pg->hc_b[f][(uint32_t)best_e * 8u + h] = -1;
        return best_e;
    }
    if (best_b < 0) return -1;
    uint32_t s = (uint32_t)best_b;
    int32_t ob = pg->p2l[f][s];
    if (ob >= 0) {
        if (!p36_basin_bs_get(pg->on_disk[f], (uint32_t)ob) &&
            !p36_basin_nvme_flush_sync(pg, f, (uint32_t)ob, s, kv_k, kv_v))
            return -1;
        pg->l2p_ptr[f][ob] = -1;
        pg->any_evicted[f] = true;
        pg->stat_evicts++;
    }
    pg->p2l[f][s] = -2;
    pg->has_partial[f] = true;
    for (uint32_t hh = 0u; hh < 8u; hh++) {
        pg->hc_b[f][s * 8u + hh] = -1;
        if (hh != h) pg->hc_free[f][(uint64_t)hh * pg->pool_slots + pg->hc_free_n[f][hh]++] = s;
    }
    return (int32_t)s;
}

/* Reap speculative reads; wait until layer f has none in flight (f == UINT32_MAX: all). */
static void p36_basin_spec_reap(p36_basin_nvme_pager *pg, uint32_t f) {
#ifdef P36_HAVE_IO_URING
    if (!pg->sp_ring_ok) return;
    for (;;) {
        bool need = false;
        if (f == UINT32_MAX) need = pg->spec_inflight > 0u;
        else for (uint32_t k = 0u; k < pg->spec_n[f] && !need; k++) need = pg->spec_st[f][k] == 1u;
        struct io_uring_cqe *cqe = NULL;
        int rc = need ? io_uring_wait_cqe(&pg->ring_sp, &cqe) : io_uring_peek_cqe(&pg->ring_sp, &cqe);
        if (rc != 0 || !cqe) return;
        uint64_t d = io_uring_cqe_get_data64(cqe);
        uint32_t ff = (uint32_t)(d >> 8), k = (uint32_t)(d & 255u);
        if (ff < P36_BASIN_MAX_FULL_LAYERS)
            pg->spec_st[ff][k] = cqe->res == (int)(2u * (pg->blk_k_bytes / pg->il_heads)) ? 2u : 3u;
        io_uring_cqe_seen(&pg->ring_sp, cqe);
        pg->spec_inflight--;
    }
#else
    (void)pg; (void)f;
#endif
}

/* Queue background reads of the heads in sel2 (wider top-k) that are not cached yet. */
static void p36_basin_spec_queue(p36_basin_nvme_pager *pg, uint32_t f, uint32_t n_head_kv) {
#ifdef P36_HAVE_IO_URING
    if (!pg->il_heads || !pg->sel2_ptr[f] || pg->spec_nsel == 0u || pg->spec_n[f] != 0u) return;
    if (!pg->sp_ring_ok) {
        if (io_uring_queue_init(2048, &pg->ring_sp, 0) != 0) return;
        pg->sp_ring_ok = true;
    }
    const uint64_t hb = pg->blk_k_bytes / pg->il_heads;
    if (!pg->spec_buf &&
        posix_memalign((void **)&pg->spec_buf, 4096, (size_t)pg->n_full * 256u * 2u * hb) != 0) {
        pg->spec_buf = NULL;
        return;
    }
    uint32_t k = 0u;
    for (uint32_t h = 0u; h < n_head_kv && k < 256u; h++) {
        const uint32_t *row = pg->sel2_ptr[f] + (uint64_t)h * 256u;
        const int32_t *hl = pg->l2p_ptr[f] + (uint64_t)pg->max_blks * (1u + h);
        for (uint32_t i = 0u; i < pg->spec_nsel && k < 256u; i++) {
            uint32_t b = row[i];
            if (b >= pg->max_blks || pg->l2p_ptr[f][b] >= 0 || hl[b] >= 0 || !p36_basin_bs_get(pg->on_disk[f], b))
                continue;
            struct io_uring_sqe *sqe = io_uring_get_sqe(&pg->ring_sp);
            if (!sqe) break;
            io_uring_prep_read(sqe, pg->fd, pg->spec_buf + ((uint64_t)f * 256u + k) * 2u * hb, (unsigned)(2u * hb),
                               p36_basin_disk_off(pg, f, b) + 2u * h * hb);
            io_uring_sqe_set_data64(sqe, ((uint64_t)f << 8) | k);
            pg->spec_b[f][k] = b;
            pg->spec_h[f][k] = (uint8_t)h;
            pg->spec_st[f][k] = 1u;
            k++;
        }
    }
    if (k) {
        pg->spec_n[f] = k;
        pg->spec_inflight += k;
        pg->stat_spec_reads += k;
        io_uring_submit(&pg->ring_sp);
    }
#else
    (void)pg; (void)f; (void)n_head_kv;
#endif
}

static void p36_basin_spec_drop(p36_basin_nvme_pager *pg) {
    if (!pg) return;
    p36_basin_spec_reap(pg, UINT32_MAX);
    for (uint32_t f = 0u; f < P36_BASIN_MAX_FULL_LAYERS; f++) pg->spec_n[f] = 0u;
}

/* Head-fetch strict decode: a miss is a (block, KV head) pair not mapped by l2p (whole block)
 * nor by head h's table; it gets a head-cache position and reads only that head's K and V rows
 * (blk_k_bytes / n_head_kv each, 512-aligned on disk) from NVMe.  GPU must be idle. */
static uint64_t p36_basin_nvme_fetch_heads(p36_basin_nvme_pager *pg, uint32_t f,
                                           uint32_t n_head_kv, uint32_t n_sel,
                                           uint32_t sink_blks, uint32_t pin_from,
                                           p36_gpu_tensor *kv_k, p36_gpu_tensor *kv_v) {
    const uint64_t hb = pg->blk_k_bytes / n_head_kv;
    uint8_t *kp = (uint8_t *)p36_gpu_tensor_contents(kv_k);
    uint8_t *vp = (uint8_t *)p36_gpu_tensor_contents(kv_v);
    if (!kp || !vp) return 0u;
    const uint64_t step = ++pg->tick;
    /* Touch first so making room never takes an entry or block this step selected. */
    for (uint32_t h = 0u; h < n_head_kv; h++) {
        const uint32_t *row = pg->sel_ptr[f] + (uint64_t)h * 256u;
        const int32_t *hl = pg->l2p_ptr[f] + (uint64_t)pg->max_blks * (1u + h);
        for (uint32_t i = 0u; i < n_sel; i++) {
            uint32_t b = row[i];
            if (b >= pg->max_blks) continue;
            int32_t s = pg->l2p_ptr[f][b];
            if (s >= 0) { pg->last_use[f][s] = ++pg->tick; continue; }
            s = hl[b];
            if (s >= 0) pg->hc_use[f][(uint32_t)s * 8u + h] = ++pg->tick;
        }
    }
    /* Install last token's speculative reads for this layer (normally landed long ago). */
    if (pg->spec_n[f] > 0u) {
        p36_basin_spec_reap(pg, f);
        const uint64_t hb2 = 2u * hb;
        for (uint32_t k = 0u; k < pg->spec_n[f]; k++) {
            if (pg->spec_st[f][k] != 2u) continue;
            uint32_t b = pg->spec_b[f][k], h = pg->spec_h[f][k];
            int32_t *hl = pg->l2p_ptr[f] + (uint64_t)pg->max_blks * (1u + h);
            if (pg->l2p_ptr[f][b] >= 0 || hl[b] >= 0) continue;
            int32_t s = p36_basin_hc_victim(pg, f, h, step, sink_blks, pin_from, kv_k, kv_v);
            if (s < 0) break;
            const uint8_t *src = pg->spec_buf + ((uint64_t)f * 256u + k) * hb2;
            uint64_t dst = (uint64_t)(uint32_t)s * pg->blk_k_bytes + h * hb;
            memcpy(kp + dst, src, (size_t)hb);
            memcpy(vp + dst, src + hb, (size_t)hb);
            pg->hc_b[f][(uint32_t)s * 8u + h] = (int32_t)b;
            pg->hc_use[f][(uint32_t)s * 8u + h] = ++pg->tick; /* protected this step: it may be selected */
            hl[b] = s;
            pg->stat_spec_installed++;
        }
        pg->spec_n[f] = 0u;
    }
    uint32_t mb[8u * 256u], ms[8u * 256u];
    uint8_t  mh[8u * 256u];
    uint32_t n = 0u;
    uint64_t still = 0u;
    for (uint32_t h = 0u; h < n_head_kv; h++) {
        const uint32_t *row = pg->sel_ptr[f] + (uint64_t)h * 256u;
        int32_t *hl = pg->l2p_ptr[f] + (uint64_t)pg->max_blks * (1u + h);
        for (uint32_t i = 0u; i < n_sel; i++) {
            uint32_t b = row[i];
            if (b >= pg->max_blks || pg->l2p_ptr[f][b] >= 0 || hl[b] >= 0) continue;
            if (!p36_basin_bs_get(pg->on_disk[f], b)) { still++; continue; }
            uint64_t tv = p36_basin_now_ns();
            int32_t s = p36_basin_hc_victim(pg, f, h, step, sink_blks, pin_from, kv_k, kv_v);
            pg->t_victim_ns += p36_basin_now_ns() - tv;
            if (s < 0) { still++; continue; }
            pg->hc_b[f][(uint32_t)s * 8u + h] = (int32_t)b;
            pg->hc_use[f][(uint32_t)s * 8u + h] = ++pg->tick;
            hl[b] = s;
            mb[n] = b; ms[n] = (uint32_t)s; mh[n] = (uint8_t)h; n++;
        }
    }
    pg->n_fetch++;
    if (n == 0u) { p36_basin_spec_queue(pg, f, n_head_kv); return still; }
    uint64_t t0 = p36_basin_now_ns();
    pg->n_fetch_miss += n;
    if (pg->r_inflight_n > 0u) p36_basin_nvme_drain_reads_sync(pg);
    if (pg->w_inflight_n > 0u) p36_basin_nvme_drain_writes(pg); /* reads must see durable data */
    /* The read-ahead ring and buffer are idle in decode (ra_stop ran in the pre-step): when they
     * exist, submit every head read of this layer at once instead of rounds of 64 pairs. */
    uint8_t ok[2u * 8u * 256u];
#ifdef P36_HAVE_IO_URING
    const bool big = pg->ra_ring_ok && pg->ra_buf && pg->ra_inflight == 0u;
    struct io_uring *ring = big ? &pg->ring_ra : &pg->ring_r;
#else
    const bool big = false;
#endif
    uint8_t *bounce = big ? pg->ra_buf : pg->bounce_r;
    const uint32_t step_n = big ? 8u * 256u : P36_BASIN_MAX_INFLIGHT_R;
    for (uint32_t base = 0u; base < n; base += step_n) {
        uint32_t cnt = n - base < step_n ? n - base : step_n;
        uint32_t queued = 0u;
        memset(ok, 0, 2u * cnt);
        /* il_heads: one read of K_h+V_h (2*hb) per miss, landing as [K][V] at j*disk_blk_bytes;
         * else two reads (K half, V half).  ok[2j], ok[2j+1] are K and V; one read sets both. */
        const uint32_t n_io = pg->il_heads ? 1u : 2u;
        const uint64_t io_len = pg->il_heads ? 2u * hb : hb;
        for (uint32_t j = 0u; j < cnt; j++) {
            uint32_t i = base + j;
            for (uint32_t kv = 0u; kv < n_io; kv++) {
                uint8_t *dst = bounce + (uint64_t)j * pg->disk_blk_bytes + kv * pg->disk_half_bytes;
                uint64_t off = pg->il_heads
                    ? p36_basin_disk_off(pg, f, mb[i]) + 2u * mh[i] * hb
                    : p36_basin_disk_off(pg, f, mb[i]) + kv * pg->disk_half_bytes + mh[i] * hb;
#ifdef P36_HAVE_IO_URING
                if (pg->use_uring) {
                    struct io_uring_sqe *sqe = io_uring_get_sqe(ring);
                    if (sqe) {
                        io_uring_prep_read(sqe, pg->fd, dst, (unsigned)io_len, off);
                        io_uring_sqe_set_data64(sqe, (uint64_t)(2u * j + kv));
                        queued++;
                        continue;
                    }
                }
#endif
                bool r = pread(pg->fd, dst, (size_t)io_len, (off_t)off) == (ssize_t)io_len;
                ok[2u * j + kv] = r;
                if (pg->il_heads) ok[2u * j + 1u] = r;
            }
        }
#ifdef P36_HAVE_IO_URING
        if (queued > 0u) {
            io_uring_submit(ring);
            for (uint32_t q = 0u; q < queued; q++) {
                struct io_uring_cqe *cqe = NULL;
                if (io_uring_wait_cqe(ring, &cqe) != 0 || !cqe) break;
                uint32_t k = (uint32_t)io_uring_cqe_get_data64(cqe);
                if (cqe->res == (int)io_len && k < 2u * cnt) {
                    ok[k] = 1u;
                    if (pg->il_heads) ok[k + 1u] = 1u;
                }
                io_uring_cqe_seen(ring, cqe);
            }
        }
#endif
        for (uint32_t j = 0u; j < cnt; j++) {
            uint32_t i = base + j;
            int32_t *hl = pg->l2p_ptr[f] + (uint64_t)pg->max_blks * (1u + mh[i]);
            if (!ok[2u * j] || !ok[2u * j + 1u]) {   /* unmap: the kernel must not read it */
                hl[mb[i]] = -1;
                pg->hc_b[f][ms[i] * 8u + mh[i]] = -1;
                still++;
                continue;
            }
            const uint8_t *src = bounce + (uint64_t)j * pg->disk_blk_bytes;
            uint64_t dst = (uint64_t)ms[i] * pg->blk_k_bytes + mh[i] * hb;
            memcpy(kp + dst, src, (size_t)hb);
            memcpy(vp + dst, src + (pg->il_heads ? hb : pg->disk_half_bytes), (size_t)hb);
            pg->stat_head_reads++;
        }
    }
    pg->t_fetch_ns += p36_basin_now_ns() - t0;
    p36_basin_spec_queue(pg, f, n_head_kv);
    return still;
}

static int p36_basin_u32_cmp(const void *a, const void *b) {
    uint32_t x = *(const uint32_t *)a, y = *(const uint32_t *)b;
    return (x > y) - (x < y);
}
static int p36_basin_u64_cmp(const void *a, const void *b) {
    uint64_t x = *(const uint64_t *)a, y = *(const uint64_t *)b;
    return (x > y) - (x < y);
}
/* Sorted copy of a top-k row: sinks, then blocks above the threshold, then ties, each run
 * ascending but not the whole row, so insertion sort is near-linear. */
static void p36_basin_sorted_copy(uint32_t *dst, const uint32_t *src, uint32_t n) {
    for (uint32_t i = 0u; i < n; i++) {
        uint32_t v = src[i], j = i;
        while (j > 0u && dst[j - 1u] > v) { dst[j] = dst[j - 1u]; j--; }
        dst[j] = v;
    }
}
static bool p36_basin_in_sorted(const uint32_t *v, uint32_t n, uint32_t b) {
    return n && bsearch(&b, v, n, sizeof *v, p36_basin_u32_cmp) != NULL;
}

/* E1 sticky capped selection: rewrite sel_ptr[f] rows (n_sel distinct far blocks) after the
 * GPU select and before the head fetch.  pri = sel2 rows (top-C), n_far =
 * first block of the near window.  A selected block is free if mapped (whole or this head) or
 * not on disk; an evicted one enters only if in pri and fewer than C entered this step; the
 * rest are replaced by the most recently selected old entries that are still mapped and far.
 * Too few of those (first steps): the cut blocks are read after all (stat_sticky_over). */
static void p36_basin_nvme_sticky(p36_basin_nvme_pager *pg, uint32_t f, uint32_t n_head_kv,
                                  uint32_t n_sel, uint32_t n_pri, uint32_t n_far) {
    if (!pg || f >= pg->n_full || n_sel > 256u || n_head_kv > 8u || !pg->sel2_ptr[f]) return;
    const uint32_t step = ++pg->sw_step;
    for (uint32_t h = 0u; h < n_head_kv; h++) {
        uint32_t *row = pg->sel_ptr[f] + (uint64_t)h * 256u;
        uint32_t rs[256], ps[256];   /* sorted copies for membership tests */
        p36_basin_sorted_copy(rs, row, n_sel);
        p36_basin_sorted_copy(ps, pg->sel2_ptr[f] + (uint64_t)h * 256u, n_pri);
        const int32_t *hl = pg->l2p_ptr[f] + (uint64_t)pg->max_blks * (1u + h);
        uint32_t *wb = pg->sw_b[f][h], *wt = pg->sw_t[f][h];   /* row order (fill scans it linearly) */
        const uint32_t wn = pg->sw_n[f][h];
        uint64_t nw[256];   /* (b << 32) | step selected */
        uint32_t cut[256];
        uint32_t on = 0u, ncut = 0u, admitted = 0u;
        for (uint32_t i = 0u; i < n_sel; i++) {
            uint32_t b = row[i];
            bool keep = wn == 0u || b >= pg->max_blks || pg->l2p_ptr[f][b] >= 0 || hl[b] >= 0 ||
                        !p36_basin_bs_get(pg->on_disk[f], b);
            if (!keep && admitted < pg->sticky_c && p36_basin_in_sorted(ps, n_pri, b)) { keep = true; admitted++; }
            if (keep) nw[on++] = ((uint64_t)b << 32) | step;
            else cut[ncut++] = b;
        }
        if (ncut) {
            uint64_t fill[256];   /* (~t << 32) | b: ascending = most recent first, then lower block */
            uint32_t fn = 0u;
            for (uint32_t j = 0u; j < wn; j++) {
                uint32_t b = wb[j];
                if (b >= n_far || (pg->l2p_ptr[f][b] < 0 && hl[b] < 0) || p36_basin_in_sorted(rs, n_sel, b)) continue;
                fill[fn++] = ((uint64_t)(UINT32_MAX - wt[j]) << 32) | b;
            }
            qsort(fill, fn, sizeof fill[0], p36_basin_u64_cmp);
            uint32_t take = fn < ncut ? fn : ncut;
            for (uint32_t j = 0u; j < take; j++)
                nw[on++] = ((uint64_t)(uint32_t)fill[j] << 32) | (UINT32_MAX - (uint32_t)(fill[j] >> 32));
            for (uint32_t j = take; j < ncut; j++) nw[on++] = ((uint64_t)cut[j] << 32) | step;
            pg->stat_sticky_swaps += take;
            pg->stat_sticky_over += ncut - take;
            qsort(nw, on, sizeof nw[0], p36_basin_u64_cmp);
            for (uint32_t i = 1u; i < on; i++) pg->stat_sticky_dup += (nw[i] >> 32) == (nw[i - 1u] >> 32); /* must stay 0 */
        }
        for (uint32_t i = 0u; i < on; i++) {
            wb[i] = (uint32_t)(nw[i] >> 32);
            wt[i] = (uint32_t)nw[i];
            row[i] = wb[i];
        }
        pg->sw_n[f][h] = (uint16_t)on;
    }
}

static uint64_t p36_basin_nvme_fetch_selected(p36_basin_nvme_pager *pg, uint32_t f,
                                              uint32_t n_head_kv, uint32_t n_sel,
                                              uint32_t sink_blks, uint32_t pin_from,
                                              p36_gpu_tensor *kv_k, p36_gpu_tensor *kv_v) {
    if (!pg || f >= pg->n_full || n_sel == 0u) return 0u;
    if (n_sel > 256u) n_sel = 256u;
    if (pg->head_fetch && n_head_kv >= 1u && n_head_kv <= 8u && pg->blk_k_bytes % n_head_kv == 0u &&
        (pg->blk_k_bytes / n_head_kv) % 512u == 0u)
        return p36_basin_nvme_fetch_heads(pg, f, n_head_kv, n_sel, sink_blks, pin_from, kv_k, kv_v);
    uint32_t miss[8u * 256u];
    uint32_t n_miss = 0u;
    for (uint32_t h = 0u; h < n_head_kv && h < 8u; h++) {
        const uint32_t *row = pg->sel_ptr[f] + (uint64_t)h * 256u;
        for (uint32_t i = 0u; i < n_sel; i++) {
            uint32_t b = row[i];
            if (b >= pg->max_blks) continue;
            int32_t s = pg->l2p_ptr[f][b];
            if (s >= 0) { pg->last_use[f][s] = ++pg->tick; continue; }
            bool dup = false;
            for (uint32_t j = 0u; j < n_miss && !dup; j++) dup = miss[j] == b;
            if (!dup) miss[n_miss++] = b;
        }
    }
    pg->n_fetch++;
    if (n_miss == 0u) return 0u;
    uint64_t t0 = p36_basin_now_ns();
    pg->n_fetch_miss += n_miss;
    if (pg->r_inflight_n > 0u) p36_basin_nvme_drain_reads_sync(pg);
    uint8_t *kp = (uint8_t *)p36_gpu_tensor_contents(kv_k);
    uint8_t *vp = (uint8_t *)p36_gpu_tensor_contents(kv_v);
    uint8_t *tk = malloc((size_t)n_miss * pg->blk_k_bytes);
    uint8_t *tv = malloc((size_t)n_miss * pg->blk_k_bytes);
    uint8_t ok[8u * 256u];
    uint64_t still = 0u;
    if (!kp || !vp || !tk || !tv) {
        still = n_miss;
    } else {
        p36_basin_nvme_read_tile(pg, f, miss, n_miss, tk, tv, ok);
        for (uint32_t i = 0u; i < n_miss; i++) {
            int32_t s = ok[i] ? p36_basin_nvme_alloc_slot(pg, f, miss[i], sink_blks, pin_from, kv_k, kv_v) : -1;
            if (s < 0) { still++; continue; }
            memcpy(kp + (uint64_t)s * pg->blk_k_bytes, tk + (uint64_t)i * pg->blk_k_bytes, (size_t)pg->blk_k_bytes);
            memcpy(vp + (uint64_t)s * pg->blk_k_bytes, tv + (uint64_t)i * pg->blk_k_bytes, (size_t)pg->blk_k_bytes);
            pg->stat_reads++;
        }
        /* A pool smaller than the selection can evict blocks installed above: recount. */
        still = 0u;
        for (uint32_t i = 0u; i < n_miss; i++) still += pg->l2p_ptr[f][miss[i]] < 0;
    }
    free(tk);
    free(tv);
    pg->t_fetch_ns += p36_basin_now_ns() - t0;
    return still;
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
    if (!pg || n_sel_far == 0u || !pg->any_evicted[f] || pg->head_fetch) return 0u; /* head-fetch reads exactly in strict decode */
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
                        p36_basin_unpack(pg, pg->sync_buf, kp + (uint64_t)ns * pg->blk_k_bytes, vp + (uint64_t)ns * pg->blk_k_bytes);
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

