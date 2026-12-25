#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif

#include "p36_mflashkv.h"

#include <errno.h>
#include <fcntl.h>
#include <inttypes.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <sys/uio.h>
#include <time.h>
#include <unistd.h>

#if defined(__linux__) && defined(P36_HAVE_LIBURING) && P36_HAVE_LIBURING
#include <liburing.h>
#define P36_MFKV_USE_URING 1
#else
#define P36_MFKV_USE_URING 0
#endif

#define P36_MFKV_DMA_READ_SLOTS 256u
#define P36_MFKV_DMA_WRITE_SLOTS 128u
#define P36_MFKV_DMA_TOTAL_SLOTS (P36_MFKV_DMA_READ_SLOTS + P36_MFKV_DMA_WRITE_SLOTS)
#define P36_MFKV_RING_DEPTH 512u
#define P36_MFKV_ALIGN 4096u
#define P36_MFKV_UD_READ (1ULL << 63)

typedef struct {
    int32_t prev;
    int32_t next;
    uint32_t layer;
    uint32_t block_id;
    uint64_t pin_gen;
    bool occupied;
    bool dirty;
    uint8_t direct_pin;
    uint8_t seg; /* 0 = PROBATION (also unoccupied at tail), 1 = PROTECTED */
} p36_mfkv_slot;

typedef struct {
    uint64_t disk_off;
    uint32_t slot;
    uint32_t block_id;
} p36_mfkv_miss;

struct p36_mflashkv {
    uint32_t n_layers;
    uint32_t max_blocks_per_layer;
    uint32_t k_row_bytes;
    uint32_t v_row_bytes;
    uint32_t k_blk_bytes;
    uint32_t v_blk_bytes;
    uint32_t page_bytes;
    uint32_t pool_slots;

    int fd;
    bool using_o_direct;
    bool using_io_uring;
    bool ring_bufs_registered;
    bool io_error;

#if P36_MFKV_USE_URING
    struct io_uring ring;
#endif

    uint8_t *dma_slab; /* 4 KiB-aligned: [0..READ_SLOTS) read, [READ_SLOTS..TOTAL_SLOTS) write */
    uint32_t write_free_stack[P36_MFKV_DMA_WRITE_SLOTS];
    uint32_t write_free_top;
    uint32_t writes_in_flight;
    uint32_t writes_unsubmitted;
    uint64_t write_inflight_off[P36_MFKV_DMA_WRITE_SLOTS];
    bool write_inflight_active[P36_MFKV_DMA_WRITE_SLOTS];

    p36_mfkv_slot *slots;
    bool use_slru;
    int32_t prob_head;
    int32_t prob_tail;
    uint32_t prob_count;
    int32_t prot_head;
    int32_t prot_tail;
    uint32_t prot_count;
    uint32_t prot_cap;
    uint64_t pin_gen;
    uint32_t direct_slots[8];
    uint32_t n_direct_slots;

    int32_t *blk_to_slot;
    uint8_t *on_disk_bits;
    uint32_t layer_valid_blocks[P36_MFKV_MAX_LAYERS];

    /* Preallocated prepare_batch scratch (zero per-call heap allocations). */
    uint8_t *prep_seen_bits;
    uint32_t *prep_uniq_blks;
    p36_mfkv_miss *prep_miss_list;
    p36_mfkv_miss *prep_miss_tmp;

    bool initial_dirty_flushed;
    p36_mflashkv_stats stats;
};

static inline uint64_t mfkv_now_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ull + (uint64_t)ts.tv_nsec;
}

static inline size_t mfkv_blk_index(const p36_mflashkv *kv, uint32_t layer, uint32_t blk) {
    return (size_t)layer * (size_t)kv->max_blocks_per_layer + (size_t)blk;
}

static inline uint64_t mfkv_disk_off(const p36_mflashkv *kv, uint32_t layer, uint32_t blk) {
    return ((uint64_t)layer * (uint64_t)kv->max_blocks_per_layer + (uint64_t)blk) *
           (uint64_t)kv->page_bytes;
}

static inline bool mfkv_is_on_disk(const p36_mflashkv *kv, uint32_t layer, uint32_t blk) {
    const size_t idx = mfkv_blk_index(kv, layer, blk);
    return ((kv->on_disk_bits[idx >> 3] >> (idx & 7u)) & 1u) != 0u;
}

static inline void mfkv_set_on_disk(p36_mflashkv *kv, uint32_t layer, uint32_t blk, bool val) {
    const size_t idx = mfkv_blk_index(kv, layer, blk);
    const uint8_t mask = (uint8_t)(1u << (idx & 7u));
    if (val) {
        kv->on_disk_bits[idx >> 3] |= mask;
    } else {
        kv->on_disk_bits[idx >> 3] &= (uint8_t)(~mask);
    }
}

static inline void mfkv_seg_pointers(p36_mflashkv *kv,
                                     uint8_t seg,
                                     int32_t **head,
                                     int32_t **tail,
                                     uint32_t **count) {
    if (seg == 0u) {
        *head = &kv->prob_head;
        *tail = &kv->prob_tail;
        *count = &kv->prob_count;
    } else {
        *head = &kv->prot_head;
        *tail = &kv->prot_tail;
        *count = &kv->prot_count;
    }
}

static inline void mfkv_lru_remove(p36_mflashkv *kv, int32_t s) {
    p36_mfkv_slot *node = &kv->slots[s];
    int32_t *head = NULL;
    int32_t *tail = NULL;
    uint32_t *count = NULL;
    mfkv_seg_pointers(kv, node->seg, &head, &tail, &count);

    if (node->prev >= 0) {
        kv->slots[node->prev].next = node->next;
    } else {
        *head = node->next;
    }
    if (node->next >= 0) {
        kv->slots[node->next].prev = node->prev;
    } else {
        *tail = node->prev;
    }
    node->prev = -1;
    node->next = -1;
    if (*count > 0u) {
        (*count)--;
    }
}

static inline void mfkv_lru_push_front(p36_mflashkv *kv, int32_t s, uint8_t seg) {
    p36_mfkv_slot *node = &kv->slots[s];
    int32_t *head = NULL;
    int32_t *tail = NULL;
    uint32_t *count = NULL;
    mfkv_seg_pointers(kv, seg, &head, &tail, &count);

    node->seg = seg;
    node->prev = -1;
    node->next = *head;
    if (*head >= 0) {
        kv->slots[*head].prev = s;
    } else {
        *tail = s;
    }
    *head = s;
    (*count)++;
}

static inline void mfkv_lru_push_back(p36_mflashkv *kv, int32_t s, uint8_t seg) {
    p36_mfkv_slot *node = &kv->slots[s];
    int32_t *head = NULL;
    int32_t *tail = NULL;
    uint32_t *count = NULL;
    mfkv_seg_pointers(kv, seg, &head, &tail, &count);

    node->seg = seg;
    node->next = -1;
    node->prev = *tail;
    if (*tail >= 0) {
        kv->slots[*tail].next = s;
    } else {
        *head = s;
    }
    *tail = s;
    (*count)++;
}

/* Insert a newly allocated / missed block at Probation MRU (seg=0). */
static inline void mfkv_lru_insert_prob(p36_mflashkv *kv, int32_t s) {
    if (kv->slots[s].seg != 0u || s != kv->prob_head) {
        mfkv_lru_remove(kv, s);
        mfkv_lru_push_front(kv, s, 0u);
    }
}

/* Touch on cache hit: under SLRU, promote Probation -> Protected (demoting prot_tail
 * to prob_head if Protected exceeds prot_cap); under pure LRU, move to prob_head. */
static inline void mfkv_lru_hit(p36_mflashkv *kv, int32_t s) {
    if (!kv->use_slru) {
        if (s != kv->prob_head) {
            mfkv_lru_remove(kv, s);
            mfkv_lru_push_front(kv, s, 0u);
        }
        return;
    }
    if (kv->slots[s].seg == 1u) {
        if (s != kv->prot_head) {
            mfkv_lru_remove(kv, s);
            mfkv_lru_push_front(kv, s, 1u);
        }
        return;
    }
    mfkv_lru_remove(kv, s);
    mfkv_lru_push_front(kv, s, 1u);
    while (kv->prot_count > kv->prot_cap) {
        const int32_t d = kv->prot_tail;
        if (d < 0) break;
        mfkv_lru_remove(kv, d);
        mfkv_lru_push_front(kv, d, 0u);
    }
}

static void mfkv_lru_init(p36_mflashkv *kv) {
    for (uint32_t i = 0; i < kv->pool_slots; i++) {
        kv->slots[i].prev = (i == 0u) ? -1 : (int32_t)(i - 1u);
        kv->slots[i].next = (i + 1u == kv->pool_slots) ? -1 : (int32_t)(i + 1u);
        kv->slots[i].layer = 0u;
        kv->slots[i].block_id = 0u;
        kv->slots[i].pin_gen = 0u;
        kv->slots[i].occupied = false;
        kv->slots[i].dirty = false;
        kv->slots[i].direct_pin = 0u;
        kv->slots[i].seg = 0u;
    }
    kv->prob_head = 0;
    kv->prob_tail = (int32_t)(kv->pool_slots - 1u);
    kv->prob_count = kv->pool_slots;
    kv->prot_head = -1;
    kv->prot_tail = -1;
    kv->prot_count = 0u;
}

static inline void mfkv_clear_direct_pins(p36_mflashkv *kv) {
    for (uint32_t i = 0u; i < kv->n_direct_slots; i++) {
        kv->slots[kv->direct_slots[i]].direct_pin = 0u;
    }
    kv->n_direct_slots = 0u;
}

static bool mfkv_pwrite_full(int fd, const uint8_t *buf, size_t n, off_t off) {
    size_t done = 0;
    while (done < n) {
        ssize_t w = pwrite(fd, buf + done, n - done, off + (off_t)done);
        if (w < 0) {
            if (errno == EINTR) continue;
            return false;
        }
        if (w == 0) return false;
        done += (size_t)w;
    }
    return true;
}

static bool mfkv_pread_full(int fd, uint8_t *buf, size_t n, off_t off) {
    size_t done = 0;
    while (done < n) {
        ssize_t r = pread(fd, buf + done, n - done, off + (off_t)done);
        if (r < 0) {
            if (errno == EINTR) continue;
            return false;
        }
        if (r == 0) return false;
        done += (size_t)r;
    }
    return true;
}

static int mfkv_open_backing(const char *backing_path,
                             uint32_t page_bytes,
                             bool want_o_direct,
                             bool *out_o_direct) {
    *out_o_direct = false;

    void *probe_buf = NULL;
    if (posix_memalign(&probe_buf, P36_MFKV_ALIGN, page_bytes) != 0) {
        return -1;
    }
    memset(probe_buf, 0, page_bytes);

    int fd = -1;
    bool auto_tmp = (!backing_path || backing_path[0] == '\0');
    char tmp_path[128];

    if (auto_tmp) {
        static const char *const dirs[] = { ".", "/var/tmp" };
        for (size_t d = 0; d < sizeof(dirs) / sizeof(dirs[0]); d++) {
            snprintf(tmp_path, sizeof(tmp_path), "%s/.p36_mflashkv_XXXXXX", dirs[d]);
            int tfd = mkstemp(tmp_path);
            if (tfd < 0) continue;

            if (want_o_direct) {
#ifdef O_DIRECT
                int dfd = open(tmp_path, O_RDWR | O_DIRECT);
                if (dfd >= 0) {
                    if (mfkv_pwrite_full(dfd, (const uint8_t *)probe_buf, page_bytes, 0)) {
                        (void)ftruncate(dfd, 0);
                        close(tfd);
                        unlink(tmp_path);
                        *out_o_direct = true;
                        fd = dfd;
                        break;
                    }
                    close(dfd);
                }
#endif
            }
            (void)ftruncate(tfd, 0);
            unlink(tmp_path);
            fd = tfd;
            break;
        }
    } else {
        if (want_o_direct) {
#ifdef O_DIRECT
            int dfd = open(backing_path, O_CREAT | O_RDWR | O_TRUNC | O_DIRECT, 0600);
            if (dfd >= 0) {
                if (mfkv_pwrite_full(dfd, (const uint8_t *)probe_buf, page_bytes, 0)) {
                    (void)ftruncate(dfd, 0);
                    *out_o_direct = true;
                    fd = dfd;
                } else {
                    close(dfd);
                }
            }
#endif
        }
        if (fd < 0) {
            fd = open(backing_path, O_CREAT | O_RDWR | O_TRUNC, 0600);
        }
    }

    free(probe_buf);
    return fd;
}

static uint8_t *mfkv_write_dma_ptr(p36_mflashkv *kv, uint32_t wslot) {
    return kv->dma_slab + (size_t)(P36_MFKV_DMA_READ_SLOTS + wslot) * (size_t)kv->page_bytes;
}

static uint8_t *mfkv_read_dma_ptr(p36_mflashkv *kv, uint32_t rslot) {
    return kv->dma_slab + (size_t)rslot * (size_t)kv->page_bytes;
}

#if P36_MFKV_USE_URING
static void mfkv_reap_write_cqe(p36_mflashkv *kv, struct io_uring_cqe *cqe) {
    if (cqe->res != (int)kv->page_bytes) {
        kv->io_error = true;
    }
    const uint64_t ud = io_uring_cqe_get_data64(cqe);
    if ((ud & P36_MFKV_UD_READ) == 0ULL) {
        const uint32_t wslot = (uint32_t)(ud & 0xFFFFFFFFu);
        if (wslot < P36_MFKV_DMA_WRITE_SLOTS) {
            kv->write_inflight_active[wslot] = false;
            kv->write_free_stack[kv->write_free_top++] = wslot;
        }
        if (kv->writes_in_flight > 0u) {
            kv->writes_in_flight--;
        }
    }
    io_uring_cqe_seen(&kv->ring, cqe);
}

static void mfkv_reap_ready_writes(p36_mflashkv *kv) {
    struct io_uring_cqe *cqe = NULL;
    while (kv->writes_in_flight > 0u && io_uring_peek_cqe(&kv->ring, &cqe) == 0) {
        mfkv_reap_write_cqe(kv, cqe);
    }
}

static void mfkv_submit_writes(p36_mflashkv *kv) {
    if (kv->writes_unsubmitted == 0u) return;
    uint64_t t0 = mfkv_now_ns();
    while (kv->writes_unsubmitted > 0u) {
        int rc = io_uring_submit(&kv->ring);
        if (rc < 0) {
            if (rc == -EINTR) continue;
            kv->io_error = true;
            break;
        }
        if ((uint32_t)rc >= kv->writes_unsubmitted) {
            kv->writes_unsubmitted = 0u;
        } else {
            kv->writes_unsubmitted -= (uint32_t)rc;
        }
        if (rc == 0) break;
    }
    kv->stats.write_ns += mfkv_now_ns() - t0;
}
#endif

static void mfkv_drain_writes(p36_mflashkv *kv) {
#if P36_MFKV_USE_URING
    if (!kv->using_io_uring || kv->writes_in_flight == 0u) return;
    mfkv_submit_writes(kv);
    uint64_t t0 = mfkv_now_ns();
    while (kv->writes_in_flight > 0u) {
        struct io_uring_cqe *cqe = NULL;
        int rc = io_uring_wait_cqe(&kv->ring, &cqe);
        if (rc < 0) {
            if (rc == -EINTR) continue;
            kv->io_error = true;
            break;
        }
        mfkv_reap_write_cqe(kv, cqe);
        mfkv_reap_ready_writes(kv);
    }
    kv->stats.write_ns += mfkv_now_ns() - t0;
#else
    (void)kv;
#endif
}

static bool mfkv_queue_write_slot(p36_mflashkv *kv,
                                  uint32_t layer,
                                  uint32_t blk,
                                  uint32_t pool_slot,
                                  const uint8_t *k_pool,
                                  const uint8_t *v_pool) {
    /* Ensure no earlier async write to the same LBA races with this write. */
    if (mfkv_is_on_disk(kv, layer, blk)) {
        mfkv_drain_writes(kv);
    }

    const uint64_t off = mfkv_disk_off(kv, layer, blk);
    const uint8_t *k_src = k_pool + (size_t)pool_slot * (size_t)kv->k_blk_bytes;
    const uint8_t *v_src = v_pool + (size_t)pool_slot * (size_t)kv->v_blk_bytes;

#if P36_MFKV_USE_URING
    if (kv->using_io_uring) {
        mfkv_reap_ready_writes(kv);
        if (kv->write_free_top == 0u) {
            mfkv_submit_writes(kv);
            uint64_t t0 = mfkv_now_ns();
            while (kv->write_free_top == 0u && kv->writes_in_flight > 0u) {
                struct io_uring_cqe *cqe = NULL;
                int rc = io_uring_wait_cqe(&kv->ring, &cqe);
                if (rc < 0) {
                    if (rc == -EINTR) continue;
                    kv->io_error = true;
                    break;
                }
                mfkv_reap_write_cqe(kv, cqe);
                mfkv_reap_ready_writes(kv);
            }
            kv->stats.write_ns += mfkv_now_ns() - t0;
        }
        if (kv->write_free_top == 0u) {
            return false;
        }

        uint32_t wslot = kv->write_free_stack[--kv->write_free_top];
        uint8_t *dst = mfkv_write_dma_ptr(kv, wslot);
        memcpy(dst, k_src, kv->k_blk_bytes);
        memcpy(dst + kv->k_blk_bytes, v_src, kv->v_blk_bytes);
        const uint32_t used = kv->k_blk_bytes + kv->v_blk_bytes;
        if (kv->page_bytes > used) {
            memset(dst + used, 0, kv->page_bytes - used);
        }

        struct io_uring_sqe *sqe = io_uring_get_sqe(&kv->ring);
        if (!sqe) {
            mfkv_submit_writes(kv);
            sqe = io_uring_get_sqe(&kv->ring);
            if (!sqe) {
                kv->write_free_stack[kv->write_free_top++] = wslot;
                return false;
            }
        }
        if (kv->ring_bufs_registered) {
            io_uring_prep_write_fixed(sqe, kv->fd, dst, kv->page_bytes, off, 0);
        } else {
            io_uring_prep_write(sqe, kv->fd, dst, kv->page_bytes, off);
        }
        io_uring_sqe_set_data64(sqe, (uint64_t)wslot);

        kv->write_inflight_off[wslot] = off;
        kv->write_inflight_active[wslot] = true;
        kv->writes_in_flight++;
        kv->writes_unsubmitted++;
        kv->stats.disk_writes++;
        kv->stats.write_bytes += kv->page_bytes;
        mfkv_set_on_disk(kv, layer, blk, true);
        return true;
    }
#endif

    uint8_t *dst = mfkv_write_dma_ptr(kv, 0u);
    memcpy(dst, k_src, kv->k_blk_bytes);
    memcpy(dst + kv->k_blk_bytes, v_src, kv->v_blk_bytes);
    const uint32_t used = kv->k_blk_bytes + kv->v_blk_bytes;
    if (kv->page_bytes > used) {
        memset(dst + used, 0, kv->page_bytes - used);
    }

    uint64_t t0 = mfkv_now_ns();
    bool ok = mfkv_pwrite_full(kv->fd, dst, kv->page_bytes, (off_t)off);
    kv->stats.write_ns += mfkv_now_ns() - t0;
    if (!ok) {
        kv->io_error = true;
        return false;
    }
    kv->stats.disk_writes++;
    kv->stats.write_bytes += kv->page_bytes;
    mfkv_set_on_disk(kv, layer, blk, true);
    return true;
}

static bool mfkv_read_block_sync(p36_mflashkv *kv,
                                 uint32_t layer,
                                 uint32_t blk,
                                 uint32_t pool_slot,
                                 uint8_t *k_pool,
                                 uint8_t *v_pool) {
    mfkv_drain_writes(kv);

    const uint64_t off = mfkv_disk_off(kv, layer, blk);
    uint8_t *buf = mfkv_read_dma_ptr(kv, 0u);
    uint64_t t0 = mfkv_now_ns();

#if P36_MFKV_USE_URING
    if (kv->using_io_uring) {
        struct io_uring_sqe *sqe = io_uring_get_sqe(&kv->ring);
        if (!sqe) return false;
        if (kv->ring_bufs_registered) {
            io_uring_prep_read_fixed(sqe, kv->fd, buf, kv->page_bytes, off, 0);
        } else {
            io_uring_prep_read(sqe, kv->fd, buf, kv->page_bytes, off);
        }
        io_uring_sqe_set_data64(sqe, P36_MFKV_UD_READ);
        int rc;
        do {
            rc = io_uring_submit(&kv->ring);
        } while (rc == -EINTR);
        if (rc <= 0) {
            kv->io_error = true;
            return false;
        }
        struct io_uring_cqe *cqe = NULL;
        do {
            rc = io_uring_wait_cqe(&kv->ring, &cqe);
        } while (rc == -EINTR);
        if (rc < 0) {
            kv->io_error = true;
            return false;
        }
        int res = cqe->res;
        io_uring_cqe_seen(&kv->ring, cqe);
        kv->stats.read_ns += mfkv_now_ns() - t0;
        if (res != (int)kv->page_bytes) {
            kv->io_error = true;
            return false;
        }
    } else
#endif
    {
        bool ok = mfkv_pread_full(kv->fd, buf, kv->page_bytes, (off_t)off);
        kv->stats.read_ns += mfkv_now_ns() - t0;
        if (!ok) {
            kv->io_error = true;
            return false;
        }
    }

    kv->stats.disk_reads++;
    kv->stats.read_bytes += kv->page_bytes;
    memcpy(k_pool + (size_t)pool_slot * (size_t)kv->k_blk_bytes, buf, kv->k_blk_bytes);
    memcpy(v_pool + (size_t)pool_slot * (size_t)kv->v_blk_bytes, buf + kv->k_blk_bytes, kv->v_blk_bytes);
    return true;
}

static int32_t mfkv_alloc_slot(p36_mflashkv *kv, const uint8_t *k_pool, const uint8_t *v_pool, bool prefer_clean) {
    int32_t s = kv->prob_tail;
    int32_t first_dirty = -1;
    uint32_t scan = 0u;
    while (s >= 0) {
        if (kv->slots[s].pin_gen != kv->pin_gen && kv->slots[s].direct_pin == 0u) {
            if (!prefer_clean || !kv->slots[s].occupied || !kv->slots[s].dirty) {
                break;
            }
            if (first_dirty < 0) first_dirty = s;
            if (++scan >= 8u) {
                s = first_dirty;
                break;
            }
        }
        s = kv->slots[s].prev;
    }
    if (s < 0 && first_dirty >= 0) {
        s = first_dirty;
    }
    if (s < 0 && kv->use_slru) {
        s = kv->prot_tail;
        while (s >= 0 && (kv->slots[s].pin_gen == kv->pin_gen || kv->slots[s].direct_pin != 0u)) {
            s = kv->slots[s].prev;
        }
    }
    if (s < 0) {
        return -1;
    }

    p36_mfkv_slot *slot = &kv->slots[s];
    if (slot->occupied) {
        kv->stats.evictions++;
        if (slot->dirty) {
            if (!mfkv_queue_write_slot(kv, slot->layer, slot->block_id, (uint32_t)s, k_pool, v_pool)) {
                return -1;
            }
            slot->dirty = false;
        }
        kv->blk_to_slot[mfkv_blk_index(kv, slot->layer, slot->block_id)] = -1;
        slot->occupied = false;
    }
    if (slot->seg != 0u) {
        mfkv_lru_remove(kv, s);
        mfkv_lru_push_back(kv, s, 0u);
    }
    return s;
}

/* Returns true if any sorted miss offset matches an active in-flight write offset. */
static bool mfkv_any_write_collides(const p36_mflashkv *kv,
                                    const p36_mfkv_miss *misses,
                                    uint32_t read_cnt) {
    if (kv->writes_in_flight == 0u || read_cnt == 0u) {
        return false;
    }
    uint64_t woffs[P36_MFKV_DMA_WRITE_SLOTS];
    uint32_t nw = 0u;
    for (uint32_t w = 0u; w < P36_MFKV_DMA_WRITE_SLOTS; w++) {
        if (kv->write_inflight_active[w]) {
            woffs[nw++] = kv->write_inflight_off[w];
        }
    }
    if (nw == 0u) {
        return false;
    }
    for (uint32_t i = 1u; i < nw; i++) {
        const uint64_t key = woffs[i];
        uint32_t j = i;
        while (j > 0u && woffs[j - 1u] > key) {
            woffs[j] = woffs[j - 1u];
            j--;
        }
        woffs[j] = key;
    }

    uint32_t wi = 0u;
    uint32_t ri = 0u;
    while (wi < nw && ri < read_cnt) {
        const uint64_t wo = woffs[wi];
        const uint64_t ro = misses[ri].disk_off;
        if (wo == ro) return true;
        if (wo < ro) wi++;
        else ri++;
    }
    return false;
}

/* Sort misses by disk_off: insertion sort for <=32, multi-pass 8-bit LSD radix sort above. */
static void mfkv_sort_misses(p36_mfkv_miss *arr, p36_mfkv_miss *tmp, uint32_t n) {
    if (n <= 1u) return;
    if (n <= 32u) {
        for (uint32_t i = 1u; i < n; i++) {
            const p36_mfkv_miss key = arr[i];
            uint32_t j = i;
            while (j > 0u && arr[j - 1u].disk_off > key.disk_off) {
                arr[j] = arr[j - 1u];
                j--;
            }
            arr[j] = key;
        }
        return;
    }

    uint64_t max_key = 0u;
    uint32_t counts[8][256];
    memset(counts, 0, sizeof(counts));

    for (uint32_t i = 0u; i < n; i++) {
        const uint64_t key = arr[i].disk_off >> 12;
        if (key > max_key) max_key = key;
        counts[0][key & 0xffu]++;
        counts[1][(key >> 8) & 0xffu]++;
        counts[2][(key >> 16) & 0xffu]++;
        counts[3][(key >> 24) & 0xffu]++;
    }

    uint32_t n_passes = 4u;
    if ((max_key >> 32) != 0u) {
        n_passes = 8u;
        for (uint32_t i = 0u; i < n; i++) {
            const uint64_t key = arr[i].disk_off >> 12;
            counts[4][(key >> 32) & 0xffu]++;
            counts[5][(key >> 40) & 0xffu]++;
            counts[6][(key >> 48) & 0xffu]++;
            counts[7][(key >> 56) & 0xffu]++;
        }
    }

    p36_mfkv_miss *src = arr;
    p36_mfkv_miss *dst = tmp;

    for (uint32_t p = 0u; p < n_passes; p++) {
        const uint32_t shift = p * 8u;
        if (shift > 0u && (max_key >> shift) == 0u) {
            break;
        }
        const uint32_t first_b = (uint32_t)((src[0].disk_off >> 12) >> shift) & 0xffu;
        if (counts[p][first_b] == n) {
            continue;
        }

        uint32_t offsets[256];
        uint32_t sum = 0u;
        for (uint32_t b = 0u; b < 256u; b++) {
            offsets[b] = sum;
            sum += counts[p][b];
        }
        for (uint32_t i = 0u; i < n; i++) {
            const uint32_t b = (uint32_t)((src[i].disk_off >> 12) >> shift) & 0xffu;
            dst[offsets[b]++] = src[i];
        }
        p36_mfkv_miss *swap = src;
        src = dst;
        dst = swap;
    }

    if (src != arr) {
        memcpy(arr, src, (size_t)n * sizeof(p36_mfkv_miss));
    }
}

uint32_t p36_mflashkv_slots_for_mib(uint32_t ram_mib,
                                    uint32_t k_row_bytes,
                                    uint32_t v_row_bytes,
                                    uint32_t n_layers) {
    const uint32_t layers = (n_layers > 0u) ? n_layers : 1u;
    const uint64_t min_slots = (uint64_t)layers * 520ull;
    const uint64_t slot_bytes = (uint64_t)P36_MFKV_BLK_TOKS * ((uint64_t)k_row_bytes + (uint64_t)v_row_bytes);
    if (slot_bytes == 0u) {
        return (min_slots > UINT32_MAX) ? UINT32_MAX : (uint32_t)min_slots;
    }
    const uint64_t ram_bytes = (uint64_t)ram_mib * 1024ull * 1024ull;
    uint64_t slots = ram_bytes / slot_bytes;
    if (slots < min_slots) slots = min_slots;
    if (slots > UINT32_MAX) slots = UINT32_MAX;
    return (uint32_t)slots;
}

p36_mflashkv *p36_mflashkv_create(const p36_mflashkv_config *cfg) {
    if (!cfg) return NULL;
    if (cfg->n_layers == 0u || cfg->n_layers > P36_MFKV_MAX_LAYERS) return NULL;
    if (cfg->max_blocks_per_layer == 0u || cfg->pool_slots == 0u) return NULL;
    if (cfg->k_row_bytes == 0u || cfg->v_row_bytes == 0u) return NULL;

    uint64_t k_blk64 = (uint64_t)P36_MFKV_BLK_TOKS * (uint64_t)cfg->k_row_bytes;
    uint64_t v_blk64 = (uint64_t)P36_MFKV_BLK_TOKS * (uint64_t)cfg->v_row_bytes;
    uint64_t page64 = (k_blk64 + v_blk64 + (uint64_t)P36_MFKV_ALIGN - 1ull) & ~((uint64_t)P36_MFKV_ALIGN - 1ull);
    if (k_blk64 > UINT32_MAX || v_blk64 > UINT32_MAX || page64 > UINT32_MAX) {
        return NULL;
    }

    uint64_t total_blocks64 = (uint64_t)cfg->n_layers * (uint64_t)cfg->max_blocks_per_layer;
    if (total_blocks64 > SIZE_MAX / sizeof(int32_t)) {
        return NULL;
    }

    p36_mflashkv *kv = (p36_mflashkv *)calloc(1, sizeof(*kv));
    if (!kv) return NULL;

    kv->n_layers = cfg->n_layers;
    kv->max_blocks_per_layer = cfg->max_blocks_per_layer;
    kv->k_row_bytes = cfg->k_row_bytes;
    kv->v_row_bytes = cfg->v_row_bytes;
    kv->k_blk_bytes = (uint32_t)k_blk64;
    kv->v_blk_bytes = (uint32_t)v_blk64;
    kv->page_bytes = (uint32_t)page64;
    kv->pool_slots = cfg->pool_slots;
    kv->fd = -1;

    const char *pol_env = getenv("P36_NVME_KV_POLICY");
    kv->use_slru = !(pol_env && strcmp(pol_env, "lru") == 0);
    uint32_t min_prob = kv->pool_slots / 8u;
    if (min_prob < 64u) {
        min_prob = 64u;
    }
    const uint32_t max_prot = (kv->pool_slots > min_prob) ? (kv->pool_slots - min_prob) : 0u;
    uint32_t prot_cap = (uint32_t)(((uint64_t)kv->pool_slots * 3ull) / 4ull);
    if (prot_cap > max_prot) {
        prot_cap = max_prot;
    }
    kv->prot_cap = prot_cap;

    kv->fd = mfkv_open_backing(cfg->backing_path, kv->page_bytes, cfg->use_o_direct, &kv->using_o_direct);
    if (kv->fd < 0) {
        p36_mflashkv_destroy(kv);
        return NULL;
    }

    const size_t dma_bytes = (size_t)P36_MFKV_DMA_TOTAL_SLOTS * (size_t)kv->page_bytes;
    void *slab = NULL;
    if (posix_memalign(&slab, P36_MFKV_ALIGN, dma_bytes) != 0) {
        p36_mflashkv_destroy(kv);
        return NULL;
    }
    kv->dma_slab = (uint8_t *)slab;
    memset(kv->dma_slab, 0, dma_bytes);

    for (uint32_t i = 0; i < P36_MFKV_DMA_WRITE_SLOTS; i++) {
        kv->write_free_stack[i] = P36_MFKV_DMA_WRITE_SLOTS - 1u - i;
    }
    kv->write_free_top = P36_MFKV_DMA_WRITE_SLOTS;

#if P36_MFKV_USE_URING
    if (io_uring_queue_init(P36_MFKV_RING_DEPTH, &kv->ring, 0) == 0) {
        kv->using_io_uring = true;
        struct iovec iov;
        iov.iov_base = kv->dma_slab;
        iov.iov_len = dma_bytes;
        if (io_uring_register_buffers(&kv->ring, &iov, 1u) == 0) {
            kv->ring_bufs_registered = true;
        }
    }
#endif

    kv->slots = (p36_mfkv_slot *)calloc((size_t)kv->pool_slots, sizeof(p36_mfkv_slot));
    kv->blk_to_slot = (int32_t *)malloc((size_t)total_blocks64 * sizeof(int32_t));
    const size_t on_disk_bytes = ((size_t)total_blocks64 + 7u) / 8u;
    kv->on_disk_bits = (uint8_t *)calloc(on_disk_bytes, 1u);
    const size_t seen_bytes = ((size_t)kv->max_blocks_per_layer + 7u) / 8u;
    const size_t miss_cap = (kv->pool_slots > P36_MFKV_SLOT_STRIDE) ? (size_t)kv->pool_slots : (size_t)P36_MFKV_SLOT_STRIDE;
    kv->prep_seen_bits = (uint8_t *)calloc(seen_bytes, 1u);
    kv->prep_uniq_blks = (uint32_t *)malloc((size_t)kv->pool_slots * sizeof(uint32_t));
    kv->prep_miss_list = (p36_mfkv_miss *)malloc(miss_cap * sizeof(p36_mfkv_miss));
    kv->prep_miss_tmp = (p36_mfkv_miss *)malloc(miss_cap * sizeof(p36_mfkv_miss));

    if (!kv->slots || !kv->blk_to_slot || !kv->on_disk_bits ||
        !kv->prep_seen_bits || !kv->prep_uniq_blks || !kv->prep_miss_list || !kv->prep_miss_tmp) {
        p36_mflashkv_destroy(kv);
        return NULL;
    }

    mfkv_lru_init(kv);
    for (size_t i = 0; i < (size_t)total_blocks64; i++) {
        kv->blk_to_slot[i] = -1;
    }

    kv->stats.using_io_uring = kv->using_io_uring;
    kv->stats.using_o_direct = kv->using_o_direct;
    return kv;
}

void p36_mflashkv_destroy(p36_mflashkv *kv) {
    if (!kv) return;
    mfkv_drain_writes(kv);
#if P36_MFKV_USE_URING
    if (kv->using_io_uring) {
        if (kv->ring_bufs_registered) {
            io_uring_unregister_buffers(&kv->ring);
        }
        io_uring_queue_exit(&kv->ring);
    }
#endif
    if (kv->fd >= 0) {
        close(kv->fd);
    }
    free(kv->dma_slab);
    free(kv->slots);
    free(kv->blk_to_slot);
    free(kv->on_disk_bits);
    free(kv->prep_seen_bits);
    free(kv->prep_uniq_blks);
    free(kv->prep_miss_list);
    free(kv->prep_miss_tmp);
    free(kv);
}

void p36_mflashkv_reset(p36_mflashkv *kv) {
    if (!kv) return;
    mfkv_drain_writes(kv);
    const char *st_env = getenv("P36_NVME_KV_STATS");
    if (st_env && st_env[0] && st_env[0] != '0' && kv->stats.block_lookups > 0u) {
        p36_mflashkv_print_stats(kv, stderr);
    }
    kv->io_error = false;
    kv->initial_dirty_flushed = false;
    kv->pin_gen = 0u;
    kv->n_direct_slots = 0u;
    mfkv_lru_init(kv);

    const size_t total_blocks = (size_t)kv->n_layers * (size_t)kv->max_blocks_per_layer;
    for (size_t i = 0; i < total_blocks; i++) {
        kv->blk_to_slot[i] = -1;
    }
    memset(kv->on_disk_bits, 0, (total_blocks + 7u) / 8u);
    memset(kv->layer_valid_blocks, 0, sizeof(kv->layer_valid_blocks));

    bool uring = kv->using_io_uring;
    bool odirect = kv->using_o_direct;
    memset(&kv->stats, 0, sizeof(kv->stats));
    kv->stats.using_io_uring = uring;
    kv->stats.using_o_direct = odirect;
}

void p36_mflashkv_truncate_layer(p36_mflashkv *kv, uint32_t layer, uint32_t new_tokens) {
    if (!kv || layer >= kv->n_layers) return;
    mfkv_drain_writes(kv);

    uint32_t keep_blocks = (new_tokens >> 2) + ((new_tokens & 3u) ? 1u : 0u);
    if (keep_blocks > kv->max_blocks_per_layer) {
        keep_blocks = kv->max_blocks_per_layer;
    }

    const uint32_t valid_end = kv->layer_valid_blocks[layer];
    for (uint32_t b = keep_blocks; b < valid_end; b++) {
        mfkv_set_on_disk(kv, layer, b, false);
        const size_t idx = mfkv_blk_index(kv, layer, b);
        int32_t s = kv->blk_to_slot[idx];
        if (s >= 0) {
            kv->blk_to_slot[idx] = -1;
            kv->slots[s].occupied = false;
            kv->slots[s].dirty = false;
            kv->slots[s].pin_gen = 0u;
            kv->slots[s].direct_pin = 0u;
            mfkv_lru_remove(kv, s);
            mfkv_lru_push_back(kv, s, 0u);
        }
    }

    if (keep_blocks < kv->layer_valid_blocks[layer]) {
        kv->layer_valid_blocks[layer] = keep_blocks;
    }
}

void p36_mflashkv_truncate(p36_mflashkv *kv, uint32_t new_tokens) {
    if (!kv) return;
    for (uint32_t l = 0; l < kv->n_layers; l++) {
        p36_mflashkv_truncate_layer(kv, l, new_tokens);
    }
}

static bool mfkv_commit_rows_impl(p36_mflashkv *kv,
                                  uint32_t layer,
                                  uint32_t pos0,
                                  uint32_t n_tok,
                                  const uint8_t *stage_k,
                                  const uint8_t *stage_v,
                                  uint8_t *k_pool,
                                  uint8_t *v_pool,
                                  bool keep_pin) {
    if (!kv || layer >= kv->n_layers || !k_pool || !v_pool) return false;
    if (n_tok == 0u) return true;
    if (!stage_k || !stage_v) return false;

    const uint64_t end_tok = (uint64_t)pos0 + (uint64_t)n_tok;
    const uint64_t last_blk = (end_tok - 1ull) >> 2;
    if (last_blk >= (uint64_t)kv->max_blocks_per_layer) {
        return false;
    }

    if (!keep_pin) {
        kv->pin_gen++;
    }

    if (n_tok > 16u && kv->stats.evictions > 0u && !kv->initial_dirty_flushed) {
        /* First spill to NVMe: flush completed dirty prefill blocks already sitting in
         * Protected/Probation once so later decode evictions hit 100% clean slots instead
         * of stalling decode reads with random 4K writebacks. */
        kv->initial_dirty_flushed = true;
        for (uint32_t s_i = 0u; s_i < kv->pool_slots; s_i++) {
            p36_mfkv_slot *sl = &kv->slots[s_i];
            if (!sl->occupied || !sl->dirty) continue;
            if (sl->layer == layer && sl->block_id >= (pos0 >> 2)) continue;
            if (sl->block_id + 1u >= kv->layer_valid_blocks[sl->layer]) continue;
            if (!mfkv_queue_write_slot(kv, sl->layer, sl->block_id, s_i, k_pool, v_pool)) {
                return false;
            }
            sl->dirty = false;
        }
    }

    uint32_t done = 0u;
    while (done < n_tok) {
        const uint32_t cur_pos = pos0 + done;
        const uint32_t blk = cur_pos >> 2;
        const uint32_t lane0 = cur_pos & 3u;
        uint32_t take = P36_MFKV_BLK_TOKS - lane0;
        if (take > n_tok - done) {
            take = n_tok - done;
        }

        const size_t idx = mfkv_blk_index(kv, layer, blk);
        int32_t s = kv->blk_to_slot[idx];
        const bool was_resident = (s >= 0);
        const bool was_pinned = (was_resident && kv->slots[s].pin_gen == kv->pin_gen);
        if (s < 0) {
            s = mfkv_alloc_slot(kv, k_pool, v_pool, false);
            if (s < 0) return false;

            if (lane0 > 0u) {
                if (mfkv_is_on_disk(kv, layer, blk)) {
                    if (!mfkv_read_block_sync(kv, layer, blk, (uint32_t)s, k_pool, v_pool)) {
                        return false;
                    }
                } else {
                    memset(k_pool + (size_t)s * (size_t)kv->k_blk_bytes, 0, (size_t)lane0 * (size_t)kv->k_row_bytes);
                    memset(v_pool + (size_t)s * (size_t)kv->v_blk_bytes, 0, (size_t)lane0 * (size_t)kv->v_row_bytes);
                }
            }

            kv->slots[s].occupied = true;
            kv->slots[s].layer = layer;
            kv->slots[s].block_id = blk;
            kv->slots[s].dirty = true;
            kv->blk_to_slot[idx] = s;
        }

        if (was_resident && kv->slots[s].seg != 0u) {
            mfkv_lru_hit(kv, s);
        } else {
            mfkv_lru_insert_prob(kv, s);
        }
        if (keep_pin) {
            if (!was_pinned) {
                /* Unreferenced block (Case D): leave pin_gen=0 so it can be evicted freely. */
                kv->slots[s].pin_gen = 0u;
            }
        } else {
            kv->slots[s].pin_gen = kv->pin_gen;
        }

        uint8_t *dst_k = k_pool + (size_t)s * (size_t)kv->k_blk_bytes + (size_t)lane0 * (size_t)kv->k_row_bytes;
        uint8_t *dst_v = v_pool + (size_t)s * (size_t)kv->v_blk_bytes + (size_t)lane0 * (size_t)kv->v_row_bytes;
        memcpy(dst_k, stage_k + (size_t)done * (size_t)kv->k_row_bytes, (size_t)take * (size_t)kv->k_row_bytes);
        memcpy(dst_v, stage_v + (size_t)done * (size_t)kv->v_row_bytes, (size_t)take * (size_t)kv->v_row_bytes);
        kv->slots[s].dirty = true;

        if (blk + 1u > kv->layer_valid_blocks[layer]) {
            kv->layer_valid_blocks[layer] = blk + 1u;
        }

        if (lane0 + take == P36_MFKV_BLK_TOKS) {
            if (n_tok > 16u && kv->stats.evictions > 0u) {
                /* Once a long prefill has spilled to NVMe, write newly completed prefill
                 * blocks sequentially in the background so decode evictions hit clean slots
                 * instead of stalling decode reads with random writebacks. Sessions that fit
                 * in RAM (evictions == 0) still perform 0 SSD writes. */
                if (!mfkv_queue_write_slot(kv, layer, blk, (uint32_t)s, k_pool, v_pool)) {
                    return false;
                }
                kv->slots[s].dirty = false;
            }
            if (!keep_pin) {
                kv->slots[s].pin_gen = 0u;
            }
        }

        done += take;
    }

#if P36_MFKV_USE_URING
    if (kv->using_io_uring && kv->writes_unsubmitted > 0u) {
        mfkv_submit_writes(kv);
    }
#endif
    return !kv->io_error;
}

bool p36_mflashkv_commit_rows(p36_mflashkv *kv,
                              uint32_t layer,
                              uint32_t pos0,
                              uint32_t n_tok,
                              const uint8_t *stage_k,
                              const uint8_t *stage_v,
                              uint8_t *k_pool,
                              uint8_t *v_pool) {
    return mfkv_commit_rows_impl(kv, layer, pos0, n_tok, stage_k, stage_v, k_pool, v_pool, false);
}

bool p36_mflashkv_commit_rows_keep_pin(p36_mflashkv *kv,
                                       uint32_t layer,
                                       uint32_t pos0,
                                       uint32_t n_tok,
                                       const uint8_t *stage_k,
                                       const uint8_t *stage_v,
                                       uint8_t *k_pool,
                                       uint8_t *v_pool) {
    return mfkv_commit_rows_impl(kv, layer, pos0, n_tok, stage_k, stage_v, k_pool, v_pool, true);
}

uint32_t p36_mflashkv_reserve_direct_slots(p36_mflashkv *kv,
                                           uint32_t layer,
                                           uint32_t pos0,
                                           uint32_t n_tok,
                                           uint32_t *slots_out,
                                           uint32_t max_slots_out,
                                           uint8_t *k_pool,
                                           uint8_t *v_pool) {
    if (!kv || layer >= kv->n_layers || !slots_out || !k_pool || !v_pool || n_tok == 0u) {
        return 0u;
    }
    const uint32_t blk0 = pos0 >> 2;
    const uint64_t end_tok = (uint64_t)pos0 + (uint64_t)n_tok;
    const uint64_t last_blk64 = (end_tok - 1ull) >> 2;
    if (last_blk64 >= (uint64_t)kv->max_blocks_per_layer) {
        return 0u;
    }
    const uint32_t last_blk = (uint32_t)last_blk64;
    const uint32_t n_blk = last_blk - blk0 + 1u;
    if (n_blk > max_slots_out || n_blk > 8u) {
        return 0u;
    }

    mfkv_clear_direct_pins(kv);
    /* Release prior-layer pins before allocating direct slots (caller guarantees GPU is idle). */
    kv->pin_gen++;

    for (uint32_t i = 0u; i < n_blk; i++) {
        const uint32_t blk = blk0 + i;
        const size_t idx = mfkv_blk_index(kv, layer, blk);
        int32_t s = kv->blk_to_slot[idx];
        const bool starts_at_lane0 = (i > 0u) || ((pos0 & 3u) == 0u);
        const bool was_resident = (s >= 0);
        if (s < 0) {
            s = mfkv_alloc_slot(kv, k_pool, v_pool, true);
            if (s < 0) {
                mfkv_clear_direct_pins(kv);
                return 0u;
            }
            if (!starts_at_lane0) {
                if (mfkv_is_on_disk(kv, layer, blk)) {
                    if (!mfkv_read_block_sync(kv, layer, blk, (uint32_t)s, k_pool, v_pool)) {
                        mfkv_clear_direct_pins(kv);
                        return 0u;
                    }
                } else {
                    const uint32_t lane0 = pos0 & 3u;
                    memset(k_pool + (size_t)s * (size_t)kv->k_blk_bytes, 0,
                           (size_t)lane0 * (size_t)kv->k_row_bytes);
                    memset(v_pool + (size_t)s * (size_t)kv->v_blk_bytes, 0,
                           (size_t)lane0 * (size_t)kv->v_row_bytes);
                }
            } else {
                /* Brand-new or overwritten from lane 0: clear any stale on_disk bit. */
                mfkv_set_on_disk(kv, layer, blk, false);
            }
            kv->slots[s].occupied = true;
            kv->slots[s].layer = layer;
            kv->slots[s].block_id = blk;
            kv->blk_to_slot[idx] = s;
        }
        kv->slots[s].dirty = true;
        kv->slots[s].direct_pin = 1u;
        kv->slots[s].pin_gen = kv->pin_gen;
        kv->direct_slots[kv->n_direct_slots++] = (uint32_t)s;
        if (was_resident && kv->slots[s].seg != 0u) {
            mfkv_lru_hit(kv, s);
        } else {
            mfkv_lru_insert_prob(kv, s);
        }
        if (blk + 1u > kv->layer_valid_blocks[layer]) {
            kv->layer_valid_blocks[layer] = blk + 1u;
        }
        slots_out[i] = (uint32_t)s;
    }

#if P36_MFKV_USE_URING
    if (kv->using_io_uring && kv->writes_unsubmitted > 0u) {
        mfkv_submit_writes(kv);
    }
#endif
    return kv->io_error ? 0u : n_blk;
}

#if P36_MFKV_USE_URING
/* Double-buffered 2x128-page coalesced io_uring read launcher:
 * Merges up to 16 adjacent LBA-sorted 4 KiB pages (64 KiB) into a single NVMe
 * read SQE and submits an entire 128-page half in one io_uring_submit() syscall
 * while the other 128-page half keeps the NVMe queue continuously saturated. */
#define P36_MFKV_HALF_PAGES (P36_MFKV_DMA_READ_SLOTS / 2u)
#define P36_MFKV_MAX_COALESCE 16u

typedef struct {
    uint32_t miss_idx;
    uint16_t run_pages;
    uint16_t dma_page;
    uint8_t  half;
} p36_mfkv_read_op;

static bool mfkv_submit_read_half(p36_mflashkv *kv,
                                  uint8_t half,
                                  uint32_t read_cnt,
                                  uint32_t *next_miss,
                                  p36_mfkv_read_op *ops,
                                  uint32_t *half_ops_left,
                                  uint32_t initial_unsubmitted) {
    const uint32_t base_page = (uint32_t)half * P36_MFKV_HALF_PAGES;
    const uint32_t base_op = (uint32_t)half * P36_MFKV_HALF_PAGES;
    uint32_t page_cur = 0u;
    uint32_t op_cur = 0u;
    uint32_t unsubmitted = initial_unsubmitted;

    while (*next_miss < read_cnt && page_cur < P36_MFKV_HALF_PAGES) {
        const uint32_t m0 = *next_miss;
        const uint64_t off0 = kv->prep_miss_list[m0].disk_off;
        uint32_t run = 1u;
        const uint32_t max_run = P36_MFKV_HALF_PAGES - page_cur;
        const uint32_t cap = (max_run < P36_MFKV_MAX_COALESCE) ? max_run : P36_MFKV_MAX_COALESCE;
        while (run < cap && (m0 + run) < read_cnt &&
               kv->prep_miss_list[m0 + run].disk_off == off0 + (uint64_t)run * (uint64_t)kv->page_bytes) {
            run++;
        }

        const uint32_t dma_page = base_page + page_cur;
        const uint32_t op_id = base_op + op_cur;
        ops[op_id].miss_idx = m0;
        ops[op_id].run_pages = (uint16_t)run;
        ops[op_id].dma_page = (uint16_t)dma_page;
        ops[op_id].half = half;

        uint8_t *buf = mfkv_read_dma_ptr(kv, dma_page);
        const uint32_t io_bytes = run * kv->page_bytes;
        struct io_uring_sqe *sqe = io_uring_get_sqe(&kv->ring);
        if (!sqe) {
            while (unsubmitted > 0u) {
                int src_rc = io_uring_submit(&kv->ring);
                if (src_rc < 0) {
                    if (src_rc == -EINTR) continue;
                    kv->io_error = true;
                    break;
                }
                unsubmitted = ((uint32_t)src_rc >= unsubmitted) ? 0u : (unsubmitted - (uint32_t)src_rc);
                if (src_rc == 0) break;
            }
            sqe = io_uring_get_sqe(&kv->ring);
            if (!sqe) {
                kv->io_error = true;
                return false;
            }
        }
        if (kv->ring_bufs_registered) {
            io_uring_prep_read_fixed(sqe, kv->fd, buf, io_bytes, off0, 0);
        } else {
            io_uring_prep_read(sqe, kv->fd, buf, io_bytes, off0);
        }
        io_uring_sqe_set_data64(sqe, P36_MFKV_UD_READ | (uint64_t)op_id);

        *next_miss += run;
        page_cur += run;
        op_cur++;
        unsubmitted++;
    }

    *half_ops_left = op_cur;
    while (unsubmitted > 0u) {
        int rc = io_uring_submit(&kv->ring);
        if (rc < 0) {
            if (rc == -EINTR) continue;
            kv->io_error = true;
            return false;
        }
        unsubmitted = ((uint32_t)rc >= unsubmitted) ? 0u : (unsubmitted - (uint32_t)rc);
        if (rc == 0) break;
    }
    return true;
}
#endif

static bool mfkv_exec_reads(p36_mflashkv *kv,
                            uint32_t read_cnt,
                            uint8_t *k_pool,
                            uint8_t *v_pool,
                            bool is_prefill) {
    if (read_cnt == 0u) return true;

    mfkv_sort_misses(kv->prep_miss_list, kv->prep_miss_tmp, read_cnt);
    if (mfkv_any_write_collides(kv, kv->prep_miss_list, read_cnt)) {
        mfkv_drain_writes(kv);
    }

    const uint64_t t0 = mfkv_now_ns();

#if P36_MFKV_USE_URING
    if (kv->using_io_uring) {
        p36_mfkv_read_op ops[P36_MFKV_DMA_READ_SLOTS];
        uint32_t half_ops_left[2] = { 0u, 0u };
        uint32_t next_miss = 0u;
        uint32_t pages_done = 0u;
        const uint32_t pending_writes = kv->writes_unsubmitted;
        kv->writes_unsubmitted = 0u;

        if (!mfkv_submit_read_half(kv, 0u, read_cnt, &next_miss, ops, &half_ops_left[0], pending_writes)) {
            return false;
        }
        if (next_miss < read_cnt) {
            if (!mfkv_submit_read_half(kv, 1u, read_cnt, &next_miss, ops, &half_ops_left[1], 0u)) {
                return false;
            }
        }

        while (pages_done < read_cnt) {
            struct io_uring_cqe *cqe = NULL;
            int rc = io_uring_wait_cqe(&kv->ring, &cqe);
            if (rc < 0) {
                if (rc == -EINTR) continue;
                kv->io_error = true;
                return false;
            }

            do {
                const uint64_t ud = io_uring_cqe_get_data64(cqe);
                if ((ud & P36_MFKV_UD_READ) == 0ULL) {
                    mfkv_reap_write_cqe(kv, cqe);
                } else {
                    const int res = cqe->res;
                    const uint32_t op_id = (uint32_t)(ud & 0xFFFFFFFFu);
                    io_uring_cqe_seen(&kv->ring, cqe);
                    if (op_id >= P36_MFKV_DMA_READ_SLOTS) {
                        kv->io_error = true;
                        return false;
                    }
                    const p36_mfkv_read_op *op = &ops[op_id];
                    const uint32_t expect_bytes = (uint32_t)op->run_pages * kv->page_bytes;
                    if (res != (int)expect_bytes) {
                        kv->io_error = true;
                        return false;
                    }
                    const uint8_t *base_src = mfkv_read_dma_ptr(kv, op->dma_page);
                    for (uint32_t j = 0u; j < (uint32_t)op->run_pages; j++) {
                        const uint32_t slot = kv->prep_miss_list[op->miss_idx + j].slot;
                        const uint8_t *src = base_src + (size_t)j * (size_t)kv->page_bytes;
                        memcpy(k_pool + (size_t)slot * (size_t)kv->k_blk_bytes, src, kv->k_blk_bytes);
                        memcpy(v_pool + (size_t)slot * (size_t)kv->v_blk_bytes, src + kv->k_blk_bytes, kv->v_blk_bytes);
                    }
                    pages_done += op->run_pages;
                    if (half_ops_left[op->half] > 0u) {
                        half_ops_left[op->half]--;
                    }
                }
                cqe = NULL;
            } while (pages_done < read_cnt && io_uring_peek_cqe(&kv->ring, &cqe) == 0);

            for (uint8_t h = 0u; h < 2u; h++) {
                if (next_miss < read_cnt && half_ops_left[h] == 0u) {
                    if (!mfkv_submit_read_half(kv, h, read_cnt, &next_miss, ops, &half_ops_left[h], 0u)) {
                        return false;
                    }
                }
            }
        }
    } else
#endif
    {
        uint8_t *buf = mfkv_read_dma_ptr(kv, 0u);
        for (uint32_t i = 0u; i < read_cnt; i++) {
            if (!mfkv_pread_full(kv->fd, buf, kv->page_bytes, (off_t)kv->prep_miss_list[i].disk_off)) {
                kv->io_error = true;
                return false;
            }
            const uint32_t slot = kv->prep_miss_list[i].slot;
            memcpy(k_pool + (size_t)slot * (size_t)kv->k_blk_bytes, buf, kv->k_blk_bytes);
            memcpy(v_pool + (size_t)slot * (size_t)kv->v_blk_bytes, buf + kv->k_blk_bytes, kv->v_blk_bytes);
        }
    }

    const uint64_t dt_ns = mfkv_now_ns() - t0;
    kv->stats.read_ns += dt_ns;
    if (is_prefill) {
        kv->stats.pf_read_ns += dt_ns;
    } else {
        kv->stats.dec_read_ns += dt_ns;
    }
    kv->stats.disk_reads += read_cnt;
    kv->stats.read_bytes += (uint64_t)read_cnt * (uint64_t)kv->page_bytes;
    return true;
}

bool p36_mflashkv_prepare_batch(p36_mflashkv *kv,
                                uint32_t layer,
                                uint32_t pos0,
                                uint32_t n_tok,
                                const uint32_t *sel_blk,
                                uint32_t *slot_blk_out,
                                uint8_t *k_pool,
                                uint8_t *v_pool) {
    if (!kv || layer >= kv->n_layers || !slot_blk_out || !k_pool || !v_pool) return false;
    if (n_tok == 0u) return true;

    kv->pin_gen++;
    kv->stats.prepare_calls++;
    const bool is_prefill = (n_tok > 16u);

    /* Ultra-fast n_tok == 1 decode path: skips prep_seen_bits and Pass 5 completely.
     * Safe for pool_slots >= P36_MFKV_SLOT_STRIDE (513) because at most 513 blocks exist. */
    if (n_tok == 1u && kv->pool_slots >= P36_MFKV_SLOT_STRIDE) {
        const uint64_t n_valid = (uint64_t)pos0 + 1ull;
        const uint64_t n_full64 = n_valid >> 2;
        const uint32_t lim = (n_full64 < 512ull) ? (uint32_t)n_full64 : 512u;
        if (lim > 0u && !sel_blk) return false;

        const bool has_tail = ((n_valid & 3ull) != 0ull);
        if (has_tail && n_full64 >= (uint64_t)kv->max_blocks_per_layer) return false;

        const size_t layer_base = (size_t)layer * (size_t)kv->max_blocks_per_layer;
        int32_t *const b2s = kv->blk_to_slot + layer_base;
        uint32_t hits = 0u;
        uint32_t miss_cnt = 0u;

        for (uint32_t b = 0u; b < lim; b++) {
            const uint32_t blk = sel_blk[b];
            if (blk >= kv->max_blocks_per_layer) return false;
            const int32_t s = b2s[blk];
            if (s >= 0) {
                mfkv_lru_hit(kv, s);
                kv->slots[s].pin_gen = kv->pin_gen;
                slot_blk_out[b] = (uint32_t)s;
                hits++;
            } else {
                kv->prep_miss_list[miss_cnt].slot = b; /* temporarily store out_pos */
                kv->prep_miss_list[miss_cnt].block_id = blk;
                miss_cnt++;
            }
        }
        if (lim < 512u) {
            memset(slot_blk_out + lim, 0, (size_t)(512u - lim) * sizeof(uint32_t));
        }

        if (has_tail) {
            const uint32_t tail_blk = (uint32_t)n_full64;
            const int32_t s = b2s[tail_blk];
            if (s >= 0) {
                mfkv_lru_hit(kv, s);
                kv->slots[s].pin_gen = kv->pin_gen;
                slot_blk_out[512] = (uint32_t)s;
                hits++;
            } else {
                kv->prep_miss_list[miss_cnt].slot = 512u;
                kv->prep_miss_list[miss_cnt].block_id = tail_blk;
                miss_cnt++;
            }
        } else {
            slot_blk_out[512] = 0u;
        }

        const uint32_t lookups = hits + miss_cnt;
        kv->stats.block_lookups += lookups;
        kv->stats.block_hits += hits;
        kv->stats.block_misses += miss_cnt;
        kv->stats.dec_lookups += lookups;
        kv->stats.dec_hits += hits;
        kv->stats.dec_misses += miss_cnt;

        if (miss_cnt == 0u) {
            kv->stats.zero_miss_calls++;
            mfkv_clear_direct_pins(kv);
            return !kv->io_error;
        }

        uint32_t read_cnt = 0u;
        for (uint32_t i = 0u; i < miss_cnt; i++) {
            const uint32_t out_pos = kv->prep_miss_list[i].slot;
            const uint32_t blk = kv->prep_miss_list[i].block_id;
            int32_t s = b2s[blk];
            if (s >= 0) {
                /* Duplicate block_id in sel_blk: reuse already-allocated slot. */
                slot_blk_out[out_pos] = (uint32_t)s;
                continue;
            }
            s = mfkv_alloc_slot(kv, k_pool, v_pool, true);
            if (s < 0) return false;

            kv->slots[s].occupied = true;
            kv->slots[s].layer = layer;
            kv->slots[s].block_id = blk;
            kv->slots[s].dirty = false;
            kv->slots[s].pin_gen = kv->pin_gen;
            b2s[blk] = s;
            /* Decode misses have high temporal locality: promote directly to Protected
             * under SLRU so the small Probation tier doesn't evict them before token t+1. */
            mfkv_lru_hit(kv, s);
            slot_blk_out[out_pos] = (uint32_t)s;

            if (blk + 1u > kv->layer_valid_blocks[layer]) {
                kv->layer_valid_blocks[layer] = blk + 1u;
            }

            if (mfkv_is_on_disk(kv, layer, blk)) {
                kv->prep_miss_list[read_cnt].disk_off = mfkv_disk_off(kv, layer, blk);
                kv->prep_miss_list[read_cnt].slot = (uint32_t)s;
                kv->prep_miss_list[read_cnt].block_id = blk;
                read_cnt++;
            } else {
                memset(k_pool + (size_t)s * (size_t)kv->k_blk_bytes, 0, kv->k_blk_bytes);
                memset(v_pool + (size_t)s * (size_t)kv->v_blk_bytes, 0, kv->v_blk_bytes);
            }
        }

        if (!mfkv_exec_reads(kv, read_cnt, k_pool, v_pool, false)) {
            return false;
        }
        mfkv_clear_direct_pins(kv);
        return !kv->io_error;
    }

    /* General path (n_tok > 1 or small pool_slots < 513):
     * Pass 1: collect all unique block_ids needed across all n_tok tokens. */
    uint32_t uniq_cnt = 0u;
    bool overflow = false;

    for (uint32_t t = 0; t < n_tok && !overflow; t++) {
        const uint64_t n_valid = (uint64_t)pos0 + (uint64_t)t + 1ull;
        const uint64_t n_full64 = n_valid >> 2;
        const uint32_t lim = (n_full64 < 512ull) ? (uint32_t)n_full64 : 512u;
        if (lim > 0u && !sel_blk) {
            overflow = true;
            break;
        }
        const uint32_t *sel_row = sel_blk ? (sel_blk + (size_t)t * 512u) : NULL;

        for (uint32_t b = 0; b < lim; b++) {
            const uint32_t blk = sel_row[b];
            if (blk >= kv->max_blocks_per_layer) {
                overflow = true;
                break;
            }
            const uint8_t mask = (uint8_t)(1u << (blk & 7u));
            if ((kv->prep_seen_bits[blk >> 3] & mask) == 0u) {
                if (uniq_cnt >= kv->pool_slots) {
                    overflow = true;
                    break;
                }
                kv->prep_seen_bits[blk >> 3] |= mask;
                kv->prep_uniq_blks[uniq_cnt++] = blk;
            }
        }
        if (overflow) break;

        if ((n_valid & 3ull) != 0ull) {
            if (n_full64 >= (uint64_t)kv->max_blocks_per_layer) {
                overflow = true;
                break;
            }
            const uint32_t tail_blk = (uint32_t)n_full64;
            const uint8_t mask = (uint8_t)(1u << (tail_blk & 7u));
            if ((kv->prep_seen_bits[tail_blk >> 3] & mask) == 0u) {
                if (uniq_cnt >= kv->pool_slots) {
                    overflow = true;
                    break;
                }
                kv->prep_seen_bits[tail_blk >> 3] |= mask;
                kv->prep_uniq_blks[uniq_cnt++] = tail_blk;
            }
        }
    }

    for (uint32_t i = 0; i < uniq_cnt; i++) {
        const uint32_t blk = kv->prep_uniq_blks[i];
        kv->prep_seen_bits[blk >> 3] &= (uint8_t)(~(1u << (blk & 7u)));
    }

    if (overflow) {
        return false;
    }

    /* Pass 2: touch MRU and pin all unique blocks that are ALREADY resident. */
    uint32_t hits = 0u;
    uint32_t miss_cnt = 0u;

    for (uint32_t i = 0; i < uniq_cnt; i++) {
        const uint32_t blk = kv->prep_uniq_blks[i];
        const int32_t s = kv->blk_to_slot[mfkv_blk_index(kv, layer, blk)];
        if (s >= 0) {
            mfkv_lru_hit(kv, s);
            kv->slots[s].pin_gen = kv->pin_gen;
            hits++;
        } else {
            kv->prep_miss_list[miss_cnt++].block_id = blk;
        }
    }
    kv->stats.block_lookups += uniq_cnt;
    kv->stats.block_hits += hits;
    kv->stats.block_misses += miss_cnt;
    if (is_prefill) {
        kv->stats.pf_lookups += uniq_cnt;
        kv->stats.pf_hits += hits;
        kv->stats.pf_misses += miss_cnt;
    } else {
        kv->stats.dec_lookups += uniq_cnt;
        kv->stats.dec_hits += hits;
        kv->stats.dec_misses += miss_cnt;
    }

    if (miss_cnt == 0u) {
        kv->stats.zero_miss_calls++;
    } else {
        /* Pass 3: allocate unpinned LRU slots for misses, flushing dirty victims first. */
        uint32_t read_cnt = 0u;
        for (uint32_t i = 0; i < miss_cnt; i++) {
            const uint32_t blk = kv->prep_miss_list[i].block_id;
            const int32_t s = mfkv_alloc_slot(kv, k_pool, v_pool, !is_prefill);
            if (s < 0) return false;

            kv->slots[s].occupied = true;
            kv->slots[s].layer = layer;
            kv->slots[s].block_id = blk;
            kv->slots[s].dirty = false;
            kv->slots[s].pin_gen = kv->pin_gen;
            kv->blk_to_slot[mfkv_blk_index(kv, layer, blk)] = s;
            if (is_prefill) {
                mfkv_lru_insert_prob(kv, s);
            } else {
                mfkv_lru_hit(kv, s);
            }

            if (blk + 1u > kv->layer_valid_blocks[layer]) {
                kv->layer_valid_blocks[layer] = blk + 1u;
            }

            if (mfkv_is_on_disk(kv, layer, blk)) {
                kv->prep_miss_list[read_cnt].disk_off = mfkv_disk_off(kv, layer, blk);
                kv->prep_miss_list[read_cnt].slot = (uint32_t)s;
                kv->prep_miss_list[read_cnt].block_id = blk;
                read_cnt++;
            } else {
                memset(k_pool + (size_t)s * (size_t)kv->k_blk_bytes, 0, kv->k_blk_bytes);
                memset(v_pool + (size_t)s * (size_t)kv->v_blk_bytes, 0, kv->v_blk_bytes);
            }
        }

        /* Pass 4: sort misses by LBA, drain colliding writes only, and sliding-window read. */
        if (!mfkv_exec_reads(kv, read_cnt, k_pool, v_pool, is_prefill)) {
            return false;
        }
    }

    /* Pass 5: populate slot_blk_out[n_tok][513]. */
    for (uint32_t t = 0; t < n_tok; t++) {
        const uint64_t n_valid = (uint64_t)pos0 + (uint64_t)t + 1ull;
        const uint32_t n_full = (uint32_t)(n_valid >> 2);
        const uint32_t lim = (n_full < 512u) ? n_full : 512u;
        uint32_t *out_row = slot_blk_out + (size_t)t * P36_MFKV_SLOT_STRIDE;
        const uint32_t *sel_row = sel_blk ? (sel_blk + (size_t)t * 512u) : NULL;

        for (uint32_t b = 0; b < lim; b++) {
            const int32_t s = kv->blk_to_slot[mfkv_blk_index(kv, layer, sel_row[b])];
            out_row[b] = (uint32_t)s;
        }
        if (lim < 512u) {
            memset(out_row + lim, 0, (size_t)(512u - lim) * sizeof(uint32_t));
        }
        if ((n_valid & 3ull) != 0ull) {
            const int32_t s = kv->blk_to_slot[mfkv_blk_index(kv, layer, n_full)];
            out_row[512] = (uint32_t)s;
        } else {
            out_row[512] = 0u;
        }
    }

    mfkv_clear_direct_pins(kv);
    return !kv->io_error;
}

void p36_mflashkv_get_stats(const p36_mflashkv *kv, p36_mflashkv_stats *out) {
    if (!out) return;
    memset(out, 0, sizeof(*out));
    if (!kv) return;
    *out = kv->stats;
}

void p36_mflashkv_print_stats(const p36_mflashkv *kv, FILE *fp) {
    if (!kv || !fp) return;
    const p36_mflashkv_stats *st = &kv->stats;
    const double hit_pct = st->block_lookups ? (100.0 * (double)st->block_hits / (double)st->block_lookups) : 0.0;
    const double read_mb = (double)st->read_bytes / (1024.0 * 1024.0);
    const double write_mb = (double)st->write_bytes / (1024.0 * 1024.0);
    const double read_mbps = st->read_ns ? (read_mb / ((double)st->read_ns / 1e9)) : 0.0;
    const double write_mbps = st->write_ns ? (write_mb / ((double)st->write_ns / 1e9)) : 0.0;
    const double pf_hit_pct = st->pf_lookups ? (100.0 * (double)st->pf_hits / (double)st->pf_lookups) : 0.0;
    const double dec_hit_pct = st->dec_lookups ? (100.0 * (double)st->dec_hits / (double)st->dec_lookups) : 0.0;

    fprintf(fp,
            "mflashkv: policy=%s slots=%u page=%uB io_uring=%d o_direct=%d | "
            "lookups=%" PRIu64 " hits=%" PRIu64 " (%.1f%%) misses=%" PRIu64 " evictions=%" PRIu64 " | "
            "prepares=%" PRIu64 " zero_miss=%" PRIu64 " | "
            "reads=%" PRIu64 " (%.2f MiB, %.1f MiB/s) writes=%" PRIu64 " (%.2f MiB, %.1f MiB/s)\n"
            "  prefill: lookups=%" PRIu64 " hits=%" PRIu64 " (%.1f%%) misses=%" PRIu64 " read_ms=%.2f | "
            "decode: lookups=%" PRIu64 " hits=%" PRIu64 " (%.1f%%) misses=%" PRIu64 " read_ms=%.2f\n",
            kv->use_slru ? "slru" : "lru",
            kv->pool_slots, kv->page_bytes,
            st->using_io_uring ? 1 : 0, st->using_o_direct ? 1 : 0,
            st->block_lookups, st->block_hits, hit_pct, st->block_misses, st->evictions,
            st->prepare_calls, st->zero_miss_calls,
            st->disk_reads, read_mb, read_mbps,
            st->disk_writes, write_mb, write_mbps,
            st->pf_lookups, st->pf_hits, pf_hit_pct, st->pf_misses, (double)st->pf_read_ns / 1e6,
            st->dec_lookups, st->dec_hits, dec_hit_pct, st->dec_misses, (double)st->dec_read_ns / 1e6);
}

uint32_t p36_mflashkv_pool_slots(const p36_mflashkv *kv) {
    return kv ? kv->pool_slots : 0u;
}

uint32_t p36_mflashkv_page_bytes(const p36_mflashkv *kv) {
    return kv ? kv->page_bytes : 0u;
}
