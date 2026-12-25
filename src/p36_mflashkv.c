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

typedef struct {
    int32_t prev;
    int32_t next;
    uint32_t layer;
    uint32_t block_id;
    uint64_t pin_gen;
    bool occupied;
    bool dirty;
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

    p36_mfkv_slot *slots;
    int32_t lru_head;
    int32_t lru_tail;
    uint64_t pin_gen;

    int32_t *blk_to_slot;
    uint8_t *on_disk_bits;
    uint32_t layer_valid_blocks[P36_MFKV_MAX_LAYERS];

    /* Preallocated prepare_batch scratch (zero per-call heap allocations). */
    uint8_t *prep_seen_bits;
    uint32_t *prep_uniq_blks;
    p36_mfkv_miss *prep_miss_list;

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

static inline void mfkv_lru_remove(p36_mflashkv *kv, int32_t s) {
    p36_mfkv_slot *node = &kv->slots[s];
    if (node->prev >= 0) {
        kv->slots[node->prev].next = node->next;
    } else {
        kv->lru_head = node->next;
    }
    if (node->next >= 0) {
        kv->slots[node->next].prev = node->prev;
    } else {
        kv->lru_tail = node->prev;
    }
    node->prev = -1;
    node->next = -1;
}

static inline void mfkv_lru_push_front(p36_mflashkv *kv, int32_t s) {
    p36_mfkv_slot *node = &kv->slots[s];
    node->prev = -1;
    node->next = kv->lru_head;
    if (kv->lru_head >= 0) {
        kv->slots[kv->lru_head].prev = s;
    } else {
        kv->lru_tail = s;
    }
    kv->lru_head = s;
}

static inline void mfkv_lru_push_back(p36_mflashkv *kv, int32_t s) {
    p36_mfkv_slot *node = &kv->slots[s];
    node->next = -1;
    node->prev = kv->lru_tail;
    if (kv->lru_tail >= 0) {
        kv->slots[kv->lru_tail].next = s;
    } else {
        kv->lru_head = s;
    }
    kv->lru_tail = s;
}

static inline void mfkv_lru_touch(p36_mflashkv *kv, int32_t s) {
    if (s != kv->lru_head) {
        mfkv_lru_remove(kv, s);
        mfkv_lru_push_front(kv, s);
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
    }
    kv->lru_head = 0;
    kv->lru_tail = (int32_t)(kv->pool_slots - 1u);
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
    uint32_t wslot = (uint32_t)io_uring_cqe_get_data64(cqe);
    if (wslot < P36_MFKV_DMA_WRITE_SLOTS) {
        kv->write_free_stack[kv->write_free_top++] = wslot;
    }
    io_uring_cqe_seen(&kv->ring, cqe);
    if (kv->writes_in_flight > 0u) {
        kv->writes_in_flight--;
    }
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
        io_uring_sqe_set_data64(sqe, 0u);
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

static int32_t mfkv_alloc_slot(p36_mflashkv *kv, const uint8_t *k_pool, const uint8_t *v_pool) {
    int32_t s = kv->lru_tail;
    while (s >= 0 && kv->slots[s].pin_gen == kv->pin_gen) {
        s = kv->slots[s].prev;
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
    return s;
}

static int mfkv_cmp_miss(const void *a, const void *b) {
    const p36_mfkv_miss *ma = (const p36_mfkv_miss *)a;
    const p36_mfkv_miss *mb = (const p36_mfkv_miss *)b;
    if (ma->disk_off < mb->disk_off) return -1;
    if (ma->disk_off > mb->disk_off) return 1;
    return 0;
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
    kv->prep_seen_bits = (uint8_t *)calloc(seen_bytes, 1u);
    kv->prep_uniq_blks = (uint32_t *)malloc((size_t)kv->pool_slots * sizeof(uint32_t));
    kv->prep_miss_list = (p36_mfkv_miss *)malloc((size_t)kv->pool_slots * sizeof(p36_mfkv_miss));

    if (!kv->slots || !kv->blk_to_slot || !kv->on_disk_bits ||
        !kv->prep_seen_bits || !kv->prep_uniq_blks || !kv->prep_miss_list) {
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
    free(kv);
}

void p36_mflashkv_reset(p36_mflashkv *kv) {
    if (!kv) return;
    mfkv_drain_writes(kv);
    kv->io_error = false;
    kv->pin_gen = 0u;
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
            mfkv_lru_remove(kv, s);
            mfkv_lru_push_back(kv, s);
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

bool p36_mflashkv_commit_rows(p36_mflashkv *kv,
                              uint32_t layer,
                              uint32_t pos0,
                              uint32_t n_tok,
                              const uint8_t *stage_k,
                              const uint8_t *stage_v,
                              uint8_t *k_pool,
                              uint8_t *v_pool) {
    if (!kv || layer >= kv->n_layers || !k_pool || !v_pool) return false;
    if (n_tok == 0u) return true;
    if (!stage_k || !stage_v) return false;

    const uint64_t end_tok = (uint64_t)pos0 + (uint64_t)n_tok;
    const uint64_t last_blk = (end_tok - 1ull) >> 2;
    if (last_blk >= (uint64_t)kv->max_blocks_per_layer) {
        return false;
    }

    kv->pin_gen++;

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
        if (s < 0) {
            s = mfkv_alloc_slot(kv, k_pool, v_pool);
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

        mfkv_lru_touch(kv, s);
        kv->slots[s].pin_gen = kv->pin_gen;

        uint8_t *dst_k = k_pool + (size_t)s * (size_t)kv->k_blk_bytes + (size_t)lane0 * (size_t)kv->k_row_bytes;
        uint8_t *dst_v = v_pool + (size_t)s * (size_t)kv->v_blk_bytes + (size_t)lane0 * (size_t)kv->v_row_bytes;
        memcpy(dst_k, stage_k + (size_t)done * (size_t)kv->k_row_bytes, (size_t)take * (size_t)kv->k_row_bytes);
        memcpy(dst_v, stage_v + (size_t)done * (size_t)kv->v_row_bytes, (size_t)take * (size_t)kv->v_row_bytes);
        kv->slots[s].dirty = true;

        if (blk + 1u > kv->layer_valid_blocks[layer]) {
            kv->layer_valid_blocks[layer] = blk + 1u;
        }

        if (lane0 + take == P36_MFKV_BLK_TOKS) {
            /* Write-back (lazy write-on-eviction): keep completed blocks dirty in RAM and
             * flush to NVMe only if/when evicted by mfkv_alloc_slot(). That gives 0 SSD
             * writes whenever a session fits in the RAM LRU pool and avoids writing
             * rejected MTP draft blocks. Release pin so large prefills can evict older blocks. */
            kv->slots[s].pin_gen = 0u;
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

    /* Pass 1: collect all unique block_ids needed across all n_tok tokens. */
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
    uint32_t miss_cnt = 0u;
    uint32_t zero_fill_cnt = 0u;

    for (uint32_t i = 0; i < uniq_cnt; i++) {
        const uint32_t blk = kv->prep_uniq_blks[i];
        const int32_t s = kv->blk_to_slot[mfkv_blk_index(kv, layer, blk)];
        if (s >= 0) {
            mfkv_lru_touch(kv, s);
            kv->slots[s].pin_gen = kv->pin_gen;
            kv->stats.block_hits++;
        } else {
            kv->stats.block_misses++;
            kv->prep_miss_list[miss_cnt++].block_id = blk;
        }
    }
    kv->stats.block_lookups += uniq_cnt;

    if (miss_cnt == 0u) {
        kv->stats.zero_miss_calls++;
    } else {
        /* Pass 3: allocate unpinned LRU slots for misses, flushing dirty victims first. */
        uint32_t read_cnt = 0u;
        for (uint32_t i = 0; i < miss_cnt; i++) {
            const uint32_t blk = kv->prep_miss_list[i].block_id;
            const int32_t s = mfkv_alloc_slot(kv, k_pool, v_pool);
            if (s < 0) return false;

            kv->slots[s].occupied = true;
            kv->slots[s].layer = layer;
            kv->slots[s].block_id = blk;
            kv->slots[s].dirty = false;
            kv->slots[s].pin_gen = kv->pin_gen;
            kv->blk_to_slot[mfkv_blk_index(kv, layer, blk)] = s;
            mfkv_lru_touch(kv, s);

            if (mfkv_is_on_disk(kv, layer, blk)) {
                kv->prep_miss_list[read_cnt].disk_off = mfkv_disk_off(kv, layer, blk);
                kv->prep_miss_list[read_cnt].slot = (uint32_t)s;
                kv->prep_miss_list[read_cnt].block_id = blk;
                read_cnt++;
            } else {
                memset(k_pool + (size_t)s * (size_t)kv->k_blk_bytes, 0, kv->k_blk_bytes);
                memset(v_pool + (size_t)s * (size_t)kv->v_blk_bytes, 0, kv->v_blk_bytes);
                zero_fill_cnt++;
            }
        }
        (void)zero_fill_cnt;

        /* Pass 4: drain pending writes, sort misses by LBA, and batched-read from NVMe. */
        if (read_cnt > 0u) {
            mfkv_drain_writes(kv);
            if (read_cnt > 1u) {
                qsort(kv->prep_miss_list, read_cnt, sizeof(p36_mfkv_miss), mfkv_cmp_miss);
            }

            uint64_t t0 = mfkv_now_ns();
            uint32_t off_idx = 0u;
            while (off_idx < read_cnt) {
                uint32_t wave = read_cnt - off_idx;
                if (wave > P36_MFKV_DMA_READ_SLOTS) {
                    wave = P36_MFKV_DMA_READ_SLOTS;
                }
                const p36_mfkv_miss *m = &kv->prep_miss_list[off_idx];

#if P36_MFKV_USE_URING
                if (kv->using_io_uring) {
                    for (uint32_t i = 0; i < wave; i++) {
                        uint8_t *buf = mfkv_read_dma_ptr(kv, i);
                        struct io_uring_sqe *sqe = io_uring_get_sqe(&kv->ring);
                        if (!sqe) {
                            int src_rc = io_uring_submit(&kv->ring);
                            if (src_rc < 0 && src_rc != -EINTR) kv->io_error = true;
                            sqe = io_uring_get_sqe(&kv->ring);
                            if (!sqe) {
                                kv->io_error = true;
                                return false;
                            }
                        }
                        if (kv->ring_bufs_registered) {
                            io_uring_prep_read_fixed(sqe, kv->fd, buf, kv->page_bytes, m[i].disk_off, 0);
                        } else {
                            io_uring_prep_read(sqe, kv->fd, buf, kv->page_bytes, m[i].disk_off);
                        }
                        io_uring_sqe_set_data64(sqe, (uint64_t)i);
                    }

                    uint32_t to_submit = wave;
                    while (to_submit > 0u) {
                        int rc = io_uring_submit(&kv->ring);
                        if (rc < 0) {
                            if (rc == -EINTR) continue;
                            kv->io_error = true;
                            return false;
                        }
                        if ((uint32_t)rc >= to_submit) {
                            to_submit = 0u;
                        } else {
                            to_submit -= (uint32_t)rc;
                        }
                        if (rc == 0) break;
                    }

                    for (uint32_t done = 0; done < wave; done++) {
                        struct io_uring_cqe *cqe = NULL;
                        int rc;
                        do {
                            rc = io_uring_wait_cqe(&kv->ring, &cqe);
                        } while (rc == -EINTR);
                        if (rc < 0) {
                            kv->io_error = true;
                            return false;
                        }
                        const int res = cqe->res;
                        const uint32_t ridx = (uint32_t)io_uring_cqe_get_data64(cqe);
                        io_uring_cqe_seen(&kv->ring, cqe);
                        if (res != (int)kv->page_bytes || ridx >= wave) {
                            kv->io_error = true;
                            return false;
                        }
                        const uint8_t *src = mfkv_read_dma_ptr(kv, ridx);
                        const uint32_t slot = m[ridx].slot;
                        memcpy(k_pool + (size_t)slot * (size_t)kv->k_blk_bytes, src, kv->k_blk_bytes);
                        memcpy(v_pool + (size_t)slot * (size_t)kv->v_blk_bytes, src + kv->k_blk_bytes, kv->v_blk_bytes);
                    }
                } else
#endif
                {
                    uint8_t *buf = mfkv_read_dma_ptr(kv, 0u);
                    for (uint32_t i = 0; i < wave; i++) {
                        if (!mfkv_pread_full(kv->fd, buf, kv->page_bytes, (off_t)m[i].disk_off)) {
                            kv->io_error = true;
                            return false;
                        }
                        const uint32_t slot = m[i].slot;
                        memcpy(k_pool + (size_t)slot * (size_t)kv->k_blk_bytes, buf, kv->k_blk_bytes);
                        memcpy(v_pool + (size_t)slot * (size_t)kv->v_blk_bytes, buf + kv->k_blk_bytes, kv->v_blk_bytes);
                    }
                }

                off_idx += wave;
            }

            kv->stats.read_ns += mfkv_now_ns() - t0;
            kv->stats.disk_reads += read_cnt;
            kv->stats.read_bytes += (uint64_t)read_cnt * (uint64_t)kv->page_bytes;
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

    fprintf(fp,
            "mflashkv: slots=%u page=%uB io_uring=%d o_direct=%d | "
            "lookups=%" PRIu64 " hits=%" PRIu64 " (%.1f%%) misses=%" PRIu64 " evictions=%" PRIu64 " | "
            "prepares=%" PRIu64 " zero_miss=%" PRIu64 " | "
            "reads=%" PRIu64 " (%.2f MiB, %.1f MiB/s) writes=%" PRIu64 " (%.2f MiB, %.1f MiB/s)\n",
            kv->pool_slots, kv->page_bytes,
            st->using_io_uring ? 1 : 0, st->using_o_direct ? 1 : 0,
            st->block_lookups, st->block_hits, hit_pct, st->block_misses, st->evictions,
            st->prepare_calls, st->zero_miss_calls,
            st->disk_reads, read_mb, read_mbps,
            st->disk_writes, write_mb, write_mbps);
}

uint32_t p36_mflashkv_pool_slots(const p36_mflashkv *kv) {
    return kv ? kv->pool_slots : 0u;
}

uint32_t p36_mflashkv_page_bytes(const p36_mflashkv *kv) {
    return kv ? kv->page_bytes : 0u;
}
