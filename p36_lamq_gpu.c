/* LookAtMyQuant weights resident in Vulkan memory, plus the dispatch glue that
 * turns a container descriptor into codec kernels.
 *
 * The container ships two blobs per layer (the packed safetensors image with
 * the dense linears, hot expert slabs and signs, and the cold expert blob) plus
 * a global LUT pack and a bucketed LM head.  All of it is uploaded byte for
 * byte and stays resident: 2.33 GiB packed + 7.97 GiB cold.  Nothing here
 * decodes, transposes or widens a weight, so residency is exactly the on-disk
 * size and a shader reads the same bytes the host reference reads.
 *
 * Placement is explicit because both heaps are needed: the BC-250 reports a
 * 10.2 GiB device-local host-visible heap and a 5.1 GiB host-cached heap.  The
 * cold expert bank (read by every routed MoE row) takes the device-local heap;
 * the packed images, their aux blocks and the head pack take the host-cached
 * one, which leaves ~2.2 GiB of device-local room for activations and KV.
 */

#include "p36_lamq_gpu.h"

#include <errno.h>
#include <fcntl.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <time.h>
#include <unistd.h>

#include "p36_lamq_model.h"   /* the op tables say which steering tensors the graph binds */
#include "p36_lamq_ref.h"     /* E2M1/E4M3 tables are format constants, not weights */

static bool gpu_fail(char *err, size_t errlen, const char *fmt, ...) {
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(err, errlen, fmt, ap);
    va_end(ap);
    return false;
}

static uint32_t align16(uint64_t v) { return (uint32_t)((v + 15u) & ~15ull); }

static float bf16_bits_to_f32(uint32_t u) {
    u <<= 16;
    float f;
    memcpy(&f, &u, 4);
    return f;
}

static float f16_bits_to_f32(uint32_t h) {
    const uint32_t sign = (h & 0x8000u) << 16, e = (h >> 10) & 0x1Fu, m = h & 0x3FFu;
    uint32_t bits;
    if (e == 0u) {
        if (m == 0u) bits = sign;
        else {
            uint32_t ex = 113u, mm = m;
            while (!(mm & 0x400u)) { mm <<= 1; ex--; }
            bits = sign | (ex << 23) | ((mm & 0x3FFu) << 13);
        }
    } else if (e == 31u) bits = sign | 0x7F800000u | (m << 13);
    else bits = sign | ((e + 112u) << 23) | (m << 13);
    float f;
    memcpy(&f, &bits, 4);
    return f;
}

static p36_gpu_tensor *upload_image(const void *src, uint64_t bytes, int placement) {
    if (!bytes) return NULL;
    p36_gpu_tensor *t = p36_gpu_tensor_alloc_weights(bytes, placement);
    if (!t) return NULL;
    if (!p36_gpu_tensor_write(t, 0, src, bytes)) {
        p36_gpu_tensor_free(t);
        return NULL;
    }
    return t;
}

typedef struct {
    uint8_t *dst;
    const uint8_t *src;
    int fd;
    uint64_t file_off;
    uint64_t bytes;
    bool drop_src_pages;
} upload_chunk;

typedef struct {
    upload_chunk *chunks;
    uint32_t count;
    uint32_t cap;
    _Atomic uint32_t next;
    _Atomic int failed;
} upload_queue;

static bool upload_queue_push(upload_queue *q, uint8_t *dst, const uint8_t *src, int fd,
                              uint64_t bytes, bool drop_src_pages) {
    const uint64_t chunk_sz = 16ull << 20; /* 16 MiB, page-aligned */
    if (fd >= 0) {
        (void)posix_fadvise(fd, 0, (off_t)bytes, POSIX_FADV_SEQUENTIAL);
    } else if (drop_src_pages && bytes >= 4096u && (((uintptr_t)src & 4095u) == 0u)) {
        (void)madvise((void *)src, (size_t)bytes, MADV_SEQUENTIAL);
    }
    for (uint64_t off = 0; off < bytes; off += chunk_sz) {
        uint64_t n = (bytes - off > chunk_sz) ? chunk_sz : (bytes - off);
        if (q->count == q->cap) {
            uint32_t ncap = q->cap ? q->cap * 2u : 256u;
            upload_chunk *nc = realloc(q->chunks, (size_t)ncap * sizeof(*nc));
            if (!nc) return false;
            q->chunks = nc;
            q->cap = ncap;
        }
        q->chunks[q->count++] = (upload_chunk){
            .dst = dst + off,
            .src = src + off,
            .fd = fd,
            .file_off = off,
            .bytes = n,
            .drop_src_pages = drop_src_pages,
        };
    }
    return true;
}

static p36_gpu_tensor *upload_image_queued(upload_queue *q, const void *src, int fd,
                                           uint64_t bytes, int placement, bool drop_src_pages) {
    if (!bytes) return NULL;
    p36_gpu_tensor *t = p36_gpu_tensor_alloc_weights(bytes, placement);
    if (!t) return NULL;
    uint8_t *dst = p36_gpu_tensor_contents(t);
    if (!dst || !upload_queue_push(q, dst, (const uint8_t *)src, fd, bytes, drop_src_pages)) {
        p36_gpu_tensor_free(t);
        return NULL;
    }
    return t;
}

static void *upload_worker(void *arg) {
    upload_queue *q = arg;
    const size_t buf_cap = 2u << 20; /* 2 MiB cached staging buffer -> fast WC memcpy */
    uint8_t *buf = malloc(buf_cap);
    for (;;) {
        uint32_t idx = atomic_fetch_add_explicit(&q->next, 1u, memory_order_relaxed);
        if (idx >= q->count) break;
        const upload_chunk *c = &q->chunks[idx];
        if (c->fd >= 0 && buf) {
            uint64_t done = 0;
            bool ok = true;
            while (done < c->bytes) {
                size_t want = (c->bytes - done > buf_cap) ? buf_cap : (size_t)(c->bytes - done);
                ssize_t got = pread(c->fd, buf, want, (off_t)(c->file_off + done));
                if (got < 0 && errno == EINTR) continue;
                if (got <= 0) { ok = false; break; }
                memcpy(c->dst + done, buf, (size_t)got);
                done += (uint64_t)got;
            }
            if (!ok) {
                memcpy(c->dst + done, c->src + done, (size_t)(c->bytes - done));
            }
            if (c->drop_src_pages) {
                (void)posix_fadvise(c->fd, (off_t)c->file_off, (off_t)c->bytes,
                                    POSIX_FADV_DONTNEED);
            }
        } else {
            memcpy(c->dst, c->src, (size_t)c->bytes);
            if (c->drop_src_pages && (((uintptr_t)c->src & 4095u) == 0u)) {
                size_t drop = (size_t)(c->bytes & ~4095ull);
                if (drop) (void)madvise((void *)c->src, drop, MADV_DONTNEED);
            }
        }
    }
    free(buf);
    return NULL;
}

static void upload_queue_run(upload_queue *q) {
    if (!q->count) return;
    atomic_init(&q->next, 0u);
    atomic_init(&q->failed, 0);
    uint32_t n_threads = 16u;
    const char *env = getenv("P36_LAMQ_UPLOAD_THREADS");
    if (env && atoi(env) > 0) n_threads = (uint32_t)atoi(env);
    long ncpu = sysconf(_SC_NPROCESSORS_ONLN);
    if (ncpu > 0 && n_threads > (uint32_t)ncpu) n_threads = (uint32_t)ncpu;
    if (n_threads > q->count) n_threads = q->count;
    if (n_threads > 16u) n_threads = 16u;
    if (n_threads <= 1u) {
        upload_worker(q);
        return;
    }
    pthread_t th[16];
    uint32_t spawned = 0;
    for (uint32_t i = 0; i < n_threads - 1u; i++) {
        if (pthread_create(&th[spawned], NULL, upload_worker, q) == 0) spawned++;
    }
    upload_worker(q);
    for (uint32_t i = 0; i < spawned; i++) pthread_join(th[i], NULL);
}

uint64_t p36_lamq_gpu_dense_fp16_bytes(const p36_lamq *m) {
    const uint64_t per_expert =
        ((uint64_t)2 * m->moe_intermediate * m->hidden_size +      /* gu: 2I x H */
         (uint64_t)m->hidden_size * m->moe_intermediate) * 2;      /* dn: H x I, f16 */
    uint64_t total = 0;
    for (uint32_t i = 0; i < m->n_layers; i++) {
        const p36_lamq_layer *l = &m->layer[i];
        for (uint32_t j = 0; j < l->n_linears; j++) {
            const p36_lamq_linear *lin = &l->linear[j];
            total += (uint64_t)lin->m * lin->n * 2;
        }
        /* The counterfactual also has to hold every expert unpacked. */
        total += (uint64_t)P36_LAMQ_EXPERTS * per_expert;
    }
    return total;
}

static bool check_side(const p36_lamq_layer *l, const p36_lamq_side *s, const char *what,
                       char *err, size_t errlen) {
    uint64_t nbytes = s->buffer_id == 0 ? l->packed_bytes : l->cold_bytes;
    const char *buf = s->buffer_id == 0 ? "packed" : "cold";
    uint64_t codes = p36_lamq_code_bytes(s->fmt, s->rows, s->cols);
    if (!codes) return gpu_fail(err, errlen, "layer %d: %s unknown fmt %u", l->index, what, s->fmt);
    if ((uint64_t)s->codes + codes > nbytes)
        return gpu_fail(err, errlen, "layer %d: %s codes %u+%llu past %s (%llu)", l->index, what,
                        s->codes, (unsigned long long)codes, buf, (unsigned long long)nbytes);
    if ((uint64_t)s->scale + (uint64_t)s->rows * 2 > nbytes)
        return gpu_fail(err, errlen, "layer %d: %s scales past %s", l->index, what, buf);
    if ((uint64_t)s->s_in + s->cols > l->experts.signs_bytes ||
        (uint64_t)s->s_out + s->rows > l->experts.signs_bytes)
        return gpu_fail(err, errlen, "layer %d: %s signs past the sign block", l->index, what);
    /* The GEMV reads codes and scales as uint32 words. */
    return true;
}

static void build_experts(const p36_lamq_layer *l, p36_lamq_gpu_expert *out) {
    for (uint32_t id = 0; id < P36_LAMQ_EXPERTS; id++) {
        const p36_lamq_expert *e = &l->experts.expert[id];
        const p36_lamq_side *src[2] = { &e->gu, &e->dn };
        p36_lamq_gpu_side *dst[2] = { &out[id].gu, &out[id].dn };
        for (int s = 0; s < 2; s++) {
            dst[s]->codes = src[s]->codes;
            dst[s]->scale = src[s]->scale;
            dst[s]->s_in = src[s]->s_in;
            dst[s]->s_out = src[s]->s_out;
            dst[s]->rows = src[s]->rows;
            dst[s]->cols = src[s]->cols;
            dst[s]->fmt = src[s]->fmt;
            dst[s]->buffer_id = src[s]->buffer_id;
        }
    }
}

/* `arena_base` is where the f32 arena sits inside the aux block: the row scale
 * and LoRA factors are arena offsets on the host and aux offsets on the device. */
static void build_linears(const p36_lamq_layer *l, uint32_t arena_base,
                          p36_lamq_gpu_linear *out) {
    const uint8_t *arena = (const uint8_t *)l->arena;
    for (uint32_t j = 0; j < l->n_linears; j++) {
        const p36_lamq_linear *lin = &l->linear[j];
        p36_lamq_gpu_linear *o = &out[j];
        memset(o, 0, sizeof(*o));
        o->codes = (uint32_t)(lin->codes - l->packed);
        o->scales = lin->scales ? (uint32_t)(lin->scales - l->packed) : 0;
        o->s_in = lin->s_in ? (uint32_t)((const uint8_t *)lin->s_in - l->packed) : 0;
        o->s_out = lin->s_out ? (uint32_t)((const uint8_t *)lin->s_out - l->packed) : 0;
        o->row_scale = lin->row_scale
            ? arena_base + (uint32_t)((const uint8_t *)lin->row_scale - arena) : 0;
        o->lora_a = lin->lora_a
            ? arena_base + (uint32_t)((const uint8_t *)lin->lora_a - arena) : 0;
        o->lora_b = lin->lora_b
            ? arena_base + (uint32_t)((const uint8_t *)lin->lora_b - arena) : 0;
        o->m = lin->m;
        o->n = lin->n;
        o->fmt = lin->fmt;
        o->rank = lin->lora_rank;
        o->flags = (lin->has_row_scale ? P36_LAMQ_GPU_LINEAR_ROW_SCALE : 0u) |
                   (lin->has_lora ? P36_LAMQ_GPU_LINEAR_LORA : 0u) |
                   (lin->out_rot ? P36_LAMQ_GPU_LINEAR_OUT_ROT : 0u) |
                   (lin->s_in ? P36_LAMQ_GPU_LINEAR_IN_ROT : 0u);
        o->block_scales = lin->block_scales ? (uint32_t)(lin->block_scales - l->packed) : 0;
        o->s_blk = lin->s_blk ? (uint32_t)((const uint8_t *)lin->s_blk - l->packed) : 0;
        float outer = lin->outer ? *lin->outer : 1.0f;
        memcpy(&o->outer, &outer, 4);
    }
}

static bool build_layer(p36_lamq_gpu *g, p36_lamq_gpu_layer *gl, const p36_lamq_layer *l,
                        upload_queue *q, bool verbose, char *err, size_t errlen) {
    gl->n_linears = l->n_linears;
    gl->aux_signs = 0;
    gl->aux_arena = align16(l->experts.signs_bytes);
    gl->aux_experts = align16((uint64_t)gl->aux_arena + l->arena_floats * 4);
    gl->aux_linears = align16((uint64_t)gl->aux_experts +
                              (uint64_t)P36_LAMQ_EXPERTS * sizeof(p36_lamq_gpu_expert));
    gl->aux_bytes = (uint64_t)gl->aux_linears +
                    (uint64_t)l->n_linears * sizeof(p36_lamq_gpu_linear);

    gl->linear_host = calloc(l->n_linears ? l->n_linears : 1, sizeof(*gl->linear_host));
    gl->expert_host = calloc(P36_LAMQ_EXPERTS, sizeof(*gl->expert_host));
    if (!gl->linear_host || !gl->expert_host) return gpu_fail(err, errlen, "out of memory");
    build_linears(l, gl->aux_arena, gl->linear_host);
    build_experts(l, gl->expert_host);

    for (uint32_t id = 0; id < P36_LAMQ_EXPERTS; id++) {
        if (!check_side(l, &l->experts.expert[id].gu, "expert gu", err, errlen) ||
            !check_side(l, &l->experts.expert[id].dn, "expert dn", err, errlen))
            return false;
    }
    for (uint32_t j = 0; j < l->n_linears; j++) {
        const p36_lamq_linear *lin = &l->linear[j];
        uint64_t want = p36_lamq_code_bytes(lin->fmt, lin->m, lin->n);
        if (!want || (uint64_t)(lin->codes - l->packed) + want > l->packed_bytes)
            return gpu_fail(err, errlen, "layer %d: linear %s codes outside the image",
                            l->index, lin->sub);
    }

    uint8_t *aux = calloc((size_t)gl->aux_bytes, 1);
    if (!aux) return gpu_fail(err, errlen, "layer %d: out of memory for aux", l->index);
    memcpy(aux + gl->aux_signs, l->experts.signs, (size_t)l->experts.signs_bytes);
    memcpy(aux + gl->aux_arena, l->arena, (size_t)l->arena_floats * 4);
    memcpy(aux + gl->aux_experts, gl->expert_host,
           (size_t)P36_LAMQ_EXPERTS * sizeof(p36_lamq_gpu_expert));
    memcpy(aux + gl->aux_linears, gl->linear_host,
           (size_t)l->n_linears * sizeof(p36_lamq_gpu_linear));

    gl->packed = upload_image_queued(q, l->packed, l->packed_fd, l->packed_bytes,
                                     P36_GPU_PLACE_HOST, true);
    gl->packed_bytes = l->packed_bytes;
    gl->cold = upload_image_queued(q, l->cold, l->cold_fd, l->cold_bytes,
                                   P36_GPU_PLACE_DEVICE, true);
    gl->cold_bytes = l->cold_bytes;
    gl->aux = upload_image(aux, gl->aux_bytes, P36_GPU_PLACE_DEVICE);
    free(aux);
    if (!gl->packed || !gl->cold || !gl->aux)
        return gpu_fail(err, errlen, "layer %d: upload failed (packed %llu cold %llu aux %llu)",
                        l->index, (unsigned long long)gl->packed_bytes,
                        (unsigned long long)gl->cold_bytes, (unsigned long long)gl->aux_bytes);

    g->host_bytes += gl->packed_bytes;
    g->device_bytes += gl->cold_bytes + gl->aux_bytes;
    g->resident_bytes += gl->packed_bytes + gl->cold_bytes + gl->aux_bytes;
    if (verbose)
        printf("  L%02d packed %11llu host | cold %11llu device | aux %8llu device"
               " (signs %u, arena %llu B, experts %u, linears %u)\n",
               l->index, (unsigned long long)gl->packed_bytes,
               (unsigned long long)gl->cold_bytes, (unsigned long long)gl->aux_bytes,
               (unsigned)l->experts.signs_bytes, (unsigned long long)(l->arena_floats * 4),
               gl->aux_experts, gl->aux_linears);
    return true;
}

/* One steering tensor the graph binds, before it is laid out in the buffer. */
typedef struct {
    const p36_lamq_tensor *t;
    char *key;
    uint8_t f32;
} steer_pick;

/* Qwen4 RMSNorm weights apply as x * (1 + w): the reference model.py computes
 * `out * (1.0 + weight)` for these keys.  The container stores the raw w (the
 * indexer q_layernorm is stored down to -1.0, which 1 + w would zero), and the
 * GGUF path folded the +1 in at convert time.  Gated linear_attn.norm is plain
 * w (reference qwen4_rms_norm_gated), so it is deliberately not listed. */
static bool norm_is_one_plus(const char *key) {
    static const char *const suffix[] = {
        ".hc_norm.weight", ".ple.norm_key.weight", ".ple.norm_query.weight",
        ".ple.norm_conv.weight", ".self_attn.q_norm.weight", ".self_attn.k_norm.weight",
        ".self_attn.indexer.q_layernorm.weight", ".self_attn.indexer.k_layernorm.weight",
    };
    const size_t klen = strlen(key);
    for (size_t i = 0; i < sizeof(suffix) / sizeof(suffix[0]); i++) {
        const size_t slen = strlen(suffix[i]);
        if (klen >= slen && strcmp(key + klen - slen, suffix[i]) == 0) return true;
    }
    return false;
}

static bool steer_add(const p36_lamq *m, const p36_lamq_op *op, uint32_t layer,
                      steer_pick *picks, uint32_t *n_picks, uint32_t cap,
                      char *err, size_t errlen) {
    if (op->from != P36_LAMQ_FROM_STEER_F32 && op->from != P36_LAMQ_FROM_STEER_BF16) return true;
    char key[512];
    p36_lamq_op_key(op, layer, key, sizeof(key));
    const p36_lamq_tensor *t = p36_lamq_steering_find(m, key);
    if (!t) return gpu_fail(err, errlen, "L%02u %s: steering %s missing", layer, op->op, key);
    const bool want_f32 = op->from == P36_LAMQ_FROM_STEER_F32;
    /* The +1 is folded into the f32 copy, so a norm bound as raw bf16 would
     * silently skip it. Refuse rather than run with the wrong convention. */
    if (norm_is_one_plus(key) && !want_f32)
        return gpu_fail(err, errlen, "L%02u %s: 1+w norm %s is bound as bf16", layer, op->op, key);
    for (uint32_t i = 0; i < *n_picks; i++) {
        if (picks[i].t != t) continue;
        /* Same tensor read both ways: the widened copy serves both. */
        if (want_f32) picks[i].f32 = 1;
        return true;
    }
    if (*n_picks == cap) return gpu_fail(err, errlen, "more steering tensors than the pack holds");
    char *copy = strdup(key);
    if (!copy) return gpu_fail(err, errlen, "out of memory for a steering key");
    picks[*n_picks].t = t;
    picks[*n_picks].key = copy;
    picks[*n_picks].f32 = want_f32;
    (*n_picks)++;
    return true;
}

/* Uploads every steering tensor the bind table names, widening the ones the
 * graph reads as f32.  294 of them are 2-byte in the pack, so a reinterpret
 * would feed the loop half-floats; widening them once costs 83 MiB. */
static bool upload_steering(p36_lamq_gpu *g, uint64_t *bytes, char *err, size_t errlen) {
    const p36_lamq *m = g->m;
    const uint32_t cap = m->n_steering_tensors;
    steer_pick *picks = calloc(cap ? cap : 1, sizeof(*picks));
    if (!picks) return gpu_fail(err, errlen, "out of memory for the steering table");
    uint32_t n = 0;
    for (uint32_t il = 0; il < m->n_layers; il++) {
        uint32_t n_ops = 0;
        const p36_lamq_op *ops = p36_lamq_layer_ops(m, il, &n_ops);
        for (uint32_t i = 0; i < n_ops; i++)
            if (!steer_add(m, &ops[i], il, picks, &n, cap, err, errlen)) goto fail;
    }
    uint32_t n_glob = 0;
    const p36_lamq_op *glob = p36_lamq_global_ops(&n_glob);
    for (uint32_t i = 0; i < n_glob; i++)
        if (!steer_add(m, &glob[i], 0, picks, &n, cap, err, errlen)) goto fail;

    uint64_t total = 0;
    for (uint32_t i = 0; i < n; i++) {
        const p36_lamq_tensor *t = picks[i].t;
        const uint32_t esz = p36_lamq_dtype_size(t->dtype);
        if (!esz) {
            gpu_fail(err, errlen, "%s: unknown dtype", picks[i].key);
            goto fail;
        }
        if (picks[i].f32 && t->dtype != P36_LAMQ_DT_F32 &&
            t->dtype != P36_LAMQ_DT_BF16 && t->dtype != P36_LAMQ_DT_F16) {
            gpu_fail(err, errlen, "%s: %s cannot be widened to f32", picks[i].key,
                     p36_lamq_dtype_name(t->dtype));
            goto fail;
        }
        if (t->nbytes % esz) {
            gpu_fail(err, errlen, "%s: %llu bytes is not a whole number of %s", picks[i].key,
                     (unsigned long long)t->nbytes, p36_lamq_dtype_name(t->dtype));
            goto fail;
        }
        total = align16(total + (picks[i].f32 ? (t->nbytes / esz) * 4u : t->nbytes));
    }

    g->steer_host = calloc(n ? n : 1, sizeof(*g->steer_host));
    if (!g->steer_host) {
        gpu_fail(err, errlen, "out of memory for the steering table");
        goto fail;
    }
    g->steer = p36_gpu_tensor_alloc_weights(total ? total : 16u, P36_GPU_PLACE_DEVICE);
    g->steer_map = calloc(total ? total : 1u, 1);
    if (!g->steer || !g->steer_map) {
        gpu_fail(err, errlen, "steering upload of %llu bytes failed",
                 (unsigned long long)total);
        goto fail;
    }

    uint64_t off = 0;
    float *wide = NULL;
    uint32_t widest = 0;
    for (uint32_t i = 0; i < n; i++) {
        const p36_lamq_tensor *t = picks[i].t;
        const uint32_t esz = p36_lamq_dtype_size(t->dtype);
        const uint32_t elems = (uint32_t)(t->nbytes / esz);
        const bool plus_one = norm_is_one_plus(picks[i].key);
        /* An f32 norm still takes the widen path so the +1 lands in the copy. */
        const bool widen = picks[i].f32 && (t->dtype != P36_LAMQ_DT_F32 || plus_one);
        if (widen && elems > widest) {
            float *grown = realloc(wide, (size_t)elems * sizeof(float));
            if (!grown) {
                gpu_fail(err, errlen, "out of memory widening %s", picks[i].key);
                goto fail_wide;
            }
            wide = grown;
            widest = elems;
        }
        const void *src = t->data;
        uint64_t bytes = t->nbytes;
        if (widen) {
            if (t->dtype == P36_LAMQ_DT_F32) {
                memcpy(wide, t->data, (size_t)elems * sizeof(float));
            } else {
                const uint16_t *h = (const uint16_t *)t->data;
                for (uint32_t j = 0; j < elems; j++)
                    wide[j] = t->dtype == P36_LAMQ_DT_BF16 ? bf16_bits_to_f32(h[j])
                                                           : f16_bits_to_f32(h[j]);
            }
            if (plus_one)
                for (uint32_t j = 0; j < elems; j++) wide[j] += 1.0f;
            src = wide;
            bytes = (uint64_t)elems * 4u;
        }
        memcpy(g->steer_map + off, src, (size_t)bytes);
        if (!p36_gpu_tensor_write(g->steer, off, src, bytes)) {
            gpu_fail(err, errlen, "%s: write of %llu bytes at %llu failed", picks[i].key,
                     (unsigned long long)bytes, (unsigned long long)off);
            goto fail_wide;
        }
        g->steer_host[i].key = picks[i].key;   /* ownership moves here */
        picks[i].key = NULL;
        g->steer_host[i].offset = off;
        g->steer_host[i].bytes = bytes;
        g->steer_host[i].elems = elems;
        g->steer_host[i].src_dtype = t->dtype;
        g->steer_host[i].f32 = widen;
        g->n_steer_widened += widen ? 1u : 0u;
        off = align16(off + bytes);
    }
    free(wide);
    free(picks);
    g->n_steer = n;
    g->steer_bytes = total;
    *bytes = total;
    return true;

fail_wide:
    free(wide);
fail:
    for (uint32_t i = 0; i < n; i++) free(picks[i].key);
    free(picks);
    return false;
}

/* Inverts the head pack's row map: bucket-local row -> vocab id.  The head GEMV
 * writes straight into a vocab-ordered logits buffer with this, so an argmax
 * needs no gather pass.  The row map is only vocab -> (bucket, local), which is
 * why the inverse has to be built by walking it. */
static bool build_head_l2v(p36_lamq_gpu *g, char *err, size_t errlen) {
    const p36_lamq_rows *r = &g->m->head;
    if (!r->m || !r->n_buckets) return gpu_fail(err, errlen, "head pack has no rows");
    uint32_t *l2v = calloc(r->m, sizeof(uint32_t));
    if (!l2v) return gpu_fail(err, errlen, "out of memory for the head scatter table");
    uint32_t base = 0;
    for (uint32_t b = 0; b < r->n_buckets; b++) {
        g->head_l2v_base[b] = base;
        base += r->bucket[b].rows;
    }
    if (base != r->m) {
        free(l2v);
        return gpu_fail(err, errlen, "head buckets hold %u rows, row map has %u", base, r->m);
    }
    for (uint32_t row = 0; row < r->m; row++) {
        uint32_t b = 0, local = 0;
        if (!p36_lamq_rows_locate(r, row, &b, &local)) {
            free(l2v);
            return gpu_fail(err, errlen, "head row %u does not resolve", row);
        }
        l2v[g->head_l2v_base[b] + local] = row;
    }
    g->head_l2v_bytes = (uint64_t)r->m * 4u;
    g->head_l2v = upload_image(l2v, g->head_l2v_bytes, P36_GPU_PLACE_DEVICE);
    if (!g->head_l2v) {
        free(l2v);
        return gpu_fail(err, errlen, "head scatter table upload failed");
    }
    g->head_l2v_host = l2v;   /* ownership moves here */
    return true;
}

bool p36_lamq_gpu_upload(p36_lamq_gpu **out, const p36_lamq *m, uint32_t max_layers,
                         bool verbose, char *err, size_t errlen) {
    *out = NULL;

    uint64_t device_size = 0, host_size = 0;
    if (!p36_gpu_heap_info(&device_size, &host_size))
        return gpu_fail(err, errlen, "no Vulkan memory heaps reported");

    p36_lamq_gpu *g = calloc(1, sizeof(*g));
    if (!g) return gpu_fail(err, errlen, "out of memory");
    g->m = m;

    upload_queue q = {0};
    uint32_t n = max_layers && max_layers < m->n_layers ? max_layers : m->n_layers;
    for (uint32_t i = 0; i < n; i++) {
        if (!build_layer(g, &g->layer[i], &m->layer[i], &q, verbose, err, errlen)) {
            free(q.chunks);
            p36_lamq_gpu_free(g);
            return false;
        }
        g->n_layers = i + 1;
        /* Fail before the driver does: both heaps are shared with activations. */
        if (g->device_bytes > device_size || g->host_bytes > host_size) {
            uint64_t dev = g->device_bytes, host = g->host_bytes;
            free(q.chunks);
            p36_lamq_gpu_free(g);
            return gpu_fail(err, errlen, "resident set does not fit after layer %u: "
                            "device %llu/%llu host %llu/%llu", i,
                            (unsigned long long)dev, (unsigned long long)device_size,
                            (unsigned long long)host, (unsigned long long)host_size);
        }
    }

    /* Code tables for nvfp4r: 16 E2M1 values then 256 E4M3, as the reference
     * defines them.  They are format constants, so they ride with the weights
     * instead of being rebuilt per kernel. */
    float tables[16 + 256];
    memcpy(tables, p36_lamq_ref_e2m1, sizeof(p36_lamq_ref_e2m1));
    memcpy(tables + 16, p36_lamq_ref_e4m3, sizeof(p36_lamq_ref_e4m3));
    g->nv_bytes = sizeof(tables);
    g->nv_tables = upload_image(tables, g->nv_bytes, P36_GPU_PLACE_DEVICE);
    g->luts = upload_image(m->luts, m->lut_bytes, P36_GPU_PLACE_DEVICE);
    g->lut_bytes = m->lut_bytes;
    g->head = upload_image_queued(&q, m->head.file, m->head.file_fd, m->head.file_bytes,
                                  P36_GPU_PLACE_HOST, true);
    g->head_bytes = m->head.file_bytes;
    if (!g->luts || !g->head || !g->nv_tables) {
        free(q.chunks);
        p36_lamq_gpu_free(g);
        return gpu_fail(err, errlen, "LUT/table/head upload failed");
    }
    struct timespec ts0, ts1;
    clock_gettime(CLOCK_MONOTONIC, &ts0);
    upload_queue_run(&q);
    clock_gettime(CLOCK_MONOTONIC, &ts1);
    if (getenv("P36_LAMQ_LOAD_TIMING")) {
        double copy_ms = ((double)(ts1.tv_sec - ts0.tv_sec) * 1e3) +
                         ((double)(ts1.tv_nsec - ts0.tv_nsec) / 1e6);
        fprintf(stderr, "lamq_upload: parallel copy %.0f ms (%u chunks)\n", copy_ms, q.count);
    }
    free(q.chunks);
    g->device_bytes += g->lut_bytes + g->nv_bytes;
    g->host_bytes += g->head_bytes;
    g->resident_bytes += g->lut_bytes + g->nv_bytes + g->head_bytes;
    g->head_row_to_bucket = (uint32_t)(m->head.row_to_bucket - m->head.file);
    g->head_row_to_local = (uint32_t)((const uint8_t *)m->head.row_to_local - m->head.file);

    if (verbose)
        printf("  luts %llu device | nv tables %llu device | head %llu host"
               " (row_to_bucket @%u, row_to_local @%u)\n",
               (unsigned long long)g->lut_bytes, (unsigned long long)g->nv_bytes,
               (unsigned long long)g->head_bytes, g->head_row_to_bucket, g->head_row_to_local);

    /* The non-quantized half of the graph: norms, routers, GDN parameters and
     * the inject gates.  Widened where the graph reads f32. */
    uint64_t steer_bytes = 0;
    if (!upload_steering(g, &steer_bytes, err, errlen) ||
        !build_head_l2v(g, err, errlen)) {
        p36_lamq_gpu_free(g);
        return false;
    }
    g->device_bytes += steer_bytes + g->head_l2v_bytes;
    g->resident_bytes += steer_bytes + g->head_l2v_bytes;
    if (verbose)
        printf("  steer %u tensors %llu device (%u widened from 2-byte) | head scatter %llu device\n",
               g->n_steer, (unsigned long long)steer_bytes, g->n_steer_widened,
               (unsigned long long)g->head_l2v_bytes);

    if (g->device_bytes > device_size || g->host_bytes > host_size) {
        uint64_t dev = g->device_bytes, host = g->host_bytes;
        p36_lamq_gpu_free(g);
        return gpu_fail(err, errlen, "resident set does not fit: device %llu/%llu host %llu/%llu",
                        (unsigned long long)dev, (unsigned long long)device_size,
                        (unsigned long long)host, (unsigned long long)host_size);
    }
    *out = g;
    return true;
}

void p36_lamq_gpu_free(p36_lamq_gpu *g) {
    if (!g) return;
    for (uint32_t i = 0; i < P36_LAMQ_MAX_LAYERS; i++) {
        free(g->layer[i].linear_host);
        free(g->layer[i].expert_host);
        p36_gpu_tensor_free(g->layer[i].packed);
        p36_gpu_tensor_free(g->layer[i].cold);
        p36_gpu_tensor_free(g->layer[i].aux);
    }
    for (uint32_t i = 0; i < g->n_steer; i++) free(g->steer_host[i].key);
    free(g->steer_host);
    free(g->steer_map);
    free(g->head_l2v_host);
    p36_gpu_tensor_free(g->steer);
    p36_gpu_tensor_free(g->head_l2v);
    p36_gpu_tensor_free(g->luts);
    p36_gpu_tensor_free(g->nv_tables);
    p36_gpu_tensor_free(g->head);
    free(g);
}

const void *p36_lamq_gpu_steer_map(const p36_lamq_gpu *g, uint64_t *bytes) {
    if (bytes) *bytes = g ? g->steer_bytes : 0;
    return g ? g->steer_map : NULL;
}

const p36_lamq_gpu_steer *p36_lamq_gpu_steer_find(const p36_lamq_gpu *g, const char *key) {
    if (!g || !key) return NULL;
    for (uint32_t i = 0; i < g->n_steer; i++)
        if (!strcmp(g->steer_host[i].key, key)) return &g->steer_host[i];
    return NULL;
}

int p36_lamq_gpu_find_linear(const p36_lamq_gpu *g, uint32_t layer, const char *sub) {
    if (layer >= g->n_layers) return -1;
    const p36_lamq_layer *l = &g->m->layer[layer];
    for (uint32_t j = 0; j < l->n_linears; j++)
        if (!strcmp(l->linear[j].sub, sub)) return (int)j;
    return -1;
}

/* Rotation scratch for one op: [xr (n) | yr (m)] floats, freed by the caller. */
static bool lamq_scratch(uint32_t n, uint32_t m, p36_gpu_tensor **root,
                         p36_gpu_tensor **xr, p36_gpu_tensor **yr) {
    *root = p36_gpu_tensor_alloc_scratch(((uint64_t)n + m + 8) * 4);
    if (!*root) return false;
    *xr = p36_gpu_tensor_view(*root, 0, (uint64_t)n * 4);
    *yr = p36_gpu_tensor_view(*root, (uint64_t)n * 4, (uint64_t)m * 4);
    return *xr && *yr;
}

int p36_lamq_gpu_apply_linear(const p36_lamq_gpu *g, uint32_t layer, uint32_t idx,
                              const p36_gpu_tensor *x, p36_gpu_tensor *y) {
    if (layer >= g->n_layers) return 0;
    const p36_lamq_gpu_layer *gl = &g->layer[layer];
    if (idx >= gl->n_linears) return 0;
    const p36_lamq_gpu_linear *w = &gl->linear_host[idx];
    const uint32_t n = w->n, m = w->m;
    const uint32_t k = p36_lamq_fmt_bits(w->fmt);
    const bool nv = w->fmt == P36_LAMQ_FMT_NVFP4R;
    const bool trellis = w->fmt <= P36_LAMQ_FMT_RTR4;
    if (w->fmt == P36_LAMQ_FMT_FP16) return 0; /* only the head's dense bucket */

    p36_gpu_tensor *root = NULL, *xr = NULL, *yr = NULL;
    if (!lamq_scratch(n, m, &root, &xr, &yr)) {
        p36_gpu_tensor_free(root);
        return 0;
    }
    int ok = 1;
    if (nv) {
        /* nvfp4r rotates the input with the block-16 Hadamard and has no output
         * rotation; the row scale still applies (both nvfp4r linears carry one). */
        ok = p36_gpu_lamq_rotate(x, gl->packed, w->s_blk, xr, n, 1,
                                 P36_GPU_LAMQ_ROT_BLOCK16);
        if (ok) {
            p36_gpu_lamq_nvfp4_req req = {
                .x = xr, .y = y, .packed = gl->packed, .tables = g->nv_tables,
                .row_scale = gl->aux, .codes_off = w->codes,
                .block_scales_off = w->block_scales, .row_scale_off = w->row_scale,
                .m = m, .n = n,
                .has_row_scale = (w->flags & P36_LAMQ_GPU_LINEAR_ROW_SCALE) != 0,
            };
            memcpy(&req.outer, &w->outer, 4);
            ok = p36_gpu_lamq_nvfp4_gemv(&req);
        }
    } else {
        if (w->flags & P36_LAMQ_GPU_LINEAR_IN_ROT)
            ok = p36_gpu_lamq_rotate(x, gl->packed, w->s_in, xr, n, 1, P36_GPU_LAMQ_ROT_IN);
        else
            ok = p36_gpu_tensor_copy(xr, 0, x, 0, (uint64_t)n * 4);
        if (ok) {
            p36_gpu_lamq_gemv_req req = {
                .x = xr, .y = y, .packed = gl->packed, .cold = gl->cold, .luts = g->luts,
                .row_scale = gl->aux, .codes_off = w->codes, .scale_off = w->scales,
                .row_scale_off = w->row_scale, .lut_off = 0, .m = m, .n = n, .k = k,
                .trellis = trellis, .buffer_id = 0,
                .has_row_scale = (w->flags & P36_LAMQ_GPU_LINEAR_ROW_SCALE) != 0,
            };
            req.lut_off = g->m->lut_offset[w->fmt] * 4u;
            ok = p36_gpu_lamq_gemv(&req);
        }
    }
    if (ok && (w->flags & P36_LAMQ_GPU_LINEAR_LORA)) {
        ok = p36_gpu_lamq_lora(x, gl->aux, y, m, n, w->rank, w->lora_a, w->lora_b);
    }
    p36_gpu_tensor_free(xr);
    p36_gpu_tensor_free(yr);
    p36_gpu_tensor_free(root);
    return ok;
}

int p36_lamq_gpu_apply_expert(const p36_lamq_gpu *g, uint32_t layer, uint32_t expert_id,
                              uint32_t side, const p36_gpu_tensor *x, p36_gpu_tensor *y) {
    if (layer >= g->n_layers || expert_id >= P36_LAMQ_EXPERTS || side > 1) return 0;
    const p36_lamq_gpu_layer *gl = &g->layer[layer];
    const p36_lamq_gpu_side *s = side == 0 ? &gl->expert_host[expert_id].gu
                                           : &gl->expert_host[expert_id].dn;
    /* Expert sides are only trellis/LM formats in this container; an nvfp4r
     * expert would need block scales the flat descriptor does not carry. */
    if (s->fmt == P36_LAMQ_FMT_NVFP4R || s->fmt == P36_LAMQ_FMT_FP16) return 0;
    const uint32_t n = s->cols, m = s->rows;

    p36_gpu_tensor *root = NULL, *xr = NULL, *yr = NULL;
    if (!lamq_scratch(n, m, &root, &xr, &yr)) {
        p36_gpu_tensor_free(root);
        return 0;
    }
    int ok = p36_gpu_lamq_rotate(x, gl->aux, s->s_in, xr, n, 1, P36_GPU_LAMQ_ROT_IN);
    if (ok) {
        p36_gpu_lamq_gemv_req req = {
            .x = xr, .y = yr, .packed = gl->packed, .cold = gl->cold, .luts = g->luts,
            .row_scale = gl->aux, .codes_off = s->codes, .scale_off = s->scale,
            .row_scale_off = 0, .lut_off = (uint64_t)g->m->lut_offset[s->fmt] * 4u,
            .m = m, .n = n, .k = p36_lamq_fmt_bits(s->fmt),
            .trellis = s->fmt <= P36_LAMQ_FMT_RTR4, .buffer_id = s->buffer_id,
            .has_row_scale = 0,
        };
        ok = p36_gpu_lamq_gemv(&req);
    }
    if (ok) ok = p36_gpu_lamq_rotate(yr, gl->aux, s->s_out, y, m, 1, P36_GPU_LAMQ_ROT_OUT);
    p36_gpu_tensor_free(xr);
    p36_gpu_tensor_free(yr);
    p36_gpu_tensor_free(root);
    return ok;
}

int p36_lamq_gpu_apply_experts_batch(const p36_lamq_gpu *g, uint32_t layer,
                                     const uint32_t *expert_ids, uint32_t topk,
                                     const p36_gpu_tensor *x, p36_gpu_tensor *dn_all) {
    if (!g || !expert_ids || !topk || topk > 8u || layer >= g->n_layers) return 0;
    const p36_lamq_gpu_layer *gl = &g->layer[layer];
    const p36_lamq_gpu_side *gu0 = &gl->expert_host[expert_ids[0]].gu;
    const p36_lamq_gpu_side *dn0 = &gl->expert_host[expert_ids[0]].dn;
    const uint32_t gu_cols = gu0->cols, gu_rows = gu0->rows;
    const uint32_t dn_cols = dn0->cols, dn_rows = dn0->rows;
    if (gu_rows != 2u * dn_cols) return 0;

    uint32_t gu_sout[8], dn_sin[8], dn_sout[8];
    for (uint32_t k = 0; k < topk; k++) {
        if (expert_ids[k] >= P36_LAMQ_EXPERTS) return 0;
        const p36_lamq_gpu_side *gu = &gl->expert_host[expert_ids[k]].gu;
        const p36_lamq_gpu_side *dn = &gl->expert_host[expert_ids[k]].dn;
        if (gu->fmt == P36_LAMQ_FMT_NVFP4R || gu->fmt == P36_LAMQ_FMT_FP16 ||
            dn->fmt == P36_LAMQ_FMT_NVFP4R || dn->fmt == P36_LAMQ_FMT_FP16) return 0;
        if (gu->cols != gu_cols || gu->rows != gu_rows ||
            dn->cols != dn_cols || dn->rows != dn_rows ||
            gu->s_in != gu0->s_in) return 0;
        gu_sout[k] = gu->s_out;
        dn_sin[k] = dn->s_in;
        dn_sout[k] = dn->s_out;
    }

    const uint64_t off_xr_gu = 0;
    const uint64_t off_gu_yr = off_xr_gu + (uint64_t)gu_cols * 4u;
    const uint64_t off_gu_out = off_gu_yr + (uint64_t)topk * gu_rows * 4u;
    const uint64_t off_mid = off_gu_out + (uint64_t)topk * gu_rows * 4u;
    const uint64_t off_dn_xr = off_mid + (uint64_t)topk * dn_cols * 4u;
    const uint64_t off_dn_yr = off_dn_xr + (uint64_t)topk * dn_cols * 4u;
    const uint64_t total_bytes = off_dn_yr + (uint64_t)topk * dn_rows * 4u;

    p36_gpu_tensor *root = p36_gpu_tensor_alloc_scratch(total_bytes);
    if (!root) return 0;
    p36_gpu_tensor *xr_gu = p36_gpu_tensor_view(root, off_xr_gu, (uint64_t)gu_cols * 4u);
    p36_gpu_tensor *gu_yr = p36_gpu_tensor_view(root, off_gu_yr, (uint64_t)topk * gu_rows * 4u);
    p36_gpu_tensor *gu_out = p36_gpu_tensor_view(root, off_gu_out, (uint64_t)topk * gu_rows * 4u);
    p36_gpu_tensor *mid = p36_gpu_tensor_view(root, off_mid, (uint64_t)topk * dn_cols * 4u);
    p36_gpu_tensor *dn_xr = p36_gpu_tensor_view(root, off_dn_xr, (uint64_t)topk * dn_cols * 4u);
    p36_gpu_tensor *dn_yr = p36_gpu_tensor_view(root, off_dn_yr, (uint64_t)topk * dn_rows * 4u);
    p36_gpu_tensor *dn_routed = p36_gpu_tensor_view(dn_all, 0, (uint64_t)topk * dn_rows * 4u);

    int ok = xr_gu && gu_yr && gu_out && mid && dn_xr && dn_yr && dn_routed;

    /* 1. Shared gu rht_in (once for all topk experts). */
    if (ok) ok = p36_gpu_lamq_rotate(x, gl->aux, gu0->s_in, xr_gu, gu_cols, 1, P36_GPU_LAMQ_ROT_IN);

    /* 2. All topk gu GEMVs reading the shared xr_gu. */
    for (uint32_t k = 0; k < topk && ok; k++) {
        const p36_lamq_gpu_side *s = &gl->expert_host[expert_ids[k]].gu;
        p36_gpu_tensor *yr_k = p36_gpu_tensor_view(root, off_gu_yr + (uint64_t)k * gu_rows * 4u,
                                                   (uint64_t)gu_rows * 4u);
        if (!yr_k) { ok = 0; break; }
        p36_gpu_lamq_gemv_req req = {
            .x = xr_gu, .y = yr_k, .packed = gl->packed, .cold = gl->cold, .luts = g->luts,
            .row_scale = gl->aux, .codes_off = s->codes, .scale_off = s->scale,
            .row_scale_off = 0, .lut_off = (uint64_t)g->m->lut_offset[s->fmt] * 4u,
            .m = gu_rows, .n = gu_cols, .k = p36_lamq_fmt_bits(s->fmt),
            .trellis = s->fmt <= P36_LAMQ_FMT_RTR4, .buffer_id = s->buffer_id,
            .has_row_scale = 0,
        };
        ok = p36_gpu_lamq_gemv(&req);
        p36_gpu_tensor_free(yr_k);
    }

    /* 3. Batched gu rht_out (1 dispatch of topk workgroups). */
    if (ok) ok = p36_gpu_lamq_rotate_batch(gu_yr, gl->aux, gu_sout, gu_out, gu_rows, topk,
                                           P36_GPU_LAMQ_ROT_OUT);

    /* 4. SwiGLU for each expert (gate = first half, up = second half). */
    for (uint32_t k = 0; k < topk && ok; k++) {
        p36_gpu_tensor *gate_v = p36_gpu_tensor_view(root, off_gu_out + (uint64_t)k * gu_rows * 4u,
                                                     (uint64_t)dn_cols * 4u);
        p36_gpu_tensor *up_v = p36_gpu_tensor_view(root,
                                                   off_gu_out + ((uint64_t)k * gu_rows + dn_cols) * 4u,
                                                   (uint64_t)dn_cols * 4u);
        p36_gpu_tensor *mid_k = p36_gpu_tensor_view(root, off_mid + (uint64_t)k * dn_cols * 4u,
                                                    (uint64_t)dn_cols * 4u);
        ok = gate_v && up_v && mid_k &&
             p36_gpu_swiglu_tensor(mid_k, gate_v, up_v, dn_cols, 0.0f, 1.0f);
        p36_gpu_tensor_free(gate_v);
        p36_gpu_tensor_free(up_v);
        p36_gpu_tensor_free(mid_k);
    }

    /* 5. Batched dn rht_in (1 dispatch of topk workgroups). */
    if (ok) ok = p36_gpu_lamq_rotate_batch(mid, gl->aux, dn_sin, dn_xr, dn_cols, topk,
                                           P36_GPU_LAMQ_ROT_IN);

    /* 6. All topk dn GEMVs. */
    for (uint32_t k = 0; k < topk && ok; k++) {
        const p36_lamq_gpu_side *s = &gl->expert_host[expert_ids[k]].dn;
        p36_gpu_tensor *xr_k = p36_gpu_tensor_view(root, off_dn_xr + (uint64_t)k * dn_cols * 4u,
                                                   (uint64_t)dn_cols * 4u);
        p36_gpu_tensor *yr_k = p36_gpu_tensor_view(root, off_dn_yr + (uint64_t)k * dn_rows * 4u,
                                                   (uint64_t)dn_rows * 4u);
        if (!xr_k || !yr_k) {
            p36_gpu_tensor_free(xr_k);
            p36_gpu_tensor_free(yr_k);
            ok = 0;
            break;
        }
        p36_gpu_lamq_gemv_req req = {
            .x = xr_k, .y = yr_k, .packed = gl->packed, .cold = gl->cold, .luts = g->luts,
            .row_scale = gl->aux, .codes_off = s->codes, .scale_off = s->scale,
            .row_scale_off = 0, .lut_off = (uint64_t)g->m->lut_offset[s->fmt] * 4u,
            .m = dn_rows, .n = dn_cols, .k = p36_lamq_fmt_bits(s->fmt),
            .trellis = s->fmt <= P36_LAMQ_FMT_RTR4, .buffer_id = s->buffer_id,
            .has_row_scale = 0,
        };
        ok = p36_gpu_lamq_gemv(&req);
        p36_gpu_tensor_free(xr_k);
        p36_gpu_tensor_free(yr_k);
    }

    /* 7. Batched dn rht_out straight into dn_all[0..topk-1] (1 dispatch of topk WGs). */
    if (ok) ok = p36_gpu_lamq_rotate_batch(dn_yr, gl->aux, dn_sout, dn_routed, dn_rows, topk,
                                           P36_GPU_LAMQ_ROT_OUT);

    p36_gpu_tensor_free(dn_routed);
    p36_gpu_tensor_free(dn_yr);
    p36_gpu_tensor_free(dn_xr);
    p36_gpu_tensor_free(mid);
    p36_gpu_tensor_free(gu_out);
    p36_gpu_tensor_free(gu_yr);
    p36_gpu_tensor_free(xr_gu);
    p36_gpu_tensor_free(root);
    return ok;
}

int p36_lamq_gpu_moe_routed_step(const p36_lamq_gpu *g, uint32_t layer,
                                 const p36_gpu_tensor *hd, const p36_gpu_tensor *x,
                                 p36_gpu_tensor *dn_all, p36_gpu_tensor *blk,
                                 uint32_t n_experts, uint32_t topk, bool norm_topk_prob,
                                 bool trace) {
    if (!g || !hd || !x || !dn_all || !blk || !topk || topk > 8u || layer >= g->n_layers) return 0;
    const p36_lamq_gpu_layer *gl = &g->layer[layer];
    const p36_lamq_gpu_side *gu0 = &gl->expert_host[0].gu;
    const p36_lamq_gpu_side *dn0 = &gl->expert_host[0].dn;
    const uint32_t gu_cols = gu0->cols, gu_rows = gu0->rows;
    const uint32_t dn_cols = dn0->cols, dn_rows = dn0->rows;
    if (gu_rows != 2u * dn_cols) return 0;

    uint32_t lut_offs[8];
    for (uint32_t f = 0; f < 8u; f++) lut_offs[f] = g->m->lut_offset[f];

    const uint64_t off_route = 0;
    const uint64_t off_xr_gu = off_route + 64u * 4u;
    const uint64_t off_gu_yr = off_xr_gu + (uint64_t)gu_cols * 4u;
    const uint64_t off_gu_out = off_gu_yr + (uint64_t)topk * gu_rows * 4u;
    const uint64_t off_mid = off_gu_out + (uint64_t)topk * gu_rows * 4u;
    const uint64_t off_dn_xr = off_mid + (uint64_t)topk * dn_cols * 4u;
    const uint64_t off_dn_yr = off_dn_xr + (uint64_t)topk * dn_cols * 4u;
    const uint64_t total_bytes = off_dn_yr + (uint64_t)topk * dn_rows * 4u;

    p36_gpu_tensor *root = p36_gpu_tensor_alloc_scratch(total_bytes);
    if (!root) return 0;
    p36_gpu_tensor *route = p36_gpu_tensor_view(root, off_route, 64u * 4u);
    p36_gpu_tensor *xr_gu = p36_gpu_tensor_view(root, off_xr_gu, (uint64_t)gu_cols * 4u);
    p36_gpu_tensor *gu_yr = p36_gpu_tensor_view(root, off_gu_yr, (uint64_t)topk * gu_rows * 4u);
    p36_gpu_tensor *gu_out = p36_gpu_tensor_view(root, off_gu_out, (uint64_t)topk * gu_rows * 4u);
    p36_gpu_tensor *mid = p36_gpu_tensor_view(root, off_mid, (uint64_t)topk * dn_cols * 4u);
    p36_gpu_tensor *dn_xr = p36_gpu_tensor_view(root, off_dn_xr, (uint64_t)topk * dn_cols * 4u);
    p36_gpu_tensor *dn_yr = p36_gpu_tensor_view(root, off_dn_yr, (uint64_t)topk * dn_rows * 4u);
    p36_gpu_tensor *dn_routed = p36_gpu_tensor_view(dn_all, 0, (uint64_t)topk * dn_rows * 4u);

    int ok = route && xr_gu && gu_yr && gu_out && mid && dn_xr && dn_yr && dn_routed;

    /* 1. Device-side router softmax + top-k + sign offsets. */
    if (ok) ok = p36_gpu_lamq_router_topk(hd, gl->aux, route, n_experts, topk,
                                          norm_topk_prob ? 1u : 0u, gl->aux_experts);

    if (ok && trace) {
        uint32_t rhost[20];
        if (p36_gpu_tensor_read(route, 0, rhost, sizeof(rhost))) {
            printf("    %-22s", "moe router");
            for (uint32_t k = 0; k < topk; k++) {
                float w;
                memcpy(&w, &rhost[8u + k], 4);
                printf(" %u:%.4f", rhost[k], w);
            }
            printf("\n");
        }
    }

    /* 2. Shared gu rht_in (once for all topk experts). */
    if (ok) ok = p36_gpu_lamq_rotate(x, gl->aux, gu0->s_in, xr_gu, gu_cols, 1, P36_GPU_LAMQ_ROT_IN);

    /* 3. Single-dispatch batched gu expert GEMV for all topk experts. */
    if (ok) ok = p36_gpu_lamq_expert_gemv(xr_gu, gl->packed, gl->cold, gl->aux, g->luts, route,
                                          gu_yr, gu_rows, gu_cols, topk, 0u, gl->aux_experts,
                                          lut_offs);

    /* 4. Batched gu rht_out using device-side sign offsets at route[17..24]. */
    if (ok) ok = p36_gpu_lamq_rotate_indirect(gu_yr, gl->aux, route, 17u, gu_out, gu_rows, topk,
                                              P36_GPU_LAMQ_ROT_OUT);

    /* 5. SwiGLU for each expert (gate = first half, up = second half). */
    for (uint32_t k = 0; k < topk && ok; k++) {
        p36_gpu_tensor *gate_v = p36_gpu_tensor_view(root, off_gu_out + (uint64_t)k * gu_rows * 4u,
                                                     (uint64_t)dn_cols * 4u);
        p36_gpu_tensor *up_v = p36_gpu_tensor_view(root,
                                                   off_gu_out + ((uint64_t)k * gu_rows + dn_cols) * 4u,
                                                   (uint64_t)dn_cols * 4u);
        p36_gpu_tensor *mid_k = p36_gpu_tensor_view(root, off_mid + (uint64_t)k * dn_cols * 4u,
                                                    (uint64_t)dn_cols * 4u);
        ok = gate_v && up_v && mid_k &&
             p36_gpu_swiglu_tensor(mid_k, gate_v, up_v, dn_cols, 0.0f, 1.0f);
        p36_gpu_tensor_free(gate_v);
        p36_gpu_tensor_free(up_v);
        p36_gpu_tensor_free(mid_k);
    }

    /* 6. Batched dn rht_in using device-side sign offsets at route[25..32]. */
    if (ok) ok = p36_gpu_lamq_rotate_indirect(mid, gl->aux, route, 25u, dn_xr, dn_cols, topk,
                                              P36_GPU_LAMQ_ROT_IN);

    /* 7. Single-dispatch batched dn expert GEMV for all topk experts. */
    if (ok) ok = p36_gpu_lamq_expert_gemv(dn_xr, gl->packed, gl->cold, gl->aux, g->luts, route,
                                          dn_yr, dn_rows, dn_cols, topk, 1u, gl->aux_experts,
                                          lut_offs);

    /* 8. Batched dn rht_out straight into dn_all[0..topk-1] using route[33..40]. */
    if (ok) ok = p36_gpu_lamq_rotate_indirect(dn_yr, gl->aux, route, 33u, dn_routed, dn_rows, topk,
                                              P36_GPU_LAMQ_ROT_OUT);

    /* 9. Weighted sum on GPU reading combine weights from route[8..8+topk]. */
    if (ok) ok = p36_gpu_lamq_moe_sum_route(dn_all, route, blk, dn_rows, topk);

    p36_gpu_tensor_free(dn_routed);
    p36_gpu_tensor_free(dn_yr);
    p36_gpu_tensor_free(dn_xr);
    p36_gpu_tensor_free(mid);
    p36_gpu_tensor_free(gu_out);
    p36_gpu_tensor_free(gu_yr);
    p36_gpu_tensor_free(xr_gu);
    p36_gpu_tensor_free(route);
    p36_gpu_tensor_free(root);
    return ok;
}

int p36_lamq_gpu_moe_routed_batch(const p36_lamq_gpu *g, uint32_t layer,
                                  const p36_gpu_tensor *rtr_logits,
                                  const p36_gpu_tensor *sgate_in,
                                  const p36_gpu_tensor *x,
                                  const p36_gpu_tensor *sh_out,
                                  p36_gpu_tensor *blk,
                                  uint32_t n_tok, uint32_t n_experts,
                                  uint32_t topk, bool norm_topk_prob) {
    if (!g || !rtr_logits || !sgate_in || !x || !sh_out || !blk ||
        !n_tok || !topk || topk > 8u || layer >= g->n_layers) return 0;
    const p36_lamq_gpu_layer *gl = &g->layer[layer];
    const p36_lamq_gpu_side *gu0 = &gl->expert_host[0].gu;
    const p36_lamq_gpu_side *dn0 = &gl->expert_host[0].dn;
    const uint32_t gu_cols = gu0->cols, gu_rows = gu0->rows;
    const uint32_t dn_cols = dn0->cols, dn_rows = dn0->rows;
    if (gu_rows != 2u * dn_cols) return 0;

    uint32_t lut_offs[8];
    for (uint32_t f = 0; f < 8u; f++) lut_offs[f] = g->m->lut_offset[f];

    const uint32_t P = n_tok * topk;
    const uint32_t max_tiles = (P < n_experts + (P + 7u) / 8u) ? P : (n_experts + (P + 7u) / 8u);

    const uint64_t off_eid    = 0;
    const uint64_t off_w      = off_eid + (uint64_t)P * 4u;
    const uint64_t off_sgate  = off_w + (uint64_t)P * 4u;
    const uint64_t off_soffs  = off_sgate + (uint64_t)((n_tok + 3u) & ~3u) * 4u;
    const uint64_t off_tiles  = off_soffs + (uint64_t)(3u * P) * 4u;
    const uint64_t off_xr_gu  = off_tiles + (uint64_t)(4u + max_tiles * 12u) * 4u;
    const uint64_t off_gu_yr  = off_xr_gu + (uint64_t)n_tok * gu_cols * 4u;
    const uint64_t off_gu_out = off_gu_yr + (uint64_t)P * gu_rows * 4u;
    const uint64_t off_mid    = off_gu_out + (uint64_t)P * gu_rows * 4u;
    const uint64_t off_dn_xr  = off_mid + (uint64_t)P * dn_cols * 4u;
    const uint64_t off_dn_yr  = off_dn_xr + (uint64_t)P * dn_cols * 4u;
    const uint64_t off_dn_out = off_dn_yr + (uint64_t)P * dn_rows * 4u;
    const uint64_t total_bytes = off_dn_out + (uint64_t)P * dn_rows * 4u;

    p36_gpu_tensor *root = p36_gpu_tensor_alloc_scratch(total_bytes);
    if (!root) return 0;
    p36_gpu_tensor *tok_eid  = p36_gpu_tensor_view(root, off_eid, (uint64_t)P * 4u);
    p36_gpu_tensor *tok_w    = p36_gpu_tensor_view(root, off_w, (uint64_t)P * 4u);
    p36_gpu_tensor *tok_sg   = p36_gpu_tensor_view(root, off_sgate, (uint64_t)n_tok * 4u);
    p36_gpu_tensor *soffs    = p36_gpu_tensor_view(root, off_soffs, (uint64_t)(3u * P) * 4u);
    p36_gpu_tensor *tiles    = p36_gpu_tensor_view(root, off_tiles, (uint64_t)(4u + max_tiles * 12u) * 4u);
    p36_gpu_tensor *xr_gu    = p36_gpu_tensor_view(root, off_xr_gu, (uint64_t)n_tok * gu_cols * 4u);
    p36_gpu_tensor *gu_yr    = p36_gpu_tensor_view(root, off_gu_yr, (uint64_t)P * gu_rows * 4u);
    p36_gpu_tensor *gu_out   = p36_gpu_tensor_view(root, off_gu_out, (uint64_t)P * gu_rows * 4u);
    p36_gpu_tensor *mid      = p36_gpu_tensor_view(root, off_mid, (uint64_t)P * dn_cols * 4u);
    p36_gpu_tensor *dn_xr    = p36_gpu_tensor_view(root, off_dn_xr, (uint64_t)P * dn_cols * 4u);
    p36_gpu_tensor *dn_yr    = p36_gpu_tensor_view(root, off_dn_yr, (uint64_t)P * dn_rows * 4u);
    p36_gpu_tensor *dn_out   = p36_gpu_tensor_view(root, off_dn_out, (uint64_t)P * dn_rows * 4u);

    int ok = tok_eid && tok_w && tok_sg && soffs && tiles && xr_gu &&
             gu_yr && gu_out && mid && dn_xr && dn_yr && dn_out;

    /* 1. Batched router softmax + top-k + sign offsets (1 dispatch of n_tok WGs). */
    if (ok) ok = p36_gpu_lamq_router_topk_batch(rtr_logits, sgate_in, gl->aux,
                                                tok_eid, tok_w, tok_sg, soffs,
                                                n_tok, n_experts, topk,
                                                norm_topk_prob ? 1u : 0u, gl->aux_experts);
    /* 2. Group (token, slot) pairs by expert into BM<=8 tiles (1 dispatch of 1 WG). */
    if (ok) ok = p36_gpu_lamq_moe_group(tok_eid, tiles, P, n_experts);

    /* 3. Shared gu rht_in across all n_tok tokens (1 dispatch of n_tok WGs). */
    if (ok) ok = p36_gpu_lamq_rotate(x, gl->aux, gu0->s_in, xr_gu, gu_cols, n_tok,
                                     P36_GPU_LAMQ_ROT_IN);

    /* 4. Grouped gu expert GEMM (1 dispatch). */
    if (ok) ok = p36_gpu_lamq_expert_gemm(xr_gu, gl->packed, gl->cold, gl->aux, g->luts, tiles,
                                          gu_yr, gu_rows, gu_cols, topk, 0u, max_tiles,
                                          gl->aux_experts, lut_offs);

    /* 5. Batched gu rht_out (1 dispatch of P WGs). */
    if (ok) ok = p36_gpu_lamq_rotate_indirect(gu_yr, gl->aux, soffs, 0u, gu_out, gu_rows, P,
                                              P36_GPU_LAMQ_ROT_OUT);

    /* 6. Batched interleaved SwiGLU (1 dispatch). */
    if (ok) ok = p36_gpu_lamq_swiglu_interleaved(gu_out, mid, P, dn_cols);

    /* 7. Batched dn rht_in (1 dispatch of P WGs). */
    if (ok) ok = p36_gpu_lamq_rotate_indirect(mid, gl->aux, soffs, P, dn_xr, dn_cols, P,
                                              P36_GPU_LAMQ_ROT_IN);

    /* 8. Grouped dn expert GEMM (1 dispatch). */
    if (ok) ok = p36_gpu_lamq_expert_gemm(dn_xr, gl->packed, gl->cold, gl->aux, g->luts, tiles,
                                          dn_yr, dn_rows, dn_cols, topk, 1u, max_tiles,
                                          gl->aux_experts, lut_offs);

    /* 9. Batched dn rht_out (1 dispatch of P WGs). */
    if (ok) ok = p36_gpu_lamq_rotate_indirect(dn_yr, gl->aux, soffs, 2u * P, dn_out, dn_rows, P,
                                              P36_GPU_LAMQ_ROT_OUT);

    /* 10. Batched weighted combine with shared expert (1 dispatch). */
    if (ok) ok = p36_gpu_lamq_moe_sum_batch(dn_out, sh_out, tok_w, tok_sg, blk,
                                            dn_rows, topk, n_tok);

    p36_gpu_tensor_free(dn_out);
    p36_gpu_tensor_free(dn_yr);
    p36_gpu_tensor_free(dn_xr);
    p36_gpu_tensor_free(mid);
    p36_gpu_tensor_free(gu_out);
    p36_gpu_tensor_free(gu_yr);
    p36_gpu_tensor_free(xr_gu);
    p36_gpu_tensor_free(tiles);
    p36_gpu_tensor_free(soffs);
    p36_gpu_tensor_free(tok_sg);
    p36_gpu_tensor_free(tok_w);
    p36_gpu_tensor_free(tok_eid);
    p36_gpu_tensor_free(root);
    return ok;
}

int p36_lamq_gpu_apply_op(const p36_lamq_gpu *g, uint32_t layer, const char *op,
                          const p36_gpu_tensor *x, p36_gpu_tensor *y) {
    if (!g || !op || layer >= g->m->n_layers) return -1;
    uint32_t n_ops = 0;
    const p36_lamq_op *ops = p36_lamq_layer_ops(g->m, layer, &n_ops);
    for (uint32_t i = 0; i < n_ops; i++) {
        if (strcmp(ops[i].op, op)) continue;
        if (ops[i].from != P36_LAMQ_FROM_LINEAR) return 0;
        const int idx = p36_lamq_gpu_find_linear(g, layer, ops[i].key);
        if (idx < 0) return -1;
        return p36_lamq_gpu_apply_linear(g, layer, (uint32_t)idx, x, y);
    }
    return -1;
}

int p36_lamq_gpu_apply_op_batch(const p36_lamq_gpu *g, uint32_t layer, const char *op,
                                const p36_gpu_tensor *x, p36_gpu_tensor *y, uint32_t n_tok) {
    if (!g || !op || !n_tok || layer >= g->m->n_layers) return -1;
    if (n_tok == 1u) return p36_lamq_gpu_apply_op(g, layer, op, x, y);
    uint32_t n_ops = 0;
    const p36_lamq_op *ops = p36_lamq_layer_ops(g->m, layer, &n_ops);
    int idx = -1;
    for (uint32_t i = 0; i < n_ops; i++) {
        if (strcmp(ops[i].op, op)) continue;
        if (ops[i].from != P36_LAMQ_FROM_LINEAR) return 0;
        idx = p36_lamq_gpu_find_linear(g, layer, ops[i].key);
        break;
    }
    if (idx < 0) return -1;
    const p36_lamq_gpu_layer *gl = &g->layer[layer];
    const p36_lamq_gpu_linear *w = &gl->linear_host[idx];
    const uint32_t n = w->n, m = w->m;
    if (w->fmt == P36_LAMQ_FMT_FP16) return 0;
    if (w->fmt == P36_LAMQ_FMT_NVFP4R) {
        p36_gpu_tensor *xr = p36_gpu_tensor_alloc_scratch((uint64_t)n_tok * n * 4u);
        if (!xr) return 0;
        int ok = p36_gpu_lamq_rotate(x, gl->packed, w->s_blk, xr, n, n_tok,
                                     P36_GPU_LAMQ_ROT_BLOCK16);
        if (ok) {
            p36_gpu_lamq_nvfp4_req req = {
                .x = xr, .y = y, .packed = gl->packed, .tables = g->nv_tables,
                .row_scale = gl->aux, .codes_off = w->codes,
                .block_scales_off = w->block_scales, .row_scale_off = w->row_scale,
                .m = m, .n = n,
                .has_row_scale = (w->flags & P36_LAMQ_GPU_LINEAR_ROW_SCALE) != 0,
            };
            memcpy(&req.outer, &w->outer, 4);
            ok = p36_gpu_lamq_nvfp4_gemm(&req, n_tok);
        }
        if (ok && (w->flags & P36_LAMQ_GPU_LINEAR_LORA)) {
            ok = p36_gpu_lamq_lora_batch(x, gl->aux, y, m, n, w->rank, w->lora_a, w->lora_b, n_tok);
        }
        p36_gpu_tensor_free(xr);
        return ok;
    }

    p36_gpu_tensor *xr = p36_gpu_tensor_alloc_scratch((uint64_t)n_tok * n * 4u);
    if (!xr) return 0;
    int ok = 1;
    if (w->flags & P36_LAMQ_GPU_LINEAR_IN_ROT)
        ok = p36_gpu_lamq_rotate(x, gl->packed, w->s_in, xr, n, n_tok, P36_GPU_LAMQ_ROT_IN);
    else
        ok = p36_gpu_tensor_copy(xr, 0, x, 0, (uint64_t)n_tok * n * 4u);
    if (ok) {
        p36_gpu_lamq_gemv_req req = {
            .x = xr, .y = y, .packed = gl->packed, .cold = gl->cold, .luts = g->luts,
            .row_scale = gl->aux, .codes_off = w->codes, .scale_off = w->scales,
            .row_scale_off = w->row_scale, .lut_off = (uint64_t)g->m->lut_offset[w->fmt] * 4u,
            .m = m, .n = n, .k = p36_lamq_fmt_bits(w->fmt),
            .trellis = w->fmt <= P36_LAMQ_FMT_RTR4, .buffer_id = 0,
            .has_row_scale = (w->flags & P36_LAMQ_GPU_LINEAR_ROW_SCALE) != 0,
        };
        ok = p36_gpu_lamq_gemm(&req, n_tok);
    }
    if (ok && (w->flags & P36_LAMQ_GPU_LINEAR_LORA)) {
        ok = p36_gpu_lamq_lora_batch(x, gl->aux, y, m, n, w->rank, w->lora_a, w->lora_b, n_tok);
    }
    p36_gpu_tensor_free(xr);
    return ok;
}

int p36_lamq_gpu_apply_ops_shared_x(const p36_lamq_gpu *g, uint32_t layer, uint32_t n_req,
                                    const char *const *req_ops, const p36_gpu_tensor *x,
                                    p36_gpu_tensor *const *ys) {
    if (!g || !req_ops || !ys || !n_req || n_req > 8u || layer >= g->m->n_layers) return -1;
    const p36_lamq_gpu_layer *gl = &g->layer[layer];
    uint32_t n_ops = 0;
    const p36_lamq_op *ops = p36_lamq_layer_ops(g->m, layer, &n_ops);

    int idxs[8];
    uint32_t s_ins[8];
    uint32_t shared_n = 0;
    bool can_batch = (n_req >= 2u);
    for (uint32_t r = 0; r < n_req; r++) {
        idxs[r] = -1;
        for (uint32_t i = 0; i < n_ops; i++) {
            if (strcmp(ops[i].op, req_ops[r])) continue;
            if (ops[i].from != P36_LAMQ_FROM_LINEAR) { can_batch = false; break; }
            idxs[r] = p36_lamq_gpu_find_linear(g, layer, ops[i].key);
            break;
        }
        if (idxs[r] < 0) return -1;
        const p36_lamq_gpu_linear *w = &gl->linear_host[idxs[r]];
        if (w->fmt == P36_LAMQ_FMT_NVFP4R || w->fmt == P36_LAMQ_FMT_FP16 ||
            !(w->flags & P36_LAMQ_GPU_LINEAR_IN_ROT)) {
            can_batch = false;
        } else {
            if (r == 0) shared_n = w->n;
            else if (w->n != shared_n) can_batch = false;
            s_ins[r] = w->s_in;
        }
    }
    if (!can_batch) {
        for (uint32_t r = 0; r < n_req; r++) {
            int rc = p36_lamq_gpu_apply_linear(g, layer, (uint32_t)idxs[r], x, ys[r]);
            if (rc != 1) return rc;
        }
        return 1;
    }

    p36_gpu_tensor *xr_all = p36_gpu_tensor_alloc_scratch((uint64_t)n_req * shared_n * 4u);
    if (!xr_all) return 0;
    int ok = p36_gpu_lamq_rotate_broadcast(x, gl->packed, s_ins, xr_all, shared_n, n_req,
                                           P36_GPU_LAMQ_ROT_IN);
    for (uint32_t r = 0; r < n_req && ok; r++) {
        const p36_lamq_gpu_linear *w = &gl->linear_host[idxs[r]];
        p36_gpu_tensor *xr_r = p36_gpu_tensor_view(xr_all, (uint64_t)r * shared_n * 4u,
                                                   (uint64_t)shared_n * 4u);
        if (!xr_r) { ok = 0; break; }
        p36_gpu_lamq_gemv_req req = {
            .x = xr_r, .y = ys[r], .packed = gl->packed, .cold = gl->cold, .luts = g->luts,
            .row_scale = gl->aux, .codes_off = w->codes, .scale_off = w->scales,
            .row_scale_off = w->row_scale, .lut_off = (uint64_t)g->m->lut_offset[w->fmt] * 4u,
            .m = w->m, .n = w->n, .k = p36_lamq_fmt_bits(w->fmt),
            .trellis = w->fmt <= P36_LAMQ_FMT_RTR4, .buffer_id = 0,
            .has_row_scale = (w->flags & P36_LAMQ_GPU_LINEAR_ROW_SCALE) != 0,
        };
        ok = p36_gpu_lamq_gemv(&req);
        p36_gpu_tensor_free(xr_r);
    }
    for (uint32_t r = 0; r < n_req && ok; r++) {
        const p36_lamq_gpu_linear *w = &gl->linear_host[idxs[r]];
        if (w->flags & P36_LAMQ_GPU_LINEAR_LORA)
            ok = p36_gpu_lamq_lora(x, gl->aux, ys[r], w->m, w->n, w->rank, w->lora_a, w->lora_b);
    }
    p36_gpu_tensor_free(xr_all);
    return ok;
}

bool p36_lamq_gpu_head_local_to_vocab(const p36_lamq_gpu *g, uint32_t bucket, uint32_t local,
                                      uint32_t *vocab) {
    if (!g || !g->head_l2v_host || bucket >= g->m->head.n_buckets) return false;
    if (local >= g->m->head.bucket[bucket].rows) return false;
    *vocab = g->head_l2v_host[g->head_l2v_base[bucket] + local];
    return true;
}

/* logits[vocab] for the whole bucketed head: one GEMV per bucket, each writing
 * through the bucket's share of the scatter table, so the caller's buffer comes
 * out in vocabulary order.  Bucket 0 is the unquantized BF16 bucket and takes
 * the row-dot kernel; the rest are lm/rtr packs and take the packed GEMV. */
int p36_lamq_gpu_head_logits(const p36_lamq_gpu *g, const p36_gpu_tensor *x,
                             p36_gpu_tensor *logits) {
    if (!g || !x || !logits) return 0;
    const p36_lamq_rows *r = &g->m->head;
    const uint32_t n = r->n;
    if (!n) return 0;
    if (p36_gpu_tensor_bytes(x) < (uint64_t)n * 4) return 0;
    if (p36_gpu_tensor_bytes(logits) < (uint64_t)r->m * 4) return 0;

    uint32_t q_idx[32];
    uint32_t q_sin[32];
    uint32_t n_q = 0;
    int ok = 1;
    for (uint32_t b = 0; b < r->n_buckets && ok; b++) {
        const p36_lamq_bucket *bk = &r->bucket[b];
        if (!bk->rows) continue;
        if (bk->fmt == P36_LAMQ_FMT_FP16) {
            /* The dense bucket is BF16 labelled fp16; no rotation, no scale. */
            if (!r->dense) { ok = 0; break; }
            p36_gpu_lamq_rowdot_req req = {
                .x = x, .y = logits, .rows = g->head, .row_map = g->head_l2v,
                .rows_off = (uint64_t)(r->dense - r->file),
                .map_off = (uint64_t)g->head_l2v_base[b] * 4u, .m = bk->rows, .n = n,
                .wide = bk->dtype == P36_LAMQ_DT_BF16, .scatter = 1,
            };
            ok = p36_gpu_lamq_rowdot(&req);
            continue;
        }
        if (!bk->codes || !bk->scales || !bk->s_in || n_q >= 32u) { ok = 0; break; }
        q_idx[n_q] = b;
        q_sin[n_q] = (uint32_t)((const uint8_t *)bk->s_in - r->file);
        n_q++;
    }
    if (!ok || !n_q) return ok;

    p36_gpu_tensor *xr_all = p36_gpu_tensor_alloc_scratch((uint64_t)n_q * n * 4u);
    if (!xr_all) return 0;
    for (uint32_t off = 0; off < n_q && ok; off += 8u) {
        const uint32_t cnt = (n_q - off > 8u) ? 8u : (n_q - off);
        p36_gpu_tensor *xr_chunk = p36_gpu_tensor_view(xr_all, (uint64_t)off * n * 4u,
                                                       (uint64_t)cnt * n * 4u);
        if (!xr_chunk) { ok = 0; break; }
        ok = p36_gpu_lamq_rotate_broadcast(x, g->head, q_sin + off, xr_chunk, n, cnt,
                                           P36_GPU_LAMQ_ROT_IN);
        p36_gpu_tensor_free(xr_chunk);
    }
    for (uint32_t qi = 0; qi < n_q && ok; qi++) {
        const uint32_t b = q_idx[qi];
        const p36_lamq_bucket *bk = &r->bucket[b];
        const uint64_t map_off = (uint64_t)g->head_l2v_base[b] * 4u;
        p36_gpu_tensor *xr_b = p36_gpu_tensor_view(xr_all, (uint64_t)qi * n * 4u, (uint64_t)n * 4u);
        if (!xr_b) { ok = 0; break; }
        p36_gpu_lamq_gemv_req req = {
            .x = xr_b, .y = logits, .packed = g->head, .cold = g->head, .luts = g->luts,
            .row_scale = g->head, .row_map = g->head_l2v,
            .codes_off = (uint64_t)(bk->codes - r->file),
            .scale_off = (uint64_t)(bk->scales - r->file),
            .row_scale_off = 0, .lut_off = (uint64_t)g->m->lut_offset[bk->fmt] * 4u,
            .row_map_off = map_off, .m = bk->rows, .n = n,
            .k = p36_lamq_fmt_bits(bk->fmt), .trellis = bk->fmt <= P36_LAMQ_FMT_RTR4,
            .buffer_id = 0, .has_row_scale = 0, .scatter = 1,
        };
        ok = p36_gpu_lamq_gemv(&req);
        p36_gpu_tensor_free(xr_b);
    }
    p36_gpu_tensor_free(xr_all);
    return ok;
}
