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

#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "p36_lamq_ref.h" /* E2M1/E4M3 tables are format constants, not weights */

static bool gpu_fail(char *err, size_t errlen, const char *fmt, ...) {
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(err, errlen, fmt, ap);
    va_end(ap);
    return false;
}

static uint32_t align16(uint64_t v) { return (uint32_t)((v + 15u) & ~15ull); }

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
                        bool verbose, char *err, size_t errlen) {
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

    gl->packed = upload_image(l->packed, l->packed_bytes, P36_GPU_PLACE_HOST);
    gl->packed_bytes = l->packed_bytes;
    gl->cold = upload_image(l->cold, l->cold_bytes, P36_GPU_PLACE_DEVICE);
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

bool p36_lamq_gpu_upload(p36_lamq_gpu **out, const p36_lamq *m, uint32_t max_layers,
                         bool verbose, char *err, size_t errlen) {
    *out = NULL;
    if (!p36_gpu_init()) return gpu_fail(err, errlen, "Vulkan context init failed");

    uint64_t device_size = 0, host_size = 0;
    if (!p36_gpu_heap_info(&device_size, &host_size))
        return gpu_fail(err, errlen, "no Vulkan memory heaps reported");

    p36_lamq_gpu *g = calloc(1, sizeof(*g));
    if (!g) return gpu_fail(err, errlen, "out of memory");
    g->m = m;

    uint32_t n = max_layers && max_layers < m->n_layers ? max_layers : m->n_layers;
    for (uint32_t i = 0; i < n; i++) {
        if (!build_layer(g, &g->layer[i], &m->layer[i], verbose, err, errlen)) {
            p36_lamq_gpu_free(g);
            return false;
        }
        g->n_layers = i + 1;
        /* Fail before the driver does: both heaps are shared with activations. */
        if (g->device_bytes > device_size || g->host_bytes > host_size) {
            uint64_t dev = g->device_bytes, host = g->host_bytes;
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
    g->head = upload_image(m->head.file, m->head.file_bytes, P36_GPU_PLACE_HOST);
    g->head_bytes = m->head.file_bytes;
    if (!g->luts || !g->head || !g->nv_tables) {
        p36_lamq_gpu_free(g);
        return gpu_fail(err, errlen, "LUT/table/head upload failed");
    }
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
    p36_gpu_tensor_free(g->luts);
    p36_gpu_tensor_free(g->nv_tables);
    p36_gpu_tensor_free(g->head);
    free(g);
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
