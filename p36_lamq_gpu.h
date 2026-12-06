#ifndef P36_LAMQ_GPU_H
#define P36_LAMQ_GPU_H

/* LookAtMyQuant weights resident in Vulkan memory.
 *
 * Every layer keeps three buffers: the packed safetensors image, the cold
 * expert blob, and one aux block holding the unpacked expert signs, the f32
 * LoRA / row-scale arena, and the flat dispatch tables.  The images are
 * uploaded byte for byte, so residency equals the on-disk size: nothing is
 * dequantized on the way in, which is the whole point of keeping the trellis
 * packed.  Descriptors are offsets into those images, so the codec runs in the
 * shader.
 *
 * The PLE n-gram table (6.25 GiB) is deliberately absent: it stays on NVMe and
 * the active token's rows are decoded on the host with p36_lamq_ref, then
 * uploaded as a small vector.
 *
 * Placement: packed images (2.33 GiB) and the head pack go to the host-cached
 * heap, the cold bank (7.97 GiB) to the device-local heap, so both stay well
 * inside their budgets on a 16 GB unified-memory machine.
 */

#include <stdbool.h>
#include <stdint.h>

#include "p36_gpu.h"
#include "p36_lamq.h"

/* std430-friendly mirrors of the loader descriptors: 8 u32 per side, so one
 * expert is 64 bytes and a shader can index `experts[eid].gu/.dn` directly
 * without branching on hot vs cold (buffer_id picks the image). */
typedef struct {
    uint32_t codes;      /* byte offset into buffer 0 (packed) or 1 (cold) */
    uint32_t scale;      /* byte offset of the f16 row scales, same buffer */
    uint32_t s_in;       /* byte offset into the aux sign block */
    uint32_t s_out;      /* byte offset into the aux sign block */
    uint32_t rows;       /* output width */
    uint32_t cols;       /* input width */
    uint32_t fmt;        /* p36_lamq_fmt */
    uint32_t buffer_id;  /* 0 packed image, 1 cold blob */
} p36_lamq_gpu_side;

typedef struct {
    p36_lamq_gpu_side gu;
    p36_lamq_gpu_side dn;
} p36_lamq_gpu_expert;

enum { P36_LAMQ_GPU_LINEAR_ROW_SCALE = 1u << 0,
       P36_LAMQ_GPU_LINEAR_LORA = 1u << 1,
       P36_LAMQ_GPU_LINEAR_OUT_ROT = 1u << 2,
       P36_LAMQ_GPU_LINEAR_IN_ROT = 1u << 3 };

/* One dense linear.  Signs live in the packed image, the stage-4 row scale and
 * LoRA factors in the aux arena; nvfp4r adds its block scales and the 16 block
 * signs, both in the packed image. */
typedef struct {
    uint32_t codes;
    uint32_t scales;
    uint32_t s_in;
    uint32_t s_out;
    uint32_t row_scale;  /* aux offsets, valid when the flag is set */
    uint32_t lora_a;
    uint32_t lora_b;
    uint32_t m;
    uint32_t n;
    uint32_t fmt;
    uint32_t rank;
    uint32_t flags;
    uint32_t block_scales;
    uint32_t s_blk;
    uint32_t outer;      /* nvfp4r outer scale, bits of a float */
} p36_lamq_gpu_linear;

typedef struct {
    p36_gpu_tensor *packed;   /* layer_XX_packed.safetensors image */
    p36_gpu_tensor *cold;     /* layer_XX_cold.bin image */
    p36_gpu_tensor *aux;      /* signs | arena | experts | linears */
    uint64_t packed_bytes, cold_bytes, aux_bytes;
    uint32_t aux_signs;       /* byte offset of each aux section */
    uint32_t aux_arena;
    uint32_t aux_experts;
    uint32_t aux_linears;
    uint32_t n_linears;
    /* Host copies of the tables, so dispatch reads offsets without a GPU read. */
    p36_lamq_gpu_linear *linear_host;
    p36_lamq_gpu_expert *expert_host;
} p36_lamq_gpu_layer;

/* One non-quantized graph tensor out of steering.safetensors, as the layer loop
 * needs it.  The pack stores everything as BF16, but the graph reads the
 * hyper-connection norms, the router, A_log, dt_bias, the shared-expert gate and
 * the PLE/indexer norms as f32, so those are widened once here instead of being
 * reinterpreted at every token. */
typedef struct {
    char *key;           /* container key, owned */
    uint64_t offset;     /* bytes into the steer buffer */
    uint64_t bytes;      /* widened length when `f32` */
    uint32_t elems;
    uint8_t src_dtype;   /* p36_lamq_dtype as stored */
    uint8_t f32;         /* 1 = widened copy of a 2-byte source */
} p36_lamq_gpu_steer;

typedef struct {
    const p36_lamq *m;
    uint32_t n_layers;
    p36_lamq_gpu_layer layer[P36_LAMQ_MAX_LAYERS];
    p36_gpu_tensor *luts;        /* all LUTs in one read-only buffer, bound globally */
    p36_gpu_tensor *nv_tables;   /* 16 E2M1 then 256 E4M3 floats */
    p36_gpu_tensor *head;        /* head_packed.safetensors image (GPU LM head) */
    uint32_t head_row_to_bucket; /* offsets of the row maps inside the head image */
    uint32_t head_row_to_local;
    p36_gpu_tensor *head_l2v;    /* bucket-local row -> vocab id, buckets concatenated */
    uint32_t *head_l2v_host;     /* its host copy: argmax and the wiring read it */
    uint32_t head_l2v_base[P36_LAMQ_MAX_BUCKETS];
    p36_gpu_tensor *steer;       /* every steering tensor the graph binds */
    uint8_t *steer_map;          /* host mirror, same layout: map + offset */
    p36_lamq_gpu_steer *steer_host;
    uint32_t n_steer, n_steer_widened;
    uint64_t lut_bytes, nv_bytes, head_bytes, steer_bytes, head_l2v_bytes;
    uint64_t resident_bytes;     /* packed + cold + aux + luts + nv + head + steer */
    uint64_t device_bytes, host_bytes; /* per-placement totals */
} p36_lamq_gpu;

/* Uploads `max_layers` layers (0 = all) and the global LUT/head packs.  Prints
 * each allocation when `verbose`. */
bool p36_lamq_gpu_upload(p36_lamq_gpu **out, const p36_lamq *m, uint32_t max_layers,
                         bool verbose, char *err, size_t errlen);
void p36_lamq_gpu_free(p36_lamq_gpu *g);

/* Bytes the container would need resident if the same weights were expanded to
 * f16; printed by the loader gate to show why the packed bytes stay packed. */
uint64_t p36_lamq_gpu_dense_fp16_bytes(const p36_lamq *m);

/* Dense linear by sub-name (index into layer->linear) or by index: rotate in,
 * packed GEMV, rotate out, stage-4 row scale, LoRA.  y must hold m floats. */
int p36_lamq_gpu_find_linear(const p36_lamq_gpu *g, uint32_t layer, const char *sub);
int p36_lamq_gpu_apply_linear(const p36_lamq_gpu *g, uint32_t layer, uint32_t idx,
                              const p36_gpu_tensor *x, p36_gpu_tensor *y);

/* One expert side (side 0 = gu, 1 = dn) through the flat descriptor table:
 * hot and cold experts take the same path, the descriptor picks the image. */
int p36_lamq_gpu_apply_expert(const p36_lamq_gpu *g, uint32_t layer, uint32_t expert_id,
                              uint32_t side, const p36_gpu_tensor *x, p36_gpu_tensor *y);
/* Batched routed MoE experts (up to 8): shares gu rht_in when s_in matches and
 * batches gu rht_out, dn rht_in, and dn rht_out into single 8-WG dispatches.
 * Writes expert k's down output into slot k of `dn_all` ([topk, hidden]). */
int p36_lamq_gpu_apply_experts_batch(const p36_lamq_gpu *g, uint32_t layer,
                                     const uint32_t *expert_ids, uint32_t topk,
                                     const p36_gpu_tensor *x, p36_gpu_tensor *dn_all);
/* Full device-side MoE routed path: router top-k + shared gu rht_in +
 * single-dispatch gu expert GEMV + indirect rht_out + swiglu + indirect rht_in
 * + single-dispatch dn expert GEMV + indirect rht_out + weighted combine into
 * `blk`. Zero host flushes when `trace` is false. */
int p36_lamq_gpu_moe_routed_step(const p36_lamq_gpu *g, uint32_t layer,
                                 const p36_gpu_tensor *hd, const p36_gpu_tensor *x,
                                 p36_gpu_tensor *dn_all, p36_gpu_tensor *blk,
                                 uint32_t n_experts, uint32_t topk, bool norm_topk_prob,
                                 bool trace);
/* Batched M>1 grouped MoE routed path: router top-k + expert tile grouping +
 * shared gu rht_in + grouped gu expert GEMM + indirect rht_out + interleaved
 * SwiGLU + indirect dn rht_in + grouped dn expert GEMM + indirect dn rht_out +
 * batched weighted combine with `sh_out` into `blk`. */
int p36_lamq_gpu_moe_routed_batch(const p36_lamq_gpu *g, uint32_t layer,
                                  const p36_gpu_tensor *rtr_logits,
                                  const p36_gpu_tensor *sgate_in,
                                  const p36_gpu_tensor *x,
                                  const p36_gpu_tensor *sh_out,
                                  p36_gpu_tensor *blk,
                                  uint32_t n_tok, uint32_t n_experts,
                                  uint32_t topk, bool norm_topk_prob);

/* A steering tensor by container key, or NULL.  `f32` says whether the graph
 * reads the widened copy or the raw BF16 bytes. */
const p36_lamq_gpu_steer *p36_lamq_gpu_steer_find(const p36_lamq_gpu *g, const char *key);

/* Host mirror of the steering buffer, byte-for-byte the same layout as the
 * device one.  The graph's existing hyper-connection and PLE kernels take a
 * (map, size, byte offset) triple and stage the region they are given, so the
 * loop hands them `p36_lamq_gpu_steer_map()` plus `steer->offset` and gets the
 * same widened weights the codec kernels read. */
const void *p36_lamq_gpu_steer_map(const p36_lamq_gpu *g, uint64_t *bytes);

/* The dispatch seam the qwen4exp loop calls instead of a GGUF tensor matmul:
 * `op` is the graph-side name from the bind table ("qkv", "hc_attn_down",
 * "shared_gate", ...) and the container resolves it, so the loop never has to
 * know container sub-names or which heap a tensor landed on.
 *
 *   1  applied: y = op(x) through the codec kernels (packed linear)
 *   0  the op is a steering tensor, not a matmul: read it with
 *      p36_lamq_gpu_steer_find() and feed whatever kernel the graph uses
 *  -1  the layer does not define this op (a wiring bug, not a data condition) */
int p36_lamq_gpu_apply_op(const p36_lamq_gpu *g, uint32_t layer, const char *op,
                          const p36_gpu_tensor *x, p36_gpu_tensor *y);
int p36_lamq_gpu_apply_op_batch(const p36_lamq_gpu *g, uint32_t layer, const char *op,
                                const p36_gpu_tensor *x, p36_gpu_tensor *y, uint32_t n_tok);
int p36_lamq_gpu_apply_ops_shared_x(const p36_lamq_gpu *g, uint32_t layer, uint32_t n_ops,
                                    const char *const *ops, const p36_gpu_tensor *x,
                                    p36_gpu_tensor *const *ys);

/* logits[vocab] = row(vocab) . x over every head bucket, written in vocabulary
 * order: the bucket row maps are inverted at upload, so the GEMV scatters
 * straight into the caller's persistent logits buffer. */
int p36_lamq_gpu_head_logits(const p36_lamq_gpu *g, const p36_gpu_tensor *x,
                             p36_gpu_tensor *logits);

/* Index of the vocab row whose logits came from (bucket, local); the inverse of
 * p36_lamq_rows_locate for the head pack.  Proves the scatter table. */
bool p36_lamq_gpu_head_local_to_vocab(const p36_lamq_gpu *g, uint32_t bucket, uint32_t local,
                                      uint32_t *vocab);

#endif
