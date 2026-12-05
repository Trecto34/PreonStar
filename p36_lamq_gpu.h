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
 * uploaded as a 128-float vector.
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

/* One dense linear.  signs live in the packed image (buffer 0), the stage-4
 * row scale and LoRA factors in the aux arena (buffer 2). */
typedef struct {
    uint32_t codes;
    uint32_t scales;
    uint32_t s_in;
    uint32_t s_out;
    uint32_t row_scale;  /* aux offsets, 0 when absent */
    uint32_t lora_a;
    uint32_t lora_b;
    uint32_t m;
    uint32_t n;
    uint32_t fmt;
    uint32_t rank;
    uint32_t flags;      /* bit0 row scale, bit1 LoRA, bit2 out_rot */
} p36_lamq_gpu_linear;

enum { P36_LAMQ_GPU_LINEAR_ROW_SCALE = 1u << 0,
       P36_LAMQ_GPU_LINEAR_LORA = 1u << 1,
       P36_LAMQ_GPU_LINEAR_OUT_ROT = 1u << 2 };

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
} p36_lamq_gpu_layer;

typedef struct {
    const p36_lamq *m;
    uint32_t n_layers;
    p36_lamq_gpu_layer layer[P36_LAMQ_MAX_LAYERS];
    p36_gpu_tensor *luts;        /* all LUTs in one read-only buffer, bound globally */
    p36_gpu_tensor *head;        /* head_packed.safetensors image (GPU LM head) */
    uint32_t head_row_to_bucket; /* offsets of the row maps inside the head image */
    uint32_t head_row_to_local;
    uint64_t lut_bytes, head_bytes;
    uint64_t resident_bytes;     /* packed + cold + aux + luts + head */
    uint64_t device_bytes, host_bytes; /* per-placement totals */
} p36_lamq_gpu;

/* Uploads `max_layers` layers (0 = all) and the global LUT/head packs.  Prints
 * each allocation when `verbose`. */
bool p36_lamq_gpu_upload(p36_lamq_gpu **out, const p36_lamq *m, uint32_t max_layers,
                         bool verbose, char *err, size_t errlen);
void p36_lamq_gpu_free(p36_lamq_gpu *g);

/* Bytes the container would need resident if every stage-4 row scale and LoRA
 * factor were also expanded to f32 on the device; the uploader refuses to
 * exceed it so an accidental dense copy fails loudly instead of quietly
 * eating the second heap. */
uint64_t p36_lamq_gpu_dense_fp16_bytes(const p36_lamq *m);

#endif
