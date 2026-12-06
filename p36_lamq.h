#ifndef P36_LAMQ_H
#define P36_LAMQ_H

/* LookAtMyQuant `qwen4-packed-1-split` container loader.
 *
 * One model directory holds: manifest.json/config.json, layer_XX_meta.json +
 * layer_XX_packed.safetensors (dense linears and hot experts), layer_XX_cold.bin
 * (cold experts, concatenated blobs), steering.safetensors (norms, routers,
 * LoRA, row scales), embed/head packs and the PLE n-gram table.
 *
 * The loader mmaps every packed file, resolves the tensor table, and builds one
 * flat expert descriptor per expert id per layer.  Descriptors are laid out for
 * direct GPU upload: byte offsets into the packed file (buffer 0), the cold file
 * (buffer 1), and a per-layer unpacked-sign block (buffer 2).  Nothing here
 * decodes weights; decode lives in the backend so this file stays dependency
 * free (no Vulkan, no JSON library).
 */

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#define P36_LAMQ_MAX_LAYERS 64
#define P36_LAMQ_EXPERTS 256
#define P36_LAMQ_MAX_TENSORS 160
#define P36_LAMQ_MAX_LINEARS 24
#define P36_LAMQ_MAX_BUCKETS 32
#define P36_LAMQ_MAX_PARTS 8

/* Same ids as runtime_cuda/qwen4/codec.py FMT_TO_ID; the hot-expert `fmt`
 * arrays and the PLE bucket names both use them. */
typedef enum {
    P36_LAMQ_FMT_RTR1 = 0,
    P36_LAMQ_FMT_RTR2 = 1,
    P36_LAMQ_FMT_RTR3 = 2,
    P36_LAMQ_FMT_RTR4 = 3,
    P36_LAMQ_FMT_LM4 = 4,
    P36_LAMQ_FMT_LM5 = 5,
    P36_LAMQ_FMT_LM6 = 6,
    P36_LAMQ_FMT_LM8 = 7,
    P36_LAMQ_FMT_NVFP4R = 8,
    P36_LAMQ_FMT_FP16 = 9,
    P36_LAMQ_FMT_MEAN = 10,
    P36_LAMQ_FMT_ZERO = 11,
    P36_LAMQ_FMT_UNKNOWN = 255,
} p36_lamq_fmt;

typedef enum {
    P36_LAMQ_DT_U8,
    P36_LAMQ_DT_I8,
    P36_LAMQ_DT_F16,
    P36_LAMQ_DT_BF16,
    P36_LAMQ_DT_F32,
    P36_LAMQ_DT_I32,
    P36_LAMQ_DT_I64,
    P36_LAMQ_DT_UNKNOWN,
} p36_lamq_dtype;

typedef struct {
    char *name;
    const uint8_t *data;
    uint64_t nbytes;
    uint8_t dtype;
    uint8_t ndim;
    uint32_t shape[4];
} p36_lamq_tensor;

typedef struct {
    const char *sub;          /* static name, e.g. "linear_attn.out_proj" */
    uint8_t fmt;
    uint8_t out_rot;
    uint8_t lora_rank;
    uint8_t has_lora;
    uint8_t has_row_scale;
    uint8_t reserved[3];
    uint32_t m, n;
    const uint8_t *codes;     /* packed codes, or fp16/bf16 rows for FP16 */
    const uint8_t *scales;    /* f16 row scales; NULL for FP16/NVFP4R */
    const int8_t  *s_in;      /* unpacked +/-1, n entries; NULL if absent */
    const int8_t  *s_out;     /* unpacked +/-1, m entries; NULL if absent */
    const uint8_t *block_scales; /* NVFP4R: [m, n/16] */
    const float   *outer;     /* NVFP4R: [1] */
    const int8_t  *s_blk;     /* NVFP4R: 16 block signs */
    const float   *lora_a;    /* [rank, n] f32 (expanded from f16) */
    const float   *lora_b;    /* [m, rank] f32 */
    const float   *row_scale; /* [m] f32, stage-4 output scale */
} p36_lamq_linear;

/* One gu/dn matrix of one expert.  `codes`/`scale` are byte offsets into
 * `buffer_id` (0 packed file, 1 cold file); `s_in`/`s_out` index the layer sign
 * block.  `rows` is the output width and `cols` the input width. */
typedef struct {
    uint32_t codes;
    uint32_t scale;
    uint32_t s_in;
    uint32_t s_out;
    uint32_t rows;
    uint32_t cols;
    uint32_t fmt;
    uint32_t buffer_id;
} p36_lamq_side;

typedef struct {
    p36_lamq_side gu;
    p36_lamq_side dn;
    uint32_t expert_id;
    uint32_t hot;             /* bit0 gu hot, bit1 dn hot; 0 = cold blob */
} p36_lamq_expert;

typedef struct {
    p36_lamq_expert expert[P36_LAMQ_EXPERTS];
    const int8_t *signs;      /* unpacked sign block referenced by s_in/s_out */
    uint64_t signs_bytes;
    const uint8_t *packed;    /* buffer 0 base (whole packed file) */
    uint64_t packed_bytes;
    const uint8_t *cold;      /* buffer 1 base (whole cold file) */
    uint64_t cold_bytes;
    uint32_t hot_count, cold_count;
} p36_lamq_expert_table;

/* Row-bucketed pack used by the token embedding and the 248320-row LM head.
 * Rows are grouped by frequency; `row_to_bucket`/`row_to_local` select the
 * bucket and the row inside it. */
typedef struct {
    uint8_t fmt;
    uint8_t dtype;      /* of `codes`; the fp16 bucket packs BF16 rows, not F16 */
    uint32_t rows;
    uint32_t row_bytes;
    uint64_t byte_offset;
    const uint8_t *codes;
    const uint8_t *scales;
    const int8_t *s_in;
} p36_lamq_bucket;

typedef struct {
    uint32_t m, n;
    uint32_t n_buckets;
    const uint8_t *row_to_bucket;
    const uint32_t *row_to_local;
    p36_lamq_bucket bucket[P36_LAMQ_MAX_BUCKETS];
    const uint8_t *dense;     /* bucket 0 fp16/BF16 rows, when present */
    const uint8_t *file;      /* whole pack image; buckets are offsets into it */
    uint64_t file_bytes;
    int file_fd;
} p36_lamq_rows;

typedef struct {
    uint32_t num_rows;
    uint32_t dim;
    uint32_t block_rows;
    uint32_t n_buckets;
    p36_lamq_bucket bucket[P36_LAMQ_MAX_BUCKETS];
    const uint8_t *bucket_ids;    /* [num_rows] */
    const uint32_t *block_prefix; /* [n_blocks, n_buckets] */
    uint64_t index_bytes;
    int bin_fd;
} p36_lamq_ple;

typedef struct {
    int index;
    const uint8_t *packed;
    uint64_t packed_bytes;
    int packed_fd;
    const uint8_t *cold;
    uint64_t cold_bytes;
    int cold_fd;
    p36_lamq_tensor tensor[P36_LAMQ_MAX_TENSORS];
    uint32_t n_tensors;
    p36_lamq_linear linear[P36_LAMQ_MAX_LINEARS];
    uint32_t n_linears;
    float *arena;             /* expanded LoRA / row-scale f32, freed on close */
    uint64_t arena_floats;    /* arena length; uploaded verbatim by the backend */
    p36_lamq_expert_table experts;
} p36_lamq_layer;

typedef struct p36_lamq {
    char *dir;
    uint32_t n_layers;
    /* text_config */
    uint32_t hidden_size;
    uint32_t moe_intermediate;
    uint32_t num_experts;
    uint32_t hc_count;
    uint32_t ple_embed_dim;
    uint32_t ngram_size;
    uint32_t heads_per_ngram;
    uint32_t vocab_size;
    uint32_t eos_token_id;
    uint8_t layer_type[P36_LAMQ_MAX_LAYERS]; /* 0 linear_attention, 1 full */
    p36_lamq_layer layer[P36_LAMQ_MAX_LAYERS];

    const uint8_t *steering;
    uint64_t steering_bytes;
    p36_lamq_tensor *steering_tensor;
    uint32_t n_steering_tensors;

    float *luts;                 /* concatenated f32 lookup tables */
    uint32_t lut_offset[16];     /* by p36_lamq_fmt */
    uint32_t lut_count[16];
    uint64_t lut_bytes;

    p36_lamq_rows embed;
    p36_lamq_rows head;
    p36_lamq_ple ple;
} p36_lamq;

/* Opens `dir` and maps every layer.  On failure returns false, sets err, and
 * leaves *out NULL. */
bool p36_lamq_open(p36_lamq **out, const char *dir, char *err, size_t errlen);
void p36_lamq_close(p36_lamq *m);

const p36_lamq_tensor *p36_lamq_tensor_find(const p36_lamq_layer *l, const char *name);
const p36_lamq_tensor *p36_lamq_steering_find(const p36_lamq *m, const char *name);
const p36_lamq_linear *p36_lamq_linear_find(const p36_lamq_layer *l, const char *sub);

/* Row lookup for the token embedding / LM head: returns the bucket and the row
 * inside it, or false when the row is out of range. */
bool p36_lamq_rows_locate(const p36_lamq_rows *r, uint32_t row,
                          uint32_t *bucket, uint32_t *local);

/* PLE row location and a raw pread of its packed bytes.  The packed row ends
 * with the two f16 scale bytes; decoding stays in the backend. */
bool p36_lamq_ple_locate(const p36_lamq_ple *p, uint64_t row,
                         uint32_t *bucket, uint64_t *local);
bool p36_lamq_ple_read(const p36_lamq_ple *p, uint64_t row,
                       uint8_t *dst, uint32_t cap);

/* Utility shared by the loader and the backends. */
const char *p36_lamq_fmt_name(uint32_t fmt);
uint32_t p36_lamq_fmt_from_name(const char *name);
uint32_t p36_lamq_fmt_bits(uint32_t fmt);   /* bits per weight for LM/RTR */
uint32_t p36_lamq_dtype_size(uint32_t dtype);
const char *p36_lamq_dtype_name(uint32_t dtype);
/* Bytes of code data for a `rows x cols` matrix in `fmt`. */
uint64_t p36_lamq_code_bytes(uint32_t fmt, uint32_t rows, uint32_t cols);

#endif
