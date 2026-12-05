#ifndef P36_LAMQ_REF_H
#define P36_LAMQ_REF_H

/* Host reference math for the LookAtMyQuant container.
 *
 * This is the CPU oracle the Vulkan kernels are validated against, and the
 * only place packed bytes are turned into floats on the host.  It decodes
 * straight out of the mapped container: nothing here allocates a dequantized
 * copy of a matrix unless the caller asks for one whole matrix (`decode`).
 *
 * Stage order is the reference runtime's (runtime_cuda/qwen4/model.py):
 *   linear: rot_in(x) -> matvec -> rot_out(y) -> row_scale -> LoRA
 * where LoRA reads the *unrotated* x and the row scale comes before it.
 * `nvfp4r` rotates x with the normalized 16-element block Hadamard and has no
 * output rotation; `fp16` has no rotation at all.
 */

#include <stdbool.h>
#include <stdint.h>

#include "p36_lamq.h"

/* Code tables for nvfp4r.  luts.safetensors carries only the LM/RTR tables,
 * so the E2M1/E4M3 grids live here (same values as format_metadata.py). */
extern const float p36_lamq_ref_e2m1[16];
extern const float p36_lamq_ref_e4m3[256];

/* One packed matrix, however it was reached (dense linear or expert side). */
typedef struct {
    uint32_t fmt;
    uint32_t rows, cols;
    const uint8_t *codes;
    const uint8_t *scales;       /* f16 row scales: rtr and lm formats only */
    const uint8_t *block_scales; /* nvfp4r: [rows, cols/16] E4M3 */
    const float *outer;          /* nvfp4r: one f32 */
    const int8_t *s_blk;         /* nvfp4r: 16 block signs */
    const int8_t *s_in;          /* [+/-1, cols], NULL when absent */
    const int8_t *s_out;         /* [+/-1, rows], NULL when absent */
    const float *lut;
} p36_lamq_packed;

/* F32 LUT for `fmt` out of the container's single LUT blob; NULL for the
 * formats that have no table (fp16, nvfp4r). */
const float *p36_lamq_ref_lut(const p36_lamq *m, uint32_t fmt);

/* Fill `p` from an expert side: codes/scales come from the packed or cold
 * buffer the descriptor names, signs from the layer sign block. */
bool p36_lamq_ref_packed_from_side(const p36_lamq *m, const p36_lamq_expert_table *t,
                                   const p36_lamq_side *side, p36_lamq_packed *p);

/* Fill `p` from a dense linear. */
bool p36_lamq_ref_packed_from_linear(const p36_lamq *m, const p36_lamq_linear *lin,
                                     p36_lamq_packed *p);

/* Decode one row of `cols` elements. */
bool p36_lamq_ref_decode_row(const p36_lamq_packed *p, uint32_t row, float *dst);

/* Decode the whole matrix, row-major with `cols` contiguous.  `out` must hold
 * rows*cols floats. */
bool p36_lamq_ref_decode(const p36_lamq_packed *p, float *out);

/* y[rows] = W @ x, decoding W on the fly. */
bool p36_lamq_ref_matvec(const p36_lamq_packed *p, const float *x, float *y);

/* rotate in, matvec, rotate out: exactly what a kernel's GEMV computes. */
bool p36_lamq_ref_gemv(const p36_lamq_packed *p, const float *x, float *y);

/* In-place normalized (1/sqrt(n)) Walsh-Hadamard transform; n must be a power
 * of two.  This is the reference codec's `fwht`. */
void p36_lamq_ref_fwht(float *v, uint32_t n);

/* Full dense linear including the stage-4 row scale and LoRA. */
bool p36_lamq_ref_linear(const p36_lamq *m, const p36_lamq_linear *lin,
                         const float *x, float *y);

/* One expert side (gu or dn) with its own input and output sign rotations. */
bool p36_lamq_ref_expert_side(const p36_lamq *m, const p36_lamq_expert_table *t,
                              const p36_lamq_side *side, const float *x, float *y);

/* Token embedding / LM-head row, decoded and rotated out with the bucket's
 * `s_in` (the packs store rows already in trellis order, so the row rotation
 * that a matvec would apply to the output is the row's own decode step). */
bool p36_lamq_ref_rows_row(const p36_lamq *m, const p36_lamq_rows *r,
                           uint32_t row, float *out);

/* PLE n-gram row: pread the packed row, decode it and rotate it out with the
 * bucket's `s_in`.  `raw` must hold at least the bucket's row_bytes. */
bool p36_lamq_ref_ple_row(const p36_lamq *m, uint64_t row, uint8_t *raw,
                          uint32_t cap, float *out);

#endif
