#ifndef P36_LAMQ_FORWARD_H
#define P36_LAMQ_FORWARD_H

/* Greedy M=1 decode of the LAMQ container, mirroring the qwen4exp graph.
 *
 * The sequencing is src/core/core_15_forward_tokens_cpu.inc:embed -> 40 layers
 * of (PLE on its layer, hyper-connection mix, GDN or full attention, combine,
 * mix, MoE, combine) -> output mixer -> head.  What changes is where the
 * matmuls come from: p36_lamq_gpu_apply_op / apply_expert for the packed
 * weights, the container's steering tensors for the small f32/bf16 ones
 * (router, shared-expert gate, GDN alpha/beta, hyper-connection inject and the
 * output mixer down), and the engine's existing element-wise kernels for
 * everything that is not a matmul.
 *
 * Nothing here touches the GGUF path: the loop is its own entry point, and the
 * engine's forward is not called or modified.
 *
 * The PLE n-gram table stays on NVMe: the active token's 16 rows are pread and
 * decoded on the host with p36_lamq_ref_ple_row, then uploaded as 2048 floats.
 */

#include <stdbool.h>
#include <stdint.h>

#include "p36_lamq_gpu.h"
#include "p36_lamq_model.h"

typedef struct p36_lamq_session p36_lamq_session;

/* Stage slots for the diagnostics and the timing breakdown. */
enum {
    P36_LAMQ_STAGE_EMBED = 0,
    P36_LAMQ_STAGE_PLE,
    P36_LAMQ_STAGE_MIX,
    P36_LAMQ_STAGE_GDN,
    P36_LAMQ_STAGE_ATTN,
    P36_LAMQ_STAGE_MOE,
    P36_LAMQ_STAGE_HEAD,
    P36_LAMQ_STAGE_COUNT,
};

typedef struct {
    /* Decode progress. */
    uint32_t steps;
    double stage_ms[P36_LAMQ_STAGE_COUNT];
    /* Largest |value| seen per stage over the last step, for the NaN hunt. */
    float stage_absmax[P36_LAMQ_STAGE_COUNT];
    uint32_t stage_bad[P36_LAMQ_STAGE_COUNT];   /* non-finite elements */
} p36_lamq_session_stats;

/* `kv_cap` is the number of positions the attention cache holds. */
bool p36_lamq_session_open(p36_lamq_session **out, p36_lamq_gpu *g, uint32_t kv_cap,
                           char *err, size_t errlen);
void p36_lamq_session_free(p36_lamq_session *s);

/* Decodes one token at `pos`, leaving the vocabulary-ordered logits in
 * p36_lamq_logits().  `trace` prints the per-stage norm/min/max/NaN line for
 * this step (trap 4). */
bool p36_lamq_step(p36_lamq_session *s, uint32_t token, uint32_t pos, bool trace,
                   char *err, size_t errlen);

/* Batched M>1 prefill of `n_tok` tokens starting at `pos0`, leaving the final
 * token's vocabulary-ordered logits in p36_lamq_logits(). */
bool p36_lamq_prefill(p36_lamq_session *s, const uint32_t *tokens, uint32_t n_tok,
                      uint32_t pos0, char *err, size_t errlen);

const float *p36_lamq_logits(const p36_lamq_session *s);
const p36_lamq_session_stats *p36_lamq_session_get_stats(const p36_lamq_session *s);

#endif
