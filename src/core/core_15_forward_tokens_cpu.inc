/* Forward passes (Vulkan and CPU), batched evaluation and speculative-frontier handling.
 * The code lives in the core_15_NN_*.inc slices below, included in their original order (see MAP.md). */
#include "core_15_01_ffn_rope_hadamard.inc"
#include "core_15_02_attn_recurrent_mix.inc"
#include "core_15_03_qwen4_stage_layers.inc"
#include "core_15_04_batch_eval.inc"
#include "core_15_05_forward_logits_spec.inc"
