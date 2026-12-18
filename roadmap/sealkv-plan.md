# SealKV for Qwen4 (BC-250 Vulkan) — design plan

Source: SealKV, arXiv 2612.02036; reference code `Dao-AILab/sealkv-kv-quant-inference`
(read 2026-12-17: `sealkv/codebook.py`, `trellis_ref.py`, `codec.py`, `bits.py`,
`csrc/rocm/encode.hip`). Branch `feat/sealkv`, worktree `.worktrees/sealkv`. Log: `roadmap/sealkv-log.md`.

## What the Qwen4 full-attention path looks like today

- 10 full-attention layers (every 4th of 40), 16 Q heads, 2 KV heads, head_dim 256 (GQA-8),
  plus one MTP attention layer.
- Cache: `p36_vulkan_full_attn_cache` per layer, one row per position:
  K q8_0 (544 B) + V q4_0 (288 B) = 832 B/token/layer (default `-ctk q8_0 -ctv q4_0`).
- Store: fused norm+rope+quant (`p36_gpu_rms_norm_rope_qwen_kv_store_quant_tensor_at`).
- Attention: `pos + n_tok <= 2048` → dense `p36_gpu_attn_decode_tensor` (many kernels);
  beyond → QSA: `qsa_score` + `qsa_topk` (exact top-512 four-token blocks; selects every
  block while `n_full <= 512`) + `qsa_attn_pf_gqa8` (prefill) / `qsa_attn_dec_gqa8` (decode
  and MTP verify, split-K + `attn_combine`). Both GQA-8 kernels read the KV cache in one place
  only: `stage_kv_seg()` stages 16 keys × 256 dims into LDS as f16.
- The QSA indexer keeps its own pooled key cache (`qsa_kpool_q8`); SealKV does not touch it,
  so `qsa_topk` selection stays bit-identical.
- Arbitrary rewinds do not exist (hybrid model: recurrent state cannot rewind). Only the
  speculative-verify tail (≤ 16 tokens) rewinds; everything else rebuilds from 0 or from a
  disk checkpoint.

## Design

**Modes.** `-ctk sealkv4 -ctv sealkv2` = K4V2, `-ctk sealkv2 -ctv sealkv2` = K2V2
(`sealkv4/sealkv4` = K4V4 comes free). New enum values `P36_KV_CACHE_SEALKV4/2`; both K and V
must be SealKV. Only for Qwen4 (`qwen4exp`) on Vulkan, trunk full-attention layers. The MTP
layer cache stays `q8_0/q4_0` (one layer, lagging positions). With SealKV the QSA buffers are
allocated even at ctx ≤ 2048 and SealKV layers always take the QSA kernels: below 2048 keys
the QSA kernels select every block, which is dense attention.

**Constants** (paper values): sink 128 tokens, window W = 256, block B = 16, L = 10, T = 128.
A 256-dim head is coded as two independent 128-dim segments (exactly the reference row format:
128 values, one bf16 scale, one tail-biting trellis row).

**Codec** (bit-for-bit the reference math):
- RHT per 128-dim segment: `x @ H`, `H = WHT128 · diag(s)`, balanced ±1 signs from a fixed
  splitmix64 seed per (layer, kv head, segment). Same H for K and V. q is rotated in-kernel
  (subgroup WHT), the attention output is un-rotated in-kernel before the output gate (prefill)
  or before the split-K partial is written (decode; combine is linear).
- BMS: fp32 pairwise-tree mean over the 16 tokens, INT4 offset-binary per channel,
  `mus = bf16(max|mu| / 7)`, `mu_hat = mus * (u - 8)`.
- Residual `x - mu_hat`, per-token population std, `w = f16(x * (2/std))`, scale `bf16(std/2)`.
- CPTC L=10 codebook: 1,024 entries rebuilt from the hash construction (`build_codebook`),
  checked against the reference SHA-256; stored as f16 (all values are E2M5, exact in f16).
- Encoder: the reference's two-pass tail-biting Viterbi (`encode.hip`): S = 1024/2^K reduced
  states, fp16 costs (`fma` in f16), ties → lowest (cost, p) / lowest (cost, state).
- Decode: `state[d] = sym[d] | sym[d+1]<<K | ...` (cyclic mod 128, 10 bits),
  `x = cb[state] * scale + mu_hat[d]`.

**Storage** (one GPU tensor per role per layer, so growth/copy stays a byte prefix):

```
[ header: codebook f16[1024] (2 KiB) + RHT signs ]
[ hp rows: (SINK + RING) × 512 f16, rotated     ]   sink rows 0..127, then ring slots
[ sealed blocks: nblk × (16 × row + mean record) ]   block b holds positions SINK+16b ..+15
row:    K4 = 4 seg × 16 words codes + 4 bf16 scales = 264 B;  K2 = 4 × 8 + 2 words = 136 B
record: 4 seg × 128 INT4 means (64 words) + 4 bf16 mus = 264 B
```

K4V2 ≈ 264 + 136 + 2·264/16 = 433 B/token/layer (vs 832: 1.92×); K2V2 ≈ 305 B (2.73×).
RING = round16(W + 32 + prefill chunk) rows (≈ 1.3K rows, ~2.7 MiB per layer per role).

**Seal cadence (stateless).** `bound(p) = p >= SINK + W ? max(SINK, floor16(p − W)) : SINK`.
A forward over `[pos0, pos0+n)`: (1) rotate + store the new rows in the ring; (2) attention
reads positions `< SINK` from the sink rows, `[SINK, bound(pos0))` from sealed blocks, and
`[bound(pos0), pos0+n)` from the ring; (3) seal blocks `[bound(pos0), bound(pos0+n))` from
the ring. No sealed-boundary state is kept: after a speculative rewind the ring still holds the
rows, and a re-seal of the same rows is the same bytes. W ≥ 17 means a rejected draft token is
never sealed.

**Kernels.**
- `sealkv_store.comp`: f32 K/V rows (after norm + rope) → RHT → f16 ring/sink rows.
- `sealkv_seal.comp` (built for K=4 with 64 threads and for K=2 with 256 threads): one workgroup per
  (block, segment, row); computes the block mean (same tree order for all 16 rows), the row's
  residual, std, two-pass Viterbi, packs codes + scale; row 0 also writes the mean record.
- `qsa_attn_pf_gqa8.comp` / `qsa_attn_dec_gqa8` gain a `QSA_SEALKV` build (new `.spv` files):
  q RHT, `stage_kv_seg()` decodes the sink, ring and sealed rows into the same LDS tile, then the output
  is un-rotated. The q8_0/q4_0 SPIR-V is built from unchanged code (`QSA_SEALKV=0`); verify by `.spv`
  checksum against `main`.

**Not supported at first (refused with a message, no silent fallback):** CPU backend, dense
attention (`quality` mode, clover preview), disk KV checkpoints / stage snapshots (save is
skipped and restore is refused when the cache is SealKV), multi-session batched decode.

## Phases and gates

- **A** numpy reference (`tests/sealkv/sealkv_ref.py`): codebook SHA match, exact tail-biting
  vs two-pass, MSE/SQNR on real Qwen4 K/V dumps, zero NaN/inf.
- **B** Vulkan store + seal + attention; parity vs A on a short prompt (codes bit-identical
  where possible, dequant within f16 tolerance).
- **C** q8_0/q4_0 byte-identity vs `main` (SPIR-V checksums + logits/text identity +
  `tests/qsa_determinism.sh` at 8K).
- **Gate** (both packs): eval6 KL vs Q8/Q4 reference, WikiText-2 PPL, pass@1, needles at 64K/131K,
  prefill 2K/8K/32K and decode 2K/32K/131K (MTP off/on), memory at 131K and context ceiling.
