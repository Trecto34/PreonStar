# Roadmap

To-dos at a glance. Details, measurements and acceptance criteria live in
`roadmap/`. Performance verdicts still go to `karpathy/AlreadyTried.md`.

## BasinKV long context (512K → 1M via SSD) — [roadmap/basinkv-long-context.md](roadmap/basinkv-long-context.md)

**Sole goal: fix sparse prefill, and make prefill and decode faster.** Gate and plan in [roadmap/basinkv-long-context.md](roadmap/basinkv-long-context.md) (top section).

- [x] Harness root cause: mid-word needle splice made both arms loop (`9914ade`); fixed prompts give dense 6/6
- [x] Decode topk default 30 → 64 (`1607b40`); dense prefill BasinKV passes the recall gate
- [x] Fidelity probe `--force-tokens` + `tests/basinkv_probe_compare.py` (`032754b`)
- [x] V2 measured: sparse prefill at 240 blocks, 2/3 seeds (seed 5 stuck in thinking, same settings pass with dense prefill)
- [~] F1 (re-opened 2026-12-03: with deterministic top-k, seed 5 fails; see roadmap) First full-attention layer dense during sparse prefill (upstream `dense_first_n_layers=1`): seeds 4–6 recall 6/6, prefill 537–552 t/s, decode 78–80 t/s (roadmap F1 table)
- [ ] F2 Re-opened:  per-layer prefill probe (dense vs sparse KV/logits, teacher-forced with `--force-tokens`) to find where the error enters
- [x] F3 Two dense full-attention layers (`P36_INK_PF_DENSE_FIRST=2`) + chunk 2048: seeds 4–6 recall 6/6, prefill 506–520 t/s, decode 77 t/s (roadmap F3a). Was: prefill selection budget and window (local window, union tokens, sinks), seed 5 first
- [>] F4 Delayed (gate already met at ≥500 t/s):  sparse prefill ≥ 550 t/s at 112K on the passing configuration; profile dense vs sparse kernels
- [ ] F5 Decode: stay ≥ dense (60–62 t/s) on the passing configuration
- [ ] F6 Default switch, last: `--basinkv-nvme` stops enabling sparse prefill until F1–F5 pass (Q1), then sparse becomes default only on a passing gate

- [x] Q2 exact paged prefill (D2, `538f17f`): evicted blocks read from NVMe in logical order; step 0 bit-identical to dense with 10,904 evictions (roadmap Q2 status). 228K needle run delayed until P2/P3 speed up long prefill
- [x] P1 Pool sized to the context by default, capped at MemAvailable − 1.5 GiB: 106K never evicts, 535 / 76 t/s on the NVMe arm (uncommitted)
- [x] P2 Prefill chunk 2048 under eviction: 441 → 494 t/s at 0→56K, Δ = 0 at step 0; fixed an io_uring write-drain hang that hit every `--basinkv-nvme` run with chunk > 1024
- [~] P3 Prefill read-ahead per chunk (uncommitted; 485 t/s evicting at 106K, still 18.5 s of waits: needs a worker thread)
- [ ] P4 Optional: Q2 tile 128 → 512 blocks
- [-] Rejected: per-block write durability for Q2 reads (no writes in flight during the tile loop)
- [x] Deterministic BasinKV top-k (`c09ab6c`, no atomics): sparse prefill and decode bit-identical run to run
- [ ] K SealKV-style KV compression, after S2 (roadmap Phase K: capacity ~2×, no prefill speedup; K0 measurement first)

Phase E, speed under eviction toward 1M (roadmap Phase E; done so far, uncommitted: staged exact sparse prefill 360 → 485 t/s evicting, `--basinkv-head-fetch` decode 29 → 43 t/s in the worst window, all exact):
- [ ] E1 Sticky capped selection `--basinkv-sticky C` (upstream delta select, was Q5): bounds SSD reads per token; target ≥ 60 t/s decode under eviction
- [ ] E2 Dense-first layers kept resident (K2V2 from Phase K makes room at 1M) + P3 read-ahead worker
- [ ] E3 Prefill chunk 2048 under the pager by default

Phase P, prefill speed at 1M (last):
- [ ] P-1 Prefix/session reuse from NVMe (= C3): ~15–30 s reload instead of ~1 h prefill, exact
- [ ] P-2 Packed-fp16 dense-attention kernel: up to ~2× on the dense layers (parity + recall gate)
- [ ] P-3 Dense layers over the last ~128K only (quality trade)
- [ ] P-4 One dense layer (failed recall at 112K; only with new evidence)

Parked until the gate passes (reference in the roadmap file): Q3 strict decode, Q5 sticky working set, C2 two-level index, C3 prefix cache, S1–S4 context ladder 256K → 512K → 1M, V1 attention precision.

## f16 attention — [roadmap/attention-f16.md](roadmap/attention-f16.md)

- [x] Step A: f16 K/V staging in prefill FA LDS (`670febe`, default on)
- [x] Step B: packed-f16 PV math (`96a78f5`; kernel -10%, MoE +1.45% at 8k)
- [ ] Step C: packed-f16 QK math — **delayed**: f16 products push error > 2e-3 for a -7% kernel; needs an f32-accumulating dot2
- [x] Step C.1 (`78bb5d6`): dense gqa6 VGPR relief — 2 rows/lane: 256→128 VGPRs, kernel −11..−14%, bit-identical; whole model +0.4% at 16k
- [x] f16 K/V staging in `attn_decode_fa` (`4328c72`, default on; kernel −19% MoE 32k / −33% dense 16k, MoE 16k decode +2.13%)
- [x] Whole-model prefill at 16k+ (`724f250`; dense 0..16k attention 13.1% of GPU; MoE Axion `0..16k` +6.33%, `16k..32k` +12.87%)
- [x] NLL check on the other FA-path models (`a343f1a`; `Apex`, `Ornith`, `Qwen3.6-35B-A3B`: 0 non-finite, drift in line with f32 reorder control)
- [x] Update README long-context table (`532c53d`; Axion 8k/16k/32k prefill 803/690/537 t/s, decode 82.6/76.6/64.9 t/s)
- [ ] Confirm `v_fma_mix_f32` in the ISA
- [ ] Double buffering (low value; revisit if load time grows)

## Workload-specific MoE expert pruning — [roadmap/moe-expert-pruning.md](roadmap/moe-expert-pruning.md)

- [ ] Complete the routing profiler (resident path, router weight, mergeable)
- [ ] Diagnostic expert mask `P36_MOE_EXPERT_MASK`
- [ ] Offline pruning tool `gguf-tools/prune-experts`
- [ ] Engine audit for `expert_count != 256`

## Decode synchronisation — `karpathy/AlreadyTried.md` (2026-11-17 hazard barrier)

- [x] Hazard barrier carries TRANSFER masks only when a copy is pending (`6c5f966`; +3.98% MoE / +1.35% dense decode)
- [x] Dst-only barrier form (`234b660`; 1.90 vs 2.25 us/barrier; +1.55% MoE decode) — relies on GFX10 L2 coherence, re-check after Mesa upgrades
- [x] Last-workgroup ticket on the MoE down sum — **rejected**, -2.14% decode (per-workgroup atomic costs more than the 80 barriers it removes); router matvec -> top-k ticket untried
- [x] Counter-chained dispatches / persistent per-layer kernel / router ticket — **rejected by probe** (25 / 6.5 / 27.7 us per link vs 3.7-4.3 for dispatch + barrier)

## Decode kernels

- [x] Q4_K decode at 1 row per workgroup (+1.37% MoE decode, bit-identical; dense neutral)
- [x] IQ3_XXS MoE down sum-decode on the gate/up lane map (+4.70% MoE decode, reordered sums, NLL-checked)
- [x] Q3_K down: bytes preloaded + 4 rows per workgroup instead of the lane map (-60% kernel, +0.72% MoE decode, bit-identical)
- [x] IQ3_XXS MoE down sum-decode, 4 rows per workgroup sharing activations (+4.20% MoE decode, bit-identical)
- [x] Activation sharing for the IQ2_S / IQ2_S+IQ2_XXS gate-up decode kernels (+1.76% MoE decode, bit-identical)
- [x] `add_rms_norm_q8_k` fp64 divisions on one wave (-30% kernel, +0.78% MoE decode, bit-identical)
- [x] Decode after a chunk-1024 prefill 23% slow: scratch pool kept prefill-sized buffers, decode allocated host memory every token — fixed (decode 76 -> 99 t/s at chunk 1024, bit-identical)
- [x] Same fp64 hoist in the other small decode kernels — **closed**, no second case (route_reduce is latency, not fp64: 64-thread groups 0%, native fma -7% kernel)

### Next decode items and their gates

Every item: a kernel-level win in a 63-token `P36_VK_PROF_KERNEL` window (2 runs
per arm, same binary or `P36_SHADER_DIR`), then `bench_ab.sh` 3 interleaved reps
(ctx 1024, gen 64) with clean decode separation; stop and reject on a >5% first
pair. **Bit-identical** items need byte-identical `--dump-logprobs` vs HEAD on
Axion + one more NanoPlus file; `5008064` and `582e1ff` were kept on kernel win +
clean separation with the decode median under 1.25% (**owner to confirm** that
as the bit-identical gate). **Reordered-sum** items also need the frontier NLL
check (`3ade95c` protocol) and the 1.25% median. No LFM2 runs; 14 GB MiniPlus
files only with memory headroom.

- [x] Fuse `moe_down_route_reduce` into `ffn_tail` — 40 dispatches/token removed (`moe_down_route_reduce_tail`, −20.7% combined kernel GPU time, +0.65% Axion decode, 6/7 pairs positive, bit-identical on Axion + Qwen3.6)
- [ ] IQ3_XXS gate/up decode, 4 rows per workgroup — 4 layers on every NanoPlus file, 175 us/token at ~148 GB/s, est. −15% kernel. Gate: bit-identical; kernel win only (≈0.2% decode is below A/B resolution).
- [ ] Q3_K gate/up decode, preloaded bytes as `582e1ff` — 20 layers on MiniPlus, 8 on LFM2.5. Gate: bit-identical. **Blocked:** no runnable test model (LFM2 off-limits, MiniPlus has no memory headroom); needs an owner call.
- [ ] IQ2_S / IQ3_S down (Qwen3.8-IQ2_M: 37 / 3 layers) — preloaded bytes first (bit-identical gate); the lane map only if that falls short (NLL gate).
- [x] Q4_K trunk decode — read precomputed `q8_K` `bsums`, `unpackHalf2x16` d/dmin, direct word scale unpack, stream `q8` words for `ROWS=1` (`dense_q4k_decode_r1` −16.1% kernel, Axion decode **103.89 → 108.34 t/s, +4.28%**, clean separation, bit-identical on Axion + Qwen3.6)
- [x] `matmul_f32_fast` decode 4× unroll (router `256×2048`, shared gate `1×N`, `ssm_alpha/beta`) — −44.1% kernel (`43.7 → 24.4 ms`), Axion decode **108.77 → 110.44 t/s (+1.54%**, clean separation, bit-identical on Axion + Qwen3.6)
- [x] `router_topk` single-wave64 zero-barrier + parallel lanes `0..7` `exp`/`ddiv` — −40.5% kernel (`13.0 → 7.7 ms`), Axion decode **110.21 → 110.55 t/s (+0.31%**, 4/5 pairs positive, bit-identical on Axion + Qwen3.6)
- [x] Q6_K trunk/lm_head decode (`dense_q6k_decode.spv`, `-DP36_Q6K_ONLY=1`, branchless `uint16_t` loads + precomputed `q8_K` `bsums`, `48 VGPRs`, `20` subgroups/SIMD, `3.0 KB` vs `21.8 KB` uber-shader) — kernel **264.5 → 243.8 ms (−7.9%)**, MiniPlus-R2 2k decode **78.17 → 78.92 t/s (+1.14% median, 3/3 pairs positive, clean separation `min 78.77 > max 78.18`, byte-identical)**
- [x] `inkling2_attn_decode` long-context speedup (`blk32` 32-token contiguous KV blocks `[slot>>5, kvh, slot&31]` for full-attention layers + `far_split` fast path + `Q4_1` IEEE-754 `0x64006400` f16 unpack/`v_pk_fma_f16` Q·K/`v_fma_mix_f32` P·V + rescale-only `[[branch]]` + `4.6 KB` LDS + `wave32`) — 32k kernel **160.6 → 116.4 ms (−27.5% total, −34% full-attn, marginal 16k→32k bandwidth 158 → 265 GB/s)**, 32k no-profiler decode **68.37/68.12 → 71.28/70.68 t/s (+4.0%, clean separation)**; 8k–16k frontier NLL bit-exact (`dNLL +0.0000`, `17/17` top-1, `0` non-finite), `Q8` 16k decode `8/8` match, verbatim 19k needle recall on `Q4_1`
- [x] Q4_K decode shape-aware row count (`out_dim >= 4096 || (out_dim >= 2048 && in_dim <= 512) → 4 rows`, else 1 row) — `2048×8192` −8.6%, `512×2048` −7.4%, Axion decode **109.44 → 111.78 t/s (+2.14%**, 5/5 pairs positive, bit-identical on Axion + Qwen3.6)

## Prefill kernels

- [x] `inkling2_attn_prefill` `BQ=16` (512 threads = 16 half-waves, 2 WGs/CU = 1,024 threads/CU, `64 VGPRs`, `28.2 KB` LDS, `16` subgroups/SIMD, 2× less KV DRAM reads & dequants, direct `kvq4_u2` packed-f16 unpack, `blk32` contiguous full-attn `FETCH_TILE`) — clock-normalized kernel **−9.1% at 16k**, **−7.2% at 32k** (`14.35 s`); thermally-settled 32k prefill **542.95/543.22 → 549.63/573.72 t/s (+1.2–5.6%)**; combined Lever D+A at 64k (`ctx=65536`, `gen=128`): prefill **448.0 → 453.0 t/s (+1.1%)**, decode **59.36 → 64.06 t/s (+7.9%)**; 8k–16k NLL **1.9616** (`med dNLL -0.0000`, `9/17` better, `0` non-finite)
- [x] Inkling-2-Mini affine `Q4_1` KV cache default (`80 B/head` = `640 B/row`, `inkling2_{conv_kv_store,attn_decode,attn_prefill}_q4.spv`; `P36_INK_KV_Q8=1` / `P36_INK_KV_F16=1` overrides) + fixed `core_04` Inkling-2 KV estimator — **−41.2% KV VRAM** vs `Q8` (**−68.8%** vs `F16`; 32k context buffers `1,425 → 614 MiB`), neutral speed at 32k (`539 vs 540 t/s` prefill, `68.2 vs 68.3–69.0 t/s` decode), real 8k–16k NLL **2.0108** (`med dNLL -0.0000`, `9/17` better, `17/17` top-1 match, `0` non-finite) + verbatim 19k needle recall
- [x] `dense_q6k_mmq` (specialized 256-thread `64×128` `4×4` wave32 Q6_K MMQ, `uint16_t` loads, pre-scaled `q6_ds`, `VGPRs 96→64`, `Subgroups/SIMD 8→16`, bit-identical `max_abs = 0`) + `matmul_q8_0_mm_f16` (token-packed 256-thread `128×64` `4×4` wave32 Q8_0 MM, `VGPRs 120→64`, `Subgroups/SIMD 8→16`) — clock-normalized at 16k on MiniPlus-R2: `dense_q6k_mmq` **−17.3%** (`2,957.9 ms`), `matmul_q8_0_mm_f16` **−30.3%** (`942.0 ms`), combined **−4.25% total GPU time**; 2k prefill **729.6 → 758.2 t/s (+3.9%)**, steady-state `16k→32k` **467.3/473.5 → 480.5/481.0 t/s (+1.6–2.8%)**; real 8k–16k NLL **1.9582 vs ctl 1.9723** (`12/17` better, `0` non-finite), closer to `--quality` f32 on both MiniPlus-R2 and Sage (Qwen3.6)
- [x] `inkling2_attn_prefill` LDS aliasing (3 WGs/CU, 84 VGPRs, 18.9 KB LDS) + 8-byte `uvec2` `sh_kv` + pre-decoded `V` + 8-key packed-f16 `P·V` (`v_pk_fma_f16`) — kernel **5,222 → 4,429 ms (−15.2%)** at 16k on MiniPlus-R2; `16k→32k` prefill **+4.9–5.0%** (`436.2/425.1` → `452.3/446.0 t/s`), real non-repeating 8k–16k NLL **1.9723 vs ctl 1.9966 / f16ref 1.9835** (`17/17` top-1 match, `0` non-finite)
- [x] `matmul_bf16` 8-token prefill build (`matmul_bf16_t8`, `P36_VK_BF16_T8`, bit-identical): one workgroup per (row, 8 tokens) instead of per (row, token), kernel 272.3 -> 115.9 ms, Inkling-2 GSQ-RCO-IQ3_S prefill **681.43 -> 725.65 t/s (+6.49%**, clean separation), MiniPlus-R2 null control -0.33%, frontier logits md5-identical at 2k/4k/8k
- [x] `moe_down_gemm` `BM=128` (8-row × 2-slot tile, 64 VGPRs, 10.7 KB LDS, 16 waves/SIMD) + aligned 16-bit IQ3_XXS/Q3_K loads — `moe_iq3xxs_down_gemm` −7.8%, `moe_q3k_down_gemm` −21.1% (combined −9.6%), Axion 4k chunk-1024 prefill **1039.93 → 1060.95 t/s (+2.02%**, 4/5 pairs positive, bit-identical on Axion c1024/c64 + Qwen3.6)
- [x] `dense_kquant_mmq` transposed `buf_b` (`B_STRIDE=64`) + swizzled `f16vec4 buf_a` + `uvec4 b16` + aligned Q4_K word loads — VGPRs 120→96, LDS 15.9→14.8 KB, `dense_kquant_mmq` −8.5% (Q4_K −8.9%, Q6_K −4.3%), Axion 4k chunk-1024 prefill **1052.55 → 1079.75 t/s (+2.58%**, 4/5 pairs positive, bit-identical on Axion c1024/c64 + Qwen3.6)
- [x] `recur_conv_silu_decode` hoisted `k[4]` + 32-token Y-tiled prefill (`gy=(n_tok+31)/32`) + `cache_conv` copy — kernel **83.0 → 22.4 ms (−73.2%)**, Axion 4k chunk-1024 prefill **1073.18 → 1090.86 t/s (+1.65%**, 4/5 pairs positive, bit-identical on Axion + Qwen3.6)
- [x] `recur_norm_gate` single-wave64 zero-barrier + single `state[]` load (`width==128`) — kernel **53.6 → 16.8 ms (−68.7%)**, Axion 4k chunk-1024 prefill **1082.29 → 1092.63 t/s (+0.96%**, bit-identical on Axion + Qwen3.6)
