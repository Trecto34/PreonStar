# PreonStar & BCQ Quality / Speed Bottleneck Tracker

- **Branch / Worktree:** `opt/preonstar-20261213` (`/home/server/q36/.worktrees/preonstar-opt`)
- **Base commit:** `67dd52b` (`main`)
- **Hardware:** AMD BC-250 (RADV GFX1013, 40 unlocked CUs, 437.5 GB/s measured seq GDDR6 read, 14.84 GiB usable UMA)
- **Active model:** `swift-qwen4-35b-a3b-bcq-v3` (`11.80 GiB` GPU resident, `q8_0/q8_0` KV, `q8_0` PLE)
- **Scope:** Working through **PreonStar (`PS-*`) ONLY** in this worktree. All **BCQ (`BCQ-*`)** items are logged here and deferred for a later quantizer/packer pass on the RTX 3080.

---

## Baseline (HEAD `67dd52b`, unprofiled, `swift-qwen4-35b-a3b-bcq-v3`, `-ctk q8_0 -ctv q8_0`)

| Metric | Baseline (`67dd52b`) | Practical Ceiling (85% BW) | Notes |
|---|---:|---:|---|
| 2K plain decode (`M=1`) | 96.6 t/s (10.35 ms) | 158.1 t/s (6.33 ms) | `p36-bench -n 64` |
| 8K plain decode (`M=1`, QSA) | 94.2 t/s (10.62 ms) | ~155 t/s | `p36-bench -n 64` |
| 2K MTP `d5m1` decode (greedy) | 143.8 t/s (6.96 ms) | ~339 t/s (a=3.6, dedup) | `p36-bench -n 128` |
| 8K MTP `d5m1` decode (greedy) | 123.1 t/s (8.13 ms) | ~310 t/s | `p36-bench -n 128` (−14.4% vs 2K) |
| 8K prefill (`chunk=1024`) | 987.1 t/s *(915.3 @ 512)* | ~1,150–1,350 t/s | `qsa_attn_pf_gqa8` = 15.0% of 8K prefill |

---

## Active Queue — PreonStar Engine (`PS-*`)

### Track A — Correctness, Sync & Numerical Quality

| ID | Priority | Title | Location | Status | Commit / Evidence |
|---|---|---|---|---|---|
| **PS-01** | P0 | Missing compute sync (`COMPUTE_SHADER_BIT` / `SHADER_READ\|WRITE`) before `p36_vk_hazard_reset()` in `p36_gpu_tensor_fill_zero` | `src/vulkan/vk_06_prof_report.inc:701-712` | DONE | Mirrored `p36_gpu_tensor_copy` dst stage/access masks; `test_qwen4_kernels` PASS |
| **PS-02** | P0 | Mid-block `p36_vulkan_spec_rewind` does not restore MTP layer-40 `qsa_kraw_tail[P36_N_LAYER]` | `src/core/core_15_forward_tokens_cpu.inc:3318-3332` | DONE | Restored `qsa_kraw_tail[P36_N_LAYER]` and replayed `[1..keep_n-1]` MTP slice on rewind |
| **PS-03** | P0 | Unscaled FP16 inner accumulators (`f16vec2 a[4]`) in BCQ MoE decode `dot_pv`/`dot_nf4` + missing `pv3` unit test coverage | `vulkan/bcq_moe_gate_up.comp:51-86`, `vulkan/bcq_moe_down.comp:60-95`, `tests/test_bcq_moe_grp.c:249-253` | PARTIAL (test DONE, FP32 REJECTED) | `pv3` test added & PASS; FP32 `vec2` regressed `gate_up` `73.4→76.0 ms` (+3.5%); `pv3` LDS+`xv` streaming regressed `73.5→81.4 ms` (+10.7%, bank conflicts + lost VMEM batching) — reverted shaders |
| **PS-04** | P1 | Latent safety fixes: clear `x16_src_root = NULL` on `x16_buf` realloc; hoist `cb` loads above `row >= N` early return in `bcq_moe_down.comp`; fail loudly instead of silently skipping `codebook_overrides`/`nf4_levels` in `core_bcq.inc`; bounds-check BCQ PLE offsets | `src/vulkan/vk_16_bcq.inc:615-621`, `vulkan/bcq_moe_down.comp:101-108`, `src/core/core_bcq.inc:920-941,1506-1520` | DONE | All 4 safety guards landed; `test_bcq_moe_grp` (incl. `pv3`) & `test_qwen4_kernels` PASS |
| **PS-05** | P1 | Grouped MoE prefill FP16 full-K accumulation (post-revert `85cbe97`): split `BN = 64 → 32` to restore FP32 outer accumulators (`2e-3` parity) without RDNA1 VGPR cliff | `vulkan/bcq_moe_gate_up_grp.comp`, `vulkan/bcq_moe_down_grp.comp`, `vulkan/bcq_moe_tiles.comp` | REJECTED | Parity improved 8.2× on `gate_up` (`9.84e-3 → 1.21e-3`) & 3.4× on `down` (`3.41e-3 → 9.94e-4`), but splitting `BN 64→32` adds +33% tiles and re-reads weights for >32-tok experts: `gu_grp 1326.4→1644.8 ms` (+24.0%), `dn_grp 696.8→874.3 ms` (+25.5%), 8K pf `1032.9→974.9 t/s` (−5.6%) — reverted |
| **PS-06** | P2 | `qsa_pool_qrope.comp` single FP32 scale across all 128 dims (vs per-32-dim `Q8_0` blocks); `ple_conv1d.weight` F32→BF16 truncation; `ple_image_id` unused in `p36_qwen4_ple_rows()` | `vulkan/qsa_pool_qrope.comp:119-142`, `src/core/core_bcq.inc:1503-1504`, `src/core/core_15_forward_tokens_cpu.inc:1433-1456` | OPEN | — |
| **PS-07** | P2 | GDN FP16 recurrent state chunk-size non-invariance (rounds per-128-tok prefill vs per-1-tok decode; validate at 32K–64K needle/reasoning — already measured KL-neutral at 2K with −3.1% speed in E2) | `src/core/core_12_cpu_runtime_free.inc:449-454`, `vulkan/delta_net_decode_reg.comp:80-81` | DEFERRED (2K E2 rejected) | — |

### Track B — High-ROI Quick Speed Wins (C Runtime, MTP, Server, Shaders)

| ID | Priority | Title | Location | Status | Commit / Evidence |
|---|---|---|---|---|---|
| **PS-08** | P0 | `bcq_dense_q8r_mm.comp` wastes ~50% FMAs on 124 dummy rows of tile 2 across 80× `hc_down_inject` (`N=260`) & `in_proj_a/b` (`N=32`) → guard FMA block with `if (out_row0 < pc.N)` | `vulkan/bcq_dense_q8r_mm.comp:131-154` | REJECTED | Flat in 8K ABBA (`1047.0` vs `1047.7 t/s`); wave 0 still runs full FMAs to the WG barrier |
| **PS-09** | P0 | Bucketed `lm_head_cold` (`nf4b`, 176.6 MiB) runs `BM=1` at `M=2, 3` verify (re-reading 176.6 MiB 2×–3× from DRAM) → lower threshold to `M >= 2u` | `src/vulkan/vk_16_bcq.inc:851` | REJECTED | (also flat on canonical security-prompt bench: 2K `146.4` vs `147.5`, 8K `132.97` vs `132.97`) `nf4b` `BM=8` gate `M>=4→2` + `qsa_score_m8` gate `bm_tot>=4→2`: flat in 8K MTP d5m1 ABBA (ctl `142.8/145.1/143.9/143.7` vs cand `144.6/146.6/140.3/141.2` t/s); with `--mtp-draft 5` verify is rarely M=2–3 — reverted |
| **PS-10** | P0 | Wire `bcq_moe_reduce_tail` into `use_grp` prefill path (eliminates 40 `ffn_tail` dispatches/barriers + 320–640 MiB DRAM traffic/chunk) | `src/vulkan/vk_16_bcq.inc:1070-1077`, `src/core/core_15_forward_tokens_cpu.inc:459-467` | DONE | 100% bit-exact 8K logits (`max_abs=0.0`), −320 dispatches & −320 barriers across 8K prefill (`ffn_tail` eliminated) |
| **PS-11** | P0 | `--ban-text` defeats GPU `topk64.comp` + 2 MB CPU `memset` guard + duplicate `p36_qwen4_mtp_prefill_kv` on `P36_DR_PLAIN_GATED` | `src/core/core_18_session_free.inc:735-746`, `src/core/core_17_sample_top_p_min_p.inc:72-88`, `src/core/core_19_mtp_timing_report.inc:439-470,1281-1289` | REJECTED | Both v1 (GPU bias+topk64: `97.71` vs `99.96 t/s` plain, `133.75` vs `134.19` MTP; extra GPU fence drain > UMA memcpy) and v2 (2 MB memset guard + skip dup MTP KV: `96.42` vs `98.15` inside ±2.5 t/s server-launch jitter) failed speed gate. Reverted; 100% token-identical (`6/6`) verified |
| **PS-12** | P1 | Fix post-image `rope_delta != 0` fallback to serial `kv_store_quant.comp` (add `rope_pos0` push constant to fused `rms_norm_rope_kv_qwen{,_quant}.comp`) + raise `P36_VK_WRITTEN_CAP` (`64 → 128`) for 71 MTP snapshot copies (`--mtp-draft` confirmed intentional burst-size convention) | `vulkan/rms_norm_rope_kv_qwen{,_quant}.comp`, `src/vulkan/vk_05_*.inc`, `src/vulkan/vk_10_*.inc`, `src/vulkan/vk_01_prof_reset.inc:451`, `src/core/core_15_forward_tokens_cpu.inc:776-802` | DONE | Added `_at(..., rope_pos0)` wrappers + `rope_pos0` push constant so post-image text stays on fused KV store; raised `P36_VK_WRITTEN_CAP` 64→128; 8K logits **100% bit-exact** (`max_abs=0.0`), `test_norm_rope_kv` + `test_qwen4_kernels` + `test_bcq_moe_grp` PASS |
| **PS-13** | P1 | Startup & I/O: add persistent `VkPipelineCache`, prewarm BCQ/Qwen4/QSA pipelines at load, widen KV disk cache save/restore chunks from 16–64 KiB to 1–4 MiB | `src/vulkan/vk_02_use_attn_qtile2.inc:718`, `src/vulkan/vk_06_prof_report.inc:878-916`, `src/core/core_19_mtp_timing_report.inc:1676-1787` | OPEN | — |

### Track C — Structural / Heavy Kernel Speed Wins (QSA, MoE Decode/Verify, PLE, HC)

| ID | Priority | Title | Location | Status | Commit / Evidence |
|---|---|---|---|---|---|
| **PS-14** | P0 | Rewrite `qsa_attn_pf_gqa8.comp` (currently **15.0% of 8K prefill**, 6.7× slower/dispatch than dense FA: 4 keys/iter, 1,024 barriers/WG, scalar 32× scale re-reads, 1 tok/WG) | `vulkan/qsa_attn_pf_gqa8.comp:46-160` | DONE | `BK=16` tiled `f16vec4` LDS + coalesced `load16`/`unpack8` + FP32 QK + 8-key packed-f16 PV: kernel **`1229.8 → 513.1 ms` (2.40× faster)**, 8K prefill **`1021.9 → 1126.8 t/s` (+10.3%)**; all 4 KV dtypes parity `rel_rms <= 4.9e-4`; 16-frontier 2K–32K NLL vs control: mean dNLL `-0.045`, 8/7 worse/better, top-1 14/16, within the control-vs-control chunk-512 null (KL `0.50` vs `0.37`) |
| **PS-15** | P0 | Optimize QSA decode/verify long-context path: GQA-8 KV sharing in split-K decode (`qsa_attn_dec_gqa8.spv`, `spans=16`, FP32 PV; 8× less KV cache bandwidth) + coalesced subgroup-scan `qsa_topk.comp` | `src/vulkan/vk_15_qwen4.inc:336-393`, `vulkan/qsa_attn_pf_gqa8.comp`, `vulkan/qsa_topk.comp` | DONE | Part 1 (`7fece42`, `qsa_attn_dec_gqa8.spv`): kernel **`43.36 → 17.91 ms` (2.42×)**; 2K plain `+4.0%`, 8K plain **`+5.4%`**, 8K MTP story `+4.3%`; decode PPL `9.5799 → 9.5863`. Part 2 (`qsa_topk.comp`): **100% bit-identical** 8K logits (`md5 6a40932f...`), kernel `35.49 → 28.36 ms` (8K, 1.25×) & **`335.13 → 204.42 ms` (24K, 1.64×)**, 24K plain ABBA **`84.15 → 88.89 t/s` (+5.6%)** |
| **PS-16** | P1 | MoE decode (`pv3` LDS 256 B table + `xv` streaming + hoisted `srow` via `subgroupBroadcastFirst`) + register-blocked small-M (`M=2..8`) MoE expert deduplication for MTP verify | `vulkan/bcq_moe_gate_up.comp`, `vulkan/bcq_moe_down.comp`, `src/vulkan/vk_16_bcq.inc:1025-1128` | OPEN (partly closed) | **LEDGER-CLOSED (dedup half):** see `AlreadyTried.md` 2026-10-27 'MTP verify … gate/up dedupe — REJECTED, neutral'; `pv3` LDS/`xv` half rejected as PS-03. |
| **PS-17** | P1 | PLE NVMe prefetch overlap: issue `MADV_WILLNEED` for verify/draft tokens during MTP drafting (~1.5 ms window vs ~0.3 ms L0), batch prefetches, 4-slot `q4_e_stage` ring to prevent prefill pipeline drains | `src/core/core_15_forward_tokens_cpu.inc:1512-1559,1782-1785` | OPEN | — |
| **PS-18** | P2 | Decode dispatch & barrier cuts: fuse `hc_combine + next hc_norm` (−79 dispatches/barriers), overlap/fuse `bcq_wht32` (alongside `ssm_beta/alpha` & router/shared; fuse into `recur_norm_gate` / `gate_up` epilogue), merge tiny `q8r` dispatches (`router+shexp_gate`, `shared_gate+up`, `in_proj_a+b`), coalesce GDN state in `delta_net_decode_reg`/`delta_net_cols`, combine `head_bucket` + hot-only `FlashHead` | `src/core/core_15_forward_tokens_cpu.inc`, `vulkan/qwen4_hc_*.comp`, `vulkan/delta_net_*.comp`, `src/core/core_bcq.inc:1820` | OPEN (partly closed) | **LEDGER-CLOSED (`hc_combine`+`hc_norm` fusion):** `AlreadyTried.md` 2026-12-04 — kernel win, wall-decode regression. Other sub-items still open. |

---

## Deferred Queue — BCQ Quantizer & Packer (`BCQ-*`, Tackle Later on RTX 3080)

| ID | Priority | Title | Location | Status |
|---|---|---|---|---|
| **BCQ-01** | P0 | P3 allocator catastrophic L36/L37 `down` starvation (254/256 & 255/256 `pv2` due to `raw/raw.sum()` outlier sink), flat layer weighting (`1/40`), stale unrotated-RTN `RATIO` (7.1× `down`/`gate_up` `nf4b` skew), linear `E[w]` vs quadratic `E[w^2]` mass | `~/bcq-quant/code/bcq_quant.py:36-40,469,491-494,672-756` | DEFERRED |
| **BCQ-02** | P0 | `u8_scales` bugs: applied *after* GPTQ & student-stream update (GPTQ never compensates), applied to all trunk tensors despite fp16 trunk packing, `[1, 255]` clamp instead of `[0, 255]`, odd-row `.view(uint32)` hazard | `~/bcq-quant/code/bcq_codecs.py:35-47`, `~/bcq-quant/code/bcq_quant.py:895-916`, `~/bcq-quant/code/bcq_pack.py:85-113` | DEFERRED |
| **BCQ-03** | P0 | GPTQ `q_pair` uses unweighted Euclidean distance instead of exact 2×2 Mahalanobis Schur-complement Hessian cost (`−1.0% to −1.5%` MSE free) | `~/bcq-quant/code/bcq_codecs.py:220-225,276-285` | DEFERRED |
| **BCQ-04** | P1 | Severe GPTQ over-damping (`damp_sel = 0.42–0.76` on hot/warm `gate_up`), 32-expert chunk-local cold prior (L36/L37 outlier crushes 31 neighbors), missing pair-level `actorder`, unused post-GPTQ `refit_scales()` | `~/bcq-quant/code/bcq_quant.py:862-890`, `~/bcq-quant/code/bcq_codecs.py:267-350` | DEFERRED |
| **BCQ-05** | P1 | `V5-1B` trunk `q6r` GPTQ (`attn q/k/o`, `shared_expert`, test `hc` at `q6r` WHT-32+GPTQ) + reinvest freed `171 MiB` bucketed `lm_head` bytes into routed experts | `~/bcq-quant/code/recipes/qwen4_moe.json` | DEFERRED |
| **BCQ-06** | P1 | MTP repack: compress `55.6 MiB` dense (`q8r` + raw `F16`) to `q6r`/`nf4b` GPTQ and upgrade 256 experts from RTN `pv2` (fp16 scales) to GPTQ-tiered `pv2/pv25/pv3` + `u8` scales | `gguf-tools/bcq_pack_mtp.py:152-386` | DEFERRED |
| **BCQ-07** | P1 | `lm_head_cold`: add WHT-32 rotation + BF16 activation-weighted 23-pt clip search / GPTQ (slashing `9.31%` cold RMSE on 70.7% of vocab) + update stale `budget_bytes['lm_head']` | `gguf-tools/bcq_pack_head_bucket.py:62-197` | DEFERRED |
| **BCQ-08** | P2 | Unify diverged `bcq_pack.py` copies (`~/bcq-quant/code/bcq_pack.py` vs `gguf-tools/bcq_pack.py`) + `V5-2C` `mul1` trellis / `WHT-128` / `g=256` codec bake-off | `~/bcq-quant/code/bcq_pack.py`, `gguf-tools/bcq_pack.py` | DEFERRED |

---

## Experiment & Verification Log

| Date | ID | Change | Correctness / Quality Gate | Speed A/B (Control / Cand / Control) | Verdict |
|---|---|---|---|---|---|
| 2026-12-13 | BASE | Clean worktree at `67dd52b` | `test_bcq_moe_grp` + `test_qwen4_kernels` PASS | 2K: 96.6 / 143.8 t/s; 8K: 94.2 / 123.1 t/s; 8K pf: 987.1 t/s | BASELINE |
| 2026-12-13 | PS-01 | `p36_gpu_tensor_fill_zero` compute dst barrier (`f61d1a4`) | `test_qwen4_kernels` PASS | 0% (cold path) | KEPT |
| 2026-12-13 | PS-02 | Restore MTP layer-40 `qsa_kraw_tail` on spec rewind (`8e30e89`) | `test_qwen4_kernels` PASS | 0% (rewind path) | KEPT |
| 2026-12-13 | PS-03/16a | FP32 inner accum + `pv3` LDS + `xv` streaming in MoE decode | `test_bcq_moe_grp` (8 codecs incl. `pv3`) PASS | `gate_up` `73.4→76.0 ms` (FP32) / `81.4 ms` (+LDS+stream); `down` `47.5→47.5 ms` | REJECTED shaders, KEPT `pv3` test |
| 2026-12-13 | PS-04 | `x16_buf` realloc invalidation, `cb` hoist, PLE bounds, override check + `pv3` test (`64b91b5`) | `test_bcq_moe_grp` (8 codecs) + `test_qwen4_kernels` PASS | 0% | KEPT |
| 2026-12-13 | PS-08 | `bcq_dense_q8r_mm.comp` dummy-row FMA guard | Bit-exact | 8K pf ABBA: ctl `1075.8/1019.6` vs cand `1058.1/1035.9` (flat −0.06%) | REJECTED (reverted) |
| 2026-12-13 | PS-14 | `qsa_attn_pf_gqa8.comp` `BK=16` `f16vec4` LDS + `load16`/`unpack8` + 8-key packed-f16 PV (`a88ffe5`) | Direct kernel parity vs ctl: `q8/q8` `9.6e-5`, `q8/q4` `1.0e-4`, `q4/q4` `2.7e-5`, `f16` `4.9e-4` (incl. tail 0..3 & non-mult4) | Kernel **`1229.8 → 513.1 ms` (2.40×)**; 8K pf ABBA: ctl `1029.0/1014.8` vs cand **`1130.7/1122.9` (+10.3%)** | KEPT |
| 2026-12-13 | PS-10 | Wire `bcq_moe_reduce_tail` into `use_grp` prefill | 8K frontier logits **100% bit-exact** (`max_abs=0.0`) | −320 dispatches & −320 barriers at 8K (`ffn_tail` eliminated) | KEPT |
| 2026-12-13 | PS-11 | GPU `--ban-text` + `topk64` on plain decode (v1) & 2 MB `memset` guard + skip dup `P36_DR_PLAIN_GATED` MTP KV (v2) | `p36-server` `--ban-text — –` greedy identical, `6/6` sampled token-identical | v1 plain `97.71` vs `99.96` (−2.2%, extra GPU fence drain), MTP `133.75` vs `134.19`; v2 plain `96.42` vs `98.15` (noise) | REJECTED (reverted) |
| 2026-12-13 | PS-09 | Lower `nf4b` BM=8 and `qsa_score_m8` gates to `M>=2` | `test_qwen4_kernels` + `test_bcq_moe_grp` PASS (shaders guard `M`/`batch_m`) | 2K MTP: ctl `153.0/164.1` vs cand `161.6/164.0`; 8K MTP: ctl median `144.3` vs cand `142.9` t/s | REJECTED (flat, reverted) |
| 2026-12-13 | PS-15a | Separate `qsa_attn_dec_gqa8.spv` (`QSA_SPLIT_K=1`, FP32 PV, `spans=16`) sharing K/V across 8 Q heads in sparse decode/verify | Direct split-K parity `rel_rms=7.46e-5` (`max_abs=9.52e-4`); 2,303-tok sparse decode PPL `9.5799 → 9.5863` (`dNLL=+0.00067`, `1139/1164`); `test_qwen4_kernels` PASS | Kernel **`43.36 → 17.91 ms` (2.42×)** (`dec+comb 45.82→21.83 ms`, pf untouched `1099.7 ms`); 2K plain `94.91→98.68` (**+4.0%**), 8K plain `92.80→97.77` (**+5.4%**), 8K MTP story `138.94→144.87` (**+4.3%**) | KEPT |
| 2026-12-13 | PS-15b | Optimize `vulkan/qsa_topk.comp`: 1-barrier subgroup scans, bucket-0 agg, `final_cnt==1` early exit + single-pass compact, coalesced 256-blk compaction | **100% bit-identical** (`40/40` edge-case patterns `n_full=512..8193` + 8K frontier logits md5 `6a40932f9e18c6bfaa2d697d79156200`) | Kernel `35.49→28.36 ms` (8K, **1.25×**) & **`335.13→204.42 ms` (24K, 1.64×)**; 24K plain ABBA ctl `82.74/85.55` vs cand **`86.12/91.66` (+5.6%)** | KEPT |
| 2026-12-13 | PS-05 | Grouped MoE prefill `BN=64→32` + FP32 outer accumulators (`f16vec2` inner `BK=32` tile) | Parity 8.2× tighter (`gu 9.84e-3→1.21e-3`, `dn 3.41e-3→9.94e-4`) | `gu_grp 1326.4→1644.8 ms` (+24.0%), `dn_grp 696.8→874.3 ms` (+25.5%), 8K pf `1032.9→974.9 t/s` (−5.6%) | REJECTED (reverted) |
| 2026-12-13 | PS-12 | Add `rope_pos0` to fused `rms_norm_rope_kv_qwen{,_quant}.comp` (post-image `rope_delta != 0` stays fused) + `P36_VK_WRITTEN_CAP` `64→128` | 8K frontier logits **100% bit-exact** (`max_abs=0.0`); `test_norm_rope_kv`, `test_qwen4_kernels`, `test_bcq_moe_grp` PASS | 0% on text-only (`rope_pos0==pos0`), eliminates serial `kv_store_quant` fallback after images | KEPT |
