# SealKV log (feat/sealkv)

Every entry: UTC time, HEAD before the change, what changed, command, numbers, verdict.

## 2026-12-17T02:02Z — worktree + design plan
- Worktree `.worktrees/sealkv`, branch `feat/sealkv` from local `main` 7ac0e1c.
- Reference repo cloned read-only to `/home/server/sealkv-ref/src` (outside the tree).
- Packs present: `~/bcq-models/qwen4-35b-bcq-v4a-cal4a-u8` (BCQ-S, no MTP file) and
  `~/bcq-models/qwen4-35b-bcq-m` (BCQ-M, with mtp.safetensors).
- Wrote `roadmap/sealkv-plan.md` (layout, codec, seal cadence, kernels, phases).
- Disk: `/` 27 GB free (floor 23 GB) — keep build/log output small.

## 2026-12-18T02:06Z — Phase A: numpy reference codec (HEAD a4c1041)
- `tests/sealkv/sealkv_ref.py` (numpy only; no torch on the BC-250): codebook rebuild, RHT with
  splitmix64 balanced signs, INT4 BMS, std/normalise, two-pass fp16 Viterbi (encode.hip port),
  exact tail-biting Viterbi (trellis_ref port), decode, pack.
- `python3 tests/sealkv/sealkv_ref.py` (4.7 s): codebook sha256 = reference 508e632a…, exact in f16,
  range ±6.75, std 2.0008. Gaussian N(0,4): K4 two-pass MSE 0.0202 = exact 0.0202 (8 rows);
  K2 0.2814 = exact 0.2814 (4 rows). Verdict: codec reference OK; real-KV check next.

## 2026-12-18T02:10Z — Phase A: real Qwen4 K/V (HEAD abdf4d8)
- Diagnostic switch `P36_SEALKV_DUMP=1` (+ `P36_VK_DUMP_DIR`, needs `P36_VK_NORM_ROPE_KV=0`): dumps
  the first prefill chunk's normed+roped K and raw V of every full-attention layer.
- `tests/sealkv/guard.sh`: sequential/disk/oom_score_adj/MemAvailable<250 MiB guard + receipt.
- Dump run: `P36_VK_NORM_ROPE_KV=0 P36_SEALKV_DUMP=1 ./p36-bench -m BCQ-S --ctx-start 1024 --ctx-max 1024
  --gen-tokens 0` → rc 0, 22.8 s, prefill 766.6 t/s, min MemAvailable 1604 MiB.
- `SEALKV_REF_BLOCKS=8 python3 tests/sealkv/sealkv_ref.py --dump DIR` (all 10 layers, 128 tokens each,
  full table in `roadmap/sealkv-phaseA-real.txt`):
  | role | SealKV | q8_0 | q4_0 |
  |---|---|---|---|
  | K at K=4 | 25.8–26.7 dB | 44.2–45.6 dB | 20.2–21.5 dB |
  | K at K=2 | 14.2–15.1 dB | | |
  | V at K=2 | 12.1–15.7 dB | 40.8–44.4 dB (q8) | 17.4–20.3 dB |
  No NaN/inf. Verdict: codec works on real data; K4 beats q4_0 by ~5 dB, but K4V2 is below the
  Q8/Q4 baseline per element (K −19 dB, V −5 dB), so the eval6 KL gate is the real question.

## 2026-12-18T02:29Z — Phase B: Vulkan SealKV (store, seal, fused QSA attention) (HEAD f59989a)
- New: `vulkan/sealkv_store.comp` (RHT + f16 sink/ring rows), `vulkan/sealkv_seal.comp` (built as
  seal4 = 64 threads and seal2 = 256 threads; BMS + std + two-pass Viterbi), `QSA_SEALKV=1` builds of
  `qsa_attn_pf_gqa8.comp` (q RHT by subgroup WHT, in-kernel decode of sealed rows into the LDS tile,
  output un-RHT before the gate / before the split-K partial). Host: `-ctk/-ctv sealkv4|sealkv2`,
  geometry helpers (core_01), header (codebook + signs) and allocation (core_12; MTP layer stays
  q8_0/q4_0; QSA buffers also at ctx <= 2048), stateless seal cadence `p36_sealkv_bound(pos)`
  (core_15_02), wrappers (vk_15_qwen4). Diagnostics: `P36_SEALKV_DUMP[_POS]`.
- SPIR-V of the q8/q4 kernels built from the edited source: md5 identical to main
  (qsa_attn_pf_gqa8 05dc8071…, qsa_attn_dec_gqa8 4aa0593e…).
- Smoke: `p36-bench BCQ-S ctx 1024 gen 32 -ctk sealkv4 -ctv sealkv2` → 805 t/s prefill, 84.0 t/s decode.
  Chat recall test (1565-token story, “what happens in the first paragraph”, greedy): Q8/Q4 and K4V2
  both answer correctly with near-identical wording (`~/q36-runs/sealkv/txt_*.log`).
- Bug found + fixed: RADV f32 divide is ~1 ulp; `bf16(max|mu|/7)` hit an exact bf16 tie
  (0x3e2c8000) on layer 7 V, flipping a block's mus (12/2560 rows differed). Added correctly rounded
  div/sqrt (fma residual step) in sealkv_seal.comp.
- Parity (`tests/sealkv/parity.py`, K2V2 dump after fix): all 10 layers, K and V: header OK,
  sealed blocks 40×4 seg: **0/2560 rows with any code diff, 0 mean / mus / scale mismatches**;
  hp rows ≤ 35/524288 f16 values 1 ulp off (WHT f32 rounding). Verdict PASS.
- Attention parity (`tests/sealkv/attn_parity.py`, float64 numpy attention over the reference-decoded
  cache, sealed [128,768)): decode M=1 split-K K4V2 at pos 1024, layers 3/23/39: rel L2 4.3e-5 / 3.8e-5 /
  2.7e-5. Prefill chunk K2V2 at pos 1024..2047, layers 3/39: rel L2 1.8e-4…2.6e-4. Verdict PASS.

## 2026-12-18T02:38Z — Guards + help text; Phase C (q8_0/q4_0 identity vs main) (HEAD 9abf603)
- Guards: disk checkpoints (`p36_session_save_payload`, `p36_session_stage_payload`), Qwen4 stage
  checkpoints (`q4w_check`) and session marks (`p36_session_mark`) refuse SealKV: a mark does not keep
  the ring rows, and a rollback longer than the ring would read overwritten rows; callers rebuild
  instead. The bench snapshot is token-only (it re-prefills), so it is safe. The multi-session batched
  decode is non-Qwen4 only, and SealKV is refused there at engine creation. Context memory estimate
  uses `p36_sealkv_bytes`. -ctk/-ctv help text lists sealkv4/sealkv2 (cli, bench, help, server).
- Reference: `git archive main` built at `~/q36-runs/sealkv/mainref` (same compiler, same flags).
- SPIR-V: all 528 main shaders byte-identical in this branch (5 new SealKV-only .spv).
- Frontier logits, BCQ-S, q8_0/q4_0, `p36-bench --dump-frontier-logits-dir -n 8`: main vs feat/sealkv
  **byte-identical** at ctx 2048 (dense) and 8192 (QSA sparse).
- `tests/qsa_determinism.sh BCQ-S 8192`: **PASS** (two runs byte-identical).
- `p36 --vulkan -m BCQ-M -p <1565-token story> -n 160 --temp 0 -c 4096`: main == main == feat/sealkv
  byte-identical (timing line removed). Note: raw `-p` completion on BCQ-M is degenerate in main too
  (not caused by this branch).
- Verdict: Phase C PASS — the default q8_0/q4_0 path is unchanged.

## 2026-12-18T02:43Z — batched-decode guard; 32K functional check (HEAD 057e044)
- `p36_sessions_full_attn_vulkan` (legacy multi-session batched decode, stores rows itself) refuses
  SealKV. The Qwen4 batch path (`p36_qwen4_batch_full_attn`) goes through `p36_full_attn_core_vulkan`,
  so it already gets the SealKV store/seal. QSA top-512 selection uses the separate indexer keys
  (`idx_k_proj` → kpool), so SealKV does not touch block selection.
- `p36-bench BCQ-S --ctx 32768 --gen-tokens 64` (one rep each, functional, not the speed gate):
  q8_0/q4_0: raw KV 260.52 MiB, prefill 1065.18 t/s, decode 83.93 t/s, min MemAvailable 1231 MiB.
  sealkv4/sealkv2: raw KV 168.62 MiB, prefill 933.98 t/s, decode 84.79 t/s, min MemAvailable 1338 MiB. rc 0.

## 2026-12-18T02:52Z — validation harness (HEAD 2f5121b)
- No BF16 teacher reference on the BC-250 (built on the PC, which this task must not use): the eval6
  reference is each pack's own Q8/Q4 (`--write-ref --ref-k 512`). KL = drift from the shipping cache;
  `tests/sealkv/paired_ci.py` adds dNLL vs Q8/Q4 with a 95% CI over chunk means (all / assistant).
- 2-chunk harness check on BCQ-S (tool chunks, PPL ≈ 118): Q8/Q4 against its own ref KL 0.000000 / top-1
  100% (harness sane); Q4/Q4 KL 0.365; K4V2 0.405; K2V2 0.446. Raw tool text is very sensitive; the
  gate number is the assistant-token KL over 120 chunks.
- Scripts: `eval6_gate.sh` (running detached since 23:48 local), `quality_gate.sh` (pass@1 bcq-pass1-v1
  via p36-server, WikiText-2 at -c 2048 so sealed blocks are scored, needles at ~63K/~132K tokens via
  `needle.sh`), `speed_gate.sh`/`bench1.sh` (3 interleaved reps; BCQ-S has no MTP head, so MTP rows
  use BCQ-M's `mtp.safetensors` on both packs). Needle filler: 3.05 chars/token (tokenizer count).

## 2026-12-18T04:23Z — eval6 BCQ-S: Q4/Q4 and K4V2 vs Q8/Q4 (HEAD a09a135)
- Command: `tests/sealkv/eval6_gate.sh ~/q36-runs/sealkv/eval6 BCQ-S BCQ-M` (120 chunks, ctx 2048,
  1024 scored per chunk, per-token decode; ref = BCQ-S Q8/Q4, K=512). All rc 0, min MemAvailable ≥ 1279 MiB.
- `paired_ci.py` (meta copy with the local tokenizer: the shipped meta points to a PC path):

| Config | Set | Tokens | KL vs Q8/Q4 | Top-1 agree | dNLL vs Q8/Q4 (95% CI) |
|---|---|---|---|---|---|
| Q4/Q4 | all | 122,880 | 0.12353 | 93.51% | -0.00078 ± 0.00832 |
| Q4/Q4 | assistant | 47,398 | 0.00944 | 97.59% | -0.00494 ± 0.00336 |
| K4V2 | all | 122,880 | 0.13780 | 93.10% | +0.00375 ± 0.00852 |
| K4V2 | assistant | 47,398 | 0.01065 | 97.19% | -0.00465 ± 0.00343 |

- Reading: no BF16 teacher on the BC-250 for these packs (only the Fable-distill and mini12 refs in
  ~/scratch/quarantine, wrong model), so "KL delta vs Q8/Q4" is measured as drift from Q8/Q4. K4V2 drifts
  +0.0012 more than Q4/Q4 on assistant tokens; NLL on the real tokens does not degrade (-0.0047 ± 0.0034).

## 2026-12-18T06:52Z — eval6 complete (both packs); WikiText harness OOM + fix (HEAD 5eafaff)
- eval6 (120 chunks, `paired_ci.py`, ref = same pack's Q8/Q4; all 8 runs rc 0, min MemAvailable ≥ 769 MiB):

| Pack | Config | KL all | KL assistant | Top-1 asst | dNLL asst vs Q8/Q4 (95% CI) |
|---|---|---|---|---|---|
| BCQ-S | Q4/Q4 | 0.12353 | 0.00944 | 97.59% | -0.00494 ± 0.00336 |
| BCQ-S | K4V2 | 0.13780 | 0.01065 | 97.19% | -0.00465 ± 0.00343 |
| BCQ-S | K2V2 | 0.17156 | 0.01538 | 96.61% | -0.00137 ± 0.00435 |
| BCQ-M | Q4/Q4 | 0.12478 | 0.01104 | 97.48% | -0.00035 ± 0.00261 |
| BCQ-M | K4V2 | 0.14424 | 0.01176 | 97.18% | -0.00786 ± 0.00400 |
| BCQ-M | K2V2 | 0.17890 | 0.01695 | 96.59% | -0.00130 ± 0.00508 |

  K4V2 drift over Q4/Q4 on assistant tokens: +0.0012 (S), +0.0007 (M); K2V2: +0.0059 (S), +0.0059 (M).
  No config raises NLL on real assistant tokens (all CIs include or sit below 0).
- quality_gate pass@1 (bcq-pass1-v1): BCQ-S Q8/Q4 QA 1.0, pass@1 1.0, 0 loops; BCQ-S Q4/Q4 QA 1.0, pass@1 1.0.
- WikiText `-c 2048` was guard-killed twice (S Q8/Q4 and S Q4/Q4: MemAvailable 86 / 99 MiB after 23 s).
  Cause, harness only: batched scoring allocates prefill_cap × vocab f32 on GPU plus the same on host
  (2 × 2 GB at width 2048; 2 × 0.5 GB at 512 still killed on BCQ-M). Chain stopped (no third repeat).
  Fix: `--prefill-chunk 256` (2 × 254 MB). Check: BCQ-M K4V2, 3 chunks → PPL 7.5172, rc 0, min MemAvailable 732 MiB.

## 2026-12-18T07:57Z — quality gate BCQ-S (HEAD bcfd27b; `tests/sealkv/quality_gate.sh`)

| BCQ-S | pass@1 (QA / gen) | WikiText-2 PPL (-c 2048) | Needle ~64K (64,130 tok) | Needle ~131K (130,195 tok) | min MemAvailable @131K |
|---|---|---|---|---|---|
| Q8/Q4 | 1.0 / 1.0 | 6.8502 ± 0.0466 | PASS | PASS | 464 MiB |
| Q4/Q4 | 1.0 / 1.0 | 6.8500 ± 0.0466 | PASS | (not run) | — |
| K4V2 | 1.0 / 1.0 | 6.8479 ± 0.0467 | PASS | PASS | 915 MiB |
| K2V2 | 1.0 / 1.0 | 6.8626 ± 0.0468 | PASS | PASS | 1078 MiB |

- Needle server-side speeds (single run, through p36-server, not the speed gate): 131K prefill
  897 / 841 / 817 t/s and decode 79.6 / 79.8 / 80.3 t/s for Q8/Q4 / K4V2 / K2V2. 0 loops in pass@1.
- All runs rc 0, no guard kills. pass@1 BCQ-M Q8/Q4: QA 1.0, pass@1 1.0.

## 2026-12-18T08:43Z — docs: docs/sealkv.md (draft), index row, configuration note (HEAD f484393)
- New `docs/sealkv.md` in the STE style of `docs/ste100-rewrite`: use cases, flags, limits, how it works,
  memory per token, results (BCQ-S complete; BCQ-M rows and speed/context section pending), reproduce.
- `docs/README.md` index row; `docs/configuration.md` KV section points to it.
- `tests/sealkv/collect.sh`: copies run receipts/summaries/reports into `docs/research/logs/sealkv-20261218/`
  (own .gitignore exceptions for *.log/*.json) and writes sha256 of the binary artifacts kept outside git.

## 2026-12-18T08:47Z — docs: SealKV paper link at the bottom of README, docs index and docs/sealkv.md (HEAD 08ecfef)

## 2026-12-18T08:57Z — quality gate BCQ-M (HEAD 05efe76; `tests/sealkv/quality_gate.sh`)

| BCQ-M | pass@1 (QA / gen) | WikiText-2 PPL (-c 2048) | Needle ~64K | Needle ~131K (130,834 tok) | min MemAvailable @131K |
|---|---|---|---|---|---|
| Q8/Q4 | 1.0 / 1.0 | 6.8092 ± 0.0462 | PASS (477 MiB) | **GUARD KILL** (MemAvailable 82 MiB during prefill) | < 250 MiB |
| Q4/Q4 | 1.0 / 1.0 | 6.8144 ± 0.0463 | PASS (630 MiB) | (not run) | — |
| K4V2 | 1.0 / 1.0 | 6.8125 ± 0.0463 | PASS (683 MiB) | PASS | 383 MiB |
| K2V2 | 1.0 / 1.0 | 6.8252 ± 0.0464 | PASS (813 MiB) | PASS | 568 MiB |

- Server context buffers at ctx 136000: Q8/Q4 1620.87 MiB, SealKV (K4V2) 1153.07 MiB (−467.8 MiB). No MTP head
  loaded in these runs. The goal's "218 MiB free at 131K" baseline does not hold in this setup: BCQ-M Q8/Q4
  cannot hold 131K under the 250 MiB guard (one run, not repeated). K4V2 and K2V2 hold it.
- Needle speeds (single run, server): 131K prefill 839 / 822 t/s, decode 78.9 / 80.6 t/s (K4V2 / K2V2).
- Correction to the earlier ceiling projection (made from BCQ-S + the 218 MiB figure): from these BCQ-M
  numbers, K4V2 reaches the 250 MiB guard near ~160K, K2V2 near ~230K. To be measured (ceiling runs).

## 2026-12-18T08:58Z — docs/sealkv.md: BCQ-M quality rows filled (HEAD 031171c)
- Usage examples lowered to -c 147456 (K4V2) and -c 196608 (K2V2) until the BCQ-M ceiling runs confirm more.

## 2026-12-18T14:10Z — short speed gate interrupted by a platform reset (HEAD fec3f2c)
- The BC-250 hard-reset at 07:36:51 -03 (10:36Z) while running `M_sealkv4sealkv2_c8192_off_r3` (row 112 of 120).
  The journal ends without a shutdown or kernel error; no OOM and no amdgpu message. The next boot reports
  "Previous system reset reason [0x40080400]: software wrote 0x6 to reset control register 0xCF9" and
  "a parity error occurred". Min MemAvailable in the 111 finished rows ≥ 455 MiB.
- The same configuration passed in reps 1 and 2 (1009 / 1033 t/s prefill). Counted as failure #1 (platform,
  not reproducible so far). If it happens again, mark the speed gate blocked and stop.
- Change: `speed_gate.sh` now skips a row that is already in `summary.tsv` (resume). Added
  `tests/sealkv/speed_table.py` (mean and min..max per configuration).
- Next: resume PHASE=short (9 rows), then PHASE=131k. GPU governor active after the reboot.

## 2026-12-18T14:30Z — speed resumed; BCQ-M ceiling plan
- `chain2.sh`: PHASE=short resume (9 rows), then PHASE=131k (3 reps × S, M × Q8/Q4, K4V2, K2V2 × MTP off/on).
- Added `tests/sealkv/ceiling.sh`: one p36-server needle per (cfg, ctx) on BCQ-M, MTP off, prompt = ctx − 5000 tokens.
  Round 1 (queued after the speed phase, `chain3.sh`): Q4/Q4 at 136000 (comparison), K4V2 at 163840,
  K2V2 at 229376. Server-buffer math from the 136000 runs: non-KV buffers ≈ 542 MiB; KV Q8/Q4 1079 MiB,
  Q4/Q4 747 MiB (projected), K4V2 611 MiB, K2V2 ≈ 466 MiB. So K4V2 saves only ~135 MiB over Q4/Q4 at 131K,
  K2V2 ~280 MiB. The probe on Q4/Q4 checks this.

## 2026-12-18T14:55Z — short speed gate complete (120/120 rows, rc 0); 131K harness fix
- Aggregate: `python3 tests/sealkv/speed_table.py ~/q36-runs/sealkv/speed/summary.tsv` (mean, min..max of 3 reps).
  Key rows (prefill t/s / decode t/s, mean of 3):

| Pack | Cache | 2K | 8K | 32K | 2K MTP | 32K MTP |
|---|---|---|---|---|---|---|
| S | Q8/Q4 | 866 / 95.6 | 1065 / 92.1 | 997 / 79.8 | 821 / 140.0 | 1003 / 127.1 |
| S | Q4/Q4 | 821 / 91.7 | 934 / 89.4 | 972 / 78.7 | 793 / 138.4 | 877 / 126.1 |
| S | K4V2 | 1003 / 94.3 | 965 / 92.6 | 967 / 81.9 | 952 / 119.8 | 884 / 131.0 |
| S | K2V2 | 977 / 95.0 | 1026 / 91.8 | 969 / 81.6 | 944 / 119.6 | 936 / 125.7 |
| M | Q8/Q4 | 1007 / 99.2 | 1027 / 95.6 | 1040 / 81.9 | 895 / 123.6 | 975 / 133.8 |
| M | Q4/Q4 | 812 / 94.7 | 1008 / 91.6 | 1021 / 83.8 | 790 / 148.4 | 956 / 126.6 |
| M | K4V2 | 975 / 98.3 | 1007 / 94.6 | 984 / 87.1 | 910 / 156.6 | 922 / 132.6 |
| M | K2V2 | 954 / 82.0* | 995 / 95.4 | 975 / 89.5 | 924 / 122.6 | 908 / 138.1 |

  *M K2V2 2K decode: one rep at 52.2 t/s (others 96.7, 97.0); median 96.7.
- Verdict: decode MTP-off is equal at 2K-8K and +3-9% at 32K with SealKV. Prefill: S Q8/Q4 2K has a cold
  outlier (637, 466 with MTP); against the 8K/32K rows SealKV prefill is 0-9% slower. MTP decode varies
  ±15% between configs from acceptance noise (temperature-0 drafts on one prompt); no consistent sign.
- 131K bug: `tests/long_context_security_prompt.txt` has 37,110 tokens; p36-bench refused ctx 131072 (rc 1, no
  memory issue). Two rc-1 rows removed and moved to `bad131k/`. Fix: `bench1.sh` takes `PROMPT`; the 131K
  phase generates `prompt-140k.txt` (mkprompt.py, 440000 chars, ~143K tokens).

## 2026-12-18T21:00Z — 131K speed phase (HEAD 556a832): results + contamination by an outside p36-agent
- Command: `chain4.sh` → `PHASE=131k tests/sealkv/speed_gate.sh ~/q36-runs/sealkv/speed` (prompt-140k.txt), then
  `ceiling.sh` round 1.
- At 13:14:34 -03 an interactive `p36-agent` (Fable BCQ-M, -c 131000, MTP) was started on pts/0 by the box
  owner. It still runs (idle, holds GPU memory; MemAvailable 661 MiB with it alone). Effects, quarantined to
  `speed/contaminated/` and `ceiling/contaminated/`: S K2V2 131K off r3 guard-killed at 86 MiB (other reps
  ≥ 1212 MiB), three r3 rows refused by guard.sh ("another p36 process is running"), and all three ceiling
  probes failed to start (connection refused). Not SealKV failures.
- Valid 131K rows (prefill t/s / decode t/s, mean; min MemAvailable over reps):

| Pack | Cache | MTP off | MTP on |
|---|---|---|---|
| S | Q8/Q4 | 883 / 79.8 (3 reps, 635 MiB) | GUARD KILL (245 MiB, r1; not repeated) |
| S | K4V2 | 808 / 79.3 (3, 1072 MiB) | 815 / 101.8 (3, 651 MiB) |
| S | K2V2 | 822 / 78.2 (2, 1212 MiB) | 826 / 92.1 (2, 856 MiB) |
| M | Q8/Q4 | GUARD KILL (249 MiB, r1) | skipped (off run killed) |
| M | K4V2 | 780 / 79.5 (2, 644 MiB) | GUARD KILL (246 MiB, r1; not repeated) |
| M | K2V2 | 843 / 82.4 (2, 790 MiB) | 787 / 103.8 (2, 379 MiB) |

- Verdict: at 131K, MTP-off decode is the same for all caches (78-82 t/s); SealKV prefill is 4-9% slower than
  Q8/Q4 on BCQ-S. Context gain: Q8/Q4 cannot run 131K + MTP on either pack; K4V2 can on BCQ-S, K2V2 can on
  both packs (+27-30% decode over MTP off). On BCQ-M, K4V2 + MTP misses the 250 MiB guard by 4 MiB.
- Each guard kill above is a single run of that configuration; none repeated (the skip rule held).
- Pending (needs the box without the outside agent): 4 r3 rows and the BCQ-M ceiling probes.

## 2026-12-18T21:45Z — 131K r3 rows done; BCQ-M ceiling round 1 (HEAD b8a150d)
- Box owner approved stopping the outside p36-agent; chain4 resumed. 131K r3 rows (prefill / decode, min MiB):
  S K2V2 off 851 / 70.5 (420; low decode and memory vs reps 1-2, flagged noisy), S K2V2 MTP 797 / 88.2 (787),
  M K4V2 off 790 / 81.4 (524), M K2V2 off 800 / 82.3 (686), M K2V2 MTP 776 / 105.9 (283).
- Ceiling round 1 (`tests/sealkv/ceiling.sh`, p36-server needle, MTP off, BCQ-M):

| Cache | -c | Prompt tokens | Server ctx buffers | Needle | Prefill / decode | min MemAvailable |
|---|---|---|---|---|---|---|
| Q4/Q4 | 136000 | 131041 | 1288.8 MiB | PASS | 811 / 77.6 | 383 MiB |
| K4V2 | 163840 | 160578 | 1320.9 MiB | PASS | 722 / 76.7 | 392 MiB |
| K2V2 | 229376 | (too long) | 1451.3 MiB | HTTP 400 context_length_exceeded | — | 1156 MiB |

- K2V2 probe: harness error, the 693267-char prompt was above 229376 tokens (denser repo files). Fix:
  ceiling.sh uses 2.85 chars/token; needle.sh records the HTTP error body. Moved to `ceiling/bad-prompt/`.
- min MemAvailable does not follow the server buffers linearly (page cache of the 20 GiB PLE mmap is part of
  MemAvailable), so the ceiling is probed, not projected.
- Round 2: K4V2 180224, K2V2 229376; then K2V2 262144 if 229376 passes, or 196608 if it is killed.

## 2026-12-18T22:30Z — BCQ-M ceiling round 2 (HEAD 72f2c47)

| Cache | -c | Prompt tokens | Server ctx buffers | Needle | Prefill / decode | min MemAvailable |
|---|---|---|---|---|---|---|
| K4V2 | 180224 | 163591 (prompt undersized) | 1423.5 MiB | PASS | 775 / 76.8 | 314 MiB |
| K2V2 | 229376 | 214490 | 1451.3 MiB | PASS | 724 / 72.8 | 339 MiB |

- K2V2 lost 229 MiB of MemAvailable from 131K (568) to 214K (339): ~2.8 KB/token, so the 250 MiB guard is near
  ~245K. 262144 was skipped by the round-2 rule (needs ≥ 400 MiB at 229376); measured directly in round 3.
- Prompt density: 499K chars = 163.6K tokens, 639K chars = 214.5K tokens (0.364 tokens/char past 499K).
  ceiling.sh takes an explicit char count (`K,V:CTX:CHARS`).
- Round 3 (one run each): Q4/Q4 163840 (490000 chars, same fill as the K4V2 163840 PASS), K4V2 180224
  (528000 chars, ~175K tokens), K2V2 262144 (742000 chars, ~252K tokens).

## 2026-12-18T23:10Z — BCQ-M ceiling round 3 (HEAD 80b6d0c): final ceiling table

| Cache | -c | Prompt tokens | Server ctx buffers | Needle | Prefill / decode | min MemAvailable |
|---|---|---|---|---|---|---|
| Q4/Q4 | 163840 | 160.8K (sent) | 1490.2 MiB | **GUARD KILL** during prefill | — | 213 MiB |
| K4V2 | 180224 | 174468 | 1423.5 MiB | PASS | 784 / 75.2 | 291 MiB |
| K2V2 | 262144 | 251499 | 1616.5 MiB | PASS | 676 / 66.3 | 256 MiB |

- The earlier undersized K4V2 180224 run (163591 tokens) is in `ceiling/undersized/`.
- BCQ-M, MTP off, filled context through p36-server (all runs, one each):
  Q8/Q4 130.8K KILL (82) · Q4/Q4 131.0K PASS (383), 160.8K KILL (213) · K4V2 130.8K PASS (383),
  160.6K PASS (392), 174.5K PASS (291) · K2V2 130.8K PASS (568), 214.5K PASS (339), 251.5K PASS (256).
- Verdict: ≥ 150K comfortable MET (K4V2 160.6K at 392 MiB; K2V2 214.5K at 339 MiB). ≥ 250K hard ceiling
  MET by K2V2 only, at the edge (251.5K, 6 MiB above the guard); 300K not reached. Q4/Q4 tops out between
  131K and 160K, so SealKV adds at least ~15K (K4V2) and ~90K-120K (K2V2) of usable context over Q4/Q4, and
  K4V2 ~45K / K2V2 ~120K over the 131K that Q8/Q4 cannot hold.
- Harness: collect.sh now copies ceiling/, quarantined runs and the chain drivers.

## 2026-12-18T23:40Z — final report, docs, README, receipts (HEAD 9284798 → this commit)
- `roadmap/sealkv-results.md`: approval table, quality, speed (2K/8K/32K/131K, MTP off/on), BCQ-M ceiling.
  Verdicts: headroom MET; pass@1 MET; needle MET; throughput MET; ≥ 150K MET; ≥ 250K MET at the edge (K2V2
  251.5K, 256 MiB); eval6 KL delta ≤ 0.002 NOT MET as measured (drift vs Q8/Q4 0.011-0.017, Q4/Q4 0.009-0.011;
  no BF16 teacher on the BC-250). Recommendation: opt-in long-context mode, not the default.
- `docs/sealkv.md`: speed and context section, measured usage values (-c 163840 K4V2, -c 229376 K2V2).
- `README.md`: SealKV in the -ctk/-ctv row, two BCQ-M SealKV rows in "Fitting in 16 GB", docs list entry.
- `tests/sealkv/collect.sh` → `docs/research/logs/sealkv-20261218/` (314 text files, 1.5 MB; binary refs/KL dumps/prompts
  listed by sha256 in `binary-artifacts.sha256`, kept in ~/q36-runs/sealkv). Secret scan: clean.
- Not merged, not pushed.

## 2026-12-19T00:10Z — merge origin/main, smoke test, push to main (owner request)
- Owner asked to push and merge. `origin/main` had moved 5 commits (STE docs rewrite #43, PR #42 server
  language code spans, logo). Merged into feat/sealkv (271ef4a); conflicts only in docs/README.md and
  docs/configuration.md, resolved to the STE wording plus the SealKV lines.
- `make -j8` rc 0; `make test` rc 0 ("p36 tests: ok").
- GPU smoke on the merged build (BCQ-S, 2K, gen 64): Q8/Q4 983 / 95.2 t/s, K4V2 938 / 94.0 t/s, both rc 0.
