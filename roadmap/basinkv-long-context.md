# BasinKV long context: verify, fix quality, then grow past RAM with the SSD

Branch `feat/basinkv` (worktree `.worktrees/basinkv`). Opt-in only (`--basinkv*`);
default behaviour stays dense and bit-identical.

**Sole goal (set 2026-12-03): fix sparse prefill, and make prefill and decode faster.**

Success gate, on the fixed needle prompts (seeds 4–6, 112K tokens, two needles each):
- sparse prefill recalls 6/6 with zero wrong answers and zero NO_ANSWER, and the
  thinking closes in every run, matching dense in length and repetition;
- sparse prefill runs at ≥ 500 t/s at 112K (target 550 with ±50 t/s tolerance, owner
  decision 2026-12-03; dense is about 390 t/s, sparse was 586–606);
- decode is at least dense's speed (dense 60–62 t/s; BasinKV topk 64 72–78 t/s).

Only after this gate passes do longer contexts (256K, 512K, 1M) become the next goal.
Until then Phase C, Phase S and Q2 (paged prefill, needed above RAM) are parked.

**Claim scope (unchanged).** "Long context works" needs both single-fact retrieval and an
aggregation probe at that length (Phase S). Retrieval alone allows only "single-fact
retrieval at N tokens".

Parked phases below (V, Q, C, S) are reference for the work above, not the current plan.
Their items are scheduled only as the goal's order requires.

**Status at 2026-12-03:** dense prefill with BasinKV decode topk 64 passes the recall gate
(commit `1607b40`). Sparse prefill at 240 blocks passes 2/3 seeds (seed 4 and seed 6
recalled, seed 5 stuck in thinking, prefill 586–606 t/s, decode 73–78 t/s). The seed-5
failure is caused by sparse prefill, not decode: the same prompt and decode settings pass
with dense prefill.

**F1 result (2026-12-03, passes gate):** first full-attention layer dense during sparse
prefill (`core_inkling2.inc`, `earlier_full` guard), `--basinkv-prefill-topk 240 --basinkv-topk 64`,
NanoPlus-V2.1, `--no-dense`, two needles (depths 0.1/0.9), seeds 4/5/6:

| seed | prompt tokens | recall | think closed | prefill t/s | decode t/s |
|---|---|---|---|---|---|
| 5 | 106,324 | 2/2 | 2/2 | 552 | 78.6 |
| 4 | 112,717 | 2/2 | 2/2 | 544 | 79.8 |
| 6 | 109,082 | 2/2 | 2/2 | 537 | 78.5 |

Recall 6/6, no WRONG_ANSWER, no NO_ANSWER, all thinking closed. Prefill ≥ 500 t/s, decode ≥ 60.
Evidence: `~/q36-runs/f1-s{4,5,6}/` (not in repo). Dense-prefill thinking length was not
re-compared in this run.

**F1 re-run with deterministic top-k (2026-12-03): fails seed 5.**
`vulkan/inkling2_basin_topk.comp` claimed its output slots with per-wave `atomicAdd`, so
both the order of the selected blocks (the sparse attention's summation order) and,
on BF16 ties, which blocks were kept varied from run to run. Two identical
sparse-prefill runs differed by 2.85 logits at step 0, with or without a barrier on
every dispatch. Fixed with a fixed-order prefix over the 8 waves: blocks come out in
ascending order, ties keep the lowest index, and sparse prefill and decode are now
bit-identical run to run. Same gate, same flags:

| seed | recall | prefill t/s | decode t/s | note |
|---|---|---|---|---|
| 4 | 2/2 | 532 | 78.8 | |
| 5 | **NO_ANSWER** | 530 | 78.3 | both needles found in thinking, then a doubt loop until the 2,048-token limit |
| 6 | 2/2 | 521 | 78.8 | |
| 5, dense prefill (control) | 2/2 | 373 | 77.2 | same deterministic decode |

So F1's 6/6 depended on a lucky selection. Seed 5 is now a deterministic failing case
for sparse prefill, which makes it cheap to test fixes (one run ≈ 4 min). F2/F3 are
reopened.

**F3a: two dense full-attention layers (2026-12-03).** `P36_INK_PF_DENSE_FIRST=N`
(default 1, `core_inkling2.inc`; the harness strips `P36_BASINKV*` variables, hence the
`P36_INK_` prefix). Same gate and flags, deterministic top-k:

| config | seed 4 | seed 5 | seed 6 | prefill t/s | decode t/s |
|---|---|---|---|---|---|
| N=2, chunk 1024 | 2/2 | 2/2 | 2/2 | 491 / 497 / 491 | 78.7 / 77.9 / 77.6 |
| N=2, chunk 2048 (`P36_VK_PREFILL_CHUNK_UNSAFE=1 --prefill-chunk 2048`) | 2/2 | 2/2 | 2/2 | 517 / 520 / 506 | 77.4 / 77.1 / 76.6 |

N=2 fixes seed 5 (recall 6/6). At chunk 1024 prefill is about 2% under the 500 t/s gate;
chunk 2048 brings it back over. **N=2 + chunk 2048 passes the gate** (6/6, ≥500 t/s, decode ≥60);
next is F6 (make it the default). Evidence: `~/q36-runs/df2-s*`, `~/q36-runs/df2c2-s*`.

**Order:** F1 → F2 (only if F1 fails) → F3 (only if F1/F2 leave residual errors) → F4 and
F5 (speed, measured on the passing configuration) → F6 (default switch, last).

---

## 0. What is established (2026-12-03)

All runs: NanoPlus-V2.1, Q4_1 KV, `--temp 0`, `tests/test_long_context_recall.py`,
~110–117K tokens, 1 needle at depth 0.1 + 1 at 0.9, `--tokens 2048`, alpha 0.5.

| Arm | Prefill | Decode | Needles | Notes |
|---|---|---|---|---|
| dense | dense | dense | **6/6** | 365–375 t/s prefill, ~61 t/s decode |
| `--basinkv-nvme --basinkv-ram-mb 256` | sparse (auto) | sparse topk 30 | 0/6 | all NO_ANSWER (thinking loops); 15.6% decode / 18% prefill drops |
| `--basinkv-nvme --basinkv-ram-mb 2048` | sparse (auto) | sparse topk 30 | 0/6 | all NO_ANSWER, **0 drops** → not the pager |
| same + `--basinkv-topk 96` | sparse | topk 96 | 1/2 (seed 1) | depth 0.9 missed |
| same + `--basinkv-topk 250` | sparse | topk 250 | 2/2 (seed 1) | decode 68.6 t/s |
| same + `--basinkv-no-prefill` | **dense** | topk 30 | **5/6** | seed 1 answered COOT-77462 (truth COOT-65540) = **confabulation**; prefill 380–389 t/s, decode 76–78 t/s |

Provenance: the topk 96/250 rows are single-seed runs (`/tmp/opencode/sweep-tk96`,
`sweep-tk250`; tk250 stopped after seed 1). The 5/6 row is **assembled from two
output directories**: seeds 2–3 from `/tmp/opencode/ctl-nopf` (its seed 1 died
during model load, outcome ERROR, likely killed by a concurrent agent) and seed 1
from the rerun in `/tmp/opencode/ctl-nopf-s1`. Same binary and flags.

Working hypotheses (**not established until V0 passes**; 3 seeds × 2 needles cannot
separate 5/6 from 4/6):

1. **Sparse prefill is the leading suspect.** Same weights, same decode: 0/6 → 5/6
   when only prefill becomes dense.
2. **Decode topk 30 produced one confabulation** near the end of the context
   (depth 0.9: a confident wrong number, worse than no answer). topk 250 answered
   correctly on the one seed tried.
3. **Weight quantization is not the primary cause** (weights constant across
   all arms). It may affect robustness of sparse selection → test V1.

Upstream facts (zellige-ai/basinkv source, checked 2026-12-03):

- The live NVMe KV tier `src/oasiskv/ssd_tier.py` is a prototype used only by
  tests and `bench_ssd_tier.py`; no serving integration imports it. In serving,
  NVMe is only the prefix cache / session spill (`prefix_cache.py`,
  `cache_mode off|ram|nvme|mixed`). Their 256K results keep full KV in host DRAM.
  **Our live io_uring pager has no upstream reference; we own its validation.**
- Upstream's quality profile keeps `sparse_prefill` **off**. Its timing profile
  uses `dense_first_n_layers=1`, `local_window=2048`, `topk_tokens=4096`,
  `union_topk_tokens=8192`, `sink_tokens=256`, `min_context=16384`.
- Upstream decode attends a **sticky** resident set (`selector.py:172`
  `delta_select_and_evict_device`: hits refresh a last-selected stamp, at most
  `transfer_cap_c` (8–16) blocks swap per step). Ours re-selects
  `sinks + topk` from scratch every token.

## 1. Known code defects (with locations)

| ID | Defect | Where | Effect |
|---|---|---|---|
| D1 | `--basinkv-nvme` silently enables sparse prefill | `src/core/core_inkling2.inc:433,440` (`if (!pf) cfg.prefill = true`) | Every NVMe run so far used the broken prefill |
| D2 | Dense paged prefill **skips evicted blocks** without fetching or counting them | `vulkan/inkling2_attn_prefill.comp:79` (`next_resident_kb`), `:310-336` (`#elif BASINKV_PAGED`) | Once context > RAM pool, "dense" prefill attends only resident blocks; silent |
| D3 | Decode soft deadline drops late blocks (`continue`) | `vulkan/inkling2_attn_decode.comp:285-286` | Small RAM pool = quality loss (15.6% at 117K/256 MiB). Counted (`drops`) since 2026-12-03 |
| D4 | Prefix-cache save is wrong for paged KV | `core_inkling2.inc:1000` sets `full_kv_cap = full_kv_limit`; save in `core_19_mtp_timing_report.inc` (`p36_session_save_payload`, `rt->ink` branch) reads `kv_k` as contiguous logical rows | Fails mid-write above pool size; may write pool-slot order below it (unverified) |
| D5 | Index is 1.06 GiB at 1M and scanned linearly every token | `p36_ink_basin_idx_bytes` (`core_inkling2.inc:510`): 272 B per 16 tok per KV head per full layer | ~1 GiB of RAM at 1M; est. +6.7 ms/token decode at 1M (~50 t/s) |
| D6 | Decode selection has no memory between tokens | `vulkan/inkling2_basin_topk.comp` | Long self-generated reasoning only visible if re-selected; residual precision miss |
| D7 | Harness strips all `P36_BASINKV*` env | `tests/test_long_context_recall.py:476` | Every knob must be a CLI flag (hence `--basinkv-no-prefill`) |
| D8 | Harness `MiB` column is process RSS | `tests/test_long_context_recall.py` | UMA/GTT allocations invisible; not a valid memory axis |
| D9 | No GPU lease between agents | ops | Two 128K engines collided twice on 2026-12-03 (watchdog kills, one engine killed mid-load) |

---

## Phase V — verification (no engine code changes)

Preflight for **every** run (refuse to start otherwise):

- No other `p36` process: `ps -eo pid,args | grep basinkv/p36` (do not use `pgrep -f` patterns that match your own shell).
- GPU lease: create `~/.p36/gpu.lease` with your session id; abort if it exists and its pid is alive. Remove on exit. (Ops fix for D9; a 5-line wrapper, no engine change.)
- `MemAvailable` ≥ 13 GiB before start.
- `cyan-skillfish-governor-smu` running (stopped = 20–28% slower, looks like a regression).
- Output dirs on disk, not tmpfs: use `~/q36-runs/<id>/` instead of `/tmp/opencode/`.
- Stop rule: SIGTERM, wait 10 s, then SIGKILL, then confirm `free -m` recovered. Never leave an engine running.

Common command stem (`$M` = model path):

```
python3 tests/test_long_context_recall.py --model $M --ctx 131072 --seeds 1 2 3 \
  --depths 0.1 0.9 --needles-per-depth 1 --tokens 2048 --alpha 0.5 \
  --allow-loss --min-ctx 8192 --no-dense --output ~/q36-runs/<id> \
  --extra "--basinkv --basinkv-nvme --basinkv-ram-mb 2048 --basinkv-stats <ARM FLAGS>"
```

Every V-run must report: outcome per seed, `drops`/`pf_drops`, prefill t/s
(confirms which prefill ran: ~380 dense, ~600 sparse), decode t/s, and the
generated text of every miss (to classify loop vs wrong digits vs hedge).

### V0. Repeat the decisive control on fresh seeds (≈18 min)

Arm: `--basinkv-no-prefill` (topk 30), seeds 4 5 6, **plus the dense arm on the
same seeds** (drop `--no-dense`) so both sides use the same prompts.
**Pass: 6/6, zero confabulations (WRONG_ANSWER), zero NO_ANSWER** — the dense
arm's score, because dense fits at 128K and the goal is no regression against it.
A 5/6 is a **fail** of the "no regression" goal; it may only be reported as
"≈ dense", explicitly downgrading the goal, with the confabulation listed.
Only a pass here lets `ROADMAP.md` tick the root-cause item.

**V0 run 2026-12-03 (NanoPlus-V2.1, seeds 4 5 6, `-n 2048`, temp 0): FAIL, and the
dense control also failed.** BasinKV 0/6 (0 wrong answers, 3/3 prompts never left
thinking); dense 2/6 (only seed 4 answered). Prefill 391-399 t/s = dense prefill,
0 drops, `reads=0` (the pager was never exercised). Evidence: `~/q36-runs/v0`.
Diagnosis from the generated text:

- The needle was spliced at a raw character offset, mid-word. 4 of 6 runs (dense
  included) quoted the needle, then kept copying the dangling fragment that
  followed it into the filler and never closed thinking. The 0.1 needle was
  quoted in 6/6 runs, the 0.9 needle in 2/6, identical for both arms: retrieval
  did not separate the arms. **Fixed in the harness (needles now snap to a
  sentence boundary); V0 must be rerun on the new prompts.**
- Seed 4 is a prompt where dense is clean. BasinKV still looped there, on
  NanoPlus and on GSQ-RCO-IQ3_S (`~/q36-runs/v1-gsq-s4`: dense 2/2 in 712 chars;
  BasinKV found both codes and then doubted them for 2048 tokens: "SPOONBILL-10112?
  Let's inspect carefully"). Dense and BasinKV generations diverge at about the
  3rd-15th token. So a BasinKV-specific commit/verify loop exists on top of the
  prompt artefact. BasinKV loops are also tighter (8-gram repeat 19-92% vs 1-17%).
- Not supported: sparse prefill (dense here), decode budget, pager, or
  retrieval. Attention precision (GSQ) did not remove the loop on seed 4 (n=1).

### V1. Is attention precision a robustness factor? (diagnostic only; run after Q1, ≈12 min per model)

Arm: the failing default (sparse prefill, topk 30) on **GSQ-RCO-IQ3_S**
(attn q/k/v mostly Q6_K/Q5_K, rel/sink BF16). If it passes, repeat on
**MiniPlus-R2** (all attention Q6_K) with `--basinkv-ram-mb 1024` (weights 12.39 GiB).
Note: NanoPlus and MiniPlus-V2.1 have *identical* attention quant (Q4_K), so
MiniPlus-V2.1 is not a test of this hypothesis.

| Result | Meaning | Action |
|---|---|---|
| GSQ 0/6 like NanoPlus | algorithm, not quant | none; Phase Q as planned |
| GSQ better than NanoPlus | the selector is fragile on Q4_K attention | record as a **selector limitation**; fix the selector (Q5/Q6) and re-test on NanoPlus. Changing the model is **not** a fix and does not count toward any gate |

All Phase S gates are run on NanoPlus-V2.1 (the default model); other models are
reported alongside, never instead.

Each model also needs **one dense-prefill control seed** (`--basinkv-no-prefill`)
so a failure can't be blamed on the model itself.

### V2. Can sparse prefill be rescued by budget alone? (≈12 min)

Arm: sparse prefill at the maximum budget, `--basinkv-prefill-topk 240`
(+ `--basinkv-topk 96`). Compare against V0.
**Pass:** 6/6, zero confabulations, zero NO_ANSWER (same gate as V0) → sparse
prefill is a valid *fast* mode at high budget (~30 min instead of ~3.6 h for a 1M prefill, estimated).
**Fail:** sparse prefill stays off for quality runs; Q6 (upstream parity) becomes
the only way to bring it back.

### V3. Decode budget curve with dense prefill (≈40 min)

Arms (all `--basinkv-no-prefill`): `--basinkv-topk 30 / 64 / 96 / 160`, seeds 1 2 3.
Report recall and decode t/s per arm. **Pick the smallest topk with 6/6 and zero confabulations** as the
new default (Q4). Expected cost from measured points: topk 96 ≈ 76.5 t/s,
topk 250 ≈ 68.6 t/s at 117K.

### V4. Harness fixes before Phase S (small, test-only)

- Add `--temp` (the harness hardcodes `--temp 0`; needed for the greedy-loop confound).
- Replace the RSS column with UMA residency: sum `drm-resident-*` from
  `/proc/<pid>/fdinfo/*` plus `VmRSS`; record the peak. (Fixes D8.)
- Write outputs to `--output` on disk by default.
- Classify outcomes: RECALLED / **WRONG_ANSWER** (confabulation: an answer of the
  right shape with the wrong value, e.g. COOT-77462 for COOT-65540) /
  NO_ANSWER (thinking never closed) / HEDGED (declined). WRONG_ANSWER is counted
  separately and is never merged with RECALLED or with unknown; any WRONG_ANSWER
  fails a gate.

---

## Phase Q — quality fixes (engine code)

Each item: one commit, its own ledger line in `karpathy/AlreadyTried.md` if it is
a performance verdict, and this roadmap updated in the same commit (AGENT.md rule).

### Q1. Stop `--basinkv-nvme` from enabling sparse prefill (D1)

- Delete the two `if (!pf) cfg.prefill = true;` lines; sparse prefill only via
  `--basinkv-prefill`. Keep `--basinkv-no-prefill` (already built, uncommitted)
  as an explicit override.
- Help text: mark `--basinkv-prefill` "fast, lossy; see roadmap".
- **Accept:** `p36_test --vulkan-kernels` passes; one 117K run without any
  prefill flag shows ~380 t/s prefill (dense) and recalls.

### Q2. Exact paged prefill: fetch evicted history instead of skipping it (D2)

The fix that makes quality independent of RAM pool size.

- Before each prefill chunk on a paged full-attention layer, compute the evicted
  set `{b < near_blk : l2p[b] < 0}`.
- Stream it through a bounded **staging region** of the pool in tiles of
  `T` blocks: io_uring read (existing `p36_basin_nvme_submit_reads` /
  `promote_reads`) → run a *partial* prefill attention over just that tile →
  keep per-(token, head) running max / sum / output (online softmax), exactly
  like the decode `parts` + `inkling2_attn_comb` pattern.
- Then run the existing pass over resident blocks + near window and merge.
- Overlap: read tile i+1 while the GPU computes tile i (double buffer).
- Count `pf_unserved` (must be 0 in this mode).
- Raise the paged prefill chunk to 16K tokens (read-back cost ∝ 1/chunk size).
- **Correctness test (bit-level):** 64K prompt, force eviction with
  `--basinkv-ram-mb 128`; compare final logits and the generated 256 tokens against
  the same prompt with `--basinkv-ram-mb 4096` (no eviction). Accept: max |Δlogit|
  within the f32 reorder control (online-softmax merge reorders sums), identical
  greedy tokens.
- **Cost estimate (to verify):** read-back ~2 min at 512K (2.9 GiB pool) and ~18–38 min at 1M
  (pool 2.9 GiB → 320 MiB). Compute is unchanged from dense: ~1 h at 512K, ~3.6 h at 1M (extrapolated
  from 32K and 117K; measure at 256K first).

**Status 2026-12-03: implemented, bit-exact.** Evicted blocks are read from NVMe
into staging tiles (`P36_BASIN_PF_TILE`=128) and merged with a carry kernel
(`inkling2_attn_prefill_carry_paged`). Every block below the last evicted one goes
through the tiles **in logical order**: evicted blocks come from NVMe, resident
ones (the sinks) are copied from the pool. The final pool pass masks those blocks
through `res_l2p`. The first version tiled only the evicted blocks, so they were
summed before the sinks. That reorder alone produced step-0 max |Δlogit| 2.41 (on
logprob −27 tail tokens). It was deterministic, not a race (2 runs identical,
barriers on every dispatch changed nothing, 10,904 eviction-time pool-vs-disk
compares all equal), and a no-eviction run with the same block order reproduced it
exactly. Gate (`~/q36-runs/q2run.sh`, NanoPlus-V2.1, 56,675-token prompt, ctx 64K,
`--basinkv-no-prefill`, `--basinkv-ram-mb 128` vs `4096`): step 0 **identical**
(20/20 top tokens, Δ 0), 10,904 evictions, 244,480 tile reads, `pf_unserved=0`.
Step 1 still differs, but two dense runs differ there too (0.32): that is decode
nondeterminism, separate from Q2. The accept line above is tightened to
**Δ = 0 at step 0**. The 228K needle run is delayed until P2/P3 make long prefill faster
(owner decision 2026-12-03: no 228K runs on today's slow prefill/decode).

### Q2b. Read-back cost (measured 2026-12-03)

Prefill 0→56K, per-chunk timestamps, 1 run each: plain dense **490 t/s**, pager
with everything in RAM **486 t/s**, pager with eviction (128 MiB pool) **441 t/s**
(−10%; −18% at 48–56K: 334 vs 405 t/s per chunk). About 28 s of each run is model
load plus the first chunk. The cost is the NVMe reads: every chunk re-reads every
evicted block for all 8 full-attention layers (22× amplification, 9.3 GiB at about
0.74 GB/s). The tile loop is serialized (sync → read → copy → dispatch), so the GPU
idles during the IO.

- [x] **P1 done 2026-12-03 (owner: "fix the speed under the eviction"):** with no
  `--basinkv-ram-mb`, the pool is the whole-context KV capped at MemAvailable − 1.5 GiB
  (1280 MiB at 131K). Seed 5, 106K, NVMe arm: 0 evictions, prefill 535 t/s, decode
  76.0 t/s, recall 2/2 (was 352 / 27.2 with the fixed 320 MiB pool). Original note:
  When `--basinkv-ram-mb` is
  not given, the default is 320 MiB (`core_inkling2.inc:442`), so a 56K run evicts
  although its 553 MiB KV fits. Plan: pool = full-context KV, capped by
  MemAvailable minus a floor (proposed 1.5 GiB; the box has OOM-killed user
  services before). 56K and 228K would then never evict (228K ≈ 13.2 GiB total
  vs a ~14.7 GiB ceiling). Delayed: this changes the default memory policy, so
  the floor needs an owner decision first.
- [x] **P2: prefill chunk 2048** (`P36_VK_PREFILL_CHUNK_UNSAFE=1 --prefill-chunk 2048`).
  Measured 2026-12-03, 0→56K, 1 run each: with eviction **494 t/s** (chunk 1024: 441,
  +12%); everything in RAM 523 t/s (chunk 1024: 486). Eviction overhead −16% → −6%.
  NVMe re-reads 244,480 → 124,976. Gate: step 0 identical to dense-a (Δ 0, 20/20).
  It first hung: `p36_basin_nvme_drain_writes` waited on io_uring writes that were
  queued but not yet submitted. A chunk of 2048 queues 512 writes, more than the
  256-slot bounce ring, so `queue_write` drained mid-loop. Fixed by submitting in
  the drain. This affected any `--basinkv-nvme` run with chunk > 1024, including
  the README's `--prefill-chunk 2048` server command.
- [~] **P3 partly done 2026-12-03:** each prefill chunk queues every evicted block's
  read at its start (io_uring, 4096-block / 160 MiB window). Served 553,565 blocks,
  but the CPU still waits 18.5 s (layers 1–5 ≈ 3.5 s each): new reads are queued
  only when a layer asks, so the drive idles while the CPU waits on the GPU. Fix:
  a worker thread that keeps the window full, plus releasing each layer's window when
  its copy-out ends (designed, not built). Original note:
  While the layers between two full-attention
  layers compute (~0.29 s per chunk), read the next full-attention layer's evicted
  blocks into a second staging set. At 56K a layer's reads take 65–90 ms per chunk,
  so they hide almost completely. Double-buffering inside one layer's tile loop
  hides only the carry kernels (~1–2 s total). Matters at ≥400K, where eviction
  cannot be avoided. Staging grows with context (one layer's evicted set: ~54 MB
  at 56K, ~280 MB at 228K with a 320 MiB pool), so bound it by tiles.
- [ ] **P4 (optional): tile 128 → 512 blocks.** About 4× fewer syncs and dispatches
  (about 2K tiles at 56K today); staging grows to about 20 MiB.
- [-] **Rejected: per-block write durability.** Writes are drained once in the
  pre-chunk step (`core_inkling2.inc:2083`) and queued only after the forward pass,
  so none are in flight during the tile loop; there is nothing to save.

### Q3. Decode: wait for misses instead of dropping them (D3)

- Mode `--basinkv-strict` (diagnostic switch validating the release path, per
  AGENT.md): if a selected block is not resident at submit time, wait for its
  read (bounded) before submitting the token. `drops` must stay 0.
- Measure the speed cost at 117K and 256K with pools 320 / 1024 / 2048 MiB.
  Reference latency: 16 × 40 KiB reads ≈ 1.1 ms at QD16 on this SSD.
- **Decision:** if strict costs ≤ 5% at the chosen pool, make it the default for
  `--basinkv-nvme` and drop the soft deadline. This is what lets the user leave
  RAM free without losing quality: RAM then trades against speed only.

### Q4. Decode topk default from V3

Set the default to the smallest topk that gave 6/6 in V3 (expected 96).

### Q5. Sticky working set (only if Q4 leaves misses at 256K+) (D6)

**Promoted to E1 (2026-12-03):** it is the decode-speed fix under eviction, not only a
256K quality item.

Port upstream's delta selection: keep a per-(layer, kv-head) resident list with a
last-selected stamp; each token, hits refresh, at most C=8 misses replace the
stalest entries; attention reads the whole list. Keeps the model's own reasoning
visible across tokens. Validate with V3's arms at 256K.

### Q6. Upstream-parity sparse prefill (only if V2 fails and fast prefill is still wanted)

`dense_first_n_layers=1` (first full-attention layer dense), local window 2048,
per-tile topk 4096 tokens inside a chunk-level union of 8192 tokens, sink 256
tokens, min context 16K. Gate: V2's arms must reach the dense-prefill recall.

---

## Phase C — capacity from the SSD

### C1. Memory budget (NanoPlus-V2.1, Q4_1 KV, 10 KiB/token, ceiling ~14.7 GiB)

| Item | 512K | 1M | Source |
|---|---|---|---|
| Weights | 10.23 GiB | 10.23 GiB | README |
| BasinKV index (today) | 0.53 GiB | 1.06 GiB | `core_inkling2.inc:510` |
| Runtime (SWA ring, scratch, prefill slab) | ~0.5 GiB | ~0.5 GiB | estimate; measure with V4 |
| RAM KV pool | 0.3–2.9 GiB (choice) | 0.3–2.4 GiB (choice) | `--basinkv-ram-mb` |
| KV on NVMe | ~4.9 GiB | ~9.8 GiB | 37 GB free on nvme0n1 |

GSQ-RCO: +0.4 GiB weights vs NanoPlus. MiniPlus-R2 (12.39 GiB) does not fit 1M
until C2 lands.

### C2. Two-level index (D5)

- Coarse level in RAM: one entry per 512-token superblock (min/max box, INT8) →
  ~32 KiB per layer per head at 1M.
- Fine level (today's 16-token entries) only for the top superblocks, paged from
  NVMe alongside the KV block (same 40 KiB page, or a separate index file).
- Target: index RAM ≤ 150 MiB at 1M; decode scoring+topk ≤ 0.5 ms/token at 1M.
- **Gate:** V3 recall unchanged at 117K and 256K against the one-level index.

### C3. Prefix cache for paged KV (D4)

- Save = metadata only: per-layer `l2p` + logical block count, the swap-file
  path and generation id, `basin_idx` (or its coarse level after C2), SWA ring,
  conv states, logits. The KV blocks already live in the swap file; flush the
  RAM pool to it first.
- Restore = reopen the swap file, reload the map and index, warm the pool.
- Until then: refuse the save explicitly for paged runtimes (one `if` in the
  `rt->ink` branch) so it can never write the wrong rows.
- **Accept:** save at 256K, restart, restore, ask a needle question: same answer
  and same first 64 greedy tokens as without restart.

### C4. Swap location and space

- Default `~/.p36/basinkv-swap` on the internal NVMe; check free space ≥
  1.2 × KV size before prefill, refuse otherwise.
- External SSD allowed via `--basinkv-nvme-dir`; measure 40 KiB QD16 latency
  there before trusting it (the internal SSD is the measured one: 0.62 ms QD8,
  1.1 ms QD16, 2.1 ms QD32).

---

## Phase S — context ladder (validation)

Reference: **dense** where it fits (≤ ~128K NanoPlus); beyond that the reference
is **exact paged prefill (Q2) + strict decode (Q3) + topk 250**. Needles are
absolute ground truth, so the reference is a sanity check, not the gate.

**Cheap-alternative baseline (every rung ≥ 256K):** dense attention on the prompt
**truncated to its last 128K tokens** (what a user does without BasinKV). The
release config must beat it on needles placed outside the last 128K, and must not
lose to it on needles inside it. If it does not beat truncation, the long-context
mode has no reason to exist at that length.

| Rung | Context | Arms | Needles | Gates |
|---|---|---|---|---|
| S1 | 128K | dense, release config | depths 0.1/0.3/0.5/0.7/0.9 × 3 seeds | release = dense recall, 0 WRONG_ANSWER, 0 drops, no NO_ANSWER |
| S2 | 256K | reference, release, truncated-128K | same | release = reference; beats truncation outside last 128K; 0 WRONG_ANSWER; peak UMA < 14.2 GiB; decode ≥ 65 t/s |
| S3 | 512K | reference, release | depths 0.1/0.5/0.9 × 2 seeds | same; prefill time recorded |
| S4 | 1M | release only (+ reference on 1 seed if time allows) | depths 0.1/0.5/0.9 × 1–2 seeds | no loss vs S3 per depth; C3 restore verified |

The release config is: dense/exact prefill (Q1+Q2), strict decode (Q3),
topk from Q4, index from C2. It runs at the RAM pool the user chooses.

**Aggregation gate (S1–S4).** One aggregation probe per rung: e.g. a marker
word planted K times (K known, spread uniformly), question "how many times…";
plus one "list every planted item" variant. Sparse attention's known weak spot
(upstream: RULER `cwe` 50% → 0% at 240K, W=2048). Gate for the unscoped claim:
release config within ±1 of dense at S1 and exact on K at S2+ (or within ±1 of the
reference). If it fails, the rung may only be claimed as "single-fact retrieval",
and the failure is written into the README next to any long-context number.

---

## Phase K — SealKV-style KV compression (later stage: after Q2 lands and S2 passes)

Source: SealKV, arXiv 2612.02036 (Yang, Dao, Netravali, Saha, Balın, 2026-12-01).
Trellis-coded KV (CPTC, L=10, 1,024-entry codebook, tail-biting) on a randomized
Hadamard basis (RHT) with per-block mean subtraction (BMS) and per-token scales.
It keeps a BF16 sink (128 tokens) and recent window (256 tokens) and seals each
completed 16-token block once. Bits per value, scales and means included:
K4V4 4.41, K4V2/K3V3 3.41, K2V2 2.41. No calibration. No code has been released.
Results are on Qwen3 and GPT-OSS with vLLM on H100/H200.

**Claims checked 2026-12-03** (paper text, README, shaders):

| Claim (from the GLM assessment) | Verdict |
|---|---|
| Paper: 2.81× / 3.44× decode at 64K, 4-bit / 2-bit | True, but against a **BF16** baseline on H100. Our baseline is Q4_1 (5 bits/value: 80 B per 128-value row), so the byte cut here is 1.1× at K4V4 and 2.1× at K2V2, not 3.6–6.6×. |
| Lossless at ≥3 bits, state of the art at 2 | True as the paper states it. K2V2 loses 3.81 / 2.35 / 0.37 points on Qwen3-4B / 8B / 14B. Inkling-2-Mini (NoPE hybrid) is untested; K4V2 (3.41) is the safe target. |
| BMS lifts existing quantizers by up to 32 points | True as stated: GPT-OSS-120B NIAH 32K with NVFP4, at about 0.25 extra bits/value. That it helps our Q4_1 is unproven. Q4_1's per-group min runs along the head dimension of one token; BMS removes a per-channel mean across tokens, so they do not overlap. Plausible, but it needs our own A/B. |
| "Seal cadence is exactly ours" | Partly. We seal 32-token blocks (`basin_seal`); the paper seals 16-token blocks. Both work, but the paper's numbers assume B=16. |
| Fused dequant inside attention already exists | True: `KV_Q4`/`KV_Q8` decode inline in `inkling2_attn_prefill.comp` and the decode shaders. |
| "RADV wave32 forced, local_size_x=32" | **False for the hot kernels.** The engine logs "subgroup 64", and prefill attention is `local_size_x=512` with 32-lane clusters. |
| "LDS ~32 KB; full Viterbi history ~96 KB, needs truncated Viterbi" | **False.** gfx10 allows 64 KiB per workgroup (the 32 KiB in our prefill shader is an occupancy choice). Traceback stores one branch index per state per step: 128 × 2^(L−b) × b bits = 8 KiB at b=2 and 4 KiB at b=4. Exact Viterbi fits, so a truncated variant is not needed. |
| Capacity: about 2× dense context in RAM at K2V2 (Q4_1 ~320K → ~660K, NanoPlus) | Arithmetic holds: 10 → 4.8 KiB/token for the 8 full-attention layers. The real budget is C1, so take the index and runtime rows from there, not "3.1 GiB of KV". |
| Decode +9 / 15 / 21 % at 128K / 256K / 512K (dense) | Upper bound only. The slope fit is right (47 ns/token of context from 78.9 → 64.1 t/s), and 10 KiB at 437.5 GB/s is 23 ns of it. The model assumes trellis decode adds no ALU cost, which the "24 ns other" term does not support. Sparse decode: ~0 %, agreed. |
| **Prefill +21 / 42 / 51 % at 64K / 256K / 512K** | **False.** Prefill reads KV once per 16-query workgroup (`BQ=16`), so the KV bytes per query token per context token are 10 KiB / 16 = 640 B ≈ 1.5 ns, not 22.8 ns. Prefill attention is ALU- and occupancy-bound (the LDS/VGPR rework alone cut it 15 %, #716149). The paper itself reports TTFT **1.24–1.27× slower** than BF16, because sealing costs time. Expect prefill to be flat to slightly slower. |
| D1 "dense prefill 2× cheaper, 436 t/s at 117K" | **False**, same flawed prefill model. |
| D2 "pool holds 2× more blocks, so fewer evictions" | True: pool blocks and NVMe tile reads both shrink by the bits ratio. Q2 is still needed for correctness at any size the pool cannot hold. |
| D3 "topk 64 → 128 at the same bandwidth" | Weak: sparse decode is weights-bound (topk 250 already runs at 74 t/s). This is not a reason to do K. |

**What K is for:** capacity (about 2× dense context in RAM, about 2× pager density)
and possibly quality versus Q4_1. It is not a prefill speedup, and decode gains
appear only past roughly 256K in dense mode.

**Stages** (each gated; stop if a gate fails):

- **K0 (cheap, measurement only):** prefill at 64K with `P36_INK_KV_Q8=1` vs the
  default Q4_1, 3 reps. Q8 moves 1.7× the bytes. If prefill t/s barely moves,
  that confirms prefill does not depend on KV bytes. Do the same for decode at 64K
  to measure the real KV-bytes share of the 47 ns/token.
- **K1 BMS on Q4_1:** per-block channel mean, stored with the block (the pager
  disk format changes, so version it). Fold it into the attention helpers.
  Gate: needles + `p36-perplexity` not worse than Q4_1, better than Q4_1 vs F16
  on the 64K needle suite.
- **K2 RHT:** D=128 Walsh-Hadamard with fixed signs on K/V/q, one inverse on o.
  The Quest index boxes have to be rebuilt in the rotated basis (seal shader).
  Gate: K1 gates plus no loss in decode selection recall (V3 harness).
- **K3 CPTC seal kernel, K4V2 first:** exact Viterbi (fits LDS, see above),
  dequant by windowed read plus a codebook lookup in the attention kernels.
  Gate: perplexity within noise of F16; decode t/s at 64K not below Q4_1;
  prefill slowdown ≤ 5 %.
- **K4 K2V2, pager format, ladder:** re-run S2/S3 with the compressed pool.

The paper's L=10 window, 16-token blocks and sink/window sizes are starting
values to re-tune on Inkling-2-Mini, not settled choices.

---

## Phase E — speed under eviction and toward 1M (owner goal 2026-12-03)

Gate for every E item: seed 5, 106K, `--basinkv --basinkv-nvme --basinkv-topk 64`,
forced 320 MiB pool for the eviction arm plus the auto-pool arm, one run each.
`~/q36-runs/gate_check.py` flags a regression (recall, same text as the 0-eviction run
where the change is exact, t/s −5% vs `baselines.json`), and
`P36_INK_MIN_GEN_TPS=60` aborts any run whose decode (tokens 2–33) is below 60 t/s
(owner: "if it is below 60 don't even let the test finish").

**Done 2026-12-03 (uncommitted), all exact (generated text identical to the 0-eviction run):**

| Change | Prefill (evicting) | Decode (evicting) |
|---|---|---|
| Start (320 MiB pool, dense Q2 fallback, strict decode) | 360 t/s | 28.9 t/s (full run) |
| Staged exact sparse prefill (selected blocks + near window into staging; 0 fallbacks) | 471 | 21.7 (full run, noisy) |
| Prefill read-ahead (P3 partial) | 485 | — |
| `--basinkv-head-fetch`: per-KV-head cache in pool slots, per-head GPU table, K/V adjacent on disk (one 5 KiB read per head miss) | — | 43.4 (worst window, tokens 2–33) |
| + speculative top-96 prefetch | — | 42.7 (worst window; removes ⅓ of misses, extra select eats it) |

Measured limits: SSD link PCIe 2.0 x2; O_DIRECT 764 MB/s at 40 KiB (any QD),
6.7 µs per 2.5 KiB and 7.8 µs per 5 KiB read at QD64. Exact fresh top-64 changes
~80 heads per layer per token in tokens 2–33 (~36 at 33–100, ~18 at 100–228, replayed
from dumped selections); even with zero misses the 8 per-layer syncs cap decode at
~68 t/s. So exact selection cannot reach 60 t/s in the early window on this SSD.

- [ ] **E1. Sticky capped selection** (upstream `delta_select_and_evict_device`, was
  Q5), opt-in `--basinkv-sticky C` on top of head-fetch. Per (layer, KV head) working
  set; re-selected entries refresh; at most C new blocks enter per step, least recently
  selected leave. Bounds SSD reads per token at ≤ 8·C heads per layer for any context.
  Not exact: gate on recall 2/2 + the 60 t/s floor instead of same text; then S2-style
  long needles. Drop the speculative prefetch if E1 passes.
- [ ] **E2. Keep the dense-first layers resident; compress to make room.** The 2 dense
  layers re-read every evicted block per chunk (quadratic in context: ~1.9 GB per chunk
  late in a 1M prompt). Give them a full-context pool share; at 1M that is ~2.5 GiB at
  Q4_1 (≈ the whole pool) or ~1.25 GiB at K2V2 (Phase K), so this is where K pays.
  Also needed: the P3 read-ahead worker, because the six sparse layers still read
  ~1–2 GB per chunk at 1M and must overlap fully with the GPU.
- [ ] **E3. Prefill chunk 2048 under the pager by default.** Exact (P2, Δ 0), −16% →
  −6% eviction overhead at 56K; halves dense-layer passes over the context.

Expected with E1–E3 (estimates, not measured past 106K): decode ~60 t/s at any context
under eviction; prefill ~520 t/s at 106K evicting, ~300–350 at 512K, ~200–250 average
over a 1M prompt (~70–80 min). Prefill cannot stay at 535 because the two dense layers
cost grows with position (~0.12 ms/token/layer at a 53K mean → ~1.1 ms at 500K).

## Phase P — prefill speed at 1M (last stage, after E1–E3)

- [ ] **P-1. Prefix / session reuse from NVMe** (= C3, promoted). The swap file
  already holds the KV; persist it with the block map and summaries. Reload ≈ one
  sequential read (~10 GiB at ~0.8 GB/s ≈ 15–30 s) instead of ~1 h of prefill for a
  prompt seen before. Exact. No help for a first-time prompt.
- [ ] **P-2. Faster dense-attention kernel.** Dense layers run at ~5.4 TFLOP/s, near
  the fp32 peak (~6) but half of packed fp16 (~12). Packed-fp16 dot products with
  fp32 accumulation could give up to ~2× on the dense part (1M: ~45–55 min). Check
  gfx1013 dot instructions first; not bit-identical, so parity + recall gate.
- [ ] **P-3. Dense layers over the last ~128K only, sparse beyond.** Keeps prefill
  near linear (1M: ~25–35 min). Quality trade; needs the long needle + aggregation runs.
- [ ] **P-4. One dense layer instead of two.** 1M: ~50 min. Already failed recall at
  112K (F1 re-run, seed 5), so only with new evidence.

---

## Decision tree

```
V0 pass? ──no, NO_ANSWER loops──► dense prefill is not the whole fix: re-open root cause
   │      ──no, misses/WRONG_ANSWER only──► decode budget: V3 + Q4 first, then re-run V0
   │yes
V2: prefill-topk 240 passes? ──yes──► keep sparse prefill as an opt-in fast mode
   │no                                (exact prefill stays the quality default)
Q1 ► (V1 diagnostic) ► Q2 ► Q3 ► Q4 ► S1 ► S2 ──misses at 256K?──► Q5
                          │ok
                          C2 ► C3 ► S3 ► S4
                          (after S2) K0 ► K1 ► K2 ► K3 ► K4
```

## Not doing / closed

- Host-RAM tier: on a unified-memory BC-250 it frees nothing.
- Using upstream's `ssd_tier.py` as a reference implementation: it is an
  untested-in-serving prototype.
- Long benchmark sweeps: max 3 seeds per arm (user rule); stop an arm on a
  first-pair catastrophic result.
- LFM2 models in any run (owner request).

## Decision 2026-12-03: decode topk default 30 → 64

Evidence, all NanoPlus-V2.1, `--basinkv-no-prefill` (dense prefill), `-n 2048` unless noted,
fixed prompts (`9914ade`):

| arm | seed 4 | seed 5 | seed 6 | 5-needle depth prompt (s4, `-n 4096`) | decode t/s |
|---|---|---|---|---|---|
| dense | 2/2 | 2/2 | 2/2 | 5/5 (1,084 chars thinking) | 60–62 |
| topk 30 | 2/2 | **NO_ANSWER** (stuck) | 2/2 | 5/5 (999 chars) | ~75 |
| topk 64 | 2/2 | 2/2 | 2/2 | 5/5 (1,072 chars) | 72–77 |
| topk 96 | — | 2/2 | — | — | 73.3 |
| topk 250 | 2/2 | 2/2 | 2/2 | — | 74 |

Fidelity probe (teacher-forced dense trajectory, seed 4): top-1 agreement 97.8 / 98.2 / 98.7 %
and KL 0.016 / 0.013 / 0.008 nats at topk 30 / 96 / 250 (topk 64 not probed).

Reasoning-quality check: topk 64 seed 4 (two-needle) thinking was 2,810 chars with a detour
over a distractor sentence in the filler. The same prompt family at five needles showed no
detour and dense-matching length, so this is one prompt, not a pattern. Watch for it.

Limits: three seeds, two needles, plus one five-needle prompt. Only depth 0.1 and 0.9 in the
two-needle runs; the five-needle run covers 0.1–0.9. No pager activity (evicts=0) at 112K.
Decision reverts to 30 if the detour appears on more prompts.

Next: V2 (sparse prefill, `--basinkv-prefill-topk 240`) on the fixed seeds 4–6, then Q1 if V2 loops.

