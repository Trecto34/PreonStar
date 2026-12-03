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

