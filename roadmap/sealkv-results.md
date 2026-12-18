# SealKV results: BC-250, BCQ-S and BCQ-M (2026-12-18)

Branch `feat/sealkv` (from `main` 7ac0e1c), worktree `/home/server/q36/.worktrees/sealkv`. One BC-250
(gfx1013, RADV, 15.34 GiB UMA), GPU governor active. Every run went through `tests/sealkv/guard.sh` or the
needle script (oom_score_adj 1000, kill below 250 MiB MemAvailable, `/` above 23 GB, one p36 process at a
time). Packs: BCQ-S `qwen4-35b-bcq-v4a-cal4a-u8` (11.81 GiB), BCQ-M `qwen4-35b-bcq-m` (12.43 GiB).
Caches: Q8/Q4 (`-ctk q8_0 -ctv q4_0`, default), Q4/Q4, K4V2 (`sealkv4`/`sealkv2`), K2V2 (`sealkv2`/`sealkv2`).
Step-by-step log with commands and receipts: [sealkv-log.md](sealkv-log.md). Copied receipts:
[logs/sealkv-20261218/](../logs/sealkv-20261218/).

## Approval

| Criterion | Result | Verdict |
|---|---|---|
| Clear context headroom gain | BCQ-M: Q8/Q4 is guard-killed at 131K; K4V2 PASS at 131K and CEIL_K4V2; K2V2 PASS at CEIL_K2V2. 131K + MTP fits only with K2V2 (BCQ-M) or K4V2/K2V2 (BCQ-S). | MET |
| pass@1 == 1.0 / 1.0 | 1.0 / 1.0, 0 loops, all 8 pack × cache runs | MET |
| Needle PASS (64K, 131K+) | SealKV PASS at 64K and 131K on both packs, and at CEIL_LIST on BCQ-M | MET |
| eval6 assistant KL delta ≤ +0.002 vs Q8/Q4 | KL(Q8/Q4 ‖ cache) on assistant tokens: K4V2 0.0107 (S) / 0.0118 (M), K2V2 0.0154 / 0.0170. Q4/Q4 drifts 0.0094 / 0.0110 by the same measure. dNLL on the real tokens is 0 or negative inside the 95% CI. No BF16 teacher on the BC-250, so the teacher-KL delta cannot be measured. | NOT MET as measured (drift 5-8× the threshold; same order as Q4/Q4) |
| Acceptable RDNA 2 throughput | Decode MTP off: equal at 2K-8K, +3-9% at 32K, equal at 131K. Prefill: 0-9% slower (sealing). | MET |
| BCQ-M context target ≥ 150K comfortable | K4V2 CEIL_K4V2_SHORT; K2V2 CEIL_K2V2_SHORT | CEIL_VERDICT_150 |
| BCQ-M hard ceiling ≥ 250-300K | CEIL_HARD | CEIL_VERDICT_250 |

Recommendation: CEIL_RECOMMENDATION

## Quality

eval6: 120 chunks × 2048 tokens; reference = the same pack with Q8/Q4 (`--write-ref --ref-k 512`). KL and top-1
are drift from Q8/Q4. dNLL = NLL(cache) − NLL(Q8/Q4) on the real next tokens, 95% CI over chunk means.

| Pack | Cache | KL asst | Top-1 asst | dNLL asst (95% CI) | KL all tokens | WikiText-2 PPL | pass@1 |
|---|---|---|---|---|---|---|---|
| BCQ-S | Q8/Q4 | ref | ref | ref | ref | 6.8502 ± 0.0466 | 1.0 / 1.0 |
| BCQ-S | Q4/Q4 | 0.00944 | 97.59% | −0.00494 ± 0.00336 | 0.12353 | 6.8500 | 1.0 / 1.0 |
| BCQ-S | K4V2 | 0.01065 | 97.19% | −0.00465 ± 0.00343 | 0.13780 | 6.8479 | 1.0 / 1.0 |
| BCQ-S | K2V2 | 0.01538 | 96.61% | −0.00137 ± 0.00435 | 0.17156 | 6.8626 | 1.0 / 1.0 |
| BCQ-M | Q8/Q4 | ref | ref | ref | ref | 6.8092 ± 0.0462 | 1.0 / 1.0 |
| BCQ-M | Q4/Q4 | 0.01104 | 97.48% | −0.00035 ± 0.00261 | 0.12478 | 6.8144 | 1.0 / 1.0 |
| BCQ-M | K4V2 | 0.01176 | 97.18% | −0.00786 ± 0.00400 | 0.14424 | 6.8125 | 1.0 / 1.0 |
| BCQ-M | K2V2 | 0.01695 | 96.59% | −0.00130 ± 0.00508 | 0.17890 | 6.8252 | 1.0 / 1.0 |

WikiText-2: `-c 2048 --prefill-chunk 256` (the 2048-wide scoring buffer was guard-killed twice; see the log).

Needles (p36-server `--nothink`, phrase at 40% depth in repo markdown, MTP off):

| Pack | Cache | 64K | 131K (min MemAvailable) |
|---|---|---|---|
| BCQ-S | Q8/Q4 | PASS | PASS (464 MiB) |
| BCQ-S | Q4/Q4 | PASS | not run |
| BCQ-S | K4V2 | PASS | PASS (915 MiB) |
| BCQ-S | K2V2 | PASS | PASS (1078 MiB) |
| BCQ-M | Q8/Q4 | PASS | GUARD KILL (82 MiB) |
| BCQ-M | Q4/Q4 | PASS | PASS (383 MiB, ceiling run) |
| BCQ-M | K4V2 | PASS | PASS (383 MiB) |
| BCQ-M | K2V2 | PASS | PASS (568 MiB) |

## Speed

`p36-bench`, 3 interleaved reps (S and M alternate per rep), mean with min..max in the log. Prefill t/s /
decode t/s. MTP: BCQ-M's `mtp.safetensors` on both packs, `--mtp-draft 5 --mtp-margin 1.0`.

| Pack | Cache | 2K | 8K | 32K | 131K | 2K MTP | 32K MTP | 131K MTP |
|---|---|---|---|---|---|---|---|---|
| S | Q8/Q4 | 866 / 95.6 | 1065 / 92.1 | 997 / 79.8 | 883 / 79.8 | 821 / 140.0 | 1003 / 127.1 | KILL (245 MiB) |
| S | Q4/Q4 | 821 / 91.7 | 934 / 89.4 | 972 / 78.7 | — | 793 / 138.4 | 877 / 126.1 | — |
| S | K4V2 | 1003 / 94.3 | 965 / 92.6 | 967 / 81.9 | 808 / 79.3 | 952 / 119.8 | 884 / 131.0 | 815 / 101.8 |
| S | K2V2 | 977 / 95.0 | 1026 / 91.8 | 969 / 81.6 | 832 / 75.6 | 944 / 119.6 | 936 / 125.7 | 816 / 90.8 |
| M | Q8/Q4 | 1007 / 99.2 | 1027 / 95.6 | 1040 / 81.9 | KILL (249 MiB) | 895 / 123.6 | 975 / 133.8 | skipped |
| M | Q4/Q4 | 812 / 94.7 | 1008 / 91.6 | 1021 / 83.8 | — | 790 / 148.4 | 956 / 126.6 | — |
| M | K4V2 | 975 / 98.3 | 1007 / 94.6 | 984 / 87.1 | 783 / 80.1 | 910 / 156.6 | 922 / 132.6 | KILL (246 MiB) |
| M | K2V2 | 954 / 82.0* | 995 / 95.4 | 975 / 89.5 | 829 / 82.3 | 924 / 122.6 | 908 / 138.1 | 784 / 104.5 |

\* one rep at 52.2 t/s; the other two 96.7 and 97.0. S K2V2 131K off r3 (70.5 t/s, 420 MiB) is also low.
S Q8/Q4 2K has a cold-start rep (637 t/s prefill). MTP decode varies ±15% between caches with draft
acceptance on one prompt; there is no consistent sign. Each KILL is one run; the configuration was not
repeated. Q4/Q4 was not in the 131K phase.

## Memory and context (BCQ-M)

Server context buffers at `-c 136000`: Q8/Q4 1620.9 MiB, Q4/Q4 1288.8 MiB, K4V2 1153.1 MiB. Raw KV at 131K
(p36-bench): Q8/Q4 1040.5 MiB, K4V2 590.5 MiB, K2V2 430.6 MiB.

CEILING_TABLE

## Caveats

- KL is drift from the pack's own Q8/Q4 cache, not KL against the BF16 teacher (not on the BC-250).
- Q4/Q4 is a strong alternative to K4V2: similar drift and PPL, no sealing cost, and the 131K needle passes
  on BCQ-M. K4V2 saves about 135 MiB over Q4/Q4 at 131K; K2V2 about 280 MiB.
- p36 has no disk checkpoint, stage checkpoint, or session mark for a SealKV cache (it refuses them).
- One platform reset (parity error, reset via 0xCF9) during the short speed gate; not reproduced. One block of
  runs was contaminated by an outside p36-agent and was re-run after it stopped.
