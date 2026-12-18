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
