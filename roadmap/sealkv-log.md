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
