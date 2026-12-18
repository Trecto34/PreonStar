# SealKV log (feat/sealkv)

Every entry: UTC time, HEAD before the change, what changed, command, numbers, verdict.

## 2026-12-17T02:02Z — worktree + design plan
- Worktree `.worktrees/sealkv`, branch `feat/sealkv` from local `main` 7ac0e1c.
- Reference repo cloned read-only to `/home/server/sealkv-ref/src` (outside the tree).
- Packs present: `~/bcq-models/qwen4-35b-bcq-v4a-cal4a-u8` (BCQ-S, no MTP file) and
  `~/bcq-models/qwen4-35b-bcq-m` (BCQ-M, with mtp.safetensors).
- Wrote `roadmap/sealkv-plan.md` (layout, codec, seal cadence, kernels, phases).
- Disk: `/` 27 GB free (floor 23 GB) — keep build/log output small.
