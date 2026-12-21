# Agent Notes

**Looking for a file?** `docs/MAP.md` has the repo layout and an old-path to new-path table (engine sources in `src/`, vendored `linenoise`/`rax` in `third_party/`, launchers/`glslc`/`download_model.sh` in `scripts/`, tools/packaging in `tools/`, docs/changelog/roadmaps/research in `docs/`). Read it before rebasing or moving work.

**Working on performance?** Read `docs/research/karpathy/CAMPAIGN.md` first — it is the map
for the optimization campaign: current state, the files that track it, the rules
that decide a verdict, the open items ranked, the exact commands, and the closed
dead ends (do not re-litigate those). `docs/research/karpathy/AlreadyTried.md` is the
authoritative rejection ledger and must be read before proposing a change.

`p36.c` is a Qwen3.6-35B-A3B specific inference engine. It is not a generic
GGUF runner. The goal is a small, readable, high-performance C codebase.

## Goals

- Keep the production path as whole-model Vulkan graph inference.
- Keep model loading mmap-backed; do not eagerly copy the full GGUF.
- Keep the CPU backend CPU-only and use it only as reference/debug code.
- Preserve correctness before speed. Do not keep a faster path with unexplained
  attention, KV cache, or logits drift.
- Make long local agent sessions practical through live KV reuse and disk KV
  checkpoints.

## Quality Rules

- Comment important inference code where the model mechanics, cache lifetime,
  memory policy, or API orchestration are not obvious from the local code.
- Prefer comments beside the implementation over separate design documents.
- Keep comments instructive and compact: explain why a shape, ordering, cache
  boundary, or memory choice exists.
- Keep public APIs narrow. CLI/server code should not know tensor internals.
- Do not add permanent semantic variants behind flags. Diagnostic switches are
  fine when they validate the one release path.
- Do not introduce C++.
- Every kept change MUST be committed. When a change is kept (accepted by
  the gate, default on, or kept by owner decision), commit it before
  starting the next item: one commit per change, with its ledger entry,
  evidence and roadmap update in the same commit. A delayed or rejected
  experiment gets its own commit for the ledger/roadmap record. Never leave
  kept work as "uncommitted" in the tree or the roadmap.

## Safety

- Avoid large CPU inference runs on Linux; the CPU path has previously exposed
  kernel VM failures with very large mappings.
- Do not run multiple huge model processes concurrently. The instance lock is
  intentional.
- Prefer short Vulkan smoke tests for build verification.

## Layout

- `src/p36.c`: model loading, tokenizer, CPU reference code, Vulkan graph scheduling,
  sessions, disk-cache payload serialization.
- `src/p36_cli.c`: command line, linenoise REPL, interactive transcript handling.
- `src/p36_server.c`: OpenAI/Anthropic compatible HTTP API, worker queue, streaming,
  tool-call mapping, disk KV cache policy.
- `src/p36_vulkan.c`: Vulkan runtime and kernel wrappers.
- `vulkan/*.comp`: compute kernels.
- `tests/`: unit and live integration tests.
- `third_party/`: vendored `iris/`, `linenoise.{c,h}`, `rax.{c,h,malloc.h}`.
- `misc/`: ignored notes, experiments, and old planning material.

## Hardware Targets

- AMD BC-250 (GFX10.1/gfx1013, 16 GB unified GDDR6) via Vulkan/RADV on Linux.
  Codename "Cyan Skillfish", cut-down PS5 APU. No cooperative-matrix or mesh
  shader support, so there are no matrix cores to target.
- CU count is board-dependent: 24 stock, 40 with the optional kernel unlock
  described in BC250.md. Check with `RADV_DEBUG=info` before doing any
  occupancy work — whether a dispatch fills the device depends on it, and the
  right fix for an under-filled kernel differs accordingly.
- Unified memory, ~10-14 GB usable for the model after OS and KV cache.
- Weight buffers map directly from GGUF with no copy via
  VK_EXT_external_memory_host. No staging-buffer path.
- Q2 routed-expert quant only. The memory budget is too tight for Q4.

## Testing

Use `make` for build validation. Use `make test` for unit/regression tests when a
model and Vulkan are available. Use live server tests only when intentionally
testing the API surface.

## Notes
- Do not edit local `ds4/` or `llama.cpp/` checkouts. They are ignored and are
  optional references, not build dependencies.
