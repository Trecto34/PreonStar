# Contributing to PreonStar

Thank you for contributing to PreonStar (`p36`). PreonStar is a focused,
high-performance C99 and Vulkan LLM inference engine tuned on the AMD BC-250
(and runnable on generic Vulkan 1.1+ devices).

Test every change against the failure modes it can realistically affect. The
project maintains two regression tracks: **correctness** and **speed**. Do not
send changes that affect inference, Vulkan kernels, prompt rendering, KV cache,
or the server API without checking that outputs remain correct. A speed
regression is acceptable only when it addresses a correctness bug, and the
tradeoff is called out explicitly.

## Table of Contents

- [Before You Start](#before-you-start)
- [Development Guide](#development-guide)
  - [Prerequisites](#prerequisites)
  - [Repository Layout](#repository-layout)
  - [Building](#building)
  - [Working on Vulkan Shaders](#working-on-vulkan-shaders)
  - [Code Style and Design Rules](#code-style-and-design-rules)
- [Testing and Benchmarking](#testing-and-benchmarking)
  - [Model-Free CI Gate](#model-free-ci-gate)
  - [Correctness Regression Tests](#correctness-regression-tests)
  - [Reference Vector Refresh](#reference-vector-refresh)
  - [Release QA](#release-qa)
  - [Speed Regression Tests](#speed-regression-tests)
- [Documentation Guide](#documentation-guide)
  - [Where to Update Docs](#where-to-update-docs)
  - [Code Comments and Evidence](#code-comments-and-evidence)
- [Opening a Pull Request](#opening-a-pull-request)
  - [Branching and Commits](#branching-and-commits)
  - [Pre-PR Checklist](#pre-pr-checklist)
  - [Pull Request Template](#pull-request-template)
- [Reporting Issues](#reporting-issues)
- [Reporting Session Bugs](#reporting-session-bugs)
  - [GPU device loss](#gpu-device-loss)
- [Disk KV Cache File Format](#disk-kv-cache-file-format)
- [Licensing](#licensing)

---

## Before You Start

- **Working on performance?** Read
  [`docs/research/karpathy/CAMPAIGN.md`](../docs/research/karpathy/CAMPAIGN.md) and
  [`docs/research/karpathy/AlreadyTried.md`](../docs/research/karpathy/AlreadyTried.md) first
  so you know the measurement gates, noise floors, and already-tested dead ends.
- **New to the codebase?** Skim [`docs/architecture.md`](../docs/architecture.md)
  and [`docs/README.md`](../docs/README.md) to see how the engine and docs fit
  together.
- **Large changes or format bumps?** Open an issue or discussion first if your
  change touches on-disk formats (KVC snapshots, BCQ manifests), public HTTP
  endpoints, or adds a new model architecture.
- **Found a security problem?** Do not open a public issue. Report it privately
  as described in [`SECURITY.md`](SECURITY.md).
- **Contributing code?** You agree it ships under the project's AGPL-3.0
  license ([`LICENSE`](../LICENSE), [`NOTICE`](../NOTICE)). See
  [Licensing](#licensing) for the details.

---

## Development Guide

### Prerequisites

- **C toolchain:** GCC or Clang (`build-essential`), GNU `make`.
- **Vulkan headers and loader:** `libvulkan-dev` and a working Vulkan 1.1+
  driver (Mesa/RADV on AMD Linux, with BC-250 setup in
  [`docs/hardware/bc250.md`](../docs/hardware/bc250.md)).
- **Shader compiler:** `glslangValidator` **16.5.0 or newer** on `PATH` (called
  by the repository's `./scripts/glslc` wrapper).
  > Note: Ubuntu 24.04's packaged `glslang 15.1.0` rejects
  > `GL_EXT_integer_dot_product` under `--target-env vulkan1.1`. CI installs
  > `glslang 16.5.0`. See [`.github/workflows/ci.yml`](workflows/ci.yml)
  > for the exact install snippet.

### Repository Layout

PreonStar uses a small number of top-level C translation units that `#include`
ordered `.inc` slices from `src/`:

| Path | Responsibility |
|---|---|
| `p36.c`, `p36.h`, `src/core/*.inc` | Model loading (GGUF and BCQ), tokenizer, CPU reference backend, Vulkan graph scheduling, sessions, Inkling-2 / Adaptive-Harmonic, disk-KV serialization |
| `p36_vulkan.c`, `p36_gpu.h`, `src/vulkan/*.inc` | Vulkan device/queue setup, hazard/barrier tracker, buffer arena, profiler, kernel wrappers (`vk_14_inkling2.inc`, `vk_16_bcq.inc`, etc.) |
| `vulkan/*.comp` | GLSL compute shaders compiled into gitignored `.spv` files by `Makefile` |
| `p36_server.c`, `src/server/*.inc` | OpenAI/Anthropic-compatible HTTP server, SSE streaming, tool-call parsing, disk-KV policy, CLI option parsing |
| `p36_cli.c`, `p36_help.c` | CLI runner, linenoise REPL, interactive transcript handling, `--help` output |
| `p36_agent.c`, `src/agent/*.inc` | Native coding agent, tool execution, session budgets |
| `p36_bench.c`, `p36_eval.c`, `src/eval/*.inc` | Throughput benchmark (`p36-bench`) and evaluation harness (`p36-eval`) |
| `p36_stage.c`, `p36_rpc.c`, `p36_remote.c` | Distributed-inference node (`p36-stage`). See [`docs/distributed-inference.md`](../docs/distributed-inference.md) |
| `tests/` | C test runner (`tests/p36_test.c`), committed reference vectors (`tests/test-vectors/`), regression guides |
| `docs/` | User, hardware, API, architecture, testing, and benchmark documentation |

### Building

The default `make` target builds the generic Vulkan binary. It still selects
the BC-250 fast path automatically when it detects that device. The
`vulkan-bc250` target asserts the device at startup. Build both when you touch
the backend.

```sh
make clean
make -j"$(nproc)"           # default build (all binaries + SPIR-V shaders)
make vulkan-generic         # runtime capability detection
make vulkan-bc250           # BC-250 asserted target
make cpu                    # verify CPU-only reference build still compiles
make release-build-check    # generic/BC-250 Vulkan + CPU builds with -Werror
```

### Working on Vulkan Shaders

When you add or edit a compute kernel under `vulkan/`:

1. **Write or edit the GLSL source** in `vulkan/<name>.comp`. Declare an
   explicit `local_size_x`, document the exact subgroup-size requirements in
   the header comment, and add any compile-time `-D...` variants.
2. **Register it in `Makefile`.** Add `vulkan/<name>.spv` to the SPIR-V list
   and add the `$(GLSLC)` build rule. Never commit compiled `.spv` files.
3. **Wire the pipeline in `src/vulkan/`.** Declare `p36_vk_kernel` and
   initialize it with
   `P36_VK_KERNEL("vulkan/<name>.spv", n_bindings, push_bytes, write_mask)`.
   Check that **`write_mask` accurately marks every written binding**, so the
   automatic hazard/barrier tracker inserts exact RAW/WAW/WAR barriers.
4. **Run the numeric checks and profile.** Run `./p36_test --vulkan-kernels` and
   `./p36_test --gpu-cpu-parity`, or end-to-end coherence/KL tests for
   BCQ/Inkling-2 kernels. Inspect per-kernel GPU timings and barrier counts
   with `P36_VK_PROF=1 P36_VK_PROF_KERNEL=1`.

### Code Style and Design Rules

- **Use C99 only (`-std=c99 -Wall -Wextra`).** Do not introduce C++. Keep
  builds warning-free (`make release-build-check` builds with `-Werror`).
- **Keep the production path whole-model Vulkan.** Model loading stays
  `mmap`-backed. Do not eagerly copy full GGUFs into RAM. The CPU backend is a
  reference/debug path, not the production performance target.
- **Keep APIs narrow.** CLI and server code should not depend on tensor or
  Vulkan internals.
- **Avoid permanent semantic flags.** Diagnostic environment switches (like
  `P36_VK_PROF`) are welcome. Avoid leaving multiple competing production math
  paths behind user-facing flags.
- **Runtime safety on UMA systems:** Do not run multiple large-model processes
  concurrently (the instance lock is intentional). Avoid huge CPU-only
  inference runs on Linux.

---

## Testing and Benchmarking

### Model-Free CI Gate

GitHub Actions (`.github/workflows/ci.yml`) builds every binary and runs the
model-free, GPU-free gate on every push and pull request:

```sh
make -j"$(nproc)"
make check
```

Make sure `make check` passes locally before you open a PR.

### Correctness Regression Tests

The C test runner is `p36_test`. Running it without arguments is equivalent to
`--all` and includes model-backed groups. The default `make test` target runs
the model-independent evaluator and agent tests, plus selected p36 unit, cache,
protocol, fixture, and server groups:

```sh
make test                  # default model-independent suite
./p36_test --all           # every registered test; model/Vulkan required
```

Useful narrower checks:

```sh
./p36_test --server
./p36_test --logprob-vectors
./p36_test --long-context
./p36_test --tool-call-quality
./p36_test --qwen-tool-call-quality
./p36_test --vulkan-kernels
./p36_test --gpu-cpu-parity
```

What they cover:

- `--server`: request parsing, Qwen chat rendering, streaming, native tool-call
  parsing, thinking controls, disk-KV cache bookkeeping, and other server-side
  logic. It is the best quick check for API and prompt-rendering changes.
- `--logprob-vectors`: compares local token bytes and top-logprob slices
  against the llama.cpp reference fixtures in `tests/test-vectors/`. It catches
  tokenizer, template, attention, and logits regressions.
- `--long-context`: runs the long-context security continuation regression from
  `tests/long_context_security_prompt.txt` unless `P36_TEST_LONG_PROMPT` is set.
- `--tool-call-quality`: exercises actual model behavior for tool-call emission
  in both fast and exact paths.
- `--qwen-tool-call-quality`: exercises native Qwen tool-call emission through
  the OpenAI-compatible request path.
- `--vulkan-kernels`: isolated Vulkan kernel numeric checks.
- `--gpu-cpu-parity`: compares live CPU and Vulkan logits on the same generated
  suffix, with p36 top-1 and top-k overlap gates.

The runner defaults to the model path compiled into `p36.h`. Override paths and
fixtures when needed:

```sh
P36_TEST_MODEL=/path/to/model.gguf ./p36_test --logprob-vectors
P36_TEST_VECTOR_FILE=/path/to/llama.vec ./p36_test --logprob-vectors
P36_TEST_LONG_PROMPT=/path/to/prompt.txt ./p36_test --long-context
P36_TEST_VECTOR_CASE=short ./p36_test --gpu-cpu-parity
```

### Reference Vector Refresh

`tests/test-vectors/qwen3.6-35b-a3b` contains committed short and long-context
continuation vectors. They were captured from llama.cpp with the Qwen3.6 Q8_0
reference GGUF, using greedy decoding, thinking disabled, and `top_logprobs=20`.
Checkpoint-scoped directories keep fixtures from different model revisions
separate. Comparing by token bytes catches tokenizer/template/attention
regressions before they become long generation failures. They are the default
offline reference, so building and testing PreonStar does not require llama.cpp
or GGML libraries.

The default reference test consumes committed llama.cpp results and does not
link llama.cpp:

```sh
make test-reference
```

Keep experimental captures out of Git:

```sh
make test-vectors-local LLAMA_BUILD_DIR=llama.cpp/build
make test-reference-local
```

The local capture lives under the ignored `tests/test-vectors/local/`
directory. To run the live CPU-vs-llama.cpp gates, build the optional runner:

```sh
make test-llama LLAMA_BUILD_DIR=llama.cpp/build
make test-llama-long LLAMA_BUILD_DIR=llama.cpp/build
```

Only `make test-vectors-refresh` updates the tracked reference corpus. Review
its JSON, manifest, and compact vector diff together.

Hosted official-model comparisons use OpenRouter and the native p36 scorer.
See `tools/gguf-tools/quality-testing/README.md`. The API key and private response
captures stay outside version control.

### Release QA

The release checks are split so quick source tests do not require loading a
model:

```sh
make test                    # unit, parser, protocol, cache and fixture tests
make test-vulkan             # isolated Vulkan kernel coverage
make test-model              # generation, CPU/Vulkan and fusion parity
make test-session-batch      # Vulkan 1/2/4/8-session full-logit/state oracle
make test-server-live        # live HTTP, CORS and Responses API smoke test
make test-server-batching    # concurrent requests against one 4-slot server
make benchmark-session-batch # old, 1/2/4/8-slot, and ordered-fallback server runs
make test-streaming          # resident/warm/cold/pressure/full-layer matrix
make benchmark-gate          # conservative BC-250 throughput floor
make release-build-check     # generic/BC-250 Vulkan and CPU builds with -Werror
```

`make test-release` runs the model, Vulkan, reference-vector, streaming,
benchmark-gate, and build gates. Run the session-batch, server-batching, and
session-batch benchmark targets above separately. The manual hardware, server,
agent, long-context, power, and sign-off checklist is in
[`docs/QA_BEFORE_RELEASES.md`](../docs/QA_BEFORE_RELEASES.md). Distributed inference
([`docs/distributed-inference.md`](../docs/distributed-inference.md)) is not a
release feature yet: its multi-board runs are not part of release QA. A change
to it must leave single-board output and speed unchanged, and `make check` runs
its CPU tests (`test-distributed`).

`p36-eval --suite hard-smoke` selects 12 harder cases. `--suite hard` selects
all 50. The original 92 cases remain the default `core` suite. Use
`--list-cases`, `--validate-cases`, and `--source`, `--domain`, or `--case-id`
to inspect or filter cases. `--retry-incomplete` retries answers that hit their
output limit. [`docs/EVAL_DATA.md`](../docs/EVAL_DATA.md) records sources and licenses.
Server requests may set `ignore_eos: true` with an explicit `temperature: 0`
for greedy generation of an exact length.

See [`tests/REGRESSIONS.md`](../tests/REGRESSIONS.md) for serial model and client
checks.

### Speed Regression Tests

Use `p36-bench` for throughput regressions. It reports instantaneous prefill
and generation speed at context frontiers, not one whole-run average. Prefill
is incremental. Each row measures only the newly processed suffix since the
previous frontier.

Short smoke benchmark:

```sh
./p36-bench \
  --prompt-file tests/long_context_story_prompt.txt \
  --ctx-start 32 \
  --ctx-max 64 \
  --ctx-alloc 128 \
  --gen-tokens 8
```

Before/after backend benchmark:

```sh
./p36-bench \
  -m gguf/Qwen3.6-35B-A3B-AntirezExperts-IQ2XXS-gateup-Q2K-down-Q8rest.gguf \
  --prompt-file tests/long_context_security_prompt.txt \
  --ctx-start 2048 \
  --ctx-max 32768 \
  --step-incr 2048 \
  --gen-tokens 128 \
  --csv /tmp/p36-speed.csv
```

For BCQ or Inkling-2 changes, also benchmark the affected model directory
(e.g. `-m /path/to/inkling2-mini-bcq-v1` with default `stock_t3` and
`--harmonic-mode fixed_t6` when touching Harmonic depth scaling).

Use the same machine, backend, model file, context sweep, power/thermal state,
and background load when you compare two commits. For Vulkan work, run at least
one before/after CSV and compare both `prefill_tps` and `gen_tps`. Generation is
greedy and skips EOS, so each frontier gets the same number of generated
tokens.

---

## Documentation Guide

Update documentation in the **same PR** as the code change, so docs never
drift from the binary.

### Where to Update Docs

| What changed | Update these files |
|---|---|
| CLI, server, or agent flags / env vars | `p36_help.c` (help text), [`docs/configuration.md`](../docs/configuration.md), and [`docs/server.md`](../docs/server.md) or [`docs/agent.md`](../docs/agent.md) |
| HTTP endpoints, SSE streaming, or tool-calling | [`docs/server.md`](../docs/server.md) and [`docs/llama-compat.md`](../docs/llama-compat.md) (if compat wrapper affected) |
| Supported models, quants, BCQ formats, or adapters | [`docs/models.md`](../docs/models.md) and [`README.md`](../README.md) (headline summary) |
| Vulkan/CPU backend requirements or board tuning | [`docs/backends.md`](../docs/backends.md) and [`docs/hardware/bc250.md`](../docs/hardware/bc250.md) |
| Engine internals, scheduling, or memory layout | [`docs/architecture.md`](../docs/architecture.md) and inline comments next to the code |
| Test targets, fixtures, or CI gates | [`docs/testing.md`](../docs/testing.md) and this file (`CONTRIBUTING.md`) |
| Performance experiments (kept or rejected) | [`docs/benchmarks.md`](../docs/benchmarks.md), [`docs/research/karpathy/CAMPAIGN.md`](../docs/research/karpathy/CAMPAIGN.md), and [`docs/research/karpathy/AlreadyTried.md`](../docs/research/karpathy/AlreadyTried.md) |
| User-visible features, resolved issues, or breaking format changes | [`docs/changelog.md`](../docs/changelog.md) (and [`docs/BUG_TRACKER.md`](../docs/BUG_TRACKER.md) if closing a tracked issue) |

### Code Comments and Evidence

- **Prefer concise comments beside the implementation** over separate design
  docs. Explain *why* a tensor shape, XCOAL `LPR`, barrier boundary, cache
  lifetime, or memory choice exists. Do not restate what the syntax already
  says.
- **Keep shader headers accurate.** Every `vulkan/*.comp` should state its
  dispatch grid, `local_size_x`, required subgroup size, and compile-time
  defines at the top of the file.
- **Make numbers reproducible.** Whenever you add benchmark or quality numbers
  to docs, include the exact command, hardware/driver, model/quant, and context
  length.

---

## Opening a Pull Request

### Branching and Commits

1. Fork or branch from up-to-date `main`:
   ```sh
   git checkout main && git pull --ff-only
   git checkout -b feat/short-descriptive-name   # or fix/..., perf/..., docs/...
   ```
2. Keep commits focused and atomic. Use one logical change per commit, with
   its tests and documentation updates in the same commit or PR.
3. Write clear commit messages. Use a concise imperative subject line
   (`area: what changed`, e.g. `vulkan: add direct-F32 q6r decode kernel`),
   followed by a brief body that explains *why* and summarizes verification.
4. **Never commit generated or local artifacts.** Check `git status` before
   you push. Keep compiled binaries (`p36*`, `*.o`, `vulkan/*.spv`), `logs/`,
   `tests/test-vectors/local/`, model weights, traces, and API keys out of Git.

### Pre-PR Checklist

- [ ] `make -j"$(nproc)"` and `make check` pass cleanly.
- [ ] `make cpu` and `make release-build-check` (`-Werror`) pass with zero warnings.
- [ ] Relevant correctness tests (`p36_test` groups for the area touched) pass.
- [ ] For Vulkan/inference changes: before/after `p36-bench` results (`prefill_tps` and `gen_tps`) recorded on identical hardware/model/context.
- [ ] Documentation (`docs/`, `p36_help.c`, `docs/changelog.md`, etc.) updated for any user-visible or architectural change.
- [ ] AI-assisted work disclosed: the PR says which parts were AI-written, and you reviewed, built, and tested them yourself.
- [ ] Diff reviewed for stray debug prints, unrelated edits, or untracked artifacts.

### Pull Request Template

Include the following details in your PR description:

```markdown
## Summary
- Brief description of what changed and why.

## Changes
- List the key source files, shaders, and docs touched.

## Verification
- **Machine / Backend:** (e.g., AMD BC-250, RADV GFX1013, Vulkan generic)
- **Model / Quant:** (e.g., Inkling-2-Mini-BCQ v1.0, Qwen4-35B-A3B-BCQ v3.0, or N/A for model-free changes)
- **Commands run:**
  - `make check` — pass
  - `make release-build-check` — pass
  - `./p36_test --...` — pass
  - `./p36-bench ...` — before vs after:
    - Prefill: X -> Y t/s
    - Decode: X -> Y t/s
- **Notes / Tradeoffs:** (any known limitations, format version bumps, or follow-ups)

## Documentation
- [ ] Updated relevant docs / `--help` / `docs/changelog.md` (or N/A).
```

---

## Reporting Issues

- **Bugs and feature requests:** open a GitHub issue (templates are in
  `.github/ISSUE_TEMPLATE/`). Check [`docs/BUG_TRACKER.md`](../docs/BUG_TRACKER.md) and the
  existing issues first.
- **Security problems:** report privately, see [`SECURITY.md`](SECURITY.md).
- **Questions and design discussions:** open an issue with the context and what
  you tried. Expected behavior is in
  [`CODE_OF_CONDUCT.md`](CODE_OF_CONDUCT.md).
- For generation or model bugs, include the model/quant, backend, context size,
  command line, and whether disk KV cache was enabled (see below).

## Reporting Session Bugs

For debugging a failing generation, keep the trace:

```sh
./p36-server --trace /tmp/p36-trace.txt ...
```

Attach the trace, command line, model file, backend, context size, and whether
disk KV cache was enabled.

### GPU device loss

A GPU hang (most often the kernel watchdog firing on a dispatch that ran too
long) destroys the Vulkan context. Every subsequent call against that device
fails. The backend latches this the first time a submit-path call reports
`VK_ERROR_DEVICE_LOST`. It prints one diagnostic, refuses further GPU work, and
fails the forward pass rather than returning uncomputed results. The latch is
one-way. Dispatches in flight when the context died produced nothing, so there
is no safe way to resume. Restart the process.

If it reproduces, lower `--prefill-chunk`. A chunk large enough to push one
dispatch past the watchdog is the usual cause. On Linux with amdgpu, check
`journalctl -k` for a ring timeout. `P36_VK_FAULT_INJECT_LOST=<n>` forces the
n-th submit to report device loss, so you can exercise the unwind path without
a real hang (diagnostic only).

---

## Disk KV Cache File Format

The practical disk-KV-cache guide (what it does, cache-key scheme, tuning
knobs) is in the [Disk KV Cache](../docs/configuration.md#disk-kv-cache) section
of the configuration guide. This section gives the exact on-disk byte layout,
for anyone who changes the format itself.

A cache file is:

```text
KVC fixed header, 48 bytes
u32 rendered_text_bytes
rendered_text_bytes of UTF-8-ish token text
P36 session payload, payload_bytes from the KVC header
optional tool-id map section
```

The header is little-endian:

```text
0   u8[3]  magic = "KVC"
3   u8     version = 1
4   u8     representative model tensor quant bits: 1-6 or 8
5   u8     save reason: 0 unknown, 1 cold, 2 continued, 3 evict, 4 shutdown
6   u8     extension flags, bit 0 = appended tool-id map
7   u8     reserved
8   u32    cached token count
12  u32    hit count
16  u32    context size the snapshot was written for
20  u8[4]  reserved
24  u64    creation Unix time
32  u64    last-used Unix time
40  u64    P36 session payload byte count
```

The rendered text is the tokenizer-decoded text for the cached token prefix.
It is both the human-inspectable prefix and the lookup identity. Its SHA1 is
the filename, and a file is reusable only when those bytes are a prefix of the
incoming rendered prompt. After load, the exact checkpoint tokens from the p36
payload remain authoritative. Only the incoming text suffix after the cached
bytes is tokenized.

The optional tool-id map is present only when header extension bit 0 is set.
It stores unguessable API tool call IDs back to the exact `<tool_call>` block
the model sampled. This applies to tool calls whose block is present in the
rendered cached text. A restarted server can thus still render later client
history byte-for-byte, even if the client reorders JSON arguments:

```text
0   u8[3]  magic = "KTM"
3   u8     version = 1
4   u32    entry count

For each entry:
0   u32    tool id byte length
4   u32    sampled block byte length
8   bytes  tool id
... bytes  exact sampled <tool_call> block
```

This section is auxiliary replay memory, not model state. A cache hit restores
the session payload first, then loads the map if present. Before rendering a
request, the server can also scan cache files for the tool IDs in the client
history and load just those mappings. Exact replay can thus survive server
restarts even when the matching KV snapshot is not the one ultimately used for
the rendered-prefix hit.

The p36 session payload starts with fourteen little-endian `u32` fields for
version 2, or sixteen fields for typed-KV version 3:

```text
0   magic = "P36 "
1   payload version = 2 (f16 KV) or 3 (typed KV)
2   saved context size
3   prefill chunk size
4   checkpoint token count
5   vocabulary size
6   layer count
7   KV head count
8   key head dimension
9   value head dimension
10  recurrent convolution width
11  recurrent convolution dimension
12  recurrent state dimension
13  recurrent dt rank
14  K cache type (version 3 only)
15  V cache type (version 3 only)
```

Then it stores:

- `u32[token_count]` checkpoint token IDs.
- `float32[vocab_size]` logits for the next token after that checkpoint.
- For each full-attention layer: a `u32` row count followed by all K and V
  rows in the selected `f16`, `q8_0`, or `q4_0` cache type.
- For each recurrent layer: its `float32` convolution history and recurrent
  state tensors.

Version 1 is a legacy token-only input. The loader rebuilds it by prefilling
the saved token sequence. Current writes use version 2 or 3 and persist the
complete Qwen full-attention and recurrent state. Logits are raw IEEE-754
`float32` values saved immediately after the checkpoint tokens. A loaded
snapshot can thus sample or continue from the exact next-token distribution
without one extra decode step. MTP draft logits/state are not persisted. After
loading a disk checkpoint the draft state is invalidated and rebuilt by normal
generation. The tensor payload is p36-specific KV/session state, not a generic
inference graph dump. It is expected to be portable only across compatible
`p36.c` builds for this model layout.

---

## Licensing

PreonStar is released under the GNU AGPL v3.0 only, with the attribution term
in [`NOTICE`](../NOTICE) (see [`LICENSE`](../LICENSE)). By submitting a pull request
you agree that:

- your contribution is licensed under the same terms,
- you have the right to submit it, and
- the maintainer (Trecto) may also license it under other terms, for example
  when granting a project permission to use PreonStar outside the AGPL.

If your change includes code or data from another project, keep its copyright
notice and license, and mention it in the pull request.
