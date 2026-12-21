# QA before releases

This is the release gate for PreonStar. Run it before you tag or publish a
release build. It focuses on the paths that regressed in the past. These are Qwen prompt
rendering, Vulkan kernels and fusions, SSD expert streaming, long context
state, disk KV checkpoints, server protocols, and the native agent.

Do not run multiple model processes at once. For every model-backed run, record
the commit, BC-250 firmware and Mesa version, GGUF filename and checksum,
context size, cache types, and all non-default flags.

## 1. Repository and build sanity

- Start from a clean tree: `git status --short`.
- Run `git diff --check` before committing.
- Build the generic Vulkan, BC-250-checked Vulkan, and CPU release
  configurations with warnings promoted to errors: `make release-build-check`.
- Do not fix release warnings with a global suppression. A narrow suppression is
  acceptable only for a test translation unit that intentionally includes
  another C file and leaves unrelated static functions unused.
- Check that `./p36 --help`, `./p36-server --help`, `./p36-agent --help`,
  `./p36-bench --help`, and `./p36-eval --help` render without stale options.
- Check that the release binaries use the intended Vulkan loader and Mesa
  RADV driver with `ldd ./p36` and `vulkaninfo --summary`.

## 2. Core regression tests

- Run `make test`.
- Run the isolated Vulkan numeric suite: `make test-vulkan`.
- Run the model-backed suite: `make test-model`.
- Run the tracked reference vectors: `make test-reference`.
- Run `./p36-eval --self-test-extractors` explicitly after evaluator changes.
- Any assertion, hang, non-finite logit, invalid tool call, or unexplained skip
  is a release blocker.

## 3. Continuation quality gates

Tokenizer, template, routing, quantization, KV, attention, or output-head
changes require teacher-forced continuation testing. One sampled chat answer is
not evidence of parity.

- Run `make test-reference` against the committed llama.cpp vectors.
- Run the 100-case OpenRouter fixture for every released GGUF using
  `tools/gguf-tools/quality-testing/score_openrouter`.
- Keep the `summary` and `api_summary` lines for every model.
- Compare the candidate TSV with the previous release using
  `python3 tools/gguf-tools/quality-testing/compare_scores.py OLD.tsv NEW.tsv`.
- Treat a material NLL, first-token, API top-1, pair-order, or extra-logit
  regression as blocking, unless the release notes describe an intentional
  quality tradeoff.
- Keep API keys and raw private response captures outside version control.

## 4. Vulkan inference

- Build and start both `make vulkan-generic` and `make vulkan-bc250` on the
  BC-250. Both must report the BC-250 fast path. On any additional Vulkan test
  host, use `make vulkan-generic` and record the reported device and subgroup.
- Run `make test-vulkan`. All isolated kernels must pass their numeric gates.
- Run `make test-model`. CPU/Vulkan short and long prompt parity must keep the
  same greedy token and meet the top-5/top-20/top-64 overlap gates.
- Exercise thinking and no-thinking prompts.
- Run one short tool-calling prompt and require native Qwen
  `<function>/<parameter>` output.
- After a fusion change, compare the enabled path with its environment-variable
  fallback on the same forced tokens. A matching single sampled answer is not
  enough.
- Run `make benchmark-gate` and compare its CSV with the previous release on
  the same board and power state. Investigate any repeatable regression over 5%
  even when the conservative absolute gate still passes.
- Keep a profiler run when dispatch count or a hot fusion changes.

## 5. SSD streaming

- Run `make test-streaming`. It compares the same short prompt under full
  residency, warm hotlist streaming, cold streaming with an eight-expert
  cache-pressure budget, and a one-layer resident prefix.
- Require the same greedy token, finite logits, and the strict top-logit
  overlap gate for all modes.
- Run the OpenRouter quality scorer once resident and once streaming for every
  released GGUF. Aggregate quality must stay in the same band.
- Benchmark resident, warm streaming, and cold streaming one process at a time.
  Record prefill and decode speed separately.
- Check that automatic hotlist startup reports an eviction bias and reads no
  expert weights. With no hotlist, warm mode and `--ssd-streaming-cold` must
  both avoid blind startup reads. An explicit preload count must still preload.
- Test an explicit expert count and an `NGB` budget. The resolved budget must
  fit the reported working set and must never become zero silently.
- Run a cache-pressure prompt long enough to evict expert slots. It must finish
  without stale-slot logits, allocation growth, or a device loss.
- Full-layer streaming must pass short-prompt parity and exact byte-budget
  accounting. Keep the default at zero unless repeated benchmarks improve on
  routed-expert streaming on the target hardware.
- Require `--ssd-streaming-cache-experts`, preload, cold-cache, eviction, and
  full-resident-layer controls to enforce byte accounting and correctness gates.

## 6. Long context and session state

- Run `./p36_test --long-context` with the release context and cache types.
- Run `./p36_test --session-sync-resume` and
  `./p36_test --kv-cache-save-restore`.
- Repeat save/restore with `f16`, `q8_0`, and `q4_0` K/V cache types.
- Check that payload v2 and typed-KV payload v3 load correctly. Token-only v1
  is a compatibility input, not the current writer format.
- Interrupt a long prefill, restart from a disk checkpoint, and compare the next
  greedy token with an uninterrupted run.
- Load the same disk checkpoint twice. Both restores must succeed, and normal
  hit accounting must keep the checkpoint file for later reuse.
- Corrupt or truncate a disposable cache file and require a clean rejection,
  never a partial restore.

## 7. Server APIs

- Run `./p36_test --server` after HTTP, SSE, prompt, cache, or tool changes.
- Run `make test-server-live` for an actual 4K-context server process, CORS
  preflight, chat completion, and a Responses API SSE cycle.
- Run `make test-session-batch` with resident Q8_0/Q4_0 and F16/F16 KV. The
  1/2/4/8-session oracle must preserve full logits, token choices, snapshots,
  invalid-input frontiers, and the forced ordered fallback.
- Run `make test-server-batching`. It starts one four-slot model process and
  sends more concurrent streaming and non-streaming requests than fit in the
  resident slots. Seeded pairs must match, and the log must contain a native
  Vulkan batch larger than one.
- Exercise non-streaming and streaming requests for:
  `/v1/chat/completions`, `/v1/responses`, `/v1/completions`, and
  `/v1/messages`.
- Send malformed duplicate owned-string fields and non-finite numeric fields to
  all four endpoints. Every request must be rejected without a crash or leak.
- Replay a 4096-call tool history with disk KV enabled. Validation and exact
  tool restoration must complete without quadratic slowdown.
- For `/v1/responses`, test string input, message input, function calls,
  function-call outputs, reasoning summary output, and SSE completion events.
- With `--cors`, send an `OPTIONS` request and require all three
  `Access-Control-Allow-*` headers. Without the option, require none.
- Run a multi-turn tool call. The second request must reuse the exact sampled
  Qwen tool text through its call ID, including after a disk-cache restart.
- Disconnect a streaming client while generation is active. The worker must
  return control without hanging later clients.
- Repeat concurrent short greedy requests with 1, 2, 4, and 8 resident slots.
  Record aggregate decode tokens/s, per-request latency, and the batch-size
  distribution from `P36_SERVER_BATCH_LOG=1`. Record the old single-session
  path and the `P36_VK_SESSION_BATCH=0` ordered fallback separately. The
  sequential one-process-at-a-time command is `make benchmark-session-batch`.
- Exercise mixed short/long prefills, more requests than slots, tool-result
  continuations, and Responses and Anthropic continuations. Also exercise a
  disconnected SSE client, disk KV slot reuse/restore, and shutdown with active
  and waiting clients. Require no state mix-up, deadlock, starvation, or leaked tool IDs.
- SSD streaming must use the ordered correctness fallback. Native resident
  Vulkan batching supports 2-8 rows. Other row counts must fall back exactly.

## 8. Native agent

- Run `./p36_agent_test`.
- Start the agent with no streaming flag on each release GPU backend and require
  full residency in the startup log. Repeat with `--ssd-streaming` and require
  SSD streaming.
- Run one non-interactive tool call and one interactive edit/read loop.
- Check exact old/new edit replacement by default, then repeat an anchored edit
  with `--edit-upto`. The default prompt must not advertise `[upto]`.
- Truncate a disposable agent cache and forge impossible text/title lengths.
  Listing and loading must reject it without allocating from untrusted sizes.
- Check that generated calls use Qwen native tags and Hermes tool schemas. No
  foreign protocol parser or prompt text may be present.
- Exercise queued input and require the `+QUARKSTAR_QUEUED` and
  `+QUARKSTAR_WAITING` markers.
- Exercise `/save`, `/list`, `/switch`, `/compact`, `/history`, and `/new`.
- Interrupt generation with Ctrl+C and make sure the TUI remains usable.
- Run a context-compaction cycle near the configured limit and check that the
  task summary, tool state, and current working directory survive.

## 9. Directional steering and MTP

- `make test-vulkan` must pass the directional-steering numeric test.
- Run a zero direction file and require identical greedy output.
- Run one nonzero direction with FFN steering and one with attention steering.
- If MTP is shipped, compare greedy text with MTP disabled and enabled. Record
  acceptance, and require clean verifier rollback on a partial accept.

## 10. Model files and download workflow

- Run `./scripts/download_model.sh --help` and one resumable download in a disposable
  directory.
- Check the published filename, size, checksum, tensor count, architecture,
  context length, and embedded Qwen template.
- Run `./p36 --inspect -m MODEL` before inference.
- Test every GGUF advertised in the release notes. Do not infer compatibility
  from a similar filename.

## 11. Performance and power

- Put the BC-250 in the documented performance mode and record temperatures.
- Run `make benchmark-gate` with the default thresholds, then repeat the full
  benchmark sweep used for the previous release.
- Record resident and streaming results independently.
- Repeat one decode at reduced `--power` and check that throttling does not
  change greedy output or corrupt session state.

## 11b. Opt-in features waiting for a measured win

These are merged but default-off because the 2026-12-14 GPU gate showed
identical output but no speedup. Test each before a release and either flip the
default or leave it off (see BUG_TRACKER.md PS-13 and PS-17):

- `P36_VK_PIPELINE_CACHE=1` (persistent Vulkan pipeline cache,
  `~/.cache/p36/pipeline_cache.bin`): time model load plus first token, cold
  file vs warm file, with the cache on and off. Also time a KV disk-cache save
  and restore (the 2 MiB chunks are default-on and were not timed).
- `P36_PLE_PREFETCH_MTP=1` (PLE row `madvise` hints in the MTP draft loop): A/B
  with a cold page cache (root: `echo 3 > /proc/sys/vm/drop_caches`) and under
  memory pressure. Output must stay identical.

## 12. Release sign-off

Record:

- Commit and version/tag.
- Hardware, OS/kernel, Mesa/RADV and Vulkan loader, and firmware.
- GGUF path, size, and checksum.
- Warning-free Vulkan and CPU build results.
- Unit, Vulkan, model, reference, streaming, server, and agent results.
- OpenRouter quality summaries.
- Resident and streaming benchmark CSVs.
- Known skips and why they are safe.

Do not publish when a required host or model was unavailable without stating
the missing coverage explicitly in the release notes.

## 13. Binary release

Versions are dates: `vYYYY.MM.DD`, with `.N` for a second release on the same day. The
`release` workflow (`.github/workflows/release.yml`) builds on `ubuntu-22.04` with
`NATIVE_CPU_FLAG=-march=x86-64-v3`, runs `make check`, and runs `make dist`. Hosted runners have
no GPU, so the BC-250 steps below are the inference gate.

1. Dry run: Actions > release > Run workflow on `main`. On the BC-250, download the
   artifact with `gh run download <run-id> -n preonstar-linux-x86_64`.
2. Unpack it outside the checkout and run `sha256sum -c SHA256SUMS` and `./p36 --version`.
3. Compare it with a native build (`make`) of the same commit. Run `p36-bench -n 8 --ctx-start 2048
   --ctx-max 2048 --dump-frontier-logits-dir DIR` with each, on one BCQ and one GGUF model, and
   `cmp` the dumps. Record any difference. A short `p36-bench` run (2K, 3 alternating reps) must be
   within noise of the native build.
4. Tag and push: `git tag -a vYYYY.MM.DD -m "PreonStar vYYYY.MM.DD" && git push origin vYYYY.MM.DD`.
   The workflow creates a draft release with the tarball and its `.sha256`.
5. Edit the draft notes: the changelog entries since the last tag, "validated on BC-250 only; other
   Vulkan GPUs use untuned fallbacks", and the step 3 results. Then publish.
