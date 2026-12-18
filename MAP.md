# Repository map

Where things live, and where they used to live. Use the "moved" table to rebase
old work. Git follows the renames (`git rebase`, `git cherry-pick`, and
`git merge` all detect them at 100% similarity). Only patches written by hand against
old paths need rewriting.

## Layout

| Path | What it is |
|---|---|
| `p36.c`, `p36.h`, `p36_*.c/.h` | Engine entry points, protocol and helper headers (unity build). |
| `src/core/` | Engine core slices (`core_*.inc`): loaders (GGUF, BCQ), CPU/GPU forward, Qwen4 pool and stages. |
| `src/vulkan/` | Vulkan backend slices (`vk_*.inc`). |
| `src/server/` | `p36-server` slices (`server_*.inc`): HTTP, chat API, option parsing (`server_18`), `main()` (`server_19_main.inc`), and the server unit tests (`server_20`..`server_24`, built by `p36_test --server`). |
| `src/agent/` | `p36-agent` slices. |
| `src/eval/` | `p36-eval` slices (`eval_01..07_*.inc`): options, TUI, prompt building, answer extraction, regrading, self-tests/run loop, case reports. `p36_eval.c` keeps the includes, types, globals and `main()`. |
| `vulkan/` | GLSL compute shaders (`*.comp`). The Makefile builds the `.spv` outputs, and git does not track them. |
| `gguf-tools/` | GGUF quantize / imatrix / quality-testing tools. |
| `tests/` | Unit and parity tests (`make check`, `make test-distributed`). |
| `scripts/` | Launchers and helper scripts (`run_swift*.sh`, `p36_prof.py`, ...). |
| `docs/`, `roadmap/`, `reports/` | Documentation, plans, dated reports (reports are historical: not edited after the fact). |
| `research/` | Optimization-campaign records and steering experiments, not part of the build. |
| `download_model.sh` | Stays at the repo root: it is the public entry point in the README. |

## Moved (2026-12-14 cleanup)

| Old path | New path |
|---|---|
| `run_swift.sh`, `run_swift_iq3_xxs.sh`, `run_swift_iq4_xs.sh` | `scripts/` (same names) |
| `karpathy/` | `research/karpathy/` |
| `evidence/` (repo root) | `research/evidence/` |
| `dir-steering/` | `research/dir-steering/` |
| `bcq/` | removed: it was a stale copy of the separate `bcq-quant` repo (6 files, every one byte-identical to a `bcq-quant` revision). `tests/bcq_decode.py` now imports from the `bcq-quant` checkout (`code/`): `$BCQ_QUANT_DIR`, default `<repo>/../bcq-quant`. |

Some files keep the old paths on purpose: `changelog.md`, `changelog.txt`, and
`reports/`. They record what the paths were at the time. Old path strings in
those files, or in `gguf-tools/imatrix/dataset/`, map to the table above.

To rewrite an old patch or script:

```sh
sed -i -e 's#\bkarpathy/#research/karpathy/#g' -e 's#\bdir-steering/#research/dir-steering/#g' \
       -e 's#\brun_swift#scripts/run_swift#g' my.patch   # check "research/research" did not appear
```

## Build notes

- `core_15_forward_tokens_cpu.inc` and `core_inkling2.inc` are now umbrellas
  over `core_15_01..05_*.inc` and `core_inkling2_01..05_*.inc`. Their
  `#ifndef P36_NO_GPU` guard spans the whole file, so each slice re-opens and
  closes it (`#ifndef P36_NO_GPU` at the top, `#endif` at the bottom). Keep that
  when you add code. `cc -E -P` output is byte-identical in the GPU and CPU
  builds.

- `p36_eval.c` (5036 lines) uses the same split. `src/eval/eval_01..07_*.inc`
  are textual includes in the original order (`cc -E -P` output byte-identical
  in the GPU and CPU builds). The Makefile lists them through `EVAL_INCS`.

- `server_18_parse_options.inc` used to hold option parsing, `main()`, and 5.7k
  lines of unit tests. It is now option parsing plus `#include`s of
  `server_19_main.inc` (normal build) or the `server_20..24_tests_*.inc` files
  (`P36_SERVER_TEST`). The slices are textual includes in the same order as
  before, so the preprocessed output is identical. This was checked with
  `cc -E -P` in all three configurations. Only `__FILE__`/`__LINE__` inside test
  assertions differ. Add new server tests to the matching `server_2x_tests_*.inc`, and
  keep declaration-before-use order.

- `Makefile`: the plain shader rules are two static pattern rules over
  `SPV_VK11` (`-O --target-env=vulkan1.1`) and
  `SPV_VK13` (`--target-env=vulkan1.3 -O`). A new plain shader that compiles with one of those flag sets goes in the
  matching list. Shaders with extra `-D` defines or shared sources keep their
  own rule.
- Equivalence of the pattern rules was checked by comparing the sorted
  `make -n -B all` output before and after (identical, 615 lines).

## Local-only leftovers

`karpathy/` and `evidence/` may still exist in an old checkout as untracked run
logs (git moves only tracked files). New campaign evidence goes under
`research/karpathy/evidence/`.
