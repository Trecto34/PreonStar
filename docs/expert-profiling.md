# Expert profiling (routed-expert histogram)

Feature-gap #23, **runtime side**. PreonStar can optionally count, per layer,
which routed experts the MoE router selected for every token of a real
workload, and dump the histogram as documented JSON. Offline `bcq-quant`
scripts (a separate repository) can then consume the dump to generate
bit-allocation / pruning recipes from the user's actual usage instead of
guesswork.

The feature is **opt-in and off by default**. When off, the hot path costs
one predictable load+branch per routed-MoE forward (`p36_expertprof_enabled()`)
— no locks, no atomics, no readbacks. When on, counter updates are
mutex-protected aggregates, and the Vulkan path additionally pays one tensor
readback (submit+wait) per routed layer per forward; expect a measurable
slowdown, which is fine for a calibration run.

## Enabling it

| Binary | How |
|---|---|
| `p36` | `--expert-profile FILE` or `P36_EXPERT_PROFILE=FILE` |
| `p36-bench` | `--expert-profile FILE` or `P36_EXPERT_PROFILE=FILE` |
| `p36-server` | `--expert-profile FILE` or `P36_EXPERT_PROFILE=FILE` |
| `p36-agent`, `p36-eval`, `p36-stage` | `P36_EXPERT_PROFILE=FILE` |

`P36_EXPERT_PROFILE` values `0`, `off`, `false`, `no` (case-insensitive) or
empty disable it. The CLI flag wins over the env var. Set either **before**
the model loads; the counters are (re)armed at every `p36_engine_open()`, so
a server model swap resets the histogram and re-arms it for the new model
(one model per process, like the engine itself). Dense models never enable.

When enabled, the runtime logs
`p36: expert profiling on: model=... layers=... experts=... top-... dump=...`
at model open.

## Getting the dump

1. **On process exit** — an `atexit` handler writes the JSON document to the
   configured `FILE` (clean `exit()` paths, including the server's signal-driven
   shutdown). `SIGKILL` loses the dump; use the HTTP endpoint for long runs.
2. **`GET /expert-profile`** on `p36-server` — returns the same document as
   `application/json` at any time (consistent snapshot; safe while generating).
   Returns the "not supported" error when profiling was not enabled.

## Dump format (format version 1)

```json
{
  "format": "p36-expert-profile",
  "format_version": 1,
  "enabled": true,
  "model": "qwen4-35b-a3b",
  "n_layer": 40,
  "n_expert": 256,
  "n_expert_used": 8,
  "total_routed_tokens": 12345,
  "total_routed_slots": 98760,
  "layers": [
    {
      "layer": 0,
      "routed_tokens": 12345,
      "experts": [
        { "id": 0, "hits": 12, "mass": 10.5 },
        { "id": 1, "hits": 0, "mass": 0 }
      ]
    }
  ]
}
```

Field semantics:

- `format` / `format_version` — parser contract. Bump on any schema change;
  consumers must check `format == "p36-expert-profile"` and accept
  `format_version` they understand (currently `1`).
- `enabled` — `false` when the process never opted in (the document then
  carries no counters) or when the model identity is known but profiling is
  off. Consumers should refuse to build recipes from `enabled: false` dumps.
- `model` — `p36_engine_model_name()` at the most recent model open.
- `n_layer`, `n_expert`, `n_expert_used` — routed-MoE shape of that model.
- `total_routed_tokens` — tokens that went through a routed MoE FFN, summed
  over all layers (a token passing 40 routed layers counts 40).
- `total_routed_slots` — `total_routed_tokens * n_expert_used` (minus any
  defensively dropped out-of-range router ids, which should never happen).
- `layers[]` — one entry per layer `0 .. n_layer-1`, always present, each with
  the **complete** expert histogram `0 .. n_expert-1` (zero-hit experts are
  explicit so pruning scripts can see never-used experts):
  - `routed_tokens` — tokens routed through this layer.
  - `experts[].hits` — how many token-slots selected this expert.
  - `experts[].mass` — sum of the router's normalized top-k weights for this
    expert (includes the model's `expert_weights_scale`; per token the masses
    of one layer sum to that scale, typically 1.0). This is the per-layer
    top-k mass: recipes can weight bit-allocation by routed mass, not just
    hit counts.
- **MTP draft head**: when a model runs with an MTP draft head, its routed
  FFN records at layer index `n_layer`; the dump then contains one extra
  entry `{"layer": n_layer, "role": "mtp_draft_head", ...}`. The entry is
  omitted when the draft head saw no traffic.

Size note: a 40-layer / 256-expert model emits ~10k expert entries
(roughly 0.5 MB of JSON). That is intentional — completeness matters for
pruning decisions.

## Intended offline use (bcq-quant, future task)

The dump contains everything a recipe generator needs to compute per-expert
usage statistics: hit counts and routed mass per (layer, expert), plus the
model identity and shape to map them onto tensors. The planned recipe flow:

1. Run the user's real workload (or a calibration set) with profiling on.
2. Feed the JSON dump to a `bcq-quant` recipe script.
3. Generate per-expert bit-allocation / pruning recipes (e.g. keep hot
   experts at higher bit-width, quantize or prune cold ones), with a
   **multilingual + code calibration floor**: recipes must not starve
   domains that the calibration workload under-represents.

### Domain tagging is NOT implemented in the runtime (explicit deferral)

The dump is **aggregate over the whole process lifetime** — there is no
per-request or per-domain (multilingual / code / ...) breakdown. To honor the
multilingual + code calibration floor today, run **separate profiled
sessions per domain** (one dump per domain workload) and let the offline
script combine them with per-domain floors. Adding request-level domain tags
to the runtime dump is deferred; it would require tagging requests end-to-end
through the server/session layer.

### Other deferrals

- **Offline recipe generation itself** lives in the separate `bcq-quant`
  repository and is a future task; this change only emits the documented
  dump format.
- TOML config support for the server flag (CLI + env var only for now).
- Per-model histograms in one process (model swap resets the counters; one
  model per process is the engine's existing assumption).
- The older `P36_VK_STREAMING_EXPERT_PROFILE` hotlist (SSD-streaming path
  only, text format, hit counts only) is unrelated and unchanged; this
  feature covers all routed-MoE forward paths (CPU and Vulkan, BCQ and
  non-BCQ) with weights and model identity.

## Implementation map

- `src/p36_expertprof.h` / `src/p36_expertprof.c` — counters, gate, JSON
  render, exit-time dump (pure C99 + pthread, no engine deps).
- Hook points (all gated on `p36_expertprof_enabled()`):
  - `src/core/core_13_apply_rope_axes.inc` — CPU routed FFN, single-token
    (`p36_forward_ffn`) and batched (`p36_ffn_routed_batch_worker`).
  - `src/core/core_15_01_ffn_rope_hadamard.inc` — Vulkan routed FFN
    (`p36_forward_ffn_vulkan_model`, BCQ and non-BCQ router calls; reads back
    `ffn_selected` / `ffn_weights` only when enabled).
  - `src/core/core_17_sample_top_p_min_p.inc` — `p36_engine_open()` arms the
    counters with the model identity and shape.
- `src/server/server_18_parse_options.inc` (`--expert-profile`),
  `src/server/server_19_main.inc` (wiring), `src/server/server_14_telemetry.inc`
  (`send_expert_profile`), `src/server/server_17_read_http_request.inc`
  (`GET /expert-profile` route, help text).
- `tests/test_expertprof.c` — model-free unit tests (wired into `make check`
  and `make check-asan`).
