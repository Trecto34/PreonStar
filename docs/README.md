# Documentation

Read the [README](../README.md) first. It explains what the project is and how
to run it. This directory contains the other documents.

## Using it

| document | what it covers |
|---|---|
| [configuration.md](configuration.md) | all CLI, server, and agent flags. KV cache options. How to migrate from q36 |
| [env-vars.md](env-vars.md) | complete `getenv()` reference: runtime, tuning, diagnostics, and distributed env vars |
| [server.md](server.md) | the HTTP server, OpenAI and Anthropic endpoints, SSE, tool calls, and client setup |
| [agent.md](agent.md) | the native coding agent, its tools, its budgets, and its session model |
| [models.md](models.md) | supported model families, quants, vision support, and where the weights come from |
| [llama-compat.md](llama-compat.md) | the optional `compat/llama-server` drop-in for UIs that run a llama.cpp folder. BCQ pointer GGUFs |
| [streaming.md](streaming.md) | how to run models that do not fit in memory |
| [sealkv.md](sealkv.md) | the optional SealKV KV cache (Qwen4, Vulkan). It uses about half the KV memory per token, for long context |
| [mflashkv.md](mflashkv.md) | the optional MFlashKV paged NVMe sparse KV cache (Qwen4, Vulkan). Keeps a fixed RAM SLRU pool and spills 4-token blocks via `io_uring` + `O_DIRECT` |

## Running it well

| document | what it covers |
|---|---|
| [backends.md](backends.md) | Vulkan and CPU requirements, capability detection, and device policy |
| [benchmarks.md](benchmarks.md) | how to measure throughput, the A/B protocol, and result tables |
| [troubleshooting.md](troubleshooting.md) | steering, debugging switches, and common failure modes |
| [hardware/bc250.md](hardware/bc250.md) | the AMD BC-250 reference setup: RADV, UMA split, governor, and optional unlocks |
| [distributed-inference.md](distributed-inference.md) | optional and outside the release scope: one Inkling-2-Mini model over two machines |

## Working on it

| document | what it covers |
|---|---|
| [architecture.md](architecture.md) | how the engine works, and why |
| [testing.md](testing.md) | test targets and the CI gate |
| [../.github/CONTRIBUTING.md](../.github/CONTRIBUTING.md) | correctness and speed regression rules for contributors |
| [QA_BEFORE_RELEASES.md](QA_BEFORE_RELEASES.md) | the release test matrix |
| [MAP.md](MAP.md) | repository layout and old-to-new path map |
| [COMPAT.md](COMPAT.md) | supported models and compatibility matrix |
| [MODEL_CARD.md](MODEL_CARD.md) | model details and limitations |
| [BUG_TRACKER.md](BUG_TRACKER.md) | tracked bugs and status |
| [EVAL_DATA.md](EVAL_DATA.md) | evaluation datasets and licenses |
| [SPEEDUP.md](SPEEDUP.md) | speed measurement protocol and tuning notes |
| [ROADMAP.md](ROADMAP.md) | active roadmaps and links into `docs/roadmap/` |
| [docs/research/karpathy/CAMPAIGN.md](research/karpathy/CAMPAIGN.md) | the measurement campaign: gates, noise floors, and exact commands |

## Hardware support

The engine is not tied to one board. It runs on anything with a working Vulkan
1.1 driver and the required shader features. The fast path targets the BC-250.
This document treats that board as a **reference configuration**, not a
requirement.

- Generic Vulkan: `make` (runtime capability detection).
- BC-250 tuned: `make vulkan-bc250` (same code, asserts the device at startup).

See [backends.md](backends.md) for the capability list and
[hardware/bc250.md](hardware/bc250.md) for the board-specific steps.

## References

- **SealKV** KV cache compression: paper [arXiv:2612.02036](https://arxiv.org/abs/2612.02036), reference code [Dao-AILab/sealkv-kv-quant-inference](https://github.com/Dao-AILab/sealkv-kv-quant-inference). p36 implementation: [sealkv.md](sealkv.md).
