# Architecture

PreonStar is an inference engine in C99, with one binary per role. It has no
framework underneath it and no Python in the hot path. The model loader, the
quantization kernels, the graph executors, the HTTP server, and the agent all
live in this repository.

## Design constraints

Three decisions explain most of the code layout.

**One translation unit per binary.** `src/p36.c`, `src/p36_server.c`, `src/p36_agent.c` and
`src/p36_vulkan.c` are manifests that #include ordered fragments from `src/core`,
`src/server`, `src/agent` and `src/vulkan`. The fragments are not separate
compilation units on purpose. This build has no LTO, so promoting a function
into its own `.c` file would force it to be exported. It would also give up
inlining on the decode and prefill paths. The split is for navigation. The
compiler still sees one file.

**The backend is chosen at build time, not at run time.** `make` builds with
Vulkan. `make cpu` builds the CPU reference. Both produce the same six command
names linked against a different graph runtime. The CLI, server, agent,
benchmark, and evaluation harness are backend-agnostic above that line.

**Specialization beats generality.** The engine implements the graph shapes
that it needs for the supported model families. It is not a general GGML
runner. That choice keeps the kernels small enough to tune, and it is why model
support is opportunistic rather than a matrix.

## Modules

| module | manifest | owns |
|---|---|---|
| core | `src/p36.c` | GGUF loading and metadata, quantization and dequant kernels, CPU forward pass, RoPE, sampling, sessions |
| server | `src/p36_server.c` | HTTP and SSE, Anthropic and OpenAI request parsing, tool schemas, trace events, disk KV cache |
| agent | `src/p36_agent.c` | agent loop, tool dispatch, workspace jail, editor, history |
| vulkan | `src/p36_vulkan.c` | device and pipeline setup, tensor arena, attention and MoE dispatch |

Each directory has a `README.md` that lists every fragment. Do not reorder the
manifests. The include order is the declaration order, and later fragments use
types that earlier ones declare.

## Execution pipeline

1. **Load.** The loader memory-maps the GGUF. It reads tensor metadata directly
   from the file, and it copies nothing until a tensor is needed.
2. **Bind.** `weights_bind` resolves each named tensor to a typed view. It
   records the quantization format and row layout.
3. **Plan memory.** Resident mode pins all weights in device-visible memory.
   Streaming mode keeps a bounded expert cache and faults layers in as the
   forward pass reaches them. See [streaming.md](streaming.md).
4. **Forward.** For each token: embedding, per-layer attention and MoE, final
   norm, logits. On the GPU, the whole prefill is dispatched as a small number
   of graph submissions. Decode runs one token per submission.
5. **Sample.** Greedy, top-k, top-p, min-p, repeat penalty, with optional MTP
   speculative decoding.

## KV cache

Two independent choices:

- **Type.** Keys and values can each be `f16`, `q8_0` or `q4_0`. The GPU default
  is q8_0 / q4_0, and the CPU default is f16. See
  [configuration.md](configuration.md).
- **Where it lives.** In process memory, or on disk via `--kv-disk-dir` so a
  restarted server or agent can resume without re-prefilling. Disk entries are
  content-addressed by prompt prefix.

The agent holds the transcript and the live KV state in one session instead of
talking to itself over a socket. That is why switching a saved session can skip
prefill entirely.

## Concurrency

- `p36-server` runs one graph worker by default, with a single mutable
  checkpoint.
- `--batched-session N` creates N independent resident sessions that share the
  scheduler. `--mixed-prefill-quantum` controls how many prefill tokens a
  session runs per turn when another session is decoding.
- The CLI and agent are single-session by construction.

## Where to look next

- [backends.md](backends.md) -- Vulkan and CPU differences and requirements.
- [benchmarks.md](benchmarks.md) -- how to measure a change.
- [configuration.md](configuration.md) -- every runtime flag.
