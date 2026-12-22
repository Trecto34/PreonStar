# Testing and QA

The test suite splits by what it needs. The tier of a test tells you whether a
failure means "the code is broken" or "this machine cannot run that test".

## Tier 1 -- no model, no GPU

```sh
make check
```

This builds every binary and runs the test modes that need no GGUF model and no
Vulkan device. It covers quantization primitives, vector fixtures, the SSD
cache shrink test, the Qwen tool-call format, and the server request/response
logic.

This is the gate that CI runs on a hosted runner, and it is the fastest signal
that a change broke something. A red run here is always a real defect.

## Tier 2 -- model required

```sh
make test          # unit, CLI, agent and eval suites against a local model
make test-vulkan   # Vulkan kernel and parity coverage
```

These need a downloaded model in `gguf/` and, for the GPU tiers, a working
device. Tests that cannot find a model report `SKIP (model not found)` instead
of passing silently.

Parity targets compare backends token by token on a short prompt:

```sh
make test-qwen27b-vulkan-parity
```

## Tier 3 -- release

```sh
make test-all
```

Also run the full matrix in [QA_BEFORE_RELEASES.md](QA_BEFORE_RELEASES.md).
Release QA covers throughput too, so it needs the benchmark protocol in
[benchmarks.md](benchmarks.md), not only a pass/fail test.

## Known harness limitation

All five GPU oracles (`vulkan-kernels`, `pq2-0-layout-oracle`,
`pq2-0-native-128`, `ptq1-0-layout-oracle`, and `q8k-activation-parity`) now
probe for a Vulkan device and cleanly report `SKIP (no Vulkan device)` when no
GPU exists (or `SKIP (CPU-only build)` on CPU-only builds), matching the other
model-free test modes. Previously, those five did not probe for a Vulkan device
and failed on GPU-less machines; that limitation has been resolved.

## Continuous integration

[.github/workflows/ci.yml](../.github/workflows/ci.yml) installs the build
dependencies, runs `make -j$(nproc)`, and then runs `make check`. It cannot test
throughput or the GPU paths, because a hosted runner has neither.
