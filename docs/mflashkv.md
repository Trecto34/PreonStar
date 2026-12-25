# MFlashKV: paged NVMe sparse KV cache for long context

MFlashKV is an optional paged NVMe sparse KV cache for Qwen4 models (`qwen4exp`)
on the Vulkan backend. It keeps a fixed-size SLRU pool of 4-token KV blocks in
unified memory (`--nvme-kv-ram-mib`) and spills older blocks to an NVMe backing
file via `io_uring` and `O_DIRECT`. Use it when you need 131K to 1M context on a
16 GB board with lossless `q8_0`/`q4_0` (or `f16`) KV rows instead of SealKV's
2–4 bit compression.

The design is inspired by MiniMax's MFlashKV and adapted for single-node UMA
with `io_uring` fixed DMA buffers and `O_DIRECT`, requiring no kernel module and
no RDMA NIC. Dense-attention models (Qwen3.6 / Sage / Axion, Qwen3.8-27B /
Swift, Inkling-2-Mini) are intentionally unsupported because dense attention
reads 100% of the KV cache on every token, whereas Qwen4's QSA sparse attention
reads at most 512 blocks (2,048 tokens) per query token.

MFlashKV is off by default (`--nvme-kv-ram-mib 0`). When it is off, p36 runs
the standard resident KV path unchanged.

## When to use it

Compared on one 16 GB AMD BC-250 with `qwen4-35b-bcq-m` (12.43 GiB GPU
weights):

| Cache | Quality | Max context (MTP off) | 131K + MTP-5 | Typical decode (131K) |
|---|---|---|---|---|
| Resident `q8_0`/`q4_0` (default) | Exact `Q8/Q4` | ~96K–120K *(killed at 131K)* | killed | — |
| [SealKV](sealkv.md) `K4V2` (`sealkv4`/`sealkv2`) | Lossy (`eval6` KL 0.012) | ~175K | killed | ~80 t/s |
| [SealKV](sealkv.md) `K2V2` (`sealkv2`/`sealkv2`) | Lossy (`eval6` KL 0.017) | ~250K | fits | ~82 t/s *(104.5 w/ MTP-5)* |
| **MFlashKV `q8_0`/`q4_0`** (`--nvme-kv-ram-mib 256`) | **Bit-exact `Q8/Q4`** | **262K+ tested (1M disk-backed)** | **fits (411 MiB free)** | **51.2 t/s** *(61.9 w/ MTP-5)* |

Use resident `q8_0`/`q4_0` when the session fits in RAM, SealKV when you want
higher decode speed up to ~250K and can accept small quantization drift, and
MFlashKV when you want full `q8_0`/`q4_0` precision past 131K (or 131K + MTP-5)
with hundreds of MiB of free memory headroom.

## Usage

Enable MFlashKV by passing `--nvme-kv-ram-mib N` (or `P36_NVME_KV_RAM_MIB=N`).
Point `--nvme-kv-path` at a file on your NVMe SSD so `O_DIRECT` runs on the
intended drive; if omitted, p36 creates and immediately unlinks a temporary
file in `.` (falling back to `/var/tmp`).

```sh
# p36-server: 262K context, 256 MiB RAM pool, NVMe backing file
./p36-server --vulkan -m ~/bcq-models/qwen4-35b-bcq-m \
  -c 262144 --prefill-chunk 512 \
  --nvme-kv-ram-mib 256 --nvme-kv-path /var/tmp/p36-mflashkv.bin

# p36-server: 131K context with MTP-5 speculative decoding (411 MiB free on BC-250)
./p36-server --vulkan -m ~/bcq-models/qwen4-35b-bcq-m \
  -c 131072 --prefill-chunk 512 --mtp-draft 5 --mtp-margin 1.0 \
  --nvme-kv-ram-mib 256 --nvme-kv-path /var/tmp/p36-mflashkv.bin

# Dry-run memory plan before starting the server
./p36-server --vulkan -m ~/bcq-models/qwen4-35b-bcq-m \
  -c 262144 --prefill-chunk 512 --nvme-kv-ram-mib 256 --plan

# CLI one-shot prompt
./p36 --vulkan -m ~/bcq-models/qwen4-35b-bcq-m \
  -c 131072 --nvme-kv-ram-mib 256 --nvme-kv-path /var/tmp/p36-mflashkv.bin \
  -p "Summarize the architecture in one paragraph."

# Benchmark
./p36-bench -m ~/bcq-models/qwen4-35b-bcq-m --vulkan \
  --prompt-file prompt.txt --ctx-start 131072 --ctx-max 131072 \
  --gen-tokens 64 --prefill-chunk 512 \
  --nvme-kv-ram-mib 256 --nvme-kv-path /var/tmp/p36-mflashkv.bin
```

`--nvme-kv-ram-mib` and `--nvme-kv-path` work with `p36`, `p36-server`, and
`p36-bench`.

## Environment variables

| Variable | Default | Effect |
|---|---|---|
| `P36_NVME_KV_RAM_MIB` | `0` (off) | RAM pool budget in MiB when `--nvme-kv-ram-mib` is not passed |
| `P36_NVME_KV_PATH` | auto temp file | Backing file path when `--nvme-kv-path` is not passed |
| `P36_NVME_KV_POLICY` | `slru` | Eviction policy: `slru` (75% Protected / 25% Probation) or `lru` |
| `P36_NVME_KV_STATS` | off | `=1` prints hit/miss, eviction, and NVMe read/write bandwidth stats on reset/teardown |
| `P36_NVME_KV_NO_OVERLAP` | off | `=1` disables concurrent GPU Q/K/V + CPU/NVMe overlap (debug/A-B use) |

## Limits

p36 refuses `--nvme-kv-ram-mib` with an error message in these cases:

- The model is not a Qwen4 model (`qwen4exp`) with `head_dim == 256` and GQA-8.
- The backend is the CPU, `--quality` is on, or `--ssd-streaming` is on.
- `P36_QSA_DISABLE=1` is set (paged KV requires the QSA sparse-attention path).
- Pipeline stage layer slicing (`p36-stage`) is active.
- `-ctk` or `-ctv` is a SealKV type (`sealkv4`, `sealkv2`) or anything other
  than `f16`, `q8_0`, or `q4_0`.

Features not available with MFlashKV:

- Multi-session native Qwen4 batched decode (`--batched-session` falls back or
  is skipped for sessions using `mflashkv`).
- Disk KV checkpoints (`--kv-disk-dir`) / session payload save-load and
  `p36-stage` disk checkpoints (`session payload save/load is not supported with
  --nvme-kv-ram-mib`).

The minimum RAM pool size is clamped to `n_layers * 520` slots (5,200 slots for
the 10 trunk full-attention layers, or 5,720 slots when MTP-5 is active — about
16.5 MiB or 18.2 MiB for `q8_0`/`q4_0`), because a single QSA attention step
can reference up to 512 selected blocks plus 1 incomplete tail block per token.

## How it works

### 4-token QSA block geometry

Qwen4 QSA selects keys in fixed 4-token blocks (`P36_MFKV_BLK_TOKS = 4`). Each
block combines K and V rows across the 2 KV heads (`512` values/row) into one
fixed-size NVMe page aligned to 4 KiB:

| KV types (`-ctk` / `-ctv`) | K + V bytes / token / layer | 4-token block payload | NVMe page size |
|---|---:|---:|---:|
| `q4_0` / `q4_0` | 288 + 288 = 576 B | 2,304 B | 4,096 B (1 page) |
| `q8_0` / `q4_0` *(default)* | 544 + 288 = 832 B | 3,328 B | 4,096 B (1 page) |
| `q8_0` / `q8_0` | 544 + 544 = 1,088 B | 4,352 B | 8,192 B (2 pages) |
| `f16` / `f16` | 1,024 + 1,024 = 2,048 B | 8,192 B | 8,192 B (2 pages) |

Each `(layer, block_id)` maps to a deterministic disk offset
`(layer * max_blocks_per_layer + block_id) * page_bytes`. When MTP verification
rejects draft tokens and rolls back via `p36_mflashkv_truncate()`, blocks past
the new frontier are discarded and rewrites to the same `(layer, block_id)`
remain idempotent.

### Shared SLRU pool

A single RAM pool (`k_pool`, `v_pool`) is shared across all 10 trunk
full-attention layers (plus the 11th MTP attention layer when MTP uses the same
KV format). By default (`P36_NVME_KV_POLICY=slru`), the pool uses Segmented LRU
split **75% Protected / 25% Probation** (keeping at least `max(pool_slots/8, 64)`
slots in Probation):

- **Cyclic prefill scan resistance:** Prefill scans across 10 layers can evict
  blocks needed by the next layer under plain LRU. Inserting new prefill blocks
  at Probation MRU keeps frequently reused hot blocks (sinks and attention hubs)
  in Protected. On a 32K 128 MiB BC-250 run, SLRU raised the prefill block hit
  rate from 24.7% to 63.5%.
- **Decode locality and clean victims:** Decode and MTP-verify misses
  (`n_tok <= 16`) promote directly to Protected and prefer clean victims (scanning
  up to 8 Probation tail slots before evicting a dirty block).
- **One-time prefill dirty flush on first spill:** When a long prefill first
  spills to NVMe (`evictions > 0`), completed dirty prefill blocks are queued
  sequentially in the background so subsequent decode evictions hit clean slots
  without stalling decode reads on random 4 KiB writebacks. Sessions that fit
  entirely in the RAM pool (`evictions == 0`) perform **0 bytes** of SSD writes.

### `io_uring`, `O_DIRECT`, and coalesced I/O

- **Zero-GUP-fault registered DMA:** `p36_mflashkv` allocates a 4 KiB-aligned
  DMA slab (256 read slots + 128 write slots) and registers it with
  `io_uring_register_buffers()` (`IORING_OP_READ_FIXED` / `IORING_OP_WRITE_FIXED`,
  512-entry ring). If `O_DIRECT` fails (`EINVAL`, e.g., on `tmpfs`), it falls
  back automatically to buffered I/O; if `liburing` is unavailable, it falls
  back to POSIX `pread`/`pwrite`.
- **Coalesced double-buffered reads:** Misses are sorted by disk LBA (insertion
  sort for `<= 32` misses, 8-bit LSD radix sort above). Reads use two
  128-page halves (`2 x 128` pages), coalescing up to 16 adjacent 4 KiB pages
  (64 KiB) into a single NVMe read SQE and issuing one `io_uring_submit()` per
  128-page half.
- **Concurrent reads and writes:** In-flight background writes are only drained
  if a sorted read LBA collides with an active write LBA.

### GPU/NVMe overlap and paged QSA shaders

For each full-attention layer with QSA active:

1. **QSA index + block selection:** Runs `qsa_index_pool` and
   `qsa_select_blocks` first, then reads `qsa_sel_blk`.
2. **Async GPU Q/K/V:** For decode/verify (`n_tok <= 16` without custom
   positions), `p36_mflashkv_reserve_direct_slots()` pre-pins up to 8 pool slots
   so Phase 2 writes K/V directly into `k_pool`/`v_pool` without a staging copy
   or a second GPU sync. GPU Q/K/V projection, RoPE, and KV store are submitted
   asynchronously via `p36_gpu_submit_async()`.
3. **Concurrent CPU SLRU + NVMe reads:** While the GPU computes Q/K/V, the CPU
   runs `p36_mflashkv_prepare_batch()` (with an ultra-fast `n_tok == 1` path
   that skips bitset deduplication when `pool_slots >= 513`) and fills the
   513-entry physical slot table (`slot_blk_out[n_tok][513]`), where `[0..511]`
   hold the physical pool slots for the selected full blocks and `[512]` holds
   the incomplete tail block slot.
4. **Paged QSA attention:** `p36_gpu_flush()` (for staged prefill) and
   `vulkan/qsa_attn_pf_gqa8_paged.spv` / `vulkan/qsa_attn_dec_gqa8_paged.spv`
   (compiled from `vulkan/qsa_attn_pf_gqa8.comp` with `-DQSA_PAGED=1`) gather
   K and V rows straight from `k_pool` and `v_pool` via `slot_blk`.

## Memory, Disk Space & SSD Wear

### 1M-context NVMe backing size (10 trunk full-attention layers)

| KV types (`-ctk` / `-ctv`) | Raw KV at 1M tokens | 4 KiB-aligned NVMe file at 1M | With MTP-5 (+1 layer) |
|---|---:|---:|---:|
| `q4_0` / `q4_0` | 5.63 GiB | 10.00 GiB | 11.00 GiB |
| `q8_0` / `q4_0` *(default)* | 8.13 GiB | 10.00 GiB | 11.00 GiB |
| `q8_0` / `q8_0` | 10.63 GiB | 20.00 GiB | 22.00 GiB |
| `f16` / `f16` | 20.00 GiB | 20.00 GiB | 22.00 GiB |

### 16 GiB BC-250 UMA budget at 1M tokens (`qwen4-35b-bcq-m`)

| Component | Size |
|---|---:|
| BCQ-M GPU weights | 12.43 GiB |
| GatedDeltaNet recurrent state (30 layers) | ~63 MiB |
| QSA `q8_0` index pool at 1M tokens | ~330 MiB |
| Activation scratch (`--prefill-chunk 512`) | ~220–260 MiB |
| MFlashKV RAM pool (`--nvme-kv-ram-mib`) | 128–256 MiB |

### SSD wear

NVMe reads cause zero flash wear. Whenever a prompt and generation fit within
the RAM pool (`evictions == 0`), write-back performs **0.00 MiB** of SSD writes.
Once a session spills past the RAM pool, each completed 4-token block is
written once sequentially: for `q8_0`/`q4_0` across 10 layers, that is **10.0 KiB
per token** (`320 MiB` at 32K, `1.25 GiB` at 131K, `2.50 GiB` at 262K, `10.00 GiB`
at 1M). Generating or prefilling 500K new spilled tokens per day writes about
5 GB/day (~1.8 TB/year), which corresponds to 40–80+ years on a typical 75–150
TBW 256 GB TLC SSD.

## Results

Measured on one AMD BC-250 (15.34 GiB UMA, RADV, GPU governor active) with
`qwen4-35b-bcq-m` (12.43 GiB), `q8_0`/`q4_0` KV cache, and an SSSTC CL1-4D256
PCIe Gen3 x2 NVMe SSD.

### Bit-exactness

Compared against non-paged QSA across all 10 full-attention layers (both MTP off
and MTP-5) under forced heavy eviction (`--nvme-kv-ram-mib 24`, triggering
66K–88K block evictions): **`max_diff = 0.000000e+00`** (100% bit-exact).

### Throughput and free memory (`0b161dd` vs resident & `e70f4f7` baseline)

| Context | Configuration | Prefill | Decode | NVMe I/O / hit rate | min MemAvailable |
|---|---|---:|---:|---|---:|
| 32K | Resident `q8_0`/`q4_0` | 1,128.8 t/s | 95.9 t/s | — | 704 MiB |
| 32K | MFlashKV 512 MiB (all-hit) | 1,155.5 t/s | 92.4 t/s | 0.00 MiB read / 0.00 MiB written | 463 MiB |
| 32K | MFlashKV 128 MiB (50% cold) | 1,041.2 t/s | 59.5 t/s | 63.5% pf hit / 89.6% dec hit, 673 MiB/s read | 771 MiB |
| 32K | MFlashKV 128 MiB + MTP-5 | 943.8 t/s | 62.7–66.7 t/s | 689 MiB/s NVMe read | 462 MiB |
| 131K | Resident `q8_0`/`q4_0` | killed | — | — | 82 MiB (killed by 250 MiB guard) |
| 131K | MFlashKV 256 MiB (75% cold, MTP off) | 642.8 t/s | 51.2 t/s | 535 MiB/s read, 989 MiB/s write | 737 MiB |
| 131K | MFlashKV 256 MiB + MTP-5 | 635.2 t/s | 61.9 t/s | 544 MiB/s read, 1,108 MiB/s write | 411 MiB |
| 262K | Resident (`Q8/Q4`, `K4V2`, `K2V2`) | OOM / killed | — | — | <250 MiB (`K2V2` hits 256 MiB at 251K) |
| 262K | MFlashKV 256 MiB (87.5% cold, MTP off) | 472.2 t/s | 40.8 t/s | 547 MiB/s read, 1,357 MiB/s write (2.50 GiB) | 711 MiB |

Compared to the initial `e70f4f7` LRU implementation, `0b161dd` (SLRU,
coalesced double-buffered `io_uring`, full-chunk prefill batching, and
GPU/NVMe overlap) improved:
- 32K 512 MiB (all-hit): prefill `997.5 -> 1,155.5 t/s`, decode `90.4 -> 92.4 t/s`
- 32K 128 MiB (50% cold): prefill `760.9 -> 1,041.2 t/s` (+36.8%), decode `53.4 -> 59.5 t/s` (+11.5%)
- 131K 256 MiB (MTP off): prefill `529.2 -> 642.8 t/s` (+21.5%), NVMe reads `423 -> 535 MiB/s`
- 262K 256 MiB (MTP off): prefill `384.0 -> 472.2 t/s` (+23.0%), 18.7 GiB less read

### Policy tradeoff: `slru` (default) vs `lru`

`P36_NVME_KV_POLICY=slru` (default) keeps hot blocks protected across cyclic
10-layer prefill scans, delivering +21% to +37% faster prefill and lower total
read traffic on long contexts and generations. Pure `P36_NVME_KV_POLICY=lru`
leaves the most recent prefill frontier hot right after prefill ends, which can
yield slightly higher decode throughput on short 32–64 token decode bursts
(57.0 vs 51.2 t/s at 131K; 48.4 vs 40.8 t/s at 262K in `e70f4f7` vs `0b161dd`).

## Reproduce

Unit and integration tests (block geometry, truncation/mid-block reload,
overlapped `prepare`/`commit_keep_pin`, sliding-window `io_uring`, direct slot
reservation, SLRU cyclic scan resistance, and 16K-token `O_DIRECT` roundtrip):

```sh
make -j"$(nproc)"
make test-mflashkv
make check
```

To benchmark with NVMe telemetry enabled:

```sh
P36_NVME_KV_STATS=1 ./p36-bench -m ~/bcq-models/qwen4-35b-bcq-m --vulkan \
  --prompt-file prompt.txt --ctx-start 131072 --ctx-max 131072 \
  --gen-tokens 64 --prefill-chunk 512 \
  --nvme-kv-ram-mib 256 --nvme-kv-path /var/tmp/p36-mflashkv.bin
```
