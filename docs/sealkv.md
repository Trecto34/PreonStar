# SealKV: compressed KV cache for long context

SealKV is an optional KV cache format for Qwen4 models on the Vulkan and
`--cuda` backends, also with `--qpool`.
It stores sealed keys and values in 2 to 4 bits per value. It approximately
halves the KV memory per token, compared with the default `q8_0`/`q4_0` cache.
Use it when you need more context than the default cache allows.

The format follows the SealKV paper (arXiv:2612.02036) and its reference code
([Dao-AILab/sealkv-kv-quant-inference](https://github.com/Dao-AILab/sealkv-kv-quant-inference)).
The p36 encoder produces the same bits as the reference encoder.

SealKV is off by default. When it is off, p36 output is byte-identical to a
build without SealKV.

## When to use it

| You need | Use |
|---|---|
| The fastest prefill, and the context fits | the default `-ctk q8_0 -ctv q4_0` |
| More context on BCQ-M (up to about 175K), small quality cost | `-ctk sealkv4 -ctv sealkv2` (K4V2) |
| The most context (up to about 250K), or 131K with MTP, larger quality cost | `-ctk sealkv2 -ctv sealkv2` (K2V2) |

SealKV does not make decode faster at short context. Decode speed is the same
at 2K to 8K and at 131K, and 3 to 9 percent faster at 32K. Prefill is 0 to 9
percent slower, because p36 encodes each 16-token block. The memory that
SealKV releases can hold an MTP head at long context: at 131K on BCQ-M, only
K2V2 fits with MTP, and MTP raises decode from 82 to 104 tokens per second
(see [Results](#results)).

## Usage

Set both cache types. The key and value types must both be SealKV types.

```sh
# K4V2: 4-bit keys, 2-bit values (160K filled: 392 MiB free)
./p36-server --vulkan -m ~/bcq-models/qwen4-35b-bcq-m -c 163840 -ctk sealkv4 -ctv sealkv2

# K2V2: 2-bit keys, 2-bit values (214K filled: 339 MiB free; 262144 is the edge, 256 MiB free at 251K)
./p36-server --vulkan -m ~/bcq-models/qwen4-35b-bcq-m -c 229376 -ctk sealkv2 -ctv sealkv2
```

The same flags work with `p36`, `p36-bench`, `p36-perplexity`, and `p36-eval`.

## Limits

p36 refuses SealKV with an error message in these cases:

- The model is not a Qwen4 model (`qwen4exp`).
- The backend is the CPU, or SSD streaming is on.
- `--quality` is on.
- Only one of `-ctk` and `-ctv` is a SealKV type.

These features are not available with SealKV. The server continues without
them:

- Qwen4 pipeline-stage disk checkpoints (`p36-stage` save and load).
- The legacy multi-session batched decode. The Qwen4 batch path supports SealKV.

Disk KV checkpoints (`--kv-disk-dir`, `--kv-system-checkpoint`) and session
marks work with SealKV, as with `q8_0`/`q4_0`. See [Prompt cache](#prompt-cache).

The MTP attention layer keeps a `q8_0`/`q4_0` cache. Only the 10 trunk
full-attention layers use SealKV.

## Prompt cache

SealKV keeps the prompt cache of the default cache: disk KV checkpoints
(`--kv-disk-dir`, `--kv-system-checkpoint`) and session marks. A new chat that
shares the system prompt loads it from disk and prefills only the rest.

- **Disk checkpoint.** A SealKV payload (format version 4) stores each SealKV
  tensor as it is: the codebook header, the 128 sink rows, the whole window ring,
  and the sealed blocks with their mean records. A restored session continues
  with the same logits as the saved one. A `q8_0`/`q4_0` cache refuses a SealKV
  payload, and a SealKV cache refuses a `q8_0`/`q4_0` payload. The ring size
  depends on `--prefill-chunk`, so the server keys SealKV files by the cache
  types and the prefill chunk. Other caches keep their keys.
- **Session mark.** A mark also copies the window rows `[bound, pos)` of each
  full-attention layer (at most 271 rows of 1 KiB, for K and V). Later positions
  overwrite these ring rows, so a rollback writes them back. A rollback does not
  need the blocks that p36 sealed after the mark: attention reads sealed rows only
  below `bound(pos)`, and the next forward seals the same blocks again with the
  same bytes. A mark costs 5.2 MiB more with SealKV (10.4 MiB for the 2 mark
  slots), at every context length. The vision rules are the same as for
  `q8_0`/`q4_0`: p36 refuses a mark while an image reaches the session position.

New chat that shares the system prompt and tools, fable BCQ-M, 64K context,
MTP and vision on, `--prefill-chunk 512`, `tests/sealkv/reuse_gate.sh`. "Disk"
is after a server restart, with the checkpoint files dropped from the page cache:

| Prompt | Cache | First chat | Other chat: cached | Other chat: prefill | Other chat: TTFT, RAM / disk | min MemAvailable |
|---|---|---|---|---|---|---|
| 18,374 | `q8_0`/`q4_0` | 17.9 s | 17,920 | 0.48 s | 1.2-1.4 s / 0.6-1.9 s | 706 MiB |
| 18,374 | K4V2 | 18.8 s | 17,920 | 0.50 s | 1.1-1.2 s / 0.6-1.6 s | 729 MiB |
| 59,824 | K4V2 | 68.1 s | 59,392 | 0.52 s | 1.9 s / 1.5-2.7 s | 575 MiB |

The TTFT includes the disk load (0.04-0.31 s at 18K, 0.53-0.55 s at 60K) and, when the
previous chat is evicted, the save of that chat.

## How it works

Each full-attention layer keeps three regions for each of keys and values:

1. **Sink.** The first 128 tokens stay in FP16. They are never sealed.
2. **Window.** The most recent tokens stay in FP16, in a ring of 1312 rows
   (256 window tokens plus one prefill chunk and a margin).
3. **Sealed blocks.** Older tokens are sealed in blocks of 16 tokens.

p36 seals a block when the block is complete and is at least 256 tokens behind
the newest token. Sealing does these steps for each 128-value half of a head:

1. **Rotation (RHT).** A fixed random Hadamard rotation spreads outliers.
   The signs come from a hash of the layer, head and half. p36 needs no
   calibration data.
2. **Block mean subtraction (BMS).** p36 subtracts the 16-token mean of each
   channel. It stores the mean in 4 bits with one BF16 scale.
3. **Trellis coding (CPTC).** A tail-biting trellis with 1024 states (L = 10)
   codes each row in 4 or 2 bits per value. The decoder uses a 1024-entry FP16
   codebook (2 KiB). The encoder runs a two-pass Viterbi search on the GPU.

Attention reads sealed rows directly. The QSA attention kernel loads the
codebook into shared memory. It decodes only the blocks that `qsa_topk`
selects, and adds the block mean back. p36 writes no decoded copy to memory.
The kernel rotates the query instead of the keys, and rotates the output back.
QSA block selection uses its own index keys, so SealKV does not change which
blocks are selected.

### Memory per token

| Cache | Bytes per token per layer | KiB per token (10 layers) |
|---|---|---|
| `q8_0` / `q4_0` | 832 | 8.1 |
| K4V2 | about 450 | 4.4 |
| K2V2 | about 322 | 3.1 |

SealKV also uses a fixed 28 MiB for the sink and window rows.

## Results

All results come from one BC-250 (15.34 GiB UMA), with the BCQ-S
(`qwen4-35b-bcq-v4a-cal4a-u8`) and BCQ-M (`qwen4-35b-bcq-m`) packs. The full
log is [roadmap/sealkv-log.md](roadmap/sealkv-log.md). The tables are in
[roadmap/sealkv-results.md](roadmap/sealkv-results.md).

### Quality

eval6 uses 120 chunks of 2048 tokens. The reference is the same pack with the
default `q8_0`/`q4_0` cache, because the BF16 teacher reference is not on the
BC-250. KL is the drift from the default cache. dNLL is the change in
negative log-likelihood on the real tokens, with a 95% confidence interval
over chunks.

| Pack | Cache | KL, assistant tokens | Top-1 agreement | dNLL, assistant (95% CI) | WikiText-2 PPL |
|---|---|---|---|---|---|
| BCQ-S | Q8/Q4 | 0 (reference) | 100% | 0 | 6.8502 |
| BCQ-S | Q4/Q4 | 0.0094 | 97.59% | -0.0049 ± 0.0034 | 6.8500 |
| BCQ-S | K4V2 | 0.0107 | 97.19% | -0.0047 ± 0.0034 | 6.8479 |
| BCQ-S | K2V2 | 0.0154 | 96.61% | -0.0014 ± 0.0044 | 6.8626 |
| BCQ-M | Q8/Q4 | 0 (reference) | 100% | 0 | 6.8092 |
| BCQ-M | Q4/Q4 | 0.0110 | 97.48% | -0.0004 ± 0.0026 | 6.8144 |
| BCQ-M | K4V2 | 0.0118 | 97.18% | -0.0079 ± 0.0040 | 6.8125 |
| BCQ-M | K2V2 | 0.0170 | 96.59% | -0.0013 ± 0.0051 | 6.8252 |

pass@1 (`bcq-pass1-v1`: 6 QA, 5 code, 5 tool tasks) is 1.0 / 1.0 for all
caches on both packs. The needle test puts a phrase at 40% depth in repo
documentation and asks for it at the end.

| Pack | Cache | Needle, 64K | Needle, 131K | min MemAvailable at 131K |
|---|---|---|---|---|
| BCQ-S | Q8/Q4 | PASS | PASS | 464 MiB |
| BCQ-S | Q4/Q4 | PASS | not run | — |
| BCQ-S | K4V2 | PASS | PASS | 915 MiB |
| BCQ-S | K2V2 | PASS | PASS | 1078 MiB |
| BCQ-M | Q8/Q4 | PASS | killed by the 250 MiB memory guard | below 250 MiB |
| BCQ-M | Q4/Q4 | PASS | PASS | 383 MiB |
| BCQ-M | K4V2 | PASS | PASS | 383 MiB |
| BCQ-M | K2V2 | PASS | PASS | 568 MiB |

On BCQ-M, the default cache cannot hold 131K tokens: free memory fell to
82 MiB during prefill. K4V2 and K2V2 hold 131K tokens. At a 136,000-token
context, the server context buffers are 1620.9 MiB with `q8_0`/`q4_0` and
1153.1 MiB with K4V2.

### Speed and context

`p36-bench`, 3 interleaved reps, mean. Each cell is prefill / decode in tokens
per second. MTP uses `--mtp-draft 5 --mtp-margin 1.0` with the BCQ-M MTP head on
both packs. "Killed" means the 250 MiB memory guard stopped the run.

| Pack | Cache | 2K | 32K | 131K | 2K, MTP | 32K, MTP | 131K, MTP |
|---|---|---|---|---|---|---|---|
| BCQ-S | Q8/Q4 | 866 / 95.6 | 997 / 79.8 | 883 / 79.8 | 821 / 140.0 | 1003 / 127.1 | killed |
| BCQ-S | Q4/Q4 | 821 / 91.7 | 972 / 78.7 | — | 793 / 138.4 | 877 / 126.1 | — |
| BCQ-S | K4V2 | 1003 / 94.3 | 967 / 81.9 | 808 / 79.3 | 952 / 119.8 | 884 / 131.0 | 815 / 101.8 |
| BCQ-S | K2V2 | 977 / 95.0 | 969 / 81.6 | 832 / 75.6 | 944 / 119.6 | 936 / 125.7 | 816 / 90.8 |
| BCQ-M | Q8/Q4 | 1007 / 99.2 | 1040 / 81.9 | killed | 895 / 123.6 | 975 / 133.8 | not run |
| BCQ-M | Q4/Q4 | 812 / 94.7 | 1021 / 83.8 | — | 790 / 148.4 | 956 / 126.6 | — |
| BCQ-M | K4V2 | 975 / 98.3 | 984 / 87.1 | 783 / 80.1 | 910 / 156.6 | 922 / 132.6 | killed |
| BCQ-M | K2V2 | 954 / 82.0 | 975 / 89.5 | 829 / 82.3 | 924 / 122.6 | 908 / 138.1 | 784 / 104.5 |

The BCQ-M K2V2 2K decode mean includes one slow run (52.2); the other two are
96.7 and 97.0. MTP decode changes by up to 15 percent between caches, because
draft acceptance changes. It has no consistent direction. The 8K column and the
spread of each cell are in [roadmap/sealkv-results.md](roadmap/sealkv-results.md).

Context ceiling on BCQ-M (12.43 GiB), MTP off. Each row is one `p36-server`
needle run with the context filled:

| Cache | Filled tokens | Needle | min MemAvailable | Decode t/s |
|---|---|---|---|---|
| Q8/Q4 | 130,834 | killed | 82 MiB | — |
| Q4/Q4 | 131,041 | PASS | 383 MiB | 77.6 |
| Q4/Q4 | about 160,800 | killed | 213 MiB | — |
| K4V2 | 160,578 | PASS | 392 MiB | 76.7 |
| K4V2 | 174,468 | PASS | 291 MiB | 75.2 |
| K2V2 | 214,490 | PASS | 339 MiB | 72.8 |
| K2V2 | 251,499 | PASS | 256 MiB | 66.3 |

On BCQ-M, K4V2 holds about 175K tokens and K2V2 about 250K. The default cache
does not hold 131K, and Q4/Q4 does not hold 160K. At 251K, K2V2 is only 6 MiB
above the memory guard. Use `-c 229376` or less for a margin.

## Reproduce

The scripts are in `tests/sealkv/`. Each run prints the commit and the working
directory, and stops if `MemAvailable` falls below 250 MiB.

```sh
make                                              # builds the SealKV shaders too
python3 tests/sealkv/sealkv_ref.py                # reference codec self-check
tests/sealkv/eval6_gate.sh OUT PACK...            # eval6 against the pack's Q8/Q4
python3 tests/sealkv/paired_ci.py META OUT/PACK.ref TOKENS K4V2=OUT/PACK.sealkv4.sealkv2.kl
tests/sealkv/quality_gate.sh OUT                  # pass@1, WikiText-2, needles
tests/sealkv/speed_gate.sh OUT                    # prefill/decode, MTP off and on
```

To check the GPU encoder against the reference, dump one prompt and compare:

```sh
P36_SEALKV_DUMP=1 P36_SEALKV_DUMP_POS=1024 P36_VK_DUMP_DIR=DIR \
  ./p36-bench -m PACK --vulkan --prompt-file tests/long_context_security_prompt.txt \
  --ctx-start 2048 --ctx-max 2048 --gen-tokens 0 -ctk sealkv4 -ctv sealkv2
python3 tests/sealkv/parity.py DIR 3              # sealed blocks: 0 code differences
python3 tests/sealkv/attn_parity.py DIR 3 1024    # attention output vs float64 reference
```

To check the prompt cache:

```sh
P36_TEST_CTK=sealkv4 P36_TEST_CTV=sealkv2 tests/test_session_mark PACK          # mark, rollback: bitwise
P36_TEST_CTK=sealkv4 P36_TEST_CTV=sealkv2 tests/test_payload_roundtrip PACK     # disk save, load: bitwise
tests/sealkv/reuse_gate.sh OUT PACK 870 -ctk sealkv4 -ctv sealkv2 [server args] # other chat, same system prompt
```

The receipts, summaries and reports of the validation runs are in
[docs/research/logs/sealkv-20261218/](research/logs/sealkv-20261218/).

## References

- SealKV paper: [arXiv:2612.02036](https://arxiv.org/abs/2612.02036).
- SealKV reference code: [Dao-AILab/sealkv-kv-quant-inference](https://github.com/Dao-AILab/sealkv-kv-quant-inference).
