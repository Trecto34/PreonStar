# Speedup rules

This file is a rulebook for new PreonStar speedups and kernel optimizations. It
aims to improve prefill and decode tokens per second (t/s) for a target runtime
(Vulkan) and a target model.

* A speedup must remain effective as the context size grows. Benchmark
  `p36_bench.c` with multiple context sizes, such as 128, 2K, and 4K tokens. In
  some cases, also test 8K and 16K.

* After a change brings a speedup, always check that it is mathematically
  equivalent and produces logits consistent with the previous implementation. A
  good check is the parity test in `p36_test.c`:

  * CPU vs. llama: use 16 threads and short prompts only. This is required only
    if the change touched the `p36.c` CPU path.
  * CPU vs. GPU (Vulkan): use short prompts and 16 CPU threads.
  * All parity thresholds from top-1 through top-64 must pass.

* RAM efficiency is very important for this tool. Even an additional 100 MB can
  be a problem. As a general rule, a speedup should not increase RAM usage. An
  exception is acceptable for a very good trade-off. For example, a speculative
  decoding layer that gives a 2x decode speedup for 500 MB of additional RAM
  can be a good fit.

* Check temperatures during benchmarks, because temperature can affect
  performance. Optimizations that reduce temperature or power usage while they
  maintain or improve performance are also valuable.

* **On a thermally constrained board, drift can be large enough to fabricate a
  result. A/B by interleaving.** Small-form-factor and passively or marginally
  cooled boards lose throughput as they heat. The loss is monotonic across
  consecutive runs rather than random noise, so a median of N runs does not
  remove it. A sequential "measure A, then measure B" comparison attributes
  that drift to whichever variant ran second. Instead:

  * Interleave the variants (A, B, A, B, ...) so drift loads equally on both.
  * Gate every run on an entry temperature. First make sure that temperature is
    *reachable* on the machine in front of you. Read `hwmon*/temp1_input` and check the current
    idle floor first. A gate set below the floor silently times out and still
    yields mismatched temperatures.
  * Record the entry temperature with each result and discard any pair that
    differs by more than a couple of degrees.
  * Prefer swapping the `.spv` file over rebuilding, so both arms run on a
    byte-identical binary and no compiler or link difference leaks into the
    comparison.

  How large this effect is depends entirely on the individual machine's
  cooling, ambient temperature, and power limits. Measure it on yours before
  you trust any sequential comparison. It is not a small correction. On one marginally cooled board, consecutive
  runs of an unmodified binary fell 13%, while the idle floor rose about 16 °C
  over a session.

* **Measure occupancy before you change a tile size, and get the shader names
  into the dump.** On RADV, `RADV_DEBUG=shaderstats` prints VGPR/SGPR/LDS and
  waves-per-SIMD per pipeline, but it does not name the shader. The on-disk
  pipeline cache also means a second run prints nothing at all. Run it as
  `MESA_SHADER_CACHE_DISABLE=true P36_VK_SHADER_TRACE=1 RADV_DEBUG=shaderstats ...`. The trace names each pipeline as it is built, immediately before its
  stats block, and disabling the cache forces every shader to compile again.
  Attribute the rows. Then compute what actually limits the kernel before you propose a larger or
  smaller tile. Check LDS bytes against 64 KB per CU, and VGPRs against the
  register file. Reasoning about the source alone gave a wrong
  diagnosis here more than once.

* **A `[K + 1]` pad against LDS bank conflicts can be silently removed.** The
  classic trick declares `shared T tile[M][K + 1]` and only ever accesses
  `[0..K-1]`. That leaves the pad column dead. The toolchain is then free to lay
  the array out without it, which restores exactly the power-of-two stride the
  pad existed to break. Check it: compute the padded and unpadded sizes by hand
  and compare both against the LDS size the driver reports for that shader. If
  you see the unpadded number, the pad does nothing. Sixteen 64-bit lane reads
  at a 64-byte stride then share two banks, an 8-way conflict. Prefer an XOR
  swizzle of the fast index by the slow one
  (`tile[m][k ^ ((m >> 1) & (K - 1))]`, written and read the same way). The
  optimizer cannot remove it, it costs no extra LDS, and it only permutes where
  a value lives, so results stay bit-identical. On one BC-250 this was worth
  14-35% on three staged GEMM kernels whose pads had all been removed.

* **The same defect appears without a pad.** It happens when a lane-derived
  stride is a whole number of bank sweeps. If each lane reads the same offset
  inside its own chunk of a shared array, every lane lands on the same banks.
  That happens when the chunks are a multiple of (banks x dword) apart, which
  is a whole number of bank sweeps. Check any shared
  array indexed as `lane_group * chunk + offset`. One attention kernel here
  gave each lane quad its own 64-float chunk of a q row. That is exactly two
  sweeps of 32 banks, so all four quads collided. That was 14% of
  the kernel, recovered with four dwords of pad per chunk. A pad placed
  *between* live elements is safe from the removal described above, because
  none of it is dead.

* **Do not add per-kernel savings together to predict end-to-end gain.** The
  profiler's `gpu_ms` values sum to more than wall-clock because dispatches
  overlap, so part of any saved kernel time was already hidden behind other
  work. Measure every change with an end-to-end interleaved A/B against an
  unmodified binary, not with the sum of its kernel rows.

* **Watch for prefill/decode pooling in the profiler.** A kernel used in both
  phases reports a single row averaging the two, and its averaged
  `groups/dispatch` is meaningless for either phase. A kernel can show tens of
  workgroups on average while it dispatches exactly one during decode. Give
  shape-tagged op names to any kernel whose time you are attributing before you
  trust its row.

Never launch two heavy inference processes at the same time. Do not run
benchmarks in parallel. Models are often larger than 11 GB, while test machines
may have only 16 GB of RAM.
