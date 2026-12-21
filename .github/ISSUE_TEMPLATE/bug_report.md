---
name: Bug report
about: Something crashed, misbehaved, or gave the wrong output
title: ''
labels: bug
assignees: ''
---

## What happened

A short description of the bug and what you expected instead.

## Reproduce

```sh
# exact command line
```

- **Commit / release:**
- **Backend:** Vulkan generic / BC-250 / CPU
- **Model and quant:** (GGUF or BCQ directory, e.g. Qwen4-35B-A3B-BCQ v3.0)
- **Context size and KV cache type:**
- **Disk KV cache enabled?** yes / no

## Output

Paste the error, the wrong output, or the crash backtrace. For a GPU hang, see
the GPU device loss section of .github/CONTRIBUTING.md and include `journalctl -k` lines.

## Anything else

Did it work before? Does it reproduce with a smaller `--prefill-chunk` or
without MTP/vision/streaming? Attach a trace (`--trace /tmp/p36-trace.txt`) when
the bug is in a generation.
