# Troubleshooting

This page covers failure modes, debug switches, and the output-steering hook.
Use it when a run misbehaves, not when it is only slow. For speed problems,
start with [benchmarks.md](benchmarks.md). For device detection, start with
[backends.md](backends.md).

## Steering

p36 can edit attention and FFN outputs with the same projection that DS4 uses:

```text
y = y - scale * direction[layer] * dot(direction[layer], y)
```

The steering file is a flat `40 x 2048` native-endian `f32` matrix with one
normalized direction per Qwen layer. Positive scales remove the represented
direction. Negative scales amplify it. FFN steering defaults to `1` when you
supply a file without an explicit scale:

```sh
./p36 -p "Write tersely" \
  --dir-steering-file qwen-direction.f32 \
  --dir-steering-ffn 0.8
```

`--dir-steering-attn F` applies the same edit after attention outputs. With no
file, or with both scales set to zero, inference follows the normal path. CPU
and Vulkan apply the same operation during prefill and decode. Vulkan keeps the
matrix resident and projects activations in place.

## Debugging Notes

When a generation looks wrong, three small tools are usually enough to get a
first answer:

```sh
./p36 --dump-tokens -p "..."
./p36 --dump-logprobs /tmp/out.json --logprobs-top-k 20 --temp 0 -p "..."
./p36-server --trace /tmp/p36-trace.txt ...
```

- `--dump-tokens` tokenizes the `-p`/`--prompt-file` string exactly as written
  and recognizes Qwen protocol specials (`<|im_start|>`, ` thinking`,
  `<tool_call>`, `<tools>`, etc.). It exits before inference starts. Use it to
  confirm that a tool block tokenizes the way you expect.
- `--dump-logprobs` stores a greedy continuation with the top local
  alternatives at each step. It separates sampling choices from logit or model
  issues.
- `p36-server --trace` writes rendered prompts, cache decisions, generated
  text, and tool-parser events for a whole agent session.

A GPU hang (most often the kernel watchdog firing) destroys the Vulkan
context. The backend latches this and refuses further GPU work instead of
returning uncomputed results. Restart the process. See
[CONTRIBUTING.md](../.github/CONTRIBUTING.md#reporting-session-bugs) for the full
device-loss diagnosis flow.
