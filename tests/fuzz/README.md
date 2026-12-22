# Parser Fuzz Harnesses

Standalone libFuzzer / ASan+UBSan harnesses for PreonStar's untrusted-input C99 parsers:

- `fuzz_json_mode.c` — `p36_json_init` / `p36_json_feed` / `p36_json_try` / `p36_json_complete` (`src/p36_json_mode.h`)
- `fuzz_http_header.c` — HTTP request-line & header framing (`header_end`, `header_expects_continue`, `header_is_chunked`, `header_api_key`, `content_length`, request-line parse) matching `src/server/server_16_generate_job.inc` and `src/server/server_17_read_http_request.inc`
- `fuzz_http_chunked.c` — `Transfer-Encoding: chunked` framing, smuggling rejections (`TE+CL`, stacked codings, overflow, oversized extensions, trailing bytes), and trailer bounds matching `src/server/server_17_read_http_request.inc`
- `fuzz_gguf_ident.c` — GGUF metadata header reader/skipper (`gguf_read_ident` / `gguf_skip_value_depth`) via `fmemopen`
- `fuzz_bcq_manifest.c` — BCQ `bcq.json` manifest JSON parser and bounds/codec/overflow validator matching `src/core/core_bcq.inc`
- `fuzz_tool_call_xml.c` — Qwen native `<tool_call><function=...><parameter=...>` parser, streaming decode tracker, OpenAI streaming decoder, and `src/p36_tool_text.h` unescape logic matching `src/server/server_06..08`

## Standalone Smoke Mode (no libFuzzer required)

Runs the built-in edge-case seeds under ASan + UBSan using plain `cc`:

```sh
make fuzz-smoke
```

You can also pass seed/reproducer files directly to a standalone binary:

```sh
cc -fsanitize=address,undefined -fno-omit-frame-pointer -O1 -g -D_GNU_SOURCE -Wall -Wextra -std=c99 -DFUZZ_STANDALONE tests/fuzz/fuzz_json_mode.c -o /tmp/fuzz_json_mode
/tmp/fuzz_json_mode path/to/crash_input
```

## libFuzzer Mode (Clang)

Build and fuzz with libFuzzer + ASan + UBSan:

```sh
clang -fsanitize=fuzzer,address,undefined -fno-omit-frame-pointer -O1 -g -Wall -Wextra -std=c99 tests/fuzz/fuzz_json_mode.c -o /tmp/fuzz_json_mode
clang -fsanitize=fuzzer,address,undefined -fno-omit-frame-pointer -O1 -g -Wall -Wextra -std=c99 tests/fuzz/fuzz_http_header.c -o /tmp/fuzz_http_header
clang -fsanitize=fuzzer,address,undefined -fno-omit-frame-pointer -O1 -g -Wall -Wextra -std=c99 tests/fuzz/fuzz_http_chunked.c -o /tmp/fuzz_http_chunked
clang -fsanitize=fuzzer,address,undefined -fno-omit-frame-pointer -O1 -g -Wall -Wextra -std=c99 tests/fuzz/fuzz_gguf_ident.c -o /tmp/fuzz_gguf_ident
clang -fsanitize=fuzzer,address,undefined -fno-omit-frame-pointer -O1 -g -Wall -Wextra -std=c99 tests/fuzz/fuzz_bcq_manifest.c -o /tmp/fuzz_bcq_manifest
clang -fsanitize=fuzzer,address,undefined -fno-omit-frame-pointer -O1 -g -Wall -Wextra -std=c99 tests/fuzz/fuzz_tool_call_xml.c -o /tmp/fuzz_tool_call_xml

mkdir -p /tmp/corpus_json
/tmp/fuzz_json_mode /tmp/corpus_json -max_total_time=30
```
