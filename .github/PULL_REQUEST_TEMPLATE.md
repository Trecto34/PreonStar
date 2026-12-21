## Summary

- Brief description of what changed and why.

## Changes

- List the key source files, shaders, and docs touched.

## Verification

- **Machine / Backend:** (e.g., AMD BC-250, RADV GFX1013, Vulkan generic)
- **Model / Quant:** (e.g., Inkling-2-Mini-BCQ v1.0, Qwen4-35B-A3B-BCQ v3.0, or N/A for model-free changes)
- **Commands run:**
  - `make check` - pass
  - `make release-build-check` - pass
  - `./p36_test --...` - pass
  - `./p36-bench ...` - before vs after:
    - Prefill: X -> Y t/s
    - Decode: X -> Y t/s
- **Notes / Tradeoffs:** (any known limitations, format version bumps, or follow-ups)

## Documentation

- [ ] Updated relevant docs / `--help` / `docs/changelog.md` (or N/A).
- [ ] AI-assisted work is disclosed here, and I have reviewed, built and tested it.
