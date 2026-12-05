#!/usr/bin/env python3
"""Encode/decode with the container's own tokenizer.json.

The LAMQ packer ships tokenizer.json, so the loop can be driven by raw token ids
and the ids it generates can be read back without the engine's GGUF vocabulary:

    python3 tests/lamq_tok.py MODEL_DIR --encode "The capital of France is"
    python3 tests/lamq_tok.py MODEL_DIR --decode 1,2,3
"""
import argparse
import json
import os
import sys


def load(model_dir):
    from tokenizers import Tokenizer

    path = os.path.join(model_dir, "tokenizer.json")
    if not os.path.exists(path):
        sys.exit(f"no tokenizer.json in {model_dir}")
    tok = Tokenizer.from_file(path)
    with open(path) as fh:
        raw = json.load(fh)
    return tok, raw


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model_dir")
    ap.add_argument("--encode")
    ap.add_argument("--decode")
    args = ap.parse_args()
    tok, raw = load(args.model_dir)
    added = len(raw.get("added_tokens", []))
    print(f"# vocab {tok.get_vocab_size()} (added tokens {added})", file=sys.stderr)
    if args.encode is not None:
        ids = tok.encode(args.encode, add_special_tokens=False).ids
        print(",".join(str(i) for i in ids))
        for i in ids:
            print(f"  {i}: {tok.id_to_token(i)!r}", file=sys.stderr)
    if args.decode is not None:
        ids = [int(x) for x in args.decode.split(",") if x.strip()]
        print(tok.decode(ids, skip_special_tokens=False))


if __name__ == "__main__":
    main()
