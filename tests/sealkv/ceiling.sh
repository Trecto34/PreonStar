#!/usr/bin/env bash
# ceiling.sh OUT "K,V:CTX[:CHARS] ..." - BCQ-M context ceiling through p36-server needles (MTP off), one run each.
# Prompt ~= CTX - 5000 tokens at 2.85 chars/token (403000 chars = 130834 tokens, but later repo files are denser:
# 693267 chars came out above 229376 tokens).
set -u
cd "$(dirname "$0")/../.." || exit 1
OUT=$1; M=~/bcq-models/qwen4-35b-bcq-m
for p in $2; do IFS=: read -r c ctx chars <<< "$p"; k=${c%%,*} v=${c#*,}   # cfg:ctx[:prompt_chars]
  o=$OUT/ceil_M_${k}${v}_c$ctx
  [ -s "$o.txt" ] && grep -q "NEEDLE\|GUARD KILL" "$o.txt" && continue
  tests/sealkv/needle.sh "$o" "$M" "$k" "$v" "${chars:-$(( (ctx - 5000) * 285 / 100 ))}" "$ctx"
  tail -3 "$o.txt"
done
