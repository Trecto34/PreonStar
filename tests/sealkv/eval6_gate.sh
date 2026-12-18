#!/usr/bin/env bash
# eval6_gate.sh OUTDIR PACK... - eval6 (120 chunks, per-token decode) per pack: Q8/Q4 reference, then
# KL of Q4/Q4, K4V2, K2V2 against it. Sequential, every run through guard.sh. Reports with report.py.
set -u
cd "$(dirname "$0")/../.." || exit 1
OUT=$1; shift
T=/home/server/bcq-runs/fable/eval6.tokens.bin
META=/home/server/bcq-runs/fable/eval6.meta.json
mkdir -p "$OUT"
for P in "$@"; do
  n=$(basename "$P")
  [ -s "$OUT/$n.ref" ] || timeout 5400 tests/sealkv/guard.sh "$OUT/$n.ref.log" -- \
      ./p36-perplexity -m "$P" --tokens $T --write-ref "$OUT/$n.ref" --ref-k 512 > /dev/null
  for kv in "q4_0 q4_0" "sealkv4 sealkv2" "sealkv2 sealkv2"; do
    set -- $kv
    tag=$n.$1.$2
    [ -s "$OUT/$tag.kl" ] || timeout 5400 tests/sealkv/guard.sh "$OUT/$tag.log" -- \
        ./p36-perplexity -m "$P" --tokens $T --kl-ref "$OUT/$n.ref" --kl-out "$OUT/$tag.kl" -ctk $1 -ctv $2 > /dev/null
    python3 tests/eval6/report.py $META "$OUT/$n.ref" "$OUT/$tag.kl" $T > "$OUT/$tag.report.md" 2>&1
    echo "$tag: $(grep '^KL' "$OUT/$tag.log")"
  done
done
