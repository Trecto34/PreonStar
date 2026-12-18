#!/usr/bin/env bash
# speed_gate.sh OUT - 3 interleaved reps on BCQ-S and BCQ-M: prefill/decode at 2K/8K/32K, MTP on at 2K/32K,
# then decode + memory at 131K. A configuration killed by the memory guard once is not run again.
set -u
cd "$(dirname "$0")/../.." || exit 1
OUT=$1; mkdir -p "$OUT"
S=~/bcq-models/qwen4-35b-bcq-v4a-cal4a-u8; M=~/bcq-models/qwen4-35b-bcq-m
MTPF=$M/mtp.safetensors     # BCQ-S ships no MTP head: both packs use BCQ-M's
CFGS=${CFGS:-"q8_0:q4_0 q4_0:q4_0 sealkv4:sealkv2 sealkv2:sealkv2"}
run() { # tag pack ctk ctv ctx gen [args]
  local key=${1%_r[0-9]}
  grep -q "^$1	" "$OUT/summary.tsv" 2>/dev/null && return   # done before: resume after a crash
  grep -qE "^(${key}|${key/_mtp/_off})_r[0-9]	KILL" "$OUT/summary.tsv" 2>/dev/null &&
    { echo "skip $1 (guard-killed before; an MTP run is skipped when its MTP-off run was)"; return; }
  tests/sealkv/bench1.sh "$OUT" "$@"
}
echo "receipt head=$(git rev-parse --short HEAD) pwd=$PWD $(date -u +%FT%TZ)" >> "$OUT/receipt.txt"
if [ "${PHASE:-all}" != 131k ]; then
for r in 1 2 3; do for pn in S M; do P=$S; [ $pn = M ] && P=$M
  for c in $CFGS; do k=${c%:*} v=${c#*:}
    run ${pn}_${k}${v}_c2048_off_r$r $P $k $v 2048 128
    run ${pn}_${k}${v}_c8192_off_r$r $P $k $v 8192 32
    run ${pn}_${k}${v}_c32768_off_r$r $P $k $v 32768 64
    run ${pn}_${k}${v}_c2048_mtp_r$r $P $k $v 2048 128 --mtp $MTPF --mtp-draft 5 --mtp-margin 1.0
    run ${pn}_${k}${v}_c32768_mtp_r$r $P $k $v 32768 128 --mtp $MTPF --mtp-draft 5 --mtp-margin 1.0
  done; done; done
fi
if [ "${PHASE:-all}" != short ]; then
# the default bench prompt has 37,110 tokens: 131K runs need a longer one (repo markdown, ~143K tokens)
[ -s "$OUT/prompt-140k.txt" ] || python3 tests/sealkv/mkprompt.py . 440000 "$OUT/prompt-140k.txt"
export PROMPT=$OUT/prompt-140k.txt
for r in 1 2 3; do for pn in S M; do P=$S; [ $pn = M ] && P=$M
  for c in q8_0:q4_0 sealkv4:sealkv2 sealkv2:sealkv2; do k=${c%:*} v=${c#*:}
    run ${pn}_${k}${v}_c131072_off_r$r $P $k $v 131072 64
    run ${pn}_${k}${v}_c131072_mtp_r$r $P $k $v 131072 128 --mtp $MTPF --mtp-draft 5 --mtp-margin 1.0
  done; done; done
fi
echo SPEED_DONE
