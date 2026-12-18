#!/usr/bin/env bash
# quality_gate.sh OUT - pass@1 (bcq-pass1-v1 through p36-server), WikiText-2 PPL (-c 2048 so sealed blocks
# are scored), needles at ~63K and ~132K tokens. Q8/Q4, Q4/Q4, K4V2, K2V2 on BCQ-S and BCQ-M, sequential.
set -u
cd "$(dirname "$0")/../.." || exit 1
OUT=$1; mkdir -p "$OUT"
S=~/bcq-models/qwen4-35b-bcq-v4a-cal4a-u8; M=~/bcq-models/qwen4-35b-bcq-m
B=/home/server/bcq-runs/bcqm
CFGS=${CFGS:-"q8_0:q4_0 q4_0:q4_0 sealkv4:sealkv2 sealkv2:sealkv2"}
echo "receipt head=$(git rev-parse --short HEAD) pwd=$PWD $(date -u +%FT%TZ)" >> "$OUT/receipt.txt"
for pn in S M; do P=$S; [ $pn = M ] && P=$M
  for c in $CFGS; do k=${c%:*} v=${c#*:}; t=${pn}_${k}${v}
    if [ "${SKIP_PASS1:-0}" != 1 ] && [ ! -s "$OUT/pass1_$t.json" ]; then
      PORT=18$((RANDOM % 900 + 100))
      ./p36-server --vulkan -m $P -c 4096 --port $PORT -ctk $k -ctv $v > "$OUT/pass1_$t.server.log" 2>&1 & sp=$!
      echo 1000 > /proc/$sp/oom_score_adj
      for i in $(seq 240); do curl -s -o /dev/null localhost:$PORT/v1/models && break; sleep 1; done
      timeout 1800 python3 $B/run.py --endpoint http://127.0.0.1:$PORT --manifest $B/manifest.json \
        --out "$OUT/pass1_$t.json" --raw-out "$OUT/pass1_raw_$t.json" > "$OUT/pass1_$t.log" 2>&1
      kill $sp; wait $sp 2>/dev/null; sleep 3
      python3 -c "import json,sys;m=json.load(open(sys.argv[1]))['metrics'];print(sys.argv[2],'qa',m['qa']['score'],'pass@1',m['generation']['pass@1'],'loops',m['loops']['tasks_with_loop'])" "$OUT/pass1_$t.json" "pass1 $t" | tee -a "$OUT/summary.txt"
    fi
    if [ "${SKIP_WIKI:-0}" != 1 ] && ! grep -q "Final estimate" "$OUT/wiki_$t.log" 2>/dev/null; then
      tests/sealkv/guard.sh "$OUT/wiki_$t.log" -- ./p36-perplexity -m $P -f /home/server/data/wikitext/wiki.test.raw \
        -c 2048 --prefill-chunk 256 -ctk $k -ctv $v > /dev/null 2>&1
      echo "wiki $t $(grep 'Final estimate' "$OUT/wiki_$t.log") $(grep '^=== done' "$OUT/wiki_$t.log")" | tee -a "$OUT/summary.txt"
    fi
  done
  for c in $CFGS; do k=${c%:*} v=${c#*:}; t=${pn}_${k}${v}
    [ "${SKIP_NEEDLE:-0}" = 1 ] && continue
    [ -s "$OUT/needle64k_$t.txt" ] || tests/sealkv/needle.sh "$OUT/needle64k_$t" $P $k $v 192000 65536 > /dev/null
    echo "needle64k $t $(grep -E '^NEEDLE|prompt_tokens|min_Mem|GUARD' "$OUT/needle64k_$t.txt" | tr '\n' ' ')" | tee -a "$OUT/summary.txt"
    [ $c = q4_0:q4_0 ] && continue
    [ -s "$OUT/needle131k_$t.txt" ] || tests/sealkv/needle.sh "$OUT/needle131k_$t" $P $k $v 403000 136000 > /dev/null
    echo "needle131k $t $(grep -E '^NEEDLE|prompt_tokens|min_Mem|GUARD' "$OUT/needle131k_$t.txt" | tr '\n' ' ')" | tee -a "$OUT/summary.txt"
  done
done
echo QUALITY_DONE
