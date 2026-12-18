#!/usr/bin/env bash
# bench1.sh OUT TAG PACK CTK CTV CTX GEN [extra bench args] - one guarded p36-bench run; appends a TSV row:
# tag rc prefill_tps decode_tps min_MemAvailable_MiB peak_rss_MiB raw_kv_MiB accept
set -u
cd "$(dirname "$0")/../.." || exit 1
OUT=$1 TAG=$2 PACK=$3 CTK=$4 CTV=$5 CTX=$6 GEN=$7; shift 7
mkdir -p "$OUT"
log=$OUT/$TAG.log
P36_BENCH_SPEC_TRACE=1 tests/sealkv/guard.sh "$log" -- ./p36-bench -m "$PACK" --vulkan \
  --prompt-file "${PROMPT:-tests/long_context_security_prompt.txt}" --ctx-start $CTX --ctx-max $CTX --step-incr $CTX \
  --gen-tokens $GEN -ctk $CTK -ctv $CTV "$@" > /dev/null 2>&1
row=$(grep -E "^$CTX," "$log" | tail -1)
done_l=$(grep "^=== done" "$log" | tail -1)
rc=$(sed -n 's/.*rc=\([0-9-]*\).*/\1/p' <<< "$done_l")
mina=$(sed -n 's/.*min_MemAvailable=\([0-9]*\)MiB.*/\1/p' <<< "$done_l")
rss=$(sed -n 's/.*peak_rss=\([0-9]*\)MiB.*/\1/p' <<< "$done_l")
grep -q "GUARD KILL\|killed=1" "$log" && rc=KILL
raw=$(sed -n 's/.*raw=\([0-9.]*\) MiB.*/\1/p' "$log" | head -1)
acc=$(grep -o 'histogram=.*' "$log" | tail -1 | tr ' ' '_')
printf "%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n" "$TAG" "$rc" "$(cut -d, -f3 <<< "$row")" "$(cut -d, -f5 <<< "$row")" \
  "$mina" "$rss" "$raw" "${acc:--}" | tee -a "$OUT/summary.tsv"
