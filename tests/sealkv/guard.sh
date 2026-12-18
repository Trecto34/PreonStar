#!/bin/bash
# Run one p36 job under the SealKV gate guardrails and print a receipt.
#   tests/sealkv/guard.sh LOGFILE -- CMD ARGS...
# - refuses if another p36 process runs (benchmarks are strictly sequential)
# - refuses if / has less than 23 GB free (10% floor)
# - oom_score_adj=1000 for the job; kills it when MemAvailable < 250 MiB
# - receipt: git HEAD + $PWD, wall time, exit code, min MemAvailable, peak job RSS
set -u
log=$1; shift; [ "$1" = "--" ] && shift
if pgrep -x 'p36|p36-bench|p36-perplexity|p36-server|p36-eval|p36-agent' >/dev/null; then
  echo "GUARD: another p36 process is running" | tee -a "$log"; exit 90
fi
free_gb=$(df -BG --output=avail / | tail -1 | tr -dc 0-9)
if [ "$free_gb" -lt 23 ]; then echo "GUARD: / has ${free_gb} GB free (< 23 GB floor)" | tee -a "$log"; exit 91; fi
{
  echo "=== receipt: head=$(git rev-parse --short HEAD) pwd=$PWD date=$(date -u +%FT%TZ)"
  echo "=== cmd: $*"
} | tee -a "$log"
t0=$(date +%s.%N)
bash -c 'echo 1000 > /proc/self/oom_score_adj; exec "$@"' _ "$@" >>"$log" 2>&1 &
pid=$!
minavail=999999999; peak=0; killed=0
while kill -0 $pid 2>/dev/null; do
  a=$(awk '/MemAvailable/{print int($2/1024)}' /proc/meminfo)
  [ "$a" -lt "$minavail" ] && minavail=$a
  r=$(awk '/VmRSS/{print int($2/1024)}' /proc/$pid/status 2>/dev/null || echo 0)
  [ -n "$r" ] && [ "$r" -gt "$peak" ] && peak=$r
  if [ "$a" -lt 250 ]; then kill -9 $pid; killed=1; echo "GUARD: MemAvailable ${a} MiB < 250, killed" | tee -a "$log"; fi
  sleep 0.5
done
wait $pid; rc=$?
t1=$(date +%s.%N)
echo "=== done: rc=$rc killed=$killed wall=$(printf %.1f "$(echo "$t1 - $t0" | bc)")s min_MemAvailable=${minavail}MiB peak_rss=${peak}MiB" | tee -a "$log"
exit $rc
