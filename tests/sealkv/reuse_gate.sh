#!/usr/bin/env bash
# reuse_gate.sh OUT PACK RULES [server args...] - "other chat, same system prompt" through p36-server
# with --kv-disk-dir OUT.kv --kv-system-checkpoint (tests/bench_system_checkpoint.py --rules=RULES:
# about 19 tokens a rule).  Run 1: a cold chat stores the system checkpoint, 3 other chats restore it.
# Then the KV files are dropped from the page cache, the server restarts, and run 2 repeats the chats:
# every restore reads the disk.  BENCH_ARGS: extra bench flags (--no-tools).
# Kills the server when MemAvailable < 250 MiB; prints min MemAvailable.
set -u
cd "$(dirname "$0")/../.." || exit 1
OUT=$1 PACK=$2 RULES=$3; shift 3
pgrep -x 'p36|p36-bench|p36-perplexity|p36-server|p36-eval|p36-agent' >/dev/null && { echo "BUSY: a p36 process runs"; exit 2; }
[ "$(df --output=avail -B1G / | tail -1)" -ge 23 ] || { echo "REFUSE: / below 23 GB free"; exit 2; }
mkdir -p "$OUT.kv"
PORT=18$((RANDOM % 900 + 100))
echo "=== receipt: head=$(git rev-parse --short HEAD) dirty=$(git status --porcelain -uno | wc -l) pwd=$PWD pack=$(basename "$PACK") rules=$RULES bench=${BENCH_ARGS:-} args=$*" | tee "$OUT.txt"
minav=999999
run() {   # run LABEL: one server lifetime, one bench pass
  ./p36-server --vulkan -m "$PACK" --port "$PORT" --kv-disk-dir "$OUT.kv" --kv-system-checkpoint "$@" \
    >> "$OUT.server.log" 2>&1 &
  sp=$!; echo 1000 > /proc/$sp/oom_score_adj
  for _ in $(seq 300); do
    python3 -c "import urllib.request,sys; urllib.request.urlopen('http://127.0.0.1:$PORT/v1/models', timeout=2)" \
      2>/dev/null && break
    kill -0 $sp 2>/dev/null || break; sleep 1
  done
  python3 tests/bench_system_checkpoint.py "http://127.0.0.1:$PORT" --rules="$RULES" ${BENCH_ARGS:-} > "$OUT.bench" 2>&1 &
  bp=$!
  while kill -0 $bp 2>/dev/null; do
    av=$(awk '/MemAvailable/{print int($2/1024)}' /proc/meminfo); [ "$av" -lt "$minav" ] && minav=$av
    if [ "$av" -lt 250 ]; then echo "GUARD KILL MemAvailable=${av}MiB" | tee -a "$OUT.txt"; kill -9 $sp; fi
    sleep 0.5
  done
  echo "--- $LABEL" | tee -a "$OUT.txt"; tee -a "$OUT.txt" < "$OUT.bench"
  kill $sp 2>/dev/null; wait $sp 2>/dev/null
}
LABEL="run 1 (cold store, then same-system chats)" run "$@"
python3 - "$OUT.kv" <<'PY' | tee -a "$OUT.txt"
import os, sys   # drop the KV files from the page cache: run 2 reads them from the disk
n = b = 0
for root, _, files in os.walk(sys.argv[1]):
    for f in files:
        fd = os.open(os.path.join(root, f), os.O_RDONLY)
        os.fdatasync(fd); os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED); b += os.fstat(fd).st_size; os.close(fd); n += 1
print("evicted %d KV files (%.1f MiB) from the page cache" % (n, b / 2**20))
PY
LABEL="run 2 (restarted server, KV files read from disk)" run "$@"
grep -E "kv cache (stored|loaded|hit|restore)|system" "$OUT.server.log" | tail -20 >> "$OUT.txt"
echo "=== min_MemAvailable=${minav}MiB" | tee -a "$OUT.txt"
