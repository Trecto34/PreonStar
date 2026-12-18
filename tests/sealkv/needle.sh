#!/usr/bin/env bash
# needle.sh OUT PACK CTK CTV CHARS CTX [server args...] - needle-in-a-haystack through p36-server.
# Filler: repo markdown (tests/sealkv/mkprompt.py), needle VIOLET-58213-HARBOR at 40% depth.
# Kills the server when MemAvailable < 250 MiB; prints a receipt with min MemAvailable and peak RSS.
set -u
cd "$(dirname "$0")/../.." || exit 1
OUT=$1 PACK=$2 CTK=$3 CTV=$4 CHARS=$5 CTX=$6; shift 6
pgrep -x 'p36|p36-bench|p36-perplexity|p36-server' >/dev/null && { echo "BUSY: a p36 process runs"; exit 2; }
[ "$(df --output=avail -B1G / | tail -1)" -ge 23 ] || { echo "REFUSE: / below 23 GB free"; exit 2; }
mkdir -p "$(dirname "$OUT")"
[ -s "$OUT.prompt" ] || python3 tests/sealkv/mkprompt.py . "$CHARS" "$OUT.prompt" > /dev/null
PORT=18$((RANDOM % 900 + 100))
echo "=== receipt: head=$(git rev-parse --short HEAD) pwd=$PWD pack=$(basename $PACK) ctk=$CTK ctv=$CTV ctx=$CTX args=$*" | tee "$OUT.txt"
./p36-server --vulkan -m "$PACK" -c "$CTX" --port $PORT --nothink -ctk $CTK -ctv $CTV "$@" > "$OUT.server.log" 2>&1 &
sp=$!; echo 1000 > /proc/$sp/oom_score_adj
minav=999999; peak=0
for i in $(seq 240); do
  curl -s -o /dev/null localhost:$PORT/v1/models && break
  kill -0 $sp 2>/dev/null || break; sleep 1
done
python3 - "$OUT.prompt" $PORT > "$OUT.resp.json" 2>&1 <<'PY' &
import json, sys, urllib.error, urllib.request
p, port = open(sys.argv[1]).read(), sys.argv[2]
req = {"messages": [{"role": "user", "content": p}], "temperature": 0, "max_tokens": 200}
r = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions", json.dumps(req).encode(),
                           {"Content-Type": "application/json"})
try:
    print(urllib.request.urlopen(r, timeout=3600).read().decode())
except urllib.error.HTTPError as e:
    print(f"HTTP {e.code}:", e.read().decode()[:500])
PY
cp=$!
while kill -0 $cp 2>/dev/null; do
  av=$(awk '/MemAvailable/{print int($2/1024)}' /proc/meminfo); [ $av -lt $minav ] && minav=$av
  rss=$(awk '/VmRSS/{print int($2/1024)}' /proc/$sp/status 2>/dev/null || echo 0); [ ${rss:-0} -gt $peak ] && peak=$rss
  if [ $av -lt 250 ]; then echo "GUARD KILL MemAvailable=${av}MiB" | tee -a "$OUT.txt"; kill -9 $sp; fi
  sleep 0.5
done
kill $sp 2>/dev/null; wait $sp 2>/dev/null
python3 - "$OUT.resp.json" >> "$OUT.txt" <<'PY'
import json, sys
try:
    d = json.load(open(sys.argv[1]))
except Exception as e:
    print("NEEDLE FAIL (no response):", open(sys.argv[1]).read()[-300:]); sys.exit()
c = d["choices"][0]["message"].get("content") or ""
u = d.get("usage", {}); t = u.get("timings", {})
pf = u.get("prompt_tokens", 0) / max(t.get("prefill_ms", 1), 1) * 1000
dc = u.get("completion_tokens", 0) / max(t.get("decode_ms", 1), 1) * 1000
print(f"prompt_tokens={u.get('prompt_tokens')} completion={u.get('completion_tokens')} prefill={pf:.1f} t/s decode={dc:.1f} t/s")
print("answer:", c[:160].replace("\n", " "))
print("NEEDLE", "PASS" if "VIOLET-58213-HARBOR" in c else "FAIL")
PY
echo "min_MemAvailable=${minav}MiB peak_rss=${peak}MiB" >> "$OUT.txt"
tail -5 "$OUT.txt"
