#!/usr/bin/env python3
"""Aggregate speed_gate summary.tsv: mean and min..max over reps per pack/cfg/ctx/mode."""
import sys, statistics as st
from collections import defaultdict

rows = defaultdict(list)
for line in open(sys.argv[1] if len(sys.argv) > 1 else "summary.tsv"):
    f = line.rstrip("\n").split("\t")
    if len(f) < 7 or f[1] != "0":
        continue
    key = f[0].rsplit("_r", 1)[0]
    rows[key].append((float(f[2]), float(f[3]), int(f[4]), float(f[6])))

print("| Run | Reps | Prefill t/s | Decode t/s | Min MemAvailable MiB | Raw KV MiB |")
print("|---|---|---|---|---|---|")
for k in sorted(rows):
    r = rows[k]
    pf, dc = [x[0] for x in r], [x[1] for x in r]
    print(f"| {k} | {len(r)} | {st.mean(pf):.0f} ({min(pf):.0f}..{max(pf):.0f}) "
          f"| {st.mean(dc):.1f} ({min(dc):.1f}..{max(dc):.1f}) | {min(x[2] for x in r)} | {r[0][3]:.2f} |")
