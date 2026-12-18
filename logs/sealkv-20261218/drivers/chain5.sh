#!/usr/bin/env bash
cd /home/server/q36/.worktrees/sealkv || exit 1
C=~/q36-runs/sealkv/ceiling
tests/sealkv/ceiling.sh $C "sealkv4,sealkv2:180224 sealkv2,sealkv2:229376"
f=$C/ceil_M_sealkv2sealkv2_c229376.txt
if grep -q "NEEDLE PASS" $f && [ "$(sed -n 's/.*min_MemAvailable=\([0-9]*\)MiB.*/\1/p' $f)" -ge 400 ]; then
  tests/sealkv/ceiling.sh $C "sealkv2,sealkv2:262144"
elif grep -q "GUARD KILL" $f; then
  tests/sealkv/ceiling.sh $C "sealkv2,sealkv2:196608"
fi
echo "ceiling round2 done $(date)"
