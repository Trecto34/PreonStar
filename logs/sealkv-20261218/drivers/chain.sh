#!/usr/bin/env bash
cd /home/server/q36/.worktrees/sealkv || exit 1


tests/sealkv/quality_gate.sh ~/q36-runs/sealkv/quality
echo "quality done $(date)"
PHASE=short tests/sealkv/speed_gate.sh ~/q36-runs/sealkv/speed
echo "speed short done $(date)"
