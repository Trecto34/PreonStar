#!/usr/bin/env bash
cd /home/server/q36/.worktrees/sealkv || exit 1
PHASE=short tests/sealkv/speed_gate.sh ~/q36-runs/sealkv/speed
echo "speed short done $(date)"
PHASE=131k tests/sealkv/speed_gate.sh ~/q36-runs/sealkv/speed
echo "speed 131k done $(date)"
