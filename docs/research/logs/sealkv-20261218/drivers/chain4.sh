#!/usr/bin/env bash
cd /home/server/q36/.worktrees/sealkv || exit 1
PHASE=131k tests/sealkv/speed_gate.sh ~/q36-runs/sealkv/speed
echo "speed 131k done $(date)"
tests/sealkv/ceiling.sh ~/q36-runs/sealkv/ceiling "q4_0,q4_0:136000 sealkv4,sealkv2:163840 sealkv2,sealkv2:229376"
echo "ceiling round1 done $(date)"
