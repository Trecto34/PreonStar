#!/usr/bin/env bash
while pgrep -f chain2.sh >/dev/null; do sleep 30; done
cd /home/server/q36/.worktrees/sealkv || exit 1
tests/sealkv/ceiling.sh ~/q36-runs/sealkv/ceiling "q4_0,q4_0:136000 sealkv4,sealkv2:163840 sealkv2,sealkv2:229376"
echo "ceiling round1 done $(date)"
