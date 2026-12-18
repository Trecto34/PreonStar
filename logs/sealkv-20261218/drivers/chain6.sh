#!/usr/bin/env bash
cd /home/server/q36/.worktrees/sealkv || exit 1
tests/sealkv/ceiling.sh ~/q36-runs/sealkv/ceiling "q4_0,q4_0:163840:490000 sealkv4,sealkv2:180224:528000 sealkv2,sealkv2:262144:742000"
echo "ceiling round3 done $(date)"
