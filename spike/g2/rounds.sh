#!/bin/bash
# G2 main A/B: 3 interleaved rounds; each engine: a warm pass (10k queries at ef 40, untimed: the Mac
# compresses idle servers' memory), then 10k-query cells. Usage: rounds.sh <first round> <last round>
cd /Users/dvirdukhan/Code/worktrees/FalkorDB/vector-engine-spike/FalkorDB
PY="venv/bin/python -I spike/g2/g2.py"
for r in $(seq $1 $2); do
  if [ $((r % 2)) -eq 1 ]; then order="ours today"; else order="today ours"; fi
  for e in $order; do
    $PY loop $e 40 10000
    if [ $e = ours ]; then efs="20 30 40"; else efs="30 40 50"; fi
    for ef in $efs; do $PY lat $e $ef 10000 r$r; done
  done
done
