#!/bin/zsh
# SPIKE D2: W4's history base cell (two hops) and its HDUP=0.4 cell, per (DUP, GUARD).
cd /Users/dvirdukhan/Code/worktrees/FalkorDB/vector-engine-d2/FalkorDB
source /Users/dvirdukhan/Code/worktrees/FalkorDB/vector-engine-spike/FalkorDB/venv/bin/activate
O=spike/d2/logs
export HM=32 FALKORDB_VECTOR_DEAD=2 HF=12 HDELAY=10 HTHREADS=2
uptime > $O/hist.uptime
p=26480
for cell in "0 1" "0 2" "1 1" "1 2" "3 1"; do
  set -- ${=cell}
  FALKORDB_VECTOR_DUP=$1 FALKORDB_VECTOR_GUARD=$2 python spike/w4/history.py $((p++)) 20 0 > $O/hist.base.dup$1.g$2.json 2> $O/hist.base.dup$1.g$2.err
  HDUP=0.4 FALKORDB_VECTOR_DUP=$1 FALKORDB_VECTOR_GUARD=$2 python spike/w4/history.py $((p++)) 20 0 > $O/hist.dupdata.dup$1.g$2.json 2> $O/hist.dupdata.dup$1.g$2.err
done
uptime >> $O/hist.uptime
echo done > $O/hist.DONE
