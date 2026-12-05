#!/bin/zsh
# SPIKE D5 extra (not in the brief): the primary at M 4, where C3's lists fill and its prune runs,
# walk on (2 runs) and off (1 run). Ports 26576 and up.
W=/Users/dvirdukhan/Code/worktrees/FalkorDB/vector-engine-spike/FalkorDB
source $W/venv/bin/activate
L=$W/spike/d5/logs
cd $W
export FALKORDB_VECTOR_D4=1 FALKORDB_VECTOR_GUARD=1 FALKORDB_VECTOR_DUP=1
export HM=4 HF=12 HDELAY=10 HTHREADS=2 HDUP=0.4
export FALKORDB_VECTOR_DELSTEP=C3 FALKORDB_VECTOR_DEAD=2 FALKORDB_VECTOR_REPASS=1
p=26576
for i in 1 2; do
  FALKORDB_VECTOR_WALK=1 python spike/d5/history.py $((p++)) 20 0 > $L/hist.m4.primary.run$i.json 2> $L/hist.m4.primary.run$i.err
done
FALKORDB_VECTOR_WALK=0 python spike/d5/history.py $((p++)) 20 0 > $L/hist.m4.primary.walk0.json 2> $L/hist.m4.primary.walk0.err
echo done > $L/DONE3
