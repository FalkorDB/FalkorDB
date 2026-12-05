#!/bin/zsh
# SPIKE D4, second series (build with the delete step's PREV dump): one more DUP=1 run to follow a
# node, and four more DUP=2 runs to try to catch a run like D3's run 3.
W=/Users/dvirdukhan/Code/worktrees/FalkorDB/vector-engine-d2/FalkorDB
source /Users/dvirdukhan/Code/worktrees/FalkorDB/vector-engine-spike/FalkorDB/venv/bin/activate
L=$W/spike/d4/logs
cd $W
export FALKORDB_VECTOR_D4=1 FALKORDB_VECTOR_GUARD=1
export HM=32 FALKORDB_VECTOR_DEAD=2 HF=12 HDELAY=10 HTHREADS=2
uptime > $L/uptime2.start
p=26540
FALKORDB_VECTOR_DUP=1 HDUP=0.4 python spike/d4/history.py $((p++)) 20 0 > $L/hist.dup1.run3.json 2> $L/hist.dup1.run3.err
for i in 4 5 6 7; do
  FALKORDB_VECTOR_DUP=2 HDUP=0.4 python spike/d4/history.py $((p++)) 20 0 > $L/hist.dup2.run$i.json 2> $L/hist.dup2.run$i.err
done
uptime > $L/uptime2.end
echo done > $L/DONE2
