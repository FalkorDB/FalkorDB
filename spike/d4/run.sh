#!/bin/zsh
# SPIKE D4: where do copies get lost in the duplicate history check? D3's settings with the
# findability check on (FALKORDB_VECTOR_D4=1); module stderr (D4 lines) lands in each .err file.
W=/Users/dvirdukhan/Code/worktrees/FalkorDB/vector-engine-d2/FalkorDB
source /Users/dvirdukhan/Code/worktrees/FalkorDB/vector-engine-spike/FalkorDB/venv/bin/activate
L=$W/spike/d4/logs
cd $W
export FALKORDB_VECTOR_D4=1 FALKORDB_VECTOR_GUARD=1
export HM=32 FALKORDB_VECTOR_DEAD=2 HF=12 HDELAY=10 HTHREADS=2
uptime > $L/uptime.start
p=26530
# 1. planted loss: bug 3 (the merge's delete step skips the repair and the guard), unique data
FALKORDB_VECTOR_DUP=2 python spike/d4/history.py $((p++)) 20 3 > $L/hist.bug3.json 2> $L/hist.bug3.err
# 2. DUP=1, HDUP=0.4, 2 runs
for i in 1 2; do
  FALKORDB_VECTOR_DUP=1 HDUP=0.4 python spike/d4/history.py $((p++)) 20 0 > $L/hist.dup1.run$i.json 2> $L/hist.dup1.run$i.err
done
# 3. DUP=2, HDUP=0.4, 3 runs
for i in 1 2 3; do
  FALKORDB_VECTOR_DUP=2 HDUP=0.4 python spike/d4/history.py $((p++)) 20 0 > $L/hist.dup2.run$i.json 2> $L/hist.dup2.run$i.err
done
# 4. unique base cell, DUP=1
FALKORDB_VECTOR_DUP=1 python spike/d4/history.py $((p++)) 20 0 > $L/hist.base.dup1.json 2> $L/hist.base.dup1.err
uptime > $L/uptime.end
echo done > $L/DONE
