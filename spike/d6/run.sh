#!/bin/zsh
# SPIKE D6: D2's writer guard (GUARD=2) and D5's merge walk (WALK=1) together, one hop (DEAD=1), one copy
# of a vector per list (DUP=1), C3 delete step, re-pass off, D4's check on. D4's history settings, 20 s per
# run, ports 26580 and up. Module stderr (D4 lines) lands in each .err file.
W=/Users/dvirdukhan/Code/worktrees/FalkorDB/vector-engine-spike/FalkorDB
source $W/venv/bin/activate
L=$W/spike/d6/logs
cd $W
export FALKORDB_VECTOR_D4=1 FALKORDB_VECTOR_GUARD=2 FALKORDB_VECTOR_DUP=1 FALKORDB_VECTOR_WALK=1
export FALKORDB_VECTOR_DEAD=1 FALKORDB_VECTOR_REPASS=0 FALKORDB_VECTOR_DELSTEP=C3
export HF=12 HDELAY=10 HTHREADS=2
uptime > $L/uptime.start
p=26580
for i in 1 2 3 4 5; do
  HM=4 HDUP=0.4 python spike/d6/history.py $((p++)) 20 0 > $L/hist.m4.run$i.json 2> $L/hist.m4.run$i.err
done
for i in 1 2 3; do
  HM=32 HDUP=0.4 python spike/d6/history.py $((p++)) 20 0 > $L/hist.m32.run$i.json 2> $L/hist.m32.run$i.err
done
HM=4 python spike/d6/history.py $((p++)) 20 0 > $L/hist.m4.unique.json 2> $L/hist.m4.unique.err
uptime > $L/uptime.end
echo done > $L/DONE
