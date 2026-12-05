#!/bin/zsh
# SPIKE D7: D6's history cell at M 8 and M 16 (5 runs each) and M 32 (2 more runs; D6 has 3). M 4 reuses
# D6's 5 runs. Settings as D6: DUP=1 GUARD=2 WALK=1 DEAD=1 DELSTEP=C3, re-pass off, D4's check on,
# HDUP=0.4 HF=12 HDELAY=10 HTHREADS=2, 20 s per run, ports 26600 and up.
W=/Users/dvirdukhan/Code/worktrees/FalkorDB/vector-engine-spike/FalkorDB
source $W/venv/bin/activate
L=$W/spike/d7/logs
cd $W
export FALKORDB_VECTOR_D4=1 FALKORDB_VECTOR_GUARD=2 FALKORDB_VECTOR_DUP=1 FALKORDB_VECTOR_WALK=1
export FALKORDB_VECTOR_DEAD=1 FALKORDB_VECTOR_REPASS=0 FALKORDB_VECTOR_DELSTEP=C3
export HF=12 HDELAY=10 HTHREADS=2
{ date; uptime; } > $L/hist.env
p=26600
for i in 1 2 3 4 5; do
  HM=8 HDUP=0.4 python spike/d7/history.py $((p++)) 20 0 > $L/hist.m8.run$i.json 2> $L/hist.m8.run$i.err
  uptime >> $L/hist.env
done
for i in 1 2 3 4 5; do
  HM=16 HDUP=0.4 python spike/d7/history.py $((p++)) 20 0 > $L/hist.m16.run$i.json 2> $L/hist.m16.run$i.err
  uptime >> $L/hist.env
done
for i in 4 5; do
  HM=32 HDUP=0.4 python spike/d7/history.py $((p++)) 20 0 > $L/hist.m32.run$i.json 2> $L/hist.m32.run$i.err
  uptime >> $L/hist.env
done
{ date; uptime; } >> $L/hist.env
echo done > $L/HIST_DONE
