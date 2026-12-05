#!/bin/zsh
# SPIKE D5 controls (not in the brief): which switch does the work. The primary with the walk off
# (2 runs); D4's setting with the walk off, re-pass on (1 run); D4's setting with the walk on,
# re-pass off (1 run). Same history settings as run.sh, ports 26572 and up.
W=/Users/dvirdukhan/Code/worktrees/FalkorDB/vector-engine-spike/FalkorDB
source $W/venv/bin/activate
L=$W/spike/d5/logs
cd $W
export FALKORDB_VECTOR_D4=1 FALKORDB_VECTOR_GUARD=1 FALKORDB_VECTOR_DUP=1
export HM=32 HF=12 HDELAY=10 HTHREADS=2 HDUP=0.4
p=26572
for i in 1 2; do
  FALKORDB_VECTOR_WALK=0 FALKORDB_VECTOR_DELSTEP=C3 FALKORDB_VECTOR_DEAD=2 FALKORDB_VECTOR_REPASS=1 \
    python spike/d5/history.py $((p++)) 20 0 > $L/hist.ctl.primary.walk0.run$i.json 2> $L/hist.ctl.primary.walk0.run$i.err
done
FALKORDB_VECTOR_WALK=0 FALKORDB_VECTOR_DELSTEP=A FALKORDB_VECTOR_DEAD=2 FALKORDB_VECTOR_REPASS=1 \
  python spike/d5/history.py $((p++)) 20 0 > $L/hist.ctl.d4set.walk0.json 2> $L/hist.ctl.d4set.walk0.err
FALKORDB_VECTOR_WALK=1 FALKORDB_VECTOR_DELSTEP=A FALKORDB_VECTOR_DEAD=2 FALKORDB_VECTOR_REPASS=0 \
  python spike/d5/history.py $((p++)) 20 0 > $L/hist.ctl.d4set.repass0.json 2> $L/hist.ctl.d4set.repass0.err
echo done > $L/DONE2
