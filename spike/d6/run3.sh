#!/bin/zsh
# SPIKE D6 control (not in the brief): is the M 4 cell's class (c) the one-hop pass rule? Same as run.sh's
# M 4 cell but two hops with re-pass (D5's primary, now with GUARD=2). One run, port 26590.
W=/Users/dvirdukhan/Code/worktrees/FalkorDB/vector-engine-spike/FalkorDB
source $W/venv/bin/activate
L=$W/spike/d6/logs
cd $W
export FALKORDB_VECTOR_D4=1 FALKORDB_VECTOR_GUARD=2 FALKORDB_VECTOR_DUP=1 FALKORDB_VECTOR_WALK=1
export FALKORDB_VECTOR_DEAD=2 FALKORDB_VECTOR_REPASS=1 FALKORDB_VECTOR_DELSTEP=C3
export HF=12 HDELAY=10 HTHREADS=2
HM=4 HDUP=0.4 python spike/d6/history.py 26590 20 0 > $L/hist.ctl.m4.2hop.json 2> $L/hist.ctl.m4.2hop.err
echo done > $L/DONE3
