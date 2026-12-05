#!/bin/zsh
# SPIKE D7: T3's reads_with_pending_deletes with M as a parameter (T3_M), one hop only, cells random 1% and
# 5%, clustered 1% and 5%; the 0% curve at ef 10, 40, 100. D6's settings in the environment. One process per M.
# Usage: t3m.sh <test binary>
W=/Users/dvirdukhan/Code/worktrees/FalkorDB/vector-engine-spike/FalkorDB
L=$W/spike/d7/logs
B=$1
cd $W/graph
export FALKORDB_VECTOR_GUARD=2 FALKORDB_VECTOR_DUP=1 FALKORDB_VECTOR_WALK=1 FALKORDB_VECTOR_DEAD=1
export FALKORDB_VECTOR_REPASS=0 FALKORDB_VECTOR_DELSTEP=C3
export T3_MODES=1 T3_CELLS=r10,r50,c10,c50 T3_FINE=10,40,100 T3_EFS=10,40,100
{ date; uptime; } > $L/t3m.env
for m in 8 16 32; do
  T3_M=$m $B reads_with_pending_deletes --ignored --nocapture > $L/t3.m$m.out 2> $L/t3.m$m.err
  { date; uptime; } >> $L/t3m.env
done
echo done > $L/T3_DONE
