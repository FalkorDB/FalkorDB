#!/bin/zsh
# VL1 writes again after V's header rewrite stopped allocating per edit: packed_rows_writes only,
# as run.sh, into packed_rows_writes_<N>_r2.*. Usage: run_writes.sh <test binary> [sizes]
W=/Users/dvirdukhan/Code/worktrees/FalkorDB/vector-engine-spike/FalkorDB
L=$W/spike/vl1
B=$1
cd $W/graph
export FALKORDB_VECTOR_W_LBUILD=64 FALKORDB_VECTOR_TOMB=1 FALKORDB_VECTOR_DUP=1 FALKORDB_VECTOR_DEAD=1
export FALKORDB_VECTOR_WALK=1 FALKORDB_VECTOR_GUARD=2 FALKORDB_VECTOR_DELSTEP=C3f FALKORDB_VECTOR_GHOST=0
export FALKORDB_VECTOR_P1_STAMPS=1 FALKORDB_VECTOR_P1_EARLY=0
echo "binary $B $(ls -l $B | awk '{print $6,$7,$8}') $(cd $W && git rev-parse --short HEAD) + working tree (writes r2)" >> $L/run.env
for N in ${=2:-200000 1000000}; do
  T=packed_rows_writes
  { date; uptime; } >> $L/run.env
  VL1_MAIN=$N VL1_ROUNDS=5 VL1_WROUNDS=5 VL1_EFS=10,40,100 \
    $B $T --ignored --nocapture > $L/${T}_${N}_r2.out 2> $L/${T}_${N}_r2.err
  echo "exit $? $T $N r2" >> $L/run.env
done
{ date; uptime; } >> $L/run.env
echo done > $L/done_r2
