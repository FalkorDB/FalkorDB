#!/bin/zsh
# SPIKE VL1: packed_rows_reads (A records, A1 records with a count, V packed blocks, A0 Rust CSR;
# ef 10/40/100, 5 rounds rotated; memory dense and spread) then packed_rows_writes (the merge's
# and W's real edits replayed into A and V, 5 rounds). Mac: correctness at 200k.
# Usage: run.sh <test binary> [sizes]
W=/Users/dvirdukhan/Code/worktrees/FalkorDB/vector-engine-spike/FalkorDB
L=$W/spike/vl1
B=$1
cd $W/graph
export FALKORDB_VECTOR_W_LBUILD=64 FALKORDB_VECTOR_TOMB=1 FALKORDB_VECTOR_DUP=1 FALKORDB_VECTOR_DEAD=1
export FALKORDB_VECTOR_WALK=1 FALKORDB_VECTOR_GUARD=2 FALKORDB_VECTOR_DELSTEP=C3f FALKORDB_VECTOR_GHOST=0
export FALKORDB_VECTOR_P1_STAMPS=1 FALKORDB_VECTOR_P1_EARLY=0
echo "binary $B $(ls -l $B | awk '{print $6,$7,$8}') $(cd $W && git rev-parse --short HEAD) + working tree" >> $L/run.env
for N in ${=2:-200000}; do
  for T in packed_rows_reads packed_rows_writes; do
    { date; uptime; } >> $L/run.env
    VL1_MAIN=$N VL1_ROUNDS=5 VL1_WROUNDS=5 VL1_EFS=10,40,100 \
      $B $T --ignored --nocapture > $L/${T}_$N.out 2> $L/${T}_$N.err
    echo "exit $? $T $N" >> $L/run.env
  done
done
{ date; uptime; } >> $L/run.env
