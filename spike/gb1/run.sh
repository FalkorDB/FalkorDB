#!/bin/zsh
# SPIKE GB1 Q1: the search's link reads from record blocks (A), a GraphBLAS matrix through its row
# iterator (B), the matrix's own arrays (C) and a plain Rust CSR (A0), the same links (each record
# sorted), one graph by the CREATE INDEX path over the first N SIFT vectors, ef 10/40/100,
# 5 interleaved rounds, order rotated. Mac: correctness at 200k. Usage: run.sh <test binary> [sizes]
W=/Users/dvirdukhan/Code/worktrees/FalkorDB/vector-engine-spike/FalkorDB
L=$W/spike/gb1
B=$1
cd $W/graph
export FALKORDB_VECTOR_W_LBUILD=64 FALKORDB_VECTOR_TOMB=1 FALKORDB_VECTOR_DUP=1 FALKORDB_VECTOR_DEAD=1
export FALKORDB_VECTOR_WALK=1 FALKORDB_VECTOR_GUARD=2 FALKORDB_VECTOR_DELSTEP=C3f FALKORDB_VECTOR_GHOST=0
export FALKORDB_VECTOR_P1_STAMPS=1 FALKORDB_VECTOR_P1_EARLY=0
echo "binary $B $(ls -l $B | awk '{print $6,$7,$8}') $(cd $W && git rev-parse --short HEAD)" >> $L/run.env
for N in ${=2:-200000}; do
  { date; uptime; } >> $L/run.env
  ( while sleep 20; do uptime >> $L/load_$N.log; done ) &
  LP=$!
  GB1_MAIN=$N GB1_ROUNDS=5 GB1_EFS=10,40,100 \
    $B graphblas_link_reads --ignored --nocapture > $L/gb1_$N.out 2> $L/gb1_$N.err
  echo "exit $? $N" >> $L/run.env
  kill $LP
done
{ date; uptime; } >> $L/run.env
