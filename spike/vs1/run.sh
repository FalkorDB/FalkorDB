#!/bin/zsh
# SPIKE VS1: the prototype vector store's reads against the attribute store's (changes 1 and 2)
# and the flat copy (never ours), one graph by the CREATE INDEX path over the first N SIFT
# vectors, ef 10/40/100, 5 interleaved rounds; then 20,000 SETs into each store with a snapshot
# held; then the prototype's memory, dense and one id in 4. N = 200k, then 1M. One process each.
# Usage: run.sh <test binary> [sizes]
W=/Users/dvirdukhan/Code/worktrees/FalkorDB/vector-engine-spike/FalkorDB
L=$W/spike/vs1
B=$1
cd $W/graph
export FALKORDB_VECTOR_W_LBUILD=64 FALKORDB_VECTOR_TOMB=1 FALKORDB_VECTOR_DUP=1 FALKORDB_VECTOR_DEAD=1
export FALKORDB_VECTOR_WALK=1 FALKORDB_VECTOR_GUARD=2 FALKORDB_VECTOR_DELSTEP=C3f FALKORDB_VECTOR_GHOST=0
export FALKORDB_VECTOR_P1_STAMPS=1 FALKORDB_VECTOR_P1_EARLY=0
for N in ${=2:-200000 1000000}; do
  { date; uptime; } >> $L/run.env
  ( while sleep 20; do uptime >> $L/load_$N.log; done ) &
  LP=$!
  VS1_MAIN=$N VS1_ROUNDS=5 VS1_EFS=10,40,100 VS1_SETS=20000 FALKORDB_G2_FLAT_N=$N \
    $B vector_store_reads --ignored --nocapture > $L/vs1_$N.out 2> $L/vs1_$N.err
  kill $LP
done
{ date; uptime; } >> $L/run.env
echo done > $L/done
