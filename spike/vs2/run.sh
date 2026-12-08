#!/bin/zsh
# SPIKE VS2: the pointer-leaf vector store. vector_store2_memory (memory by spread, deletes and id
# reuse under MVCC, memory returns), then vector_store2_reads (A, VS2, VS1, flat; VS2 at 1 in 4
# and 1 in 100; ef 10/40/100, 5 rounds rotated; SETs with a snapshot held). One process each,
# load averages every 20 s. Usage: run.sh <test binary> [sizes] [tests]
W=/Users/dvirdukhan/Code/worktrees/FalkorDB/vector-engine-spike/FalkorDB
L=$W/spike/vs2
B=$1
cd $W/graph
export FALKORDB_VECTOR_W_LBUILD=64 FALKORDB_VECTOR_TOMB=1 FALKORDB_VECTOR_DUP=1 FALKORDB_VECTOR_DEAD=1
export FALKORDB_VECTOR_WALK=1 FALKORDB_VECTOR_GUARD=2 FALKORDB_VECTOR_DELSTEP=C3f FALKORDB_VECTOR_GHOST=0
export FALKORDB_VECTOR_P1_STAMPS=1 FALKORDB_VECTOR_P1_EARLY=0
echo "binary $B $(ls -l $B | awk '{print $6,$7,$8}') $(cd $W && git rev-parse --short HEAD) + working tree" >> $L/run.env
for N in ${=2:-200000}; do
  for T in ${=3:-vector_store2_memory vector_store2_reads}; do
    { date; uptime; } >> $L/run.env
    ( while sleep 20; do uptime >> $L/load_${T}_$N.log; done ) &
    LP=$!
    VS2_MAIN=$N VS2_MEM_N=$N VS2_ROUNDS=5 VS2_EFS=10,40,100 VS2_SETS=20000 FALKORDB_G2_FLAT_N=$N \
      $B $T --ignored --nocapture > $L/${T}_$N.out 2> $L/${T}_$N.err
    echo "exit $? $T $N" >> $L/run.env
    kill $LP
  done
done
{ date; uptime; } >> $L/run.env
