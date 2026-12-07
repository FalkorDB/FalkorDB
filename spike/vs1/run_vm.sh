#!/bin/bash
# VS1 on lab-vs1-arm: vector_store_reads at 200k, then 1M (as run.sh on the Mac). One process each.
B=$HOME/vs1/src/$(grep "Executable unittests src/lib.rs" ~/vs1/build.log | sed -E "s/.*\((.*)\).*/\1/")
O=~/vs1/out; mkdir -p $O
cd ~/vs1/src/graph
export FALKORDB_VECTOR_W_LBUILD=64 FALKORDB_VECTOR_TOMB=1 FALKORDB_VECTOR_DUP=1 FALKORDB_VECTOR_DEAD=1
export FALKORDB_VECTOR_WALK=1 FALKORDB_VECTOR_GUARD=2 FALKORDB_VECTOR_DELSTEP=C3f FALKORDB_VECTOR_GHOST=0
export FALKORDB_VECTOR_P1_STAMPS=1 FALKORDB_VECTOR_P1_EARLY=0
echo "binary $B" > $O/run.env
for N in 200000 1000000; do
  { date; uptime; } >> $O/run.env
  J1_BASE=$HOME/vs1/sift1m_base.bin VS1_MAIN=$N VS1_ROUNDS=5 VS1_EFS=10,40,100 VS1_SETS=20000 FALKORDB_G2_FLAT_N=$N \
    $B vector_store_reads --ignored --nocapture > $O/vs1_$N.out 2> $O/vs1_$N.err
done
{ date; uptime; } >> $O/run.env
echo done > $O/done
