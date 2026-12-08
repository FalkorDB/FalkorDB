#!/bin/bash
# GB1 Q1 on lab-gb1-arm: graphblas_link_reads at 200k, then 1M (as run.sh on the Mac). One process
# each; load averages every 20 s.
B=$HOME/gb1/src/$(grep "Executable unittests src/lib.rs" ~/gb1/build.log | sed -E "s/.*\((.*)\).*/\1/")
O=~/gb1/out; mkdir -p $O
cd ~/gb1/src/graph
export FALKORDB_VECTOR_W_LBUILD=64 FALKORDB_VECTOR_TOMB=1 FALKORDB_VECTOR_DUP=1 FALKORDB_VECTOR_DEAD=1
export FALKORDB_VECTOR_WALK=1 FALKORDB_VECTOR_GUARD=2 FALKORDB_VECTOR_DELSTEP=C3f FALKORDB_VECTOR_GHOST=0
export FALKORDB_VECTOR_P1_STAMPS=1 FALKORDB_VECTOR_P1_EARLY=0
echo "binary $B $(stat -c %y $B)" > $O/run.env
for N in 200000 1000000; do
  { date; uptime; } >> $O/run.env
  ( while sleep 20; do uptime >> $O/load_$N.log; done ) &
  LP=$!
  J1_BASE=$HOME/gb1/sift1m_base.bin GB1_MAIN=$N GB1_ROUNDS=5 GB1_EFS=10,40,100 \
    $B graphblas_link_reads --ignored --nocapture > $O/gb1_$N.out 2> $O/gb1_$N.err
  echo "exit $? $N" >> $O/run.env
  kill $LP
done
{ date; uptime; } >> $O/run.env
echo done > $O/done
