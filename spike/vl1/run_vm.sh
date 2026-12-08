#!/bin/bash
# VL1 on lab-vl1-arm: packed_rows_reads then packed_rows_writes, at 200k then 1M (as run.sh on the
# Mac). One process each; load averages every 20 s.
B=$HOME/vl1/src/$(grep "Executable unittests src/lib.rs" ~/vl1/build.log | sed -E "s/.*\((.*)\).*/\1/")
O=~/vl1/out; mkdir -p $O
cd ~/vl1/src/graph
export FALKORDB_VECTOR_W_LBUILD=64 FALKORDB_VECTOR_TOMB=1 FALKORDB_VECTOR_DUP=1 FALKORDB_VECTOR_DEAD=1
export FALKORDB_VECTOR_WALK=1 FALKORDB_VECTOR_GUARD=2 FALKORDB_VECTOR_DELSTEP=C3f FALKORDB_VECTOR_GHOST=0
export FALKORDB_VECTOR_P1_STAMPS=1 FALKORDB_VECTOR_P1_EARLY=0
echo "binary $B $(stat -c %y $B)" > $O/run.env
for N in 200000 1000000; do
  for T in packed_rows_reads packed_rows_writes; do
    { date; uptime; } >> $O/run.env
    ( while sleep 20; do uptime >> $O/load_${T}_$N.log; done ) &
    LP=$!
    J1_BASE=$HOME/vl1/sift1m_base.bin VL1_MAIN=$N VL1_ROUNDS=5 VL1_WROUNDS=5 VL1_EFS=10,40,100 \
      $B $T --ignored --nocapture > $O/${T}_$N.out 2> $O/${T}_$N.err
    echo "exit $? $T $N" >> $O/run.env
    kill $LP
  done
done
{ date; uptime; } >> $O/run.env
echo done > $O/done
