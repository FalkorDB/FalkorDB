#!/bin/bash
# VS2 on lab-vs2-arm: as run.sh on the Mac. vector_store2_reads at 200k then 1M (the decision),
# then vector_store2_memory at 200k and 1M. One process each; load averages every 20 s.
B=$HOME/vs2/src/$(grep "Executable unittests src/lib.rs" ~/vs2/build.log | sed -E "s/.*\((.*)\).*/\1/")
O=~/vs2/out; mkdir -p $O
cd ~/vs2/src/graph
export FALKORDB_VECTOR_W_LBUILD=64 FALKORDB_VECTOR_TOMB=1 FALKORDB_VECTOR_DUP=1 FALKORDB_VECTOR_DEAD=1
export FALKORDB_VECTOR_WALK=1 FALKORDB_VECTOR_GUARD=2 FALKORDB_VECTOR_DELSTEP=C3f FALKORDB_VECTOR_GHOST=0
export FALKORDB_VECTOR_P1_STAMPS=1 FALKORDB_VECTOR_P1_EARLY=0
echo "binary $B $(stat -c %y $B)" > $O/run.env
for T in vector_store2_reads vector_store2_memory; do
  for N in 200000 1000000; do
    { date; uptime; } >> $O/run.env
    ( while sleep 20; do uptime >> $O/load_${T}_$N.log; done ) &
    LP=$!
    J1_BASE=$HOME/vs2/sift1m_base.bin VS2_MAIN=$N VS2_MEM_N=$N VS2_ROUNDS=5 VS2_EFS=10,40,100 VS2_SETS=20000 \
      FALKORDB_G2_FLAT_N=$N $B $T --ignored --nocapture > $O/${T}_$N.out 2> $O/${T}_$N.err
    echo "exit $? $T $N" >> $O/run.env
    kill $LP
  done
done
{ date; uptime; } >> $O/run.env
echo done > $O/done
