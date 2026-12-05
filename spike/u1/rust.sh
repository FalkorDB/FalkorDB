#!/bin/zsh
# SPIKE U1: the Rust checks at U1's setting (GUARD=2, DUP=1, one hop, TOMB=1, WALK=1, DELSTEP=C3f, W_LBUILD=64).
# Usage: rust.sh <test binary> <tag> [extra env assignments for the eager runs, e.g. FALKORDB_VECTOR_U1_BUG=1]
W=/Users/dvirdukhan/Code/worktrees/FalkorDB/vector-engine-spike/FalkorDB
L=$W/spike/u1/logs
B=$1; T=$2; shift 2
cd $W/graph
export FALKORDB_VECTOR_GUARD=2 FALKORDB_VECTOR_WALK=1 FALKORDB_VECTOR_DUP=1 FALKORDB_VECTOR_DEAD=1
export FALKORDB_VECTOR_REPASS=0 FALKORDB_VECTOR_DELSTEP=C3f FALKORDB_VECTOR_TOMB=1 FALKORDB_VECTOR_W_LBUILD=64
C=index::falkordb::vector::tests::churn_keeps_every_live_node_reachable
R=index::falkordb::vector::tests::reissue_and_update_across_graphs
env "$@" $B $C --exact --nocapture > $L/rust.$T.churn_unique.txt 2>&1
env "$@" W3B_DUP=40 $B $C --exact --nocapture > $L/rust.$T.churn_dup40.txt 2>&1
for mode in overwrite:1 overwrite:0 eager:0; do
  m=${mode%%:*}; g=${mode##*:}
  env "$@" FALKORDB_VECTOR_WREWRITE=$m FALKORDB_VECTOR_GHOST=$g $B $R --exact --nocapture > $L/rust.$T.reissue.$m.ghost$g.txt 2>&1
done
echo done > $L/rust.$T.done
