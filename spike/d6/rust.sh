#!/bin/zsh
# SPIKE D6: the Rust index::falkordb tests at D6's setting (GUARD=2, WALK=1, DUP=1, one hop, C3), plus
# duplicates_stay_reachable and the churn test with W3B_DUP=40 with output. Usage: rust.sh <test binary>.
W=/Users/dvirdukhan/Code/worktrees/FalkorDB/vector-engine-spike/FalkorDB
L=$W/spike/d6/logs
B=$1
cd $W/graph
export FALKORDB_VECTOR_GUARD=2 FALKORDB_VECTOR_WALK=1 FALKORDB_VECTOR_DUP=1 FALKORDB_VECTOR_DEAD=1
export FALKORDB_VECTOR_REPASS=0 FALKORDB_VECTOR_DELSTEP=C3
$B index::falkordb --test-threads 4 > $L/rust.index_falkordb.txt 2>&1
W3B_DUP=40 $B churn_keeps_every_live_node_reachable --nocapture > $L/rust.churn_dup40.txt 2>&1
$B duplicates_stay_reachable --nocapture > $L/rust.duplicates.txt 2>&1
echo done > $L/rust.done
