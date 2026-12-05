#!/bin/zsh
# SPIKE D5: the Rust vector tests with the walk on, at one copy per list (DUP=1) and the primary
# setting (C3, two hops, re-pass); then the walk's cost at 200k in T1's delete_step_arms
# (one cycle, 5% deleted, arms A and C3, no bar).
W=/Users/dvirdukhan/Code/worktrees/FalkorDB/vector-engine-spike/FalkorDB
L=$W/spike/d5/logs
B=$(ls -t $W/target/release/build/graph/*/out/graph-* | command grep -v '\.d$' | head -1)
cd $W/graph
export FALKORDB_VECTOR_DUP=1 FALKORDB_VECTOR_WALK=1 FALKORDB_VECTOR_DELSTEP=C3 FALKORDB_VECTOR_DEAD=2 FALKORDB_VECTOR_REPASS=1
$B index::falkordb::vector::tests --test-threads 4 > $L/rust.vector_tests.txt 2>&1
W3B_DUP=40 $B churn_keeps_every_live_node_reachable --nocapture > $L/rust.churn_dup40.txt 2>&1
$B duplicates_stay_reachable --nocapture > $L/rust.duplicates.txt 2>&1
FALKORDB_VECTOR_WALK=0 $B duplicates_stay_reachable --nocapture > $L/rust.duplicates.walk0.txt 2>&1
FALKORDB_VECTOR_WALK=0 W3B_DUP=40 $B churn_keeps_every_live_node_reachable --nocapture > $L/rust.churn_dup40.walk0.txt 2>&1
uptime > $L/t1.uptime.start
T1_PHASE=one T1_PCTS=5 T1_ONE_ARMS=A,C3 T1_NOBAR=1 $B delete_step_arms --ignored --nocapture > $L/t1.walk.jsonl 2> $L/t1.walk.err
uptime > $L/t1.uptime.end
echo done > $L/rust.done
