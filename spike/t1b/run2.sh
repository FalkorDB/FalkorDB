#!/bin/zsh
# SPIKE T1b, second run (two processes at once): one cycle at 1% and 5% for A, B, C3u (T1's code),
# C3 (batched per node), C3f (per dead node, flat matrix, no hash maps or sorts); and the
# as-built main's curve at more ef points (for recall at equal distances). DUP=1, WALK/REPASS off.
W=/Users/dvirdukhan/Code/worktrees/FalkorDB/vector-engine-spike/FalkorDB
L=$W/spike/t1b
B=$W/target/release/build/graph/b2bfb9582714a2f6/out/graph-b2bfb9582714a2f6
cd $W/graph
export FALKORDB_VECTOR_DUP=1
{ date; uptime; } > $L/run2.env
T1_PHASE=one T1_ONE_ARMS=A,B,C3u,C3,C3f T1_NOBAR=1 $B delete_step_arms --ignored --nocapture > $L/one_cycle2.out 2> $L/one_cycle2.err & P1=$!
T1_PHASE=bar0 T1_BAR_EFS=10,12,14,16,20,30,50,60,80,100,120,150 $B delete_step_arms --ignored --nocapture > $L/bar0_curve.out 2> $L/bar0_curve.err & P2=$!
wait $P1 $P2
{ date; uptime; } >> $L/run2.env
echo done > $L/done2
