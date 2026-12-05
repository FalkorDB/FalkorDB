#!/bin/zsh
# SPIKE T1b: three processes at once (each its own main build and query counter).
# 1) one cycle, 1% and 5%: A, B (the floor), C3u (T1's unbatched C3), C3 and C3/64 (batched).
# 2) 40 cycles of C3 (prune above the width, 71), with the as-built main's curve (bar0).
# 3) 40 cycles of C3/64 (prune above R), then a fresh build over the cycle-40 live set (bar_end).
# FALKORDB_VECTOR_DUP=1 (the design's current setting); WALK and REPASS at their defaults (off).
W=/Users/dvirdukhan/Code/worktrees/FalkorDB/vector-engine-spike/FalkorDB
L=$W/spike/t1b
B=$W/target/release/build/graph/b2bfb9582714a2f6/out/graph-b2bfb9582714a2f6
cd $W/graph
export FALKORDB_VECTOR_DUP=1
{ date; uptime; } > $L/run.env
T1_PHASE=one T1_ONE_ARMS=A,B,C3u,C3,C3/64 T1_NOBAR=1 $B delete_step_arms --ignored --nocapture > $L/one_cycle.out 2> $L/one_cycle.err & P1=$!
T1_PHASE=cycles T1_ARMS=C3 T1_CYCLES=40 T1_CHECK=10,20,40 T1_BAR0=1 $B delete_step_arms --ignored --nocapture > $L/cycles_c3.out 2> $L/cycles_c3.err & P2=$!
T1_PHASE=cycles T1_ARMS=C3/64 T1_CYCLES=40 T1_CHECK=10,20,40 T1_BAR_END=1 $B delete_step_arms --ignored --nocapture > $L/cycles_c3r.out 2> $L/cycles_c3r.err & P3=$!
( while sleep 30; do uptime >> $L/load.log; done ) &
LP=$!
wait $P1 $P2 $P3
kill $LP
{ date; uptime; } >> $L/run.env
echo done > $L/done
