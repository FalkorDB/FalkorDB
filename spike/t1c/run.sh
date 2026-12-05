#!/bin/zsh
# SPIKE T1c: three processes at once (each its own main build and query counter).
# 1) one cycle, 1% and 5%: A, C3f (T1b's fast C3) and C3p (C3f, then every list C3 added a link to
#    is RobustPruned to R), plus a fresh build over each live set (the bar).
# 2) 20 cycles of C3p, checkpoints at 10 and 20 (ef 10, 20, 50, 100).
# 3) 20 cycles of C3f, same checkpoints (C3 under the same settings and load).
# FALKORDB_VECTOR_DUP=1, FALKORDB_VECTOR_DEAD=1, FALKORDB_VECTOR_WALK=1.
W=/Users/dvirdukhan/Code/worktrees/FalkorDB/vector-engine-spike/FalkorDB
L=$W/spike/t1c
B=$W/target/release/build/graph/b2bfb9582714a2f6/out/graph-b2bfb9582714a2f6
cd $W/graph
export FALKORDB_VECTOR_DUP=1 FALKORDB_VECTOR_DEAD=1 FALKORDB_VECTOR_WALK=1
{ date; uptime; } > $L/run.env
T1_PHASE=one T1_ONE_ARMS=A,C3f,C3p $B delete_step_arms --ignored --nocapture > $L/one_cycle.out 2> $L/one_cycle.err & P1=$!
T1_PHASE=cycles T1_ARMS=C3p T1_CYCLES=20 T1_CHECK=10,20 $B delete_step_arms --ignored --nocapture > $L/cycles_c3p.out 2> $L/cycles_c3p.err & P2=$!
T1_PHASE=cycles T1_ARMS=C3f T1_CYCLES=20 T1_CHECK=10,20 $B delete_step_arms --ignored --nocapture > $L/cycles_c3f.out 2> $L/cycles_c3f.err & P3=$!
( while sleep 30; do uptime >> $L/load.log; done ) &
LP=$!
wait $P1 $P2 $P3
kill $LP
{ date; uptime; } >> $L/run.env
echo done > $L/done
