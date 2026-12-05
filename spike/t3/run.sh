#!/bin/zsh
# SPIKE T3: reads with deletes waiting for the merge (no merge). One process: 200k SIFT main built
# once; cells random 0.5/1/2/5% and clustered 1/5%; modes one hop, two hops (REPASS=1 set by the
# test), no limit (DEAD 255). DUP=1 (the design's current setting).
W=/Users/dvirdukhan/Code/worktrees/FalkorDB/vector-engine-spike/FalkorDB
L=$W/spike/t3
B=$W/target/release/build/graph/b2bfb9582714a2f6/out/graph-b2bfb9582714a2f6
cd $W/graph
export FALKORDB_VECTOR_DUP=1
{ date; uptime; } > $L/run.env
( while sleep 20; do uptime >> $L/load.log; done ) &
LP=$!
$B reads_with_pending_deletes --ignored --nocapture > $L/t3.out 2> $L/t3.err
kill $LP
{ date; uptime; } >> $L/run.env
echo done > $L/done
