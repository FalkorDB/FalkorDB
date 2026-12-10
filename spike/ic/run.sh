#!/bin/zsh
# SPIKE IC (#4030): the fold/merge insert gap, split. Runs the `insert_cost` test (vector.rs):
# SIFT1M prefixes built by the CREATE INDEX path, the same 5,000 vectors inserted on one thread
# by W's insert at L_build 64 (and 100 on the largest), then merged into the largest with 1 and 4
# threads. Usage: run.sh <test binary> [tag]. Extra IC_* settings pass through the environment.
W=/Users/dvirdukhan/Code/worktrees/FalkorDB/vector-engine-spike/FalkorDB
L=$W/spike/ic
B=$1
T=${2:-ic}
mkdir -p $L/out
cd $W/graph
# The settings WC and PL ran the server with (the switches that reach an insert or a merge).
export FALKORDB_VECTOR_TOMB=1 FALKORDB_VECTOR_DUP=1 FALKORDB_VECTOR_DEAD=1 FALKORDB_VECTOR_WALK=1
export FALKORDB_VECTOR_GUARD=2 FALKORDB_VECTOR_W_LBUILD=64 FALKORDB_VECTOR_DELSTEP=C3f
export FALKORDB_VECTOR_WREWRITE=eager FALKORDB_VECTOR_GHOST=0 FALKORDB_VECTOR_P1_STAMPS=1 FALKORDB_VECTOR_P1_EARLY=0
{ date; uptime; shasum -a 256 $B; stat -f "%Sm" $B; } >> $L/out/$T.env
( while sleep 10; do echo "$(date +%H:%M:%S) $(uptime | sed 's/.*load/load/')" >> $L/out/$T.load; done ) &
LP=$!
( while sleep 5; do ps -o rss= -p $(pgrep -f "insert_cost" | head -1) 2>/dev/null | awk -v t="$(date +%H:%M:%S)" '{print t, $1}' >> $L/out/$T.rss; done ) &
RP=$!
$B insert_cost --ignored --nocapture --test-threads=1 > $L/out/$T.out 2> $L/out/$T.err
kill $LP $RP
{ date; uptime; } >> $L/out/$T.env
echo done > $L/out/$T.done
