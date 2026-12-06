#!/bin/zsh
# SPIKE MR: the merge's insert rounds, as built (frac 0) and capped at 2% of main' (frac 0.02).
# One process per shape: 100k into 100k (20 frozen graphs of 5,000) and 25k into 100k (5 frozen
# graphs). M 32, efC 200, alpha 1.1, W's L_build = R = 64, no deletes. Usage: run.sh <binary>
W=/Users/dvirdukhan/Code/worktrees/FalkorDB/vector-engine-spike/FalkorDB
L=$W/spike/mr
B=$1
cd $W/graph
# MW's settings that reach the merge, the build or a query (spike/mw/mw.py); F is the test's.
export FALKORDB_VECTOR_W_LBUILD=64 FALKORDB_VECTOR_TOMB=1 FALKORDB_VECTOR_DUP=1 FALKORDB_VECTOR_DEAD=1
export FALKORDB_VECTOR_WALK=1 FALKORDB_VECTOR_GUARD=2 FALKORDB_VECTOR_DELSTEP=C3f FALKORDB_VECTOR_GHOST=0
export FALKORDB_VECTOR_P1_STAMPS=1 FALKORDB_VECTOR_P1_EARLY=0
{ date; uptime; } > $L/run.env
( while sleep 20; do uptime >> $L/load.log; done ) &
LP=$!
MR_NEW=100000 MR_THREADS=4,1 $B merge_rounds --ignored --nocapture > $L/new100k.out 2> $L/new100k.err
{ date; uptime; } >> $L/run.env
MR_NEW=25000 MR_THREADS=4,1 $B merge_rounds --ignored --nocapture > $L/new25k.out 2> $L/new25k.err
kill $LP
{ date; uptime; } >> $L/run.env
echo done > $L/done
