#!/bin/zsh
# SPIKE J1: today's per-graph KNN (A) against one joint search over every graph (B), the joint
# search after a greedy descent per graph (C) and per-graph searches with a shared cutoff (D), on
# the backlog state (main 200k SIFT + 16 or 48 frozen graphs of 4,000, W empty), workloads random
# and topics; R = a fresh build of the same live set. Usage: run.sh <test binary> [output name]
W=/Users/dvirdukhan/Code/worktrees/FalkorDB/vector-engine-spike/FalkorDB
L=$W/spike/j1
B=$1
T=${2:-joint}
cd $W/graph
# MW's settings that reach a query (spike/mr/run.sh), no guessed-expansion prefetch for any arm;
# the stamp prefetch on for every arm (B and C prefetch the stamps of each expanded list too).
export FALKORDB_VECTOR_W_LBUILD=64 FALKORDB_VECTOR_TOMB=1 FALKORDB_VECTOR_DUP=1 FALKORDB_VECTOR_DEAD=1
export FALKORDB_VECTOR_WALK=1 FALKORDB_VECTOR_GUARD=2 FALKORDB_VECTOR_DELSTEP=C3f FALKORDB_VECTOR_GHOST=0
export FALKORDB_VECTOR_P1_STAMPS=1 FALKORDB_VECTOR_P1_EARLY=0
{ date; uptime; } >> $L/run.env
( while sleep 20; do uptime >> $L/load.log; done ) &
LP=$!
# ef 10/20/40/100 as briefed, 200 and 400 beyond it to find equal-recall points.
J1_EFS=10,20,40,100,200,400 J1_SIZES=16,48 J1_WORK=random,topics J1_ARMS=ABCD J1_REF=1 \
  $B joint_search --ignored --nocapture > $L/$T.out 2> $L/$T.err
kill $LP
{ date; uptime; } >> $L/run.env
echo done > $L/done
