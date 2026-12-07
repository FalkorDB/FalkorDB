#!/bin/zsh
# SPIKE M1b (M1 with arm A1c, the map as a paged copy-on-write array), on J1's backlog states (main 200k SIFT + 16 or 48 frozen graphs of 4,000, W empty;
# random and topics): J2's Q1 with a fourth arm, A1t, the newest-graph map as a copy-on-write
# B-tree (cow_btree, one tuple per record or tombstone of a frozen graph), against today's check
# (A), the array map (A1) and none (A0); ef 10 and 40, 5 interleaved rounds. Also the tree's
# upkeep: one insert_batch per freeze while a reader holds the previous version, and a merge's
# cleanup (remove_batch). One process. Usage: run.sh <test binary> [output name]
W=/Users/dvirdukhan/Code/worktrees/FalkorDB/vector-engine-spike/FalkorDB
L=$W/spike/m1
B=$1
T=${2:-m1b}
cd $W/graph
export FALKORDB_VECTOR_W_LBUILD=64 FALKORDB_VECTOR_TOMB=1 FALKORDB_VECTOR_DUP=1 FALKORDB_VECTOR_DEAD=1
export FALKORDB_VECTOR_WALK=1 FALKORDB_VECTOR_GUARD=2 FALKORDB_VECTOR_DELSTEP=C3f FALKORDB_VECTOR_GHOST=0
export FALKORDB_VECTOR_P1_STAMPS=1 FALKORDB_VECTOR_P1_EARLY=0
{ date; uptime; } >> $L/run_b.env
( while sleep 20; do uptime >> $L/load_b.log; done ) &
LP=$!
J1_SIZES=16,48 J1_WORK=random,topics J2_Q=1 J2_R1=5 \
  $B dead_checks_and_beams --ignored --nocapture > $L/$T.out 2> $L/$T.err
kill $LP
{ date; uptime; } >> $L/run_b.env
echo done > $L/done_b
