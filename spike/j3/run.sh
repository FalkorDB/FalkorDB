#!/bin/zsh
# SPIKE J3 (sample entry points per graph), on J1's backlog states (main 200k SIFT + 16 or 48 frozen graphs of 4,000, W empty;
# random and topics): every graph's search seeded with P sample entry points (its entry and
# every (n / P)-th live id) against the entry alone, P in {0, 8, 32, 128}, ef 10/20/40/100, 3
# rounds, the map's dead check (A1) in every arm. One process. Usage: run.sh <test binary> [output name]
W=/Users/dvirdukhan/Code/worktrees/FalkorDB/vector-engine-spike/FalkorDB
L=$W/spike/j3
B=$1
T=${2:-j3}
cd $W/graph
export FALKORDB_VECTOR_W_LBUILD=64 FALKORDB_VECTOR_TOMB=1 FALKORDB_VECTOR_DUP=1 FALKORDB_VECTOR_DEAD=1
export FALKORDB_VECTOR_WALK=1 FALKORDB_VECTOR_GUARD=2 FALKORDB_VECTOR_DELSTEP=C3f FALKORDB_VECTOR_GHOST=0
export FALKORDB_VECTOR_P1_STAMPS=1 FALKORDB_VECTOR_P1_EARLY=0
{ date; uptime; } >> $L/run.env
( while sleep 20; do uptime >> $L/load.log; done ) &
LP=$!
J1_SIZES=16,48 J1_WORK=random,topics J2_Q=3 J3_P=0,8,32,128 J3_EFS=10,20,40,100 J3_R=3 \
  $B dead_checks_and_beams --ignored --nocapture > $L/$T.out 2> $L/$T.err
kill $LP
{ date; uptime; } >> $L/run.env
echo done > $L/done
