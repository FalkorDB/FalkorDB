#!/bin/zsh
# SPIKE J2, on J1's backlog states (main 200k SIFT + 16 or 48 frozen graphs of 4,000, W empty;
# random and topics). Q1: today's dead check (A) against one map read (A1) and none (A0), ef 10
# and 40, 5 interleaved rounds. Q2: F (global queue, a beam per graph) and E (probe, then refine)
# against A, 3 rounds. One process. Usage: run.sh <test binary> [output name]
W=/Users/dvirdukhan/Code/worktrees/FalkorDB/vector-engine-spike/FalkorDB
L=$W/spike/j2
B=$1
T=${2:-j2}
cd $W/graph
# J1's settings: MW's switches that reach a query, no guessed-expansion prefetch, stamp prefetch on.
export FALKORDB_VECTOR_W_LBUILD=64 FALKORDB_VECTOR_TOMB=1 FALKORDB_VECTOR_DUP=1 FALKORDB_VECTOR_DEAD=1
export FALKORDB_VECTOR_WALK=1 FALKORDB_VECTOR_GUARD=2 FALKORDB_VECTOR_DELSTEP=C3f FALKORDB_VECTOR_GHOST=0
export FALKORDB_VECTOR_P1_STAMPS=1 FALKORDB_VECTOR_P1_EARLY=0
{ date; uptime; } >> $L/run.env
( while sleep 20; do uptime >> $L/load.log; done ) &
LP=$!
J1_SIZES=16,48 J1_WORK=random,topics J2_Q=1,2 J2_R1=5 J2_R2=3 J2_EFS=10,20,40,100,200 J2_A_EFS=10,20 \
  $B dead_checks_and_beams --ignored --nocapture > $L/$T.out 2> $L/$T.err
kill $LP
{ date; uptime; } >> $L/run.env
echo done > $L/done
