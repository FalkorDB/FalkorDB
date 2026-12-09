#!/bin/zsh
# SPIKE FC1, on J2's backlog states (main 200k SIFT + 16 or 48 frozen graphs of 4,000, W empty;
# random and topics): the waiting graphs folded into one pending graph P with W's insert and
# settings; reads with the graphs as they are (A, A1 with the map) and folded (P1, P2, P4, map
# arms), and the merged floor M. ef 10 and 40, 3 interleaved rounds. Usage: run.sh <test binary>
W=/Users/dvirdukhan/Code/worktrees/FalkorDB/vector-engine-spike/FalkorDB
L=$W/spike/fc1
B=$1
T=${2:-fc1}
cd $W/graph
# J1's / J2's settings: MW's switches that reach a query, no guessed-expansion prefetch, stamp prefetch on.
export FALKORDB_VECTOR_W_LBUILD=64 FALKORDB_VECTOR_TOMB=1 FALKORDB_VECTOR_DUP=1 FALKORDB_VECTOR_DEAD=1
export FALKORDB_VECTOR_WALK=1 FALKORDB_VECTOR_GUARD=2 FALKORDB_VECTOR_DELSTEP=C3f FALKORDB_VECTOR_GHOST=0
export FALKORDB_VECTOR_P1_STAMPS=1 FALKORDB_VECTOR_P1_EARLY=0
{ date; uptime; } >> $L/run.env
( while sleep 20; do uptime >> $L/load.log; done ) &
LP=$!
J1_SIZES=16,48 J1_WORK=random,topics FC1_R=3 FC1_M=1 FC1_EFS=${FC1_EFS:-10,40} FC1_A_EFS=${FC1_A_EFS:-${FC1_EFS:-10,40}} \
  $B fold_backlog --ignored --nocapture > $L/$T.out 2> $L/$T.err
kill $LP
{ date; uptime; } >> $L/run.env
echo done > $L/done
