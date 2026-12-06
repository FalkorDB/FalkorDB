#!/bin/zsh
# SPIKE MR, one cell beyond the brief: MW's 1-thread last merge's shape, 535,000 into a main of
# 465,000 (107 frozen graphs of 5,000), 4 threads, both arms; same settings as run.sh. The
# process is killed if its RSS passes 8 GB (peak was 5.2 GB). Usage: run_mw_shape.sh <binary>
W=/Users/dvirdukhan/Code/worktrees/FalkorDB/vector-engine-spike/FalkorDB
L=$W/spike/mr
B=$1
cd $W/graph
export FALKORDB_VECTOR_W_LBUILD=64 FALKORDB_VECTOR_TOMB=1 FALKORDB_VECTOR_DUP=1 FALKORDB_VECTOR_DEAD=1
export FALKORDB_VECTOR_WALK=1 FALKORDB_VECTOR_GUARD=2 FALKORDB_VECTOR_DELSTEP=C3f FALKORDB_VECTOR_GHOST=0
export FALKORDB_VECTOR_P1_STAMPS=1 FALKORDB_VECTOR_P1_EARLY=0
export MR_MAIN=465000 MR_NEW=535000 MR_THREADS=4
{ date; uptime; } > $L/mw_shape.env
$B merge_rounds --ignored --nocapture > $L/mw_shape.out 2> $L/mw_shape.err &
P=$!
peak=0
while kill -0 $P 2>/dev/null; do
  r=$(ps -o rss= -p $P 2>/dev/null | tr -d ' ')
  [ -n "$r" ] && [ "$r" -gt "$peak" ] && peak=$r
  if [ -n "$r" ] && [ "$r" -gt 8000000 ]; then kill $P; echo KILLED rss $r; fi
  sleep 2
done
echo peak_rss_kb $peak >> $L/mw_shape.env
{ date; uptime; } >> $L/mw_shape.env
