#!/bin/zsh
# SPIKE U1: check5 as D3 ran it (MERGE=0, TOMB=1, F unset: every node stays in W, so every update is
# a rewrite in W), per mode and with the planted bug 1. Ports 26921-26924.
W=/Users/dvirdukhan/Code/worktrees/FalkorDB/vector-engine-spike/FalkorDB
P=$W/venv/bin/python
L=$W/spike/u1/logs
cd $W/spike/u1
export FALKORDB_VECTOR_GUARD=2 FALKORDB_VECTOR_DUP=1 FALKORDB_VECTOR_WALK=1
export FALKORDB_VECTOR_DEAD=1 FALKORDB_VECTOR_REPASS=0 FALKORDB_VECTOR_DELSTEP=C3f FALKORDB_VECTOR_TOMB=1
export FALKORDB_VECTOR_MERGE=0 FALKORDB_VECTOR_W_LBUILD=64 FALKORDB_VECTOR_U1_VERIFY=1
p=26921
for m in eager:eager:0 over1:overwrite:1 over0:overwrite:0 eager_bug1:eager:0; do
  tag=${m%%:*}; rest=${m#*:}; wr=${rest%%:*}; gh=${rest##*:}
  bug=0; [[ $tag == *bug1 ]] && bug=1
  U1_PORT=$((p++)) FALKORDB_VECTOR_U1_BUG=$bug FALKORDB_VECTOR_WREWRITE=$wr FALKORDB_VECTOR_GHOST=$gh $P check5.py on > $L/c5d3.$tag.txt 2> $L/c5d3.$tag.err
done
echo done > $L/run3.done
