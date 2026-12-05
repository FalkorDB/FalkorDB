#!/bin/zsh
# SPIKE U1: run3's check5 cells (D3's way) twice more each, interleaved, as D3 ran its check5 cells three times.
W=/Users/dvirdukhan/Code/worktrees/FalkorDB/vector-engine-spike/FalkorDB
P=$W/venv/bin/python
L=$W/spike/u1/logs
cd $W/spike/u1
export FALKORDB_VECTOR_GUARD=2 FALKORDB_VECTOR_DUP=1 FALKORDB_VECTOR_WALK=1
export FALKORDB_VECTOR_DEAD=1 FALKORDB_VECTOR_REPASS=0 FALKORDB_VECTOR_DELSTEP=C3f FALKORDB_VECTOR_TOMB=1
export FALKORDB_VECTOR_MERGE=0 FALKORDB_VECTOR_W_LBUILD=64 FALKORDB_VECTOR_U1_VERIFY=1
p=26921
for r in 2 3; do
  for m in eager:eager:0 over1:overwrite:1 over0:overwrite:0; do
    tag=${m%%:*}; rest=${m#*:}; wr=${rest%%:*}; gh=${rest##*:}
    U1_PORT=$((p++)) FALKORDB_VECTOR_WREWRITE=$wr FALKORDB_VECTOR_GHOST=$gh $P check5.py on > $L/c5d3.$tag.run$r.txt 2> $L/c5d3.$tag.run$r.err
  done
done
echo done > $L/run4.done
