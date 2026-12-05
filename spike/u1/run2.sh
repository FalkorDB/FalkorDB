#!/bin/zsh
# SPIKE U1: check5 again per mode, printing the u1_* counters (did the stress rewrite ids in W?), and
# with the planted bug 1 (skip the repair). Ports 26927-26929, 26930.
W=/Users/dvirdukhan/Code/worktrees/FalkorDB/vector-engine-spike/FalkorDB
P=$W/venv/bin/python
L=$W/spike/u1/logs
cd $W/spike/u1
export FALKORDB_VECTOR_D4=1 FALKORDB_VECTOR_GUARD=2 FALKORDB_VECTOR_DUP=1 FALKORDB_VECTOR_WALK=1
export FALKORDB_VECTOR_DEAD=1 FALKORDB_VECTOR_REPASS=0 FALKORDB_VECTOR_DELSTEP=C3f FALKORDB_VECTOR_TOMB=1
export FALKORDB_VECTOR_MERGE=1 FALKORDB_VECTOR_F=100 FALKORDB_VECTOR_MERGE_K=2 FALKORDB_VECTOR_W_LBUILD=64
export FALKORDB_VECTOR_U1_VERIFY=1
p=26927
for m in eager:eager:0 over1:overwrite:1 over0:overwrite:0; do
  tag=${m%%:*}; rest=${m#*:}; wr=${rest%%:*}; gh=${rest##*:}
  U1_PORT=$((p++)) FALKORDB_VECTOR_WREWRITE=$wr FALKORDB_VECTOR_GHOST=$gh $P check5.py on > $L/c5b.$tag.txt 2> $L/c5b.$tag.err
done
U1_PORT=$((p++)) FALKORDB_VECTOR_U1_BUG=1 FALKORDB_VECTOR_WREWRITE=eager FALKORDB_VECTOR_GHOST=0 $P check5.py on > $L/c5b.eager_bug1.txt 2> $L/c5b.eager_bug1.err
echo done > $L/run2.done
