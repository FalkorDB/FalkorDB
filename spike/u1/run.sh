#!/bin/zsh
# SPIKE U1: check7 and check5 (D6's way: merges on, F 100, K 2) and the 20k cost/recall run, per mode:
# eager (ghosts off), overwrite with ghosts on, overwrite with ghosts off. Ports 26921-26929.
# U1's setting: GUARD=2, DUP=1, one hop, TOMB=1, W_LBUILD=64, WALK=1, DELSTEP=C3f.
W=/Users/dvirdukhan/Code/worktrees/FalkorDB/vector-engine-spike/FalkorDB
P=$W/venv/bin/python
L=$W/spike/u1/logs
cd $W/spike/u1
export FALKORDB_VECTOR_D4=1 FALKORDB_VECTOR_GUARD=2 FALKORDB_VECTOR_DUP=1 FALKORDB_VECTOR_WALK=1
export FALKORDB_VECTOR_DEAD=1 FALKORDB_VECTOR_REPASS=0 FALKORDB_VECTOR_DELSTEP=C3f FALKORDB_VECTOR_TOMB=1
export FALKORDB_VECTOR_MERGE=1 FALKORDB_VECTOR_F=100 FALKORDB_VECTOR_MERGE_K=2 FALKORDB_VECTOR_W_LBUILD=64
export FALKORDB_VECTOR_U1_VERIFY=1
uptime > $L/uptime.start
p=26921
for m in eager:eager:0 over1:overwrite:1 over0:overwrite:0; do
  tag=${m%%:*}; rest=${m#*:}; wr=${rest%%:*}; gh=${rest##*:}
  U1_PORT=$((p++)) FALKORDB_VECTOR_WREWRITE=$wr FALKORDB_VECTOR_GHOST=$gh $P check7.py on > $L/c7.$tag.txt 2> $L/c7.$tag.err
  U1_PORT=$((p++)) FALKORDB_VECTOR_WREWRITE=$wr FALKORDB_VECTOR_GHOST=$gh $P check5.py on > $L/c5.$tag.txt 2> $L/c5.$tag.err
done
uptime > $L/uptime.mid
# cost and recall: U1's env is set inside u1.py (F 4096, merges held); the check env above is not passed
for m in eager over1 over0; do
  env -u FALKORDB_VECTOR_D4 -u FALKORDB_VECTOR_U1_VERIFY $P u1.py $m $((p++)) $m > $L/u1.$m.txt 2>&1
done
uptime > $L/uptime.end
echo done > $L/run.done
