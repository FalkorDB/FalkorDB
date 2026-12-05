#!/bin/zsh
# SPIKE D6: check7 and check5 (ghosts on) at M 32 (the checks' own M), D6's setting, merges on (F 100, K 2)
# so the walk can act, as D5 ran them. Ports 26598 (check5) and 26599 (check7).
W=/Users/dvirdukhan/Code/worktrees/FalkorDB/vector-engine-spike/FalkorDB
source $W/venv/bin/activate
L=$W/spike/d6/logs
cd $W/spike/d6
export FALKORDB_VECTOR_D4=1 FALKORDB_VECTOR_GUARD=2 FALKORDB_VECTOR_DUP=1 FALKORDB_VECTOR_WALK=1
export FALKORDB_VECTOR_DEAD=1 FALKORDB_VECTOR_REPASS=0 FALKORDB_VECTOR_DELSTEP=C3 FALKORDB_VECTOR_TOMB=1
export FALKORDB_VECTOR_MERGE=1 FALKORDB_VECTOR_F=100 FALKORDB_VECTOR_MERGE_K=2
python check7.py on > $L/c7.merge.txt 2> $L/c7.merge.err
FALKORDB_VECTOR_GHOST=1 python check5.py on > $L/c5.ghost1.merge.txt 2> $L/c5.ghost1.merge.err
echo done > $L/DONE2
# added after the first pass: check7 with merges off (as D1/D2 ran it), so only the writer guard can act
FALKORDB_VECTOR_MERGE=0 python check7.py on > $L/c7.nomerge.txt 2> $L/c7.nomerge.err
echo done > $L/DONE2b
