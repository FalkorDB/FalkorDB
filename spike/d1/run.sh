#!/bin/zsh
# SPIKE D1: check7 and check5 with the duplicate fix off (DUP=0) and on (DUP=3); MERGE=0, TOMB=1, F unset.
cd /Users/dvirdukhan/Code/worktrees/FalkorDB/vector-engine-spike/FalkorDB/spike/verify
source ../../venv/bin/activate
L=../d1/logs
export FALKORDB_VECTOR_MERGE=0 FALKORDB_VECTOR_TOMB=1
uptime > $L/uptime.start
for dup in 0 3; do
  export FALKORDB_VECTOR_DUP=$dup
  python check7.py on > $L/c7-dup$dup.txt 2>&1
  for gh in 1 0; do
    FALKORDB_VECTOR_GHOST=$gh python check5.py on > $L/c5-dup$dup-ghost$gh.txt 2>&1
  done
done
uptime > $L/uptime.end
echo done > $L/done
