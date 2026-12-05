#!/bin/zsh
# SPIKE D2: check7 and check5 per (DUP, GUARD); MERGE=0, TOMB=1, F unset (as D1 ran them).
cd /Users/dvirdukhan/Code/worktrees/FalkorDB/vector-engine-d2/FalkorDB/spike/verify
source /Users/dvirdukhan/Code/worktrees/FalkorDB/vector-engine-spike/FalkorDB/venv/bin/activate
L=../d2/logs
export FALKORDB_VECTOR_MERGE=0 FALKORDB_VECTOR_TOMB=1
uptime > $L/uptime.start
for cell in "0 1" "0 2" "1 1" "1 2" "3 1"; do
  set -- ${=cell}
  export FALKORDB_VECTOR_DUP=$1 FALKORDB_VECTOR_GUARD=$2
  python check7.py on > $L/c7-dup$1-g$2.txt 2>&1
  for gh in 1 0; do
    FALKORDB_VECTOR_GHOST=$gh python check5.py on > $L/c5-dup$1-g$2-ghost$gh.txt 2>&1
  done
done
uptime > $L/uptime.end
echo done > $L/done
