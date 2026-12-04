#!/bin/zsh
# SPIKE W3b: V0's checks 3a, 3b and the churn repros (check5, check6, check8) for (a) and (b),
# F unset and F = 100. Logs in spike/w3b/logs/.
cd /Users/dvirdukhan/Code/worktrees/FalkorDB/vector-engine-spike/FalkorDB/spike/verify
source ../../venv/bin/activate
L=../w3b/logs
mkdir -p $L
unset FALKORDB_VECTOR_BATCH FALKORDB_VECTOR_DEAD FALKORDB_VECTOR_GHOST
for tomb in 0 1; do
  for f in 0 100; do
    export FALKORDB_VECTOR_TOMB=$tomb
    if [[ $f == 0 ]]; then unset FALKORDB_VECTOR_F; else export FALKORDB_VECTOR_F=$f; fi
    t=t$tomb-f$f
    python check3.py on a b > $L/c3-$t.txt 2>&1
    python check8.py on create,update,delete,label > $L/c8-$t.txt 2>&1
    python check6.py on > $L/c6-$t.txt 2>&1
    python check5.py on > $L/c5-$t.txt 2>&1
    python ../w3b/check5u.py on > $L/c5u-$t.txt 2>&1
  done
done
echo done > $L/v0-done
