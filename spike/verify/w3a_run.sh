#!/bin/zsh
cd /Users/dvirdukhan/Code/worktrees/FalkorDB/vector-engine-spike/FalkorDB/spike/verify
source ../../venv/bin/activate
mkdir -p logs/w3a
for m in 0 1 2; do
  export FALKORDB_VECTOR_DEAD=$m
  python check8.py on create,update,delete,label > logs/w3a/c8-$m.txt 2>&1
  python check6.py on > logs/w3a/c6-$m.txt 2>&1
  python check7.py on > logs/w3a/c7-$m.txt 2>&1
  python check5.py on > logs/w3a/c5-$m.txt 2>&1
done
echo done > logs/w3a/done
