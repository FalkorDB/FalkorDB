#!/bin/zsh
# SPIKE W3b: W1's native cells for the slot layout (W3a's binary, slot.dylib) and the id-keyed
# layout under (a) and (b), then the delete-cost cells for (a) and (b). One server at a time.
cd /Users/dvirdukhan/Code/worktrees/FalkorDB/vector-engine-spike/FalkorDB/spike/w1
source ../../venv/bin/activate
O=../w3b/out
mkdir -p $O
unset FALKORDB_VECTOR_BATCH FALKORDB_VECTOR_DEAD FALKORDB_VECTOR_F
uptime > $O/uptime.txt
MODPATH=$PWD/../w3b/slot.dylib python w1.py native cells 27421 > $O/slot.cells.jsonl 2> $O/slot.cells.err
uptime >> $O/uptime.txt
FALKORDB_VECTOR_TOMB=0 MODPATH=$PWD/../w3b/idkeyed.dylib python w1.py native cells 27422 > $O/a.cells.jsonl 2> $O/a.cells.err
uptime >> $O/uptime.txt
FALKORDB_VECTOR_TOMB=1 MODPATH=$PWD/../w3b/idkeyed.dylib python w1.py native cells 27423 > $O/b.cells.jsonl 2> $O/b.cells.err
uptime >> $O/uptime.txt
cd ../w3b
FALKORDB_VECTOR_TOMB=0 MODPATH=$PWD/idkeyed.dylib python del.py 27431 > $O/a.del.jsonl 2> $O/a.del.err
uptime >> $O/uptime.txt
FALKORDB_VECTOR_TOMB=1 MODPATH=$PWD/idkeyed.dylib python del.py 27432 > $O/b.del.jsonl 2> $O/b.del.err
uptime >> $O/uptime.txt
echo done > $O/DONE
