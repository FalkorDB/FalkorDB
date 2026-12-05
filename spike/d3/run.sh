#!/bin/zsh
# SPIKE D3: is a copy cap of 2 enough? D2's checks at FALKORDB_VECTOR_DUP=2 (per-node tie-break, today's guard),
# the duplicate cells three times each. Same settings as D1/D2.
W=/Users/dvirdukhan/Code/worktrees/FalkorDB/vector-engine-d2/FalkorDB
source /Users/dvirdukhan/Code/worktrees/FalkorDB/vector-engine-spike/FalkorDB/venv/bin/activate
L=$W/spike/d3/logs
export FALKORDB_VECTOR_DUP=2 FALKORDB_VECTOR_GUARD=1
cd $W && cargo +1.100.0 build --release > $L/build.txt 2>&1 || { echo build failed > $L/DONE; exit 1; }
uptime > $L/uptime.start
# check7 and check5: MERGE=0, TOMB=1, F unset
cd $W/spike/verify
FALKORDB_VECTOR_MERGE=0 FALKORDB_VECTOR_TOMB=1 python check7.py on > $L/c7.txt 2>&1
for i in 1 2 3; do
  for gh in 1 0; do
    FALKORDB_VECTOR_MERGE=0 FALKORDB_VECTOR_TOMB=1 FALKORDB_VECTOR_GHOST=$gh python check5.py on > $L/c5-ghost$gh-run$i.txt 2>&1
  done
done
# history cells: two hops, F 12, K 2, as W4/D1/D2 ran them
cd $W
p=26510
HM=32 FALKORDB_VECTOR_DEAD=2 HF=12 HDELAY=10 HTHREADS=2 python spike/w4/history.py $((p++)) 20 0 > $L/hist.base.json 2> $L/hist.base.err
for i in 1 2 3; do
  HDUP=0.4 HM=32 FALKORDB_VECTOR_DEAD=2 HF=12 HDELAY=10 HTHREADS=2 python spike/w4/history.py $((p++)) 20 0 > $L/hist.dupdata.run$i.json 2> $L/hist.dupdata.run$i.err
done
# Rust tests
cargo +1.100.0 test --release -p graph duplicates_stay_reachable -- --nocapture > $L/rust-dup.txt 2>&1
W3B_DUP=40 cargo +1.100.0 test --release -p graph churn_keeps_every_live_node_reachable -- --nocapture > $L/rust-churn.txt 2>&1
uptime > $L/uptime.end
echo done > $L/DONE
