#!/bin/zsh
# SPIKE D2: Rust duplicates_stay_reachable and churn (W3B_DUP=40, ghosts in the loop as the test does) per (DUP, GUARD).
cd /Users/dvirdukhan/Code/worktrees/FalkorDB/vector-engine-d2/FalkorDB
L=spike/d2/logs
for cell in "0 1" "0 2" "1 1" "1 2" "3 1"; do
  set -- ${=cell}
  export FALKORDB_VECTOR_DUP=$1 FALKORDB_VECTOR_GUARD=$2
  cargo +1.100.0 test --release -p graph duplicates_stay_reachable -- --nocapture > $L/rust-dup-dup$1-g$2.txt 2>&1
  W3B_DUP=40 cargo +1.100.0 test --release -p graph churn_keeps_every_live_node_reachable -- --nocapture > $L/rust-churn-dup$1-g$2.txt 2>&1
done
echo done > $L/rust.done
