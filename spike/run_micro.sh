#!/bin/bash
# Usage: run_micro.sh <outfile>; runs every backend x seal size.
BIN=target/release/deps/graph-b05c2e0f1e9af74b
for seal in 16384 65536 262144; do
  for b in imbl rpds cow; do
    FTB_BACKEND=$b FTB_SEAL=$seal FTB_WRITES=${WRITES:-20000} $BIN ftspike_bench --ignored --nocapture 2>&1 | grep '^\[' 
  done
done > "$1"
