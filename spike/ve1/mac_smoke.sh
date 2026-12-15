#!/bin/bash
# VE1 (Mac smoke, one run): S and A at 200k (the first 200,000 SIFT base vectors, 1,000 queries, exact
# truth over the 200k), ports 26911-26912, the module from target/release; loads in parallel, then
# one read round each, then the store's structure and memory. Output spike/ve1/out/mac/.
cd "$(dirname "$0")/../.."
D=/private/tmp/claude-501/s/569783219485/scratchpad/ve1mac
export VE1_OUT=$PWD/spike/ve1/out/mac VE1_TEXTS=$D/texts_200000.txt VE1_QUERY=$D/query.npy VE1_TRUTH=$D/gt10.npy \
  VE1_SO_OURS=$PWD/target/release/libfalkordb.dylib VE1_PORT=26911 VE1_ARMS="S A" VE1_WARM=1000 \
  VE1_EFS_OURS=10,20,30,40,60,100
P="venv/bin/python -I spike/ve1/ve1.py"
$P start || exit 1
$P load S > $VE1_OUT/load_S.out 2>&1 &
$P load A > $VE1_OUT/load_A.out 2>&1 &
wait
for a in S A; do $P reads $a 1; done
for a in S A; do $P mem $a after_reads; $P stop $a; done
echo SMOKE_DONE
