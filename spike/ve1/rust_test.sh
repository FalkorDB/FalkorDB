#!/bin/bash
# VE1 (Mac): the A/S rows test, with AR2's ours env (index settings), RSS-capped at 12 GB by a
# watchdog. Output to spike/ve1/out/mac/rust_test.txt.
cd "$(dirname "$0")/../.."
BIN=$(ls -t target/release/build/graph/*/out/graph-* | grep -v '\.d$' | head -1)
export FALKORDB_NATIVE_VECTOR=1 FALKORDB_VECTOR_TOMB=1 FALKORDB_VECTOR_DUP=1 FALKORDB_VECTOR_DEAD=1 \
  FALKORDB_VECTOR_WALK=1 FALKORDB_VECTOR_GUARD=2 FALKORDB_VECTOR_W_LBUILD=64 FALKORDB_VECTOR_DELSTEP=C3f \
  FALKORDB_VECTOR_WREWRITE=eager FALKORDB_VECTOR_GHOST=0 FALKORDB_VECTOR_F=4096 FALKORDB_VECTOR_MERGE=1 \
  FALKORDB_VECTOR_MERGE_K=1 FALKORDB_VECTOR_FREEZE_TOMBS=1 FALKORDB_VECTOR_P1_STAMPS=1 FALKORDB_VECTOR_P1_EARLY=0 \
  FALKORDB_VECTOR_MERGE_ROUND_FRAC=0.02
unset FALKORDB_VE1_STORE
OUT=spike/ve1/out/mac/rust_test${VE1_TAG}.txt
echo "bin $BIN $(shasum -a 256 $BIN | cut -c1-16) start $(date +%T)" > $OUT
"$BIN" --exact index::falkordb::vector::tests::ve1_store_rows_identical --ignored --nocapture --test-threads 1 >> $OUT 2>&1 &
P=$!
while kill -0 $P 2>/dev/null; do
  r=$(ps -o rss= -p $P 2>/dev/null | tr -d ' ')
  if [ -n "$r" ] && [ "$r" -gt 12582912 ]; then echo "RSS cap hit: $r KB, killed" >> $OUT; kill -9 $P; fi
  sleep 2
done
wait $P; echo "exit $? end $(date +%T)" >> $OUT
