#!/bin/bash
# PL (#4030): the quiet second, smoke test: 3 single-vector writes (under the 8-graph trigger),
# then VSTATS at +0, +0.5, +2 and +3 s: the 3 graphs must be folded and merged with no more
# writes. Output: spike/pl/out/quiet/result.txt.
R=$(cd "$(dirname "$0")/../.." && pwd)
D=$R/spike/pl/out/quiet
mkdir -p $D
P=26839
env -i HOME=$HOME PATH=$PATH FALKORDB_NATIVE_VECTOR=1 FALKORDB_VECTOR_TOMB=1 FALKORDB_VECTOR_DUP=1 \
  FALKORDB_VECTOR_DEAD=1 FALKORDB_VECTOR_WALK=1 FALKORDB_VECTOR_GUARD=2 FALKORDB_VECTOR_W_LBUILD=64 \
  FALKORDB_VECTOR_DELSTEP=C3f FALKORDB_VECTOR_WREWRITE=eager FALKORDB_VECTOR_GHOST=0 \
  FALKORDB_VECTOR_F=4096 FALKORDB_VECTOR_MERGE=1 FALKORDB_VECTOR_MERGE_K=1 \
  FALKORDB_VECTOR_FREEZE_TOMBS=1 FALKORDB_VECTOR_P1_STAMPS=1 FALKORDB_VECTOR_P1_EARLY=0 \
  FALKORDB_VECTOR_FOLD=1 FALKORDB_VECTOR_W_PER_COMMIT=1 FALKORDB_VECTOR_PIPELINE=1 \
  FALKORDB_VECTOR_WC_CAP_GRAPHS=16 FALKORDB_VECTOR_WC_CAP_VECS=16384 \
  FALKORDB_VECTOR_MERGE_ROUND_FRAC=0.02 FALKORDB_VECTOR_MERGE_THREADS=4 FALKORDB_VECTOR_PL_FOLDERS=1 \
  redis-server --port $P --save "" --appendonly no --logfile $D/server.log \
  --loadmodule $R/target/release/libfalkordb.dylib THREAD_COUNT 4 INDEX_BUILD_THREAD_COUNT 2 --daemonize yes
until redis-cli -p $P ping 2>/dev/null | grep -q PONG; do sleep 0.1; done
C() { redis-cli -p $P "$@"; }
st() { C GRAPH.DEBUG VSTATS | paste - - | grep -E "^(mw_frozen|mw_main_live|pl_quiet_tasks|pl_tasks|pl_ready_full|m_published)	" | tr '\n' ' '; }
{
  echo "binary: $(shasum -a 256 $R/target/release/libfalkordb.dylib | cut -c1-16) $(stat -f %Sm $R/target/release/libfalkordb.dylib)"
  C GRAPH.QUERY q "CREATE VECTOR INDEX FOR (n:V) ON (n.e) OPTIONS {dimension: 4, similarityFunction: 'euclidean', M: 32, efConstruction: 200, efRuntime: 10}" > /dev/null
  for i in 1 2 3; do C GRAPH.QUERY q "CREATE (:V {e: vecf32([$i.0, 1.0, 2.0, 3.0])})" > /dev/null; done
  echo "+0.0 s: $(st)"; sleep 0.5; echo "+0.5 s: $(st)"; sleep 1.5; echo "+2.0 s: $(st)"; sleep 1; echo "+3.0 s: $(st)"
  echo "KNN k 3: $(C GRAPH.QUERY q "CALL db.idx.vector.queryNodes('V', 'e', 3, vecf32([2.0, 1.0, 2.0, 3.0])) YIELD node RETURN count(node)" | sed -n 2p)"
  echo "fold log:"; C GRAPH.DEBUG VFOLDLOG
} > $D/result.txt 2>&1
C shutdown nosave > /dev/null 2>&1
cat $D/result.txt
