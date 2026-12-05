#!/bin/zsh
# SPIKE W4: the history check through the index, then each planted bug. One server per run.
# Settings: M 32, two hops through dead records (one hop loses nodes in frozen graphs under this
# churn with or without merges: W3b's known frozen-graph reachability bug), F 12, K 2, a merge
# sleeps 10 ms between its read and its publish, 2 merge threads.
cd /Users/dvirdukhan/Code/worktrees/FalkorDB/vector-engine-spike/FalkorDB
source venv/bin/activate
O=spike/w4/out
mkdir -p $O
export HM=32 FALKORDB_VECTOR_DEAD=2 HF=12 HDELAY=10 HTHREADS=2
uptime > $O/history.uptime
python spike/w4/history.py 26451 20 0 > $O/history.base.json 2> $O/history.base.err
python spike/w4/history.py 26452 20 0 --ddl > $O/history.ddl.json 2> $O/history.ddl.err
for b in 1 2 3 4; do
  python spike/w4/history.py 2646$b 10 $b > $O/history.bug$b.json 2> $O/history.bug$b.err
done
# One hop (the default), for the record: misses with and without merges.
FALKORDB_VECTOR_DEAD=1 python spike/w4/history.py 26457 10 0 > $O/history.onehop.json 2> $O/history.onehop.err
FALKORDB_VECTOR_DEAD=1 FALKORDB_VECTOR_MERGE=0 python spike/w4/history.py 26458 10 0 > $O/history.onehop.nomerge.json 2> $O/history.onehop.nomerge.err
uptime >> $O/history.uptime
echo done > $O/history.DONE
