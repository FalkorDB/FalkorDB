#!/bin/zsh
# SPIKE D5: the merge's reachability walk (FALKORDB_VECTOR_WALK=1) and the search's re-pass of dead
# nodes (FALKORDB_VECTOR_REPASS=1), at one copy per list (DUP=1), with D4's check on. D4's history
# settings, 20 s per run, ports 26560 and up. Module stderr (D4 lines) lands in each .err file.
W=/Users/dvirdukhan/Code/worktrees/FalkorDB/vector-engine-spike/FalkorDB
source $W/venv/bin/activate
L=$W/spike/d5/logs
cd $W
export FALKORDB_VECTOR_D4=1 FALKORDB_VECTOR_GUARD=1 FALKORDB_VECTOR_DUP=1 FALKORDB_VECTOR_WALK=1
export HM=32 HF=12 HDELAY=10 HTHREADS=2
uptime > $L/uptime.start
p=26560
# 1. primary: C3, two hops, re-pass; 5 runs
for i in 1 2 3 4 5; do
  FALKORDB_VECTOR_DELSTEP=C3 FALKORDB_VECTOR_DEAD=2 FALKORDB_VECTOR_REPASS=1 HDUP=0.4 \
    python spike/d5/history.py $((p++)) 20 0 > $L/hist.primary.run$i.json 2> $L/hist.primary.run$i.err
done
# 2. D4's setting: A, two hops, re-pass; 3 runs
for i in 1 2 3; do
  FALKORDB_VECTOR_DELSTEP=A FALKORDB_VECTOR_DEAD=2 FALKORDB_VECTOR_REPASS=1 HDUP=0.4 \
    python spike/d5/history.py $((p++)) 20 0 > $L/hist.d4set.run$i.json 2> $L/hist.d4set.run$i.err
done
# 3. side run: the primary at one hop
FALKORDB_VECTOR_DELSTEP=C3 FALKORDB_VECTOR_DEAD=1 FALKORDB_VECTOR_REPASS=1 HDUP=0.4 \
  python spike/d5/history.py $((p++)) 20 0 > $L/hist.primary1hop.json 2> $L/hist.primary1hop.err
# 4. unique base cell at the primary
FALKORDB_VECTOR_DELSTEP=C3 FALKORDB_VECTOR_DEAD=2 FALKORDB_VECTOR_REPASS=1 \
  python spike/d5/history.py $((p++)) 20 0 > $L/hist.base.json 2> $L/hist.base.err
# 5. check7 and check5 (ghosts on) at the primary, merges on (F 100, K 2) so the walk can act
cd $W/spike/d5
export FALKORDB_VECTOR_DELSTEP=C3 FALKORDB_VECTOR_DEAD=2 FALKORDB_VECTOR_REPASS=1 FALKORDB_VECTOR_TOMB=1
export FALKORDB_VECTOR_MERGE=1 FALKORDB_VECTOR_F=100 FALKORDB_VECTOR_MERGE_K=2
python check7.py on > $L/c7.merge.txt 2> $L/c7.merge.err
FALKORDB_VECTOR_GHOST=1 python check5.py on > $L/c5.ghost1.merge.txt 2> $L/c5.ghost1.merge.err
# and as D1/D2 ran them (merges off: the walk cannot act; the reference for the checks)
FALKORDB_VECTOR_MERGE=0 python check7.py on > $L/c7.nomerge.txt 2> $L/c7.nomerge.err
uptime > $L/uptime.end
echo done > $L/DONE
