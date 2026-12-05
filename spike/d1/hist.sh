#!/bin/zsh
# SPIKE D1: W4's history check base cell, as history_run.sh ran it (two hops), with the fix off and on,
# and with 40% of creates copying one of the first 12 vectors.
cd /Users/dvirdukhan/Code/worktrees/FalkorDB/vector-engine-spike/FalkorDB
source venv/bin/activate
O=spike/d1/logs
export HM=32 FALKORDB_VECTOR_DEAD=2 HF=12 HDELAY=10 HTHREADS=2
uptime > $O/hist.uptime
FALKORDB_VECTOR_DUP=3 python spike/w4/history.py 26471 20 0 > $O/hist.dup3.json 2> $O/hist.dup3.err
HDUP=0.4 FALKORDB_VECTOR_DUP=0 python spike/w4/history.py 26472 20 0 > $O/hist.dupdata.dup0.json 2> $O/hist.dupdata.dup0.err
HDUP=0.4 FALKORDB_VECTOR_DUP=3 python spike/w4/history.py 26473 20 0 > $O/hist.dupdata.dup3.json 2> $O/hist.dupdata.dup3.err
uptime >> $O/hist.uptime
echo done > $O/hist.DONE
