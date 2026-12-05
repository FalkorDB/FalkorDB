#!/bin/bash
# P1: G1's 200k servers on lab-p1-arm: so = ours at P1's commit (26613, B0's env, switches off), sm = today's
# engine add693e1a (26611); both load the first 200k SIFT vectors, then CREATE VECTOR INDEX (in parallel).
cd ~/g1 && P=~/venv/bin/python
$P small.py start so && $P small.py start sm
$P small.py load so 200000 > ~/p1/out/load_so.out 2>&1 &
$P small.py load sm 200000 > ~/p1/out/load_sm.out 2>&1 &
wait
echo LOAD_DONE >> ~/p1/out/load.status
