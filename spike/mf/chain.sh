#!/bin/bash
# MF: the 1M run on lab-mf-arm: ours with folding and the cap N 4, 4 merge threads plus the fold's
# thread (ingest, then the deletes).
cd ~/mf && P=~/venv/bin/python
[ -f ~/mf/texts_1000000.txt ] || $P -I mf.py prep > out/prep.log 2>&1
$P -I mf.py run f4 f4 del > out/f4.run.log 2>&1
echo "f4 exit $? $(date +%T)" >> out/run.status
echo RUN_DONE >> out/run.status
