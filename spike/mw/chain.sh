#!/bin/bash
# MW: the 1M runs, one server at a time: ours 4 merge threads (ingest, deletes), ours 1 merge thread
# (ingest), today's engine 4 workers (ingest), today's engine 0 workers (ingest, deletes).
cd ~/mw && P=~/venv/bin/python
for x in "o4 o4 del" "o1 o1" "m4 m4" "m0 m0 del"; do
  set -- $x
  $P mw.py run $1 $2 $3 > out/$2.run.log 2>&1
  echo "$2 exit $? $(date +%T)" >> out/run.status
done
echo RUN_DONE >> out/run.status
