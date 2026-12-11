#!/bin/bash
# AR (#4030) on lab-ar-arm: rel (v6.2.1, 0 workers) and ours (mode 5) interleaved, one server at a
# time; the load average every 10 s. Never edit this file while a runner is using it.
export AR_SO_OURS=$HOME/ours/target/release/libfalkordb.so
export AR_SO_REL=$HOME/rel/target/release/libfalkordb.so
OUT=$HOME/ar/out
mkdir -p $OUT
( while true; do echo "$(date +%T) $(cat /proc/loadavg)" >> $OUT/load.log; sleep 10; done ) &
LOADPID=$!
for a in ${@:-R1 O1 R2 O2 O3}; do
  echo "$a start $(date +%T) $(cat /proc/loadavg)" >> $OUT/status
  ~/venv/bin/python -I ~/ar/ar.py run $a > $OUT/$a.run.log 2>&1
  echo "$a exit $? $(date +%T)" >> $OUT/status
done
kill $LOADPID
echo AR_DONE >> $OUT/status
