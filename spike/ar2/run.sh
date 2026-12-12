#!/bin/bash
# AR2 (#4030) on lab-ar2-arm: rel (v6.2.1, 0 workers) and ours (PL10's head, the decided writer
# rule) interleaved, one server at a time; the load average every 10 s. AR_OUT overrides the output
# directory (the smoke runs). Never edit this file while a runner is using it.
export AR_SO_OURS=$HOME/ours/target/release/libfalkordb.so
export AR_SO_REL=$HOME/rel/target/release/libfalkordb.so
OUT=${AR_OUT:-$HOME/ar2/out}
export AR_OUT=$OUT
mkdir -p $OUT
( while true; do echo "$(date +%T) $(cat /proc/loadavg)" >> $OUT/load.log; sleep 10; done ) &
LOADPID=$!
for a in ${@:-R1 O1 R2 O2 OB RB}; do
  echo "$a start $(date +%T) $(cat /proc/loadavg)" >> $OUT/status
  ~/venv/bin/python -I ~/ar2/ar2.py run $a > $OUT/$a.run.log 2>&1
  echo "$a exit $? $(date +%T)" >> $OUT/status
done
kill $LOADPID
echo AR2_DONE >> $OUT/status
