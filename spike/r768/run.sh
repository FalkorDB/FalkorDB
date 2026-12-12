#!/bin/bash
# R768 (#4030) on lab-r768-arm: the arms one server at a time (default: OB RB OL RL); the load average
# every 10 s. Never edit this file while a runner is using it.
export R768_SO_OURS=$HOME/ours/target/release/libfalkordb.so
export R768_SO_REL=$HOME/rel/target/release/libfalkordb.so
OUT=${R768_OUT:-$HOME/r768/out}
mkdir -p $OUT
( while true; do echo "$(date +%T) $(cat /proc/loadavg)" >> $OUT/load.log; sleep 10; done ) &
LOADPID=$!
for a in ${@:-OB RB OL RL}; do
  echo "$a start $(date +%T) $(cat /proc/loadavg)" >> $OUT/status
  ~/venv/bin/python -I ~/r768/r768.py run $a > $OUT/$a.run.log 2>&1
  echo "$a exit $? $(date +%T)" >> $OUT/status
done
kill $LOADPID
echo R768_DONE >> $OUT/status
