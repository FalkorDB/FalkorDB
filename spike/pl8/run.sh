#!/bin/bash
# PL8 (#4030) on the Mac: fewer graphs from a big write (arms B, G, F, ...), one server
# each, one at a time; the load average every 10 s. Never edit this file while a runner is using
# it (bash reads it as it goes): copy it and run the copy.
R=/Users/dvirdukhan/Code/worktrees/FalkorDB/vector-engine-spike/FalkorDB
export MF_HOME=/private/tmp/claude-501/s/569783219485/scratchpad/fw
export WC_HOME=/private/tmp/claude-501/s/569783219485/scratchpad/wc
# The arms' module: a copy of the PL8 build, so every arm runs the same bytes.
export MF_SO=${PL8_SO:?set PL8_SO}
OUT=$R/spike/pl8/out
DRV=${PL8_DRV:?set PL8_DRV to a copy of pl8.py}
mkdir -p $OUT
( while true; do echo "$(date +%T) $(sysctl -n vm.loadavg)" >> $OUT/load.log; sleep 10; done ) &
LOADPID=$!
for a in ${@:-B G F}; do
  echo "$a start $(date +%T) $(sysctl -n vm.loadavg)" >> $OUT/status
  FW_OUT=$OUT $R/venv/bin/python -I $DRV run $a > $OUT/$a.run.log 2>&1
  echo "$a exit $? $(date +%T)" >> $OUT/status
done
kill $LOADPID
echo PL8_DONE >> $OUT/status
