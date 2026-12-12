#!/bin/bash
# PL9 (#4030) on the Mac: the writer rule "wait before commit" (C) against PL8's G (D), one server
# each, one at a time; the load average every 10 s. Never edit this file while a runner is using
# it (bash reads it as it goes): copy it and run the copy.
R=/Users/dvirdukhan/Code/worktrees/FalkorDB/vector-engine-spike/FalkorDB
export MF_HOME=/private/tmp/claude-501/s/569783219485/scratchpad/fw
export WC_HOME=/private/tmp/claude-501/s/569783219485/scratchpad/wc
# The arms' module: a copy of the PL9 build, so every arm runs the same bytes.
export MF_SO=${PL9_SO:?set PL9_SO}
OUT=${PL9_OUT:-$R/spike/pl9/out}
DRV=${PL9_DRV:?set PL9_DRV to a copy of pl9.py}
mkdir -p $OUT
( while true; do echo "$(date +%T) $(sysctl -n vm.loadavg)" >> $OUT/load.log; sleep 10; done ) &
LOADPID=$!
for a in ${@:-D C D2 C2}; do
  echo "$a start $(date +%T) $(sysctl -n vm.loadavg)" >> $OUT/status
  FW_OUT=$OUT $R/venv/bin/python -I $DRV run $a > $OUT/$a.run.log 2>&1
  echo "$a exit $? $(date +%T)" >> $OUT/status
done
kill $LOADPID
echo PL9_DONE >> $OUT/status
