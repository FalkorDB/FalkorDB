#!/bin/bash
# PL10 (#4030) on the Mac: the decided writer rule (C) plus the inline rule on a master and its
# replica, one pair at a time; the load average every 10 s. Never edit this file while a runner is
# using it (bash reads it as it goes): copy it and run the copy.
R=/Users/dvirdukhan/Code/worktrees/FalkorDB/vector-engine-spike/FalkorDB
export MF_HOME=/private/tmp/claude-501/s/569783219485/scratchpad/fw
# The arms' module: a copy of the PL10 build, so every arm runs the same bytes.
export MF_SO=${PL10_SO:?set PL10_SO}
export PL10_GT40=${PL10_GT40:?set PL10_GT40 to the top-40 ground truth}
OUT=${PL10_OUT:-$R/spike/pl10/out}
DRV=${PL10_DRV:?set PL10_DRV to a copy of pl10.py}
mkdir -p $OUT
( while true; do echo "$(date +%T) $(sysctl -n vm.loadavg)" >> $OUT/load.log; sleep 10; done ) &
LOADPID=$!
for a in ${@:-R}; do
  echo "$a start $(date +%T) $(sysctl -n vm.loadavg)" >> $OUT/status
  FW_OUT=$OUT $R/venv/bin/python -I $DRV run $a > $OUT/$a.run.log 2>&1
  echo "$a exit $? $(date +%T)" >> $OUT/status
done
kill $LOADPID
echo PL10_DONE >> $OUT/status
