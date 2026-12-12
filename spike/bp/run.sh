#!/bin/bash
# BP (#4030) on the Mac: the arms named, one server at a time, in the order given; the load
# average every 10 s. Never edit this file while a runner is using it (bash reads it as it goes):
# copy it and run the copy.
R=/Users/dvirdukhan/Code/worktrees/FalkorDB/vector-engine-spike/FalkorDB
export BP_SO=${BP_SO:?set BP_SO}
export BP_OUT=${BP_OUT:-$R/spike/bp/out}
DRV=${BP_DRV:?set BP_DRV to a copy of bp.py}
mkdir -p $BP_OUT
( while true; do echo "$(date +%T) $(sysctl -n vm.loadavg)" >> $BP_OUT/load.log; sleep 10; done ) &
LOADPID=$!
for a in "$@"; do
  echo "$a start $(date +%T) $(sysctl -n vm.loadavg)" >> $BP_OUT/status
  $R/venv/bin/python -I $DRV run $a > $BP_OUT/$a.run.log 2>&1
  echo "$a exit $? $(date +%T)" >> $BP_OUT/status
done
kill $LOADPID
echo BP_DONE >> $BP_OUT/status
