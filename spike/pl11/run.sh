#!/bin/bash
# PL11 (#4030) on the Mac: option (b), the master ships its built graphs in the write's effect and
# the replica installs them; one master + replica pair at a time; the load average every 10 s.
# Never edit this file while a runner is using it (bash reads it as it goes): copy it and run the copy.
R=/Users/dvirdukhan/Code/worktrees/FalkorDB/vector-engine-spike/FalkorDB
export MF_HOME=/private/tmp/claude-501/s/569783219485/scratchpad/fw
# The arms' module: a copy of the PL11 build, so every arm runs the same bytes.
export MF_SO=${PL11_SO:?set PL11_SO}
export PL11_GT40=${PL11_GT40:?set PL11_GT40 to the top-40 ground truth}
OUT=${PL11_OUT:-$R/spike/pl11/out}
DRV=${PL11_DRV:?set PL11_DRV to a copy of pl11.py}
mkdir -p $OUT
( while true; do echo "$(date +%T) $(sysctl -n vm.loadavg)" >> $OUT/load.log; sleep 10; done ) &
LOADPID=$!
for a in ${@:-R2 B}; do
  echo "$a start $(date +%T) $(sysctl -n vm.loadavg)" >> $OUT/status
  FW_OUT=$OUT $R/venv/bin/python -I $DRV run $a > $OUT/$a.run.log 2>&1
  echo "$a exit $? $(date +%T)" >> $OUT/status
done
kill $LOADPID
echo PL11_DONE >> $OUT/status
