#!/bin/bash
# ST (#4030) on the Mac: PL9's arm C with the stall trace, the switch off (S) and on (A), one server
# at a time; the load average every 10 s. Never edit this file while a runner is using it (bash
# reads it as it goes): copy it and run the copy.
R=/Users/dvirdukhan/Code/worktrees/FalkorDB/vector-engine-spike/FalkorDB
export MF_HOME=/private/tmp/claude-501/s/569783219485/scratchpad/fw
export WC_HOME=/private/tmp/claude-501/s/569783219485/scratchpad/wc
export MF_SO=${ST_SO:?set ST_SO}
OUT=${ST_OUT:-$R/spike/st/out}
DRV=${ST_DRV:?set ST_DRV to a copy of st.py}
mkdir -p $OUT
( while true; do echo "$(date +%T) $(sysctl -n vm.loadavg)" >> $OUT/load.log; sleep 10; done ) &
LOADPID=$!
# The machine's top CPU users every second (who else was running during a stall).
top -l 0 -s 1 -n 12 -o cpu -stats pid,command,cpu,th,mem >> $OUT/top.log 2>/dev/null &
TOPPID=$!
for a in ${@:-S1 A1 S2 A2}; do
  echo "$a start $(date +%T) $(sysctl -n vm.loadavg)" >> $OUT/status
  FW_OUT=$OUT $R/venv/bin/python -I $DRV run $a > $OUT/$a.run.log 2>&1
  echo "$a exit $? $(date +%T)" >> $OUT/status
done
kill $LOADPID $TOPPID
echo ST_DONE >> $OUT/status
