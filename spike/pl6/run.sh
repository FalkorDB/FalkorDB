#!/bin/bash
# PL6 (#4030) on the Mac: mode 5's writer cap arms (C, N, P), interleaved, one server each, one at a time; the
# load average every 10 s. Never edit this file while a runner is using it (bash reads it as it
# goes): copy it and run the copy.
R=$(cd "$(dirname "$0")/../.." && pwd)
export MF_HOME=/private/tmp/claude-501/s/569783219485/scratchpad/fw
export WC_HOME=/private/tmp/claude-501/s/569783219485/scratchpad/wc
# The arms' module: a copy of the PL6 build, so every arm runs the same bytes.
export MF_SO=${PL6_SO:?set PL6_SO}
OUT=$R/spike/pl6/out
mkdir -p $OUT
( while true; do echo "$(date +%T) $(sysctl -n vm.loadavg)" >> $OUT/load.log; sleep 10; done ) &
LOADPID=$!
for a in ${@:-C N P Pb Cb}; do
  echo "$a start $(date +%T) $(sysctl -n vm.loadavg)" >> $OUT/status
  FW_OUT=$OUT $R/venv/bin/python -I $R/spike/pl6/pl6.py run $a > $OUT/$a.run.log 2>&1
  echo "$a exit $? $(date +%T)" >> $OUT/status
done
kill $LOADPID
echo PL6_DONE >> $OUT/status
