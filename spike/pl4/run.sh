#!/bin/bash
# PL4 (#4030) on the Mac: mode 4 and design B, interleaved, one server each, one at a time; the
# load average every 10 s. Never edit this file while a runner is using it (bash reads it as it
# goes): copy it and run the copy.
R=$(cd "$(dirname "$0")/../.." && pwd)
export MF_HOME=/private/tmp/claude-501/s/569783219485/scratchpad/fw
export WC_HOME=/private/tmp/claude-501/s/569783219485/scratchpad/wc
# The arms' module: a copy of the be19aa487 build, so every arm runs the same bytes.
export MF_SO=${PL4_SO:-/private/tmp/claude-501/s/569783219485/scratchpad/pl4/libfalkordb.be19aa487.dylib}
OUT=$R/spike/pl4/out
mkdir -p $OUT
( while true; do echo "$(date +%T) $(sysctl -n vm.loadavg)" >> $OUT/load.log; sleep 10; done ) &
LOADPID=$!
for a in ${@:-M1 B1 M1b B1b M2 B2 MS BS}; do
  echo "$a start $(date +%T) $(sysctl -n vm.loadavg)" >> $OUT/status
  FW_OUT=$OUT $R/venv/bin/python -I $R/spike/pl4/pl4.py run $a > $OUT/$a.run.log 2>&1
  echo "$a exit $? $(date +%T)" >> $OUT/status
done
kill $LOADPID
echo PL4_DONE >> $OUT/status
