#!/bin/bash
# PL (#4030): WC's arms as same-session controls (today's design and design B without the
# pipeline, WC's settings), on the same binary, after the PL arms. Output: spike/pl/out/wc/.
R=$(cd "$(dirname "$0")/../.." && pwd)
export MF_HOME=/private/tmp/claude-501/s/569783219485/scratchpad/fw
export WC_HOME=/private/tmp/claude-501/s/569783219485/scratchpad/wc
export MF_SO=$R/target/release/libfalkordb.dylib FW_OUT=$R/spike/pl/out/wc
mkdir -p $FW_OUT
until grep -q PL_DONE $R/spike/pl/out/status; do sleep 5; done
( while true; do echo "$(date +%T) $(sysctl -n vm.loadavg)" >> $FW_OUT/load.log; sleep 10; done ) &
LOADPID=$!
for a in ${@:-S0 S1 B0 B1}; do
  echo "$a start $(date +%T)" >> $FW_OUT/status
  $R/venv/bin/python -I $R/spike/wc/wc.py run $a > $FW_OUT/$a.run.log 2>&1
  echo "$a exit $? $(date +%T)" >> $FW_OUT/status
done
kill $LOADPID
echo WC_DONE >> $FW_OUT/status
