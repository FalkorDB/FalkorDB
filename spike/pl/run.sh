#!/bin/bash
# PL (#4030) on the Mac: arms in order (default S1 S2 B1 B2 L), one server each; the load average
# every 10 s into load.log. MF_HOME holds FW's 1M data; WC_HOME spike/wc/prep.py's output.
R=$(cd "$(dirname "$0")/../.." && pwd)
export MF_HOME=/private/tmp/claude-501/s/569783219485/scratchpad/fw
export WC_HOME=/private/tmp/claude-501/s/569783219485/scratchpad/wc
export MF_SO=$R/target/release/libfalkordb.dylib FW_OUT=$R/spike/pl/out
mkdir -p $FW_OUT
( while true; do echo "$(date +%T) $(sysctl -n vm.loadavg)" >> $FW_OUT/load.log; sleep 10; done ) &
LOADPID=$!
for a in ${@:-S1 S2 B1 B2 L}; do
  echo "$a start $(date +%T)" >> $FW_OUT/status
  $R/venv/bin/python -I $R/spike/pl/pl.py run $a > $FW_OUT/$a.run.log 2>&1
  echo "$a exit $? $(date +%T)" >> $FW_OUT/status
done
kill $LOADPID
echo PL_DONE >> $FW_OUT/status
