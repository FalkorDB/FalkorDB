#!/bin/bash
# FW (#4030) on the Mac: arms in order (default C S T; T1 was run after), one server each; the load average every
# 10 s into load.log. MF_HOME holds the 1M data (spike/fw/prep.py, then spike/mf/mf.py prep).
R=$(cd "$(dirname "$0")/../.." && pwd)
export MF_HOME=/private/tmp/claude-501/s/569783219485/scratchpad/fw
export MF_SO=$R/target/release/libfalkordb.dylib FW_OUT=$R/spike/fw/out
mkdir -p $FW_OUT
( while true; do echo "$(date +%T) $(sysctl -n vm.loadavg)" >> $FW_OUT/load.log; sleep 10; done ) &
LOADPID=$!
for a in ${@:-C S T}; do
  echo "$a start $(date +%T)" >> $FW_OUT/status
  $R/venv/bin/python -I $R/spike/fw/fw.py run $a > $FW_OUT/$a.run.log 2>&1
  echo "$a exit $? $(date +%T)" >> $FW_OUT/status
done
kill $LOADPID
echo FW_DONE >> $FW_OUT/status
