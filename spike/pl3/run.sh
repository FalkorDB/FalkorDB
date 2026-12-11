#!/bin/bash
# PL3 (#4030) on the Mac: PL3 arms and a same-session control (WC's driver: design B without the
# pipeline, B1), interleaved, one server each; the load average every 10 s.
R=$(cd "$(dirname "$0")/../.." && pwd)
export MF_HOME=/private/tmp/claude-501/s/569783219485/scratchpad/fw
export WC_HOME=/private/tmp/claude-501/s/569783219485/scratchpad/wc
# The arms' module: a copy of the 35de90501 build, so arms queued behind a rebuild run the same
# bytes; PL3_SO overrides it (the delayed-fold arm runs the build after it).
export MF_SO=${PL3_SO:-/private/tmp/claude-501/s/569783219485/scratchpad/pl3/libfalkordb.35de90501.dylib}
OUT=$R/spike/pl3/out
mkdir -p $OUT $OUT/wc
( while true; do echo "$(date +%T) $(sysctl -n vm.loadavg)" >> $OUT/load.log; sleep 10; done ) &
LOADPID=$!
for a in ${@:-P1 B1 P2 PS}; do
  echo "$a start $(date +%T) $(sysctl -n vm.loadavg)" >> $OUT/status
  case $a in
    S0|S1|B0|B1) FW_OUT=$OUT/wc $R/venv/bin/python -I $R/spike/wc/wc.py run $a > $OUT/wc/$a.run.log 2>&1 ;;
    *) FW_OUT=$OUT $R/venv/bin/python -I $R/spike/pl3/pl3.py run $a > $OUT/$a.run.log 2>&1 ;;
  esac
  echo "$a exit $? $(date +%T)" >> $OUT/status
done
kill $LOADPID
echo PL3_DONE >> $OUT/status
