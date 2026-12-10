#!/bin/bash
# MF Mac smoke: 200k SIFT (the 1,000 queries and their 200k truth), every driver path once: the cap
# at 1 (to make the writer wait) and at 4, each with the deletes. Not a measurement. One merge
# thread and each merge held 400 ms, so the writer outruns the merge on the Mac (at MW's settings
# every merge kept up there, and nothing was folded).
R=$(cd "$(dirname "$0")/../.." && pwd); M=/private/tmp/claude-501/s/569783219485/scratchpad/mfmac
export MF_MERGE_THREADS=1 MF_MERGE_DELAY_MS=400 MF_HOME=$M MF_N=200000 MF_OUT=$R/spike/mf/smoke_mac MF_SO=$R/target/release/libfalkordb.dylib
mkdir -p $MF_OUT; P=$R/venv/bin/python
[ -f $M/mf/texts_200000.txt ] || $P -I $R/spike/mf/mf.py prep > $MF_OUT/prep.log 2>&1
for x in fc1 f4; do
  $P -I $R/spike/mf/mf.py run $x $x del > $MF_OUT/$x.run.log 2>&1; echo "$x exit $? $(date +%T)" >> $MF_OUT/status
done
echo SMOKE_DONE >> $MF_OUT/status
