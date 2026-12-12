#!/bin/bash
# R768: the parquet files to npy, the ground-truth check, then the UNWIND texts.
O=~/r768/out
for s in prep gtcheck texts; do
  ~/venv/bin/python -I ~/r768/prep.py $s >> $O/data.log 2>&1
  echo "$s exit $? $(date +%T)" >> $O/data.status
done
echo DATA_DONE >> $O/data.status
