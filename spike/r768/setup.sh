#!/bin/bash
# R768 on lab-r768-arm: the Cohere 1M files (VectorDBBench's cohere_medium_1m, public S3) downloaded
# in the background, B0's setup (apt, clang-23, rustc 1.100, venv with numpy and redis), then psutil
# and pyarrow. Never the dataset back to the Mac.
O=~/r768/out; mkdir -p $O ~/data ~/b0
( cd ~/data && for f in shuffle_train.parquet test.parquet neighbors.parquet; do
    curl -sS --retry 5 -o $f https://s3.us-west-2.amazonaws.com/assets.zilliz.com/benchmark/cohere_medium_1m/$f \
      && echo "dl $f $(stat -c %s $f) $(date +%T)" >> $O/setup.status || echo "dl $f FAILED" >> $O/setup.status
  done; sha256sum *.parquet > $O/data.sha256; echo "DL_DONE $(date +%T)" >> $O/setup.status ) > $O/dl.log 2>&1 &
bash ~/r768/b0_setup.sh > $O/setup.log 2>&1
~/venv/bin/pip install -q psutil pyarrow >> $O/setup.log 2>&1
echo "setup $(date +%T)" >> $O/setup.status
wait
echo SETUP_DONE >> $O/setup.status
