#!/bin/bash
# B0: run D then E once C has finished.
cd ~/b0
until grep -q "^C exit" run.status; do sleep 5; done
bash run.sh D 2400
bash run.sh E 3000
echo CHAIN_DONE
