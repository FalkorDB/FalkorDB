#!/bin/bash
# W5 on lab-b0-arm: 3 interleaved rounds of the timed runs (I1's o1 setup, W's L_build 100 / 64 / 32),
# then 3 rounds of the reads-before-the-merge runs. A fresh server per run; one run at a time.
cd ~/w5 && P=~/venv/bin/python N=${1:-20000}
for r in 1 2 3; do
  if [ $((r % 2)) = 1 ]; then order="w100 w64 w32"; else order="w32 w64 w100"; fi
  for c in $order; do $P w5.py run $c $N ${c}_r$r > out/${c}_r$r.out 2>&1; echo "$c r$r exit $? $(date +%T)" >> run.status; done
done
for r in 1 2 3; do
  if [ $((r % 2)) = 1 ]; then order="w100 w64 w32"; else order="w32 w64 w100"; fi
  for c in $order; do $P w5.py hold $c $N ${c}_h$r > out/${c}_h$r.out 2>&1; echo "$c h$r exit $? $(date +%T)" >> run.status; done
done
echo RUN_DONE >> run.status
