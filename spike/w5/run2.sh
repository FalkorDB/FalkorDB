#!/bin/bash
# W5: the reads-before-the-merge runs again on the same 20k in two other insert orders (seeds 1, 2),
# to see how far recall moves from one graph to another of the same settings.
cd ~/w5 && P=~/venv/bin/python N=${1:-20000}
for s in 1 2; do $P w5.py order $N $s >> run2.log 2>&1; done
for s in 1 2; do
  for c in w100 w64 w32; do W5_BATCHES=batches_s$s.txt $P w5.py hold $c $N ${c}_s$s > out/${c}_s$s.out 2>&1; echo "$c s$s exit $? $(date +%T)" >> run2.status; done
done
echo RUN2_DONE >> run2.status
