#!/bin/bash
# P1 write path on lab-p1-arm: W5's 20k ingest (W's build list = R = 64), 1 merge thread, a fresh server
# per run, 3 interleaved rounds of off / s / e / es (e = early depth $1).
cd ~/p1 && P=~/venv/bin/python N=20000 && export P1_DEPTH=${1:-6}
for r in 1 2 3; do
  if [ $((r % 2)) = 1 ]; then order="off s e es"; else order="es e s off"; fi
  for c in $order; do
    $P w5p1.py run $c $N ${c}_d${P1_DEPTH}_r$r > out/w_${c}_r$r.out 2>&1
    echo "$c r$r exit $? $(date +%T)" >> out/writes.status
  done
done
echo WRITES_DONE >> out/writes.status
