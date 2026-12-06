#!/bin/bash
# VA read rounds on lab-va-arm: rounds.sh <first> <last> <servers...>. The servers' order rotates each
# round. Each server: a warm pass (2,000 queries at ef 40, untimed), then 10,000-query cells: today's at
# ef 30 / 40 / 50, ours at ef 20 / 30 / 40 (k = ef, the first 10 rows scored).
cd ~/va && P="$HOME/venv/bin/python va.py"
first=$1; last=$2; shift 2; srv=("$@"); n=${#srv[@]}
for r in $(seq $first $last); do
  order=()
  for k in $(seq 0 $((n - 1))); do order+=("${srv[$(( (k + r) % n ))]}"); done
  for e in "${order[@]}"; do
    $P loop $e 40 2000 > /dev/null
    if [ $e = today ]; then efs="30 40 50"; else efs="20 30 40"; fi
    for ef in $efs; do $P lat $e $ef 10000 r$r > /dev/null; done
  done
  echo "round $r ${order[*]} $(date +%T)" >> out/rounds.status
done
echo "ROUNDS_DONE $first-$last" >> out/rounds.status
