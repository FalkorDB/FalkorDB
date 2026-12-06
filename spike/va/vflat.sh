#!/bin/bash
# VA: the flat-copy CONTROL (a diagnostic, NEVER OURS: the design keeps no copy of the vectors).
# vflat.sh <rounds> <servers of ours...>: per round (servers rotating), per server, P1's early prefetch off
# (VP1 EARLY 0: the control ignores the guessed keys), then GRAPH.DEBUG VFLAT 0 (ours, the store), 1 (the
# control: distances from the flat copy, no store chain), 2 (the control: the store chain walked to the
# Value, the data read from the flat copy); 5,000 queries at ef 30 and 40 each. Today's ef 40 once per round.
# Restores VFLAT 0 and EARLY 2 at the end.
cd ~/va && P="$HOME/venv/bin/python va.py"
declare -A PORT=([today]=26801 [before]=26802 [change1]=26803 [change12]=26804)
R=$1; shift; srv=("$@"); n=${#srv[@]}
for s in "${srv[@]}"; do redis-cli -p ${PORT[$s]} GRAPH.DEBUG VP1 EARLY 0 > /dev/null; done
for r in $(seq 1 $R); do
  for k in $(seq 0 $((n - 1))); do
    s=${srv[$(( (k + r) % n ))]}
    for m in 0 1 2; do
      redis-cli -p ${PORT[$s]} GRAPH.DEBUG VFLAT $m > /dev/null
      $P loop $s 30 500 > /dev/null
      for ef in 30 40; do $P lat $s $ef 5000 f${m}_r$r > /dev/null; done
    done
    redis-cli -p ${PORT[$s]} GRAPH.DEBUG VFLAT 0 > /dev/null
  done
  $P lat today 40 5000 f_today_r$r > /dev/null
  echo "vflat round $r $(date +%T)" >> out/vflat.status
done
for s in "${srv[@]}"; do redis-cli -p ${PORT[$s]} GRAPH.DEBUG VFLAT 0 > /dev/null; redis-cli -p ${PORT[$s]} GRAPH.DEBUG VP1 EARLY 2 > /dev/null; done
echo VFLAT_DONE >> out/vflat.status
