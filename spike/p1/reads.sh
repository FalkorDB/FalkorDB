#!/bin/bash
# P1 reads on lab-p1-arm: G1's 200k setup (spike/g1/small.py: so = ours at P1's commit, 26613; sm = today's
# engine add693e1a, 26611), graph s200k, already loaded. One client, one run at a time.
#   reads.sh sweep D...   ef 40, 5,000 queries, early depth D with stamps on and off (picks the depth)
#   reads.sh prof2 D      the ef 40 profiles again in reverse order (repeatability)
#   reads.sh profd D...   ef 40 profiles with both steps on at each early depth D
#   reads.sh rounds D     2 interleaved rounds of off / s / e / es (e = depth D) at ef 10 / 40 / 100,
#                         10,000 queries, then today's engine; then one cpu-clock profile per setting at ef 40
cd ~/g1 && P=~/venv/bin/python O=~/p1/out && mkdir -p $O
vp1() { redis-cli -p 26613 GRAPH.DEBUG VP1 EARLY $1 > /dev/null; redis-cli -p 26613 GRAPH.DEBUG VP1 STAMPS $2 > /dev/null; }
set_cfg() { case $1 in off) vp1 0 0;; s) vp1 0 1;; e) vp1 $D 0;; es) vp1 $D 1;; esac; }
srvpid() { sudo ss -ltnp "sport = :$1" | grep -o 'pid=[0-9]*' | head -1 | cut -d= -f2; }
prof() {  # prof <port> <tag> <ef>: cpu-clock 10 kHz over 5,000 queries, flat report for cats.py
  local pid=$(srvpid $1)
  sudo perf record -e cpu-clock -F 10000 -p $pid -o $O/perf_$2.data > $O/perf_$2.rec.log 2>&1 &
  local pp=$!; sleep 1
  $P g1.py lat $1 s200k $3 0 5000 1 prof_$2 >> $O/reads.log
  sudo kill -INT $pp; wait $pp 2>/dev/null; sleep 0.5
  sudo perf report -i $O/perf_$2.data --sort dso,sym -n --stdio 2> /dev/null > $O/perf_$2_full.txt
  $P ~/p1/cats.py $O/perf_$2_full.txt 5000 > $O/cats_$2.txt
  sudo rm -f $O/perf_$2.data
}
if [ "$1" = prof2 ]; then  # prof2 D: the profiles again, reverse order, tags *_p2
  D=$2
  prof 26611 main_p2 40
  for c in es e s off; do set_cfg $c; prof 26613 ${c}_d${D}_p2 40; done
  vp1 0 0; echo PROF2_DONE >> $O/reads.status; exit
fi
if [ "$1" = profd ]; then  # profd D...: ef 40 profiles of both steps at each early depth D
  shift
  for D in "$@"; do vp1 $D 1; prof 26613 es_d${D}_pd 40; done
  vp1 0 0; echo PROFD_DONE >> $O/reads.status; exit
fi
if [ "$1" = sweep ]; then
  shift
  for D in 0 "$@"; do
    for s in 0 1; do vp1 $D $s; $P g1.py lat 26613 s200k 40 0 5000 1 sweep_e${D}_s$s >> $O/reads.log; done
  done
  echo SWEEP_DONE >> $O/reads.status; exit
fi
D=$2
for r in 1 2; do
  if [ $r = 1 ]; then order="off s e es"; else order="es e s off"; fi
  for c in $order; do
    set_cfg $c
    for ef in 10 40 100; do $P g1.py lat 26613 s200k $ef 0 10000 1 p1_${c}_d${D}_r$r >> $O/reads.log; done
  done
  for ef in 10 40 100; do $P g1.py lat 26611 s200k $ef 0 10000 1 p1_main_r$r >> $O/reads.log; done
  echo "round $r $(date +%T)" >> $O/reads.status
done
for c in off s e es; do set_cfg $c; prof 26613 ${c}_d$D 40; done
prof 26611 main 40
vp1 0 0
echo ROUNDS_DONE >> $O/reads.status
