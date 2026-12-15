#!/bin/bash
# VE1 (#4030) on lab-ve1-arm: RUNS runs (default 2). Each run: S (ours, FALKORDB_VE1_STORE=1), A (ours,
# no switch) and R (v6.2.1, 0 workers) started fresh together; the three loads in parallel (each its
# own writer, AR2's 1,000 writes of UNWIND 1,000); then ROUNDS read rounds (default 3) in the order
# S A R, one server at a time (rounds numbered across runs); memory after the reads; stop. The load
# average every 10 s. Never edit this file while it runs.
export VE1_SO_OURS=$HOME/ours/target/release/libfalkordb.so VE1_SO_REL=$HOME/rel/target/release/libfalkordb.so
OUT=$HOME/ve1/out; export VE1_OUT=$OUT; mkdir -p $OUT
P="$HOME/venv/bin/python -I $HOME/ve1/ve1.py"
( while true; do echo "$(date +%T) $(cat /proc/loadavg)" >> $OUT/load.log; sleep 10; done ) &
LOADPID=$!
st() { echo "$* $(date +%T) $(cat /proc/loadavg)" >> $OUT/status; }
R=${ROUNDS:-3}
for run in $(seq 1 ${RUNS:-2}); do
  export VE1_RUN=$run
  st "run $run start"
  $P start > $OUT/start_run$run.out 2>&1 || { st START_FAILED; kill $LOADPID; exit 1; }
  pids=""
  for a in S A R; do $P load $a > $OUT/load_${a}_run$run.out 2>&1 & pids="$pids $!"; done
  wait $pids
  st "run $run loaded"
  for k in $(seq 1 $R); do
    rnd=$(( (run - 1) * R + k ))
    for a in S A R; do
      st "reads $a r$rnd"
      $P reads $a $rnd > $OUT/reads_${a}_r$rnd.out 2>&1
      st "reads $a r$rnd exit $?"
    done
  done
  for a in S A R; do $P mem $a after_reads >> $OUT/mem_run$run.out 2>&1; done
  for a in S A R; do $P stop $a >> $OUT/stop_run$run.out 2>&1; done
  st "run $run done"
done
kill $LOADPID
st VE1_DONE
