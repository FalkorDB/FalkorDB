#!/bin/bash
# VA profiles on lab-va-arm: prof.sh <srv> <ef> <tag>: cpu-clock 10 kHz over 5,000 queries, a flat report
# for G1's cats.py, and an annotate of the vector fetch (vec_f32_staged*).
cd ~/va && P="$HOME/venv/bin/python" O=~/va/out
pid=$(cat $O/$1.pid)
sudo perf record -e cpu-clock -F 10000 -p $pid -o $O/perf_$3.data > $O/perf_$3.rec.log 2>&1 &
pp=$!; sleep 1
$P va.py lat $1 $2 5000 prof_$3 > /dev/null
sudo kill -INT $pp; wait $pp 2>/dev/null; sleep 0.5
sudo perf report -i $O/perf_$3.data --sort dso,sym -n --stdio 2> /dev/null > $O/perf_$3_full.txt
$P cats.py $O/perf_$3_full.txt 5000 > $O/cats_$3.txt
for s in vec_f32_staged_ahead vec_f32_staged; do
  sym=$(grep -o "<graph::graph::attribute_store::AttributeStore>::$s[^ ]*" $O/perf_$3_full.txt | head -1)
  [ -n "$sym" ] && sudo perf annotate -i $O/perf_$3.data --stdio -s "$sym" 2> /dev/null > $O/ann_$3_$s.txt
done
sudo chown lab $O/perf_$3.data  # kept for annotate
