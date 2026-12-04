#!/bin/zsh
# Summarize a V0 log directory: spike/w3b/v0_sum.sh <dir>
cd $1
for t in t0-f0 t0-f100 t1-f0 t1-f100; do
  echo "== $t"
  echo "  3a ok $(command grep -c 'read==pre-write KNN: True' c3-$t.txt)/6, 3b ok $(command grep -c 'result id set == live set: True' c3-$t.txt)/3, $(command grep VSTATS c3-$t.txt)"
  echo "  c8: $(command grep -c MISSING c8-$t.txt) MISSING lines; $(command grep MISSING c8-$t.txt | tr '\n' ' ') $(command grep self-query c8-$t.txt)"
  echo "  c6: $(command grep -c MISSING c6-$t.txt) MISSING; $(command grep 'after deleting 500' c6-$t.txt)"
  echo "  c5: $(command grep -E 'stress|final' c5-$t.txt | tr '\n' ' ')"
  [[ -f c5u-$t.txt ]] && echo "  c5u: $(command grep -E 'stress|final' c5u-$t.txt | tr '\n' ' ')"
done
