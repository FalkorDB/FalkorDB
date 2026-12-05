#!/bin/bash
# R1, main's engine (RediSearch vector index), INDEX_WORKER_THREADS default (0). N0 = nodes before the index.
N0=${N0:-990000}; N1=$((N0 + 10000))
cd ~/r1 && P=~/venv/bin/python
set -e
$P r1.py start main
$P r1.py load main $N0
$P r1.py mem main noindex
$P r1.py index main
$P r1.py mem main indexed
$P r1.py writes main $N0 $N1
$P r1.py mem main written
$P r1.py reads main del0 $N1
$P r1.py delete main $N0 2
$P r1.py reads main del2 $N1
$P r1.py delete main $N0 5
$P r1.py mem main deleted5
$P r1.py reads main del5 $N1
$P r1.py mem main final
$P r1.py stop main
rm -f ~/r1/main.dead
echo MAIN_DONE
