#!/bin/bash
# R1, ours (native index). Leaves the server running for R2.
N0=${N0:-990000}; N1=$((N0 + 10000))
cd ~/r1 && P=~/venv/bin/python
set -e
$P r1.py start ours
$P r1.py load ours $N0
$P r1.py mem ours noindex
$P r1.py index ours
$P r1.py mem ours indexed
$P r1.py writes ours $N0 $N1
$P r1.py mem ours written
$P r1.py reads ours del0 $N1
$P r1.py delete ours $N0 2
$P r1.py reads ours del2 $N1
$P r1.py delete ours $N0 5
$P r1.py mem ours deleted5
$P r1.py reads ours del5 $N1
$P r1.py mem ours final
echo OURS_DONE
