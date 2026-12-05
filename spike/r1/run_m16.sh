#!/bin/bash
# Method check against spike 5 (Mac, 200k SIFT-like d128, M 16: 1,148-1,195 B per vector settled):
# main's engine, 200k SIFT, M 16, same RSS method.
cd ~/r1 && P=~/venv/bin/python
set -e
$P r1.py start main
$P r1.py load main 200000
$P r1.py mem main m16_noindex
$P r1.py index main 16
$P r1.py mem main m16_indexed
$P r1.py stop main
echo M16_DONE
