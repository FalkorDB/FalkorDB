#!/bin/bash
# B0 on the VM: bash run.sh <phase> [arg]; writes "<phase> exit <code>" to ~/b0/run.status.
#   A  start m0, m4, ours; load 1M into each in parallel; RSS with no index
#   B  CREATE INDEX one server at a time (ours, m0, m4), RSS after each
#   C  reads, 3 rounds alternating m0 and ours; then one round of m4, which is then stopped
#   D  ours: second graph, index on the empty graph, 1M by UNWINDs (4 merge threads); reads
#   E  m0: the same, stopped after <arg> seconds; reads only if all 1M went in
cd ~/b0 && P=~/venv/bin/python
ph=$1
(
set -e
case $ph in
A)
  for s in m0 m4 ours; do $P b0.py start $s; done
  for s in m0 m4 ours; do $P b0.py load $s > out/load_$s.out 2>&1 & done; wait
  for s in m0 m4 ours; do $P b0.py mem $s noindex > out/mem_$s.out 2>&1 & done; wait
  ;;
B)
  for s in ours m0 m4; do $P b0.py index $s; $P b0.py mem $s indexed; done
  ;;
C)
  for r in 1 2 3; do
    if [ $((r % 2)) = 1 ]; then order="m0 ours"; else order="ours m0"; fi
    for s in $order; do $P b0.py reads $s b0 r$r; done
  done
  $P b0.py reads m4 b0 r1
  $P b0.py stop m4
  ;;
D)
  $P b0.py ingest ours ${2:-3600}
  $P b0.py mem ours ingested b0,ing
  $P b0.py reads ours ing ing1
  ;;
E)
  $P b0.py ingest m0 ${2:-3600}
  $P b0.py mem m0 ingested b0,ing
  if grep '"phase": "ingest"' out/m0.jsonl | tail -1 | grep -q '"done": 1000000'; then $P b0.py reads m0 ing ing1; fi
  ;;
esac
)
echo "$ph exit $? $(date +%T)" >> ~/b0/run.status
