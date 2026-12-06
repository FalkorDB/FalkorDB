#!/bin/bash
# VA on lab-va-arm. chain.sh up <servers...>: start, load 200k (in parallel), CREATE VECTOR INDEX (in
# parallel), memory rows. chain.sh prof <servers...>: profiles (ours at ef 30 and 40, today's at ef 40).
# chain.sh setget <servers...>: 10,000 single-node SETs then 10,000 reads by id, per server.
cd ~/va && P="$HOME/venv/bin/python va.py" && S=out/chain.status
what=$1; shift
case $what in
up)
  for s in "$@"; do $P start $s >> out/chain.log 2>&1; done
  for s in "$@"; do $P load $s >> out/load_$s.out 2>&1 & done; wait
  echo "loaded $* $(date +%T)" >> $S
  for s in "$@"; do $P index $s >> out/index_$s.out 2>&1 & done; wait
  echo "indexed $* $(date +%T)" >> $S ;;
prof)
  for s in "$@"; do
    if [ $s = today ]; then bash prof.sh $s 40 ${s}_ef40; else bash prof.sh $s 30 ${s}_ef30; bash prof.sh $s 40 ${s}_ef40; fi
  done
  echo "prof $* $(date +%T)" >> $S ;;
setget)
  for s in "$@"; do $P setget $s 10000 sg >> out/chain.log 2>&1; done
  echo "setget $* $(date +%T)" >> $S ;;
esac
echo "DONE $what $(date +%T)" >> $S
