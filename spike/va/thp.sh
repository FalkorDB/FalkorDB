#!/bin/bash
# VA with THP on: after post.sh, stop the four servers, start them again with `--disable-thp no` (the
# kernel's THP is `always`), load 200k and index each, then 2 interleaved rounds. Rows go to va_thp.jsonl.
cd ~/va && P="$HOME/venv/bin/python va.py"
until grep -q POST_DONE out/chain.status; do sleep 5; done
for s in today before change1 change12; do $P stop $s > /dev/null; done
sleep 2
export VA_THP=1 VA_JSONL=va_thp.jsonl
bash chain.sh up today before change1 change12
bash rounds.sh 1 2 today before change1 change12
echo "THP_DONE $(date +%T)" >> out/chain.status
