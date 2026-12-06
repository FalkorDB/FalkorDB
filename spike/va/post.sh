#!/bin/bash
# VA after the rounds: profiles, then the flat-copy CONTROL (never ours), then the SET / read checks (they
# change the graphs, so they run last on these servers).
cd ~/va
until grep -q ROUNDS_DONE out/rounds.status; do sleep 5; done
bash chain.sh prof before change1 change12 today
bash vflat.sh 3 before change1 change12
bash chain.sh setget before change1 change12 today
echo "POST_DONE $(date +%T)" >> out/chain.status
