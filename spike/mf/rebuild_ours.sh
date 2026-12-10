#!/bin/bash
# MF on lab-mf-arm: rebuild ours from a newer git archive over the same tree (deps/ and target/ kept).
O=~/mf/out
export PATH=$HOME/.cargo/bin:$PATH CC=clang-23 CXX=clang++-23
cd ~/ours && tar xzf ~/mf/ours.tar.gz
s=$(date +%s); cargo build --release > $O/rebuild_ours.log 2>&1
echo "rebuild exit $? secs $(( $(date +%s) - s )) $(date +%T) $(sha256sum ~/mf/ours.tar.gz | cut -c1-16)" >> $O/setup.status
echo REBUILD_DONE >> $O/setup.status
