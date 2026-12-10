#!/bin/bash
# MF on lab-mf-arm: build ours (the MF commit) from git archive plus deps/ (no .git, no RediSearch/bin;
# AppleDouble ._* files deleted first: P1's trap).
O=~/mf/out; mkdir -p $O ~/ours
export PATH=$HOME/.cargo/bin:$PATH CC=clang-23 CXX=clang++-23
cd ~/ours && tar xzf ~/mf/ours.tar.gz && tar xzf ~/mf/deps.tar.gz && find ~/ours/deps -name '._*' -type f -delete
s=$(date +%s); cargo build --release > $O/build_ours.log 2>&1
echo "ours exit $? secs $(( $(date +%s) - s )) $(date +%T)" >> $O/setup.status
echo BUILD_OURS_DONE >> $O/setup.status
