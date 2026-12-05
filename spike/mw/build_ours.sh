#!/bin/bash
# MW on lab-mw-arm: build ours (the MW commit) from git archive plus deps/, after main's build (it reuses
# main's native-deps cache).
O=~/mw/out
until grep -q SETUP_MAIN_DONE $O/setup.status 2>/dev/null; do sleep 5; done
export PATH=$HOME/.cargo/bin:$PATH CC=clang-23 CXX=clang++-23
cd ~/ours && tar xzf ~/b0/ours.tar.gz && tar xzf ~/b0/deps.tar.gz && find ~/ours/deps -name '._*' -type f -delete
s=$(date +%s); cargo build --release > $O/build_ours.log 2>&1
echo "ours exit $? secs $(( $(date +%s) - s )) $(date +%T)" >> $O/setup.status
echo BUILD_OURS_DONE >> $O/setup.status
