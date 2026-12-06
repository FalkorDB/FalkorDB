#!/bin/bash
# VA: build "change 1+2" (git archive of the change 2 commit plus deps/), after the other builds.
O=~/va/out
until grep -q SETUP_DONE $O/setup.status 2>/dev/null; do sleep 5; done
export PATH=$HOME/.cargo/bin:$PATH CC=clang-23 CXX=clang++-23
mkdir -p ~/change12 && cd ~/change12 && tar xzf ~/va/change12.tar.gz && tar xzf ~/va/deps.tar.gz && find ~/change12/deps -name '._*' -type f -delete
s=$(date +%s); cargo build --release > $O/build_change12.log 2>&1
echo "change12 exit $? secs $(( $(date +%s) - s )) $(date +%T)" >> $O/setup.status
echo BUILD12_DONE >> $O/setup.status
