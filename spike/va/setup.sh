#!/bin/bash
# VA on lab-va-arm: B0's setup plus linux-perf; build today's engine (add693e1a) first (it fills the
# native-deps cache), then "before" (60b3a2cc1) and "change 1" in parallel, each from git archive plus
# deps/ (AppleDouble ._* files deleted first: P1's trap). 200k ground truth by brute force.
O=~/va/out; mkdir -p $O
bash ~/va/b0setup.sh > $O/setup.log 2>&1
sudo DEBIAN_FRONTEND=noninteractive apt-get install -y -q linux-perf >> $O/setup.log 2>&1
echo "setup $(date +%T)" >> $O/setup.status
( ~/venv/bin/python ~/va/va.py truth > $O/truth.log 2>&1 && echo "truth $(date +%T)" >> $O/setup.status ) &
export PATH=$HOME/.cargo/bin:$PATH CC=clang-23 CXX=clang++-23
b() {  # b <name> <tarball>
  mkdir -p ~/$1 && cd ~/$1 && tar xzf ~/va/$2 && tar xzf ~/va/deps.tar.gz && find ~/$1/deps -name '._*' -type f -delete
  local s=$(date +%s); cargo build --release > $O/build_$1.log 2>&1
  echo "$1 exit $? secs $(( $(date +%s) - s )) $(date +%T)" >> $O/setup.status
}
b today main.tar.gz
b before before.tar.gz &
b change1 change1.tar.gz &
wait
echo SETUP_DONE >> $O/setup.status
