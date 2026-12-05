#!/bin/bash
# MW on lab-mw-arm: B0's setup; SIFT from the copied tarball (prep to npy); build today's engine (add693e1a)
# from git archive plus deps/ (no .git, no RediSearch/bin); AppleDouble ._* files deleted first (P1's trap).
O=~/mw/out; mkdir -p $O
bash ~/b0/setup.sh > $O/setup.log 2>&1
echo "setup $(date +%T)" >> $O/setup.status
( cd ~/data && tar xzf sift.tar.gz && ls sift && cd ~/b0 && ~/venv/bin/python b0.py prep \
  && echo "data $(date +%T)" >> $O/setup.status || echo "data FAILED" >> $O/setup.status ) > $O/data.log 2>&1 &
export PATH=$HOME/.cargo/bin:$PATH CC=clang-23 CXX=clang++-23
cd ~/main && tar xzf ~/b0/main.tar.gz && tar xzf ~/b0/deps.tar.gz && find ~/main/deps -name '._*' -type f -delete
s=$(date +%s); cargo build --release > $O/build_main.log 2>&1
echo "main exit $? secs $(( $(date +%s) - s )) $(date +%T)" >> $O/setup.status
wait
echo SETUP_MAIN_DONE >> $O/setup.status
