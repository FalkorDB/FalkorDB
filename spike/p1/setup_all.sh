#!/bin/bash
# P1 on lab-p1-arm: B0's setup plus linux-perf; SIFT from TEXMEX (in the background); build ours (P1's
# commit) then today's engine (add693e1a), each from git archive plus deps/ (no .git, no RediSearch/bin).
O=~/p1/out; mkdir -p $O
bash ~/b0/setup.sh > $O/setup.log 2>&1
sudo DEBIAN_FRONTEND=noninteractive apt-get install -y -q linux-perf >> $O/setup.log 2>&1
echo "setup $(date +%T)" >> $O/setup.status
( cd ~/data && wget -q ftp://ftp.irisa.fr/local/texmex/corpus/sift.tar.gz && tar xzf sift.tar.gz && ls sift \
  && cd ~/b0 && ~/venv/bin/python b0.py prep && echo "data $(date +%T)" >> $O/setup.status || echo "data FAILED" >> $O/setup.status ) > $O/data.log 2>&1 &
export PATH=$HOME/.cargo/bin:$PATH CC=clang-23 CXX=clang++-23
for t in ours main; do
  cd ~/$t && tar xzf ~/b0/$t.tar.gz && tar xzf ~/b0/deps.tar.gz
  s=$(date +%s); cargo build --release > $O/build_$t.log 2>&1
  echo "$t exit $? secs $(( $(date +%s) - s )) $(date +%T)" >> $O/setup.status
done
wait
echo SETUP_ALL_DONE >> $O/setup.status
