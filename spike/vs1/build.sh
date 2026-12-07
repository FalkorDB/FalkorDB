#!/bin/bash
# VS1 on lab-vs1-arm: the spike source (git archive of the spike branch) plus deps/, then the
# release test binary.
export PATH=$HOME/.cargo/bin:$PATH CC=clang-23 CXX=clang++-23
mkdir -p ~/vs1/src && cd ~/vs1/src && tar xzf ~/vs1/src.tar.gz && tar xzf ~/vs1/deps.tar.gz
mkdir -p .handover/data && cp ~/vs1/sift128_200000_query.bin .handover/data/
s=$(date +%s); cargo test --release -p graph --no-run > ~/vs1/build.log 2>&1
echo "build exit $? secs $(( $(date +%s) - s )) $(date +%T)" >> ~/vs1/build.status
