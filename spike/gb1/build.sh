#!/bin/bash
# GB1 on lab-gb1-arm: the spike source (git archive of the spike branch) plus deps/, then the
# release test binary.
export PATH=$HOME/.cargo/bin:$PATH CC=clang-23 CXX=clang++-23
mkdir -p ~/gb1/src && cd ~/gb1/src && { [ -f Cargo.toml ] || { tar xzf ~/gb1/src.tar.gz && tar xzf ~/gb1/deps.tar.gz; }; }
mkdir -p .handover/data && cp ~/gb1/sift128_200000_query.bin .handover/data/
# The test binary on Linux (GNU ld): graph/build.rs's -lstdc++ comes before the static C++
# archives that need it, so it is repeated at the end of the link line. RUSTFLAGS replaces the
# cargo config's Linux flag, so that is repeated too. RediSearch's coordinator and SVS leave
# libuv, spdlog and fmt symbols this test never calls: left unresolved (measurement binary only).
# graph/build.rs is not changed.
export RUSTFLAGS="-C link-arg=-Wl,--allow-multiple-definition -C link-arg=-lstdc++ -C link-arg=-Wl,--unresolved-symbols=ignore-all"
s=$(date +%s); cargo test --release -p graph --no-run > ~/gb1/build.log 2>&1
echo "build exit $? secs $(( $(date +%s) - s )) $(date +%T)" >> ~/gb1/build.status
