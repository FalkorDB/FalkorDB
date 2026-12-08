#!/bin/bash
# GB1 on lab-gb1-arm: uploading from the Mac ran at 16-28 KB/s, so the VM fetches the source itself:
# the public spike reference commit 20aa0ea9a81d34202dd5185d7a14c469b0e911a7 (deps/ at the same pins as the local branch) plus the one
# file that differs from the local GB1 commit (vector.rs, uploaded), then the release test binary.
export PATH=$HOME/.cargo/bin:$PATH CC=clang-23 CXX=clang++-23
cd ~/gb1 && rm -rf src && git clone -q https://github.com/FalkorDB/FalkorDB.git src && cd src && git checkout -q 20aa0ea9a81d34202dd5185d7a14c469b0e911a7 \
  && git submodule update --init --recursive -q > ~/gb1/submodules.log 2>&1
gunzip -c ~/gb1/vector.rs.gz > graph/src/index/falkordb/vector.rs
mkdir -p .handover/data && gunzip -c ~/gb1/q.bin.gz > .handover/data/sift128_200000_query.bin
sha256sum graph/src/index/falkordb/vector.rs .handover/data/sift128_200000_query.bin > ~/gb1/src.sha
git submodule status > ~/gb1/submodule.status
# As VS1's build.sh: -lstdc++ last on the link line, the cargo config's Linux flag repeated, the
# coordinator's unused libuv/spdlog/fmt symbols left unresolved (measurement binary only).
export RUSTFLAGS="-C link-arg=-Wl,--allow-multiple-definition -C link-arg=-lstdc++ -C link-arg=-Wl,--unresolved-symbols=ignore-all"
s=$(date +%s); cargo test --release -p graph --no-run > ~/gb1/build.log 2>&1
echo "build exit $? secs $(( $(date +%s) - s )) $(date +%T)" >> ~/gb1/build.status
