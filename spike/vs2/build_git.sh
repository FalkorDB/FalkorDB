#!/bin/bash
# VS2 on lab-vs2-arm: the public spike reference commit 20aa0ea9a81d34202dd5185d7a14c469b0e911a7 (deps/ at
# the same pins as the local branch) plus the two files that differ from the local VS2 commit
# (vector.rs and f32_vector.rs, uploaded gzipped, sha256 checked), then the release test binary.
export PATH=$HOME/.cargo/bin:$PATH CC=clang-23 CXX=clang++-23
cd ~/vs2 && rm -rf src && git clone -q https://github.com/FalkorDB/FalkorDB.git src && cd src && git checkout -q 20aa0ea9a81d34202dd5185d7a14c469b0e911a7 \
  && git submodule update --init --recursive -q > ~/vs2/submodules.log 2>&1
gunzip -c ~/vs2/vector.rs.gz > graph/src/index/falkordb/vector.rs
gunzip -c ~/vs2/f32_vector.rs.gz > graph/src/runtime/f32_vector.rs
mkdir -p .handover/data && gunzip -c ~/vs2/q.bin.gz > .handover/data/sift128_200000_query.bin
sha256sum graph/src/index/falkordb/vector.rs graph/src/runtime/f32_vector.rs .handover/data/sift128_200000_query.bin > ~/vs2/src.sha
git submodule status > ~/vs2/submodule.status
# As VS1's build.sh: -lstdc++ last on the link line, the cargo config's Linux flag repeated, the
# coordinator's unused libuv/spdlog/fmt symbols left unresolved (measurement binary only).
export RUSTFLAGS="-C link-arg=-Wl,--allow-multiple-definition -C link-arg=-lstdc++ -C link-arg=-Wl,--unresolved-symbols=ignore-all"
s=$(date +%s); cargo test --release -p graph --no-run > ~/vs2/build.log 2>&1
echo "build exit $? secs $(( $(date +%s) - s )) $(date +%T)" >> ~/vs2/build.status
