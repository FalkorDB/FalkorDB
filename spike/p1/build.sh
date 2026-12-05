#!/bin/bash
# P1: build ours then today's engine (main reuses the native-deps cache). deps/ was tarred on macOS: its
# AppleDouble ._* files are deleted first (they broke the first GraphBLAS build).
export PATH=$HOME/.cargo/bin:$PATH CC=clang-23 CXX=clang++-23
for t in ours main; do
  find ~/$t/deps -name '._*' -type f -delete
  cd ~/$t && s=$(date +%s) && cargo build --release > ~/p1/out/build_$t.log 2>&1
  echo "$t exit $? secs $(( $(date +%s) - s )) $(date +%T)" >> ~/p1/out/build.status
done
echo BUILD_DONE >> ~/p1/out/build.status
