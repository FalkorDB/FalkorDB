#!/bin/bash
# B0: build ours, then main (main reuses the native-deps cache: identical deps and lock).
export PATH=$HOME/.cargo/bin:$PATH CC=clang-23 CXX=clang++-23
for t in ours main; do
  cd ~/$t && start=$(date +%s) && cargo build --release > ~/b0/build_$t.log 2>&1
  echo "$t exit $? secs $(( $(date +%s) - start ))" >> ~/b0/build.status
done
echo BUILD_DONE >> ~/b0/build.status
