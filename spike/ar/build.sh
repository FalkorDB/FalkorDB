#!/bin/bash
# AR on lab-ar-arm: build ours (spike e1beac0a2) then rel (tag v6.2.1), each from git archive plus the
# same deps/ (identical gitlinks and lock, so rel reuses the native-deps cache). AppleDouble files deleted.
O=~/ar/out; mkdir -p $O ~/ours ~/rel
export PATH=$HOME/.cargo/bin:$PATH CC=clang-23 CXX=clang++-23
for t in ours rel; do
  cd ~/$t && tar xzf ~/ar/$t.tar.gz && tar xzf ~/ar/deps.tar.gz && find ~/$t -name '._*' -type f -delete
  s=$(date +%s); cargo build --release > $O/build_$t.log 2>&1
  echo "$t exit $? secs $(( $(date +%s) - s )) $(date +%T)" >> $O/setup.status
done
echo BUILD_DONE >> $O/setup.status
