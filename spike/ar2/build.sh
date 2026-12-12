#!/bin/bash
# AR2 on lab-ar2-arm: build ours (git archive d264fa4f9, PL10's head, spike/ left out of the archive)
# then rel (tag v6.2.1, 617955cf6607), each from git archive plus the same deps/ (identical gitlinks and
# lock, so rel reuses the native-deps cache). AppleDouble files deleted. Then each .so's sha256, and
# a check that ours has the new code (the strings inline_none and precommit).
O=~/ar2/out; mkdir -p $O ~/ours ~/rel
export PATH=$HOME/.cargo/bin:$PATH CC=clang-23 CXX=clang++-23
{ clang-23 --version | head -1; rustc --version; cargo --version; } > $O/toolchain.txt 2>&1
for t in ours rel; do
  cd ~/$t && tar xzf ~/ar2/$t.tar.gz && tar xzf ~/ar2/deps.tar.gz && find ~/$t -name '._*' -type f -delete
  s=$(date +%s); cargo build --release > $O/build_$t.log 2>&1
  echo "$t exit $? secs $(( $(date +%s) - s )) $(date +%T)" >> $O/setup.status
done
sha256sum ~/ours/target/release/libfalkordb.so ~/rel/target/release/libfalkordb.so > $O/so.sha256
for t in ours rel; do
  for s in inline_none precommit; do
    echo "$t $s $(grep -c -a "$s" ~/$t/target/release/libfalkordb.so)" >> $O/so.strings
  done
done
echo BUILD_DONE >> $O/setup.status
