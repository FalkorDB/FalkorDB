#!/bin/bash
# R768 on lab-r768-arm: build ours (git archive d264fa4f9) then rel (tag v6.2.1, 617955cf6607), each
# with AR's deps.tar.gz (identical gitlinks and lock, so rel reuses the native-deps cache), release
# profile, clang-23 and rustc 1.100, as AR's build.sh. AppleDouble files deleted. sha256 of each .so.
O=~/r768/out; mkdir -p $O ~/ours ~/rel
export PATH=$HOME/.cargo/bin:$PATH CC=clang-23 CXX=clang++-23
for t in ours rel; do
  cd ~/$t && tar xzf ~/r768/$t.tar.gz && tar xzf ~/r768/deps.tar.gz && find ~/$t -name '._*' -type f -delete
  s=$(date +%s); cargo build --release > $O/build_$t.log 2>&1
  echo "$t exit $? secs $(( $(date +%s) - s )) $(date +%T)" >> $O/build.status
  sha256sum ~/$t/target/release/libfalkordb.so >> $O/so.sha256
done
echo BUILD_DONE >> $O/build.status
