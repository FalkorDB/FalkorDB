#!/bin/bash
# VE1 on lab-ve1-arm: AR2's build.sh, one target per call (build.sh rel | ours): rel = tag v6.2.1
# (617955cf6607), ours = git archive of the VE1 commit (spike/ left out), each from git archive plus
# the same deps/ (identical gitlinks and lock, so the second reuses the native-deps cache).
# AppleDouble files deleted. Then the .so's sha256, and for ours a check that it has the VE1 code
# (the string FALKORDB_VE1_STORE).
O=~/ve1/out; mkdir -p $O
export PATH=$HOME/.cargo/bin:$PATH CC=clang-23 CXX=clang++-23
{ clang-23 --version | head -1; rustc --version; cargo --version; } > $O/toolchain.txt 2>&1
t=$1
mkdir -p ~/$t && cd ~/$t && tar xzf ~/ve1/$t.tar.gz && tar xzf ~/ve1/deps.tar.gz && find ~/$t -name '._*' -type f -delete
s=$(date +%s); cargo build --release > $O/build_$t.log 2>&1
echo "$t exit $? secs $(( $(date +%s) - s )) $(date +%T)" >> $O/setup.status
sha256sum ~/$t/target/release/libfalkordb.so >> $O/so.sha256
echo "$t FALKORDB_VE1_STORE $(grep -c -a FALKORDB_VE1_STORE ~/$t/target/release/libfalkordb.so)" >> $O/so.strings
echo "BUILD_DONE $t" >> $O/setup.status
