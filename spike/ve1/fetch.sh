#!/bin/bash
# VE1: copy every output back from lab-ve1-arm and check it by sha256: on the VM the per-query
# latencies (lat_*.npy) and the build logs go into gzipped tars, the rest into one tar; both are
# hashed there, copied, hashed here and compared, then unpacked into spike/ve1/out/vm/.
D=$(cd "$(dirname "$0")" && pwd)
mkdir -p $D/out/vm
$D/vm.sh 'cd ~/ve1 && tar czf ~/ve1_lat.tgz out/lat_*.npy && tar czf ~/ve1_out.tgz --exclude="out/lat_*.npy" out smoke && sha256sum ~/ve1_lat.tgz ~/ve1_out.tgz' > $D/out/vm/sha256.remote || exit 1
$D/down.sh '~/ve1_lat.tgz' $D/out/vm/ && $D/down.sh '~/ve1_out.tgz' $D/out/vm/ || exit 1
( cd $D/out/vm && shasum -a 256 ve1_lat.tgz ve1_out.tgz ) > $D/out/vm/sha256.local
paste <(awk '{print $1}' $D/out/vm/sha256.remote) <(awk '{print $1, $2}' $D/out/vm/sha256.local) | awk '{print ($1==$2 ? "match" : "MISMATCH"), $3}' | tee $D/out/vm/sha256.check
grep -q MISMATCH $D/out/vm/sha256.check && exit 2
cd $D/out/vm && tar xzf ve1_out.tgz && echo unpacked
