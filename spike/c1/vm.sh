#!/bin/bash
# C1 on the VM, after ~/g1/DONE: build ~/ours-c1 (git archive of the C1 commit + B0's clean deps),
# fresh server on 26611, load 1M as b0.py does, CREATE VECTOR INDEX with probes at 4 merge
# threads, reads at ef 10/40/100 with 1 client, stop. Progress in ~/c1/status.
set -u
export PATH=$HOME/.cargo/bin:$PATH CC=clang-23 CXX=clang++-23
S=~/c1/status
step() { echo "$(date -u +%H:%M:%S) $*" >> $S; }
mkdir -p ~/c1/out ~/ours-c1
step start
tar xzf ~/ours-c1.tgz -C ~/ours-c1 && rsync -a ~/depsrc/deps/ ~/ours-c1/deps/ || { step untar_failed; exit 1; }
cd ~/ours-c1 && t=$(date +%s) && cargo build --release > ~/c1/build.log 2>&1
rc=$?; step "build exit $rc secs $(( $(date +%s) - t ))"; [ $rc -eq 0 ] || exit 1
cd ~/c1 && PY=~/venv/bin/python
$PY c1vm.py start && step started || { step start_failed; exit 1; }
$PY c1vm.py load && step loaded || { step load_failed; $PY c1vm.py stop; exit 1; }
$PY c1vm.py index 4 && step indexed || step index_failed
$PY c1vm.py reads t4 && step reads_done || step reads_failed
$PY c1vm.py stop
step DONE
