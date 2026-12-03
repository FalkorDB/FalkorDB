#!/bin/bash
unset VIRTUAL_ENV
C=/Users/gabriel/work/Falkor-dev/bin/macos-arm64v8-release/falkordb.so
R="uv run -q --project bench --group soak python spike/ftspike_e2e.py"
O=.handover/results
#$R --engine c --module $C --port 6441 --out $O/e2e_c.json > $O/e2e_c.log 2>&1
for s in 16384 65536 262144; do $R --engine rust --backend hybrid --seal $s --port 6442 --out $O/e2e_hybrid_$s.json > $O/e2e_hybrid_$s.log 2>&1; done
$R --engine rust --backend imbl --seal 65536 --port 6443 --out $O/e2e_imbl_65536.json > $O/e2e_imbl_65536.log 2>&1
echo done
