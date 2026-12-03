#!/bin/sh
# usage: run_all.sh <corpus> [extra run.py args]   -- runs C then rust-main sequentially
cd "$(dirname "$0")"
C=${C_MODULE:?set C_MODULE to the C falkordb.so}
RS=${RUST_MODULE:?set RUST_MODULE to the Rust main libfalkordb module}
corpus=$1; shift
.venv/bin/python run.py --module "$C" --label c --corpus "$corpus" --port 6450 --out results/c-$corpus.json "$@" > work/log-c-$corpus.txt 2>&1
.venv/bin/python run.py --module "$RS" --label rust-main --corpus "$corpus" --port 6451 --out results/rust-main-$corpus.json "$@" > work/log-rust-main-$corpus.txt 2>&1
