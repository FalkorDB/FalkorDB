#!/bin/bash
# usage: runflow.sh <on|off> <test spec>; sequential, uses flow.sh (RLTest spawns valkey, inherits env)
cd "$(dirname "$0")/../.."
export PATH="$PWD/venv/bin:$PATH"
if [[ "$1" == on ]]; then export FALKORDB_NATIVE_VECTOR=1; else unset FALKORDB_NATIVE_VECTOR; fi
RELEASE=1 VERBOSE=1 TEST="$2" PARALLELISM="--parallelism 1" ./flow.sh
