#!/bin/sh
# Fail the build if any global in our zstd escaped the FDB_ rename.
#
# This is the check, not the rename. GraphBLAS links its own zstd and leaves its
# internals unprefixed, so an escapee is either a duplicate-symbol link error or
# - worse - a silent merge with GraphBLAS's copy. A name-shaped search cannot
# find these: three of the four that actually collide (FSE_isError, HUF_isError,
# g_debuglevel) do not contain the string "zstd".
#
# [TDSBC] rather than [TDSB]: a common symbol is class 'C' and merges instead of
# erroring, which is how g_ZSTD_threading_useless_symbol went unnoticed once.
#
# usage: check_symbols.sh <path to libfdb_zstd.a>
set -eu
LIB="${1:?library path}"

globals=$(nm -g "$LIB" | awk '$2 ~ /^[TDSBC]$/ { print $3 }' | sed 's/^_//' | sort -u)

# A check that reads nothing finds nothing, and a missing nm or an unreadable
# archive would otherwise report success. Our own ZSTD_compress is always in
# there, so seeing no renamed symbol at all means the check did not run.
if ! echo "$globals" | grep -q '^FDB_ZSTD_compress$'; then
    echo "" >&2
    echo "zstd symbol check could not read $LIB: nm listed no FDB_ZSTD_compress," >&2
    echo "so the check did not run. Refusing to report success." >&2
    echo "" >&2
    exit 1
fi

escapees=$(echo "$globals" | grep -v '^FDB_' || true)

if [ -n "$escapees" ]; then
    echo "" >&2
    echo "zstd symbol check FAILED: these globals are not FDB_-prefixed," >&2
    echo "so they can collide with the zstd GraphBLAS links:" >&2
    echo "$escapees" | sed 's/^/    /' >&2
    echo "" >&2
    echo "Add each to src/util/zstd/zstd_symbols.h, or exclude the source that" >&2
    echo "defines it. See src/util/zstd/PROVENANCE.md." >&2
    echo "" >&2
    exit 1
fi

echo "zstd symbol check: every global is FDB_-prefixed"
