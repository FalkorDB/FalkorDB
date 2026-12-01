#!/bin/sh
# Fail the build unless our zstd exports EXACTLY the six entry points, and
# needs nothing zstd-shaped from outside.
#
# Two assertions, and the second is the one that matters.
#
#   1. EXACTLY these six globals. Not "every global is prefixed" - that was the
#      old check, and it could only ever say that a rename had been applied to
#      whatever happened to be there. This says what the archive IS. A zstd
#      version that adds a global fails here instead of being silently
#      renamed along with everything else.
#
#   2. NOTHING zstd-shaped is left undefined. This is the silent-merge guard.
#      GraphBLAS links its own zstd and exports GB_ZSTD_* plus an unrenamed
#      ZSTD_isError, FSE_isError, HUF_isError and g_debuglevel. If our object
#      still referenced any of those from outside itself, the final link would
#      satisfy it from GraphBLAS's 1.5.5 and our calls would quietly run their
#      code. A duplicate-symbol error is loud; this is not, which is why it is
#      checked rather than reasoned about.
#
# usage: check_symbols.sh <path to the localized object or archive>
set -eu

LIB="${1:?library path}"

# Mach-O prefixes every C symbol with an underscore and ELF does not. Strip one
# only where that is what it means: stripping unconditionally would eat a real
# leading underscore on ELF and turn __stack_chk_fail into something this
# filter no longer recognises.
# Leading-double-underscore names are reserved for the implementation, so they
# are the toolchain's and never zstd's: a sanitizer build emits
# __asan_globals_registered and an __odr_asan_gen_* per global, a coverage
# build emits __llvm_prf_* or __gcov_*. localize.sh deliberately leaves those
# global - the runtime has to find them - so they are not a leak.
raw_defined=$(nm -g "$LIB" 2>/dev/null | awk 'NF==3 && $2 ~ /^[TDSBCRW]$/ { print $3 }' \
    | grep -v '^__' | grep -v '^___' | sort -u)
raw_undef=$(nm -g "$LIB" 2>/dev/null | awk '$1 == "U" { print $2 } NF==3 && $2 == "U" { print $3 }' | sort -u)

if echo "$raw_defined" | grep -q '^_FDB_ZSTD_compress$'; then
    defined=$(echo "$raw_defined" | sed 's/^_//')
    undef=$(echo "$raw_undef"   | sed 's/^_//')
else
    defined="$raw_defined"
    undef="$raw_undef"
fi

EXPECTED="FDB_ZSTD_compress
FDB_ZSTD_compressBound
FDB_ZSTD_decompress
FDB_ZSTD_findFrameCompressedSize
FDB_ZSTD_getFrameContentSize
FDB_ZSTD_isError"

# A check that reads nothing finds nothing. A missing nm or an unreadable
# object would otherwise report success, and "no globals at all" is exactly
# what a broken read looks like.
if [ -z "$defined" ]; then
    echo "" >&2
    echo "zstd symbol check could not read $LIB: nm listed no globals at all," >&2
    echo "so the check did not run. Refusing to report success." >&2
    echo "" >&2
    exit 1
fi

if [ "$defined" != "$EXPECTED" ]; then
    # plain files rather than process substitution: /bin/sh is ash on alpine
    tmp=${TMPDIR:-/tmp}/fdb_zstd_syms.$$
    echo "$defined"  > "$tmp.got"
    echo "$EXPECTED" > "$tmp.want"
    echo "" >&2
    echo "zstd symbol check FAILED: the localized object does not export" >&2
    echo "exactly the six entry points." >&2
    echo "" >&2
    echo "  unexpected - localization missed these, or an entry point was" >&2
    echo "  added without updating this script:" >&2
    comm -23 "$tmp.got" "$tmp.want" | sed 's/^/      /' >&2
    echo "  missing - a wrapper in fdb_zstd_shim.c was removed or renamed:" >&2
    comm -13 "$tmp.got" "$tmp.want" | sed 's/^/      /' >&2
    echo "" >&2
    rm -f "$tmp.got" "$tmp.want"
    exit 1
fi

# Anything zstd-shaped still wanted from outside would be satisfied by
# GraphBLAS's copy at the final link.
escapees=$(echo "$undef" | grep -E '^(ZSTD_|ZSTDMT_|FSE_|HUF_|HIST_|ERR_|POOL_|ZDICT_|COVER_|XXH|g_debuglevel)' || true)

if [ -n "$escapees" ]; then
    echo "" >&2
    echo "zstd symbol check FAILED: these zstd symbols are UNDEFINED in $LIB," >&2
    echo "so the final link would resolve them against the zstd GraphBLAS" >&2
    echo "carries - silently, and at a different version:" >&2
    echo "$escapees" | sed 's/^/    /' >&2
    echo "" >&2
    echo "Every zstd source has to be inside the partial link for its" >&2
    echo "cross-references to bind to our own copy before anything is hidden." >&2
    echo "" >&2
    exit 1
fi

echo "zstd symbol check: exactly six globals, nothing zstd-shaped undefined"
