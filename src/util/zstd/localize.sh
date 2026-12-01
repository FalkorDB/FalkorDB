#!/bin/sh
# Partial-link zstd's objects with our shim, then make every symbol except the
# six FDB_ZSTD_* entry points FILE-LOCAL.
#
# This is what replaces renaming 352 globals. GraphBLAS links its own zstd and
# leaves ZSTD_isError, FSE_isError, HUF_isError and g_debuglevel unprefixed; a
# symbol that is local cannot collide with anything, so there is no list to
# maintain and no name a future zstd version can add behind our back.
#
# Why a partial link and not just localizing each object: zstd's objects refer
# to each other by those same global names. 'ld -r' resolves those references
# first, so by the time anything is hidden the cross-references are already
# bound to our own copy. Localizing object by object would leave them undefined
# and the final link would satisfy them from GraphBLAS - the silent merge this
# whole arrangement exists to prevent.
#
# usage: localize.sh <output.o> <object>...
set -eu

OUT="${1:?output object}"
shift
[ $# -gt 0 ] || { echo "localize.sh: no input objects" >&2; exit 1; }

DIR=$(dirname "$OUT")
KEEP="$DIR/fdb_zstd_keep.txt"

# the six, and nothing else. Mach-O prefixes C symbols with an underscore and
# ELF does not, so the list is written in each format's own spelling rather
# than translated at use.
case "$(uname -s)" in
Darwin)
    # The six and nothing else - NOT a '___*' entry for the toolchain's own
    # bookkeeping globals. ld64 treats every pattern in an
    # -exported_symbols_list as something that must be defined AND exported,
    # so '___*' matches the UNDEFINED ___stack_chk_fail and ___stack_chk_guard
    # and the partial link then fails with "symbol(s) not found". Measured.
    #
    # Localizing the toolchain's DEFINED bookkeeping is harmless: what a
    # sanitizer or coverage runtime has to resolve are its entry points
    # (___asan_register_globals and friends), and those are UNDEFINED here -
    # ld -r never hides an undefined symbol.
    cat > "$KEEP" <<'SYMS'
_FDB_ZSTD_compress
_FDB_ZSTD_compressBound
_FDB_ZSTD_decompress
_FDB_ZSTD_findFrameCompressedSize
_FDB_ZSTD_getFrameContentSize
_FDB_ZSTD_isError
SYMS
    # ld -r turns every symbol not on the list into a private extern, and then
    # - because -keep_private_externs is NOT passed - into a static one. No
    # objcopy, which does not ship with the macOS toolchain at all.
    ld -r -o "$OUT" "$@" -exported_symbols_list "$KEEP"
    ;;
*)
    # CMake passes its own CMAKE_OBJCOPY in the environment, which is the one
    # belonging to the toolchain rather than whatever is first on PATH. An
    # empty value means CMake did not find one.
    [ -n "${OBJCOPY:-}" ] || OBJCOPY=objcopy
    command -v "$OBJCOPY" >/dev/null 2>&1 || {
        echo "localize.sh: no objcopy ('$OBJCOPY')." >&2
        echo "Install binutils, or set OBJCOPY to one. Every global in zstd" >&2
        echo "stays global without it, and GraphBLAS links its own copy." >&2
        exit 1
    }
    ld -r -o "$OUT.partial" "$@"
    # --keep-global-symbol is the whitelist form: every OTHER global becomes
    # local. The inverse (--localize-symbol per name) would be the 352 entry
    # list again.
    "$OBJCOPY" \
        --keep-global-symbol=FDB_ZSTD_compress \
        --keep-global-symbol=FDB_ZSTD_compressBound \
        --keep-global-symbol=FDB_ZSTD_decompress \
        --keep-global-symbol=FDB_ZSTD_findFrameCompressedSize \
        --keep-global-symbol=FDB_ZSTD_getFrameContentSize \
        --keep-global-symbol=FDB_ZSTD_isError \
        "$OUT.partial" "$OUT"
    rm -f "$OUT.partial"
    ;;
esac
