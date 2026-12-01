# zstd

**Version 1.5.7**, as the submodule at `deps/zstd`, matching what the Rust
engine bundles (`zstd-sys 2.0.16+zstd.1.5.7`).

Matching is a convenience, not a requirement, and it is worth being precise
about what it does and does not buy. zstd frames are standardised, so
interoperability never depended on the version. Nor does it depend on the API:
C compresses with one-shot `ZSTD_compress` while Rust goes through
`zstd::stream::encode_all`, and those can frame the same bytes differently —
measured on a 4,000 byte repetitive payload they happen to agree exactly, 24
bytes each with the content size recorded, but that is a property of feeding
the whole input in one call, not a guarantee.

So **do not rely on a compressed payload being byte-identical across the two
engines.** The format does not: the checksum is taken over the plaintext rather
than the frame precisely so it stays reproducible when two encoders frame the
same input differently. And the decoder here takes its ceiling from the
header's `uncompressed_length`, passed as zstd's destination capacity, not
from the frame. It does read the frame's declared content size, but only to
refuse a header claiming MORE than the frame will produce before allocating
that much, and only when the frame states one — a frame that does not is
decoded exactly as before. So a peer on a different version or a different
API is decodable either way.

To move versions: `cd deps/zstd && git checkout vX.Y.Z`, then commit the new
submodule pointer. The weekly `Submodule Update` workflow already does this
unprompted, opening a PR when facebook/zstd publishes a release, so the pin
does not need watching. The build's own checks (below) are what catch a version
that breaks the rename.

## Why a second copy of zstd, when GraphBLAS already links one

GraphBLAS vendors zstd 1.5.5 at `deps/GraphBLAS/zstd/zstd_subset` and exports
`GB_ZSTD_compress`, `GB_ZSTD_decompress`, `GB_ZSTD_compressBound` and
`GB_ZSTD_getFrameContentSize` as defined global symbols. Calling those instead
of building our own is therefore *available*. It is still wrong, and the reason
is not the symbol collision described in `zstd_symbols.h` — that one is a build
problem, and a build problem is always one flag or one rename away from going
quiet.

The reason is the allocator. `deps/GraphBLAS/Source/zstd_wrapper/GB_zstd.c:18-21`
defines zstd's allocation hook as

```c
void *ZSTD_malloc (size_t s)
{
    return (GB_Global_malloc_function (s, data_arena)) ;
}
```

So every working buffer of every effects compression would be allocated through
GraphBLAS's allocator and into its data arena. That puts replication traffic
inside GraphBLAS's memory accounting, permanently, and it survives any fix to
the symbol problem. It is a correctness and observability defect rather than an
inconvenience.

Two secondary reasons, for completeness: `GBZSTD(x)` expands to `GB_` or `GM_`
depending on whether `GBMATLAB` is defined (`GB_zstd.h:23-25`), so the symbol
names are build-conditional; and their copy is a *subset* pinned to a version
we do not control, on the path that carries our wire format.

## How the build uses it

`CMakeLists.txt` builds a static `fdb_zstd` from the submodule rather than
calling upstream's CMake, so that three things stay explicit and checkable.

**Which sources compile.** The `.c` files under `common`, `compress` and
`decompress`. `dictBuilder`, `legacy` and `deprecated` are left out — we never
train dictionaries and never read pre-0.8 frames. `ZSTD_MULTITHREAD` is simply
not defined, which is upstream's default; zstd only spawns workers when
`nbWorkers > 0`, so there is no worker pool inside the module, and
`zstdmt_compress.c` is left out because it emits `ZSTDMT_*` globals even then.

`ZSTD_DISABLE_ASM` is defined, as the single-file amalgamation this replaced
also did (`zstd.c:53`). The x86-64 Huffman fast loop lives in
`huf_decompress_amd64.S`, and a `.c` glob does not pick up a `.S` file, so
without the define `huf_decompress.c` calls a symbol nothing provides — on
x86-64 only, since that file is amd64-only, which is why it links on arm64 and
fails on x86-64. Assembling it in instead would be a real change rather than a
build refactor, so it is left for its own.

These are supported upstream configurations, not patches, and nothing in the
submodule is edited.

**That every global is renamed.** `target_compile_options(fdb_zstd PRIVATE
-include .../zstd_symbols.h)` puts the rename in front of every translation
unit, including any file a future version adds — which a hand-maintained list
would miss. `zstd_symbols.h` explains why the list is generated rather than
written, and why the four that actually collide are not the four you would
guess.

**That the rename survives zstd's own `#undef`.** `lib/common/zstd_common.c`
does `#undef ZSTD_isError` before defining the exported function, which drops
our macro along with zstd's own and would emit an unprefixed `ZSTD_isError` —
one of the four that collide, so the one you can least afford to miss. The
submodule is not patched; CMake generates a copy into the build tree with the
rename re-applied after the undef, and compiles that in its place.

## Known build warnings

`zstd_internal.h` re-macros `FSE_isError`, `ZSTD_isError` and `HUF_isError`
"for inlining", which redefines the rename macro for call sites below that
point. The call sites are correct either way — `ERR_isError` is itself renamed
— and the real function definitions are unaffected. `fdb_zstd` is built with
`-Wno-macro-redefined` for this reason, scoped to that target alone so it
cannot hide a redefinition anywhere else.
