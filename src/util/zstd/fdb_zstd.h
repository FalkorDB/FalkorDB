/*
 * Copyright FalkorDB Ltd. 2023 - present
 * Licensed under the Server Side Public License v1 (SSPLv1).
 */

#pragma once

//------------------------------------------------------------------------------
// zstd, isolated
//------------------------------------------------------------------------------
//
// GraphBLAS links its own zstd (1.5.5, deps/GraphBLAS/zstd/zstd_subset) and
// renames most of it to GB_ZSTD_*, but not all: ZSTD_isError, FSE_isError,
// HUF_isError and g_debuglevel stay unprefixed, and linking a second copy that
// also defines them is a duplicate-symbol error.
//
// The answer here is not to rename our copy but to HIDE it. The build
// partial-links every zstd object together with fdb_zstd_shim.c and then makes
// every symbol except the six wrappers below file-local, so the archive
// exports exactly six names and has nothing left that can collide with
// anything. See src/util/zstd/localize.sh and the fdb_zstd target in
// CMakeLists.txt.
//
// These six are everything we call. Adding a seventh means a wrapper in
// fdb_zstd_shim.c, a line here, and a line in check_symbols.sh - the check
// fails until all three agree, which is the point.
//
// Include THIS, never zstd.h directly: the defines below have to be in front
// of zstd.h so its declarations name the symbols the archive actually exports.
//------------------------------------------------------------------------------

#define ZSTD_compress                FDB_ZSTD_compress
#define ZSTD_compressBound           FDB_ZSTD_compressBound
#define ZSTD_decompress              FDB_ZSTD_decompress
#define ZSTD_findFrameCompressedSize FDB_ZSTD_findFrameCompressedSize
#define ZSTD_getFrameContentSize     FDB_ZSTD_getFrameContentSize
#define ZSTD_isError                 FDB_ZSTD_isError

#include "zstd.h"           // deps/zstd, on the include path via fdb_zstd
