/*
 * Copyright FalkorDB Ltd. 2023 - present
 * Licensed under the Server Side Public License v1 (SSPLv1).
 */

//------------------------------------------------------------------------------
// the only way into our zstd
//------------------------------------------------------------------------------
//
// Compiled INTO the partial link alongside zstd's own objects, so these calls
// resolve to our copy before anything is localized. Afterwards these six names
// are the only globals the archive has left, which is what makes GraphBLAS's
// unrenamed ZSTD_isError, FSE_isError, HUF_isError and g_debuglevel harmless:
// there is no second definition of them to collide with any more, because ours
// is file-local.
//
// deliberately NOT including fdb_zstd.h: this translation unit needs zstd's
// real names on the right hand side. That header renames them, and renaming
// them here would make each wrapper call itself.
//------------------------------------------------------------------------------

#include "zstd.h"

size_t FDB_ZSTD_compress
(
	void *dst,         // destination buffer
	size_t dstCap,     // its capacity
	const void *src,   // input
	size_t srcSize,    // its length
	int level          // compression level
) {
	return ZSTD_compress (dst, dstCap, src, srcSize, level) ;
}

size_t FDB_ZSTD_compressBound
(
	size_t srcSize     // input length
) {
	return ZSTD_compressBound (srcSize) ;
}

size_t FDB_ZSTD_decompress
(
	void *dst,         // destination buffer
	size_t dstCap,     // its capacity, the decompression ceiling
	const void *src,   // frame
	size_t srcSize     // its length
) {
	return ZSTD_decompress (dst, dstCap, src, srcSize) ;
}

size_t FDB_ZSTD_findFrameCompressedSize
(
	const void *src,   // start of a frame
	size_t srcSize     // bytes available from it
) {
	return ZSTD_findFrameCompressedSize (src, srcSize) ;
}

unsigned long long FDB_ZSTD_getFrameContentSize
(
	const void *src,   // start of a frame
	size_t srcSize     // bytes available from it
) {
	return ZSTD_getFrameContentSize (src, srcSize) ;
}

unsigned FDB_ZSTD_isError
(
	size_t code        // a return value from any of the above
) {
	return ZSTD_isError (code) ;
}
