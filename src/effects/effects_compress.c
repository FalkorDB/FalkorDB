/*
 * Copyright FalkorDB Ltd. 2023 - present
 * Licensed under the Server Side Public License v1 (SSPLv1).
 */

#include "RG.h"
#include "effects_compress.h"
#include "../util/crc32.h"
#include "../util/rmalloc.h"

// our own zstd. zstd_symbols.h MUST precede zstd.h: it renames every
// global to FDB_*, so including the public header after it gives declarations
// that match the definitions in deps/zstd. CMakeLists.txt, at the fdb_zstd
// target, says why we carry our own copy rather than calling GraphBLAS's
#include "../util/zstd/zstd_symbols.h"
#include "zstd.h"           // deps/zstd, on the include path via fdb_zstd

#include <string.h>

//------------------------------------------------------------------------------
// little endian u32 accessors
//------------------------------------------------------------------------------
//
// Explicit rather than a memcpy of a uint32_t, because the Rust encoder writes
// these three fields with to_le_bytes and the wire is therefore defined as
// little endian rather than as native. On every target either engine builds
// for this compiles to the same load or store a memcpy would, so it costs
// nothing to be correct about it.

static inline uint32_t _read_u32le
(
	const char *p  // at least 4 readable bytes
) {
	const uint8_t *b = (const uint8_t *)p ;
	return  (uint32_t)b[0]
	     | ((uint32_t)b[1] << 8)
	     | ((uint32_t)b[2] << 16)
	     | ((uint32_t)b[3] << 24) ;
}

static inline void _write_u32le
(
	char *p,      // at least 4 writable bytes
	uint32_t v    // value to store
) {
	uint8_t *b = (uint8_t *)p ;
	b[0] = (uint8_t)( v        & 0xFF) ;
	b[1] = (uint8_t)((v >> 8)  & 0xFF) ;
	b[2] = (uint8_t)((v >> 16) & 0xFF) ;
	b[3] = (uint8_t)((v >> 24) & 0xFF) ;
}

//------------------------------------------------------------------------------
// write
//------------------------------------------------------------------------------

bool EffectsV3_MaybeCompress
(
	char **payload,   // [input/output] complete payload, replaced on success
	size_t *len,      // [input/output] payload length
	size_t min_bytes  // smallest record stream worth compressing, 0 disables
) {
	ASSERT (payload != NULL) ;
	ASSERT (*payload != NULL) ;
	ASSERT (len != NULL) ;

	char   *buff = *payload ;
	size_t  n    = *len ;

	// compression disabled, or nothing to compress
	if (min_bytes == 0 || n < EFFECTS_V3_HEADER_LEN) {
		return false ;
	}

	// only v3 and up have a flags byte to set or a twelve byte prefix to carry.
	// A v2 header is ONE byte, so treating a v2 payload as compressible would
	// read its first record byte as flags and overwrite it - a corrupt wire
	// from a caller mistake.
	//
	// Checked from the payload's own version byte rather than taken as a
	// parameter, so a caller cannot get it wrong. That matters more than it
	// looks: EFFECTS_VERSION_EMIT is still 2, so every payload reaching this
	// today is a v2 one and this is the branch that fires. The guard is what
	// makes attaching the hook safe BEFORE the version switch rather than as
	// part of it.
	if ((uint8_t)buff[0] < 3) {
		return false ;
	}

	// the threshold is measured against the RECORD STREAM, not the whole
	// payload - the two header bytes are not what an operator is trading
	// bandwidth for
	size_t records_len = n - EFFECTS_V3_HEADER_LEN ;
	if (records_len < min_bytes) {
		return false ;
	}

	// already compressed. See the header for why this is a refusal rather
	// than an ASSERT
	if ((uint8_t)buff[1] & EFFECTS_V3_FLAG_COMPRESSED) {
		return false ;
	}

	// the prefix carries both lengths as u32, and these are size_t. A record
	// stream above UINT32_MAX would be narrowed silently on the way out and
	// the reader would size its allocation from the wrapped value, so refuse
	// to compress it - the uncompressed payload is unaffected and still
	// correct
	if (records_len > UINT32_MAX) {
		return false ;
	}

	const char *records = buff + EFFECTS_V3_HEADER_LEN ;

	size_t bound = ZSTD_compressBound (records_len) ;

	// the bound is itself fallible: ZSTD_COMPRESSBOUND yields 0 at or above
	// ZSTD_MAX_INPUT_SIZE and ZSTD_compressBound turns that into an error code,
	// which read as a size is an enormous allocation. Unreachable on a 64-bit
	// build, where the limit is 0xFF00FF00FF00FF00 and records_len is capped at
	// UINT32_MAX six lines above - but the 32-bit limit is 0xFF00FF00, which
	// that cap does not clear
	if (ZSTD_isError (bound)) {
		return false ;
	}

	char *frame = rm_malloc (bound) ;

	// an uncompressed payload is always correct, so a failed allocation is a
	// refusal rather than a failed write
	if (frame == NULL) {
		return false ;
	}

	size_t frame_len = ZSTD_compress (frame, bound, records, records_len,
			EFFECTS_V3_COMPRESSION_LEVEL) ;

	// a compression failure is not a reason to fail the write: the
	// uncompressed payload is still correct
	if (ZSTD_isError (frame_len)) {
		rm_free (frame) ;
		return false ;
	}

	// the two declared lengths and the checksum ride along, so they count
	// same narrowing rule for the frame. Unreachable while records_len fits
	// and the worth-it test below holds, but this is the line that writes the
	// field, so it is the line that checks it
	if (frame_len > UINT32_MAX) {
		rm_free (frame) ;
		return false ;
	}

	if (!EffectsV3_CompressionWorthIt (frame_len, records_len)) {
		rm_free (frame) ;
		return false ;
	}

	size_t  out_len = EFFECTS_V3_HEADER_LEN + EFFECTS_V3_COMPRESSED_PREFIX
	                + frame_len ;
	char   *out     = rm_malloc (out_len) ;

	if (out == NULL) {
		rm_free (frame) ;
		return false ;
	}

	out[0] = buff[0] ;                                        // version
	out[1] = (char)((uint8_t)buff[1] | EFFECTS_V3_FLAG_COMPRESSED) ;

	_write_u32le (out + 2,  (uint32_t)records_len) ;           // plain length
	_write_u32le (out + 6,  (uint32_t)frame_len) ;             // frame length
	_write_u32le (out + 10, CRC32 (records, records_len)) ;    // of the PLAINTEXT
	memcpy (out + EFFECTS_V3_HEADER_LEN + EFFECTS_V3_COMPRESSED_PREFIX,
			frame, frame_len) ;

	rm_free (frame) ;
	rm_free (buff) ;

	*payload = out ;
	*len     = out_len ;

	return true ;
}

//------------------------------------------------------------------------------
// read
//------------------------------------------------------------------------------

const char *EffectsV3CompressFault_ToString
(
	EffectsV3CompressFault fault
) {
	switch (fault) {
		case EFFECTS_V3_COMPRESS_OK:
			return "ok" ;
		case EFFECTS_V3_COMPRESS_SHORT_PREFIX:
			return "payload ends inside the compressed prefix" ;
		case EFFECTS_V3_COMPRESS_SHORT_FRAME:
			return "declared frame length exceeds the bytes available" ;
		case EFFECTS_V3_COMPRESS_TRAILING:
			return "bytes follow the compressed frame" ;
		case EFFECTS_V3_COMPRESS_BAD_FRAME:
			return "zstd refused the frame" ;
		case EFFECTS_V3_COMPRESS_LENGTH_MISMATCH:
			return "frame expands to a different length than declared" ;
		case EFFECTS_V3_COMPRESS_CHECKSUM:
			return "plaintext checksum disagrees with the header" ;
		case EFFECTS_V3_COMPRESS_NO_MEMORY:
			return "could not allocate the declared uncompressed length" ;
	}

	// NO 'default:' above, deliberately. A default arm over a closed enum
	// turns "every case is handled" into "every case I thought of", and it
	// silences -Wswitch for the next variant somebody adds. Falling out to a
	// return here keeps the compiler's exhaustiveness check AND still answers
	// safely for a value that is not a valid enumerator.
	return "unknown" ;
}

EffectsV3Status EffectsV3_OpenCompressed
(
	const char *body,                 // compressed prefix followed by the frame
	size_t body_len,                  // bytes available from 'body'
	char **plain,                     // [output] inflated record stream
	size_t *plain_len,                // [output] its length
	EffectsV3CompressFault *fault     // [output, optional] which check fired
) {
	ASSERT (body != NULL) ;
	ASSERT (plain != NULL) ;
	ASSERT (plain_len != NULL) ;

	*plain     = NULL ;
	*plain_len = 0 ;

	EffectsV3CompressFault _fault = EFFECTS_V3_COMPRESS_OK ;
	#define FAIL(f, status)                      \
		do {                                     \
			if (fault != NULL) *fault = (f) ;    \
			return (status) ;                    \
		} while (0)

	if (fault != NULL) *fault = _fault ;

	// the prefix itself has to be there before any of it can be read
	if (body_len < EFFECTS_V3_COMPRESSED_PREFIX) {
		FAIL (EFFECTS_V3_COMPRESS_SHORT_PREFIX, EFFECTS_V3_TRUNCATED) ;
	}

	uint32_t declared_plain = _read_u32le (body) ;
	uint32_t declared_comp  = _read_u32le (body + 4) ;
	uint32_t declared_crc   = _read_u32le (body + 8) ;

	const char *frame = body + EFFECTS_V3_COMPRESSED_PREFIX ;
	size_t      avail = body_len - EFFECTS_V3_COMPRESSED_PREFIX ;

	// exactly 'declared_comp', not "the rest": the header states the frame's
	// own length, so the payload is self-delimiting and the decompress input
	// is bounded from the header rather than from wherever the buffer happens
	// to end
	if (avail < declared_comp) {
		FAIL (EFFECTS_V3_COMPRESS_SHORT_FRAME, EFFECTS_V3_TRUNCATED) ;
	}

	// trailing bytes mean the header and the payload disagree about where the
	// frame ends, and nothing after it can be trusted either
	if (avail > declared_comp) {
		FAIL (EFFECTS_V3_COMPRESS_TRAILING, EFFECTS_V3_MALFORMED) ;
	}

	// ONE frame, which the two lengths above do not establish on their own:
	// ZSTD_decompress accepts several CONCATENATED frames and returns their
	// plaintexts joined, so a payload holding two frames whose lengths and
	// checksum are computed over the join passes every other check here.
	// effects_compress.h states the body is a single frame, so without this
	// that is a claim and not a check.
	//
	// ZSTD_findFrameCompressedSize measures the FIRST frame only (zstd.h:216-227),
	// so a second one shows up as bytes left over. Header-and-block-header
	// parsing, no decompression - its cost against the ZSTD_decompress below
	// is unmeasured.
	size_t first_frame = ZSTD_findFrameCompressedSize (frame, declared_comp) ;

	// unreadable frame structure. ZSTD_decompress would refuse it too; this
	// only moves the refusal earlier
	if (ZSTD_isError (first_frame)) {
		FAIL (EFFECTS_V3_COMPRESS_BAD_FRAME, EFFECTS_V3_MALFORMED) ;
	}

	// the same fault as any other byte after the frame, because that is what
	// a second frame is: the header says the body ends where frame one does
	if (first_frame != (size_t)declared_comp) {
		FAIL (EFFECTS_V3_COMPRESS_TRAILING, EFFECTS_V3_MALFORMED) ;
	}

	// 'declared_plain' is a u32 off the wire, and GRAPH.EFFECT is an ordinary
	// write command, so a client with write access picks it. The allocation
	// below cannot abort, so a 4 GiB claim is already a refusal rather than a
	// crash - but refusing only AFTER asking the allocator for 4 GiB is still
	// the server doing the work. Ask the FRAME what it expands to and refuse
	// the disagreement before any of it.
	//
	// Only when the frame states a content size. Refusing a frame that does
	// not state one would be a cross-engine break dressed up as hardening -
	// nothing in the format requires it. Both encoders emit ONE frame with the
	// size recorded (one-shot ZSTD_compress here, zstd::stream::encode_all in
	// Rust), so this is live on every payload either engine actually sends;
	// see the header on why their bytes still need not match.
	unsigned long long declared_by_frame =
		ZSTD_getFrameContentSize (frame, declared_comp) ;

	// no readable frame header, so ZSTD_decompress would refuse this too. This
	// only moves that refusal in front of the allocation
	if (declared_by_frame == ZSTD_CONTENTSIZE_ERROR) {
		FAIL (EFFECTS_V3_COMPRESS_BAD_FRAME, EFFECTS_V3_MALFORMED) ;
	}

	// strictly LESS, not "different". A frame claiming MORE than the header is
	// already refused by the capacity below, and that arm is what proves the
	// ceiling is applied; THIS is the arm that would otherwise allocate the lie
	if (declared_by_frame != ZSTD_CONTENTSIZE_UNKNOWN &&
		declared_by_frame < declared_plain) {
		FAIL (EFFECTS_V3_COMPRESS_LENGTH_MISMATCH, EFFECTS_V3_MALFORMED) ;
	}

	// 'declared_plain' is the allocation CEILING, applied by passing it as
	// zstd's destination capacity, so an over-expanding frame is refused
	// BEFORE the allocation happens. zstd's ratio on repetitive input is
	// unbounded in practice, so a decoder that grows to fit can be made to
	// allocate gigabytes from a hundred byte payload.
	//
	// rm_TRY_malloc, not rm_malloc. This is the one allocation in the codec
	// whose size a client chooses, and rm_malloc hands a failure to Redis's
	// OOM handler and kills the server rather than returning NULL - which
	// turns "the machine is short of memory" into "the peer decides when we
	// die". rm_try_malloc returns NULL and the refusal below is what the
	// caller sees. The checks above make a request this large hard to reach;
	// this is what happens when one gets through, or when the box is simply
	// out of memory for an honest payload.
	//
	// 1 byte rather than 0 for an empty plaintext, to keep the pointer
	// distinguishable from failure. MaybeCompress cannot produce one, but the
	// Rust reader accepts it, and refusing what the peer accepts is
	// divergence
	char *out = rm_try_malloc (declared_plain > 0 ? declared_plain : 1) ;

	if (out == NULL) {
		FAIL (EFFECTS_V3_COMPRESS_NO_MEMORY, EFFECTS_V3_MALFORMED) ;
	}

	size_t got = ZSTD_decompress (out, declared_plain, frame, declared_comp) ;

	if (ZSTD_isError (got)) {
		rm_free (out) ;
		FAIL (EFFECTS_V3_COMPRESS_BAD_FRAME, EFFECTS_V3_MALFORMED) ;
	}

	// still cross-checked after the fact, because the ceiling is an UPPER
	// bound: a frame that expands to LESS than declared satisfies the
	// capacity and still means the header and the payload disagree. The two
	// checks fail on different inputs, which is why both are here
	if (got != (size_t)declared_plain) {
		rm_free (out) ;
		FAIL (EFFECTS_V3_COMPRESS_LENGTH_MISMATCH, EFFECTS_V3_MALFORMED) ;
	}

	// over the PLAINTEXT, not the frame: these are the bytes records are
	// parsed from, and it stays reproducible across zstd versions, which may
	// frame the same input differently
	if (CRC32 (out, got) != declared_crc) {
		rm_free (out) ;
		FAIL (EFFECTS_V3_COMPRESS_CHECKSUM, EFFECTS_V3_MALFORMED) ;
	}

	#undef FAIL

	*plain     = out ;
	*plain_len = got ;

	return EFFECTS_V3_OK ;
}
