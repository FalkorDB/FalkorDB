/*
 * Copyright FalkorDB Ltd. 2023 - present
 * Licensed under the Server Side Public License v1 (SSPLv1).
 */

#include "src/util/rmalloc.h"
#include "src/util/crc32.h"
#include "src/effects/effects_compress.h"
#include "src/effects/effects.h"
#include "src/effects/effects_v3.h"
#include "src/configuration/config.h"
#include "src/effects/effects_v3_stream.h"
#include "src/util/zstd/zstd_symbols.h"
#include "zstd.h"

#include <string.h>
#include <stdlib.h>

void setup() {
	Alloc_Reset();
}

#define TEST_INIT setup();
#include "acutest.h"

// build a v3 payload: two byte header followed by 'n' bytes of records
// little-endian u32, written explicitly so the test does not inherit whatever
// the codec does
static void _put_u32(char *dst, uint32_t v) {
	dst[0] = (char)( v        & 0xFF);
	dst[1] = (char)((v >> 8)  & 0xFF);
	dst[2] = (char)((v >> 16) & 0xFF);
	dst[3] = (char)((v >> 24) & 0xFF);
}

static char *_payload
(
	size_t n,           // record bytes
	bool compressible,  // repetitive, or pseudo-random
	size_t *len         // [output] total payload length
) {
	char *p = rm_malloc(2 + n);
	p[0] = 3;   // version
	p[1] = 0;   // flags

	// deterministic either way - a test that compresses random bytes must be
	// reproducible, so this is a fixed LCG rather than rand()
	uint32_t s = 0x12345678;
	for(size_t i = 0; i < n; i++) {
		s = s * 1103515245u + 12345u;
		p[2 + i] = compressible ? (char)('A' + (i % 7)) : (char)(s >> 24);
	}

	*len = 2 + n;
	return p;
}

//------------------------------------------------------------------------------
// CRC-32
//------------------------------------------------------------------------------

// the published check values for CRC-32/ISO-HDLC
//
// This exists so a wrong polynomial or a missed reflection fails here, locally,
// rather than as a checksum mismatch between a C replica and a Rust primary -
// where the symptom is a refused payload and a resync loop, and the cause is
// four layers away from it.
void test_crc32_known_answers() {
	TEST_ASSERT(CRC32("123456789", 9) == 0xCBF43926U);
	TEST_ASSERT(CRC32("", 0)           == 0x00000000U);
	TEST_ASSERT(CRC32("a", 1)          == 0xE8B7BE43U);
}

//------------------------------------------------------------------------------
// the worth-it boundary
//------------------------------------------------------------------------------

// a frame must be MORE than twelve bytes smaller than the records it replaces
//
// Twelve, because a compressed payload carries two u32 lengths and a u32
// checksum that an uncompressed one does not. An earlier reading of the format
// had this at eight, which silently turns a payload that saves nine bytes into
// a payload that grew.
void test_worth_it_boundary() {
	// one byte better than break-even is taken
	TEST_ASSERT(EffectsV3_CompressionWorthIt(87, 100) == true);

	// exactly break-even is refused: the compressed form is the same size and
	// strictly worse, because it costs both ends a zstd pass
	TEST_ASSERT(EffectsV3_CompressionWorthIt(88, 100) == false);

	// and anything worse
	TEST_ASSERT(EffectsV3_CompressionWorthIt(89, 100) == false);

	// a nine byte saving is not enough - this is the case that a prefix of 8
	// would wrongly accept
	TEST_ASSERT(EffectsV3_CompressionWorthIt(91, 100) == false);

	TEST_ASSERT(EFFECTS_V3_COMPRESSED_PREFIX == 12);
}

//------------------------------------------------------------------------------
// round trip
//------------------------------------------------------------------------------

void test_round_trip() {
	size_t len;
	char *p = _payload(4000, true, &len);

	size_t  orig_len = len;
	char   *orig     = rm_malloc(len);
	memcpy(orig, p, len);

	TEST_ASSERT(EffectsV3_MaybeCompress(&p, &len, 64) == true);
	TEST_ASSERT(len < orig_len);
	TEST_ASSERT((unsigned char)p[0] == 3);                                // version kept
	TEST_ASSERT(((unsigned char)p[1] & EFFECTS_V3_FLAG_COMPRESSED) != 0);  // flag set

	char                   *plain     = NULL;
	size_t                  plain_len = 0;
	EffectsV3CompressFault  fault;

	EffectsV3Status st = EffectsV3_OpenCompressed(p + 2, len - 2, &plain,
			&plain_len, &fault);

	TEST_ASSERT(st == EFFECTS_V3_OK);
	TEST_ASSERT(plain_len == orig_len - 2);
	TEST_ASSERT(plain != NULL);
	TEST_ASSERT(memcmp(plain, orig + 2, plain_len) == 0);

	rm_free(plain);
	rm_free(p);
	rm_free(orig);
}

// compressing twice produces a payload nothing can read: the second pass would
// swallow the first one's lengths and checksum as if they were records, and a
// reader inflates once
//
// Deliberately a refusal rather than an ASSERT - ASSERT compiles to nothing in
// release builds, which is exactly where this would matter, and it would make
// the property untestable in the builds these tests run in
void test_double_compression_refused() {
	size_t len;
	char *p = _payload(4000, true, &len);

	TEST_ASSERT(EffectsV3_MaybeCompress(&p, &len, 64) == true);

	char   *before     = p;
	size_t  before_len = len;

	TEST_ASSERT(EffectsV3_MaybeCompress(&p, &len, 64) == false);
	TEST_ASSERT(p == before);           // buffer not reallocated
	TEST_ASSERT(len == before_len);     // length untouched

	rm_free(p);

	// The assertions above do NOT on their own prove the guard exists, and
	// this is worth understanding before trusting them: an already-compressed
	// payload is incompressible, so with the guard deleted the second call is
	// refused anyway - by the worth-it test, one check further down. Removing
	// the guard entirely left the test above green.
	//
	// So pin the guard by itself: a payload whose flag is set but whose body
	// is still perfectly compressible. Only the flag can refuse this one.
	size_t  n = 4000;
	char   *q = _payload(n, true, &len);
	q[1] |= EFFECTS_V3_FLAG_COMPRESSED;

	before     = q;
	before_len = len;

	TEST_ASSERT(EffectsV3_MaybeCompress(&q, &len, 64) == false);
	TEST_ASSERT(q == before);
	TEST_ASSERT(len == before_len);

	rm_free(q);
}

//------------------------------------------------------------------------------
// when NOT to compress
//------------------------------------------------------------------------------

// EFFECTS_COMPRESSION is a byte threshold, not a boolean, and 0 disables it
void test_threshold_is_a_byte_count() {
	size_t len;
	char *p = _payload(4000, true, &len);

	char   *before     = p;
	size_t  before_len = len;

	// 0 disables compression entirely - the default
	TEST_ASSERT(EffectsV3_MaybeCompress(&p, &len, 0) == false);
	TEST_ASSERT(p == before && len == before_len);

	// the threshold is measured against the RECORD STREAM, not the whole
	// payload: 4000 record bytes sit under a threshold of 4001
	TEST_ASSERT(EffectsV3_MaybeCompress(&p, &len, 4001) == false);
	TEST_ASSERT(p == before && len == before_len);

	// and exactly at the threshold it compresses
	TEST_ASSERT(EffectsV3_MaybeCompress(&p, &len, 4000) == true);

	rm_free(p);
}

// zstd inflates an already-minimal buffer, so the smaller form has to win
void test_incompressible_stays_uncompressed() {
	size_t len;
	char *p = _payload(2000, false, &len);

	char   *before     = p;
	size_t  before_len = len;

	TEST_ASSERT(EffectsV3_MaybeCompress(&p, &len, 1) == false);
	TEST_ASSERT(p == before && len == before_len);

	rm_free(p);
}

//------------------------------------------------------------------------------
// refusals
//------------------------------------------------------------------------------

void test_refusals() {
	size_t len;
	char *p = _payload(4000, true, &len);
	TEST_ASSERT(EffectsV3_MaybeCompress(&p, &len, 64) == true);

	char                   *plain = NULL;
	size_t                  pl;
	EffectsV3CompressFault  f;
	EffectsV3Status         st;

	// ends inside the twelve byte prefix
	st = EffectsV3_OpenCompressed(p + 2, 11, &plain, &pl, &f);
	TEST_ASSERT(st == EFFECTS_V3_TRUNCATED);
	TEST_ASSERT(f == EFFECTS_V3_COMPRESS_SHORT_PREFIX);
	TEST_ASSERT(plain == NULL);

	// compressed_length outruns the bytes available
	st = EffectsV3_OpenCompressed(p + 2, len - 3, &plain, &pl, &f);
	TEST_ASSERT(st == EFFECTS_V3_TRUNCATED);
	TEST_ASSERT(f == EFFECTS_V3_COMPRESS_SHORT_FRAME);
	TEST_ASSERT(plain == NULL);

	// trailing bytes are an error, not tolerated padding: the header and the
	// payload disagree about where the frame ends, so nothing after it can be
	// trusted either. This is what compressed_length buys
	char *pad = rm_malloc(len + 1);
	memcpy(pad, p, len);
	pad[len] = 0x7F;
	st = EffectsV3_OpenCompressed(pad + 2, len - 2 + 1, &plain, &pl, &f);
	TEST_ASSERT(st == EFFECTS_V3_MALFORMED);
	TEST_ASSERT(f == EFFECTS_V3_COMPRESS_TRAILING);
	TEST_ASSERT(plain == NULL);
	rm_free(pad);

	// a corrupt checksum
	char *bad = rm_malloc(len);
	memcpy(bad, p, len);
	bad[2 + 8] ^= 0xFF;
	st = EffectsV3_OpenCompressed(bad + 2, len - 2, &plain, &pl, &f);
	TEST_ASSERT(st == EFFECTS_V3_MALFORMED);
	TEST_ASSERT(f == EFFECTS_V3_COMPRESS_CHECKSUM);
	TEST_ASSERT(plain == NULL);
	rm_free(bad);

	// a corrupt frame body
	char *bf = rm_malloc(len);
	memcpy(bf, p, len);
	bf[len - 5] ^= 0xFF;
	bf[len - 9] ^= 0xFF;
	st = EffectsV3_OpenCompressed(bf + 2, len - 2, &plain, &pl, &f);
	TEST_ASSERT(st == EFFECTS_V3_MALFORMED);
	TEST_ASSERT(plain == NULL);
	rm_free(bf);

	rm_free(p);
}

//------------------------------------------------------------------------------
// the ceiling
//------------------------------------------------------------------------------

// uncompressed_length is the decompress allocation CEILING, and it is applied
// by passing it as zstd's destination capacity
//
// READ THE SECOND ASSERTION BEFORE CHANGING THIS TEST. Asserting only that the
// payload is refused does NOT test the ceiling: with the ceiling removed, the
// frame still expands - eight megabytes of it - and the refusal then comes from
// the after-the-fact length check instead. The outcome is identical and the
// security property is gone. That is not hypothetical; this test passed against
// a deliberately broken ceiling until it checked the fault code.
//
// zstd's ratio on repetitive input is unbounded in practice, so a decoder that
// grows to fit whatever a frame expands to can be made to allocate gigabytes
// from a payload of a few hundred bytes. GRAPH.EFFECT runs inline on the main
// thread.
void test_declared_length_is_an_allocation_ceiling() {
	size_t  n     = 8u << 20;         // 8 MiB of zeros
	size_t  len   = 2 + n;
	char   *zeros = rm_calloc(1, len);
	zeros[0] = 3;
	zeros[1] = 0;

	TEST_ASSERT(EffectsV3_MaybeCompress(&zeros, &len, 64) == true);
	TEST_ASSERT(len < 4096);          // a few hundred bytes

	// claim the frame expands to only 100 bytes
	char *lie = rm_malloc(len);
	memcpy(lie, zeros, len);
	lie[2] = 100; lie[3] = 0; lie[4] = 0; lie[5] = 0;

	char                   *plain = NULL;
	size_t                  pl    = 0;
	EffectsV3CompressFault  f;

	EffectsV3Status st = EffectsV3_OpenCompressed(lie + 2, len - 2, &plain,
			&pl, &f);

	TEST_ASSERT(st == EFFECTS_V3_MALFORMED);
	TEST_ASSERT(plain == NULL);

	// THE MECHANISM: zstd refused for lack of room, which can only happen if
	// the declared length was the destination capacity
	TEST_ASSERT(f == EFFECTS_V3_COMPRESS_BAD_FRAME);

	rm_free(lie);
	rm_free(zeros);
}

// a frame that expands to LESS than declared satisfies the capacity and is
// still a disagreement between header and payload
//
// The pair matters: this one and the ceiling above fail on different inputs,
// which is why the implementation checks both rather than picking one
void test_short_expansion_is_still_a_mismatch() {
	size_t len;
	char *p = _payload(4000, true, &len);
	TEST_ASSERT(EffectsV3_MaybeCompress(&p, &len, 64) == true);

	// claim it expands to one byte MORE than it really does
	uint32_t declared = (uint32_t)(unsigned char)p[2]
	                  | ((uint32_t)(unsigned char)p[3] << 8)
	                  | ((uint32_t)(unsigned char)p[4] << 16)
	                  | ((uint32_t)(unsigned char)p[5] << 24);
	declared += 1;
	p[2] = (char)( declared        & 0xFF);
	p[3] = (char)((declared >> 8)  & 0xFF);
	p[4] = (char)((declared >> 16) & 0xFF);
	p[5] = (char)((declared >> 24) & 0xFF);

	char                   *plain = NULL;
	size_t                  pl    = 0;
	EffectsV3CompressFault  f;

	EffectsV3Status st = EffectsV3_OpenCompressed(p + 2, len - 2, &plain,
			&pl, &f);

	TEST_ASSERT(st == EFFECTS_V3_MALFORMED);
	TEST_ASSERT(f == EFFECTS_V3_COMPRESS_LENGTH_MISMATCH);
	TEST_ASSERT(plain == NULL);

	rm_free(p);
}

// THE ALLOCATION IS THE DEFENCE, so this test has to watch the allocator.
//
// `uncompressed_length` is a u32 off the wire and rm_malloc ABORTS inside the
// module rather than returning NULL, so a header claiming 64 MiB over a frame
// that expands to 4,000 bytes is a remote kill rather than a refusal. The
// decoder asks the FRAME for its content size and refuses the disagreement
// before allocating anything.
//
// A fault code alone cannot see that: the post-hoc length check returns the
// same LENGTH_MISMATCH whether the allocation happened or not. So this swaps
// the allocator for a stub that records the largest request, and asserts the
// big one was NEVER MADE.
//
// Measured both ways: with the check in place the stub is never called at all
// (largest request 0), and with the ZSTD_getFrameContentSize check deleted it
// is asked for 67,108,864 bytes and the fault becomes NO_MEMORY.
static size_t _largest_request;

static void *_watching_malloc(size_t n) {
	if(n > _largest_request) _largest_request = n;

	// the server would have died here, so refusing is the closest a test can
	// get to observing it
	if(n > (1u << 20)) return NULL;

	return malloc(n);
}

void test_a_lying_length_is_refused_before_it_is_allocated() {
	size_t len;
	char *p = _payload(4000, true, &len);
	TEST_ASSERT(EffectsV3_MaybeCompress(&p, &len, 64) == true);

	// the frame really expands to 4,000 bytes. Claim 64 MiB
	_put_u32(p + 2, 64u << 20);

	char                   *plain = NULL;
	size_t                  pl    = 0;
	EffectsV3CompressFault  f;

	// BOTH allocators, because the plaintext buffer comes from the
	// non-aborting one (see test_plaintext_allocation_cannot_abort) and this
	// test is blind to a request it does not intercept - it would pass for
	// the wrong reason if it watched only the one the decoder stopped using
	_largest_request = 0;
	void *(*saved)(size_t)     = RedisModule_Alloc;
	void *(*saved_try)(size_t) = RedisModule_TryAlloc;
	RedisModule_Alloc    = _watching_malloc;
	RedisModule_TryAlloc = _watching_malloc;

	EffectsV3Status st = EffectsV3_OpenCompressed(p + 2, len - 2, &plain,
			&pl, &f);

	RedisModule_Alloc    = saved;
	RedisModule_TryAlloc = saved_try;

	TEST_ASSERT(st == EFFECTS_V3_MALFORMED);
	TEST_ASSERT(f == EFFECTS_V3_COMPRESS_LENGTH_MISMATCH);
	TEST_ASSERT(plain == NULL);

	// THE MECHANISM: the 64 MiB was never asked for
	TEST_ASSERT(_largest_request < (1u << 20));

	rm_free(p);
}

// the plaintext allocation MUST NOT be able to abort
//
// 'uncompressed_length' is a u32 off the wire and GRAPH.EFFECT is an ordinary
// write command, so any client with write access picks that number. rm_malloc
// goes to RedisModule_Alloc, which hands a failed allocation to Redis's OOM
// handler and takes the server down rather than returning NULL - so with
// rm_malloc here the NO_MEMORY refusal in EffectsV3_OpenCompressed is dead
// code in a module build, and the real behaviour on a request it cannot serve
// is a crash.
//
// This does not need a 4 GiB frame to pin down. The property is WHICH
// ALLOCATOR the buffer is asked of; both are function pointers in a unit
// build, so give them separate stubs and the answer is read directly. The
// payload here is entirely honest - the only thing wrong is the machine.
static size_t _try_alloc_calls;    // the non-aborting path
static size_t _abort_alloc_calls;  // the path that would kill the server

static void *_failing_try_malloc(size_t n) {
	_try_alloc_calls++;
	return NULL;                   // out of memory
}

static void *_counting_malloc(size_t n) {
	_abort_alloc_calls++;
	return malloc(n);
}

void test_plaintext_allocation_cannot_abort() {
	size_t len;
	char *p = _payload(4000, true, &len);
	TEST_ASSERT(EffectsV3_MaybeCompress(&p, &len, 64) == true);

	char                   *plain = NULL;
	size_t                  pl    = 0;
	EffectsV3CompressFault  f     = EFFECTS_V3_COMPRESS_OK;

	_try_alloc_calls   = 0;
	_abort_alloc_calls = 0;

	void *(*saved_alloc)(size_t)     = RedisModule_Alloc;
	void *(*saved_try_alloc)(size_t) = RedisModule_TryAlloc;
	RedisModule_Alloc    = _counting_malloc;
	RedisModule_TryAlloc = _failing_try_malloc;

	EffectsV3Status st = EffectsV3_OpenCompressed(p + 2, len - 2, &plain,
			&pl, &f);

	RedisModule_Alloc    = saved_alloc;
	RedisModule_TryAlloc = saved_try_alloc;

	// the refusal exists rather than being unreachable
	TEST_ASSERT(st == EFFECTS_V3_MALFORMED);
	TEST_ASSERT(f == EFFECTS_V3_COMPRESS_NO_MEMORY);
	TEST_ASSERT(plain == NULL);
	TEST_ASSERT(pl == 0);

	// THE MECHANISM: the buffer was asked of the allocator that can say no,
	// and the one that would have taken the server down was never called
	TEST_ASSERT(_try_alloc_calls   == 1);
	TEST_ASSERT(_abort_alloc_calls == 0);

	rm_free(p);
}

//------------------------------------------------------------------------------
// one frame, not several
//------------------------------------------------------------------------------

// ZSTD_decompress accepts CONCATENATED frames and returns their plaintexts
// joined, so the two declared lengths do not by themselves hold the body to
// the single frame effects_compress.h states it is.
//
// THE PAYLOAD HERE IS THE QUIET ONE, AND THAT IS THE POINT. Two full frames
// over the same records - the obvious attack - is already refused one check
// earlier: ZSTD_getFrameContentSize reports the FIRST frame's 4,000 against a
// header declaring 8,000 and that is a LENGTH_MISMATCH. What survives every
// other check is a real frame followed by a frame that contributes NOTHING to
// the plaintext. uncompressed_length, the expanded length and the checksum
// are then all honest, and the payload decodes to exactly the right records
// while carrying bytes the format says cannot be there.
//
// Measured: with the single-frame check removed this payload is accepted,
// EFFECTS_V3_OK.
void test_concatenated_frames_are_refused() {
	size_t  records_len = 4000;
	size_t  len;
	char   *p = _payload(records_len, true, &len);

	char *records = rm_malloc(records_len);
	memcpy(records, p + EFFECTS_V3_HEADER_LEN, records_len);

	TEST_ASSERT(EffectsV3_MaybeCompress(&p, &len, 64) == true);

	const size_t  prefix    = EFFECTS_V3_HEADER_LEN + EFFECTS_V3_COMPRESSED_PREFIX;
	const size_t  frame_len = len - prefix;
	const char   *frame     = p + prefix;

	// a second, valid frame over zero bytes. Not hand-rolled: the point is
	// that it is a perfectly well formed zstd frame, not a corrupt one
	char   empty[64];
	size_t empty_len = ZSTD_compress(empty, sizeof(empty), "", 0, 1);
	TEST_ASSERT(!ZSTD_isError(empty_len));
	TEST_ASSERT(empty_len > 0);

	size_t  two_len = prefix + frame_len + empty_len;
	char   *two     = rm_malloc(two_len);

	two[0] = 3;
	two[1] = EFFECTS_V3_FLAG_COMPRESSED;
	_put_u32(two + 2,  (uint32_t)records_len);                 // honest
	_put_u32(two + 6,  (uint32_t)(frame_len + empty_len));     // honest
	_put_u32(two + 10, CRC32(records, records_len));           // honest
	memcpy(two + prefix,             frame, frame_len);
	memcpy(two + prefix + frame_len, empty, empty_len);

	// THE MECHANISM, first half: zstd ITSELF accepts these bytes and expands
	// them to exactly the right plaintext. Without this the test could pass
	// because the second frame was merely corrupt, which would prove nothing
	// about concatenation.
	char   *scratch = rm_malloc(records_len);
	size_t  got     = ZSTD_decompress(scratch, records_len,
			two + prefix, frame_len + empty_len);

	TEST_ASSERT(!ZSTD_isError(got));
	TEST_ASSERT(got == records_len);
	TEST_ASSERT(memcmp(scratch, records, got) == 0);
	rm_free(scratch);

	// THE MECHANISM, second half: the decoder refuses it anyway, and for the
	// reason it should - bytes beyond the first frame. Not LENGTH_MISMATCH,
	// which is what the two-full-frames variant produces and what a weaker
	// assertion here would have accepted as proof
	char                   *plain = NULL;
	size_t                  pl    = 0;
	EffectsV3CompressFault  f     = EFFECTS_V3_COMPRESS_OK;

	EffectsV3Status st = EffectsV3_OpenCompressed(two + EFFECTS_V3_HEADER_LEN,
			two_len - EFFECTS_V3_HEADER_LEN, &plain, &pl, &f);

	TEST_ASSERT(st == EFFECTS_V3_MALFORMED);
	TEST_ASSERT(f == EFFECTS_V3_COMPRESS_TRAILING);
	TEST_ASSERT(plain == NULL);
	TEST_ASSERT(pl == 0);

	// the single-frame form of the very same first frame still decodes, so
	// the refusal above is the second frame and nothing else
	plain = NULL;
	st = EffectsV3_OpenCompressed(p + EFFECTS_V3_HEADER_LEN,
			len - EFFECTS_V3_HEADER_LEN, &plain, &pl, &f);

	TEST_ASSERT(st == EFFECTS_V3_OK);
	TEST_ASSERT(pl == records_len);
	TEST_ASSERT(memcmp(plain, records, pl) == 0);

	rm_free(plain);
	rm_free(two);
	rm_free(records);
	rm_free(p);
}

//------------------------------------------------------------------------------
// the wire bytes
//------------------------------------------------------------------------------

// the three header fields are LITTLE ENDIAN, pinned as bytes
//
// This is here because a round trip cannot detect a byte-order bug: swap the
// store and the load together and every round-trip test still passes, because
// the error is symmetric. It only shows up against the other engine, as a
// refused payload with a plausible-looking length in the log.
//
// Rust writes these with to_le_bytes, so the wire is defined as little endian
// rather than as native. On every target either engine builds for that is the
// same bytes a memcpy would produce, which is exactly why an accidental swap
// would go unnoticed locally.
void test_header_fields_are_little_endian() {
	size_t  records_len = 4000;                  // 0x00000FA0
	size_t  len;
	char   *p = _payload(records_len, true, &len);

	char *records = rm_malloc(records_len);
	memcpy(records, p + 2, records_len);
	uint32_t expect_crc = CRC32(records, records_len);

	TEST_ASSERT(EffectsV3_MaybeCompress(&p, &len, 64) == true);

	const unsigned char *b = (const unsigned char *)p;

	// uncompressed_length == 4000 == 0x00000FA0, low byte first
	TEST_ASSERT(b[2] == 0xA0);
	TEST_ASSERT(b[3] == 0x0F);
	TEST_ASSERT(b[4] == 0x00);
	TEST_ASSERT(b[5] == 0x00);

	// compressed_length is whatever is left after header and prefix
	size_t frame_len = len - EFFECTS_V3_HEADER_LEN - EFFECTS_V3_COMPRESSED_PREFIX;
	TEST_ASSERT(b[6] == (unsigned char)( frame_len        & 0xFF));
	TEST_ASSERT(b[7] == (unsigned char)((frame_len >> 8)  & 0xFF));
	TEST_ASSERT(b[8] == (unsigned char)((frame_len >> 16) & 0xFF));
	TEST_ASSERT(b[9] == (unsigned char)((frame_len >> 24) & 0xFF));

	// checksum of the PLAINTEXT, not the frame
	TEST_ASSERT(b[10] == (unsigned char)( expect_crc        & 0xFF));
	TEST_ASSERT(b[11] == (unsigned char)((expect_crc >> 8)  & 0xFF));
	TEST_ASSERT(b[12] == (unsigned char)((expect_crc >> 16) & 0xFF));
	TEST_ASSERT(b[13] == (unsigned char)((expect_crc >> 24) & 0xFF));

	// and the checksum really is over the plaintext: the frame's own bytes
	// hash to something else, so a reader that checksummed the frame would
	// disagree with this
	TEST_ASSERT(CRC32(p + EFFECTS_V3_HEADER_LEN + EFFECTS_V3_COMPRESSED_PREFIX,
				frame_len) != expect_crc);

	rm_free(records);
	rm_free(p);
}

// a v2 payload is never compressed, whatever the threshold says
//
// v2's header is ONE byte, not two, so a v2 payload treated as compressible
// would have its first record byte overwritten as a flags byte. The guard
// reads the payload's own version rather than trusting a caller, which is what
// lets this hook attach while EFFECTS_VERSION_EMIT is still 2 - today every
// payload reaching it is a v2 one.
void test_pre_v3_payload_is_never_compressed() {
	size_t  len;
	char   *p = _payload(4000, true, &len);

	for(int version = 0; version < 3; version++) {
		p[0] = (char)version;

		char   *before     = p;
		size_t  before_len = len;
		char    first_byte = p[1];

		TEST_ASSERT(EffectsV3_MaybeCompress(&p, &len, 1) == false);
		TEST_ASSERT(p == before);
		TEST_ASSERT(len == before_len);
		TEST_ASSERT(p[1] == first_byte);   // nothing overwritten
	}

	// and v3 with the same bytes and threshold does compress, so the refusals
	// above are the version and not something else
	p[0] = 3;
	p[1] = 0;
	TEST_ASSERT(EffectsV3_MaybeCompress(&p, &len, 1) == true);

	rm_free(p);
}

//------------------------------------------------------------------------------
// robustness
//------------------------------------------------------------------------------

// every field in the compressed header comes off the wire, so sweep them
//
// Not a search for a specific bug: this makes all six refusal paths execute,
// which is what a sanitizer run needs. Each frees the decompression buffer on
// the way out, and a missed or repeated free is invisible to a test that only
// checks status.
//
// Two invariants hold for EVERY input:
//
//   * status is OK or a refusal - never anything else, never a crash. These
//     payloads arrive over replication and are applied on the main thread.
//   * on any refusal '*plain' is NULL, or every corrupt payload leaks.
//
// Where a mutation happens to stay valid, the plaintext is checked rather
// than just freed - otherwise a decoder that accepted corruption and returned
// the wrong bytes would pass.
static void _check_refusal_is_clean
(
	const char *body,
	size_t body_len,
	const char *expect_plain,
	size_t expect_plain_len
) {
	char                   *plain = NULL;
	size_t                  pl    = 0;
	EffectsV3CompressFault  f     = EFFECTS_V3_COMPRESS_OK;

	EffectsV3Status st = EffectsV3_OpenCompressed(body, body_len, &plain, &pl, &f);

	TEST_ASSERT(st == EFFECTS_V3_OK       ||
	            st == EFFECTS_V3_TRUNCATED ||
	            st == EFFECTS_V3_MALFORMED);

	if(st == EFFECTS_V3_OK) {
		// a mutation can land on a still-valid payload; if it decoded, it must
		// have decoded correctly
		TEST_ASSERT(plain != NULL);
		TEST_ASSERT(pl == expect_plain_len);
		TEST_ASSERT(memcmp(plain, expect_plain, pl) == 0);
		rm_free(plain);
	} else {
		TEST_ASSERT(plain == NULL);
		TEST_ASSERT(pl == 0);
	}
}

void test_truncation_and_corruption_sweep() {
	size_t  records_len = 4000;
	size_t  len;
	char   *p = _payload(records_len, true, &len);

	char *records = rm_malloc(records_len);
	memcpy(records, p + 2, records_len);

	TEST_ASSERT(EffectsV3_MaybeCompress(&p, &len, 64) == true);

	const char *body     = p + EFFECTS_V3_HEADER_LEN;
	size_t      body_len = len - EFFECTS_V3_HEADER_LEN;

	// every truncation, including zero bytes
	for(size_t take = 0; take <= body_len; take++) {
		_check_refusal_is_clean(body, take, records, records_len);
	}

	// every byte of the body, flipped four ways. The twelve byte prefix is the
	// part that matters most - those are the lengths that drive the allocation
	// and the checksum that gates it - but the frame bytes are swept too, so
	// zstd's own rejection path frees correctly as well.
	static const unsigned char PATTERNS[] = { 0x00, 0xFF, 0x01, 0x80 };
	char *scratch = rm_malloc(body_len);

	for(size_t off = 0; off < body_len; off++) {
		for(size_t k = 0; k < sizeof(PATTERNS); k++) {
			memcpy(scratch, body, body_len);
			if(PATTERNS[k] == 0x00 || PATTERNS[k] == 0xFF) {
				scratch[off] = (char)PATTERNS[k];
			} else {
				scratch[off] = (char)((unsigned char)scratch[off] ^ PATTERNS[k]);
			}
			_check_refusal_is_clean(scratch, body_len, records, records_len);
		}
	}

	rm_free(scratch);
	rm_free(records);
	rm_free(p);
}

//------------------------------------------------------------------------------
// who owns the compressed bit
//------------------------------------------------------------------------------

// re-encoding a payload that ARRIVED compressed must not claim compressed
//
// A re-encode writes back the flags the decoder carried over, which is right
// for every bit except this one: the compressed bit describes THE BODY AS
// WRITTEN, and a re-encode writes the plaintext the decoder inflated.
// Inheriting it emits a header claiming compressed over plaintext, which a
// reader then tries to inflate and refuses.
//
// THIS STATE IS UNREACHABLE TODAY - EffectsV3_Encode has no callers - so it is
// built by hand rather than reached through a decode; otherwise the guard
// stays unfalsifiable until someone else trips over it.
//
// Compression is OFF here so nothing can set the bit legitimately - the only
// way it can appear is by being inherited.
void test_reencode_does_not_inherit_the_compressed_flag() {
	Config_Option_set(Config_EFFECTS_VERSION, "3", NULL);
	Config_Option_set(Config_EFFECTS_COMPRESSION, "0", NULL);

	// exactly what a decode of a compressed payload leaves behind
	EffectsV3Records recs;
	recs.version = 3;
	recs.flags   = EFFECTS_V3_FLAG_COMPRESSED;
	recs.records = NULL;
	recs.n       = 0;

	EffectsBuffer *eb = EffectsBuffer_New();
	TEST_ASSERT(EffectsV3_Encode(&recs, eb) == true);

	size_t          len = 0;
	unsigned char  *out = EffectsBuffer_Buffer(eb, &len);

	TEST_ASSERT(out != NULL);
	TEST_ASSERT(len >= EFFECTS_V3_HEADER_LEN);
	TEST_ASSERT(out[0] == 3);                                        // version kept
	TEST_ASSERT((out[1] & EFFECTS_V3_FLAG_COMPRESSED) == 0);         // bit NOT inherited

	rm_free(out);
	EffectsBuffer_Free(eb);
}

// an empty compressed payload must decode the same way on every platform
//
// fmemopen(p, 0) is EINVAL on Darwin and a valid empty stream on glibc, so a
// zero length plaintext is a platform split unless the reader guards it: the
// same bytes decoded to zero records on Linux and were refused as MALFORMED
// on macOS.
//
// Neither encoder emits one - the worth-it rule never compresses an empty
// record stream - so this is reachable only from a peer. Rust accepts it and
// the uncompressed form (03 00) is accepted here, so refusing it is
// divergence in both directions at once.
void test_empty_compressed_payload_decodes_everywhere() {
	Config_Option_set(Config_EFFECTS_VERSION, "3", NULL);

	// a real frame over zero bytes, not hand-rolled - the point is that the
	// payload is VALID and only its length is degenerate
	char   frame[64];
	size_t frame_len = ZSTD_compress(frame, sizeof(frame), "", 0, 1);
	TEST_ASSERT(!ZSTD_isError(frame_len));

	size_t len = EFFECTS_V3_HEADER_LEN + EFFECTS_V3_COMPRESSED_PREFIX + frame_len;
	char  *p   = rm_malloc(len);

	p[0] = 3;
	p[1] = EFFECTS_V3_FLAG_COMPRESSED;
	_put_u32(p + 2,  0);                 // uncompressed_length
	_put_u32(p + 6,  (uint32_t)frame_len);
	_put_u32(p + 10, CRC32("", 0));      // checksum of nothing
	memcpy(p + EFFECTS_V3_HEADER_LEN + EFFECTS_V3_COMPRESSED_PREFIX, frame, frame_len);

	// the codec accepts it
	char   *plain     = NULL;
	size_t  plain_len = 1;
	TEST_ASSERT(EffectsV3_OpenCompressed(p + EFFECTS_V3_HEADER_LEN,
				len - EFFECTS_V3_HEADER_LEN, &plain, &plain_len, NULL)
			== EFFECTS_V3_OK);
	TEST_ASSERT(plain_len == 0);
	rm_free(plain);

	// and so does the reader, which is where the platform split was: it opens
	// and yields zero records rather than refusing
	EffectsV3Reader r;
	TEST_ASSERT(EffectsV3_ReaderOpen(p, len, &r) == EFFECTS_V3_OK);

	EffectsV3Record rec;
	TEST_ASSERT(EffectsV3_ReaderNext(&r, &rec) == false);
	TEST_ASSERT(EffectsV3_ReaderStatus(&r) == EFFECTS_V3_OK);

	EffectsV3_ReaderClose(&r);
	rm_free(p);
}

TEST_LIST = {
	{ "crc32_known_answers",                   test_crc32_known_answers},
	{ "worth_it_boundary",                     test_worth_it_boundary},
	{ "round_trip",                            test_round_trip},
	{ "double_compression_refused",            test_double_compression_refused},
	{ "threshold_is_a_byte_count",             test_threshold_is_a_byte_count},
	{ "incompressible_stays_uncompressed",     test_incompressible_stays_uncompressed},
	{ "refusals",                              test_refusals},
	{ "declared_length_is_an_allocation_ceiling", test_declared_length_is_an_allocation_ceiling},
	{ "short_expansion_is_still_a_mismatch",   test_short_expansion_is_still_a_mismatch},
	{ "lying_length_refused_before_allocation", test_a_lying_length_is_refused_before_it_is_allocated},
	{ "plaintext_allocation_cannot_abort",     test_plaintext_allocation_cannot_abort},
	{ "concatenated_frames_are_refused",       test_concatenated_frames_are_refused},
	{ "header_fields_are_little_endian",       test_header_fields_are_little_endian},
	{ "pre_v3_payload_is_never_compressed",    test_pre_v3_payload_is_never_compressed},
	{ "truncation_and_corruption_sweep",       test_truncation_and_corruption_sweep},
	{ "reencode_does_not_inherit_the_compressed_flag", test_reencode_does_not_inherit_the_compressed_flag},
	{ "empty_compressed_payload_decodes_everywhere", test_empty_compressed_payload_decodes_everywhere},
	{ NULL, NULL }
};
