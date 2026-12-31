/*
 * Copyright FalkorDB Ltd. 2023 - present
 * Licensed under the Server Side Public License v1 (SSPLv1).
 */

#include "RG.h"
#include "serializer_io.h"
#include "serializer_io_internal.h"
#include "../util/rmalloc.h"

#include <stdio.h>
#include <stdarg.h>
#include <stdint.h>
#include <unistd.h>

#define BUFFER_SIZE 256000  // buffered-searializer buffer size 256KB

// probe whether a FILE* stream backend hit a read error / end of file
static bool Stream_IsError
(
	void *stream  // FILE*
) {
	FILE *f = (FILE*)stream;
	return ferror(f) != 0 || feof(f) != 0;
}

// probe whether a RedisModuleIO backend hit an IO error (e.g. short read)
static bool RedisIO_IsError
(
	void *stream  // RedisModuleIO*
) {
	return RedisModule_IsIOError((RedisModuleIO*)stream);
}

// latch a short read / backend IO error and longjmp straight to the armed
// landing pad; reached only from the TryRead API. the decoder dispatcher arms
// the handler for the whole decode, so an armed abort jumps; an unarmed reader
// (e.g. graph offload) just latches the flag and returns. the error reason is
// left empty on purpose: Redis logs short reads itself
static void _SerializerIO_Abort
(
	SerializerIO io  // serializer
) {
	io->error = true;
	if(io->armed) {
		longjmp(io->handler, 1);
	}
}

//------------------------------------------------------------------------------
// Serializer Write API
//------------------------------------------------------------------------------

// macro for creating the stream serializer write functions
#define SERIALIZERIO_WRITE(suffix, t)                          \
void SerializerIO_Write##suffix(SerializerIO io, t value) {    \
	ASSERT(io != NULL);                                        \
	io->Write##suffix(io->stream, value);                      \
}

SERIALIZERIO_WRITE(Unsigned, uint64_t)
SERIALIZERIO_WRITE(Signed, int64_t)
SERIALIZERIO_WRITE(String, RedisModuleString*)
SERIALIZERIO_WRITE(Double, double)
SERIALIZERIO_WRITE(Float, float)
SERIALIZERIO_WRITE(LongDouble, long double)

// write buffer to stream
void SerializerIO_WriteBuffer
(
	SerializerIO io,   // stream to write to
	const void *buff,  // buffer
	size_t len         // number of bytes to write
) {
	ASSERT(io != NULL);
	io->WriteBuffer(io->stream, buff, len);
}

// macro for creating stream serializer write functions
#define STREAM_WRITE(suffix, t)                         \
static void Stream_Write##suffix(void *stream, t v) {   \
	FILE *f = (FILE*)stream;                            \
	size_t n = fwrite(&v, sizeof(t), 1 , f);            \
	ASSERT(n == 1);                                     \
}

// create stream write functions
STREAM_WRITE(Unsigned, uint64_t)          // Stream_WriteUnsigned
STREAM_WRITE(Signed, int64_t)             // Stream_WriteSigned
STREAM_WRITE(Double, double)              // Stream_WriteDouble
STREAM_WRITE(Float, float)                // Stream_WriteFloat
STREAM_WRITE(LongDouble, long double)     // Stream_WriteLongDouble
STREAM_WRITE(String, RedisModuleString*)  // Stream_WriteString

// write buffer to stream
static void Stream_WriteBuffer
(
	void *stream,      // stream to write to
	const void *buff,  // buffer
	size_t n           // number of bytes to write
) {
	FILE *f = (FILE*)stream;

	// write size
	size_t written = fwrite(&n, sizeof(size_t), 1, f);
	ASSERT(written == 1);

	// write data
	if (n > 0) {
		written = fwrite(buff, n, 1, f);
		ASSERT(written == 1);
	}
}

// macro for creating stream serializer read functions
//
// on a short read the value is left zeroed and feof/ferror is set on the stream;
// Stream_IsError reports it so the read layer latches the sticky error flag
#define STREAM_READ(suffix, t)                      \
	static t Stream_Read##suffix(void *stream) {    \
		ASSERT(stream != NULL);                     \
		FILE *f = (FILE*)stream;                    \
		t v = (t)0;                                 \
		fread(&v, sizeof(t), 1, f);                 \
		return v;                                   \
	}

// create stream read functions
STREAM_READ(Unsigned, uint64_t)          // Stream_ReadUnsigned
STREAM_READ(Signed, int64_t)             // Stream_ReadSigned
STREAM_READ(Double, double)              // Stream_ReadDouble
STREAM_READ(Float, float)                // Stream_ReadFloat
STREAM_READ(LongDouble, long double)     // Stream_ReadLongDouble
STREAM_READ(String, RedisModuleString*)  // Stream_ReadString

// read buffer from stream
static void *Stream_ReadBuffer
(
	void *stream,  // stream to read from
	size_t *n      // [optional] number of bytes read
) {
	ASSERT(stream != NULL);

	FILE *f = (FILE*)stream;

	// read buffer's size
	// on a short read leave the length at zero and bail out, never allocating
	// from a garbage length; feof/ferror is reported by Stream_IsError
	size_t len = 0;
	if(fread(&len, sizeof(size_t), 1, f) != 1) {
		if(n != NULL) *n = 0;
		return NULL;
	}

	void *data = rm_malloc(sizeof(char) * len);

	// read data
	if (len > 0) {
		if(fread(data, len, 1, f) != 1) {
			// short read on the payload
			rm_free(data);
			if(n != NULL) *n = 0;
			return NULL;
		}
	}

	if(n != NULL) *n = len;

	return data;
}

//------------------------------------------------------------------------------
// Serializer Read API
//------------------------------------------------------------------------------
//
// reads go through the SerializerIO_TryRead* variants: each performs the read
// then probes the backend; on a short read it latches the sticky error flag
// and, if a landing pad is armed, longjmps to it - so decoders never have to
// test for a short read after a read. an unarmed reader (e.g. graph offload)
// just latches the flag and returns

// macro for creating the try-read serializer functions
#define SERIALIZERIO_TRY_READ(suffix, t)                               \
t SerializerIO_TryRead##suffix(SerializerIO io) {                      \
	ASSERT(io != NULL);                                                \
	t value = io->Read##suffix(io->stream);                            \
	if(unlikely(io->IsError != NULL && io->IsError(io->stream))) {     \
		_SerializerIO_Abort(io);  /* latches + longjmps */             \
	}                                                                  \
	return value;                                                      \
}

SERIALIZERIO_TRY_READ(Unsigned, uint64_t)
SERIALIZERIO_TRY_READ(Signed, int64_t)
SERIALIZERIO_TRY_READ(String, RedisModuleString*)
SERIALIZERIO_TRY_READ(Double, double)
SERIALIZERIO_TRY_READ(Float, float)
SERIALIZERIO_TRY_READ(LongDouble, long double)

// try to read a buffer from stream, aborting the decode on a short read
void *SerializerIO_TryReadBuffer
(
	SerializerIO io,  // stream
	size_t *lenptr    // number of bytes to read
) {
	ASSERT(io != NULL);

	size_t len = 0;
	void *data = io->ReadBuffer(io->stream, &len);

	if(unlikely(io->IsError != NULL && io->IsError(io->stream))) {
		// free the partial read before the jump would orphan it
		if(data != NULL) rm_free(data);
		if(lenptr != NULL) *lenptr = 0;
		_SerializerIO_Abort(io);  // latches + longjmps
	}

	if(lenptr != NULL) *lenptr = len;
	return data;
}

// try to read a NUL-terminated string, see serializer_io.h
char *SerializerIO_TryReadCString
(
	SerializerIO io  // stream
) {
	ASSERT(io != NULL);

	size_t len = 0;
	char *s = SerializerIO_TryReadBuffer(io, &len);  // aborts on a short read

	// a buffer that doesn't end in NUL is malformed; fail the decode
	if(len == 0 || s[len - 1] != '\0') {
		SerializerIO_SetError(io, "string of %zu bytes is not NUL-terminated",
				len);  // latches + longjmps
	}

	return s;
}

// returns true if a short read / IO error was encountered during decoding
bool SerializerIO_Error
(
	SerializerIO io  // serializer
) {
	ASSERT(io != NULL);
	return io->error;
}

// fail the decode, see serializer_io.h
void SerializerIO_SetError
(
	SerializerIO io,    // serializer
	const char *fmt,    // what was wrong with the payload
	...
) {
	ASSERT(io  != NULL);
	ASSERT(fmt != NULL);

	if(!io->error) {
		va_list args;
		va_start(args, fmt);
		vsnprintf(io->error_reason, sizeof(io->error_reason), fmt, args);
		va_end(args);
	}

	io->error = true;

	// abort to the landing pad; the reason is logged there, where
	// the key name is known. unarmed callers fall through to the sticky-flag path
	if(io->armed) {
		longjmp(io->handler, 1);
	}
}

// why the decode failed, see serializer_io.h
const char *SerializerIO_ErrorReason
(
	SerializerIO io  // serializer
) {
	ASSERT(io != NULL);

	// every malformed-data reason is set in one place, via SerializerIO_SetError;
	// a short read leaves the reason empty (Redis reports those itself)
	if(io->error && io->error_reason[0] != '\0') {
		return io->error_reason;
	}

	return NULL;
}

// arm the abort handler, see serializer_io.h
jmp_buf *SerializerIO_Arm
(
	SerializerIO io  // serializer
) {
	ASSERT(io != NULL);
	ASSERT(io->armed == false);  // handlers don't nest
	io->armed = true;
	return &io->handler;
}

// tear down the abort handler, see serializer_io.h
void SerializerIO_Disarm
(
	SerializerIO io  // serializer
) {
	ASSERT(io != NULL);
	io->armed = false;
}

// stash the in-flight object, see serializer_io.h
void SerializerIO_SetContext
(
	SerializerIO io,  // serializer
	void *context     // object to recover at the landing pad
) {
	ASSERT(io != NULL);
	io->context = context;
}

// fetch the in-flight object, see serializer_io.h
void *SerializerIO_GetContext
(
	SerializerIO io  // serializer
) {
	ASSERT(io != NULL);
	return io->context;
}

//------------------------------------------------------------------------------
// Buffered Serializer Read & Write API Version 2
//------------------------------------------------------------------------------

// load buffer from stream to memory
// returns false on a short read (the underlying RedisModuleIO latched an error)
static bool _load_buffer
(
	BufferedIO *buffer  // buffer
) {
	// make sure current buffer is depleted
	ASSERT(buffer->count == buffer->cap);

	// an in-memory payload is a single buffer, there's nothing to load after it
	if(buffer->stream == NULL) {
		SerializerIO_SetError(buffer->io, "payload ended unexpectedly");
		return false;
	}

	// free old buffer
	if(buffer->buffer != NULL) {
		rm_free(buffer->buffer);
		buffer->buffer = NULL;
	}

	// read new buffer from stream
	size_t cap = 0;
	buffer->buffer =
		(unsigned char*)RedisModule_LoadStringBuffer(buffer->stream, &cap);

	// reset offset
	buffer->count = 0;

	// a short read yields a NULL buffer and latches the IO error on the stream
	if(buffer->buffer == NULL || RedisModule_IsIOError(buffer->stream)) {
		buffer->cap = 0;
		return false;
	}

	// the encoder never flushes an empty buffer
	if(unlikely(cap == 0)) {
		SerializerIO_SetError(buffer->io, "empty serializer buffer");
		buffer->cap = 0;
		return false;
	}

	buffer->cap = cap;
	return true;
}

// flush buffer to underline stream
static void _flush_buffer
(
	BufferedIO *buffer  // buffer
) {
	// empty buffer
	if(unlikely(buffer->count == 0)) {
		return;
	}

	//--------------------------------------------------------------------------
	// flush buffer to stream
	//--------------------------------------------------------------------------

	// write buffer
	RedisModule_SaveStringBuffer(buffer->stream, (const char*)buffer->buffer,
			buffer->count);

	// reset buffer
	buffer->count = 0;
}

// try to accommodate n additional bytes
// if there's no room the buffer is flushed
static inline bool _accommodate
(
	BufferedIO *buffer,  // buffer
	size_t n             // number of bytes to write
) {
	ASSERT(n > 0);

	// flush in case there's not enough room in buffer
	if((buffer->cap - buffer->count) < n) {
		_flush_buffer(buffer);

		// once flushed we can accommodate only if n <= buffer's capacity
		return n <= buffer->cap;
	}

	// there's enough space in buffer to accommodate additional n bytes
	return true;
}

// Must declare as a struct because C _Generic will not tell apart the following
// typedef char* blob_t
typedef struct { char* ptr; } blob_t;

// enum flaging the encoded types
// primitive types are prefixed by their serializer_type_t byte
typedef enum {
	SERIALIZER_TYPE_BYTES       = 0, // byte buffers have a length prefix after
	                                 // their type prefix
	SERIALIZER_TYPE_FLOAT       = 1,
	SERIALIZER_TYPE_DOUBLE      = 2,
	SERIALIZER_TYPE_SIGNED      = 3,
	SERIALIZER_TYPE_UNSIGNED    = 4,
	SERIALIZER_TYPE_LONG_DOUBLE = 5,
	SERIALIZER_TYPE_BLOB        = 6  // found at the end of a buffer
	                                 // signals that the next write will be a
	                                 // standalone blob
} serializer_type_t;

// Helper macro to encode the type
#define TYPE_ENCODE(t) ((uint8_t) _Generic((t){0},       \
	char*            : SERIALIZER_TYPE_BYTES,            \
	float            : SERIALIZER_TYPE_FLOAT,            \
	double           : SERIALIZER_TYPE_DOUBLE,           \
	int64_t          : SERIALIZER_TYPE_SIGNED,           \
	uint64_t         : SERIALIZER_TYPE_UNSIGNED,         \
	long double      : SERIALIZER_TYPE_LONG_DOUBLE,      \
	blob_t           : SERIALIZER_TYPE_BLOB))

// write the given type to buffer
#define SERIALIZER_WRITE_TYPE(t)                                    \
	ASSERT (buffer->count < buffer->cap);                           \
	*((uint8_t*)(buffer->buffer + buffer->count)) = TYPE_ENCODE(t); \
	buffer->count++;

// read the type
#define SERIALIZER_READ_TYPE(s)                                     \
	ASSERT (buffer->count < buffer->cap);                           \
	s = *((uint8_t*)(buffer->buffer + buffer->count));              \
	buffer->count++;

// check that the type being read matches expectations
// a mismatch fails the decode: returns 0 from the enclosing read function
#define SERIALIZER_VALIDATE_TYPE(t)                                  \
do {                                                                 \
	uint8_t s = *((uint8_t*)(buffer->buffer + buffer->count));       \
	buffer->count++;                                                 \
	if(unlikely(s != TYPE_ENCODE(t))) {                              \
		SerializerIO_SetError(buffer->io, "unexpected value type");        \
		return (t)0;                                                 \
	}                                                                \
} while (0);


// Encode the size required to write PRIMITIVE types
#define REQUIRED_SIZE(t) (sizeof(t) + sizeof(uint8_t))

// macro for creating both read and write buffered RDB serializer functions
#define BUFFERED_SERIALIZERV2_READ_WRITE(suffix, t)             \
/* buffer serializerio write function*/                         \
static void BufferSerializerIOv2_Write##suffix(void *io, t v) { \
	BufferedIO *buffer = (BufferedIO*)io;                       \
                                                                \
	/* make sure buffer has enough room */                      \
	_accommodate(buffer, REQUIRED_SIZE(t));                     \
                                                                \
	/* in DEBUG mode we write the value type */                 \
	SERIALIZER_WRITE_TYPE(t)                                    \
                                                                \
	/* write value to buffer */                                 \
	*((t*)(buffer->buffer + buffer->count)) = v;                \
                                                                \
	/* update buffer offset */                                  \
	buffer->count += sizeof(t);                                 \
}                                                               \
                                                                \
/* buffer serializerio read function*/                          \
static t BufferSerializerIOv2_Read##suffix(void *io) {          \
	BufferedIO *buffer = (BufferedIO*)io;                       \
                                                                \
	/* load buffer if depleted */                               \
	if(unlikely(buffer->count == buffer->cap)) {                \
		if(!_load_buffer(buffer)) {                             \
			/* short read - latched via Buffered_IsError */     \
			return (t)0;                                        \
		}                                                       \
	}                                                           \
                                                                \
	/* a malformed buffer may not hold a full value */          \
	if(unlikely((buffer->cap - buffer->count) < REQUIRED_SIZE(t))) { \
		SerializerIO_SetError(buffer->io, "value overruns its buffer"); \
		return (t)0;                                            \
	}                                                           \
                                                                \
	/* validate type */                                         \
	SERIALIZER_VALIDATE_TYPE(t)                                 \
                                                                \
	/* read value */                                            \
	t v = *(t*)(buffer->buffer + buffer->count);                \
                                                                \
	/* update offset */                                         \
	buffer->count += sizeof(t);                                 \
                                                                \
	return v;                                                   \
}

//------------------------------------------------------------------------------
// create buffer serializer read & write functions
//------------------------------------------------------------------------------

// BufferSerializerIOv2_ReadFloat & BufferSerializerIOv2_WriteFloat
BUFFERED_SERIALIZERV2_READ_WRITE(Float, float)

// BufferSerializerIOv2_ReadDouble & BufferSerializerIOv2_WriteDouble
BUFFERED_SERIALIZERV2_READ_WRITE(Double, double)

// BufferSerializerIOv2_ReadSigned & BufferSerializerIOv2_WriteSigned
BUFFERED_SERIALIZERV2_READ_WRITE(Signed, int64_t)

// BufferSerializerIOv2_ReadUnsigned & BufferSerializerIOv2_WriteUnsigned
BUFFERED_SERIALIZERV2_READ_WRITE(Unsigned, uint64_t)

// BufferSerializerIOv2_ReadLongDouble & BufferSerializerIOv2_WriteLongDouble
BUFFERED_SERIALIZERV2_READ_WRITE(LongDouble, long double)

// write buffer to stream
void BufferSerializerIOv2_WriteBuffer
(
	void *io,           // serializer
	const void *value,  // value
	size_t len          // value size
) {
	ASSERT (io != NULL) ;
	ASSERT (len == 0 || (len > 0 && value != NULL)) ;

	BufferedIO *buffer = (BufferedIO*)io ;

	if (REQUIRED_SIZE(size_t) + len > buffer->cap) {
		// value is too big, we will write as a blob
		// signal that a standalone buffer is coming then flush
		bool res = _accommodate(buffer, sizeof(uint8_t));
		ASSERT (res == true);
		SERIALIZER_WRITE_TYPE(blob_t);
		_flush_buffer(buffer);
		RedisModule_SaveStringBuffer(buffer->stream, value, len);
	} else {
		// make sure value has enough room
		bool res = _accommodate (buffer, REQUIRED_SIZE (size_t) + len) ;
		ASSERT (res == true) ;
		// write the value type
		SERIALIZER_WRITE_TYPE (char*) ;

		// add to buffer
		// write value length to stream
		*((size_t*)(buffer->buffer + buffer->count)) = len ;
		buffer->count += sizeof (size_t) ;

		// write value to buffer
		if (len > 0) {
			memcpy (buffer->buffer + buffer->count, value, len) ;
			buffer->count += len;
		}
	}
}

// read buffer from stream
void *BufferSerializerIOv2_ReadBuffer
(
	void *io,       // stream
	size_t *lenptr  // number of bytes to read
) {
	BufferedIO *buffer = (BufferedIO*) io ;

	ASSERT (buffer->count <= buffer->cap) ;

	// load buffer if depleted
	if (unlikely (buffer->count == buffer->cap)) {
		if(!_load_buffer (buffer)) {
			// short read - the read layer latches via Buffered_IsError
			if(lenptr != NULL) *lenptr = 0;
			return NULL;
		}
	}

	ASSERT (buffer->cap > 0) ;

	// ensure at least 1 byte available for the type field
	if (buffer->count >= buffer->cap) {
		RedisModule_Log (NULL, "warning",
			"BufferSerializer ReadBuffer: no bytes available for type field "
			"(count: %zu, cap: %zu)", buffer->count, buffer->cap) ;
		SerializerIO_SetError(buffer->io, "no room for a value type") ;
		goto fail ;
	}

	// find the type
	uint8_t info_type ;
	SERIALIZER_READ_TYPE (info_type) ;

	void *ret = NULL ;

	// large string stand on their own
	// they're not encoded within the buffer, they are the buffer
	if (info_type == TYPE_ENCODE (blob_t)) {
		// blob marker is only valid at the end of a buffer
		if (buffer->count != buffer->cap) {
			RedisModule_Log (NULL, "warning",
				"BufferSerializer ReadBuffer: blob type found at unexpected "
				"position (count: %zu, cap: %zu)", buffer->count, buffer->cap) ;
			SerializerIO_SetError(buffer->io, "misplaced blob marker") ;
			goto fail ;
		}

		if(!_load_buffer (buffer)) {
			// short read - the read layer latches via Buffered_IsError
			if(lenptr != NULL) *lenptr = 0;
			return NULL;
		}

		ret = buffer->buffer ;

		if(lenptr != NULL) {
			*lenptr = buffer->cap;
		}

		// reset serializer buffer
		buffer->cap    = 0;
		buffer->count  = 0;
		buffer->buffer = NULL;

	} else if (info_type == TYPE_ENCODE (char *)) {
		// ensure enough bytes remain for the length field
		if ((buffer->cap - buffer->count) < sizeof (size_t)) {
			RedisModule_Log (NULL, "warning",
				"BufferSerializer ReadBuffer: insufficient bytes for length "
				"field (remaining: %zu, needed: %zu)",
				(size_t) (buffer->cap - buffer->count), sizeof (size_t)) ;
			SerializerIO_SetError(buffer->io, "no room for a buffer length") ;
			goto fail ;
		}

		// read buffer len
		size_t l = *(size_t*) (buffer->buffer + buffer->count) ;
		buffer->count += sizeof (size_t) ;

		// ensure the declared buffer fits within the remaining bytes
		if (l > (buffer->cap - buffer->count)) {
			RedisModule_Log (NULL, "warning",
				"BufferSerializer ReadBuffer: sub-buffer length %zu exceeds "
				"remaining bytes %zu",
				l, (size_t) (buffer->cap - buffer->count)) ;
			SerializerIO_SetError(buffer->io, "buffer length overruns its buffer") ;
			goto fail ;
		}

		// copy buffer
		ret = rm_malloc (sizeof(char) * l) ;

		if (l > 0) {
			memcpy (ret, buffer->buffer + buffer->count, l) ;
		}

		buffer->count += l ;
		if (lenptr != NULL) {
			*lenptr = l ;
		}
	} else {
		// unexpected type — malformed buffer
		RedisModule_Log (NULL, "warning",
			"BufferSerializer ReadBuffer: unexpected type %u, "
			"expected bytes (%u) or blob (%u)",
			(unsigned) info_type,
			(unsigned) TYPE_ENCODE (char *),
			(unsigned) TYPE_ENCODE (blob_t)) ;

		SerializerIO_SetError(buffer->io, "unexpected buffer type") ;
		goto fail ;
	}

	return ret ;

fail:
	// malformed buffer, latched via Buffered_IsError
	if (lenptr != NULL) {
		*lenptr = 0 ;
	}
	return NULL ;
}

//------------------------------------------------------------------------------
// Serializer Create API
//------------------------------------------------------------------------------

// create a serializer which uses stream
SerializerIO SerializerIO_FromStream
(
	FILE *f,      // stream
	bool encoder  // true for encoder, false decoder
) {
	ASSERT(f != NULL);

	SerializerIO serializer = rm_calloc(1, sizeof(struct SerializerIO_Opaque));

	serializer->stream    = (void*)f;
	serializer->encoder   = encoder;
	serializer->free_buff = false;

	// set serializer function pointers
	serializer->WriteUnsigned   = Stream_WriteUnsigned;
	serializer->WriteSigned     = Stream_WriteSigned;
	serializer->WriteString     = Stream_WriteString;
	serializer->WriteBuffer     = Stream_WriteBuffer;
	serializer->WriteDouble     = Stream_WriteDouble;
	serializer->WriteFloat      = Stream_WriteFloat;
	serializer->WriteLongDouble = Stream_WriteLongDouble;

	serializer->ReadFloat       = Stream_ReadFloat;
	serializer->ReadDouble      = Stream_ReadDouble;
	serializer->ReadSigned      = Stream_ReadSigned;
	serializer->ReadBuffer      = Stream_ReadBuffer;
	serializer->ReadString      = Stream_ReadString;
	serializer->ReadUnsigned    = Stream_ReadUnsigned;
	serializer->ReadLongDouble  = Stream_ReadLongDouble;

	// decoders latch short reads via the backend error probe
	if(!encoder) serializer->IsError = Stream_IsError;

	return serializer;
}

// create a serializer which uses RedisIO
SerializerIO SerializerIO_FromRedisModuleIO
(
	RedisModuleIO *io,  // redis module io
	bool encoder        // true for encoder, false decoder
) {
	ASSERT(io != NULL);

	SerializerIO serializer = rm_calloc(1, sizeof(struct SerializerIO_Opaque));

	serializer->stream    = io;
	serializer->encoder   = encoder;
	serializer->free_buff = false;

	// set serializer function pointers
	serializer->WriteUnsigned   = (void (*)(void*, uint64_t))RedisModule_SaveUnsigned;
	serializer->WriteSigned     = (void (*)(void*, int64_t))RedisModule_SaveSigned;
	serializer->WriteString     = (void (*)(void*, RedisModuleString*))RedisModule_SaveString;
	serializer->WriteBuffer     = (void (*)(void*, const void*, size_t))RedisModule_SaveStringBuffer;
	serializer->WriteDouble     = (void (*)(void*, double))RedisModule_SaveDouble;
	serializer->WriteFloat      = (void (*)(void*, float))RedisModule_SaveFloat;
	serializer->WriteLongDouble = (void (*)(void*, long double))RedisModule_SaveLongDouble;

	serializer->ReadFloat       = (float (*)(void*))RedisModule_LoadFloat;
	serializer->ReadDouble      = (double (*)(void*))RedisModule_LoadDouble;
	serializer->ReadSigned      = (int64_t (*)(void*))RedisModule_LoadSigned;
	serializer->ReadBuffer      = (void* (*)(void*, size_t*))RedisModule_LoadStringBuffer;
	serializer->ReadString      = (RedisModuleString* (*)(void*))RedisModule_LoadString;
	serializer->ReadUnsigned    = (uint64_t (*)(void*))RedisModule_LoadUnsigned;
	serializer->ReadLongDouble  = (long double (*)(void*))RedisModule_LoadLongDouble;

	// decoders latch short reads via the backend error probe
	if(!encoder) serializer->IsError = RedisIO_IsError;

	return serializer;
}

// create a buffered serializer which uses RedisIO
SerializerIO SerializerIOv2_FromBufferedRedisModuleIO
(
	RedisModuleIO *io,  // redis module io
	bool encoder        // true for encoder, false decoder
) {
	ASSERT(io != NULL);

	BufferedIO *buffer_io = rm_calloc(1, sizeof(BufferedIO));

	buffer_io->stream = io;

	if(encoder == true) {
		// serializer used for graph encoding
		buffer_io->cap    = BUFFER_SIZE;
		buffer_io->count  = 0;
		buffer_io->buffer = rm_malloc(sizeof(unsigned char) * BUFFER_SIZE);
	} else {
		// serializer used for graph decoding
		buffer_io->cap    = 0;
		buffer_io->count  = 0;
		buffer_io->buffer = NULL;
	}

	SerializerIO serializer = rm_calloc(1, sizeof(struct SerializerIO_Opaque));

	// set serializer function pointers
	serializer->WriteUnsigned   = BufferSerializerIOv2_WriteUnsigned;
	serializer->WriteSigned     = BufferSerializerIOv2_WriteSigned;
	serializer->WriteString     = (void (*)(void*, RedisModuleString*))RedisModule_SaveString;
	serializer->WriteBuffer     = BufferSerializerIOv2_WriteBuffer;
	serializer->WriteDouble     = BufferSerializerIOv2_WriteDouble;
	serializer->WriteFloat      = BufferSerializerIOv2_WriteFloat;
	serializer->WriteLongDouble = BufferSerializerIOv2_WriteLongDouble;

	serializer->ReadFloat       = BufferSerializerIOv2_ReadFloat;
	serializer->ReadDouble      = BufferSerializerIOv2_ReadDouble;
	serializer->ReadSigned      = BufferSerializerIOv2_ReadSigned;
	serializer->ReadBuffer      = BufferSerializerIOv2_ReadBuffer;
	serializer->ReadString      = (RedisModuleString* (*)(void*))RedisModule_LoadString;
	serializer->ReadUnsigned    = BufferSerializerIOv2_ReadUnsigned;
	serializer->ReadLongDouble  = BufferSerializerIOv2_ReadLongDouble;

	serializer->stream    = buffer_io;
	serializer->encoder   = encoder;
	serializer->free_buff = true;

	// back-pointer so the buffered reader can report malformed framing through
	// the single SerializerIO_SetError API
	buffer_io->io = serializer;

	// decoders latch short reads via the backend error probe
	if(!encoder) serializer->IsError = Buffered_IsError;

	return serializer;
}

//------------------------------------------------------------------------------
// In-memory payload reader
//------------------------------------------------------------------------------

// read a value of an untagged payload
#define PAYLOAD_READ(suffix, t)                                             \
static t Payload_Read##suffix(void *io) {                                   \
	BufferedIO *buffer = (BufferedIO*)io;                                   \
	t v = (t)0;                                                             \
	if(unlikely((buffer->cap - buffer->count) < sizeof(t))) {               \
		SerializerIO_SetError(buffer->io, "payload ended unexpectedly");    \
		return v;                                                           \
	}                                                                       \
	memcpy(&v, buffer->buffer + buffer->count, sizeof(t));                  \
	buffer->count += sizeof(t);                                             \
	return v;                                                               \
}

PAYLOAD_READ(Unsigned, uint64_t)         // Payload_ReadUnsigned
PAYLOAD_READ(Signed, int64_t)            // Payload_ReadSigned
PAYLOAD_READ(Double, double)             // Payload_ReadDouble
PAYLOAD_READ(Float, float)               // Payload_ReadFloat
PAYLOAD_READ(LongDouble, long double)    // Payload_ReadLongDouble

// read a buffer of an untagged payload
static void *Payload_ReadBuffer
(
	void *io,       // serializer
	size_t *lenptr  // number of bytes read
) {
	BufferedIO *buffer = (BufferedIO*)io;

	if(lenptr != NULL) *lenptr = 0;

	// the length is checked against what's left before it sizes an allocation
	uint64_t len = Payload_ReadUnsigned(io);
	if(unlikely(len > buffer->cap - buffer->count)) {
		SerializerIO_SetError(buffer->io, "buffer length overruns the payload");
		return NULL;
	}

	void *data = rm_malloc(len);
	memcpy(data, buffer->buffer + buffer->count, len);
	buffer->count += len;

	if(lenptr != NULL) *lenptr = len;
	return data;
}

// both layouts begin with the graph name, written as a buffer
//
// tagged:   SERIALIZER_TYPE_BYTES (0) followed by the 8 bytes length
// untagged: the 8 bytes length, its low byte is 0 only when the length is a
//           multiple of 256, in which case the 8 bytes which follow that byte
//           read as a length with the name's first character as the top byte:
//           at least 2^56, more than any payload holds
static bool _PayloadIsTagged
(
	const char *payload,  // payload
	size_t len            // payload length
) {
	const size_t prefix = sizeof(uint8_t) + sizeof(uint64_t);
	if(len < prefix || payload[0] != SERIALIZER_TYPE_BYTES) {
		return false;
	}

	uint64_t name_len;
	memcpy(&name_len, payload + sizeof(uint8_t), sizeof(uint64_t));
	return name_len <= len - prefix;
}

// create a decoder over a GRAPH.RESTORE payload, see serializer_io.h
SerializerIO SerializerIO_FromPayload
(
	const char *payload,  // payload
	size_t len            // payload length
) {
	ASSERT(payload != NULL);

	SerializerIO serializer = rm_calloc(1, sizeof(struct SerializerIO_Opaque));
	BufferedIO   *buffer_io = rm_calloc(1, sizeof(BufferedIO));

	// no stream: the payload is all there is, and it isn't ours to free
	buffer_io->io     = serializer;
	buffer_io->cap    = len;
	buffer_io->buffer = (unsigned char*)payload;

	if(_PayloadIsTagged(payload, len)) {
		serializer->ReadFloat      = BufferSerializerIOv2_ReadFloat;
		serializer->ReadDouble     = BufferSerializerIOv2_ReadDouble;
		serializer->ReadSigned     = BufferSerializerIOv2_ReadSigned;
		serializer->ReadBuffer     = BufferSerializerIOv2_ReadBuffer;
		serializer->ReadUnsigned   = BufferSerializerIOv2_ReadUnsigned;
		serializer->ReadLongDouble = BufferSerializerIOv2_ReadLongDouble;
	} else {
		serializer->ReadFloat      = Payload_ReadFloat;
		serializer->ReadDouble     = Payload_ReadDouble;
		serializer->ReadSigned     = Payload_ReadSigned;
		serializer->ReadBuffer     = Payload_ReadBuffer;
		serializer->ReadUnsigned   = Payload_ReadUnsigned;
		serializer->ReadLongDouble = Payload_ReadLongDouble;
	}

	// IsError stays unset: there's no backend that can fail, the readers above
	// report a malformed payload through SerializerIO_SetError
	serializer->stream      = buffer_io;
	serializer->encoder     = false;
	serializer->free_buff   = true;
	serializer->payload_len = len;

	return serializer;
}

// length of the payload 'io' was created over, see serializer_io.h
size_t SerializerIO_PayloadLen
(
	SerializerIO io  // serializer
) {
	ASSERT(io != NULL);
	return io->payload_len != 0 ? io->payload_len : SIZE_MAX;
}

// free BufferedIO
void _BufferedIO_Free
(
	BufferedIO **io
) {
	ASSERT(io != NULL && *io != NULL);

	BufferedIO *_io = *io;

	// free internal buffer if allocated
	// an in-memory payload (no stream) is borrowed
	if(_io->buffer != NULL && _io->stream != NULL) {
		rm_free(_io->buffer);
	}

	// free buffer io and nullify
	rm_free(_io);
	*io = NULL;
}

// free serializer
void SerializerIO_Free
(
	SerializerIO *io  // serializer to free
) {
	ASSERT(io  != NULL);
	ASSERT(*io != NULL);

	SerializerIO _io = *io;

	// free internal buffer
	if(_io->free_buff) {

		// free bufferedIO
		BufferedIO *buffer_io = (BufferedIO*)_io->stream;

		if(_io->encoder == true) {
			// flush remaining content before free
			_flush_buffer(buffer_io);
		}

		// free buffer io
		_BufferedIO_Free((BufferedIO**) &_io->stream);
	}

	rm_free(*io);
	*io = NULL;
}

