//! Buffered IO layer for RDB serialization (v19 format).
//!
//! Wraps `*mut RedisModuleIO` with a 256KB buffer and prefixes every
//! value with a 1-byte type tag, matching the C FalkorDB `SerializerIOv2`.
//!
//! Type tags:
//! - 0 (BYTES):   `[tag:u8][len:u64][data:len bytes]`
//! - 1 (FLOAT):   `[tag:u8][value:4 bytes]`
//! - 2 (DOUBLE):  `[tag:u8][value:8 bytes]`
//! - 3 (SIGNED):  `[tag:u8][value:8 bytes]`
//! - 4 (UNSIGNED):`[tag:u8][value:8 bytes]`
//! - 5 (LONG_DOUBLE): not used in Rust
//! - 6 (BLOB):    sentinel, next Redis chunk is standalone blob data

use graph::graph::graphblas::serialization::Reader;
use graph::graph::graphblas::serialization::Writer;
use std::borrow::Cow;
use valkey_module::raw;
use valkey_module::raw::RedisModuleIO;

const BUFFER_SIZE: usize = 256_000;

const TYPE_BYTES: u8 = 0;
const TYPE_DOUBLE: u8 = 2;
const TYPE_SIGNED: u8 = 3;
const TYPE_UNSIGNED: u8 = 4;
const TYPE_BLOB: u8 = 6;

// ---------------------------------------------------------------------------
// Writer
// ---------------------------------------------------------------------------

/// Buffered writer that accumulates type-tagged values and flushes
/// as 256KB chunks to Redis via `RedisModule_SaveStringBuffer`.
pub struct BufferedWriter {
    rdb: *mut RedisModuleIO,
    buf: Vec<u8>,
}

impl BufferedWriter {
    pub fn new(rdb: *mut RedisModuleIO) -> Self {
        Self {
            rdb,
            buf: Vec::with_capacity(BUFFER_SIZE),
        }
    }

    /// Flush the current buffer to Redis and reset.
    fn flush(&mut self) {
        if !self.buf.is_empty() {
            raw::save_slice(self.rdb, &self.buf);
            self.buf.clear();
        }
    }

    /// Ensure there is room for `needed` bytes, flushing if necessary.
    fn accommodate(
        &mut self,
        needed: usize,
    ) {
        if self.buf.len() + needed > BUFFER_SIZE {
            self.flush();
        }
    }

    pub fn write_unsigned(
        &mut self,
        val: u64,
    ) {
        self.accommodate(1 + 8);
        self.buf.push(TYPE_UNSIGNED);
        self.buf.extend_from_slice(&val.to_le_bytes());
    }

    pub fn write_signed(
        &mut self,
        val: i64,
    ) {
        self.accommodate(1 + 8);
        self.buf.push(TYPE_SIGNED);
        self.buf.extend_from_slice(&val.to_le_bytes());
    }

    pub fn write_double(
        &mut self,
        val: f64,
    ) {
        self.accommodate(1 + 8);
        self.buf.push(TYPE_DOUBLE);
        self.buf.extend_from_slice(&val.to_le_bytes());
    }

    /// Write a byte buffer. Small buffers are inlined; large ones use
    /// the blob sentinel and are written as standalone Redis chunks.
    pub fn write_buffer(
        &mut self,
        data: &[u8],
    ) {
        let inline_size = 1 + 8 + data.len(); // tag + u64 len + data
        if inline_size <= BUFFER_SIZE {
            // Inline: fits in a single buffer
            self.accommodate(inline_size);
            self.buf.push(TYPE_BYTES);
            self.buf
                .extend_from_slice(&(data.len() as u64).to_le_bytes());
            self.buf.extend_from_slice(data);
        } else {
            // Blob: write sentinel, flush, then write standalone
            self.accommodate(1);
            self.buf.push(TYPE_BLOB);
            self.flush();
            raw::save_slice(self.rdb, data);
        }
    }

    /// Flush any remaining data. Must be called when encoding is complete.
    pub fn finish(mut self) {
        self.flush();
    }
}

impl Writer for BufferedWriter {
    fn write_unsigned(
        &mut self,
        val: u64,
    ) {
        self.write_unsigned(val);
    }

    fn write_signed(
        &mut self,
        val: i64,
    ) {
        self.write_signed(val);
    }

    fn write_double(
        &mut self,
        val: f64,
    ) {
        self.write_double(val);
    }

    fn write_buffer(
        &mut self,
        data: &[u8],
    ) {
        self.write_buffer(data);
    }
}

// ---------------------------------------------------------------------------
// Reader
// ---------------------------------------------------------------------------

/// Buffered reader that loads 256KB chunks from Redis and consumes
/// type-tagged values from them. Or reads a whole payload in memory, which it borrows
/// ([`Self::from_slice`]).
pub struct BufferedReader<'a> {
    rdb: *mut RedisModuleIO,
    buf: Cow<'a, [u8]>,
    pos: usize,
}

impl Reader for BufferedReader<'_> {
    fn read_unsigned(&mut self) -> Result<u64, String> {
        self.read_unsigned()
    }

    fn read_signed(&mut self) -> Result<i64, String> {
        self.read_signed()
    }

    fn read_double(&mut self) -> Result<f64, String> {
        self.read_double()
    }

    fn read_buffer(&mut self) -> Result<Vec<u8>, String> {
        self.read_buffer()
    }

    fn remaining(&self) -> Option<usize> {
        // A slice-backed reader holds the whole payload. A stream reader holds
        // one chunk of it, which says nothing about what follows.
        self.rdb
            .is_null()
            .then(|| self.buf.len().saturating_sub(self.pos))
    }
}

impl<'a> BufferedReader<'a> {
    pub const fn new(rdb: *mut RedisModuleIO) -> Self {
        Self {
            rdb,
            buf: Cow::Borrowed(&[]),
            pos: 0,
        }
    }

    pub const fn from_slice(data: &'a [u8]) -> Self {
        Self {
            rdb: std::ptr::null_mut(),
            buf: Cow::Borrowed(data),
            pos: 0,
        }
    }

    /// Load the next chunk from Redis.
    fn load_chunk(&mut self) -> Result<(), String> {
        // Readers built with `from_slice` have no Redis IO handle, so there is
        // no next chunk to load. Reaching this point means the payload ended
        // early. Calling into Redis with the null handle crashes the server.
        if self.rdb.is_null() {
            return Err("BufferedReader: unexpected end of data".to_string());
        }
        let chunk = raw::load_string_buffer(self.rdb)
            .map_err(|e| format!("BufferedReader: load chunk: {e}"))?;
        // The writer never flushes an empty chunk, and every caller indexes the
        // next byte after loading, so an empty one is a corrupt payload.
        if chunk.as_ref().is_empty() {
            return Err("BufferedReader: unexpected empty chunk".to_string());
        }
        self.buf = Cow::Owned(chunk.as_ref().to_vec());
        self.pos = 0;
        Ok(())
    }

    /// Ensure at least 1 byte is available, loading a new chunk if needed.
    fn ensure_available(&mut self) -> Result<(), String> {
        if self.pos >= self.buf.len() {
            self.load_chunk()?;
        }
        Ok(())
    }

    /// Read and validate a type tag byte.
    fn read_tag(
        &mut self,
        expected: u8,
    ) -> Result<(), String> {
        self.ensure_available()?;
        let tag = self.buf[self.pos];
        self.pos += 1;
        if tag != expected {
            return Err(format!(
                "BufferedReader: expected type tag {expected}, got {tag} at pos {}",
                self.pos - 1
            ));
        }
        Ok(())
    }

    /// Read N bytes from the buffer.
    fn read_bytes(
        &mut self,
        n: usize,
    ) -> Result<&[u8], String> {
        if self
            .pos
            .checked_add(n)
            .is_none_or(|end| end > self.buf.len())
        {
            return Err(format!(
                "BufferedReader: need {n} bytes at pos {}, but buffer len is {}",
                self.pos,
                self.buf.len()
            ));
        }
        let slice = &self.buf[self.pos..self.pos + n];
        self.pos += n;
        Ok(slice)
    }

    fn read_array<const N: usize>(&mut self) -> Result<[u8; N], String> {
        self.read_bytes(N)?
            .try_into()
            .map_err(|_| format!("BufferedReader: expected exactly {N} bytes"))
    }

    pub fn read_unsigned(&mut self) -> Result<u64, String> {
        self.read_tag(TYPE_UNSIGNED)?;
        Ok(u64::from_le_bytes(self.read_array()?))
    }

    pub fn read_signed(&mut self) -> Result<i64, String> {
        self.read_tag(TYPE_SIGNED)?;
        Ok(i64::from_le_bytes(self.read_array()?))
    }

    pub fn read_double(&mut self) -> Result<f64, String> {
        self.read_tag(TYPE_DOUBLE)?;
        Ok(f64::from_le_bytes(self.read_array()?))
    }

    /// Read a byte buffer. Handles both inline (TYPE_BYTES) and blob (TYPE_BLOB).
    pub fn read_buffer(&mut self) -> Result<Vec<u8>, String> {
        self.ensure_available()?;
        let tag = self.buf[self.pos];
        self.pos += 1;

        match tag {
            TYPE_BYTES => {
                // Inline: length then data
                let len_bytes = self.read_bytes(8)?;
                let len = u64::from_le_bytes(len_bytes.try_into().unwrap()) as usize;
                let data = self.read_bytes(len)?;
                Ok(data.to_vec())
            }
            TYPE_BLOB => {
                // BLOB requires a live Redis IO handle to load a standalone chunk.
                // When constructed via from_vec (rdb is null), reject immediately.
                if self.rdb.is_null() {
                    return Err(
                        "BufferedReader: TYPE_BLOB encountered in Vec-backed reader".to_string()
                    );
                }
                // The current buffer should now be fully consumed
                // (the blob sentinel was the last byte before flush).
                // Load the standalone blob chunk.
                let chunk = raw::load_string_buffer(self.rdb)
                    .map_err(|e| format!("BufferedReader: load blob: {e}"))?;
                let data = chunk.as_ref().to_vec();
                // Reset internal state - next read will trigger load_chunk
                self.buf = Cow::Borrowed(&[]);
                self.pos = 0;
                Ok(data)
            }
            _ => Err(format!(
                "BufferedReader: expected BYTES(0) or BLOB(6) tag, got {tag}"
            )),
        }
    }
}

// ---------------------------------------------------------------------------
// Vec-based Writer / Reader for GRAPH.RESTORE replication
// ---------------------------------------------------------------------------

/// Writer that appends type-tagged values to a `Vec<u8>`.
///
/// Same tag format as `BufferedWriter` but no chunking and no BLOB sentinel
/// (always inlines buffers as TYPE_BYTES). Readable by `BufferedReader::from_slice()`.
/// This is the layout a Rust master replicates `GRAPH.RESTORE` in. C's own payload is the
/// untagged one read by [`StreamReader`].
pub struct VecWriter {
    buf: Vec<u8>,
}

impl VecWriter {
    pub const fn new() -> Self {
        Self { buf: Vec::new() }
    }

    /// Consume the writer and return the serialized bytes.
    pub fn into_vec(self) -> Vec<u8> {
        self.buf
    }
}

impl Writer for VecWriter {
    fn write_unsigned(
        &mut self,
        val: u64,
    ) {
        self.buf.push(TYPE_UNSIGNED);
        self.buf.extend_from_slice(&val.to_le_bytes());
    }

    fn write_signed(
        &mut self,
        val: i64,
    ) {
        self.buf.push(TYPE_SIGNED);
        self.buf.extend_from_slice(&val.to_le_bytes());
    }

    fn write_double(
        &mut self,
        val: f64,
    ) {
        self.buf.push(TYPE_DOUBLE);
        self.buf.extend_from_slice(&val.to_le_bytes());
    }

    fn write_buffer(
        &mut self,
        data: &[u8],
    ) {
        self.buf.push(TYPE_BYTES);
        self.buf
            .extend_from_slice(&(data.len() as u64).to_le_bytes());
        self.buf.extend_from_slice(data);
    }
}

// ---------------------------------------------------------------------------
// C stream format, for GRAPH.RESTORE across engines
// ---------------------------------------------------------------------------

/// Reader for the layout C's `SerializerIO_FromStream` writes, which is the payload of a C master's
/// `GRAPH.COPY`: no type tags, every integer and double as 8 raw little-endian bytes, every buffer
/// as an 8-byte length followed by its bytes (`src/serializers/serializer_io.c`, `Stream_Write*`).
/// Rust never writes this layout. Bounds-checked: a short or malformed payload is an error, never a
/// panic or an allocation sized by garbage.
pub struct StreamReader<'a> {
    data: &'a [u8],
    pos: usize,
}

impl<'a> StreamReader<'a> {
    pub const fn new(data: &'a [u8]) -> Self {
        Self { data, pos: 0 }
    }

    fn take(
        &mut self,
        n: usize,
    ) -> Result<&'a [u8], String> {
        let end = self
            .pos
            .checked_add(n)
            .filter(|&end| end <= self.data.len())
            .ok_or_else(|| {
                format!(
                    "StreamReader: need {n} bytes at pos {}, payload is {} bytes",
                    self.pos,
                    self.data.len()
                )
            })?;
        let out = &self.data[self.pos..end];
        self.pos = end;
        Ok(out)
    }

    fn take_array(&mut self) -> Result<[u8; 8], String> {
        let mut out = [0u8; 8];
        out.copy_from_slice(self.take(8)?);
        Ok(out)
    }
}

impl Reader for StreamReader<'_> {
    fn read_unsigned(&mut self) -> Result<u64, String> {
        Ok(u64::from_le_bytes(self.take_array()?))
    }

    fn remaining(&self) -> Option<usize> {
        Some(self.data.len() - self.pos)
    }

    fn read_signed(&mut self) -> Result<i64, String> {
        Ok(i64::from_le_bytes(self.take_array()?))
    }

    fn read_double(&mut self) -> Result<f64, String> {
        Ok(f64::from_le_bytes(self.take_array()?))
    }

    fn read_buffer(&mut self) -> Result<Vec<u8>, String> {
        let len = usize::try_from(u64::from_le_bytes(self.take_array()?))
            .map_err(|_| "StreamReader: buffer length overflows".to_string())?;
        Ok(self.take(len)?.to_vec())
    }
}

/// Whether a `GRAPH.RESTORE` payload is the older tagged layout (`VecWriter`) rather than
/// C's stream layout. Both begin with the graph name as a buffer. Tagged: a `TYPE_BYTES`
/// byte (0), then the 8-byte length. Stream: the 8-byte length, whose low byte is 0 only
/// when the name is a multiple of 256 bytes, and then the next seven bytes read as a
/// tagged length are at least 2^56 (the name's first byte sits in the top one), which
/// cannot fit any payload. So "starts with 0 and the length that follows fits" is tagged.
pub fn is_tagged_restore_payload(data: &[u8]) -> bool {
    let Some((&tag, rest)) = data.split_first() else {
        return false;
    };
    if tag != TYPE_BYTES || rest.len() < 8 {
        return false;
    }
    let len = u64::from_le_bytes(rest[..8].try_into().unwrap());
    usize::try_from(len).is_ok_and(|len| len <= rest.len() - 8)
}
