//! Serialization traits and type tags for RDB persistence.
//!
//! Provides `Writer`/`Reader` traits, `Encode`/`Decode` traits, and
//! type-tag modules used by the encoder/decoder in the `serializers`
//! module which handles the actual Redis Module IO.

use roaring::RoaringTreemap;

/// Abstraction over a serialization sink.
///
/// The root crate implements this for `BufferedWriter` (v19 buffered IO).
/// The graph crate uses it via `Encode` impls without knowing about Redis.
pub trait Writer {
    fn write_unsigned(
        &mut self,
        val: u64,
    );
    fn write_signed(
        &mut self,
        val: i64,
    );
    fn write_double(
        &mut self,
        val: f64,
    );
    fn write_buffer(
        &mut self,
        data: &[u8],
    );
}

/// Types that can serialize themselves into a [`Writer`].
pub trait Encode<const VERSION: u64> {
    fn encode(
        &self,
        w: &mut dyn Writer,
    );

    /// Encode a range of entities starting at `offset`, encoding `count` items.
    fn encode_with_range(
        &self,
        w: &mut dyn Writer,
        count: u64,
        offset: u64,
    ) {
        let _ = (w, count, offset);
        unimplemented!()
    }
}

/// Abstraction over a deserialization source.
///
/// The root crate implements this for `BufferedReader` (v19 buffered IO).
/// The graph crate uses it via `Decode` impls without knowing about Redis.
pub trait Reader {
    fn read_unsigned(&mut self) -> Result<u64, String>;
    fn read_signed(&mut self) -> Result<i64, String>;
    fn read_double(&mut self) -> Result<f64, String>;
    fn read_buffer(&mut self) -> Result<Vec<u8>, String>;

    /// Bytes left in the payload, when the source knows (a `GRAPH.RESTORE`
    /// buffer does; a pipe or an RDB stream does not). A count read from the
    /// payload can be checked against it before it sizes anything.
    fn remaining(&self) -> Option<usize> {
        None
    }
}

/// Index field type bitmask matching C FalkorDB index_field.h.
pub mod index_field_type {
    pub const INDEX_FLD_FULLTEXT: u64 = 0x01;
    pub const INDEX_FLD_NUMERIC: u64 = 0x02;
    pub const INDEX_FLD_GEO: u64 = 0x04;
    pub const INDEX_FLD_STR: u64 = 0x08;
    pub const INDEX_FLD_VECTOR: u64 = 0x10;
}

/// SIValue type tags for binary serialization (matching C FalkorDB format).
///
/// C's `SIType` is a **bitmask**, not an ordinal: each type is a distinct bit,
/// which is why these are shifts rather than 0..12. Rust's own v2 effects codec
/// used sequential tags, and they collide with these almost everywhere.
///
/// `u64`, because the RDB writes them through `write_unsigned`, which takes a
/// `u64`. The effects wire carries a **four-byte** tag — the width C declares
/// for `SIType` and what both v2 and v3 put on the wire — so that path narrows
/// once, in `effects::v3::wire_tag`, where a test proves every constant here
/// survives the narrowing.
pub mod si_type {
    pub const T_MAP: u64 = 1 << 0;
    pub const T_ARRAY: u64 = 1 << 3;
    pub const T_DATETIME: u64 = 1 << 5;
    pub const T_DATE: u64 = 1 << 7;
    pub const T_TIME: u64 = 1 << 8;
    pub const T_DURATION: u64 = 1 << 10;
    pub const T_STRING: u64 = 1 << 11;
    pub const T_BOOL: u64 = 1 << 12;
    pub const T_INT64: u64 = 1 << 13;
    pub const T_DOUBLE: u64 = 1 << 14;
    pub const T_NULL: u64 = 1 << 15;
    pub const T_POINT: u64 = 1 << 17;
    pub const T_VECTOR_F32: u64 = 1 << 18;
    pub const T_INTERN: u64 = 1 << 19;
}

/// Identifies which payload section a key entry represents in the RDB format.
///
/// Each virtual key stores a directory of `(EncodeState, count)` pairs describing
/// which payload sections it contains and how many entities per section.
#[repr(u64)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EncodeState {
    Init = 0,
    Nodes = 1,
    DeletedNodes = 2,
    Edges = 3,
    DeletedEdges = 4,
    GraphSchema = 5,
    LabelsMatrices = 6,
    RelationMatrices = 7,
    AdjMatrix = 8,
    LblsMatrix = 9,
    /// Graph-level CCH path-index definitions (encoding version 20). This module has no CCH
    /// index: the decoder refuses a key that lists this payload rather than misread it.
    CchIndices = 10,
    /// Never saved to an RDB.
    Final = 11,
}

impl EncodeState {
    #[must_use]
    pub const fn from_u64(v: u64) -> Option<Self> {
        match v {
            0 => Some(Self::Init),
            1 => Some(Self::Nodes),
            2 => Some(Self::DeletedNodes),
            3 => Some(Self::Edges),
            4 => Some(Self::DeletedEdges),
            5 => Some(Self::GraphSchema),
            6 => Some(Self::LabelsMatrices),
            7 => Some(Self::RelationMatrices),
            8 => Some(Self::AdjMatrix),
            9 => Some(Self::LblsMatrix),
            10 => Some(Self::CchIndices),
            11 => Some(Self::Final),
            _ => None,
        }
    }
}

/// A single payload entry with state, count, and offset into the entity stream.
#[derive(Debug, Clone, Copy)]
pub struct PayloadEntry {
    pub state: EncodeState,
    pub count: u64,
    pub offset: u64,
}

/// Read a string: its bytes, then a NUL.
///
/// Both engines write every string that way, as C's `strlen + 1` (a name, a
/// language, a string property). A buffer without the NUL was not written by
/// either, and C refuses it too. Bytes that are not UTF-8 are replaced, not
/// refused.
pub fn read_cstring(r: &mut dyn Reader) -> Result<String, String> {
    Ok(String::from_utf8_lossy(&read_cstring_bytes(r)?).into_owned())
}

/// Read a string written as [`read_cstring`] reads it, and return its exact
/// bytes without the NUL: for a key name, which need not be UTF-8.
pub fn read_cstring_bytes(r: &mut dyn Reader) -> Result<Vec<u8>, String> {
    let mut buf = r.read_buffer()?;
    if buf.last() != Some(&0) {
        return Err(format!(
            "string of {} bytes is not NUL-terminated",
            buf.len()
        ));
    }
    buf.pop();
    Ok(buf)
}

/// Reject `count` elements of at least `min_bytes` each when the reader knows
/// fewer bytes than that remain. A no-op for readers that cannot say.
pub fn check_count_fits(
    r: &dyn Reader,
    what: &str,
    count: u64,
    min_bytes: usize,
) -> Result<(), String> {
    if let Some(left) = r.remaining() {
        let fits = usize::try_from(count)
            .ok()
            .and_then(|c| c.checked_mul(min_bytes))
            .is_some_and(|need| need <= left);
        if !fits {
            return Err(format!(
                "{what} count {count} exceeds the {left} bytes left in the payload"
            ));
        }
    }
    Ok(())
}

/// Largest capacity a decoder reserves up front for a count read from the
/// payload.
///
/// Counts are raw u64 values and GRAPH.RESTORE accepts them from a client, so
/// they can't be trusted to size an allocation. The decode loops stop at the
/// first missing element anyway, so a real payload only pays for a few extra
/// reallocations. GRAPH.BULK caps its allocations for the same reason.
const MAX_DECODE_PREALLOC: usize = 1024;

/// Capacity to reserve for `count` elements declared by the payload.
#[must_use]
pub fn decode_capacity(count: u64) -> usize {
    usize::try_from(count).map_or(MAX_DECODE_PREALLOC, |n| n.min(MAX_DECODE_PREALLOC))
}

/// How many of `count` entries, at least `min_bytes` each, to reserve before reading them.
///
/// A reader that knows the bytes left (a `GRAPH.RESTORE` payload) refuses a count they cannot
/// hold ([`check_count_fits`]) and reserves exactly the rest, so a load does not regrow the
/// vector. One that cannot know (an RDB, the `GRAPH.COPY` pipe) has nothing to check the count
/// against until the entries are read: it reserves at most [`decode_capacity`], and the vector
/// grows past that as they are.
pub fn capacity_to_reserve(
    r: &dyn Reader,
    what: &str,
    count: u64,
    min_bytes: usize,
) -> Result<usize, String> {
    if r.remaining().is_none() {
        return Ok(decode_capacity(count));
    }
    check_count_fits(r, what, count, min_bytes)?;
    usize::try_from(count).map_err(|_| format!("{what} count {count} is too large"))
}

/// A vector with room for `count` entries read from the payload.
///
/// [`capacity_to_reserve`] says how many, and `try_reserve` reserves them, so a size that
/// overflows is an error rather than a panic. `Vec::new` does not allocate, so `try_reserve`
/// makes the one allocation (`Vec::try_with_capacity` is not stable).
///
/// On a reader that knows the bytes left, the reservation is also held to them: an entry can
/// take more memory than its `min_bytes` on the wire (a `Constraint` is 48 bytes, at least 16
/// on the wire), so a count that fits the bytes left could otherwise reserve several times the
/// payload. A real payload's counts are far below that bound and are reserved exactly; past it
/// the vector grows as entries are read.
pub fn vec_for_entries<T>(
    r: &dyn Reader,
    what: &str,
    count: u64,
    min_bytes: usize,
) -> Result<Vec<T>, String> {
    let mut n = capacity_to_reserve(r, what, count, min_bytes)?;
    if let Some(left) = r.remaining() {
        n = n.min(left / size_of::<T>().max(1));
    }
    let mut v = Vec::new();
    v.try_reserve(n)
        .map_err(|e| format!("cannot reserve {n} {what} entries: {e}"))?;
    Ok(v)
}

/// Bounds the payload's own header puts on everything else in it.
///
/// No entity id or per-entity count may exceed what the header declares, and
/// no matrix dimension may exceed it by more than the `DIM_SLOP` allowance.
/// Set for the duration of one decode by [`DecodeLimits::scope`] and read by
/// the GraphBLAS decoders, which sit below the `Reader` trait and so have no
/// header.
#[derive(Clone, Copy, Debug)]
pub struct DecodeLimits {
    /// One past the highest node id (live plus deleted).
    pub node_bound: u64,
    /// One past the highest edge id (live plus deleted).
    pub edge_bound: u64,
}

thread_local! {
    static DECODE_LIMITS: std::cell::Cell<Option<DecodeLimits>> =
        const { std::cell::Cell::new(None) };
}

/// Matrices are saved at the node capacity, which runs past the highest id by
/// the growth slop and the creation chunk. Allowed on top of the id bound.
///
/// `NODE_CREATION_BUFFER` is at most 2^30 and the saving server's setting may
/// differ from this one's, so the allowance covers two chunks of that size: a
/// capacity is the id bound grown by 25% and rounded up to a chunk.
const DIM_SLOP: u64 = 1 << 31;

impl DecodeLimits {
    /// Install `self` until the returned guard drops.
    #[must_use]
    pub fn scope(self) -> DecodeLimitsGuard {
        DecodeLimitsGuard(DECODE_LIMITS.with(|l| l.replace(Some(self))))
    }

    /// The limits of the decode running on this thread, if any.
    #[must_use]
    pub fn current() -> Option<Self> {
        DECODE_LIMITS.with(std::cell::Cell::get)
    }

    /// Largest matrix dimension a payload with these limits may carry.
    #[must_use]
    pub fn max_dim(&self) -> u64 {
        self.node_bound
            .max(self.edge_bound)
            .saturating_mul(2)
            .saturating_add(DIM_SLOP)
    }
}

pub struct DecodeLimitsGuard(Option<DecodeLimits>);

impl Drop for DecodeLimitsGuard {
    fn drop(&mut self) {
        DECODE_LIMITS.with(|l| l.set(self.0));
    }
}

/// Types that can deserialize themselves from a [`Reader`].
pub trait Decode<const VERSION: u64>: Sized {
    fn decode(r: &mut dyn Reader) -> Result<Self, String>;

    /// Decode `count` entities from the reader into `self`.
    ///
    /// `attr_limit` is the length of the graph's attribute dictionary: any
    /// attribute id at or above it names nothing and must be dropped. It rides on
    /// the trait rather than on an inherent method so the bound cannot be skipped
    /// — an earlier revision had `AttributeStore` satisfy this signature by
    /// assuming `usize::MAX`, which silently disabled the check on two of the
    /// three load paths, including the multi-key one (every graph large enough to
    /// be split across virtual keys). Implementors that decode no attributes
    /// ignore it.
    fn decode_with_count(
        &mut self,
        r: &mut dyn Reader,
        count: u64,
        attr_limit: usize,
    ) -> Result<(), String> {
        let _ = (r, count, attr_limit);
        unimplemented!()
    }
}

impl Encode<19> for RoaringTreemap {
    fn encode(
        &self,
        w: &mut dyn Writer,
    ) {
        self.encode_with_range(w, self.len(), 0);
    }

    fn encode_with_range(
        &self,
        w: &mut dyn Writer,
        count: u64,
        offset: u64,
    ) {
        let mut buf = Vec::with_capacity(count as usize * 8);
        // Seek to the `offset`-th id instead of skipping up to it, so a save split
        // across many virtual keys does not re-walk every earlier id per key.
        if let Some(first) = self.select(offset) {
            let mut iter = self.iter();
            iter.advance_to(first);
            for id in iter.take(count as usize) {
                buf.extend_from_slice(&id.to_le_bytes());
            }
        }
        w.write_buffer(&buf);
    }
}

impl Decode<19> for RoaringTreemap {
    fn decode(r: &mut dyn Reader) -> Result<Self, String> {
        let bytes = r.read_buffer()?;
        if bytes.len() % 8 != 0 {
            return Err(format!(
                "misaligned deleted entities buffer: {} bytes is not a multiple of 8",
                bytes.len()
            ));
        }
        let count = bytes.len() / 8;
        let mut bitmap = Self::new();
        for i in 0..count {
            let id = u64::from_le_bytes(
                bytes[i * 8..(i + 1) * 8]
                    .try_into()
                    .map_err(|_| "invalid id bytes")?,
            );
            bitmap.insert(id);
        }
        Ok(bitmap)
    }

    fn decode_with_count(
        &mut self,
        r: &mut dyn Reader,
        count: u64,
        _attr_limit: usize,
    ) -> Result<(), String> {
        let bytes = r.read_buffer()?;
        // `count` is read from the payload: a product that overflows would
        // wrap to a small length, pass the check below and index past the end.
        let expected_len = usize::try_from(count)
            .ok()
            .and_then(|c| c.checked_mul(8))
            .ok_or_else(|| format!("deleted entities count {count} is out of range"))?;
        if bytes.len() != expected_len {
            return Err(format!(
                "deleted entities buffer length mismatch: got {} bytes, expected {} bytes",
                bytes.len(),
                expected_len
            ));
        }
        for i in 0..count as usize {
            let id = u64::from_le_bytes(
                bytes[i * 8..(i + 1) * 8]
                    .try_into()
                    .map_err(|_| "invalid id bytes")?,
            );
            self.insert(id);
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A reader whose only job is to say how much input is left.
    struct Left(Option<usize>);
    impl Reader for Left {
        fn read_unsigned(&mut self) -> Result<u64, String> {
            Err("unused".into())
        }
        fn read_signed(&mut self) -> Result<i64, String> {
            Err("unused".into())
        }
        fn read_double(&mut self) -> Result<f64, String> {
            Err("unused".into())
        }
        fn read_buffer(&mut self) -> Result<Vec<u8>, String> {
            Err("unused".into())
        }
        fn remaining(&self) -> Option<usize> {
            self.0
        }
    }

    /// A reader that knows what is left (a `GRAPH.RESTORE` payload) refuses a count those bytes
    /// cannot hold and reserves exactly one they can. A reader that cannot know (an RDB, the
    /// `GRAPH.COPY` pipe) reserves no more than the cap, whatever the count says.
    #[test]
    fn vec_for_entries_holds_a_count_to_the_bytes_left_then_reserves_it_exactly() {
        let v: Vec<u64> = vec_for_entries(&Left(Some(80)), "word", 10, 8).unwrap();
        assert!(v.capacity() >= 10, "reserved what the count said");

        // 1000 entries of 8 bytes fit the 8000 bytes left, but 1000 slots of 64 bytes would be
        // eight times the payload: no more than the bytes left is reserved.
        let v: Vec<[u64; 8]> = vec_for_entries(&Left(Some(8000)), "slot", 1000, 8).unwrap();
        assert!(
            v.capacity() <= 8000 / 64,
            "held to the bytes left: {}",
            v.capacity()
        );

        let err = vec_for_entries::<u64>(&Left(Some(16)), "word", 3, 8).unwrap_err();
        assert_eq!(err, "word count 3 exceeds the 16 bytes left in the payload");

        assert_eq!(
            capacity_to_reserve(&Left(None), "word", u64::MAX, 8),
            Ok(MAX_DECODE_PREALLOC)
        );
        assert_eq!(capacity_to_reserve(&Left(None), "word", 3, 8), Ok(3));
        let v: Vec<u64> = vec_for_entries(&Left(None), "word", u64::MAX, 8).unwrap();
        assert!(
            v.capacity() < 2 * MAX_DECODE_PREALLOC,
            "capped: {}",
            v.capacity()
        );
    }

    /// A server with the largest `NODE_CREATION_BUFFER` (2^30) saves a one-node
    /// graph at a 2^30 capacity, and growing past it gives 2^31 (#3643).
    #[test]
    fn max_dim_covers_the_largest_creation_chunk_capacity() {
        let small = DecodeLimits {
            node_bound: 16_385,
            edge_bound: 0,
        };
        assert!(small.max_dim() >= 1 << 31);
        // 25% growth from the id bound, rounded up to two 2^30 chunks.
        let bound = 3u64 << 30;
        let big = DecodeLimits {
            node_bound: bound,
            edge_bound: 0,
        };
        assert!(big.max_dim() >= bound + bound / 4 + (2 << 30));
    }

    struct OneBuffer(Option<Vec<u8>>);

    impl Reader for OneBuffer {
        fn read_unsigned(&mut self) -> Result<u64, String> {
            Err("unused".to_string())
        }
        fn read_signed(&mut self) -> Result<i64, String> {
            Err("unused".to_string())
        }
        fn read_double(&mut self) -> Result<f64, String> {
            Err("unused".to_string())
        }
        fn read_buffer(&mut self) -> Result<Vec<u8>, String> {
            self.0.take().ok_or_else(|| "no buffer".to_string())
        }
    }

    struct Collect(Vec<u8>);

    impl Writer for Collect {
        fn write_unsigned(
            &mut self,
            _: u64,
        ) {
        }
        fn write_signed(
            &mut self,
            _: i64,
        ) {
        }
        fn write_double(
            &mut self,
            _: f64,
        ) {
        }
        fn write_buffer(
            &mut self,
            d: &[u8],
        ) {
            self.0.extend_from_slice(d);
        }
    }

    /// A save split across virtual keys encodes the ids in slices; the slices,
    /// seeked to a nonzero offset, must concatenate to the whole encode, including
    /// ids spread over several 32-bit buckets and a slice past the end.
    #[test]
    fn deleted_entities_slices_concatenate_to_the_full_encode() {
        let ids = [
            0u64,
            3,
            4,
            70_000,
            70_001,
            1 << 32,
            (1 << 32) + 9,
            (3 << 32) + 5,
            u64::MAX,
        ];
        let bitmap: RoaringTreemap = ids.iter().copied().collect();
        let mut whole = Collect(Vec::new());
        bitmap.encode(&mut whole);
        assert_eq!(whole.0.len(), ids.len() * 8);
        for step in [1u64, 2, 4, 100] {
            let mut sliced = Collect(Vec::new());
            let mut offset = 0;
            while offset < bitmap.len() {
                bitmap.encode_with_range(&mut sliced, step, offset);
                offset += step;
            }
            assert_eq!(sliced.0, whole.0, "slices of {step}");
        }
        let mut past = Collect(Vec::new());
        bitmap.encode_with_range(&mut past, 5, bitmap.len());
        assert_eq!(past.0, [] as [u8; 0]);
    }

    /// `count * 8` used to wrap for a payload count of `2^61`, match an empty
    /// buffer and index past its end.
    #[test]
    fn deleted_entities_count_that_overflows_is_rejected() {
        let mut bitmap = RoaringTreemap::new();
        let res = bitmap.decode_with_count(&mut OneBuffer(Some(Vec::new())), 1 << 61, 0);
        let err = res.expect_err("overflowing count accepted");
        assert!(err.contains("out of range"), "unexpected error: {err}");
    }

    #[test]
    fn state_numbers_match_c() {
        assert_eq!(EncodeState::CchIndices as u64, 10);
        assert_eq!(EncodeState::Final as u64, 11);
        assert!(matches!(
            EncodeState::from_u64(10),
            Some(EncodeState::CchIndices)
        ));
        assert!(matches!(
            EncodeState::from_u64(9),
            Some(EncodeState::LblsMatrix)
        ));
        assert!(EncodeState::from_u64(12).is_none());
    }
}
