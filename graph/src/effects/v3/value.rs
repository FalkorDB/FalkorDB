//! The `SIValue` codec: a 4-byte type bitmask, then the payload.

use arcstr::ArcStr;
use std::sync::Arc;

use thin_vec::ThinVec;

use crate::runtime::value::{MAX_VALUE_NESTING, Point, SharedVector, Value};

use crate::graph::graphblas::serialization::si_type;

use super::{DecodeError, EffectDecode, EffectEncode, EffectWrite, EncodeError, Reader};

/// The smallest a `SIValue` can encode to: the 4-byte type tag, payload empty.
///
/// The lower bound `Reader::guard_count` needs for a run of values — it caps the
/// loop without predicting what the values themselves cost.
pub(super) const MIN_VALUE_BYTES: usize = 4;

// ── SIValue ──

/// The effects encoding of a `SIValue`.
///
/// `Value` already carries `Encode<19>` for the RDB path; this is the same type
/// on a different wire, and the two disagree in every way that matters. The RDB
/// stream is self-describing: `write_unsigned` emits a `TYPE_UNSIGNED` byte and
/// a fixed 8-byte LE value, so a tag costs 9 bytes there and 4 here, and every
/// field behind it is framed differently too — bool as a tagged i64 vs one byte,
/// point as two f64 vs two f32, list counts tagged vs a bare `u32`. RDB also
/// cannot represent a map at all. Keeping them as separate trait impls is what
/// stops one being mistaken for the other.
///
/// `T_NULL` has no payload at all — not a zero byte.
impl EffectEncode<3> for Value {
    fn encode<W: EffectWrite + ?Sized>(
        &self,
        buf: &mut W,
    ) -> Result<(), EncodeError> {
        match self {
            Self::Null => buf.u32(si_type::T_NULL as u32),
            Self::Bool(b) => {
                buf.u32(si_type::T_BOOL as u32);
                buf.u8(u8::from(*b));
            }
            Self::Int(i) => {
                buf.u32(si_type::T_INT64 as u32);
                buf.i64(*i);
            }
            Self::Float(f) => {
                buf.u32(si_type::T_DOUBLE as u32);
                buf.f64(*f);
            }
            Self::String(s) => {
                // The intern bit rides along, as it does in the RDB encoding.
                // Without it a replica rebuilds every string as a fresh `Arc`
                // and its pool stays empty, so repeated strings cost it what
                // interning exists to avoid — `test_intern_string`'s
                // replication case measured an empty pool where the primary
                // held one entry.
                let tag = if crate::runtime::string_pool::global().is_interned(s) {
                    si_type::T_INTERN | si_type::T_STRING
                } else {
                    si_type::T_STRING
                };
                buf.u32(tag as u32);
                buf.string(s);
            }
            Self::List(items) => {
                buf.u32(si_type::T_ARRAY as u32);
                // u32, not u64: C reads the count as `uint32`.
                buf.u32(u32::try_from(items.len()).map_err(|_| {
                    EncodeError::BlockCountTooLarge {
                        block: "T_ARRAY",
                        len: items.len(),
                    }
                })?);
                // Floor: every element is at least its own type tag.
                buf.reserve(items.len() * 4);
                for item in items.iter() {
                    item.encode(buf)?;
                }
            }
            Self::Point(p) => {
                buf.u32(si_type::T_POINT as u32);
                // 2 x f32. Rust's own format used f64 here, which silently doubles
                // the payload and desyncs everything after it.
                buf.bytes(&p.latitude.to_le_bytes());
                buf.bytes(&p.longitude.to_le_bytes());
            }
            Self::VecF32(v) => {
                buf.u32(si_type::T_VECTOR_F32 as u32);
                // Exact: count then a fixed 4 bytes per element.
                buf.reserve(4 + v.len() * 4);
                buf.u32(
                    u32::try_from(v.len()).map_err(|_| EncodeError::BlockCountTooLarge {
                        block: "T_VECTOR_F32",
                        len: v.len(),
                    })?,
                );
                for f in v.iter() {
                    buf.bytes(&f.to_le_bytes());
                }
            }
            Self::Datetime(ts) => {
                buf.u32(si_type::T_DATETIME as u32);
                buf.i64(*ts);
            }
            Self::Date(ts) => {
                buf.u32(si_type::T_DATE as u32);
                buf.i64(*ts);
            }
            Self::Time(ts) => {
                buf.u32(si_type::T_TIME as u32);
                buf.i64(*ts);
            }
            Self::Duration(d) => {
                buf.u32(si_type::T_DURATION as u32);
                buf.i64(*d);
            }
            // Nodes, edges and paths are never property values, so they cannot reach
            // an effect. Encoding one as NULL would corrupt the stream silently.
            other => panic!("value cannot appear in an effect: {other:?}"),
        }
        Ok(())
    }
}

/// One unfinished container, while its children are being read.
///
/// A map keeps the key it is waiting on: an entry is a key then a value, and the
/// key is read as soon as the previous entry closes, so the loop below always
/// has exactly one value to produce next.
enum Frame {
    List { items: ThinVec<Value>, left: usize },
}

impl EffectDecode<3> for Value {
    /// Iterative, not recursive, and that is a requirement rather than a style.
    ///
    /// `Reader::guard_count` bounds how *wide* a container is, because every
    /// element costs bytes. Depth does not work that way: one nesting level is a
    /// 4-byte tag and a 4-byte count, so a few hundred KB of nested tags was
    /// tens of thousands of stack frames and a SIGSEGV — exactly what `Reader`
    /// exists to prevent. The previous answer was a depth ceiling, which cannot
    /// be right for the same reason a ceiling was wrong for ids: it refuses
    /// legitimate input to bound a hostile one.
    ///
    /// With an explicit stack, depth costs heap instead — one `Frame` per open
    /// container — so the decoder itself recurses nowhere.
    ///
    /// The value it hands back still does: `Value` is dropped, compared and
    /// formatted recursively, and `GRAPH.EFFECT` runs on the main thread, so a
    /// list nested past [`MAX_VALUE_NESTING`] is refused here as it is by the
    /// RDB decoder and `GRAPH.BULK`. That refuses nothing a primary sends: the
    /// primary refuses to build, and so to store, anything deeper.
    ///
    /// The cap is that bound and no tighter. One at 256, before the primary had
    /// a bound of its own, refused a legitimate
    /// `CREATE (:Deep {v: reduce(acc = [], x IN range(1, 300) | [acc])})`, and
    /// the replica looped on forced resyncs that failed again identically.
    ///
    /// Width is bounded against the whole stack, not one level. A container's
    /// children share the remaining bytes with every sibling its ancestors
    /// still owe, so `owed` carries those siblings into the next level's
    /// check. Bounded per level alone, each level of `[[[…` could claim the
    /// whole remainder, and the reservations summed to the square of the
    /// payload.
    fn decode(r: &mut Reader<'_>) -> Result<Self, DecodeError> {
        let mut stack: Vec<Frame> = Vec::new();
        // Children the open frames still owe beyond the one being read now:
        // the sum of `left - 1` over the stack.
        let mut owed = 0_usize;

        loop {
            // Produce one value. A container opens a frame and yields nothing
            // yet, so the next turn reads its first child.
            let Some(mut value) = read_one(r, &mut stack, &mut owed)? else {
                continue;
            };

            // Hand it to whatever is waiting, closing frames as they fill. A
            // closed container is itself a value, so this repeats.
            loop {
                match stack.last_mut() {
                    None => return Ok(value),
                    Some(Frame::List { items, left }) => {
                        items.push(value);
                        *left -= 1;
                        if *left > 0 {
                            // The next child is the one being read now.
                            owed -= 1;
                            break;
                        }
                        let Some(Frame::List { items, .. }) = stack.pop() else {
                            unreachable!("just matched a list frame")
                        };
                        value = Self::List(Arc::new(items));
                    }
                }
            }
        }
    }
}

/// Read one tag and either return a finished value or open a container.
///
/// `Ok(None)` means a frame was pushed: the value is not known until its
/// children are.
///
/// `owed` is how many values the open frames still need after this one; a
/// count read here has to leave room for them too.
fn read_one(
    r: &mut Reader<'_>,
    stack: &mut Vec<Frame>,
    owed: &mut usize,
) -> Result<Option<Value>, DecodeError> {
    // Four bytes on the wire, widened so the arms below can be the shared
    // `si_type` constants themselves rather than casts of them.
    let t = u64::from(r.u32()?);
    let v = match t {
        si_type::T_NULL => Value::Null,
        si_type::T_BOOL => Value::Bool(r.u8()? != 0),
        si_type::T_INT64 => Value::Int(r.i64()?),
        si_type::T_DOUBLE => Value::Float(r.f64()?),
        // Both spellings, and the bit decides whether the string joins this
        // node's pool. A pattern cannot name `T_INTERN | T_STRING`, so this is a
        // guard — the same shape the RDB decoder uses.
        t if t == si_type::T_STRING || t == (si_type::T_INTERN | si_type::T_STRING) => {
            let s = r.string()?;
            if t == (si_type::T_INTERN | si_type::T_STRING) {
                Value::String(crate::runtime::string_pool::global().intern(ArcStr::from(s)))
            } else {
                Value::String(ArcStr::from(s))
            }
        }
        si_type::T_ARRAY => {
            // This list sits inside every frame still open.
            if stack.len() >= MAX_VALUE_NESTING {
                return Err(DecodeError::TooDeep);
            }
            let n = u64::from(r.u32()?);
            // Its children and the siblings already owed are disjoint bytes.
            r.guard_count(n + *owed as u64, MIN_VALUE_BYTES)?;
            let n = n as usize;
            if n == 0 {
                return Ok(Some(Value::List(Arc::new(ThinVec::new()))));
            }
            *owed += n - 1;
            stack.push(Frame::List {
                items: ThinVec::with_capacity(n),
                left: n,
            });
            return Ok(None);
        }
        // v3 carries no map. `CREATE_INDEX`'s options were the only map that
        // ever reached this wire, and they travel as a typed block now — see
        // `records::IndexOptions`. Refused rather than silently ignored: a
        // payload claiming one was written by something this build does not
        // understand.
        si_type::T_MAP => return Err(DecodeError::BadValueType(si_type::T_MAP as u32)),
        si_type::T_POINT => {
            let latitude = r.f32()?;
            let longitude = r.f32()?;
            Value::Point(Point {
                latitude,
                longitude,
            })
        }
        si_type::T_VECTOR_F32 => {
            let n = r.u32()?;
            // Exact, not a lower bound: every element is one `f32`.
            let n = r.guard_count(u64::from(n), size_of::<f32>())?;
            Value::VecF32(SharedVector::try_from_fn(n, |_| r.f32())?)
        }
        si_type::T_DATETIME => Value::Datetime(r.i64()?),
        si_type::T_DATE => Value::Date(r.i64()?),
        si_type::T_TIME => Value::Time(r.i64()?),
        si_type::T_DURATION => Value::Duration(r.i64()?),
        // Back to `u32` for the error: the tag is four bytes on the wire and
        // `other` was widened from exactly those, so this cannot truncate.
        other => return Err(DecodeError::BadValueType(other as u32)),
    };
    Ok(Some(v))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::graph::shared_vector::counting_allocator;

    // ── SIValue ──

    #[test]
    fn value_tags_are_c_bitmasks_not_ordinals() {
        // The single most dangerous divergence: Rust's own codec used sequential
        // 0..12 tags, which collide with C's bitmask almost everywhere.
        let mut buf = Vec::new();
        Value::Int(1).encode(&mut buf).unwrap();
        assert_eq!(&buf[..4], &[0x00, 0x20, 0x00, 0x00], "T_INT64 = 1 << 13");

        buf.clear();
        Value::Null.encode(&mut buf).unwrap();
        assert_eq!(
            format!("{buf:02x?}"),
            "[00, 80, 00, 00]",
            "T_NULL = 1 << 15, no payload"
        );
    }

    #[test]
    fn value_point_is_two_f32() {
        let mut buf = Vec::new();
        Value::Point(Point {
            latitude: 1.0,
            longitude: 2.0,
        })
        .encode(&mut buf)
        .unwrap();
        assert_eq!(buf.len(), 4 + 8, "type tag plus 2 x f32, not 2 x f64");
    }

    #[test]
    fn value_string_carries_its_nul() {
        let mut buf = Vec::new();
        Value::String(ArcStr::from("ab")).encode(&mut buf).unwrap();
        // type tag, then len = 3 (including NUL), then "ab\0"
        assert_eq!(
            format!("{buf:02x?}"),
            "[00, 08, 00, 00, 03, 00, 00, 00, 00, 00, 00, 00, 61, 62, 00]"
        );
    }

    #[test]
    fn value_roundtrips_every_encodable_variant() {
        let cases = vec![
            Value::Null,
            Value::Bool(true),
            Value::Bool(false),
            Value::Int(-9_007_199_254_740_993),
            Value::Float(0.1),
            Value::String(ArcStr::from("hello")),
            // A length that includes the terminator makes the empty string
            // "length 1, no bytes", and a multi-byte string a length in
            // *bytes* rather than characters.
            Value::String(ArcStr::new()),
            Value::String(ArcStr::from(
                "\u{05e9}\u{05dc}\u{05d5}\u{05dd} \u{4e16}\u{754c} \u{1f426}\u{200d}\u{1f525}",
            )),
            Value::List(Arc::new([Value::Int(1), Value::Null].into_iter().collect())),
            Value::Point(Point {
                latitude: 32.07,
                longitude: 34.79,
            }),
            Value::VecF32(SharedVector::new(&[1.5, -2.5])),
            Value::Datetime(1_700_000_000),
            Value::Date(19_000),
            Value::Time(3_600),
            Value::Duration(90),
        ];
        for case in cases {
            let mut buf = Vec::new();
            case.encode(&mut buf).unwrap();
            let mut r = Reader::new(&buf);
            assert_eq!(Value::decode(&mut r).unwrap(), case);
            assert!(r.is_empty(), "{case:?} left {} bytes", r.remaining());
        }
    }

    /// Constraint 21: a vector's effects bytes are main's (the tag, the count,
    /// then each float's bits, little-endian), and decode back bit for bit.
    #[test]
    fn a_vector_encodes_to_mains_effects_bytes_and_back() {
        let value = Value::VecF32(SharedVector::new(&[
            1.5,
            -2.5,
            -0.0,
            f32::INFINITY,
            f32::from_bits(0x7fc0_0001),
            f32::from_bits(1),
        ]));
        let mut buf = Vec::new();
        value.encode(&mut buf).unwrap();
        #[rustfmt::skip]
        let expected = [
            0x00, 0x00, 0x04, 0x00, // T_VECTOR_F32 = 1 << 18
            6, 0, 0, 0,
            0x00, 0x00, 0xc0, 0x3f, // 1.5
            0x00, 0x00, 0x20, 0xc0, // -2.5
            0x00, 0x00, 0x00, 0x80, // -0.0
            0x00, 0x00, 0x80, 0x7f, // inf
            0x01, 0x00, 0xc0, 0x7f, // NaN, payload 1
            0x01, 0x00, 0x00, 0x00, // the smallest subnormal
        ];
        assert_eq!(buf, expected);
        let mut r = Reader::new(&buf);
        let count = counting_allocator::start();
        let Ok(Value::VecF32(decoded)) = Value::decode(&mut r) else {
            panic!("not a vector");
        };
        assert_eq!(
            count.allocations(),
            1,
            "the floats go straight into the vector"
        );
        assert!(r.is_empty());
        let Value::VecF32(original) = &value else {
            unreachable!()
        };
        assert!(
            decoded
                .iter()
                .map(|f| f.to_bits())
                .eq(original.iter().map(|f| f.to_bits()))
        );
    }

    #[test]
    fn float_edges_round_trip_bit_for_bit() {
        // Not folded into `value_roundtrips_every_encodable_variant`: that test
        // compares with `PartialEq`, which is `compare_floats`, and it calls
        // -0.0 equal to 0.0. A dropped sign bit would read as a pass there. So
        // these compare the bits, which is what `to_le_bytes` preserves.
        for f in [
            0.0_f64,
            -0.0,
            f64::INFINITY,
            f64::NEG_INFINITY,
            f64::MIN_POSITIVE,
        ] {
            let mut buf = Vec::new();
            Value::Float(f).encode(&mut buf).unwrap();
            let mut r = Reader::new(&buf);
            let decoded = Value::decode(&mut r).unwrap();
            let Value::Float(back) = decoded else {
                panic!("{f} decoded as {decoded:?}, not a float");
            };
            assert_eq!(back.to_bits(), f.to_bits(), "{f} changed bits");
            assert!(r.is_empty(), "{f} left {} bytes", r.remaining());
        }
    }

    /// `levels` lists, each holding the next, around a NULL.
    fn nested_lists(levels: usize) -> Vec<u8> {
        let mut buf = Vec::new();
        for _ in 0..levels {
            buf.u32(si_type::T_ARRAY as u32);
            buf.u32(1);
        }
        buf.u32(si_type::T_NULL as u32);
        buf
    }

    #[test]
    fn nesting_up_to_the_cap_decodes() {
        // Exactly as deep as the primary will store: a cap any tighter refused
        // `reduce(acc = [], x IN range(1, 300) | [acc])` at 256, and the replica
        // looped on forced resyncs.
        let buf = nested_lists(MAX_VALUE_NESTING);
        let mut r = Reader::new(&buf);
        let v = Value::decode(&mut r).expect("the primary stores values this deep");
        assert!(r.is_empty());

        let mut depth = 0_usize;
        let mut cur = &v;
        while let Value::List(items) = cur {
            assert_eq!(items.len(), 1);
            cur = &items[0];
            depth += 1;
        }
        assert_eq!(depth, MAX_VALUE_NESTING);
        assert_eq!(*cur, Value::Null);
    }

    #[test]
    fn nesting_past_the_cap_is_refused() {
        // `GRAPH.EFFECT` takes a client's bytes on the main thread, and the
        // value it decodes is dropped recursively. One level past the cap is
        // refused, and so is a payload of hundreds of thousands, before any of
        // it is built.
        for levels in [MAX_VALUE_NESTING + 1, 200_000] {
            let buf = nested_lists(levels);
            let mut r = Reader::new(&buf);
            assert!(
                matches!(Value::decode(&mut r), Err(DecodeError::TooDeep)),
                "{levels} levels"
            );
            // Refused at the list one past the cap, with the rest unread.
            assert_eq!(r.remaining(), buf.len() - 8 * MAX_VALUE_NESTING - 4);
        }

        // An empty list is a level too.
        let mut buf = Vec::new();
        for count in std::iter::repeat_n(1, MAX_VALUE_NESTING).chain([0]) {
            buf.u32(si_type::T_ARRAY as u32);
            buf.u32(count);
        }
        assert!(matches!(
            Value::decode(&mut Reader::new(&buf)),
            Err(DecodeError::TooDeep)
        ));
    }

    #[test]
    fn a_nested_container_that_runs_out_of_bytes_is_an_error() {
        // Within the depth cap, the guard that has to hold is the ordinary one:
        // a payload promising children it does not carry fails on the read
        // rather than producing a partial value.
        let mut buf = Vec::new();
        for _ in 0..1_000 {
            buf.bytes(&(si_type::T_ARRAY as u32).to_le_bytes());
            buf.bytes(&1_u32.to_le_bytes());
        }
        // ...and nothing at the bottom.
        //
        // `ImplausibleCount` rather than `UnexpectedEof`: the innermost level
        // promises one child, and the width guard notices there are not four
        // bytes left to hold even a tag before the read is attempted. Either way
        // it is an error and not a partial value, which is the property here.
        let mut r = Reader::new(&buf);
        assert!(matches!(
            Value::decode(&mut r),
            Err(DecodeError::ImplausibleCount { .. } | DecodeError::UnexpectedEof { .. })
        ));
    }

    #[test]
    fn nested_lists_cannot_each_claim_the_whole_remaining_buffer() {
        // Every level claims as many children as the bytes after it could hold,
        // which passes a width check that ignores the siblings its ancestors
        // still owe. Each level then reserves capacity for its claim, so the
        // reservations grow with the square of the payload: 1 MB of these
        // peaked at 2.3 GB RSS on a client-sent `GRAPH.EFFECT` before failing
        // at the end of the buffer. The second level has to be refused — its
        // children and the first level's remaining siblings cannot both fit.
        let levels = 1_000_u32;
        let mut buf = Vec::new();
        for k in 0..levels {
            buf.u32(si_type::T_ARRAY as u32);
            buf.u32(2 * (levels - k - 1));
        }
        let mut r = Reader::new(&buf);
        let err = Value::decode(&mut r).unwrap_err();
        assert!(
            matches!(err, DecodeError::ImplausibleCount { .. }),
            "expected the claim to be refused up front, got {err:?}"
        );
        assert_eq!(r.remaining(), buf.len() - 16, "refused at the second level");
    }

    #[test]
    fn a_map_is_refused_rather_than_decoded() {
        // v3 carries no map. `CREATE_INDEX`'s options were the only one that
        // ever reached this wire and they travel as a typed block now, so a
        // payload claiming `T_MAP` came from something this build does not
        // understand — refused, not skipped.
        let mut buf = Vec::new();
        buf.u32(si_type::T_MAP as u32);
        buf.u32(1);
        assert!(matches!(
            Value::decode(&mut Reader::new(&buf)),
            Err(DecodeError::BadValueType(t)) if t == si_type::T_MAP as u32
        ));
    }

    #[test]
    fn a_list_nested_in_a_list_round_trips() {
        // The iterative decoder still has to nest one frame kind inside itself,
        // which is what the map case used to cover alongside lists.
        let case = Value::List(Arc::new(thin_vec::thin_vec![
            Value::List(Arc::new(thin_vec::thin_vec![Value::Null, Value::Int(1),])),
            Value::List(Arc::new(ThinVec::new())),
        ]));
        let mut buf = Vec::new();
        case.encode(&mut buf).unwrap();
        let mut r = Reader::new(&buf);
        assert_eq!(Value::decode(&mut r).unwrap(), case);
        assert!(r.is_empty());
    }

    #[test]
    fn an_unknown_value_tag_is_rejected() {
        let buf = 0x0000_0002_u32.to_le_bytes();
        let mut r = Reader::new(&buf);
        assert_eq!(Value::decode(&mut r), Err(DecodeError::BadValueType(2)));
    }
}
