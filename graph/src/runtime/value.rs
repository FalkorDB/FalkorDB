//! Runtime value representation for Cypher expressions.
//!
//! This module defines the [`Value`] enum which represents all possible values
//! in Cypher queries at runtime. Values can be:
//!
//! - Primitives: Null, Bool, Int, Float, String
//! - Temporal: Datetime, Date, Time, Duration
//! - Collections: List, Map
//! - Graph entities: Node, Relationship, Path
//! - Special: Point (geographic), VecF32 (vector embeddings)
//!
//! ## Type Coercion
//!
//! Values support implicit coercion in operations:
//! - Int + Float → Float
//! - String + anything → String concatenation
//! - Null propagates through most operations
//!
//! ## Comparison Rules
//!
//! - Nulls compare as neither less than, equal to, nor greater than any value
//! - Different types have a defined ordering for sorting
//! - Nodes/Relationships compare by their IDs

use arcstr::ArcStr;
use json_escape::escape_str;
use rustc_hash::FxHashMap;
use std::{
    cell::RefCell,
    cmp::Ordering,
    collections::HashSet,
    fmt::{self},
    hash::{Hash, Hasher},
    ops::{Add, Div, Mul, Rem, Sub},
    sync::Arc,
};

use thin_vec::{ThinVec, thin_vec};

pub use crate::graph::shared_vector::SharedVector;

use crate::{
    graph::{
        graph::{LabelId, NodeId, RelationshipId},
        graphblas::serialization::{
            Decode, Encode, Reader, Writer, check_count_fits, decode_capacity, read_cstring,
            si_type,
        },
    },
    runtime::{
        functions::{
            Type,
            temporal::{
                MAX_DATE_YEAR, check_date_range, construct_duration_secs, decompose_duration,
            },
        },
        ordermap::OrderMap,
        runtime::Runtime,
    },
};

/// The deepest a value may nest: `[]` and `{}` are depth 1, `[[]]` is depth 2.
///
/// `Value` is recursive, and so is everything that walks one — drop, hash,
/// compare, the RDB encoder, reply formatting, the UDF conversions — one stack
/// frame (or a few) per level. A value deep enough exhausts the stack of the
/// thread that touches it, which is an abort rather than an error. So every
/// place a nested value can *enter* the engine refuses one deeper than this,
/// every place a query *builds* one checks it with [`check_nesting`], and every
/// recursive walk can then rely on the bound.
///
/// On a release build a 2 MiB thread (Rust's default, and what the query pool
/// runs on) frees a nested list of about 25,900 levels before its stack runs
/// out. 4,096 leaves a wide margin below that, and is far beyond any nesting
/// real data uses; the tests run values at exactly this depth on a 2 MiB
/// thread.
pub const MAX_VALUE_NESTING: usize = 4096;

/// The error an entry point returns for a value nested past
/// [`MAX_VALUE_NESTING`].
#[must_use]
pub fn value_nesting_error() -> String {
    format!("Value nesting exceeds the maximum depth of {MAX_VALUE_NESTING}")
}

/// Refuses a list or map about to be built from `children` when it would nest
/// past [`MAX_VALUE_NESTING`].
///
/// Parsing, storage and the decoders bound the values a query starts from, but
/// a query also builds values, and some of that building repeats: `reduce`
/// wraps its accumulator once per element, and each `WITH [a] AS a` clause
/// wraps `a` once more. Neither is bounded by how deeply the query text nests.
/// So every place that builds a list or map around values the query already
/// holds passes them here, and the bound holds for every value that exists.
///
/// A child that is not a list or map costs one comparison, so a container of
/// scalars, nearly every one a query builds, pays nothing more. A list or map
/// child is measured with [`height_within`].
///
/// # Errors
/// [`value_nesting_error`] when the container would nest more than
/// [`MAX_VALUE_NESTING`] deep.
#[inline]
pub fn check_nesting<'a>(children: impl IntoIterator<Item = &'a Value>) -> Result<(), String> {
    // A path holds nodes and relationships only, so it is one level and always
    // fits: only a list or map child can nest too deep.
    let mut children = children.into_iter();
    children
        .find(|child| matches!(child, Value::List(_) | Value::Map(_)))
        .map_or(Ok(()), |first| check_nested_children(first, &mut children))
}

/// [`check_nesting`] once a list or map child is found: `first`, then the
/// children after it.
fn check_nested_children<'a>(
    first: &'a Value,
    rest: &mut dyn Iterator<Item = &'a Value>,
) -> Result<(), String> {
    let mut measured = FxHashMap::default();
    for child in std::iter::once(first).chain(rest) {
        // The container being built is one level, so a child may be one level
        // shorter than the bound.
        if matches!(child, Value::List(_) | Value::Map(_)) {
            height_within(child, MAX_VALUE_NESTING - 1, &mut measured)?;
        }
    }
    Ok(())
}

/// How many levels the list, map or path `container` nests, `[]` and `{}`
/// being one; an error once that is known to exceed `limit`. A path is one
/// level and is not walked: it holds nodes and relationships only.
///
/// One call per level, each on a stack with room for it (see
/// [`stacker::maybe_grow`]), so at most `limit` calls deep. A list or map held
/// in more than one place is measured once: `measured` keeps its height by
/// address. `[acc, acc]` shares `acc` rather than copying it, and walking every
/// path through such a value would double per level; `[i IN r | big]` holds
/// `big` once per element. The values measured are borrowed for the whole
/// check, so no address is freed and reused meanwhile.
fn height_within(
    container: &Value,
    limit: usize,
    measured: &mut FxHashMap<usize, usize>,
) -> Result<usize, String> {
    if limit == 0 {
        return Err(value_nesting_error());
    }
    let address = match container {
        Value::List(items) if Arc::strong_count(items) > 1 => Some(Arc::as_ptr(items).addr()),
        Value::Map(map) if Arc::strong_count(map) > 1 => Some(Arc::as_ptr(map).addr()),
        _ => None,
    };
    if let Some(&height) = address.and_then(|address| measured.get(&address)) {
        return if height <= limit {
            Ok(height)
        } else {
            Err(value_nesting_error())
        };
    }
    let tallest_child = match container {
        Value::List(items) => tallest(items.iter(), limit - 1, measured)?,
        Value::Map(map) => tallest(map.values(), limit - 1, measured)?,
        _ => 0,
    };
    if let Some(address) = address {
        measured.insert(address, tallest_child + 1);
    }
    Ok(tallest_child + 1)
}

/// The height of the tallest list, map or path among `children`, 0 if there is
/// none; an error once that is known to exceed `limit`.
fn tallest<'a>(
    children: impl Iterator<Item = &'a Value>,
    limit: usize,
    measured: &mut FxHashMap<usize, usize>,
) -> Result<usize, String> {
    let mut tallest = 0;
    for child in children {
        if matches!(child, Value::List(_) | Value::Map(_) | Value::Path(_)) {
            let height = stacker::maybe_grow(64 * 1024, 1024 * 1024, || {
                height_within(child, limit, measured)
            })?;
            tallest = tallest.max(height);
        }
    }
    Ok(tallest)
}

/// A trait for formatting values as JSON, similar to Display but for JSON output
pub trait DisplayJson {
    fn fmt_json(
        &self,
        f: &mut fmt::Formatter<'_>,
        runtime: &Runtime<'_>,
    ) -> fmt::Result;
}

/// Snapshot of a deleted node's data for query result consistency.
///
/// When a node is deleted during query execution, its data is preserved
/// here so that RETURN clauses can still access it.
#[derive(Clone, Debug, PartialEq)]
pub struct DeletedNode {
    pub labels: HashSet<LabelId>,
    pub attrs: OrderMap<ArcStr, Value>,
}

impl DeletedNode {
    #[must_use]
    pub const fn new(
        labels: HashSet<LabelId>,
        attrs: OrderMap<ArcStr, Value>,
    ) -> Self {
        Self { labels, attrs }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct DeletedRelationship {
    pub src: NodeId,
    pub dst: NodeId,
    pub type_name: ArcStr,
    pub attrs: OrderMap<ArcStr, Value>,
}

impl DeletedRelationship {
    #[must_use]
    pub const fn new(
        src: NodeId,
        dst: NodeId,
        type_name: ArcStr,
        attrs: OrderMap<ArcStr, Value>,
    ) -> Self {
        Self {
            src,
            dst,
            type_name,
            attrs,
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct Point {
    pub latitude: f32,
    pub longitude: f32,
}

impl Point {
    /// The earth radius `distance()` measures on, in metres.
    pub const EARTH_RADIUS: f64 = 6_378_140.0;

    #[must_use]
    pub const fn new(
        latitude: f32,
        longitude: f32,
    ) -> Self {
        Self {
            latitude,
            longitude,
        }
    }

    #[must_use]
    pub fn distance(
        &self,
        other: &Self,
    ) -> f64 {
        let lat1 = f64::from(self.latitude.to_radians());
        let lon1 = f64::from(self.longitude.to_radians());
        let lat2 = f64::from(other.latitude.to_radians());
        let lon2 = f64::from(other.longitude.to_radians());

        let dlat = lat2 - lat1;
        let dlon = lon2 - lon1;

        // `a` is sin²(c/2), mathematically in [0, 1]; for (near-)antipodal
        // points it rounds just above 1 and `(1.0 - a).sqrt()` would be NaN.
        let a = (lat1.cos() * lat2.cos())
            .mul_add((dlon / 2.0).sin().powi(2), (dlat / 2.0).sin().powi(2))
            .clamp(0.0, 1.0);
        let c = 2.0 * a.sqrt().atan2((1.0 - a).sqrt());

        Self::EARTH_RADIUS * c
    }
}

/// Runtime value type representing all possible Cypher values.
///
/// Values are cloneable and share large data by count (an `Arc`, or a
/// vector's [`SharedVector`]) to minimize copying during query execution.
#[derive(Debug, Default)]
pub enum Value {
    /// Cypher NULL value - represents missing or unknown data
    #[default]
    Null,
    /// Boolean true or false
    Bool(bool),
    /// 64-bit signed integer
    Int(i64),
    /// 64-bit floating point
    Float(f64),
    /// Unicode string (shared via Arc for efficiency)
    String(ArcStr),
    /// Ordered list of values (Arc-wrapped for O(1) clone)
    List(Arc<ThinVec<Self>>),
    /// Key-value map with string keys (Arc-wrapped for O(1) clone)
    Map(Arc<OrderMap<ArcStr, Self>>),
    /// Reference to a graph node (by ID)
    Node(NodeId),
    /// Reference to a relationship (by edge ID); endpoints are resolved on
    /// demand via the runtime / graph reverse index.
    Relationship(RelationshipId),
    /// A path through the graph (alternating nodes and relationships)
    Path(Arc<ThinVec<Self>>),
    /// Float32 vector (for vector similarity operations): a clone shares the
    /// floats' allocation, so a read never copies them.
    VecF32(SharedVector),
    /// Geographic point (latitude, longitude)
    Point(Point),
    /// DateTime as Unix timestamp in seconds
    Datetime(i64),
    /// Date as Unix timestamp in seconds (midnight UTC)
    Date(i64),
    /// Time as seconds from epoch (base date 1970-01-01)
    Time(i64),
    /// Duration as seconds from epoch (offset encoding)
    Duration(i64),
}

// Two words: a tag and one pointer-sized payload. A vector is one pointer, the
// store's handle, so sharing it costs no space either.
const _: () = assert!(size_of::<Value>() == 16);

/// Heap bytes of an [`ArcStr`]'s single allocation: a 16-byte header of
/// length and refcount, then the bytes. A static string owns no heap.
fn arcstr_alloc_size(s: &ArcStr) -> usize {
    const ARCSTR_HDR: usize = 2 * std::mem::size_of::<usize>();
    if ArcStr::is_static(s) {
        0
    } else {
        ARCSTR_HDR + s.len()
    }
}

/// Heap bytes one share of an [`ArcStr`] accounts for: its allocation divided
/// by the shares holding it.
fn arcstr_heap_size(s: &ArcStr) -> usize {
    ArcStr::strong_count(s).map_or(0, |n| arcstr_alloc_size(s) / n)
}

/// `a + b` in one allocation, sized exactly.
fn concat_str(
    a: &str,
    b: &str,
) -> ArcStr {
    // `init_with_unchecked` requires a non-zero length (arcstr debug-asserts
    // it); the empty string is a static and needs no allocation anyway.
    if a.is_empty() && b.is_empty() {
        return ArcStr::new();
    }
    // SAFETY: the initializer writes every one of the `a.len() + b.len()`
    // bytes, and the concatenation of two `str`s is valid UTF-8.
    unsafe {
        ArcStr::init_with_unchecked(a.len() + b.len(), |buf| {
            let (head, tail) = buf.split_at_mut(a.len());
            for (d, s) in head.iter_mut().zip(a.as_bytes()) {
                d.write(*s);
            }
            for (d, s) in tail.iter_mut().zip(b.as_bytes()) {
                d.write(*s);
            }
        })
    }
}

// Manual impl so clone stays inlineable in hot evaluation loops: every arm
// is a plain copy or an Arc refcount bump.
impl Clone for Value {
    #[inline]
    fn clone(&self) -> Self {
        match self {
            Self::Null => Self::Null,
            Self::Bool(b) => Self::Bool(*b),
            Self::Int(i) => Self::Int(*i),
            Self::Float(f) => Self::Float(*f),
            Self::String(s) => Self::String(ArcStr::clone(s)),
            Self::List(l) => Self::List(Arc::clone(l)),
            Self::Map(m) => Self::Map(Arc::clone(m)),
            Self::Node(n) => Self::Node(*n),
            Self::Relationship(r) => Self::Relationship(*r),
            Self::Path(p) => Self::Path(Arc::clone(p)),
            Self::VecF32(v) => Self::VecF32(v.clone()),
            Self::Point(p) => Self::Point(p.clone()),
            Self::Datetime(t) => Self::Datetime(*t),
            Self::Date(t) => Self::Date(*t),
            Self::Time(t) => Self::Time(*t),
            Self::Duration(t) => Self::Duration(*t),
        }
    }
}

impl Value {
    #[must_use]
    #[inline]
    pub fn get_numeric(&self) -> f64 {
        match &self {
            Self::Int(i) => *i as f64,
            Self::Float(f) => *f,
            Self::Null => 0.0,
            _ => unreachable!("Expected numeric value, got {}", self.name()),
        }
    }

    // Format datetime as ISO-8601: "2025-04-14T06:08:21"
    #[must_use]
    pub fn format_datetime(timestamp_secs: i64) -> String {
        let days = timestamp_secs.div_euclid(86400);
        let secs = timestamp_secs.rem_euclid(86400) as u32;
        let (y, m, d) = civil_from_days_wide(days);
        let mut s = String::with_capacity(19);
        push_date(&mut s, y, m, d);
        let mut buf = [0u8; 9];
        buf[0] = b'T';
        write_two_digits(&mut buf[1..3], secs / 3600);
        buf[3] = b':';
        write_two_digits(&mut buf[4..6], secs % 3600 / 60);
        buf[6] = b':';
        write_two_digits(&mut buf[7..9], secs % 60);
        // Safe: ASCII digits, 'T' and ':'
        s.push_str(unsafe { std::str::from_utf8_unchecked(&buf) });
        s
    }

    // Format date as ISO-8601: "2025-04-14"
    #[must_use]
    pub fn format_date(timestamp_secs: i64) -> String {
        let days = timestamp_secs.div_euclid(86400);
        let (y, m, d) = civil_from_days_wide(days);
        let mut s = String::with_capacity(10);
        push_date(&mut s, y, m, d);
        s
    }

    // Format time as ISO-8601: "06:08:21"
    #[must_use]
    pub fn format_time(timestamp_secs: i64) -> String {
        use chrono::{TimeZone, Timelike, Utc};
        match Utc.timestamp_opt(timestamp_secs, 0) {
            chrono::LocalResult::Single(dt) => {
                format!("{:02}:{:02}:{:02}", dt.hour(), dt.minute(), dt.second())
            }
            _ => format!("<invalid timestamp: {timestamp_secs}>"),
        }
    }

    #[must_use]
    pub fn format_duration(duration_secs: i64) -> String {
        use std::fmt::Write;
        let Ok((years, months, mut remaining)) = decompose_duration(duration_secs) else {
            return format!("PT{duration_secs}S");
        };
        let days = remaining / 86400;
        remaining %= 86400;
        let hours = remaining / 3600;
        remaining %= 3600;
        let minutes = remaining / 60;
        let seconds = remaining % 60;

        let mut s = String::from("P");
        if years != 0 {
            let _ = write!(s, "{years}Y");
        }
        if months != 0 {
            let _ = write!(s, "{months}M");
        }
        if days != 0 {
            let _ = write!(s, "{days}D");
        }
        if hours != 0 || minutes != 0 || seconds != 0 {
            s.push('T');
            if hours != 0 {
                let _ = write!(s, "{hours}H");
            }
            if minutes != 0 {
                let _ = write!(s, "{minutes}M");
            }
            if seconds != 0 {
                let _ = write!(s, "{seconds}S");
            }
        }
        if s.len() == 1 {
            s.push_str("T0S");
        }
        s
    }

    /// Estimate the heap-allocated bytes owned by this value.
    ///
    /// Used by the in-memory attribute cache to track memory consumption.
    /// Returns only the *extra* heap allocation beyond the `Value` enum itself.
    #[must_use]
    pub fn heap_size(&self) -> usize {
        match self {
            Self::Null
            | Self::Bool(_)
            | Self::Int(_)
            | Self::Float(_)
            | Self::Point(_)
            | Self::Datetime(_)
            | Self::Date(_)
            | Self::Time(_)
            | Self::Duration(_)
            | Self::Node(_) => 0,
            Self::String(s) => arcstr_alloc_size(s),
            Self::List(l) | Self::Path(l) => {
                let header = l.len() * std::mem::size_of::<Self>();
                header + l.iter().map(Self::heap_size).sum::<usize>()
            }
            Self::Map(m) => m
                .iter()
                .map(|(k, v)| {
                    std::mem::size_of::<ArcStr>()
                        + arcstr_alloc_size(k)
                        + std::mem::size_of::<Self>()
                        + v.heap_size()
                })
                .sum(),
            Self::Relationship(_) => std::mem::size_of::<(RelationshipId, NodeId, NodeId)>(),
            Self::VecF32(v) => v.len() * std::mem::size_of::<f32>(),
        }
    }

    /// Heap bytes owned by this value, with each `Arc`-shared allocation
    /// divided by the number of holders sharing it.
    ///
    /// [`Self::heap_size`] charges every holder for the whole allocation, which
    /// badly over-reports shared storage: 250k nodes created with the same
    /// string literal hold 250k `Arc` clones of *one* buffer, and charging each
    /// of them the full buffer reported 17 MB for 12 MB of real memory. So an
    /// `Arc`'s allocation is divided by its count, giving each holder its
    /// share - which is what the `amortized_*` fields of `GRAPH.MEMORY USAGE`
    /// are meant to report.
    ///
    /// A vector is not divided: it counts its whole allocation, header
    /// included, whoever else holds it. A query reading a stored vector holds
    /// a count while it runs, which must not shrink the report.
    ///
    /// Counts the `Arc` control block and the *capacity* of the owned buffers,
    /// both of which `heap_size` ignores.
    #[must_use]
    pub fn amortized_heap_size(&self) -> usize {
        // An `Arc` allocation carries strong + weak refcounts ahead of its value.
        const ARC_HDR: usize = 2 * std::mem::size_of::<usize>();

        match self {
            Self::Null
            | Self::Bool(_)
            | Self::Int(_)
            | Self::Float(_)
            | Self::Point(_)
            | Self::Datetime(_)
            | Self::Date(_)
            | Self::Time(_)
            | Self::Duration(_)
            | Self::Node(_) => 0,
            Self::Relationship(_) => std::mem::size_of::<(RelationshipId, NodeId, NodeId)>(),
            Self::String(s) => arcstr_heap_size(s),
            Self::List(l) | Self::Path(l) => {
                // Elements live inside the shared allocation, so their own
                // shares are part of what this allocation costs.
                let owned = ARC_HDR
                    + l.capacity() * std::mem::size_of::<Self>()
                    + l.iter().map(Self::amortized_heap_size).sum::<usize>();
                owned / Arc::strong_count(l)
            }
            Self::Map(m) => {
                let owned = ARC_HDR
                    + m.iter()
                        .map(|(k, v)| {
                            std::mem::size_of::<ArcStr>()
                                + arcstr_heap_size(k)
                                + std::mem::size_of::<Self>()
                                + v.amortized_heap_size()
                        })
                        .sum::<usize>();
                owned / Arc::strong_count(m)
            }
            Self::VecF32(v) => v.allocation_bytes(),
        }
    }

    /// Get a named attribute/component from this value.
    ///
    /// Handles Map key lookup, Point fields, and temporal component extraction.
    /// Node and Relationship property access requires graph state and is handled
    /// by the runtime, not here.
    pub fn get_attr(
        &self,
        attr: &str,
    ) -> Result<Self, String> {
        match self {
            Self::Map(map) => Ok(map.get_str(attr).cloned().unwrap_or(Self::Null)),
            Self::Point(p) => Ok(Self::get_point_component(p, attr)),
            Self::Datetime(ts) => Self::get_datetime_component(*ts, attr),
            Self::Date(ts) => Self::get_date_component(*ts, attr),
            Self::Time(ts) => Self::get_time_component(*ts, attr),
            Self::Duration(dur) => Self::get_duration_component(*dur, attr),
            Self::Null => Ok(Self::Null),
            v => Err(format!(
                "Type mismatch: expected Map, Node, Edge, Datetime, Date, Time, Duration, Null, or Point but was {}",
                v.name()
            )),
        }
    }

    const fn get_point_component(
        p: &Point,
        attr: &str,
    ) -> Self {
        if attr.eq_ignore_ascii_case("latitude") {
            Self::Float(p.latitude as f64)
        } else if attr.eq_ignore_ascii_case("longitude") {
            Self::Float(p.longitude as f64)
        } else {
            Self::Null
        }
    }

    /// Extract a component from a datetime value (stored as seconds since
    /// epoch).  Mirrors the C `DateTime_getComponent` in `datetime.c`.
    fn get_datetime_component(
        timestamp_secs: i64,
        component: &str,
    ) -> Result<Self, String> {
        use chrono::{Datelike, TimeZone, Timelike, Utc};

        let chrono::LocalResult::Single(dt) = Utc.timestamp_opt(timestamp_secs, 0) else {
            return Ok(Self::Null);
        };

        let c = component;
        let val = if c.eq_ignore_ascii_case("second") {
            i64::from(dt.second())
        } else if c.eq_ignore_ascii_case("minute") {
            i64::from(dt.minute())
        } else if c.eq_ignore_ascii_case("hour") {
            i64::from(dt.hour())
        } else if c.eq_ignore_ascii_case("day") {
            i64::from(dt.day())
        } else if c.eq_ignore_ascii_case("month") {
            i64::from(dt.month())
        } else if c.eq_ignore_ascii_case("year") {
            i64::from(dt.year())
        } else if c.eq_ignore_ascii_case("dayOfWeek") {
            i64::from(dt.weekday().num_days_from_sunday())
        } else if c.eq_ignore_ascii_case("weekDay") {
            // ISO weekday: Monday=1 .. Sunday=7
            let w = dt.weekday().num_days_from_sunday();
            if w == 0 { 7 } else { i64::from(w) }
        } else if c.eq_ignore_ascii_case("ordinalDay") {
            i64::from(dt.ordinal())
        } else if c.eq_ignore_ascii_case("quarter") {
            i64::from((dt.month() - 1) / 3 + 1)
        } else if c.eq_ignore_ascii_case("week") {
            i64::from(dt.iso_week().week())
        } else if c.eq_ignore_ascii_case("weekYear") {
            i64::from(dt.iso_week().year())
        } else if c.eq_ignore_ascii_case("dayOfQuarter") || c.eq_ignore_ascii_case("quarterDay") {
            let q = (dt.month() - 1) / 3 + 1;
            let quarter_start_month = (q - 1) * 3 + 1;
            let quarter_start = Utc
                .with_ymd_and_hms(dt.year(), quarter_start_month, 1, 0, 0, 0)
                .single()
                .ok_or_else(|| "Invalid quarter start date".to_string())?;
            (dt.date_naive() - quarter_start.date_naive()).num_days() + 1
        } else if c.eq_ignore_ascii_case("millisecond") {
            0
        } else if c.eq_ignore_ascii_case("microsecond") || c.eq_ignore_ascii_case("nanosecond") {
            // microsecond/nanosecond precision not stored
            0
        } else {
            return Err(format!("unknown datetime component {component}"));
        };

        Ok(Self::Int(val))
    }

    /// Extract a component from a date value (stored as seconds since
    /// epoch at midnight UTC).  Mirrors the C `Date_getComponent` in `date.c`.
    fn get_date_component(
        timestamp_secs: i64,
        component: &str,
    ) -> Result<Self, String> {
        use chrono::{Datelike, TimeZone, Utc};

        let chrono::LocalResult::Single(dt) = Utc.timestamp_opt(timestamp_secs, 0) else {
            return Ok(Self::Null);
        };

        let c = component;
        let val = if c.eq_ignore_ascii_case("day") {
            i64::from(dt.day())
        } else if c.eq_ignore_ascii_case("month") {
            i64::from(dt.month())
        } else if c.eq_ignore_ascii_case("year") {
            i64::from(dt.year())
        } else if c.eq_ignore_ascii_case("dayOfWeek") {
            i64::from(dt.weekday().num_days_from_sunday())
        } else if c.eq_ignore_ascii_case("weekDay") {
            let w = dt.weekday().num_days_from_sunday();
            if w == 0 { 7 } else { i64::from(w) }
        } else if c.eq_ignore_ascii_case("ordinalDay") {
            i64::from(dt.ordinal())
        } else if c.eq_ignore_ascii_case("quarter") {
            i64::from((dt.month() - 1) / 3 + 1)
        } else if c.eq_ignore_ascii_case("week") {
            i64::from(dt.iso_week().week())
        } else if c.eq_ignore_ascii_case("weekYear") {
            i64::from(dt.iso_week().year())
        } else if c.eq_ignore_ascii_case("dayOfQuarter") || c.eq_ignore_ascii_case("quarterDay") {
            let q = (dt.month() - 1) / 3 + 1;
            let quarter_start_month = (q - 1) * 3 + 1;
            let quarter_start = Utc
                .with_ymd_and_hms(dt.year(), quarter_start_month, 1, 0, 0, 0)
                .single()
                .ok_or_else(|| "Invalid quarter start date".to_string())?;
            (dt.date_naive() - quarter_start.date_naive()).num_days() + 1
        } else {
            return Err(format!("unknown date component {component}"));
        };

        Ok(Self::Int(val))
    }

    /// Extract a component from a time value (stored as seconds since
    /// epoch with a fixed base date).  Mirrors the C `Time_getComponent` in
    /// `time.c`.
    fn get_time_component(
        timestamp_secs: i64,
        component: &str,
    ) -> Result<Self, String> {
        use chrono::{TimeZone, Timelike, Utc};

        let chrono::LocalResult::Single(dt) = Utc.timestamp_opt(timestamp_secs, 0) else {
            return Ok(Self::Null);
        };

        let c = component;
        let val = if c.eq_ignore_ascii_case("second") {
            i64::from(dt.second())
        } else if c.eq_ignore_ascii_case("minute") {
            i64::from(dt.minute())
        } else if c.eq_ignore_ascii_case("hour") {
            i64::from(dt.hour())
        } else {
            return Err(format!("unknown time component {component}"));
        };

        Ok(Self::Int(val))
    }

    /// Extract a component from a duration value (stored as seconds from
    /// epoch).  Mirrors the C `Duration_getComponent` in `duration.c` which
    /// calls `duration_from_time_t_utc` to decompose the raw value back into
    /// calendar / clock fields.
    fn get_duration_component(
        duration_secs: i64,
        component: &str,
    ) -> Result<Self, String> {
        use chrono::{Datelike, TimeZone, Utc};

        // Fast-reject unknown components before doing any chrono work.
        let c = component;
        if !(c.eq_ignore_ascii_case("years")
            || c.eq_ignore_ascii_case("months")
            || c.eq_ignore_ascii_case("weeks")
            || c.eq_ignore_ascii_case("days")
            || c.eq_ignore_ascii_case("hours")
            || c.eq_ignore_ascii_case("minutes")
            || c.eq_ignore_ascii_case("seconds"))
        {
            return Err(format!("unknown duration component {component}"));
        }

        // weeks is always 0 in the C decomposition — skip chrono entirely.
        if c.eq_ignore_ascii_case("weeks") {
            return Ok(Self::Float(0.0));
        }

        let chrono::LocalResult::Single(dt) = Utc.timestamp_opt(duration_secs, 0) else {
            return Ok(Self::Null);
        };

        // Decompose into years/months from epoch (1970-01-01) – mirrors the C
        // logic in duration_from_time_t_utc.
        let epoch_year: i32 = 1970;
        let epoch_month: u32 = 1; // January

        let mut year_diff = dt.year() - epoch_year;
        let mut month_diff = dt.month() as i32 - epoch_month as i32;

        // month_diff is always >= 0 (dt.month() is 1..=12, epoch_month is 1),
        // but we keep this branch for parity with the C duration_from_time_t_utc.
        if month_diff < 0 {
            year_diff -= 1;
            month_diff += 12;
        }

        // For years/months we already have the answer — skip the rest.
        if c.eq_ignore_ascii_case("years") {
            return Ok(Self::Float(f64::from(year_diff)));
        }
        if c.eq_ignore_ascii_case("months") {
            return Ok(Self::Float(f64::from(month_diff)));
        }

        // Reconstruct an anchor date that has the same year/month offset from
        // epoch but day=1, midnight – so the remainder gives us days + time.
        let anchor = Utc
            .with_ymd_and_hms(
                epoch_year + year_diff,
                (epoch_month as i32 + month_diff) as u32,
                1,
                0,
                0,
                0,
            )
            .single()
            .ok_or_else(|| {
                format!(
                    "Invalid anchor date for duration decomposition (duration_secs={duration_secs})"
                )
            })?;

        let remaining_secs = duration_secs - anchor.timestamp();

        let val: f64 = if c.eq_ignore_ascii_case("days") {
            (remaining_secs / 86400) as f64
        } else if c.eq_ignore_ascii_case("hours") {
            ((remaining_secs % 86400) / 3600) as f64
        } else if c.eq_ignore_ascii_case("minutes") {
            ((remaining_secs % 3600) / 60) as f64
        } else {
            // "seconds"
            (remaining_secs % 60) as f64
        };

        Ok(Self::Float(val))
    }
}

/// Add a duration (encoded as seconds-from-epoch offset) to a timestamp.
/// Decomposes the duration into years, months, remaining seconds, applies them.
fn add_duration_to_timestamp(
    ts: i64,
    dur_secs: i64,
) -> Result<i64, String> {
    let (years, months, remaining_secs) = decompose_duration(dur_secs)?;
    let (days, time_of_day) = shift_months(ts, years, months)?;
    check_date_range(days * 86400 + time_of_day + remaining_secs)
}

/// Subtract a duration from a timestamp.
fn sub_duration_from_timestamp(
    ts: i64,
    dur_secs: i64,
) -> Result<i64, String> {
    let (years, months, remaining_secs) = decompose_duration(dur_secs)?;
    let (days, time_of_day) = shift_months(ts, -years, -months)?;
    check_date_range(days * 86400 + time_of_day - remaining_secs)
}

/// Move `ts` by whole years and months, returning (days since epoch, time of
/// day). A day past the end of the target month rolls over into the next
/// month (2020-03-31 minus one month is 2020-03-02), as C's `timegm`
/// normalisation does. Addition and subtraction share this so that
/// `d - dur == d + (-dur)`.
fn shift_months(
    ts: i64,
    years: i32,
    months: i32,
) -> Result<(i64, i64), String> {
    let days = ts.div_euclid(86400);
    let time_of_day = ts.rem_euclid(86400);
    let (y, m, d) = civil_from_days(days);

    // Widened, and range-checked before narrowing back to `i32`: a chain of
    // additions near the limit must be an error, not a wrapped year.
    let new_month_raw = i64::from(m) + i64::from(months);
    let adj_year = i64::from(y) + i64::from(years) + (new_month_raw - 1).div_euclid(12);
    let adj_month = ((new_month_raw - 1).rem_euclid(12) + 1) as u32;
    // One year of slack: the days applied afterwards can still bring the final
    // date back inside the range; `check_date_range` has the last word.
    if adj_year.abs() > i64::from(MAX_DATE_YEAR) + 1 {
        return Err("Date out of range".to_string());
    }
    let adj_year = adj_year as i32;
    let max_day = days_in_month(adj_year, adj_month);
    let (final_year, final_month, final_day) = if d > max_day {
        let overflow = d - max_day;
        let nm = adj_month + 1;
        let (ny, nm) = if nm > 12 {
            (adj_year + 1, 1)
        } else {
            (adj_year, nm)
        };
        (ny, nm, overflow)
    } else {
        (adj_year, adj_month, d)
    };

    Ok((
        days_from_civil(final_year, final_month, final_day),
        time_of_day,
    ))
}

const fn days_in_month(
    year: i32,
    month: u32,
) -> u32 {
    const DAYS: [u32; 12] = [31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31];
    if month == 2 && is_leap(year) {
        29
    } else {
        DAYS[(month - 1) as usize]
    }
}

const fn is_leap(year: i32) -> bool {
    (year % 4 == 0 && year % 100 != 0) || year % 400 == 0
}

/// Howard Hinnant's `days_from_civil`: civil (y/m/d) -> days since 1970-01-01.
/// Works for any proleptic Gregorian date.
#[must_use]
pub const fn days_from_civil(
    y: i32,
    m: u32,
    d: u32,
) -> i64 {
    let y = if m <= 2 { y - 1 } else { y };
    let era = y.div_euclid(400) as i64;
    let yoe = y.rem_euclid(400) as i64; // [0, 399]
    let m = m as i64;
    let d = d as i64;
    let doy = (153 * (if m > 2 { m - 3 } else { m + 9 }) + 2) / 5 + d - 1; // [0, 365]
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy; // [0, 146096]
    era * 146_097 + doe - 719_468
}

/// Howard Hinnant's `civil_from_days`: days since 1970-01-01 -> (y, m, d).
///
/// The year is cut to `i32`; use [`civil_from_days_wide`] for an arbitrary
/// persisted timestamp.
#[must_use]
pub const fn civil_from_days(z: i64) -> (i32, u32, u32) {
    let (y, m, d) = civil_from_days_wide(z);
    (y as i32, m, d)
}

/// [`civil_from_days`] with the year kept as `i64`, so every day number an
/// `i64` of seconds can hold (year about +-2.9e11) keeps its real year.
#[must_use]
pub const fn civil_from_days_wide(z: i64) -> (i64, u32, u32) {
    let z = z + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z.rem_euclid(146_097); // [0, 146096]
    let yoe = (doe - doe / 1460 + doe / 36524 - doe / 146_096) / 365; // [0, 399]
    let y = yoe + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100); // [0, 365]
    let mp = (5 * doy + 2) / 153; // [0, 11]
    let d = (doy - (153 * mp + 2) / 5 + 1) as u32; // [1, 31]
    let m = if mp < 10 { mp + 3 } else { mp - 9 } as u32; // [1, 12]
    let y = if m <= 2 { y + 1 } else { y };
    (y, m, d)
}

/// Append a date as "YYYY-MM-DD". Years outside 0..=9999 keep all their
/// digits and a leading '-' when negative ("12345-01-01", "-0005-01-01").
fn push_date(
    s: &mut String,
    y: i64,
    m: u32,
    d: u32,
) {
    if (0..=9999).contains(&y) {
        let y = y as u32;
        let mut buf = [0u8; 10];
        write_two_digits(&mut buf[0..2], y / 100);
        write_two_digits(&mut buf[2..4], y % 100);
        buf[4] = b'-';
        write_two_digits(&mut buf[5..7], m);
        buf[7] = b'-';
        write_two_digits(&mut buf[8..10], d);
        // Safe: ASCII digits and '-'
        s.push_str(unsafe { std::str::from_utf8_unchecked(&buf) });
    } else {
        use std::fmt::Write;
        let sign = if y < 0 { "-" } else { "" };
        let _ = write!(s, "{sign}{:04}-{m:02}-{d:02}", y.unsigned_abs());
    }
}

/// Write `v` (0..=99) as two ASCII digits into buf[0..2].
const fn write_two_digits(
    buf: &mut [u8],
    v: u32,
) {
    buf[0] = b'0' + (v / 10 % 10) as u8;
    buf[1] = b'0' + (v % 10) as u8;
}

impl Hash for Value {
    fn hash<H: std::hash::Hasher>(
        &self,
        state: &mut H,
    ) {
        match self {
            Self::Null => {
                0.hash(state);
            }
            Self::Bool(x) => {
                1.hash(state);
                x.hash(state);
            }
            Self::Int(x) => {
                2.hash(state);
                x.hash(state);
            }
            Self::Float(x) => {
                let casted = *x as i64;
                let diff = *x - casted as f64;
                if diff == 0.0 {
                    // integral: share the integer's tag so `1` and `1.0` hash
                    // alike, since they compare equal
                    2.hash(state);
                    casted.hash(state);
                } else if x.is_nan() {
                    // every NaN is one grouping key, whatever its sign/payload
                    f64::NAN.to_bits().hash(state);
                } else {
                    // non-integral: cannot equal any integer, so it gets its own
                    // tag. Sharing the integer's tag collided, because the bits
                    // of a small subnormal are a small integer: `5e-324` has bit
                    // pattern 1 and hashed identically to `Int(1)`
                    15.hash(state);
                    x.to_bits().hash(state);
                }
            }
            Self::String(x) => {
                3.hash(state);
                x.hash(state);
            }
            Self::List(x) => {
                4.hash(state);
                x.hash(state);
            }
            Self::Map(x) => {
                5.hash(state);
                x.hash(state);
            }
            Self::Node(x) => {
                6.hash(state);
                x.hash(state);
            }
            Self::Relationship(rel) => {
                7.hash(state);
                rel.hash(state);
            }
            Self::Path(x) => {
                8.hash(state);
                x.hash(state);
            }
            Self::VecF32(x) => {
                9.hash(state);
                for f in x.iter() {
                    f32_hash_bits(*f).hash(state);
                }
            }
            Self::Point(p) => {
                10.hash(state);
                f32_hash_bits(p.latitude).hash(state);
                f32_hash_bits(p.longitude).hash(state);
            }
            Self::Datetime(x) => {
                11.hash(state);
                x.hash(state);
            }
            Self::Date(x) => {
                12.hash(state);
                x.hash(state);
            }
            Self::Time(x) => {
                13.hash(state);
                x.hash(state);
            }
            Self::Duration(x) => {
                14.hash(state);
                x.hash(state);
            }
        }
    }
}

impl Add for Value {
    type Output = Result<Self, String>;

    // Scalar arithmetic dominates hot per-row evaluation; keep those arms
    // inlineable at call sites and push everything else out of line.
    #[inline]
    fn add(
        self,
        rhs: Self,
    ) -> Self::Output {
        match (self, rhs) {
            (Self::Int(a), Self::Int(b)) => Ok(Self::Int(a.wrapping_add(b))),
            (Self::Float(a), Self::Float(b)) => Ok(Self::Float(a + b)),
            (Self::Float(a), Self::Int(b)) => Ok(Self::Float(a + b as f64)),
            (Self::Int(a), Self::Float(b)) => Ok(Self::Float(a as f64 + b)),
            (lhs, rhs) => lhs.add_slow(rhs),
        }
    }
}

impl Value {
    fn add_slow(
        self,
        rhs: Self,
    ) -> Result<Self, String> {
        match (self, rhs) {
            (Self::Null, _) | (_, Self::Null) => Ok(Self::Null),
            (Self::List(a), Self::List(b)) => {
                let mut list = match Arc::try_unwrap(a) {
                    Ok(l) => l,
                    Err(arc) => (*arc).clone(),
                };
                match Arc::try_unwrap(b) {
                    Ok(b_owned) => list.extend(b_owned),
                    Err(arc) => list.extend(arc.iter().cloned()),
                }
                Ok(Self::List(Arc::new(list)))
            }
            (Self::List(mut l), rhs) => {
                check_nesting([&rhs])?;
                Arc::make_mut(&mut l).push(rhs);
                Ok(Self::List(l))
            }
            (lhs, Self::List(l)) => {
                check_nesting([&lhs])?;
                let mut new_list = thin_vec![lhs];
                match Arc::try_unwrap(l) {
                    Ok(l_owned) => new_list.extend(l_owned),
                    Err(arc) => new_list.extend(arc.iter().cloned()),
                }
                Ok(Self::List(Arc::new(new_list)))
            }
            (Self::Map(a), Self::Map(b)) => {
                let mut map = match Arc::try_unwrap(a) {
                    Ok(m) => m,
                    Err(arc) => (*arc).clone(),
                };
                match Arc::try_unwrap(b) {
                    Ok(b_owned) => map.extend(b_owned),
                    Err(arc) => {
                        for (k, v) in arc.iter() {
                            map.insert(k.clone(), v.clone());
                        }
                    }
                }
                Ok(Self::Map(Arc::new(map)))
            }
            (Self::String(a), Self::String(b)) => Ok(Self::String(concat_str(&a, &b))),
            (Self::String(s), Self::Int(i)) => Ok(Self::String(ArcStr::from(format!("{s}{i}")))),
            (Self::String(s), Self::Float(f)) => {
                Ok(Self::String(ArcStr::from(format!("{s}{f:.6}"))))
            }
            (Self::String(s), Self::Bool(b)) => Ok(Self::String(ArcStr::from(format!("{s}{b}")))),

            (Self::Int(i), Self::String(s)) => Ok(Self::String(ArcStr::from(format!("{i}{s}")))),
            (Self::Float(f), Self::String(s)) => {
                Ok(Self::String(ArcStr::from(format!("{f:.6}{s}"))))
            }
            (Self::Bool(b), Self::String(s)) => Ok(Self::String(ArcStr::from(format!("{b}{s}")))),

            (Self::Map(_), _) | (_, Self::Map(_)) => {
                Err("Cannot merge a map with a non-map value".to_string())
            }
            // Duration + Duration: decompose both, add components
            (Self::Duration(a), Self::Duration(b)) => {
                let (ya, ma, sa) = decompose_duration(a)?;
                let (yb, mb, sb) = decompose_duration(b)?;
                let total_months = i64::from(ya + yb) * 12 + i64::from(ma + mb);
                let years = total_months / 12;
                let months = total_months % 12;
                let ts = construct_duration_secs(years, months, 0, 0, 0, 0, sa + sb)?;
                Ok(Self::Duration(ts))
            }
            // Date/Datetime/Time + Duration and Duration + Date/Datetime/Time
            (Self::Date(d), Self::Duration(dur)) | (Self::Duration(dur), Self::Date(d)) => {
                Ok(Self::Date(add_duration_to_timestamp(d, dur)?))
            }
            (Self::Datetime(d), Self::Duration(dur)) | (Self::Duration(dur), Self::Datetime(d)) => {
                Ok(Self::Datetime(add_duration_to_timestamp(d, dur)?))
            }
            // A time has no date: keep only the time of day. Every duration
            // encoding is whole days (years/months/days) plus a clock offset,
            // so the time of day of `t + dur` is the openCypher result.
            (Self::Time(t), Self::Duration(dur)) | (Self::Duration(dur), Self::Time(t)) => Ok(
                Self::Time((t.rem_euclid(86400) + dur.rem_euclid(86400)).rem_euclid(86400)),
            ),
            (a, b) => Err(format!(
                "Unexpected types for add operator ({}, {})",
                a.name(),
                b.name()
            )),
        }
    }
}

impl Sub for Value {
    type Output = Result<Self, String>;

    fn sub(
        self,
        rhs: Self,
    ) -> Self::Output {
        match (self, rhs) {
            (Self::Null, _) | (_, Self::Null) => Ok(Self::Null),
            (Self::Int(a), Self::Int(b)) => Ok(Self::Int(a.wrapping_sub(b))),
            (Self::Float(a), Self::Float(b)) => Ok(Self::Float(a - b)),
            (Self::Float(a), Self::Int(b)) => Ok(Self::Float(a - b as f64)),
            (Self::Int(a), Self::Float(b)) => Ok(Self::Float(a as f64 - b)),
            // Duration - Duration
            (Self::Duration(a), Self::Duration(b)) => {
                let (ya, ma, sa) = decompose_duration(a)?;
                let (yb, mb, sb) = decompose_duration(b)?;
                let total_months = i64::from(ya - yb) * 12 + i64::from(ma - mb);
                let years = total_months / 12;
                let months = total_months % 12;
                let ts = construct_duration_secs(years, months, 0, 0, 0, 0, sa - sb)?;
                Ok(Self::Duration(ts))
            }
            // Date/Datetime/Time - Duration
            (Self::Date(d), Self::Duration(dur)) => {
                Ok(Self::Date(sub_duration_from_timestamp(d, dur)?))
            }
            (Self::Datetime(d), Self::Duration(dur)) => {
                Ok(Self::Datetime(sub_duration_from_timestamp(d, dur)?))
            }
            (Self::Time(t), Self::Duration(dur)) => Ok(Self::Time(
                (t.rem_euclid(86400) - dur.rem_euclid(86400)).rem_euclid(86400),
            )),
            // Duration - Date/Datetime/Time is not allowed
            (Self::Duration(_), Self::Date(_) | Self::Datetime(_) | Self::Time(_)) => {
                Err("Type mismatch: cannot subtract a temporal value from a duration".to_string())
            }
            (a, b) => Err(format!(
                "Unexpected types for sub operator ({}, {})",
                a.name(),
                b.name()
            )),
        }
    }
}

impl Mul for Value {
    type Output = Result<Self, String>;

    fn mul(
        self,
        rhs: Self,
    ) -> Self::Output {
        match (self, rhs) {
            (Self::Null, _) | (_, Self::Null) => Ok(Self::Null),
            (Self::Int(a), Self::Int(b)) => Ok(Self::Int(a.wrapping_mul(b))),
            (Self::Float(a), Self::Float(b)) => Ok(Self::Float(a * b)),
            (Self::Float(a), Self::Int(b)) => Ok(Self::Float(a * b as f64)),
            (Self::Int(a), Self::Float(b)) => Ok(Self::Float(a as f64 * b)),
            (a, Self::Int(_) | Self::Float(_)) => Err(format!(
                "Type mismatch: expected Integer, Float, or Null but was {}",
                a.name(),
            )),
            (Self::Int(_) | Self::Float(_), b) => Err(format!(
                "Type mismatch: expected Integer, Float, or Null but was {}",
                b.name(),
            )),
            (a, _) => Err(format!(
                "Type mismatch: expected Integer, Float, or Null but was {}",
                a.name(),
            )),
        }
    }
}

impl Div for Value {
    type Output = Result<Self, String>;

    fn div(
        self,
        rhs: Self,
    ) -> Self::Output {
        match (self, rhs) {
            (Self::Null, _) | (_, Self::Null) => Ok(Self::Null),
            (Self::Int(a), Self::Int(b)) => {
                if b == 0 {
                    Err(String::from("Division by zero"))
                } else {
                    a.checked_div(b)
                        .map(Self::Int)
                        .ok_or_else(|| String::from("ArgumentError: integer overflow in division"))
                }
            }
            (Self::Float(a), Self::Float(b)) => Ok(Self::Float(a / b)),
            (Self::Float(a), Self::Int(b)) => Ok(Self::Float(a / b as f64)),
            (Self::Int(a), Self::Float(b)) => Ok(Self::Float(a as f64 / b)),
            (a, b) => Err(format!(
                "Type mismatch: expected Integer, Float, or Null but was ({}, {})",
                a.name(),
                b.name()
            )),
        }
    }
}

impl Rem for Value {
    type Output = Result<Self, String>;

    fn rem(
        self,
        rhs: Self,
    ) -> Self::Output {
        match (self, rhs) {
            (Self::Null, _) | (_, Self::Null) => Ok(Self::Null),
            (Self::Int(a), Self::Int(b)) => {
                if b == 0 {
                    Err(String::from("Division by zero"))
                } else {
                    Ok(Self::Int(a.wrapping_rem(b)))
                }
            }
            (Self::Float(a), Self::Float(b)) => Ok(Self::Float(a % b)),
            (Self::Float(a), Self::Int(b)) => Ok(Self::Float(a % b as f64)),
            (Self::Int(a), Self::Float(b)) => Ok(Self::Float(a as f64 % b)),
            (a, b) => Err(format!(
                "Type mismatch: expected Integer, Float, or Null but was ({}, {})",
                a.name(),
                b.name()
            )),
        }
    }
}

trait OrderedEnum {
    fn order(&self) -> u32;
}

impl OrderedEnum for Value {
    fn order(&self) -> u32 {
        match self {
            Self::Null => 1 << 15,
            Self::Bool(_) => 1 << 12,
            Self::Int(_) => 1 << 13,
            Self::Float(_) => 1 << 14,
            Self::String(_) => 1 << 11,
            Self::List(_) => 1 << 3,
            Self::Map(_) => 1 << 0,
            Self::Node(_) => 1 << 1,
            Self::Relationship(_) => 1 << 2,
            Self::Path(_) => 1 << 4,
            Self::Point(_) => 1 << 5,
            Self::Datetime(_) => 1 << 6,
            Self::Date(_) => 1 << 7,
            Self::Time(_) => 1 << 8,
            Self::Duration(_) => 1 << 10,
            Self::VecF32(_) => 1 << 18,
        }
    }
}

#[derive(Debug, PartialEq, Eq)]
pub enum DisjointOrNull {
    Disjoint,
    ComparedNull,
    NaN,
    None,
}

pub trait CompareValue {
    fn compare_value(
        &self,
        other: &Self,
    ) -> (Ordering, DisjointOrNull);
}

impl PartialEq for Value {
    fn eq(
        &self,
        other: &Self,
    ) -> bool {
        self.compare_value(other).0 == Ordering::Equal
    }
}

impl CompareValue for Value {
    fn compare_value(
        &self,
        b: &Self,
    ) -> (Ordering, DisjointOrNull) {
        match (self, b) {
            (Self::Bool(a), Self::Bool(b)) => (a.cmp(b), DisjointOrNull::None),
            (Self::Float(a), Self::Float(b)) => compare_floats(*a, *b),
            (Self::String(a), Self::String(b)) => (a.cmp(b), DisjointOrNull::None),
            (Self::List(a), Self::List(b)) | (Self::Path(a), Self::Path(b)) => {
                Self::compare_list(a, b)
            }
            (Self::Map(a), Self::Map(b)) => Self::compare_map(a, b),
            // Vector equality is element-wise: vecf32([1.0,2.0]) equals
            // vecf32([1.0,2.0]). Without this arm the fallthrough compared
            // only the type order, so `=` and `<>` were both always false
            // for vectors and MERGE on a vector property duplicated on
            // every execution (#2604).
            (Self::VecF32(a), Self::VecF32(b)) => (compare_vecf32(a, b), DisjointOrNull::None),
            (Self::Node(a), Self::Node(b)) => (a.cmp(b), DisjointOrNull::None),
            (Self::Relationship(rel_a), Self::Relationship(rel_b)) => {
                (rel_a.cmp(rel_b), DisjointOrNull::None)
            }
            (Self::Point(a), Self::Point(b)) => match a.longitude.partial_cmp(&b.longitude) {
                Some(Ordering::Equal) => a
                    .latitude
                    .partial_cmp(&b.latitude)
                    .map_or((Ordering::Less, DisjointOrNull::NaN), |ord| {
                        (ord, DisjointOrNull::None)
                    }),
                Some(ord) => (ord, DisjointOrNull::None),
                None => (Ordering::Less, DisjointOrNull::NaN),
            },
            (Self::Int(a), Self::Int(b))
            | (Self::Datetime(a), Self::Datetime(b))
            | (Self::Date(a), Self::Date(b))
            | (Self::Time(a), Self::Time(b))
            | (Self::Duration(a), Self::Duration(b)) => (a.cmp(b), DisjointOrNull::None),
            // the inputs have different type - compare them if they
            // are both numerics of differing types
            (Self::Int(i), Self::Float(f)) => compare_floats(*i as f64, *f),
            (Self::Float(f), Self::Int(i)) => compare_floats(*f, *i as f64),
            (Self::Null, _) | (_, Self::Null) => {
                (self.order().cmp(&b.order()), DisjointOrNull::ComparedNull)
            }
            _ => (self.order().cmp(&b.order()), DisjointOrNull::Disjoint),
        }
    }
}

pub trait ValueTypeOf {
    fn value_of_type(
        &self,
        arg_type: &Type,
    ) -> Option<(Type, Type)>;
}

impl ValueTypeOf for Value {
    fn value_of_type(
        &self,
        arg_type: &Type,
    ) -> Option<(Type, Type)> {
        match (self, arg_type) {
            // `List(Any)` accepts every element, so skip the walk: it made
            // each `size(list)` / `head(list)` call O(len) and any per-row
            // use of a large list variable quadratic.
            (Self::List(_), Type::List(ty)) if matches!(**ty, Type::Any) => None,
            (Self::List(vs), Type::List(ty)) => {
                for v in vs.iter() {
                    if let Some(res) = v.value_of_type(ty) {
                        return Some(res);
                    }
                }
                None
            }
            (Self::Null, Type::Null)
            | (Self::Bool(_), Type::Bool)
            | (Self::Int(_), Type::Int)
            | (Self::Float(_), Type::Float)
            | (Self::String(_), Type::String)
            | (Self::Point(_), Type::Point)
            | (Self::VecF32(_), Type::VecF32)
            | (Self::Map(_), Type::Map)
            | (Self::Node(_), Type::Node)
            | (Self::Relationship(_), Type::Relationship)
            | (Self::Path(_), Type::Path)
            | (Self::Datetime(_), Type::Datetime)
            | (Self::Date(_), Type::Date)
            | (Self::Time(_), Type::Time)
            | (Self::Duration(_), Type::Duration)
            | (_, Type::Any) => None,
            (v, Type::Optional(ty)) => v.value_of_type(ty),
            (v, Type::Union(tys)) => {
                for ty in tys {
                    v.value_of_type(ty)?;
                }
                Some((v.get_type(), Type::Union(tys.clone())))
            }
            (v, e) => Some((v.get_type(), e.clone())),
        }
    }
}

pub trait ValueGetType {
    fn get_type(&self) -> Type;
}

impl ValueGetType for Value {
    fn get_type(&self) -> Type {
        match self {
            Self::Null => Type::Null,
            Self::Bool(_) => Type::Bool,
            Self::Int(_) => Type::Int,
            Self::Float(_) => Type::Float,
            Self::String(_) => Type::String,
            Self::List(_) => Type::List(Box::new(Type::Any)),
            Self::Map(_) => Type::Map,
            Self::Node(_) => Type::Node,
            Self::Relationship(_) => Type::Relationship,
            Self::Path(_) => Type::Path,
            Self::VecF32(_) => Type::VecF32,
            Self::Point(_) => Type::Point,
            Self::Datetime(_) => Type::Datetime,
            Self::Date(_) => Type::Date,
            Self::Time(_) => Type::Time,
            Self::Duration(_) => Type::Duration,
        }
    }
}

impl Value {
    /// The type's name as C spells it (`SIType_ToString`): what `typeOf()`
    /// returns and what every "Type mismatch: … but was <name>" error prints.
    #[must_use]
    pub const fn name(&self) -> &'static str {
        match self {
            Self::Null => "Null",
            Self::Bool(_) => "Boolean",
            Self::Int(_) => "Integer",
            Self::Float(_) => "Float",
            Self::String(_) => "String",
            Self::List(_) => "List",
            Self::Map(_) => "Map",
            Self::Node(_) => "Node",
            Self::Relationship(..) => "Edge",
            Self::Path(_) => "Path",
            Self::VecF32(_) => "Vectorf32",
            Self::Point(_) => "Point",
            Self::Datetime(_) => "Datetime",
            Self::Date(_) => "Date",
            Self::Time(_) => "Time",
            Self::Duration(_) => "Duration",
        }
    }

    /// Convert Value to JSON string representation
    pub fn to_json_string(
        &self,
        runtime: &Runtime<'_>,
    ) -> String {
        struct JsonWrapper<'a, 'b> {
            value: &'a Value,
            runtime: &'a Runtime<'b>,
        }

        impl fmt::Display for JsonWrapper<'_, '_> {
            fn fmt(
                &self,
                f: &mut fmt::Formatter<'_>,
            ) -> fmt::Result {
                self.value.fmt_json(f, self.runtime)
            }
        }

        JsonWrapper {
            value: self,
            runtime,
        }
        .to_string()
    }

    fn compare_list<T: CompareValue>(
        a: &[T],
        b: &[T],
    ) -> (Ordering, DisjointOrNull) {
        let len_a = a.len();
        let len_b = b.len();
        if len_a == 0 && len_b == 0 {
            return (Ordering::Equal, DisjointOrNull::None);
        }
        let min_len = len_a.min(len_b);

        let mut first_not_equal = Ordering::Equal;
        let mut null_counter: usize = 0;
        let mut not_equal_counter: usize = 0;
        // members whose comparison was inconclusive for a reason other than
        // NULL: incomparable types (`Disjoint`) or NaN
        let mut inconclusive_counter: usize = 0;

        for (a_value, b_value) in a.iter().zip(b) {
            let (compare_result, disjoint_or_null) = a_value.compare_value(b_value);
            if disjoint_or_null != DisjointOrNull::None {
                if disjoint_or_null == DisjointOrNull::ComparedNull {
                    null_counter += 1;
                } else {
                    inconclusive_counter += 1;
                }
                not_equal_counter += 1;
                if first_not_equal == Ordering::Equal {
                    first_not_equal = compare_result;
                }
            } else if compare_result != Ordering::Equal {
                not_equal_counter += 1;
                if first_not_equal == Ordering::Equal {
                    first_not_equal = compare_result;
                }
            }
        }

        // if all the elements in the shared range yielded false comparisons.
        // `first_not_equal` still being `Equal` means no member actually
        // decided the order — every comparison was inconclusive — so there is
        // no conclusive verdict to report, and saying `None` here would claim
        // the lists are equal.
        if not_equal_counter == min_len
            && null_counter < not_equal_counter
            && first_not_equal != Ordering::Equal
        {
            return (first_not_equal, DisjointOrNull::None);
        }

        // if there was a null comparison on non-disjoint arrays
        if null_counter > 0 && len_a == len_b {
            return (first_not_equal, DisjointOrNull::ComparedNull);
        }

        // a member compared inconclusively and no other member decided the
        // order, so the list comparison is inconclusive too. Two maps reach
        // this: `compare_map` answers `(Equal, Disjoint)` when their values
        // have incomparable types, so `[{a: 1}] = [{a: 'x'}]` is false here
        // and would be true without this check. Lists of unequal length keep
        // their old answer: length alone still decides them.
        if inconclusive_counter > 0 && first_not_equal == Ordering::Equal && len_a == len_b {
            return (Ordering::Equal, DisjointOrNull::Disjoint);
        }

        // if there was a difference in some member, without any null compare
        if first_not_equal != Ordering::Equal {
            return (first_not_equal, DisjointOrNull::None);
        }

        (len_a.cmp(&len_b), DisjointOrNull::None)
    }

    fn compare_map(
        a: &OrderMap<ArcStr, Self>,
        b: &OrderMap<ArcStr, Self>,
    ) -> (Ordering, DisjointOrNull) {
        let a_key_count = a.len();
        let b_key_count = b.len();
        if a_key_count != b_key_count {
            return (a_key_count.cmp(&b_key_count), DisjointOrNull::None);
        }

        // sort keys
        let mut a_keys: Vec<&ArcStr> = a.keys().collect();
        a_keys.sort();
        let mut b_keys: Vec<&ArcStr> = b.keys().collect();
        b_keys.sort();

        // iterate over keys count
        for (a_key, b_key) in a_keys.iter().zip(b_keys) {
            if *a_key != b_key {
                return ((*a_key).cmp(b_key), DisjointOrNull::None);
            }
        }

        // iterate over values
        for key in a_keys {
            let a_value = &a[key];
            let b_value = &b[key];
            let (compare_result, disjoint_or_null) = a_value.compare_value(b_value);
            if disjoint_or_null == DisjointOrNull::ComparedNull
                || disjoint_or_null == DisjointOrNull::Disjoint
            {
                return (Ordering::Equal, disjoint_or_null);
            } else if compare_result != Ordering::Equal {
                return (compare_result, disjoint_or_null);
            }
        }
        (Ordering::Equal, DisjointOrNull::None)
    }

    /// The total order `ORDER BY` and `list.sort` sort by.
    ///
    /// [`CompareValue::compare_value`] answers the three-valued `=`/`<`
    /// question, and its ordering half is not a total order: NaN is `Less`
    /// than every number in both directions, `Int` against `Float` rounds the
    /// integer to `f64` (so `2^53 = 2^53.0 = 2^53+1` while `2^53 < 2^53+1`),
    /// and maps stop at the first null/disjoint value. `slice::sort_by` panics
    /// on such a comparator, so sorting uses this order instead:
    ///
    /// - values of different types order by type, except that `Int` and
    ///   `Float` are one numeric type ordered by exact value (no rounding);
    /// - NaN sorts above every number and equal to itself;
    /// - lists and paths are lexicographic, then shorter first;
    /// - maps order by key count, then sorted keys, then values in key order.
    #[must_use]
    pub fn sort_cmp(
        &self,
        other: &Self,
    ) -> Ordering {
        match (self, other) {
            (Self::Bool(a), Self::Bool(b)) => a.cmp(b),
            (Self::Int(a), Self::Int(b))
            | (Self::Datetime(a), Self::Datetime(b))
            | (Self::Date(a), Self::Date(b))
            | (Self::Time(a), Self::Time(b))
            | (Self::Duration(a), Self::Duration(b)) => a.cmp(b),
            (Self::Float(a), Self::Float(b)) => sort_cmp_f64(*a, *b),
            (Self::Int(i), Self::Float(f)) => sort_cmp_int_float(*i, *f),
            (Self::Float(f), Self::Int(i)) => sort_cmp_int_float(*i, *f).reverse(),
            (Self::String(a), Self::String(b)) => a.cmp(b),
            // The same allocation equals itself. Walking it could take for ever:
            // a list can hold one list twice, at every level.
            (Self::List(a), Self::List(b)) | (Self::Path(a), Self::Path(b))
                if Arc::ptr_eq(a, b) =>
            {
                Ordering::Equal
            }
            (Self::Map(a), Self::Map(b)) if Arc::ptr_eq(a, b) => Ordering::Equal,
            (Self::List(a), Self::List(b)) | (Self::Path(a), Self::Path(b)) => a
                .iter()
                .zip(b.iter())
                .map(|(x, y)| x.sort_cmp(y))
                .find(|o| o.is_ne())
                .unwrap_or_else(|| a.len().cmp(&b.len())),
            (Self::Map(a), Self::Map(b)) => Self::sort_cmp_map(a, b),
            (Self::VecF32(a), Self::VecF32(b)) => a.len().cmp(&b.len()).then_with(|| {
                a.iter()
                    .zip(b.iter())
                    .map(|(x, y)| sort_cmp_f32(*x, *y))
                    .find(|o| o.is_ne())
                    .unwrap_or(Ordering::Equal)
            }),
            (Self::Node(a), Self::Node(b)) => a.cmp(b),
            (Self::Relationship(a), Self::Relationship(b)) => a.cmp(b),
            (Self::Point(a), Self::Point(b)) => sort_cmp_f32(a.longitude, b.longitude)
                .then_with(|| sort_cmp_f32(a.latitude, b.latitude)),
            _ => self.order().cmp(&other.order()),
        }
    }

    fn sort_cmp_map(
        a: &OrderMap<ArcStr, Self>,
        b: &OrderMap<ArcStr, Self>,
    ) -> Ordering {
        a.len().cmp(&b.len()).then_with(|| {
            let mut a_keys: Vec<&ArcStr> = a.keys().collect();
            a_keys.sort();
            let mut b_keys: Vec<&ArcStr> = b.keys().collect();
            b_keys.sort();
            a_keys.cmp(&b_keys).then_with(|| {
                a_keys
                    .iter()
                    .map(|key| a[*key].sort_cmp(&b[*key]))
                    .find(|o| o.is_ne())
                    .unwrap_or(Ordering::Equal)
            })
        })
    }

    /// True when Cypher `=` involving this value can never be TRUE — not even
    /// against an identical copy of itself.
    ///
    /// `=` is three-valued, and [`Self::compare_value`] reports that faithfully
    /// in its [`DisjointOrNull`] flag: `[1, null]` against `[1, null]` is
    /// `(Ordering::Equal, ComparedNull)`, meaning *"equal as far as the
    /// non-NULL elements go, but the answer is UNKNOWN"*. Such a value carries
    /// its own verdict — an inconclusive comparison comes from its contents,
    /// and nothing it is compared against can clear that — so comparing it with
    /// itself decides the question for every possible partner. `ExprEval` maps
    /// the same flags to `Value::Null` when it evaluates `=`, so a caller that
    /// honours this predicate agrees with the `=` operator by construction.
    ///
    /// **Not for grouping.** `DISTINCT`, aggregation keys and `UNION` compare
    /// under grouping semantics, where NULL *does* equal NULL: `UNWIND [null,
    /// null] AS x RETURN DISTINCT x` is one row, while `null = null` is NULL.
    /// This predicate answers the `=` question only. Its caller today is the
    /// `Value Hash Join` operator, which uses it to keep a key that can never
    /// join out of its hash table.
    #[must_use]
    pub fn is_never_equal(&self) -> bool {
        // The exact test is a self-comparison, but it is not free on the shapes
        // that need it least -- `compare_map` allocates and sorts both key
        // lists on every call -- so a cheap walk gates it.
        self.may_fail_self_match()
            && !matches!(
                self.compare_value(self),
                (Ordering::Equal, DisjointOrNull::None)
            )
    }

    /// Cheap conservative pre-filter for [`Self::is_never_equal`]: `false` only
    /// for values that are *certain* to compare equal to themselves.
    ///
    /// A hint, not the decision — the exact comparison it gates is what
    /// decides — so being wrong either way is safe: a false positive merely
    /// pays for that comparison, and a false negative only reports `false` from
    /// `is_never_equal` for a value that can never be equal, which is the
    /// conservative answer every caller must already handle. Variants are
    /// therefore listed only where `compare_value` is *known* to give a
    /// conclusive self-comparison; everything else answers `true` and gets
    /// compared properly, which is also what stops a newly added variant from
    /// silently slipping past.
    fn may_fail_self_match(&self) -> bool {
        match self {
            // Self-comparison of these is `(Equal, None)` by construction.
            Self::Bool(_)
            | Self::Int(_)
            | Self::String(_)
            | Self::Node(_)
            | Self::Relationship(_)
            | Self::Datetime(_)
            | Self::Date(_)
            | Self::Time(_)
            | Self::Duration(_) => false,
            // NaN never compares equal, not even to itself -- also as a
            // vector element (`compare_vecf32`).
            Self::Float(f) => f.is_nan(),
            Self::VecF32(v) => v.iter().any(|f| f.is_nan()),
            // A container is unmatchable exactly when one of its members is.
            Self::List(items) | Self::Path(items) => items.iter().any(Self::may_fail_self_match),
            Self::Map(entries) => entries.values().any(Self::may_fail_self_match),
            // Null (`ComparedNull`), Point (NaN coordinates) -- and any future
            // variant.
            _ => true,
        }
    }
}

impl DisplayJson for Value {
    fn fmt_json(
        &self,
        f: &mut fmt::Formatter<'_>,
        runtime: &Runtime<'_>,
    ) -> fmt::Result {
        match self {
            Self::Null => write!(f, "null"),
            Self::Bool(b) => write!(f, "{b}"),
            Self::Int(i) => write!(f, "{i}"),
            Self::Float(fl) => {
                if fl.is_nan() || fl.is_infinite() {
                    write!(f, "null")
                } else {
                    write!(f, "{fl}")
                }
            }
            Self::String(s) => write_json_string(f, s),
            Self::List(list) => {
                write!(f, "[")?;
                for (i, v) in list.iter().enumerate() {
                    if i > 0 {
                        write!(f, ",")?;
                    }
                    v.fmt_json(f, runtime)?;
                }
                write!(f, "]")
            }
            Self::Map(map) => {
                write!(f, "{{")?;
                for (i, (k, v)) in map.iter().enumerate() {
                    if i > 0 {
                        write!(f, ",")?;
                    }
                    write_json_string(f, k)?;
                    write!(f, ":")?;
                    v.fmt_json(f, runtime)?;
                }
                write!(f, "}}")
            }
            Self::Node(id) => write_node_json(f, runtime, *id, true),
            Self::Relationship(rel) => {
                let rel_id_u64 = u64::from(*rel);
                let properties = runtime.get_relationship_attrs(*rel);
                let type_name = runtime.get_relationship_type(*rel).unwrap_or_default();

                write!(
                    f,
                    r#"{{"type":"relationship","id":{rel_id_u64},"relationship":"#
                )?;
                write_json_string(f, &type_name)?;
                write!(f, r#","properties":{{"#)?;

                for (i, (k, v)) in properties.iter().enumerate() {
                    if i > 0 {
                        write!(f, ",")?;
                    }
                    write_json_string(f, k)?;
                    write!(f, ":")?;
                    v.fmt_json(f, runtime)?;
                }

                write!(f, r#"}},"start":"#)?;
                let (src, dst) = runtime.get_relationship_endpoints(*rel);
                write_node_json(f, runtime, src, false)?;
                write!(f, r#","end":"#)?;
                write_node_json(f, runtime, dst, false)?;
                write!(f, "}}")
            }
            Self::Path(values) => {
                write!(f, "[")?;
                for (i, v) in values.iter().enumerate() {
                    if i > 0 {
                        write!(f, ",")?;
                    }
                    v.fmt_json(f, runtime)?;
                }
                write!(f, "]")
            }
            Self::VecF32(vec) => {
                write!(f, "[")?;
                for (i, fl) in vec.iter().enumerate() {
                    if i > 0 {
                        write!(f, ",")?;
                    }
                    if fl.is_nan() || fl.is_infinite() {
                        write!(f, "null")?;
                    } else {
                        write!(f, "{fl}")?;
                    }
                }
                write!(f, "]")
            }
            Self::Point(point) => {
                write!(f, r#"{{"crs":"wgs-84","latitude":"#)?;
                write!(f, "{:.6}", f64::from(point.latitude))?;
                write!(f, r#","longitude":"#)?;
                write!(f, "{:.6}", f64::from(point.longitude))?;
                write!(f, r#","height": null}}"#)
            }
            Self::Datetime(ts) => {
                let formatted = Self::format_datetime(*ts);
                write_json_string(f, &formatted)
            }
            Self::Date(ts) => {
                let formatted = Self::format_date(*ts);
                write_json_string(f, &formatted)
            }
            Self::Time(ts) => {
                let formatted = Self::format_time(*ts);
                write_json_string(f, &formatted)
            }
            Self::Duration(dur) => {
                let formatted = Self::format_duration(*dur);
                write_json_string(f, &formatted)
            }
        }
    }
}

/// Write a string in JSON format with proper escaping
fn write_json_string(
    f: &mut fmt::Formatter<'_>,
    s: &str,
) -> fmt::Result {
    write!(f, "\"")?;
    for chunk in escape_str(s) {
        write!(f, "{chunk}")?;
    }
    write!(f, "\"")
}

/// Write a node in JSON format with or without the "type" field
fn write_node_json(
    f: &mut fmt::Formatter<'_>,
    runtime: &Runtime,
    id: NodeId,
    include_type: bool,
) -> fmt::Result {
    let node_id = u64::from(id);
    let labels = runtime.get_node_labels(id);
    let properties = runtime.get_node_attrs(id);

    write!(f, "{{")?;

    if include_type {
        write!(f, r#""type":"node","#)?;
    }

    write!(f, r#""id":{node_id},"labels":["#)?;

    for (i, label) in labels.iter().enumerate() {
        if i > 0 {
            write!(f, ",")?;
        }
        write_json_string(f, label)?;
    }

    write!(f, r#"],"properties":{{"#)?;

    for (i, (k, v)) in properties.iter().enumerate() {
        if i > 0 {
            write!(f, ",")?;
        }
        write_json_string(f, k)?;
        write!(f, ":")?;
        v.fmt_json(f, runtime)?;
    }

    write!(f, "}}}}")
}

pub trait Contains {
    fn contains(
        &self,
        value: Value,
    ) -> Value;
}

impl Contains for ThinVec<Value> {
    fn contains(
        &self,
        value: Value,
    ) -> Value {
        let mut is_null = false;
        for item in self {
            let (res, dis) = value.compare_value(item);
            is_null = is_null || dis == DisjointOrNull::ComparedNull;
            if res == Ordering::Equal {
                return if dis == DisjointOrNull::ComparedNull {
                    Value::Null
                } else {
                    Value::Bool(true)
                };
            }
        }
        if is_null {
            Value::Null
        } else {
            Value::Bool(false)
        }
    }
}

impl PartialOrd for Value {
    fn partial_cmp(
        &self,
        other: &Self,
    ) -> Option<Ordering> {
        let (ordering, disjoint_or_null) = self.compare_value(other);
        if disjoint_or_null == DisjointOrNull::ComparedNull {
            None
        } else {
            Some(ordering)
        }
    }
}

fn compare_floats(
    a: f64,
    b: f64,
) -> (Ordering, DisjointOrNull) {
    match a.partial_cmp(&b) {
        Some(Ordering::Equal) => (Ordering::Equal, DisjointOrNull::None),
        Some(Ordering::Less) => (Ordering::Less, DisjointOrNull::None),
        Some(Ordering::Greater) => (Ordering::Greater, DisjointOrNull::None),
        None => (Ordering::Less, DisjointOrNull::NaN),
    }
}

/// Total order on `f64` for sorting: IEEE order for numbers (`-0.0` equals
/// `0.0`), with NaN above every number and equal to itself.
#[inline]
#[must_use]
pub fn sort_cmp_f64(
    a: f64,
    b: f64,
) -> Ordering {
    a.partial_cmp(&b)
        .unwrap_or_else(|| a.is_nan().cmp(&b.is_nan()))
}

/// [`sort_cmp_f64`] for `f32` (points and vectors), except that `-0.0` sorts
/// before `0.0`: C groups vectors and points by their component bits, so
/// signed zeros are different keys there, while every NaN is one key.
#[inline]
fn sort_cmp_f32(
    a: f32,
    b: f32,
) -> Ordering {
    match a.partial_cmp(&b) {
        Some(Ordering::Equal) => b.is_sign_negative().cmp(&a.is_sign_negative()),
        Some(ordering) => ordering,
        None => a.is_nan().cmp(&b.is_nan()),
    }
}

/// The bits [`Value::hash`] uses for an `f32` component: one value for every
/// NaN, as [`sort_cmp_f32`] treats them as equal.
#[inline]
const fn f32_hash_bits(f: f32) -> u32 {
    if f.is_nan() {
        f32::NAN.to_bits()
    } else {
        f.to_bits()
    }
}

/// Compares an integer with a float by exact value, without rounding the
/// integer to `f64` (above 2^53 `i as f64` merges neighbouring integers). NaN
/// sorts above every integer, as in [`sort_cmp_f64`].
#[inline]
fn sort_cmp_int_float(
    i: i64,
    f: f64,
) -> Ordering {
    // 2^63 is exactly representable; every f64 in [-2^63, 2^63) truncates to
    // an i64 without overflow.
    const TWO_POW_63: f64 = 9_223_372_036_854_775_808.0;
    if f.is_nan() || f >= TWO_POW_63 {
        return Ordering::Less;
    }
    if f < -TWO_POW_63 {
        return Ordering::Greater;
    }
    let whole = f.trunc();
    // `whole` is integral and in range, so the cast is exact, and so is the
    // fractional part `f - whole`.
    i.cmp(&(whole as i64)).then_with(|| {
        let frac = f - whole;
        if frac > 0.0 {
            Ordering::Less
        } else if frac < 0.0 {
            Ordering::Greater
        } else {
            Ordering::Equal
        }
    })
}

/// Orders two vectors the way C's `SIVector_Compare` does: dimension first,
/// then the first element where `x != y` decides by `x > y`. So a NaN element
/// never compares equal (not even to NaN) and orders `Less` in both
/// directions.
#[allow(
    clippy::needless_bitwise_bool,
    reason = "`|`, not `||`: the block compare must stay branch-free to vectorize"
)]
fn compare_vecf32(
    a: &[f32],
    b: &[f32],
) -> Ordering {
    fn first_difference(
        a: &[f32],
        b: &[f32],
    ) -> Ordering {
        a.iter()
            .zip(b)
            .find(|(x, y)| x != y)
            .map_or(Ordering::Equal, |(x, y)| {
                if x > y {
                    Ordering::Greater
                } else {
                    Ordering::Less
                }
            })
    }

    a.len().cmp(&b.len()).then_with(|| {
        // An early-exit loop does not vectorise, so scan fixed-size blocks
        // with a branch-free `!=` reduction (NEON / SSE / AVX) and rescan
        // element by element only the block that holds the difference.
        let (blocks_a, rest_a) = a.as_chunks::<16>();
        let (blocks_b, rest_b) = b.as_chunks::<16>();
        for (x, y) in blocks_a.iter().zip(blocks_b) {
            if x.iter().zip(y).fold(false, |diff, (p, q)| diff | (p != q)) {
                return first_difference(x, y);
            }
        }
        first_difference(rest_a, rest_b)
    })
}

#[derive(Default, Debug)]
pub struct ValuesDeduper {
    seen: RefCell<rustc_hash::FxHashSet<u64>>,
}

impl ValuesDeduper {
    #[must_use]
    pub fn with_capacity(capacity: usize) -> Self {
        Self {
            seen: RefCell::new(rustc_hash::FxHashSet::with_capacity_and_hasher(
                capacity,
                rustc_hash::FxBuildHasher,
            )),
        }
    }

    #[must_use]
    pub fn is_seen(
        &self,
        values: &[Value],
    ) -> bool {
        let mut hasher = rustc_hash::FxHasher::default();
        values.hash(&mut hasher);
        let hash = hasher.finish();
        self.check_and_insert_hash(hash)
    }

    #[must_use]
    pub fn has_hash(
        &self,
        hash: u64,
    ) -> bool {
        self.check_and_insert_hash(hash)
    }

    fn check_and_insert_hash(
        &self,
        hash: u64,
    ) -> bool {
        // `insert` returns true if the value was newly inserted, so a single
        // lookup tells us both whether the hash was already present and adds
        // it when new — avoiding the extra `contains` probe.
        !self.seen.borrow_mut().insert(hash)
    }
}

impl Encode<19> for Value {
    fn encode(
        &self,
        w: &mut dyn Writer,
    ) {
        match self {
            Self::Bool(b) => {
                w.write_unsigned(si_type::T_BOOL);
                w.write_signed(i64::from(*b));
            }
            Self::Int(i) => {
                w.write_unsigned(si_type::T_INT64);
                w.write_signed(*i);
            }
            Self::Float(f) => {
                w.write_unsigned(si_type::T_DOUBLE);
                w.write_double(*f);
            }
            Self::String(s) => {
                let tag = if crate::runtime::string_pool::global().is_interned(s) {
                    si_type::T_INTERN | si_type::T_STRING
                } else {
                    si_type::T_STRING
                };
                w.write_unsigned(tag);
                let bytes: Vec<u8> = s
                    .as_bytes()
                    .iter()
                    .copied()
                    .chain(std::iter::once(0))
                    .collect();
                w.write_buffer(&bytes);
            }
            Self::List(list) => {
                w.write_unsigned(si_type::T_ARRAY);
                w.write_unsigned(list.len() as u64);
                for item in list.iter() {
                    crate::graph::graphblas::serialization::Encode::encode(item, w);
                }
            }
            Self::Point(p) => {
                w.write_unsigned(si_type::T_POINT);
                w.write_double(f64::from(p.latitude));
                w.write_double(f64::from(p.longitude));
            }
            Self::VecF32(v) => {
                w.write_unsigned(si_type::T_VECTOR_F32);
                let dim = v.len() as u32;
                let mut buf = Vec::with_capacity(4 + v.len() * 4);
                buf.extend_from_slice(&dim.to_le_bytes());
                for f in v.iter() {
                    buf.extend_from_slice(&f.to_le_bytes());
                }
                w.write_buffer(&buf);
            }
            Self::Datetime(ts) => {
                w.write_unsigned(si_type::T_DATETIME);
                w.write_signed(*ts);
            }
            Self::Date(ts) => {
                w.write_unsigned(si_type::T_DATE);
                w.write_signed(*ts);
            }
            Self::Time(ts) => {
                w.write_unsigned(si_type::T_TIME);
                w.write_signed(*ts);
            }
            Self::Duration(ts) => {
                w.write_unsigned(si_type::T_DURATION);
                w.write_signed(*ts);
            }
            // Map, Node, Relationship, Path are not stored as properties
            Self::Null => {
                w.write_unsigned(si_type::T_NULL);
            }
            Self::Map(_) | Self::Node(_) | Self::Relationship(_) | Self::Path(_) => {
                debug_assert!(
                    false,
                    "unsupported value type in property storage: graphs/nodes/relationships/paths cannot be persisted as attribute values"
                );
                w.write_unsigned(si_type::T_NULL);
            }
        }
    }
}

impl Decode<19> for Value {
    fn decode(r: &mut dyn Reader) -> Result<Self, String> {
        decode_value(r, 0)
    }
}

/// [`Value::decode`] for a value inside `depth` enclosing arrays.
///
/// Recursive, so the depth is counted and an array inside
/// [`MAX_VALUE_NESTING`] others, one past the cap, is a decode error, empty or
/// not: `GRAPH.RESTORE` hands this a client's bytes, and a few hundred KB of
/// nested `T_ARRAY` headers would otherwise be tens of thousands of frames.
/// The effects decoder and `GRAPH.BULK` count the same way, so a value loaded
/// here can be written and replicated. Every value the engine accepts is
/// within the same bound, so nothing it saved is refused here.
fn decode_value(
    r: &mut dyn Reader,
    depth: usize,
) -> Result<Value, String> {
    let tag = r.read_unsigned()?;
    match tag {
        si_type::T_NULL => Ok(Value::Null),
        si_type::T_BOOL => Ok(Value::Bool(r.read_signed()? != 0)),
        si_type::T_INT64 => Ok(Value::Int(r.read_signed()?)),
        si_type::T_DOUBLE => Ok(Value::Float(r.read_double()?)),
        // T_STRING or T_INTERN_STRING (T_INTERN | T_STRING = (1<<19) | (1<<11) = 526336)
        t if t == si_type::T_STRING || t == (si_type::T_INTERN | si_type::T_STRING) => {
            let s = read_cstring(r)?;
            if t == (si_type::T_INTERN | si_type::T_STRING) {
                Ok(Value::String(
                    crate::runtime::string_pool::global().intern(ArcStr::from(s)),
                ))
            } else {
                Ok(Value::String(ArcStr::from(s)))
            }
        }
        si_type::T_ARRAY => {
            if depth >= MAX_VALUE_NESTING {
                return Err(value_nesting_error());
            }
            let len = r.read_unsigned()?;
            // Every element is at least its 8-byte type id: a count the payload cannot hold is
            // refused before it reserves anything. The reservation is capped all the same, on
            // every reader: a list's first element can be another list, and each level would
            // otherwise reserve against the same bytes left, up to MAX_VALUE_NESTING times.
            check_count_fits(r, "array", len, 8)?;
            let mut items = ThinVec::with_capacity(decode_capacity(len));
            for _ in 0..len {
                items.push(decode_value(r, depth + 1)?);
            }
            Ok(Value::List(Arc::new(items)))
        }
        si_type::T_POINT => {
            let lat = r.read_double()?;
            let lon = r.read_double()?;
            Ok(Value::Point(Point {
                latitude: lat as f32,
                longitude: lon as f32,
            }))
        }
        si_type::T_VECTOR_F32 => {
            let bytes = r.read_buffer()?;
            if bytes.len() < 4 {
                return Err("vector buffer too short".into());
            }
            let dim = u32::from_le_bytes(bytes[0..4].try_into().unwrap()) as usize;
            // dim comes from the buffer itself, so check it against the
            // bytes that are actually there before reserving for it
            if dim > (bytes.len() - 4) / 4 {
                return Err(format!("vector dim {dim} exceeds its buffer"));
            }
            let vector = SharedVector::try_from_fn(dim, |i| {
                let off = 4 + i * 4;
                if off + 4 > bytes.len() {
                    return Err(String::from("vector data truncated"));
                }
                Ok(f32::from_le_bytes(bytes[off..off + 4].try_into().unwrap()))
            })?;
            // Both writers emit exactly `4 + 4 * dim` bytes, so a longer buffer
            // is corrupt: `dim` floats would silently restore a truncated vector.
            if bytes.len() != 4 + 4 * dim {
                return Err(format!(
                    "vector dim {dim} does not match its {}-byte buffer",
                    bytes.len()
                ));
            }
            Ok(Value::VecF32(vector))
        }
        si_type::T_DATETIME => Ok(Value::Datetime(r.read_signed()?)),
        si_type::T_DATE => Ok(Value::Date(r.read_signed()?)),
        si_type::T_TIME => Ok(Value::Time(r.read_signed()?)),
        si_type::T_DURATION => Ok(Value::Duration(r.read_signed()?)),
        _ => Err(format!("unknown SIType tag: {tag}")),
    }
}

#[cfg(test)]
mod vecf32_compare_tests {
    use super::{CompareValue, DisjointOrNull, Ordering, SharedVector, Value};

    fn vecf32(values: &[f32]) -> Value {
        Value::VecF32(SharedVector::new(values))
    }

    fn eq(
        a: &Value,
        b: &Value,
    ) -> bool {
        a.compare_value(b).0 == Ordering::Equal
    }

    fn disjoint(
        a: &Value,
        b: &Value,
    ) -> bool {
        a.compare_value(b).1 == DisjointOrNull::Disjoint
    }

    // Regression (#2604): vector equality was always false (and `<>` also
    // always false), because compare_value had no VecF32 arm and the
    // fallthrough compared only the type order.
    #[test]
    fn vecf32_equals_identical_vector() {
        let a = vecf32(&[1.0, 2.0]);
        assert!(eq(&a, &vecf32(&[1.0, 2.0])));
        assert!(!disjoint(&a, &vecf32(&[1.0, 2.0])));
    }

    fn ordering(
        a: &Value,
        b: &Value,
    ) -> Ordering {
        a.compare_value(b).0
    }

    #[test]
    fn vecf32_unequals_different_vector() {
        let a = vecf32(&[0.1, 0.1, 0.1, 0.1, 0.1]);
        let b = vecf32(&[0.2, 0.2, 0.2, 0.2, 0.9]);
        assert!(!eq(&a, &b));
        assert!(!disjoint(&a, &b));
        // Both directions: the smaller operand orders Less both ways round.
        assert_eq!(ordering(&a, &b), Ordering::Less);
        assert_eq!(ordering(&b, &a), Ordering::Greater);
    }

    #[test]
    fn vecf32_unequals_different_dimension() {
        let a = vecf32(&[1.0]);
        let b = vecf32(&[1.0, 2.0]);
        assert!(!eq(&a, &b));
        assert!(!disjoint(&a, &b));
        // Dimension decides first: the shorter vector is Less.
        assert_eq!(ordering(&a, &b), Ordering::Less);
        assert_eq!(ordering(&b, &a), Ordering::Greater);
    }

    #[test]
    fn vecf32_empty_vectors_equal() {
        assert!(eq(&vecf32(&[]), &vecf32(&[])));
        // Empty is the shortest vector: Less than any non-empty one.
        assert_eq!(ordering(&vecf32(&[]), &vecf32(&[1.0])), Ordering::Less);
        assert_eq!(ordering(&vecf32(&[1.0]), &vecf32(&[])), Ordering::Greater);
    }

    #[test]
    fn vecf32_with_nan_components() {
        // As in C's `SIVector_Compare`: a NaN element is never equal, not even
        // to NaN, and orders `Less` whichever side it is on.
        let nan = vecf32(&[1.0, f32::NAN]);
        assert!(!eq(&nan, &nan));
        assert!(!eq(&nan, &vecf32(&[1.0, 2.0])));
        assert_eq!(
            ordering(&vecf32(&[f32::NAN]), &vecf32(&[1.0])),
            Ordering::Less
        );
        assert_eq!(
            ordering(&vecf32(&[1.0]), &vecf32(&[f32::NAN])),
            Ordering::Less
        );
    }

    // The comparison scans 16-element blocks before the tail, so place the
    // first difference in a block, in the tail, and behind a later one.
    #[test]
    fn vecf32_first_difference_decides_at_any_position() {
        let base: Vec<f32> = (0..37).map(|i| i as f32).collect();
        assert!(eq(&vecf32(&base), &vecf32(&base)));
        for i in [0, 15, 16, 31, 32, 36] {
            let mut bigger = base.clone();
            bigger[i] += 0.5;
            // A later, opposite difference must not override the first one.
            if i < 36 {
                bigger[36] -= 100.0;
            }
            assert_eq!(
                ordering(&vecf32(&base), &vecf32(&bigger)),
                Ordering::Less,
                "{i}"
            );
            assert_eq!(
                ordering(&vecf32(&bigger), &vecf32(&base)),
                Ordering::Greater,
                "{i}"
            );
        }
        // Signed zeros are equal, as with C's `!=`.
        assert!(eq(&vecf32(&[0.0; 20]), &vecf32(&[-0.0; 20])));
    }
}

#[cfg(test)]
mod is_never_equal_tests {
    use super::{CompareValue, DisjointOrNull, OrderMap, Ordering, SharedVector, Value};
    use arcstr::ArcStr;
    use std::sync::Arc;

    fn list(items: Vec<Value>) -> Value {
        Value::List(Arc::new(items.into_iter().collect()))
    }

    fn map(entries: Vec<(&str, Value)>) -> Value {
        Value::Map(Arc::new(OrderMap::from_vec(
            entries
                .into_iter()
                .map(|(k, v)| (ArcStr::from(k), v))
                .collect(),
        )))
    }

    fn vector(items: &[f32]) -> Value {
        Value::VecF32(SharedVector::new(items))
    }

    /// Every value whose `=` can never be TRUE, at any nesting depth.
    #[test]
    fn values_carrying_an_unknown_are_never_equal() {
        assert!(Value::Null.is_never_equal());
        assert!(Value::Float(f64::NAN).is_never_equal());
        assert!(list(vec![Value::Int(1), Value::Null]).is_never_equal());
        assert!(list(vec![list(vec![Value::Null])]).is_never_equal());
        assert!(map(vec![("a", Value::Null)]).is_never_equal());
        assert!(list(vec![map(vec![("a", Value::Null)])]).is_never_equal());
        assert!(map(vec![("a", Value::Float(f64::NAN))]).is_never_equal());

        // A NaN vector element never compares equal either, at any depth.
        assert!(vector(&[1.0, f32::NAN]).is_never_equal());
        assert!(list(vec![vector(&[f32::NAN])]).is_never_equal());
        assert!(list(vec![vector(&[1.0]), Value::Null]).is_never_equal());
        assert!(list(vec![list(vec![vector(&[f32::NAN])])]).is_never_equal());
        assert!(map(vec![("a", vector(&[f32::NAN]))]).is_never_equal());
    }

    /// `compare_list` must not report a conclusive verdict when no member
    /// actually decided the order. Its "all members compared false" branch used
    /// to return `(Equal, None)` in that case, which reads as *"these lists are
    /// equal, definitively"* -- so `[vec, null]` matched itself. Vectors now
    /// compare element-wise, so lists of them get a conclusive verdict.
    #[test]
    fn compare_list_keeps_an_inconclusive_verdict() {
        let vec_list = list(vec![vector(&[1.0, 2.0])]);
        assert_eq!(
            vec_list.compare_value(&vec_list),
            (Ordering::Equal, DisjointOrNull::None)
        );
        assert_eq!(
            vec_list.compare_value(&list(vec![vector(&[9.0, 9.0])])),
            (Ordering::Less, DisjointOrNull::None)
        );
        // Mixed: one member equal, one member NULL.
        let mixed = list(vec![vector(&[1.0]), Value::Null]);
        assert_eq!(
            mixed.compare_value(&mixed),
            (Ordering::Equal, DisjointOrNull::ComparedNull)
        );

        // Everything that already had a decisive ordering keeps it. A real
        // inequality still outranks an unknown, NaN still reports an ordering,
        // and length alone still decides lists of different length.
        assert_eq!(
            list(vec![Value::Int(1), Value::Null])
                .compare_value(&list(vec![Value::Int(2), Value::Null])),
            (Ordering::Less, DisjointOrNull::None)
        );
        assert_eq!(
            list(vec![Value::Float(f64::NAN)]).compare_value(&list(vec![Value::Float(f64::NAN)])),
            (Ordering::Less, DisjointOrNull::None)
        );
        assert_eq!(
            vec_list.compare_value(&list(vec![vector(&[1.0, 2.0]), Value::Int(1)])),
            (Ordering::Less, DisjointOrNull::None)
        );
        assert_eq!(
            list(vec![Value::Int(1)]).compare_value(&list(vec![Value::Int(1)])),
            (Ordering::Equal, DisjointOrNull::None)
        );
    }

    /// Two maps whose values have incomparable types are neither ordered nor
    /// equal. A list holding them must say so too, or `[{a: 1}] = [{a: 'x'}]`
    /// would be true.
    #[test]
    fn compare_list_of_maps_with_incomparable_values_is_disjoint() {
        let int_map = map(vec![("a", Value::Int(1))]);
        let str_map = map(vec![("a", Value::String(ArcStr::from("x")))]);
        assert_eq!(
            list(vec![int_map.clone()]).compare_value(&list(vec![str_map])),
            (Ordering::Equal, DisjointOrNull::Disjoint)
        );
        assert_eq!(
            list(vec![int_map.clone()]).compare_value(&list(vec![int_map])),
            (Ordering::Equal, DisjointOrNull::None)
        );
    }

    /// Values that compare equal to themselves, so `=` can hold for them.
    #[test]
    fn ordinary_values_are_not_never_equal() {
        assert!(!Value::Int(1).is_never_equal());
        assert!(!Value::Float(1.5).is_never_equal());
        assert!(!Value::Float(f64::INFINITY).is_never_equal());
        assert!(!Value::Bool(true).is_never_equal());
        assert!(!Value::String(ArcStr::from("x")).is_never_equal());
        assert!(!Value::Datetime(0).is_never_equal());
        assert!(!list(vec![]).is_never_equal());
        assert!(!list(vec![Value::Int(1), Value::Int(2)]).is_never_equal());
        assert!(!map(vec![]).is_never_equal());
        assert!(!map(vec![("a", Value::Int(1))]).is_never_equal());
        assert!(!vector(&[]).is_never_equal());
        assert!(!vector(&[1.0, 2.0]).is_never_equal());
        assert!(!list(vec![vector(&[1.0, 2.0])]).is_never_equal());
    }

    /// `is_never_equal` must agree with the self-comparison it stands for, and
    /// the pre-filter must only ever skip values that really do self-match --
    /// the invariant that lets the cheap walk gate the exact comparison.
    #[test]
    fn agrees_with_the_self_comparison_it_stands_for() {
        let corpus = vec![
            Value::Null,
            Value::Bool(true),
            Value::Int(0),
            Value::Float(1.5),
            Value::Float(f64::NAN),
            Value::Float(f64::INFINITY),
            Value::String(ArcStr::from("x")),
            Value::Datetime(0),
            Value::Date(0),
            Value::Time(0),
            Value::Duration(0),
            list(vec![]),
            list(vec![Value::Int(1), Value::Int(2)]),
            list(vec![Value::Int(1), Value::Null]),
            list(vec![Value::Float(f64::NAN)]),
            list(vec![list(vec![Value::Null])]),
            list(vec![map(vec![("a", Value::Null)])]),
            map(vec![]),
            map(vec![("a", Value::Int(1))]),
            map(vec![("a", Value::Null)]),
            map(vec![("a", Value::Float(f64::NAN))]),
            vector(&[1.0, 2.0]),
            list(vec![vector(&[1.0, 2.0])]),
            list(vec![vector(&[1.0]), Value::Null]),
            list(vec![list(vec![vector(&[1.0])])]),
            map(vec![("a", vector(&[1.0]))]),
            vector(&[]),
            vector(&[1.0, f32::NAN]),
            list(vec![vector(&[f32::NAN])]),
            map(vec![("a", vector(&[f32::NAN]))]),
        ];
        for v in corpus {
            let self_matches =
                matches!(v.compare_value(&v), (Ordering::Equal, DisjointOrNull::None));
            assert_eq!(
                v.is_never_equal(),
                !self_matches,
                "is_never_equal disagrees with the self-comparison for {v:?}"
            );
            if !v.may_fail_self_match() {
                assert!(
                    self_matches,
                    "pre-filter waved through a value that cannot match itself: {v:?}"
                );
            }
        }
    }
}

#[cfg(test)]
mod sort_cmp_tests {
    use super::{OrderMap, Ordering, Point, SharedVector, Value, sort_cmp_f64};
    use arcstr::ArcStr;
    use std::hash::{Hash, Hasher};
    use std::sync::Arc;

    const P53: i64 = 1 << 53;

    fn list(items: Vec<Value>) -> Value {
        Value::List(Arc::new(items.into_iter().collect()))
    }

    fn map(entries: Vec<(&str, Value)>) -> Value {
        Value::Map(Arc::new(OrderMap::from_vec(
            entries
                .into_iter()
                .map(|(k, v)| (ArcStr::from(k), v))
                .collect(),
        )))
    }

    fn string(s: &str) -> Value {
        Value::String(ArcStr::from(s))
    }

    /// Values on which `compare_value(..).0` is not a total order (#2891),
    /// plus neighbours of every type so the order between types is covered.
    fn corpus() -> Vec<Value> {
        vec![
            Value::Null,
            Value::Bool(false),
            Value::Bool(true),
            Value::Int(i64::MIN),
            Value::Int(-1),
            Value::Int(0),
            Value::Int(1),
            Value::Int(P53 - 1),
            Value::Int(P53),
            Value::Int(P53 + 1),
            Value::Int(P53 + 2),
            Value::Int(i64::MAX),
            Value::Float(f64::NEG_INFINITY),
            Value::Float(-1.5),
            Value::Float(-0.0),
            Value::Float(0.0),
            Value::Float(0.5),
            Value::Float(1.0),
            Value::Float(P53 as f64),
            Value::Float((P53 + 2) as f64),
            Value::Float(9_223_372_036_854_775_808.0),
            Value::Float(-9_223_372_036_854_775_808.0),
            Value::Float(f64::INFINITY),
            Value::Float(f64::NAN),
            Value::Float(-f64::NAN),
            string(""),
            string("s"),
            list(vec![]),
            list(vec![Value::Float(f64::NAN)]),
            list(vec![Value::Int(1), Value::Null]),
            list(vec![Value::Int(1), Value::Int(2)]),
            map(vec![("a", Value::Int(1)), ("b", Value::Int(1))]),
            map(vec![("a", string("s")), ("b", Value::Int(3))]),
            map(vec![("a", Value::Int(1)), ("b", Value::Int(2))]),
            map(vec![("a", Value::Null)]),
            map(vec![("a", Value::Float(f64::NAN))]),
            Value::VecF32(SharedVector::new(&[1.0, f32::NAN])),
            Value::VecF32(SharedVector::new(&[1.0, -f32::NAN])),
            Value::VecF32(SharedVector::new(&[1.0, 2.0])),
            Value::VecF32(SharedVector::new(&[-0.0])),
            Value::VecF32(SharedVector::new(&[0.0])),
            list(vec![Value::VecF32(SharedVector::new(&[-0.0]))]),
            list(vec![Value::VecF32(SharedVector::new(&[0.0]))]),
            point(-0.0, 0.0),
            point(0.0, 0.0),
            point(f32::NAN, 1.0),
            point(-f32::NAN, 1.0),
        ]
    }

    fn point(
        latitude: f32,
        longitude: f32,
    ) -> Value {
        Value::Point(Point {
            latitude,
            longitude,
        })
    }

    fn hash_of(v: &Value) -> u64 {
        let mut h = std::collections::hash_map::DefaultHasher::new();
        v.hash(&mut h);
        h.finish()
    }

    /// Grouping and DISTINCT put keys in a hash table whose equality is
    /// `sort_cmp`, so keys that `sort_cmp` calls equal must hash equally.
    /// Floats merge `-0.0` with `0.0` and every NaN; vector and point
    /// components merge every NaN but keep signed zeros apart, as C does.
    #[test]
    fn sort_cmp_equal_keys_hash_equally() {
        let values = corpus();
        for a in &values {
            for b in &values {
                if a.sort_cmp(b) == Ordering::Equal {
                    assert_eq!(hash_of(a), hash_of(b), "{a:?} vs {b:?}");
                }
            }
        }
        let vec = |f: f32| Value::VecF32(SharedVector::new(&[f]));
        assert_eq!(vec(f32::NAN).sort_cmp(&vec(-f32::NAN)), Ordering::Equal);
        assert_ne!(vec(-0.0).sort_cmp(&vec(0.0)), Ordering::Equal);
        assert_ne!(point(-0.0, 0.0).sort_cmp(&point(0.0, 0.0)), Ordering::Equal);
        assert_eq!(
            Value::Float(-0.0).sort_cmp(&Value::Float(0.0)),
            Ordering::Equal
        );
    }

    /// `sort_cmp` is a total order: reflexive, antisymmetric and transitive
    /// over every pair and triple of the corpus. `compare_value` breaks each
    /// of these (NaN, `2^53` Int/Float, maps).
    #[test]
    fn sort_cmp_is_a_total_order() {
        let values = corpus();
        for a in &values {
            assert_eq!(a.sort_cmp(a), Ordering::Equal, "{a:?}");
            for b in &values {
                let ab = a.sort_cmp(b);
                assert_eq!(ab, b.sort_cmp(a).reverse(), "{a:?} vs {b:?}");
                for c in &values {
                    let bc = b.sort_cmp(c);
                    if ab == bc {
                        assert_eq!(a.sort_cmp(c), ab, "{a:?} {b:?} {c:?}");
                    }
                    if ab == Ordering::Equal {
                        assert_eq!(a.sort_cmp(c), bc, "{a:?} {b:?} {c:?}");
                    }
                }
            }
        }
    }

    #[test]
    fn nan_sorts_above_every_number_and_below_null() {
        let nan = Value::Float(f64::NAN);
        for number in [
            Value::Int(i64::MAX),
            Value::Float(f64::INFINITY),
            Value::Float(-1.0),
        ] {
            assert_eq!(nan.sort_cmp(&number), Ordering::Greater);
            assert_eq!(number.sort_cmp(&nan), Ordering::Less);
        }
        assert_eq!(nan.sort_cmp(&Value::Null), Ordering::Less);
        assert_eq!(sort_cmp_f64(f64::NAN, f64::NAN), Ordering::Equal);
        assert_eq!(sort_cmp_f64(-0.0, 0.0), Ordering::Equal);
    }

    #[test]
    fn int_float_compare_exactly() {
        let f = Value::Float(P53 as f64);
        assert_eq!(Value::Int(P53).sort_cmp(&f), Ordering::Equal);
        assert_eq!(Value::Int(P53 + 1).sort_cmp(&f), Ordering::Greater);
        assert_eq!(f.sort_cmp(&Value::Int(P53 + 1)), Ordering::Less);
        assert_eq!(Value::Int(P53 - 1).sort_cmp(&f), Ordering::Less);
        assert_eq!(Value::Int(1).sort_cmp(&Value::Float(1.5)), Ordering::Less);
        assert_eq!(
            Value::Int(2).sort_cmp(&Value::Float(1.5)),
            Ordering::Greater
        );
        assert_eq!(Value::Int(-2).sort_cmp(&Value::Float(-1.5)), Ordering::Less);
        assert_eq!(
            Value::Int(-1).sort_cmp(&Value::Float(-1.5)),
            Ordering::Greater
        );
        // i64::MAX rounds up to 2^63 as f64, but is below it.
        let two_63 = Value::Float(9_223_372_036_854_775_808.0);
        assert_eq!(Value::Int(i64::MAX).sort_cmp(&two_63), Ordering::Less);
        assert_eq!(
            Value::Int(i64::MIN).sort_cmp(&Value::Float(-9_223_372_036_854_775_808.0)),
            Ordering::Equal
        );
    }

    /// The inputs that made `ORDER BY` panic with "comparison function does
    /// not correctly implement a total order" sort cleanly.
    #[test]
    fn sorting_the_panicking_inputs_succeeds() {
        let nan = f64::NAN;
        let mut floats: Vec<Value> = [
            1.0, 6.0, nan, 2.0, nan, 1.0, 3.0, 20.0, 1.0, 12.0, nan, nan, 4.0, nan, nan, nan, 5.0,
            nan, 6.0, 17.0, 18.0,
        ]
        .into_iter()
        .map(Value::Float)
        .collect();
        floats.sort_by(Value::sort_cmp);
        let numbers: Vec<f64> = floats
            .iter()
            .map(|v| match v {
                Value::Float(f) => *f,
                _ => unreachable!(),
            })
            .collect();
        assert!(numbers[..13].is_sorted());
        assert!(numbers[13..].iter().all(|f| f.is_nan()));

        let mut mixed: Vec<Value> = (0..24)
            .map(|i| {
                let n = P53 - 1 + (i * 7) % 4;
                if i % 2 == 0 {
                    Value::Int(n)
                } else {
                    Value::Float(n as f64)
                }
            })
            .collect();
        mixed.sort_by(Value::sort_cmp);
        assert!(mixed.is_sorted_by(|a, b| a.sort_cmp(b).is_le()));
    }
}

#[cfg(test)]
mod nesting_tests {
    use super::{MAX_VALUE_NESTING, OrderMap, Value, check_nesting, value_nesting_error};
    use crate::graph::graphblas::serialization::{Decode, Encode, Reader, Writer, si_type};
    use std::{collections::VecDeque, sync::Arc};
    use thin_vec::thin_vec;

    /// The query pool's worker stack: Rust's default for a spawned thread.
    const WORKER_STACK: usize = 2 << 20;

    #[derive(Debug)]
    enum Op {
        Unsigned(u64),
        Signed(i64),
        Double(f64),
        Buffer(Vec<u8>),
    }

    #[derive(Default)]
    struct Tape(VecDeque<Op>);

    impl Writer for Tape {
        fn write_unsigned(
            &mut self,
            val: u64,
        ) {
            self.0.push_back(Op::Unsigned(val));
        }
        fn write_signed(
            &mut self,
            val: i64,
        ) {
            self.0.push_back(Op::Signed(val));
        }
        fn write_double(
            &mut self,
            val: f64,
        ) {
            self.0.push_back(Op::Double(val));
        }
        fn write_buffer(
            &mut self,
            data: &[u8],
        ) {
            self.0.push_back(Op::Buffer(data.to_vec()));
        }
    }

    impl Reader for Tape {
        fn read_unsigned(&mut self) -> Result<u64, String> {
            match self.0.pop_front() {
                Some(Op::Unsigned(v)) => Ok(v),
                other => Err(format!("tape: expected unsigned, got {other:?}")),
            }
        }
        fn read_signed(&mut self) -> Result<i64, String> {
            match self.0.pop_front() {
                Some(Op::Signed(v)) => Ok(v),
                other => Err(format!("tape: expected signed, got {other:?}")),
            }
        }
        fn read_double(&mut self) -> Result<f64, String> {
            match self.0.pop_front() {
                Some(Op::Double(v)) => Ok(v),
                other => Err(format!("tape: expected double, got {other:?}")),
            }
        }
        fn read_buffer(&mut self) -> Result<Vec<u8>, String> {
            match self.0.pop_front() {
                Some(Op::Buffer(v)) => Ok(v),
                other => Err(format!("tape: expected buffer, got {other:?}")),
            }
        }
    }

    /// A [`Tape`] read as a `GRAPH.RESTORE` payload that says `.1` bytes are left.
    struct Claims(Tape, usize);

    impl Reader for Claims {
        fn read_unsigned(&mut self) -> Result<u64, String> {
            self.0.read_unsigned()
        }
        fn read_signed(&mut self) -> Result<i64, String> {
            self.0.read_signed()
        }
        fn read_double(&mut self) -> Result<f64, String> {
            self.0.read_double()
        }
        fn read_buffer(&mut self) -> Result<Vec<u8>, String> {
            self.0.read_buffer()
        }
        fn remaining(&self) -> Option<usize> {
            Some(self.1)
        }
    }

    /// A list's count is held to the bytes left, and its reservation is capped all the same: in a
    /// nested payload every level sees almost the same bytes left, so a count each level passes
    /// on its own would add up to many times the payload. Reserved as it stands, the count here
    /// would panic in `ThinVec::with_capacity`.
    #[test]
    fn a_list_reserves_no_more_than_the_cap_whatever_the_bytes_left() {
        let mut t = Tape::default();
        t.write_unsigned(si_type::T_ARRAY);
        t.write_unsigned(1 << 60); // elements, and none follow
        let err = Value::decode(&mut Claims(t, usize::MAX)).unwrap_err();
        assert!(err.starts_with("tape: expected unsigned"), "{err}");

        let mut t = Tape::default();
        t.write_unsigned(si_type::T_ARRAY);
        t.write_unsigned(3);
        let err = Value::decode(&mut Claims(t, 16)).unwrap_err();
        assert_eq!(
            err,
            "array count 3 exceeds the 16 bytes left in the payload"
        );
    }

    /// Both engines write a string as its bytes and a NUL, as C's `strlen + 1`.
    /// One without the NUL was written by neither, so it is refused rather than
    /// loaded as the bytes that are there; an empty string still has its NUL.
    #[test]
    fn a_string_without_its_nul_is_refused() {
        for (bytes, decoded) in [
            (&b"one\0"[..], Ok(Value::String("one".into()))),
            (&b"\0"[..], Ok(Value::String("".into()))),
            (
                &b"onX"[..],
                Err("string of 3 bytes is not NUL-terminated".to_string()),
            ),
            (
                &b""[..],
                Err("string of 0 bytes is not NUL-terminated".to_string()),
            ),
        ] {
            let mut t = Tape::default();
            t.write_unsigned(si_type::T_STRING);
            t.write_buffer(bytes);
            assert_eq!(Value::decode(&mut t), decoded, "{bytes:?}");
        }
    }

    /// `[[...[1]...]]` with `depth` lists, built without recursion.
    fn nested(depth: usize) -> Value {
        let mut v = Value::Int(1);
        for _ in 0..depth {
            v = Value::List(Arc::new(thin_vec![v]));
        }
        v
    }

    /// The RDB encoding of `depth` nested single-element lists around a NULL,
    /// written directly so a payload deeper than any `Value` can be built.
    fn nested_tape(depth: usize) -> Tape {
        let mut t = Tape::default();
        for _ in 0..depth {
            t.write_unsigned(si_type::T_ARRAY);
            t.write_unsigned(1);
        }
        t.write_unsigned(si_type::T_NULL);
        t
    }

    /// The RDB encoding of `depth` nested lists whose innermost is empty.
    fn nested_tape_around_empty(depth: usize) -> Tape {
        let mut t = nested_tape(depth - 1);
        t.0.pop_back();
        t.write_unsigned(si_type::T_ARRAY);
        t.write_unsigned(0);
        t
    }

    fn list_depth(mut v: &Value) -> usize {
        let mut depth = 0;
        while let Value::List(items) = v {
            depth += 1;
            v = &items[0];
        }
        depth
    }

    /// Run `f` on a thread with the query pool's stack size.
    fn on_worker_stack<T: Send + 'static>(f: impl FnOnce() -> T + Send + 'static) -> T {
        std::thread::Builder::new()
            .stack_size(WORKER_STACK)
            .spawn(f)
            .unwrap()
            .join()
            .unwrap()
    }

    #[test]
    fn rdb_decode_accepts_the_cap() {
        on_worker_stack(|| {
            let mut t = nested_tape(MAX_VALUE_NESTING);
            let v = Value::decode(&mut t).expect("a value at the cap decodes");
            assert!(t.0.is_empty());
            assert_eq!(list_depth(&v), MAX_VALUE_NESTING);
            drop(v);
            // An empty list is a level too.
            let mut t = nested_tape_around_empty(MAX_VALUE_NESTING);
            Value::decode(&mut t).expect("a value at the cap decodes");
            assert!(t.0.is_empty());
        });
    }

    #[test]
    fn rdb_decode_refuses_one_past_the_cap() {
        on_worker_stack(|| {
            let mut t = nested_tape(MAX_VALUE_NESTING + 1);
            assert_eq!(Value::decode(&mut t), Err(value_nesting_error()));
            // An empty list one past the cap is refused too, as the effects
            // decoder and GRAPH.BULK refuse it: loaded, it could be written
            // but not replicated.
            let mut t = nested_tape_around_empty(MAX_VALUE_NESTING + 1);
            assert_eq!(Value::decode(&mut t), Err(value_nesting_error()));
        });
    }

    #[test]
    fn rdb_decode_refuses_the_advisory_payload() {
        // 60,000 levels: the GRAPH.RESTORE payload that used to exhaust the
        // stack. The decoder stops at the cap, so this runs on a worker-sized
        // stack too.
        on_worker_stack(|| {
            let mut t = nested_tape(60_000);
            assert_eq!(Value::decode(&mut t), Err(value_nesting_error()));
        });
    }

    #[test]
    fn rdb_round_trip_at_the_cap() {
        // Everything a stored value goes through on its way to an RDB and
        // back, and the drop of both copies, on a worker-sized stack.
        on_worker_stack(|| {
            let v = nested(MAX_VALUE_NESTING);
            let mut t = Tape::default();
            v.encode(&mut t);
            let back = Value::decode(&mut t).expect("what was saved loads back");
            assert!(t.0.is_empty());
            assert_eq!(back, v);
            drop(back);
            drop(v);
        });
    }

    /// `{k: v}`.
    fn map_of(v: Value) -> Value {
        let mut map = OrderMap::default();
        map.insert("k".into(), v);
        Value::Map(Arc::new(map))
    }

    #[test]
    fn a_container_built_at_the_cap_is_accepted() {
        // A list holding a value one level short of the cap is exactly at it.
        let child = nested(MAX_VALUE_NESTING - 1);
        assert_eq!(check_nesting([&child]), Ok(()));
        // Scalars, wherever they sit among the children, add nothing.
        let others = [Value::Int(1), Value::String("s".into()), Value::Null];
        assert_eq!(check_nesting(others.iter().chain([&child])), Ok(()));
        assert_eq!(check_nesting(&others), Ok(()));
    }

    #[test]
    fn a_container_built_past_the_cap_is_refused() {
        let child = nested(MAX_VALUE_NESTING);
        assert_eq!(check_nesting([&child]), Err(value_nesting_error()));
        // The deep child is found behind shallow ones.
        let shallow = nested(3);
        assert_eq!(
            check_nesting([&Value::Int(1), &shallow, &child]),
            Err(value_nesting_error())
        );
        // And deep inside a wide one: the walk does not follow the first
        // element only.
        let wide = Value::List(Arc::new(thin_vec![
            Value::Int(1),
            shallow,
            nested(MAX_VALUE_NESTING - 1)
        ]));
        assert_eq!(check_nesting([&wide]), Err(value_nesting_error()));
    }

    #[test]
    fn maps_and_paths_are_levels() {
        // `{k: [[...]]}` around a list at the cap minus two is at the cap once
        // wrapped; one more level, in a map or a list, is past it.
        let at = map_of(nested(MAX_VALUE_NESTING - 2));
        assert_eq!(check_nesting([&at]), Ok(()));
        let past = map_of(map_of(nested(MAX_VALUE_NESTING - 2)));
        assert_eq!(check_nesting([&past]), Err(value_nesting_error()));

        // A path is one level: at the cap's last level it fits, below it not.
        let mut v = Value::Path(Arc::new(thin_vec![Value::Node(0_u64.into())]));
        for _ in 0..MAX_VALUE_NESTING - 2 {
            v = Value::List(Arc::new(thin_vec![v]));
        }
        assert_eq!(check_nesting([&v]), Ok(()));
        let v = Value::List(Arc::new(thin_vec![v]));
        assert_eq!(check_nesting([&v]), Err(value_nesting_error()));
    }

    #[test]
    fn a_wide_shared_list_is_scanned_once() {
        // `[i IN range(1, 1000000) | big]`: a million references to one list of
        // a million values. Scanned at each reference this would not finish.
        let big = Value::List(Arc::new((0..1_000_000).map(Value::Int).collect()));
        let refs = vec![big; 1_000_000];
        assert_eq!(check_nesting(&refs), Ok(()));
    }

    #[test]
    fn a_path_is_not_walked() {
        // `[[i IN range(1, 1000000) | p]]` for a path of a million entries.
        // Walked at each reference this would not finish.
        let path = Value::Path(Arc::new(
            (0..1_000_000_u64)
                .map(|id| Value::Node(id.into()))
                .collect(),
        ));
        let refs = Value::List(Arc::new(thin_vec![path; 1_000_000]));
        assert_eq!(check_nesting([&refs]), Ok(()));
    }

    #[test]
    fn a_shared_list_is_walked_once() {
        // Every level holds the one below it twice, as `[acc, acc]` builds it:
        // 2^(levels) paths through a value of `levels` allocations. Walked
        // path by path this would not finish.
        let mut v = Value::Int(1);
        for _ in 0..MAX_VALUE_NESTING - 1 {
            v = Value::List(Arc::new(thin_vec![v.clone(), v]));
        }
        assert_eq!(check_nesting([&v, &v]), Ok(()));
        let v = Value::List(Arc::new(thin_vec![v.clone(), v]));
        assert_eq!(check_nesting([&v]), Err(value_nesting_error()));
    }

    #[test]
    fn the_check_and_a_value_at_the_cap_fit_a_worker_stack() {
        // The value the check accepts is dropped recursively, on the stack the
        // query ran on.
        on_worker_stack(|| {
            let child = nested(MAX_VALUE_NESTING - 1);
            check_nesting([&child]).unwrap();
            let v = Value::List(Arc::new(thin_vec![child]));
            drop(v);
        });
    }

    #[test]
    fn the_check_grows_its_stack_rather_than_overflow_it() {
        // One call per level: on a stack far smaller than that many calls
        // take, the check moves to a new stack segment as it runs low.
        let child = nested(MAX_VALUE_NESTING - 1);
        std::thread::scope(|scope| {
            std::thread::Builder::new()
                .stack_size(64 << 10)
                .spawn_scoped(scope, || check_nesting([&child]))
                .unwrap()
                .join()
                .unwrap()
        })
        .unwrap();
    }
}

#[cfg(test)]
mod date_format_tests {
    use super::Value;

    // A persisted timestamp is any i64 of seconds; its year (about 2.9e11 at
    // the ends) must not be cut to an i32 on its way to the text.
    #[test]
    fn extreme_timestamps_keep_their_full_year() {
        assert_eq!(Value::format_date(i64::MAX), "292277026596-12-04");
        assert_eq!(
            Value::format_datetime(i64::MAX),
            "292277026596-12-04T15:30:07"
        );
        assert_eq!(Value::format_date(i64::MIN), "-292277022657-01-27");
        assert_eq!(
            Value::format_datetime(i64::MIN),
            "-292277022657-01-27T08:29:52"
        );
    }
}

#[cfg(test)]
mod value_of_type_tests {
    use super::{Type, Value, ValueTypeOf};
    use std::sync::Arc;
    use thin_vec::thin_vec;

    fn list(items: impl IntoIterator<Item = Value>) -> Value {
        Value::List(Arc::new(items.into_iter().collect()))
    }

    #[test]
    fn list_of_any_accepts_every_element() {
        let any = Type::List(Box::new(Type::Any));
        let mixed = list([
            Value::Int(1),
            Value::Null,
            list([Value::Bool(true)]),
            Value::Float(1.5),
        ]);
        assert!(mixed.value_of_type(&any).is_none());
        assert!(list([]).value_of_type(&any).is_none());
        // A non-list is still rejected.
        assert!(Value::Int(1).value_of_type(&any).is_some());
    }

    #[test]
    fn typed_list_still_checks_elements() {
        let ints = Type::List(Box::new(Type::Int));
        assert!(
            list([Value::Int(1), Value::Int(2)])
                .value_of_type(&ints)
                .is_none()
        );
        assert!(
            list([Value::Int(1), Value::Bool(true)])
                .value_of_type(&ints)
                .is_some()
        );
        // Nested: the walk still reaches the inner elements.
        let nested = Type::List(Box::new(Type::List(Box::new(Type::Int))));
        assert!(
            list([list([Value::Int(1)])])
                .value_of_type(&nested)
                .is_none()
        );
        assert!(
            list([list([Value::Bool(true)])])
                .value_of_type(&nested)
                .is_some()
        );
    }

    #[test]
    fn size_signature_accepts_a_list_without_walking_it() {
        let sig = Type::union([Type::List(Box::new(Type::Any)), Type::String, Type::Null]);
        let big = Value::List(Arc::new(thin_vec![Value::Int(0); 1000]));
        assert!(big.value_of_type(&sig).is_none());
    }
}

#[cfg(test)]
mod arcstr_tests {
    use super::{Value, arcstr_heap_size, concat_str};
    use arcstr::ArcStr;
    use std::sync::Arc;

    #[test]
    fn heap_size_never_exceeds_the_amortized_share_of_an_unshared_string() {
        // `heap_size` is the unshared cost, so for a string held once it must
        // equal the amortized one: one ArcStr allocation, no `String` header.
        for v in [
            Value::String(ArcStr::from("abc")),
            Value::String(ArcStr::new()),
            Value::Map(Arc::new(
                std::iter::once((ArcStr::from("k"), Value::String(ArcStr::from("v")))).collect(),
            )),
        ] {
            assert!(
                v.heap_size() <= v.amortized_heap_size(),
                "{v:?}: {} > {}",
                v.heap_size(),
                v.amortized_heap_size()
            );
        }
        assert_eq!(Value::String(ArcStr::from("abc")).heap_size(), 16 + 3);
    }

    #[test]
    fn concat_str_joins_every_byte_including_multibyte_and_empty() {
        assert_eq!(concat_str("ab", "cd"), "abcd");
        assert_eq!(concat_str("", "x"), "x");
        assert_eq!(concat_str("x", ""), "x");
        assert_eq!(concat_str("", ""), "");
        assert_eq!(
            concat_str("\u{05e9}\u{05dc}", "\u{1f426}"),
            "\u{05e9}\u{05dc}\u{1f426}"
        );
    }

    #[test]
    fn string_plus_string_is_concatenation() {
        let a = Value::String(ArcStr::from("foo"));
        let b = Value::String(ArcStr::from("bar"));
        assert!(matches!(a + b, Ok(Value::String(s)) if s == "foobar"));
    }

    #[test]
    fn heap_size_is_one_allocation_split_across_shares_and_zero_for_literals() {
        let s = ArcStr::from("woman");
        assert_eq!(arcstr_heap_size(&s), 16 + 5);
        let shared = s.clone();
        // Two shares of one 21-byte allocation: 10 bytes each (integer division).
        assert_eq!(arcstr_heap_size(&s), 10);
        assert_eq!(arcstr_heap_size(&shared), 10);
        assert_eq!(arcstr_heap_size(&arcstr::literal!("static")), 0);
    }

    #[test]
    fn value_stays_two_words() {
        assert_eq!(std::mem::size_of::<ArcStr>(), 8);
        assert_eq!(std::mem::size_of::<Value>(), 16);
    }
}

#[cfg(test)]
mod shared_vector_tests {
    //! A vecf32 value holds a [`SharedVector`] (#4350): reading one shares
    //! the floats, and nothing on disk or on the wire changes.
    use std::cell::RefCell;
    use std::collections::VecDeque;
    use std::hint::black_box;
    use std::ptr;

    use rustc_hash::FxHashMap;

    use super::{SharedVector, Value};
    use crate::graph::attribute_store::AttributeStore;
    use crate::graph::graphblas::serialization::{Decode, Encode, Reader, Writer, si_type};
    use crate::graph::shared_vector::counting_allocator;

    /// The floats of a vector at `dimension`, one of them NaN with a payload.
    fn floats(dimension: usize) -> Vec<f32> {
        let mut floats: Vec<f32> = (0..dimension)
            .map(|i| (i as f32).mul_add(0.25, -7.0))
            .collect();
        floats[dimension / 2] = f32::from_bits(0x7fc0_0001);
        floats
    }

    /// The address of a vecf32 value's first float.
    fn first_float(value: &Value) -> Result<*const f32, String> {
        match value {
            Value::VecF32(vector) => Ok(<[f32]>::as_ptr(vector)),
            other => Err(format!("the read returned {other:?}")),
        }
    }

    /// Whether reading a vector shares it: two reads, counted, allocate nothing
    /// and return the same floats, not a copy.
    fn reads_share(read: impl Fn() -> Option<Value>) -> Result<(), String> {
        let count = counting_allocator::start();
        let first = read().ok_or("the first read found nothing")?;
        let second = read().ok_or("the second read found nothing")?;
        let (allocations, live_bytes) = (count.allocations(), count.live_bytes());
        drop(count);
        if allocations != 0 || live_bytes != 0 {
            return Err(format!(
                "two reads made {allocations} allocations, {live_bytes} bytes still live"
            ));
        }
        if !ptr::eq(first_float(&first)?, first_float(&second)?) {
            return Err("the reads returned copies of the vector".into());
        }
        Ok(())
    }

    /// An attribute store holding `vector` as attribute 0 of entity 7.
    fn store_holding(vector: &[f32]) -> AttributeStore {
        let mut store = AttributeStore::new();
        let mut attrs = FxHashMap::default();
        attrs.insert(7, vec![(0, Value::VecF32(SharedVector::new(vector)))]);
        store.insert_attrs(&attrs).unwrap();
        store
    }

    #[test]
    fn a_read_shares_the_vector_it_reads() {
        let vector = floats(768);
        let value = Value::VecF32(SharedVector::new(&vector));
        reads_share(|| Some(value.clone())).unwrap();

        let attributes = store_holding(&vector);
        reads_share(|| attributes.get_attr_by_idx(7, 0)).unwrap();
        // The batched read, with `out` reserved beforehand: the reservation
        // is the caller's, not the read's.
        let out = RefCell::new(Vec::with_capacity(1));
        reads_share(|| {
            let mut out = out.borrow_mut();
            attributes.get_attrs_by_idx_batch_into(&[7], 0, &Value::Null, &mut out);
            out.pop()
        })
        .unwrap();
    }

    /// The check above fails on a read that copies the vector, and on one that
    /// allocates even if it frees before the check.
    #[test]
    fn the_sharing_check_fails_on_a_read_that_copies() {
        let attributes = store_holding(&floats(768));
        let copying = || match attributes.get_attr_by_idx(7, 0)? {
            Value::VecF32(vector) => Some(Value::VecF32(SharedVector::new(&vector))),
            other => Some(other),
        };
        assert!(reads_share(copying).is_err());
        let allocating = || {
            drop(black_box(Vec::<f32>::with_capacity(768)));
            attributes.get_attr_by_idx(7, 0)
        };
        assert!(reads_share(allocating).is_err());
    }

    /// `heap_size` counts the floats, as before; `amortized_heap_size` counts
    /// the whole allocation, header included, however many hold it.
    #[test]
    fn a_vector_counts_its_whole_allocation_whoever_else_holds_it() {
        let count = counting_allocator::start();
        let value = Value::VecF32(SharedVector::new(&floats(768)));
        let allocated = usize::try_from(count.live_bytes()).unwrap();
        drop(count);
        assert_eq!(value.heap_size(), 768 * size_of::<f32>());
        assert_eq!(value.amortized_heap_size(), allocated);
        let reader = value.clone();
        assert_eq!(
            value.amortized_heap_size(),
            allocated,
            "a reader moves nothing"
        );
        assert_eq!(reader.amortized_heap_size(), allocated);
    }

    /// A vector prints as its floats, as main's `Arc<ThinVec<f32>>` did.
    #[test]
    fn a_vector_prints_as_its_floats() {
        let value = Value::VecF32(SharedVector::new(&[1.5, -2.5]));
        assert_eq!(format!("{value:?}"), "VecF32([1.5, -2.5])");
    }

    #[derive(Debug, PartialEq)]
    enum Op {
        Unsigned(u64),
        Buffer(Vec<u8>),
    }

    /// The calls an encoder makes on the RDB writer, in order.
    #[derive(Default)]
    struct Tape(VecDeque<Op>);

    impl Writer for Tape {
        fn write_unsigned(
            &mut self,
            val: u64,
        ) {
            self.0.push_back(Op::Unsigned(val));
        }
        fn write_signed(
            &mut self,
            _: i64,
        ) {
            unreachable!("a vector writes no signed value");
        }
        fn write_double(
            &mut self,
            _: f64,
        ) {
            unreachable!("a vector writes no double");
        }
        fn write_buffer(
            &mut self,
            data: &[u8],
        ) {
            self.0.push_back(Op::Buffer(data.to_vec()));
        }
    }

    impl Reader for Tape {
        fn read_unsigned(&mut self) -> Result<u64, String> {
            match self.0.pop_front() {
                Some(Op::Unsigned(v)) => Ok(v),
                other => Err(format!("expected unsigned, got {other:?}")),
            }
        }
        fn read_signed(&mut self) -> Result<i64, String> {
            Err("a vector reads no signed value".into())
        }
        fn read_double(&mut self) -> Result<f64, String> {
            Err("a vector reads no double".into())
        }
        fn read_buffer(&mut self) -> Result<Vec<u8>, String> {
            match self.0.pop_front() {
                Some(Op::Buffer(v)) => Ok(v),
                other => Err(format!("expected buffer, got {other:?}")),
            }
        }
    }

    /// A vector of edge floats, and the payload main's encoder writes for it:
    /// the dimension, then each float's bits, little-endian.
    fn edge_vector() -> (Value, [u8; 28]) {
        let value = Value::VecF32(SharedVector::new(&[
            1.5,
            -2.5,
            -0.0,
            f32::INFINITY,
            f32::from_bits(0x7fc0_0001),
            f32::from_bits(1),
        ]));
        #[rustfmt::skip]
        let payload = [
            6, 0, 0, 0,
            0x00, 0x00, 0xc0, 0x3f, // 1.5
            0x00, 0x00, 0x20, 0xc0, // -2.5
            0x00, 0x00, 0x00, 0x80, // -0.0
            0x00, 0x00, 0x80, 0x7f, // inf
            0x01, 0x00, 0xc0, 0x7f, // NaN, payload 1
            0x01, 0x00, 0x00, 0x00, // the smallest subnormal
        ];
        (value, payload)
    }

    /// The bits of a vecf32 value's floats.
    fn bits(value: &Value) -> Vec<u32> {
        match value {
            Value::VecF32(vector) => vector.iter().map(|f| f.to_bits()).collect(),
            other => panic!("not a vector: {other:?}"),
        }
    }

    /// Constraint 21: the RDB bytes of a vector are main's, and decode back
    /// bit for bit.
    #[test]
    fn a_vector_encodes_to_mains_rdb_bytes_and_back() {
        let (value, payload) = edge_vector();
        let mut tape = Tape::default();
        value.encode(&mut tape);
        assert_eq!(
            tape.0,
            [
                Op::Unsigned(si_type::T_VECTOR_F32),
                Op::Buffer(payload.to_vec())
            ]
        );
        let count = counting_allocator::start();
        let decoded = Value::decode(&mut tape).unwrap();
        assert_eq!(
            count.allocations(),
            1,
            "the floats go straight into the vector"
        );
        assert!(tape.0.is_empty());
        assert_eq!(bits(&decoded), bits(&value));
    }
}
