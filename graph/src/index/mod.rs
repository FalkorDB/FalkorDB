//! Core index types for property-based graph lookups.
//!
//! This module defines the data structures and logic that sit between the
//! query engine and the RediSearch C library.  Instead of scanning every
//! node or relationship, the optimizer can use an [`Index`] to jump
//! straight to entities that match a given property predicate.
//!
//! # Supported index types
//!
//! | [`IndexType`] | RediSearch fields used       | Typical Cypher predicate         |
//! |---------------|-----------------------------|---------------------------------|
//! | `Range`       | NUMERIC + TAG + GEO         | `n.age > 30`, `n.name = "Bob"` |
//! | `Fulltext`    | FULLTEXT                    | Full-text search queries         |
//! | `Vector`      | VECTOR                      | Vector similarity search         |
//!
//! # Data flow
//!
//! ```text
//!  Cypher query
//!       |
//!       v
//!  Optimizer  -- picks index -->  Indexer (indexer.rs)
//!                                    |
//!                        +-----------+-----------+
//!                        |                       |
//!                   IndexQuery              Document
//!                   (read path)            (write path)
//!                        |                       |
//!                        v                       v
//!                  Index::query()       Index::add_document()
//!                        |                       |
//!                        +----------+------------+
//!                                   |
//!                                   v
//!                         RediSearch C API
//!                       (redisearch/mod.rs)
//! ```
//!
//! # Key types
//!
//! - [`Index`] -- owns a RediSearch index handle and its field definitions.
//! - [`Field`] -- a single indexed property (name + type + optional text options).
//! - [`IndexQuery`] -- describes the predicate to evaluate against the index.
//! - [`Document`] -- wraps a RediSearch document for inserting/updating entities.
//! - [`IndexResultsIter`] -- lazy pull-based iterator over C query results.

use arcstr::ArcStr;
pub mod falkordb;
pub mod index_docs;
pub mod indexer;
pub mod redisearch;
pub mod text_index_options;
pub mod vector_index_options;
pub use text_index_options::TextIndexOptions;
pub use vector_index_options::VectorIndexOptions;

use std::{
    collections::HashMap,
    ffi::{CStr, CString},
    hash::Hash,
    os::raw::{c_char, c_int, c_void},
    ptr::null_mut,
    sync::{
        Arc,
        atomic::{AtomicU64, Ordering},
    },
};

use parking_lot::Mutex;

use crate::{
    mvcc_stats::{self, Event},
    runtime::value::{SharedVector, Value},
};

use redisearch::{
    DEFAULT_BLOCK_SIZE, GC_POLICY_FORK, HNSW_DEFAULT_EPSILON, HNSWParams, REDISEARCH_ADD_REPLACE,
    RSDoc, RSFIELD_INVALID, RSFLDOPT_NONE, RSFLDOPT_TXTNOSTEM, RSFLDOPT_TXTPHONETIC,
    RSFLDTYPE_FULLTEXT, RSFLDTYPE_TAG, RSFLDTYPE_VECTOR, RSIDXOPT_WIDE_SCHEMA, RSIndex,
    RSResultsIterator, RediSearch_CreateDocument2, RediSearch_CreateField, RediSearch_CreateIndex,
    RediSearch_CreateIndexOptions, RediSearch_CreateVecSimNode, RediSearch_DeleteDocument,
    RediSearch_DocumentAddFieldString, RediSearch_DocumentAddFieldVector, RediSearch_DropIndex,
    RediSearch_FreeDocument, RediSearch_FreeIndexOptions, RediSearch_GetResultsIterator,
    RediSearch_IndexAddDocument, RediSearch_IndexClone, RediSearch_IndexHasWideSchema,
    RediSearch_IndexOptionsSetFlags, RediSearch_IndexOptionsSetGCPolicy,
    RediSearch_IndexOptionsSetLanguage, RediSearch_IndexOptionsSetStopwords,
    RediSearch_IndexRelease, RediSearch_IterateQuery, RediSearch_MemUsage,
    RediSearch_ResultsIteratorFree, RediSearch_ResultsIteratorGetScore,
    RediSearch_ResultsIteratorNext, RediSearch_TagFieldSetCaseSensitive,
    RediSearch_TagFieldSetSeparator, RediSearch_TextFieldSetWeight, RediSearch_ValidateLanguage,
    RediSearch_VecSimTieredParams_Init, RediSearch_VectorFieldSetParams, SPEC_MAX_FIELD_ID,
    SPEC_WIDEFIELD_THRESHOLD, VecSimAlgo, VecSimMetric, VecSimParams, VecSimType,
};

/// Type of index for a property.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Default)]
pub enum IndexType {
    /// B-tree range index for numeric/string/geo comparisons
    Range,
    /// Full-text search index with tokenization
    #[default]
    Fulltext,
    /// Vector similarity index
    Vector,
}

impl IndexType {
    /// Whether RediSearch holds an index of this type. If not, the native index does, and the
    /// [`Indexer`](indexer::Indexer) has its definition only.
    #[cfg(not(feature = "vector-index"))]
    #[must_use]
    pub const fn in_redisearch(self) -> bool {
        !matches!(self, Self::Range)
    }

    /// Whether RediSearch holds an index of this type. If not, the native index does, and the
    /// [`Indexer`](indexer::Indexer) has its definition only.
    #[cfg(feature = "vector-index")]
    #[must_use]
    pub const fn in_redisearch(self) -> bool {
        matches!(self, Self::Fulltext)
    }
}

#[derive(Debug, Default)]
pub struct Field {
    pub name: CString,
    pub ty: IndexType,
    options: Option<TextIndexOptions>,
    vector_options: Option<VectorIndexOptions>,
}

impl Field {
    #[must_use]
    pub const fn new(
        name: CString,
        ty: IndexType,
        options: Option<TextIndexOptions>,
    ) -> Self {
        Self {
            name,
            ty,
            options,
            vector_options: None,
        }
    }

    #[must_use]
    pub const fn new_with_vector_options(
        name: CString,
        ty: IndexType,
        vector_options: VectorIndexOptions,
    ) -> Self {
        Self {
            name,
            ty,
            options: None,
            vector_options: Some(vector_options),
        }
    }

    #[must_use]
    pub const fn options(&self) -> Option<&TextIndexOptions> {
        self.options.as_ref()
    }

    #[must_use]
    pub const fn vector_options(&self) -> Option<&VectorIndexOptions> {
        self.vector_options.as_ref()
    }
}

impl PartialEq for Field {
    fn eq(
        &self,
        other: &Self,
    ) -> bool {
        self.name == other.name && self.ty == other.ty
    }
}

impl Eq for Field {}

impl Hash for Field {
    fn hash<H: std::hash::Hasher>(
        &self,
        state: &mut H,
    ) {
        self.name.hash(state);
    }
}

pub struct IndexInfo {
    pub label: ArcStr,
    pub pending: i32,
    pub progress: u64,
    pub total: u64,
    pub fields: HashMap<ArcStr, Vec<Arc<Field>>>,
    /// Attribute names in insertion order. Mirrors `fields.keys()` but
    /// preserves the order the user added them, since `HashMap` iteration
    /// is non-deterministic and `CALL db.indexes()` must surface
    /// properties in the order they were declared for parity with edge.
    pub field_order: Vec<ArcStr>,
    pub language: Option<ArcStr>,
    pub stopwords: Option<Vec<ArcStr>>,
    pub entity_type: String,
}

#[derive(Debug, Clone)]
pub enum IndexQuery<T> {
    Equal {
        key: ArcStr,
        value: T,
    },
    Range {
        key: ArcStr,
        min: Option<T>,
        max: Option<T>,
        include_min: bool,
        include_max: bool,
    },
    And(Vec<Self>),
    Or(Vec<Self>),
    Point {
        key: ArcStr,
        point: T,
        radius: T,
    },
    /// IN list query: `property IN [v1, v2, ...]`
    /// The list expression is evaluated at runtime and expanded to `Or(Equal(...), ...)`.
    InList {
        key: ArcStr,
        list: T,
    },
    /// Array contains query: `value IN property` where property holds an array.
    /// Queries the array sub-fields (numeric:arr or string:arr) based on value type.
    ArrayContains {
        key: ArcStr,
        value: T,
    },
}

impl<T> IndexQuery<T> {
    /// Every attribute name the query reads, so a scan can resolve each to its id once rather than
    /// once per row.
    pub fn keys(
        &self,
        out: &mut Vec<ArcStr>,
    ) {
        match self {
            Self::Equal { key, .. }
            | Self::Range { key, .. }
            | Self::Point { key, .. }
            | Self::InList { key, .. }
            | Self::ArrayContains { key, .. } => {
                if !out.contains(key) {
                    out.push(key.clone());
                }
            }
            Self::And(children) | Self::Or(children) => {
                for c in children {
                    c.keys(out);
                }
            }
        }
    }
}

impl IndexQuery<Value> {
    /// Whether the index can return rows this query rejects. The native index folds `true`/`false`
    /// into the numeric key space (`1`/`0`), so an `IN` list holding a `Bool`, or a `0` or `1`,
    /// also returns the entities holding the other kind. [`Self::confirms_hit`] weeds those out.
    #[must_use]
    pub fn may_return_false_hits(&self) -> bool {
        match self {
            Self::InList {
                list: Value::List(items),
                ..
            } => items
                .iter()
                .any(|v| matches!(v, Value::Bool(_)) || Self::shares_bool_key(v)),
            Self::And(children) | Self::Or(children) => {
                children.iter().any(Self::may_return_false_hits)
            }
            _ => false,
        }
    }

    /// A number whose key is the one `false` or `true` has.
    fn shares_bool_key(v: &Value) -> bool {
        match v {
            Value::Int(i) => matches!(i, 0 | 1),
            Value::Float(f) => *f == 0.0 || *f == 1.0,
            _ => false,
        }
    }

    /// Whether a hit of the index, whose attributes `get` reads, is one this query keeps.
    ///
    /// The index answers from the committed graph, by key. A hit is a false one when the entity
    /// holds a value that shares a key with a `Bool` (see [`Self::may_return_false_hits`]), or
    /// when a write staged earlier in this query changed an attribute the query reads (`staged`):
    /// the index still holds the old key, and the `Filter` that used to sit above the scan is
    /// what read the new value. Every other hit passes without reading the list, so a list of 40k
    /// keys is not re-read for each row.
    ///
    /// `may_return_false_hits` is [`Self::may_return_false_hits`], which the caller computes once
    /// per query: it walks the whole list, so asking it per hit would make a scan O(rows × keys).
    pub fn confirms_hit(
        &self,
        staged: bool,
        may_return_false_hits: bool,
        get: &mut impl FnMut(&ArcStr) -> Option<Value>,
    ) -> bool {
        if staged {
            return self.holds(get);
        }
        if !may_return_false_hits {
            return true;
        }
        let mut keys = Vec::new();
        self.keys(&mut keys);
        let ambiguous = keys.iter().any(|k| {
            get(k).is_some_and(|v| matches!(v, Value::Bool(_)) || Self::shares_bool_key(&v))
        });
        !ambiguous || self.holds(get)
    }

    /// Whether an entity whose attributes `get` reads satisfies this query, by the same rules the
    /// `Filter` it was pushed down from applies: Cypher `=`, `<`/`<=`, `IN` and `distance()`. A
    /// comparison that is `null` (a missing attribute, disjoint types, NaN) does not hold.
    ///
    /// This is the scan an index scan falls back to when the native index declines a query's
    /// shape, or when a value is one no index lookup answers exactly (a date, an integer past
    /// 2^53): the planner may have dropped the predicate it pushed, so the scan has to check it,
    /// and it must keep exactly the rows the filter would have kept. A `Point` query holds within its
    /// radius, inclusive: the planner keeps the `distance()` filter above every point scan, which
    /// applies `<` itself.
    pub fn holds(
        &self,
        get: &mut impl FnMut(&ArcStr) -> Option<Value>,
    ) -> bool {
        // An entity some conjunct or disjunct would raise a type error on is kept whatever the
        // others say: the unindexed filter evaluates every member, so it raises too, and the
        // retained filter (the planner always keeps these) has to be the one to do it.
        self.raises(get) || self.holds_values(get)
    }

    /// Whether a point query or an array-contains in this query reads an operand the retained
    /// filter rejects with a type error: a property or centre that is neither a point nor null
    /// for `distance()`, a property that is neither a list nor null for `value IN property`.
    fn raises(
        &self,
        get: &mut impl FnMut(&ArcStr) -> Option<Value>,
    ) -> bool {
        match self {
            Self::And(children) | Self::Or(children) => children.iter().any(|c| c.raises(get)),
            // Each operand is judged on its own: a null (or missing) one must not hide the type
            // error of the other.
            Self::Point { key, point, .. } => {
                let invalid = |v: &Value| !matches!(v, Value::Null | Value::Point(_));
                invalid(point) || get(key).is_some_and(|v| invalid(&v))
            }
            Self::ArrayContains { key, .. } => {
                !matches!(get(key), Some(Value::List(_) | Value::Null) | None)
            }
            Self::Equal { .. } | Self::Range { .. } | Self::InList { .. } => false,
        }
    }

    fn holds_values(
        &self,
        get: &mut impl FnMut(&ArcStr) -> Option<Value>,
    ) -> bool {
        use crate::runtime::eval::{all_equals, list_contains};
        use crate::runtime::value::{CompareValue, DisjointOrNull};
        use std::cmp::Ordering;

        let is_true = |v: Result<Value, String>| matches!(v, Ok(Value::Bool(true)));
        let ordered = |a: &Value, b: &Value| match a.compare_value(b) {
            (ord, DisjointOrNull::None) => Some(ord),
            _ => None,
        };
        match self {
            Self::Equal { key, value } => get(key)
                .is_some_and(|v| is_true(all_equals([Ok(v), Ok(value.clone())].into_iter()))),
            Self::Range {
                key,
                min,
                max,
                include_min,
                include_max,
            } => get(key).is_some_and(|v| {
                let above = min.as_ref().is_none_or(|min| {
                    ordered(&v, min).is_some_and(|o| {
                        o == Ordering::Greater || (*include_min && o == Ordering::Equal)
                    })
                });
                let below = max.as_ref().is_none_or(|max| {
                    ordered(&v, max).is_some_and(|o| {
                        o == Ordering::Less || (*include_max && o == Ordering::Equal)
                    })
                });
                above && below
            }),
            Self::And(children) => children.iter().all(|c| c.holds_values(get)),
            Self::Or(children) => children.iter().any(|c| c.holds_values(get)),
            Self::Point { key, point, radius } => {
                // An operand `distance()` rejects (a property or a centre that is neither a
                // point nor null) is kept, so the retained filter raises the type error an
                // unindexed query does. A null, or a missing property, holds for nothing.
                let (v, point) = match (get(key), point) {
                    (Some(Value::Point(v)), Value::Point(point)) => (v, point),
                    (Some(Value::Null) | None, _) | (_, Value::Null) => return false,
                    _ => return true,
                };
                let radius = match radius {
                    Value::Int(r) => *r as f64,
                    Value::Float(r) => *r,
                    _ => return false,
                };
                v.distance(point) <= radius
            }
            Self::InList { key, list } => get(key).is_some_and(|v| is_true(list_contains(list, v))),
            // A property that is not a list is kept: `value IN n.prop` over a scalar is a type
            // error, which the planner's retained filter (it always keeps this one) must raise.
            Self::ArrayContains { key, value } => match get(key) {
                Some(list @ Value::List(_)) => is_true(list_contains(&list, value.clone())),
                Some(Value::Null) | None => false,
                Some(_) => true,
            },
        }
    }
}

/// Lazy iterator over RediSearch query results.
///
/// Wraps the C `RSResultsIterator` and calls `RediSearch_ResultsIteratorNext`
/// on each `.next()`. Frees the C iterator on `Drop`.
///
/// The mapper function `F` extracts the desired item type from each raw
/// iterator step (e.g. just the ID, or ID + score).
pub struct IndexResultsIter<T, F: FnMut(*mut RSResultsIterator, u64) -> T> {
    iter: *mut RSResultsIterator,
    /// Own a strong reference so the spec stays alive for the whole iteration,
    /// even if a concurrent `DROP INDEX` runs. `None` for an empty iterator.
    index: Option<OwnedIndex>,
    map: F,
}

impl<T, F: FnMut(*mut RSResultsIterator, u64) -> T> IndexResultsIter<T, F> {
    const fn new(
        iter: *mut RSResultsIterator,
        index: Option<OwnedIndex>,
        map: F,
    ) -> Self {
        Self { iter, index, map }
    }
}

impl IndexResultsIter<(u64, f64), fn(*mut RSResultsIterator, u64) -> (u64, f64)> {
    #[must_use]
    pub fn empty_scored() -> Self {
        Self {
            iter: null_mut(),
            index: None,
            map: |_, id| (id, 0.0),
        }
    }
}

impl<T, F: FnMut(*mut RSResultsIterator, u64) -> T> Iterator for IndexResultsIter<T, F> {
    type Item = T;

    fn next(&mut self) -> Option<Self::Item> {
        if self.iter.is_null() {
            return None;
        }
        unsafe {
            let rs_idx = self.index.as_ref().map_or(null_mut(), OwnedIndex::as_ptr);
            loop {
                let mut key_len: usize = 0;
                let key = RediSearch_ResultsIteratorNext(self.iter, rs_idx, &raw mut key_len)
                    .cast::<u8>();
                if key.is_null() {
                    return None;
                }
                // `Document::new` always writes a NODE_DOC_KEY_LEN-char hex key;
                // skip anything else rather than let `decode_id` over-read.
                if key_len != NODE_DOC_KEY_LEN {
                    debug_assert!(false, "unexpected node index key length {key_len}");
                    continue;
                }
                return Some((self.map)(self.iter, decode_id(key)));
            }
        }
    }
}

impl<T, F: FnMut(*mut RSResultsIterator, u64) -> T> Drop for IndexResultsIter<T, F> {
    fn drop(&mut self) {
        if !self.iter.is_null() {
            unsafe {
                RediSearch_ResultsIteratorFree(self.iter);
            }
        }
    }
}

/// Iterator yielding (entity ID, score) pairs from fulltext index queries.
pub type ScoredIdIter = IndexResultsIter<(u64, f64), fn(*mut RSResultsIterator, u64) -> (u64, f64)>;

/// Iterator yielding `(src, dst, edge_id, score)` tuples from edge
/// fulltext queries, with the
/// relevance score via `RediSearch_ResultsIteratorGetScore`.
pub struct ScoredEdgeTripleIter {
    iter: *mut RSResultsIterator,
    /// Strong reference keeping the spec alive for the iteration's lifetime.
    index: Option<OwnedIndex>,
}

impl ScoredEdgeTripleIter {
    const fn new(
        iter: *mut RSResultsIterator,
        index: Option<OwnedIndex>,
    ) -> Self {
        Self { iter, index }
    }

    #[must_use]
    pub const fn empty() -> Self {
        Self {
            iter: null_mut(),
            index: None,
        }
    }
}

impl Iterator for ScoredEdgeTripleIter {
    type Item = (u64, u64, u64, f64);

    fn next(&mut self) -> Option<Self::Item> {
        if self.iter.is_null() {
            return None;
        }
        unsafe {
            let rs_idx = self.index.as_ref().map_or(null_mut(), OwnedIndex::as_ptr);
            loop {
                let mut key_len: usize = 0;
                let key = RediSearch_ResultsIteratorNext(self.iter, rs_idx, &raw mut key_len)
                    .cast::<u8>();
                if key.is_null() {
                    return None;
                }
                // `Document::new_edge` always writes an EDGE_DOC_KEY_LEN-char hex
                // key; skip anything else rather than let `decode_triple` over-read.
                if key_len != EDGE_DOC_KEY_LEN {
                    debug_assert!(false, "unexpected edge index key length {key_len}");
                    continue;
                }
                let triple = decode_triple(key);
                let score = RediSearch_ResultsIteratorGetScore(self.iter);
                return Some((triple[0], triple[1], triple[2], score));
            }
        }
    }
}

impl Drop for ScoredEdgeTripleIter {
    fn drop(&mut self) {
        if !self.iter.is_null() {
            unsafe {
                RediSearch_ResultsIteratorFree(self.iter);
            }
        }
    }
}

/// `ScoredIdIter` wrapped with the [`SharedVector`] whose data was
/// passed to `RediSearch_CreateVecSimNode`.
///
/// The C API stores the vector pointer *without copying*, so the underlying
/// `f32` slice must outlive the iterator: HNSW iteration is lazy and may
/// dereference that pointer on every `next()`. Holding a count of the vector
/// here ties the data's lifetime to the iterator.
pub struct VectorScoredIdIter {
    inner: ScoredIdIter,
    _vector_owner: SharedVector,
}

impl VectorScoredIdIter {
    /// Empty iterator that still pins the vector — used when the
    /// label has no index.
    #[must_use]
    pub fn empty(vector: SharedVector) -> Self {
        Self {
            inner: IndexResultsIter::empty_scored(),
            _vector_owner: vector,
        }
    }
}

impl Iterator for VectorScoredIdIter {
    type Item = (u64, f64);

    fn next(&mut self) -> Option<Self::Item> {
        self.inner.next()
    }
}

/// Edge variant of [`VectorScoredIdIter`]: yields
/// `(src, dst, edge_id, distance)` tuples while pinning the source
/// vector buffer.
pub struct VectorScoredEdgeTripleIter {
    inner: ScoredEdgeTripleIter,
    _vector_owner: SharedVector,
}

impl VectorScoredEdgeTripleIter {
    #[must_use]
    pub const fn empty(vector: SharedVector) -> Self {
        Self {
            inner: ScoredEdgeTripleIter::empty(),
            _vector_owner: vector,
        }
    }
}

impl Iterator for VectorScoredEdgeTripleIter {
    type Item = (u64, u64, u64, f64);

    fn next(&mut self) -> Option<Self::Item> {
        self.inner.next()
    }
}

/// Slack added to every search radius, in metres, on top of [`RADIUS_SLACK_REL`].
///
/// `Point::distance` takes radians of the `f32` coordinates before widening them to `f64`, so it
/// disagrees with an index's `f64` geodesy by an `f32` ulp of an angle on each axis — up to ~1.5 m
/// on the ground near ±180°. A point that far outside the index's circle can still pass the filter,
/// so the index must include it. Measured over 5.9M points at circle edges: with no slack the geo
/// cover missed 5 925 and its box 26 158; at 1 m the box still missed 16; at 5 m neither misses any
/// (`the_cover_holds_every_point_distance_accepts_at_the_edge`). The superset costs at most a few
/// filtered rows.
pub const RADIUS_SLACK_M: f64 = 5.0;

/// Relative slack on the search radius, for the same disagreement at long distances.
pub const RADIUS_SLACK_REL: f64 = 1e-6;

/// The radius an index searches for a `distance()` radius of `radius_m`.
///
/// It is wider by [`RADIUS_SLACK_M`] and [`RADIUS_SLACK_REL`], so it holds every point
/// `distance()` accepts. The retained filter removes what the slack lets in.
#[must_use]
pub fn search_radius(radius_m: f64) -> f64 {
    radius_m.mul_add(1.0 + RADIUS_SLACK_REL, RADIUS_SLACK_M)
}

/// Whether RediSearch has a stemmer for `language`, compared without case: the
/// languages an index can be created with.
#[must_use]
pub fn is_supported_language(language: &str) -> bool {
    // A lookup in RediSearch's static language table: it needs no GIL and
    // keeps nothing.
    CString::new(language).is_ok_and(|c| unsafe { RediSearch_ValidateLanguage(c.as_ptr()) } == 0)
}

// ---- Document-key hex encoding ----
//
// RediSearch's doc table is a trie whose per-node child count is a `u8`. Our doc
// keys are raw little-endian entity ids, so sequential ids drive 256 distinct
// first bytes into the trie root; the 256th wraps the counter to 0, the trie
// `realloc`s its children buffer to ~nothing, and copying the child pointers
// overflows it (heap-buffer-overflow in `TrieMap_Add`). Encoding keys as
// lowercase hex shrinks the first-byte domain from 256 to 16, keeping the trie
// inside its printable-key contract. Mirrors the C fix in
// FalkorDB/FalkorDB#2021 (`src/index/index_doc_key.c`): a `u64` id -> 16 hex
// chars, a `[src, dst, edge_id]` triple -> 48.

const NODE_DOC_KEY_LEN: usize = std::mem::size_of::<u64>() * 2;
const EDGE_DOC_KEY_LEN: usize = std::mem::size_of::<[u64; 3]>() * 2;
const HEX_DIGITS: &[u8; 16] = b"0123456789abcdef";

/// Hex-encode `bytes` into `out` (high nibble first). `out.len()` must be
/// `bytes.len() * 2`.
fn hex_encode_into(
    bytes: &[u8],
    out: &mut [u8],
) {
    for (i, &b) in bytes.iter().enumerate() {
        out[i * 2] = HEX_DIGITS[(b >> 4) as usize];
        out[i * 2 + 1] = HEX_DIGITS[(b & 0x0f) as usize];
    }
}

const fn hex_nibble(c: u8) -> u8 {
    match c {
        b'0'..=b'9' => c - b'0',
        b'a'..=b'f' => c - b'a' + 10,
        _ => 0,
    }
}

/// Decode 16 hex chars at `ptr` into the original `u64` id (inverse of
/// `hex_encode_into`). SAFETY: `ptr` must point to at least 16 readable bytes.
unsafe fn decode_id(ptr: *const u8) -> u64 {
    let mut bytes = [0u8; 8];
    for (i, b) in bytes.iter_mut().enumerate() {
        // SAFETY: caller guarantees `ptr` covers 16 readable bytes.
        *b = unsafe { (hex_nibble(*ptr.add(i * 2)) << 4) | hex_nibble(*ptr.add(i * 2 + 1)) };
    }
    u64::from_le_bytes(bytes)
}

/// Decode 48 hex chars at `ptr` into a `[src, dst, edge_id]` triple. SAFETY:
/// `ptr` must point to at least 48 readable bytes.
unsafe fn decode_triple(ptr: *const u8) -> [u64; 3] {
    // SAFETY: caller guarantees `ptr` covers 48 readable bytes (3 × 16).
    unsafe {
        [
            decode_id(ptr),
            decode_id(ptr.add(16)),
            decode_id(ptr.add(32)),
        ]
    }
}

/// A document to be indexed, wrapping a RediSearch document.
///
/// Owns the underlying `RSDoc`: `Drop` frees it via `RediSearch_FreeDocument`
/// unless it was handed to `add_document`, which sets `consumed` because
/// `RediSearch_IndexAddDocument` takes ownership and frees it internally.
/// Not `Clone` — two owners would double-free (or double-add) the same `RSDoc`.
pub struct Document {
    rs_doc: *mut RSDoc,
    id: u64,
    /// Set once `add_document` has passed `rs_doc` to RediSearch, which then
    /// owns and frees it. Gates `Drop` so we never free a consumed doc.
    consumed: bool,
}

impl Drop for Document {
    fn drop(&mut self) {
        // Only free docs RediSearch never took ownership of (e.g. entities
        // scanned during population that had no indexed field). Consumed docs
        // were already freed inside `RediSearch_IndexAddDocument`.
        if !self.consumed && !self.rs_doc.is_null() {
            // SAFETY: `rs_doc` came from `RediSearch_CreateDocument2` and was
            // not consumed, so this is the matching, single free.
            unsafe { RediSearch_FreeDocument(self.rs_doc) };
        }
    }
}

impl Document {
    #[must_use]
    pub fn new(id: u64) -> Self {
        let mut key = [0u8; NODE_DOC_KEY_LEN];
        hex_encode_into(&id.to_le_bytes(), &mut key);
        Self {
            id,
            consumed: false,
            rs_doc: unsafe {
                let doc = RediSearch_CreateDocument2(
                    key.as_ptr().cast::<c_void>(),
                    NODE_DOC_KEY_LEN,
                    null_mut(),
                    1.0,
                    null_mut(),
                );
                debug_assert!(!doc.is_null(), "Failed to create RediSearch document");
                doc
            },
        }
    }

    /// Build a document keyed by the 24-byte `[src, dst, edge_id]`
    /// triple. Used by edge indexes so query results carry endpoints
    /// directly — no tensor scan needed to materialize `(src, dst)`
    /// after an index hit. Mirrors FalkorDB C's `EdgeIndexKey` in
    /// `src/index/index_edge.c`.
    #[must_use]
    pub fn new_edge(
        src: u64,
        dst: u64,
        edge_id: u64,
    ) -> Self {
        let mut key = [0u8; EDGE_DOC_KEY_LEN];
        hex_encode_into(&src.to_le_bytes(), &mut key[0..16]);
        hex_encode_into(&dst.to_le_bytes(), &mut key[16..32]);
        hex_encode_into(&edge_id.to_le_bytes(), &mut key[32..48]);
        Self {
            id: edge_id,
            consumed: false,
            rs_doc: unsafe {
                let doc = RediSearch_CreateDocument2(
                    key.as_ptr().cast::<c_void>(),
                    EDGE_DOC_KEY_LEN,
                    null_mut(),
                    1.0,
                    null_mut(),
                );
                debug_assert!(!doc.is_null(), "Failed to create RediSearch document");
                doc
            },
        }
    }

    #[must_use]
    pub const fn id(&self) -> u64 {
        self.id
    }

    #[allow(
        clippy::match_same_arms,
        reason = "temporal values and vectors are skipped for different reasons, each commented"
    )]
    pub fn set(
        &mut self,
        field: &Field,
        value: &Value,
    ) {
        unsafe {
            // Vector fields only accept VecF32 values of the index's dimension;
            // skip everything else, including a field whose dimension is unknown
            // (no vector options, or dimension 0): such a field is created in
            // RediSearch without vector params. RediSearch rejects a whole
            // document whose vector it cannot index, so adding it would drop the
            // entity from every other index on the label too (C skips it the
            // same way: `index.c` "vector dimension mis-match, can't index this
            // vector").
            if field.ty == IndexType::Vector {
                if let Value::VecF32(vec) = value
                    && field
                        .vector_options
                        .as_ref()
                        .is_some_and(|o| o.dimension != 0 && o.dimension == vec.len() as u64)
                {
                    RediSearch_DocumentAddFieldVector(
                        self.rs_doc,
                        field.name.as_ptr().cast::<c_char>(),
                        vec.as_ptr().cast::<c_char>(),
                        vec.len() * std::mem::size_of::<f32>(),
                    );
                }
                return;
            }
            // Fulltext fields only accept String values. Range fields never get here: the native
            // index holds them, and `redisearch_fields` keeps them out of every document.
            debug_assert!(
                field.ty == IndexType::Fulltext,
                "a Range field reached RediSearch"
            );
            if let Value::String(s) = value {
                RediSearch_DocumentAddFieldString(
                    self.rs_doc,
                    field.name.as_ptr(),
                    s.as_ptr().cast::<c_char>(),
                    s.len(),
                    RSFLDTYPE_FULLTEXT,
                );
            }
        }
    }
}

#[derive(Debug)]
pub struct Index {
    /// Unique identity assigned at construction. Lets background workers
    /// (e.g. `populate_index_batch`) detect when the indexer's entry under
    /// their label has been replaced by a fresh `Index` after a DROP +
    /// CREATE round-trip, so they don't decrement the wrong counter.
    id: u64,
    /// The RediSearch index spec. `None` until `create_rs_index` runs (the
    /// former `null` sentinel). A DDL statement builds a new `Index` with a new
    /// spec ([`Index::fork_for_ddl`]), except one that only adds fields, whose `Index`
    /// shares the previous one's spec (the fields are registered in it at publish).
    /// The creation reference is dropped (via `RediSearch_DropIndex` in
    /// [`SpecHandle::drop`]) when the last `Index` holding it goes away; for an
    /// `Index` no version published, that is the version that built it.
    spec: Option<Arc<SpecHandle>>,
    fields: HashMap<ArcStr, Vec<Arc<Field>>>,
    /// Attribute keys in insertion order. Tracked alongside `fields` so
    /// `CALL db.indexes()` can return `properties` in declaration order.
    field_order: Vec<ArcStr>,
    /// One per DDL-built generation ([`Index::fork_for_ddl`]): tickets of an
    /// older generation release into `stale_pending`, never into this one's
    /// current count.
    pending_slots: Arc<Mutex<PendingSlots>>,
    progress: AtomicU64,
    total: AtomicU64,
    language: Option<ArcStr>,
    stopwords: Option<Vec<ArcStr>>,
    /// Set on an `Index` that a DDL statement built and that still owes its
    /// first population: the statement acquired the ticket (so the index reports
    /// UNDER CONSTRUCTION from the start) but cannot start the job, because the
    /// version carrying it may yet be discarded. The publish of that version starts
    /// the job. It stays set: later versions share this `Index`'s `Arc`, and
    /// `Indexer::changes_since` reports only an `Index` the published version lacks.
    population_owed: bool,
    /// Set on an `Index` a statement that only added fields built over a spec that already
    /// answered fulltext queries: the fulltext fields the spec held stay complete while the new
    /// ones populate, so a fulltext query may be answered from it though the index is not
    /// operational. Not set over a spec that held only Vector fields.
    answers_while_building: bool,
    /// Fields added to a spec this `Index` shares with the published one
    /// ([`Self::fork_for_ddl`] with `share_spec`), not yet registered in it.
    /// Registering is a change to the spec the published version reads, so it waits
    /// for the publish ([`Self::register_deferred_fields`]): a version that is rolled
    /// back must leave the spec as it was. Until then the fields exist here only.
    deferred_fields: Mutex<Vec<DeferredFields>>,
}

/// Fields to register in a live spec once the version that added them is published.
type DeferredFields = (HashMap<ArcStr, Vec<Arc<Field>>>, Option<TextIndexOptions>);

#[derive(Debug, Default)]
struct PendingSlots {
    /// Generation currently stored in `Index::id`.
    current_generation: u64,
    /// Pending tickets for `current_generation`.
    current_pending: i32,
    /// Pending tickets for older generations aggregated together.
    stale_pending: i32,
}

/// RAII handle for a RediSearch index spec (`RefManager`). Owns one strong
/// reference; `Drop` releases it. The raw `*mut RSIndex` never escapes
/// this type except as a transient passed straight into an FFI call.
#[derive(Debug)]
struct OwnedIndex(std::ptr::NonNull<RSIndex>);

// SAFETY: a RediSearch index spec is a refcounted, internally-synchronized
// `RefManager`; cloning/releasing and using the handle across threads is sound.
unsafe impl Send for OwnedIndex {}
unsafe impl Sync for OwnedIndex {}

impl OwnedIndex {
    /// Wrap an owned strong reference (from `RediSearch_CreateIndex` or
    /// `RediSearch_IndexClone`). `None` for a null/invalidated handle.
    fn from_owned(p: *mut RSIndex) -> Option<Self> {
        std::ptr::NonNull::new(p).map(Self)
    }

    /// Raw handle for an FFI call. The returned pointer must not be stored.
    const fn as_ptr(&self) -> *mut RSIndex {
        self.0.as_ptr()
    }

    /// Acquire an additional strong reference; `None` if the spec was
    /// invalidated by a concurrent `DROP INDEX`.
    fn try_clone(&self) -> Option<Self> {
        Self::from_owned(unsafe { RediSearch_IndexClone(self.as_ptr()) })
    }

    /// Consume the handle, returning the raw pointer without releasing the
    /// reference — for the creation ref, which `RediSearch_DropIndex` both
    /// invalidates and releases in one call.
    const fn into_raw(self) -> *mut RSIndex {
        let p = self.0.as_ptr();
        std::mem::forget(self);
        p
    }
}

impl Drop for OwnedIndex {
    fn drop(&mut self) {
        // No global lock, even for the last release: `IndexSpec_Free` touches no
        // Redis timer (it asserts the temporary-index timer is already stopped, and
        // the ForkGC timer self-terminates by not rescheduling — RediSearch `gc.c`)
        // and no Redis object another thread can reach (its index errors borrow the
        // shared "N/A" key rather than refcount it: a refcount is not atomic, #3483).
        // Only index *creation* needs it, via `RM_CreateTimer`.
        //
        // That is load-bearing for #726: an index-scan iterator drops its cloned
        // handle mid-execute while holding the per-graph read lock, so acquiring the
        // global lock here would be the L1→global inversion.
        unsafe {
            RediSearch_IndexRelease(self.0.as_ptr());
        }
    }
}

/// Shared owner of the *creation* reference to a RediSearch index spec.
///
/// Wrapped in an `Arc`, held by the `Index` that built it and by the copies of it that
/// add-field statements make ([`Index::fork_for_ddl`]). When the last holder releases its
/// `Arc` (an `Index` of a version that is gone, or one a rolled-back version never
/// published), `Drop` runs `RediSearch_DropIndex`, which
/// both invalidates the spec and releases the creation ref (outstanding
/// `OwnedIndex` clones held by in-flight read iterators keep the memory
/// alive until they are released).
#[derive(Debug)]
struct SpecHandle(std::mem::ManuallyDrop<OwnedIndex>);

impl SpecHandle {
    const fn new(owned: OwnedIndex) -> Self {
        Self(std::mem::ManuallyDrop::new(owned))
    }

    /// Raw handle for an FFI call. The returned pointer must not be stored.
    fn as_ptr(&self) -> *mut RSIndex {
        self.0.as_ptr()
    }

    /// Acquire an additional strong reference; `None` if the spec was
    /// invalidated by a concurrent `DROP INDEX`.
    fn try_clone_ref(&self) -> Option<OwnedIndex> {
        self.0.try_clone()
    }
}

impl Drop for SpecHandle {
    fn drop(&mut self) {
        // No global lock, for the same reason as `OwnedIndex::drop`: nothing here
        // stops a timer on this thread (`RediSearch_DropIndex` hands the GC stop to
        // the main thread) or touches a shared Redis object. Load-bearing too — a
        // reader holding the per-graph read lock can be the last holder of the spec
        // (the version it reads was replaced by one that dropped or rebuilt the
        // index), and taking the global lock there is the #726 inversion.
        //
        // The index's data is freed on RediSearch's own clean-up thread, not here
        // (`IndexSpec_Free` hands it to `cleanPool`).
        //
        // `DropIndex` invalidates the spec *and* releases the creation ref, so pass
        // the raw pointer via `into_raw` to avoid a second release from `OwnedIndex`.
        mvcc_stats::record(Event::IndexSpecRetired);
        unsafe {
            let owned = std::mem::ManuallyDrop::take(&mut self.0);
            RediSearch_DropIndex(owned.into_raw());
        }
    }
}

impl Default for Index {
    fn default() -> Self {
        static NEXT_INDEX_ID: AtomicU64 = AtomicU64::new(1);
        let id = NEXT_INDEX_ID.fetch_add(1, Ordering::Relaxed);
        Self {
            id,
            spec: None,
            fields: HashMap::new(),
            field_order: Vec::new(),
            pending_slots: Arc::new(Mutex::new(PendingSlots {
                current_generation: id,
                current_pending: 0,
                stale_pending: 0,
            })),
            progress: AtomicU64::new(0),
            total: AtomicU64::new(0),
            language: None,
            stopwords: None,
            population_owed: false,
            answers_while_building: false,
            deferred_fields: Mutex::new(Vec::new()),
        }
    }
}

impl Index {
    /// Process-unique identity for this `Index` instance. Used by
    /// background workers to verify the indexer's entry hasn't been
    /// replaced under their label before mutating its counters.
    #[must_use]
    pub const fn id(&self) -> u64 {
        self.id
    }

    /// Assign a fresh id to this `Index`. Called when the underlying
    /// RediSearch IndexSpec is rebuilt from scratch (`recreate_index`),
    /// so background workers spawned against the previous incarnation
    /// observe the change and bail out instead of writing partial-spec
    /// docs into the freshly recreated index.
    pub fn bump_id(&mut self) {
        static NEXT_INDEX_ID: std::sync::atomic::AtomicU64 =
            std::sync::atomic::AtomicU64::new(u64::MAX / 2);
        self.id = NEXT_INDEX_ID.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let mut slots = self.pending_slots.lock();
        // Rotate slots on recreation: previous current work becomes stale.
        slots.stale_pending += slots.current_pending;
        slots.current_generation = self.id;
        slots.current_pending = 0;
    }

    /// Copy this `Index` for a DDL statement run in an unpublished version.
    ///
    /// The copy has its own counters (a new generation id, fresh pending tickets), and
    /// deep-cloned Rust-side metadata (fields, language, ...); `self` belongs to the
    /// published version and stays exactly as it was, so a version that is rolled back
    /// leaves no trace on it.
    ///
    /// The RediSearch spec is either not carried (`share_spec == false`: the statement
    /// builds a fresh spec, see [`Self::recreate_index`] and `Indexer::create_index`) or
    /// shared, for a statement that only adds fields: the copy points at the same spec,
    /// which keeps answering queries on the fields it has while the new ones are
    /// populated, and the new fields are registered in it when the version is published
    /// ([`Self::defer_fields`]).
    #[must_use]
    pub fn fork_for_ddl(
        &self,
        share_spec: bool,
    ) -> Self {
        let mut copy = Self {
            id: self.id,
            spec: if share_spec { self.spec.clone() } else { None },
            fields: self.fields.clone(),
            field_order: self.field_order.clone(),
            pending_slots: Arc::new(Mutex::new(PendingSlots {
                current_generation: self.id,
                current_pending: 0,
                stale_pending: 0,
            })),
            progress: AtomicU64::new(self.progress.load(Ordering::Relaxed)),
            total: AtomicU64::new(self.total.load(Ordering::Relaxed)),
            language: self.language.clone(),
            stopwords: self.stopwords.clone(),
            population_owed: false,
            answers_while_building: share_spec
                && self.has_fulltext_field()
                && self.answers_fulltext(),
            deferred_fields: Mutex::new(if share_spec {
                self.deferred_fields.lock().clone()
            } else {
                Vec::new()
            }),
        };
        copy.bump_id();
        copy
    }

    /// Record fields this `Index` adds to the spec it shares: they are registered in it
    /// by [`Self::register_deferred_fields`] once the version is published.
    pub fn defer_fields(
        &self,
        fields: HashMap<ArcStr, Vec<Arc<Field>>>,
        options: Option<TextIndexOptions>,
    ) {
        self.deferred_fields.lock().push((fields, options));
    }

    /// Register in the spec the fields [`Self::defer_fields`] recorded, in order. For the
    /// publisher, before it starts the population that fills them.
    pub fn register_deferred_fields(&self) {
        let deferred = std::mem::take(&mut *self.deferred_fields.lock());
        for (fields, options) in deferred {
            // Fails for a vector field with an unknown similarity function, or a fulltext
            // field the spec refuses. Neither reaches here: a vector field is never added
            // to a shared spec (it rebuilds one), the options of every other kind are
            // validated when the statement runs, and `Indexer::create_index` shares a
            // spec only when it can take the fulltext fields added to it.
            let _ = self.register_fields(&fields, options.as_ref());
        }
    }

    /// Mark this `Index`, built by a DDL statement, as owing its first population:
    /// it reports UNDER CONSTRUCTION (one pending ticket) until the job the
    /// publisher starts finishes.
    pub fn owe_population(&mut self) {
        self.increment_pending_for_generation(self.id);
        self.population_owed = true;
    }

    /// Whether this `Index` was built owing the population [`Self::owe_population`]
    /// recorded. The publish of the version that first carries it starts the job,
    /// which takes over the ticket the statement acquired.
    #[must_use]
    pub const fn owes_population(&self) -> bool {
        self.population_owed
    }
}

impl Index {
    // --- RediSearch index lifecycle ---

    /// Returns true if a RediSearch index has been created.
    #[must_use]
    pub const fn has_rs_index(&self) -> bool {
        self.spec.is_some()
    }

    /// Whether the RediSearch spec was created wide, so it can take fulltext fields
    /// past [`SPEC_WIDEFIELD_THRESHOLD`]. `false` if there is no spec.
    #[must_use]
    pub fn has_wide_spec(&self) -> bool {
        // The flag is set when the spec is created and never changes, so reading it
        // needs no lock.
        self.spec
            .as_ref()
            .is_some_and(|h| unsafe { RediSearch_IndexHasWideSchema(h.as_ptr()) } != 0)
    }

    /// Raw spec handle for an FFI call (null if no index yet). Transient — the
    /// returned pointer is passed straight to a `RediSearch_*` call and never
    /// stored. Valid only while `&self` (and thus the owned reference) lives.
    fn rs_ptr(&self) -> *mut RSIndex {
        self.spec.as_ref().map_or(null_mut(), |h| h.as_ptr())
    }

    /// Create the underlying RediSearch index with the given options.
    /// Should only be called when `!self.has_rs_index()`.
    pub fn create_rs_index(
        &mut self,
        label: &ArcStr,
        stopwords: Option<&Vec<ArcStr>>,
        language: Option<&ArcStr>,
    ) -> Result<(), String> {
        // Every fallible conversion runs before the options block is
        // allocated, so an early return cannot leak it.
        let c_stopwords: Option<Vec<CString>> = stopwords
            .map(|words| {
                words
                    .iter()
                    .map(|s| CString::new(s.as_str()).map_err(|e| e.to_string()))
                    .collect::<Result<Vec<_>, _>>()
            })
            .transpose()?;
        // `RediSearch_IndexOptionsSetLanguage` only stores the raw pointer
        // (`options->lang = lang`); `_CreateIndex` later reads it via
        // `RSLanguage_Find` to convert to an enum, so this `CString` must
        // outlive that call.
        // (Bug uncovered by ASAN: heap-use-after-free in `RSLanguage_Find`
        // when the inner `c_lang` was dropped at end of its if-let block.)
        //
        // English is RediSearch's own default, so it is not passed: a spec created
        // with *any* language option carries a schema rule, and documents of a spec
        // with a rule lose the numeric value 0 from their range field (a `n.x = 0`
        // lookup finds nothing, and `n.x >= 0` skips it). `index.language()` reports
        // "english" for every fulltext index with no language of its own, and a
        // rebuilt spec (`recreate_index`, and now every DDL) is created with it.
        let language = language.filter(|l| !l.eq_ignore_ascii_case("english"));
        let c_lang: Option<CString> = language
            .map(|lang| CString::new(lang.as_str()).map_err(|e| e.to_string()))
            .transpose()?;
        let clabel = CString::new(label.as_str()).map_err(|e| e.to_string())?;

        unsafe {
            // Requires the global lock (the host's module GIL):
            // `RediSearch_CreateIndex` registers a GC timer in the host event loop
            // (`GCContext_Start` -> `RM_CreateTimer`). Every caller holds it already —
            // a query escalated to writer mode, the host's own thread on the
            // RDB-load and replica-`GRAPH.EFFECT` paths, or the host's decoder, which takes
            // it to create the indexes of a graph it decodes on another thread — so it is
            // not taken here.
            let options = RediSearch_CreateIndexOptions();
            RediSearch_IndexOptionsSetGCPolicy(options, GC_POLICY_FORK as _);
            // A spec past 32 fulltext fields needs the wide encoding, and has to have
            // it from its creation. Every field this spec holds is in `self.fields` by
            // now, and a statement never adds fulltext fields beyond 32 to a shared
            // narrow spec: it builds a fresh one (`Indexer::create_index`). Up to 32
            // the spec stays narrow, its postings byte for byte what they were.
            if self.fulltext_field_count() > SPEC_WIDEFIELD_THRESHOLD {
                RediSearch_IndexOptionsSetFlags(options, RSIDXOPT_WIDE_SCHEMA);
            }

            // `RediSearch_IndexOptionsSetStopwords` deep-copies via
            // `rm_strdup`, so our CStrings can drop as soon as the call
            // returns.
            if let Some(stopword_cstrs) = &c_stopwords {
                let mut ptrs: Vec<*const c_char> =
                    stopword_cstrs.iter().map(|cs| cs.as_ptr()).collect();
                RediSearch_IndexOptionsSetStopwords(
                    options,
                    ptrs.as_mut_ptr(),
                    ptrs.len() as c_int,
                );
            } else {
                RediSearch_IndexOptionsSetStopwords(options, null_mut(), 0);
            }

            if let (Some(lang), Some(c_lang)) = (language, &c_lang) {
                if RediSearch_IndexOptionsSetLanguage(options, c_lang.as_ptr()) != 0 {
                    RediSearch_FreeIndexOptions(options);
                    return Err(format!("Language is not supported: {lang}"));
                }
            } else {
                RediSearch_IndexOptionsSetLanguage(options, null_mut());
            }

            // GIL is already held at the top of this unsafe block, covering
            // CreateIndex's transitive RM_CreateTimer call.
            self.spec = OwnedIndex::from_owned(RediSearch_CreateIndex(
                clabel.as_ptr().cast::<c_char>(),
                options,
            ))
            .map(|owned| Arc::new(SpecHandle::new(owned)));
            assert!(self.spec.is_some(), "RediSearch_CreateIndex returned null");

            RediSearch_FreeIndexOptions(options);

            // Create the special NONE_INDEXABLE_FIELDS tag field used for
            // attribute-existence queries and reported in db.indexes() info.
            let field_id = RediSearch_CreateField(
                self.rs_ptr(),
                c"NONE_INDEXABLE_FIELDS".as_ptr(),
                RSFLDTYPE_TAG,
                RSFLDOPT_NONE,
            );
            RediSearch_TagFieldSetSeparator(self.rs_ptr(), field_id, 1 as c_char);
            RediSearch_TagFieldSetCaseSensitive(self.rs_ptr(), field_id, 1);
        }
        Ok(())
    }

    /// Register every field, attribute by attribute in declaration order
    /// ([`Self::field_order`]), each with the options it carries. Must be called after
    /// `create_rs_index`.
    pub fn register_all_fields(&self) -> Result<(), String> {
        for attr in &self.field_order {
            if let Some(fields) = self.fields.get(attr) {
                let one = HashMap::from([(attr.clone(), fields.clone())]);
                self.register_fields(&one, None)?;
            }
        }
        Ok(())
    }

    /// Register fields in the RediSearch index. Must be called after `create_rs_index`.
    pub fn register_fields(
        &self,
        fields: &HashMap<ArcStr, Vec<Arc<Field>>>,
        field_options: Option<&TextIndexOptions>,
    ) -> Result<(), String> {
        unsafe {
            // Requires the global lock, like `create_rs_index` and for the same
            // reason: `RediSearch_CreateField` mutates the spec's field array, which
            // the ForkGC timer callback on the main thread can read concurrently — a
            // heap-corrupting race otherwise (reliably reproducible only in coverage
            // builds, where the window is 10-100× wider).
            let fields = fields.values().flatten();
            for field in fields.filter(|field| field.ty.in_redisearch()) {
                match field.ty {
                    // The native index holds Range fields.
                    IndexType::Range => {}
                    IndexType::Fulltext => {
                        let mut field_options_flag = RSFLDOPT_NONE;
                        let mut weight = 1.0;
                        let effective_options = field_options.or_else(|| field.options());
                        if let Some(options) = effective_options {
                            weight = options.weight.unwrap_or(1.0);
                            if options.nostem.unwrap_or(false) {
                                field_options_flag |= RSFLDOPT_TXTNOSTEM;
                            }
                            // Any code but empty or C's "no" turns phonetic
                            // matching on. RediSearch takes a flag, not an
                            // algorithm, so which code it is cannot reach it —
                            // see `TextIndexOptions::phonetic`.
                            if options.phonetic_enabled() {
                                field_options_flag |= RSFLDOPT_TXTPHONETIC;
                            }
                        }

                        let field_id = RediSearch_CreateField(
                            self.rs_ptr(),
                            field.name.as_ptr(),
                            RSFLDTYPE_FULLTEXT,
                            field_options_flag,
                        );
                        // Refused past the spec's fulltext field limit. `create_index`
                        // refuses such a field first, so this is a backstop that keeps
                        // the weight setter from asserting on the invalid id.
                        if field_id == RSFIELD_INVALID {
                            return Err(format!(
                                "Fulltext field '{}' exceeds the limit of {SPEC_MAX_FIELD_ID} fulltext fields",
                                field.name.to_string_lossy()
                            ));
                        }

                        RediSearch_TextFieldSetWeight(self.rs_ptr(), field_id, weight);
                    }
                    IndexType::Vector => {
                        let field_id = RediSearch_CreateField(
                            self.rs_ptr(),
                            field.name.as_ptr(),
                            RSFLDTYPE_VECTOR,
                            RSFLDOPT_NONE,
                        );

                        if let Some(vopts) = field.vector_options()
                            && vopts.dimension > 0
                        {
                            let metric = match vopts
                                .similarity_function
                                .as_deref()
                                .unwrap_or("euclidean")
                            {
                                "euclidean" => VecSimMetric::L2,
                                "ip" => VecSimMetric::Ip,
                                "cosine" => VecSimMetric::Cosine,
                                other => {
                                    return Err(format!(
                                        "Unknown similarity function '{other}', expected 'euclidean', 'ip', or 'cosine'"
                                    ));
                                }
                            };

                            // RediSearch 8.6 takes a full VecSimParams by value.
                            // FalkorDB builds a TIERED index (a flat brute-force
                            // buffer in front of an HNSW backend, with async
                            // migration), matching C FalkorDB. The HNSW params
                            // are the tiered primary; VecSimTieredParams_Init
                            // fills the tiered runtime fields (worker pool, submit
                            // callback, weak ref, flat-buffer limit, logCtx).
                            let mut primary: VecSimParams = std::mem::zeroed();
                            primary.algo = VecSimAlgo::Hnswlib;
                            primary.algoParams.hnswParams = HNSWParams {
                                type_: VecSimType::Float32,
                                dim: vopts.dimension as usize,
                                metric,
                                multi: false,
                                initialCapacity: 0,
                                // Must be non-zero: the LLAPI path doesn't
                                // normalize blockSize (unlike FT.CREATE), and 0
                                // corrupts the heap on the first HNSW op.
                                blockSize: DEFAULT_BLOCK_SIZE,
                                M: vopts.m.unwrap_or(16),
                                efConstruction: vopts.ef_construction.unwrap_or(200),
                                efRuntime: vopts.ef_runtime.unwrap_or(10),
                                epsilon: HNSW_DEFAULT_EPSILON,
                            };

                            let mut params: VecSimParams = std::mem::zeroed();
                            params.algo = VecSimAlgo::Tiered;
                            // `primary` outlives both calls below: Init reads it,
                            // VectorFieldSetParams deep-copies it.
                            params.algoParams.tieredParams.primaryIndexParams = &raw mut primary;

                            if RediSearch_VecSimTieredParams_Init(
                                &raw mut params,
                                self.rs_ptr(),
                                field.name.as_ptr(),
                            ) != 0
                            {
                                return Err(format!(
                                    "failed to init tiered params for vector field '{}'",
                                    field.name.to_string_lossy()
                                ));
                            }

                            // Returns REDISEARCH_OK (0) on success.
                            if RediSearch_VectorFieldSetParams(
                                self.rs_ptr(),
                                field_id,
                                &raw const params,
                            ) != 0
                            {
                                return Err(format!(
                                    "failed to configure vector field '{}'",
                                    field.name.to_string_lossy()
                                ));
                            }
                        }
                    }
                }
            }
        }
        Ok(())
    }

    /// Check if an Int value would lose precision when cast to f64.
    /// Uses C FalkorDB's RediSearch INT64 workaround bitmask (`0x7FF0...`),
    /// applied to the value's magnitude so negative integers are handled
    /// correctly, and extended to bit 63.
    ///
    /// The mask covers bit 63 as well: `i64::MIN`'s magnitude is `1 << 63`, whose only set bit
    /// sits above C's `0x7FF0...` mask. It round-trips through `f64` exactly, but its neighbours
    /// up to `i64::MIN + 512` collapse onto the same `f64`, so a lookup for it needs the exact
    /// check a scan gives.
    #[must_use]
    pub const fn int_loses_f64_precision(i: i64) -> bool {
        i.unsigned_abs() & 0xFFF0_0000_0000_0000 != 0
    }

    /// Execute a fulltext query and return matching entity IDs with scores.
    pub fn fulltext_query(
        &self,
        query: &str,
    ) -> Result<ScoredIdIter, String> {
        let cstr = CString::new(query).map_err(|e| e.to_string())?;
        let Some(index) = self.spec.as_ref().and_then(|h| h.try_clone_ref()) else {
            return Ok(IndexResultsIter::empty_scored());
        };
        let mut err: *mut c_char = null_mut();
        unsafe {
            let iter =
                RediSearch_IterateQuery(index.as_ptr(), cstr.as_ptr(), query.len(), &raw mut err);
            if !err.is_null() {
                let msg = CStr::from_ptr(err).to_string_lossy().into_owned();
                drop(CString::from_raw(err));
                return Err(msg);
            }
            Ok(IndexResultsIter::new(iter, Some(index), |iter, id| {
                let score = RediSearch_ResultsIteratorGetScore(iter);
                (id, score)
            }))
        }
    }

    /// Execute a fulltext query on an *edge* index and return matching
    /// `(src, dst, edge_id, score)` tuples. Mirrors [`fulltext_query`],
    /// but reads the 24-byte `[u64; 3]` key written by
    /// `Document::new_edge` instead of treating the result as an 8-byte
    /// entity id. Should only be called on edge indexes.
    pub fn fulltext_query_edges(
        &self,
        query: &str,
    ) -> Result<ScoredEdgeTripleIter, String> {
        let cstr = CString::new(query).map_err(|e| e.to_string())?;
        let Some(index) = self.spec.as_ref().and_then(|h| h.try_clone_ref()) else {
            return Ok(ScoredEdgeTripleIter::empty());
        };
        let mut err: *mut c_char = null_mut();
        unsafe {
            let iter =
                RediSearch_IterateQuery(index.as_ptr(), cstr.as_ptr(), query.len(), &raw mut err);
            if !err.is_null() {
                let msg = CStr::from_ptr(err).to_string_lossy().into_owned();
                drop(CString::from_raw(err));
                return Err(msg);
            }
            Ok(ScoredEdgeTripleIter::new(iter, Some(index)))
        }
    }

    /// Execute a KNN vector query and yield `(entity_id, score)`
    /// pairs in HNSW iteration order. The yielded `score` is the
    /// raw RediSearch relevance score read via
    /// `RediSearch_ResultsIteratorGetScore` — *not* the metric
    /// distance. Callers that need the actual distance under the
    /// configured similarity function should look up each entity's
    /// vector and compute it themselves
    /// (see [`Graph::vector_query_nodes`]).
    ///
    /// `vector` must be a dense `f32` slice whose length matches the
    /// indexed dimension; `field` is the property name used at index
    /// creation. The iterator returned holds onto the `SharedVector`, so the
    /// underlying buffer outlives lazy HNSW iteration — RediSearch
    /// stores the pointer without copying. Caller is responsible for
    /// using this only on indexes that actually have a vector field
    /// for `field`.
    pub fn vector_query(
        &self,
        field: &str,
        vector: SharedVector,
        k: usize,
    ) -> Result<VectorScoredIdIter, String> {
        // The field name in the underlying RediSearch index is prefixed
        // with `vector:` (see `Indexer::create_index`). Without this
        // prefix the C-level KNN query silently matches no documents.
        let cstr = CString::new(format!("vector:{field}")).map_err(|e| e.to_string())?;
        // SAFETY: `f32` is `repr(C)` and 4-byte aligned; we expose it as a
        // bag of bytes for RediSearch's KNN API which expects raw float32
        // memory. The `SharedVector` is moved into the returned iterator so
        // the buffer stays valid for the iterator's lifetime.
        let nbytes = size_of_val::<[f32]>(&vector);
        let Some(index) = self.spec.as_ref().and_then(|h| h.try_clone_ref()) else {
            return Ok(VectorScoredIdIter {
                inner: IndexResultsIter::empty_scored(),
                _vector_owner: vector,
            });
        };
        unsafe {
            let query_node = RediSearch_CreateVecSimNode(
                index.as_ptr(),
                cstr.as_ptr(),
                vector.as_ptr().cast::<c_char>(),
                nbytes,
                k,
            );
            if query_node.is_null() {
                return Ok(VectorScoredIdIter {
                    inner: IndexResultsIter::empty_scored(),
                    _vector_owner: vector,
                });
            }
            // GetResultsIterator takes ownership of `query_node`: on success
            // the iter owns it (freed by ResultsIteratorFree on Drop); on
            // failure RediSearch already frees `query_node` internally
            // before returning NULL (handleIterCommon → ResultsIteratorFree
            // → QAST_Destroy(qast.root)).
            let iter = RediSearch_GetResultsIterator(query_node, index.as_ptr());
            if iter.is_null() {
                return Ok(VectorScoredIdIter {
                    inner: IndexResultsIter::empty_scored(),
                    _vector_owner: vector,
                });
            }
            Ok(VectorScoredIdIter {
                inner: IndexResultsIter::new(iter, Some(index), |it, id| {
                    let score = RediSearch_ResultsIteratorGetScore(it);
                    (id, score)
                }),
                _vector_owner: vector,
            })
        }
    }

    /// Like [`vector_query`], but for *edge* indexes: yields
    /// `(src, dst, edge_id, score)` tuples — same caveat applies,
    /// `score` is the raw RediSearch score, not the metric distance.
    /// Mirrors [`fulltext_query_edges`] in how the 24-byte `[u64; 3]`
    /// key is read. Should only be called on edge indexes.
    pub fn vector_query_edges(
        &self,
        field: &str,
        vector: SharedVector,
        k: usize,
    ) -> Result<VectorScoredEdgeTripleIter, String> {
        // See [`vector_query`] — RediSearch field name is `vector:<attr>`.
        let cstr = CString::new(format!("vector:{field}")).map_err(|e| e.to_string())?;
        let nbytes = size_of_val::<[f32]>(&vector);
        let Some(index) = self.spec.as_ref().and_then(|h| h.try_clone_ref()) else {
            return Ok(VectorScoredEdgeTripleIter {
                inner: ScoredEdgeTripleIter::empty(),
                _vector_owner: vector,
            });
        };
        unsafe {
            let query_node = RediSearch_CreateVecSimNode(
                index.as_ptr(),
                cstr.as_ptr(),
                vector.as_ptr().cast::<c_char>(),
                nbytes,
                k,
            );
            if query_node.is_null() {
                return Ok(VectorScoredEdgeTripleIter {
                    inner: ScoredEdgeTripleIter::empty(),
                    _vector_owner: vector,
                });
            }
            // See `vector_query` — RediSearch owns and frees `query_node`
            // in both branches (success: iter owns it; failure: freed
            // internally before NULL is returned).
            let iter = RediSearch_GetResultsIterator(query_node, index.as_ptr());
            if iter.is_null() {
                return Ok(VectorScoredEdgeTripleIter {
                    inner: ScoredEdgeTripleIter::empty(),
                    _vector_owner: vector,
                });
            }
            Ok(VectorScoredEdgeTripleIter {
                inner: ScoredEdgeTripleIter::new(iter, Some(index)),
                _vector_owner: vector,
            })
        }
    }

    /// Add a document to the index.
    pub fn add_document(
        &self,
        doc: &mut Document,
    ) {
        // A label whose indexes are all Range has no RediSearch spec: the native index holds them.
        // Nothing is built for it, but a document that gets here anyway is dropped (and freed).
        if self.spec.is_none() {
            return;
        }
        unsafe {
            let res = RediSearch_IndexAddDocument(
                self.rs_ptr(),
                doc.rs_doc,
                REDISEARCH_ADD_REPLACE as c_int,
                null_mut(),
            );
            debug_assert_eq!(res, 0);
        }
        // RediSearch took ownership of `rs_doc` and frees it internally (it
        // `rm_free`s the doc on the success path). Mark consumed unconditionally
        // so `Drop` never frees it again: the only path that returns an error
        // *without* freeing is a rare `NewAddDocumentCtx == NULL` preprocessing
        // failure, and leaking one doc there is far safer than a double-free.
        doc.consumed = true;
    }

    /// Delete a document from the index by entity ID.
    pub fn delete_document(
        &self,
        id: u64,
    ) {
        if self.spec.is_none() {
            return; // no RediSearch spec: nothing was ever added
        }
        let mut key = [0u8; NODE_DOC_KEY_LEN];
        hex_encode_into(&id.to_le_bytes(), &mut key);
        unsafe {
            RediSearch_DeleteDocument(
                self.rs_ptr(),
                key.as_ptr().cast::<c_void>(),
                NODE_DOC_KEY_LEN,
            );
        }
    }

    /// Delete an edge-index document by its 24-byte `[src, dst, edge_id]`
    /// key (set via `Document::new_edge`).
    pub fn delete_edge_document(
        &self,
        src: u64,
        dst: u64,
        edge_id: u64,
    ) {
        if self.spec.is_none() {
            return; // no RediSearch spec: nothing was ever added
        }
        let mut key = [0u8; EDGE_DOC_KEY_LEN];
        hex_encode_into(&src.to_le_bytes(), &mut key[0..16]);
        hex_encode_into(&dst.to_le_bytes(), &mut key[16..32]);
        hex_encode_into(&edge_id.to_le_bytes(), &mut key[32..48]);
        unsafe {
            RediSearch_DeleteDocument(
                self.rs_ptr(),
                key.as_ptr().cast::<c_void>(),
                EDGE_DOC_KEY_LEN,
            );
        }
    }

    // --- fields ---

    /// Whether RediSearch holds any field of this index ([`IndexType::in_redisearch`]).
    #[must_use]
    pub fn has_redisearch_field(&self) -> bool {
        self.fields
            .values()
            .any(|fields| fields.iter().any(|f| f.ty.in_redisearch()))
    }

    /// Check if any field has the Fulltext index type.
    #[must_use]
    pub fn has_fulltext_field(&self) -> bool {
        self.fields
            .values()
            .any(|fields| fields.iter().any(|f| f.ty == IndexType::Fulltext))
    }

    /// Number of fulltext fields, one per attribute with a fulltext index: each takes
    /// one of the spec's fulltext field ids.
    #[must_use]
    pub fn fulltext_field_count(&self) -> usize {
        self.fields
            .values()
            .flatten()
            .filter(|f| f.ty == IndexType::Fulltext)
            .count()
    }

    /// Check if a specific attribute is indexed.
    #[must_use]
    pub fn contains_field(
        &self,
        attr: &ArcStr,
    ) -> bool {
        self.fields.contains_key(attr)
    }

    /// Check if a specific attribute has a field with the given index type.
    #[must_use]
    pub fn has_field_with_type(
        &self,
        attr: &ArcStr,
        index_type: &IndexType,
    ) -> bool {
        self.fields
            .get(attr)
            .is_some_and(|fields| fields.iter().any(|f| f.ty == *index_type))
    }

    /// Get all fields for a given attribute.
    #[must_use]
    pub fn get_fields(
        &self,
        attr: &ArcStr,
    ) -> Option<&Vec<Arc<Field>>> {
        self.fields.get(attr)
    }

    /// Push a field to an existing attribute's field list.
    pub fn add_field_to_existing(
        &mut self,
        attr: &ArcStr,
        field: Arc<Field>,
    ) {
        if let Some(fields) = self.fields.get_mut(attr) {
            fields.push(field);
        }
    }

    /// Insert a new attribute with its initial field.
    pub fn insert_field(
        &mut self,
        attr: ArcStr,
        field: Arc<Field>,
    ) {
        if !self.fields.contains_key(&attr) {
            self.field_order.push(attr.clone());
        }
        self.fields.insert(attr, vec![field]);
    }

    /// Remove all fields for an attribute. Returns true if the attr existed.
    pub fn remove_field(
        &mut self,
        attr: &ArcStr,
    ) -> bool {
        let removed = self.fields.remove(attr).is_some();
        if removed {
            self.field_order.retain(|a| a != attr);
        }
        removed
    }

    /// Retain only fields that don't match the given index type for a specific attribute.
    pub fn retain_fields(
        &mut self,
        attr: &ArcStr,
        index_type: &IndexType,
    ) {
        if let Some(fields) = self.fields.get_mut(attr) {
            fields.retain(|f| f.ty != *index_type);
        }
    }

    /// Check if the index has no fields at all.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.fields.is_empty()
    }

    /// Get all attribute names.
    #[must_use]
    pub fn field_keys(&self) -> Vec<ArcStr> {
        self.fields.keys().cloned().collect()
    }

    /// Get a reference to all fields.
    #[must_use]
    pub const fn fields(&self) -> &HashMap<ArcStr, Vec<Arc<Field>>> {
        &self.fields
    }

    /// Attribute keys in insertion order.
    #[must_use]
    pub fn field_order(&self) -> &[ArcStr] {
        &self.field_order
    }

    /// Iterate over all Field objects (flattened across all attributes).
    pub fn all_fields(&self) -> impl Iterator<Item = &Arc<Field>> {
        self.fields.values().flat_map(|f| f.iter())
    }

    // --- status ---

    /// An index is operational when there are no pending changes.
    #[must_use]
    pub fn is_operational(&self) -> bool {
        self.pending_count() == 0
    }

    /// Set the index population progress.
    pub fn set_progress(
        &self,
        progress: u64,
        total: u64,
    ) {
        self.progress.store(progress, Ordering::Relaxed);
        self.total.store(total, Ordering::Relaxed);
    }

    /// Get the current progress values.
    #[must_use]
    pub fn progress(&self) -> (u64, u64) {
        (
            self.progress.load(Ordering::Relaxed),
            self.total.load(Ordering::Relaxed),
        )
    }

    // --- pending_changes ---

    /// Increment pending counter for a specific generation and return its
    /// previous value.
    pub fn increment_pending_for_generation(
        &self,
        generation_id: u64,
    ) -> i32 {
        let mut slots = self.pending_slots.lock();
        if generation_id == slots.current_generation {
            let prev = slots.current_pending;
            slots.current_pending += 1;
            prev
        } else {
            let prev = slots.stale_pending;
            slots.stale_pending += 1;
            prev
        }
    }

    /// Decrement pending counter for a specific generation only if > 0.
    /// Returns the previous value, or 0 if no decrement happened.
    pub fn try_decrement_pending_for_generation(
        &self,
        generation_id: u64,
    ) -> i32 {
        let mut slots = self.pending_slots.lock();
        if generation_id == slots.current_generation {
            let prev = slots.current_pending;
            if prev > 0 {
                slots.current_pending -= 1;
            }
            prev
        } else {
            let prev = slots.stale_pending;
            if prev > 0 {
                slots.stale_pending -= 1;
            }
            prev
        }
    }

    /// Get pending changes count for a specific generation.
    #[must_use]
    pub fn pending_count_for_generation(
        &self,
        generation_id: u64,
    ) -> i32 {
        let slots = self.pending_slots.lock();
        if generation_id == slots.current_generation {
            slots.current_pending
        } else {
            slots.stale_pending
        }
    }

    /// Whether a fulltext query may be answered from this `Index`: it is operational, or it only
    /// added fields to a spec that already answered queries and its earlier fields stay complete
    /// while the new ones populate, or it has no fulltext field, so what is being built (a Range
    /// or Vector index) holds nothing the query could miss. A first fulltext population in flight
    /// is none of these, and is refused.
    #[must_use]
    pub fn answers_fulltext(&self) -> bool {
        self.is_operational() || self.answers_while_building || !self.has_fulltext_field()
    }

    /// Get the current pending changes count.
    #[must_use]
    pub fn pending_count(&self) -> i32 {
        self.pending_slots.lock().current_pending
    }

    // --- language ---

    /// Get a reference to the language setting, if any.
    #[must_use]
    pub const fn language(&self) -> Option<&ArcStr> {
        self.language.as_ref()
    }

    /// Set the language for this index.
    pub fn set_language(
        &mut self,
        language: Option<ArcStr>,
    ) {
        self.language = language;
    }

    // --- stopwords ---

    /// Get a reference to the stopwords list, if any.
    #[must_use]
    pub const fn stopwords(&self) -> Option<&Vec<ArcStr>> {
        self.stopwords.as_ref()
    }

    /// Set the stopwords for this index.
    pub fn set_stopwords(
        &mut self,
        stopwords: Option<Vec<ArcStr>>,
    ) {
        self.stopwords = stopwords;
    }

    // --- memory usage ---

    /// Report memory consumed by the underlying RediSearch index.
    #[must_use]
    pub fn memory_usage(&self) -> usize {
        self.spec
            .as_ref()
            .map_or(0, |index| unsafe { RediSearch_MemUsage(index.as_ptr()) })
    }

    // --- index count ---

    /// Get the number of indexed documents.
    #[must_use]
    pub fn index_count(&self) -> usize {
        self.fields.values().map(Vec::len).sum()
    }

    pub fn recreate_index(
        &mut self,
        label: &ArcStr,
    ) -> Result<(), String> {
        // Release this generation's reference to the old spec. The actual
        // `RediSearch_DropIndex` (invalidate + release the creation ref)
        // happens in `SpecHandle::drop` once the last holder releases it —
        // a previously published `Index` generation still visible to
        // in-flight readers keeps it alive until then. `create_rs_index`
        // below installs a fresh `self.spec`.
        self.spec = None;
        // A label left with no field that RediSearch holds gets no spec back (as on create).
        if self.has_redisearch_field() {
            let stopwords = self.stopwords.clone();
            let language = self.language.clone();
            self.create_rs_index(label, stopwords.as_ref(), language.as_ref())?;
            self.register_all_fields()?;
        }
        // Bump id so any background populate still running against the
        // previous rs_idx detects the recreation and bails out. Pending is
        // tracked per generation, so stale workers release against their own
        // generation counter and never touch this fresh generation.
        self.bump_id();
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::{EDGE_DOC_KEY_LEN, NODE_DOC_KEY_LEN, decode_id, decode_triple, hex_encode_into};

    /// Encode a node id the way `Document::new` does, then decode it back.
    fn node_roundtrip(id: u64) -> u64 {
        let mut key = [0u8; NODE_DOC_KEY_LEN];
        hex_encode_into(&id.to_le_bytes(), &mut key);
        // SAFETY: `key` holds exactly NODE_DOC_KEY_LEN (16) readable hex bytes.
        unsafe { decode_id(key.as_ptr()) }
    }

    #[test]
    fn node_key_roundtrip() {
        for id in [
            0u64,
            1,
            0xff,
            0x100, // 256 — the boundary that drove the original trie overflow
            0x1234_5678_9abc_def0,
            u64::MAX,
        ] {
            assert_eq!(node_roundtrip(id), id, "roundtrip failed for {id:#x}");
        }
    }

    #[test]
    fn node_key_is_16_lowercase_hex() {
        let mut key = [0u8; NODE_DOC_KEY_LEN];
        hex_encode_into(&0xdead_beef_u64.to_le_bytes(), &mut key);
        assert_eq!(key.len(), 16);
        assert!(
            key.iter()
                .all(|b| b.is_ascii_hexdigit() && !b.is_ascii_uppercase()),
            "key is not all-lowercase hex: {key:?}"
        );
    }

    #[test]
    fn edge_triple_roundtrip() {
        let triple = [0u64, 0x00ff_00ff_00ff_00ff, u64::MAX];
        let mut key = [0u8; EDGE_DOC_KEY_LEN];
        for (i, &v) in triple.iter().enumerate() {
            hex_encode_into(&v.to_le_bytes(), &mut key[i * 16..i * 16 + 16]);
        }
        // SAFETY: `key` holds exactly EDGE_DOC_KEY_LEN (48) readable hex bytes.
        let back = unsafe { decode_triple(key.as_ptr()) };
        assert_eq!(back, triple);
    }
}
