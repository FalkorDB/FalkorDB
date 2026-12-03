//! Batch-mode value hash join operator — equi-join via build/probe hash table.
//!
//! Replaces CartesianProduct + equality Filter with a hash join when the
//! optimizer detects an equality predicate between a left and right expression.
//!
//! ```text
//!  Phase 1: BUILD (consume right sub-plan into the probe table)
//!
//!     Right child ──► eval_batch(rhs_expr) per batch ──► one key per row
//!                          │   all-integer keys ─► Int   table:  i64       ─► [RightRowRef]
//!                          │   otherwise        ─► Value table:  hash(key) ─► [(key, [RightRowRef])]
//!                          ▼
//!                     (right rows are NOT copied — only RightRowRef positions are kept)
//!
//!  Phase 2: PROBE (stream left rows, look up matches)
//!
//!     Left child ──► eval(lhs_expr) per row ──► probe the table
//!                          │  for each matching RightRowRef:
//!                          │    materialize right row, merged = left_row + right_row
//!                          ▼
//!                     output batches
//! ```
//!
//! The table has two representations (see [`JoinHashTable`]): an `i64`-keyed
//! fast path when every build key is integer-valued, and a general `Value`
//! table (hash-to-bucket, then [`keys_match`] on the bucket) for everything
//! else. Top-level NULL keys are skipped on both sides, and a key that merely
//! *carries* a NULL (`[1, null]`) is rejected by [`keys_match`], because
//! Cypher `=` is three-valued: a NULL operand makes the predicate UNKNOWN
//! rather than TRUE. Build additionally drops any key that
//! [`Value::is_never_equal`] rejects, since nothing can ever match it (see
//! [`insert_value`]).

use std::cmp::Ordering;
use std::collections::HashMap;
use std::hash::{Hash, Hasher};

use ahash::RandomState;
use itertools::Itertools;
use once_cell::sync::Lazy;
use rustc_hash::FxHashMap;
use smallvec::{SmallVec, smallvec};

use crate::parser::ast::{QueryExpr, Variable};
use crate::planner::IR;
use crate::runtime::{
    batch::{BATCH_SIZE, Batch, BatchBuilder, BatchOp, BatchRow, Column},
    eval::ExprEval,
    row::{Row, RowView},
    runtime::Runtime,
    value::{CompareValue, DisjointOrNull, Value},
};
use orx_tree::{Dyn, NodeIdx, NodeRef};

/// A lightweight reference to one retained right-side row: which batch in
/// `right_batches`, and which row within it. The build phase stores these
/// instead of owned `Row`s, so only rows that actually match are materialised
/// (on demand) during probe.
#[derive(Clone, Copy)]
pub(crate) struct RightRowRef {
    batch: u32,
    row: u32,
}

/// One hash bucket's worth of build-side rows that share the same key value,
/// kept as positions so probe can re-check exact key equality after a hash hit.
///
/// Inline capacity 1, because the overwhelmingly common case is a key that
/// appears once. A `Vec` here is a heap allocation per *distinct key* to hold a
/// single 8-byte position, and joins on near-unique keys are exactly the shape
/// that produces one per row. Measured on a 10,000-row build side: 1,646,215
/// bytes allocated when every key was distinct, against 12,423 when the same
/// rows carried only five distinct keys. Duplicate keys spill to the heap as
/// before.
pub(crate) type BuildSlot = SmallVec<[RightRowRef; 1]>;

/// General-path build/probe table: `seeded_hash(Value) -> [(key, right rows)]`.
/// The per-bucket `Vec` resolves hash collisions; exact `Value` equality is
/// re-checked on probe (see [`BuildSlot`]).
pub(crate) type ValueTable = FxHashMap<u64, Vec<(Value, BuildSlot)>>;

/// The build/probe hash table, in one of two representations.
pub(crate) enum JoinHashTable {
    /// Fast path used when every build-side key is integer-valued. Keyed
    /// directly on `i64` with the seeded hasher (hashbrown resolves
    /// collisions), so the build side stores no boxed `Value` per key, hashes
    /// 8 bytes instead of the `Value` enum, and compares keys with a plain
    /// `i64` equality instead of `Value::compare_value` — none of which leave a
    /// `Value` to drop. Whole-valued probe floats (Cypher treats `30.0 = 30`)
    /// are converted to `i64` to probe; see [`key_as_i64`].
    Int(HashMap<i64, BuildSlot, RandomState>),
    /// General path: any non-integer key (string, non-whole float, …) on the
    /// build side promotes the table here, where keys keep their `Value` form.
    Value(ValueTable),
}

impl JoinHashTable {
    fn is_empty(&self) -> bool {
        match self {
            Self::Int(table) => table.is_empty(),
            Self::Value(table) => table.is_empty(),
        }
    }
}

/// Process-global random seed for join-key hashing.
///
/// A *randomized* seed (chosen once per process) makes the hash output
/// unpredictable, so a client who controls join-key values can't precompute
/// many distinct keys that all collide into a single bucket — the classic
/// hash-flooding / algorithmic-complexity DoS that would turn an O(n) join into
/// O(n²) chain scans. `aHash` stays close to `FxHash` speed (it uses AES
/// intrinsics where available) while resisting that attack. The same seed is
/// shared by the build and probe sides, so equal keys still hash identically.
static JOIN_HASH_SEED: Lazy<RandomState> = Lazy::new(RandomState::new);

/// Hash a join key with the shared, seeded hasher (see [`JOIN_HASH_SEED`]).
/// Buckets re-check exact `Value` equality, so the hash only needs to spread
/// keys; the random seed is what keeps that spread non-adversarial.
fn hash_value(value: &Value) -> u64 {
    JOIN_HASH_SEED.hash_one(JoinKey(value))
}

/// A join key as the table hashes it: [`Value`]'s hash, except that an `Int`
/// above 2^53 hashes as the `Float` it compares equal to.
///
/// `=` compares an `Int` with a `Float` as `i as f64`, which rounds above 2^53,
/// so several ints equal the same float (`2^53 + 1 = 2^53.0`) and equal keys
/// must land in one bucket. This lives here and not in `Value::hash`, because
/// `DISTINCT` and the MERGE cache identify a value by its hash alone, and there
/// `Int(2^53)` and `Int(2^53 + 1)` must stay different. Below 2^53 the
/// `i64 -> f64 -> i64` round trip is exact, so nothing there changes.
struct JoinKey<'a>(&'a Value);

impl Hash for JoinKey<'_> {
    fn hash<H: Hasher>(
        &self,
        state: &mut H,
    ) {
        match self.0 {
            // Exactly 2^53 is left to `Value::hash`: it is exactly representable
            // as an `f64`, so `Int(2^53)` and `Float(2^53)` already hash alike.
            // Only the ints above it round to a different float.
            Value::Int(x) if x.unsigned_abs() > INT_KEY_LIMIT => {
                2.hash(state);
                (*x as f64 as i64).hash(state);
            }
            Value::List(items) => {
                4.hash(state);
                items.len().hash(state);
                for item in items.iter() {
                    JoinKey(item).hash(state);
                }
            }
            Value::Path(items) => {
                8.hash(state);
                items.len().hash(state);
                for item in items.iter() {
                    JoinKey(item).hash(state);
                }
            }
            Value::Map(map) => {
                // Maps are equal whatever their entry order: hash by key.
                5.hash(state);
                map.len().hash(state);
                let mut entries: Vec<_> = map.iter().collect();
                entries.sort_by(|a, b| a.0.cmp(b.0));
                for (k, v) in entries {
                    k.hash(state);
                    JoinKey(v).hash(state);
                }
            }
            // `=` treats `+0.0` and `-0.0` as equal in a point or a vector,
            // while `Value::hash` keeps the sign bit.
            Value::VecF32(items) => {
                9.hash(state);
                for f in items.iter() {
                    f32_join_bits(*f).hash(state);
                }
            }
            Value::Point(p) => {
                10.hash(state);
                f32_join_bits(p.latitude).hash(state);
                f32_join_bits(p.longitude).hash(state);
            }
            other => other.hash(state),
        }
    }
}

/// The bits a join key hashes an `f32` component to: one for every NaN and one
/// for both zeros.
fn f32_join_bits(f: f32) -> u32 {
    if f.is_nan() {
        f32::NAN.to_bits()
    } else if f == 0.0 {
        0
    } else {
        f.to_bits()
    }
}

/// Cypher `=` between two join keys: a match only when they compare equal *and*
/// the comparison was conclusive.
///
/// `Value`'s `PartialEq` is `compare_value(..).0 == Ordering::Equal`, which
/// throws the [`DisjointOrNull`] flag away and so collapses UNKNOWN into TRUE:
/// `[1, null] == [1, null]` reports `true` even though `compare_list` flagged
/// it `ComparedNull` — "equal as far as the non-NULL elements go, but the
/// answer is UNKNOWN". Keeping the flag is what makes the join agree with the
/// `Filter` it replaces. `Disjoint` is rejected for the same reason:
/// `compare_map` reports `(Equal, Disjoint)` for maps whose values have
/// incomparable types, which is FALSE, not TRUE.
///
/// This costs nothing over `PartialEq` — the flag is already computed and
/// returned by the same `compare_value` call, so the bucket scan simply stops
/// discarding it.
fn keys_match(
    a: &Value,
    b: &Value,
) -> bool {
    let (ordering, disjoint_or_null) = a.compare_value(b);
    ordering == Ordering::Equal && matches!(disjoint_or_null, DisjointOrNull::None)
}

/// Map a key to the `i64` the [`JoinHashTable::Int`] fast path is keyed on,
/// honouring Cypher's numeric equality (`Int(n)` and the whole float `n.0`
/// compare equal and hash identically, so they must share a key). Integers map
/// directly; a float maps only if it is a whole number; anything else
/// (string, non-whole float, NaN, …) can't equal an integer key, so it returns
/// `None`. Only scalar numerics are accepted, so a null-bearing key can never
/// reach the integer table.
///
/// Both are limited to magnitudes below [`INT_KEY_LIMIT`] (2^53). `=` compares
/// an `Int` with a `Float` as `i as f64`, which rounds above 2^53, so there it
/// is not exact equality on the integer: `2^53 + 1 = 2^53.0` is true while
/// `2^53 + 1 = 2^53` is false. An exact `i64` key cannot express that, so a
/// build key that large moves the table to the general path (where
/// [`keys_match`] applies `=` itself), and a probe key that large cannot match
/// anything the integer table holds: every key there is below 2^53 and exactly
/// representable, and no value of 2^53 or more equals one of them.
fn key_as_i64(key: &Value) -> Option<i64> {
    match key {
        Value::Int(n) if n.unsigned_abs() < INT_KEY_LIMIT => Some(*n),
        Value::Float(f) if f.abs() < INT_KEY_LIMIT as f64 && f.fract() == 0.0 => Some(*f as i64),
        _ => None,
    }
}

/// Integer-table keys stay below this magnitude; see [`key_as_i64`].
const INT_KEY_LIMIT: u64 = 1 << f64::MANTISSA_DIGITS;

/// Whether two build keys can share one table entry: only when every probe key
/// that matches one also matches the other. [`keys_match`] alone is not enough,
/// because `=` is not transitive across `Int` and `Float` above 2^53 —
/// `2^53` and `2^53.0` are equal, and so are `2^53.0` and `2^53 + 1`, but not
/// `2^53` and `2^53 + 1`. So an `Int` and a `Float` (at any depth of a list or
/// map) share an entry only below 2^53, where `=` is exact.
fn same_build_key(
    a: &Value,
    b: &Value,
) -> bool {
    match (a, b) {
        (Value::Int(x), Value::Int(y)) => x == y,
        // Below 2^53 the int is exactly an `f64`, so `=` is exact and
        // transitive there and the pair can share an entry (`Int(1)` and
        // `Float(1.0)` keep one bucket entry, not two).
        (Value::Int(n), Value::Float(_)) | (Value::Float(_), Value::Int(n)) => {
            n.unsigned_abs() < INT_KEY_LIMIT && keys_match(a, b)
        }
        (Value::List(x), Value::List(y)) | (Value::Path(x), Value::Path(y)) => {
            x.len() == y.len() && x.iter().zip(y.iter()).all(|(a, b)| same_build_key(a, b))
        }
        (Value::Map(x), Value::Map(y)) => {
            x.len() == y.len()
                && x.iter()
                    .all(|(k, a)| y.get(k).is_some_and(|b| same_build_key(a, b)))
        }
        _ => keys_match(a, b),
    }
}

/// Insert one build row into the general (`Value`) table, grouping rows that
/// share a key under a single bucket entry (re-using it on a hash collision or
/// a repeated key). Two keys share an entry only when a probe key matching one
/// must also match the other ([`same_build_key`]).
///
/// A key that [`Value::is_never_equal`] rejects is dropped rather than stored.
/// `keys_match` would reject it on every probe, so it can never join — and
/// since grouping uses that same test, a repeated one (say N rows all keyed
/// `[1, null]`, which all hash alike) would append a fresh entry per row and
/// rescan the whole bucket to do it, making the build O(N²) and every colliding
/// probe O(N).
fn insert_value(
    table: &mut ValueTable,
    key: Value,
    slot: RightRowRef,
) {
    if key.is_never_equal() {
        return;
    }
    let bucket = table.entry(hash_value(&key)).or_default();
    match bucket.iter_mut().find(|(k, _)| same_build_key(k, &key)) {
        Some((_, refs)) => refs.push(slot),
        None => bucket.push((key, smallvec![slot])),
    }
}

/// Move every entry of the integer fast-path table into a fresh general table
/// (as `Value::Int` keys) so the build can continue once a non-integer key
/// forces the general representation. Equality is preserved: `Value::Int(n)`
/// matches exactly the same probe keys the raw `i64 n` did (`Int(n)` and the
/// whole float `n.0` hash identically and compare equal).
fn promote_int_table(int_table: &mut HashMap<i64, BuildSlot, RandomState>) -> ValueTable {
    let mut table = ValueTable::default();
    for (n, refs) in int_table.drain() {
        let key = Value::Int(n);
        table.entry(hash_value(&key)).or_default().push((key, refs));
    }
    table
}

pub struct ValueHashJoinOp<'a> {
    pub(crate) runtime: &'a Runtime<'a>,
    pub(crate) child: Box<BatchOp<'a>>,
    pub(crate) right: Box<BatchOp<'a>>,
    pub(crate) lhs_exp: &'a QueryExpr<Variable>,
    pub(crate) rhs_exp: &'a QueryExpr<Variable>,
    pub(crate) idx: NodeIdx<Dyn<IR>>,
    /// Build/probe hash tables keyed by origin row (see `per_origin`; origin 0
    /// holds the single table otherwise). Origins are sparse, so only those
    /// that occur on the build side get a table; `None` until the right side
    /// has been consumed.
    pub(crate) hash_table: Option<FxHashMap<usize, JoinHashTable>>,
    /// Set when the join runs inside a batched correlated sub-plan (Apply,
    /// Optional, Merge): its argument batch then holds several outer rows,
    /// tagged by `origin_row`, and a left row may only join right rows of the
    /// same outer row. The build keeps one table per origin and the probe
    /// looks in the table of the left row's origin.
    pub(crate) per_origin: bool,
    /// The right sub-plan's batches, retained so probe can gather matched rows
    /// by `RightRowRef` position without the build phase materialising an owned
    /// `Row` per right row.
    pub(crate) right_batches: Vec<Batch<'a>>,
    /// Current block of left-side rows being probed (columnar).
    pub(crate) left_batch: Option<Batch<'a>>,
    /// Current position within `left_batch`.
    pub(crate) left_pos: usize,
    /// Current position within the matched right envs for the current left row.
    pub(crate) right_match_envs: Vec<Row>,
    pub(crate) right_match_pos: usize,
}

impl<'a> ValueHashJoinOp<'a> {
    pub const fn new(
        runtime: &'a Runtime<'a>,
        child: Box<BatchOp<'a>>,
        right: Box<BatchOp<'a>>,
        lhs_exp: &'a QueryExpr<Variable>,
        rhs_exp: &'a QueryExpr<Variable>,
        idx: NodeIdx<Dyn<IR>>,
    ) -> Self {
        Self {
            runtime,
            child,
            right,
            lhs_exp,
            rhs_exp,
            idx,
            hash_table: None,
            per_origin: false,
            right_batches: Vec::new(),
            left_batch: None,
            left_pos: 0,
            right_match_envs: Vec::new(),
            right_match_pos: 0,
        }
    }

    /// Build the probe hash table from the right sub-plan. Each retained batch
    /// keeps its rows in place; the table stores `RightRowRef` positions into
    /// `right_batches` rather than owned `Row`s, so the build side allocates
    /// nothing per row and only matched rows are materialised during probe.
    fn build_hash_table(&mut self) -> Result<FxHashMap<usize, JoinHashTable>, String> {
        let eval = ExprEval::from_runtime(self.runtime);
        // Build on the integer fast path; the first non-integer-valued key
        // promotes the entries gathered so far into the general `Value` table,
        // and the rest of the build continues there. One such pair per origin
        // row when `per_origin`, else just one.
        let new_int_table = || HashMap::with_hasher((*JOIN_HASH_SEED).clone());
        let mut tables: FxHashMap<
            usize,
            (HashMap<i64, BuildSlot, RandomState>, Option<ValueTable>),
        > = FxHashMap::default();

        for result in self.right.by_ref() {
            let batch = result?;
            // The index this batch will occupy in `right_batches` once pushed
            // below; refs point at its rows by that position.
            let batch_ref = self.right_batches.len() as u32;

            // Bulk-evaluate the build key for the whole batch in one shot. For
            // the common `b.attr` shape this is a single columnar attribute
            // fetch yielding a primitive `Column::Ints`, which feeds the integer
            // fast-path table straight from the `i64` slice with no per-row
            // `Value` created or dropped; other shapes fall back to per-row eval
            // inside `eval_batch`. The column is lossless, so routing it below is
            // equivalent to evaluating each key individually.
            let active: Vec<usize> = batch.active_indices().collect();
            let (column, nulls) = eval.eval_batch(self.rhs_exp, &batch, &active)?;

            for (i, &row) in active.iter().enumerate() {
                if nulls.is_null(i) {
                    continue; // NULL never joins (Cypher NULL != NULL).
                }
                let slot = RightRowRef {
                    batch: batch_ref,
                    row: row as u32,
                };
                let origin = if self.per_origin {
                    batch.origin_row(row) as usize
                } else {
                    0
                };
                let (int_table, value_table) = tables
                    .entry(origin)
                    .or_insert_with(|| (new_int_table(), None));
                match value_table {
                    // General path already active: re-materialize the key value.
                    Some(table) => insert_value(table, column.get(i), slot),
                    // All-integer column: key directly on the `i64` — the
                    // build side's hot path (no `Value` box / hash / drop).
                    None => {
                        if let Column::Ints(ints) = &column
                            && ints[i].unsigned_abs() < INT_KEY_LIMIT
                        {
                            int_table.entry(ints[i]).or_default().push(slot);
                        } else {
                            // Heterogeneous keys: honour `Value` numeric equality
                            // (`30.0 == 30`) via `key_as_i64`, otherwise promote the
                            // accumulated integer entries to the general table.
                            let key = column.get(i);
                            if let Some(n) = key_as_i64(&key) {
                                int_table.entry(n).or_default().push(slot);
                            } else {
                                let mut table = promote_int_table(int_table);
                                insert_value(&mut table, key, slot);
                                *value_table = Some(table);
                            }
                        }
                    }
                }
            }
            self.right_batches.push(batch);
        }

        Ok(tables
            .into_iter()
            .map(|(origin, (int_table, value_table))| {
                let table =
                    value_table.map_or_else(|| JoinHashTable::Int(int_table), JoinHashTable::Value);
                (origin, table)
            })
            .collect())
    }

    /// Populate `right_match_envs` with the build-side rows whose key equals
    /// `key`, preserving build insertion order, and reset `right_match_pos`.
    /// Build groups all rows for a given key under a single entry, so almost
    /// always one entry matches and its `RightRowRef`s are materialised
    /// straight into `right_match_envs` from `right_batches`, with no
    /// intermediate ref copy. Several entries match only for the
    /// non-transitive `Int`/`Float` case above 2^53; that path copies their
    /// refs once to merge them back into build order.
    fn fill_matches(
        &mut self,
        key: &Value,
        origin: usize,
    ) {
        self.right_match_envs.clear();
        self.right_match_pos = 0;
        let Some(table) = self.hash_table.as_ref().unwrap().get(&origin) else {
            return;
        };
        let refs = match table {
            // Integer fast path: only integer-valued probe keys can match an
            // all-integer build side; everything else short-circuits.
            JoinHashTable::Int(table) => {
                let Some(n) = key_as_i64(key) else {
                    return;
                };
                table.get(&n)
            }
            // General path: hash to the bucket, then re-check exact equality
            // under three-valued logic (`PartialEq` would report a match for
            // an UNKNOWN comparison; see [`keys_match`]).
            JoinHashTable::Value(table) => {
                let Some(bucket) = table.get(&hash_value(key)) else {
                    return;
                };
                // Usually one entry matches; more only when the build side
                // holds keys `=` cannot group, like `2^53` and `2^53.0`, that
                // both equal this probe key (see [`same_build_key`]).
                let mut entries = bucket.iter().filter(|(k, _)| keys_match(k, key));
                let Some((_, first)) = entries.next() else {
                    return;
                };
                let rest: Vec<&BuildSlot> = entries.map(|(_, refs)| refs).collect();
                // Rows of several entries interleave in the build, so merge
                // them back into build order.
                let merged: SmallVec<[RightRowRef; 1]>;
                let refs: &[RightRowRef] = if rest.is_empty() {
                    first
                } else {
                    merged = std::iter::once(first)
                        .chain(rest)
                        .flatten()
                        .copied()
                        .sorted_by_key(|r| (r.batch, r.row))
                        .collect();
                    &merged
                };
                for slot in refs {
                    let env =
                        BatchRow::new(&self.right_batches[slot.batch as usize], slot.row as usize)
                            .to_owned_row();
                    self.right_match_envs.push(env);
                }
                return;
            }
        };
        let Some(refs) = refs else {
            return;
        };
        for slot in refs {
            let env = BatchRow::new(&self.right_batches[slot.batch as usize], slot.row as usize)
                .to_owned_row();
            self.right_match_envs.push(env);
        }
    }
}

impl<'a> Iterator for ValueHashJoinOp<'a> {
    type Item = Result<Batch<'a>, String>;

    fn next(&mut self) -> Option<Self::Item> {
        // Lazy materialization of right side
        if self.hash_table.is_none() {
            match self.build_hash_table() {
                Ok(tables) => {
                    if tables.values().all(JoinHashTable::is_empty) {
                        return None;
                    }
                    self.hash_table = Some(tables);
                }
                Err(e) => return Some(Err(e)),
            }
        }

        let mut builder = BatchBuilder::new();

        loop {
            let left_len = self.left_batch.as_ref().map_or(0, Batch::len);

            // Drain remaining matches from current left row
            while builder.len() < BATCH_SIZE && self.right_match_pos < self.right_match_envs.len() {
                let mut merged =
                    BatchRow::new(self.left_batch.as_ref().unwrap(), self.left_pos).to_owned_row();
                merged.merge(&self.right_match_envs[self.right_match_pos]);
                builder.push_row(&merged);
                self.right_match_pos += 1;
            }

            // Only advance when this block actually drained a non-empty match
            // set for the current left row. If `right_match_envs` is already
            // empty, a prior `next()` call finished this left row exactly at a
            // BATCH_SIZE boundary (advancing `left_pos` and clearing the
            // matches before returning); advancing again here would skip the
            // following left row.
            if !self.right_match_envs.is_empty()
                && self.right_match_pos >= self.right_match_envs.len()
            {
                self.left_pos += 1;
                self.right_match_envs.clear();
                self.right_match_pos = 0;
            }

            if builder.len() >= BATCH_SIZE {
                return Some(Ok(builder.finish()));
            }

            // Process more left rows
            while self.left_pos < left_len {
                // Inline probe to avoid borrow conflict with self.right_match_envs
                let eval = ExprEval::from_runtime(self.runtime);
                let lhs_idx = self.lhs_exp.root().idx();
                let (key, origin) = {
                    let left_batch = self.left_batch.as_ref().unwrap();
                    let left_row = BatchRow::new(left_batch, self.left_pos);
                    let key = match eval.eval(self.lhs_exp, lhs_idx, Some(&left_row), None) {
                        Ok(k) => k,
                        Err(e) => return Some(Err(e)),
                    };
                    let origin = if self.per_origin {
                        left_batch.origin_row(self.left_pos) as usize
                    } else {
                        0
                    };
                    (key, origin)
                };
                // Cheap top-level early-out; a NULL nested inside a container
                // key is left to `keys_match`, which rejects it for free.
                if matches!(key, Value::Null) {
                    self.left_pos += 1;
                    continue;
                }
                self.fill_matches(&key, origin);
                if self.right_match_envs.is_empty() {
                    self.left_pos += 1;
                    continue;
                }
                // Now drain from right_match
                while builder.len() < BATCH_SIZE
                    && self.right_match_pos < self.right_match_envs.len()
                {
                    let mut merged =
                        BatchRow::new(self.left_batch.as_ref().unwrap(), self.left_pos)
                            .to_owned_row();
                    merged.merge(&self.right_match_envs[self.right_match_pos]);
                    builder.push_row(&merged);
                    self.right_match_pos += 1;
                }
                if self.right_match_pos >= self.right_match_envs.len() {
                    self.left_pos += 1;
                    self.right_match_envs.clear();
                    self.right_match_pos = 0;
                }
                if builder.len() >= BATCH_SIZE {
                    return Some(Ok(builder.finish()));
                }
            }

            // Need more left rows
            self.left_batch = None;
            self.left_pos = 0;

            match self.child.next() {
                Some(Ok(batch)) => {
                    self.left_batch = Some(batch.into_compacted());
                }
                Some(Err(e)) => return Some(Err(e)),
                None => {
                    if builder.is_empty() {
                        return None;
                    }
                    return Some(Ok(builder.finish()));
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use arcstr::ArcStr;
    use std::sync::Arc;

    use super::RightRowRef;
    use super::{ValueTable, hash_value, insert_value, key_as_i64, keys_match, same_build_key};
    use crate::runtime::{ordermap::OrderMap, value::Value};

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

    #[test]
    fn mixed_numeric_keys_stay_apart_inside_paths_and_agree_on_the_hash() {
        let path = |v: Value| Value::Path(Arc::new(std::iter::once(v).collect()));
        let big = 1_i64 << 53;
        let (i, f, i1) = (
            Value::Int(big),
            Value::Float(big as f64),
            Value::Int(big + 1),
        );
        // Int and Float never share a build entry, at any depth ...
        assert!(!same_build_key(&path(i.clone()), &path(f.clone())));
        assert!(same_build_key(&path(i.clone()), &path(i.clone())));
        // ... yet keys `=` equates hash alike, so a probe finds them.
        assert_eq!(hash_value(&path(f.clone())), hash_value(&path(i1)));
        assert_eq!(hash_value(&list(vec![f])), hash_value(&list(vec![i])));
    }

    #[test]
    fn keys_match_requires_a_conclusive_equality() {
        // This is the regression under test: `PartialEq` drops the
        // `DisjointOrNull` flag, so it reports `[1, null] == [1, null]`,
        // which turned an UNKNOWN predicate into a join match.
        let null_list = list(vec![Value::Int(1), Value::Null]);
        assert!(null_list == null_list, "PartialEq is deliberately laxer");
        assert!(!keys_match(&null_list, &null_list));

        // A NULL on only one side is no match either.
        assert!(!keys_match(
            &null_list,
            &list(vec![Value::Int(1), Value::Int(2)])
        ));
        assert!(!keys_match(&Value::Null, &Value::Null));
        assert!(!keys_match(&Value::Null, &Value::Int(1)));

        // Maps whose values are of incomparable types compare FALSE, not TRUE.
        assert!(!keys_match(
            &map(vec![("a", Value::Int(1))]),
            &map(vec![("a", string("1"))])
        ));
        assert!(!keys_match(
            &map(vec![("a", Value::Null)]),
            &map(vec![("a", Value::Null)])
        ));
    }

    #[test]
    fn keys_match_still_accepts_legitimate_joins() {
        // Scalars, including Cypher's cross-type numeric equality.
        assert!(keys_match(&Value::Int(30), &Value::Int(30)));
        assert!(keys_match(&Value::Int(30), &Value::Float(30.0)));
        assert!(!keys_match(&Value::Int(30), &Value::Int(31)));
        assert!(keys_match(&string("a"), &string("a")));
        assert!(!keys_match(&string("a"), &string("b")));

        // NULL-free containers.
        let pair = list(vec![Value::Int(1), Value::Int(2)]);
        assert!(keys_match(&pair, &pair));
        assert!(!keys_match(&pair, &list(vec![Value::Int(1)])));
        assert!(keys_match(&list(vec![]), &list(vec![])));
        let m = map(vec![("a", Value::Int(1)), ("b", string("x"))]);
        assert!(keys_match(&m, &m));
        assert!(!keys_match(&m, &map(vec![("a", Value::Int(1))])));
    }

    #[test]
    fn integer_fast_path_never_sees_a_null_bearing_key() {
        // The `Int` table is matched on the `i64` alone, with no `keys_match`
        // check, so a null-bearing key must never map into it. `key_as_i64`
        // accepts only scalar numerics, which is what guarantees that.
        assert_eq!(key_as_i64(&Value::Int(7)), Some(7));
        assert_eq!(key_as_i64(&Value::Float(7.0)), Some(7));
        assert_eq!(key_as_i64(&Value::Null), None);
        assert_eq!(key_as_i64(&list(vec![Value::Int(1), Value::Null])), None);
        assert_eq!(key_as_i64(&map(vec![("a", Value::Null)])), None);
    }

    /// A key that cannot match itself never enters the table. Otherwise the
    /// build degrades to O(N²): all N such keys hash alike, none groups with
    /// any other under `keys_match`, so each row would append an entry and
    /// rescan the bucket to discover it must.
    #[test]
    fn unmatchable_build_keys_never_enter_the_table() {
        let mut table = ValueTable::default();
        for row in 0..64 {
            let slot = RightRowRef { batch: 0, row };
            insert_value(&mut table, list(vec![Value::Int(1), Value::Null]), slot);
            insert_value(&mut table, map(vec![("k", Value::Null)]), slot);
            insert_value(&mut table, Value::Null, slot);
        }
        assert!(table.is_empty());

        // A matchable key still groups its repeats under one entry.
        for row in 0..64 {
            insert_value(
                &mut table,
                list(vec![Value::Int(1), Value::Int(2)]),
                RightRowRef { batch: 0, row },
            );
        }
        let entries: usize = table.values().map(Vec::len).sum();
        assert_eq!(entries, 1);
        assert_eq!(table.values().next().unwrap()[0].1.len(), 64);
    }

    /// Above 2^53 `=` compares an `Int` with a `Float` through `as f64`, so it
    /// is not exact integer equality there (#3018).
    #[test]
    fn int_float_keys_above_2_pow_53_follow_cypher_equality() {
        let two53 = 1i64 << 53;
        let (int_lo, int_hi, float) = (
            Value::Int(two53),
            Value::Int(two53 + 1),
            Value::Float(two53 as f64),
        );
        // `=`-equal keys must hash alike ...
        assert!(keys_match(&int_hi, &float));
        assert_eq!(hash_value(&int_hi), hash_value(&float));
        assert_eq!(hash_value(&int_lo), hash_value(&float));
        // ... stay off the exact integer table ...
        assert_eq!(key_as_i64(&int_lo), None);
        assert_eq!(key_as_i64(&float), None);
        assert_eq!(key_as_i64(&Value::Int(two53 - 1)), Some(two53 - 1));
        assert_eq!(
            key_as_i64(&Value::Float((two53 - 1) as f64)),
            Some(two53 - 1)
        );
        // ... and never share a build entry across Int and Float, since `=`
        // is not transitive there (2^53 = 2^53.0 = 2^53 + 1, 2^53 <> 2^53 + 1).
        assert!(!same_build_key(&int_lo, &float));
        assert!(!same_build_key(
            &list(vec![int_lo.clone()]),
            &list(vec![float.clone()])
        ));
        assert!(same_build_key(&int_lo, &Value::Int(two53)));

        let mut table = ValueTable::default();
        for (row, key) in [int_lo, float, int_hi].into_iter().enumerate() {
            insert_value(
                &mut table,
                key,
                RightRowRef {
                    batch: 0,
                    row: row as u32,
                },
            );
        }
        let entries: usize = table.values().map(Vec::len).sum();
        assert_eq!(entries, 3);
    }

    /// `Int(i64::MAX)` rounds to `2^63` as an `f64`, which is out of `i64`
    /// range: it still has to hash with the `Float` it is `=` to.
    #[test]
    fn int_max_hashes_with_the_float_it_equals() {
        let float = Value::Float(i64::MAX as f64);
        assert!(keys_match(&Value::Int(i64::MAX), &float));
        assert_eq!(hash_value(&Value::Int(i64::MAX)), hash_value(&float));
        assert_eq!(
            hash_value(&Value::Int(i64::MIN)),
            hash_value(&Value::Float(i64::MIN as f64))
        );
    }
}
