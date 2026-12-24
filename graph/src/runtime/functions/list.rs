//! List operations.
//!
//! Functions that inspect or transform `List` values.  `Null` inputs
//! propagate as `Null` outputs.
//!
//! ```text
//!  Cypher                              Function                  Returns
//! ──────────────────────────────────────────────────────────────────────────
//!  size(x)                             size()                    Int
//!  head(list)                          head()                    first elem or Null
//!  last(list)                          last()                    last elem or Null
//!  tail(list)                          tail()                    list[1..]
//!  reverse(x)                          reverse()                 reversed list/str
//!  list.remove(list, idx [,count])     list_remove()             list without elements
//!  list.sort(list [,ascending?])       list_sort()               sorted list
//!  list.insert(list, idx, val [,dup?]) list_insert()             list with val inserted
//!  list.insertListElements(l1,l2,i,..) list_insert_list_elements() merged list
//!  list.dedup(list)                    list_dedup()              deduplicated list
//! ```
//!
//! The `list.*` functions follow the FalkorDB extension namespace.
//! `list.insert` and `list.insertListElements` accept an optional
//! `allowDuplicate` boolean (default `true`).  Negative indices are
//! normalised relative to the list length.

use super::{FnType, Functions, Type};
use crate::runtime::{
    runtime::Runtime,
    value::{CompareValue, DisjointOrNull, Value, check_nesting},
};
use ahash::RandomState;
use arcstr::ArcStr;
use std::cmp::Ordering;
use std::collections::HashSet;
use std::hash::{Hash, Hasher};
use std::sync::Arc;
use thin_vec::{ThinVec, thin_vec};

const DEDUP_LINEAR_LIMIT: usize = 16;

/// Elements made of more values than this are not hashed. A list can hold the
/// same list twice, so forty small ones can spell out 2^40 values.
const DEDUP_HASH_LIMIT: usize = 4096;

/// Takes one from `budget` for `value` and each value nested in it. `false`, and
/// no further walk, once it runs out.
fn within_budget(
    value: &Value,
    budget: &mut usize,
) -> bool {
    let Some(left) = budget.checked_sub(1) else {
        return false;
    };
    *budget = left;
    match value {
        Value::List(items) | Value::Path(items) => {
            items.iter().all(|item| within_budget(item, budget))
        }
        Value::Map(map) => map.values().all(|item| within_budget(item, budget)),
        _ => true,
    }
}

/// A list element as `list.dedup` compares it: [`Value::hash`] with
/// [`Value::sort_cmp`] equality, the pair grouping and DISTINCT use. `Value::eq`
/// won't do: it is not an equivalence, and calls `{a: null, b: 1}` and
/// `{a: 0, b: 2}` equal.
struct DedupKey<'a>(&'a Value);

impl PartialEq for DedupKey<'_> {
    fn eq(
        &self,
        other: &Self,
    ) -> bool {
        self.0.sort_cmp(other.0).is_eq()
    }
}

impl Eq for DedupKey<'_> {}

impl Hash for DedupKey<'_> {
    fn hash<H: Hasher>(
        &self,
        state: &mut H,
    ) {
        // Equal elements hold equally many values, so either both are over the
        // limit or neither is. Those over it share a bucket.
        let mut budget = DEDUP_HASH_LIMIT;
        if within_budget(self.0, &mut budget) {
            self.0.hash(state);
        }
    }
}

/// The elements of `values` that `existing` does not hold, each once, in order.
/// Short lists are scanned, which needs no table.
fn distinct_from(
    existing: &[Value],
    values: &[Value],
) -> ThinVec<Value> {
    let mut result = ThinVec::<Value>::new();
    if existing.len() + values.len() <= DEDUP_LINEAR_LIMIT {
        for value in values {
            let mut kept = existing.iter().chain(result.iter());
            if !kept.any(|kept| kept.sort_cmp(value).is_eq()) {
                result.push(value.clone());
            }
        }
    } else {
        let mut seen = HashSet::with_hasher(RandomState::new());
        seen.extend(existing.iter().map(DedupKey));
        for value in values {
            if seen.insert(DedupKey(value)) {
                result.push(value.clone());
            }
        }
    }
    result
}

/// The `start..end` span `list.remove(list, idx, count)` drops from a list of
/// `len` elements: a negative `idx` counts from the end, and the span is
/// clamped to the list. `None` (nothing removed) when `idx` is out of range
/// or `count` is not positive.
fn remove_span(
    len: usize,
    idx: i64,
    count: i64,
) -> Option<(usize, usize)> {
    let len_i = len as i64;
    let normalized = if idx < 0 { len_i + idx } else { idx };
    if normalized < 0 || normalized >= len_i || count <= 0 {
        return None;
    }
    // `normalized + count` can exceed `i64::MAX` for a huge `count`.
    let end = (normalized.saturating_add(count) as usize).min(len);
    Some((normalized as usize, end))
}

pub fn register(funcs: &mut Functions) {
    cypher_fn!(funcs, "size",
        args: [Type::union([
            Type::List(Box::new(Type::Any)),
            Type::String,
            Type::Null,
        ])],
        ret: Type::union([Type::Int, Type::Null]),
        fn size(_, args) {
            match &args[0] {
                Value::String(s) => Ok(Value::Int(s.chars().count() as i64)),
                Value::List(v) => Ok(Value::Int(v.len() as i64)),
                Value::Null => Ok(Value::Null),
                _ => unreachable!(),
            }
        }
    );

    cypher_fn!(funcs, "head",
        args: [Type::union([
            Type::List(Box::new(Type::Any)),
            Type::Null,
        ])],
        ret: Type::Any,
        fn head(_, args) {
            match &args[0] {
                Value::List(v) => {
                    if v.is_empty() {
                        Ok(Value::Null)
                    } else {
                        Ok(v[0].clone())
                    }
                }
                Value::Null => Ok(Value::Null),
                _ => unreachable!(),
            }
        }
    );

    cypher_fn!(funcs, "last",
        args: [Type::union([
            Type::List(Box::new(Type::Any)),
            Type::Null,
        ])],
        ret: Type::Any,
        fn last(_, args) {
            match &args[0] {
                Value::List(v) => Ok(v.last().cloned().unwrap_or(Value::Null)),
                Value::Null => Ok(Value::Null),
                _ => unreachable!(),
            }
        }
    );

    cypher_fn!(funcs, "tail",
        args: [Type::union([
            Type::List(Box::new(Type::Any)),
            Type::Null,
        ])],
        ret: Type::Any,
        fn tail(_, args) {
            match &args[0] {
                Value::List(v) => {
                    if v.is_empty() {
                        Ok(Value::List(Arc::new(thin_vec![])))
                    } else {
                        Ok(Value::List(Arc::new(v[1..].iter().cloned().collect::<ThinVec<_>>())))
                    }
                }
                Value::Null => Ok(Value::Null),
                _ => unreachable!(),
            }
        }
    );

    cypher_fn!(funcs, "reverse",
        args: [Type::union([
            Type::List(Box::new(Type::Any)),
            Type::String,
            Type::Null,
        ])],
        ret: Type::union([
            Type::List(Box::new(Type::Any)),
            Type::String,
            Type::Null,
        ]),
        fn reverse(_, args) {
            match &args[0] {
                Value::List(v) => {
                    let mut v = Arc::clone(v);
                    Arc::make_mut(&mut v).reverse();
                    Ok(Value::List(v))
                }
                Value::String(s) => Ok(Value::String(ArcStr::from(s.chars().rev().collect::<String>()))),
                Value::Null => Ok(Value::Null),
                _ => unreachable!(),
            }
        }
    );

    // list.remove(list, index, count?)
    // Removes `count` (default 1) elements starting at `index`.
    cypher_fn!(funcs, "list.remove",
        args: [
            Type::union([Type::List(Box::new(Type::Any)), Type::Null]),
            Type::Int,
            Type::Optional(Box::new(Type::Int)),
        ],
        ret: Type::union([Type::List(Box::new(Type::Any)), Type::Null]),
        fn list_remove(_, args) {
            let list = args.first();
            let index = args.get(1);
            let count = args.get(2);

            match list {
                Some(Value::Null) => Ok(Value::Null),
                Some(Value::List(vs)) => {
                    let Some(&Value::Int(idx)) = index else { return Ok(Value::Null) };
                    let count = match count {
                        Some(&Value::Int(c)) => c,
                        None => 1,
                        _ => return Ok(Value::Null),
                    };
                    let Some((start, end)) = remove_span(vs.len(), idx, count) else {
                        return Ok(Value::List(Arc::clone(vs)));
                    };
                    let mut result = ThinVec::with_capacity(vs.len() - (end - start));
                    result.extend_from_slice(&vs[..start]);
                    result.extend_from_slice(&vs[end..]);
                    Ok(Value::List(Arc::new(result)))
                }
                _ => unreachable!(),
            }
        }
    );

    // list.sort(list, ascending?)
    // Sorts elements. Default ascending=true.
    cypher_fn!(funcs, "list.sort",
        args: [
            Type::union([Type::List(Box::new(Type::Any)), Type::Null]),
            Type::Optional(Box::new(Type::Bool)),
        ],
        ret: Type::union([Type::List(Box::new(Type::Any)), Type::Null]),
        fn list_sort(_, args) {
            let list = args.first();
            let ascending = args.get(1);

            match list {
                Some(Value::Null) => Ok(Value::Null),
                Some(Value::List(vs)) => {
                    let asc = match ascending {
                        Some(&Value::Bool(b)) => b,
                        None => true,
                        _ => return Ok(Value::Null),
                    };
                    let mut sorted: ThinVec<Value> = vs.iter().cloned().collect();
                    sorted.sort_by(Value::sort_cmp);
                    if !asc {
                        sorted.reverse();
                    }
                    Ok(Value::List(Arc::new(sorted)))
                }
                _ => unreachable!(),
            }
        }
    );

    // list.insert(list, index, value, allowDuplicate?)
    // Inserts a single value at index. Default allowDuplicate=true.
    cypher_fn!(funcs, "list.insert",
        args: [
            Type::union([Type::List(Box::new(Type::Any)), Type::Null]),
            Type::Int,
            Type::Any,
            Type::Optional(Box::new(Type::Bool)),
        ],
        ret: Type::union([Type::List(Box::new(Type::Any)), Type::Null]),
        fn list_insert(_, args) {
            let list = args.first();
            let index = args.get(1);
            let value = args.get(2);
            let allow_dup = args.get(3);

            match list {
                Some(Value::Null) => Ok(Value::Null),
                Some(Value::List(vs)) => {
                    let Some(&Value::Int(idx)) = index else { return Ok(Value::Null) };
                    let val = match value {
                        Some(Value::Null) | None => return Ok(Value::List(Arc::clone(vs))),
                        Some(v) => v.clone(),
                    };
                    let allow_dup = match allow_dup {
                        Some(&Value::Bool(b)) => b,
                        None => true,
                        _ => return Ok(Value::Null),
                    };
                    let len = vs.len() as i64;
                    // Normalize negative index: -1 means after last
                    let normalized = if idx < 0 { len + idx + 1 } else { idx };
                    // Out of range: return original
                    if normalized < 0 || normalized > len {
                        return Ok(Value::List(Arc::clone(vs)));
                    }
                    // A duplicate is an element `=` the value: not one whose
                    // comparison is NULL, as it is for `[null] = [null]`.
                    let is_dup = |v: &Value| {
                        v.compare_value(&val) == (Ordering::Equal, DisjointOrNull::None)
                    };
                    if !allow_dup && vs.iter().any(is_dup) {
                        return Ok(Value::List(Arc::clone(vs)));
                    }
                    // Checked only where a list is built: an index out of
                    // range or a duplicate returns the list as it was.
                    check_nesting([&val])?;
                    let pos = normalized as usize;
                    let mut result = ThinVec::with_capacity(vs.len() + 1);
                    result.extend_from_slice(&vs[..pos]);
                    result.push(val);
                    result.extend_from_slice(&vs[pos..]);
                    Ok(Value::List(Arc::new(result)))
                }
                _ => unreachable!(),
            }
        }
    );

    // list.insertListElements(list, list2, index, allowDuplicate?)
    // Inserts all elements of list2 at index. Default allowDuplicate=true.
    cypher_fn!(funcs, "list.insertListElements",
        args: [
            Type::union([Type::List(Box::new(Type::Any)), Type::Null]),
            Type::union([Type::List(Box::new(Type::Any)), Type::Null]),
            Type::Int,
            Type::Optional(Box::new(Type::Bool)),
        ],
        ret: Type::union([Type::List(Box::new(Type::Any)), Type::Null]),
        fn list_insert_list_elements(_, args) {
            let list = args.first();
            let list2 = args.get(1);
            let index = args.get(2);
            let allow_dup = args.get(3);

            match list {
                Some(Value::Null) => Ok(Value::Null),
                Some(Value::List(vs)) => {
                    let vals = match list2 {
                        Some(Value::Null) | None => return Ok(Value::List(Arc::clone(vs))),
                        Some(Value::List(v)) => v,
                        _ => unreachable!(),
                    };
                    let Some(&Value::Int(idx)) = index else { return Ok(Value::Null) };
                    let allow_dup = match allow_dup {
                        Some(&Value::Bool(b)) => b,
                        None => true,
                        _ => return Ok(Value::Null),
                    };
                    let len = vs.len() as i64;
                    let normalized = if idx < 0 { len + idx + 1 } else { idx };
                    if normalized < 0 || normalized > len {
                        return Ok(Value::List(Arc::clone(vs)));
                    }
                    let pos = normalized as usize;
                    // Filter for duplicates if needed
                    let to_insert: ThinVec<Value> = if allow_dup {
                        vals.iter().cloned().collect()
                    } else {
                        distinct_from(vs, vals)
                    };
                    let mut result = ThinVec::with_capacity(vs.len() + to_insert.len());
                    result.extend_from_slice(&vs[..pos]);
                    result.extend(to_insert);
                    result.extend_from_slice(&vs[pos..]);
                    Ok(Value::List(Arc::new(result)))
                }
                _ => unreachable!(),
            }
        }
    );

    // list.dedup(list)
    // Removes duplicate elements, preserving order.
    cypher_fn!(funcs, "list.dedup",
        args: [Type::union([Type::List(Box::new(Type::Any)), Type::Null])],
        ret: Type::union([Type::List(Box::new(Type::Any)), Type::Null]),
        fn list_dedup(_, args) {
            match &args[0] {
                Value::Null => Ok(Value::Null),
                Value::List(vs) => Ok(Value::List(Arc::new(distinct_from(&[], vs)))),
                _ => unreachable!(),
            }
        }
    );
}

#[cfg(test)]
mod tests {
    use super::{DEDUP_HASH_LIMIT, DEDUP_LINEAR_LIMIT, distinct_from, remove_span};
    use crate::runtime::value::{SharedVector, Value};
    use std::sync::Arc;
    use thin_vec::thin_vec;

    #[test]
    fn dedup_preserves_first_occurrences_across_cutoff() {
        for size in [
            0,
            DEDUP_LINEAR_LIMIT - 1,
            DEDUP_LINEAR_LIMIT,
            DEDUP_LINEAR_LIMIT + 1,
            4096,
        ] {
            let values: Vec<_> = (0..size)
                .rev()
                .map(|i| Value::Int((i / 2) as i64))
                .collect();
            let expected: Vec<_> = (0..size.div_ceil(2))
                .rev()
                .map(|i| Value::Int(i as i64))
                .collect();
            assert_eq!(&distinct_from(&[], &values)[..], expected);
        }
    }

    /// Duplicates are decided as DISTINCT decides them (and as C does), and the
    /// same way below and above the cutoff.
    #[test]
    fn dedup_agrees_with_grouping_equality() {
        let int = 1_i64 << 53;
        let list = |value| Value::List(Arc::new(thin_vec![value]));
        let vector = |value| Value::VecF32(SharedVector::new(&[value]));
        let map = |a, b| {
            Value::Map(Arc::new(
                [("a".into(), a), ("b".into(), b)].into_iter().collect(),
            ))
        };
        let same = [
            (Value::Null, Value::Null),
            (Value::Int(1), Value::Float(1.0)),
            (Value::Int(0), Value::Float(-0.0)),
            (Value::Float(f64::NAN), Value::Float(-f64::NAN)),
            (list(Value::Null), list(Value::Null)),
            (list(Value::Int(1)), list(Value::Float(1.0))),
            (vector(f32::NAN), vector(f32::NAN)),
            (
                map(Value::Null, Value::Int(1)),
                map(Value::Null, Value::Float(1.0)),
            ),
        ];
        let distinct = [
            (Value::Float(int as f64), Value::Int(int + 1)),
            (list(Value::Float(int as f64)), list(Value::Int(int + 1))),
            (vector(0.0), vector(-0.0)),
            (
                map(Value::Null, Value::Int(1)),
                map(Value::Int(0), Value::Int(2)),
            ),
        ];
        for (pairs, kept) in [(&same[..], 1), (&distinct[..], 2)] {
            for (a, b) in pairs {
                for padding in [0, DEDUP_LINEAR_LIMIT] {
                    let mut values = vec![Value::Bool(false); padding];
                    values.extend([a.clone(), b.clone()]);
                    let result = distinct_from(&[], &values);
                    assert_eq!(
                        result.len(),
                        kept + usize::from(padding > 0),
                        "{a:?} and {b:?} after {padding} others"
                    );
                }
            }
        }
    }

    /// An element over the hash limit is not hashed, and is still kept once.
    #[test]
    fn dedup_tells_large_elements_apart() {
        let ints = |first, len: usize| {
            let rest = std::iter::repeat_n(Value::Int(0), len - 1);
            let items = std::iter::once(Value::Int(first)).chain(rest);
            Value::List(Arc::new(items.collect()))
        };
        // a list of `len` integers holds `len + 1` values
        for len in [DEDUP_HASH_LIMIT - 1, DEDUP_HASH_LIMIT] {
            let values: Vec<_> = (0..40).map(|i| ints(i % 3, len)).collect();
            assert_eq!(distinct_from(&[], &values)[..], values[..3]);
            assert_eq!(distinct_from(&values[..1], &values)[..], values[1..3]);
        }
    }

    /// `[x, x]` forty times over is forty lists, and 2^40 values to walk.
    #[test]
    fn dedup_does_not_walk_shared_lists_again_and_again() {
        let mut shared = Value::List(Arc::new(thin_vec![Value::Int(1)]));
        for _ in 0..40 {
            shared = Value::List(Arc::new(thin_vec![shared.clone(), shared]));
        }
        let mut values = vec![Value::Bool(false); DEDUP_LINEAR_LIMIT];
        values.extend([shared.clone(), shared.clone()]);
        assert_eq!(distinct_from(&[], &values).len(), 2);
        assert!(distinct_from(&values, &[]).is_empty());
        // in two lists of one, so that only what they hold is shared
        let wrap = |v: &Value| Value::List(Arc::new(thin_vec![v.clone()]));
        assert_eq!(distinct_from(&[], &[wrap(&shared), wrap(&shared)]).len(), 1);
    }

    #[test]
    fn remove_span_clamps_huge_count() {
        assert_eq!(remove_span(3, 1, i64::MAX), Some((1, 3)));
        assert_eq!(remove_span(3, -1, i64::MAX), Some((2, 3)));
        assert_eq!(remove_span(3, 0, 2), Some((0, 2)));
        assert_eq!(remove_span(3, 3, 1), None);
        assert_eq!(remove_span(3, i64::MIN, 1), None);
        assert_eq!(remove_span(3, 1, 0), None);
    }
}
