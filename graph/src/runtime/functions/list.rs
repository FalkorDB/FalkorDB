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
use crate::runtime::{runtime::Runtime, value::Value};
use arcstr::ArcStr;
use itertools::Itertools;
use rustc_hash::FxHashMap;
use smallvec::SmallVec;
use std::collections::{HashSet, hash_map::RandomState};
use std::hash::{BuildHasher, Hash, Hasher};
use std::sync::Arc;
use thin_vec::{ThinVec, thin_vec};

const DEDUP_LINEAR_LIMIT: usize = 16;

fn hash_dedup_value(
    value: &Value,
    state: &mut impl Hasher,
) {
    match value {
        // Mixed numeric equality rounds integers to f64. Keep exact integer
        // equality (and non-reflexive NaN comparisons) in the bucket check.
        Value::Int(n) => hash_dedup_value(&Value::Float(*n as f64), state),
        Value::Float(n) => {
            0_u8.hash(state);
            (if *n == 0.0 { 0 } else { n.to_bits() }).hash(state);
        }
        Value::VecF32(items) => {
            5_u8.hash(state);
            items.len().hash(state);
            for &item in items.iter() {
                (if item == 0.0 { 0 } else { item.to_bits() }).hash(state);
            }
        }
        Value::Point(point) => {
            6_u8.hash(state);
            for coord in [point.latitude, point.longitude] {
                (if coord == 0.0 { 0 } else { coord.to_bits() }).hash(state);
            }
        }
        Value::List(items) | Value::Path(items) => {
            (if matches!(value, Value::List(_)) {
                1_u8
            } else {
                2
            })
            .hash(state);
            items.len().hash(state);
            for item in items.iter() {
                hash_dedup_value(item, state);
            }
        }
        // Map comparison can return Equal at a null or disjoint member
        // without comparing later values. Only the keys must match.
        Value::Map(map) => {
            3_u8.hash(state);
            map.len().hash(state);
            for key in map.keys().sorted_unstable() {
                key.hash(state);
            }
        }
        other => {
            4_u8.hash(state);
            other.hash(state);
        }
    }
}

fn dedup_list(values: &[Value]) -> ThinVec<Value> {
    let mut result = ThinVec::new();
    if values.len() <= DEDUP_LINEAR_LIMIT {
        for value in values {
            if !result.contains(value) {
                result.push(value.clone());
            }
        }
    } else if values.iter().all(|value| matches!(value, Value::Int(_))) {
        let mut seen = HashSet::new();
        for value in values {
            let Value::Int(n) = value else { unreachable!() };
            if seen.insert(*n) {
                result.push(value.clone());
            }
        }
    } else {
        let hash_builder = RandomState::new();
        let mut seen = FxHashMap::<u64, SmallVec<[&Value; 1]>>::default();
        for value in values {
            let mut hasher = hash_builder.build_hasher();
            hash_dedup_value(value, &mut hasher);
            let bucket = seen.entry(hasher.finish()).or_default();
            if !bucket.contains(&value) {
                bucket.push(value);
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
                    if !allow_dup && vs.contains(&val) {
                        return Ok(Value::List(Arc::clone(vs)));
                    }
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
                        let mut seen: ThinVec<Value> = vs.iter().cloned().collect();
                        let mut filtered = ThinVec::new();
                        for v in vals.iter() {
                            if !seen.contains(v) {
                                seen.push(v.clone());
                                filtered.push(v.clone());
                            }
                        }
                        filtered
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
                Value::List(vs) => Ok(Value::List(Arc::new(dedup_list(vs)))),
                _ => unreachable!(),
            }
        }
    );
}

#[cfg(test)]
mod tests {
    use super::{DEDUP_LINEAR_LIMIT, dedup_list, remove_span};
    use crate::runtime::value::Value;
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
            assert_eq!(&dedup_list(&values)[..], expected);
        }
    }

    #[test]
    fn dedup_hash_preserves_non_transitive_numeric_and_map_equality() {
        let int = 1_i64 << 53;
        let nested = |value| Value::List(Arc::new(thin_vec![value]));
        let map = |a, b| {
            Value::Map(Arc::new(
                [("a".into(), a), ("b".into(), b)].into_iter().collect(),
            ))
        };
        let mut values = vec![Value::Bool(false); DEDUP_LINEAR_LIMIT + 1];
        values.extend([
            Value::Int(int),
            Value::Float(int as f64),
            Value::Int(int + 1),
            nested(Value::Int(int + 1)),
            nested(Value::Float(int as f64)),
            map(Value::Null, Value::Int(1)),
            map(Value::Int(0), Value::Int(2)),
            Value::Float(-0.0),
            Value::Int(0),
            Value::Float(f64::NAN),
            Value::Float(f64::NAN),
        ]);
        let result = dedup_list(&values);
        assert!(matches!(result[..], [
            Value::Bool(false), Value::Int(a), Value::Int(b), Value::List(_),
            Value::Map(_), Value::Float(zero), Value::Float(nan1), Value::Float(nan2)
        ] if a == int && b == int + 1 && zero.is_sign_negative() && nan1.is_nan() && nan2.is_nan()));
    }

    #[test]
    fn dedup_hash_preserves_signed_zero_in_vectors() {
        let mut values = vec![Value::Int(0); DEDUP_LINEAR_LIMIT];
        values.extend([
            Value::VecF32(Arc::new(thin_vec![-0.0])),
            Value::VecF32(Arc::new(thin_vec![0.0])),
        ]);
        let result = dedup_list(&values);
        assert!(
            matches!(&result[..], [Value::Int(0), Value::VecF32(vector)] if vector[0].is_sign_negative())
        );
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
