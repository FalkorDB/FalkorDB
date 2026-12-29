//! Spatial and vector functions.
//!
//! Functions for working with geographic points and dense float vectors.
//!
//! ```text
//!  Cypher                                Function                  Returns     Notes
//! ──────────────────────────────────────────────────────────────────────────────────
//!  vecf32(list)                          vecf32()                  VecF32      dense f32 vector from numeric list
//!  vec.euclideanDistance(v1, v2)         vec.euclideanDistance()   Float       L2 distance, sqrt(sum((a-b)^2))
//!  vec.cosineDistance(v1, v2)            vec.cosineDistance()      Float       1 - cos_similarity (matches RediSearch)
//!  point({lat, lon})                     point()                   Point       validates lat/lon ranges
//!  distance(p1, p2)                      distance()                Float       Haversine great-circle distance (m)
//! ```
//!
//! `point()` reads `latitude` and `longitude` fields from a Map and
//! constructs a validated `Point`.  `distance()` delegates to
//! `Point::distance()` which computes the Haversine formula.
//!
//! The two `vec.*` distance functions both:
//! - Propagate `Null` if either operand is `Null`.
//! - Reject inputs of mismatched dimension with `"Vector dimension mismatch"`.
//! - Are pinned by `tests/flow/test_vecsim.py::test01_vector_distance`.

use std::convert::Infallible;

use super::{FnType, Functions, Type};
use crate::runtime::{
    runtime::Runtime,
    value::{Point, SharedVector, Value},
    vec_distance,
};

/// Build a point from the `latitude` / `longitude` entries of its map, with
/// C's checks and messages: exactly two keys, both present, both numeric, both
/// in range. `None` is a key the map lacks; `Some(Null)` is one set to `null`.
fn point_from_map_entries(
    key_count: usize,
    latitude: Option<&Value>,
    longitude: Option<&Value>,
) -> Result<Value, String> {
    if key_count != 2 {
        return Err(String::from(
            "A point map should have 2 elements, latitude and longitude",
        ));
    }
    let latitude = latitude.ok_or("Did not find 'latitude' value in point map")?;
    let longitude = longitude.ok_or("Did not find 'longitude' value in point map")?;
    let (Some(latitude), Some(longitude)) = (numeric(latitude), numeric(longitude)) else {
        return Err(String::from(
            "'latitude' and 'longitude' values in point map were not both valid numerics",
        ));
    };
    // C lets a NaN through (it fails neither side of the range test); a point is
    // kept a real coordinate here. An infinity fails the range test, as in C.
    // Ranges are checked before narrowing to `f32`, as C does, so a value just
    // past a bound is not rounded onto it.
    match (latitude, longitude) {
        (lat, _) if lat.is_nan() => Err(String::from("latitude must be a finite number, got NaN")),
        (_, lon) if lon.is_nan() => Err(String::from("longitude must be a finite number, got NaN")),
        (-90.0..=90.0, -180.0..=180.0) => {
            Ok(Value::Point(Point::new(latitude as f32, longitude as f32)))
        }
        (-90.0..=90.0, _) => Err(String::from(
            "longitude should be within the -180 to 180 range",
        )),
        _ => Err(String::from(
            "latitude should be within the -90 to 90 range",
        )),
    }
}

const fn numeric(value: &Value) -> Option<f64> {
    match value {
        Value::Float(f) => Some(*f),
        Value::Int(i) => Some(*i as f64),
        _ => None,
    }
}

/// Build a vecf32 from numeric elements. A finite element past the f32
/// range errors instead of silently narrowing to infinity; an element
/// that is already infinite or NaN passes through, as in C.
fn vecf32_from_elements(elements: &[Value]) -> Result<Value, String> {
    for v in elements {
        let Some(n) = numeric(v) else {
            return Err("vecf32 expects an array of numbers".to_string());
        };
        if n.is_finite() && (n as f32).is_infinite() {
            return Err(format!("vecf32 element {n:e} is outside the f32 range"));
        }
    }
    let Ok(vector) = SharedVector::try_from_fn(elements.len(), |i| {
        Ok::<_, Infallible>(elements[i].get_numeric() as f32)
    });
    Ok(Value::VecF32(vector))
}

pub fn register(funcs: &mut Functions) {
    cypher_fn!(funcs, "vecf32",
        args: [Type::union([
            Type::List(Box::new(Type::Any)),
            Type::Null,
        ])],
        ret: Type::union([Type::VecF32, Type::Null]),
        fn vecf32(_, args) {
            match args.first() {
                Some(Value::List(vec)) => vecf32_from_elements(vec),
                Some(Value::Null) => Ok(Value::Null),
                _ => unreachable!(),
            }
        }
    );

    cypher_fn!(funcs, "point",
        args: [Type::union([Type::Map, Type::Null])],
        ret: Type::union([Type::Point, Type::Null]),
        fn point(_, args) {
            let mut iter = args.iter();
            match iter.next() {
                Some(Value::Map(map)) => point_from_map_entries(
                    map.len(),
                    map.get_str("latitude"),
                    map.get_str("longitude"),
                ),
                Some(Value::Null) => Ok(Value::Null),
                _ => unreachable!(),
            }
        }
    );

    cypher_fn!(funcs, "distance",
        args: [
            Type::union([Type::Point, Type::Null]),
            Type::union([Type::Point, Type::Null]),
        ],
        ret: Type::union([Type::Float, Type::Null]),
        fn distance(_, args) {
            let mut iter = args.iter();
            match (iter.next(), iter.next()) {
                (Some(Value::Point(p1)), Some(Value::Point(p2))) => Ok(Value::Float(p1.distance(p2))),
                (Some(Value::Null), _) | (_, Some(Value::Null)) => Ok(Value::Null),
                _ => unreachable!(),
            }
        }
    );

    cypher_fn!(funcs, "vec.euclideanDistance",
        args: [
            Type::union([Type::VecF32, Type::Null]),
            Type::union([Type::VecF32, Type::Null]),
        ],
        ret: Type::union([Type::Float, Type::Null]),
        fn vec_euclidean_distance(_, args) {
            let mut iter = args.iter();
            match (iter.next(), iter.next()) {
                (Some(Value::VecF32(a)), Some(Value::VecF32(b))) => {
                    if a.len() != b.len() {
                        return Err(format!(
                            "Vector dimension mismatch, expected {} but got {}",
                            a.len(), b.len()
                        ));
                    }
                    // SIMD path delegates to `simsimd` (AVX-512 / AVX2 /
                    // NEON / scalar runtime dispatch). `None` only on
                    // length mismatch, ruled out above.
                    Ok(Value::Float(vec_distance::euclidean(a, b).unwrap_or(0.0)))
                }
                (Some(Value::Null), _) | (_, Some(Value::Null)) => Ok(Value::Null),
                _ => unreachable!(),
            }
        }
    );

    // Cosine *distance* — `1 - cosine_similarity`. Matches RediSearch's
    // `COSINE` metric so the value the user sees from `vec.cosineDistance`
    // and from `db.idx.vector.queryNodes(... COSINE ...)` agree.
    cypher_fn!(funcs, "vec.cosineDistance",
        args: [
            Type::union([Type::VecF32, Type::Null]),
            Type::union([Type::VecF32, Type::Null]),
        ],
        ret: Type::union([Type::Float, Type::Null]),
        fn vec_cosine_distance(_, args) {
            let mut iter = args.iter();
            match (iter.next(), iter.next()) {
                (Some(Value::VecF32(a)), Some(Value::VecF32(b))) => {
                    if a.len() != b.len() {
                        return Err(format!(
                            "Vector dimension mismatch, expected {} but got {}",
                            a.len(), b.len()
                        ));
                    }
                    Ok(Value::Float(vec_distance::cosine(a, b).unwrap_or(1.0)))
                }
                (Some(Value::Null), _) | (_, Some(Value::Null)) => Ok(Value::Null),
                _ => unreachable!(),
            }
        }
    );
}

#[cfg(test)]
mod vecf32_range_tests {
    use super::*;

    fn elements(values: &[f64]) -> Vec<Value> {
        values.iter().map(|v| Value::Float(*v)).collect()
    }

    #[test]
    fn finite_past_f32_range_errors() {
        for v in [1e39, -1e39, 3.5e38] {
            let err = vecf32_from_elements(&elements(&[1.0, v])).unwrap_err();
            assert!(err.contains("outside the f32 range"), "{err}");
        }
    }

    #[test]
    fn in_range_and_non_finite_pass() {
        for v in [
            3.4e38,
            3.4028235e38,
            f64::from(f32::MAX),
            f64::INFINITY,
            f64::NAN,
        ] {
            assert!(vecf32_from_elements(&elements(&[v])).is_ok(), "{v}");
        }
    }
}
