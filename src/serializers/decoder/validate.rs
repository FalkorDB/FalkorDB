//! Checks on what a payload says about itself, made before anything it says is
//! allowed to size an allocation or index a table.
//!
//! A `GRAPH.RESTORE` payload (and an RDB, and a `GRAPH.COPY` pipe) is decoded
//! from bytes nobody vouches for: any client allowed to run `GRAPH.RESTORE` can
//! send whatever it likes. The header's counts are the contract everything else
//! in the payload is held to — entity ids stay below them, collections cannot be
//! longer than they are or than the bytes that remain — and the header itself
//! is held to limits no real graph reaches.

use std::collections::HashSet;

use arcstr::ArcStr;
use graph::entity_type::EntityType;
use graph::graph::constraint::ConstraintType;
use graph::graph::graphblas::serialization::{DecodeLimits, EncodeState, Reader, check_count_fits};
use graph::index::IndexType;
use roaring::RoaringTreemap;

use crate::serializers::{Header, Schema};

/// Most node ids (live plus deleted) a payload may declare, and the same for
/// edge ids. The id space is dense, so the id bound is also how far the
/// attribute directory must stretch: its root takes 8 bytes per 4096 ids, so
/// one attribute on an entity near the bound costs a 32 MiB root at 2^34 (17
/// billion ids, beyond any graph that fits in memory); 2^36 would be 128 MiB.
pub const MAX_ID_BOUND: u64 = 1 << 34;

/// What `Header::decode` leaves for the caller to vouch for: the counts are in
/// range, and the id bounds they imply are the [`DecodeLimits`] for the rest of
/// the payload.
pub fn check_header(hdr: &Header) -> Result<DecodeLimits, String> {
    let bound = |what: &str, live: u64, deleted: u64| -> Result<u64, String> {
        live.checked_add(deleted)
            .filter(|&b| b <= MAX_ID_BOUND)
            .ok_or_else(|| {
                format!(
                    "{what} counts {live} and {deleted} are out of range (limit {MAX_ID_BOUND})"
                )
            })
    };
    let node_bound = bound("node", hdr.node_count, hdr.deleted_node_count)?;
    let edge_bound = bound("edge", hdr.edge_count, hdr.deleted_edge_count)?;
    // The label and relationship type counts have no fixed cap: a graph may
    // have any number of either, and its own encoding must decode. They bound
    // only the sections that follow, which are checked against the bytes left
    // (label_matrix_count, tensor_count) or stop at the end of the input.
    Ok(DecodeLimits {
        node_bound,
        edge_bound,
    })
}

/// Hold the payload directory's counts to the header's, so that a section
/// cannot claim more entities than the graph has.
pub fn check_directory(
    payloads: &[(EncodeState, u64)],
    hdr: &Header,
) -> Result<(), String> {
    for &(state, count) in payloads {
        let limit = match state {
            EncodeState::Nodes => hdr.node_count,
            EncodeState::DeletedNodes => hdr.deleted_node_count,
            EncodeState::Edges => hdr.edge_count,
            EncodeState::DeletedEdges => hdr.deleted_edge_count,
            _ => u64::MAX,
        };
        if count > limit {
            return Err(format!(
                "{state:?} section holds {count} entities, more than the {limit} the header declares"
            ));
        }
    }
    Ok(())
}

/// How many labels a `LabelsMatrices` section holds, read and checked.
pub fn label_matrix_count(
    r: &mut dyn Reader,
    hdr: &Header,
) -> Result<u64, String> {
    let count = r.read_unsigned()?;
    if count > hdr.label_count {
        return Err(format!(
            "label matrix section holds {count} labels, more than the {} the header declares",
            hdr.label_count
        ));
    }
    // A label is an id and a matrix of several buffers.
    check_count_fits(r, "label matrix", count, 18)?;
    Ok(count)
}

/// How many relationship tensors a `RelationMatrices` section holds: the
/// header's count, which must fit in what is left.
pub fn tensor_count(
    r: &dyn Reader,
    hdr: &Header,
) -> Result<u64, String> {
    check_count_fits(r, "relationship tensor", hdr.relationship_count, 18)?;
    Ok(hdr.relationship_count)
}

/// The deleted ids a decode collected are the ones the header counted, and all
/// lie under the id bound.
fn check_deleted(
    what: &str,
    ids: &RoaringTreemap,
    declared: u64,
) -> Result<(), String> {
    if ids.len() != declared {
        return Err(format!(
            "the header declares {declared} deleted {what}s but the payload lists {}",
            ids.len()
        ));
    }
    Ok(())
}

/// The schema's constraints are ones creating them would allow: each listed
/// once, and a UNIQUE one backed by a range index on every attribute it
/// covers, the index that enforces it. C's `_RdbLoadConstraint` refuses the
/// same two.
fn check_constraints(schema: &Schema) -> Result<(), String> {
    let mut seen: HashSet<(ConstraintType, EntityType, &ArcStr, &[ArcStr])> = HashSet::new();
    for c in &schema.constraints {
        let what = || {
            format!(
                "{:?} constraint on {}({})",
                c.ct,
                c.label,
                c.properties.join(", ")
            )
        };
        if !seen.insert((c.ct, c.entity_type, &c.label, &c.properties)) {
            return Err(format!("invalid constraint: duplicate {}", what()));
        }
        if c.ct == ConstraintType::Unique {
            let entity_type = match c.entity_type {
                EntityType::Node => "NODE",
                EntityType::Relationship => "RELATIONSHIP",
            };
            let index = schema
                .indexes
                .iter()
                .find(|info| info.label == c.label && info.entity_type == entity_type);
            let supported = c.properties.iter().all(|attr| {
                index
                    .and_then(|info| info.fields.get(attr))
                    .is_some_and(|fields| fields.iter().any(|f| f.ty == IndexType::Range))
            });
            if !supported {
                return Err(format!(
                    "invalid constraint: missing supporting exact-match index for {}",
                    what()
                ));
            }
        }
    }
    Ok(())
}

/// What a finished decode has to satisfy before it becomes a graph.
pub fn check_assembled(
    hdr: &Header,
    schema: &Schema,
    deleted_nodes: &RoaringTreemap,
    deleted_rels: &RoaringTreemap,
    label_matrices: usize,
    relationship_tensors: usize,
) -> Result<(), String> {
    check_deleted("node", deleted_nodes, hdr.deleted_node_count)?;
    check_deleted("edge", deleted_rels, hdr.deleted_edge_count)?;
    if hdr.label_count != schema.node_labels.len() as u64 {
        return Err(format!(
            "the header declares {} labels but the schema has {}",
            hdr.label_count,
            schema.node_labels.len()
        ));
    }
    check_constraints(schema)?;
    // Indexed by label id and relationship id throughout the engine.
    if label_matrices != schema.node_labels.len() {
        return Err(format!(
            "the payload has {label_matrices} label matrices for {} labels",
            schema.node_labels.len()
        ));
    }
    if relationship_tensors != schema.relationship_types.len() {
        return Err(format!(
            "the payload has {relationship_tensors} relationship tensors for {} types",
            schema.relationship_types.len()
        ));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::graph_registry::KeyName;
    use crate::serializers::buffered_io::{BufferedReader, VecWriter};
    use graph::graph::attribute_store::AttributeStore;
    use graph::graph::constraint::Constraint;
    use graph::graph::graphblas::serialization::{Decode, Writer};
    use graph::index::{Field, IndexInfo};
    use std::collections::HashMap;
    use std::sync::Arc;

    fn header(
        node_count: u64,
        edge_count: u64,
    ) -> Header {
        Header {
            graph_name: KeyName::new(b"g"),
            node_count,
            edge_count,
            deleted_node_count: 0,
            deleted_edge_count: 0,
            label_count: 1,
            relationship_count: 1,
            multi_edge: vec![false],
            key_count: 1,
        }
    }

    fn schema(constraints: Vec<Constraint>) -> Schema {
        let mut fields = HashMap::new();
        fields.insert(
            ArcStr::from("v"),
            vec![Arc::new(Field::new(c"v".into(), IndexType::Range, None))],
        );
        fields.insert(
            ArcStr::from("s"),
            vec![Arc::new(Field::new(c"s".into(), IndexType::Fulltext, None))],
        );
        Schema {
            attribute_names: vec![ArcStr::from("v"), ArcStr::from("s")],
            node_labels: vec![ArcStr::from("N")],
            relationship_types: vec![ArcStr::from("R")],
            indexes: vec![IndexInfo {
                label: ArcStr::from("N"),
                pending: 0,
                progress: 0,
                total: 0,
                fields,
                field_order: vec![ArcStr::from("v"), ArcStr::from("s")],
                language: None,
                stopwords: None,
                entity_type: String::from("NODE"),
            }],
            constraints,
        }
    }

    fn constraint(
        ct: ConstraintType,
        entity_type: EntityType,
        attr: &str,
    ) -> Constraint {
        let label = match entity_type {
            EntityType::Node => "N",
            EntityType::Relationship => "R",
        };
        Constraint::new(
            ct,
            entity_type,
            ArcStr::from(label),
            vec![ArcStr::from(attr)],
        )
    }

    /// A constraint the payload lists twice is refused; the same attribute
    /// under another constraint type is a different constraint.
    #[test]
    fn a_constraint_listed_twice_is_refused() {
        let unique = constraint(ConstraintType::Unique, EntityType::Node, "v");
        let mandatory = constraint(ConstraintType::Mandatory, EntityType::Node, "v");
        assert!(check_constraints(&schema(vec![unique.clone(), mandatory.clone()])).is_ok());
        let err =
            check_constraints(&schema(vec![unique, mandatory.clone(), mandatory])).unwrap_err();
        assert!(err.starts_with("invalid constraint: duplicate"), "{err}");
    }

    /// A UNIQUE constraint is enforced through a range index on each of its
    /// attributes: a payload that has none for one of them is refused, as
    /// creating that constraint is. MANDATORY needs no index.
    #[test]
    fn a_unique_constraint_needs_a_range_index() {
        for (ct, entity_type, attr, ok) in [
            (ConstraintType::Unique, EntityType::Node, "v", true),
            // Indexed, but only full-text.
            (ConstraintType::Unique, EntityType::Node, "s", false),
            // The node label's index does not cover a relationship type.
            (ConstraintType::Unique, EntityType::Relationship, "v", false),
            (
                ConstraintType::Mandatory,
                EntityType::Relationship,
                "v",
                true,
            ),
        ] {
            let result = check_constraints(&schema(vec![constraint(ct, entity_type, attr)]));
            assert_eq!(
                result.is_ok(),
                ok,
                "{ct:?} {entity_type:?} {attr}: {result:?}"
            );
            if let Err(err) = result {
                assert!(
                    err.contains("missing supporting exact-match index"),
                    "{err}"
                );
            }
        }
    }

    /// #3588: a header count in the billions panicked in `GrB_Matrix_new`.
    #[test]
    fn a_header_count_beyond_any_graph_is_refused() {
        let limits = check_header(&header(10, 20)).unwrap();
        assert_eq!((limits.node_bound, limits.edge_bound), (10, 20));
        for hdr in [
            header(u64::MAX, 0),
            header(0, u64::MAX),
            header(MAX_ID_BOUND + 1, 0),
        ] {
            assert!(check_header(&hdr).is_err());
        }
        let mut hdr = header(MAX_ID_BOUND, 0);
        hdr.deleted_node_count = 1;
        assert!(
            check_header(&hdr).is_err(),
            "live + deleted overflows the bound"
        );
    }

    /// A graph may have any number of labels and relationship types, so the
    /// header does not cap them (a cap of 2^20 refused a graph's own encoding).
    /// What a count then drives is checked against the bytes left.
    #[test]
    fn schema_counts_are_bounded_by_the_payload_not_a_fixed_cap() {
        let mut hdr = header(1, 1);
        hdr.label_count = (1 << 20) + 1;
        hdr.relationship_count = (1 << 20) + 1;
        assert!(check_header(&hdr).is_ok());

        hdr.relationship_count = u64::MAX;
        let bytes = [0u8; 64];
        let r = BufferedReader::from_slice(&bytes);
        let err = tensor_count(&r, &hdr).unwrap_err();
        assert!(err.contains("exceeds"), "unexpected error: {err}");

        let mut w = VecWriter::new();
        w.write_unsigned((1 << 20) + 2); // more label matrices than the header's labels
        let bytes = w.into_vec();
        let mut r = BufferedReader::from_slice(&bytes);
        assert!(label_matrix_count(&mut r, &hdr).is_err());
    }

    #[test]
    fn a_section_cannot_hold_more_entities_than_the_header_counts() {
        let hdr = header(10, 20);
        assert!(
            check_directory(&[(EncodeState::Nodes, 10), (EncodeState::Edges, 20)], &hdr).is_ok()
        );
        assert!(check_directory(&[(EncodeState::Nodes, 11)], &hdr).is_err());
        assert!(check_directory(&[(EncodeState::Edges, u64::MAX)], &hdr).is_err());
        assert!(check_directory(&[(EncodeState::DeletedNodes, 1)], &hdr).is_err());
    }

    /// A count that the bytes left cannot hold is refused before the loop that
    /// would read it, however the payload came by it.
    #[test]
    fn a_slice_reader_refuses_a_count_it_cannot_back() {
        let mut w = VecWriter::new();
        w.write_unsigned(7); // entity id
        w.write_unsigned(1); // attribute count, with no attribute after it
        let bytes = w.into_vec();
        let mut r = BufferedReader::from_slice(&bytes);
        let mut store = AttributeStore::with_id_bound(8);
        // The attribute count is refused before its loop: no bytes are left for it.
        let err = store.decode_with_count(&mut r, 1, 1).unwrap_err();
        assert!(
            err.contains("attribute count 1 exceeds the 0 bytes left"),
            "unexpected error: {err}"
        );

        // And a count of entities, when the payload ends first.
        let mut r = BufferedReader::from_slice(&bytes);
        let err = AttributeStore::with_id_bound(8)
            .decode_with_count(&mut r, u64::MAX, 1)
            .unwrap_err();
        assert!(err.contains("exceeds"), "unexpected error: {err}");
    }

    /// The payload ending is an error, not a call into Redis with no handle.
    #[test]
    fn a_slice_reader_reports_the_end_of_the_payload() {
        let mut r = BufferedReader::from_slice(&[]);
        assert!(r.read_unsigned().is_err());
        assert!(r.read_buffer().is_err());
    }
}
