//! The native index as the graph maintains it: each test drives a real `Graph` write path
//! and checks the index column it should have changed. The build's tests drive indexer batches
//! between writes.

use super::{Graph, NodeId, Plan, RelationshipId};
use crate::entity_type::EntityType;
use crate::graph::mvcc_graph::{CommitError, MvccGraph};
use crate::graph::shared_vector::SharedVector;
use crate::index::Field;
use crate::index::falkordb::encode::{ColumnKey, KeyKind, encode_numeric, for_each_stored_key};
use crate::index::falkordb::falkordb_index::{BuildCursor, IndexColumn, IndexKey};
use crate::index::falkordb::graph_writes;
use crate::index::falkordb::online_build::{
    self, BuildHost, BuildJob, Builder, LocalHost, Sizing, Step,
};
use crate::index::falkordb::vector::error::TestResult;
use crate::index::falkordb::vector::search_graph::VectorSearchGraph;
use crate::index::falkordb::vector::version::VectorIndexVersion;
#[cfg(feature = "vector-index")]
use crate::index::falkordb::versioned::IndexEntry;
use crate::index::falkordb::versioned::{
    BuildState, CatchUp, Discarded, IndexId, IndexerCommit, PreparedBatch, REFRESH_COST,
    VersionedIndex,
};
use crate::index::index_docs::IndexDocs;
#[cfg(feature = "vector-index")]
use crate::index::indexer::IndexOptions;
use crate::index::vector_index_options::VectorIndexOptions;
use crate::index::{IndexInfo, IndexQuery, IndexType};
use crate::locks::WriteEscalation;
use crate::planner::IR;
use crate::runtime::functions::init_functions;
use crate::runtime::orderset::OrderSet;
use crate::runtime::runtime::Runtime;
use crate::runtime::value::Value;
#[cfg(feature = "vector-index")]
use crate::runtime::vec_distance;
use arcstr::ArcStr;
use orx_tree::{Dfs, NodeRef};
use rand::rngs::StdRng;
use rand::{RngExt, SeedableRng};
use roaring::RoaringTreemap;
use rustc_hash::FxHashMap;
#[cfg(feature = "vector-index")]
use rustc_hash::FxHashSet;
use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::ffi::CString;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Weak, mpsc};
use std::thread;
use std::time::{Duration, Instant};

/// Run one graph write with its own [`IndexDocs`] and apply its native-index changes straight
/// away, the way each write call changed the index before they were batched. Tests that check
/// the batch itself build their own `IndexDocs` instead.
macro_rules! applied {
    ($g:expr, |$w:ident| $call:expr) => {{
        let mut $w = IndexDocs::default();
        let result = $call;
        $g.apply_index_writes(&mut $w).unwrap();
        result
    }};
}

/// Reserve `n` node ids the way one query's `CreateOp` does: open the
/// graph's batch, then ask the space for ids this query does not hold yet.
fn reserve_nodes(
    g: &mut Graph,
    n: usize,
) -> Vec<u64> {
    // Each call stands for a query of its own.
    g.begin_query_ids();
    g.node_id_space()
        .reserve(n, &RoaringTreemap::new())
        .expect("reserved")
}

/// Run indexer batches of at most `entities` nodes or edges on `g` itself until no column is
/// `Building`. Returns how many batches it took.
fn build_to_end(
    g: &mut Graph,
    entities: usize,
) -> usize {
    let mut batches = 0;
    while g.falkordb_index.has_building_columns() {
        graph_writes::run_indexer_batch(g, entities);
        batches += 1;
        assert!(batches < 100_000, "the build never finishes");
    }
    batches
}

/// `attr = v`, as the read path asks it.
fn eq(
    attr: &ArcStr,
    v: i64,
) -> IndexQuery<Value> {
    IndexQuery::Equal {
        key: attr.clone(),
        value: Value::Int(v),
    }
}

/// `Graph::new` builds GraphBLAS matrices, which need GraphBLAS initialized
/// first (done at Redis module-load in production, never from a bare unit
/// test).
///
/// This MUST go through the crate-wide guard rather than its own `Once`:
/// GraphBLAS may be initialized exactly once per process, so a second `Once`
/// gets `GrB_INVALID_VALUE`, and when the loser is
/// `graphblas::test_init::ensure_init` its `unwrap` panics inside `call_once`,
/// poisoning that `Once` for every later GraphBLAS test.
fn ensure_graphblas() {
    crate::graph::graphblas::test_init::ensure_init();
}

/// Folded-roots MVCC: `new_version` forks the FalkorDB index copy-on-write,
/// so mutating the writer's version leaves the committed version — the
/// snapshot a reader may still hold — untouched, riding one version bump.
#[test]
fn new_version_isolates_the_falkordb_index() {
    ensure_graphblas();
    let label = ArcStr::from("Person");
    let attr = ArcStr::from("age");

    let mut committed = Graph::new(64, 64, 10, 1, "t");
    committed
        .falkordb_index
        .create_column(EntityType::Node, &label, &attr);
    committed
        .falkordb_index
        .column_mut(EntityType::Node, &label, &attr)
        .unwrap()
        .add(&Value::Int(30), 1);

    // A writer forks the next version and indexes another node.
    let mut writer = committed.new_version();
    writer
        .falkordb_index
        .column_mut(EntityType::Node, &label, &attr)
        .unwrap()
        .add(&Value::Int(40), 2);

    let all = |g: &Graph| -> Vec<u64> {
        g.falkordb_index
            .column(EntityType::Node, &label, &attr)
            .unwrap()
            .range(None, None, true, true)
            .collect()
    };
    assert_eq!(all(&committed), vec![1], "committed snapshot is untouched");
    assert_eq!(all(&writer), vec![1, 2], "writer sees its own write");
    assert_eq!(writer.version, committed.version + 1);
}

/// CREATE INDEX leaves the column `Building`, its cursor at the start, for the background builder:
/// the planner does not use it, and a read that reaches it is told to scan. Once indexer batches
/// have built it from real graph state (three `:Person {age}` nodes), it is `Ready`, the planner
/// uses it, and a range scan returns the right ids in `(value, id)` order. Drives the native half
/// of `Graph::create_index` directly, bypassing the RediSearch FFI (uninitialised in a unit test).
#[test]
fn create_index_leaves_the_node_column_to_its_batches() {
    ensure_graphblas();
    let mut g = Graph::new(64, 64, 10, 1, "t");
    let label = ArcStr::from("Person");
    let attr = ArcStr::from("age");

    // Register the label and activate three nodes (ids 0,1,2 on a fresh graph).
    let lid = g.get_label_id_mut("Person");
    let ids: Vec<u64> = reserve_nodes(&mut g, 3);
    let mut set = RoaringTreemap::new();
    for &id in &ids {
        set.insert(id);
    }
    g.create_nodes(&set)
        .expect("freshly reserved ids are creatable");

    // Assign the :Person label to all three.
    let label_cols: Vec<u64> = vec![lid.0 as u64; ids.len()];
    applied!(g, |w| g.set_nodes_labels_bulk(
        &ids,
        &label_cols,
        &mut w,
        false
    ));

    // age = 10, 20, 30.
    let aid = g.get_or_create_node_attr_id(&attr);
    let mut attrs: FxHashMap<u64, Vec<(u16, Value)>> = FxHashMap::default();
    for (i, &id) in ids.iter().enumerate() {
        attrs.insert(id, vec![(aid, Value::Int(((i + 1) * 10) as i64))]);
    }
    applied!(g, |w| g.set_nodes_attributes(&attrs, &mut w)).unwrap();

    graph_writes::create_index(
        &mut g,
        &IndexType::Range,
        EntityType::Node,
        &label,
        std::slice::from_ref(&attr),
    );
    assert_eq!(
        cursor(&g, EntityType::Node, &label, &attr),
        Some(BuildCursor::new(EntityType::Node)),
        "CREATE INDEX takes no batch"
    );
    assert!(
        !g.is_indexed(&label, &attr, &IndexType::Range),
        "the planner does not use a Building column"
    );
    assert!(
        matches!(
            g.falkordb_index
                .query_column(EntityType::Node, &label, &eq(&attr, 20)),
            Some(Err(_))
        ),
        "a read that reaches a Building column scans"
    );

    assert_eq!(build_to_end(&mut g, 2), 2, "two batches of two nodes");
    assert_eq!(
        g.falkordb_index
            .column_state(EntityType::Node, &label, &attr),
        Some(BuildState::Ready)
    );
    assert!(g.is_indexed(&label, &attr, &IndexType::Range));
    assert!(
        matches!(
            g.falkordb_index
                .query_column(EntityType::Node, &label, &eq(&attr, 20)),
            Some(Ok(_))
        ),
        "a Ready column serves reads"
    );

    let scan = |lo: Option<i64>, hi: Option<i64>| -> Vec<u64> {
        let lo = lo.map(Value::Int);
        let hi = hi.map(Value::Int);
        g.falkordb_index
            .column(EntityType::Node, &label, &attr)
            .unwrap()
            .range(lo.as_ref(), hi.as_ref(), true, true)
            .collect()
    };
    // [15, 35] → age 20 (id 1), age 30 (id 2), in (value, id) order.
    assert_eq!(scan(Some(15), Some(35)), vec![ids[1], ids[2]]);
    // Unbounded → all three, value-ordered.
    assert_eq!(scan(None, None), vec![ids[0], ids[1], ids[2]]);
}

/// RDB load creates each native column empty and `Ready`, and its populate rebuilds the column
/// once every entity is in. Afterwards each column is `Ready` and holds what the graph's values
/// say, for nodes and for edges.
#[test]
fn rdb_load_populate_builds_each_column() {
    let (mut g, label, v, ty, w) = scan_fixture();
    let range = |attr: &ArcStr| -> HashMap<ArcStr, Vec<Arc<Field>>> {
        let field = Field::new(CString::new(attr.as_str()).unwrap(), IndexType::Range, None);
        HashMap::from([(attr.clone(), vec![Arc::new(field)])])
    };
    for (entity, l, a) in [
        (EntityType::Node, &label, &v),
        (EntityType::Relationship, &ty, &w),
    ] {
        g.falkordb_index
            .create_unpopulated(&IndexType::Range, entity, l, std::slice::from_ref(a));
        graph_writes::populate(&mut g, entity, l, &range(a));
        assert_eq!(
            g.falkordb_index.column_state(entity, l, a),
            Some(BuildState::Ready),
            "{entity:?}"
        );
    }
    let node_values: Vec<i64> = (0..10).map(|i| i * 10).collect();
    let nodes = one_pass(&g, EntityType::Node, &label, &v, &node_values);
    assert_eq!(nodes.1.len(), 9, "ten nodes, one deleted");
    assert_eq!(
        contents(&g, EntityType::Node, &label, &v, &node_values),
        nodes
    );
    let edge_values: Vec<i64> = (0..8).collect();
    let edges = one_pass(&g, EntityType::Relationship, &ty, &w, &edge_values);
    assert_eq!(edges.1.len(), 8);
    assert_eq!(
        contents(&g, EntityType::Relationship, &ty, &w, &edge_values),
        edges
    );
}

/// The edge counterpart: CREATE INDEX on a relationship type leaves its column `Building`, and
/// indexer batches dispatched to the edge column build it from the live edges, a multi-edge pair
/// included, into what a one-pass build holds. Until then the planner does not use it.
#[test]
fn create_index_leaves_the_edge_column_to_its_batches() {
    ensure_graphblas();
    let mut g = Graph::new(64, 64, 10, 1, "t");
    let ty = ArcStr::from("R");
    let attr = ArcStr::from("w");
    let aid = g.get_or_create_rel_attr_id(&attr);
    let nodes = reserve_nodes(&mut g, 3);
    g.create_nodes(&nodes.iter().copied().collect())
        .expect("freshly reserved ids are creatable");
    // a->b twice (one multi-edge pair), a->c and c->b; w = 1..=4.
    let (a, b, c) = (nodes[0], nodes[1], nodes[2]);
    let (srcs, dsts) = ([a, a, a, c], [b, b, c, b]);
    let eids: Vec<u64> = g
        .relationship_id_space()
        .reserve(srcs.len(), &RoaringTreemap::new())
        .expect("reserved");
    g.create_relationships_bulk(&ty, &srcs, &dsts, &eids)
        .expect("freshly reserved ids are creatable");
    let attrs: FxHashMap<u64, Vec<(u16, Value)>> = eids
        .iter()
        .zip(1..)
        .map(|(&eid, w)| (eid, vec![(aid, Value::Int(w))]))
        .collect();
    applied!(g, |w| g.import_relationship_attrs(&attrs, &mut w));

    graph_writes::create_index(
        &mut g,
        &IndexType::Range,
        EntityType::Relationship,
        &ty,
        std::slice::from_ref(&attr),
    );
    assert_eq!(
        cursor(&g, EntityType::Relationship, &ty, &attr),
        Some(BuildCursor::new(EntityType::Relationship)),
        "CREATE INDEX takes no batch"
    );
    assert!(!g.is_edge_indexed(&ty, &attr, &IndexType::Range));
    build_to_end(&mut g, 2);
    assert_eq!(
        g.falkordb_index
            .column_state(EntityType::Relationship, &ty, &attr),
        Some(BuildState::Ready)
    );
    assert!(g.is_edge_indexed(&ty, &attr, &IndexType::Range));
    assert_eq!(
        g.falkordb_index
            .query_column(EntityType::Relationship, &ty, &eq(&attr, 2))
            .map(|answer| {
                let Ok(rows) = answer else {
                    panic!("a Ready column answered with a ScanFilter")
                };
                rows.collect::<Vec<u64>>()
            }),
        Some(vec![eids[1]]),
        "a Ready column serves reads"
    );
    let values = [1, 2, 3, 4];
    assert_eq!(
        contents(&g, EntityType::Relationship, &ty, &attr, &values),
        one_pass(&g, EntityType::Relationship, &ty, &attr, &values)
    );
    assert_eq!(
        contents(&g, EntityType::Relationship, &ty, &attr, &values).1,
        eids
    );
}

// --- Write-path maintenance ---

/// A graph with a index on `(:Person, v)` and `n` labeled Person nodes
/// (ids `0..n`), no attrs yet.
fn graph_with_index(n: usize) -> (Graph, ArcStr, ArcStr, Vec<u64>) {
    ensure_graphblas();
    let mut g = Graph::new(64, 64, 10, 1, "t");
    let label = ArcStr::from("Person");
    let attr = ArcStr::from("v");
    g.falkordb_index
        .create_column(EntityType::Node, &label, &attr);
    let lid = g.get_label_id_mut("Person");
    let ids: Vec<u64> = reserve_nodes(&mut g, n);
    let mut set = RoaringTreemap::new();
    for &id in &ids {
        set.insert(id);
    }
    g.create_nodes(&set)
        .expect("freshly reserved ids are creatable");
    let cols = vec![lid.0 as u64; ids.len()];
    applied!(g, |w| g.set_nodes_labels_bulk(&ids, &cols, &mut w, false));
    (g, label, attr, ids)
}

/// Drive the existing-node SET path with one `(id, attr) = value`.
fn set_attr(
    g: &mut Graph,
    id: u64,
    attr: &ArcStr,
    value: Value,
) {
    let aid = g.get_or_create_node_attr_id(attr);
    let mut attrs = FxHashMap::default();
    attrs.insert(id, vec![(aid, value)]);
    let mut w = IndexDocs::default();
    g.set_nodes_attributes(&attrs, &mut w).unwrap();
    g.apply_index_writes(&mut w).unwrap();
}

fn range_scan(
    g: &Graph,
    label: &ArcStr,
    attr: &ArcStr,
    lo: i64,
    hi: i64,
) -> Vec<u64> {
    g.falkordb_index
        .column(EntityType::Node, label, attr)
        .unwrap()
        .range(Some(&Value::Int(lo)), Some(&Value::Int(hi)), true, true)
        .collect()
}

/// UPDATE must remove the old tuple, not only add the new one.
#[test]
fn update_removes_the_old_tuple() {
    let (mut g, label, attr, ids) = graph_with_index(1);
    set_attr(&mut g, ids[0], &attr, Value::Int(5));
    assert_eq!(range_scan(&g, &label, &attr, 4, 6), vec![ids[0]]);
    set_attr(&mut g, ids[0], &attr, Value::Int(9)); // 5 -> 9
    assert!(
        range_scan(&g, &label, &attr, 4, 6).is_empty(),
        "the stale value 5 must not surface after the update"
    );
    assert_eq!(range_scan(&g, &label, &attr, 8, 10), vec![ids[0]]);
}

/// SET x = null drops the entry (remove old, add nothing).
#[test]
fn set_null_removes_from_index() {
    let (mut g, label, attr, ids) = graph_with_index(1);
    set_attr(&mut g, ids[0], &attr, Value::Int(5));
    set_attr(&mut g, ids[0], &attr, Value::Null);
    assert_eq!(range_scan(&g, &label, &attr, 0, 100), [] as [u64; 0]);
}

/// DELETE removes the node's tuple, leaving the others.
#[test]
fn delete_removes_from_index() {
    let (mut g, label, attr, ids) = graph_with_index(2);
    set_attr(&mut g, ids[0], &attr, Value::Int(5));
    set_attr(&mut g, ids[1], &attr, Value::Int(6));
    let mut del = RoaringTreemap::new();
    del.insert(ids[0]);
    applied!(g, |w| g.delete_nodes(&del, &mut w)).unwrap();
    assert_eq!(range_scan(&g, &label, &attr, 0, 100), vec![ids[1]]);
}

/// Eager removal at delete means a reused id (same value) has no stale duplicate — the id-reuse
/// correctness the delete model relies on.
#[test]
fn delete_then_reuse_id_and_value_stays_correct() {
    let (mut g, label, attr, ids) = graph_with_index(1);
    set_attr(&mut g, ids[0], &attr, Value::Int(5));
    let mut del = RoaringTreemap::new();
    del.insert(ids[0]);
    applied!(g, |w| g.delete_nodes(&del, &mut w)).unwrap();
    assert_eq!(range_scan(&g, &label, &attr, 4, 6), [] as [u64; 0]);

    // Reclaim the freed id for a fresh node with the same value.
    let reused: Vec<u64> = reserve_nodes(&mut g, 1);
    assert_eq!(reused[0], ids[0], "the deleted id should be reclaimed");
    let mut set = RoaringTreemap::new();
    set.insert(reused[0]);
    g.create_nodes(&set)
        .expect("freshly reserved ids are creatable");
    let lid = g.get_label_id_mut("Person");
    applied!(g, |w| g.set_nodes_labels_bulk(
        &reused,
        &[lid.0 as u64],
        &mut w,
        false
    ));
    set_attr(&mut g, reused[0], &attr, Value::Int(5));

    // Exactly one entry — the reused node — no resurrected duplicate.
    assert_eq!(range_scan(&g, &label, &attr, 4, 6), vec![reused[0]]);
}

/// A graph with the `(:Person, v)` index and one node that is NOT labeled `:Person`.
fn unlabeled_graph_with_index() -> (Graph, ArcStr, ArcStr, u64) {
    ensure_graphblas();
    let mut g = Graph::new(64, 64, 10, 1, "t");
    let label = ArcStr::from("Person");
    let attr = ArcStr::from("v");
    g.falkordb_index
        .create_column(EntityType::Node, &label, &attr);
    let _lid = g.get_label_id_mut("Person"); // register the label matrix
    let ids: Vec<u64> = reserve_nodes(&mut g, 1);
    let mut set = RoaringTreemap::new();
    set.insert(ids[0]);
    g.create_nodes(&set)
        .expect("freshly reserved ids are creatable");
    (g, label, attr, ids[0])
}

/// SET :Label indexes the node's already-present attrs.
#[test]
fn set_label_indexes_existing_attrs() {
    let (mut g, label, attr, id) = unlabeled_graph_with_index();
    set_attr(&mut g, id, &attr, Value::Int(5));
    assert!(
        range_scan(&g, &label, &attr, 4, 6).is_empty(),
        "no :Person label yet ⇒ not indexed"
    );
    let lid = g.get_label_id_mut("Person");
    applied!(g, |w| g.set_nodes_labels_bulk(
        &[id],
        &[lid.0 as u64],
        &mut w,
        false
    ));
    assert_eq!(
        range_scan(&g, &label, &attr, 4, 6),
        vec![id],
        "SET :Person must index the existing attr"
    );
}

/// REMOVE :Label drops the tuple, and no phantom resurrects when the id is reused with a
/// different value.
#[test]
fn remove_label_drops_tuple_and_no_resurrect_on_reuse() {
    let (mut g, label, attr, ids) = graph_with_index(1);
    set_attr(&mut g, ids[0], &attr, Value::Int(5));
    assert_eq!(range_scan(&g, &label, &attr, 4, 6), vec![ids[0]]);

    // REMOVE n:Person — the (:Person, v) tuple must be gone (without this hook it orphans).
    let lid = g.get_label_id_mut("Person");
    applied!(g, |w| g.remove_nodes_labels(
        &[ids[0]],
        &[lid.0 as u64],
        &mut w
    ));
    assert!(
        range_scan(&g, &label, &attr, 4, 6).is_empty(),
        "REMOVE :Person must drop the tuple"
    );

    // Delete the node and reuse its id for a fresh :Person with a DIFFERENT value.
    let mut del = RoaringTreemap::new();
    del.insert(ids[0]);
    applied!(g, |w| g.delete_nodes(&del, &mut w)).unwrap();
    let reused: Vec<u64> = reserve_nodes(&mut g, 1);
    assert_eq!(reused[0], ids[0]);
    let mut set = RoaringTreemap::new();
    set.insert(reused[0]);
    g.create_nodes(&set)
        .expect("freshly reserved ids are creatable");
    applied!(g, |w| g.set_nodes_labels_bulk(
        &reused,
        &[lid.0 as u64],
        &mut w,
        false
    ));
    set_attr(&mut g, reused[0], &attr, Value::Int(99));

    assert!(
        range_scan(&g, &label, &attr, 4, 6).is_empty(),
        "the old value 5 must not resurrect through the reused id"
    );
    assert_eq!(range_scan(&g, &label, &attr, 98, 100), vec![reused[0]]);
}

/// Every edge write path keeps the `(:R, w)` column in step: create, update, explicit delete,
/// and the cascade a node delete triggers (`delete_implicit_edges`). The cascade reaches the
/// index through a different graph path from the explicit delete, so each needs its own check.
#[test]
fn edge_writes_maintain_the_index() {
    ensure_graphblas();
    let mut g = Graph::new(64, 64, 10, 1, "t");
    let ty = ArcStr::from("R");
    let attr = ArcStr::from("w");
    g.falkordb_index
        .create_column(EntityType::Relationship, &ty, &attr);
    let aid = g.get_or_create_rel_attr_id(&attr);

    // Two nodes, a and b, and three a->b edges with w = 10, 20, 30.
    let nodes = reserve_nodes(&mut g, 2);
    g.create_nodes(&nodes.iter().copied().collect())
        .expect("freshly reserved ids are creatable");
    let (a, b) = (nodes[0], nodes[1]);
    let ids: Vec<u64> = g
        .relationship_id_space()
        .reserve(3, &RoaringTreemap::new())
        .expect("reserved");
    g.create_relationships_bulk(&ty, &[a; 3], &[b; 3], &ids)
        .expect("freshly reserved ids are creatable");
    let mut attrs: FxHashMap<u64, Vec<(u16, Value)>> = FxHashMap::default();
    for (i, &id) in ids.iter().enumerate() {
        attrs.insert(id, vec![(aid, Value::Int(((i as i64) + 1) * 10))]);
    }
    applied!(g, |w| g.import_relationship_attrs(&attrs, &mut w));

    let scan = |g: &Graph, lo: i64, hi: i64| -> Vec<u64> {
        g.falkordb_index
            .column(EntityType::Relationship, &ty, &attr)
            .unwrap()
            .range(Some(&Value::Int(lo)), Some(&Value::Int(hi)), true, true)
            .collect()
    };
    assert_eq!(scan(&g, 0, 100), ids, "create indexes every edge");

    // Update: 20 -> 25 must remove 20, not only add 25.
    let mut update: FxHashMap<u64, Vec<(u16, Value)>> = FxHashMap::default();
    update.insert(ids[1], vec![(aid, Value::Int(25))]);
    applied!(g, |w| g.set_relationships_attributes(&update, &mut w)).unwrap();
    assert!(scan(&g, 20, 20).is_empty(), "the old value is gone");
    assert_eq!(scan(&g, 25, 25), vec![ids[1]]);

    // Explicit delete.
    let deleted: RoaringTreemap = std::iter::once(ids[0]).collect();
    applied!(g, |w| g.delete_relationships(&deleted, &mut w)).unwrap();
    assert_eq!(scan(&g, 0, 100), vec![ids[1], ids[2]]);

    // Deleting `a` cascades to its two remaining edges.
    let deleted_nodes: RoaringTreemap = std::iter::once(a).collect();
    g.open_id_batches().expect("a consistent space");
    applied!(g, |w| g.delete_nodes(&deleted_nodes, &mut w)).unwrap();
    applied!(g, |w| g.delete_implicit_edges(
        &deleted_nodes,
        &RoaringTreemap::new(),
        &mut w,
    ))
    .unwrap();
    assert!(
        scan(&g, 0, 100).is_empty(),
        "the cascade removes what the explicit delete did not"
    );
}

// --- Indexer batches ---

/// `:Person` nodes carrying `attr` with `values`, set before any index exists, so indexer batches are
/// their only way into the column.
fn people_with(
    attr: &ArcStr,
    values: &[i64],
) -> (Graph, ArcStr, Vec<u64>) {
    ensure_graphblas();
    let mut g = Graph::new(64, 64, 10, 1, "t");
    let label = ArcStr::from("Person");
    let lid = g.get_label_id_mut("Person");
    let ids = reserve_nodes(&mut g, values.len());
    g.create_nodes(&ids.iter().copied().collect())
        .expect("freshly reserved ids are creatable");
    applied!(g, |w| g.set_nodes_labels_bulk(
        &ids,
        &vec![lid.0 as u64; ids.len()],
        &mut w,
        false
    ));
    for (&id, &v) in ids.iter().zip(values) {
        set_attr(&mut g, id, attr, Value::Int(v));
    }
    (g, label, ids)
}

/// One more `:Person` node with `attr = value`, created through the write path.
fn add_person(
    g: &mut Graph,
    attr: &ArcStr,
    value: i64,
) -> u64 {
    let lid = g.get_label_id_mut("Person");
    let id = reserve_nodes(g, 1)[0];
    g.create_nodes(&std::iter::once(id).collect())
        .expect("freshly reserved ids are creatable");
    applied!(g, |w| g.set_nodes_labels_bulk(
        &[id],
        &[lid.0 as u64],
        &mut w,
        false
    ));
    set_attr(g, id, attr, Value::Int(value));
    id
}

/// Column `(:Person, attr)` created `Building`, with no batch taken yet: what `CREATE INDEX` does
/// before its indexer batches.
fn create_index_on(
    g: &mut Graph,
    label: &ArcStr,
    attr: &ArcStr,
) {
    g.falkordb_index
        .create_building(EntityType::Node, label, attr);
}

/// DROP INDEX on `(:Person, attr)`, the native half: what `Graph::drop_index` does to this index
/// once RediSearch has confirmed the drop.
fn drop_index_on(
    g: &mut Graph,
    label: &ArcStr,
    attr: &ArcStr,
) {
    g.falkordb_index.drop_index(
        &IndexType::Range,
        EntityType::Node,
        label,
        std::slice::from_ref(attr),
    );
}

/// The cursor of column `(entity, label, attr)`, or `None` once it is `Ready`.
fn cursor(
    g: &Graph,
    entity: EntityType,
    label: &ArcStr,
    attr: &ArcStr,
) -> Option<BuildCursor> {
    g.falkordb_index
        .column_state(entity, label, attr)
        .expect("the column exists")
        .next()
}

/// What a column answers, in the shape [`contents`] and [`one_pass`] report: for each value, the
/// ids holding it as a scalar; every scalar's id in value order; and for each value, the ids whose
/// list holds it.
type Contents = (Vec<(i64, Vec<u64>)>, Vec<u64>, Vec<(i64, Vec<u64>)>);

/// Column `(entity, label, attr)` as the ids it answers for each of `values`, plus all its ids in
/// value order, plus the ids whose list contains each of `values`: enough to tell two columns
/// apart over the values a test uses, in both trees.
fn contents(
    g: &Graph,
    entity: EntityType,
    label: &ArcStr,
    attr: &ArcStr,
    values: &[i64],
) -> Contents {
    let idx = g
        .falkordb_index
        .column(entity, label, attr)
        .expect("the column exists");
    let per_value = values
        .iter()
        .map(|&v| {
            let v_ref = Value::Int(v);
            (
                v,
                idx.range(Some(&v_ref), Some(&v_ref), true, true).collect(),
            )
        })
        .collect();
    let mut in_lists: Vec<(i64, Vec<u64>)> = values
        .iter()
        .map(|&v| (v, idx.array_contains(&Value::Int(v)).collect()))
        .collect();
    for (_, ids) in &mut in_lists {
        ids.sort_unstable();
    }
    (
        per_value,
        idx.range(None, None, true, true).collect(),
        in_lists,
    )
}

/// What column `(entity, label, attr)` must hold for `g` as it stands now, in the shape
/// [`contents`] reports: worked out from the graph's values here, sharing no code with the
/// indexer batches. Every live `label` node, or `label`-typed edge, with a numeric `attr`, as its
/// `(key, id)` tuple, in tuple order; and one `(key, id)` per numeric element of a list `attr`.
fn one_pass(
    g: &Graph,
    entity: EntityType,
    label: &ArcStr,
    attr: &ArcStr,
    values: &[i64],
) -> Contents {
    let mut tuples: Vec<(u64, u64)> = Vec::new();
    let mut elements: Vec<(u64, u64)> = Vec::new();
    let mut take = |value: Option<Value>, id: u64| match value {
        Some(Value::List(items)) => {
            elements.extend(items.iter().filter_map(encode_numeric).map(|key| (key, id)));
        }
        Some(value) => tuples.extend(encode_numeric(&value).map(|key| (key, id))),
        None => {}
    };
    match entity {
        EntityType::Node => {
            if let (Some(lm), Some(idx)) =
                (g.get_label_matrix(label), g.get_node_attribute_id(attr))
            {
                for (n, _) in lm.iter(0, u64::MAX) {
                    take(g.get_node_attribute_by_idx(NodeId::from(n), idx as u16), n);
                }
            }
        }
        EntityType::Relationship => {
            if let (Some(t), Some(idx)) = (
                g.get_relationship_matrix(label),
                g.get_relationship_attribute_id(attr),
            ) {
                for (_, _, eid) in t.iter(0, u64::MAX, false) {
                    take(
                        g.get_relationship_attribute_by_idx(RelationshipId::from(eid), idx as u16),
                        eid,
                    );
                }
            }
        }
    }
    for found in [&mut tuples, &mut elements] {
        found.sort_unstable();
        found.dedup();
    }
    let ids_at = |found: &[(u64, u64)], v: i64| -> Vec<u64> {
        let key = encode_numeric(&Value::Int(v)).expect("an integer encodes");
        found
            .iter()
            .filter(|&&(k, _)| k == key)
            .map(|&(_, id)| id)
            .collect()
    };
    let per_value = values.iter().map(|&v| (v, ids_at(&tuples, v))).collect();
    let in_lists = values.iter().map(|&v| (v, ids_at(&elements, v))).collect();
    (
        per_value,
        tuples.into_iter().map(|(_, id)| id).collect(),
        in_lists,
    )
}

/// A build in small batches, with writes landing between the batches both on nodes the batches
/// already indexed and on nodes they have not reached, ends with exactly the column a one-pass
/// build of the final graph has: nothing deleted or re-valued survives, and nothing is missed. A
/// write reaches the column only below the cursor; one at or above it is left to the batch that
/// reaches the node, which reads its value then.
#[test]
fn batched_build_matches_a_one_pass_build_under_concurrent_node_writes() {
    let attr = ArcStr::from("v");
    let (mut g, label, ids) = people_with(&attr, &[10, 20, 30, 40, 50, 60]);
    create_index_on(&mut g, &label, &attr);

    // The first batch indexes ids[0] and ids[1], and stops at ids[2].
    assert!(graph_writes::run_indexer_batch(&mut g, 2));
    assert_eq!(
        cursor(&g, EntityType::Node, &label, &attr),
        Some(BuildCursor::Node(NodeId::from(ids[2])))
    );
    assert_eq!(range_scan(&g, &label, &attr, 0, 100), vec![ids[0], ids[1]]);

    // Writes between batches. Behind the cursor, ids[1] is deleted and ids[0] goes 10 -> 15. Ahead
    // of it, ids[3] is deleted and ids[4] goes 50 -> 55. And a new node gets 70.
    let mut del = RoaringTreemap::new();
    del.insert(ids[1]);
    del.insert(ids[3]);
    applied!(g, |w| g.delete_nodes(&del, &mut w)).unwrap();
    set_attr(&mut g, ids[0], &attr, Value::Int(15));
    set_attr(&mut g, ids[4], &attr, Value::Int(55));
    let created = add_person(&mut g, &attr, 70);
    // The new node takes the lowest freed id, ids[1], which is behind the cursor too.
    assert_eq!(created, ids[1]);
    assert_eq!(
        range_scan(&g, &label, &attr, 0, 100),
        vec![ids[0], created],
        "the writes behind the cursor are in; the ones ahead of it wait for their batch"
    );

    build_to_end(&mut g, 2);
    let values = [10, 15, 20, 30, 40, 50, 55, 60, 70];
    assert_eq!(
        contents(&g, EntityType::Node, &label, &attr, &values),
        one_pass(&g, EntityType::Node, &label, &attr, &values)
    );
    assert_eq!(
        range_scan(&g, &label, &attr, 0, 100),
        vec![ids[0], ids[2], ids[4], ids[5], created]
    );
}

/// The edge counterpart: batches stop inside a source's edges, finishing the multi-edge pair they
/// stop in, and writes land between them behind and ahead of the cursor, placed by their `(src,
/// dst)` pair. That includes a new edge of the source being resumed, at a destination the batches
/// have already passed, which only the write path indexes, and a deleted edge behind the cursor,
/// whose endpoints are gone by the time its removal is applied.
#[test]
#[allow(
    clippy::many_single_char_names,
    reason = "g, v, w, ty: the graph, values and type every test here uses"
)]
fn batched_build_matches_a_one_pass_build_under_concurrent_edge_writes() {
    ensure_graphblas();
    let mut g = Graph::new(64, 64, 10, 1, "t");
    let ty = ArcStr::from("R");
    let attr = ArcStr::from("w");
    let aid = g.get_or_create_rel_attr_id(&attr);
    let nodes = reserve_nodes(&mut g, 4);
    g.create_nodes(&nodes.iter().copied().collect())
        .expect("freshly reserved ids are creatable");
    let (a, b, c, d) = (nodes[0], nodes[1], nodes[2], nodes[3]);

    // a->b three times (one multi-edge pair), then a->c, a->d, b->c and c->d; w = 1..=7.
    let (srcs, dsts) = ([a, a, a, a, a, b, c], [b, b, b, c, d, c, d]);
    let eids: Vec<u64> = g
        .relationship_id_space()
        .reserve(srcs.len(), &RoaringTreemap::new())
        .expect("reserved");
    g.create_relationships_bulk(&ty, &srcs, &dsts, &eids)
        .expect("freshly reserved ids are creatable");
    let with_w = |pairs: &[(u64, i64)]| -> FxHashMap<u64, Vec<(u16, Value)>> {
        pairs
            .iter()
            .map(|&(eid, w)| (eid, vec![(aid, Value::Int(w))]))
            .collect()
    };
    let initial: Vec<(u64, i64)> = eids.iter().copied().zip(1..).collect();
    applied!(g, |w| g
        .import_relationship_attrs(&with_w(&initial), &mut w));

    g.falkordb_index
        .create_building(EntityType::Relationship, &ty, &attr);

    // A two-edge batch stops inside the a->b pair, so it finishes the pair: three edges, and the
    // next batch resumes at a->c.
    assert!(graph_writes::run_indexer_batch(&mut g, 2));
    assert_eq!(
        cursor(&g, EntityType::Relationship, &ty, &attr),
        Some(BuildCursor::Edge {
            src: NodeId::from(a),
            dst: NodeId::from(c)
        })
    );
    let held = |g: &Graph| contents(g, EntityType::Relationship, &ty, &attr, &[]).1;
    assert_eq!(held(&g), eids[..3].to_vec());

    // Writes between batches: behind the cursor, delete the second a->b edge and add a fourth a->b
    // edge with w = 8 (a destination the batches have passed); ahead of it, a->d goes 5 -> 55 and
    // b->c is deleted.
    let mut del = RoaringTreemap::new();
    del.insert(eids[1]);
    del.insert(eids[5]);
    applied!(g, |w| g.delete_relationships(&del, &mut w)).unwrap();
    applied!(g, |w| g
        .set_relationships_attributes(&with_w(&[(eids[4], 55)]), &mut w))
    .unwrap();
    let added = g
        .relationship_id_space()
        .reserve(1, &RoaringTreemap::new())
        .expect("reserved")[0];
    g.create_relationships_bulk(&ty, &[a], &[b], &[added])
        .expect("freshly reserved ids are creatable");
    applied!(g, |w| g
        .import_relationship_attrs(&with_w(&[(added, 8)]), &mut w));
    assert_eq!(
        held(&g),
        vec![eids[0], eids[2], added],
        "w = 1, 3, 8: the writes behind the cursor are in, the deleted edge's removal included"
    );

    build_to_end(&mut g, 2);
    let values = [1, 2, 3, 4, 5, 6, 7, 8, 55];
    assert_eq!(
        contents(&g, EntityType::Relationship, &ty, &attr, &values),
        one_pass(&g, EntityType::Relationship, &ty, &attr, &values)
    );
    assert_eq!(
        held(&g),
        vec![eids[0], eids[2], eids[3], eids[6], added, eids[4]],
        "w = 1, 3, 4, 7, 8, 55"
    );
}

/// An edge write is placed by its `(src, dst)` pair, source first, the order batches read edges
/// in. With the cursor at 1->3, an edge 2->1 is ahead of it even though its destination is lower,
/// so a write to it waits for its batch; 1->0 is behind, so a write to it is applied at once.
#[test]
fn an_edge_write_is_placed_by_its_source_then_its_destination() {
    ensure_graphblas();
    let mut g = Graph::new(64, 64, 10, 1, "t");
    let ty = ArcStr::from("R");
    let attr = ArcStr::from("w");
    let aid = g.get_or_create_rel_attr_id(&attr);
    let nodes = reserve_nodes(&mut g, 4);
    g.create_nodes(&nodes.iter().copied().collect())
        .expect("freshly reserved ids are creatable");
    // In batch order: 0->2, 1->0, 1->3, 2->1; w = 1..=4.
    let (srcs, dsts) = (
        [nodes[0], nodes[1], nodes[1], nodes[2]],
        [nodes[2], nodes[0], nodes[3], nodes[1]],
    );
    let eids: Vec<u64> = g
        .relationship_id_space()
        .reserve(srcs.len(), &RoaringTreemap::new())
        .expect("reserved");
    g.create_relationships_bulk(&ty, &srcs, &dsts, &eids)
        .expect("freshly reserved ids are creatable");
    let with_w = |pairs: &[(u64, i64)]| -> FxHashMap<u64, Vec<(u16, Value)>> {
        pairs
            .iter()
            .map(|&(eid, w)| (eid, vec![(aid, Value::Int(w))]))
            .collect()
    };
    let initial: Vec<(u64, i64)> = eids.iter().copied().zip(1..).collect();
    applied!(g, |w| g
        .import_relationship_attrs(&with_w(&initial), &mut w));
    g.falkordb_index
        .create_building(EntityType::Relationship, &ty, &attr);

    // Two edges, 0->2 and 1->0; the next batch resumes at 1->3.
    assert!(graph_writes::run_indexer_batch(&mut g, 2));
    assert_eq!(
        cursor(&g, EntityType::Relationship, &ty, &attr),
        Some(BuildCursor::Edge {
            src: NodeId::from(nodes[1]),
            dst: NodeId::from(nodes[3])
        })
    );

    // 1->0 goes 2 -> 20 (behind the cursor); 2->1 goes 4 -> 40 (ahead of it).
    applied!(g, |w| g.set_relationships_attributes(
        &with_w(&[(eids[1], 20), (eids[3], 40)]),
        &mut w
    ))
    .unwrap();
    let values = [1, 2, 3, 4, 20, 40];
    let (per_value, ..) = contents(&g, EntityType::Relationship, &ty, &attr, &values);
    let at = |v: i64| per_value.iter().find(|(x, _)| *x == v).unwrap().1.clone();
    assert_eq!(at(20), vec![eids[1]], "1->0 is behind the cursor");
    assert!(at(40).is_empty(), "2->1 is ahead of the cursor");

    build_to_end(&mut g, 2);
    assert_eq!(
        contents(&g, EntityType::Relationship, &ty, &attr, &values),
        one_pass(&g, EntityType::Relationship, &ty, &attr, &values)
    );
}

/// One unit of work deletes an edge behind the cursor and creates an edge that reuses its id ahead
/// of the cursor, as a replica applying a buffer of a C master's writes can (C reuses a freed id
/// at once). When the removal is applied, the id's place is the new edge's, ahead of the cursor,
/// yet the column must lose the deleted edge's tuple and hold nothing for the new edge until its
/// batch: with a value other than the deleted edge's, and with the same value, where the unit's
/// removal and addition of that one tuple collapse to the addition.
#[test]
#[allow(
    clippy::many_single_char_names,
    reason = "g, v, w, ty: the graph, values and type every test here uses"
)]
fn an_edge_id_reused_ahead_of_the_cursor_leaves_no_tuple_behind() -> TestResult {
    for new_w in [9, 1] {
        ensure_graphblas();
        let mut g = Graph::new(64, 64, 10, 1, "t");
        let ty = ArcStr::from("R");
        let attr = ArcStr::from("w");
        let aid = g.get_or_create_rel_attr_id(&attr);
        let nodes = reserve_nodes(&mut g, 4);
        g.create_nodes(&nodes.iter().copied().collect())
            .expect("freshly reserved ids are creatable");
        let (a, b, c, d) = (nodes[0], nodes[1], nodes[2], nodes[3]);
        // In batch order: a->b, a->c, c->d; w = 1..=3.
        let (srcs, dsts) = ([a, a, c], [b, c, d]);
        let eids: Vec<u64> = g
            .relationship_id_space()
            .reserve(srcs.len(), &RoaringTreemap::new())
            .expect("reserved");
        g.create_relationships_bulk(&ty, &srcs, &dsts, &eids)
            .expect("freshly reserved ids are creatable");
        let with_w = |pairs: &[(u64, i64)]| -> FxHashMap<u64, Vec<(u16, Value)>> {
            pairs
                .iter()
                .map(|&(eid, w)| (eid, vec![(aid, Value::Int(w))]))
                .collect()
        };
        let initial: Vec<(u64, i64)> = eids.iter().copied().zip(1..).collect();
        applied!(g, |w| g
            .import_relationship_attrs(&with_w(&initial), &mut w));
        g.falkordb_index
            .create_building(EntityType::Relationship, &ty, &attr);

        // One edge, a->b; the next batch resumes at a->c.
        assert!(graph_writes::run_indexer_batch(&mut g, 1));
        assert_eq!(
            cursor(&g, EntityType::Relationship, &ty, &attr),
            Some(BuildCursor::Edge {
                src: NodeId::from(a),
                dst: NodeId::from(c)
            })
        );
        let held = |g: &Graph| contents(g, EntityType::Relationship, &ty, &attr, &[]).1;
        assert_eq!(held(&g), vec![eids[0]]);

        // One unit of work: delete a->b, then create d->a under its id, as a replica creates an
        // edge under the id its master gave it (`effects/v3/apply.rs`).
        let mut w = IndexDocs::default();
        let mut del = RoaringTreemap::new();
        del.insert(eids[0]);
        g.delete_relationships(&del, &mut w).unwrap();
        let reused = eids[0];
        g.create_relationships_bulk(&ty, &[d], &[a], &[reused])
            .expect("a freed id is creatable");
        g.import_relationship_attrs(&with_w(&[(reused, new_w)]), &mut w);
        g.apply_index_writes(&mut w)?;
        assert!(
            held(&g).is_empty(),
            "w = {new_w}: a->b's tuple is out, and d->a, ahead of the cursor, waits for its batch"
        );

        build_to_end(&mut g, 1);
        let values = [1, 2, 3, new_w];
        assert_eq!(
            contents(&g, EntityType::Relationship, &ty, &attr, &values),
            one_pass(&g, EntityType::Relationship, &ty, &attr, &values),
            "w = {new_w}"
        );
    }
    Ok(())
}

/// `Person` nodes 0..10 with `v = 10 * id`, node 4 deleted (a gap in the rows), and `R` edges with
/// several per source node and one multi-edge pair, so batches stop inside and between rows and
/// inside the pair. Both columns are created, and `Building`.
fn scan_fixture() -> (Graph, ArcStr, ArcStr, ArcStr, ArcStr) {
    let v = ArcStr::from("v");
    let (mut g, label, ids) = people_with(&v, &(0..10).map(|i| i * 10).collect::<Vec<_>>());
    let ty = ArcStr::from("R");
    let w = ArcStr::from("w");
    let aid = g.get_or_create_rel_attr_id(&w);
    // Five edges out of node 1 (three of them 1->2), two out of node 7, one out of node 8.
    let (srcs, dsts) = ([1u64, 1, 1, 1, 1, 7, 7, 8], [2u64, 2, 2, 3, 9, 8, 9, 9]);
    let eids: Vec<u64> = g
        .relationship_id_space()
        .reserve(srcs.len(), &RoaringTreemap::new())
        .expect("reserved");
    g.create_relationships_bulk(&ty, &srcs, &dsts, &eids)
        .expect("freshly reserved ids are creatable");
    let mut attrs: FxHashMap<u64, Vec<(u16, Value)>> = FxHashMap::default();
    for (i, &eid) in eids.iter().enumerate() {
        attrs.insert(eid, vec![(aid, Value::Int(i as i64))]);
    }
    applied!(g, |w| g.import_relationship_attrs(&attrs, &mut w));
    let mut del = RoaringTreemap::new();
    del.insert(ids[4]);
    applied!(g, |w| g.delete_nodes(&del, &mut w)).unwrap();
    for (entity, l, a) in [
        (EntityType::Node, &label, &v),
        (EntityType::Relationship, &ty, &w),
    ] {
        g.falkordb_index.create_building(entity, l, a);
    }
    (g, label, v, ty, w)
}

/// Batches of any size ends with the column a one-pass build has: nothing dropped or
/// doubled where a batch stops, for nodes (with a gap in the ids) and for edges (with batches stopping
/// inside rows and inside a multi-edge pair).
#[test]
fn any_batch_size_builds_the_one_pass_column() {
    let node_values: Vec<i64> = (0..10).map(|i| i * 10).collect();
    let edge_values: Vec<i64> = (0..8).collect();
    for batch in [1usize, 2, 3, 7, 64] {
        let (mut g, label, v, ty, w) = scan_fixture();
        let nodes = one_pass(&g, EntityType::Node, &label, &v, &node_values);
        let edges = one_pass(&g, EntityType::Relationship, &ty, &w, &edge_values);
        assert_eq!(nodes.1.len(), 9, "ten nodes, one deleted");
        assert_eq!(edges.1.len(), 8);

        build_to_end(&mut g, batch);
        assert_eq!(
            contents(&g, EntityType::Node, &label, &v, &node_values),
            nodes,
            "nodes, {batch} per batch"
        );
        assert_eq!(
            contents(&g, EntityType::Relationship, &ty, &w, &edge_values),
            edges,
            "edges, {batch} per batch"
        );
    }
}

/// While a column is building, a read of it scans, and the scan keeps what the built column will
/// answer: at every cursor a build passes through, for nodes and for edges, for each shape a
/// column serves. The planner drops the predicate it hands an index scan, so nothing else checks
/// the scan's rows; a scan that kept them all would return every entity of the label. `= null`,
/// and a range with a null bound, hold for nothing, and are answered with no rows rather than
/// declined.
#[test]
fn a_building_columns_scan_keeps_what_the_built_column_answers() {
    let (mut g, label, v, ty, w) = scan_fixture();
    let int = Value::Int;
    let range =
        |key: &ArcStr, min: Option<i64>, max: Option<i64>, inclusive: bool| IndexQuery::Range {
            key: key.clone(),
            min: min.map(int),
            max: max.map(int),
            include_min: inclusive,
            include_max: inclusive,
        };
    let in_list = |key: &ArcStr, values: &[Value]| IndexQuery::InList {
        key: key.clone(),
        list: Value::List(Arc::new(values.iter().cloned().collect())),
    };
    let equal = |key: &ArcStr, value: Value| IndexQuery::Equal {
        key: key.clone(),
        value,
    };
    let bounds = |key: &ArcStr, min: Value, max: Value| IndexQuery::Range {
        key: key.clone(),
        min: Some(min),
        max: Some(max),
        include_min: true,
        include_max: true,
    };
    // Node `v` is `10 * id` over ids 0..10 with node 4 deleted; edge `w` is 0..8.
    let node_queries = [
        eq(&v, 30),
        eq(&v, 40),
        eq(&v, 35),
        equal(&v, Value::Float(30.0)),
        equal(&v, Value::Null),
        range(&v, Some(20), Some(60), true),
        range(&v, Some(20), Some(60), false),
        range(&v, Some(50), None, true),
        range(&v, None, Some(30), false),
        bounds(&v, Value::Null, int(60)),
        bounds(&v, int(20), Value::Null),
        in_list(&v, &[int(10), int(70), int(70), int(1000)]),
        IndexQuery::Or(vec![
            eq(&v, 0),
            in_list(&v, &[int(90)]),
            equal(&v, Value::Null),
        ]),
    ];
    let edge_queries = [
        eq(&w, 3),
        equal(&w, Value::Null),
        range(&w, Some(2), Some(5), true),
        bounds(&w, Value::Null, int(5)),
        in_list(&w, &[int(0), int(7)]),
        IndexQuery::Or(vec![eq(&w, 1), eq(&w, 7)]),
        IndexQuery::Or(vec![eq(&w, 1), equal(&w, Value::Null)]),
    ];
    let labels: OrderSet<ArcStr> = std::iter::once(label.clone()).collect();
    let sorted = |mut ids: Vec<u64>| {
        ids.sort_unstable();
        ids
    };

    // What each scan kept, at every cursor: `(edge?, query, kept)`.
    let mut kept: Vec<(bool, usize, Vec<u64>)> = Vec::new();
    // Ten nodes and eight edges, two per batch: a build that stops moving fails here rather than
    // looping forever.
    for batch in 0.. {
        assert!(batch < 64, "the build stopped making progress");
        for (i, q) in node_queries.iter().enumerate() {
            if let Some(Err(scan_filter)) = g.query_index_nodes(&label, q) {
                let scan_filter = scan_filter
                    .resolve(|attr| g.get_node_attribute_id(attr).map(|attr| attr as u16))
                    .expect("registered");
                let ids = g
                    .get_nodes(&labels, 0)
                    .filter(|&id| g.node_matches(id, &scan_filter))
                    .map(u64::from)
                    .collect();
                kept.push((false, i, sorted(ids)));
            }
        }
        for (i, q) in edge_queries.iter().enumerate() {
            if let Some(Err(scan_filter)) = g.query_index_edges(&ty, q) {
                let scan_filter = scan_filter
                    .resolve(|attr| {
                        g.get_relationship_attribute_id(attr)
                            .map(|attr| attr as u16)
                    })
                    .expect("registered");
                let ids = g
                    .get_all_edges(&ty)
                    .into_iter()
                    .filter(|&(_, _, edge)| g.relationship_matches(edge, &scan_filter))
                    .map(|(_, _, edge)| u64::from(edge))
                    .collect();
                kept.push((true, i, sorted(ids)));
            }
        }
        if !g.falkordb_index.has_building_columns() {
            break;
        }
        graph_writes::run_indexer_batch(&mut g, 2);
    }
    for edges in [false, true] {
        let queries = if edges {
            edge_queries.len()
        } else {
            node_queries.len()
        };
        for i in 0..queries {
            assert!(
                kept.iter()
                    .filter(|&&(e, j, _)| e == edges && j == i)
                    .count()
                    >= 2,
                "edges={edges}, query {i}: scanned at more than one cursor"
            );
        }
    }

    for (edges, i, scanned) in kept {
        let built = if edges {
            match g.query_index_edges(&ty, &edge_queries[i]) {
                Some(Ok(rows)) => rows.map(|(_, _, edge)| u64::from(edge)).collect(),
                _ => panic!("edge query {i}: a built column serves it"),
            }
        } else {
            match g.query_index_nodes(&label, &node_queries[i]) {
                Some(Ok(rows)) => rows.map(u64::from).collect(),
                _ => panic!("node query {i}: a built column serves it"),
            }
        };
        assert_eq!(scanned, sorted(built), "edges={edges}, query {i}");
    }
}

/// A node batch reads its size and no more: after each batch the column holds exactly the nodes
/// read so far, all of them below the cursor, so nine nodes take exactly `ceil(9 / batch)` batches,
/// the last of which flips the column `Ready`. A batch that read further than it moved the cursor
/// would leave nodes at or above the cursor in the column.
#[test]
fn a_node_batch_reads_at_most_its_size() {
    let attr = ArcStr::from("v");
    for (batch, batches) in [(1usize, 9usize), (2, 5), (4, 3), (9, 1), (10, 1)] {
        let (mut g, label, ids) = people_with(&attr, &(1..=9).collect::<Vec<_>>());
        create_index_on(&mut g, &label, &attr);
        for k in 1..=batches {
            let read = (k * batch).min(ids.len());
            assert_eq!(
                graph_writes::run_indexer_batch(&mut g, batch),
                read < ids.len(),
                "batch {batch}, #{k}: Building until the last"
            );
            assert_eq!(
                range_scan(&g, &label, &attr, 0, 100),
                ids[..read].to_vec(),
                "batch {batch}, #{k}: the column holds exactly the nodes read so far"
            );
            assert_eq!(
                cursor(&g, EntityType::Node, &label, &attr),
                ids.get(read).map(|&id| BuildCursor::Node(NodeId::from(id))),
                "batch {batch}, #{k}: the cursor is past them"
            );
        }
    }
}

/// A batch of size zero reads nothing, for a node column and for an edge column: the column stays
/// empty and `Building`, and the build that follows still reaches every entity. C's populate reads
/// nothing for a zero batch either (`indexed < batch_size || multi`, `src/index/index_construct.c`).
#[test]
#[allow(
    clippy::many_single_char_names,
    reason = "g, v, w, ty: the graph, values and type every test here uses"
)]
fn a_batch_of_size_zero_reads_nothing() {
    for entity in [EntityType::Node, EntityType::Relationship] {
        let (mut g, label, v, ty, w) = scan_fixture();
        let (l, a, other, values): (_, _, _, Vec<i64>) = match entity {
            EntityType::Node => (
                &label,
                &v,
                (EntityType::Relationship, &ty, &w),
                (0..10).map(|i| i * 10).collect(),
            ),
            EntityType::Relationship => (&ty, &w, (EntityType::Node, &label, &v), (0..8).collect()),
        };
        g.falkordb_index.drop_column(other.0, other.1, other.2);

        assert!(
            graph_writes::run_indexer_batch(&mut g, 0),
            "{entity:?}: still Building"
        );
        assert!(
            contents(&g, entity, l, a, &[]).1.is_empty(),
            "{entity:?}: nothing read"
        );

        build_to_end(&mut g, 2);
        assert_eq!(
            contents(&g, entity, l, a, &values),
            one_pass(&g, entity, l, a, &values),
            "{entity:?}"
        );
    }
}

/// The same unit of work against a `Building` column, on a node the batches already indexed and on
/// one they have not reached: neither the old value nor the SET's value may survive the DELETE.
#[test]
fn set_then_delete_in_one_batch_during_a_build() -> TestResult {
    let attr = ArcStr::from("v");
    let (mut g, label, ids) = people_with(&attr, &[1, 2, 3]);
    create_index_on(&mut g, &label, &attr);
    assert!(graph_writes::run_indexer_batch(&mut g, 1));
    assert_eq!(range_scan(&g, &label, &attr, 0, 10), vec![ids[0]]);

    // SET ids[0].v = 5, ids[2].v = 5, then DELETE both, as `Pending::commit` orders them.
    let aid = g.get_or_create_node_attr_id(&attr);
    let mut attrs = FxHashMap::default();
    attrs.insert(ids[0], vec![(aid, Value::Int(5))]);
    attrs.insert(ids[2], vec![(aid, Value::Int(5))]);
    let mut writes = IndexDocs::default();
    g.set_nodes_attributes(&attrs, &mut writes).unwrap();
    let mut del = RoaringTreemap::new();
    del.insert(ids[0]);
    del.insert(ids[2]);
    g.delete_nodes(&del, &mut writes).unwrap();
    g.apply_index_writes(&mut writes)?;

    build_to_end(&mut g, 1);
    assert_eq!(
        range_scan(&g, &label, &attr, 0, 10),
        vec![ids[1]],
        "neither deleted node's old value nor its SET value survives"
    );
    Ok(())
}

// --- DROP and CREATE INDEX while a column is building ---

/// DROP INDEX while the column is building takes everything already indexed with it — what the
/// batches put there lives in the column — and leaves no batch anything to do.
/// Writes after the drop stage nothing.
#[test]
fn dropping_a_building_column_leaves_nothing_behind() {
    let attr = ArcStr::from("v");
    let (mut g, label, ids) = people_with(&attr, &[10, 20]);
    create_index_on(&mut g, &label, &attr);
    assert!(graph_writes::run_indexer_batch(&mut g, 1));
    set_attr(&mut g, ids[0], &attr, Value::Int(30));

    drop_index_on(&mut g, &label, &attr);
    assert!(!g.falkordb_index.has_building_columns());
    assert!(
        g.falkordb_index
            .column(EntityType::Node, &label, &attr)
            .is_none()
    );
    assert!(
        !graph_writes::run_indexer_batch(&mut g, usize::MAX),
        "nothing left to build"
    );
    assert!(
        g.falkordb_index
            .column(EntityType::Node, &label, &attr)
            .is_none()
    );

    // Indexing stopped: a later write to the attribute stages nothing.
    let aid = g.get_or_create_node_attr_id(&attr);
    let mut attrs = FxHashMap::default();
    attrs.insert(ids[1], vec![(aid, Value::Int(40))]);
    let mut writes = IndexDocs::default();
    g.set_nodes_attributes(&attrs, &mut writes).unwrap();
    assert!(writes.native.is_empty(), "no column, so nothing to index");
}

/// DROP then CREATE INDEX on the same column mid-build: the new column starts from the first node,
/// so a value that changed while no index existed is indexed as it is now, and the old one is gone.
#[test]
fn recreating_a_building_column_restarts_its_build() {
    let attr = ArcStr::from("v");
    let (mut g, label, ids) = people_with(&attr, &[10, 20]);
    create_index_on(&mut g, &label, &attr);
    assert!(graph_writes::run_indexer_batch(&mut g, 1));

    drop_index_on(&mut g, &label, &attr);
    set_attr(&mut g, ids[0], &attr, Value::Int(15)); // while no index exists
    create_index_on(&mut g, &label, &attr);
    assert_eq!(
        cursor(&g, EntityType::Node, &label, &attr),
        Some(BuildCursor::new(EntityType::Node)),
        "the re-created column starts over"
    );

    build_to_end(&mut g, 1);
    assert_eq!(range_scan(&g, &label, &attr, 10, 10), Vec::<u64>::new());
    assert_eq!(range_scan(&g, &label, &attr, 15, 15), vec![ids[0]]);
    assert_eq!(range_scan(&g, &label, &attr, 20, 20), vec![ids[1]]);
}

/// CREATE INDEX on a second attribute of the same label while the first is building adds a column
/// of its own, starting from the first node, and leaves the first column's cursor alone; each
/// column ends up with its own values.
#[test]
fn indexing_a_second_attribute_leaves_the_first_build_alone() {
    let v = ArcStr::from("v");
    let w = ArcStr::from("w");
    let (mut g, label, ids) = people_with(&v, &[10, 20]);
    for (&id, value) in ids.iter().zip([1, 2]) {
        set_attr(&mut g, id, &w, Value::Int(value));
    }
    create_index_on(&mut g, &label, &v);
    assert!(graph_writes::run_indexer_batch(&mut g, 1));
    let v_cursor = cursor(&g, EntityType::Node, &label, &v);
    assert_eq!(v_cursor, Some(BuildCursor::Node(NodeId::from(ids[1]))));

    create_index_on(&mut g, &label, &w);
    assert_eq!(
        cursor(&g, EntityType::Node, &label, &w),
        Some(BuildCursor::new(EntityType::Node))
    );
    assert_eq!(
        cursor(&g, EntityType::Node, &label, &v),
        v_cursor,
        "the first column's build is untouched"
    );

    build_to_end(&mut g, 1);
    assert_eq!(range_scan(&g, &label, &v, 0, 100), vec![ids[0], ids[1]]);
    assert_eq!(range_scan(&g, &label, &w, 2, 2), vec![ids[1]]);
}

// --- The replica's write paths ---
//
// A replica applies effects through its own `Graph` entry points, not the query path's. Each
// test drives one of them the way `effects::v3::apply` does and checks the replica's column.

/// CREATE_NODE then UPDATE_NODE, as the replica applies them: labels through
/// `set_node_labels_product`, values through `set_nodes_attributes_rows_of_labels`. The update
/// must remove the old value as well as add the new one.
#[test]
fn replica_node_rows_maintain_the_index() {
    ensure_graphblas();
    let mut g = Graph::new(64, 64, 10, 1, "t");
    let label = ArcStr::from("Person");
    let attr = ArcStr::from("v");
    g.falkordb_index
        .create_column(EntityType::Node, &label, &attr);
    let lid = g.get_label_id_mut("Person").0 as u64;
    let aid = g.get_or_create_node_attr_id(&attr);

    // CREATE_NODE: two nodes, v = 5 and 6.
    let ids = reserve_nodes(&mut g, 2);
    g.create_nodes(&ids.iter().copied().collect())
        .expect("freshly reserved ids are creatable");
    applied!(g, |w| g.set_node_labels_product(&ids, &[lid], &mut w, true));
    applied!(g, |w| g.set_nodes_attributes_rows_of_labels(
        &ids,
        &[lid],
        &[aid],
        &[Value::Int(5), Value::Int(6)],
        &mut w,
    ))
    .unwrap();
    assert_eq!(
        range_scan(&g, &label, &attr, 0, 100),
        ids,
        "created nodes are indexed"
    );

    // UPDATE_NODE: the first node's v goes 5 -> 9.
    applied!(g, |w| g.set_nodes_attributes_rows_of_labels(
        &ids[..1],
        &[lid],
        &[aid],
        &[Value::Int(9)],
        &mut w,
    ))
    .unwrap();
    assert!(
        range_scan(&g, &label, &attr, 5, 5).is_empty(),
        "the old value is gone"
    );
    assert_eq!(range_scan(&g, &label, &attr, 9, 9), vec![ids[0]]);
}

/// SET_LABELS on a node that already has attributes, as the replica applies it.
#[test]
fn replica_set_labels_indexes_existing_attrs() {
    let (mut g, label, attr, id) = unlabeled_graph_with_index();
    set_attr(&mut g, id, &attr, Value::Int(5));
    let lid = g.get_label_id_mut("Person").0 as u64;
    applied!(g, |w| g.set_node_labels_product(
        &[id],
        &[lid],
        &mut w,
        false
    ));
    assert_eq!(range_scan(&g, &label, &attr, 4, 6), vec![id]);
}

/// UPDATE_EDGE, as the replica applies it: one record is one type, through
/// `set_relationships_attributes_of_type`.
#[test]
fn replica_edge_update_of_type_maintains_the_index() {
    ensure_graphblas();
    let mut g = Graph::new(64, 64, 10, 1, "t");
    let ty = ArcStr::from("R");
    let attr = ArcStr::from("w");
    g.falkordb_index
        .create_column(EntityType::Relationship, &ty, &attr);
    let aid = g.get_or_create_rel_attr_id(&attr);
    let nodes = reserve_nodes(&mut g, 2);
    g.create_nodes(&nodes.iter().copied().collect())
        .expect("freshly reserved ids are creatable");
    let ids: Vec<u64> = g
        .relationship_id_space()
        .reserve(1, &RoaringTreemap::new())
        .expect("reserved");
    g.create_relationships_bulk(&ty, &nodes[..1], &nodes[1..], &ids)
        .expect("freshly reserved ids are creatable");
    let type_id = g.get_type_id_mut("R");

    let attrs_of = |w: i64| -> FxHashMap<u64, Vec<(u16, Value)>> {
        std::iter::once((ids[0], vec![(aid, Value::Int(w))])).collect()
    };
    applied!(g, |w| g.set_relationships_attributes_of_type(
        type_id,
        &attrs_of(10),
        &mut w
    ))
    .unwrap();
    applied!(g, |w| g.set_relationships_attributes_of_type(
        type_id,
        &attrs_of(20),
        &mut w
    ))
    .unwrap();

    let scan = |lo: i64, hi: i64| -> Vec<u64> {
        g.falkordb_index
            .column(EntityType::Relationship, &ty, &attr)
            .unwrap()
            .range(Some(&Value::Int(lo)), Some(&Value::Int(hi)), true, true)
            .collect()
    };
    assert!(scan(10, 10).is_empty(), "the old value is gone");
    assert_eq!(scan(20, 20), ids);
}

// --- One buffer per unit of work ---

/// SET then DELETE of one node inside one unit of work. `Pending::commit` runs its SETs before
/// its DELETEs and stages both into one buffer, so the batch holds `add (5, n)` from the SET and
/// then `remove (5, n)` from the DELETE. Applying all removes and then all adds would leave the
/// deleted node in the column, and it would come back as a wrong row once the id is reused. The
/// buffer keeps each entry's last change, so the remove wins.
#[test]
fn set_then_delete_in_one_batch_leaves_no_entry() -> TestResult {
    let (mut g, label, attr, ids) = graph_with_index(2);
    set_attr(&mut g, ids[0], &attr, Value::Int(1));
    set_attr(&mut g, ids[1], &attr, Value::Int(2));

    // One unit of work, in `Pending::commit`'s order: SET n.v = 5, then DELETE n.
    let aid = g.get_or_create_node_attr_id(&attr);
    let mut attrs = FxHashMap::default();
    attrs.insert(ids[0], vec![(aid, Value::Int(5))]);
    let mut writes = IndexDocs::default();
    g.set_nodes_attributes(&attrs, &mut writes).unwrap();
    let mut del = RoaringTreemap::new();
    del.insert(ids[0]);
    g.delete_nodes(&del, &mut writes).unwrap();
    g.apply_index_writes(&mut writes)?;

    assert!(
        range_scan(&g, &label, &attr, 5, 5).is_empty(),
        "the deleted node's new value must not be indexed"
    );
    assert!(
        range_scan(&g, &label, &attr, 1, 1).is_empty(),
        "nor its old one"
    );
    assert_eq!(
        range_scan(&g, &label, &attr, 0, 10),
        vec![ids[1]],
        "the untouched node is all that is left"
    );
    Ok(())
}

// --- Indexer batch commits ---

/// An MVCC graph of `:Person` nodes with `v` = each of `values`, and a `Building` column on
/// `(:Person, v)`.
fn mvcc_building(values: &[i64]) -> (Arc<MvccGraph>, ArcStr, ArcStr, Vec<u64>) {
    let attr = ArcStr::from("v");
    let (mut g, label, ids) = people_with(&attr, values);
    create_index_on(&mut g, &label, &attr);
    (MvccGraph::from_graph(g), label, attr, ids)
}

/// An indexer batch of at most `budget` entities of index `id`, applied to a new build version of
/// `mvcc`'s published one, as a builder's job prepares it: the version and the batch.
fn prepare(
    mvcc: &MvccGraph,
    id: &IndexId,
    budget: usize,
) -> (Graph, PreparedBatch) {
    let mut version = mvcc.read().new_build_version();
    let batch = version
        .indexer_prepare(id, budget)
        .expect("the index is Building");
    (version, batch)
}

/// What a writer that forked as a reader does as it escalates, as the host's
/// `QuerySession::check_fork` does: refuse a stale `fork`, and rebase one that is not onto the
/// indexer batches published since it was made.
fn escalate(
    mvcc: &MvccGraph,
    fork: &mut Graph,
) -> Result<(), CommitError> {
    if mvcc.is_stale(fork) {
        return Err(CommitError::Stale);
    }
    mvcc.rebase_onto_indexer_batches(fork);
    Ok(())
}

/// One writer's unit of work on `mvcc`: fork, `write` into the fork, commit it.
fn commit_write(
    mvcc: &Arc<MvccGraph>,
    write: impl FnOnce(&mut Graph),
) {
    let mut fork = mvcc.fork();
    write(&mut fork);
    mvcc.commit(fork).expect("the write commits");
}

/// With nothing committed since its version was made, an indexer batch publishes that version
/// itself. The batch changes no data, so the data version stays.
#[test]
fn an_indexer_batch_with_nothing_committed_since_publishes_its_version() {
    let (mvcc, label, attr, ids) = mvcc_building(&[10, 20, 30, 40]);
    let id = IndexId::Column(EntityType::Node, (label.clone(), attr.clone()));
    let data_version = mvcc.read().version;

    let (prepared, batch) = prepare(&mvcc, &id, 2);
    assert_eq!(
        mvcc.commit_indexer_batch(prepared, &batch),
        Ok(IndexerCommit::Same)
    );
    let published = mvcc.read();
    let published = &*published;
    assert_eq!(published.version, data_version, "the data version stays");
    assert_eq!(
        cursor(published, EntityType::Node, &label, &attr),
        Some(BuildCursor::Node(NodeId::from(ids[2])))
    );
    assert_eq!(
        range_scan(published, &label, &attr, 0, 100),
        ids[..2].to_vec()
    );
}

/// When only another index's batch committed since, an indexer batch puts its column into a new
/// build version of the published one: both batches' progress is kept.
#[test]
fn an_indexer_batch_after_another_columns_batch_swaps_its_column_in() {
    let (g, label, v, ty, w) = scan_fixture();
    let mvcc = MvccGraph::from_graph(g);
    let nodes = IndexId::Column(EntityType::Node, (label.clone(), v.clone()));
    let edges = IndexId::Column(EntityType::Relationship, (ty.clone(), w.clone()));

    let (node_version, node_batch) = prepare(&mvcc, &nodes, 3);
    let (edge_version, edge_batch) = prepare(&mvcc, &edges, 2);
    // What each batch's own version holds in its column, which the commits consume.
    let columns = [
        (EntityType::Node, &label, &v, &node_version),
        (EntityType::Relationship, &ty, &w, &edge_version),
    ]
    .map(|(entity, l, a, version)| {
        (
            entity,
            l,
            a,
            cursor(version, entity, l, a),
            contents(version, entity, l, a, &[]),
        )
    });
    assert_eq!(
        mvcc.commit_indexer_batch(edge_version, &edge_batch),
        Ok(IndexerCommit::Same)
    );
    assert_eq!(
        mvcc.commit_indexer_batch(node_version, &node_batch),
        Ok(IndexerCommit::Swap)
    );

    let published = mvcc.read();
    let published = &*published;
    for (entity, l, a, batch_cursor, batch_contents) in columns {
        assert_eq!(cursor(published, entity, l, a), batch_cursor, "{entity:?}");
        assert_eq!(
            contents(published, entity, l, a, &[]),
            batch_contents,
            "{entity:?}"
        );
        assert!(cursor(published, entity, l, a).is_some(), "{entity:?}");
    }
}

/// A reader keeps the published version it loaded across an indexer batch's commit, however the
/// batch goes in. The commit only reads the published version and publishes a version of its own.
#[test]
fn an_indexer_batch_commit_leaves_a_held_published_version_alone() {
    // Same, and CatchUp after a writer: one column.
    for overtaken in [false, true] {
        let (mvcc, label, attr, ids) = mvcc_building(&[10, 20, 30, 40]);
        let id = IndexId::Column(EntityType::Node, (label.clone(), attr.clone()));
        let (prepared, batch) = prepare(&mvcc, &id, 2);
        if overtaken {
            commit_write(&mvcc, |g| set_attr(g, ids[0], &attr, Value::Int(15)));
        }
        let held = mvcc.read();
        let reader = &*held;
        let before = cursor(reader, EntityType::Node, &label, &attr);

        let committed = mvcc.commit_indexer_batch(prepared, &batch);
        assert!(
            matches!(
                (overtaken, &committed),
                (false, Ok(IndexerCommit::Same)) | (true, Ok(IndexerCommit::CatchUp(_)))
            ),
            "{committed:?}"
        );
        assert_eq!(cursor(reader, EntityType::Node, &label, &attr), before);
        assert_ne!(
            cursor(&mvcc.read(), EntityType::Node, &label, &attr),
            before,
            "the batch's progress is published"
        );
    }

    // Swap: another column's batch committed first.
    let (g, label, v, ty, w) = scan_fixture();
    let mvcc = MvccGraph::from_graph(g);
    let nodes = IndexId::Column(EntityType::Node, (label.clone(), v.clone()));
    let edges = IndexId::Column(EntityType::Relationship, (ty, w));
    let (node_version, node_batch) = prepare(&mvcc, &nodes, 3);
    let (edge_version, edge_batch) = prepare(&mvcc, &edges, 2);
    assert_eq!(
        mvcc.commit_indexer_batch(edge_version, &edge_batch),
        Ok(IndexerCommit::Same)
    );
    let held = mvcc.read();
    let reader = &*held;
    let before = cursor(reader, EntityType::Node, &label, &v);
    assert_eq!(
        mvcc.commit_indexer_batch(node_version, &node_batch),
        Ok(IndexerCommit::Swap)
    );
    assert_eq!(cursor(reader, EntityType::Node, &label, &v), before);
}

/// An indexer batch whose column a writer dropped, or dropped and created again, since its
/// version was made publishes nothing. A column created again starts its build over: its next
/// batch reads from the first node.
#[test]
fn an_indexer_batch_on_a_dropped_or_recreated_column_publishes_nothing() {
    for recreate in [false, true] {
        let (mvcc, label, attr, ids) = mvcc_building(&[10, 20, 30]);
        let id = IndexId::Column(EntityType::Node, (label.clone(), attr.clone()));
        let (prepared, batch) = prepare(&mvcc, &id, 2);
        commit_write(&mvcc, |g| {
            drop_index_on(g, &label, &attr);
            if recreate {
                create_index_on(g, &label, &attr);
            }
        });

        let before = mvcc.read();
        assert_eq!(
            mvcc.commit_indexer_batch(prepared, &batch),
            Ok(IndexerCommit::Discarded(Discarded::Gone)),
            "recreate {recreate}"
        );
        assert!(Arc::ptr_eq(&mvcc.read(), &before), "nothing published");

        if recreate {
            let (prepared, batch) = prepare(&mvcc, &id, 2);
            assert_eq!(
                mvcc.commit_indexer_batch(prepared, &batch),
                Ok(IndexerCommit::Same)
            );
            assert_eq!(
                range_scan(&mvcc.read(), &label, &attr, 0, 100),
                ids[..2].to_vec(),
                "the build starts over"
            );
        }
    }
}

/// An indexer batch read before a writer committed catches up with the writer's changes in its
/// column, and is published with the batch's progress and the writer's values. A change below the
/// batch's new cursor is in the column; one at or above it is not, since the next batch reads it.
/// Both ways of catching up, refresh and insert, give that: the writer changes two entities, so a
/// batch of 2 inserts and one of more than 2 * [`REFRESH_COST`] refreshes.
#[test]
fn an_indexer_batch_after_a_writer_catches_up_on_its_changes() {
    let refreshes = 2 * REFRESH_COST as usize + 1;
    for (size, how) in [(refreshes, CatchUp::Refresh), (2, CatchUp::Insert)] {
        let values: Vec<i64> = (1..=size as i64 + 2).map(|i| 10 * i).collect();
        let (mvcc, label, attr, ids) = mvcc_building(&values);
        let id = IndexId::Column(EntityType::Node, (label.clone(), attr.clone()));
        let (prepared, batch) = prepare(&mvcc, &id, size);
        commit_write(&mvcc, |g| {
            set_attr(g, ids[0], &attr, Value::Int(15));
            set_attr(g, ids[size], &attr, Value::Int(35));
        });
        let data_version = mvcc.read().version;

        let committed = mvcc.commit_indexer_batch(prepared, &batch);
        assert_eq!(
            committed,
            Ok(IndexerCommit::CatchUp(how)),
            "a batch of {size}"
        );
        let published = mvcc.read();
        let published = &*published;
        assert_eq!(
            published.version, data_version,
            "{how:?}: the writer's data"
        );
        assert_eq!(
            cursor(published, EntityType::Node, &label, &attr),
            Some(BuildCursor::Node(NodeId::from(ids[size]))),
            "{how:?}: the batch's progress"
        );
        assert_eq!(
            range_scan(published, &label, &attr, 0, i64::MAX),
            ids[..size].to_vec(),
            "{how:?}: nothing at or above the cursor"
        );
        assert_eq!(
            range_scan(published, &label, &attr, 15, 15),
            vec![ids[0]],
            "{how:?}: the writer's value"
        );
        assert!(
            range_scan(published, &label, &attr, 10, 10).is_empty(),
            "{how:?}"
        );
    }
}

/// The ids of the `:Person` nodes whose `attr` is the string `value`, sorted.
fn tag_scan(
    g: &Graph,
    label: &ArcStr,
    attr: &ArcStr,
    value: &str,
) -> Vec<u64> {
    let value = Value::String(ArcStr::from(value));
    let mut ids: Vec<u64> = g
        .falkordb_index
        .column(EntityType::Node, label, attr)
        .unwrap()
        .range(Some(&value), Some(&value), true, true)
        .collect();
    ids.sort_unstable();
    ids
}

/// A batch read on an older version goes into the published copy by an insert catch-up, after a
/// writer changed one string below the batch's range (applied) and one inside it (read again).
/// The batch's string tuples land as they were read, the written entity with its published
/// value, and a reader on a version from before the writer still sees that version.
#[test]
fn an_insert_catch_up_adds_the_batchs_strings_to_the_published_copy() {
    let attr = ArcStr::from("v");
    let (mut g, label, ids) = people_with(&attr, &[0, 0, 0, 0]);
    for (i, &id) in ids.iter().enumerate() {
        set_attr(
            &mut g,
            id,
            &attr,
            Value::String(ArcStr::from(format!("s{i}"))),
        );
    }
    create_index_on(&mut g, &label, &attr);
    let mvcc = MvccGraph::from_graph(g);
    let id = IndexId::Column(EntityType::Node, (label.clone(), attr.clone()));

    // The first batch publishes `s0` and `s1`.
    let (prepared, batch) = prepare(&mvcc, &id, 2);
    assert_eq!(
        mvcc.commit_indexer_batch(prepared, &batch),
        Ok(IndexerCommit::Same)
    );
    let before = mvcc.read();

    // The second batch reads `s2` and `s3` on its own build version.
    let (prepared, batch) = prepare(&mvcc, &id, 2);
    // The writer's `w` lands below the cursor, so it is applied. Its `x` is in the batch's range,
    // so the catch-up reads it again.
    commit_write(&mvcc, |g| {
        set_attr(g, ids[0], &attr, Value::String(ArcStr::from("w")));
        set_attr(g, ids[2], &attr, Value::String(ArcStr::from("x")));
    });
    assert_eq!(
        mvcc.commit_indexer_batch(prepared, &batch),
        Ok(IndexerCommit::CatchUp(CatchUp::Insert))
    );

    let published = mvcc.read();
    for (value, want) in [
        ("w", vec![ids[0]]),
        ("s1", vec![ids[1]]),
        ("x", vec![ids[2]]),
        ("s3", vec![ids[3]]),
        ("s0", vec![]),
        ("s2", vec![]),
    ] {
        assert_eq!(tag_scan(&published, &label, &attr, value), want, "{value}");
    }
    assert_eq!(tag_scan(&before, &label, &attr, "s0"), vec![ids[0]]);
    assert_eq!(tag_scan(&before, &label, &attr, "w"), [] as [u64; 0]);
    assert!(
        tag_scan(&before, &label, &attr, "s2").is_empty(),
        "not built there yet"
    );
}

/// When writers committed after a batch was read, the batch refreshes the entities they changed if
/// that is cheaper than inserting the batch, counting each entity as [`REFRESH_COST`] tuples, and
/// inserts the batch otherwise.
#[test]
fn a_batch_refreshes_writers_changes_only_when_that_costs_less_than_inserting_it() {
    let budget = 2 * REFRESH_COST as usize;
    for (written, how) in [(1, CatchUp::Refresh), (3, CatchUp::Insert)] {
        let values: Vec<i64> = (0..=budget as i64).collect();
        let (mvcc, label, attr, ids) = mvcc_building(&values);
        let id = IndexId::Column(EntityType::Node, (label.clone(), attr.clone()));
        let (prepared, batch) = prepare(&mvcc, &id, budget);
        commit_write(&mvcc, |g| {
            for &id in &ids[..written] {
                set_attr(g, id, &attr, Value::Int(1000));
            }
        });
        assert_eq!(
            mvcc.commit_indexer_batch(prepared, &batch),
            Ok(IndexerCommit::CatchUp(how)),
            "{written} written against a batch of {budget}"
        );
        assert_eq!(
            range_scan(&mvcc.read(), &label, &attr, 1000, 1000),
            ids[..written].to_vec()
        );
    }
}

/// What a build has read ([`BuildState::Building`]) moves with its cursor. Each batch adds its
/// budget, and when a batch or a writer commits over another commit, the count goes where the
/// cursor goes: a batch's swap, refresh or insert takes the batch's, and a writer's rebase the
/// published copy's. An index created again starts over at 0.
///
/// [`BuildState::Building`]: crate::index::falkordb::versioned::BuildState::Building
#[test]
fn what_a_build_has_read_moves_with_its_cursor() {
    let (mvcc, label, v, ids) = mvcc_building(&(0..30).collect::<Vec<_>>());
    let w = ArcStr::from("w");
    commit_write(&mvcc, |g| {
        for &id in &ids {
            set_attr(g, id, &w, Value::Int(id as i64));
        }
        create_index_on(g, &label, &w);
    });
    let on = |attr: &ArcStr| IndexId::Column(EntityType::Node, (label.clone(), attr.clone()));
    let (vid, wid) = (on(&v), on(&w));
    let read = |id: &IndexId| mvcc.read().index_build_read(id);
    assert_eq!((read(&vid), read(&wid)), (Some(0), Some(0)));

    let (prepared, batch) = prepare(&mvcc, &vid, 2);
    assert_eq!(
        mvcc.commit_indexer_batch(prepared, &batch),
        Ok(IndexerCommit::Same)
    );
    assert_eq!(read(&vid), Some(2), "a batch adds its budget");

    let (prepared, batch) = prepare(&mvcc, &vid, 3);
    let (other, other_batch) = prepare(&mvcc, &wid, 4);
    assert_eq!(
        mvcc.commit_indexer_batch(other, &other_batch),
        Ok(IndexerCommit::Same)
    );
    assert_eq!(
        mvcc.commit_indexer_batch(prepared, &batch),
        Ok(IndexerCommit::Swap)
    );
    assert_eq!((read(&vid), read(&wid)), (Some(5), Some(4)), "swapped in");

    // One entity written after each batch was read: a batch of more than `REFRESH_COST` tuples
    // refreshes it, and a batch of 3 inserts itself.
    let mut expected = 5;
    for (value, (size, how)) in [
        (REFRESH_COST as usize + 1, CatchUp::Refresh),
        (3, CatchUp::Insert),
    ]
    .into_iter()
    .enumerate()
    {
        let (prepared, batch) = prepare(&mvcc, &vid, size);
        commit_write(&mvcc, |g| {
            set_attr(g, ids[0], &v, Value::Int(-1 - value as i64));
        });
        assert_eq!(
            mvcc.commit_indexer_batch(prepared, &batch),
            Ok(IndexerCommit::CatchUp(how))
        );
        expected += size as u64;
        assert_eq!(read(&vid), Some(expected), "{how:?}");
    }

    let mut fork = mvcc.fork();
    set_attr(&mut fork, ids[1], &v, Value::Int(-2));
    let (prepared, batch) = prepare(&mvcc, &vid, 2);
    assert_eq!(
        mvcc.commit_indexer_batch(prepared, &batch),
        Ok(IndexerCommit::Same)
    );
    assert_eq!(escalate(&mvcc, &mut fork), Ok(()));
    mvcc.commit(fork).expect("the write commits");
    assert_eq!(read(&vid), Some(expected + 2), "a rebased writer's");

    commit_write(&mvcc, |g| {
        g.falkordb_index.drop_column(EntityType::Node, &label, &v);
        g.falkordb_index
            .create_building(EntityType::Node, &label, &v);
    });
    assert_eq!(read(&vid), Some(0), "created again");
}

/// A batch whose catch-up is limited publishes nothing when the catch-up would do more than the
/// limit: refresh more entities, or insert more tuples (the batch's, and one for each written
/// entity it reads again), whichever it chose. At the limit it catches up. A batch that published
/// nothing leaves the index as it was, still `Building`.
#[test]
fn a_batch_publishes_nothing_rather_than_catch_up_past_its_limit() {
    let budget = 3 * REFRESH_COST as usize;
    for (written, how, work) in [
        (2, CatchUp::Refresh, 2),
        (3, CatchUp::Insert, budget as u64 + 3),
    ] {
        for limit in [work, work - 1] {
            let values: Vec<i64> = (0..2 * budget as i64).collect();
            let (mvcc, label, attr, ids) = mvcc_building(&values);
            let id = IndexId::Column(EntityType::Node, (label.clone(), attr.clone()));
            let (prepared, mut batch) = prepare(&mvcc, &id, budget);
            batch.limit_catch_up(limit);
            commit_write(&mvcc, |g| {
                for &id in &ids[..written] {
                    set_attr(g, id, &attr, Value::Int(-1));
                }
            });
            let committed = mvcc.commit_indexer_batch(prepared, &batch);
            let published = mvcc.read();
            let what = format!("{written} written, limit {limit}");
            if limit == work {
                assert_eq!(committed, Ok(IndexerCommit::CatchUp(how)), "{what}");
                assert_eq!(
                    published.index_build_read(&id),
                    Some(budget as u64),
                    "{what}"
                );
            } else {
                assert_eq!(
                    committed,
                    Ok(IndexerCommit::Discarded(Discarded::CatchUpTooLarge)),
                    "{what}"
                );
                assert_eq!(
                    cursor(&published, EntityType::Node, &label, &attr),
                    Some(BuildCursor::new(EntityType::Node)),
                    "{what}: the index as it was"
                );
                assert_eq!(published.index_build_read(&id), Some(0), "{what}");
            }
        }
    }
}

/// An insert catch-up counts the written entities it reads again, not only the batch's tuples. A
/// batch reads twenty nodes that have no `v`, so it holds no tuple; a writer then gives all twenty
/// a `v`. Inserting the batch means adding their twenty tuples, which a limit of 19 refuses and a
/// limit of 20 lets through.
#[test]
fn an_insert_catch_up_counts_the_written_entities_it_reads_again() {
    let n = 20;
    let w = ArcStr::from("w");
    let v = ArcStr::from("v");
    for limit in [n as u64 - 1, n as u64] {
        let (mut g, label, ids) = people_with(&w, &(0..n as i64).collect::<Vec<_>>());
        create_index_on(&mut g, &label, &v);
        let mvcc = MvccGraph::from_graph(g);
        let id = IndexId::Column(EntityType::Node, (label.clone(), v.clone()));
        let (prepared, mut batch) = prepare(&mvcc, &id, n);
        batch.limit_catch_up(limit);
        commit_write(&mvcc, |g| {
            for &id in &ids {
                set_attr(g, id, &v, Value::Int(1));
            }
        });
        let committed = mvcc.commit_indexer_batch(prepared, &batch);
        let published = mvcc.read();
        if limit < n as u64 {
            assert_eq!(
                committed,
                Ok(IndexerCommit::Discarded(Discarded::CatchUpTooLarge)),
                "limit {limit}"
            );
            assert_eq!(
                cursor(&published, EntityType::Node, &label, &v),
                Some(BuildCursor::new(EntityType::Node)),
                "limit {limit}: the index as it was"
            );
        } else {
            assert_eq!(
                committed,
                Ok(IndexerCommit::CatchUp(CatchUp::Insert)),
                "limit {limit}"
            );
            assert_eq!(
                range_scan(&published, &label, &v, 1, 1),
                ids,
                "limit {limit}"
            );
        }
    }
}

/// A writer whose fork an indexer batch overtook on a `Building` column rebases onto it as it
/// escalates, and commits over it: the column keeps the batch's progress, and the writer's changes
/// below its cursor are in it.
/// A change at or above the cursor is not, since a later batch reads it.
#[test]
fn a_writer_overtaken_by_an_indexer_batch_keeps_its_progress() {
    let (mvcc, label, attr, ids) = mvcc_building(&[10, 20, 30, 40]);
    let id = IndexId::Column(EntityType::Node, (label.clone(), attr.clone()));
    let mut fork = mvcc.fork();
    set_attr(&mut fork, ids[0], &attr, Value::Int(15));
    set_attr(&mut fork, ids[3], &attr, Value::Int(45));
    let (prepared, batch) = prepare(&mvcc, &id, 2);
    assert_eq!(
        mvcc.commit_indexer_batch(prepared, &batch),
        Ok(IndexerCommit::Same)
    );

    assert_eq!(escalate(&mvcc, &mut fork), Ok(()));
    mvcc.commit(fork).expect("the write commits");
    let published = mvcc.read();
    let published = &*published;
    assert_eq!(
        cursor(published, EntityType::Node, &label, &attr),
        Some(BuildCursor::Node(NodeId::from(ids[2]))),
        "the batch's progress"
    );
    assert_eq!(
        range_scan(published, &label, &attr, 0, 100),
        vec![ids[0], ids[1]],
        "nothing at or above the cursor"
    );
    assert_eq!(
        range_scan(published, &label, &attr, 15, 15),
        vec![ids[0]],
        "the writer's value"
    );
}

/// A writer deletes an edge on one side of a batch's new cursor, reuses its id for an edge on the
/// other side, and commits before or after the batch. The batch reads a->b, so its cursor moves to
/// a->c. In one case a->b is deleted and its id reused by d->a, above the cursor; in the other,
/// c->d (above the cursor) is deleted and its id reused by a->a, below it. If the batch commits
/// first, the writer rebases onto it as it escalates; if the writer commits first, the batch
/// catches up with it, by refresh or by insert. Each written edge is placed by its endpoints in
/// the version that holds it, so the column holds exactly the edges below the cursor: nothing, or
/// a->b and a->a. Built to the end, the column equals a one-pass build of the final data. The
/// writer changes one edge, so a batch of a->b alone inserts; to refresh, the batch also reads
/// [`REFRESH_COST`] edges from a to nodes between b and c, which the column then holds too.
#[test]
#[allow(
    clippy::many_single_char_names,
    reason = "g, v, w, ty: the graph, values and type every test here uses"
)]
fn an_edge_id_reused_across_a_batchs_cursor_is_right_in_either_commit_order() {
    // (which edge is deleted, its id's new endpoints, the column after both commits as
    // (edge, value) pairs)
    for (deleted, (src, dst), after) in [(0, (3, 0), vec![]), (2, (0, 0), vec![(0, 1), (2, 9)])] {
        // Batch first; or writer first, the batch catching up by insert, or by refresh when it
        // reads `extra` more edges.
        for (writer_first, extra) in [
            (None, 0),
            (Some(CatchUp::Insert), 0),
            (Some(CatchUp::Refresh), REFRESH_COST as usize),
        ] {
            ensure_graphblas();
            let mut g = Graph::new(64, 64, 10, 1, "t");
            let ty = ArcStr::from("R");
            let attr = ArcStr::from("w");
            let aid = g.get_or_create_rel_attr_id(&attr);
            let nodes = reserve_nodes(&mut g, 4 + extra);
            g.create_nodes(&nodes.iter().copied().collect())
                .expect("freshly reserved ids are creatable");
            // The `extra` nodes sit between b and c.
            let (a, b, c, d) = (nodes[0], nodes[1], nodes[2 + extra], nodes[3 + extra]);
            let abcd = [a, b, c, d];
            // In batch order: a->b, a->each extra node, a->c, c->d. In `eids`, a->b, a->c and c->d
            // come first, with w = 1..=3, then the extra edges, with w = 101 and on.
            let eids: Vec<u64> = g
                .relationship_id_space()
                .reserve(3 + extra, &RoaringTreemap::new())
                .expect("reserved");
            let srcs: Vec<u64> = [a, a, c].into_iter().chain(vec![a; extra]).collect();
            let dsts: Vec<u64> = [b, c, d]
                .into_iter()
                .chain(nodes[2..2 + extra].iter().copied())
                .collect();
            g.create_relationships_bulk(&ty, &srcs, &dsts, &eids)
                .expect("freshly reserved ids are creatable");
            let with_w = |pairs: &[(u64, i64)]| -> FxHashMap<u64, Vec<(u16, Value)>> {
                pairs
                    .iter()
                    .map(|&(eid, w)| (eid, vec![(aid, Value::Int(w))]))
                    .collect()
            };
            let initial: Vec<(u64, i64)> = eids.iter().copied().zip((1..=3).chain(101..)).collect();
            applied!(g, |w| g
                .import_relationship_attrs(&with_w(&initial), &mut w));
            g.falkordb_index
                .create_building(EntityType::Relationship, &ty, &attr);
            let mvcc = &mut MvccGraph::from_graph(g);
            let id = IndexId::Column(EntityType::Relationship, (ty.clone(), attr.clone()));
            let write = |g: &mut Graph| {
                let mut w = IndexDocs::default();
                let mut del = RoaringTreemap::new();
                del.insert(eids[deleted]);
                g.delete_relationships(&del, &mut w).unwrap();
                g.create_relationships_bulk(&ty, &[abcd[src]], &[abcd[dst]], &[eids[deleted]])
                    .expect("a freed id is creatable");
                g.import_relationship_attrs(&with_w(&[(eids[deleted], 9)]), &mut w);
                g.apply_index_writes(&mut w).unwrap();
            };
            let what = format!("edge {deleted} reused, writer first: {writer_first:?}");
            let values: Vec<i64> = [1, 2, 3, 9]
                .into_iter()
                .chain(101..101 + extra as i64)
                .collect();
            let column = |mvcc: &MvccGraph| {
                contents(&mvcc.read(), EntityType::Relationship, &ty, &attr, &values)
            };
            // `contents` of a column holding exactly `held`, as (edge, value) pairs, and no lists.
            let holding = |held: &[(usize, i64)]| {
                let per_value = values
                    .iter()
                    .map(|&v| {
                        let ids = held.iter().filter(|&&(_, w)| w == v);
                        (v, ids.map(|&(i, _)| eids[i]).collect())
                    })
                    .collect();
                let mut all: Vec<(i64, u64)> = held.iter().map(|&(i, w)| (w, eids[i])).collect();
                all.sort_unstable();
                let no_lists = values.iter().map(|&v| (v, Vec::new())).collect();
                (
                    per_value,
                    all.into_iter().map(|(_, id)| id).collect(),
                    no_lists,
                )
            };

            let (prepared, batch) = prepare(mvcc, &id, 1 + extra);
            let batch_cursor = cursor(&prepared, EntityType::Relationship, &ty, &attr);
            if let Some(how) = writer_first {
                commit_write(mvcc, write);
                assert_eq!(column(mvcc), holding(&[]), "{what}: no batch yet");
                let committed = mvcc.commit_indexer_batch(prepared, &batch);
                assert_eq!(committed, Ok(IndexerCommit::CatchUp(how)), "{what}");
            } else {
                let mut fork = mvcc.fork();
                write(&mut fork);
                assert_eq!(
                    mvcc.commit_indexer_batch(prepared, &batch),
                    Ok(IndexerCommit::Same),
                    "{what}"
                );
                assert_eq!(column(mvcc), holding(&[(0, 1)]), "{what}: the batch's a->b");
                assert_eq!(escalate(mvcc, &mut fork), Ok(()), "{what}");
                mvcc.commit(fork).expect("the write commits");
            }
            let after: Vec<(usize, i64)> = after
                .iter()
                .copied()
                .chain((0..extra).map(|j| (3 + j, 101 + j as i64)))
                .collect();
            assert_eq!(column(mvcc), holding(&after), "{what}: both committed");
            assert_eq!(
                cursor(&mvcc.read(), EntityType::Relationship, &ty, &attr),
                batch_cursor,
                "{what}: the batch's progress"
            );

            let mut batches = 0;
            loop {
                let mut version = mvcc.read().new_build_version();
                let Some(batch) = version.indexer_prepare(&id, 1) else {
                    break;
                };
                assert_eq!(
                    mvcc.commit_indexer_batch(version, &batch),
                    Ok(IndexerCommit::Same)
                );
                batches += 1;
                assert!(batches < 100, "the build never finishes");
            }
            let published = mvcc.read();
            let g = &*published;
            assert_eq!(
                contents(g, EntityType::Relationship, &ty, &attr, &values),
                one_pass(g, EntityType::Relationship, &ty, &attr, &values),
                "{what}: built to the end"
            );
        }
    }
}

/// A writer deletes an edge a batch indexed and reuses its id for an edge of another type with the
/// same attribute, also below the batch's cursor, committed before the batch or after it. The
/// column's refresh reads that id in both versions, and only a version where it is the column's
/// type gives it a tuple: the column ends without the other type's edge. The writer changes one
/// edge, so a batch of a->b alone catches up by inserting; to refresh, the batch also reads
/// [`REFRESH_COST`] edges from a to nodes between b and c, which the column then holds too.
#[test]
#[allow(
    clippy::many_single_char_names,
    reason = "g, v, w, ty: the graph, values and type every test here uses"
)]
fn an_edge_id_reused_by_another_type_stays_out_of_the_column_in_either_commit_order() {
    // Batch first; or writer first, the batch catching up by insert, or by refresh when it reads
    // `extra` more edges.
    for (writer_first, extra) in [
        (None, 0),
        (Some(CatchUp::Insert), 0),
        (Some(CatchUp::Refresh), REFRESH_COST as usize),
    ] {
        ensure_graphblas();
        let mut g = Graph::new(64, 64, 10, 1, "t");
        let ty = ArcStr::from("R");
        let other = ArcStr::from("S");
        let attr = ArcStr::from("w");
        let aid = g.get_or_create_rel_attr_id(&attr);
        let nodes = reserve_nodes(&mut g, 4 + extra);
        g.create_nodes(&nodes.iter().copied().collect())
            .expect("freshly reserved ids are creatable");
        // The `extra` nodes sit between b and c.
        let (a, b, c, d) = (nodes[0], nodes[1], nodes[2 + extra], nodes[3 + extra]);
        // In batch order: a->b, a->each extra node, a->c, c->d. In `eids`, a->b, a->c and c->d come
        // first, with w = 1..=3, then the extra edges, with w = 101 and on.
        let eids: Vec<u64> = g
            .relationship_id_space()
            .reserve(3 + extra, &RoaringTreemap::new())
            .expect("reserved");
        let srcs: Vec<u64> = [a, a, c].into_iter().chain(vec![a; extra]).collect();
        let dsts: Vec<u64> = [b, c, d]
            .into_iter()
            .chain(nodes[2..2 + extra].iter().copied())
            .collect();
        g.create_relationships_bulk(&ty, &srcs, &dsts, &eids)
            .expect("freshly reserved ids are creatable");
        let with_w = |pairs: &[(u64, i64)]| -> FxHashMap<u64, Vec<(u16, Value)>> {
            pairs
                .iter()
                .map(|&(eid, w)| (eid, vec![(aid, Value::Int(w))]))
                .collect()
        };
        let initial: Vec<(u64, i64)> = eids.iter().copied().zip((1..=3).chain(101..)).collect();
        applied!(g, |w| g
            .import_relationship_attrs(&with_w(&initial), &mut w));
        g.falkordb_index
            .create_building(EntityType::Relationship, &ty, &attr);
        let mvcc = &mut MvccGraph::from_graph(g);
        let id = IndexId::Column(EntityType::Relationship, (ty.clone(), attr.clone()));
        // a->b, which the batch reads, goes, and its id comes back as an `S` edge a->a with a value,
        // below the batch's cursor at a->c too.
        let write = |g: &mut Graph| {
            let mut w = IndexDocs::default();
            let mut del = RoaringTreemap::new();
            del.insert(eids[0]);
            g.delete_relationships(&del, &mut w).unwrap();
            g.create_relationships_bulk(&other, &[a], &[a], &[eids[0]])
                .expect("a freed id is creatable");
            g.import_relationship_attrs(&with_w(&[(eids[0], 9)]), &mut w);
            g.apply_index_writes(&mut w).unwrap();
        };
        let what = format!("writer first: {writer_first:?}");
        let values: Vec<i64> = [1, 2, 3, 9]
            .into_iter()
            .chain(101..101 + extra as i64)
            .collect();
        let column = |mvcc: &MvccGraph| {
            contents(&mvcc.read(), EntityType::Relationship, &ty, &attr, &values)
        };

        let (prepared, batch) = prepare(mvcc, &id, 1 + extra);
        if let Some(how) = writer_first {
            commit_write(mvcc, write);
            assert_eq!(
                mvcc.commit_indexer_batch(prepared, &batch),
                Ok(IndexerCommit::CatchUp(how)),
                "{what}"
            );
        } else {
            let mut fork = mvcc.fork();
            write(&mut fork);
            assert_eq!(
                mvcc.commit_indexer_batch(prepared, &batch),
                Ok(IndexerCommit::Same),
                "{what}"
            );
            assert_eq!(escalate(mvcc, &mut fork), Ok(()), "{what}");
            mvcc.commit(fork).expect("the write commits");
        }
        // The extra edges, as (value, edge) pairs in value order, and no lists.
        let extras: Vec<(i64, u64)> = (0..extra).map(|j| (101 + j as i64, eids[3 + j])).collect();
        let only_extras = (
            values
                .iter()
                .map(|&v| {
                    let ids = extras.iter().filter(|&&(w, _)| w == v);
                    (v, ids.map(|&(_, id)| id).collect())
                })
                .collect(),
            extras.iter().map(|&(_, id)| id).collect(),
            values.iter().map(|&v| (v, Vec::new())).collect(),
        );
        assert_eq!(
            column(mvcc),
            only_extras,
            "{what}: no `R` edge below the cursor but the extra ones"
        );

        let mut batches = 0;
        loop {
            let mut version = mvcc.read().new_build_version();
            let Some(batch) = version.indexer_prepare(&id, 1) else {
                break;
            };
            assert_eq!(
                mvcc.commit_indexer_batch(version, &batch),
                Ok(IndexerCommit::Same)
            );
            batches += 1;
            assert!(batches < 100, "the build never finishes");
        }
        let published = mvcc.read();
        let g = &*published;
        assert_eq!(
            contents(g, EntityType::Relationship, &ty, &attr, &values),
            one_pass(g, EntityType::Relationship, &ty, &attr, &values),
            "{what}: built to the end"
        );
    }
}

/// A final indexer batch, which reaches the end of its column and makes it `Ready`, and a writer
/// that re-values a node the batch read and creates a node past the batch's last one, commit in
/// either order. If the writer commits first, the batch catches up with it, by refresh or by
/// insert; if the batch commits first, the writer rebases onto the `Ready` column as it
/// escalates. Either way the column ends `Ready` and holds exactly what the final graph does, new
/// node included. The writer changes two entities, so a batch of 4 nodes inserts and one of more
/// than 2 * [`REFRESH_COST`] refreshes.
#[test]
fn a_writer_creating_past_a_final_batch_is_indexed_in_either_commit_order() {
    let refreshes = 2 * REFRESH_COST as usize + 1;
    // Batch first; or writer first, the batch catching up by insert, or by refresh when bigger.
    for (writer_first, nodes) in [
        (None, 4),
        (Some(CatchUp::Insert), 4),
        (Some(CatchUp::Refresh), refreshes),
    ] {
        let what = writer_first.map_or_else(
            || "batch, then writer".to_string(),
            |how| format!("writer, then batch, {how:?}"),
        );
        let initial: Vec<i64> = (1..=nodes as i64).map(|i| 10 * i).collect();
        let (mvcc, label, attr, ids) = mvcc_building(&initial);
        let id = IndexId::Column(EntityType::Node, (label.clone(), attr.clone()));
        let mut fork = mvcc.fork();
        set_attr(&mut fork, ids[1], &attr, Value::Int(25));
        let created = add_person(&mut fork, &attr, 5);
        assert!(ids.iter().all(|&id| id < created), "{what}: past the batch");
        let (prepared, batch) = prepare(&mvcc, &id, ids.len() + 1);
        assert_eq!(
            cursor(&prepared, EntityType::Node, &label, &attr),
            None,
            "{what}: the batch is the last"
        );

        if let Some(how) = writer_first {
            assert_eq!(escalate(&mvcc, &mut fork), Ok(()), "{what}");
            mvcc.commit(fork).expect("the write commits");
            let committed = mvcc.commit_indexer_batch(prepared, &batch);
            assert_eq!(committed, Ok(IndexerCommit::CatchUp(how)), "{what}");
        } else {
            assert_eq!(
                mvcc.commit_indexer_batch(prepared, &batch),
                Ok(IndexerCommit::Same),
                "{what}"
            );
            assert_eq!(escalate(&mvcc, &mut fork), Ok(()), "{what}");
            mvcc.commit(fork).expect("the write commits");
        }

        let published = mvcc.read();
        let g = &*published;
        assert_eq!(
            cursor(g, EntityType::Node, &label, &attr),
            None,
            "{what}: Ready"
        );
        assert_eq!(
            range_scan(g, &label, &attr, 5, 5),
            vec![created],
            "{what}: the new node"
        );
        let values: Vec<i64> = initial.iter().copied().chain([5, 25]).collect();
        assert_eq!(
            contents(g, EntityType::Node, &label, &attr, &values),
            one_pass(g, EntityType::Node, &label, &attr, &values),
            "{what}"
        );
    }
}

/// Two indexer batches read from one version on the same column: the first publishes, the second
/// finds the first in its way and publishes nothing. One job per generation of a column rules this
/// out; the commit says so, for the builder to report.
#[test]
fn of_two_indexer_batches_on_one_column_only_the_first_publishes() {
    let (mvcc, label, attr, _) = mvcc_building(&[10, 20, 30]);
    let id = IndexId::Column(EntityType::Node, (label.clone(), attr.clone()));
    let (first, first_batch) = prepare(&mvcc, &id, 1);
    let (second, second_batch) = prepare(&mvcc, &id, 2);
    let first_cursor = cursor(&first, EntityType::Node, &label, &attr);
    assert_eq!(
        mvcc.commit_indexer_batch(first, &first_batch),
        Ok(IndexerCommit::Same)
    );
    assert_eq!(
        mvcc.commit_indexer_batch(second, &second_batch),
        Ok(IndexerCommit::Discarded(Discarded::AnotherBatch))
    );
    assert_eq!(
        cursor(&mvcc.read(), EntityType::Node, &label, &attr),
        first_cursor,
        "the first batch's progress"
    );
}

/// An indexer batch's commit keeps the data version, so a writer's fork made before it is not
/// stale.
#[test]
fn a_fork_made_before_an_indexer_batch_commit_is_not_stale() {
    let (mvcc, label, attr, _) = mvcc_building(&[10, 20, 30]);
    let id = IndexId::Column(EntityType::Node, (label, attr));
    let fork = mvcc.fork();
    let (prepared, batch) = prepare(&mvcc, &id, 2);
    assert_eq!(
        mvcc.commit_indexer_batch(prepared, &batch),
        Ok(IndexerCommit::Same)
    );
    assert!(!mvcc.is_stale(&fork));
}

/// Delete node `id`, in a unit of work of its own.
fn delete_node(
    g: &mut Graph,
    id: u64,
) {
    g.open_id_batches().expect("a consistent space");
    let mut del = RoaringTreemap::new();
    del.insert(id);
    applied!(g, |w| g.delete_nodes(&del, &mut w)).expect("deleted");
}

/// Move node `id` from `:Person` to `:Other`.
fn relabel_to_other(
    g: &mut Graph,
    id: u64,
) {
    let person = g.get_label_id_mut("Person").0 as u64;
    let other = g.get_label_id_mut("Other").0 as u64;
    applied!(g, |d| g.remove_nodes_labels(&[id], &[person], &mut d));
    applied!(g, |d| g.set_nodes_labels_bulk(
        &[id],
        &[other],
        &mut d,
        false
    ));
}

fn attr_named(name: &str) -> ArcStr {
    ArcStr::from(name)
}

/// Every order in which `actors` actors each do two things, the first before the second: each
/// order lists, for each event, the actor whose turn it is.
fn orders(actors: usize) -> Vec<Vec<usize>> {
    fn extend(
        left: &mut [u8],
        order: &mut Vec<usize>,
        out: &mut Vec<Vec<usize>>,
    ) {
        if left.iter().all(|&n| n == 0) {
            out.push(order.clone());
            return;
        }
        for actor in 0..left.len() {
            if left[actor] > 0 {
                left[actor] -= 1;
                order.push(actor);
                extend(left, order, out);
                order.pop();
                left[actor] += 1;
            }
        }
    }
    let mut out = Vec::new();
    extend(&mut vec![2; actors], &mut Vec::new(), &mut out);
    out
}

/// The `:Person` and `:Other` nodes of a version: whether each is a `:Person`, and its `v` and `w`.
type Model = BTreeMap<u64, (bool, Option<Value>, Option<Value>)>;

fn model_of(g: &Graph) -> Model {
    let value = |n: u64, attr: &str| {
        let idx = g.get_node_attribute_id(&attr_named(attr))?;
        g.get_node_attribute_by_idx(NodeId::from(n), idx as u16)
    };
    let mut model = Model::new();
    for (label, person) in [("Person", true), ("Other", false)] {
        if let Some(m) = g.get_label_matrix(&attr_named(label)) {
            for (n, _) in m.iter(0, u64::MAX) {
                model.insert(n, (person, value(n, "v"), value(n, "w")));
            }
        }
    }
    model
}

/// The rules on [`BuildState`], checked on a published version: each column on `attrs` exists and
/// holds exactly the tuples its state says, from the version's own data. A `Ready` column holds
/// every live `:Person` node's, a `Building` one those of the nodes below its cursor, and nothing
/// else.
fn check_rules(
    g: &Graph,
    label: &ArcStr,
    attrs: [&ArcStr; 2],
    what: &str,
) {
    let model = model_of(g);
    for (i, attr) in attrs.into_iter().enumerate() {
        let Some(state) = g.falkordb_index.column_state(EntityType::Node, label, attr) else {
            panic!("{what}: no column on {attr}");
        };
        let column = g
            .falkordb_index
            .column(EntityType::Node, label, attr)
            .expect("a column");
        let mut expected = BTreeSet::new();
        for (&id, (person, v, w)) in &model {
            let below = match state.next() {
                None => true,
                Some(BuildCursor::Node(next)) => id < u64::from(next),
                Some(_) => unreachable!("a node column"),
            };
            if let (true, true, Some(value)) = (*person, below, if i == 0 { v } else { w }) {
                column.for_each_stored_key(value, |kind, key| {
                    expected.insert((kind, key, id));
                });
            }
        }
        let held: BTreeSet<(KeyKind, ColumnKey, u64)> = column.tuples().into_iter().collect();
        assert_eq!(held, expected, "{what}: {attr} ({state:?})");
    }
}

/// How far the build of column `(label, attr)` of `g` got: its cursor, `u64::MAX` once `Ready`, or
/// `None` if there is no such column.
fn build_progress(
    g: &Graph,
    label: &ArcStr,
    attr: &ArcStr,
) -> Option<u64> {
    match g
        .falkordb_index
        .column_state(EntityType::Node, label, attr)?
        .next()
    {
        None => Some(u64::MAX),
        Some(BuildCursor::Node(next)) => Some(u64::from(next)),
        Some(_) => unreachable!("a node column"),
    }
}

/// What one writer of [`every_order_of_two_writers_and_two_batches_keeps_both_columns_right`] does
/// to its fork, given the nodes' ids.
type OrderedWrite = fn(&mut Graph, &[u64]);

/// Every order of two writers and two indexer batches, each starting (a fork; a batch prepared on
/// a new build version) and later committing, on two `Building` columns: for pairs of writes the
/// rules must get right (re-values and deletes in a batch and past its cursor, a create that may
/// reuse a freed id, a label moved off, the index dropped and created again, a number turning
/// into a list and back, on nodes some of which hold lists already), with the two batches on
/// different columns and on the same one, either column. After every commit the published
/// version keeps the rules on [`BuildState`] ([`check_rules`]): a writer's commit publishes its
/// own data and a batch's changes none; no commit moves a column's build back, unless its writer
/// created the column again; and a batch that is published moves its own column on. So do both
/// columns once built to the end. Counts how the commits went, so an outcome no order reached
/// fails the test.
///
/// It runs twice. Batches of `BATCH` insert once a writer changed their column. With
/// 3 * [`REFRESH_COST`] more nodes in every batch, more than refreshing the at most 3 entities a
/// pair of writes changes in a column costs, every batch refreshes.
#[test]
fn every_order_of_two_writers_and_two_batches_keeps_both_columns_right() {
    const NODES: usize = 12;
    const BATCH: usize = 5;
    let (v, w) = (attr_named("v"), attr_named("w"));
    // The writes below name `NODES` nodes, `BATCH` of them in a batch. `pad` more nodes before each
    // `BATCH` of them only make each batch bigger: a batch of `pad + BATCH` reads the padding and
    // the same named nodes, so those keep their places by the cursor.
    let padded = |pad: usize| {
        let all = pad * NODES.div_ceil(BATCH) + NODES;
        let (mut g, label, ids) = people_with(&v, &(0..all as i64).collect::<Vec<_>>());
        for (i, &id) in ids.iter().enumerate() {
            set_attr(&mut g, id, &w, Value::Int(100 + i as i64));
        }
        let named: Vec<u64> = ids
            .chunks(pad + BATCH)
            .flat_map(|chunk| chunk[pad..].iter().copied())
            .collect();
        // Lists, so batches, rebases and catch-ups carry array tuples too: one in the first batch,
        // one in the second repeating an element, and one past both.
        set_attr(&mut g, named[2], &v, ints(&[2, 20]));
        set_attr(&mut g, named[6], &v, ints(&[6, 60, 6]));
        set_attr(&mut g, named[10], &w, ints(&[110, 111]));
        create_index_on(&mut g, &label, &v);
        create_index_on(&mut g, &label, &w);
        (g, label, named)
    };

    let writes: [(&str, OrderedWrite, OrderedWrite); 6] = [
        (
            "re-value in the batch, delete past the cursor",
            |g, ids| set_attr(g, ids[1], &attr_named("v"), Value::Int(51)),
            |g, ids| delete_node(g, ids[7]),
        ),
        (
            "delete in the batch, create (maybe reusing its id)",
            |g, ids| delete_node(g, ids[2]),
            |g, _| {
                add_person(g, &attr_named("v"), 52);
            },
        ),
        (
            "label moved off in the batch, re-value past the cursor",
            |g, ids| relabel_to_other(g, ids[3]),
            |g, ids| set_attr(g, ids[8], &attr_named("w"), Value::Int(158)),
        ),
        (
            "index dropped and created again, re-value in the batch",
            |g, _| {
                let (label, v) = (attr_named("Person"), attr_named("v"));
                drop_index_on(g, &label, &v);
                create_index_on(g, &label, &v);
            },
            |g, ids| {
                set_attr(g, ids[0], &attr_named("v"), Value::Int(54));
                set_attr(g, ids[0], &attr_named("w"), Value::Int(154));
            },
        ),
        (
            "re-value then delete past the cursor, re-value and move a label off",
            |g, ids| {
                set_attr(g, ids[11], &attr_named("w"), Value::Int(161));
                delete_node(g, ids[11]);
            },
            |g, ids| {
                set_attr(g, ids[4], &attr_named("v"), Value::Int(55));
                relabel_to_other(g, ids[9]);
            },
        ),
        (
            "a number becomes a list in the batch; a list becomes a number, another list past it",
            |g, ids| set_attr(g, ids[1], &attr_named("v"), ints(&[1, 51, 51])),
            |g, ids| {
                set_attr(g, ids[6], &attr_named("v"), Value::Int(56));
                set_attr(g, ids[10], &attr_named("w"), ints(&[111, 112]));
            },
        ),
    ];

    let mut counts: BTreeMap<&str, usize> = BTreeMap::new();
    let orders = orders(4);
    for (pad, run) in [
        (0, CatchUp::Insert),
        (3 * REFRESH_COST as usize, CatchUp::Refresh),
    ] {
        let (template, label, ids) = padded(pad);
        for (name, first, second) in writes {
            for batches_on in [[&v, &w], [&v, &v], [&w, &w]] {
                for order in &orders {
                    let mvcc = MvccGraph::from_graph(template.new_version());
                    let mut forks: [Option<(Graph, Arc<Graph>)>; 2] = [None, None];
                    let mut batches: [Option<(Graph, PreparedBatch)>; 2] = [None, None];
                    let mut started = [false; 4];
                    for (event, &actor) in order.iter().enumerate() {
                        let what = format!(
                            "{name}; {run:?} run; batches on {}, {}; order {order:?}, event {event}",
                            batches_on[0], batches_on[1]
                        );
                        let before = {
                            let g = mvcc.read();
                            let g = &*g;
                            [build_progress(g, &label, &v), build_progress(g, &label, &w)]
                        };
                        let starting = !std::mem::replace(&mut started[actor], true);
                        match (actor, starting) {
                            (0 | 1, true) => {
                                let mut fork = mvcc.fork();
                                let write = if actor == 0 { first } else { second };
                                write(&mut fork, &ids);
                                forks[actor] = Some((fork, mvcc.read()));
                            }
                            (0 | 1, false) => {
                                let (mut fork, base) = forks[actor].take().expect("started");
                                match escalate(&mvcc, &mut fork) {
                                    Ok(()) => {
                                        let over_batches = !Arc::ptr_eq(&mvcc.read(), &base);
                                        let data = model_of(&fork);
                                        mvcc.commit(fork)
                                            .unwrap_or_else(|e| panic!("{what}: {e:?}"));
                                        *counts
                                            .entry(if over_batches {
                                                "writer over batches"
                                            } else {
                                                "writer committed"
                                            })
                                            .or_default() += 1;
                                        let published = mvcc.read();
                                        let published = &*published;
                                        assert_eq!(model_of(published), data, "{what}: its data");
                                        let recreated_v =
                                            actor == 0 && name.starts_with("index dropped");
                                        for (i, attr) in [&v, &w].into_iter().enumerate() {
                                            if !(recreated_v && i == 0) {
                                                assert!(
                                                    build_progress(published, &label, attr)
                                                        >= before[i],
                                                    "{what}: {attr}'s build moved back"
                                                );
                                            }
                                        }
                                        check_rules(published, &label, [&v, &w], &what);
                                    }
                                    Err(CommitError::Stale) => {
                                        *counts.entry("writer stale").or_default() += 1;
                                    }
                                    Err(e) => panic!("{what}: {e:?}"),
                                }
                            }
                            (_, true) => {
                                let id = IndexId::Column(
                                    EntityType::Node,
                                    (label.clone(), batches_on[actor - 2].clone()),
                                );
                                let mut prepared = mvcc.read().new_build_version();
                                let batch = prepared.indexer_prepare(&id, pad + BATCH);
                                batches[actor - 2] = batch.map(|batch| (prepared, batch));
                            }
                            (_, false) => {
                                let Some((prepared, batch)) = batches[actor - 2].take() else {
                                    continue;
                                };
                                let data = model_of(&mvcc.read());
                                let how = mvcc
                                    .commit_indexer_batch(prepared, &batch)
                                    .unwrap_or_else(|e| panic!("{what}: {e:?}"));
                                *counts
                                    .entry(match how {
                                        IndexerCommit::Same => "batch same",
                                        IndexerCommit::Swap => "batch swapped",
                                        IndexerCommit::CatchUp(CatchUp::Refresh) => {
                                            "batch caught up, refreshing"
                                        }
                                        IndexerCommit::CatchUp(CatchUp::Insert) => {
                                            "batch caught up, inserting"
                                        }
                                        IndexerCommit::Discarded(Discarded::Gone) => {
                                            "batch discarded, gone"
                                        }
                                        IndexerCommit::Discarded(Discarded::AnotherBatch) => {
                                            "batch discarded, another batch"
                                        }
                                        IndexerCommit::Discarded(Discarded::CatchUpTooLarge) => {
                                            unreachable!("no batch here limits its catch-up")
                                        }
                                    })
                                    .or_default() += 1;
                                if run == CatchUp::Refresh
                                    && let IndexerCommit::CatchUp(by) = how
                                {
                                    assert_eq!(by, CatchUp::Refresh, "{what}");
                                }
                                let published = mvcc.read();
                                let published = &*published;
                                assert_eq!(model_of(published), data, "{what}: no data changed");
                                for (i, attr) in [&v, &w].into_iter().enumerate() {
                                    assert!(
                                        build_progress(published, &label, attr) >= before[i],
                                        "{what}: {attr}'s build moved back"
                                    );
                                }
                                if !matches!(how, IndexerCommit::Discarded(_)) {
                                    let i = usize::from(batches_on[actor - 2].as_str() == "w");
                                    assert!(
                                        build_progress(published, &label, batches_on[actor - 2])
                                            > before[i],
                                        "{what}: the batch's column did not move on"
                                    );
                                }
                                check_rules(published, &label, [&v, &w], &what);
                            }
                        }
                    }
                    // Then build both columns to the end.
                    for attr in [&v, &w] {
                        let id = IndexId::Column(EntityType::Node, (label.clone(), attr.clone()));
                        loop {
                            let mut prepared = mvcc.read().new_build_version();
                            let Some(batch) = prepared.indexer_prepare(&id, pad + BATCH) else {
                                break;
                            };
                            assert_eq!(
                                mvcc.commit_indexer_batch(prepared, &batch),
                                Ok(IndexerCommit::Same)
                            );
                        }
                    }
                    let what = format!(
                        "{name}; batches on {}, {}; order {order:?}, built",
                        batches_on[0], batches_on[1]
                    );
                    check_rules(&mvcc.read(), &label, [&v, &w], &what);
                }
            }
        }
    }
    for outcome in [
        "writer committed",
        "writer over batches",
        "writer stale",
        "batch same",
        "batch swapped",
        "batch caught up, refreshing",
        "batch caught up, inserting",
        "batch discarded, gone",
        "batch discarded, another batch",
    ] {
        assert!(
            counts.get(outcome).copied().unwrap_or(0) > 0,
            "no order reached \"{outcome}\": {counts:?}"
        );
    }
}

/// Delete node `id` and its edges, in the order a commit does.
fn delete_node_with_edges(
    g: &mut Graph,
    id: u64,
) {
    delete_node(g, id);
    let del: RoaringTreemap = std::iter::once(id).collect();
    applied!(g, |w| g.delete_implicit_edges(
        &del,
        &RoaringTreemap::new(),
        &mut w
    ))
    .expect("deleted");
}

/// Create `ty` edges from each of `srcs` to the matching `dsts`, with `attr` set to `first`,
/// `first + 1`, and so on. Returns their ids.
fn add_edges(
    g: &mut Graph,
    ty: &ArcStr,
    attr: &ArcStr,
    srcs: &[u64],
    dsts: &[u64],
    first: i64,
) -> Vec<u64> {
    g.open_id_batches().expect("a consistent space");
    let aid = g.get_or_create_rel_attr_id(attr);
    let eids: Vec<u64> = g
        .relationship_id_space()
        .reserve(srcs.len(), &RoaringTreemap::new())
        .expect("reserved");
    g.create_relationships_bulk(ty, srcs, dsts, &eids)
        .expect("freshly reserved ids are creatable");
    let values: FxHashMap<u64, Vec<(u16, Value)>> = eids
        .iter()
        .zip(first..)
        .map(|(&eid, w)| (eid, vec![(aid, Value::Int(w))]))
        .collect();
    applied!(g, |d| g.import_relationship_attrs(&values, &mut d));
    eids
}

/// Set edge `eid`'s `attr` to `value`, through the write path.
fn set_edge_attr(
    g: &mut Graph,
    eid: u64,
    attr: &ArcStr,
    value: Value,
) {
    g.open_id_batches().expect("a consistent space");
    let aid = g.get_or_create_rel_attr_id(attr);
    let set: FxHashMap<u64, Vec<(u16, Value)>> =
        std::iter::once((eid, vec![(aid, value)])).collect();
    applied!(g, |d| g.set_relationships_attributes(&set, &mut d)).expect("set");
}

/// Check column `key` of `entity` against `g`'s own data, by the rules on [`BuildState`]. A
/// `Ready` column holds exactly the current tuples of every `label` node (or `label` edge); a
/// `Building` column holds exactly those of the entities `g` places below its cursor; neither
/// holds anything else. The check reads `g` entity by entity, not through the build's own scans.
/// A column `g` does not have passes.
fn check_column(
    g: &Graph,
    entity: EntityType,
    (label, attr): &IndexKey,
    what: &str,
) {
    let Some(state) = g.falkordb_index.column_state(entity, label, attr) else {
        return;
    };
    let mut entities: Vec<(u64, Option<Value>)> = Vec::new();
    match entity {
        EntityType::Node => {
            let idx = g.get_node_attribute_id(attr);
            if let Some(m) = g.get_label_matrix(label) {
                for (n, _) in m.iter(0, u64::MAX) {
                    let value = idx
                        .and_then(|idx| g.get_node_attribute_by_idx(NodeId::from(n), idx as u16));
                    entities.push((n, value));
                }
            }
        }
        EntityType::Relationship => {
            let idx = g.get_relationship_attribute_id(attr);
            if let Some(t) = g.get_relationship_matrix(label) {
                for (_, _, eid) in t.iter(0, u64::MAX, false) {
                    let value = idx.and_then(|idx| {
                        g.get_relationship_attribute_by_idx(RelationshipId::from(eid), idx as u16)
                    });
                    entities.push((eid, value));
                }
            }
        }
    }
    let mut expected = BTreeSet::new();
    for (id, value) in entities {
        let below = match state {
            BuildState::Ready => true,
            BuildState::Building { next, .. } => g
                .build_place(entity, id)
                .is_some_and(|at| at.precedes(next)),
        };
        if let (true, Some(value)) = (below, value) {
            for_each_stored_key(&value, |kind, key| {
                expected.insert((kind, ColumnKey::Encoded(key), id));
            });
        }
    }
    let held: BTreeSet<(KeyKind, ColumnKey, u64)> = g
        .falkordb_index
        .column(entity, label, attr)
        .expect("a numeric column")
        .tuples()
        .into_iter()
        .collect();
    assert_eq!(held, expected, "{what}: {label}.{attr} ({state:?})");
}

/// Writers and indexer batches on real threads, on three columns at once: two node columns and an
/// edge column.
///
/// - One indexer thread per column, as the builder runs one job per generation of a column.
/// - Three writer threads. Each either forks, writes and escalates, or forks and writes under the
///   lock. They re-value nodes and edges (to numbers and to lists), create nodes, delete nodes with
///   their edges, take nodes off the label, add edges, and now and then drop a column and create it
///   again `Building`.
///
/// Until commits publish by atomic swap, `MvccGraph` commits through `&mut self`, so the threads
/// share it behind a test lock: forks and reads take the read side, escalations and commits the
/// write side, and a batch is read with no lock held.
///
/// After every commit, the published version must keep the rules on [`BuildState`] against its
/// own data ([`check_column`]), and no column's build may have moved back since the version
/// published before it, unless the column was dropped and created again. At the end every column
/// must be `Ready` and equal a one-pass build of the final data. The test runs until every outcome of a commit has been seen, so a run
/// in which the threads never raced fails.
#[test]
#[allow(
    clippy::items_after_statements,
    reason = "the drop guard sits beside the writers it counts"
)]
#[allow(
    clippy::many_single_char_names,
    reason = "v, w, x name the written values; ty, g as elsewhere in these tests"
)]
fn writers_and_indexer_batches_on_threads_keep_every_column_right() {
    use parking_lot::{Mutex, RwLock};
    use rand::rngs::StdRng;
    use rand::{RngExt, SeedableRng};
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::thread;
    use std::time::{Duration, Instant};

    const NODES: i64 = 400;
    const VALUES: i64 = 10_000;
    // Each batch takes a size up to this, at random: against what writers changed since the last
    // batch, a large one refreshes and a small one inserts, so both run on real writes.
    const MAX_BATCH: usize = 8 * REFRESH_COST as usize;
    const SEEN: [&str; 9] = [
        "writer committed",
        "writer over batches",
        "writer stale",
        "writer under the lock",
        "batch same",
        "batch swapped",
        "batch caught up, refreshing",
        "batch caught up, inserting",
        "batch discarded, gone",
    ];
    let (v, w, x, ty) = (
        attr_named("v"),
        attr_named("w"),
        attr_named("x"),
        attr_named("R"),
    );
    let (mut g, label, ids) = people_with(&v, &(0..NODES).collect::<Vec<_>>());
    for (i, &id) in (0..).zip(&ids) {
        let value = if i % 5 == 0 {
            ints(&[1000 + i, 2000 + i])
        } else {
            Value::Int(1000 + i)
        };
        set_attr(&mut g, id, &w, value);
    }
    add_edges(&mut g, &ty, &x, &ids[..ids.len() - 1], &ids[1..], 0);
    let columns: Vec<(EntityType, IndexKey)> = vec![
        (EntityType::Node, (label.clone(), v.clone())),
        (EntityType::Node, (label.clone(), w.clone())),
        (EntityType::Relationship, (ty.clone(), x.clone())),
    ];
    for (entity, (l, a)) in &columns {
        g.falkordb_index.create_building(*entity, l, a);
    }
    let mvcc = RwLock::new(MvccGraph::from_graph(g));

    let counts: Mutex<BTreeMap<&str, usize>> = Mutex::new(BTreeMap::new());
    let count = |how: &'static str| *counts.lock().entry(how).or_default() += 1;
    let seen_all = || {
        let counts = counts.lock();
        SEEN.iter()
            .all(|how| counts.get(how).copied().unwrap_or(0) > 0)
    };
    // Check the version a commit published against the rules, and against the version published
    // just before it: within a column's generation, a build only stays or moves on, and a `Ready`
    // column stays `Ready`. Both versions are captured while the commit holds the lock; by the
    // time the check runs, another thread may have published a newer one.
    let check = |before: &Arc<Graph>, published: &Arc<Graph>, what: &str| {
        let (before, g) = (&**before, &**published);
        for name in &columns {
            check_column(g, name.0, &name.1, what);
            let (Some(old), Some(new)) = (
                IndexColumn::entry(&before.falkordb_index, name),
                IndexColumn::entry(&g.falkordb_index, name),
            ) else {
                continue;
            };
            let moved_back = match (old.cursor(), new.cursor()) {
                (Some(old), Some(new)) => new.precedes(old),
                (None, Some(_)) => true,
                _ => false,
            };
            assert!(
                old.generation != new.generation || !moved_back,
                "{what}: {}.{}'s build moved back",
                (name.1).0,
                (name.1).1
            );
        }
    };
    // One random write on `g`, chosen by `op`: re-create a column, delete a node and its edges,
    // create a node, take a node off `:Person`, add an edge, or re-value an edge or a node, to a
    // list a quarter of the time. Half the time the node it picks is just past a node column's
    // cursor, where that column's next batches read.
    let random_write = |g: &mut Graph, op: u32, rng: &mut StdRng| {
        let mut people: Vec<u64> = g
            .get_label_matrix(&label)
            .map_or_default(|m| m.iter(0, u64::MAX).map(|(n, _)| n).collect());
        let attr = if rng.random_bool(0.5) { &v } else { &w };
        if rng.random_bool(0.5)
            && let Some(BuildState::Building {
                next: BuildCursor::Node(next),
                ..
            }) = g
                .falkordb_index
                .column_state(EntityType::Node, &label, attr)
        {
            let near: Vec<u64> = people
                .iter()
                .copied()
                .filter(|&id| id >= u64::from(next))
                .take(MAX_BATCH)
                .collect();
            if !near.is_empty() {
                people = near;
            }
        }
        let edges: Vec<u64> = g
            .get_relationship_matrix(&ty)
            .map_or_default(|t| t.iter(0, u64::MAX, false).map(|(_, _, e)| e).collect());
        let value = rng.random_range(0..VALUES);
        let new_value = if rng.random_bool(0.25) {
            ints(&[value, value / 2, value])
        } else {
            Value::Int(value)
        };
        match op {
            0..=3 => {
                let (entity, (l, a)) = &columns[rng.random_range(0..columns.len())];
                g.falkordb_index.drop_column(*entity, l, a);
                g.falkordb_index.create_building(*entity, l, a);
            }
            4..=11 if !people.is_empty() => {
                delete_node_with_edges(g, people[rng.random_range(0..people.len())]);
            }
            12..=19 => {
                let id = add_person(g, &v, value);
                set_attr(g, id, &w, Value::Int(rng.random_range(0..VALUES)));
            }
            20..=25 if !people.is_empty() => {
                relabel_to_other(g, people[rng.random_range(0..people.len())]);
            }
            26..=35 if people.len() >= 2 => {
                let src = people[rng.random_range(0..people.len())];
                let dst = people[rng.random_range(0..people.len())];
                add_edges(g, &ty, &x, &[src], &[dst], value);
            }
            36..=55 if !edges.is_empty() => {
                set_edge_attr(g, edges[rng.random_range(0..edges.len())], &x, new_value);
            }
            _ if !people.is_empty() => {
                set_attr(
                    g,
                    people[rng.random_range(0..people.len())],
                    attr,
                    new_value,
                );
            }
            _ => {}
        }
    };

    /// Takes a writer thread off `writers_left` when it ends, a panic included. The batch threads
    /// run until no writer is left, so a writer that panicked without this would leave them
    /// spinning, and the test would hang instead of failing.
    struct WriterLeft<'a>(&'a AtomicUsize);
    impl Drop for WriterLeft<'_> {
        fn drop(&mut self) {
            self.0.fetch_sub(1, Ordering::Release);
        }
    }

    let writers_left = AtomicUsize::new(3);
    let started = Instant::now();
    thread::scope(|scope| {
        for (seed, (entity, key)) in (100..).zip(&columns) {
            let (mvcc, count, check, writers_left) = (&mvcc, &count, &check, &writers_left);
            scope.spawn(move || {
                let mut rng = StdRng::seed_from_u64(seed);
                let id = IndexId::Column(*entity, key.clone());
                loop {
                    // Read before the batch is: once no writer is left, a column that is not
                    // `Building` stays that way, so finding no batch then means it is done.
                    let done = writers_left.load(Ordering::Acquire) == 0;
                    let mut prepared = mvcc.read().read().new_build_version();
                    let size = rng.random_range(1..=MAX_BATCH);
                    let Some(batch) = prepared.indexer_prepare(&id, size) else {
                        if done {
                            break;
                        }
                        thread::yield_now();
                        continue;
                    };
                    // A full-size batch takes milliseconds to read; one this small takes
                    // microseconds. The wait lets writers commit between its read and its commit.
                    thread::sleep(Duration::from_micros(rng.random_range(0..200)));
                    let (how, before, published) = {
                        let mvcc = &mut mvcc.write();
                        let before = mvcc.read();
                        let how = mvcc
                            .commit_indexer_batch(prepared, &batch)
                            .expect("the batch commits");
                        (how, before, mvcc.read())
                    };
                    count(match how {
                        IndexerCommit::Same => "batch same",
                        IndexerCommit::Swap => "batch swapped",
                        IndexerCommit::CatchUp(CatchUp::Refresh) => "batch caught up, refreshing",
                        IndexerCommit::CatchUp(CatchUp::Insert) => "batch caught up, inserting",
                        IndexerCommit::Discarded(Discarded::Gone) => "batch discarded, gone",
                        IndexerCommit::Discarded(Discarded::AnotherBatch) => {
                            "batch discarded, another batch"
                        }
                        IndexerCommit::Discarded(Discarded::CatchUpTooLarge) => {
                            unreachable!("no batch here limits its catch-up")
                        }
                    });
                    check(
                        &before,
                        &published,
                        &format!("a batch on {}.{} ({how:?})", key.0, key.1),
                    );
                }
            });
        }
        for seed in 0..3 {
            let (mvcc, count, check, writers_left, random_write, seen_all) = (
                &mvcc,
                &count,
                &check,
                &writers_left,
                &random_write,
                &seen_all,
            );
            scope.spawn(move || {
                let _left = WriterLeft(writers_left);
                let mut rng = StdRng::seed_from_u64(seed);
                let mut writes = 0;
                while writes < 150 || (!seen_all() && started.elapsed() < Duration::from_secs(30)) {
                    writes += 1;
                    let op = rng.random_range(0..100);
                    if rng.random_bool(0.3) {
                        let mvcc = mvcc.write();
                        let before = mvcc.read();
                        let mut version = mvcc.fork();
                        random_write(&mut version, op, &mut rng);
                        mvcc.commit(version).expect("the writer commits");
                        let published = mvcc.read();
                        drop(mvcc);
                        count("writer under the lock");
                        check(&before, &published, "a write under the lock");
                        continue;
                    }
                    loop {
                        let (base, mut fork) = {
                            let mvcc = mvcc.read();
                            (mvcc.read(), mvcc.fork())
                        };
                        random_write(&mut fork, op, &mut rng);
                        // A wait like the batches', so batches commit while a fork waits to
                        // escalate.
                        thread::sleep(Duration::from_micros(rng.random_range(0..200)));
                        let mvcc = mvcc.write();
                        let before = mvcc.read();
                        let over_batches = !Arc::ptr_eq(&before, &base);
                        match escalate(&mvcc, &mut fork) {
                            Ok(()) => {
                                mvcc.commit(fork).expect("the writer commits");
                                let published = mvcc.read();
                                drop(mvcc);
                                count(if over_batches {
                                    "writer over batches"
                                } else {
                                    "writer committed"
                                });
                                check(&before, &published, "an escalated write");
                                break;
                            }
                            Err(CommitError::Stale) => count("writer stale"),
                            Err(e) => panic!("{e:?}"),
                        }
                    }
                }
            });
        }
    });

    let counts = counts.into_inner();
    for how in SEEN {
        assert!(
            counts.get(how).copied().unwrap_or(0) > 0,
            "never seen: {how}; {counts:?} in {:?}",
            started.elapsed()
        );
    }
    let published = mvcc.read().read();
    let g = &*published;
    for (entity, key) in &columns {
        check_column(g, *entity, key, "built");
        assert_eq!(
            g.falkordb_index.column_state(*entity, &key.0, &key.1),
            Some(BuildState::Ready),
            "{}.{} built",
            key.0,
            key.1
        );
        assert_eq!(
            contents(g, *entity, &key.0, &key.1, &[]),
            one_pass(g, *entity, &key.0, &key.1, &[]),
            "{}.{} against a one-pass build",
            key.0,
            key.1
        );
    }
}

// --- The background builder ---

/// A graph as the builder reaches it in these tests, on a [`LocalHost`]: a batch publishes holding
/// its global lock, and so does every writer here. `before_publish` runs once, holding it, just
/// before the next batch goes in. `warnings` keeps what the builder reports through the host.
struct TestHost {
    mvcc: Arc<MvccGraph>,
    local: LocalHost,
    before_publish: parking_lot::Mutex<Option<Box<dyn FnOnce(&Arc<MvccGraph>) + Send>>>,
    after_publish: parking_lot::Mutex<Option<Box<dyn FnOnce(&Arc<MvccGraph>) + Send>>>,
    warnings: parking_lot::Mutex<Vec<String>>,
}

impl TestHost {
    fn new(mvcc: Arc<MvccGraph>) -> Arc<Self> {
        Arc::new(Self {
            mvcc,
            local: LocalHost::default(),
            before_publish: parking_lot::Mutex::new(None),
            after_publish: parking_lot::Mutex::new(None),
            warnings: parking_lot::Mutex::new(Vec::new()),
        })
    }

    /// One writer's unit of work, holding the global lock as a host's writers do.
    fn write(
        &self,
        write: impl FnOnce(&mut Graph),
    ) {
        let _global = self.local.lock();
        commit_write(&self.mvcc, write);
    }

    fn before_publish(
        &self,
        f: impl FnOnce(&Arc<MvccGraph>) + Send + 'static,
    ) {
        *self.before_publish.lock() = Some(Box::new(f));
    }

    fn after_publish(
        &self,
        f: impl FnOnce(&Arc<MvccGraph>) + Send + 'static,
    ) {
        *self.after_publish.lock() = Some(Box::new(f));
    }
}

/// A builder's host in these tests: it publishes through a [`TestHost`]'s [`LocalHost`], running
/// the test host's `before_publish` first and its `after_publish` last, both holding the lock, and
/// keeps the builder's warnings in the test host. Holds the test host weakly, so a builder does not
/// keep its graph alive.
struct HostRef(Weak<TestHost>);

impl BuildHost for HostRef {
    fn publish(
        &self,
        f: &mut dyn FnMut(),
    ) {
        let Some(host) = self.0.upgrade() else {
            return;
        };
        host.local.publish(&mut || {
            let before = host.before_publish.lock().take();
            if let Some(before) = before {
                before(&host.mvcc);
            }
            f();
            let after = host.after_publish.lock().take();
            if let Some(after) = after {
                after(&host.mvcc);
            }
        });
    }

    #[cfg(feature = "vector-index")]
    fn holds_publish_lock(&self) -> bool {
        (self.0.upgrade()).is_some_and(|host| host.local.holds_publish_lock())
    }

    fn warn(
        &self,
        message: &str,
    ) {
        if let Some(host) = self.0.upgrade() {
            host.warnings.lock().push(message.to_string());
        }
    }
}

fn wait_until(
    what: &str,
    mut done: impl FnMut() -> bool,
) {
    let deadline = Instant::now() + Duration::from_secs(60);
    while !done() {
        assert!(Instant::now() < deadline, "timed out waiting for {what}");
        thread::sleep(Duration::from_millis(1));
    }
}

/// The generation of index `id` that `host`'s published version holds `Building`.
fn generation_of(
    host: &TestHost,
    id: &IndexId,
) -> u64 {
    building_generation(&host.mvcc.read(), id).expect("the index is Building")
}

/// The generation of index `id` if `g` holds it `Building`.
fn building_generation(
    g: &Graph,
    id: &IndexId,
) -> Option<u64> {
    g.index_generation(id)
        .filter(|&(_, building)| building)
        .map(|(generation, _)| generation)
}

/// A builder with `sizing` that publishes through `host`, never started.
fn builder_on(
    host: &Arc<TestHost>,
    sizing: Sizing,
) -> Arc<Builder> {
    Builder::new(sizing, Arc::new(HostRef(Arc::downgrade(host))))
}

/// A job for the generation of index `id` that `host`'s published version holds `Building`, on a
/// builder of its own with `sizing`, never started: the test runs its batches itself
/// ([`BuildJob::step`]).
fn job_on(
    host: &Arc<TestHost>,
    id: &IndexId,
    sizing: Sizing,
) -> BuildJob {
    BuildJob::new(
        builder_on(host, sizing),
        Arc::downgrade(&host.mvcc),
        id.clone(),
        generation_of(host, id),
    )
}

/// A commit hands the builder each index its version brings in `Building`, with its generation:
/// one created, or one dropped and created again under the same name, which is another generation.
/// An index already `Building` in the version before, or brought in `Ready`, is not handed over
/// again. The same goes for a vector index.
#[test]
fn a_commit_hands_the_builder_each_index_it_brings_in_building() {
    let (mvcc, label, v, _) = mvcc_building(&[10, 20]);
    let w = ArcStr::from("w");
    let u = ArcStr::from("u");
    let id = |attr: &ArcStr| IndexId::Column(EntityType::Node, (label.clone(), attr.clone()));
    let before = mvcc.read();
    let v_was = building_generation(&before, &id(&v)).expect("v is Building");
    let mut after = before.new_version();
    assert!(
        after.indexes_to_build_since(Some(&before)).is_empty(),
        "v is Building in both"
    );
    create_index_on(&mut after, &label, &w);
    after
        .falkordb_index
        .create_column(EntityType::Node, &label, &u);
    let w_is = building_generation(&after, &id(&w)).expect("w is Building");
    assert_eq!(
        after.indexes_to_build_since(Some(&before)),
        [(id(&w), w_is)],
        "w is new; u came in Ready"
    );
    let vector = IndexId::Vector(EntityType::Node, (label.clone(), v.clone()));
    let mut with_vector = after.new_version();
    let (key, options) = ((label.clone(), v.clone()), VectorIndexOptions::default());
    let index = &mut with_vector.falkordb_index;
    index.create_vector_index(EntityType::Node, key, &options, true);
    let vector_is = building_generation(&with_vector, &vector).unwrap();
    let handed = with_vector.indexes_to_build_since(Some(&after));
    assert_eq!(handed, [(vector, vector_is)]);
    let handed = with_vector.new_version();
    let handed = handed.indexes_to_build_since(Some(&with_vector));
    assert!(handed.is_empty(), "handed over once");
    drop_index_on(&mut after, &label, &v);
    create_index_on(&mut after, &label, &v);
    let v_is = building_generation(&after, &id(&v)).expect("v is Building again");
    assert_ne!(v_is, v_was, "v created again is another generation");
    let mut handed = after.indexes_to_build_since(Some(&before));
    handed.sort_by_key(|(id, _)| format!("{id:?}"));
    assert_eq!(
        handed,
        [(id(&v), v_is), (id(&w), w_is)],
        "v was created again"
    );
}

/// A job's step reads one batch of its index with no lock held, publishes it, and says whether the
/// index is still `Building`. Once the last batch made it `Ready`, the job is done.
#[test]
fn a_step_publishes_one_batch_and_says_whether_more_remain() {
    let values = [10, 20, 30, 40, 50];
    let (mvcc, label, attr, _) = mvcc_building(&values);
    let host = TestHost::new(mvcc);
    let id = IndexId::Column(EntityType::Node, (label.clone(), attr.clone()));
    let mut job = job_on(&host, &id, Sizing::fixed(2));

    let steps: Vec<Step> = (0..4).map(|_| job.step()).collect();
    assert_eq!(steps, [Step::More, Step::More, Step::Done, Step::Done]);
    let g = host.mvcc.read();
    assert_eq!(cursor(&g, EntityType::Node, &label, &attr), None, "Ready");
    assert_eq!(
        contents(&g, EntityType::Node, &label, &attr, &values),
        one_pass(&g, EntityType::Node, &label, &attr, &values)
    );
}

/// A batch that meets another batch's commit on its index publishes nothing
/// ([`Discarded::AnotherBatch`]), and its job goes on: a bug in the one job per generation, which
/// only a test makes happen. It reports nothing: the index is still built right. No other test
/// races two batches on one index.
#[test]
fn a_step_that_meets_another_batch_on_its_index_publishes_nothing() {
    let (mvcc, label, attr, ids) = mvcc_building(&[10, 20, 30, 40]);
    let host = TestHost::new(mvcc);
    let id = IndexId::Column(EntityType::Node, (label.clone(), attr.clone()));
    let mut job = job_on(&host, &id, Sizing::fixed(1));
    let other = id;
    host.before_publish(move |mvcc| {
        let (prepared, batch) = prepare(mvcc, &other, 1);
        assert_eq!(
            mvcc.commit_indexer_batch(prepared, &batch),
            Ok(IndexerCommit::Same)
        );
    });
    assert_eq!(job.step(), Step::More);
    assert_eq!(
        cursor(&host.mvcc.read(), EntityType::Node, &label, &attr),
        Some(BuildCursor::Node(NodeId::from(ids[1]))),
        "only the other batch published"
    );
    let warnings = host.warnings.lock();
    assert!(warnings.is_empty(), "{warnings:?}");
}

/// A job whose index was dropped after its batch read it publishes nothing and is cancelled, and so
/// is one whose index was created again: that is another generation, which a job of its own builds,
/// from that index's own cursor, to `Done`.
#[test]
fn a_job_whose_index_is_dropped_or_created_again_is_cancelled() {
    for again in [false, true] {
        let values = [10, 20, 30, 40];
        let (mvcc, label, attr, _) = mvcc_building(&values);
        let host = TestHost::new(mvcc);
        let id = IndexId::Column(EntityType::Node, (label.clone(), attr.clone()));
        let mut job = job_on(&host, &id, Sizing::fixed(2));
        let (l, a) = (label.clone(), attr.clone());
        host.before_publish(move |mvcc| {
            commit_write(mvcc, |g| {
                drop_index_on(g, &l, &a);
                if again {
                    create_index_on(g, &l, &a);
                }
            });
        });

        assert_eq!(job.step(), Step::Cancelled, "again: {again}");
        if !again {
            assert_eq!(
                host.mvcc
                    .read()
                    .falkordb_index
                    .column_state(EntityType::Node, &label, &attr),
                None,
                "dropped"
            );
            continue;
        }
        assert_eq!(
            cursor(&host.mvcc.read(), EntityType::Node, &label, &attr),
            Some(BuildCursor::new(EntityType::Node)),
            "the new index, untouched by the old one's batch"
        );
        assert_eq!(
            job.step(),
            Step::Cancelled,
            "the old generation's job stays cancelled"
        );
        assert_eq!(
            cursor(&host.mvcc.read(), EntityType::Node, &label, &attr),
            Some(BuildCursor::new(EntityType::Node)),
            "without reading the new index"
        );
        let mut job = job_on(&host, &id, Sizing::fixed(2));
        let mut steps = 1;
        while job.step() != Step::Done {
            steps += 1;
            assert!(steps < 10, "the new index is never built");
        }
        let g = host.mvcc.read();
        assert_eq!(cursor(&g, EntityType::Node, &label, &attr), None);
        assert_eq!(
            contents(&g, EntityType::Node, &label, &attr, &values),
            one_pass(&g, EntityType::Node, &label, &attr, &values)
        );
    }
}

/// The version a batch read and the one its commit replaces are freed once the batch is over, with
/// no lock of the host's held: right after the publish, still holding the lock, they are alive, and
/// once the batch has returned, nothing holds them. They are one version, or two if a writer
/// commits while the batch reads. A batch of scattered values copies most of its column, and the
/// old pages go with the version it replaces; what writers replaced goes with the one it read.
#[test]
fn a_batch_frees_the_versions_it_read_and_replaces_after_the_hosts_lock() {
    for writer in [false, true] {
        let (mvcc, label, attr, ids) = mvcc_building(&[10, 20, 30]);
        let host = TestHost::new(mvcc);
        let id = IndexId::Column(EntityType::Node, (label, attr));
        let versions = Arc::new(parking_lot::Mutex::new(vec![Arc::downgrade(
            &host.mvcc.read(),
        )]));
        if writer {
            let versions = Arc::clone(&versions);
            host.before_publish(move |mvcc| {
                commit_write(mvcc, |g| {
                    set_attr(g, ids[0], &ArcStr::from("age"), Value::Int(1));
                });
                versions.lock().push(Arc::downgrade(&mvcc.read()));
            });
        }
        let alive_under_lock = Arc::new(AtomicBool::new(false));
        host.after_publish({
            let (alive, versions) = (Arc::clone(&alive_under_lock), Arc::clone(&versions));
            move |mvcc| {
                let (versions, published) = (versions.lock(), Arc::downgrade(&mvcc.read()));
                assert!(
                    versions.iter().all(|old| !Weak::ptr_eq(old, &published)),
                    "the batch published nothing"
                );
                let held = versions.iter().all(|old| old.upgrade().is_some());
                alive.store(held, Ordering::SeqCst);
            }
        });
        let mut job = job_on(&host, &id, Sizing::fixed(1));
        assert_eq!(job.step(), Step::More);
        assert!(
            alive_under_lock.load(Ordering::SeqCst),
            "a version was freed under the host's lock, with a writer: {writer}"
        );
        assert!(
            versions.lock().iter().all(|old| old.upgrade().is_none()),
            "a version outlived its batch, with a writer: {writer}"
        );
    }
}

/// A batch its commit does not publish is freed once the batch is over, with no lock of the host's
/// held: right after its commit, still holding the lock, the pages the batch copied are alive, and
/// once the batch has returned, nothing holds them. Here the index is dropped just before the batch
/// publishes, so the commit discards it, and the column's pages are the batch's alone.
#[test]
fn a_batch_frees_what_it_did_not_publish_after_the_hosts_lock() {
    let (mvcc, label, attr, _) = mvcc_building(&[10, 20, 30]);
    let host = TestHost::new(mvcc);
    let id = IndexId::Column(EntityType::Node, (label.clone(), attr.clone()));
    let pages = Arc::new(parking_lot::Mutex::new(Vec::new()));
    let builder = builder_on(&host, Sizing::fixed(1));
    *builder.while_reading.lock() = Some(Box::new({
        let (pages, label, attr) = (Arc::clone(&pages), label.clone(), attr.clone());
        move |prepared: &Graph| {
            let column = prepared
                .falkordb_index
                .column(EntityType::Node, &label, &attr)
                .expect("the batch's column");
            *pages.lock() = column
                .numeric()
                .pages()
                .iter()
                .map(Arc::downgrade)
                .collect();
        }
    }));
    host.before_publish({
        let (label, attr) = (label, attr);
        move |mvcc| {
            commit_write(mvcc, |g| {
                g.falkordb_index
                    .drop_column(EntityType::Node, &label, &attr);
            });
        }
    });
    let alive_under_lock = Arc::new(AtomicBool::new(false));
    host.after_publish({
        let (alive, pages) = (Arc::clone(&alive_under_lock), Arc::clone(&pages));
        move |_| {
            let pages = pages.lock();
            alive.store(
                !pages.is_empty() && pages.iter().all(|page| page.upgrade().is_some()),
                Ordering::SeqCst,
            );
        }
    });
    let mut job = BuildJob::new(
        Arc::clone(&builder),
        Arc::downgrade(&host.mvcc),
        id.clone(),
        generation_of(&host, &id),
    );
    assert_eq!(job.step(), Step::Cancelled, "the index was dropped");
    assert!(
        alive_under_lock.load(Ordering::SeqCst),
        "the discarded batch's pages were freed under the host's lock"
    );
    assert!(
        pages.lock().iter().all(|page| page.upgrade().is_none()),
        "the discarded batch's pages outlived it"
    );
}

/// A job holds its graph weakly: it does not keep a deleted graph alive, and once the graph is
/// gone, the job is cancelled.
#[test]
fn a_job_does_not_keep_its_graph_alive() {
    let (mvcc, label, attr, _) = mvcc_building(&[10, 20, 30]);
    let host = TestHost::new(mvcc);
    let id = IndexId::Column(EntityType::Node, (label, attr));
    let mut job = job_on(&host, &id, Sizing::fixed(1));
    let graph = Arc::downgrade(&host.mvcc);
    drop(host);
    assert!(graph.upgrade().is_none(), "the job kept its graph alive");
    assert_eq!(job.step(), Step::Cancelled);
}

/// A batch whose version is refused, which only a bug makes happen, fails its job: the job is not
/// run again, and the host is warned once. Only that batch is refused, so a job that ran again
/// would build the index: it stays `Building` instead, with nothing published, and the planner
/// does not use it, so reads on it scan.
#[test]
fn a_job_whose_batch_is_refused_fails_and_leaves_its_index_building() {
    let (mvcc, label, attr, _) = mvcc_building(&[10, 20, 30]);
    let host = TestHost::new(mvcc);
    let id = IndexId::Column(EntityType::Node, (label.clone(), attr.clone()));
    let generation = generation_of(&host, &id);
    let builder = builder_on(&host, Sizing::fixed(1));
    builder.refuse_publish.store(true, Ordering::SeqCst);
    let mut job = BuildJob::new(
        Arc::clone(&builder),
        Arc::downgrade(&host.mvcc),
        id.clone(),
        generation,
    );
    assert_eq!(job.step(), Step::Failed);
    drop(job);

    builder.refuse_publish.store(true, Ordering::SeqCst);
    builder.start(1);
    builder.enqueue(Arc::downgrade(&host.mvcc), id.clone(), generation);
    // A job holds its builder until it ends.
    wait_until("the job to end", || Arc::strong_count(&builder) == 1);
    assert_eq!(host.warnings.lock().len(), 2, "one warning per job");
    let g = host.mvcc.read();
    assert_eq!(
        building_generation(&g, &id),
        Some(generation),
        "the job ran again after its batch was refused"
    );
    assert_eq!(
        cursor(&g, EntityType::Node, &label, &attr),
        Some(BuildCursor::new(EntityType::Node)),
        "nothing published"
    );
    assert!(
        !g.is_indexed(&label, &attr, &IndexType::Range),
        "the planner uses a column still Building"
    );
}

/// A batch that waited for what publishing needs while the builder stopped publishes nothing: it
/// checks again once it holds it. The Redis shutdown handler stops the builder holding the GIL, so
/// a batch waiting for the GIL gets it only after the stop, and must then leave the graph alone.
#[test]
fn a_batch_that_waited_while_the_builder_stopped_publishes_nothing() {
    let (mvcc, label, attr, _) = mvcc_building(&[10, 20, 30]);
    let host = TestHost::new(mvcc);
    let id = IndexId::Column(EntityType::Node, (label.clone(), attr.clone()));
    let builder = builder_on(&host, Sizing::fixed(2));
    let mut job = BuildJob::new(
        Arc::clone(&builder),
        Arc::downgrade(&host.mvcc),
        id.clone(),
        generation_of(&host, &id),
    );
    host.before_publish(move |_| {
        builder.stop_within(Duration::ZERO);
    });

    assert_eq!(job.step(), Step::Cancelled);
    assert_eq!(
        cursor(&host.mvcc.read(), EntityType::Node, &label, &attr),
        Some(BuildCursor::new(EntityType::Node)),
        "nothing published"
    );
}

/// A stop is for good: a job run by hand after it never reads its graph, and one enqueued on the
/// builder started again never runs.
#[test]
fn a_stopped_builder_runs_nothing() {
    let (mvcc, label, attr, _) = mvcc_building(&[10, 20, 30]);
    let host = TestHost::new(mvcc);
    let id = IndexId::Column(EntityType::Node, (label.clone(), attr.clone()));
    let builder = builder_on(&host, Sizing::fixed(1));
    let read = Arc::new(AtomicBool::new(false));
    *builder.while_reading.lock() = Some(Box::new({
        let read = Arc::clone(&read);
        move |_| read.store(true, Ordering::SeqCst)
    }));
    builder.start(1);
    assert!(
        builder.stop_within(Duration::from_secs(2)),
        "an idle worker was left behind"
    );
    let mut job = BuildJob::new(
        Arc::clone(&builder),
        Arc::downgrade(&host.mvcc),
        id.clone(),
        generation_of(&host, &id),
    );
    assert_eq!(job.step(), Step::Cancelled);
    builder.start(1);
    builder.enqueue(
        Arc::downgrade(&host.mvcc),
        id.clone(),
        generation_of(&host, &id),
    );
    thread::sleep(Duration::from_millis(100));
    assert!(
        !read.load(Ordering::SeqCst),
        "a stopped builder read a graph"
    );
    assert_eq!(
        cursor(&host.mvcc.read(), EntityType::Node, &label, &attr),
        Some(BuildCursor::new(EntityType::Node)),
        "a stopped builder published a batch"
    );
}

/// A stop waits a bounded time for the pool's workers and says whether they all exited: the Redis
/// module tears GraphBLAS down only then, as a worker left behind may still read or free a graph
/// version. A batch held inside its read past the stop's wait leaves its worker behind; once it
/// lets go, it publishes nothing, being stopped, and its worker exits.
#[test]
fn a_stop_that_leaves_a_worker_behind_says_so() {
    let (mvcc, label, attr, _) = mvcc_building(&[10, 20, 30]);
    let host = TestHost::new(mvcc);
    let (holding, held) = mpsc::channel();
    let (release, released) = mpsc::channel();
    let id = IndexId::Column(EntityType::Node, (label.clone(), attr.clone()));
    let builder = builder_on(&host, Sizing::fixed(2));
    *builder.while_reading.lock() = Some(Box::new(move |_| {
        holding.send(()).unwrap();
        released.recv().unwrap();
    }));
    builder.start(1);
    builder.enqueue(
        Arc::downgrade(&host.mvcc),
        id.clone(),
        generation_of(&host, &id),
    );
    held.recv_timeout(Duration::from_secs(10))
        .expect("a batch reads the graph");
    assert!(
        !builder.stop_within(Duration::from_millis(20)),
        "the stop says every worker exited while a batch was still reading"
    );
    release.send(()).unwrap();
    wait_until("the worker left behind to exit", || {
        builder.stop_within(Duration::from_millis(20))
    });
    assert_eq!(
        cursor(&host.mvcc.read(), EntityType::Node, &label, &attr),
        Some(BuildCursor::new(EntityType::Node)),
        "the stopped batch published"
    );
}

/// Under writers, a job's batches shrink to what can commit, and grow back once they can. A batch
/// larger than the floor that writers committed over publishes nothing, and the next one is half
/// its size, down to the floor, which always commits; each batch that publishes doubles the limit
/// back, and batches grow with what the build has read, up to it. The build ends `Ready`, as a
/// one-pass build of the final data.
#[test]
fn a_jobs_batches_shrink_under_writers_and_grow_back() {
    /// The batches a writer commits during, between the batch's read and its publish.
    const WRITTEN_OVER: [usize; 3] = [5, 6, 7];
    let values: Vec<i64> = (0..300).collect();
    let (mvcc, label, attr, ids) = mvcc_building(&values);
    let host = TestHost::new(mvcc);
    let id = IndexId::Column(EntityType::Node, (label.clone(), attr.clone()));
    let sizing = Sizing {
        floor: 2,
        cap: 1_000,
        catch_up_max: 1,
    };
    let mut job = job_on(&host, &id, sizing);
    let mut steps = Vec::new();
    loop {
        let n = steps.len();
        if WRITTEN_OVER.contains(&n) {
            let (attr, written) = (attr.clone(), [ids[n], ids[n + 100]]);
            host.before_publish(move |mvcc| {
                commit_write(mvcc, |g| {
                    for id in written {
                        set_attr(g, id, &attr, Value::Int(-1));
                    }
                });
            });
        }
        let read = host.mvcc.read().index_build_read(&id).unwrap_or(0);
        let entities = sizing.batch(read, job.limit);
        let step = job.step();
        steps.push((entities, step));
        if step == Step::Done {
            break;
        }
        assert!(steps.len() < 100, "the build never ends");
    }

    let (more, too_large) = (Step::More, Step::TooLarge);
    assert_eq!(
        steps,
        [
            (2, more),
            (2, more),
            (4, more),
            (8, more),
            (16, more),
            (32, too_large),
            (16, too_large),
            (8, too_large),
            (4, more),
            (8, more),
            (16, more),
            (32, more),
            (64, more),
            (128, more),
            (256, Step::Done),
        ],
        "growing as the build reads, halving under writers down to what commits, and back"
    );
    let g = host.mvcc.read();
    assert_eq!(
        contents(&g, EntityType::Node, &label, &attr, &[]),
        one_pass(&g, EntityType::Node, &label, &attr, &[]),
    );
}

/// A batch that writers made too large to commit does not end its index's build: on the pool, the job
/// runs again until the index is `Ready`.
#[test]
fn a_build_goes_on_after_a_batch_too_large_to_commit() {
    let values: Vec<i64> = (0..100).collect();
    let (mvcc, label, attr, ids) = mvcc_building(&values);
    let host = TestHost::new(mvcc);
    let id = IndexId::Column(EntityType::Node, (label.clone(), attr.clone()));
    let sizing = Sizing {
        floor: 2,
        cap: 1_000,
        catch_up_max: 1,
    };
    // The build has read 4 entities after these, so its next batch reads 4: more than the floor, which
    // limits what it may catch up on.
    let mut job = job_on(&host, &id, sizing);
    assert_eq!([job.step(), job.step()], [Step::More; 2]);
    let (written, written_attr) = ([ids[0], ids[50]], attr.clone());
    host.before_publish(move |mvcc| {
        commit_write(mvcc, |g| {
            for id in written {
                set_attr(g, id, &written_attr, Value::Int(-1));
            }
        });
    });
    let read = Arc::new(parking_lot::Mutex::new(None));
    host.after_publish({
        let (read, id) = (Arc::clone(&read), id.clone());
        move |mvcc| *read.lock() = mvcc.read().index_build_read(&id)
    });

    let builder = builder_on(&host, sizing);
    builder.start(1);
    let generation = generation_of(&host, &id);
    builder.enqueue(Arc::downgrade(&host.mvcc), id, generation);
    wait_for_jobs(&builder);
    assert_eq!(*read.lock(), Some(4), "the first batch was not too large");
    let g = host.mvcc.read();
    assert_eq!(cursor(&g, EntityType::Node, &label, &attr), None, "Ready");
    assert_eq!(
        contents(&g, EntityType::Node, &label, &attr, &[]),
        one_pass(&g, EntityType::Node, &label, &attr, &[]),
    );
}

/// The builder end to end, on a pool. It builds an index created before it started, and another
/// created while it runs, to `Ready` while a writer keeps re-valuing nodes in both, and each ends
/// as a one-pass build of the final data. The writer is writing before either build starts, and
/// the first batch to publish catches up on a write made while it read, so the builds run under
/// writes however the threads are scheduled.
///
/// The builder is the test's own, so the test starts its jobs: a commit starts them on the
/// module's, which no unit test starts ([`online_build::start_jobs`]).
#[test]
#[allow(
    clippy::items_after_statements,
    reason = "the drop guard sits beside the wait it stops the writer for"
)]
fn the_builder_finishes_its_builds_under_sustained_writes() {
    let nodes = online_build::SIZING.floor * 3 / 2;
    let values: Vec<i64> = (0..nodes as i64).collect();
    let (mvcc, label, v, ids) = mvcc_building(&values);
    let w = ArcStr::from("w");
    let host = TestHost::new(mvcc);
    host.write(|g| {
        for &id in &ids {
            set_attr(g, id, &w, Value::Int(id as i64));
        }
    });
    let index = |attr: &ArcStr| IndexId::Column(EntityType::Node, (label.clone(), attr.clone()));
    let builder = builder_on(&host, online_build::SIZING);

    let built = || {
        let g = host.mvcc.read();
        cursor(&g, EntityType::Node, &label, &v).is_none()
            && cursor(&g, EntityType::Node, &label, &w).is_none()
    };
    // A write that lands just before the first batch to publish goes in, so that batch catches up
    // on it however the threads are scheduled.
    let wrote = Arc::new(AtomicBool::new(false));
    host.before_publish({
        let (v, w, written) = (v.clone(), w.clone(), [ids[0], ids[nodes - 1]]);
        let wrote = Arc::clone(&wrote);
        move |mvcc| {
            commit_write(mvcc, |g| {
                for id in written {
                    set_attr(g, id, &v, Value::Int(-2));
                    set_attr(g, id, &w, Value::Int(-2));
                }
            });
            wrote.store(true, Ordering::SeqCst);
        }
    });
    let done = AtomicBool::new(false);
    let writes = AtomicUsize::new(0);
    thread::scope(|scope| {
        scope.spawn(|| {
            let mut i = 0;
            while !done.load(Ordering::SeqCst) {
                let id = ids[(i * 7919) % ids.len()];
                let value = Value::Int((nodes + i) as i64);
                host.write(|g| {
                    set_attr(g, id, &v, value.clone());
                    set_attr(g, id, &w, value);
                });
                writes.fetch_add(1, Ordering::SeqCst);
                i += 1;
            }
        });
        // Stops the writer however the wait ends: a wait that times out panics, and the scope
        // would otherwise wait for the writer forever.
        struct Done<'a>(&'a AtomicBool);
        impl Drop for Done<'_> {
            fn drop(&mut self) {
                self.0.store(true, Ordering::SeqCst);
            }
        }
        let _done = Done(&done);
        // The builds start once the writer is writing: on a busy machine a writer spawned after
        // them may not write before both end.
        wait_until("the writer's first write", || {
            writes.load(Ordering::SeqCst) > 0
        });
        builder.start(2);
        builder.enqueue(
            Arc::downgrade(&host.mvcc),
            index(&v),
            generation_of(&host, &index(&v)),
        );
        host.write(|g| create_index_on(g, &label, &w));
        builder.enqueue(
            Arc::downgrade(&host.mvcc),
            index(&w),
            generation_of(&host, &index(&w)),
        );
        wait_until("both indexes to be built", built);
    });
    builder.stop_within(Duration::from_secs(2));

    assert!(
        wrote.load(Ordering::SeqCst),
        "a write committed between the first batch's read and its publish"
    );
    let warnings = host.warnings.lock();
    assert!(warnings.is_empty(), "a batch failed: {warnings:?}");
    let g = host.mvcc.read();
    for attr in [&v, &w] {
        assert_eq!(
            contents(&g, EntityType::Node, &label, attr, &[]),
            one_pass(&g, EntityType::Node, &label, attr, &[]),
            "{attr} against a one-pass build"
        );
    }
}

// --- Reads while a column builds ---

/// The escalation a query is given: a read never writes, and a write has the graph for itself.
struct Escalation(Result<(), &'static str>);

const READ_ONLY: Escalation = Escalation(Err("a read query does not write"));

impl WriteEscalation for Escalation {
    fn upgrade_to_write(
        &self,
        _fork: &mut Graph,
        _shared: bool,
    ) -> Result<(), String> {
        self.0.map_err(Into::into)
    }
}

/// The integers read query `plan` returns on `version`, sorted. `plan` may have been made on
/// another version, as `execute_query` plans on one `read()` and runs on another.
fn run_on(
    plan: &Plan,
    version: Graph,
) -> Vec<i64> {
    let runtime = Runtime::new(
        Arc::new(version),
        plan.parameters.clone(),
        Arc::clone(&plan.plan),
        false,
        String::new(),
        -1,
        false,
        None,
        0,
        None,
        &READ_ONLY,
    );
    let summary = runtime.query().expect("the query runs");
    let column = runtime.return_names[0].id;
    let mut ints: Vec<i64> = summary
        .result
        .iter()
        .flat_map(|batch| batch.active_indices().map(move |row| (batch, row)))
        .map(|(batch, row)| match batch.value_at(column, row) {
            Some(Value::Int(i)) => i,
            other => panic!("not an integer: {other:?}"),
        })
        .collect();
    ints.sort_unstable();
    ints
}

/// Whether `plan` reads through an index scan.
fn plans_index_scan(plan: &Plan) -> bool {
    plan.plan
        .root()
        .walk::<Dfs>()
        .any(|ir| matches!(ir, IR::NodeByIndexScan { .. } | IR::EdgeByIndexScan { .. }))
}

/// The planner reads readiness from the version's own column. A version without the column, or
/// with it `Building`, plans no index scan; once the column is `Ready`, it does. RediSearch's
/// readiness lives in its index map, which every version shares, so it cannot say this: a version
/// committed before CREATE INDEX would see the index operational and plan a lookup its column
/// cannot answer.
#[test]
fn the_planner_uses_a_column_only_once_this_version_built_it() {
    let _ = init_functions();
    let v = ArcStr::from("v");
    let (mut g, label, _) = people_with(&v, &[10, 20, 30]);
    let query = "MATCH (n:Person) WHERE n.v = 20 RETURN n.v";
    let planned = |g: &Graph| plans_index_scan(&g.get_plan(query).expect("plans"));

    assert!(!g.is_indexed(&label, &v, &IndexType::Range));
    assert!(!planned(&g), "no column");
    create_index_on(&mut g, &label, &v);
    let before = g.new_version();
    assert!(!g.is_indexed(&label, &v, &IndexType::Range));
    assert!(!planned(&g), "Building");
    build_to_end(&mut g, 2);
    assert!(g.is_indexed(&label, &v, &IndexType::Range));
    assert!(planned(&g), "Ready");
    assert_eq!(run_on(&g.get_plan(query).unwrap(), g.new_version()), [20]);
    assert!(!planned(&before), "the version before is still Building");
}

/// CREATE INDEX on a label or type with no entity has nothing to build: its column is `Ready` at
/// once, with no batch run, and holds what is written after it. With an entity it is `Building`.
#[test]
fn create_index_on_an_empty_label_or_type_is_ready_at_once() {
    let _ = init_functions();
    let v = ArcStr::from("v");
    let (mut g, label, _) = people_with(&v, &[]);
    let ty = ArcStr::from("R");
    let create_index = |g: &mut Graph, entity: EntityType, name: &ArcStr| {
        graph_writes::create_index(g, &IndexType::Range, entity, name, std::slice::from_ref(&v));
    };
    create_index(&mut g, EntityType::Node, &label);
    create_index(&mut g, EntityType::Relationship, &ty);
    assert!(g.is_indexed(&label, &v, &IndexType::Range));
    assert!(g.is_edge_indexed(&ty, &v, &IndexType::Range));

    let id = add_person(&mut g, &v, 20);
    let plan = g
        .get_plan("MATCH (n:Person) WHERE n.v = 20 RETURN n.v")
        .expect("plans");
    assert!(plans_index_scan(&plan));
    assert_eq!(range_scan(&g, &label, &v, 0, 100), [id]);

    // Created again, now that the label has an entity.
    let before = g.new_version();
    create_index(&mut g, EntityType::Node, &label);
    assert!(!g.is_indexed(&label, &v, &IndexType::Range), "Building");
    assert_eq!(g.indexes_to_build_since(Some(&before)).len(), 1);
}

/// A plan made while a column was `Ready` can run on a version where the column is `Building`
/// again: dropped and created anew between planning and running. The index scan then stands in a
/// scan of the label or type that keeps only what the column would answer, though filter pushdown
/// moved the predicate into the index scan. Checked at every cursor of the new column's build, for
/// a range, an IN list and an equality, on nodes and on edges: these drive the scan operators'
/// `ScanFilter` arms.
#[test]
fn a_plan_made_on_a_ready_column_reads_right_while_it_builds_again() {
    let _ = init_functions();
    let (mut g, label, v, ty, w) = scan_fixture();
    build_to_end(&mut g, usize::MAX);
    let queries = [
        (
            "MATCH (n:Person) WHERE n.v >= 20 AND n.v <= 60 RETURN n.v",
            vec![20, 30, 50, 60],
        ),
        (
            "MATCH (n:Person) WHERE n.v IN [10, 40, 90] RETURN n.v",
            vec![10, 90],
        ),
        ("MATCH (n:Person) WHERE n.v = 70 RETURN n.v", vec![70]),
        (
            "MATCH ()-[r:R]->() WHERE r.w >= 2 AND r.w <= 5 RETURN r.w",
            vec![2, 3, 4, 5],
        ),
        (
            "MATCH ()-[r:R]->() WHERE r.w IN [0, 7, 9] RETURN r.w",
            vec![0, 7],
        ),
    ];
    let plans: Vec<Plan> = queries
        .iter()
        .map(|(query, _)| g.get_plan(query).expect("plans"))
        .collect();
    for (plan, (query, _)) in plans.iter().zip(&queries) {
        assert!(plans_index_scan(plan), "{query} reads its index");
    }

    for batches in 0.. {
        assert!(batches < 1_000, "the build never finishes");
        let mut building = g.new_version();
        for (entity, l, a) in [
            (EntityType::Node, &label, &v),
            (EntityType::Relationship, &ty, &w),
        ] {
            building.falkordb_index.create_building(entity, l, a);
        }
        let mut taken = 0;
        while taken < batches && building.index_next_batch(1) {
            taken += 1;
        }
        for (plan, (query, expected)) in plans.iter().zip(&queries) {
            assert_eq!(
                &run_on(plan, building.new_version()),
                expected,
                "{query} after {batches} batches"
            );
        }
        if taken < batches {
            break;
        }
    }
}

/// How far the build of column `(entity, label, attr)` has come, as `(entities read, entities of
/// the label or type)`, or `None` if the column is `Ready` or does not exist: one column's part of
/// what `db.indexes()` shows for its label ([`Graph::add_native_build`]). The entities read are
/// those its batches have read, at most the label's or type's: an entity created or deleted behind
/// the cursor after a batch passed it does not move the count.
fn native_build_progress(
    g: &Graph,
    entity: EntityType,
    label: &ArcStr,
    attr: &ArcStr,
) -> Option<(u64, u64)> {
    let read = g.falkordb_index.building_read(entity, label, attr)?;
    let total = g.native_build_total(entity, label);
    Some((read.min(total), total))
}

/// `db.indexes()` reports a `Building` column's progress as the entities its batches have read,
/// counted as their budgets, out of the label's or type's: one batch at a time, nodes (with a
/// deleted node in the ids) then edges, until both are `Ready`. The edges' first batch finishes the
/// three-edge pair it stops in, so it reads three and counts two.
#[test]
fn a_building_columns_progress_counts_what_its_batches_have_read() {
    let (mut g, label, v, ty, w) = scan_fixture();
    let progress = |g: &Graph| {
        (
            native_build_progress(g, EntityType::Node, &label, &v),
            native_build_progress(g, EntityType::Relationship, &ty, &w),
        )
    };
    let mut seen = vec![progress(&g)];
    while g.index_next_batch(2) {
        seen.push(progress(&g));
        assert!(seen.len() < 1_000, "the build never finishes");
    }
    assert_eq!(
        seen,
        [
            (Some((0, 9)), Some((0, 8))),
            (Some((2, 9)), Some((0, 8))),
            (Some((4, 9)), Some((0, 8))),
            (Some((6, 9)), Some((0, 8))),
            (Some((8, 9)), Some((0, 8))),
            (None, Some((0, 8))),
            (None, Some((2, 8))),
            (None, Some((4, 8))),
            (None, Some((6, 8))),
            (None, None),
        ]
    );
}

/// A column's progress is what its batches have read, so nodes deleted behind its cursor do not
/// take it back, and it never passes the label's nodes. A batch reads four of six nodes; with two
/// of those deleted the progress is 4 of 4, and with two more gone, one read and one not, 2 of 2.
/// Counting the nodes below the cursor would give 2 of 4, then 1 of 2.
#[test]
fn a_building_columns_progress_stays_with_what_it_read_up_to_the_labels_entities() {
    let attr = ArcStr::from("v");
    let (mut g, label, ids) = people_with(&attr, &(0..6).collect::<Vec<_>>());
    create_index_on(&mut g, &label, &attr);
    assert!(graph_writes::run_indexer_batch(&mut g, 4));
    let progress = |g: &Graph| native_build_progress(g, EntityType::Node, &label, &attr);
    assert_eq!(progress(&g), Some((4, 6)));
    for &id in &ids[1..3] {
        delete_node_with_edges(&mut g, id);
    }
    assert_eq!(progress(&g), Some((4, 4)), "two read nodes deleted");
    for &id in &ids[3..5] {
        delete_node_with_edges(&mut g, id);
    }
    assert_eq!(progress(&g), Some((2, 2)), "at most the label's");
}

/// A label whose Range attributes build together shows one build in `db.indexes()`, out of the
/// label's nodes, as C does: as far as the column that has read the least, each `Building` column
/// pending. Of six nodes, `v`'s column reads four before `w`'s is created: 0 of 6, two pending.
/// One more batch on each: `v` is `Ready` and `w` has read four, so 4 of 6, one pending.
#[test]
fn a_labels_progress_is_its_slowest_building_column_out_of_its_nodes() {
    let v = ArcStr::from("v");
    let w = ArcStr::from("w");
    let (mut g, label, ids) = people_with(&v, &(0..6).collect::<Vec<_>>());
    for &id in &ids {
        set_attr(&mut g, id, &w, Value::Int(id as i64));
    }
    let column = |attr: &ArcStr| IndexId::Column(EntityType::Node, (label.clone(), attr.clone()));
    let info = |g: &Graph| {
        let range = |attr: &ArcStr| {
            let field = Field::new(CString::new(attr.as_str()).unwrap(), IndexType::Range, None);
            (attr.clone(), vec![Arc::new(field)])
        };
        let mut info = IndexInfo {
            label: label.clone(),
            pending: 0,
            progress: 0,
            total: 0,
            fields: HashMap::from([range(&v), range(&w)]),
            field_order: vec![v.clone(), w.clone()],
            language: None,
            stopwords: None,
            entity_type: String::from("NODE"),
        };
        g.add_native_build(EntityType::Node, &mut info);
        (info.pending, info.progress, info.total)
    };
    create_index_on(&mut g, &label, &v);
    assert!(g.indexer_prepare(&column(&v), 4).is_some());
    create_index_on(&mut g, &label, &w);
    assert_eq!(info(&g), (2, 0, 6), "v read 4, w nothing");
    assert!(g.indexer_prepare(&column(&v), 4).is_some());
    assert!(g.indexer_prepare(&column(&w), 4).is_some());
    assert_eq!(info(&g), (1, 4, 6), "v Ready, w read 4");
    assert!(g.indexer_prepare(&column(&w), 4).is_some());
    assert_eq!(info(&g), (0, 0, 0), "both Ready: nothing added");
}

/// A label whose Range column builds while RediSearch populates another of its fields (a fulltext
/// or vector one) shows the slower of the two builds, and both pending. Once RediSearch has nothing
/// pending, what it last reported no longer counts.
#[test]
fn a_labels_progress_is_the_slower_of_its_column_and_redisearch() {
    let v = ArcStr::from("v");
    let (mut g, label, _) = people_with(&v, &(0..6).collect::<Vec<_>>());
    let column = IndexId::Column(EntityType::Node, (label.clone(), v.clone()));
    // What `db.indexes()` shows for the label, given what RediSearch reports for it.
    let info = |g: &Graph, pending: i32, progress: u64| {
        let field = Field::new(CString::new(v.as_str()).unwrap(), IndexType::Range, None);
        let mut info = IndexInfo {
            label: label.clone(),
            pending,
            progress,
            total: 6,
            fields: HashMap::from([(v.clone(), vec![Arc::new(field)])]),
            field_order: vec![v.clone()],
            language: None,
            stopwords: None,
            entity_type: String::from("NODE"),
        };
        g.add_native_build(EntityType::Node, &mut info);
        (info.pending, info.progress, info.total)
    };
    create_index_on(&mut g, &label, &v);
    assert!(g.indexer_prepare(&column, 4).is_some());
    assert_eq!(
        info(&g, 1, 2),
        (2, 2, 6),
        "RediSearch at 2, the column at 4"
    );
    assert_eq!(
        info(&g, 1, 5),
        (2, 4, 6),
        "RediSearch at 5, the column at 4"
    );
    assert_eq!(info(&g, 0, 1), (1, 4, 6), "RediSearch done");
}

// --- Vector indexes ---

/// A `Building` vector index counts in its label's build, beside a Range column. The label shows
/// what the build that is furthest behind has read.
#[test]
fn a_building_vector_index_counts_in_its_labels_build() {
    let v = ArcStr::from("v");
    let (mut g, label, _) = people_with(&v, &(0..6).collect::<Vec<_>>());
    let key = (label.clone(), v.clone());
    let options = VectorIndexOptions::default();
    g.falkordb_index
        .create_vector_index(EntityType::Node, key.clone(), &options, true);
    create_index_on(&mut g, &label, &v);
    let vector = IndexId::Vector(EntityType::Node, key.clone());
    let column = IndexId::Column(EntityType::Node, key);
    let field = |ty| Arc::new(Field::new(CString::default(), ty, None));
    let both = vec![field(IndexType::Range), field(IndexType::Vector)];
    let shown = |g: &Graph| {
        let mut info = IndexInfo {
            label: label.clone(),
            pending: 0,
            progress: 0,
            total: 0,
            fields: HashMap::from([(v.clone(), both.clone())]),
            field_order: vec![v.clone()],
            language: None,
            stopwords: None,
            entity_type: String::from("NODE"),
        };
        g.add_native_build(EntityType::Node, &mut info);
        (info.pending, info.progress, info.total)
    };
    for (id, budget, expected) in [
        (&column, 4, (2, 0, 6)),
        (&vector, 3, (2, 3, 6)),
        (&column, 4, (1, 3, 6)),
        (&vector, 3, (0, 0, 0)),
    ] {
        assert!(g.indexer_prepare(id, budget).is_some());
        assert_eq!(shown(&g), expected, "{id:?}");
    }
}

/// `count` nodes and `count` relationships, each with a vector of 4 floats, but every tenth, which
/// has an integer, under a `Building` vector index on each: the two indexes, with the ids each
/// must hold once built. With this few links and candidates, the rounds alone leave ids that no
/// link leads to.
fn vectors_building(count: u64) -> (Arc<TestHost>, [(IndexId, RoaringTreemap); 2]) {
    let attr = ArcStr::from("embedding");
    let (mut g, person, nodes) = people_with(&attr, &vec![0; count as usize]);
    let knows = ArcStr::from("KNOWS");
    let edges = add_edges(&mut g, &knows, &attr, &nodes, &nodes, 0);
    let mut random = StdRng::seed_from_u64(1);
    let options = VectorIndexOptions {
        dimension: 4,
        m: Some(2),
        ef_construction: Some(8),
        ..VectorIndexOptions::default()
    };
    let indexes = [
        (EntityType::Node, person, nodes),
        (EntityType::Relationship, knows, edges),
    ];
    let indexes = indexes.map(|(entity, label, ids)| {
        let with_vector = ids.into_iter().filter(|id| id % 10 != 0);
        let held: RoaringTreemap = with_vector.collect();
        for id in &held {
            let floats: [f32; 4] = random.random();
            let vector = Value::VecF32(SharedVector::new(&floats));
            match entity {
                EntityType::Node => set_attr(&mut g, id, &attr, vector),
                EntityType::Relationship => set_edge_attr(&mut g, id, &attr, vector),
            }
        }
        let key = (label, attr.clone());
        g.falkordb_index
            .create_vector_index(entity, key.clone(), &options, true);
        (IndexId::Vector(entity, key), held)
    });
    (TestHost::new(MvccGraph::from_graph(g)), indexes)
}

/// Start `builder`, and in it a job for each vector index `host`'s published version holds
/// `Building`.
fn start_vector_builds(
    builder: &Arc<Builder>,
    host: &TestHost,
    threads: usize,
) {
    builder.start(threads);
    BuildJob::start_all(builder, &host.mvcc, None, &host.mvcc.read());
}

/// A job holds its builder until its last task ends.
fn wait_for_jobs(builder: &Arc<Builder>) {
    wait_until("the jobs to end", || Arc::strong_count(builder) == 1);
}

/// Vector index `id` in `g`: whether it is `Building`, and its version.
fn vector_index<'graph>(
    g: &'graph Graph,
    id: &IndexId,
) -> Option<(bool, &'graph VectorIndexVersion)> {
    let IndexId::Vector(entity, key) = id else {
        return None;
    };
    let entry = VectorIndexVersion::entry(&g.falkordb_index, &(*entity, key.clone()))?;
    Some((entry.is_building(), &entry.index))
}

/// The ids that links lead to from main's entry point, itself included.
fn reached(main: &VectorSearchGraph) -> RoaringTreemap {
    let mut left: Vec<u64> = main.entry_point().into_iter().collect();
    let mut reached = RoaringTreemap::new();
    while let Some(id) = left.pop() {
        if reached.insert(id) {
            left.extend(main.links(id).expect("a record").iter());
        }
    }
    reached
}

/// Constraint 18, L1 and L5: a vector index builds in batches, on nodes and on relationships. Once
/// built it holds exactly the entities with a vector, a search can reach each of them, and it is
/// the same on one thread and on four. The graph's data version stays.
#[test]
fn a_vector_index_builds_in_batches_the_same_on_any_number_of_threads() {
    // Once main holds 850 vectors, a full batch's round is more than one task.
    let (host, indexes) = vectors_building(2_400);
    let start = host.mvcc.read();
    let built = [1, 4].map(|threads| {
        let host = TestHost::new(MvccGraph::from_graph(start.new_build_version()));
        let builder = builder_on(&host, Sizing::fixed(1_000));
        start_vector_builds(&builder, &host, threads);
        wait_for_jobs(&builder);
        assert!(builder.helpers.load(Ordering::Relaxed) > 0);
        assert!(host.warnings.lock().is_empty());
        host.mvcc.read()
    });
    for (id, held) in &indexes {
        let mains = built.each_ref().map(|g| {
            let (building, index) = vector_index(g, id).unwrap();
            assert!(!building);
            assert_eq!(g.version, start.version, "a build changes no data");
            assert_eq!(index.held_ids(), *held);
            let main = &index.main;
            assert_eq!(reached(main), *held);
            let links = |id| main.links(id).map(|links| links.iter().collect::<Vec<_>>());
            let lists: Vec<_> = held.iter().map(links).collect();
            (main.entry_point(), lists)
        });
        assert_eq!(mains[0], mains[1], "{id:?}");
    }
}

/// Constraint 11: writers write while a vector index builds, each into a newer graph, before a
/// batch reads their entities, while it reads, and after. Once built, the index holds exactly the
/// entities with a vector, and main has nothing for those written before their batch read them.
#[cfg(feature = "vector-index")]
#[test]
fn a_vector_build_and_the_writers_beside_it_keep_out_of_each_others_way() {
    let attr = ArcStr::from("embedding");
    let (host, indexes) = vectors_building(250);
    for (id, mut held) in indexes {
        let IndexId::Vector(entity, _) = id else {
            unreachable!()
        };
        // A writer that drops the vectors of `dropped`, and gives those of `set` a new one.
        let (attr, embedding) = (attr.clone(), attr.clone());
        let write = move |g: &mut Graph, dropped: &[u64], set: &[u64]| {
            let new = Value::VecF32(SharedVector::new(&[0.5; 4]));
            for (ids, value) in [(dropped, &Value::Null), (set, &new)] {
                for &id in ids {
                    match entity {
                        EntityType::Node => set_attr(g, id, &attr, value.clone()),
                        EntityType::Relationship => set_edge_attr(g, id, &attr, value.clone()),
                    }
                }
            }
        };
        let builder = builder_on(&host, Sizing::fixed(100));
        let generation = generation_of(&host, &id);
        let graph = Arc::downgrade(&host.mvcc);
        let mut job = BuildJob::new(Arc::clone(&builder), graph, id.clone(), generation);
        assert_eq!(job.step(), Step::More);
        // Main loses most of its records, and its entry point: the next batches link around them.
        let read = host.mvcc.read();
        let main = &vector_index(&read, &id).unwrap().1.main;
        let entry_point = main.entry_point().unwrap();
        let (kept, mut dropped): (Vec<u64>, Vec<u64>) = main
            .record_ids()
            .partition(|&id| id % 3 == 0 && id != entry_point);
        // These are not read yet. 110 had no vector.
        dropped.push(201);
        let set = [kept[0], 110, 202];
        host.write(|g| write(g, &dropped, &set));
        let (writer, late) = (Arc::downgrade(&host), write.clone());
        let (drop_late, set_late) = ([kept[1], 101, 203], [kept[2], 120, 204]);
        *builder.while_reading.lock() = Some(Box::new(move |_| {
            let host = writer.upgrade().unwrap();
            host.write(|g| late(g, &drop_late, &set_late));
        }));
        assert_eq!(job.step(), Step::More);
        // The last batch is too small for its rounds to choose an entry point.
        let read = host.mvcc.read();
        let main = &vector_index(&read, &id).unwrap().1.main;
        let entry_point = main.entry_point().unwrap();
        let mut others = [kept[3], 102, kept[4], 103, 104].to_vec();
        others.retain(|&id| id != entry_point);
        let drop_last = [entry_point, others[0], others[1]];
        host.write(|g| write(g, &drop_last, &others[2..4]));
        assert_eq!(job.step(), Step::Done);
        assert_eq!(*host.warnings.lock(), [] as [String; 0]);

        for dropped in [&dropped[..], &drop_late, &drop_last] {
            held -= dropped.iter().copied().collect::<RoaringTreemap>();
        }
        held |= RoaringTreemap::from([110, 120]);
        let g = host.mvcc.read();
        let (building, index) = vector_index(&g, &id).unwrap();
        assert!(!building);
        assert_eq!(index.held_ids(), held, "{id:?}");
        let main = &index.main;
        for id in [dropped[0], kept[0], kept[1], 101] {
            assert!(main.entry(id).is_some(), "{id}");
        }
        for id in [201, 110, 202, 203, 204, 120] {
            assert!(main.entry(id).is_none(), "{id}");
        }
        // What only main has is reached, from the live record closest to their mean.
        let newer: Vec<_> = index.graphs_not_in_main().collect();
        let live = main.record_ids();
        let live: RoaringTreemap = live
            .filter(|&id| newer.iter().all(|graph| graph.entry(id).is_none()))
            .collect();
        assert!((live.clone() - reached(main)).is_empty(), "{id:?}");
        let vector = |id| match entity {
            EntityType::Node => g.get_node_attribute(NodeId::from(id), &embedding),
            EntityType::Relationship => {
                g.get_relationship_attribute(RelationshipId::from(id), &embedding)
            }
        };
        let vectors: Vec<(u64, Vec<f32>)> = live
            .iter()
            .map(|id| match vector(id) {
                Some(Value::VecF32(vector)) => (id, vector.to_vec()),
                other => panic!("{id}: {other:?}"),
            })
            .collect();
        let mean = [0, 1, 2, 3].map(|at| {
            let sum: f32 = vectors.iter().map(|(_, vector)| vector[at]).sum();
            sum / vectors.len() as f32
        });
        let distance = |vector: &[f32]| -> f32 {
            let squares = vector.iter().zip(mean).map(|(x, mean)| (x - mean).powi(2));
            squares.sum()
        };
        let closest = vectors
            .iter()
            .min_by(|(_, a), (_, b)| distance(a).total_cmp(&distance(b)));
        assert_eq!(main.entry_point(), closest.map(|&(id, _)| id), "{id:?}");
    }
}

/// Constraints 11 and 13: a batch whose index was dropped, or dropped and created again, publishes
/// nothing, whether that happens in the middle of its rounds or as it is about to publish. In the
/// middle, no other round starts.
#[test]
fn a_vector_batch_nobody_wants_publishes_nothing() {
    for (create_again, at_publish) in [(false, false), (false, true), (true, false), (true, true)] {
        let (host, [(id, _), (other, _)]) = vectors_building(600);
        let IndexId::Vector(entity, key) = id.clone() else {
            unreachable!()
        };
        let builder = builder_on(&host, Sizing::fixed(1_000));
        let generation = generation_of(&host, &id);
        let graph = Arc::downgrade(&host.mvcc);
        let mut job = BuildJob::new(Arc::clone(&builder), graph, id.clone(), generation);
        let change = move |mvcc: &Arc<MvccGraph>| {
            commit_write(mvcc, |g| {
                let (label, attributes) = (&key.0, std::slice::from_ref(&key.1));
                let index = &mut g.falkordb_index;
                index.drop_index(&IndexType::Vector, entity, label, attributes);
                if create_again {
                    let options = VectorIndexOptions::default();
                    index.create_vector_index(entity, key.clone(), &options, true);
                }
            });
        };
        let rounds = Arc::new(AtomicUsize::new(0));
        if at_publish {
            host.before_publish(change);
        } else {
            let (rounds, changed) = (Arc::clone(&rounds), Arc::downgrade(&host));
            *builder.before_wanted.lock() = Some(Arc::new(move || {
                if rounds.fetch_add(1, Ordering::SeqCst) == 20 {
                    let host = changed.upgrade().unwrap();
                    let _global = host.local.lock();
                    change(&host.mvcc);
                }
            }));
        }
        let case = format!("created again: {create_again}, at publish: {at_publish}");
        // The step looks at the published version again only if it published or was refused.
        assert_eq!(job.step(), Step::Cancelled, "{case}");

        let g = host.mvcc.read();
        let index = vector_index(&g, &id);
        assert_eq!(index.is_some(), create_again, "{case}");
        if let Some((building, index)) = index {
            assert!(building && index.held_ids().is_empty(), "{case}");
            assert_ne!(generation_of(&host, &id), generation, "{case}");
        }
        assert!(vector_index(&g, &other).unwrap().0, "{case}");
        assert!(host.warnings.lock().is_empty(), "{case}");
        // The round that made the change is the last.
        let expected = if at_publish { 0 } else { 21 };
        assert_eq!(rounds.load(Ordering::SeqCst), expected, "{case}");
    }
}

/// A batch stops at its next round once its graph was deleted, or its builder was stopped.
#[test]
fn a_vector_batch_of_a_deleted_graph_or_a_stopped_builder_stops() {
    let (host, [(id, _), _]) = vectors_building(600);
    for stop in [false, true] {
        let mvcc = MvccGraph::from_graph(host.mvcc.read().new_build_version());
        let generation = generation_of(&host, &id);
        let builder = builder_on(&host, Sizing::fixed(1_000));
        let graph = Arc::downgrade(&mvcc);
        let mut job = BuildJob::new(Arc::clone(&builder), graph, id.clone(), generation);
        let (graph, rounds) = (parking_lot::Mutex::new(Some(mvcc)), AtomicUsize::new(0));
        let rounds = Arc::new((graph, rounds));
        let (asked, stopped) = (Arc::clone(&rounds), Arc::downgrade(&builder));
        *builder.before_wanted.lock() = Some(Arc::new(move || {
            if asked.1.fetch_add(1, Ordering::SeqCst) != 20 {
            } else if stop {
                stopped.upgrade().unwrap().stop_within(Duration::ZERO);
            } else {
                drop(asked.0.lock().take());
            }
        }));
        assert_eq!(job.step(), Step::Cancelled, "stopped: {stop}");
        assert_eq!(rounds.1.load(Ordering::SeqCst), 21, "stopped: {stop}");
    }
}

/// A vector index's batch that meets another index's keeps it: only its own index goes into the
/// version published meanwhile.
#[test]
fn batches_of_two_vector_indexes_keep_each_other() {
    let (host, [(first, _), (second, _)]) = vectors_building(300);
    let builder = builder_on(&host, Sizing::fixed(100));
    let (graph, generation) = (Arc::downgrade(&host.mvcc), generation_of(&host, &first));
    let mut job = BuildJob::new(Arc::clone(&builder), graph, first.clone(), generation);
    let mut other = job_on(&host, &second, Sizing::fixed(100));
    *builder.while_reading.lock() = Some(Box::new(move |_| {
        assert_eq!(other.step(), Step::More);
    }));
    assert_eq!(job.step(), Step::More);
    let g = host.mvcc.read();
    for id in [first, second] {
        assert_eq!(g.index_build_read(&id), Some(100), "{id:?}");
        let (_, index) = vector_index(&g, &id).unwrap();
        assert_eq!(index.held_ids().len(), 90, "{id:?}");
    }
}

/// A batch that cannot be made publishes nothing and says so once: the index stays `Building` with
/// what it had, and the warning names it, with why and what to do. Here main has too little room
/// for the links of the index's M.
#[test]
fn a_vector_batch_that_cannot_be_made_ends_the_build() {
    let (host, [_, (id, _)]) = vectors_building(100);
    let IndexId::Vector(entity, key) = id.clone() else {
        unreachable!()
    };
    host.write(|g| {
        let entry = VectorIndexVersion::entry_mut(&mut g.falkordb_index, &(entity, key));
        entry.unwrap().index.main = Arc::new(VectorSearchGraph::new(1));
    });
    let before = host.mvcc.read();
    assert_eq!(
        job_on(&host, &id, Sizing::fixed(1_000)).step(),
        Step::Failed
    );
    assert!(Arc::ptr_eq(&before, &host.mvcc.read()));
    let warnings = host.warnings.lock();
    assert_eq!(warnings.len(), 1, "{warnings:?}");
    for part in [
        "KNOWS",
        "embedding",
        "links are too many for id",
        "Drop it and create it again",
    ] {
        assert!(warnings[0].contains(part), "{warnings:?}");
    }
}

/// A writer that forked before a build ended takes the write lock and commits after it: the index
/// stays built.
#[test]
fn a_writer_from_before_a_vector_build_ended_keeps_the_built_index() -> TestResult {
    let (host, indexes) = vectors_building(100);
    let mut fork = host.mvcc.fork();
    let builder = builder_on(&host, Sizing::fixed(1));
    start_vector_builds(&builder, &host, 1);
    wait_for_jobs(&builder);
    set_attr(&mut fork, 1, &ArcStr::from("age"), Value::Int(1));
    escalate(&host.mvcc, &mut fork)?;
    host.mvcc.commit(fork)?;
    let g = host.mvcc.read();
    for (id, held) in &indexes {
        let (building, index) = vector_index(&g, id).unwrap();
        assert!(!building, "{id:?}");
        assert_eq!(index.held_ids(), *held);
    }
    Ok(())
}

/// Under the feature a vector index takes a Range index's route, on nodes and on relationships, for
/// CREATE and for a load: the `Indexer` has its definition, the native index is `Building` with
/// entities and built without, and RediSearch has nothing, so a graph with no other index still
/// lets writes run beside the readers.
#[cfg(feature = "vector-index")]
#[test]
fn vector_ddl_takes_the_range_route() {
    let v = ArcStr::from("v");
    let (mut g, person, ids) = people_with(&v, &[0, 1, 2]);
    let knows = ArcStr::from("KNOWS");
    add_edges(&mut g, &knows, &v, &ids[..1], &ids[1..2], 0);
    let attributes = vec![ArcStr::from("embedding"), ArcStr::from("picture")];
    let vector = IndexType::Vector;
    for (entity, label, entities) in [
        (EntityType::Node, &person, 3),
        (EntityType::Relationship, &knows, 1),
        (EntityType::Node, &ArcStr::from("New"), 0),
        (EntityType::Relationship, &ArcStr::from("NEW"), 0),
    ] {
        let names = [0, 1].map(|at: usize| (entity, (label.clone(), attributes[at].clone())));
        let index = |g: &Graph, at: usize| {
            let entry = VectorIndexVersion::entry(&g.falkordb_index, &names[at])?;
            Some((entry.is_building(), entry.index.options().m))
        };
        let first = IndexId::Vector(entity, names[0].1.clone());
        let mut generations = Vec::new();
        let creates = [Graph::create_index, Graph::create_index_sync];
        // `create_index` leaves one more build to wait for: the `Indexer`'s, which has nothing to do.
        for (create, indexer_builds) in creates.into_iter().zip([1, 0]) {
            let mut create = |m| {
                let options = IndexOptions::Vector(VectorIndexOptions {
                    dimension: 4,
                    m: Some(m),
                    ..VectorIndexOptions::default()
                });
                create(&mut g, &vector, &entity, label, &attributes, Some(options))
            };
            let refused = "failed to configure vector field 'vector:embedding'";
            assert_eq!(create(1), Err(refused.to_owned()));
            create(8).unwrap();
            let refused = "Attribute 'embedding' is already indexed";
            assert_eq!(create(8), Err(refused.to_owned()));

            generations.push(g.index_generation(&first).unwrap().0);
            let building = entities > 0;
            assert_eq!([0, 1].map(|at| index(&g, at)), [Some((building, 8)); 2]);
            let builds = indexer_builds + 2 * i32::from(building);
            let infos = g.index_info();
            assert_eq!((infos.len(), infos[0].pending), (1, builds), "{label}");
            assert!(!g.has_redisearch_indexes());

            let mut drop = || g.drop_index(&vector, &entity, label, &attributes);
            assert_eq!(drop(), Ok(2));
            let refused =
                format!("Unable to drop index on :{label}(embedding, picture): no such index.");
            assert_eq!(drop(), Err(refused));
            assert_eq!([0, 1].map(|at| index(&g, at)), [None; 2]);
        }
        assert!(generations[0] < generations[1], "another index");
    }
}

/// What each write path stages for the graph's vector indexes, on a graph with no other index.
///
/// Labels `:Person` and `:City` and type `KNOWS` have a vector index on `v`; `:Other` and `LIKES`
/// have none. Each test makes its writes as `Pending::commit`, `GRAPH.BULK` or the replica does.
#[cfg(feature = "vector-index")]
mod staged_vectors {
    use super::*;
    use crate::graph::graph::{LabelId, TypeId};
    use crate::graph::shared_vector::SharedVector;
    use std::iter::once;

    const PERSON: u64 = 0;
    const CITY: u64 = 1;
    const OTHER: u64 = 2;
    const KNOWS: TypeId = TypeId(0);
    /// The attribute ids of `v` and `name`.
    const V: u16 = 0;
    const NAME: u16 = 1;

    type Attributes = Vec<(u16, Value)>;

    fn vector(elements: &[f32]) -> Value {
        Value::VecF32(SharedVector::new(elements))
    }

    fn name() -> Value {
        Value::String(ArcStr::from("Ann"))
    }

    fn only(
        id: u64,
        attributes: Attributes,
    ) -> FxHashMap<u64, Attributes> {
        once((id, attributes)).collect()
    }

    fn set_of(id: u64) -> RoaringTreemap {
        once(id).collect()
    }

    /// The entities `write` stages in one unit of work, as "label ids" for those put into the label's
    /// index and "label -ids" for those taken out, in order. Applying the unit leaves nothing staged.
    fn staged(
        g: &mut Graph,
        write: impl FnOnce(&mut Graph, &mut IndexDocs),
    ) -> String {
        let mut docs = IndexDocs::default();
        write(g, &mut docs);
        let mut indexes: Vec<String> = docs
            .native
            .vectors
            .iter()
            .flat_map(|((_, (label, _)), changed)| {
                [("", &changed.added), ("-", &changed.removed)]
                    .into_iter()
                    .filter(|(_, ids)| !ids.is_empty())
                    .map(move |(side, ids)| format!("{label} {side}{:?}", Vec::from_iter(ids)))
            })
            .collect();
        indexes.sort();
        g.apply_index_writes(&mut docs).unwrap();
        assert!(docs.native.is_empty(), "applied once");
        indexes.join(", ")
    }

    fn set(
        g: &mut Graph,
        id: u64,
        attributes: Attributes,
    ) -> String {
        staged(g, |g, docs| {
            g.set_nodes_attributes(&only(id, attributes), docs).unwrap();
        })
    }

    fn set_edge(
        g: &mut Graph,
        id: u64,
        attributes: Attributes,
    ) -> String {
        staged(g, |g, docs| {
            g.set_relationships_attributes(&only(id, attributes), docs)
                .unwrap();
        })
    }

    /// DELETE of a node without relationships.
    fn delete_node(
        g: &mut Graph,
        id: u64,
    ) -> String {
        staged(g, |g, docs| {
            g.delete_nodes(&set_of(id), docs).unwrap();
        })
    }

    /// CREATE one node per `(labels, attributes)`.
    fn create_nodes(
        g: &mut Graph,
        docs: &mut IndexDocs,
        nodes: &[(&[u64], Attributes)],
    ) {
        let ids = reserve_nodes(g, nodes.len());
        g.create_nodes(&ids.iter().copied().collect()).unwrap();
        let (mut rows, mut columns) = (Vec::new(), Vec::new());
        for (&id, (labels, _)) in ids.iter().zip(nodes) {
            rows.extend(labels.iter().map(|_| id));
            columns.extend_from_slice(labels);
        }
        g.set_nodes_labels_bulk(&rows, &columns, docs, true);
        let created = || ids.iter().copied().zip(nodes);
        let labels = created().map(|(id, node)| (id, node.0.to_vec())).collect();
        let attributes = created().map(|(id, node)| (id, node.1.clone())).collect();
        g.import_node_attrs(&attributes, &labels, docs);
    }

    /// Edges of `ty` from node 0 to node 1, without attributes.
    fn new_edges(
        g: &mut Graph,
        ty: &str,
        count: usize,
    ) -> Vec<u64> {
        g.begin_query_ids();
        let held = RoaringTreemap::new();
        let ids = g.relationship_id_space().reserve(count, &held).unwrap();
        let ends = |node: u64| vec![node; count];
        g.create_relationships_bulk(&ArcStr::from(ty), &ends(0), &ends(1), &ids)
            .unwrap();
        ids
    }

    /// The nodes `0 (:Person)`, `1 (:Person:City)` and `2 (:Other)`, each with a vector and a name,
    /// and `3 (:Person)` with a name only; the edges `0 KNOWS` and `2 LIKES`, each with a vector,
    /// and `1 KNOWS` without one. With what creating them staged.
    fn graph() -> (Graph, String) {
        ensure_graphblas();
        let mut g = Graph::new(64, 64, 10, 1, "t");
        let labels = ["Person", "City", "Other"].map(|label| g.get_label_id_mut(label).0 as u64);
        assert_eq!(labels, [PERSON, CITY, OTHER]);
        assert_eq!(["KNOWS", "LIKES"].map(|ty| g.get_type_id_mut(ty).0), [0, 1]);
        let attributes = ["v", "name"].map(|a| g.get_or_create_node_attr_id(&ArcStr::from(a)));
        assert_eq!(attributes, [V, NAME]);
        for (entity, label) in [
            (EntityType::Node, "Person"),
            (EntityType::Node, "City"),
            (EntityType::Relationship, "KNOWS"),
        ] {
            let key = (ArcStr::from(label), ArcStr::from("v"));
            let options = VectorIndexOptions::default();
            g.falkordb_index
                .create_vector_index(entity, key, &options, false);
        }
        let created = staged(&mut g, |g, docs| {
            let both = |x| vec![(V, vector(&[x, 0.0])), (NAME, name())];
            create_nodes(
                g,
                docs,
                &[
                    (&[PERSON], both(0.0)),
                    (&[PERSON, CITY], both(1.0)),
                    (&[OTHER], both(2.0)),
                    (&[PERSON], vec![(NAME, name())]),
                ],
            );
            assert_eq!(new_edges(g, "KNOWS", 2), [0, 1]);
            assert_eq!(new_edges(g, "LIKES", 1), [2]);
            let attributes = [0, 2].map(|id| (id, both(id as f32)));
            g.import_relationship_attrs(&attributes.into_iter().collect(), docs);
        });
        (g, created)
    }

    #[test]
    fn create() {
        let (_, created) = graph();
        assert_eq!(created, "City [1], KNOWS [0], Person [0, 1]");
    }

    /// Every way a SET changes a vector: over none, over another vector or value, and by another
    /// value. The dimension is not checked here: applying the change does.
    #[test]
    fn set_vector() {
        let (mut g, _) = graph();
        let (a, b) = (vector(&[5.0, 6.0]), vector(&[5.0, 6.0, 7.0]));
        let nan = vector(&[f32::NAN]);
        for (value, side) in [(a, ""), (b, ""), (Value::Int(1), "-"), (nan, "")] {
            let person = format!("Person {side}[3]");
            assert_eq!(set(&mut g, 3, vec![(V, value.clone())]), person);
            let both = format!("City {side}[1], Person {side}[1]");
            assert_eq!(set(&mut g, 1, vec![(V, value.clone())]), both);
            assert_eq!(set(&mut g, 2, vec![(V, value.clone())]), "");
            let knows = format!("KNOWS {side}[1]");
            assert_eq!(set_edge(&mut g, 1, vec![(V, value.clone())]), knows);
            assert_eq!(set_edge(&mut g, 2, vec![(V, value)]), "");
        }
        assert_eq!(set(&mut g, 0, vec![(NAME, vector(&[1.0]))]), "");
        set(&mut g, 0, vec![(V, Value::Int(1))]);
        assert_eq!(set(&mut g, 0, vec![(V, name())]), "", "neither is a vector");
    }

    /// Constraint 10: a SET of the vector the entity has in the write, bit for bit, stages nothing.
    #[test]
    fn set_unchanged_vector() {
        let (mut g, _) = graph();
        let elements = [0.0, 1.5, f32::NAN, f32::INFINITY];
        set(&mut g, 0, vec![(V, vector(&elements))]);
        set_edge(&mut g, 0, vec![(V, vector(&elements))]);
        assert_eq!(set(&mut g, 0, vec![(V, vector(&elements))]), "");
        assert_eq!(set_edge(&mut g, 0, vec![(V, vector(&elements))]), "");
        // -0.0 equals 0.0, but its bits differ.
        let negative = [-0.0, 1.5, f32::NAN, f32::INFINITY];
        assert_eq!(set(&mut g, 0, vec![(V, vector(&negative))]), "Person [0]");
        let edge = set_edge(&mut g, 0, vec![(V, vector(&negative))]);
        assert_eq!(edge, "KNOWS [0]");
        // A longer or a shorter vector with the same first elements is another vector.
        assert_eq!(set(&mut g, 0, vec![(V, vector(&[-0.0]))]), "Person [0]");
        assert_eq!(set(&mut g, 0, vec![(V, vector(&negative))]), "Person [0]");
    }

    /// `SET n.v = w`, then `SET n.v = v` with the vector n had before the query, in a later commit
    /// of it: the second SET changes the write's own value, so it stages n too.
    #[test]
    fn set_back_in_a_later_commit() {
        let (mut g, _) = graph();
        assert_eq!(set(&mut g, 0, vec![(V, vector(&[9.0, 9.0]))]), "Person [0]");
        assert_eq!(set(&mut g, 0, vec![(V, vector(&[0.0, 0.0]))]), "Person [0]");
    }

    #[test]
    fn set_label() {
        let (mut g, _) = graph();
        let mut label = |id| {
            staged(&mut g, |g, docs| {
                g.set_nodes_labels_bulk(&[id], &[CITY], docs, false);
            })
        };
        assert_eq!(label(0), "City [0]", "not :Person, which node 0 had");
        assert_eq!(label(0), "", "which it has now");
        assert_eq!(label(3), "", "no vector");
        // Constraint 10: `SET n:City, n.v = v` with the vector n has.
        let unchanged = staged(&mut g, |g, docs| {
            g.set_nodes_labels_bulk(&[2], &[CITY], docs, false);
            let v = vec![(V, vector(&[2.0, 0.0]))];
            g.set_nodes_attributes(&only(2, v), docs).unwrap();
        });
        assert_eq!(unchanged, "City [2]");
    }

    #[test]
    fn remove_label() {
        let (mut g, _) = graph();
        let mut remove = |id, label| {
            staged(&mut g, |g, docs| {
                g.remove_nodes_labels(&[id], &[label], docs);
            })
        };
        assert_eq!(remove(1, CITY), "City -[1]");
        assert_eq!(remove(2, OTHER), "");
        // It has no vector. On a replica it may have lost it before its label: see `replica`.
        assert_eq!(remove(3, PERSON), "Person -[3]");
    }

    /// REMOVE n.v, which sets it to null.
    #[test]
    fn remove_attribute() {
        let (mut g, _) = graph();
        let null = || vec![(V, Value::Null)];
        assert_eq!(set(&mut g, 1, null()), "City -[1], Person -[1]");
        assert_eq!(set(&mut g, 1, null()), "", "it is gone already");
        assert_eq!(set_edge(&mut g, 0, null()), "KNOWS -[0]");
        assert_eq!(set(&mut g, 0, vec![(NAME, Value::Null)]), "");
    }

    /// SET n = {...}: the attributes the map leaves out are set to null.
    #[test]
    fn replace_attributes() {
        let (mut g, _) = graph();
        let v = vector(&[0.0, 0.0]);
        assert_eq!(set(&mut g, 0, vec![(V, v), (NAME, Value::Null)]), "");
        let without = vec![(V, Value::Null), (NAME, name())];
        assert_eq!(set(&mut g, 0, without), "Person -[0]");
    }

    #[test]
    fn delete() {
        let (mut g, _) = graph();
        assert_eq!([2, 3].map(|id| delete_node(&mut g, id)), ["", ""]);
        let mut edge = |id| {
            staged(&mut g, |g, docs| {
                g.delete_relationships(&set_of(id), docs).unwrap();
            })
        };
        assert_eq!([0, 1, 2].map(&mut edge), ["KNOWS -[0]", "", ""]);
        assert_eq!(delete_node(&mut g, 1), "City -[1], Person -[1]");
    }

    /// DETACH DELETE of node 0 deletes its relationships, which the query does not name.
    #[test]
    fn detach_delete() {
        let (mut g, _) = graph();
        let deleted = staged(&mut g, |g, docs| {
            g.delete_nodes(&set_of(0), docs).unwrap();
            let named = RoaringTreemap::new();
            g.delete_implicit_edges(&set_of(0), &named, docs).unwrap();
        });
        assert_eq!(deleted, "KNOWS -[0], Person -[0]");
    }

    /// A CREATE that reuses a deleted id stages it, even with the vector the id had.
    #[test]
    fn create_with_a_reused_id() {
        let (mut g, _) = graph();
        let v = || vec![(V, vector(&[0.0, 0.0]))];
        let deleted = staged(&mut g, |g, docs| {
            g.delete_implicit_edges(&set_of(0), &RoaringTreemap::new(), docs)
                .unwrap();
            g.delete_nodes(&set_of(0), docs).unwrap();
        });
        assert_eq!(deleted, "KNOWS -[0], Person -[0]");
        let created = staged(&mut g, |g, docs| create_nodes(g, docs, &[(&[PERSON], v())]));
        assert_eq!(created, "Person [0]");
        let created = staged(&mut g, |g, docs| {
            assert_eq!(new_edges(g, "KNOWS", 1), [0]);
            g.import_relationship_attrs(&only(0, v()), docs);
        });
        assert_eq!(created, "KNOWS [0]");
    }

    #[test]
    fn bulk_insert() {
        let (mut g, _) = graph();
        let rows = |ids: &[u64]| -> Vec<(u64, Attributes)> {
            let v = |id| vec![(V, vector(&[id as f32]))];
            ids.iter()
                .map(|&id| (id, v(id)))
                .chain([(9, vec![(NAME, name())])])
                .collect()
        };
        let mut nodes = |labels: &[u64]| {
            let labels: Vec<LabelId> = labels.iter().map(|&id| LabelId(id as usize)).collect();
            staged(&mut g, |g, docs| {
                g.import_node_attrs_resolved(&mut rows(&[7, 8]), &labels, docs);
            })
        };
        assert_eq!(nodes(&[PERSON, CITY]), "City [7, 8], Person [7, 8]");
        assert_eq!(nodes(&[OTHER]), "");
        let mut edges = |ty| {
            staged(&mut g, |g, docs| {
                g.import_relationship_attrs_resolved(&mut rows(&[7, 8]), ty, docs);
            })
        };
        assert_eq!([KNOWS, TypeId(1)].map(&mut edges), ["KNOWS [7, 8]", ""]);
    }

    /// The effects a replica applies, by the calls `effects::v3::apply` makes for each record.
    /// Every DELETE and REMOVE makes the calls tested above.
    #[test]
    fn replica() {
        let (mut g, _) = graph();
        let mut rows = |id, labels: &[u64], v: Value| {
            staged(&mut g, |g, docs| {
                g.set_nodes_attributes_rows_of_labels(
                    &[id],
                    labels,
                    &[V, NAME],
                    &[v, name()],
                    docs,
                )
                .unwrap();
            })
        };
        // UPDATE_NODE.
        let (same, other) = (|| vector(&[1.0, 0.0]), || vector(&[-1.0, 0.0]));
        assert_eq!(rows(1, &[PERSON, CITY], same()), "");
        assert_eq!(rows(1, &[PERSON, CITY], other()), "City [1], Person [1]");
        assert_eq!(
            rows(1, &[PERSON, CITY], Value::Null),
            "City -[1], Person -[1]"
        );
        assert_eq!(rows(2, &[OTHER], other()), "");
        // UPDATE_NODE with the labels the node keeps, then REMOVE_LABELS, for REMOVE n:City, n.v.
        assert_eq!(rows(1, &[PERSON, CITY], same()), "City [1], Person [1]");
        let both = |g: &mut Graph, docs: &mut IndexDocs| {
            let null = [Value::Null];
            g.set_nodes_attributes_rows_of_labels(&[1], &[PERSON], &[V], &null, docs)
                .unwrap();
            g.remove_nodes_labels(&[1], &[CITY], docs);
        };
        assert_eq!(staged(&mut g, both), "City -[1], Person -[1]");
        // SET_LABELS.
        let mut labels = |ids: &[u64]| {
            staged(&mut g, |g, docs| {
                g.set_node_labels_product(ids, &[CITY, OTHER], docs, false);
            })
        };
        assert_eq!(labels(&[0, 3]), "City [0]");
        // CREATE_NODE, over the id of a deleted node with the same vector.
        g.open_id_batches().unwrap();
        assert_eq!(delete_node(&mut g, 2), "");
        let created = staged(&mut g, |g, docs| {
            g.create_nodes(&set_of(2)).unwrap();
            g.set_node_labels_product(&[2], &[PERSON], docs, true);
            g.set_nodes_attributes_rows_of_labels(
                &[2],
                &[PERSON],
                &[V],
                &[vector(&[-1.0, 0.0])],
                docs,
            )
            .unwrap();
        });
        assert_eq!(created, "Person [2]");
        // UPDATE_EDGE.
        let mut edge = |id, ty, v: Value| {
            staged(&mut g, |g, docs| {
                g.set_relationships_attributes_of_type(ty, &only(id, vec![(V, v)]), docs)
                    .unwrap();
            })
        };
        assert_eq!(edge(0, KNOWS, vector(&[0.0, 0.0])), "");
        assert_eq!(edge(0, KNOWS, vector(&[-0.0, 0.0])), "KNOWS [0]");
        assert_eq!(edge(2, TypeId(1), vector(&[0.0, 0.0])), "");
        // CREATE_EDGE, over the id of a deleted edge with the same vector.
        let deleted = staged(&mut g, |g, docs| {
            g.delete_relationships(&set_of(0), docs).unwrap();
        });
        assert_eq!(deleted, "KNOWS -[0]");
        assert_eq!(new_edges(&mut g, "KNOWS", 1), [0]);
        let created = set_edge(&mut g, 0, vec![(V, vector(&[-0.0, 0.0]))]);
        assert_eq!(created, "KNOWS [0]");
    }
}

// --- KNN over the native vector index ---

/// A vector index's entity kind, label or relationship type, and attribute.
#[cfg(feature = "vector-index")]
type VectorName = (EntityType, IndexKey);

/// CREATE VECTOR INDEX on `name`: dimension 2, euclidean, M 8.
#[cfg(feature = "vector-index")]
fn create_vector_index_on(
    g: &mut Graph,
    name: &VectorName,
    ef_runtime: Option<usize>,
) {
    create_vector_index_with(g, name, 8, ef_runtime);
}

/// CREATE VECTOR INDEX on `name`: dimension 2, euclidean, M `m`.
#[cfg(feature = "vector-index")]
fn create_vector_index_with(
    g: &mut Graph,
    (entity, (label, attr)): &VectorName,
    m: usize,
    ef_runtime: Option<usize>,
) {
    let options = IndexOptions::Vector(VectorIndexOptions {
        dimension: 2,
        m: Some(m),
        ef_runtime,
        ..VectorIndexOptions::default()
    });
    let attrs = vec![attr.clone()];
    g.create_index(&IndexType::Vector, entity, label, &attrs, Some(options))
        .unwrap();
}

#[cfg(feature = "vector-index")]
fn drop_vector_index_on(
    g: &mut Graph,
    (entity, (label, attr)): &VectorName,
) {
    g.drop_index(
        &IndexType::Vector,
        entity,
        label,
        std::slice::from_ref(attr),
    )
    .unwrap();
}

/// One batch of the build of the index on `name`: at most `budget` of the entities left, all of them
/// and the build's end for [`usize::MAX`].
#[cfg(feature = "vector-index")]
fn build_vector_index(
    g: &mut Graph,
    (entity, key): &VectorName,
    budget: usize,
) {
    let batch = g.indexer_prepare(&IndexId::Vector(*entity, key.clone()), budget);
    assert!(batch.is_some(), "{key:?} was not building");
}

/// The nodes of `name`'s label, or the relationships of its type.
#[cfg(feature = "vector-index")]
fn entity_ids(
    g: &Graph,
    (entity, (label, _)): &VectorName,
) -> Vec<u64> {
    match entity {
        EntityType::Node => {
            let nodes = g.get_label_matrix(label).unwrap();
            nodes.iter(0, u64::MAX).map(|(id, _)| id).collect()
        }
        EntityType::Relationship => {
            let edges = g.get_relationship_matrix(label).unwrap();
            edges
                .iter(0, u64::MAX, false)
                .map(|(_, _, id)| id)
                .collect()
        }
    }
}

/// `db.idx.vector.queryNodes` or `queryRelationships`: the rows' ids and scores. Each
/// relationship's row must have the endpoints the type's matrix has for it.
#[cfg(feature = "vector-index")]
fn knn(
    g: &Graph,
    (entity, (label, attr)): &VectorName,
    query: &[f32],
    k: usize,
) -> Result<Vec<(u64, f64)>, String> {
    let query = SharedVector::new(query);
    Ok(match entity {
        EntityType::Node => {
            let rows = g.vector_query_nodes(label, attr, query, k)?;
            rows.map(|(id, score)| (id.0, score)).collect()
        }
        EntityType::Relationship => {
            let rows = g.vector_query_edges(label, attr, query, k)?;
            let edges = g.get_relationship_matrix(label);
            let edges: FxHashSet<_> = edges
                .into_iter()
                .flat_map(|edges| edges.iter(0, u64::MAX, false))
                .collect();
            rows.map(|(src, dst, id, score)| {
                assert!(edges.contains(&(src.0, dst.0, id.0)));
                (id.0, score)
            })
            .collect()
        }
    })
}

/// Every row of a KNN on `name`, by an exact search of `g`'s own entities and vectors.
#[cfg(feature = "vector-index")]
fn exact_knn(
    g: &Graph,
    name: &VectorName,
    query: &[f32],
) -> Vec<(u64, f64)> {
    let vector = |id| match name.0 {
        EntityType::Node => g.get_node_attribute(NodeId(id), &name.1.1),
        EntityType::Relationship => g.get_relationship_attribute(RelationshipId(id), &name.1.1),
    };
    let mut rows: Vec<(u64, f64)> = entity_ids(g, name)
        .into_iter()
        .filter_map(|id| match vector(id)? {
            Value::VecF32(vector) if vector.iter().all(|x| x.is_finite()) => {
                Some((id, vec_distance::euclidean(query, &vector)?))
            }
            _ => None,
        })
        .collect();
    rows.sort_by(|a, b| a.1.total_cmp(&b.1).then(a.0.cmp(&b.0)));
    rows
}

/// A point of a grid 20 wide, no two of them equal and many as far from a third, moved by `by`.
#[cfg(feature = "vector-index")]
fn grid_vector(
    at: usize,
    by: f32,
) -> Value {
    let [x, y] = [at % 20, at / 20].map(|x| x as f32 + by);
    Value::VecF32(SharedVector::new(&[x, y]))
}

/// `people` people and `knows` relationships of `:KNOWS`, one after another around the ring of the
/// people, all with a [`grid_vector`] as `embedding`; and the names of the two vector indexes there
/// can be on them.
#[cfg(feature = "vector-index")]
fn people_on_a_grid(
    people: usize,
    knows: usize,
) -> (Graph, Vec<u64>, [VectorName; 2]) {
    let attr = ArcStr::from("embedding");
    let ty = ArcStr::from("KNOWS");
    let (mut g, person, ids) = people_with(&ArcStr::from("age"), &vec![30; people]);
    let around =
        |from| -> Vec<u64> { ids.iter().copied().cycle().skip(from).take(knows).collect() };
    let edges = add_edges(&mut g, &ty, &attr, &around(0), &around(1), 0);
    for (at, &id) in ids.iter().enumerate() {
        set_attr(&mut g, id, &attr, grid_vector(at, 0.0));
    }
    for (at, &edge) in edges.iter().rev().enumerate() {
        set_edge_attr(&mut g, edge, &attr, grid_vector(at, 0.0));
    }
    let nodes = (EntityType::Node, (person, attr.clone()));
    let relationships = (EntityType::Relationship, (ty, attr));
    (g, ids, [nodes, relationships])
}

/// L2, L3 and Constraint 16 on a built index of one graph: min(k, n) rows, every one of them exact
/// search's when nothing limits the list, equal scores by id. `k` is limited by the number of the
/// index's own kind of entity, more than the other kind's or fewer.
#[cfg(feature = "vector-index")]
#[test]
fn a_knn_on_a_built_index_returns_exact_searchs_rows() {
    for counts in [[300, 120], [120, 300]] {
        let (mut g, _, names) = people_on_a_grid(counts[0], counts[1]);
        for (name, count) in names.iter().zip(counts) {
            for ef_runtime in [None, Some(300)] {
                create_vector_index_on(&mut g, name, ef_runtime);
                build_vector_index(&mut g, name, usize::MAX);
                for query in [[3.0, 4.0], [9.5, 7.5], [-20.0, 1.0]] {
                    let exact = exact_knn(&g, name, &query);
                    assert_eq!(exact.len(), count);
                    for k in [1, 7, 60, count - 1, count, count + 1, usize::MAX] {
                        let rows = knn(&g, name, &query, k).unwrap();
                        assert_eq!(rows.len(), k.min(count));
                        if k >= count || ef_runtime.is_some() {
                            assert_eq!(rows, exact[..k.min(count)], "k {k}");
                        }
                    }
                }
                drop_vector_index_on(&mut g, name);
            }
        }
    }
}

/// Constraint 13: no rows, and no error whatever the query vector, after DROP, nor on a label, a
/// type or an attribute that never had a vector index.
#[cfg(feature = "vector-index")]
#[test]
fn a_knn_without_an_index_has_no_rows() {
    let (mut g, _, names) = people_on_a_grid(20, 20);
    for name in &names {
        create_vector_index_on(&mut g, name, None);
        build_vector_index(&mut g, name, usize::MAX);
        let (entity, (label, attr)) = name.clone();
        let elsewhere = [
            (entity, (label.clone(), ArcStr::from("age"))),
            (entity, (label, ArcStr::from("nowhere"))),
            (entity, (ArcStr::from("Nobody"), attr)),
        ];
        assert_eq!(knn(&g, name, &[1.0, 1.0], 5).unwrap().len(), 5);
        drop_vector_index_on(&mut g, name);
        for name in elsewhere.iter().chain([name]) {
            for query in [&[1.0, 1.0][..], &[1.0], &[f32::NAN, 1.0]] {
                assert_eq!(knn(&g, name, query, 5), Ok(vec![]), "{name:?}");
            }
        }
    }
}

/// L2's order: "under construction" comes before the query vector's dimension, and that before its
/// elements. L5: only the index that builds is refused, not another on its label.
#[cfg(feature = "vector-index")]
#[test]
fn knn_checks_run_in_order_on_the_index_queried() {
    let (mut g, _, names) = people_on_a_grid(30, 30);
    for name in &names {
        let (entity, (label, _)) = name;
        create_vector_index_on(&mut g, name, None);
        let refused = format!("The vector index on '{label}' is under construction");
        // The second time, main has the vectors of a first batch.
        for _ in 0..2 {
            for query in [&[1.0, 1.0][..], &[1.0], &[f32::NAN, 1.0]] {
                assert_eq!(knn(&g, name, query, 3), Err(refused.clone()));
            }
            build_vector_index(&mut g, name, 10);
        }
        build_vector_index(&mut g, name, usize::MAX);

        let other = (*entity, (label.clone(), ArcStr::from("picture")));
        create_vector_index_on(&mut g, &other, None);
        assert_eq!(knn(&g, &other, &[1.0, 1.0], 3), Err(refused));
        assert_eq!(knn(&g, name, &[1.0, 1.0], 3).unwrap().len(), 3);
        let wrong_dimension = "Vector dimension mismatch, expected 2 but got 1";
        assert_eq!(knn(&g, name, &[f32::NAN], 3), Err(wrong_dimension.into()));
        let non_finite = "Query vector contains non-finite values";
        assert_eq!(knn(&g, name, &[1.0, f32::NAN], 3), Err(non_finite.into()));
    }
}

/// Constraint 2: a query reads the one version it was given, while a writer moves every vector,
/// drops the index, creates it again and publishes its build. Each version's rows are those of an
/// exact search of that version, however late they are asked for.
#[cfg(feature = "vector-index")]
#[test]
fn a_knn_reads_one_version_while_a_writer_publishes_others() {
    const QUERY: [f32; 2] = [4.0, 1.0];
    /// Says that the writer has ended, however it does.
    struct Written<'a>(&'a AtomicBool);
    impl Drop for Written<'_> {
        fn drop(&mut self) {
            self.0.store(true, Ordering::Release);
        }
    }
    let (g, ids, [name, _]) = people_on_a_grid(100, 0);
    let mvcc = MvccGraph::from_graph(g);
    // How often a reader got rows, no rows (no index), and "under construction".
    let seen = [const { AtomicUsize::new(0) }; 3];
    let seen_all = || seen.iter().all(|seen| seen.load(Ordering::Relaxed) >= 20);
    let written = AtomicBool::new(false);
    let deadline = Instant::now() + Duration::from_secs(60);
    thread::scope(|scope| {
        let readers = [(); 2].map(|()| {
            scope.spawn(|| {
                while !written.load(Ordering::Acquire) {
                    let version = mvcc.read();
                    let rows = knn(&version, &name, &QUERY, usize::MAX);
                    let index = VectorIndexVersion::entry(&version.falkordb_index, &name);
                    let (kind, expected) = match index.map(IndexEntry::is_building) {
                        Some(false) => (0, Ok(exact_knn(&version, &name, &QUERY))),
                        None => (1, Ok(vec![])),
                        Some(true) => {
                            let refused = "The vector index on 'Person' is under construction";
                            (2, Err(refused.to_owned()))
                        }
                    };
                    assert_eq!(rows, expected);
                    thread::yield_now();
                    assert_eq!(knn(&version, &name, &QUERY, usize::MAX), expected);
                    seen[kind].fetch_add(1, Ordering::Relaxed);
                }
            })
        });
        // Stops the readers also when the writer panics: the scope would wait for them forever.
        let _written = Written(&written);
        // A reader finishes early only by failing.
        let reading = || !readers.iter().any(thread::ScopedJoinHandle::is_finished);
        let mut moved = 0.0;
        while !seen_all() && reading() && Instant::now() < deadline {
            commit_write(&mvcc, |g| create_vector_index_on(g, &name, None));
            commit_write(&mvcc, |g| build_vector_index(g, &name, usize::MAX));
            for _ in 0..3 {
                moved += 1.0;
                commit_write(&mvcc, |g| {
                    for (at, &id) in ids.iter().enumerate() {
                        set_attr(g, id, &name.1.1, grid_vector(at, moved));
                    }
                });
            }
            commit_write(&mvcc, |g| drop_vector_index_on(g, &name));
        }
    });
    assert!(seen_all(), "the readers did not see every state: {seen:?}");
}

// --- Write queries and the native vector index ---

#[cfg(feature = "vector-index")]
mod vector_writes {
    use super::*;
    use crate::effects::payload::take_effects_buffer;
    use crate::effects::{EffectsPayload, ReplicationSink};
    use crate::index::falkordb::jobs::{IndexJob, JobError, JobTarget};
    use crate::index::falkordb::pending_writes::ChangedVectors;
    use crate::index::falkordb::vector::error::WriteError;
    use crate::index::falkordb::vector::fold::IDLE;
    use crate::index::falkordb::vector::folder::FoldJob;
    use crate::index::falkordb::vector::merger::MergeJob;
    use crate::index::falkordb::vector::search::tests::Version;
    use crate::index::falkordb::vector::search_graph::Links;
    use std::cell::RefCell;
    use std::collections::BTreeMap;
    use std::io;
    use std::mem;
    use std::ops::Range;

    /// What a write sends its replicas.
    #[derive(Default)]
    struct Sent(RefCell<Vec<u8>>);

    impl ReplicationSink for Sent {
        fn replicate(
            &self,
            _key: &[u8],
            payload: &[u8],
        ) {
            self.0.replace(payload.to_vec());
        }
    }

    /// Runs the write `query` on `fork`, up to its commit. Returns what its commit would send the
    /// replicas. `fork` is lost if the query fails.
    fn try_run(
        fork: &mut Graph,
        query: &str,
    ) -> Result<Vec<u8>, String> {
        let _ = init_functions();
        let plan = fork.get_plan(query).expect(query);
        let runtime = Runtime::new(
            mem::replace(fork, Graph::new(1, 1, 0, 1, "")),
            plan.parameters.clone(),
            Arc::clone(&plan.plan),
            false,
            String::new(),
            -1,
            false,
            None,
            0,
            None,
            &Escalation(Ok(())),
        );
        runtime.query()?;
        let refused = runtime.publish(|written| {
            *fork = written;
            Err(())
        });
        assert_eq!(refused, Err(()));
        let sent = Sent::default();
        if let Some(effects) = take_effects_buffer(&runtime) {
            effects.replicate(&sent, b"t");
        }
        Ok(sent.0.into_inner())
    }

    fn run(
        fork: &mut Graph,
        query: &str,
    ) {
        let _ = try_run(fork, query).expect(query);
    }

    /// Runs the write `query` on `mvcc` and commits it.
    fn write(
        mvcc: &Arc<MvccGraph>,
        query: &str,
    ) -> Arc<Graph> {
        commit_write(mvcc, |fork| run(fork, query));
        mvcc.read()
    }

    fn index<'g>(
        g: &'g Graph,
        name: &VectorName,
    ) -> &'g IndexEntry<VectorIndexVersion> {
        VectorIndexVersion::entry(&g.falkordb_index, name).expect("an index")
    }

    /// Everything the index on `name` reaches in `g`: each graph's records with their links, its
    /// tombstones and its entry point, newest graph first.
    fn contents(
        g: &Graph,
        name: &VectorName,
    ) -> Vec<String> {
        let graphs = index(g, name).index.searched_graphs();
        let contents = graphs.map(|graph| {
            let links = |id| Vec::from_iter(graph.links(id).into_iter().flat_map(Links::iter));
            let records = Vec::from_iter(graph.record_ids().map(|id| (id, links(id))));
            let tombstones = Vec::from_iter(graph.tombstone_ids());
            format!("{records:?} {tombstones:?} {:?}", graph.entry_point())
        });
        contents.collect()
    }

    /// L1 and L2: unless it builds, the index on `name` holds exactly the entities `g` has with its
    /// label or type and a valid vector, and a KNN returns each it can reach, with its score.
    fn assert_holds(
        g: &Graph,
        name: &VectorName,
        what: &str,
    ) {
        let IndexEntry { index, .. } = index(g, name);
        let query = vec![1.5; index.options().dimension as usize];
        match knn(g, name, &query, usize::MAX) {
            Ok(rows) => {
                let exact = exact_knn(g, name, &query);
                let held: RoaringTreemap = exact.iter().map(|row| row.0).collect();
                assert_eq!(index.held_ids(), held, "{what}");
                // Without Constraint 15's first case: ids that only two dead records in a row lead to.
                let graphs = index.searched_graphs().cloned().collect();
                let reachable = Version::new(graphs, BTreeMap::new()).reachable();
                let found = exact.into_iter().filter(|row| reachable.contains(&row.0));
                assert_eq!(rows, found.collect::<Vec<_>>(), "{what}");
            }
            Err(refused) => assert!(refused.contains("under construction"), "{refused}"),
        }
    }

    /// How many graphs a query searches, and how many entries they have besides main's.
    fn counts(
        g: &Graph,
        name: &VectorName,
    ) -> (usize, u64) {
        let index = &index(g, name).index;
        (index.graph_count(), index.entries_not_in_main())
    }

    /// Creates the index on `name` and builds it. Over no entity it is built from the start.
    fn create_built(
        g: &mut Graph,
        name: &VectorName,
    ) {
        create_vector_index_on(g, name, None);
        if index(g, name).is_building() {
            build_vector_index(g, name, usize::MAX);
        }
    }

    /// 60 [`people_on_a_grid`] and `knows` relationships, under an index on each, both built.
    fn built(knows: usize) -> (Arc<MvccGraph>, [VectorName; 2]) {
        let (mut g, _, names) = people_on_a_grid(60, knows);
        for name in &names {
            create_built(&mut g, name);
        }
        (MvccGraph::from_graph(g), names)
    }

    /// Publishes a fold of the index on `name`: its `count` oldest unfolded graphs in P, and that sealed
    /// if `seal`.
    fn publish_fold(
        mvcc: &Arc<MvccGraph>,
        name: &VectorName,
        count: usize,
        seal: bool,
    ) -> TestResult {
        let g = mvcc.read();
        let entry = index(&g, name);
        let attributes = match name.0 {
            EntityType::Node => &g.node_attrs,
            EntityType::Relationship => &g.relationship_attrs,
        };
        let attribute = g.get_global_attribute_id(&name.1.1).unwrap() as u16;
        let fold = (entry.index).fold(count, entry.is_building(), attributes, attribute)?;
        if let Some(mut fold) = fold {
            fold.seal = seal;
            let builder = Builder::new(Sizing::fixed(100), Arc::new(LocalHost::default()));
            let target = JobTarget::new(&builder, Arc::downgrade(mvcc), name, entry);
            target.publish(|index: &mut VectorIndexVersion| index.take_fold(&fold))?;
        }
        Ok(())
    }

    /// Everything that is not in main, sealed.
    fn seal(
        mvcc: &Arc<MvccGraph>,
        name: &VectorName,
    ) -> TestResult {
        publish_fold(mvcc, name, usize::MAX, true)
    }

    /// Deletes `ids`, which no entity has, from the index on `name`: a tombstone for each, though the
    /// index does not hold it, as in one that builds. They cost little, so a test can have many.
    fn add_tombstones(
        g: &mut Graph,
        name: &VectorName,
        ids: Range<u64>,
    ) -> TestResult {
        let attribute = g.get_global_attribute_id(&name.1.1).unwrap_or(0) as u16;
        let changed = ChangedVectors {
            removed: ids.collect(),
            ..ChangedVectors::default()
        };
        if let Some(entry) = VectorIndexVersion::entry_mut(&mut g.falkordb_index, name) {
            (entry.index).apply_write(changed, &g.node_attrs, attribute, true)?;
        }
        Ok(())
    }

    /// Commits [`add_tombstones`].
    fn write_tombstones(
        mvcc: &Arc<MvccGraph>,
        name: &VectorName,
        ids: Range<u64>,
    ) -> TestResult {
        let mut fork = mvcc.fork();
        add_tombstones(&mut fork, name, ids)?;
        mvcc.commit(fork)?;
        Ok(())
    }

    /// The merges of the index that `mvcc` has on `name` now, on `builder`.
    fn merges_on(
        builder: &Arc<Builder>,
        mvcc: &Arc<MvccGraph>,
        name: &VectorName,
    ) -> MergeJob {
        let (g, graph) = (mvcc.read(), Arc::downgrade(mvcc));
        FoldJob::new(builder, graph, name, index(&g, name)).merger()
    }

    fn set_main(
        g: &mut Graph,
        name: &VectorName,
        main: VectorSearchGraph,
    ) {
        if let Some(entry) = VectorIndexVersion::entry_mut(&mut g.falkordb_index, name) {
            entry.index.main = Arc::new(main);
        }
    }

    /// L3's state: nothing but main, which holds what it must and leads to all of it.
    fn assert_one_graph(
        g: &Graph,
        name: &VectorName,
        what: &str,
    ) {
        let index = &index(g, name).index;
        assert_eq!(counts(g, name), (1, 0), "{what}");
        assert_eq!(reached(&index.main), index.held_ids(), "{what}");
        assert_holds(g, name, what);
    }

    /// Publishes what a job makes of the index on `name`: a merge, or a fold of some of the graphs
    /// commits added, and a seal or not. Only a fold while it builds. Returns whether it was a merge.
    fn publish_job(
        builder: &Arc<Builder>,
        mvcc: &Arc<MvccGraph>,
        name: &VectorName,
        random: &mut StdRng,
    ) -> TestResult<bool> {
        let building = index(&mvcc.read(), name).is_building();
        if building || random.random_range(0..3) > 0 {
            let seal = !building && random.random();
            publish_fold(mvcc, name, random.random_range(0..4), seal)?;
            return Ok(false);
        }
        Ok(merges_on(builder, mvcc, name).step()?)
    }

    /// Clauses that write some of the nodes or of the relationships, picked by id. Half of them get
    /// one value and half another, each a vector of `dimension` or, one time in three, a value no
    /// index holds.
    fn random_write(
        random: &mut StdRng,
        dimension: usize,
    ) -> String {
        let mut pick = |count: usize| random.random_range(0..count);
        let which = format!("WHERE id(x) % 7 = {}", pick(7));
        let (nodes, edges) = (
            format!("MATCH (x) {which}"),
            format!("MATCH ()-[x]->() {which}"),
        );
        let [even, odd] = [(); 2].map(|()| {
            let rest = format!(", {}", pick(20)).repeat(dimension - 1);
            match pick(15) {
                0 => "1".into(),
                1 => "NULL".into(),
                2 => "vecf32([1])".into(),
                3 => format!("vecf32([0.0 / 0.0{rest}])"),
                4 => format!("vecf32([1e39{rest}])"),
                _ => format!("vecf32([{} + id(x) % 5{rest}])", pick(20)),
            }
        });
        let value = format!("CASE id(x) % 2 WHEN 0 THEN {even} ELSE {odd} END");
        match pick(10) {
            0 | 1 => format!("{nodes} SET x.embedding = {value}"),
            2 | 3 => format!("{edges} SET x.embedding = {value}"),
            4 => format!("{nodes} SET x:Person"),
            5 => format!("{nodes} REMOVE x:Person"),
            9 => format!("{nodes} SET x.embedding = {value} REMOVE x:Person"),
            6 => format!("{nodes} DELETE x"),
            7 => format!("{edges} DELETE x"),
            _ => format!(
                "{nodes} CREATE (x)-[:KNOWS {{embedding: {value}}}]->(:Person {{embedding: {value}}})"
            ),
        }
    }

    /// L1, L2, L4 and Constraints 2, 11 and 19, over random writes of several commits each. The
    /// write's own version and the one it publishes hold what they must, though jobs publish during
    /// the write: build batches, some of them read before earlier writes and folds were published,
    /// folds beside them, and then merges too. So does a replica that is sent each committed write.
    /// An abandoned write, and a published one, change nothing in the version before them.
    /// Once the rest is folded, sealed and merged, there is one graph.
    /// Returns the last version's graphs, and how many batches a write overtook, how many writes with
    /// entries a batch or another job before their commit, how many before they took the lock and
    /// wrote on, and how many merges there were.
    fn random_writes(seed: u64) -> TestResult<([Vec<String>; 2], [usize; 4])> {
        let (mut g, _, names) = people_on_a_grid(40, 25);
        for name in &names {
            create_vector_index_on(&mut g, name, None);
        }
        let mut replica = people_on_a_grid(40, 25).0;
        for name in &names {
            create_built(&mut replica, name);
        }
        let (mvcc, replica) = (MvccGraph::from_graph(g), MvccGraph::from_graph(replica));
        let mut random = StdRng::seed_from_u64(seed);
        let builder = Builder::new(Sizing::fixed(1), Arc::new(LocalHost::default()));
        let mut read: [Option<(Graph, _)>; 2] = [None, None];
        let mut overtaken = [0; 4];
        for round in 0..40 {
            let start = mvcc.read();
            let before = names.each_ref().map(|name| contents(&start, name));
            let (mut fork, mut sent) = (mvcc.fork(), Vec::new());
            let own_entries = |g: &Graph| {
                names
                    .each_ref()
                    .map(|name| index(g, name).index.own_entries())
            };
            let mut has_lock = false;
            for _ in 0..random.random_range(1..=3) {
                let at = random.random_range(0..2);
                let name = &names[at];
                let building = index(&mvcc.read(), name).is_building();
                if has_lock || random.random_range(0..3) > usize::from(building) {
                    // No job publishes here.
                } else if !building || random.random_range(0..3) == 0 {
                    overtaken[3] += usize::from(publish_job(&builder, &mvcc, name, &mut random)?);
                } else if let Some((version, batch)) = read[at].take() {
                    // A fold keeps the data version.
                    overtaken[0] += usize::from(mvcc.read().version != version.version);
                    let fit = mvcc.commit_indexer_batch(version, &batch)?;
                    assert!(!matches!(fit, IndexerCommit::Discarded(_)), "{fit:?}");
                } else {
                    let id = IndexId::Vector(name.0, name.1.clone());
                    read[at] = Some(prepare(&mvcc, &id, random.random_range(10..25)));
                }
                let writes = [(); 2].map(|()| random_write(&mut random, 2));
                let query = writes.join(" WITH count(*) AS written ");
                sent.push(try_run(&mut fork, &query).expect(&query));
                overtaken[2] += usize::from(has_lock);
                let what = format!("seed {seed}, round {round}: {writes:?}");
                for name in &names {
                    assert_holds(&fork, name, &what);
                }
                // The write takes the lock, onto what jobs published since its fork, and goes on.
                let moves = fork.overtaken_by_indexer_batches(&mvcc.read());
                if moves && own_entries(&fork) != [0, 0] && random.random() {
                    escalate(&mvcc, &mut fork)?;
                    has_lock = true;
                }
            }
            if random.random_range(0..4) == 0 {
                drop(fork);
            } else {
                // The commit adds the write's own entries to what the jobs left.
                let entries = |g: &Graph| names.each_ref().map(|name| counts(g, name).1);
                let own = own_entries(&fork);
                let [nodes, edges] = entries(&mvcc.read());
                let rebased = own != [0, 0] && fork.overtaken_by_indexer_batches(&mvcc.read());
                overtaken[1] += usize::from(rebased);
                let published = mvcc.commit_concurrent(fork)?;
                let after = entries(&published);
                assert_eq!(
                    after,
                    [nodes + own[0], edges + own[1]],
                    "seed {seed}, round {round}"
                );
                for effects in sent {
                    let mut fork = replica.fork();
                    EffectsPayload::apply(&mut fork, &effects)?;
                    replica.commit_concurrent(fork)?;
                }
            }
            for (name, before) in names.iter().zip(before) {
                let what = format!("seed {seed}, after round {round}");
                assert_holds(&mvcc.read(), name, &what);
                assert_holds(&replica.read(), name, &format!("{what}, on the replica"));
                let rows = |mvcc: &MvccGraph| exact_knn(&mvcc.read(), name, &[1.5, 1.5]);
                assert_eq!(rows(&replica), rows(&mvcc), "{what}: the replica's data");
                assert_eq!(index(&mvcc.read(), name).index.own_entries(), 0);
                assert!(contents(&start, name) == before, "{what}");
            }
        }
        let graphs = names.each_ref().map(|name| {
            assert!(!index(&mvcc.read(), name).is_building());
            contents(&mvcc.read(), name)
        });
        for name in &names {
            seal(&mvcc, name)?;
            while merges_on(&builder, &mvcc, name).step()? {}
            assert_one_graph(&mvcc.read(), name, &format!("seed {seed}, at the end"));
        }
        Ok((graphs, overtaken))
    }

    /// And Constraint 18: the same writes make the same graphs, whatever order a map gives the
    /// indexes in.
    #[test]
    fn random_writes_and_jobs_leave_exactly_what_the_index_must_hold() -> TestResult {
        let mut overtaken = [0; 4];
        for seed in 0..6 {
            let written = random_writes(seed)?;
            assert!(written == random_writes(seed)?, "seed {seed}");
            overtaken = [0, 1, 2, 3].map(|at| overtaken[at] + written.1[at]);
        }
        assert!(overtaken.iter().all(|&count| count > 5), "{overtaken:?}");
        Ok(())
    }

    /// Constraint 11, with the build's own jobs of 100 nodes: a write whose fork is as old as a
    /// batch's version commits before the batch does, or after it. It takes a node out of the index,
    /// gives it another vector or adds one: a node the build has read, one of that batch, and one it
    /// has not read.
    #[test]
    fn a_write_and_a_build_batch_keep_each_others_work() -> TestResult {
        let create = "CREATE (:Person {embedding: vecf32([50, 50, 50, 50])})";
        let full_lists = "UNWIND range(1, 40) AS i
             CREATE (n:Person {embedding: vecf32([i, i % 7, i % 3, 0])}) WITH n, i
             SET n.embedding = CASE i % 2 WHEN 0 THEN vecf32([i % 5, i, 1, 2]) END
             WITH n DELETE n";
        // What commits first, the write, the node, and whether the index then holds it.
        let mut cases = vec![
            (String::new(), create.to_string(), 250, true),
            (
                create.into(),
                "MATCH (n) WHERE id(n) = 250 DELETE n".into(),
                250,
                false,
            ),
            (
                create.replace(":Person", ""),
                "MATCH (n) WHERE id(n) = 250 SET n:Person".into(),
                250,
                true,
            ),
            (
                String::new(),
                format!("{create} WITH 1 AS one MATCH (n) WHERE id(n) = 250 DELETE n"),
                250,
                false,
            ),
            // At M 2 the lists are full: a write that put a record in before the tombstones of its
            // commit would meet one without a vector.
            (String::new(), full_lists.into(), 250, false),
        ];
        for id in [3, 151, 249] {
            let node = format!("MATCH (n) WHERE id(n) = {id}");
            for (change, held) in [
                ("REMOVE n:Person", false),
                ("DELETE n", false),
                ("SET n.embedding = NULL", false),
                ("SET n.embedding = vecf32([1, 2, 3])", false),
                ("SET n.embedding = vecf32([50, 50, 50, 50])", true),
            ] {
                cases.push((String::new(), format!("{node} {change}"), id, held));
            }
            cases.push((format!("{node} DELETE n"), create.into(), id, true));
        }
        for (first, query, id, held) in cases {
            for write_commits_first in [true, false] {
                let (host, [(index_id, _), _]) = vectors_building(250);
                let mut job = job_on(&host, &index_id, Sizing::fixed(100));
                assert_eq!(job.step(), Step::More);
                if !first.is_empty() {
                    host.write(|g| run(g, &first));
                }
                let (version, batch) = prepare(&host.mvcc, &index_id, 100);
                let mut fork = host.mvcc.fork();
                run(&mut fork, &query);
                let what = format!("{first} {query}, first {write_commits_first}");
                if write_commits_first {
                    host.mvcc.commit_concurrent(fork)?;
                    let fit = host.mvcc.commit_indexer_batch(version, &batch)?;
                    assert!(matches!(fit, IndexerCommit::CatchUp(_)), "{what}: {fit:?}");
                } else {
                    host.mvcc.commit_indexer_batch(version, &batch)?;
                    assert!(
                        fork.overtaken_by_indexer_batches(&host.mvcc.read()),
                        "{what}"
                    );
                    host.mvcc.commit_concurrent(fork)?;
                }
                while job.step() == Step::More {}
                assert_eq!(*host.warnings.lock(), [] as [String; 0], "{what}");
                let IndexId::Vector(entity, key) = index_id else {
                    unreachable!()
                };
                let (g, name) = (host.mvcc.read(), (entity, key));
                assert!(!index(&g, &name).is_building(), "{what}");
                assert_holds(&g, &name, &what);
                assert_eq!(
                    index(&g, &name).index.held_ids().contains(id),
                    held,
                    "{what}"
                );
                let nearest = knn(&g, &name, &[50.0; 4], 1).unwrap();
                assert_eq!(nearest == [(id, 0.0)], held, "{what}: {nearest:?}");
            }
        }
        Ok(())
    }

    /// Every sequence of three changes to a node, each in the commit of the one before it or in the
    /// next, on four nodes at once: with the label and a vector, without one of them, and with a
    /// vector the index cannot hold. The write's own version holds what it must. So does a replica,
    /// which applies the commits' records as one unit.
    #[test]
    fn any_three_changes_leave_the_index_what_it_must_hold() -> TestResult {
        let (mvcc, [name, _]) = built(0);
        write(
            &mvcc,
            "MATCH (n) WHERE id(n) > 3 DELETE n WITH count(*) AS gone
             MATCH (a), (b), (c) WHERE id(a) = 1 AND id(b) = 2 AND id(c) = 3
             SET a.embedding = NULL, c.embedding = vecf32([1]) REMOVE b:Person",
        );
        assert!(index(&mvcc.read(), &name).index.held_ids().iter().eq([0]));
        let again = "DELETE n WITH count(*) AS gone UNWIND range(0, 3) AS i CREATE";
        let created = &*format!("{again} (n:Person {{embedding: vecf32([6, 6])}})");
        let changes = [
            "SET n:Person",
            "REMOVE n:Person",
            "SET n.embedding = vecf32([5, 5])",
            "SET n.embedding = vecf32([1, 2, 3])",
            "SET n.embedding = NULL",
            created,
            &format!("{again} (n {{embedding: vecf32([6, 6])}})"),
            "DELETE n",
        ];
        let next = [" ", " WITH n "];
        let (gone, kept) = changes.split_last().unwrap();
        for (first, second) in kept.iter().flat_map(|a| kept.iter().map(move |b| (a, b))) {
            for third in kept.iter().chain([gone]) {
                for (then, last) in next.iter().flat_map(|a| next.map(|b| (a, b))) {
                    let query = format!("MATCH (n) {first}{then}{second}{last}{third}");
                    let mut fork = mvcc.fork();
                    let sent = try_run(&mut fork, &query).expect(&query);
                    assert_holds(&fork, &name, &query);
                    // A CREATE takes ids the write above freed, which main has records of. A query
                    // does not take those it freed itself.
                    let mut held = index(&fork, &name).index.held_ids().into_iter();
                    let are_reused = held.all(|id| (4..60).contains(&id));
                    assert!(*third != created || are_reused, "{query}");
                    let mut replica = mvcc.fork();
                    EffectsPayload::apply(&mut replica, &sent)?;
                    assert_holds(&replica, &name, &format!("{query}, on the replica"));
                    let rows = |g| exact_knn(g, &name, &[1.5, 1.5]);
                    assert_eq!(rows(&replica), rows(&fork), "{query}: the replica's data");
                }
            }
        }
        Ok(())
    }

    /// A replica gets what a step sets before the label it removes. The node leaves every index on
    /// the label, and a later step that gives it valid vectors does not bring it back.
    #[test]
    fn a_replica_takes_a_node_out_of_every_index_on_a_label_it_loses() -> TestResult {
        let (mvcc, [name, _]) = built(0);
        let other = (name.0, (name.1.0.clone(), ArcStr::from("other")));
        commit_write(&mvcc, |g| {
            run(g, "MATCH (n) SET n.other = n.embedding");
            create_built(g, &other);
        });
        let query = "MATCH (n:Person) WHERE id(n) = 1
             SET n.embedding = vecf32([1, 1]), n.other = vecf32([1, 1])
             WITH n REMOVE n:Person SET n.embedding = NULL, n.other = NULL
             WITH n SET n.embedding = vecf32([2, 2]), n.other = vecf32([2, 2])";
        let sent = try_run(&mut mvcc.fork(), query).expect(query);
        let mut fork = mvcc.fork();
        EffectsPayload::apply(&mut fork, &sent)?;
        let g = mvcc.commit_concurrent(fork)?;
        for name in [&name, &other] {
            assert_eq!(index(&g, name).index.held_ids().len(), 59);
            assert_holds(&g, name, "on the replica");
        }
        Ok(())
    }

    /// The folder of the index on `name` of `host`'s graph, on a builder that is not started: the test
    /// takes its steps.
    fn folder_on(
        host: &Arc<TestHost>,
        name: &VectorName,
    ) -> FoldJob {
        let builder = builder_on(host, Sizing::fixed(100));
        let entry = &host.mvcc.read();
        let entry = index(entry, name);
        FoldJob::new(&builder, Arc::downgrade(&host.mvcc), name, entry)
    }

    /// Constraint 11: a write's commit and a fold's keep each other's work, whichever is first. The
    /// write changes a node that only main has, one in P, or one of the graph that is folded, each
    /// with every kind of change, or adds one.
    #[test]
    fn a_write_and_a_fold_keep_each_others_work() -> TestResult {
        let changes = [
            ("DELETE n", false),
            ("SET n.embedding = NULL", false),
            ("SET n.embedding = vecf32([1, 2, 3])", false),
            ("REMOVE n:Person", false),
            ("REMOVE n:Person WITH n SET n:Person", true),
            ("SET n.embedding = n.embedding", true),
            ("SET n.embedding = vecf32([50, 50])", true),
            (
                "DELETE n WITH count(*) AS gone CREATE (:Person {embedding: vecf32([50, 50])})",
                false,
            ),
            ("CREATE (:Person {embedding: vecf32([50, 50])})", true),
        ];
        for id in [5, 15, 25] {
            for (change, held) in changes {
                for write_commits_first in [true, false] {
                    let (mvcc, [name, _]) = built(0);
                    let host = TestHost::new(mvcc);
                    let folder = folder_on(&host, &name);
                    for (from, moved) in [(10, 30), (20, 40)] {
                        host.write(|g| {
                            run(
                                g,
                                &format!(
                                    "MATCH (n) WHERE {from} <= id(n) < {from} + 10
                                     SET n.embedding = vecf32([{moved}, id(n)])"
                                ),
                            );
                        });
                        if from == 10 {
                            assert_eq!(folder.step(), Ok(true));
                        }
                    }
                    let query = format!("MATCH (n) WHERE id(n) = {id} {change}");
                    let what = format!("{query}, first {write_commits_first}");
                    let mut fork = host.mvcc.fork();
                    run(&mut fork, &query);
                    if write_commits_first {
                        host.before_publish(move |mvcc| {
                            mvcc.commit_concurrent(fork).expect("the write commits");
                        });
                        assert_eq!(folder.step(), Ok(true), "{what}");
                    } else {
                        assert_eq!(folder.step(), Ok(true), "{what}");
                        assert!(
                            fork.overtaken_by_indexer_batches(&host.mvcc.read()),
                            "{what}"
                        );
                        host.mvcc.commit_concurrent(fork)?;
                        // P has both graphs, and the write's is on top of it.
                        assert!(counts(&host.mvcc.read(), &name).0 <= 3, "{what}");
                    }
                    assert_holds(&host.mvcc.read(), &name, &what);
                    while folder.step()? {}
                    let g = host.mvcc.read();
                    assert_holds(&g, &name, &format!("{what}, folded"));
                    assert!(!index(&g, &name).index.has_unfolded(), "{what}");
                    assert_eq!(
                        index(&g, &name).index.held_ids().contains(id),
                        held,
                        "{what}"
                    );
                }
            }
        }
        Ok(())
    }

    /// Constraints 11 and 14: a fold during the build does not discard the batch that reads beside it,
    /// nor the batch the fold, and P keeps the tombstones of ids that main lacks. P is not sealed until
    /// the build ends, and then at the folder's first step.
    #[test]
    fn a_fold_and_a_build_batch_keep_each_others_work() -> TestResult {
        for write_after_the_read in [true, false] {
            let (host, [(id, held), _]) = vectors_building(250);
            let IndexId::Vector(entity, key) = &id else {
                unreachable!()
            };
            let name = (*entity, key.clone());
            let folder = folder_on(&host, &name);
            let mut job = job_on(&host, &id, Sizing::fixed(100));
            assert_eq!(job.step(), Step::More);
            let gone = [3, 151, 249];
            let delete =
                || host.write(|g| run(g, "MATCH (n) WHERE id(n) IN [3, 151, 249] DELETE n"));
            if !write_after_the_read {
                delete();
            }
            let (version, batch) = prepare(&host.mvcc, &id, 100);
            if write_after_the_read {
                delete();
            }
            assert_eq!(folder.step(), Ok(true));
            assert_eq!(folder.step(), Ok(false), "P is not sealed");
            let fit = host.mvcc.commit_indexer_batch(version, &batch)?;
            assert_eq!(fit, IndexerCommit::CatchUp(CatchUp::Refresh));
            let g = host.mvcc.read();
            assert!(!index(&g, &name).index.has_unfolded(), "the fold was lost");
            assert_eq!(
                counts(&g, &name),
                (2, 3),
                "main, and P with three tombstones"
            );
            assert_eq!(index(&g, &name).index.sealed_count(), 0);
            while job.step() == Step::More {}
            assert_eq!(folder.step(), Ok(true), "the seal");
            assert_eq!(folder.step(), Ok(false));
            let g = host.mvcc.read();
            assert_eq!(index(&g, &name).index.sealed_count(), 1);
            assert_eq!(
                index(&g, &name).index.held_ids(),
                held - RoaringTreemap::from(gone)
            );
            assert_holds(&g, &name, "built");
        }
        Ok(())
    }

    /// Constraint 13: a fold of an index that is dropped while it runs, or dropped and created again
    /// with other options, publishes nothing. Nor does one whose graph is gone, or whose builder has
    /// stopped. None of them warns.
    #[test]
    fn a_fold_of_a_dropped_index_publishes_nothing() {
        for created_again in [false, true] {
            let (mvcc, [name, _]) = built(0);
            let host = TestHost::new(mvcc);
            let folder = folder_on(&host, &name);
            host.write(|g| {
                run(
                    g,
                    "MATCH (n) WHERE id(n) < 9 SET n.embedding = vecf32([7, id(n)])",
                );
            });
            let dropped = name.clone();
            host.before_publish(move |mvcc| {
                commit_write(mvcc, |g| {
                    drop_vector_index_on(g, &dropped);
                    if created_again {
                        create_vector_index_on(g, &dropped, Some(20));
                    }
                });
            });
            assert_eq!(folder.step(), Err(JobError::NotWanted), "at its publish");
            assert_eq!(folder.step(), Err(JobError::NotWanted), "at its read");
            let g = host.mvcc.read();
            let entry = VectorIndexVersion::entry(&g.falkordb_index, &name);
            let graphs =
                entry.map(|entry| (entry.index.graph_count(), entry.index.held_ids().len()));
            assert_eq!(graphs, created_again.then_some((1, 0)));
            assert!(!folder.run(), "it rests");
            assert!(host.warnings.lock().is_empty());
        }
        let (mvcc, [name, _]) = built(0);
        let host = TestHost::new(mvcc);
        let folder = folder_on(&host, &name);
        host.write(|g| run(g, "MATCH (n) WHERE id(n) < 9 SET n.embedding = NULL"));
        assert!(folder.target().builder.stop_within(Duration::from_secs(1)));
        assert_eq!(folder.step(), Err(JobError::NotWanted));
        let folder = folder_on(&host, &name);
        drop(host);
        assert_eq!(folder.step(), Err(JobError::NotWanted));
    }

    /// Constraint 14: a fold that cannot be made, or whose version is refused, publishes nothing and
    /// warns once. The next one succeeds, and P's idle second starts again.
    #[test]
    fn a_fold_that_fails_changes_nothing_and_the_next_one_succeeds() {
        let (mvcc, [name, _]) = built(0);
        let host = TestHost::new(mvcc);
        let folder = folder_on(&host, &name);
        let write = |ids: &str| {
            let set = "SET n.embedding = vecf32([7, id(n)])";
            host.write(|g| run(g, &format!("MATCH (n) WHERE id(n) {ids} {set}")));
        };
        let last_input = || index(&host.mvcc.read(), &name).index.last_input();
        write("< 9");
        assert_eq!(folder.step(), Ok(true));
        let first_input = last_input();
        write("> 50");
        let before = host.mvcc.read();
        // A vector goes without the index being told, as only a bug could do.
        commit_write(&host.mvcc, |g| {
            g.node_attrs.remove_all(&RoaringTreemap::from([55]));
        });
        let failed = Err(JobError::Vector(WriteError::NoVector(55)));
        assert_eq!(folder.step(), failed);
        assert!(host.warnings.lock().is_empty(), "only the job warns");
        assert!(!folder.run(), "it rests until the next request");
        assert_eq!(contents(&host.mvcc.read(), &name), contents(&before, &name));
        let missing = "vector index on Node Person.embedding: a fold was not published (id 55 has no \
                       vector of the index's dimension). The index answers as before, and the next \
                       fold tries again.";
        assert_eq!(mem::take(&mut *host.warnings.lock()), [missing]);

        commit_write(&host.mvcc, |g| {
            set_attr(g, 55, &name.1.1, grid_vector(3, 0.5));
        });
        let before = host.mvcc.read();
        let refuse_next = || {
            let builder = &folder.target().builder;
            builder.refuse_publish.store(true, Ordering::SeqCst);
        };
        refuse_next();
        assert_eq!(folder.step(), Err(CommitError::Stale.into()));
        refuse_next();
        assert!(!folder.run(), "it rests until the next request");
        assert!(Arc::ptr_eq(&host.mvcc.read(), &before));
        assert_eq!(mem::take(&mut *host.warnings.lock()).len(), 1);
        assert_eq!(folder.step(), Ok(true));
        assert!(first_input < last_input(), "P took a graph in later");
        assert_holds(&host.mvcc.read(), &name, "folded");
    }

    /// Constraint 12: commits request folds, which take what they add, beside them. P is sealed once it
    /// has been idle for a second and a query then finds it so. While that P waits for its merge, the
    /// next one stays open, even at a size that would seal it if none waited.
    #[test]
    fn the_folder_folds_what_commits_add_and_seals_an_idle_p_for_a_query() {
        let (mvcc, [name, _]) = built(0);
        let host = TestHost::new(mvcc);
        let builder = builder_on(&host, Sizing::fixed(100));
        builder.start(2);
        let write = |query: &str| {
            host.write(|g| run(g, query));
            FoldJob::request_all(&builder, &host.mvcc, &host.mvcc.read());
        };
        let sealed = || index(&host.mvcc.read(), &name).index.sealed_count();
        // What a KNN does, on the module's builder.
        let query = |version: &Graph| {
            FoldJob::request_seal(&builder, version, &name);
            wait_for_jobs(&builder);
        };
        // As if a merge ran all along: no other starts, and what is sealed stays.
        assert!(index(&host.mvcc.read(), &name).index.schedules.merge.add());
        let before = Instant::now();
        write("MATCH (n) WHERE id(n) = 7 SET n.embedding = vecf32([7, 60])");
        wait_for_jobs(&builder);
        let is_due = index(&host.mvcc.read(), &name).index.is_seal_due();
        assert!(!is_due || before.elapsed() >= IDLE, "due too early");
        thread::sleep(IDLE);
        assert_eq!(sealed(), 0, "no query asked for the seal");
        let unsealed = host.mvcc.read();
        assert!(index(&unsealed, &name).index.is_seal_due());
        // Nor would a query ask while a fold waits, as after one that failed.
        let waiting = MvccGraph::from_graph(unsealed.new_version());
        commit_write(&waiting, |g| run(g, "MATCH (n) WHERE id(n) = 8 DELETE n"));
        assert!(!index(&waiting.read(), &name).index.is_seal_due());
        query(&unsealed);
        assert_eq!(sealed(), 1);
        // P is not sealed at 4,096 entries now.
        for i in 0..300 {
            let person = i % 60;
            write(&format!(
                "MATCH (n) WHERE id(n) = {person} SET n.embedding = vecf32([{i}, 60])"
            ));
        }
        write("UNWIND range(1, 4096) AS i CREATE (:Person {embedding: vecf32([i, 30])})");
        wait_for_jobs(&builder);
        // A query of the published version, and one that still reads the version before the seal.
        query(&host.mvcc.read());
        query(&unsealed);
        assert_eq!(sealed(), 1);
        let g = host.mvcc.read();
        assert_eq!(counts(&g, &name), (3, 1 + 60 + 4096));
        assert_holds(&g, &name, "folded");
        // The merge's publish has it sealed, with no other write.
        assert_eq!(merges_on(&builder, &host.mvcc, &name).step(), Ok(true));
        wait_for_jobs(&builder);
        let merged = counts(&host.mvcc.read(), &name);
        assert_eq!((merged, sealed()), ((2, 60 + 4096), 1));
        assert!(host.warnings.lock().is_empty());
    }

    /// Constraints 12 and 14: the build's last batch requests a fold, which seals at once the P there is,
    /// and then requests its merge.
    #[test]
    fn the_end_of_a_build_seals_p_and_merges_it() {
        let (host, [(id, _), _]) = vectors_building(250);
        let IndexId::Vector(entity, key) = &id else {
            unreachable!()
        };
        let name = (*entity, key.clone());
        let builder = builder_on(&host, Sizing::fixed(100));
        builder.start(2);
        host.write(|g| run(g, "MATCH (n) WHERE id(n) < 9 DELETE n"));
        FoldJob::request_all(&builder, &host.mvcc, &host.mvcc.read());
        wait_for_jobs(&builder);
        // Node 0 has no vector.
        assert_eq!(counts(&host.mvcc.read(), &name), (2, 8));
        BuildJob::start_all(&builder, &host.mvcc, None, &host.mvcc.read());
        wait_for_jobs(&builder);
        let g = host.mvcc.read();
        assert_one_graph(&g, &name, "built");
    }

    /// A fold may delete main's entry point: a search still starts there, and passes it.
    #[test]
    fn a_fold_that_deletes_mains_entry_point_loses_no_other_entity() {
        let (mvcc, [name, _]) = built(0);
        let host = TestHost::new(mvcc);
        let folder = folder_on(&host, &name);
        let entry_point = index(&host.mvcc.read(), &name).index.main.entry_point();
        let delete = format!("MATCH (n) WHERE id(n) = {} DELETE n", entry_point.unwrap());
        host.write(|g| {
            run(
                g,
                "MATCH (n) WHERE id(n) < 9 SET n.embedding = vecf32([7, id(n)])",
            );
        });
        host.write(|g| run(g, &delete));
        assert_eq!(folder.step(), Ok(true));
        let g = host.mvcc.read();
        assert_eq!(knn(&g, &name, &[1.5, 1.5], 100).unwrap().len(), 59);
        assert_holds(&g, &name, "the entry point's delete is folded");
    }

    /// A write that an index cannot take, which only a bug makes, is an error of the query, and
    /// nothing of it is published.
    #[test]
    fn a_write_the_index_cannot_take_fails() {
        let (mvcc, [name, _]) = built(0);
        let before = contents(&mvcc.read(), &name);
        let mut fork = mvcc.fork();
        run(
            &mut fork,
            "MATCH (n) WHERE id(n) < 2 SET n.embedding = vecf32([50, id(n)])",
        );
        let entry = VectorIndexVersion::entry_mut(&mut fork.falkordb_index, &name).unwrap();
        entry.index.break_write();
        let refused = try_run(&mut fork, "MATCH (n) WHERE id(n) = 0 DELETE n").map(drop);
        let why =
            "the vector index could not be written: id 0 is not among those that link to id 1";
        assert_eq!(refused, Err(why.into()));
        assert_eq!(contents(&mvcc.read(), &name), before);
    }

    /// Another write commits a new vector for n between this write's fork and its commit, which
    /// gives n the label it has and so finds n's vector unchanged. The commit is refused, as the data
    /// moved, and the write that runs again leaves n with the other's vector.
    #[test]
    fn a_write_that_another_overtook_runs_again() {
        let (mvcc, [name, _]) = built(0);
        let query = "MATCH (n) WHERE id(n) = 7 SET n:Person";
        let mut fork = mvcc.fork();
        run(&mut fork, query);
        let other = "MATCH (n) WHERE id(n) = 7 SET n.embedding = vecf32([50, 50])";
        let published = counts(&write(&mvcc, other), &name);
        assert_eq!(mvcc.commit_concurrent(fork).err(), Some(CommitError::Stale));

        let g = write(&mvcc, query);
        assert_eq!(counts(&g, &name), published);
        assert_holds(&g, &name, "after the second run");
        assert_eq!(knn(&g, &name, &[50.0, 50.0], 1), Ok(vec![(7, 0.0)]));
    }

    /// Constraint 10: a write that leaves an entity's vector as it was, or an entity out of the index
    /// as it was, adds no entry and no graph. One that only looks as if it did adds an entry, the
    /// last it made for the entity.
    #[test]
    fn a_write_adds_an_entry_only_for_a_vector_it_changes() {
        let (mvcc, names) = built(10);
        write(
            &mvcc,
            "MATCH (n), ()-[e]->() WHERE id(n) = 1 AND id(e) = 1
             SET n.embedding = vecf32([7.5, 7.5]), e.embedding = vecf32([7.5, 7.5])
             WITH count(*) AS one MATCH (n) WHERE id(n) = 20 SET n.embedding = vecf32([1])",
        );
        let unchanged = [
            "MATCH (n), ()-[e]->() WHERE id(n) = 1 AND id(e) = 1
             SET n.embedding = vecf32([7.5, 7.5]), e.embedding = vecf32([7.5, 7.5])",
            "MATCH (n) WHERE id(n) < 5 SET n:Person",
            "MATCH (n) WHERE id(n) = 4 REMOVE n:Person SET n:Person",
            "MATCH (n) WHERE id(n) = 4 SET n.embedding = vecf32([9, 9]), n.embedding = vecf32([4, 0])",
            "MATCH (n) WHERE id(n) = 20 SET n.embedding = vecf32([0.0 / 0.0, 1])",
            "MATCH (n) WHERE id(n) = 21 CREATE (n)-[:KNOWS {embedding: vecf32([1e39, 0])}]->
             (:Person {embedding: vecf32([1, 2, 3])})",
            "CREATE (n:Person {embedding: vecf32([3, 3])}) DELETE n",
            "MATCH (n) WHERE id(n) = 20 SET n.embedding = NULL",
            "MATCH (n) WHERE id(n) = 20 REMOVE n:Person",
        ];
        let changed = [
            // An earlier commit of the query changed it, removed it or created it.
            "MATCH (n) WHERE id(n) = 4 SET n.embedding = vecf32([9, 9])
             WITH n SET n.embedding = vecf32([4, 0])",
            "MATCH (n) WHERE id(n) = 5 SET n.embedding = NULL WITH n SET n.embedding = vecf32([5, 0])",
            "CREATE (n:Person {embedding: vecf32([3, 3])}) WITH n DELETE n",
            // -0.0 over 0.0, which SET alone takes for no change.
            "MATCH (n) WHERE id(n) = 0
             SET n.embedding = vecf32([9, 9]), n.embedding = vecf32([-1e-60, 0])",
            "MATCH (n) WHERE id(n) = 6 SET n.embedding = vecf32([6, 1]) REMOVE n:Person",
            "MATCH (n) WHERE id(n) = 6 SET n:Person, n.embedding = vecf32([6, 0])",
        ];
        for (at, query) in unchanged.into_iter().chain(changed).enumerate() {
            let now = 2 + (at + 1).saturating_sub(unchanged.len());
            let g = write(&mvcc, query);
            assert_eq!(counts(&g, &names[0]), (now, now as u64), "{query}");
            assert_eq!(counts(&g, &names[1]), (2, 1), "{query}");
            assert_holds(&g, &names[0], query);
            assert_holds(&g, &names[1], query);
        }
    }

    /// A created node goes into the index without a read of the label matrix, which would merge the
    /// labels the write has added to it, and fold the matrix once in about 290 creates.
    #[test]
    fn creating_a_node_does_not_read_the_label_matrix() {
        let (mvcc, [name, _]) = built(0);
        let mut fork = mvcc.fork();
        run(&mut fork, "CREATE (:Person {embedding: vecf32([1, 1])})");
        assert!(!fork.node_labels_matrix.is_synced());
        assert!(index(&fork, &name).index.held_ids().contains(60));
    }

    /// Constraint 9: a value the index cannot hold takes the entity out of it, without an error, and
    /// no KNN returns the entity again (Constraint 2). It stays in the label's other indexes.
    #[test]
    fn a_value_the_index_cannot_hold_only_takes_the_entity_out() {
        let (mvcc, [name, _]) = built(0);
        let age = ArcStr::from("age");
        commit_write(&mvcc, |g| {
            create_index_on(g, &name.1.0, &age);
            build_to_end(g, 100);
        });
        let vectors = "[1] [1,2,3] [] [0.0/0.0,1] [1,1e39] [-1e39,1]".split(' ');
        let values = vectors.map(|elements| format!("vecf32({elements})"));
        let others = ["1", "NULL", "[1, 2]"].map(String::from);
        for (id, value) in values.chain(others).enumerate() {
            let query = format!("MATCH (n) WHERE id(n) = {id} SET n.embedding = {value}");
            let g = write(&mvcc, &query);
            let held = index(&g, &name).index.held_ids();
            assert!(!held.contains(id as u64), "{query}");
            assert_holds(&g, &name, &query);
            assert_eq!(range_scan(&g, &name.1.0, &age, 30, 30).len(), 60, "{query}");
        }
    }

    /// A built index finds the others once main's entry point goes: deleted, without its label, or
    /// with a vector it cannot hold. A merge then gives main the one closest to the vectors' mean.
    #[test]
    fn deleting_mains_entry_point_loses_no_other_entity() -> TestResult {
        let invalid = "SET n.embedding = vecf32([0.0 / 0.0, 0])";
        for change in ["DELETE n", "REMOVE n:Person", invalid] {
            let (mvcc, [name, _]) = built(0);
            let entry_point = index(&mvcc.read(), &name).index.main.entry_point().unwrap();
            let query = format!("MATCH (n) WHERE id(n) = {entry_point} {change}");
            let g = write(&mvcc, &query);
            assert_eq!(knn(&g, &name, &[0.0, 0.0], 100).unwrap().len(), 59);
            assert_holds(&g, &name, change);
            seal(&mvcc, &name)?;
            let host = TestHost::new(mvcc);
            let merges = merges_on(&builder_on(&host, Sizing::fixed(1)), &host.mvcc, &name);
            assert_eq!(merges.step(), Ok(true));
            let g = host.mvcc.read();
            assert_one_graph(&g, &name, change);
            let rows = exact_knn(&g, &name, &[0.0; 2]);
            let mean = [0, 1].map(|at| {
                let vectors =
                    rows.iter()
                        .map(|row| match g.get_node_attribute(NodeId(row.0), &name.1.1) {
                            Some(Value::VecF32(vector)) => f64::from(vector[at]),
                            _ => f64::NAN,
                        });
                (vectors.sum::<f64>() / rows.len() as f64) as f32
            });
            let middle = exact_knn(&g, &name, &mean)[0].0;
            let entry_point = index(&g, &name).index.main.entry_point();
            assert_eq!(entry_point, Some(middle), "{change}");
        }
        Ok(())
    }

    /// L3 and Constraint 18: merges take one sealed graph after another into main until main is the
    /// only graph, and the graph is the same on every pool: of one thread, which the merge itself
    /// takes, of four, and of four with three of them busy until the merges end.
    #[test]
    fn merges_leave_one_graph_the_same_on_any_pool() -> TestResult {
        let (mut g, _, names) = people_on_a_grid(1_500, 1_200);
        for name in &names {
            create_built(&mut g, name);
        }
        let mvcc = MvccGraph::from_graph(g);
        let moved = "embedding = vecf32([id(x) % 37 + 0.5, id(x) % 41])";
        for queries in [
            [
                format!("MATCH (x) WHERE id(x) % 5 = 0 SET x.{moved}"),
                format!("MATCH ()-[x]->() WHERE id(x) % 5 = 0 SET x.{moved}"),
            ],
            [
                "MATCH (x) WHERE id(x) % 7 = 1 DELETE x".into(),
                "UNWIND range(1, 300) AS i CREATE (:Person {embedding: vecf32([i % 23, i % 29])})"
                    .into(),
            ],
        ] {
            for query in &queries {
                write(&mvcc, query);
            }
            for name in &names {
                seal(&mvcc, name)?;
            }
        }
        let start = mvcc.read();
        let merged = [(1, 0), (4, 0), (4, 3)].map(|(threads, busy)| {
            let what = format!("{threads} threads, {busy} busy");
            let host = TestHost::new(MvccGraph::from_graph(start.new_build_version()));
            let builder = builder_on(&host, Sizing::fixed(1));
            builder.start(threads);
            let merging = Arc::new(AtomicBool::new(true));
            for _ in 0..busy {
                let merging = Arc::clone(&merging);
                let work = move || {
                    while merging.load(Ordering::Acquire) {
                        thread::sleep(Duration::from_millis(1));
                    }
                };
                builder.spawn(work);
            }
            for name in &names {
                merges_on(&builder, &host.mvcc, name).request();
            }
            wait_until("the merges to end", || {
                let g = host.mvcc.read();
                names.iter().all(|name| counts(&g, name) == (1, 0))
            });
            merging.store(false, Ordering::Release);
            wait_for_jobs(&builder);
            assert!(builder.helpers.load(Ordering::Relaxed) > 0, "{what}");
            assert_eq!(*host.warnings.lock(), [] as [String; 0], "{what}");
            let g = host.mvcc.read();
            assert_eq!(g.version, start.version, "a merge changes no data");
            names.each_ref().map(|name| {
                let [before, after] = [&start, &g].map(|g| index(g, name));
                assert_eq!(after.index.options(), before.index.options());
                assert_eq!(after.index.held_ids(), before.index.held_ids(), "{what}");
                assert_one_graph(&g, name, &what);
                contents(&g, name)
            })
        });
        assert!(merged[0] == merged[1] && merged[0] == merged[2]);
        Ok(())
    }

    /// Constraints 2, 11 and 19: every kind of write keeps its effect beside a merge, whether it
    /// commits between the seal and the merge's read, while the merge runs, sealed then or not, or after
    /// its publish from a fork older than that. The merge changes nothing in the version it read. The writes go to a
    /// node only main holds, one only P holds, one both hold, and main's entry point. P deleted node
    /// 20, whose id a created node gets.
    #[test]
    fn every_write_beside_a_merge_keeps_its_effect() -> TestResult {
        let (mvcc, [name, _]) = built(0);
        let entry_point = index(&mvcc.read(), &name).index.main.entry_point();
        let entry_point = entry_point.ok_or_else(|| io::Error::other("no entry point"))?;
        let changes = [
            ("DELETE n", false),
            ("REMOVE n:Person", false),
            ("SET n.embedding = NULL", false),
            ("SET n.embedding = vecf32([1, 2, 3])", false),
            ("SET n.embedding = vecf32([50, 50])", true),
        ];
        let mut cases = vec![(
            "CREATE (:Person {embedding: vecf32([50, 50])})".to_owned(),
            20,
            true,
        )];
        for id in [3, 61, 7, entry_point] {
            for (change, held) in changes {
                cases.push((format!("MATCH (n) WHERE id(n) = {id} {change}"), id, held));
            }
        }
        for (query, id, held) in cases {
            for moment in ["before", "during", "sealed during", "after"] {
                let what = format!("{query}, {moment} the merge");
                let host = TestHost::new(built(0).0);
                write(
                    &host.mvcc,
                    "MATCH (n) WHERE id(n) IN [7, 8, 20] SET n.embedding = vecf32([id(n), 9])
                     WITH count(*) AS moved UNWIND range(1, 3) AS i
                     CREATE (:Person {embedding: vecf32([i, 8])})",
                );
                write(&host.mvcc, "MATCH (n) WHERE id(n) = 20 DELETE n");
                seal(&host.mvcc, &name)?;
                let mut fork = None;
                let builder = builder_on(&host, Sizing::fixed(1));
                match moment {
                    "before" => host.write(|g| run(g, &query)),
                    "during" | "sealed during" => {
                        let (writer, name) = (Arc::downgrade(&host), name.clone());
                        let query = parking_lot::Mutex::new(Some(query.clone()));
                        *builder.before_wanted.lock() = Some(Arc::new(move || {
                            let query = query.lock().take();
                            if let (Some(host), Some(query)) = (writer.upgrade(), query) {
                                host.write(|g| run(g, &query));
                                if moment == "sealed during" {
                                    assert!(seal(&host.mvcc, &name).is_ok());
                                }
                            }
                        }));
                    }
                    _ => run(fork.insert(host.mvcc.fork()), &query),
                }
                let read = host.mvcc.read();
                let before = contents(&read, &name);
                let merges = merges_on(&builder, &host.mvcc, &name);
                assert_eq!(merges.step(), Ok(true), "{what}");
                assert!(contents(&read, &name) == before, "{what}");
                if let Some(fork) = fork {
                    let published = host.mvcc.read();
                    assert!(fork.overtaken_by_indexer_batches(&published), "{what}");
                    host.mvcc.commit_concurrent(fork)?;
                }
                // What the write left goes into main with the next merge.
                for last in [false, true] {
                    let g = host.mvcc.read();
                    assert_holds(&g, &name, &what);
                    let index = &index(&g, &name).index;
                    assert_eq!(index.graph_count(), if last { 1 } else { 2 }, "{what}");
                    assert_eq!(index.held_ids().contains(id), held, "{what}");
                    let nearest = knn(&g, &name, &[50.0; 2], 1).map_err(io::Error::other)?;
                    assert_eq!(nearest == [(id, 0.0)], held, "{what}: {nearest:?}");
                    if last {
                        assert_one_graph(&g, &name, &what);
                    } else {
                        seal(&host.mvcc, &name)?;
                        assert_eq!(merges.step(), Ok(true), "{what}");
                    }
                }
                assert_eq!(merges.step(), Ok(false), "{what}");
                assert_eq!(*host.warnings.lock(), [] as [String; 0], "{what}");
            }
        }
        Ok(())
    }

    /// Constraints 11 and 13: a merge publishes nothing once its index was dropped, or dropped and
    /// created again, nor if main or the oldest sealed graph is not what it read, nor once its builder
    /// stopped. One whose index is dropped while it runs stops before it would publish.
    #[test]
    fn a_merge_publishes_only_over_what_it_read() -> TestResult {
        type Change = fn(&mut Graph, &VectorName);
        let dropped: Change = |g, name| drop_vector_index_on(g, name);
        let created_again: Change = |g, name| {
            drop_vector_index_on(g, name);
            create_built(g, name);
        };
        let another_main: Change = |g, name| {
            let main = VectorSearchGraph::clone(&index(g, name).index.main);
            set_main(g, name, main);
        };
        let another_oldest: Change = |g, name| {
            let read = index(g, name).index.clone();
            let entry = VectorIndexVersion::entry_mut(&mut g.falkordb_index, name);
            let merged = entry.map(|entry| entry.index.take_merge(&read, Arc::clone(&read.main)));
            assert_eq!(merged, Some(Ok(())));
        };
        for (change, at_publish, expected) in [
            (dropped, false, Err(JobError::NotWanted)),
            (dropped, true, Err(JobError::NotWanted)),
            (created_again, true, Err(JobError::NotWanted)),
            (another_main, true, Err(JobError::Overtaken)),
            (another_oldest, true, Err(JobError::Overtaken)),
        ] {
            let (mvcc, [name, _]) = built(0);
            let host = TestHost::new(mvcc);
            for id in [3, 4] {
                let query =
                    format!("MATCH (n) WHERE id(n) = {id} SET n.embedding = vecf32([9, 9])");
                write(&host.mvcc, &query);
                seal(&host.mvcc, &name)?;
            }
            let builder = builder_on(&host, Sizing::fixed(1));
            let merges = merges_on(&builder, &host.mvcc, &name);
            let changed = Arc::new(parking_lot::Mutex::new(None));
            let (sent, of) = (Arc::clone(&changed), name);
            let change = move |mvcc: &Arc<MvccGraph>| {
                commit_write(mvcc, |g| change(g, &of));
                *sent.lock() = Some(mvcc.read());
            };
            if at_publish {
                host.before_publish(change);
            } else {
                let (writer, change) =
                    (Arc::downgrade(&host), parking_lot::Mutex::new(Some(change)));
                *builder.before_wanted.lock() = Some(Arc::new(move || {
                    let change = change.lock().take();
                    if let (Some(host), Some(change)) = (writer.upgrade(), change) {
                        let _global = host.local.lock();
                        change(&host.mvcc);
                    }
                }));
            }
            host.after_publish(|_| ());
            assert_eq!(merges.step(), expected);
            let asked_to_publish = host.after_publish.lock().is_none();
            assert_eq!(asked_to_publish, at_publish);
            let changed = changed.lock().take();
            let is_kept = changed.is_some_and(|changed| Arc::ptr_eq(&changed, &host.mvcc.read()));
            assert!(is_kept, "{expected:?}");
            assert_eq!(*host.warnings.lock(), [] as [String; 0], "{expected:?}");
        }

        let (mvcc, [name, _]) = built(0);
        write(&mvcc, "MATCH (n) WHERE id(n) = 3 DELETE n");
        seal(&mvcc, &name)?;
        let host = TestHost::new(mvcc);
        let builder = builder_on(&host, Sizing::fixed(1));
        let (before, stopped) = (host.mvcc.read(), Arc::clone(&builder));
        host.before_publish(move |_| _ = stopped.stop_within(Duration::ZERO));
        let merges = merges_on(&builder, &host.mvcc, &name);
        assert_eq!(merges.step(), Err(JobError::NotWanted));
        assert!(Arc::ptr_eq(&before, &host.mvcc.read()));
        Ok(())
    }

    /// A merge measures nothing by the vector of a node that a newer graph decides: it is not the one
    /// main or P linked it by, or there is none. Wherever those nodes went, main' is the same.
    #[test]
    fn a_merge_reads_no_vector_that_a_newer_graph_decides() -> TestResult {
        let (mut g, _, [name, _]) = people_on_a_grid(1_000, 0);
        create_built(&mut g, &name);
        let mvcc = MvccGraph::from_graph(g);
        let moved = "id(n) % 5 = 1 SET n.embedding = vecf32([id(n) % 37 + 0.5, id(n) % 41])";
        write(&mvcc, &format!("MATCH (n) WHERE {moved}"));
        seal(&mvcc, &name)?;
        let start = mvcc.read();
        let mains = ["vecf32([500, 500])", "vecf32([1.5, 1.5])", "NULL"].map(|vector| {
            let host = TestHost::new(MvccGraph::from_graph(start.new_build_version()));
            let query = format!("MATCH (n) WHERE id(n) % 3 = 2 SET n.embedding = {vector}");
            write(&host.mvcc, &query);
            let merges = merges_on(&builder_on(&host, Sizing::fixed(1)), &host.mvcc, &name);
            assert_eq!(merges.step(), Ok(true), "{vector}");
            contents(&host.mvcc.read(), &name).pop()
        });
        assert!(mains[0] == mains[1] && mains[0] == mains[2]);
        Ok(())
    }

    /// Constraint 14: a merge that cannot go on changes nothing and warns once, naming the index and why.
    /// The next fold has it made again. Here main holds a tombstone, which no job leaves there.
    #[test]
    fn a_merge_that_cannot_be_made_leaves_the_index_as_it_was() -> TestResult {
        let (mvcc, [name, _]) = built(0);
        let host = TestHost::new(mvcc);
        write(
            &host.mvcc,
            "MATCH (n) WHERE id(n) = 3 SET n.embedding = vecf32([9, 9])",
        );
        seal(&host.mvcc, &name)?;
        let good = VectorSearchGraph::clone(&index(&host.mvcc.read(), &name).index.main);
        let mut broken = good.clone();
        broken.insert_tombstone(1_000);
        commit_write(&host.mvcc, |g| set_main(g, &name, broken));

        let builder = builder_on(&host, Sizing::fixed(1));
        builder.start(1);
        let before = host.mvcc.read();
        merges_on(&builder, &host.mvcc, &name).request();
        wait_for_jobs(&builder);
        assert!(Arc::ptr_eq(&before, &host.mvcc.read()));
        assert_holds(&before, &name, "after the merge failed");
        let warning = "vector index on Node Person.embedding: a merge was not published (main holds a \
                       tombstone). The index answers as before, and the next merge tries again.";
        assert_eq!(mem::take(&mut *host.warnings.lock()), [warning]);

        commit_write(&host.mvcc, |g| set_main(g, &name, good));
        write(&host.mvcc, "MATCH (n) WHERE id(n) = 4 DELETE n");
        FoldJob::request_all(&builder, &host.mvcc, &host.mvcc.read());
        wait_for_jobs(&builder);
        // P is sealed for a query only if no other waits: the merge was made.
        thread::sleep(IDLE);
        FoldJob::request_seal(&builder, &host.mvcc.read(), &name);
        wait_for_jobs(&builder);
        assert_one_graph(&host.mvcc.read(), &name, "after the next fold");
        assert!(host.warnings.lock().is_empty());
        Ok(())
    }

    /// Constraint 14: no merge while the index builds, as the build's next batches go by what the
    /// newer graphs hold. The first comes after its last batch.
    #[test]
    fn nothing_merges_before_the_builds_last_batch() -> TestResult {
        let (mut g, _, [name, _]) = people_on_a_grid(60, 0);
        create_vector_index_on(&mut g, &name, None);
        build_vector_index(&mut g, &name, 20);
        let host = TestHost::new(MvccGraph::from_graph(g));
        // Of these the build has read 3, and not 50.
        write(
            &host.mvcc,
            "MATCH (n) WHERE id(n) IN [3, 50] SET n.embedding = NULL",
        );
        seal(&host.mvcc, &name)?;
        let merges = merges_on(&builder_on(&host, Sizing::fixed(1)), &host.mvcc, &name);
        assert_eq!(merges.step(), Ok(false));
        commit_write(&host.mvcc, |g| build_vector_index(g, &name, usize::MAX));
        assert_eq!(merges.step(), Ok(true));
        let g = host.mvcc.read();
        assert_eq!(index(&g, &name).index.held_ids().len(), 58);
        assert_one_graph(&g, &name, "after the build");
        Ok(())
    }

    /// Constraint 15's first case, on a line of six nodes: two dead nodes in a row cut a search off
    /// from the live ones behind them, until the merge. And a merge of what deletes every node leaves
    /// an empty main, which finds nothing and takes nodes again.
    #[test]
    fn a_merge_brings_back_what_two_dead_nodes_in_a_row_hid() -> TestResult {
        let (mut g, _, [name, _]) = people_on_a_grid(6, 0);
        create_built(&mut g, &name);
        // Each node leads to the next and back, and a search starts at the first.
        let mut main = VectorSearchGraph::clone(&index(&g, &name).index.main);
        main.set_entry_point(0)?;
        for (id, links) in [&[1][..], &[0, 2], &[1, 3], &[2, 4], &[3, 5], &[4]]
            .into_iter()
            .enumerate()
        {
            main.set_links(id as u64, links)?;
        }
        set_main(&mut g, &name, main);
        let host = TestHost::new(MvccGraph::from_graph(g));
        let merges = merges_on(&builder_on(&host, Sizing::fixed(1)), &host.mvcc, &name);
        for (query, [found, held]) in [
            (
                "MATCH (n) WHERE id(n) = 1 SET n.embedding = vecf32([500, 0])
                 WITH count(*) AS moved MATCH (n) WHERE id(n) = 2 DELETE n",
                [2, 5],
            ),
            ("MATCH (n) DELETE n", [0, 0]),
            ("CREATE (:Person {embedding: vecf32([1, 1])})", [1, 1]),
        ] {
            let rows = |g: &Graph| knn(g, &name, &[0.0, 0.0], 10).map(|rows| rows.len());
            assert_eq!(rows(&write(&host.mvcc, query)), Ok(found), "{query}");
            seal(&host.mvcc, &name)?;
            assert_eq!(merges.step(), Ok(true), "{query}");
            assert_eq!(rows(&host.mvcc.read()), Ok(held), "{query}");
            assert_one_graph(&host.mvcc.read(), &name, query);
        }
        Ok(())
    }

    /// Constraints 15 and 16: each KNN beside writes and jobs, against an exact search. Each write
    /// brings nodes on a grid, on a line, or in tight clusters of its own. A search may miss a live node,
    /// but none that a merge has just left to main. With new nodes alone, at M 8, it misses none.
    #[test]
    fn a_search_beside_jobs_misses_no_node_that_a_merge_took_in() -> TestResult {
        const GRID: &str = "[i * 37 % 101, i * 53 % 97]";
        const CLUSTERS: &str = "[i / 50 * 100 + i % 7 * 0.1, i % 50 / 7 * 0.1]";
        let builder = Builder::new(Sizing::fixed(1), Arc::new(LocalHost::default()));
        let mut misses = 0;
        for vector in [GRID, CLUSTERS, "[i, 0]"] {
            for (m, changes) in [(8, false), (16, true), (2, true)] {
                let (mut g, _, [name, _]) = people_on_a_grid(1, 0);
                create_vector_index_with(&mut g, &name, m, None);
                build_vector_index(&mut g, &name, usize::MAX);
                let mvcc = MvccGraph::from_graph(g);
                let mut random = StdRng::seed_from_u64(m as u64);
                for round in 0..60 {
                    let what = format!("{vector}, M {m}, round {round}");
                    let first = round * 25 + 1;
                    write(
                        &mvcc,
                        &format!(
                            "UNWIND range({first}, {first} + 24) AS i
                             CREATE (:Person {{embedding: vecf32({vector})}})"
                        ),
                    );
                    if changes {
                        let (gone, moved) = (round % 23, round % 19);
                        write(
                            &mvcc,
                            &format!("MATCH (n) WHERE id(n) % 23 = {gone} DELETE n"),
                        );
                        write(
                            &mvcc,
                            &format!(
                                "MATCH (n) WHERE id(n) % 19 = {moved} WITH n, {first} * 100 + id(n) AS i
                                 SET n.embedding = vecf32({vector})"
                            ),
                        );
                    }
                    let is_merge = publish_job(&builder, &mvcc, &name, &mut random)?;

                    let g = mvcc.read();
                    let near = [(); 2].map(|()| random.random_range(0..100) as f32);
                    let mut exact = exact_knn(&g, &name, &near);
                    let count = exact.len();
                    let rows = knn(&g, &name, &near, count + 5).map_err(io::Error::other)?;
                    let found: RoaringTreemap = rows.iter().map(|row| row.0).collect();
                    let missed = exact.iter().map(|row| row.0).collect::<RoaringTreemap>() - &found;
                    exact.retain(|row| found.contains(row.0));
                    assert_eq!(rows, exact, "{what}");
                    let index = &index(&g, &name).index;
                    // Only dead nodes on the way hide one: the links of its graph lead to it.
                    for id in &missed {
                        let mut graphs = index.searched_graphs();
                        let graph = graphs.find(|graph| graph.record_set().contains(id));
                        let leads = graph.is_some_and(|graph| reached(graph).contains(id));
                        assert!(leads, "{what}: {id}");
                    }
                    let mut in_main = index.main.record_set();
                    for newer in index.graphs_not_in_main() {
                        in_main -= newer.record_set() | newer.tombstones();
                    }
                    let is_found = !is_merge || missed.is_disjoint(&in_main);
                    assert!(is_found, "{what}: {missed:?}");
                    if !changes {
                        assert!(missed.is_empty(), "{what}: {missed:?}");
                        for k in [1, 10, count] {
                            let rows = knn(&g, &name, &near, k).map_err(io::Error::other)?;
                            assert_eq!(rows.len(), k.min(count), "{what}");
                        }
                    }
                    misses += missed.len();
                }
                seal(&mvcc, &name)?;
                while merges_on(&builder, &mvcc, &name).step()? {}
                let g = mvcc.read();
                let exact = exact_knn(&g, &name, &[0.0; 2]);
                let rows = knn(&g, &name, &[0.0; 2], exact.len()).map_err(io::Error::other)?;
                assert_eq!(rows, exact, "{vector}, M {m}, at the end");
            }
        }
        assert!(misses > 0, "no merge here ends a miss");
        Ok(())
    }

    /// Constraint 19's control: [`random_writes`] would see an abandoned write that skipped the copy
    /// of a block it shares.
    #[test]
    fn an_edit_of_a_shared_block_is_seen_in_the_published_version() {
        let (mvcc, [name, _]) = built(0);
        let before = contents(&mvcc.read(), &name);
        let mut fork = mvcc.fork();
        let entry = VectorIndexVersion::entry_mut(&mut fork.falkordb_index, &name).unwrap();
        entry.index.main_mut().set_links_in_place(1, &[0]);
        drop(fork);
        assert_ne!(contents(&mvcc.read(), &name), before);
    }

    /// A W is frozen at 50,000 entries, each id counted once, and the write goes on in another. Its
    /// queries find what every one of them holds, and its commit publishes them all.
    #[test]
    fn a_write_freezes_its_graph_at_50_000_entries() -> TestResult {
        let (mvcc, [name, _]) = built(0);
        let mut fork = mvcc.fork();
        let own = |g: &Graph| {
            let index = &index(g, &name).index;
            (index.graph_count() - 1, index.own_entries())
        };
        add_tombstones(&mut fork, &name, 1_000_000..1_049_998)?;
        add_tombstones(&mut fork, &name, 1_000_000..1_049_998)?;
        assert_eq!(own(&fork), (1, 49_998));
        let set = |g: &mut Graph, id, to| {
            let query = format!("MATCH (n) WHERE id(n) = {id} SET n.embedding = vecf32({to})");
            run(g, &query);
        };
        for (id, now) in [(1, (1, 49_999)), (2, (1, 50_000)), (3, (2, 50_001))] {
            set(&mut fork, id, "[9, 9]");
            assert_eq!(own(&fork), now);
        }
        add_tombstones(&mut fork, &name, 2_000_000..2_100_000)?;
        assert_eq!(own(&fork), (4, 150_001));
        // Node 1 has an entry in a frozen graph, and gets one in the open W.
        set(&mut fork, 1, "[8, 8]");
        assert_eq!(own(&fork), (4, 150_002));
        assert_holds(&fork, &name, "in the write");
        let g = mvcc.commit_concurrent(fork)?;
        assert_eq!(counts(&g, &name), (5, 150_002));
        assert_eq!(index(&g, &name).index.own_entries(), 0);
        assert_holds(&g, &name, "published");
        Ok(())
    }

    // --- The writer's wait ---

    /// Ids of no entity, for [`add_tombstones`].
    const FIRST: u64 = 1_000_000;
    const SECOND: u64 = 2_000_000;

    /// S in these tests, as main is small, the level from which a write waits the longest, and that wait.
    const S: u64 = 32_768;
    const CAP: u64 = 65_536;
    const LONGEST: Duration = Duration::from_millis(250);

    /// Constraints 4 and 10: a write waits only for entries it added to an index that is built. The
    /// published version is above the cap.
    #[test]
    fn only_a_write_that_adds_entries_to_a_built_index_waits() -> TestResult {
        let (mvcc, names) = built(30);
        for name in &names {
            write_tombstones(&mvcc, name, FIRST..FIRST + CAP)?;
        }
        for (query, expected) in [
            (
                "MATCH (n) WHERE id(n) = 3 SET n.embedding = vecf32([9, 9])",
                LONGEST,
            ),
            ("MATCH (n) WHERE id(n) = 3 SET n.embedding = NULL", LONGEST),
            ("MATCH (n) WHERE id(n) = 3 DETACH DELETE n", LONGEST),
            ("MATCH ()-[r]->() SET r.embedding = vecf32([9, 9])", LONGEST),
            // The vectors they have already.
            ("MATCH (n) SET n.embedding = n.embedding", Duration::ZERO),
            (
                "MATCH ()-[r]->() SET r.embedding = r.embedding",
                Duration::ZERO,
            ),
            ("MATCH (n) SET n.age = 31", Duration::ZERO),
            (
                "CREATE (:Other {embedding: vecf32([9, 9])})",
                Duration::ZERO,
            ),
        ] {
            let mut fork = mvcc.fork();
            run(&mut fork, query);
            assert_eq!(fork.falkordb_index.take_write_wait(), expected, "{query}");
        }

        let [name, _] = &names;
        commit_write(&mvcc, |g| {
            drop_vector_index_on(g, name);
            create_vector_index_on(g, name, None);
        });
        let mut fork = mvcc.fork();
        add_tombstones(&mut fork, name, SECOND..SECOND + CAP)?;
        assert_eq!(index(&fork, name).index.own_entries(), CAP);
        let wait = fork.falkordb_index.take_write_wait();
        assert_eq!(wait, Duration::ZERO, "it builds");
        Ok(())
    }

    /// Constraint 4: the level is what is not in main: the published backlog and the write's own entries.
    #[test]
    fn a_wait_goes_by_the_backlog_and_the_writes_own_entries() -> TestResult {
        let (mvcc, [name, _]) = built(0);
        write_tombstones(&mvcc, &name, FIRST..FIRST + 20_000)?;
        let wait_after = |own: u64| -> TestResult<Duration> {
            let mut fork = mvcc.fork();
            add_tombstones(&mut fork, &name, SECOND..SECOND + own)?;
            Ok(fork.falkordb_index.take_write_wait())
        };
        assert_eq!(wait_after(S - 20_000)?, Duration::ZERO);
        let least = wait_after(S - 20_000 + 1)?;
        assert!(!least.is_zero() && least < LONGEST / 1_000, "{least:?}");
        assert_eq!(wait_after(CAP - 20_000)?, LONGEST);

        write_tombstones(&mvcc, &name, SECOND..SECOND + CAP)?;
        assert_eq!(wait_after(1)?, LONGEST);
        seal(&mvcc, &name)?;
        let host = TestHost::new(Arc::clone(&mvcc));
        let merges = merges_on(&builder_on(&host, Sizing::fixed(1)), &mvcc, &name);
        assert_eq!(merges.step(), Ok(true));
        assert_eq!(wait_after(1)?, Duration::ZERO, "merged");
        Ok(())
    }

    /// A write waits once, the first time it owes a wait, for the index that asks for the longest. The
    /// next write starts anew.
    #[test]
    fn a_write_waits_once() -> TestResult {
        let (mvcc, [nodes, relationships]) = built(30);
        let mut fork = mvcc.fork();
        for (name, ids, expected) in [
            (&relationships, FIRST..FIRST + S, Duration::ZERO),
            (&nodes, FIRST..FIRST + u64::midpoint(S, CAP), LONGEST / 2),
            (&relationships, SECOND..SECOND + CAP, Duration::ZERO),
            (&nodes, SECOND..SECOND + CAP, Duration::ZERO),
        ] {
            add_tombstones(&mut fork, name, ids)?;
            assert_eq!(fork.falkordb_index.take_write_wait(), expected, "{name:?}");
        }
        mvcc.commit(fork)?;
        let mut fork = mvcc.fork();
        add_tombstones(&mut fork, &nodes, FIRST..FIRST + 1)?;
        assert_eq!(fork.falkordb_index.take_write_wait(), LONGEST);
        Ok(())
    }
}

// --- List values: the array tree ---

fn ints(xs: &[i64]) -> Value {
    Value::List(Arc::new(xs.iter().map(|&x| Value::Int(x)).collect()))
}

/// `v IN n.attr`, answered from the column's array tree.
fn contains(
    g: &Graph,
    label: &ArcStr,
    attr: &ArcStr,
    v: i64,
) -> Vec<u64> {
    g.falkordb_index
        .column(EntityType::Node, label, attr)
        .unwrap()
        .array_contains(&Value::Int(v))
        .collect()
}

/// A value changing kind — scalar, list, scalar — through the real SET path, one unit of work
/// each. Every transition stages a remove from one tree and an add to the other; a remove routed
/// to the wrong tree would leave a tuple behind that the scalar path never rechecks.
#[test]
fn a_value_changing_kind_moves_between_trees() {
    let (mut g, label, attr, ids) = graph_with_index(1);
    let n = ids[0];

    set_attr(&mut g, n, &attr, Value::Int(1));
    assert_eq!(range_scan(&g, &label, &attr, 1, 1), vec![n]);
    assert_eq!(contains(&g, &label, &attr, 1), [] as [u64; 0]);

    set_attr(&mut g, n, &attr, ints(&[1, 2]));
    assert!(
        range_scan(&g, &label, &attr, 1, 1).is_empty(),
        "the scalar tuple must be gone, not shadowed"
    );
    assert_eq!(contains(&g, &label, &attr, 1), vec![n]);
    assert_eq!(contains(&g, &label, &attr, 2), vec![n]);

    set_attr(&mut g, n, &attr, ints(&[2]));
    assert!(
        contains(&g, &label, &attr, 1).is_empty(),
        "a dropped element"
    );
    assert_eq!(contains(&g, &label, &attr, 2), vec![n]);

    set_attr(&mut g, n, &attr, Value::Int(2));
    assert_eq!(range_scan(&g, &label, &attr, 2, 2), vec![n]);
    assert!(
        contains(&g, &label, &attr, 2).is_empty(),
        "the same key crossing back must leave the array tree"
    );
}

/// Both transitions inside ONE unit of work, so they meet in one buffer: `SET n.v = [1, 2]`
/// then `DELETE n`, on a node whose `v` was the scalar `1`. The buffer holds a scalar remove of
/// `(1, n)` and array adds then removes of `(1, n)` and `(2, n)` — the same `(key, id)` in both
/// trees. Collapsing without the kind would let one tree's change decide the other's.
#[test]
fn a_kind_change_and_a_delete_in_one_batch_leave_nothing() -> TestResult {
    let (mut g, label, attr, ids) = graph_with_index(2);
    set_attr(&mut g, ids[0], &attr, Value::Int(1));
    set_attr(&mut g, ids[1], &attr, ints(&[1]));

    let aid = g.get_or_create_node_attr_id(&attr);
    let mut attrs = FxHashMap::default();
    attrs.insert(ids[0], vec![(aid, ints(&[1, 2]))]);
    let mut writes = IndexDocs::default();
    g.set_nodes_attributes(&attrs, &mut writes).unwrap();
    let mut del = RoaringTreemap::new();
    del.insert(ids[0]);
    g.delete_nodes(&del, &mut writes).unwrap();
    g.apply_index_writes(&mut writes)?;

    assert_eq!(range_scan(&g, &label, &attr, 0, 10), [] as [u64; 0]);
    assert_eq!(
        contains(&g, &label, &attr, 1),
        vec![ids[1]],
        "only the untouched list node is left"
    );
    assert_eq!(contains(&g, &label, &attr, 2), [] as [u64; 0]);
    Ok(())
}

/// Indexer batches carry the array half, and so does the RDB-load populate, which builds through
/// the same one-batch path. Writes land between batches behind and ahead of the cursor, changing
/// values' kind both ways and deleting a list-valued node; the column then matches a one-pass
/// build of the final graph in both trees. A batch that dropped the array half, or a write
/// collapsed without its kind, leaves a tuple in the wrong tree or none at all.
#[test]
fn batched_build_carries_list_values_under_concurrent_writes() {
    let attr = ArcStr::from("v");
    let (mut g, label, ids) = people_with(&attr, &[1, 0, 0, 0, 4, 0]);
    // Before the index exists, so the batches are their only way in.
    set_attr(&mut g, ids[1], &attr, ints(&[1, 2]));
    set_attr(&mut g, ids[2], &attr, ints(&[2, 3]));
    set_attr(&mut g, ids[3], &attr, ints(&[3]));
    set_attr(&mut g, ids[5], &attr, ints(&[4, 5]));
    create_index_on(&mut g, &label, &attr);

    // The first batch indexes ids[0] (scalar 1) and ids[1] ([1, 2]), and stops at ids[2].
    assert!(graph_writes::run_indexer_batch(&mut g, 2));
    assert_eq!(range_scan(&g, &label, &attr, 0, 10), vec![ids[0]]);
    assert_eq!(contains(&g, &label, &attr, 2), vec![ids[1]]);
    assert!(
        matches!(
            g.falkordb_index.query_column(
                EntityType::Node,
                &label,
                &IndexQuery::ArrayContains {
                    key: attr.clone(),
                    value: Value::Int(2),
                },
            ),
            Some(Err(_))
        ),
        "a read that reaches a Building column scans, not an unservable predicate"
    );

    // Behind the cursor: ids[0] goes 1 -> [1, 6] and ids[1] goes [1, 2] -> 2. Ahead of it:
    // ids[2] is deleted, ids[3] goes [3] -> [7], and ids[5] goes [4, 5] -> 5.
    set_attr(&mut g, ids[0], &attr, ints(&[1, 6]));
    set_attr(&mut g, ids[1], &attr, Value::Int(2));
    let mut del = RoaringTreemap::new();
    del.insert(ids[2]);
    applied!(g, |w| g.delete_nodes(&del, &mut w)).unwrap();
    set_attr(&mut g, ids[3], &attr, ints(&[7]));
    set_attr(&mut g, ids[5], &attr, Value::Int(5));
    assert_eq!(range_scan(&g, &label, &attr, 0, 10), vec![ids[1]]);
    assert_eq!(contains(&g, &label, &attr, 1), vec![ids[0]]);
    assert!(
        contains(&g, &label, &attr, 2).is_empty(),
        "ids[1] is a scalar now, and ids[2] was never reached"
    );

    build_to_end(&mut g, 2);
    let values = [1, 2, 3, 4, 5, 6, 7];
    let want = one_pass(&g, EntityType::Node, &label, &attr, &values);
    assert_eq!(
        want.2,
        vec![
            (1, vec![ids[0]]),
            (2, vec![]),
            (3, vec![]),
            (4, vec![]),
            (5, vec![]),
            (6, vec![ids[0]]),
            (7, vec![ids[3]]),
        ],
        "the oracle itself: only the two lists left"
    );
    assert_eq!(contents(&g, EntityType::Node, &label, &attr, &values), want);

    // RDB load: the populate rebuilds the column from scratch, through one batch.
    let field = Field::new(CString::new(attr.as_str()).unwrap(), IndexType::Range, None);
    let fields = HashMap::from([(attr.clone(), vec![Arc::new(field)])]);
    graph_writes::populate(&mut g, EntityType::Node, &label, &fields);
    assert_eq!(
        g.falkordb_index
            .column_state(EntityType::Node, &label, &attr),
        Some(BuildState::Ready)
    );
    assert_eq!(contents(&g, EntityType::Node, &label, &attr, &values), want);
}

/// For each of `queries` on `:label` nodes, what the scan standing in for a building column keeps
/// at every cursor of a build in batches of two (`(query, kept)`, ids sorted), and then, with the
/// column built, what the column answers (ids sorted, by query). The scan has to keep exactly
/// what the built column answers: the planner drops the predicate it hands an index scan, so
/// nothing else checks the scan's rows.
fn building_scans_and_built_answers(
    g: &mut Graph,
    label: &ArcStr,
    queries: &[IndexQuery<Value>],
) -> (Vec<(usize, Vec<u64>)>, Vec<Vec<u64>>) {
    let labels: OrderSet<ArcStr> = std::iter::once(label.clone()).collect();
    let mut kept = Vec::new();
    loop {
        for (i, q) in queries.iter().enumerate() {
            if let Some(Err(scan_filter)) = g.query_index_nodes(label, q) {
                let scan_filter = scan_filter
                    .resolve(|attr| g.get_node_attribute_id(attr).map(|attr| attr as u16))
                    .expect("registered");
                let mut ids: Vec<u64> = g
                    .get_nodes(&labels, 0)
                    .filter(|&id| g.node_matches(id, &scan_filter))
                    .map(u64::from)
                    .collect();
                ids.sort_unstable();
                kept.push((i, ids));
            }
        }
        if !g.falkordb_index.has_building_columns() {
            break;
        }
        graph_writes::run_indexer_batch(g, 2);
    }
    let built = queries
        .iter()
        .enumerate()
        .map(|(i, q)| match g.query_index_nodes(label, q) {
            Some(Ok(rows)) => {
                let mut ids: Vec<u64> = rows.map(u64::from).collect();
                ids.sort_unstable();
                ids
            }
            _ => panic!("query {i}: a built column serves it"),
        })
        .collect();
    (kept, built)
}

/// While a column is building, `v IN n.attr` is answered by a scan, and the scan keeps exactly the
/// nodes whose list the built column answers with: a list holding the number, never a scalar
/// equal to it. And `n.attr = v` keeps the scalar, never a list holding `v`. A scan that checked a
/// list value as one number would keep no list at all, answering `1 IN n.v` with nothing.
#[test]
fn a_building_columns_scan_keeps_what_the_array_tree_answers() {
    let attr = ArcStr::from("v");
    let (mut g, label, ids) = people_with(&attr, &[1, 0, 0, 3, 0, 0, 5]);
    set_attr(&mut g, ids[1], &attr, ints(&[1, 2]));
    set_attr(&mut g, ids[2], &attr, ints(&[2, 3]));
    set_attr(&mut g, ids[4], &attr, ints(&[3]));
    set_attr(
        &mut g,
        ids[5],
        &attr,
        Value::List(Arc::new(
            [
                Value::Int(5),
                Value::String(ArcStr::from("x")),
                Value::Int(1),
            ]
            .into_iter()
            .collect(),
        )),
    );
    create_index_on(&mut g, &label, &attr);
    let probe = |v: i64| IndexQuery::ArrayContains {
        key: attr.clone(),
        value: Value::Int(v),
    };
    let queries = [
        probe(1),
        probe(2),
        probe(3),
        probe(5),
        probe(9),
        eq(&attr, 1),
        eq(&attr, 3),
    ];

    let (kept, built) = building_scans_and_built_answers(&mut g, &label, &queries);
    assert_eq!(
        built,
        vec![
            vec![ids[1], ids[5]],
            vec![ids[1], ids[2]],
            vec![ids[2], ids[4]],
            vec![ids[5]],
            vec![],
            vec![ids[0]],
            vec![ids[3]],
        ],
        "the built column itself"
    );
    for i in 0..queries.len() {
        assert!(
            kept.iter().filter(|(j, _)| *j == i).count() >= 2,
            "query {i}: scanned at more than one cursor"
        );
    }
    for (i, scanned) in kept {
        assert_eq!(scanned, built[i], "query {i}");
    }
}

/// `query_column` serves `v IN n.attr` from the array tree and `n.attr = v` from the scalar tree,
/// and declines a probe no kind can represent.
#[test]
fn array_contains_is_routed_to_the_array_tree() {
    let (mut g, label, attr, ids) = graph_with_index(3);
    set_attr(&mut g, ids[0], &attr, Value::Int(5));
    set_attr(&mut g, ids[1], &attr, ints(&[5, 6]));
    let strings = |xs: &[&str]| {
        Value::List(Arc::new(
            xs.iter().map(|x| Value::String(ArcStr::from(*x))).collect(),
        ))
    };
    set_attr(&mut g, ids[2], &attr, strings(&["x", "y"]));
    let probe = |v: Value| IndexQuery::ArrayContains {
        key: attr.clone(),
        value: v,
    };
    let rows =
        |q: &IndexQuery<Value>| match g.falkordb_index.query_column(EntityType::Node, &label, q) {
            Some(Ok(r)) => Some(r.collect::<Vec<_>>()),
            Some(Err(_)) => panic!("the column is Ready"),
            None => None,
        };
    assert_eq!(rows(&probe(Value::Int(5))), Some(vec![ids[1]]));
    assert_eq!(rows(&eq(&attr, 5)), Some(vec![ids[0]]));
    assert_eq!(
        rows(&probe(Value::String(ArcStr::from("x")))),
        Some(vec![ids[2]]),
        "a string probe reads the tag kind's array tree"
    );
    assert_eq!(
        rows(&probe(Value::String(ArcStr::from("z")))),
        Some(vec![]),
        "a string no list holds"
    );
    assert_eq!(
        rows(&probe(Value::Point(crate::runtime::value::Point::new(
            1.0, 2.0
        )))),
        None,
        "no kind indexes a point inside a list"
    );
}

// --- Conjunctions while a column is building ---

/// While columns are building, a conjunction is answered by a scan, and the scan keeps exactly
/// what the built columns answer: on one attribute, the folded window; across attributes, the
/// entities every attribute's window admits; and with an `= null` member or a null bound,
/// nothing, as `= null` holds for nothing. A scan that checked only one attribute of a
/// cross-attribute conjunction would keep rows the other excludes.
#[test]
fn a_building_columns_scan_keeps_what_a_conjunction_answers() {
    let (a, b) = (ArcStr::from("a"), ArcStr::from("b"));
    let (mut g, label, ids) = people_with(&a, &[1, 1, 2, 2, 1, 3, 1]);
    for (i, &id) in ids.iter().enumerate() {
        set_attr(&mut g, id, &b, Value::Int(10 * (i as i64 + 1)));
    }
    create_index_on(&mut g, &label, &a);
    create_index_on(&mut g, &label, &b);
    let range = |key: &ArcStr, min: Option<i64>, max: Option<i64>| IndexQuery::Range {
        key: key.clone(),
        min: min.map(Value::Int),
        max: max.map(Value::Int),
        include_min: true,
        include_max: true,
    };
    let null = |key: &ArcStr| IndexQuery::Equal {
        key: key.clone(),
        value: Value::Null,
    };
    let null_bound = |key: &ArcStr| IndexQuery::Range {
        key: key.clone(),
        min: Some(Value::Null),
        max: Some(Value::Int(50)),
        include_min: true,
        include_max: true,
    };
    let queries = [
        IndexQuery::And(vec![eq(&a, 1), range(&a, Some(1), None)]),
        IndexQuery::And(vec![eq(&a, 1), range(&b, Some(21), None)]),
        IndexQuery::And(vec![eq(&a, 1), null(&a)]),
        IndexQuery::And(vec![null(&a), eq(&b, 10)]),
        IndexQuery::And(vec![eq(&a, 1), null_bound(&a)]),
        IndexQuery::And(vec![eq(&a, 1), null_bound(&b)]),
        IndexQuery::And(vec![range(&a, Some(1), Some(2)), eq(&b, 30)]),
        IndexQuery::And(vec![
            IndexQuery::And(vec![eq(&a, 2)]),
            range(&b, None, Some(40)),
        ]),
    ];

    let (kept, built) = building_scans_and_built_answers(&mut g, &label, &queries);
    assert_eq!(
        built,
        vec![
            vec![ids[0], ids[1], ids[4], ids[6]],
            vec![ids[4], ids[6]],
            vec![],
            vec![],
            vec![],
            vec![],
            vec![ids[2]],
            vec![ids[2], ids[3]],
        ],
        "the built columns themselves"
    );
    for i in 0..queries.len() {
        assert!(
            kept.iter().filter(|(j, _)| *j == i).count() >= 2,
            "query {i}: scanned at more than one cursor"
        );
    }
    for (i, scanned) in kept {
        assert_eq!(scanned, built[i], "query {i}");
    }
}

/// Writes that the host replays from a log as it loads, on an index of nodes and one of relationships.
#[cfg(feature = "vector-index")]
mod replayed_writes {
    use super::*;
    use std::io::Error;

    /// A replayed write that sets the vector, or removes it, of each entity of index `id` in `changes`.
    fn replay(
        mvcc: &Arc<MvccGraph>,
        id: &IndexId,
        changes: &[(u64, Option<[f32; 4]>)],
    ) -> TestResult {
        let (mut g, mut docs) = (mvcc.fork(), IndexDocs::default());
        let IndexId::Vector(entity, (_, attribute)) = id else {
            return Ok(());
        };
        let nodes = *entity == EntityType::Node;
        let attribute = if nodes {
            g.get_or_create_node_attr_id(attribute)
        } else {
            g.get_or_create_rel_attr_id(attribute)
        };
        let vector = |floats: [f32; 4]| Value::VecF32(SharedVector::new(&floats));
        let changes = changes.iter().map(|&(id, floats)| {
            let value = floats.map_or(Value::Null, vector);
            (id, vec![(attribute, value)])
        });
        let changes = changes.collect();
        if nodes {
            g.set_nodes_attributes(&changes, &mut docs)
        } else {
            g.set_relationships_attributes(&changes, &mut docs)
        }
        .map_err(Error::other)?;
        // What `Graph::apply_index_writes` does for the module's host.
        g.falkordb_index.leave_to_builds(&mut docs.native);
        g.apply_index_writes(&mut docs)?;
        mvcc.commit(g)?;
        Ok(())
    }

    /// The index `id` once `job` has built it: the ids it holds, and its graphs not folded yet.
    fn built(
        host: &TestHost,
        id: &IndexId,
    ) -> Option<(RoaringTreemap, usize)> {
        let g = host.mvcc.read();
        let (building, index) = vector_index(&g, id)?;
        (!building).then(|| (index.held_ids(), index.graphs_not_in_main().count()))
    }

    /// Constraint 11: no build starts during a replay, as a replayed write leaves it no change to catch
    /// up on.
    #[test]
    fn a_build_starts_once_the_replay_is_over() -> TestResult {
        let (host, indexes) = vectors_building(50);
        let builder = builder_on(&host, Sizing::fixed(100));
        builder.set_replaying(true);
        start_vector_builds(&builder, &host, 1);
        // The builder's one worker has come to the end of its queue.
        let (send, queue_ran) = mpsc::channel();
        builder.spawn(move || _ = send.send(()));
        queue_ran.recv()?;
        for (id, _) in &indexes {
            assert_eq!(host.mvcc.read().index_build_read(id), Some(0), "{id:?}");
            replay(&host.mvcc, id, &[(1, None), (10, Some([0.5; 4]))])?;
        }
        builder.set_replaying(false);
        for (id, mut held) in indexes {
            wait_until("the build", || built(&host, &id).is_some());
            held.remove(1);
            held.insert(10);
            assert_eq!(built(&host, &id), Some((held, 0)), "{id:?}");
        }
        assert_eq!(*host.warnings.lock(), [] as [String; 0]);
        Ok(())
    }

    /// An index on an empty label is built. The first vector that a replay adds starts its build.
    #[test]
    fn a_replayed_vector_starts_the_build_of_an_empty_index() -> TestResult {
        let attribute = ArcStr::from("embedding");
        let (mut g, person, nodes) = people_with(&attribute, &[0; 3]);
        let knows = ArcStr::from("KNOWS");
        add_edges(&mut g, &knows, &attribute, &nodes, &nodes, 0);
        let options = VectorIndexOptions {
            dimension: 4,
            ..VectorIndexOptions::default()
        };
        let indexes = [
            (EntityType::Node, person),
            (EntityType::Relationship, knows),
        ];
        let indexes = indexes.map(|(entity, label)| {
            let key = (label, attribute.clone());
            g.falkordb_index
                .create_vector_index(entity, key.clone(), &options, false);
            IndexId::Vector(entity, key)
        });
        let host = TestHost::new(MvccGraph::from_graph(g));
        for id in indexes {
            let created = host.mvcc.read();
            replay(&host.mvcc, &id, &[(0, Some([0.5; 4]))])?;
            let to_build = host.mvcc.read().indexes_to_build_since(Some(&created));
            assert_eq!(to_build, [(id.clone(), generation_of(&host, &id))]);
            // a later write starts no second build
            let building = host.mvcc.read();
            replay(&host.mvcc, &id, &[(2, Some([1.5; 4]))])?;
            let to_build = host.mvcc.read().indexes_to_build_since(Some(&building));
            assert_eq!(to_build, [], "{id:?}");
            assert_eq!(
                job_on(&host, &id, Sizing::fixed(100)).step(),
                Step::Done,
                "{id:?}"
            );
            let held = RoaringTreemap::from([0, 2]);
            assert_eq!(built(&host, &id), Some((held, 0)), "{id:?}");
        }
        Ok(())
    }
}
