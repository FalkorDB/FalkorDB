//! How graph writes reach the native index.
//!
//! [`Graph`] calls one function here per write it makes: which entities changed, and how. This
//! module decides what that means for the index: which `(label, attr)` columns an entity belongs
//! to, which values come out and which go in, and how a new column is filled from the live
//! graph. The graph knows nothing about columns, and the index never keeps a reference to the
//! graph.
//!
//! Each write function only reads the graph. It works out which entries come out and which go
//! in, and returns them as [`IndexChanges`]; it keeps no state. The graph's write method that
//! called it stages them for its unit of work, whose owner applies them once, where it publishes
//! RediSearch's documents (see [`pending_writes`](super::pending_writes)), so the index changes
//! once per unit of work and not once per write call.
//!
//! A vector index takes part in the same way, with one difference: what is staged for it is only
//! which entities go in and which come out. Applying the changes reads the vectors the entities have
//! then.
//!
//! The graph calls each function **before** it changes anything itself, so the old values,
//! labels and types are still there to read: the B-tree is keyed by `(value, id)`, so removing an
//! entry needs its exact value. The buffer is applied after the graph writes, to the same private
//! version. A write that is refused afterwards drops the whole private version, index included,
//! and nothing was published.
//!
//! INVARIANT: every graph path that changes an indexed attribute, a node's labels, or an
//! entity's existence must call a function here. A path that skips one leaves a stale entry
//! behind, and it comes back as a wrong row once its id is reused. The edge read's endpoint
//! lookup hides only edges that are deleted and not yet reused.

use arcstr::ArcStr;
use std::cell::RefCell;
use std::collections::HashMap;
use std::sync::Arc;

use roaring::RoaringTreemap;
use rustc_hash::FxHashMap;

use crate::entity_type::EntityType;
use crate::graph::graph::{DeletedNodeLabel, Graph, LabelId, NodeId, RelationshipId, TypeId};
use crate::index::{Field, IndexType};
use crate::runtime::value::Value;

use super::falkordb_index::{BuildCursor, IndexColumn, IndexKey};
use super::online_build::Workers;
use super::pending_writes::IndexChanges;
use super::tuples::EncodedTuples;
use super::versioned::IndexId;

/// What one write call stages, made by [`stage`]: the changes so far, and which label (node) or
/// type (edge) ids have some column or vector index, asked of the index once per id the call
/// touches.
///
/// An entity under no indexed label then costs no attribute reads and no column lookups. Without
/// it, a graph with one index anywhere pays, for every entity written, a column lookup per
/// attribute and label that can only find nothing. Asking only about the ids the write touches
/// keeps a small write's cost independent of how many columns other labels have. Holds the graph
/// for the length of the call.
struct Staging<'g> {
    g: &'g Graph,
    entity: EntityType,
    /// The answer for each label or type id this call has asked about: a handful per write,
    /// whatever ids the schema has reached.
    indexed: RefCell<FxHashMap<usize, bool>>,
    changes: IndexChanges,
}

impl<'g> Staging<'g> {
    fn new(
        g: &'g Graph,
        entity: EntityType,
    ) -> Self {
        Self {
            g,
            entity,
            indexed: RefCell::new(FxHashMap::default()),
            changes: IndexChanges::new(entity),
        }
    }

    /// Whether label or type `id` has some column or vector index. An id the schema does not have
    /// yet has none.
    fn indexed(
        &self,
        id: usize,
    ) -> bool {
        *self.indexed.borrow_mut().entry(id).or_insert_with(|| {
            let names = match self.entity {
                EntityType::Node => self.g.get_labels(),
                EntityType::Relationship => self.g.get_types(),
            };
            names
                .get(id)
                .is_some_and(|name| self.g.falkordb_index.label_indexed(self.entity, name))
        })
    }

    /// The name of label or type `id`.
    fn name(
        &self,
        id: usize,
    ) -> &'g ArcStr {
        match self.entity {
            EntityType::Node => &self.g.get_labels()[id],
            EntityType::Relationship => &self.g.get_types()[id],
        }
    }

    /// Stage `value` of `attr` going into column `(label, attr)` for entity `id`, if there is
    /// such a column and it indexes `value`.
    fn add(
        &mut self,
        label: &ArcStr,
        attr: &ArcStr,
        value: &Value,
        id: u64,
    ) {
        self.changes
            .add(&self.g.falkordb_index, label, attr, value, id);
    }

    /// As [`add`](Self::add), coming out.
    fn remove(
        &mut self,
        label: &ArcStr,
        attr: &ArcStr,
        value: &Value,
        id: u64,
    ) {
        self.changes
            .remove(&self.g.falkordb_index, label, attr, value, id);
    }

    /// Node `id`'s current attributes going into (`add`) or out of label `label_id`'s columns, and
    /// no other label's: a label add or remove changes only that label's columns.
    fn node_under_label(
        &mut self,
        id: u64,
        label_id: usize,
        add: bool,
    ) {
        let label = self.name(label_id);
        for (attr, value) in self.g.get_node_all_attrs(NodeId::from(id)) {
            // A column takes an entry it has and stays the same. A vector index would insert the
            // vector again. A node created in this write gets its labels before its attributes, so
            // its labels are not read.
            #[cfg(feature = "vector-index")]
            if add
                && matches!(value, Value::VecF32(_))
                && self
                    .g
                    .falkordb_index
                    .has_vector_index(self.entity, label, &attr)
                && self.g.node_has_label_id(id.into(), LabelId(label_id))
            {
                continue;
            }
            if add {
                self.add(label, &attr, &value, id);
            } else {
                self.remove(label, &attr, &value, id);
            }
        }
    }
}

/// The changes `body` stages for entities of kind `entity`: none, without running it, when no
/// column or vector index is on that kind at all. Every write function below is one call of this.
fn stage(
    g: &Graph,
    entity: EntityType,
    body: impl FnOnce(&mut Staging<'_>),
) -> IndexChanges {
    if !g.falkordb_index.has_indexes(entity) {
        return IndexChanges::new(entity);
    }
    let mut staging = Staging::new(g, entity);
    body(&mut staging);
    staging.changes
}

// ---- Nodes ----

/// SET on existing nodes: remove each written attribute's old value and add the new one, under
/// every label the node carries.
///
/// Called before the graph overwrites the attributes, while the old value is still readable.
/// Several SETs of one attribute in a transaction reach here already collapsed to
/// `(first old, final new)`.
#[allow(
    clippy::implicit_hasher,
    reason = "every caller passes the graph's own maps"
)]
pub fn node_attrs_set(
    g: &Graph,
    attrs: &FxHashMap<u64, Vec<(u16, Value)>>,
) -> IndexChanges {
    stage(g, EntityType::Node, |s| {
        let mut labels = Vec::new();
        for (&id, written) in attrs {
            node_label_ids_into(g, id, &mut labels);
            labels.retain(|label_id| s.indexed(label_id.0));
            if labels.is_empty() {
                continue;
            }
            for (attr_id, new_value) in written {
                let Some(attr) = g.node_attr_name(*attr_id) else {
                    continue;
                };
                // Hoisted out of the label loop: the old value does not depend on the label.
                let old = g.get_node_attribute_by_idx(NodeId::from(id), *attr_id);
                if same_vector(old.as_ref(), new_value) {
                    continue;
                }
                for label_id in &labels {
                    let label = s.name(label_id.0);
                    if let Some(old) = &old {
                        s.remove(label, &attr, old, id);
                    }
                    s.add(label, &attr, new_value, id);
                }
            }
        }
    })
}

/// The replica's CREATE_NODE and UPDATE_NODE: node `ids[i]` takes
/// `rows[i * attr_ids.len() + j]` for attribute `attr_ids[j]`, under the labels in `label_ids`.
/// As in [`node_attrs_set`], called before the overwrite.
///
/// The labels are the record's, not read from the label matrix: the record states the labels
/// the primary indexed under, and that is what this index must hold too. A created node has no
/// old values, so it only adds.
pub fn node_rows_set(
    g: &Graph,
    ids: &[u64],
    label_ids: &[u64],
    attr_ids: &[u16],
    rows: &[Value],
) -> IndexChanges {
    stage(g, EntityType::Node, |s| {
        let labels: Vec<&ArcStr> = label_ids
            .iter()
            .map(|&label_id| label_id as usize)
            .filter(|&label_id| s.indexed(label_id))
            .map(|label_id| s.name(label_id))
            .collect();
        if labels.is_empty() || attr_ids.is_empty() {
            return;
        }
        let attrs: Vec<Option<ArcStr>> = attr_ids.iter().map(|&a| g.node_attr_name(a)).collect();
        for (&id, row) in ids.iter().zip(rows.chunks_exact(attr_ids.len())) {
            for ((&attr_id, attr), new_value) in attr_ids.iter().zip(&attrs).zip(row) {
                let Some(attr) = attr else {
                    continue;
                };
                let old = g.get_node_attribute_by_idx(NodeId::from(id), attr_id);
                if same_vector(old.as_ref(), new_value) {
                    continue;
                }
                for label in &labels {
                    if let Some(old) = &old {
                        s.remove(label, attr, old, id);
                    }
                    s.add(label, attr, new_value, id);
                }
            }
        }
    })
}

/// Nodes created in this transaction: every attribute is an add, under the labels in
/// `new_labels`.
///
/// Labels come from `new_labels` and never from the label matrix. Reading the matrix would force
/// the delta merge that the graph hands the labels over to avoid.
#[allow(
    clippy::implicit_hasher,
    reason = "every caller passes the graph's own maps"
)]
pub fn new_node_attrs(
    g: &Graph,
    attrs: &FxHashMap<u64, Vec<(u16, Value)>>,
    new_labels: &FxHashMap<u64, Vec<u64>>,
) -> IndexChanges {
    stage(g, EntityType::Node, |s| {
        let mut labels: Vec<&ArcStr> = Vec::new();
        for (&id, written) in attrs {
            let Some(label_ids) = new_labels.get(&id) else {
                continue; // no labels this transaction, so nothing routes to a column
            };
            labels.clear();
            labels.extend(
                label_ids
                    .iter()
                    .map(|&label_id| label_id as usize)
                    .filter(|&label_id| s.indexed(label_id))
                    .map(|label_id| s.name(label_id)),
            );
            if labels.is_empty() {
                continue;
            }
            for (attr_id, value) in written {
                let Some(attr) = g.node_attr_name(*attr_id) else {
                    continue;
                };
                for label in &labels {
                    s.add(label, &attr, value, id);
                }
            }
        }
    })
}

/// Bulk-loaded nodes (`GRAPH.BULK`): every attribute is an add, under `label_ids`, the label set
/// the bulk token applies to every row. As in [`new_node_attrs`], the label matrix is not read.
pub fn bulk_node_attrs(
    g: &Graph,
    rows: &[(u64, Vec<(u16, Value)>)],
    label_ids: &[LabelId],
) -> IndexChanges {
    stage(g, EntityType::Node, |s| {
        let labels: Vec<&ArcStr> = label_ids
            .iter()
            .filter(|label_id| s.indexed(label_id.0))
            .map(|label_id| s.name(label_id.0))
            .collect();
        if labels.is_empty() {
            return;
        }
        for (id, written) in rows {
            for (attr_id, value) in written {
                let Some(attr) = g.node_attr_name(*attr_id) else {
                    continue;
                };
                for label in &labels {
                    s.add(label, &attr, value, *id);
                }
            }
        }
    })
}

/// SET `:Label`: each `(label_rows[i], label_cols[i])` node gains a label, so its current
/// attributes go into that label's columns.
///
/// Called before the graph writes the labels: a vector of a node that has the label already is staged
/// for no vector index.
///
/// A node created in this transaction has no attributes yet (they are imported after its
/// labels), so it adds nothing here. [`new_node_attrs`] indexes it.
pub fn labels_added(
    g: &Graph,
    label_rows: &[u64],
    label_cols: &[u64],
) -> IndexChanges {
    stage(g, EntityType::Node, |s| {
        for (&id, &label_id) in label_rows.iter().zip(label_cols) {
            if s.indexed(label_id as usize) {
                s.node_under_label(id, label_id as usize, true);
            }
        }
    })
}

/// The replica's label add: every node in `ids` gains every label in `label_ids`. As
/// [`labels_added`], with the pairs left as a product.
pub fn labels_product_added(
    g: &Graph,
    ids: &[u64],
    label_ids: &[u64],
) -> IndexChanges {
    stage(g, EntityType::Node, |s| {
        for &label_id in label_ids {
            if s.indexed(label_id as usize) {
                for &id in ids {
                    s.node_under_label(id, label_id as usize, true);
                }
            }
        }
    })
}

/// REMOVE `:Label`: each `(label_rows[i], label_cols[i])` node loses a label, so its attributes
/// come out of that label's columns.
///
/// Without this the entries orphan, and come back as wrong rows when the id is reused.
///
/// The node comes out of the label's vector indexes whatever its attributes are now: on a replica
/// they are already those the write leaves, and may hold a vector no more. An effects buffer has the
/// update before the label's removal, and the update names only the labels the node keeps.
pub fn labels_removed(
    g: &Graph,
    label_rows: &[u64],
    label_cols: &[u64],
) -> IndexChanges {
    stage(g, EntityType::Node, |s| {
        for (&id, &label_id) in label_rows.iter().zip(label_cols) {
            if s.indexed(label_id as usize) {
                s.node_under_label(id, label_id as usize, false);
                #[cfg(feature = "vector-index")]
                s.changes
                    .out_of_vector_indexes(&g.falkordb_index, s.name(label_id as usize), id);
            }
        }
    })
}

/// DELETE: remove every indexed value of each deleted node, under each of its indexed labels.
///
/// `labels` are the deleted nodes' `(node, label)` pairs, grouped by node, as
/// [`Graph::delete_nodes`] collects them for its own teardown, so the label matrix is read once
/// for both and not again per node here. Called while the attributes are still there. A node none
/// of whose labels is indexed is skipped without reading its attributes.
pub fn nodes_deleted(
    g: &Graph,
    labels: &[DeletedNodeLabel],
) -> IndexChanges {
    stage(g, EntityType::Node, |s| {
        let mut under: Vec<&ArcStr> = Vec::new();
        for node in labels.chunk_by(|a, b| a.node == b.node) {
            under.clear();
            under.extend(
                node.iter()
                    .filter(|pair| s.indexed(pair.label as usize))
                    .map(|pair| s.name(pair.label as usize)),
            );
            if under.is_empty() {
                continue;
            }
            let id = node[0].node;
            for (attr, value) in g.get_node_all_attrs(NodeId::from(id)) {
                for label in &under {
                    s.remove(label, &attr, &value, id);
                }
            }
        }
    })
}

// ---- Relationships ----
//
// An edge column stores `(value, edge_id)`. The read recovers `(src, dst)` from the graph's own
// `edge_id → (src, dst)` reverse index, so nothing here tracks endpoints. An edge has exactly one
// type, fixed at creation, so unlike a node's labels there is no type-change path. Routing is a
// single `(type, attr)` lookup.

/// SET on existing edges: remove each written attribute's old value and add the new one. Called
/// before the graph overwrites the attributes, as for [`node_attrs_set`].
#[allow(
    clippy::implicit_hasher,
    reason = "every caller passes the graph's own maps"
)]
pub fn edge_attrs_set(
    g: &Graph,
    attrs: &FxHashMap<u64, Vec<(u16, Value)>>,
) -> IndexChanges {
    edge_attrs_set_with(g, attrs, None)
}

/// [`edge_attrs_set`] for edges all of type `type_id`: the replica's UPDATE_EDGE, where one
/// record is one type. Taking the type saves a type-matrix scan per edge.
#[allow(
    clippy::implicit_hasher,
    reason = "every caller passes the graph's own maps"
)]
pub fn edge_attrs_set_of_type(
    g: &Graph,
    type_id: TypeId,
    attrs: &FxHashMap<u64, Vec<(u16, Value)>>,
) -> IndexChanges {
    edge_attrs_set_with(g, attrs, Some(type_id))
}

/// `type_id` is the edges' shared type when the caller knows it; `None` looks it up per edge.
#[allow(
    clippy::implicit_hasher,
    reason = "every caller passes the graph's own maps"
)]
fn edge_attrs_set_with(
    g: &Graph,
    attrs: &FxHashMap<u64, Vec<(u16, Value)>>,
    type_id: Option<TypeId>,
) -> IndexChanges {
    stage(g, EntityType::Relationship, |s| {
        if type_id.is_some_and(|type_id| !s.indexed(type_id.0)) {
            return;
        }
        for (&id, written) in attrs {
            if written.is_empty() {
                continue;
            }
            let type_id =
                type_id.unwrap_or_else(|| g.get_relationship_type_id(RelationshipId::from(id)));
            if !s.indexed(type_id.0) {
                continue;
            }
            let type_name = s.name(type_id.0);
            for (attr_id, new_value) in written {
                let Some(attr) = g.rel_attr_name(*attr_id) else {
                    continue;
                };
                let old = g.get_relationship_attribute_by_idx(RelationshipId::from(id), *attr_id);
                if same_vector(old.as_ref(), new_value) {
                    continue;
                }
                if let Some(old) = &old {
                    s.remove(type_name, &attr, old, id);
                }
                s.add(type_name, &attr, new_value, id);
            }
        }
    })
}

/// Edges created in this transaction: every attribute is an add.
#[allow(
    clippy::implicit_hasher,
    reason = "every caller passes the graph's own maps"
)]
pub fn new_edge_attrs(
    g: &Graph,
    attrs: &FxHashMap<u64, Vec<(u16, Value)>>,
) -> IndexChanges {
    stage(g, EntityType::Relationship, |s| {
        for (&id, written) in attrs {
            if written.is_empty() {
                continue;
            }
            let type_id = g.get_relationship_type_id(RelationshipId::from(id));
            if !s.indexed(type_id.0) {
                continue;
            }
            let type_name = s.name(type_id.0);
            for (attr_id, value) in written {
                if let Some(attr) = g.rel_attr_name(*attr_id) {
                    s.add(type_name, &attr, value, id);
                }
            }
        }
    })
}

/// Bulk-loaded edges (`GRAPH.BULK`), all of type `type_id`: every attribute is an add.
///
/// A bulk token carries one type for all its rows, so this takes it rather than looking it up
/// per edge. Each lookup scans the type matrix, and that scan waits on the pending delta.
pub fn bulk_edge_attrs(
    g: &Graph,
    rows: &[(u64, Vec<(u16, Value)>)],
    type_id: TypeId,
) -> IndexChanges {
    stage(g, EntityType::Relationship, |s| {
        if !s.indexed(type_id.0) {
            return;
        }
        let type_name = s.name(type_id.0);
        for (id, written) in rows {
            for (attr_id, value) in written {
                if let Some(attr) = g.rel_attr_name(*attr_id) {
                    s.add(type_name, &attr, value, *id);
                }
            }
        }
    })
}

/// DELETE, explicit or cascading from a deleted node: remove every indexed value of each edge.
/// Called while its attributes and type are still there.
pub fn edges_deleted(
    g: &Graph,
    ids: impl IntoIterator<Item = u64>,
) -> IndexChanges {
    stage(g, EntityType::Relationship, |s| {
        for id in ids {
            let mut attrs = g
                .get_relationship_all_attrs(RelationshipId::from(id))
                .peekable();
            if attrs.peek().is_none() {
                continue;
            }
            let type_id = g.get_relationship_type_id(RelationshipId::from(id));
            if !s.indexed(type_id.0) {
                continue;
            }
            let type_name = s.name(type_id.0);
            for (attr, value) in attrs {
                s.remove(type_name, &attr, &value, id);
            }
        }
    })
}

// ---- Index DDL ----

/// CREATE INDEX: create each attribute's column `Building`, for the background builder to fill.
///
/// Each column's cursor starts at the start, and the commit that publishes the column hands it to
/// the builder ([`online_build`](super::online_build)). Until its last batch flips it `Ready`, the column serves no reads: the planner does not use it
/// ([`Graph::is_indexed`]), and `db.indexes()` reports the index under construction. Only a Range
/// index has native columns. A Vector index is one native index per attribute, which its own job
/// builds: `Building` if `label` has an entity, and built, holding nothing, if it has none. Any other
/// type does nothing.
///
/// The column is never built through the RediSearch populate, which reaches the graph through the
/// `Indexer`'s back-pointer. This index is part of the graph version, and keeping that reference
/// out is the point.
pub fn create_index(
    g: &mut Graph,
    index_type: &IndexType,
    entity: EntityType,
    label: &ArcStr,
    attrs: &[ArcStr],
) {
    match index_type {
        IndexType::Range => {
            for attr in attrs {
                g.falkordb_index.create_building(entity, label, attr);
            }
        }
        #[cfg(feature = "vector-index")]
        IndexType::Vector => {
            let has_entities = g.native_build_total(entity, label) > 0;
            for attr in attrs {
                let options = g.vector_index_options(entity, label, attr);
                let key = (label.clone(), attr.clone());
                g.falkordb_index.create_vector_index(
                    entity,
                    key,
                    &options.unwrap_or_default(),
                    has_entities,
                );
            }
        }
        _ => {}
    }
}

/// Create column `(entity, label, attr)` `Building`, replacing any column there, and fill it with
/// one indexer batch with no limit on its size, which reaches the end and flips it `Ready`. A batch
/// into an empty column bulk-builds its tree, so this costs what building the column in one pass
/// does.
fn build_in_one_batch(
    g: &mut Graph,
    entity: EntityType,
    label: &ArcStr,
    attr: &ArcStr,
) {
    g.falkordb_index.create_building(entity, label, attr);
    // Applied to `g` itself: a writer's version, published with the writer's changes.
    let id = IndexId::Column(entity, (label.clone(), attr.clone()));
    let _ = g.indexer_prepare_with(&id, usize::MAX, &Workers::none());
}

// ---- Indexer batches ----
//
// A `Building` column is filled by indexer batches. Each reads the label's next entities from the
// cursor, at their values in a version, and adds them to the column in that same version. See
// `BuildState`.

/// Append to `out` the tuples `column` (index `(label, attr)` of `entity`) takes for each of `ids`
/// as `g` has them, for a refresh to put in: none for an entity without the label or type in `g`,
/// nor for a value the column does not index.
///
/// `ids` are already the column's: the entities whose tuple in it changed (`Written`), recorded by
/// the writes that made `g` (a writer's fork, for its rebase; the published version, for a batch's
/// catch-up). The label or type is still checked per id, because a removal is recorded too: a
/// writer that removed the label, deleted the entity, or reused a deleted edge's id for an edge of
/// another type recorded an entity `g` no longer has under it, though its attribute may still be
/// set. In a catch-up a later writer can also undo an earlier one, and only `g` settles it. The
/// tuples coming out need no check, and the refresh reads them itself.
///
/// The label or type and the attribute are looked up once per call.
pub(crate) fn entity_tuples(
    g: &Graph,
    entity: EntityType,
    (label, attr): &IndexKey,
    ids: &RoaringTreemap,
    column: &IndexColumn,
    out: &mut EncodedTuples,
) {
    match entity {
        EntityType::Node => {
            let (Some(label_id), Some(idx)) =
                (g.get_label_id(label), g.get_node_attribute_id(attr))
            else {
                return;
            };
            for id in ids {
                let node = NodeId::from(id);
                if g.node_has_label_id(node, label_id)
                    && let Some(value) = g.get_node_attribute_by_idx(node, idx as u16)
                {
                    column.push_encoded(&value, id, out);
                }
            }
        }
        EntityType::Relationship => {
            let (Some(type_id), Some(idx)) =
                (g.get_type_id(label), g.get_relationship_attribute_id(attr))
            else {
                return;
            };
            for id in ids {
                let edge = RelationshipId::from(id);
                if g.edge_has_type_id(edge, type_id)
                    && let Some(value) = g.get_relationship_attribute_by_idx(edge, idx as u16)
                {
                    column.push_encoded(&value, id, out);
                }
            }
        }
    }
}

/// Index population after an RDB load: build every column that a population snapshot of `label`
/// covers, before the loaded graph is published, in one indexer batch each.
///
/// `fields` maps each attribute to its index fields, and an attribute has a native column when one
/// of its fields is a Range field. Unlike CREATE INDEX ([`create_index`]), the column is `Ready`
/// when this returns: the RDB holds no record of which indexes were still building.
#[allow(
    clippy::implicit_hasher,
    reason = "every caller passes the graph's own maps"
)]
pub fn populate(
    g: &mut Graph,
    entity: EntityType,
    label: &ArcStr,
    fields: &HashMap<ArcStr, Vec<Arc<Field>>>,
) {
    for (attr, attr_fields) in fields {
        if attr_fields.iter().any(|f| f.ty == IndexType::Range) {
            build_in_one_batch(g, entity, label, attr);
        }
    }
}

// ---- Shared ----

/// Whether a SET of `new` over `old` leaves the vector it had: the same dimension, and the same
/// bits in every element, so -0.0 over 0.0 is a change. Such a SET costs a vector index nothing,
/// and a column has no key for a vector, so the SET stages nothing.
#[cfg(feature = "vector-index")]
fn same_vector(
    old: Option<&Value>,
    new: &Value,
) -> bool {
    let (Some(Value::VecF32(old)), Value::VecF32(new)) = (old, new) else {
        return false;
    };
    old.len() == new.len()
        && old
            .iter()
            .zip(&**new)
            .all(|(a, b)| a.to_bits() == b.to_bits())
}

/// Without native vector indexes, a SET stages the same whatever the old vector was.
#[cfg(not(feature = "vector-index"))]
const fn same_vector(
    _old: Option<&Value>,
    _new: &Value,
) -> bool {
    false
}

/// The node's label ids, reusing `out`'s allocation across nodes.
///
/// Exists so a call resolves labels **once per node**. [`Graph::get_node_label_ids`] walks the
/// label matrix, whose `wait` forces a pending-delta merge that costs O(accumulated delta), and a
/// node's labels do not depend on which attribute is being written. Same defect, and same fix,
/// as the edge path in #2344. A function that is handed the labels must not call this.
fn node_label_ids_into(
    g: &Graph,
    id: u64,
    out: &mut Vec<LabelId>,
) {
    out.clear();
    out.extend(g.get_node_label_ids(NodeId::from(id)));
}

/// The tuples of `column` for up to `entities` `label` nodes, or `label`-typed edges, from `from`
/// on, as `g` holds them: sorted and unique, the tuples each `attr` value takes in the column
/// ([`IndexColumn::push_encoded`]). Also returns where the next batch resumes, or `None` when the
/// scan reached the end.
///
/// Each value is encoded as it is read and dropped straight away, so the scan never holds the
/// entities' `Value`s, only the encoded tuples. A value the column does not index (a string on a
/// Range index) costs nothing past the read. This is how a column reads an indexer batch
/// ([`VersionedIndex::indexer_read`](super::versioned::VersionedIndex::indexer_read)).
pub(super) fn scan(
    g: &Graph,
    label: &ArcStr,
    attr: &ArcStr,
    from: BuildCursor,
    entities: usize,
    column: &IndexColumn,
) -> (EncodedTuples, Option<BuildCursor>) {
    let mut tuples = EncodedTuples::default();
    // An attribute no entity ever had: nothing to index. A later write that gives one the attribute
    // is indexed by the write path.
    let next = match from {
        BuildCursor::Node(_) => g.get_node_attribute_id(attr).and_then(|attr| {
            scan_entities(g, label, from, entities, |id| {
                if let Some(value) = g.get_node_attribute_by_idx(NodeId::from(id), attr as u16) {
                    column.push_encoded(&value, id, &mut tuples);
                }
            })
        }),
        BuildCursor::Edge { .. } => g.get_relationship_attribute_id(attr).and_then(|attr| {
            scan_entities(g, label, from, entities, |id| {
                let id = RelationshipId::from(id);
                if let Some(value) = g.get_relationship_attribute_by_idx(id, attr as u16) {
                    column.push_encoded(&value, u64::from(id), &mut tuples);
                }
            })
        }),
    };
    tuples.sort_dedup();
    (tuples, next)
}

/// Visit the ids of up to `budget` `label` nodes, or `label`-typed edges, from `from` on, in the
/// cursor's order. Returns where the next batch resumes, or `None` when the scan reached the end.
pub(super) fn scan_entities(
    g: &Graph,
    label: &ArcStr,
    from: BuildCursor,
    budget: usize,
    visit: impl FnMut(u64),
) -> Option<BuildCursor> {
    match from {
        BuildCursor::Node(from) => scan_nodes(g, label, from, budget, visit).map(BuildCursor::Node),
        BuildCursor::Edge { src, dst } => scan_edges(g, label, (src, dst), budget, visit)
            .map(|(src, dst)| BuildCursor::Edge { src, dst }),
    }
}

/// [`scan_entities`] over nodes, in id order. Returns the node to resume from, or `None` when no
/// `label` node is left.
fn scan_nodes(
    g: &Graph,
    label: &ArcStr,
    from: NodeId,
    budget: usize,
    visit: impl FnMut(u64),
) -> Option<NodeId> {
    let mut nodes = g
        .get_label_matrix(label)?
        .iter(u64::from(from), u64::MAX)
        .map(|(n, _)| n)
        .peekable();
    nodes.by_ref().take(budget).for_each(visit);
    nodes.peek().copied().map(NodeId::from)
}

/// The edge counterpart of [`scan_nodes`]: up to `budget` `label`-typed edges from pair `from` on,
/// in `(src, dst)` order, plus the rest of the multi-edge pair the batch stops in, so no pair is
/// ever split between steps. Edges of `from`'s source with a destination below `from`'s are
/// skipped: an earlier step indexed them. Returns the pair to resume from, or `None` when no edge
/// is left.
///
/// Resuming partway through a source's edges re-walks its earlier destinations, as C's populate
/// does, so a step that resumes inside a source with very many edges pays for the part already
/// done.
fn scan_edges(
    g: &Graph,
    label: &ArcStr,
    (from_src, from_dst): (NodeId, NodeId),
    budget: usize,
    mut visit: impl FnMut(u64),
) -> Option<(NodeId, NodeId)> {
    let t = g.get_relationship_matrix(label)?;
    let (from_src, from_dst) = (u64::from(from_src), u64::from(from_dst));
    let mut edges = t.iter(from_src, u64::MAX, false).peekable();
    while edges
        .next_if(|&(src, dst, _)| src == from_src && dst < from_dst)
        .is_some()
    {}
    let mut read = 0usize;
    while read < budget {
        let Some((src, dst, eid)) = edges.next() else {
            break;
        };
        visit(eid);
        read += 1;
        if read == budget {
            while let Some((_, _, eid)) = edges.next_if(|&(s, d, _)| s == src && d == dst) {
                visit(eid);
            }
        }
    }
    edges
        .peek()
        .map(|&(src, dst, _)| (NodeId::from(src), NodeId::from(dst)))
}

/// One indexer batch: index the next entities of one `Building` column, at most `entities` of
/// them, at their current values, and move its cursor past them, or flip the column `Ready` if the
/// batch reached the end. Returns whether a column is still `Building` afterwards, i.e. whether to
/// run another batch. Tests pass small batches to force cursors through every boundary.
#[cfg(test)]
pub(crate) fn run_indexer_batch(
    g: &mut Graph,
    entities: usize,
) -> bool {
    g.index_next_batch(entities);
    g.falkordb_index.has_building_columns()
}
