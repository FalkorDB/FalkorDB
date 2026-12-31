//! The CREATE build (#4030, Design "During the build").
//!
//! A vector index is built as a Range column is: in batches of the label's next entities, from a
//! cursor, each a job's step ([`Job`]) that publishes what it made. A batch goes straight into
//! main, in rounds ([`GraphWriter::insert_new`]), and is as large as what main has read so far. The
//! last batch flips the index `Ready`; until then no query reads main.
//!
//! **Writers.** A batch reads one published version, and passes over the ids that the version's
//! newer graphs decide. What a writer commits later goes into a newer graph still, so whatever main
//! holds for that id is hidden. That needs two things of the other jobs: a write puts an entry in
//! for every id whose vector it changes, in main or not ([`VectorIndexVersion::apply_write`]), and
//! nothing is merged into main until the index is `Ready`. A batch that still comes across a vector
//! deleted since main got it ends the build ([`WriteError::NoVector`]).
//!
//! [`Job`]: crate::index::falkordb::online_build::Job

use std::sync::Arc;

use super::error::WriteError;
use super::insert::GraphWriter;
use super::search_graph::VectorSearchGraph;
use super::version::VectorIndexVersion;
use crate::entity_type::EntityType;
use crate::graph::attribute_store::AttributeStore;
use crate::graph::graph::Graph;
use crate::index::falkordb::falkordb_index::{BuildCursor, IndexKey};
use crate::index::falkordb::graph_writes::scan_entities;
use crate::index::falkordb::online_build::Workers;

/// What a batch reads: the entities to insert, and the store that holds their vectors.
pub struct VectorBatch {
    /// The label's nodes, or the type's relationships, with a vector or without.
    ids: Vec<u64>,
    /// The id of the attribute that holds the vectors.
    attribute: u16,
    /// The attributes of the version the batch was read from.
    attributes: AttributeStore,
}

impl VectorBatch {
    /// The next `budget` entities of index `name` from `from`, and where the next batch resumes.
    /// Neither if the graph does not know the attribute's name, as then no entity has a vector.
    pub(super) fn read(
        version: &Graph,
        (entity, (label, attribute)): &(EntityType, IndexKey),
        from: BuildCursor,
        budget: usize,
    ) -> (Option<Self>, Option<BuildCursor>) {
        let Some(attribute) = version.get_global_attribute_id(attribute) else {
            return (None, None);
        };
        let mut ids = Vec::new();
        let next = scan_entities(version, label, from, budget, |id| ids.push(id));
        let attributes = match entity {
            EntityType::Node => version.node_attrs(),
            EntityType::Relationship => version.relationship_attrs(),
        };
        let batch = Self {
            ids,
            attribute: attribute as u16,
            attributes: attributes.clone(),
        };
        (Some(batch), next)
    }
}

impl VectorIndexVersion {
    /// main with those of the batch's entities that have a valid vector, every record reachable.
    /// The batch was read from the version whose copy of the index this is.
    pub(super) fn insert_batch(
        &self,
        batch: VectorBatch,
        workers: &Workers<'_>,
    ) -> Result<VectorSearchGraph, WriteError> {
        let VectorBatch {
            ids,
            attribute,
            attributes,
        } = batch;
        let main = VectorSearchGraph::clone(&self.main);
        let newer: Vec<_> = self.graphs_not_in_main().map(Arc::clone).collect();
        let entry_point = main.entry_point();
        let main = GraphWriter::over_main(main, self.main_write_options(attribute), &newer)?;
        // The writer moves an entry point that a newer graph decides to a stand-in.
        let entry_point_deleted = main.graph().entry_point() != entry_point;
        let mut main = main.insert_new(ids, &attributes, workers)?;
        main.connect(&attributes, entry_point_deleted)?;
        let mut main = main.into_graph();
        main.shrink_to_fit();
        Ok(main)
    }
}
