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
//! for every id it changes, in main or not, and nothing is merged into main until the index is
//! `Ready`. Until #4324 no write does: a batch that comes across a vector deleted since main got it
//! ends the build ([`WriteError::NoVector`]).
//!
//! [`Job`]: crate::index::falkordb::online_build::Job

use std::sync::Arc;

use super::error::WriteError;
use super::insert::GraphWriter;
use super::search_graph::VectorSearchGraph;
use super::version::VectorIndexVersion;
use crate::entity_type::EntityType;
use crate::graph::graph::Graph;
use crate::index::falkordb::falkordb_index::IndexKey;
use crate::index::falkordb::online_build::Workers;

impl VectorIndexVersion {
    /// main with those of `ids` that have a valid vector in `version`, whose copy of the index this
    /// is, every record reachable. `ids` are the label's nodes, or the type's relationships.
    pub(super) fn insert_batch(
        &self,
        version: &Graph,
        (entity, (_, attribute)): &(EntityType, IndexKey),
        ids: Vec<u64>,
        workers: &Workers<'_>,
    ) -> Result<VectorSearchGraph, WriteError> {
        let main = VectorSearchGraph::clone(&self.main);
        // No entity ever had the attribute: there is no vector.
        let Some(attribute) = version.get_global_attribute_id(attribute) else {
            return Ok(main);
        };
        let attributes = match entity {
            EntityType::Node => version.node_attrs(),
            EntityType::Relationship => version.relationship_attrs(),
        };
        let newer: Vec<_> = self.graphs_not_in_main().map(Arc::clone).collect();
        let entry_point = main.entry_point();
        let main = GraphWriter::over_main(main, self.main_write_options(attribute as u16), &newer)?;
        // The writer moves an entry point that a newer graph decides to a stand-in.
        let entry_point_deleted = main.graph().entry_point() != entry_point;
        let mut main = main.insert_new(ids, attributes, workers)?;
        main.connect(attributes, entry_point_deleted)?;
        let mut main = main.into_graph();
        main.shrink_to_fit();
        Ok(main)
    }
}
