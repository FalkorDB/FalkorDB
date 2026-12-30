//! A merge (#4030, Design "The merge"): main and the oldest sealed P become a new main, main'.
//!
//! 1. The delete step ([`DeleteStep`]) copies main without the records P deleted or rewrote.
//! 2. The insert rounds ([`GraphWriter::insert_pending`]) put P's records in.
//! 3. [`GraphWriter::connect`] settles the entry point and links to every record that a search from
//!    it could not reach.
//!
//! **Writers and folds.** A merge reads one published version, and they go on publishing others.
//! They only add to the graphs newer than P, whose entries hide main's, so main' is right under
//! whatever they published: its publish puts it in the place of main and P, and leaves the newer
//! graphs as they are. What the version it read had in newer graphs already is not scored: those
//! ids may have another vector by then, or none.

use std::sync::Arc;

use super::delete_step::{CHUNK, DeleteStep};
use super::error::WriteError;
use super::insert::GraphWriter;
use super::search_graph::VectorSearchGraph;
use super::version::VectorIndexVersion;
use crate::graph::attribute_store::AttributeStore;
use crate::index::falkordb::online_build::Workers;

impl VectorIndexVersion {
    /// main', which holds what main and the oldest sealed P hold together: a search of it reaches each
    /// of its records that no newer graph decides. `None` if no P is sealed. `attributes` are this
    /// version's, and `attribute` the id of the one that holds the vectors.
    ///
    /// # Errors
    /// [`WriteError::NotWanted`] once `workers` says so. Any other is a bug.
    pub fn merge(
        &self,
        attributes: &AttributeStore,
        attribute: u16,
        workers: &Workers<'_>,
    ) -> Result<Option<VectorSearchGraph>, WriteError> {
        let Some(pending) = self.oldest_sealed() else {
            return Ok(None);
        };
        let options = self.main_write_options(attribute);
        let newer = self.graphs_not_in_main().skip(1);
        let (newer_ids, newer) = VectorSearchGraph::newer_ids_as_one_graph(newer, options.m as u64);
        let mut deleted = pending.record_set();
        deleted |= pending.tombstones();
        let entry_point = self.main.entry_point();
        let entry_point_deleted =
            entry_point.is_some_and(|id| deleted.contains(id) || newer_ids.contains(id));

        let (step, linkers) = DeleteStep::new(&self.main, options, deleted, newer_ids)?;
        let main = Arc::clone(&self.main);
        let main = step.run(linkers, workers, main, attributes.clone(), CHUNK)?;
        let main = GraphWriter::over_main(main, options, newer.as_slice())?;
        let mut main =
            main.insert_pending(VectorSearchGraph::clone(pending), attributes, workers)?;
        main.connect(attributes, entry_point_deleted)?;
        let mut main = main.into_graph();
        main.shrink_to_fit();
        Ok(Some(main))
    }
}
