//! Batch-mode commit operator — materializes pending mutations.
//!
//! This is a *blocking* operator: it drains all child batches first
//! (collecting all result environments), then calls `pending.commit()`
//! to apply batched creates, deletes, and property changes to the
//! underlying graph. After the commit succeeds, the collected
//! environments are yielded as batches.
//!
//! ```text
//!  Child (Create/Delete/Set/Merge ops accumulate into Pending)
//!       │
//!       ▼  drain ALL batches
//!  ┌────────────────────┐
//!  │ collected batches   │
//!  └─────────┬──────────┘
//!            │
//!   pending.commit() ──► apply to graph
//!            │
//!       yield collected batches
//! ```
//!
//! Only allowed in write queries; returns an error for `GRAPH.RO_QUERY`.

use crate::effects::EffectsBuffer;
use crate::planner::IR;
use crate::runtime::{
    batch::{Batch, BatchOp},
    runtime::Runtime,
};
use orx_tree::{Dyn, NodeIdx, NodeRef};

pub struct CommitOp<'a> {
    pub(crate) runtime: &'a Runtime<'a>,
    pub(crate) child: Option<Box<BatchOp<'a>>>,
    results: Vec<Batch<'a>>,
    pub(crate) idx: NodeIdx<Dyn<IR>>,
    /// When true, this Commit is the root of the plan (no parent) and
    /// no downstream operator will consume the batches. We drain the
    /// child but discard the batches to avoid allocating a large result
    /// vector that nobody reads.
    is_root: bool,
}

impl<'a> CommitOp<'a> {
    pub fn new(
        runtime: &'a Runtime<'a>,
        child: Box<BatchOp<'a>>,
        idx: NodeIdx<Dyn<IR>>,
    ) -> Result<Self, String> {
        if !runtime.write {
            return Err(String::from(
                "graph.RO_QUERY is to be executed only on read-only queries",
            ));
        }
        let is_root = runtime.plan.node(idx).parent().is_none();
        Ok(Self {
            runtime,
            child: Some(child),
            results: Vec::new(),
            idx,
            is_root,
        })
    }
}

impl<'a> Iterator for CommitOp<'a> {
    type Item = Result<Batch<'a>, String>;

    fn next(&mut self) -> Option<Self::Item> {
        // On first call, drain the entire child and commit.
        if let Some(mut child) = self.child.take() {
            loop {
                match child.next() {
                    Some(Ok(batch)) => {
                        if !self.is_root {
                            self.results.push(batch);
                        }
                    }
                    Some(Err(e)) => return Some(Err(e)),
                    None => break,
                }
            }
            // Applying `pending` mutates only this query's *private* MVCC version,
            // so it needs no lock — keep it outside the writer window.
            if let Err(e) = self
                .runtime
                .pending
                .borrow_mut()
                .commit(&mut self.runtime.graph_mut(), &self.runtime.stats)
            {
                return Some(Err(e));
            }
            // Publishing index documents *is* a mutation of shared, non-MVCC state,
            // so become a writer first — sticky for the rest of the query, and
            // idempotent, so nested Commits after the first are free. With no
            // RediSearch document to publish the host may keep this query beside the
            // readers until it publishes its version.
            if let Err(e) = self.runtime.upgrade_to_commit() {
                return Some(Err(e));
            }
            // Publish index documents now, so an operator above us can scan what an
            // earlier subquery wrote (`CREATE (n:L) WITH n MATCH (m:L) ...`). Readers
            // are excluded by the write lock whenever there are any; a later failure is undone by
            // `resync_published_indexes`, C's undo-log guarantee.
            self.runtime.commit_deferred_indexes();
            // Commit succeeded — build effects buffer from pending data, then clear.
            //
            // `announced`: whether this commit announced the names registered
            // since the schema baseline. Naming a label registers it even where
            // no entity gets it (`OPTIONAL MATCH (n:Nope) SET n:L`), so a segment
            // can hold new names and no effect (#2946).
            // - Before any payload, such a segment builds nothing: if the query
            //   writes nothing else it is not published at all, and if a later
            //   segment does write, that one's payload announces the names. So
            //   the baseline must not move past them here.
            // - Once an earlier segment built a payload, the query will be
            //   published with every name it registers, so this segment builds
            //   too, if only to announce them
            //   (`CREATE (:C) WITH 1 AS x OPTIONAL MATCH (n:Nope) SET n:L`).
            let announced = {
                let pending = self.runtime.pending.borrow();
                let estimated = pending.effects_count();
                self.runtime
                    .net_effects
                    .set(self.runtime.net_effects.get() + pending.net_changes());
                if self.runtime.build_effects.get() {
                    let mut buf_ref = self.runtime.effects_buffer.borrow_mut();
                    if estimated > 0 || buf_ref.is_some() {
                        let buf = buf_ref.get_or_insert_with(EffectsBuffer::new);
                        // A refusal here means the emitter built a record this
                        // buffer cannot carry. Failing the write is the point:
                        // the alternative is a commit that succeeded locally
                        // and shipped a payload the replica reads differently.
                        let n_effects = match buf.build(&pending, &self.runtime.graph()) {
                            Ok(n) => n,
                            Err(e) => return Some(Err(e)),
                        };
                        self.runtime
                            .effects_count
                            .set(self.runtime.effects_count.get() + n_effects);
                        true
                    } else {
                        false
                    }
                } else {
                    // Keep the count accurate for `modified` bookkeeping
                    // even when the buffer itself is not needed.
                    self.runtime
                        .effects_count
                        .set(self.runtime.effects_count.get() + estimated);
                    estimated > 0
                }
            };
            // Ends the segment in both senses: this `Pending`'s accumulated
            // mutations and the graph's id batches, which move together or the
            // next segment allocates against a stale boundary.
            if let Err(e) = self
                .runtime
                .pending
                .borrow_mut()
                .end_segment(&mut self.runtime.graph_mut())
            {
                return Some(Err(e.to_string()));
            }
            // Update schema baseline so the next commit in this query only
            // emits newly added schema entries.
            if announced {
                self.runtime
                    .pending
                    .borrow_mut()
                    .set_schema_baseline(&self.runtime.graph());
            }
            // Reverse once so we can pop from the end in O(1) while preserving order.
            self.results.reverse();
        }

        // Yield collected batches one at a time.
        self.results.pop().map(Ok)
    }
}
