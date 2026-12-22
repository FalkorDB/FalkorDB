//! Batch-mode merge operator — implements Cypher `MERGE` (match-or-create).
//!
//! For each input batch, runs the match sub-plan once with all active rows as a
//! multi-row argument batch. Uses `origin_row` on output envs to group matches
//! by input row.
//!
//! ```text
//!  Input row ──► run match sub-plan
//!                      │
//!              ┌───────┴───────┐
//!              │               │
//!          has matches?    no matches?
//!              │               │
//!        ON MATCH SET     CREATE pattern
//!              │           + ON CREATE SET
//!              ▼               ▼
//!         output row       output row
//! ```
//!
//! For input rows with matches, applies `ON MATCH SET`; for rows without
//! matches, creates the pattern and applies `ON CREATE SET`. A pattern
//! hash cache prevents duplicate creates within the same query — if the
//! same pattern (same labels, attributes, endpoints) was already created
//! by an earlier row, the cached entity IDs are reused and `ON MATCH SET`
//! is applied instead.

use arcstr::ArcStr;
use std::collections::VecDeque;
use std::hash::{Hash, Hasher};
use std::rc::Rc;

use crate::graph::graph::LabelId;
use crate::parser::ast::{QueryGraph, SetItem, Variable};
use crate::planner::IR;
use crate::runtime::eval::ExprEval;
use crate::runtime::{
    batch::{BATCH_SIZE, Batch, BatchBuilder, BatchOp, BatchRow},
    row::{Row, RowView},
    runtime::{ResolvedIds, Runtime},
    value::Value,
};
use orx_tree::{Dyn, NodeIdx, NodeRef};

/// Pending merge results for a single input row (multiple matches to drain lazily).
struct PendingMerge {
    /// The input env to merge with each match result.
    env: Row,
    /// Remaining match envs to process.
    matches: VecDeque<Row>,
}

pub struct MergeOp<'a> {
    pub(crate) runtime: &'a Runtime<'a>,
    pub(crate) child: Box<BatchOp<'a>>,
    pending: VecDeque<PendingMerge>,
    /// Every input row with its matches, filled by `match_all` on the first
    /// `next()` and then processed in input order.
    matched: Option<VecDeque<(Row, Vec<Row>)>>,
    merge_child_idx: NodeIdx<Dyn<IR>>,
    pattern: &'a QueryGraph<ArcStr, ArcStr, Variable>,
    resolved_pattern: ResolvedIds<QueryGraph<ArcStr, LabelId, Variable>>,
    on_create_set_items: &'a [SetItem<ArcStr, Variable>],
    resolved_on_create_set_items: ResolvedIds<Vec<SetItem<LabelId, Variable>>>,
    on_match_set_items: &'a [SetItem<ArcStr, Variable>],
    resolved_on_match_set_items: ResolvedIds<Vec<SetItem<LabelId, Variable>>>,
    is_error: bool,
    pub(crate) idx: NodeIdx<Dyn<IR>>,
}

impl<'a> MergeOp<'a> {
    pub fn new(
        runtime: &'a Runtime<'a>,
        child: Box<BatchOp<'a>>,
        pattern: &'a QueryGraph<ArcStr, ArcStr, Variable>,
        on_create_set_items: &'a [SetItem<ArcStr, Variable>],
        on_match_set_items: &'a [SetItem<ArcStr, Variable>],
        idx: NodeIdx<Dyn<IR>>,
    ) -> Self {
        let merge_child_idx = if runtime.plan.node(idx).num_children() == 1 {
            runtime.plan.node(idx).child(0).idx()
        } else {
            runtime.plan.node(idx).child(1).idx()
        };

        Self {
            runtime,
            child,
            pending: VecDeque::new(),
            matched: None,
            merge_child_idx,
            pattern,
            resolved_pattern: ResolvedIds::new(),
            on_create_set_items,
            resolved_on_create_set_items: ResolvedIds::new(),
            on_match_set_items,
            resolved_on_match_set_items: ResolvedIds::new(),
            is_error: false,
            idx,
        }
    }

    fn resolve_pattern(&self) -> Rc<QueryGraph<ArcStr, LabelId, Variable>> {
        self.resolved_pattern
            .get_or_resolve(self.runtime, || self.runtime.resolve_pattern(self.pattern))
    }

    fn resolve_on_create_set_items(&self) -> Rc<Vec<SetItem<LabelId, Variable>>> {
        self.resolved_on_create_set_items
            .get_or_resolve(self.runtime, || {
                self.runtime.resolve_set_items(self.on_create_set_items)
            })
    }

    fn resolve_on_match_set_items(&self) -> Rc<Vec<SetItem<LabelId, Variable>>> {
        self.resolved_on_match_set_items
            .get_or_resolve(self.runtime, || {
                self.runtime.resolve_set_items(self.on_match_set_items)
            })
    }

    fn do_create_fallback(
        &self,
        vars: Row,
    ) -> Result<Row, String> {
        let resolved_pattern = self.resolve_pattern();
        let pattern_hash = self.compute_merge_pattern_hash(&resolved_pattern, &vars)?;

        let merge_cache = self.runtime.merge_pattern_cache.borrow_mut();

        if let Some(cached_vars) = merge_cache.get(&(self.idx, pattern_hash)) {
            // Pattern already created, apply ON MATCH and return cached vars
            let mut vars = vars;
            for (id, value) in cached_vars {
                vars.insert_by_id(*id, value.clone());
            }
            drop(merge_cache);

            let resolved = self.resolve_on_match_set_items();
            let mut builder = BatchBuilder::new();
            builder.push_row(&vars);
            let batch = builder.finish();
            self.runtime.set_batch(&resolved, &batch)?;
            Ok(BatchRow::new(&batch, 0).to_owned_row())
        } else {
            // Pattern not yet created, create it
            drop(merge_cache);

            let mut builder = BatchBuilder::new();
            builder.push_row(&vars);
            let mut batch = builder.finish();
            self.runtime.create_batch(&resolved_pattern, &mut batch)?;

            // Cache the created entity bindings (node/relationship IDs)
            let env_ref = BatchRow::new(&batch, 0).to_owned_row();
            let pattern_vars: Vec<(u32, Value)> = resolved_pattern
                .nodes()
                .iter()
                .map(|n| {
                    (
                        n.alias.id,
                        env_ref
                            .get_by_id(n.alias.id)
                            .cloned()
                            .unwrap_or(Value::Null),
                    )
                })
                .chain(resolved_pattern.relationships().iter().map(|r| {
                    (
                        r.alias.id,
                        env_ref
                            .get_by_id(r.alias.id)
                            .cloned()
                            .unwrap_or(Value::Null),
                    )
                }))
                .collect();
            self.runtime
                .merge_pattern_cache
                .borrow_mut()
                .insert((self.idx, pattern_hash), pattern_vars);

            let resolved = self.resolve_on_create_set_items();
            self.runtime.set_batch(&resolved, &batch)?;
            Ok(BatchRow::new(&batch, 0).to_owned_row())
        }
    }

    fn compute_merge_pattern_hash(
        &self,
        pattern: &QueryGraph<ArcStr, LabelId, Variable>,
        vars: &Row,
    ) -> Result<u64, String> {
        let mut hasher = rustc_hash::FxHasher::default();

        // Which entities are bound is the plan's to say, not the row's: the
        // planner strips every variable an earlier clause bound from the
        // create pattern (`filter_visited`), so each node here is one this
        // MERGE creates, as `create_batch` assumes too. Its slot in the input
        // row is not evidence either way: it can hold a value that is not
        // this node's (an unbound in-range slot reads as `Null`, a slot leaked
        // from an earlier scope reads as whatever was there). Hashing that
        // value instead of the node's labels and properties gave every row
        // the same hash, so the first row's node was reused for all (#4072).
        let nodes = pattern.nodes();
        for node in nodes {
            for label in node.labels.iter() {
                label.hash(&mut hasher);
            }
            let attrs = ExprEval::from_runtime(self.runtime).eval(
                &node.attrs,
                node.attrs.root().idx(),
                Some(vars),
                None,
            )?;

            if let Value::Map(ref map) = attrs {
                for (key, value) in map.iter() {
                    if matches!(value, Value::Null) {
                        return Err(format!(
                            "Cannot merge node using null property value for key '{key}'"
                        ));
                    }
                }
            }

            attrs.hash(&mut hasher);
        }

        // Hash relationships in the pattern
        for rel in pattern.relationships() {
            rel.types.hash(&mut hasher);

            // An endpoint this MERGE creates is identified by its place in
            // the pattern (its labels and properties are hashed above); only
            // an endpoint bound by an earlier clause is read from the row.
            for endpoint in [&rel.from, &rel.to] {
                if let Some(pos) = nodes.iter().position(|n| n.alias.id == endpoint.alias.id) {
                    pos.hash(&mut hasher);
                } else {
                    vars.get_by_id(endpoint.alias.id).hash(&mut hasher);
                }
            }

            let attrs = ExprEval::from_runtime(self.runtime).eval(
                &rel.attrs,
                rel.attrs.root().idx(),
                Some(vars),
                None,
            )?;

            if let Value::Map(ref map) = attrs {
                for (key, value) in map.iter() {
                    if matches!(value, Value::Null) {
                        return Err(format!(
                            "Cannot merge relationship using null property value for key '{key}'"
                        ));
                    }
                }
            }

            attrs.hash(&mut hasher);
        }

        Ok(hasher.finish())
    }

    /// Consumes the whole input and runs the match sub-plan for every row
    /// before anything is created or updated, like C's eager `op_merge.c`.
    /// Matching batch by batch while creating in between made the result
    /// depend on where the batch boundaries fell: a later batch saw an earlier
    /// batch's creations (and their `ON CREATE SET`), a row of the same batch
    /// did not. Rows of one batch still share one match sub-plan run.
    fn match_all(&mut self) -> Result<VecDeque<(Row, Vec<Row>)>, String> {
        let mut matched = VecDeque::new();
        for batch in self.child.by_ref() {
            let batch = batch?;

            // Build argument batch with origin_row stamped.
            let input_envs: Vec<Row> = batch
                .active_indices()
                .enumerate()
                .map(|(i, row)| {
                    let mut e = BatchRow::new(&batch, row).to_owned_row();
                    e.origin_row = i as u32;
                    e
                })
                .collect();

            let arg_batch = batch.clone_active_rows_seq_origin();

            // Create ONE match subtree for all input rows.
            let mut subtree = self.runtime.run_batch(self.merge_child_idx)?;
            subtree.set_argument_batch(arg_batch);

            // Materialize all matches grouped by origin_row.
            let num_inputs = input_envs.len();
            let mut match_groups: Vec<Vec<Row>> = (0..num_inputs).map(|_| Vec::new()).collect();

            for sub_result in subtree.by_ref() {
                let sub_batch = sub_result?;
                for row in sub_batch.active_indices() {
                    let env = BatchRow::new(&sub_batch, row).to_owned_row();
                    let origin = env.origin_row as usize;
                    match_groups[origin].push(env);
                }
            }
            drop(subtree);
            matched.extend(input_envs.into_iter().zip(match_groups));
        }
        Ok(matched)
    }

    /// Drains rows from `self.pending` into `envs` until `BATCH_SIZE` is reached
    /// or all pending are exhausted.
    fn drain_pending(
        &mut self,
        builder: &mut BatchBuilder,
    ) -> Result<(), String> {
        while builder.len() < BATCH_SIZE && !self.pending.is_empty() {
            let p = self.pending.front_mut().unwrap();

            if let Some(match_env) = p.matches.pop_front() {
                let mut vars = p.env.clone();
                vars.merge(&match_env);
                let resolved = self.resolve_on_match_set_items();
                let mut row_builder = BatchBuilder::new();
                row_builder.push_row(&vars);
                let result_batch = row_builder.finish();
                self.runtime.set_batch(&resolved, &result_batch)?;
                builder.push_row(&BatchRow::new(&result_batch, 0).to_owned_row());
            } else {
                self.pending.pop_front();
            }
        }
        Ok(())
    }
}

impl<'a> Iterator for MergeOp<'a> {
    type Item = Result<Batch<'a>, String>;

    fn next(&mut self) -> Option<Self::Item> {
        if self.is_error {
            return None;
        }

        let mut builder = BatchBuilder::new();

        // Drain leftover match results from previous call.
        if let Err(e) = self.drain_pending(&mut builder) {
            self.is_error = true;
            return Some(Err(e));
        }

        // Match every input row first (see `match_all`).
        if self.matched.is_none() {
            match self.match_all() {
                Ok(matched) => self.matched = Some(matched),
                Err(e) => {
                    self.is_error = true;
                    return Some(Err(e));
                }
            }
        }

        while builder.len() < BATCH_SIZE {
            let Some((input_env, matches)) = self.matched.as_mut().and_then(VecDeque::pop_front)
            else {
                break;
            };
            let input_env = &input_env;
            if matches.is_empty() {
                // No matches found, do create fallback.
                match self.do_create_fallback(input_env.clone()) {
                    Ok(result_env) => builder.push_row(&result_env),
                    Err(e) => {
                        self.is_error = true;
                        return Some(Err(e));
                    }
                }
            } else {
                // When every match yields the same output row, the first
                // one is enough. That holds when all nodes are bound and
                // no relationship is visible in the output: a named
                // relationship (it cannot be bound already, MERGE rejects
                // that) or an anonymous one that a path variable exposes
                // (`MERGE p = (a)-[:R]->(b)` returns one path per
                // parallel edge, #3040). A path over bound nodes only
                // keeps the shortcut.
                let pattern = self.resolve_pattern();
                let all_vars_bound = pattern
                    .nodes()
                    .iter()
                    .all(|node| input_env.is_bound_by_id(node.alias.id))
                    && pattern.relationships().iter().all(|rel| {
                        input_env.is_bound_by_id(rel.alias.id)
                            || (rel.alias.is_unnamed()
                                && !pattern
                                    .paths()
                                    .iter()
                                    .any(|path| path.vars.contains(&rel.alias)))
                    });

                if all_vars_bound {
                    // Only first match needed.
                    let first = &matches[0];
                    let mut vars = input_env.clone();
                    vars.merge(first);
                    let resolved = self.resolve_on_match_set_items();
                    let mut row_builder = BatchBuilder::new();
                    row_builder.push_row(&vars);
                    let result_batch = row_builder.finish();
                    match self.runtime.set_batch(&resolved, &result_batch) {
                        Ok(()) => {
                            builder.push_row(&BatchRow::new(&result_batch, 0).to_owned_row());
                        }
                        Err(e) => {
                            self.is_error = true;
                            return Some(Err(e));
                        }
                    }
                } else {
                    // Process first match inline, queue remaining for lazy drain.
                    let mut match_iter = matches.into_iter();
                    let first = match_iter.next().unwrap();

                    let mut vars = input_env.clone();
                    vars.merge(&first);
                    let resolved = self.resolve_on_match_set_items();
                    let mut row_builder = BatchBuilder::new();
                    row_builder.push_row(&vars);
                    let result_batch = row_builder.finish();
                    match self.runtime.set_batch(&resolved, &result_batch) {
                        Ok(()) => {
                            builder.push_row(&BatchRow::new(&result_batch, 0).to_owned_row());
                        }
                        Err(e) => {
                            self.is_error = true;
                            return Some(Err(e));
                        }
                    }

                    let remaining: VecDeque<Row> = match_iter.collect();
                    if !remaining.is_empty() {
                        self.pending.push_back(PendingMerge {
                            env: input_env.clone(),
                            matches: remaining,
                        });
                    }
                }
            }

            if let Err(e) = self.drain_pending(&mut builder) {
                self.is_error = true;
                return Some(Err(e));
            }
        }

        if builder.is_empty() {
            None
        } else {
            Some(Ok(builder.finish()))
        }
    }
}
