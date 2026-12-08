//! Batch-mode index scan operator — retrieves nodes using a secondary index.
//!
//! For each active row in the input batch, evaluates the index query
//! parameters and collects matching nodes. Supports equality, range,
//! point-radius, and conjunctive (AND) index queries.
//!
//! ```text
//!  Input row ──► evaluate index query params
//!                      │
//!             ┌────────▼────────┐
//!             │ IndexQuery::    │
//!             │  Equal          │  key = value
//!             │  Range          │  min <= key <= max
//!             │  Point          │  within radius of point
//!             │  And([...])     │  conjunction of the above
//!             └────────┬────────┘
//!                      │
//!            graph.get_indexed_nodes()
//!                      │
//!             output rows with node IDs
//! ```

use arcstr::ArcStr;
use std::sync::Arc;

use crate::graph::graph::NodeId;
use crate::index::indexer::IndexQuery;
use crate::parser::ast::{QueryExpr, QueryNode, Variable};
use crate::planner::IR;
use crate::runtime::eval::ExprEval;
use crate::runtime::{
    batch::{Batch, BatchOp, BatchRow},
    runtime::Runtime,
    value::Value,
};
use orx_tree::{Dyn, NodeIdx, NodeRef};

use super::batched_result_emitter::{BatchedResultEmitter, RowIter};

pub struct NodeByIndexScanOp<'a> {
    pub(crate) runtime: &'a Runtime<'a>,
    pub(crate) child: Box<BatchOp<'a>>,
    node_pattern: &'a QueryNode<ArcStr, Variable>,
    index: &'a ArcStr,
    query: &'a IndexQuery<QueryExpr<Variable>>,
    /// Additional labels (beyond the index's primary label) that must be
    /// verified post-hoc, since the index only filters on the primary. Computed
    /// once; folded into each row's iterator as a `filter`.
    extra_labels: Option<Vec<ArcStr>>,
    /// Holds the parent batch being expanded and the per-row node iterators, and
    /// performs the shared pack-and-gather emit.
    emitter: BatchedResultEmitter<'a, NodeId>,
    pub(crate) idx: NodeIdx<Dyn<IR>>,
}

impl<'a> NodeByIndexScanOp<'a> {
    pub fn new(
        runtime: &'a Runtime<'a>,
        child: Box<BatchOp<'a>>,
        node_pattern: &'a QueryNode<ArcStr, Variable>,
        index: &'a ArcStr,
        query: &'a IndexQuery<QueryExpr<Variable>>,
        idx: NodeIdx<Dyn<IR>>,
        // Kept in the signature, unused for now: see the emitter below.
        _record_cap: Option<usize>,
    ) -> Self {
        let extra_labels = if node_pattern.labels.len() > 1 {
            Some(node_pattern.labels.iter().skip(1).cloned().collect())
        } else {
            None
        };
        Self {
            runtime,
            child,
            node_pattern,
            index,
            query,
            extra_labels,
            // `None`, and not for want of a win: capping this measured
            // `LIMIT 10` at 240,138 instructions against 1,079,312, a 4.5x
            // saving on a full batch packed and discarded.
            //
            // It is off because it hangs `tests/flow/test_constraint.py`.
            // Bisected to this line and to the same line in
            // `edge_by_index_scan`, each of which hangs the file on its own,
            // while the caps on `cond_var_len_traverse` and
            // `node_by_label_and_id_scan` leave all 23 tests passing. Constraint
            // validation drives index scans and its tests poll for a constraint
            // to become operational, so a scan that does not finish hangs
            // rather than fails. The mechanism is not yet understood — the
            // `next()` loop here looks correct for a partial batch — so this
            // stays off until it is, rather than shipping a 4.5x win that
            // deadlocks constraint creation. Tracked in #2790.
            emitter: BatchedResultEmitter::new(node_pattern.alias.id, None),
            idx,
        }
    }

    fn evaluate_index_query<R: crate::runtime::row::RowView + ?Sized>(
        runtime: &Runtime,
        query: &IndexQuery<QueryExpr<Variable>>,
        vars: &R,
    ) -> Result<IndexQuery<Value>, String> {
        match query {
            IndexQuery::Equal { key, value } => {
                let value = {
                    ExprEval::from_runtime(runtime).eval(
                        value,
                        value.root().idx(),
                        Some(vars),
                        None,
                    )
                }?;
                Ok(IndexQuery::Equal {
                    key: key.clone(),
                    value,
                })
            }
            IndexQuery::Range {
                key,
                min,
                max,
                include_min,
                include_max,
            } => {
                let (min, max) = match (min, max) {
                    (Some(min), Some(max)) => {
                        let min = ExprEval::from_runtime(runtime).eval(
                            min,
                            min.root().idx(),
                            Some(vars),
                            None,
                        )?;
                        let max = ExprEval::from_runtime(runtime).eval(
                            max,
                            max.root().idx(),
                            Some(vars),
                            None,
                        )?;
                        (Some(min), Some(max))
                    }
                    (Some(min), None) => {
                        let min = ExprEval::from_runtime(runtime).eval(
                            min,
                            min.root().idx(),
                            Some(vars),
                            None,
                        )?;
                        (Some(min), None)
                    }
                    (None, Some(max)) => {
                        let max = ExprEval::from_runtime(runtime).eval(
                            max,
                            max.root().idx(),
                            Some(vars),
                            None,
                        )?;
                        (None, Some(max))
                    }
                    (None, None) => (None, None),
                };
                Ok(IndexQuery::Range {
                    key: key.clone(),
                    min,
                    max,
                    include_min: *include_min,
                    include_max: *include_max,
                })
            }
            IndexQuery::Point { key, point, radius } => {
                let point = ExprEval::from_runtime(runtime).eval(
                    point,
                    point.root().idx(),
                    Some(vars),
                    None,
                )?;
                let radius = ExprEval::from_runtime(runtime).eval(
                    radius,
                    radius.root().idx(),
                    Some(vars),
                    None,
                )?;
                Ok(IndexQuery::Point {
                    key: key.clone(),
                    point,
                    radius,
                })
            }
            IndexQuery::And(queries) => {
                let mut evaluated = Vec::with_capacity(queries.len());
                for q in queries {
                    evaluated.push(Self::evaluate_index_query(runtime, q, vars)?);
                }
                Ok(IndexQuery::And(evaluated))
            }
            IndexQuery::Or(queries) => {
                let mut evaluated = Vec::with_capacity(queries.len());
                for q in queries {
                    evaluated.push(Self::evaluate_index_query(runtime, q, vars)?);
                }
                Ok(IndexQuery::Or(evaluated))
            }
            IndexQuery::ArrayContains { key, value } => {
                let value = {
                    ExprEval::from_runtime(runtime).eval(
                        value,
                        value.root().idx(),
                        Some(vars),
                        None,
                    )
                }?;
                Ok(IndexQuery::ArrayContains {
                    key: key.clone(),
                    value,
                })
            }
            IndexQuery::InList { key, list } => {
                let list_val = {
                    ExprEval::from_runtime(runtime).eval(list, list.root().idx(), Some(vars), None)
                }?;
                match list_val {
                    // Kept as one `InList` rather than expanded to `Or(Equal, ..)`: it names one
                    // attribute by construction, and RediSearch builds the same union from either
                    // shape (`build_query_node`). Only the members kept here reach the index.
                    Value::List(items) => {
                        // The native index also holds points (its geo kind). Dropping one here
                        // would lose the rows holding it: the retained filter can only remove
                        // rows, never add them back.
                        let keep = |v: &Value| {
                            matches!(
                                v,
                                Value::Int(_) | Value::Float(_) | Value::String(_) | Value::Bool(_)
                            ) || matches!(v, Value::Point(_))
                        };
                        // A member no kind holds (a date, a map) keeps the list
                        // whole: `can_utilize_index` then sends the query to a scan, whose retained
                        // filter checks every member. Dropping it would lose the rows holding it,
                        // which the filter cannot add back. A `NULL` member matches nothing, and
                        // is dropped only when the rest of the list is servable.
                        let unservable =
                            items.iter().any(|v| !keep(v) && !matches!(v, Value::Null));
                        let items = if unservable || items.iter().all(keep) {
                            items
                        } else {
                            Arc::new(items.iter().filter(|v| keep(v)).cloned().collect())
                        };
                        Ok(IndexQuery::InList {
                            key: key.clone(),
                            list: Value::List(items),
                        })
                    }
                    _ => Err("IN operator requires a list".into()),
                }
            }
        }
    }

    /// Check if an evaluated index query can be satisfied by the index.
    /// Returns false when runtime values are types the index can't handle
    /// (e.g. List, Map, large Int64), in which case the caller should fall
    /// back to a label scan.
    fn can_utilize_index(q: &IndexQuery<Value>) -> bool {
        use crate::index::Index;

        const fn is_indexable(v: &Value) -> bool {
            match v {
                Value::Int(i) => !Index::int_loses_f64_precision(*i),
                Value::Float(_)
                | Value::String(_)
                | Value::Bool(_)
                | Value::Null
                | Value::Point(_) => true,
                _ => false, // List, Map, Node, Relationship, Path, etc.
            }
        }
        match q {
            IndexQuery::Equal { value, .. } => is_indexable(value),
            IndexQuery::Range { min, max, .. } => {
                min.as_ref().is_none_or(is_indexable) && max.as_ref().is_none_or(is_indexable)
            }
            IndexQuery::And(children) | IndexQuery::Or(children) => {
                // Empty `Or([])` / `And([])` is not a valid index
                // query: the RediSearch backend treats it as
                // match-all, which is unsafe when the optimizer has
                // already pushed an IN-list whose elements were all
                // filtered out at runtime (e.g. `IN [NULL]`). Force
                // the fallback path so the retained post-filter
                // re-establishes correctness.
                !children.is_empty() && children.iter().all(Self::can_utilize_index)
            }
            // The same rule, for an `IN` list: empty once its members were filtered (`IN [NULL]`)
            // falls back, and so does a list with any member the index cannot hold exactly.
            IndexQuery::InList { list, .. } => matches!(
                list,
                Value::List(items) if !items.is_empty() && items.iter().all(is_indexable)
            ),
            IndexQuery::ArrayContains { value, .. } => {
                matches!(
                    value,
                    Value::Int(_) | Value::Float(_) | Value::String(_) | Value::Bool(_)
                )
            }
            // A centre that is not a point, or a radius that is not a number (`NULL` included),
            // selects nothing, but a property `distance()` rejects must still raise its type
            // error, so it takes the checked scan like any other shape the index declines.
            IndexQuery::Point { point, radius, .. } => {
                matches!(point, Value::Point(_))
                    && matches!(radius, Value::Int(_) | Value::Float(_))
            }
        }
    }

    /// An evaluated empty `IN` list matches no nodes and does not need a label scan
    /// or the retained post-filter.
    fn is_empty_in_list(q: &IndexQuery<Value>) -> bool {
        matches!(
            q,
            IndexQuery::InList {
                list: Value::List(items),
                ..
            } if items.is_empty()
        )
    }
}

impl<'a> Iterator for NodeByIndexScanOp<'a> {
    type Item = Result<Batch<'a>, String>;

    fn next(&mut self) -> Option<Self::Item> {
        loop {
            // For each active parent row, evaluate the index query and queue the
            // matching node ids (falling back to a label scan when the index
            // can't satisfy the query), folding any extra-label verification
            // into the iterator so the shared emit stays generic. Iterators are
            // built lazily, one row at a time. When the batch is exhausted
            // (`Ok(None)`), pull and seed the next child batch.
            match self.emitter.emit_lazy(|b, row| {
                let view = BatchRow::new(b, row);
                let q = Self::evaluate_index_query(self.runtime, self.query, &view)?;

                // What the index answers: its rows, or `None` for a scan that checks the
                // predicate itself. That covers a value of a type no index lookup answers exactly
                // (a date, an integer past 2^53), which the planner keeps a filter for only when
                // it can see it coming, not when a constant folds to one (#2958), and a shape the
                // native index declines (one spanning attributes it cannot combine, or an
                // attribute with no column in this version), whose filter the planner dropped.
                let g = self.runtime.graph();
                let served: Option<Box<dyn Iterator<Item = NodeId>>> =
                    if Self::can_utilize_index(&q) {
                        match g.query_index_nodes(self.index, &q) {
                            Some(Ok(rows)) => Some(Box::new(rows)),
                            // The column exists and will serve this once its build reaches every
                            // entity. Until then scan the label for what it will answer: the planner
                            // dropped the predicate it handed this op, so the scan must check it
                            // itself.
                            Some(Err(scan_filter)) => {
                                let runtime = self.runtime;
                                // Resolved once per scan. No node holds a name the graph has never
                                // seen.
                                Some(
                                    match scan_filter.resolve(|attr| {
                                        g.get_node_attribute_id(attr).map(|attr| attr as u16)
                                    }) {
                                        Some(scan_filter) => Box::new(
                                            g.get_nodes(&self.node_pattern.labels, 0).filter(
                                                move |&id| {
                                                    runtime.graph().node_matches(id, &scan_filter)
                                                },
                                            ),
                                        ),
                                        None => Box::new(std::iter::empty()),
                                    },
                                )
                            }
                            None => None,
                        }
                    } else {
                        None
                    };
                let base: Box<dyn Iterator<Item = NodeId>> = if Self::is_empty_in_list(&q) {
                    Box::new(std::iter::empty())
                } else if let Some(rows) = served {
                    rows
                } else {
                    let runtime = self.runtime;
                    let attrs = runtime.resolve_node_query_attrs(&q);
                    Box::new(
                        g.get_nodes(&self.node_pattern.labels, 0)
                            .filter(move |&id| runtime.node_holds(id, &q, &attrs)),
                    )
                };
                let iter: Box<dyn Iterator<Item = NodeId> + 'a> = match &self.extra_labels {
                    Some(extra) => {
                        let extra = extra.clone();
                        let runtime = self.runtime;
                        Box::new(base.filter(move |nid| {
                            extra.iter().all(|l| runtime.node_has_label(*nid, l))
                        }))
                    }
                    None => base,
                };
                Ok(Some(RowIter::many(iter)))
            }) {
                Ok(Some(out)) => return Some(Ok(out)),
                Ok(None) => match self.child.next() {
                    Some(Ok(batch)) => self.emitter.seed(batch),
                    Some(Err(e)) => return Some(Err(e)),
                    None => return None,
                },
                Err(e) => return Some(Err(e)),
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn key() -> ArcStr {
        ArcStr::from("v")
    }

    fn in_list(values: &[Value]) -> IndexQuery<Value> {
        IndexQuery::InList {
            key: key(),
            list: Value::List(Arc::new(values.iter().cloned().collect())),
        }
    }

    /// The same members as an `Or` of `Equal`s — the shape an `IN` list used to reach the index in.
    fn or_of_equals(values: &[Value]) -> IndexQuery<Value> {
        IndexQuery::Or(
            values
                .iter()
                .map(|v| IndexQuery::Equal {
                    key: key(),
                    value: v.clone(),
                })
                .collect(),
        )
    }

    /// An `IN` list reaches the index only when it is non-empty and every member is one the index
    /// holds exactly; otherwise the op scans. That is the rule its members got as an `Or` of
    /// `Equal`s, so which queries fall back is unchanged by handing the list over whole.
    #[test]
    fn in_list_reaches_the_index_on_the_same_terms_as_an_or_of_its_members() {
        let lossy = Value::Int(9_007_199_254_740_993);
        let cases: [(&[Value], bool); 5] = [
            (&[Value::Int(1), Value::Float(2.5), Value::Bool(true)], true),
            (&[Value::Int(1), Value::String(ArcStr::from("a"))], true),
            (&[], false),
            (&[Value::Int(1), lossy.clone()], false),
            (&[lossy], false),
        ];
        for (values, expected) in cases {
            assert_eq!(
                NodeByIndexScanOp::can_utilize_index(&in_list(values)),
                expected,
                "IN {values:?}"
            );
            assert_eq!(
                NodeByIndexScanOp::can_utilize_index(&in_list(values)),
                NodeByIndexScanOp::can_utilize_index(&or_of_equals(values)),
                "IN {values:?} must decide as its members did as an Or"
            );
        }
        assert!(
            !NodeByIndexScanOp::can_utilize_index(&IndexQuery::InList {
                key: key(),
                list: Value::Int(1),
            }),
            "an InList that does not hold a list never reaches the index"
        );
    }

    #[test]
    fn empty_in_list_uses_the_explicit_no_match_path() {
        let empty = in_list(&[]);
        assert!(NodeByIndexScanOp::is_empty_in_list(&empty));
        assert!(!NodeByIndexScanOp::can_utilize_index(&empty));
        assert!(!NodeByIndexScanOp::is_empty_in_list(&in_list(&[
            Value::Int(1)
        ])));
    }
}
