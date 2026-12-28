//! Query execution engine.
//!
//! This module contains the [`Runtime`] struct which executes query plans
//! against the graph. The runtime builds a tree of [`BatchOp`] operators
//! that process data in batches of up to 1024 rows.
//!
//! ## Execution Model
//!
//! ```text
//!  IR Plan Tree                BatchOp Tree (built by run_batch)
//! ┌──────────┐               ┌──────────────────┐
//! │  Return  │  ────────►    │  ProjectOp        │◄── yields Batch<'a>
//! │    │     │               │    │              │
//! │  Filter  │               │  FilterOp         │◄── sets selection vector
//! │    │     │               │    │              │
//! │  Expand  │               │  CondTraverseOp   │◄── expands per-row
//! │    │     │               │    │              │
//! │ NodeScan │               │  NodeByLabelScan  │◄── produces BATCH_SIZE rows
//! └──────────┘               └──────────────────┘
//!
//!  query() drives the root BatchOp, collecting result rows into ResultSummary.
//! ```
//!
//! ## Key Types
//!
//! - [`Runtime`]: Main execution context (carries `Pool`, graph ref, plan)
//! - [`ResultSummary`]: Query result with collected rows and statistics
//! - [`BatchOp`]: Enum-dispatch operator tree (28+ variants)
//! - [`Batch`]: Columnar batch of up to 1024 rows
//!
//! ## Write Operations
//!
//! Write operations (CREATE, DELETE, SET) are batched in [`Pending`] and
//! applied atomically by [`CommitOp`] at the end of the query.

use crate::effects::EffectsBuffer;
use crate::{
    graph::graph::{Graph, LabelId, NodeId, RelationshipId},
    identifier_limits::validate_identifier_len,
    index::indexer::{IndexOptions, IndexQuery, IndexType, TextIndexOptions, VectorIndexOptions},
    parser::ast::{ExprIR, QueryExpr, Variable},
    planner::{IR, with_plan_stack},
    runtime::{
        batch::{
            Batch, BatchBuilder, BatchOp, BatchRow, Column, NullBitmap, classify_column,
            classify_exact_column,
        },
        ops::{
            AggregateOp, AllShortestPathsOp, ApplyOp, CartesianProductOp, CommitOp, CondTraverseOp,
            CondVarLenTraverseOp, CreateOp, DeleteOp, DistinctOp, EdgeByFulltextScanOp,
            EdgeByIndexScanOp, EdgeByVectorScanOp, ExpandIntoOp, FilterOp, ForEachOp,
            IncludePendingOp, LimitOp, LoadCsvOp, MergeOp, NodeByFulltextScanOp, NodeByIdSeekOp,
            NodeByIndexScanOp, NodeByLabelAndIdScanOp, NodeByLabelScanOp, NodeByVectorScanOp,
            OptionalOp, OrApplyMultiplexerOp, PathBuilderOp, ProcedureCallOp, ProjectOp, RemoveOp,
            SemiApplyOp, SetOp, SkipOp, SortOp, UnionOp, UnwindOp, ValueHashJoinOp,
        },
        ordermap::OrderMap,
        orderset::OrderSet,
        pending::Pending,
        row::{Row, RowView},
        value::{DeletedNode, DeletedRelationship, Value, ValuesDeduper},
    },
};
use arcstr::ArcStr;
use chrono::{DateTime, Utc};
use orx_tree::{Dyn, DynNode, DynTree, MemoryPolicy, NodeIdx, NodeRef};
use roaring::RoaringTreemap;
use smallvec::SmallVec;
use std::{
    cell::{Cell, LazyCell, OnceCell, Ref, RefCell, RefMut},
    collections::{HashMap, VecDeque},
    marker::PhantomData,
    sync::Arc,
    time::{Duration, Instant},
};
use thin_vec::ThinVec;

/// Query result containing statistics and returned tuples.
pub struct ResultSummary<'a> {
    /// Mutation statistics (nodes created, etc.)
    pub stats: QueryStatistics,
    /// Result batches from the execution pipeline
    pub result: Vec<Batch<'a>>,
}

/// Statistics about query execution and mutations performed.
#[derive(Default)]
pub struct QueryStatistics {
    pub labels_added: usize,
    pub labels_removed: usize,
    pub nodes_created: u64,
    pub relationships_created: usize,
    pub nodes_deleted: u64,
    pub relationships_deleted: usize,
    pub properties_set: usize,
    pub properties_removed: usize,
    pub indexes_created: usize,
    pub indexes_dropped: usize,
    /// Total execution time in milliseconds
    pub execution_time: f64,
    /// Whether the query plan was retrieved from cache
    pub cached: bool,
}

/// Upper bound on attr-id memo entries; queries with more distinct
/// attribute keys (typically per-row computed keys) fall back to the
/// name-map lookup for the excess.
const ATTR_ID_MEMO_CAP: usize = 32;

/// The graph a [`Runtime`] is created on: a read query's published version,
/// or a write query's fork.
// Moved once, into `Runtime::new`: boxing the fork would only add an allocation.
#[allow(clippy::large_enum_variant)]
pub enum QueryGraph {
    Published(Arc<Graph>),
    Fork(Graph),
}

impl From<Arc<Graph>> for QueryGraph {
    fn from(g: Arc<Graph>) -> Self {
        Self::Published(g)
    }
}

impl From<Graph> for QueryGraph {
    fn from(fork: Graph) -> Self {
        Self::Fork(fork)
    }
}

/// Shared access to the graph a [`Runtime`] reads; see [`Runtime::graph`].
pub enum GraphRef<'r> {
    /// A published version needs no borrow: nothing can change it.
    Published(&'r Graph),
    /// A write query's fork, borrowed so it is not changed meanwhile.
    Fork(Ref<'r, Graph>),
}

impl std::ops::Deref for GraphRef<'_> {
    type Target = Graph;

    fn deref(&self) -> &Graph {
        match self {
            Self::Published(g) => g,
            Self::Fork(g) => g,
        }
    }
}

/// The query execution context.
///
/// Runtime holds all state needed to execute a query plan:
/// - Graph reference and parameters
/// - Pending mutations (for deferred writes)
/// - Statistics tracking
/// - Variable bindings cache
///
/// # Lifecycle
/// 1. Create Runtime with graph, parameters, and plan
/// 2. Call `run()` to execute
/// 3. Pending mutations applied at end of execution
/// 4. Return `ResultSummary` with results and stats
pub struct Runtime<'a> {
    /// Query parameters ($param syntax)
    pub parameters: HashMap<String, Value>,
    /// The published version this query reads: a read query's from the
    /// start, a write query's once [`Self::publish`] published its fork.
    published: OnceCell<Arc<Graph>>,
    /// A write query's fork, until [`Self::publish`] takes it. Operators reach
    /// the runtime through shared references, hence the cell. Read both
    /// through [`Self::graph`] / [`Self::graph_mut`].
    fork: RefCell<Option<Graph>>,
    /// Whether this is a write query
    pub write: bool,
    /// Batched mutations (lazy-initialized)
    pub pending: LazyCell<RefCell<Pending>>,
    /// Execution statistics
    pub stats: RefCell<QueryStatistics>,
    /// Query execution plan tree
    pub plan: Arc<DynTree<IR>>,
    /// Root of each nested plan, by id (see `IR::NestedPlans`).
    nested_plans: Vec<NodeIdx<Dyn<IR>>>,
    /// The host value holding this query's locks (see [`crate::locks`]). Reached
    /// through [`Runtime::write_escalation`] by the operators that mutate shared
    /// state, so the dependency is explicit at the point of use.
    write_escalation: &'a dyn crate::locks::WriteEscalation,
    /// Deduplication state for DISTINCT operations, keyed by the DISTINCT
    /// expression's node index plus its aggregation group hash. Uses a
    /// cheap `FxHashMap` over a `(NodeIdx, u64)` tuple so the hot per-row
    /// lookup avoids the previous `format!`-built `String` key (heap alloc +
    /// `NodeIdx` Debug formatting) and SipHash. `NodeIdx` is `Copy`, and the
    /// expression trees it points into are immutable for the query lifetime.
    pub value_dedupers:
        RefCell<rustc_hash::FxHashMap<(NodeIdx<Dyn<ExprIR<Variable>>>, u64), ValuesDeduper>>,
    /// Hashed views of long row-invariant `IN` lists, keyed by the list's
    /// address (see `Eval::in_list`); `None` records a list that cannot be hashed.
    pub in_sets:
        RefCell<rustc_hash::FxHashMap<usize, Option<std::rc::Rc<crate::runtime::eval::InSet>>>>,
    /// Variables to return in query results
    pub return_names: Vec<Variable>,
    /// Debug mode: record operator execution
    pub inspect: bool,
    /// Debug records of operator execution
    pub record: RefCell<Vec<(NodeIdx<Dyn<IR>>, Result<Row, String>)>>,
    /// Folder for LOAD CSV operations
    pub import_folder: String,
    /// Cache of deleted nodes for result consistency
    pub deleted_nodes: RefCell<HashMap<NodeId, DeletedNode>>,
    /// Cache of deleted relationships for result consistency
    pub deleted_relationships: RefCell<HashMap<RelationshipId, DeletedRelationship>>,
    /// Cache for MERGE pattern matching — stores only the created entity
    /// bindings (variable id → value), keyed by the MERGE operator's plan node
    /// and the pattern hash. Per operator, like C's `unique_entities`: another
    /// MERGE clause with an equal pattern binds different variable ids and must
    /// do its own match-or-create.
    pub merge_pattern_cache: RefCell<HashMap<(NodeIdx<Dyn<IR>>, u64), Vec<(u32, Value)>>>,
    /// Pointer-identity memo of resolved node attribute ids. Plan
    /// expressions hold the same `ArcStr` across all rows, so after
    /// the first resolution a lookup is a short pointer scan instead of a
    /// string hash + equality probe. Entries hold the `Arc` so a memoized
    /// address can never be freed and recycled by a different name
    /// mid-query. Capped so per-row computed keys can't grow it unboundedly.
    node_attr_id_memo: RefCell<Vec<(ArcStr, u16)>>,
    /// Relationship-space counterpart of `node_attr_id_memo` (the two id
    /// spaces are independent).
    rel_attr_id_memo: RefCell<Vec<(ArcStr, u16)>>,
    /// Maximum number of result rows to return. Negative means unlimited.
    pub result_set_size: i64,
    /// Effects buffer built before commit, for replication.
    pub effects_buffer: RefCell<Option<EffectsBuffer>>,
    /// Total number of effect records across all commits in this query.
    pub effects_count: Cell<u64>,
    /// How many times this query has borrowed its graph mutably. See
    /// [`Self::mutation_epoch`].
    mutation_epoch: Cell<u64>,
    /// Whether commits should serialize an effects buffer.
    ///
    /// Cleared only when replication has no possible consumer — no AOF, and no
    /// replica has ever attached — because there is no fallback behind it any
    /// more: with verbatim query propagation gone, a write that builds no
    /// buffer is a write nothing can replay. `REPLICATION_CONSUMERS` is
    /// therefore sticky once set, and defaults to set.
    pub build_effects: Cell<bool>,
    /// Timestamp captured at the start of the transaction/query.
    /// Used by `date.transaction()`, `localtime.transaction()`, and `localdatetime.transaction()`
    /// so every call in the same transaction returns the same value.
    pub transaction_timestamp: DateTime<Utc>,
    /// Whether profiling is enabled for this query.
    pub profile: bool,
    /// Per-operator profile data: (records_produced, exclusive_time).
    pub profile_data: RefCell<HashMap<NodeIdx<Dyn<IR>>, (usize, Duration)>>,
    /// Accumulator for child time subtraction during profiling.
    pub profile_child_time: Cell<Duration>,
    /// Optional deadline for query timeout enforcement.
    pub deadline: Option<Instant>,
    /// Maximum memory (bytes) a single query may consume. 0 = unlimited.
    pub mem_capacity: i64,
    /// Function pointer to read the current thread's net memory usage.
    pub current_usage_fn: Option<fn() -> usize>,
    /// Preserves the `'a` lifetime parameter used by borrowing methods.
    _marker: PhantomData<&'a ()>,
}

pub trait GetVariables {
    fn get_variables(&self) -> Vec<Variable>;
}

impl<T: MemoryPolicy> GetVariables for DynNode<'_, IR, T> {
    /// The variables the rows leaving this subtree can carry.
    ///
    /// `Project` and `Aggregate` start a fresh environment, so the walk stops
    /// at them: only what they name survives, which is the output variable of
    /// each projection and of each `(source, output)` copy. Variable ids
    /// restart in every scope, so a variable hidden below a `WITH` would
    /// otherwise pass for the later variable that reuses its id.
    fn get_variables(&self) -> Vec<Variable> {
        let mut vars = vec![];
        let mut queue = VecDeque::from([self.clone()]);
        while let Some(node) = queue.pop_front() {
            match node.data() {
                IR::Optional(variables) => vars.extend(variables.iter().cloned()),
                IR::ProcedureCall {
                    yields: named_outputs,
                    ..
                } => {
                    vars.extend(named_outputs.clone());
                }
                IR::Unwind { var: variable, .. } => vars.push(variable.clone()),
                IR::Create(query_graph)
                | IR::Merge {
                    pattern: query_graph,
                    ..
                } => {
                    for node in query_graph.nodes() {
                        vars.push(node.alias.clone());
                    }
                    for relationship in query_graph.relationships() {
                        vars.push(relationship.alias.clone());
                    }
                    for path in query_graph.paths() {
                        vars.push(path.var.clone());
                    }
                }
                IR::ForEach { var, .. } | IR::LoadCsv { var, .. } => {
                    vars.push(var.clone());
                }
                IR::Delete { .. }
                | IR::Argument(_)
                | IR::Set(_)
                | IR::Remove(_)
                | IR::Filter(_)
                | IR::CartesianProduct
                | IR::ValueHashJoin { .. }
                | IR::Union
                | IR::NestedPlans
                | IR::Apply
                | IR::Sort(_)
                | IR::Skip(_)
                | IR::Limit(_)
                | IR::Distinct
                | IR::Commit
                | IR::IncludePending { .. }
                | IR::CreateIndex { .. }
                | IR::DropIndex { .. } => {}
                // Child 0 is the input; the other children are existence
                // checks whose variables never reach the rows leaving the
                // operator, and their ids may be reused later.
                IR::SemiApply | IR::AntiSemiApply | IR::OrApplyMultiplexer(_) => {
                    queue.extend(node.children().next());
                    continue;
                }
                IR::NodeByLabelScan { node, .. }
                | IR::AllNodeScan(node)
                | IR::NodeByIndexScan { node, .. }
                | IR::NodeByLabelAndIdScan { node, .. }
                | IR::NodeByIdSeek { node, .. } => {
                    vars.push(node.alias.clone());
                }
                IR::NodeByFulltextScan { node, score, .. }
                | IR::NodeByVectorScan { node, score, .. } => {
                    vars.push(node.clone());
                    if let Some(score) = score {
                        vars.push(score.clone());
                    }
                }
                IR::EdgeByFulltextScan { edge, score, .. }
                | IR::EdgeByVectorScan { edge, score, .. } => {
                    vars.push(edge.clone());
                    if let Some(score) = score {
                        vars.push(score.clone());
                    }
                }
                IR::CondTraverse {
                    relationship: query_relationship,
                    ..
                }
                | IR::EdgeByIndexScan {
                    relationship: query_relationship,
                    ..
                }
                | IR::AllShortestPaths(query_relationship)
                | IR::ExpandInto {
                    relationship: query_relationship,
                    ..
                } => {
                    vars.push(query_relationship.alias.clone());
                    vars.push(query_relationship.from.alias.clone());
                    vars.push(query_relationship.to.alias.clone());
                }
                IR::CondVarLenTraverse {
                    relationship: query_relationship,
                    path_var,
                    ..
                } => {
                    vars.push(query_relationship.alias.clone());
                    vars.push(query_relationship.from.alias.clone());
                    vars.push(query_relationship.to.alias.clone());
                    if let Some(path_var) = path_var {
                        vars.push(path_var.clone());
                    }
                }
                IR::PathBuilder(query_paths) => {
                    for path in query_paths {
                        vars.push(path.var.clone());
                    }
                }
                IR::Aggregate {
                    names, projections, ..
                } => {
                    vars.extend(names.iter().cloned());
                    vars.extend(projections.iter().map(|(_, v)| v.clone()));
                    continue;
                }
                IR::Project { exprs, copies } => {
                    vars.extend(exprs.iter().map(|(v, _)| v.clone()));
                    vars.extend(copies.iter().map(|(_, v)| v.clone()));
                    continue;
                }
            }
            queue.extend(node.children());
        }
        vars
    }
}

pub(crate) trait ReturnNames {
    fn get_return_names(&self) -> Vec<Variable>;
}

impl ReturnNames for DynNode<'_, IR> {
    fn get_return_names(&self) -> Vec<Variable> {
        match self.data() {
            IR::Project { exprs: trees, .. } => trees.iter().map(|v| v.0.clone()).collect(),
            IR::Commit => self
                .get_child(0)
                .map_or(vec![], |child| child.get_return_names()),
            IR::ProcedureCall {
                yields: named_outputs,
                ..
            } => named_outputs.clone(),
            IR::NodeByFulltextScan { node, score, .. }
            | IR::NodeByVectorScan { node, score, .. } => {
                let mut v = vec![node.clone()];
                if let Some(score) = score {
                    v.push(score.clone());
                }
                v
            }
            IR::EdgeByFulltextScan { edge, score, .. }
            | IR::EdgeByVectorScan { edge, score, .. } => {
                let mut v = vec![edge.clone()];
                if let Some(score) = score {
                    v.push(score.clone());
                }
                v
            }
            // A Sort may sit on the Apply chain binding its ORDER BY pattern
            // comprehensions; the columns are those of the chain's input.
            IR::Sort(_) => {
                let mut child = self.child(0);
                while matches!(child.data(), IR::Apply) {
                    child = child.child(0);
                }
                child.get_return_names()
            }
            IR::Skip(_) | IR::Limit(_) | IR::Distinct | IR::Union | IR::NestedPlans => {
                self.child(0).get_return_names()
            }
            IR::Aggregate { names, .. } => names.clone(),
            _ => vec![],
        }
    }
}

/// The smallest integer `i` in `i64::MIN..=i64::MAX + 1` whose `f64` image is
/// not below `f`, or `i64::MAX + 1` when none is.
///
/// The `Filter` a seek replaces compares an integer id with a float by first
/// casting the id to `f64`, which is exact up to 2^53 and rounds beyond it, so
/// the cast is searched (it is monotonic) rather than `f.ceil()` assumed.
fn first_id_where(reached: impl Fn(f64) -> bool) -> i128 {
    let (mut lo, mut hi) = (i128::from(i64::MIN), i128::from(i64::MAX) + 1);
    while lo < hi {
        let mid = lo + (hi - lo) / 2;
        if reached(mid as f64) {
            hi = mid;
        } else {
            lo = mid + 1;
        }
    }
    lo
}

/// The smallest id `i` with `(i as f64) >= f`.
fn first_id_ge(f: f64) -> i128 {
    if f.abs() < 9_007_199_254_740_992.0 {
        return f.ceil() as i128;
    }
    first_id_where(|x| x >= f)
}

/// The largest id `i` with `(i as f64) <= f`.
fn last_id_le(f: f64) -> i128 {
    if f.abs() < 9_007_199_254_740_992.0 {
        return f.floor() as i128;
    }
    first_id_where(|x| x > f) - 1
}

impl<'a> Runtime<'a> {
    #[inline]
    pub fn inspect_batch(
        &self,
        idx: NodeIdx<Dyn<IR>>,
        result: &Result<Batch<'_>, String>,
    ) {
        if self.inspect {
            match result {
                Ok(batch) => {
                    let mut record = self.record.borrow_mut();
                    for row in batch.active_indices() {
                        record.push((idx, Ok(BatchRow::new(batch, row).to_owned_row())));
                    }
                }
                Err(err) => {
                    self.record.borrow_mut().push((idx, Err(err.clone())));
                }
            }
        }
    }

    #[must_use]
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        g: impl Into<QueryGraph>,
        parameters: HashMap<String, Value>,
        plan: Arc<DynTree<IR>>,
        inspect: bool,
        import_folder: String,
        result_set_size: i64,
        profile: bool,
        timeout_ms: Option<u64>,
        mem_capacity: i64,
        current_usage_fn: Option<fn() -> usize>,
        write_escalation: &'a dyn crate::locks::WriteEscalation,
    ) -> Self {
        let return_names = plan.root().get_return_names();
        let nested_plans = if matches!(plan.root().data(), IR::NestedPlans) {
            plan.root().children().skip(1).map(|c| c.idx()).collect()
        } else {
            vec![]
        };
        let pending = LazyCell::new((|| RefCell::new(Pending::new())) as fn() -> RefCell<Pending>);
        // A write query runs on its own fork, a read query on a published version.
        let (published, fork) = match g.into() {
            QueryGraph::Published(g) => (OnceCell::from(g), None),
            QueryGraph::Fork(fork) => (OnceCell::new(), Some(fork)),
        };
        let write = fork.is_some();
        if let Some(fork) = &fork {
            pending.borrow_mut().set_schema_baseline(fork);
        }
        Self {
            parameters,
            published,
            fork: RefCell::new(fork),
            write,
            pending,
            stats: RefCell::new(QueryStatistics::default()),
            plan,
            nested_plans,
            write_escalation,
            return_names,
            value_dedupers: RefCell::new(rustc_hash::FxHashMap::default()),
            in_sets: RefCell::new(rustc_hash::FxHashMap::default()),
            inspect,
            record: RefCell::new(vec![]),
            import_folder,
            deleted_nodes: RefCell::new(HashMap::new()),
            deleted_relationships: RefCell::new(HashMap::new()),
            merge_pattern_cache: RefCell::new(HashMap::new()),
            node_attr_id_memo: RefCell::new(Vec::new()),
            rel_attr_id_memo: RefCell::new(Vec::new()),
            result_set_size,
            effects_buffer: RefCell::new(None),
            effects_count: Cell::new(0),
            mutation_epoch: Cell::new(0),
            build_effects: Cell::new(true),
            transaction_timestamp: Utc::now(),
            profile,
            profile_data: RefCell::new(HashMap::new()),
            profile_child_time: Cell::new(Duration::ZERO),
            deadline: timeout_ms.map(|ms| Instant::now() + Duration::from_millis(ms)),
            mem_capacity,
            current_usage_fn,
            _marker: PhantomData,
        }
    }

    /// Check if the query has exceeded its timeout deadline.
    /// Returns `Err("Query timed out")` if the deadline has passed.
    #[inline]
    pub fn check_timeout(&self) -> Result<(), String> {
        if let Some(deadline) = self.deadline
            && Instant::now() >= deadline
        {
            return Err("Query timed out".to_string());
        }
        Ok(())
    }

    #[inline]
    pub fn check_mem_capacity(&self) -> Result<(), String> {
        if self.mem_capacity > 0
            && let Some(usage_fn) = self.current_usage_fn
            && usage_fn() as i64 > self.mem_capacity
        {
            return Err("Query's mem consumption exceeded capacity".to_string());
        }
        Ok(())
    }

    /// The graph this query reads.
    ///
    /// A published version needs no borrow: nothing can change it. A write
    /// query's fork is borrowed per access, since it is also borrowed mutably.
    #[must_use]
    pub fn graph(&self) -> GraphRef<'_> {
        self.published.get().map_or_else(
            || {
                GraphRef::Fork(Ref::map(self.fork.borrow(), |fork| {
                    fork.as_ref()
                        .expect("a write query's fork was refused at commit")
                }))
            },
            |g| GraphRef::Published(g),
        )
    }

    /// The graph this write query mutates, borrowed exclusively.
    ///
    /// # Panics
    ///
    /// On a read query, or a write query whose fork was published: a
    /// published version is never changed. Plans that write are run as write
    /// queries, so this is a planner bug.
    #[must_use]
    pub fn graph_mut(&self) -> RefMut<'_, Graph> {
        self.mutation_epoch.set(self.mutation_epoch.get() + 1);
        RefMut::map(self.fork.borrow_mut(), |fork| {
            fork.as_mut().expect("graph_mut on a published version")
        })
    }

    /// A number that moves whenever this query may have changed its graph, and
    /// never on a read query. An operator that keeps something it read from the
    /// graph across calls to `next()` compares it to know that the graph is
    /// still the one it read: an operator elsewhere in the plan can commit
    /// between two of those calls.
    #[must_use]
    pub const fn mutation_epoch(&self) -> u64 {
        self.mutation_epoch.get()
    }

    /// Publish this write query's fork with `commit`, which takes it by value
    /// and returns the version it published. The query reads that version from
    /// then on, e.g. to serialize its reply.
    ///
    /// # Errors
    ///
    /// Whatever `commit` returns. The fork is gone then: `commit` consumed it.
    ///
    /// # Panics
    ///
    /// On a read query, or if the fork was published already.
    pub fn publish<E>(
        &self,
        commit: impl FnOnce(Graph) -> Result<Arc<Graph>, E>,
    ) -> Result<(), E> {
        let fork = self
            .fork
            .borrow_mut()
            .take()
            .expect("a write query's fork is published once");
        let published = commit(fork)?;
        assert!(self.published.set(published).is_ok(), "published once");
        Ok(())
    }

    /// Become a writer before mutating shared state (the index), handing the
    /// host this query's fork to check and rebase ([`WriteEscalation`]).
    ///
    /// Not a guard: the host owns the locks for the whole query — they must
    /// outlive `query()` so the host can commit — so this only *changes mode*,
    /// never releases.
    ///
    /// # Errors
    ///
    /// If the host refuses the escalation.
    ///
    /// [`WriteEscalation`]: crate::locks::WriteEscalation
    pub fn upgrade_to_write(&self) -> Result<(), String> {
        self.write_escalation
            .upgrade_to_write(&mut self.graph_mut(), true)
    }

    /// Become a writer to publish this `Commit`'s index documents: as
    /// [`Self::upgrade_to_write`], telling the host whether there are any RediSearch
    /// documents to publish. Without them the commit changes nothing outside this
    /// query's version, so the host may keep the query beside the readers.
    ///
    /// # Errors
    ///
    /// If the host refuses the escalation.
    pub fn upgrade_to_commit(&self) -> Result<(), String> {
        let shared = !self.pending.borrow().deferred_docs.is_empty();
        self.write_escalation
            .upgrade_to_write(&mut self.graph_mut(), shared)
    }

    /// Undo the index documents earlier `Commit`s published, after this query
    /// failed. See [`Pending::resync_published_indexes`].
    pub fn resync_published_indexes(
        &self,
        committed: &Graph,
    ) {
        self.pending
            .borrow_mut()
            .resync_published_indexes(committed, &self.graph());
    }

    /// Write this `Commit`'s index documents to RediSearch. Writer mode only.
    pub fn commit_deferred_indexes(&self) {
        self.pending
            .borrow_mut()
            .commit_deferred_indexes(&mut self.graph_mut());
    }

    pub fn query(&'a self) -> Result<ResultSummary<'a>, String> {
        // Building, pulling and dropping the operator tree all recurse once
        // per plan level.
        with_plan_stack(&self.plan, || self.query_inner())
    }

    fn query_inner(&'a self) -> Result<ResultSummary<'a>, String> {
        let start = Instant::now();
        let idx = self.plan.root().idx();
        let labels_count = self.graph().labels_count();
        let mut result = vec![];
        let mut batch_op = self.run_batch(idx)?;
        if self.result_set_size >= 0 {
            let limit = self.result_set_size as usize;
            let mut total: usize = 0;
            for batch_result in &mut batch_op {
                let mut batch = batch_result?;
                total += batch.active_len();
                if total >= limit {
                    let keep = batch.active_len() - (total - limit);
                    let sel: Vec<u16> = batch
                        .active_indices()
                        .take(keep)
                        .map(|i| i as u16)
                        .collect();
                    batch.set_selection(sel);
                    result.push(batch);
                    // Drain remaining batches so CommitOp and pending
                    // mutations run to completion, but only for write
                    // queries that actually have a Commit in the plan.
                    if self.write {
                        for remaining in &mut batch_op {
                            remaining?;
                        }
                    }
                    break;
                }
                result.push(batch);
            }
        } else {
            for batch_result in &mut batch_op {
                let batch = batch_result?;
                result.push(batch);
            }
        }
        let run_duration = start.elapsed();

        self.stats.borrow_mut().labels_added += self.graph().labels_count() - labels_count;
        self.stats.borrow_mut().execution_time = run_duration.as_secs_f64() * 1000.0;
        Ok(ResultSummary {
            stats: self.stats.take(),
            result,
        })
    }

    /// Creates a single-row default batch.
    fn default_batch(&self) -> Batch<'_> {
        let mut builder = BatchBuilder::new();
        builder.push_row(&Row::new());
        builder.finish()
    }

    /// Walk IR ancestors from `idx` upward to find the effective limit.
    /// Returns `None` if a non-transparent operation is encountered before
    /// a Limit node, or if no Limit ancestor exists.
    /// Only transparent operators (Project, Skip) are safe to propagate
    /// through — Sort is NOT transparent because it needs all rows.
    fn effective_limit(
        &self,
        idx: NodeIdx<Dyn<IR>>,
    ) -> Option<usize> {
        let mut cur = idx;
        while let Some(parent) = self.plan.node(cur).parent() {
            match parent.data() {
                IR::Limit(expr) => {
                    let val = super::eval::ExprEval::from_runtime(self)
                        .eval(expr, expr.root().idx(), super::eval::NO_ROW, None)
                        .ok()?;
                    return match val {
                        Value::Int(n) if n >= 0 => Some(n as usize),
                        _ => None,
                    };
                }
                // These operators pass rows through 1:1 or 1:N — limit still
                // provides a useful early-stop hint through them.
                IR::Project { .. }
                | IR::Skip(_)
                | IR::CondTraverse { .. }
                | IR::ExpandInto { .. } => {}
                // Everything else is a barrier.
                _ => {
                    return None;
                }
            }
            cur = parent.idx();
        }
        None
    }

    /// Walk IR ancestors from `idx` upward to find the effective skip.
    /// Returns 0 if a row-reducing or eager operation is encountered before
    /// a Skip node, or if no Skip ancestor exists.
    fn effective_skip(
        &self,
        idx: NodeIdx<Dyn<IR>>,
    ) -> usize {
        let mut cur = idx;
        while let Some(parent) = self.plan.node(cur).parent() {
            match parent.data() {
                IR::Skip(expr) => {
                    let val = super::eval::ExprEval::from_runtime(self)
                        .eval(expr, expr.root().idx(), super::eval::NO_ROW, None)
                        .ok();
                    return match val {
                        Some(Value::Int(n)) if n >= 0 => n as usize,
                        _ => 0,
                    };
                }
                // Safe pass-through operators.
                IR::Project { .. } | IR::Limit(_) => {}
                // Everything else is a barrier.
                _ => {
                    return 0;
                }
            }
            cur = parent.idx();
        }
        0
    }

    /// Combined downstream row budget for `idx`: `effective_limit + effective_skip`,
    /// or `None` when no usable `Limit` ancestor exists. Accounts for both limit
    /// and skip so a capped operator produces enough rows for a downstream
    /// `SkipOp` + `LimitOp` pipeline.
    fn record_cap(
        &self,
        idx: NodeIdx<Dyn<IR>>,
    ) -> Option<usize> {
        self.effective_limit(idx)
            .map(|l| l.saturating_add(self.effective_skip(idx)))
    }

    /// Returns the IR child indices that must be built before `idx` itself.
    /// Mirrors the per-variant recursion pattern that `build_batch_op` expects.
    fn children_to_recurse(
        &self,
        idx: NodeIdx<Dyn<IR>>,
    ) -> Vec<NodeIdx<Dyn<IR>>> {
        let node = self.plan.node(idx);
        match node.data() {
            IR::Union | IR::Argument(_) | IR::CreateIndex { .. } | IR::DropIndex { .. } => {
                Vec::new()
            }
            IR::CartesianProduct => node.children().map(|c| c.idx()).collect(),
            IR::ValueHashJoin { .. } => {
                vec![node.child(0).idx(), node.child(1).idx()]
            }
            IR::Optional(_) | IR::Merge { .. } | IR::ForEach { .. } => {
                if node.num_children() > 1 {
                    vec![node.child(0).idx()]
                } else {
                    Vec::new()
                }
            }
            _ => node.get_child(0).map_or_default(|c| vec![c.idx()]),
        }
    }

    /// Run nested plan `id` with `row` as its argument row and return the
    /// list it collects into `result`.
    pub fn run_nested_plan(
        &'a self,
        id: u32,
        result: &Variable,
        row: &Row,
    ) -> Result<Value, String> {
        let idx = *self
            .nested_plans
            .get(id as usize)
            .ok_or_else(|| format!("nested plan #{id} not found"))?;
        let mut op = self.run_batch(idx)?;
        let mut arg = BatchBuilder::new();
        arg.push_row(row);
        op.set_argument_batch(arg.finish());
        // The plan's root is the comprehension's keyless collect (see
        // `Planner::build_pattern_comprehension_plan`), which drains its
        // input and yields a single batch of a single row: the list, empty
        // when nothing matched. Anything else is a planner bug.
        let missing = || format!("nested plan #{id} produced no result");
        let batch = op.next().ok_or_else(missing)??;
        let row = batch.active_indices().next().ok_or_else(missing)?;
        batch.value_at(result.id, row).ok_or_else(missing)
    }

    /// Iteratively builds a batch-mode operator tree for the given IR node.
    ///
    /// The recursive form was prone to stack overflow under ASAN: the body
    /// is a giant match over ~60 IR variants, so each frame holds the full
    /// `BatchOp` enum (~41 KB). Deep plans (Optional/Aggregate/Delete/ForEach
    /// chains) under ASAN's 2-3x frame inflation exhausted the default 2 MB
    /// thread stack mid-walk. Postorder iteration moves the per-node state
    /// to the heap so depth is bounded only by available memory.
    pub fn run_batch(
        &'a self,
        idx: NodeIdx<Dyn<IR>>,
    ) -> Result<BatchOp<'a>, String> {
        enum Frame<I> {
            Pre(I),
            Post(I, usize),
        }
        let mut work: Vec<Frame<NodeIdx<Dyn<IR>>>> = vec![Frame::Pre(idx)];
        let mut built: Vec<BatchOp<'a>> = Vec::new();
        while let Some(f) = work.pop() {
            match f {
                Frame::Pre(cur) => {
                    let kids = self.children_to_recurse(cur);
                    let n = kids.len();
                    work.push(Frame::Post(cur, n));
                    for kid in kids.into_iter().rev() {
                        work.push(Frame::Pre(kid));
                    }
                }
                Frame::Post(cur, n) => {
                    let start = built.len() - n;
                    let kids: Vec<BatchOp<'a>> = built.drain(start..).collect();
                    let op = self.build_batch_op(cur, kids)?;
                    built.push(op);
                }
            }
        }
        built.pop().ok_or_else(|| String::from("empty plan tree"))
    }

    /// Constructs a single `BatchOp` for `idx`, consuming the already-built
    /// children that were produced by `run_batch`'s postorder walk.
    fn build_batch_op(
        &'a self,
        idx: NodeIdx<Dyn<IR>>,
        children: Vec<BatchOp<'a>>,
    ) -> Result<BatchOp<'a>, String> {
        let mut children = children.into_iter();
        let pop_or_once = |it: &mut std::vec::IntoIter<BatchOp<'a>>| -> BatchOp<'a> {
            it.next()
                .unwrap_or_else(|| BatchOp::Once(Some(self.default_batch())))
        };
        let pop_or_argument = |it: &mut std::vec::IntoIter<BatchOp<'a>>| -> BatchOp<'a> {
            it.next()
                .unwrap_or_else(|| BatchOp::Argument(Some(self.default_batch())))
        };
        match self.plan.node(idx).data() {
            IR::NodeByLabelScan { .. } | IR::AllNodeScan(_) => {
                let child = pop_or_once(&mut children);
                let ir = self.plan.node(idx).data();
                let node_pattern = match ir {
                    IR::NodeByLabelScan { node } => node,
                    IR::AllNodeScan(n) => n,
                    _ => unreachable!(),
                };
                let record_cap = self.record_cap(idx);
                Ok(BatchOp::NodeByLabelScan(NodeByLabelScanOp::new(
                    self,
                    Box::new(child),
                    node_pattern,
                    idx,
                    record_cap,
                )))
            }
            IR::IncludePending { node } => {
                let child = pop_or_once(&mut children);
                Ok(BatchOp::IncludePending(IncludePendingOp::new(
                    self,
                    Box::new(child),
                    node,
                    idx,
                )))
            }
            IR::Filter(tree) => {
                let child = pop_or_once(&mut children);
                Ok(BatchOp::Filter(FilterOp::new(
                    self,
                    Box::new(child),
                    tree,
                    idx,
                )))
            }
            IR::Project {
                exprs: trees,
                copies: copy_from_parent,
            } => {
                let child = pop_or_once(&mut children);
                Ok(BatchOp::Project(ProjectOp::new(
                    self,
                    Box::new(child),
                    trees,
                    copy_from_parent,
                    idx,
                )))
            }
            IR::Skip(skip) => {
                let child = pop_or_once(&mut children);
                let Value::Int(skip) = {
                    let this = &self;
                    let idx = skip.root().idx();
                    super::eval::ExprEval::from_runtime(this).eval(
                        skip,
                        idx,
                        super::eval::NO_ROW,
                        None,
                    )
                }?
                else {
                    return Err(String::from("Skip operator requires an integer argument"));
                };
                if skip < 0 {
                    return Err(format!("SKIP must be a non-negative integer, got {skip}"));
                }
                Ok(BatchOp::Skip(SkipOp::new(
                    self,
                    Box::new(child),
                    skip as usize,
                    idx,
                )))
            }
            IR::Limit(limit) => {
                let child = pop_or_once(&mut children);
                let Value::Int(limit) = {
                    let this = &self;
                    let idx = limit.root().idx();
                    super::eval::ExprEval::from_runtime(this).eval(
                        limit,
                        idx,
                        super::eval::NO_ROW,
                        None,
                    )
                }?
                else {
                    return Err(String::from("Limit operator requires an integer argument"));
                };
                if limit < 0 {
                    return Err(format!("LIMIT must be a non-negative integer, got {limit}"));
                }
                Ok(BatchOp::Limit(LimitOp::new(
                    self,
                    Box::new(child),
                    limit as usize,
                    idx,
                )))
            }
            IR::Distinct => {
                let child = pop_or_once(&mut children);
                Ok(BatchOp::Distinct(DistinctOp::new(
                    self,
                    Box::new(child),
                    idx,
                )))
            }
            IR::Sort(trees) => {
                let limit = self.effective_limit(idx);
                let skip = self.effective_skip(idx);
                let child = pop_or_once(&mut children);
                Ok(BatchOp::Sort(SortOp::new(
                    self,
                    Box::new(child),
                    trees,
                    idx,
                    limit,
                    skip,
                )))
            }
            IR::Aggregate {
                keys,
                aggregations: agg,
                projections: copy_from_parent,
                ..
            } => {
                let child = pop_or_once(&mut children);
                Ok(BatchOp::Aggregate(AggregateOp::new(
                    self,
                    Box::new(child),
                    keys,
                    agg,
                    copy_from_parent,
                    idx,
                )))
            }
            IR::Unwind {
                expr: list,
                var: name,
            } => {
                // A downstream Skip/Limit bounds how many expanded rows are
                // needed; pass it through so packing stays lazy under `LIMIT`.
                let record_cap = self.record_cap(idx);
                let child = pop_or_once(&mut children);
                Ok(BatchOp::Unwind(UnwindOp::new(
                    self,
                    Box::new(child),
                    list,
                    name,
                    record_cap,
                    idx,
                )))
            }
            IR::CondTraverse {
                relationship: relationship_pattern,
                emit_relationship,
                sibling_edges,
                transposed,
                chain,
                optional,
                bind_relationship,
            } => {
                // Account for both limit and skip so the traverse produces
                // enough rows for a downstream SkipOp + LimitOp pipeline.
                let record_cap = self.record_cap(idx);
                let child = pop_or_once(&mut children);
                Ok(BatchOp::CondTraverse(CondTraverseOp::new(
                    self,
                    Box::new(child),
                    relationship_pattern,
                    *emit_relationship,
                    sibling_edges,
                    *transposed,
                    chain,
                    *optional,
                    *bind_relationship,
                    idx,
                    record_cap,
                )))
            }
            IR::ExpandInto {
                relationship: relationship_pattern,
                emit_relationship,
                sibling_edges,
            } => {
                // Account for both limit and skip so the traverse produces
                // enough rows for a downstream SkipOp + LimitOp pipeline.
                let record_cap = self.record_cap(idx);
                let child = pop_or_once(&mut children);
                Ok(BatchOp::ExpandInto(ExpandIntoOp::new(
                    self,
                    Box::new(child),
                    relationship_pattern,
                    *emit_relationship,
                    sibling_edges,
                    idx,
                    record_cap,
                )))
            }
            IR::NodeByIdSeek { node, filter } => {
                let child = pop_or_once(&mut children);
                Ok(BatchOp::NodeByIdSeek(NodeByIdSeekOp::new(
                    self,
                    Box::new(child),
                    node,
                    filter,
                    idx,
                )))
            }
            IR::NodeByIndexScan { node, index, query } => {
                let child = pop_or_once(&mut children);
                let record_cap = self.record_cap(idx);
                Ok(BatchOp::NodeByIndexScan(NodeByIndexScanOp::new(
                    self,
                    Box::new(child),
                    node,
                    index,
                    query,
                    idx,
                    record_cap,
                )))
            }
            IR::EdgeByIndexScan {
                relationship,
                query,
                transposed,
            } => {
                let child = pop_or_once(&mut children);
                let record_cap = self.record_cap(idx);
                Ok(BatchOp::EdgeByIndexScan(EdgeByIndexScanOp::new(
                    self,
                    Box::new(child),
                    relationship,
                    query,
                    *transposed,
                    idx,
                    record_cap,
                )))
            }
            IR::CartesianProduct => {
                let child = pop_or_once(&mut children);
                let right_children: Vec<BatchOp<'_>> = children.collect();
                Ok(BatchOp::CartesianProduct(CartesianProductOp::new(
                    self,
                    Box::new(child),
                    right_children,
                    idx,
                )))
            }
            IR::ValueHashJoin { lhs_exp, rhs_exp } => {
                let child = pop_or_once(&mut children);
                let right = children
                    .next()
                    .ok_or_else(|| String::from("ValueHashJoin missing right child"))?;
                Ok(BatchOp::ValueHashJoin(ValueHashJoinOp::new(
                    self,
                    Box::new(child),
                    Box::new(right),
                    lhs_exp,
                    rhs_exp,
                    idx,
                )))
            }
            IR::Apply => {
                let child = pop_or_once(&mut children);
                Ok(BatchOp::Apply(ApplyOp::new(self, Box::new(child), idx)))
            }
            IR::SemiApply | IR::AntiSemiApply => {
                let is_anti = matches!(self.plan.node(idx).data(), IR::AntiSemiApply);
                let child = pop_or_once(&mut children);
                Ok(BatchOp::SemiApply(SemiApplyOp::new(
                    self,
                    Box::new(child),
                    is_anti,
                    idx,
                )))
            }
            IR::Optional(vars) => {
                let child = pop_or_once(&mut children);
                Ok(BatchOp::Optional(OptionalOp::new(
                    self,
                    Box::new(child),
                    vars,
                    idx,
                )))
            }
            IR::Create(pattern) => {
                let child = pop_or_once(&mut children);
                Ok(BatchOp::Create(CreateOp::new(
                    self,
                    Box::new(child),
                    pattern,
                    idx,
                )))
            }
            IR::Delete { exprs: trees, .. } => {
                let child = pop_or_once(&mut children);
                Ok(BatchOp::Delete(DeleteOp::new(
                    self,
                    Box::new(child),
                    trees,
                    idx,
                )))
            }
            IR::Set(items) => {
                let child = pop_or_once(&mut children);
                Ok(BatchOp::Set(SetOp::new(self, Box::new(child), items, idx)))
            }
            IR::Remove(items) => {
                let child = pop_or_once(&mut children);
                Ok(BatchOp::Remove(RemoveOp::new(
                    self,
                    Box::new(child),
                    items,
                    idx,
                )))
            }
            IR::Merge {
                pattern,
                on_create: on_create_set_items,
                on_match: on_match_set_items,
            } => {
                let child = pop_or_argument(&mut children);
                Ok(BatchOp::Merge(MergeOp::new(
                    self,
                    Box::new(child),
                    pattern,
                    on_create_set_items,
                    on_match_set_items,
                    idx,
                )))
            }
            IR::Commit => {
                let child = pop_or_once(&mut children);
                Ok(BatchOp::Commit(CommitOp::new(self, Box::new(child), idx)?))
            }
            IR::ForEach { list, var } => {
                // ForEach has 1 or 2 children:
                //   - If 2 children: child(0) = input from preceding clause, child(1) = body sub-plan
                //   - If 1 child: child(0) = body sub-plan, input comes via Argument
                //     (Argument allows set_argument_batch to inject the parent env)
                let child = pop_or_argument(&mut children);
                Ok(BatchOp::ForEach(ForEachOp::new(
                    self,
                    Box::new(child),
                    list,
                    var,
                    idx,
                )))
            }
            IR::Union => Ok(BatchOp::Union(UnionOp::new(self, idx))),
            // The query's plan is child 0; the nested plans run on demand.
            IR::NestedPlans => Ok(pop_or_once(&mut children)),
            IR::PathBuilder(paths) => {
                let child = pop_or_once(&mut children);
                Ok(BatchOp::PathBuilder(PathBuilderOp::new(
                    self,
                    Box::new(child),
                    paths,
                    idx,
                )))
            }
            IR::LoadCsv {
                file_path,
                headers,
                delimiter,
                var,
            } => {
                let child = pop_or_once(&mut children);
                Ok(BatchOp::LoadCsv(LoadCsvOp::new(
                    self,
                    Box::new(child),
                    file_path,
                    headers,
                    delimiter,
                    var,
                    idx,
                )))
            }
            IR::ProcedureCall {
                func,
                args: trees,
                yields: name_outputs,
            } => {
                let child = pop_or_once(&mut children);
                Ok(BatchOp::ProcedureCall(ProcedureCallOp::new(
                    self,
                    Box::new(child),
                    func,
                    trees,
                    name_outputs,
                    idx,
                )?))
            }
            IR::NodeByFulltextScan {
                node,
                label,
                query,
                score,
            } => {
                // A downstream Skip/Limit bounds how many results are needed;
                // pass it through so the scan drains just enough index results.
                let record_cap = self.record_cap(idx);
                let child = pop_or_once(&mut children);
                Ok(BatchOp::NodeByFulltextScan(NodeByFulltextScanOp::new(
                    self,
                    Box::new(child),
                    node,
                    label,
                    query,
                    score,
                    record_cap,
                    idx,
                )))
            }
            IR::EdgeByFulltextScan {
                edge,
                label,
                query,
                score,
            } => {
                // A downstream Skip/Limit bounds how many results are needed;
                // pass it through so the scan drains just enough index results.
                let record_cap = self.record_cap(idx);
                let child = pop_or_once(&mut children);
                Ok(BatchOp::EdgeByFulltextScan(EdgeByFulltextScanOp::new(
                    self,
                    Box::new(child),
                    edge,
                    label,
                    query,
                    score,
                    record_cap,
                    idx,
                )))
            }
            IR::NodeByVectorScan {
                node,
                label,
                attr,
                k,
                vector,
                score,
            } => {
                let child = pop_or_once(&mut children);
                Ok(BatchOp::NodeByVectorScan(NodeByVectorScanOp::new(
                    self,
                    Box::new(child),
                    node,
                    label,
                    attr,
                    k,
                    vector,
                    score,
                    idx,
                )))
            }
            IR::EdgeByVectorScan {
                edge,
                label,
                attr,
                k,
                vector,
                score,
            } => {
                let child = pop_or_once(&mut children);
                Ok(BatchOp::EdgeByVectorScan(EdgeByVectorScanOp::new(
                    self,
                    Box::new(child),
                    edge,
                    label,
                    attr,
                    k,
                    vector,
                    score,
                    idx,
                )))
            }
            IR::NodeByLabelAndIdScan { node, filter } => {
                let child = pop_or_once(&mut children);
                let record_cap = self.record_cap(idx);
                Ok(BatchOp::NodeByLabelAndIdScan(NodeByLabelAndIdScanOp::new(
                    self,
                    Box::new(child),
                    node,
                    filter,
                    idx,
                    record_cap,
                )))
            }
            IR::CondVarLenTraverse {
                relationship: relationship_pattern,
                edge_filter,
                emit_path,
                path_var,
                ..
            } => {
                let child = pop_or_once(&mut children);
                let record_cap = self.record_cap(idx);
                Ok(BatchOp::CondVarLenTraverse(CondVarLenTraverseOp::new(
                    self,
                    Box::new(child),
                    relationship_pattern,
                    edge_filter.as_ref(),
                    *emit_path,
                    path_var.as_ref().map(|v| v.id),
                    idx,
                    record_cap,
                )))
            }
            IR::AllShortestPaths(relationship_pattern) => {
                let child = pop_or_once(&mut children);
                Ok(BatchOp::AllShortestPaths(AllShortestPathsOp::new(
                    self,
                    Box::new(child),
                    relationship_pattern,
                    idx,
                )))
            }
            IR::OrApplyMultiplexer(anti_flags) => {
                let child = pop_or_once(&mut children);
                Ok(BatchOp::OrApplyMultiplexer(OrApplyMultiplexerOp::new(
                    self,
                    Box::new(child),
                    anti_flags,
                    idx,
                )))
            }
            IR::Argument(_) => Ok(BatchOp::Argument(Some(self.default_batch()))),
            IR::CreateIndex {
                label,
                attrs,
                index_type,
                entity_type,
                options,
            } => super::index_ddl::create_index(
                self,
                label,
                attrs,
                *index_type,
                *entity_type,
                options.as_ref(),
            ),
            IR::DropIndex {
                label,
                attrs,
                index_type,
                entity_type,
            } => super::index_ddl::drop_index(self, label, attrs, *index_type, *entity_type),
        }
    }

    /// Narrow the id range `[0, max_node_id]` by every `id(n) <op> expr`
    /// conjunct the optimizer folded into a seek, or `None` when no id can
    /// satisfy them all.
    ///
    /// The seek must return exactly the rows the `Filter` it replaced would
    /// keep, so each bound follows Cypher's comparison of an integer id:
    /// a negative bound is simply below every id (`id(n) > -1` keeps them
    /// all, `id(n) <= -1` none), a float compares numerically (`id(n) = 1.0`
    /// is node 1, `id(n) > 1.5` starts at 2), and a null, NaN or
    /// non-numeric bound never compares true, so no row survives.
    pub fn evaluate_id_filter<R: super::row::RowView + ?Sized>(
        &self,
        filter: &Vec<(QueryExpr<Variable>, ExprIR<Variable>)>,
        vars: &R,
    ) -> Result<Option<RoaringTreemap>, String> {
        // Inclusive bounds, widened to i128 so that any `i64` and any finite
        // float fit; `±inf` saturates, and the `± 1` below saturates with it.
        // Bound the seek by where the id space ends, not by `max_node_id`,
        // which is 0 both when id 0 is the only id and when no id was ever
        // handed out. With an empty id space `max` is 0 here, and the
        // `node_count() == 0` check below returns no ids.
        let mut min = 0i128;
        let mut max = i128::from(self.graph().node_id_bound().saturating_sub(1));
        for (expr, op) in filter {
            let value = {
                let idx = expr.root().idx();
                super::eval::ExprEval::from_runtime(self).eval(expr, idx, Some(vars), None)
            }?;
            // The smallest id `>=` and the largest id `<=` the bound, so that a
            // non-integer bound turns every operator into an integer one:
            // `id > 1.5` is `id >= 2`, `id <= 1.5` is `id <= 1`, and
            // `id = 1.5` has no solution because `ceil > floor`.
            let (ceil, floor) = match value {
                Value::Int(id) => (i128::from(id), i128::from(id)),
                Value::Float(f) if !f.is_nan() => (first_id_ge(f), last_id_le(f)),
                _ => return Ok(None),
            };
            match op {
                ExprIR::Eq => {
                    min = min.max(ceil);
                    max = max.min(floor);
                }
                ExprIR::Gt => min = min.max(floor.saturating_add(1)),
                ExprIR::Ge => min = min.max(ceil),
                ExprIR::Lt => max = max.min(ceil.saturating_sub(1)),
                ExprIR::Le => max = max.min(floor),
                _ => {
                    unreachable!()
                }
            }
            if min > max {
                return Ok(None);
            }
        }
        // No live nodes means nothing to seek, including the case where ids
        // were handed out before but every node has since been deleted.
        if self.graph().node_count() == 0 {
            return Ok(None);
        }
        // `0 <= min <= max < node_id_bound`, so both fit in a `u64`.
        let mut result = RoaringTreemap::new();
        result.insert_range(min as u64..=max as u64);
        Ok(Some(result))
    }

    /// Resolve an attribute name to its id (creating it if needed) and
    /// record the pending node property change.
    pub(crate) fn set_pending_node_attr(
        &self,
        id: NodeId,
        key: &ArcStr,
        value: Value,
    ) -> Result<(), String> {
        validate_identifier_len(key, "Property name")?;
        let attr_id = Self::memo_lookup(&self.node_attr_id_memo, key).unwrap_or_else(|| {
            let attr_id = self.graph_mut().get_or_create_node_attr_id(key);
            Self::memo_insert(&self.node_attr_id_memo, key, attr_id);
            attr_id
        });
        self.pending
            .borrow_mut()
            .set_node_attribute(id, attr_id, value)
    }

    /// Resolve an attribute name to its id (creating it if needed) and
    /// record the pending relationship property change.
    pub(crate) fn set_pending_relationship_attr(
        &self,
        id: RelationshipId,
        key: &ArcStr,
        value: Value,
    ) -> Result<(), String> {
        validate_identifier_len(key, "Property name")?;
        let attr_id = Self::memo_lookup(&self.rel_attr_id_memo, key).unwrap_or_else(|| {
            let attr_id = self.graph_mut().get_or_create_rel_attr_id(key);
            Self::memo_insert(&self.rel_attr_id_memo, key, attr_id);
            attr_id
        });
        self.pending
            .borrow_mut()
            .set_relationship_attribute(id, attr_id, value)
    }

    fn memo_lookup(
        memo: &RefCell<Vec<(ArcStr, u16)>>,
        attr: &ArcStr,
    ) -> Option<u16> {
        memo.borrow()
            .iter()
            .find(|(name, _)| ArcStr::ptr_eq(name, attr))
            .map(|&(_, id)| id)
    }

    fn memo_insert(
        memo: &RefCell<Vec<(ArcStr, u16)>>,
        attr: &ArcStr,
        id: u16,
    ) {
        let mut memo = memo.borrow_mut();
        // Bounded memo with no eviction: once full, further names simply
        // aren't memoized and fall back to the graph's name table lookup.
        if memo.len() < ATTR_ID_MEMO_CAP {
            memo.push((attr.clone(), id));
        }
    }

    /// Memoized `Graph::get_node_attr_id`. Never memoizes a miss: the id
    /// may be created later in the same query.
    fn node_attr_id(
        &self,
        g: &Graph,
        attr: &ArcStr,
    ) -> Option<u16> {
        if let Some(id) = Self::memo_lookup(&self.node_attr_id_memo, attr) {
            return Some(id);
        }
        let id = g.get_node_attr_id(attr)?;
        Self::memo_insert(&self.node_attr_id_memo, attr, id);
        Some(id)
    }

    /// Memoized `Graph::get_rel_attr_id`.
    fn rel_attr_id(
        &self,
        g: &Graph,
        attr: &ArcStr,
    ) -> Option<u16> {
        if let Some(id) = Self::memo_lookup(&self.rel_attr_id_memo, attr) {
            return Some(id);
        }
        let id = g.get_rel_attr_id(attr)?;
        Self::memo_insert(&self.rel_attr_id_memo, attr, id);
        Some(id)
    }

    /// The attribute ids `query` reads, each resolved once: a scan evaluating the query on every
    /// node would otherwise look the names up per row. `None` for a name no node has.
    #[must_use]
    pub fn resolve_node_query_attrs(
        &self,
        query: &IndexQuery<Value>,
    ) -> Vec<(ArcStr, Option<u16>)> {
        let g = self.graph();
        let mut keys = Vec::new();
        query.keys(&mut keys);
        keys.into_iter()
            .map(|key| {
                let id = self.node_attr_id(&g, &key);
                (key, id)
            })
            .collect()
    }

    /// [`Self::resolve_node_query_attrs`] for relationship attributes.
    #[must_use]
    pub fn resolve_relationship_query_attrs(
        &self,
        query: &IndexQuery<Value>,
    ) -> Vec<(ArcStr, Option<u16>)> {
        let g = self.graph();
        let mut keys = Vec::new();
        query.keys(&mut keys);
        keys.into_iter()
            .map(|key| {
                let id = self.rel_attr_id(&g, &key);
                (key, id)
            })
            .collect()
    }

    /// Whether node `id` satisfies `query`, reading its attributes as this query sees them: the
    /// staged writes first, then the graph. `attrs` is [`Self::resolve_node_query_attrs`].
    #[must_use]
    pub fn node_holds(
        &self,
        id: NodeId,
        query: &IndexQuery<Value>,
        attrs: &[(ArcStr, Option<u16>)],
    ) -> bool {
        let g = self.graph();
        query.holds(&mut |key| {
            let attr = attrs.iter().find(|(k, _)| k == key)?.1?;
            self.pending
                .borrow()
                .get_node_attribute(id, attr)
                .cloned()
                .or_else(|| g.get_node_attribute_by_idx(id, attr))
        })
    }

    /// Whether this query has staged an attribute write on a node: until it has, the index and
    /// the graph agree. Does not start the staging area.
    #[must_use]
    pub fn has_staged_node_attrs(&self) -> bool {
        LazyCell::get(&self.pending).is_some_and(|p| p.borrow().has_node_attrs())
    }

    /// [`Self::has_staged_node_attrs`] for relationships.
    #[must_use]
    pub fn has_staged_relationship_attrs(&self) -> bool {
        LazyCell::get(&self.pending).is_some_and(|p| p.borrow().has_relationship_attrs())
    }

    /// [`IndexQuery::confirms_hit`] for node `id`, a hit of the index.
    #[must_use]
    pub fn node_hit_confirmed(
        &self,
        id: NodeId,
        query: &IndexQuery<Value>,
        may_return_false_hits: bool,
        attrs: &[(ArcStr, Option<u16>)],
    ) -> bool {
        let g = self.graph();
        let pending = self.pending.borrow();
        let staged = pending.has_node_attrs()
            && attrs
                .iter()
                .any(|(_, a)| a.is_some_and(|a| pending.get_node_attribute(id, a).is_some()));
        query.confirms_hit(staged, may_return_false_hits, &mut |key| {
            let attr = attrs.iter().find(|(k, _)| k == key)?.1?;
            pending
                .get_node_attribute(id, attr)
                .cloned()
                .or_else(|| g.get_node_attribute_by_idx(id, attr))
        })
    }

    /// [`Self::node_hit_confirmed`] for relationship `id`.
    #[must_use]
    pub fn relationship_hit_confirmed(
        &self,
        id: RelationshipId,
        query: &IndexQuery<Value>,
        may_return_false_hits: bool,
        attrs: &[(ArcStr, Option<u16>)],
    ) -> bool {
        let g = self.graph();
        let pending = self.pending.borrow();
        let staged = pending.has_relationship_attrs()
            && attrs.iter().any(|(_, a)| {
                a.is_some_and(|a| pending.get_relationship_attribute(id, a).is_some())
            });
        query.confirms_hit(staged, may_return_false_hits, &mut |key| {
            let attr = attrs.iter().find(|(k, _)| k == key)?.1?;
            pending
                .get_relationship_attribute(id, attr)
                .cloned()
                .or_else(|| g.get_relationship_attribute_by_idx(id, attr))
        })
    }

    /// [`Self::node_holds`] for relationship `id`.
    #[must_use]
    pub fn relationship_holds(
        &self,
        id: RelationshipId,
        query: &IndexQuery<Value>,
        attrs: &[(ArcStr, Option<u16>)],
    ) -> bool {
        let g = self.graph();
        query.holds(&mut |key| {
            let attr = attrs.iter().find(|(k, _)| k == key)?.1?;
            self.pending
                .borrow()
                .get_relationship_attribute(id, attr)
                .cloned()
                .or_else(|| g.get_relationship_attribute_by_idx(id, attr))
        })
    }

    pub fn get_node_attribute(
        &self,
        id: NodeId,
        attr: &ArcStr,
    ) -> Option<Value> {
        let deleted = self.deleted_nodes.borrow();
        if !deleted.is_empty()
            && let Some(dn) = deleted.get(&id)
        {
            if let Some(value) = dn.attrs.get(attr) {
                return Some(value.clone());
            }
            return None;
        }
        drop(deleted);
        self.get_node_attribute_no_delete_check(id, attr)
    }

    /// Like `get_node_attribute` but skips the deleted_nodes check.
    /// Use when the caller has already verified no deletions exist.
    pub fn get_node_attribute_no_delete_check(
        &self,
        id: NodeId,
        attr: &ArcStr,
    ) -> Option<Value> {
        let g = self.graph();
        let attr_id = self.node_attr_id(&g, attr)?;
        if let Some(value) = self.pending.borrow().get_node_attribute(id, attr_id) {
            return Some(value.clone());
        }
        g.get_node_attribute_by_idx(id, attr_id)
    }

    /// Like `get_relationship_attribute` but skips the deleted check.
    pub fn get_relationship_attribute_no_delete_check(
        &self,
        id: RelationshipId,
        attr: &ArcStr,
    ) -> Option<Value> {
        let g = self.graph();
        let attr_id = self.rel_attr_id(&g, attr)?;
        if let Some(value) = self
            .pending
            .borrow()
            .get_relationship_attribute(id, attr_id)
        {
            return Some(value.clone());
        }
        g.get_relationship_attribute_by_idx(id, attr_id)
    }

    pub fn get_relationship_attribute(
        &self,
        id: RelationshipId,
        attr: &ArcStr,
    ) -> Option<Value> {
        let deleted = self.deleted_relationships.borrow();
        if !deleted.is_empty()
            && let Some(dn) = deleted.get(&id)
        {
            if let Some(value) = dn.attrs.get(attr) {
                return Some(value.clone());
            }
            return None;
        }
        drop(deleted);
        let g = self.graph();
        if let Some(attr_id) = self.rel_attr_id(&g, attr)
            && let Some(value) = self
                .pending
                .borrow()
                .get_relationship_attribute(id, attr_id)
        {
            return Some(value.clone());
        }
        g.get_relationship_attribute(id, attr)
    }

    /// Materializes a property column for a batch of node IDs.
    ///
    /// Resolves the attribute index once, then fetches the value for each node.
    /// Checks deleted_nodes and pending mutations (same as `get_node_attribute`).
    /// Returns a typed Column plus a NullBitmap.
    pub fn materialize_node_property(
        &self,
        node_ids: &[NodeId],
        attr: &ArcStr,
    ) -> (Column, NullBitmap) {
        classify_column(self.materialize_node_property_values(node_ids, attr))
    }

    /// `node_ids`' values of `attr`, classified losslessly: what
    /// `classify_exact_column(self.materialize_node_property_values(..))`
    /// returns, without the intermediate `Vec<Value>` when the stored values
    /// are all integers or null — the common shape of a property a predicate
    /// compares. On the read-only path the integers are read straight out of
    /// the attribute store into the typed lane; any other shape (or pending
    /// writes / deletions) takes the `Value` path.
    pub fn materialize_node_property_exact(
        &self,
        node_ids: &[NodeId],
        attr: &ArcStr,
    ) -> (Column, NullBitmap) {
        {
            let g = self.graph();
            if let Some(attr_idx) = self.node_attr_id(&g, attr)
                && self.deleted_nodes.borrow().is_empty()
                && !self.pending.borrow().has_node_attrs()
            {
                let mut ints = Vec::new();
                let mut nulls = NullBitmap::none(node_ids.len());
                if g.get_node_int_attributes_by_idx(node_ids, attr_idx, &mut ints, |i| {
                    nulls.set(i);
                }) {
                    return (Column::Ints(ints), nulls);
                }
            }
        }
        classify_exact_column(self.materialize_node_property_values(node_ids, attr))
    }

    /// Like [`materialize_node_property`](Self::materialize_node_property) but
    /// returns the raw per-node values without classifying them into a typed
    /// column. Callers that must preserve exact value types — e.g. join-key
    /// evaluation, where coercing a mixed int/float column to all-float would
    /// lose integer precision past 2^53 and change which keys compare equal —
    /// use this and classify losslessly themselves.
    pub fn materialize_node_property_values(
        &self,
        node_ids: &[NodeId],
        attr: &ArcStr,
    ) -> Vec<Value> {
        let g = self.graph();
        let attr_idx = self.node_attr_id(&g, attr);

        let deleted = self.deleted_nodes.borrow();
        let pending = self.pending.borrow();

        let mut values = Vec::with_capacity(node_ids.len());
        if deleted.is_empty() && !pending.has_node_attrs() {
            // Hot read-only path: a single batch call covers all node ids.
            if let Some(idx) = attr_idx {
                g.get_node_attributes_by_idx(node_ids, idx, &Value::Null, &mut values);
            } else {
                values.resize(node_ids.len(), Value::Null);
            }
        } else {
            for &id in node_ids {
                let val = deleted.get(&id).map_or_else(
                    || {
                        attr_idx
                            .and_then(|idx| {
                                pending
                                    .get_node_attribute(id, idx)
                                    .cloned()
                                    .or_else(|| g.get_node_attribute_by_idx(id, idx))
                            })
                            .unwrap_or(Value::Null)
                    },
                    |dn| dn.attrs.get(attr).cloned().unwrap_or(Value::Null),
                );
                values.push(val);
            }
        }
        drop(g);
        drop(deleted);
        drop(pending);

        values
    }

    /// Bulk-read `attr` for `rel_ids`, the relationship counterpart of
    /// [`materialize_node_property`](Self::materialize_node_property). Same
    /// shape, same reason: on the read-only path a single batched attribute-store
    /// call covers every id, instead of one lookup per row.
    pub fn materialize_relationship_property(
        &self,
        rel_ids: &[RelationshipId],
        attr: &ArcStr,
    ) -> (Column, NullBitmap) {
        classify_column(self.materialize_relationship_property_values(rel_ids, attr))
    }

    /// Like
    /// [`materialize_relationship_property`](Self::materialize_relationship_property)
    /// but returns the raw per-relationship values without classifying them
    /// into a typed column, for callers that must preserve exact value types.
    pub fn materialize_relationship_property_values(
        &self,
        rel_ids: &[RelationshipId],
        attr: &ArcStr,
    ) -> Vec<Value> {
        let g = self.graph();
        let attr_idx = self.rel_attr_id(&g, attr);

        let deleted = self.deleted_relationships.borrow();
        let pending = self.pending.borrow();

        let mut values = Vec::with_capacity(rel_ids.len());
        if deleted.is_empty() && !pending.has_relationship_attrs() {
            // Hot read-only path: a single batch call covers all relationship ids.
            if let Some(idx) = attr_idx {
                g.get_relationship_attributes_by_idx(rel_ids, idx, &Value::Null, &mut values);
            } else {
                values.resize(rel_ids.len(), Value::Null);
            }
        } else {
            for &id in rel_ids {
                let val = deleted.get(&id).map_or_else(
                    || {
                        attr_idx
                            .and_then(|idx| {
                                pending
                                    .get_relationship_attribute(id, idx)
                                    .cloned()
                                    .or_else(|| g.get_relationship_attribute_by_idx(id, idx))
                            })
                            .unwrap_or(Value::Null)
                    },
                    |dr| dr.attrs.get(attr).cloned().unwrap_or(Value::Null),
                );
                values.push(val);
            }
        }
        drop(g);
        drop(deleted);
        drop(pending);

        values
    }

    /// Whether node `id` reads differently through this runtime than from the
    /// committed graph: it was deleted earlier in the query (answered from the
    /// snapshot) or has staged label/attribute changes. When it does not, a
    /// caller can read the committed graph directly and skip building the
    /// [`Self::get_node_labels`] / [`Self::get_node_attrs`] copies.
    #[must_use]
    pub fn node_differs_from_committed(
        &self,
        id: NodeId,
    ) -> bool {
        let deleted = self.deleted_nodes.borrow();
        (!deleted.is_empty() && deleted.contains_key(&id))
            || self.pending.borrow().node_has_changes(id)
    }

    /// The labels of a node [`Self::node_differs_from_committed`] says reads
    /// as committed, as list elements, straight from the label matrix. The
    /// committed row has each label once and in id order, so no set is needed
    /// to dedupe or overlay anything.
    ///
    /// The ids are gathered first so the list is allocated at its exact size:
    /// the matrix iterator has no length, and a `ThinVec` grown from it starts
    /// at four values (80 bytes, not 32, for one label).
    pub fn committed_node_labels(
        &self,
        id: NodeId,
    ) -> ThinVec<Value> {
        let g = self.graph();
        let label_ids: SmallVec<[LabelId; 8]> = g.get_node_label_ids(id).collect();
        label_ids
            .into_iter()
            .map(|l| Value::String(g.get_label_by_id(l)))
            .collect()
    }

    pub fn get_node_labels(
        &self,
        id: NodeId,
    ) -> OrderSet<ArcStr> {
        let g = self.graph();
        if let Some(dn) = self.deleted_nodes.borrow().get(&id) {
            return dn.labels.iter().map(|l| g.get_label_by_id(*l)).collect();
        }
        let mut labels = g.get_node_label_ids(id).collect::<OrderSet<_>>();
        self.pending.borrow().update_node_labels(id, &mut labels);

        labels.iter().map(|l| g.get_label_by_id(*l)).collect()
    }

    /// Whether `id` carries the label named `name` — the whole answer, for
    /// every node this query can see, without building the node's label set.
    ///
    /// This is the single place a label test is decided, and it decides it in
    /// the same order [`Self::get_node_labels`] does: a node deleted by this
    /// query answers from the labels captured at the delete, a label this query
    /// staged answers from the staged state, and everything else is one bit of
    /// the committed label matrix.
    ///
    /// `n:Person` reaches the runtime as a `hasLabels` call, and answering it
    /// through `get_node_labels` costs two `OrderSet`s and an `ArcStr`
    /// clone per stored label, then compares label *names*, for every row. On
    /// the benchmark graph `MATCH (n) WHERE n:Person RETURN count(n)` spent
    /// 48.9M instructions over 15k nodes — 3.3k a row — against 22.4M on the C
    /// engine, while the same scan filtering on a property (`n.id < 5`) costs
    /// 2.0M. A label test is one bit in the label matrix; this reads that bit.
    pub fn node_has_label(
        &self,
        id: NodeId,
        name: &str,
    ) -> bool {
        // A name the graph has never registered is on no node at all, not even
        // one this query just created: `CREATE (:L)` registers `L` before it
        // stages the label. Resolving a known name is a walk over the label
        // names — a handful of entries, no allocation.
        let Some(label_id) = self.label_id(name) else {
            return false;
        };
        self.node_has_label_id(id, label_id)
    }

    /// The registered id for a label name, or `None` when the graph has never
    /// seen it.
    ///
    /// Split out so a caller testing the same label across many rows resolves
    /// the name once instead of per row — see the `hasLabels` column kernel.
    #[must_use]
    pub fn label_id(
        &self,
        name: &str,
    ) -> Option<LabelId> {
        self.graph().get_label_id(name)
    }

    /// [`Self::node_has_label`] with the name already resolved.
    ///
    /// Same three-way answer in the same order: a node this query deleted
    /// answers from the labels captured at the delete, a label this query
    /// staged answers from the staged state, and everything else is one bit of
    /// the committed label matrix.
    #[must_use]
    pub fn node_has_label_id(
        &self,
        id: NodeId,
        label_id: LabelId,
    ) -> bool {
        if let Some(deleted) = self.deleted_nodes.borrow().get(&id) {
            return deleted.labels.contains(&label_id);
        }
        self.pending
            .borrow()
            .node_has_label(id, label_id)
            .unwrap_or_else(|| self.graph().node_has_label_id(id, label_id))
    }

    pub fn get_node_attrs(
        &self,
        id: NodeId,
    ) -> OrderMap<ArcStr, Value> {
        if let Some(dn) = self.deleted_nodes.borrow().get(&id) {
            let attrs = dn
                .attrs
                .iter()
                .map(|(k, v)| (k.clone(), v.clone()))
                .collect();
            return attrs;
        }
        let g = self.graph();
        let mut actual = OrderMap::from_unique_keys(g.get_node_all_attrs(id));
        self.pending.borrow().update_node_attrs(id, &mut actual, &g);
        actual
    }

    pub fn get_relationship_attrs(
        &self,
        id: RelationshipId,
    ) -> OrderMap<ArcStr, Value> {
        if let Some(dr) = self.deleted_relationships.borrow().get(&id) {
            let attrs = dr
                .attrs
                .iter()
                .map(|(k, v)| (k.clone(), v.clone()))
                .collect();
            return attrs;
        }
        let g = self.graph();
        let mut actual = OrderMap::from_unique_keys(g.get_relationship_all_attrs(id));
        self.pending
            .borrow()
            .update_relationship_attrs(id, &mut actual, &g);
        actual
    }

    pub fn get_relationship_endpoints(
        &self,
        id: RelationshipId,
    ) -> (NodeId, NodeId) {
        if let Some(dr) = self.deleted_relationships.borrow().get(&id) {
            return (dr.src, dr.dst);
        }
        if let Some(endpoints) = self.pending.borrow().get_created_relationship_endpoints(id) {
            return endpoints;
        }
        self.graph().get_relationship_endpoints(id)
    }

    pub fn get_relationship_type(
        &self,
        id: RelationshipId,
    ) -> Option<ArcStr> {
        if let Some(dr) = self.deleted_relationships.borrow().get(&id) {
            return Some(dr.type_name.clone());
        }
        if let Some(type_name) = self.pending.borrow().get_relationship_type(id) {
            return Some(type_name);
        }
        let g = self.graph();
        g.get_type(g.get_relationship_type_id(id))
    }

    pub fn get_node_indegree(
        &self,
        id: NodeId,
    ) -> usize {
        if self.deleted_nodes.borrow().contains_key(&id)
            || self.pending.borrow().is_node_deleted(id)
        {
            return 0;
        }
        let g = self.graph();
        let base = g.get_node_indegree(id);
        let pending = self.pending.borrow();
        let added = pending.pending_indegree(id, &[]);
        let removed = pending.pending_deleted_indegree(id, &[], &g);
        base + added - removed
    }

    pub fn get_node_indegree_by_type(
        &self,
        id: NodeId,
        types: &[ArcStr],
    ) -> usize {
        if self.deleted_nodes.borrow().contains_key(&id)
            || self.pending.borrow().is_node_deleted(id)
        {
            return 0;
        }
        let g = self.graph();
        let base = g.get_node_indegree_by_type(id, types);
        let pending = self.pending.borrow();
        let added = pending.pending_indegree(id, types);
        let removed = pending.pending_deleted_indegree(id, types, &g);
        base + added - removed
    }

    pub fn get_node_outdegree(
        &self,
        id: NodeId,
    ) -> usize {
        if self.deleted_nodes.borrow().contains_key(&id)
            || self.pending.borrow().is_node_deleted(id)
        {
            return 0;
        }
        let g = self.graph();
        let base = g.get_node_outdegree(id);
        let pending = self.pending.borrow();
        let added = pending.pending_outdegree(id, &[]);
        let removed = pending.pending_deleted_outdegree(id, &[], &g);
        base + added - removed
    }

    pub fn get_node_outdegree_by_type(
        &self,
        id: NodeId,
        types: &[ArcStr],
    ) -> usize {
        if self.deleted_nodes.borrow().contains_key(&id)
            || self.pending.borrow().is_node_deleted(id)
        {
            return 0;
        }
        let g = self.graph();
        let base = g.get_node_outdegree_by_type(id, types);
        let pending = self.pending.borrow();
        let added = pending.pending_outdegree(id, types);
        let removed = pending.pending_deleted_outdegree(id, types, &g);
        base + added - removed
    }
}

/// Convert a Cypher `OPTIONS {...}` map into typed index options.
///
/// Public because the v3 effects apply path needs it too: v3 carries the
/// options map on the wire (v2 dropped it), and the replica has to turn it back
/// into the same `IndexOptions` the master built, not a re-derived
/// approximation.
pub fn map_to_index_options(
    index_type: &IndexType,
    kv_map: &OrderMap<ArcStr, Value>,
) -> Result<Option<IndexOptions>, String> {
    let get = |key: &str| -> Option<&Value> {
        kv_map
            .iter()
            .find_map(|(k, v)| if k.as_str() == key { Some(v) } else { None })
    };
    match index_type {
        IndexType::Fulltext => {
            // Reject keys this engine does not know, as C does: a misspelt
            // option would otherwise be silently ignored.
            const FULLTEXT_OPTIONS: [&str; 5] =
                ["weight", "nostem", "phonetic", "language", "stopwords"];
            if let Some((key, _)) = kv_map
                .iter()
                .find(|(k, _)| !FULLTEXT_OPTIONS.contains(&k.as_str()))
            {
                return Err(format!(
                    "Invalid fulltext index configuration: unknown option '{key}'"
                ));
            }
            let weight = match get("weight") {
                Some(Value::Float(f)) => Some(*f),
                Some(Value::Int(i)) => Some(*i as f64),
                None => None,
                _ => return Err("Weight must be numeric".into()),
            };
            let nostem = match get("nostem") {
                Some(Value::Bool(b)) => Some(*b),
                None => None,
                _ => return Err("Nostem must be bool".into()),
            };
            // Phonetic accepts either a bool (true = enable, false =
            // disable) or the algorithm code 'dm:en'. The Rust binding
            // sets only RediSearch's default phonetic flag, which maps
            // to Double Metaphone English — other algorithm codes
            // (dm:fr / dm:pt / dm:es) aren't wired up here.
            // Stored as the algorithm code, but the accepted set is unchanged:
            // a bool for on/off, or the one code this engine implements. C can
            // send `dm:fr` and the wire can carry it — that is refused when it
            // is applied, not when it is parsed here.
            let phonetic = match get("phonetic") {
                Some(Value::Bool(b)) => Some(if *b {
                    "dm:en".to_owned()
                } else {
                    String::new()
                }),
                Some(Value::String(s)) => {
                    if s.eq_ignore_ascii_case("dm:en") {
                        Some("dm:en".to_owned())
                    } else {
                        return Err(format!(
                            "Unsupported phonetic algorithm '{s}'; only 'dm:en' is supported"
                        ));
                    }
                }
                None => None,
                _ => return Err("Phonetic must be bool or string".into()),
            };
            let language = match get("language") {
                Some(Value::String(s)) => Some(s.clone()),
                None => None,
                _ => return Err("Language must be string".into()),
            };
            let stopwords = match get("stopwords") {
                Some(Value::List(list)) => {
                    let mut words = Vec::with_capacity(list.len());
                    for v in list.iter() {
                        match v {
                            Value::String(s) => words.push(s.clone()),
                            _ => {
                                return Err("Stopwords must be an array of strings".into());
                            }
                        }
                    }
                    Some(words)
                }
                None => None,
                _ => return Err("Stopwords must be array".into()),
            };
            let options = IndexOptions::Text(TextIndexOptions {
                weight,
                nostem,
                phonetic,
                language,
                stopwords,
            });
            Ok(Some(options))
        }
        IndexType::Range => Ok(None),
        IndexType::Vector => {
            let dimension = match get("dimension") {
                Some(Value::Int(n)) => {
                    if *n < 0 {
                        return Err("Invalid vector index configuration: dimension must be a non-negative integer".into());
                    }
                    *n as u64
                }
                // Required, as in C: without it no vector can be indexed.
                None => {
                    return Err("Invalid vector index configuration: dimension is required".into());
                }
                _ => {
                    return Err(
                        "Invalid vector index configuration: dimension must be an integer".into(),
                    );
                }
            };
            // Required and case-insensitive, as in C (`strcasecmp`); stored
            // lowercase, the form the rest of the engine matches on. An
            // unknown name is refused here, whatever the dimension: the index
            // build only reads it once the dimension is non-zero. `ip` is a
            // Rust extension; C knows only euclidean and cosine.
            let similarity_function = match get("similarityFunction") {
                Some(Value::String(s)) => {
                    let lower = s.to_ascii_lowercase();
                    if !matches!(lower.as_str(), "euclidean" | "cosine" | "ip") {
                        return Err(format!(
                            "Invalid vector index configuration: unknown similarityFunction '{s}', expected 'euclidean', 'cosine' or 'ip'"
                        ));
                    }
                    Some(lower)
                }
                None => {
                    return Err(
                        "Invalid vector index configuration: similarityFunction is required".into(),
                    );
                }
                _ => {
                    return Err(
                        "Invalid vector index configuration: similarityFunction must be a string"
                            .into(),
                    );
                }
            };
            let m = match get("M") {
                Some(Value::Int(n)) if *n < 0 => {
                    return Err(
                        "Invalid vector index configuration: M must be a non-negative integer"
                            .into(),
                    );
                }
                Some(Value::Int(n)) => Some(*n as usize),
                None => None,
                _ => return Err("Invalid vector index configuration: M must be an integer".into()),
            };
            let ef_construction = match get("efConstruction") {
                Some(Value::Int(n)) if *n < 0 => {
                    return Err("Invalid vector index configuration: efConstruction must be a non-negative integer".into());
                }
                Some(Value::Int(n)) => Some(*n as usize),
                None => None,
                _ => {
                    return Err(
                        "Invalid vector index configuration: efConstruction must be an integer"
                            .into(),
                    );
                }
            };
            let ef_runtime = match get("efRuntime") {
                Some(Value::Int(n)) if *n < 0 => {
                    return Err("Invalid vector index configuration: efRuntime must be a non-negative integer".into());
                }
                Some(Value::Int(n)) => Some(*n as usize),
                None => None,
                _ => {
                    return Err(
                        "Invalid vector index configuration: efRuntime must be an integer".into(),
                    );
                }
            };
            Ok(Some(IndexOptions::Vector(VectorIndexOptions {
                dimension,
                similarity_function,
                m,
                ef_construction,
                ef_runtime,
            })))
        }
    }
}

#[cfg(test)]
mod id_bound_tests {
    use super::{first_id_ge, last_id_le};

    #[test]
    fn float_bounds_follow_the_f64_cast_of_the_id() {
        // Below 2^53 the cast is exact: plain ceil / floor.
        assert_eq!((first_id_ge(1.5), last_id_le(1.5)), (2, 1));
        assert_eq!((first_id_ge(-1.5), last_id_le(-1.5)), (-1, -2));
        assert_eq!((first_id_ge(3.0), last_id_le(3.0)), (3, 3));
        // 2^53 + 1 rounds to 2^53 (ties to even), so both ids equal 2^53.0.
        let b = 9_007_199_254_740_992_i128;
        assert_eq!((first_id_ge(b as f64), last_id_le(b as f64)), (b, b + 1));
        assert_ne!((b - 1) as f64, b as f64);
        // Infinities saturate past every id.
        assert_eq!(first_id_ge(f64::INFINITY), i128::from(i64::MAX) + 1);
        assert_eq!(last_id_le(f64::INFINITY), i128::from(i64::MAX));
        assert_eq!(first_id_ge(f64::NEG_INFINITY), i128::from(i64::MIN));
        assert_eq!(last_id_le(f64::NEG_INFINITY), i128::from(i64::MIN) - 1);
    }
}

#[cfg(test)]
mod committed_node_labels_tests {
    use super::Runtime;
    use crate::graph::graph::{Graph, NodeId};
    use crate::graph::graphblas::test_init::ensure_init;
    use crate::index::index_docs::IndexDocs;
    use crate::locks::WriteEscalation;
    use crate::runtime::functions::init_functions;
    use crate::runtime::value::Value;
    use arcstr::ArcStr;
    use roaring::RoaringTreemap;
    use std::collections::HashMap;
    use std::sync::Arc;

    struct ReadOnly;

    impl WriteEscalation for ReadOnly {
        fn upgrade_to_write(
            &self,
            _fork: &mut Graph,
            _shared: bool,
        ) -> Result<(), String> {
            Err("a read query does not write".into())
        }
    }

    /// A result holds one such list per row, so room for labels the node does
    /// not have is memory held for every row.
    #[test]
    fn the_list_has_room_for_the_nodes_labels_and_no_more() {
        ensure_init();
        let _ = init_functions();
        let mut g = Graph::new(16, 16, 0, 0, "committed_node_labels");
        let names: Vec<String> = (0..10).map(|i| format!("L{i}")).collect();
        let label_ids: Vec<u64> = names
            .iter()
            .map(|name| g.get_label_id_mut(name).0 as u64)
            .collect();
        // Node n carries the first n labels: none, one, the four a growing
        // list starts at, and more than fit on the stack.
        let counts = [0_u64, 1, 2, 3, 4, 5, 8, 9, 10];
        g.roll_id_batches().expect("a consistent space");
        let ids = g
            .node_id_space()
            .reserve(11, &RoaringTreemap::new())
            .expect("reserved");
        g.create_nodes(&ids.into_iter().collect()).expect("created");
        let mut docs = IndexDocs::default();
        for n in counts {
            g.set_node_labels_product(&[n], &label_ids[..n as usize], &mut docs, true);
        }

        let plan = g.get_plan("RETURN 1").expect("a plan");
        let runtime = Runtime::new(
            Arc::new(g),
            HashMap::new(),
            Arc::clone(&plan.plan),
            false,
            String::new(),
            -1,
            false,
            None,
            0,
            None,
            &ReadOnly,
        );
        for n in counts {
            let labels = runtime.committed_node_labels(NodeId::from(n));
            let expected: Vec<Value> = names[..n as usize]
                .iter()
                .map(|name| Value::String(ArcStr::from(name.as_str())))
                .collect();
            assert_eq!(labels.as_slice(), expected.as_slice(), "{n} labels");
            assert_eq!(labels.capacity(), labels.len(), "{n} labels");
        }
    }
}
