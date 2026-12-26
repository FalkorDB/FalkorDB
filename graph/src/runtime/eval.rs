//! Standalone expression evaluator.
//!
//! [`ExprEval`] encapsulates all expression evaluation logic. It is used by
//! both the runtime (via `ExprEval::from_runtime`) and the optimizer (via
//! `ExprEval::constant()` for compile-time constant folding).
//!
//! ```text
//!  Expression tree (ExprIR)          Evaluation
//!  ========================          ==========
//!
//!        Add                     eval(Add)
//!       /   \                       |
//!    Mul     Int(1)              eval(Mul) + eval(Int(1))
//!   /   \                          |
//! Var(a) Var(b)               env[a] * env[b]  +  1
//! ```
//!
//! ## Two Evaluation Modes
//!
//! - **Runtime mode** (`ExprEval::from_runtime`): Full evaluation with access
//!   to the graph, environment bindings, parameters, and function calls.
//!   Used during query execution.
//!
//! - **Constant mode** (`ExprEval::constant`): No graph, no env, no functions.
//!   Used by the optimizer to fold constant sub-expressions at plan time.
//!   Returns `Err` if the expression references variables or functions.
//!
//! ## Evaluation Strategy
//!
//! The evaluator uses a hybrid approach:
//! - **Leaf nodes** (Null, Bool, Int, Float, String, Variable, Parameter, Map)
//!   are handled via fast-path early returns at the top of `eval()`.
//! - **Compound nodes** (Add, Sub, Mul, And, Or, List, etc.) use a stack-based
//!   iterative loop to avoid deep recursion. Children are pushed onto a stack
//!   and results accumulate in a `Vec<Value>`.
//! - **Complex nodes** (Quantifier, ListComprehension, Reduce, ShortestPath)
//!   fall back to recursive `eval()` calls since they need scoped env mutations.
//!
//! ## Iterable expressions
//!
//! [`ExprEval::eval_iter_expr`] evaluates a list-valued expression into an
//! optional [`RowIter`], the row-expanding shape consumed by `UNWIND` (via
//! the batched emitter) and the list-comprehension decomposition. It optimizes
//! `range()` and list literals by producing values on the fly — a lazy
//! [`RangeIter`] or an inline spread — without materializing the whole list.

use arcstr::ArcStr;
use std::cmp::Ordering;
use std::collections::BTreeSet;
use std::sync::Arc;

use orx_tree::{Dfs, Dyn, DynNode, DynTree, NodeIdx, NodeRef};
use regex::NoExpand;
use smallvec::SmallVec;
use thin_vec::{ThinVec, thin_vec};

use crate::{
    graph::graph::NodeId,
    parser::ast::{ExprIR, QuantifierType, RegexFn, RegexFnKind, Variable},
    runtime::{
        batch::{
            BATCH_SIZE, Batch, BatchRow, Column, FloatLane, NullBitmap, classify_numeric,
            classify_stored_slice,
        },
        functions::{FnType, Type, apply_pow, regex_captures_list},
        ops::batched_result_emitter::RowIter,
        ordermap::OrderMap,
        row::{Row, RowView},
        runtime::Runtime,
        value::{CompareValue, Contains, DisjointOrNull, Value, ValueTypeOf, check_nesting},
        vector_expr::{ExprColumn, VectorEval},
    },
};

// ---------------------------------------------------------------------------
// RangeIter
// ---------------------------------------------------------------------------

/// Convenience `None` for the `env` argument of [`ExprEval::eval`] in
/// constant-evaluation contexts, where the row type cannot be inferred.
pub const NO_ROW: Option<&'static crate::runtime::row::Row> = None;

/// Classify bulk-evaluated values into a *lossless* column suitable for
/// equality / join-key use.
///
/// Produces [`Column::Ints`] only when every non-null value is an integer (the
/// common, fast case — it lets the join key directly on `i64` with no per-row
/// `Value`); anything else stays an exact [`Column::Values`]. Unlike
/// [`classify_column`](crate::runtime::batch::classify_column), it never coerces
/// a *mixed* int/float column to all-float: that conversion would round an
/// integer past 2^53 to the nearest `f64` and silently change which keys
/// compare equal, diverging from per-row evaluation.
fn classify_join_keys(values: Vec<Value>) -> (Column, NullBitmap) {
    let nulls = NullBitmap::from_values(&values);
    // Lossless: stop at all-`Int` (or null); never promote a mixed int/float
    // column to `f64`, which would round integers past 2^53 and silently change
    // which keys compare equal. `FloatLane::None` keeps `classify_numeric` from
    // ever yielding a float column, so the result is `Ints` or `Values` only.
    let column = classify_numeric(values, true, FloatLane::None);
    (column, nulls)
}

/// Lazy integer range iterator backing `UNWIND range(a, b, step)`: yields
/// `Value::Int`s on the fly without materialising an intermediate
/// `Value::List`. Boxed into a [`RowIter::many`] by
/// [`ExprEval::eval_iter_expr`].
///
/// Termination is driven by the element count `remaining` (computed exactly by
/// the caller), not by comparing `current` against the end: a range whose last
/// element lies within one `step` of `i64::MAX`/`i64::MIN` would otherwise
/// overflow when stepping past it.
struct RangeIter {
    current: i64,
    step: i64,
    remaining: u64,
}

impl Iterator for RangeIter {
    type Item = Value;

    fn next(&mut self) -> Option<Self::Item> {
        if self.remaining == 0 {
            return None;
        }
        self.remaining -= 1;
        let val = self.current;
        // Advance only while another element is due. That element lies inside
        // the range, so this add cannot overflow; stepping past the last one
        // (the only add that could) never happens.
        if self.remaining > 0 {
            self.current += self.step;
        }
        Some(Value::Int(val))
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
        let n = usize::try_from(self.remaining).unwrap_or(usize::MAX);
        (n, Some(n))
    }
}

// ---------------------------------------------------------------------------
// ExprEval
// ---------------------------------------------------------------------------

/// Lazily yields the neighbours of a node by scanning single rows of the
/// graph's *versioned* adjacency / relationship matrices on demand, reusing
/// row iterators and one scratch buffer across calls.
///
/// Used by the `shortestPath` BFS so the per-query cost is proportional to the
/// edges actually traversed by the search rather than the whole graph's edge
/// count. Scanning the versioned matrices directly (base + delta-plus, minus
/// delta-minus) avoids materializing a merged adjacency matrix per call —
/// `VersionedMatrix::to_matrix()` duplicates the entire base matrix, which
/// dominated the shortestPath profile. Correct because BFS visits each node at
/// most once, so every row is scanned at most once.
struct NeighborIter {
    /// Forward (src → dst) row iterators, one per source matrix.
    fwd: Vec<crate::graph::graphblas::versioned_matrix::Iter>,
    /// Backward (dst → src) row iterators; empty for directed traversal.
    bwd: Vec<crate::graph::graphblas::versioned_matrix::Iter>,
    /// True when neighbours can repeat across iterators (multiple relationship
    /// types, or undirected traversal with reciprocal edges) and the buffer
    /// must be deduplicated.
    dedup: bool,
    buf: Vec<u64>,
}

impl NeighborIter {
    fn new(
        g: &crate::graph::graph::Graph,
        rel_types: &[ArcStr],
        directed: bool,
    ) -> Self {
        let mut fwd = Vec::new();
        let mut bwd = Vec::new();
        if rel_types.is_empty() {
            // The adjacency matrix is the pair-level union of all relationship
            // types, so a single forward iterator suffices.
            fwd.push(g.adjacency_matrix().iter(0, 0));
            if !directed {
                for t in g.relationship_matrices_iter() {
                    bwd.push(t.matrix_t().iter(0, 0));
                }
            }
        } else {
            for t in rel_types
                .iter()
                .filter_map(|t| g.get_relationship_matrix(t))
            {
                fwd.push(t.structural_iter(0, 0));
                if !directed {
                    bwd.push(t.matrix_t().iter(0, 0));
                }
            }
        }
        let dedup = fwd.len() + bwd.len() > 1;
        Self {
            fwd,
            bwd,
            dedup,
            buf: Vec::new(),
        }
    }

    /// Iterator over *incoming* neighbours (predecessors) for a directed
    /// traversal, used as the backward side of the bidirectional BFS.
    /// Scans the transposed relationship matrices: row `n` of `matrix_t`
    /// holds the sources of edges pointing at `n`.
    fn new_reversed(
        g: &crate::graph::graph::Graph,
        rel_types: &[ArcStr],
    ) -> Self {
        let mut fwd = Vec::new();
        if rel_types.is_empty() {
            for t in g.relationship_matrices_iter() {
                fwd.push(t.matrix_t().iter(0, 0));
            }
        } else {
            for t in rel_types
                .iter()
                .filter_map(|t| g.get_relationship_matrix(t))
            {
                fwd.push(t.matrix_t().iter(0, 0));
            }
        }
        let dedup = fwd.len() > 1;
        Self {
            fwd,
            bwd: Vec::new(),
            dedup,
            buf: Vec::new(),
        }
    }

    /// Returns the neighbours of `node`. The returned slice is valid until
    /// the next call to `neighbors`.
    ///
    /// Polls the query timeout/memory limits while filling the buffer: a
    /// single node can have millions of neighbours, and buffering its whole
    /// row must not run unchecked before the caller's per-relationship
    /// checks get a chance to run.
    fn neighbors(
        &mut self,
        rt: &Runtime<'_>,
        node: u64,
    ) -> Result<&[u64], String> {
        self.buf.clear();
        let mut collected: u64 = 0;
        for it in &mut self.fwd {
            it.seek(node, node);
            for (_, col) in it.by_ref() {
                self.buf.push(col);
                collected += 1;
                if collected.is_multiple_of(SHORTEST_PATH_CHECK_INTERVAL) {
                    rt.check_timeout()?;
                    rt.check_mem_capacity()?;
                }
            }
        }
        for it in &mut self.bwd {
            it.seek(node, node);
            for (_, col) in it.by_ref() {
                self.buf.push(col);
                collected += 1;
                if collected.is_multiple_of(SHORTEST_PATH_CHECK_INTERVAL) {
                    rt.check_timeout()?;
                    rt.check_mem_capacity()?;
                }
            }
        }
        if self.dedup {
            // The sort itself cannot be interrupted; for a large row, check
            // the limits on both sides of it so an expired query stops here
            // instead of going on to expand the row.
            let large_row = collected > SHORTEST_PATH_CHECK_INTERVAL;
            if large_row {
                rt.check_timeout()?;
                rt.check_mem_capacity()?;
            }
            self.buf.sort_unstable();
            self.buf.dedup();
            if large_row {
                rt.check_timeout()?;
            }
        }
        Ok(&self.buf)
    }
}

/// A resolved node of an expression tree.
///
/// Navigating children through a node (`child`, `children`) is pure pointer
/// chasing, while resolving a `NodeIdx` via `tree.node(idx)` validates the
/// index on every call (memory-state check plus a scan of the tree's pinned
/// memory fragments). The evaluator therefore validates an idx once at the
/// [`ExprEval::eval`] boundary and recurses on `ExprNode`s; hot per-row
/// callers can pre-resolve nodes once and call [`ExprEval::eval_node`]
/// directly, paying no validation at all.
pub type ExprNode<'t> = DynNode<'t, ExprIR<Variable>>;

/// Elements a list comprehension / quantifier body is evaluated over at a
/// time: one batch, since the columnar path evaluates each chunk as a
/// [`Batch`]. Bounds its scratch columns whatever the list length.
const LIST_LOOP_CHUNK: usize = BATCH_SIZE;

/// Smallest chunk the columnar path is tried on. Below it, building a batch
/// costs more than the per-element tree walks it saves.
const LIST_LOOP_VECTOR_MIN: usize = 16;
/// Relationships visited between query timeout/memory checks in the
/// `shortestPath` searches; mirrors `PATH_ALGO_CHECK_INTERVAL` in
/// `functions::algo_procedures`.
const SHORTEST_PATH_CHECK_INTERVAL: u64 = 1024;

/// The body of one list comprehension (`[x IN l WHERE p | e]`) or quantifier
/// (`any(x IN l WHERE p)`) evaluation, run over the list a chunk at a time by
/// [`ExprEval::list_loop_chunk`].
///
/// A chunk is evaluated *columnarly* when the body allows it: the loop
/// variable becomes a batch column holding the chunk, every outer variable
/// the body reads becomes a broadcast column, and [`VectorEval`] evaluates the
/// predicate (then the projection, over the rows that passed) once per chunk.
/// `n.prop` over a chunk of nodes is then one bulk attribute fetch, and a
/// comparison one typed pass, instead of a full tree walk, a row write and a
/// `Value` round trip per element. Everything else runs per element through
/// an owned [`Row`], as before.
struct ListLoop<'a> {
    var: &'a Variable,
    /// `None` for the always-true `WHERE` the parser supplies when absent.
    predicate: Option<ExprNode<'a>>,
    /// `None` for the identity projection (`[x IN l WHERE p]`) — and for a
    /// quantifier, which has none.
    projection: Option<ExprNode<'a>>,
    /// The per-element row, snapshotted from the environment on first use.
    row: Option<Row>,
    /// `None`: not yet decided. `Some(None)`: the body must run per element.
    /// `Some(Some(outer))`: columnar, with these outer bindings broadcast.
    #[allow(
        clippy::option_option,
        reason = "three states: undecided, per-element, columnar"
    )]
    plan: Option<Option<Vec<(u32, Value)>>>,
}

/// What a [`ListLoop`] does with each element's result.
enum LoopSink<'s> {
    /// List comprehension: elements whose predicate is `true`, projected.
    Collect(&'s mut ThinVec<Value>),
    /// Quantifier: how many predicates were `[true, false, null]`.
    Count(&'s mut [usize; 3]),
    /// `size()` of a list comprehension: how many elements it would hold.
    Tally(&'s mut usize),
}

/// True for `size(<list comprehension>)`, which
/// [`ExprEval::eval_list_comprehension`] answers by counting.
pub(crate) fn counts_comprehension(node: &ExprNode<'_>) -> bool {
    // Cheapest test first: this runs for every function call evaluated.
    node.num_children() == 1
        && matches!(node.child(0).data(), ExprIR::ListComprehension(_))
        && matches!(node.data(), ExprIR::FuncInvocation(func) if func.name == "size")
}

impl<'a> ListLoop<'a> {
    fn new(
        var: &'a Variable,
        predicate: Option<ExprNode<'a>>,
        projection: Option<ExprNode<'a>>,
    ) -> Self {
        let predicate =
            predicate.filter(|p| !matches!(p.data(), ExprIR::Constant(Value::Bool(true))));
        let projection =
            projection.filter(|p| !matches!(p.data(), ExprIR::Variable(v) if v.id == var.id));
        Self {
            var,
            predicate,
            projection,
            row: None,
            plan: None,
        }
    }

    /// The outer bindings to broadcast when the body can be evaluated
    /// columnarly, or `None` when it must run per element. Decided once per
    /// evaluation, on the first chunk large enough to ask.
    fn vector_plan<R: RowView + ?Sized>(
        &mut self,
        env: &R,
    ) -> Option<&[(u32, Value)]> {
        if self.plan.is_none() {
            let body = || {
                self.predicate
                    .iter()
                    .chain(self.projection.iter())
                    .flat_map(NodeRef::walk::<Dfs>)
            };
            let plan = body()
                .all(columnar_node)
                .then(|| {
                    body()
                        .filter_map(|data| match data {
                            ExprIR::Variable(v) if v.id != self.var.id => Some(v.id),
                            _ => None,
                        })
                        .collect::<BTreeSet<_>>()
                        .into_iter()
                        // An unresolvable variable is an error the per-element
                        // path reports; leave it to that path.
                        .map(|id| env.value_at(id).map(|v| (id, v)))
                        .collect::<Option<Vec<_>>>()
                })
                .flatten();
            self.plan = Some(plan);
        }
        self.plan.as_ref().and_then(|p| p.as_deref())
    }
}

/// False for a body node the columnar path must not take: one that reads the
/// whole row (a nested plan), aggregates, or writes — the last so that a write
/// keeps happening in per-element order, as does a call to a UDF or a
/// non-deterministic function — or binds variables of its own (a nested
/// comprehension, quantifier or `reduce`), so that the only variable a
/// columnar body binds is the loop variable, which every batch row holds.
fn columnar_node(data: &ExprIR<Variable>) -> bool {
    match data {
        ExprIR::ListComprehension(_)
        | ExprIR::Quantifier { .. }
        | ExprIR::Reduce(_)
        | ExprIR::NestedPlan(_)
        | ExprIR::Pattern(_)
        | ExprIR::PatternComprehension(_)
        | ExprIR::Distinct => false,
        // A UDF may keep state in its JavaScript globals, and `rand()` and the
        // like draw a value per call: both depend on the per-element order of
        // calls, and a chunk replayed after a failure would repeat them.
        ExprIR::FuncInvocation(func) => {
            !(func.write
                || func.non_deterministic
                || matches!(
                    func.fn_type,
                    FnType::Aggregation { .. } | FnType::Udf | FnType::Procedure(_)
                ))
        }
        _ => true,
    }
}

/// Shared expression evaluator used by both the runtime and the optimizer.
pub struct ExprEval<'a> {
    /// Full runtime context. `None` when evaluating constant expressions at
    /// plan time (optimizer).
    runtime: Option<&'a Runtime<'a>>,
}

impl<'a> ExprEval<'a> {
    /// Full evaluation context backed by a [`Runtime`].
    pub const fn from_runtime(rt: &'a Runtime<'a>) -> Self {
        Self { runtime: Some(rt) }
    }

    /// Constant-only evaluation — no graph, no env, no functions.
    /// Any non-constant branch returns `Err`.
    #[must_use]
    pub const fn constant() -> Self {
        Self { runtime: None }
    }

    /// Convenience: unwrap the runtime or return a descriptive error.
    fn rt(&self) -> Result<&'a Runtime<'a>, String> {
        self.runtime
            .ok_or_else(|| String::from("not a constant expression"))
    }

    /// Resolve an environment variable.
    // Hot path: forced inlining measurably matters here.
    #[allow(clippy::inline_always)]
    #[inline(always)]
    fn resolve_var<R: RowView + ?Sized>(
        env: Option<&R>,
        x: &Variable,
    ) -> Result<Value, String> {
        env.and_then(|e| e.value_at(x.id))
            .ok_or_else(|| format!("Variable {} not found", x.as_str()))
    }

    // -------------------------------------------------------------------
    // Main evaluator
    // -------------------------------------------------------------------

    pub fn eval<R: RowView + ?Sized>(
        &self,
        ir: &DynTree<ExprIR<Variable>>,
        idx: NodeIdx<Dyn<ExprIR<Variable>>>,
        env: Option<&R>,
        agg_group_key: Option<u64>,
    ) -> Result<Value, String> {
        // The only idx validation on the whole evaluation path; everything
        // below recurses on `ExprNode`s (see the type's docs).
        self.eval_node(&ir.node(idx), env, agg_group_key)
    }

    /// Evaluate a child expression that is statistically almost always a leaf
    /// (`Constant` / `Variable`) without the overhead of a nested `eval_node`
    /// call: the leaf cases resolve inline at the call site; anything else
    /// falls back to the full evaluator.
    #[inline]
    fn eval_operand<R: RowView + ?Sized>(
        &self,
        child: &ExprNode<'_>,
        env: Option<&R>,
        agg_group_key: Option<u64>,
    ) -> Result<Value, String> {
        match child.data() {
            ExprIR::Constant(v) => Ok(v.clone()),
            ExprIR::Variable(x) => Self::resolve_var(env, x),
            _ => self.eval_node(child, env, agg_group_key),
        }
    }

    #[inline]
    pub fn eval_node<R: RowView + ?Sized>(
        &self,
        node: &ExprNode<'_>,
        env: Option<&R>,
        agg_group_key: Option<u64>,
    ) -> Result<Value, String> {
        // Fast-path early returns for leaf / simple nodes.
        match node.data() {
            ExprIR::Constant(v) => return Ok(v.clone()),
            ExprIR::Variable(x) => {
                return Self::resolve_var(env, x);
            }
            ExprIR::Parameter(x) => {
                let rt = self.rt()?;
                return rt.parameters.get(x).map_or_else(
                    || Err(format!("Parameter {x} not found")),
                    |v| Ok(v.clone()),
                );
            }
            ExprIR::Map => {
                let mut map = OrderMap::with_capacity(node.num_children());
                for child in node.children() {
                    let ExprIR::Constant(Value::String(key)) = child.data() else {
                        return Err("Map key must be a string".into());
                    };
                    let value = self.eval_node(&child.child(0), env, agg_group_key)?;
                    map.insert(key.clone(), value);
                }
                check_nesting(map.values())?;
                return Ok(Value::Map(Arc::new(map)));
            }
            ExprIR::MapProjection => {
                return self.eval_map_projection(node, env, agg_group_key);
            }
            ExprIR::ShortestPath(info) => {
                return self.eval_shortest_path(
                    node,
                    env,
                    agg_group_key,
                    &info.rel_types,
                    info.min_hops,
                    info.max_hops,
                    info.directed,
                );
            }
            // Property access (`n.prop`) is the most common non-leaf expression
            // (join keys, filters, projections, sort keys). Handle it here so it
            // never falls through to the allocating stack-based loop below, which
            // would heap-allocate `stack` + `res` on every call. The child is
            // usually a `Variable` (its own fast path), so this resolves with no
            // scratch allocation. Mirrors the in-loop `Property` handler.
            ExprIR::Property(attr) => {
                let obj = self.eval_operand(&node.child(0), env, agg_group_key)?;
                return match obj {
                    Value::Node(id) => {
                        let rt = self.rt()?;
                        Ok(rt.get_node_attribute(id, attr).unwrap_or(Value::Null))
                    }
                    Value::Relationship(rel) => {
                        let rt = self.rt()?;
                        Ok(rt
                            .get_relationship_attribute(rel, attr)
                            .unwrap_or(Value::Null))
                    }
                    other => other.get_attr(attr),
                };
            }
            // Binary `a + b` (e.g. `x + 1` in CREATE/SET attribute maps) is
            // common enough to keep out of the allocating stack loop; the
            // operands are usually leaves that `eval_operand` resolves inline.
            ExprIR::Add if node.num_children() == 2 => {
                let lhs = self.eval_operand(&node.child(0), env, agg_group_key)?;
                let rhs = self.eval_operand(&node.child(1), env, agg_group_key)?;
                return lhs + rhs;
            }
            // `size([x IN l WHERE p])` counts; it never builds the list.
            ExprIR::FuncInvocation(_) if counts_comprehension(node) => {
                return self.eval_list_comprehension(&node.child(0), env, agg_group_key, true);
            }
            // CASE short-circuits, so it cannot go through the eager
            // post-order stack machine below.
            ExprIR::Case { has_subject } => {
                return self.eval_case(*has_subject, node, env, agg_group_key);
            }
            // Boolean connectives are the backbone of `WHERE` clauses, and the
            // per-row `Filter` fallback re-evaluates them for every row that
            // the vectorized kernels can't serve (any `OR`/`NOT`, or a
            // conjunction whose operands aren't all `var.attr <op> constant`).
            //
            // They short-circuit, so like `CASE` they were never able to use
            // the eager stack machine in `eval_compound`: each arm there
            // already recursed into `eval_node` directly and pushed exactly one
            // value, leaving the two `SmallVec` scratch buffers, the node clone
            // and the push/pop work loop as pure setup cost on the way in.
            // Dispatching them here skips that entry overhead entirely.
            ExprIR::And => return self.eval_and(node, env, agg_group_key),
            ExprIR::Or => return self.eval_or(node, env, agg_group_key),
            ExprIR::Not => return self.eval_not(node, env, agg_group_key),
            ExprIR::Xor => return self.eval_xor(node, env, agg_group_key),
            // Fixed-arity operators, dispatched directly.
            //
            // `eval_compound` below is built to accumulate an arbitrary number
            // of operands: it initialises two `SmallVec` scratch buffers, runs
            // a push/pop work loop, and folds children through an
            // iterator+`reduce` chain. That machinery costs ~1,600
            // instructions to enter, measured, and it is pure overhead for an
            // operator whose arity is fixed at two — which is most operators in
            // most queries. Each *additional* operand only costs ~200-400
            // instructions, so the entry is the cost worth removing.
            //
            // Measured on `UNWIND range(0, 999) AS i RETURN sum(...)`:
            // `sum(i)` (leaf, never enters `eval_compound`) 551,831 instr vs
            // `sum(i * 3)` 2,161,998 — a single binary operator over 1000 rows
            // costing 1.6M instructions, essentially all of it setup.
            op @ (ExprIR::Sub | ExprIR::Mul | ExprIR::Div | ExprIR::Modulo)
                if node.num_children() == 2 =>
            {
                let lhs = self.eval_operand(&node.child(0), env, agg_group_key)?;
                let rhs = self.eval_operand(&node.child(1), env, agg_group_key)?;
                return match op {
                    ExprIR::Sub => lhs - rhs,
                    ExprIR::Mul => lhs * rhs,
                    ExprIR::Div => lhs / rhs,
                    _ => lhs % rhs,
                };
            }
            ExprIR::Eq if node.num_children() == 2 => {
                let lhs = self.eval_operand(&node.child(0), env, agg_group_key)?;
                let rhs = self.eval_operand(&node.child(1), env, agg_group_key)?;
                return all_equals([Ok(lhs), Ok(rhs)].into_iter());
            }
            ExprIR::Neq if node.num_children() == 2 => {
                let lhs = self.eval_operand(&node.child(0), env, agg_group_key)?;
                let rhs = self.eval_operand(&node.child(1), env, agg_group_key)?;
                return all_not_equals([Ok(lhs), Ok(rhs)].into_iter());
            }
            op @ (ExprIR::Lt | ExprIR::Gt | ExprIR::Le | ExprIR::Ge)
                if node.num_children() == 2 =>
            {
                let lhs = self.eval_operand(&node.child(0), env, agg_group_key)?;
                let rhs = self.eval_operand(&node.child(1), env, agg_group_key)?;
                return Ok(match lhs.compare_value(&rhs) {
                    (_, DisjointOrNull::ComparedNull | DisjointOrNull::Disjoint) => Value::Null,
                    (_, DisjointOrNull::NaN) => Value::Bool(false),
                    (ord, _) => Value::Bool(match op {
                        ExprIR::Lt => ord == Ordering::Less,
                        ExprIR::Gt => ord == Ordering::Greater,
                        ExprIR::Le => ord != Ordering::Greater,
                        _ => ord != Ordering::Less,
                    }),
                });
            }
            _ => {}
        }

        self.eval_compound(node, env, agg_group_key)
    }

    /// Evaluates a `CASE` expression, trying the `WHEN` conditions in order
    /// and evaluating only the branch that matches.
    ///
    /// Children are `[subject,] List(when1, then1, …), else` — see
    /// [`ExprIR::Case`]. Laziness is the point: the previous encoding routed
    /// `CASE` through the internal `case` function, so every `WHEN` and every
    /// `THEN` of every arm was evaluated into a `Value::List` (one heap
    /// allocation per row) before the function picked one.
    ///
    /// Semantics match the function this replaces:
    /// - searched form (`CASE WHEN cond THEN …`): a condition selects its
    ///   branch unless it is `false` or `null`, so a non-boolean condition is
    ///   truthy rather than an error;
    /// - value form (`CASE subject WHEN v THEN …`): a branch is selected when
    ///   its condition compares equal to the subject, on the same terms as `=`,
    ///   so a `null` on either side selects nothing rather than matching
    ///   another `null`.
    fn eval_case<R: RowView + ?Sized>(
        &self,
        has_subject: bool,
        node: &ExprNode<'_>,
        env: Option<&R>,
        agg_group_key: Option<u64>,
    ) -> Result<Value, String> {
        let subject = if has_subject {
            Some(self.eval_node(&node.child(0), env, agg_group_key)?)
        } else {
            None
        };
        let arms = node.child(usize::from(has_subject));
        let num_arms = arms.num_children();
        let mut i = 0;
        while i + 1 < num_arms {
            let when = self.eval_node(&arms.child(i), env, agg_group_key)?;
            #[allow(
                clippy::option_if_let_else,
                reason = "the value arm carries a null-semantics note"
            )]
            let matched = match &subject {
                // `PartialEq` reports two nulls as equal because it keeps only
                // the ordering half of `compare_value`. `=` reads the other
                // half, and the value form has to agree with it.
                Some(subject) => {
                    when.compare_value(subject) == (Ordering::Equal, DisjointOrNull::None)
                }
                None => !matches!(when, Value::Bool(false) | Value::Null),
            };
            if matched {
                return self.eval_node(&arms.child(i + 1), env, agg_group_key);
            }
            i += 2;
        }
        // ELSE is always the last child; the parser substitutes a null
        // constant when the query omits it.
        self.eval_node(&node.child(node.num_children() - 1), env, agg_group_key)
    }

    /// Evaluates `OR` over the children, short-circuiting on the first `true`.
    ///
    /// Cypher's three-valued logic: `true` wins outright, otherwise a `null`
    /// operand makes the result `null`, and only an all-`false` list is `false`.
    fn eval_or<R: RowView + ?Sized>(
        &self,
        node: &ExprNode<'_>,
        env: Option<&R>,
        agg_group_key: Option<u64>,
    ) -> Result<Value, String> {
        let mut is_null = false;
        for child in node.children() {
            match self.eval_node(&child, env, agg_group_key)? {
                Value::Bool(true) => return Ok(Value::Bool(true)),
                Value::Bool(false) => {}
                Value::Null => is_null = true,
                ir => {
                    return Err(format!(
                        "Type mismatch: expected Boolean or Null but was {}",
                        ir.name()
                    ));
                }
            }
        }
        Ok(if is_null {
            Value::Null
        } else {
            Value::Bool(false)
        })
    }

    /// Evaluates `AND` over the children, short-circuiting on the first `false`.
    ///
    /// Cypher's three-valued logic: `false` wins outright, otherwise a `null`
    /// operand makes the result `null`, and only an all-`true` list is `true`.
    fn eval_and<R: RowView + ?Sized>(
        &self,
        node: &ExprNode<'_>,
        env: Option<&R>,
        agg_group_key: Option<u64>,
    ) -> Result<Value, String> {
        let mut is_null = false;
        for child in node.children() {
            match self.eval_node(&child, env, agg_group_key)? {
                Value::Bool(false) => return Ok(Value::Bool(false)),
                Value::Bool(true) => {}
                Value::Null => is_null = true,
                ir => {
                    return Err(format!(
                        "Type mismatch: expected Boolean or Null but was {}",
                        ir.name()
                    ));
                }
            }
        }
        Ok(if is_null {
            Value::Null
        } else {
            Value::Bool(true)
        })
    }

    /// Evaluates `XOR` by folding the children, short-circuiting on `null`.
    fn eval_xor<R: RowView + ?Sized>(
        &self,
        node: &ExprNode<'_>,
        env: Option<&R>,
        agg_group_key: Option<u64>,
    ) -> Result<Value, String> {
        let mut last = None;
        for child in node.children() {
            match self.eval_node(&child, env, agg_group_key)? {
                Value::Bool(b) => last = Some(last.map_or(b, |l| logical_xor(l, b))),
                Value::Null => return Ok(Value::Null),
                ir => {
                    return Err(format!(
                        "Type mismatch: expected Boolean or Null but was {}",
                        ir.name()
                    ));
                }
            }
        }
        Ok(Value::Bool(last.unwrap_or(false)))
    }

    /// Evaluates `NOT`, propagating `null`.
    fn eval_not<R: RowView + ?Sized>(
        &self,
        node: &ExprNode<'_>,
        env: Option<&R>,
        agg_group_key: Option<u64>,
    ) -> Result<Value, String> {
        match self.eval_node(&node.child(0), env, agg_group_key)? {
            Value::Bool(b) => Ok(Value::Bool(!b)),
            Value::Null => Ok(Value::Null),
            v => Err(format!(
                "Type mismatch: expected Boolean or Null but was {}",
                v.name()
            )),
        }
    }

    /// Out-of-line continuation of [`eval_node`](Self::eval_node) for
    /// compound expressions. Kept separate so `eval_node`'s leaf/simple
    /// dispatch stays small enough to inline into hot per-row loops without
    /// dragging the stack machine's code (and stack frame) along.
    fn eval_compound<R: RowView + ?Sized>(
        &self,
        node: &ExprNode<'_>,
        env: Option<&R>,
        agg_group_key: Option<u64>,
    ) -> Result<Value, String> {
        // Stack-based iterative evaluation. Both scratch buffers are stack-inline
        // SmallVecs, so typical expressions evaluate with zero heap allocation;
        // unusually large ones (long list literals / many-arg functions) spill to
        // the heap exactly like a Vec, so this is never an allocation regression.
        let mut res_owned: SmallVec<[Value; 4]> = SmallVec::new();
        let res = &mut res_owned;

        let mut stack: SmallVec<[_; 4]> = SmallVec::new();
        stack.push((node.clone(), false));
        while let Some((node, reenter)) = stack.pop() {
            match node.data() {
                ExprIR::Constant(v) => res.push(v.clone()),
                ExprIR::Variable(x) => res.push(Self::resolve_var(env, x)?),
                // Evaluated eagerly as a unit (it is lazy internally), the
                // same way the other non-stackable nodes here recurse.
                ExprIR::Case { has_subject } => {
                    res.push(self.eval_case(*has_subject, &node, env, agg_group_key)?);
                }
                ExprIR::Parameter(x) => res.push(self.rt()?.parameters.get(x).map_or_else(
                    || Err(format!("Parameter {x} not found")),
                    |v| Ok(v.clone()),
                )?),
                ExprIR::List => {
                    if reenter {
                        let mut list = thin_vec![];
                        for _ in 0..node.num_children() {
                            list.push(res.pop().unwrap());
                        }
                        check_nesting(&list)?;
                        res.push(Value::List(Arc::new(list)));
                    } else if node.num_children() > 0 {
                        stack.push((node.clone(), true));
                        for child in node.children() {
                            stack.push((child, false));
                        }
                    } else {
                        res.push(Value::List(Arc::new(thin_vec![])));
                    }
                }
                ExprIR::Length => match self.eval_node(&node.child(0), env, agg_group_key)? {
                    Value::List(arr) => res.push(Value::Int(arr.len() as _)),
                    _ => return Err(String::from("Length operator requires a list")),
                },
                ExprIR::GetElement => {
                    let arr = self.eval_node(&node.child(0), env, agg_group_key)?;
                    let i = self.eval_node(&node.child(1), env, agg_group_key)?;
                    match (arr, i) {
                        (Value::List(values), Value::Int(i)) => {
                            let len = values.len() as i64;
                            let normalized_index = if i < 0 { len + i } else { i };
                            if normalized_index >= 0 && normalized_index < len {
                                res.push(values[normalized_index as usize].clone());
                            } else {
                                res.push(Value::Null);
                            }
                        }
                        (Value::List(_), Value::Null) => {
                            res.push(Value::Null);
                        }
                        (Value::List(_), v) => {
                            return Err(format!(
                                "Type mismatch: expected Integer but was {}",
                                v.name()
                            ));
                        }
                        (Value::Node(id), Value::String(key)) => {
                            let rt = self.rt()?;
                            res.push(rt.get_node_attribute(id, &key).unwrap_or(Value::Null));
                        }
                        (Value::Relationship(rel), Value::String(key)) => {
                            let rt = self.rt()?;
                            res.push(
                                rt.get_relationship_attribute(rel, &key)
                                    .unwrap_or(Value::Null),
                            );
                        }
                        (Value::Map(map), Value::String(key)) => {
                            res.push(map.get(&key).map_or(Value::Null, std::clone::Clone::clone));
                        }
                        (Value::Map(_), Value::Null) | (Value::Null, _) => res.push(Value::Null),
                        v => return Err(format!("Type mismatch: unexpected types {v:?}")),
                    }
                }
                ExprIR::GetElements => {
                    let arr = self.eval_node(&node.child(0), env, agg_group_key)?;
                    let a = self.eval_node(&node.child(1), env, agg_group_key)?;
                    let b = self.eval_node(&node.child(2), env, agg_group_key)?;
                    res.push(get_elements(&arr, &a, &b)?);
                }
                ExprIR::IsNode => match self.eval_node(&node.child(0), env, agg_group_key)? {
                    Value::Node(_) => res.push(Value::Bool(true)),
                    _ => res.push(Value::Bool(false)),
                },
                ExprIR::IsRelationship => {
                    match self.eval_node(&node.child(0), env, agg_group_key)? {
                        Value::Relationship(_) => res.push(Value::Bool(true)),
                        _ => res.push(Value::Bool(false)),
                    }
                }
                ExprIR::Or => res.push(self.eval_or(&node, env, agg_group_key)?),
                ExprIR::Xor => res.push(self.eval_xor(&node, env, agg_group_key)?),
                ExprIR::And => res.push(self.eval_and(&node, env, agg_group_key)?),
                ExprIR::Not => res.push(self.eval_not(&node, env, agg_group_key)?),
                ExprIR::Negate => match self.eval_node(&node.child(0), env, agg_group_key)? {
                    Value::Int(i) => res.push(Value::Int(i.checked_neg().ok_or_else(|| {
                        String::from("ArgumentError: integer overflow in unary minus")
                    })?)),
                    Value::Float(f) => res.push(Value::Float(-f)),
                    Value::Null => res.push(Value::Null),
                    v => {
                        return Err(format!(
                            "Type mismatch: expected Integer, Float, or Null but was {}",
                            v.name()
                        ));
                    }
                },
                ExprIR::Eq => res.push(all_equals(
                    node.children()
                        .map(|child| self.eval_node(&child, env, agg_group_key)),
                )?),
                ExprIR::Neq => res.push(all_not_equals(
                    node.children()
                        .map(|child| self.eval_node(&child, env, agg_group_key)),
                )?),
                ExprIR::Lt => match self
                    .eval_node(&node.child(0), env, agg_group_key)?
                    .compare_value(&self.eval_node(&node.child(1), env, agg_group_key)?)
                {
                    (_, DisjointOrNull::ComparedNull | DisjointOrNull::Disjoint) => {
                        res.push(Value::Null);
                    }
                    (_, DisjointOrNull::NaN) => res.push(Value::Bool(false)),
                    (Ordering::Less, _) => res.push(Value::Bool(true)),
                    _ => res.push(Value::Bool(false)),
                },
                ExprIR::Gt => match self
                    .eval_node(&node.child(0), env, agg_group_key)?
                    .compare_value(&self.eval_node(&node.child(1), env, agg_group_key)?)
                {
                    (_, DisjointOrNull::ComparedNull | DisjointOrNull::Disjoint) => {
                        res.push(Value::Null);
                    }
                    (_, DisjointOrNull::NaN) => res.push(Value::Bool(false)),
                    (Ordering::Greater, _) => res.push(Value::Bool(true)),
                    _ => res.push(Value::Bool(false)),
                },
                ExprIR::Le => match self
                    .eval_node(&node.child(0), env, agg_group_key)?
                    .compare_value(&self.eval_node(&node.child(1), env, agg_group_key)?)
                {
                    (_, DisjointOrNull::ComparedNull | DisjointOrNull::Disjoint) => {
                        res.push(Value::Null);
                    }
                    (_, DisjointOrNull::NaN) => res.push(Value::Bool(false)),
                    (Ordering::Less | Ordering::Equal, _) => res.push(Value::Bool(true)),
                    _ => res.push(Value::Bool(false)),
                },
                ExprIR::Ge => match self
                    .eval_node(&node.child(0), env, agg_group_key)?
                    .compare_value(&self.eval_node(&node.child(1), env, agg_group_key)?)
                {
                    (_, DisjointOrNull::ComparedNull | DisjointOrNull::Disjoint) => {
                        res.push(Value::Null);
                    }
                    (_, DisjointOrNull::NaN) => res.push(Value::Bool(false)),
                    (Ordering::Greater | Ordering::Equal, _) => res.push(Value::Bool(true)),
                    _ => res.push(Value::Bool(false)),
                },
                ExprIR::In => {
                    let value = self.eval_node(&node.child(0), env, agg_group_key)?;
                    let list = self.eval_node(&node.child(1), env, agg_group_key)?;
                    res.push(self.in_list(&node.child(1), &list, value)?);
                }
                ExprIR::Add => res.push(
                    node.children()
                        .map(|child| self.eval_node(&child, env, agg_group_key))
                        .reduce(|acc, value| acc? + value?)
                        .ok_or_else(|| {
                            String::from("Add operator requires at least one operand")
                        })??,
                ),
                ExprIR::Sub => res.push(
                    node.children()
                        .map(|child| self.eval_node(&child, env, agg_group_key))
                        .reduce(|acc, value| acc? - value?)
                        .ok_or_else(|| {
                            String::from("Sub operator requires at least one argument")
                        })??,
                ),
                ExprIR::Mul => res.push(
                    node.children()
                        .map(|child| self.eval_node(&child, env, agg_group_key))
                        .reduce(|acc, value| acc? * value?)
                        .ok_or_else(|| {
                            String::from("Mul operator requires at least one argument")
                        })??,
                ),
                ExprIR::Div => res.push(
                    node.children()
                        .map(|child| self.eval_node(&child, env, agg_group_key))
                        .reduce(|acc, value| acc? / value?)
                        .ok_or_else(|| {
                            String::from("Div operator requires at least one argument")
                        })??,
                ),
                ExprIR::Modulo => res.push(
                    node.children()
                        .map(|child| self.eval_node(&child, env, agg_group_key))
                        .reduce(|acc, value| acc? % value?)
                        .ok_or_else(|| {
                            String::from("Modulo operator requires at least one argument")
                        })??,
                ),
                ExprIR::Pow => res.push(
                    node.children()
                        .map(|child| self.eval_node(&child, env, agg_group_key))
                        .reduce(|acc, value| apply_pow(&acc?, &value?))
                        .ok_or_else(|| {
                            String::from("Pow operator requires at least one argument")
                        })??,
                ),
                ExprIR::Distinct => {
                    let rt = self.rt()?;
                    let group_id = agg_group_key.unwrap();
                    let values = node
                        .children()
                        .map(|child| self.eval_node(&child, env, agg_group_key))
                        .collect::<Result<ThinVec<_>, _>>()?;
                    let mut value_dedupers = rt.value_dedupers.borrow_mut();
                    let value_deduper = value_dedupers.entry((node.idx(), group_id)).or_default();
                    if value_deduper.is_seen(&values) {
                        res.push(Value::List(Arc::new(thin_vec![Value::Null])));
                    } else {
                        res.push(Value::List(Arc::new(values)));
                    }
                }
                ExprIR::Property(attr) => {
                    let obj = self.eval_node(&node.child(0), env, agg_group_key)?;
                    match obj {
                        Value::Node(id) => {
                            let rt = self.rt()?;
                            res.push(rt.get_node_attribute(id, attr).unwrap_or(Value::Null));
                        }
                        Value::Relationship(rel) => {
                            let rt = self.rt()?;
                            res.push(
                                rt.get_relationship_attribute(rel, attr)
                                    .unwrap_or(Value::Null),
                            );
                        }
                        other => {
                            res.push(other.get_attr(attr)?);
                        }
                    }
                }
                ExprIR::CompiledRegex(rf) => {
                    res.push(self.eval_compiled_regex(rf, &node, env, agg_group_key)?);
                }
                // `size([x IN l | ...])` inside a list literal or another
                // function's arguments counts too, as in `eval_node`.
                ExprIR::FuncInvocation(_) if counts_comprehension(&node) => {
                    res.push(self.eval_list_comprehension(
                        &node.child(0),
                        env,
                        agg_group_key,
                        true,
                    )?);
                }
                ExprIR::FuncInvocation(func) => {
                    let rt = self.rt()?;
                    if agg_group_key.is_none()
                        && let FnType::Aggregation {
                            finalizer: finalize,
                            ..
                        } = &func.fn_type
                        && let ExprIR::Variable(key) = node.child(node.num_children() - 1).data()
                    {
                        let acc = env
                            .and_then(|e| e.value_at(key.id))
                            .ok_or_else(|| String::from("Variable not found"))?;

                        // Push, don't `return`: the aggregate may be one
                        // operand of an enclosing frame still on the stack,
                        // e.g. the list literal `[min(x), max(x)]`.
                        res.push(match finalize {
                            Some(func) => (func)(acc),
                            None => acc,
                        });
                        continue;
                    }
                    // Fast path for struct-constructor functions (duration,
                    // date, point, ...): when the binder rewrote a
                    // `{key: value}` map call into positional children, write
                    // child values into a stack array and dispatch the
                    // slice-based struct_fn directly. Bypasses the per-row
                    // ThinVec<Value> heap alloc, the validate_args_type walk,
                    // and the Arc<RuntimeFn> dispatch hop.
                    //
                    // The guard must be an *equality* against the slot count.
                    // `rewrite_struct_constructor` only rewrites a call with a
                    // single Map argument, and always emits exactly one child
                    // per slot (absent keys become `Constant(Null)`), so any
                    // other arity did not come from the rewrite. A `> 1` test
                    // let a genuine multi-argument call — these constructors are
                    // declared `var_arg`, so arity validation accepts one — reach
                    // a `struct_fn` expecting `slots.len()` values. With two
                    // arguments `localdatetime` then read `args[3]` of a 2-slice:
                    // a debug assertion in test builds, an out-of-bounds index
                    // that killed the server in release.
                    if let Some(struct_fn) = func.struct_fn
                        && !func.struct_slots.is_empty()
                        && node.num_children() == func.struct_slots.len()
                    {
                        let n = node.num_children();
                        debug_assert!(n <= 10, "struct slots exceed the stack array");
                        let mut slots: [Value; 10] = std::array::from_fn(|_| Value::Null);
                        for (i, child) in node.children().enumerate() {
                            if !matches!(child.data(), ExprIR::Constant(Value::Null)) {
                                slots[i] = self.eval_node(&child, env, agg_group_key)?;
                            }
                        }
                        res.push(struct_fn(&slots[..n])?);
                        continue;
                    }
                    // Distinct-prefixed aggregate (e.g. `count(DISTINCT x, acc)`):
                    // the first child carries the already-deduplicated list;
                    // flatten it with the accumulator. Needs owned ownership of
                    // the inner list to avoid a copy, so it stays on the
                    // ThinVec path.
                    if node.num_children() == 2 && matches!(node.child(0).data(), ExprIR::Distinct)
                    {
                        let mut args = node
                            .children()
                            .map(|child| self.eval_node(&child, env, agg_group_key))
                            .collect::<Result<ThinVec<_>, _>>()?;
                        match args.remove(0) {
                            Value::List(values) => {
                                let mut values = Arc::unwrap_or_clone(values);
                                values.append(&mut args);
                                args = values;
                            }
                            _ => unreachable!(),
                        }
                        func.validate_args_type(&args)?;
                        if !rt.write && func.write {
                            return Err(String::from(
                                "graph.RO_QUERY is to be executed only on read-only queries",
                            ));
                        }
                        res.push(func.func.call(rt, &args)?);
                        continue;
                    }

                    // Common path: evaluate children directly onto the shared
                    // `res` stack and pass a slice to the function. Eliminates
                    // the per-call ThinVec<Value> heap allocation that an
                    // intermediate `args` collection would do — same trick the
                    // struct_fn fast path above uses with a stack array.
                    let base = res.len();
                    for child in node.children() {
                        let v = self.eval_node(&child, env, agg_group_key)?;
                        res.push(v);
                    }
                    func.validate_args_type(&res[base..])?;
                    if !rt.write && func.write {
                        return Err(String::from(
                            "graph.RO_QUERY is to be executed only on read-only queries",
                        ));
                    }
                    let out = func.func.call(rt, &res[base..])?;
                    res.truncate(base);
                    res.push(out);
                }
                ExprIR::Map => {
                    let mut map = OrderMap::with_capacity(node.num_children());
                    for child in node.children() {
                        let ExprIR::Constant(Value::String(key)) = child.data() else {
                            return Err("Map key must be a string".into());
                        };
                        let value = self.eval_node(&child.child(0), env, agg_group_key)?;
                        map.insert(key.clone(), value);
                    }
                    check_nesting(map.values())?;
                    res.push(Value::Map(Arc::new(map)));
                }
                ExprIR::MapProjection => {
                    res.push(self.eval_map_projection(&node, env, agg_group_key)?);
                }
                ExprIR::Quantifier {
                    quantifier_type: quantifier,
                    var,
                } => {
                    res.push(self.eval_quantifier(&node, quantifier, var, env, agg_group_key)?);
                }
                ExprIR::ListComprehension(_) => {
                    res.push(self.eval_list_comprehension(&node, env, agg_group_key, false)?);
                }
                ExprIR::Reduce(vars) => {
                    let (acc_var, iter_var) = (&vars.accumulator, &vars.iterator);
                    // child[0] = init, child[1] = list, child[2] = body
                    let init = self.eval_node(&node.child(0), env, agg_group_key)?;
                    let list = self.eval_node(&node.child(1), env, agg_group_key)?;
                    match list {
                        Value::List(values) => {
                            let e = env.ok_or_else(|| String::from("Variable not found"))?;
                            let mut row = e.to_owned_row();
                            let mut accumulator = init;
                            for value in values.iter().cloned() {
                                row.insert(acc_var, accumulator);
                                row.insert(iter_var, value);
                                accumulator =
                                    self.eval_node(&node.child(2), Some(&row), agg_group_key)?;
                            }
                            res.push(accumulator);
                        }
                        Value::Null => res.push(Value::Null),
                        value => {
                            return Err(format!(
                                "Type mismatch: expected List but was {}",
                                value.name()
                            ));
                        }
                    }
                }
                ExprIR::PatternComprehension(_) => {
                    unreachable!("PatternComprehension should be handled by the planner")
                }
                ExprIR::NestedPlan(nested) => {
                    let runtime = self
                        .runtime
                        .ok_or_else(|| String::from("A nested plan needs a runtime"))?;
                    let row = env.map_or_else(Row::new, RowView::to_owned_row);
                    res.push(runtime.run_nested_plan(nested.id, &nested.result, &row)?);
                }
                ExprIR::Paren => unreachable!("the binder removes every Paren"),
                ExprIR::Pattern(_) => {
                    unreachable!("Pattern should be handled by the planner")
                }
                ExprIR::ShortestPath(_) => {
                    unreachable!("ShortestPath should be handled in the early-return section")
                }
            }
        }
        debug_assert_eq!(res.len(), 1);
        let result = res.pop().unwrap();
        Ok(result)
    }

    /// Bulk-evaluate `tree` over the `active` rows of `batch`, returning a
    /// lossless typed [`Column`] plus a [`NullBitmap`] (entry `i` corresponds to
    /// row `active[i]`).
    ///
    /// This is the columnar counterpart to [`eval`](Self::eval): it avoids the
    /// per-row interpreter dispatch for the shape that dominates hot paths.
    /// `var.attr`, where `var` is a bound node column, is served by a single
    /// bulk attribute fetch yielding a primitive [`Column::Ints`] (or exact
    /// [`Column::Values`]) with no per-row `Value` allocation; every other shape
    /// falls back to per-row `eval` collected into a column. Either way the
    /// result is *lossless* — an all-integer column stays `Ints`, anything else
    /// stays exact `Values` (never coerced to all-float) — so null handling,
    /// error propagation, and which values compare equal match evaluating each
    /// row individually.
    pub fn eval_batch(
        &self,
        tree: &DynTree<ExprIR<Variable>>,
        batch: &Batch<'_>,
        active: &[usize],
    ) -> Result<(Column, NullBitmap), String> {
        if let Some(result) = self.try_eval_batch_property(tree, batch, active)? {
            return Ok(result);
        }
        self.eval_batch_per_row(tree, batch, active)
    }

    /// If `tree` is a node property access `var.attr` over a bound node column,
    /// bulk-fetch the property for all active rows in one shot and classify it
    /// losslessly. Returns `None` for any other shape, so the caller falls back
    /// to per-row evaluation.
    pub(crate) fn try_eval_batch_property(
        &self,
        tree: &DynTree<ExprIR<Variable>>,
        batch: &Batch<'_>,
        active: &[usize],
    ) -> Result<Option<(Column, NullBitmap)>, String> {
        let root = tree.root();
        let ExprIR::Property(attr) = root.data() else {
            return Ok(None);
        };
        if root.num_children() != 1 {
            return Ok(None);
        }
        let ExprIR::Variable(var) = root.child(0).data() else {
            return Ok(None);
        };
        let Some(node_ids) = batch.extract_node_ids(var.id) else {
            return Ok(None);
        };
        let active_ids: Vec<NodeId> = active.iter().map(|&i| node_ids[i]).collect();
        let values = self
            .rt()?
            .materialize_node_property_values(&active_ids, attr);
        Ok(Some(classify_join_keys(values)))
    }

    /// Per-row fallback for [`eval_batch`](Self::eval_batch): evaluate `tree`
    /// against each active row through a borrowed [`BatchRow`] and classify the
    /// collected results losslessly. Used for any shape the bulk fast path does
    /// not cover (arithmetic, function calls, non-node properties).
    fn eval_batch_per_row(
        &self,
        tree: &DynTree<ExprIR<Variable>>,
        batch: &Batch<'_>,
        active: &[usize],
    ) -> Result<(Column, NullBitmap), String> {
        let root = tree.root();
        let mut values = Vec::with_capacity(active.len());
        for &row in active {
            let view = BatchRow::new(batch, row);
            values.push(self.eval_node(&root, Some(&view), None)?);
        }
        Ok(classify_join_keys(values))
    }

    /// Evaluates the quantifier `node` (`any(x IN l WHERE p)` and friends).
    ///
    /// Kept out of line, like the other list loops: `eval_compound` recurses
    /// for every compound expression, and inlining a loop body into it grows
    /// the frame every one of those calls pays for.
    #[inline(never)]
    fn eval_quantifier<R: RowView + ?Sized>(
        &self,
        node: &ExprNode<'_>,
        quantifier: &QuantifierType,
        var: &Variable,
        env: Option<&R>,
        agg_group_key: Option<u64>,
    ) -> Result<Value, String> {
        match self.eval_node(&node.child(0), env, agg_group_key)? {
            Value::List(values) => {
                let e = env.ok_or_else(|| String::from("Variable not found"))?;
                let mut lp = ListLoop::new(var, Some(node.child(1)), None);
                let mut counts = [0usize; 3];
                self.list_loop(
                    &mut lp,
                    e,
                    agg_group_key,
                    &values,
                    &mut LoopSink::Count(&mut counts),
                )?;
                Ok(eval_quantifier(quantifier, counts[0], counts[1], counts[2]))
            }
            Value::Null => Ok(Value::Null),
            value => Err(format!(
                "Type mismatch: expected List but was {}",
                value.name()
            )),
        }
    }

    /// Evaluates the list comprehension `node` (`[x IN l WHERE p | e]`): the
    /// list, or with `count` just its length — what `size()` of it would
    /// return, without building it. Counting still evaluates the projection,
    /// so an error it raises is raised either way.
    #[inline(never)]
    fn eval_list_comprehension<R: RowView + ?Sized>(
        &self,
        node: &ExprNode<'_>,
        env: Option<&R>,
        agg_group_key: Option<u64>,
        count: bool,
    ) -> Result<Value, String> {
        let ExprIR::ListComprehension(var) = node.data() else {
            unreachable!("caller passes a list comprehension")
        };
        let e = env.ok_or_else(|| String::from("Variable not found"))?;
        let mut acc = thin_vec![];
        let mut passed = 0usize;
        let mut sink = if count {
            LoopSink::Tally(&mut passed)
        } else {
            LoopSink::Collect(&mut acc)
        };
        let mut lp = ListLoop::new(var, Some(node.child(1)), Some(node.child(2)));
        // A list literal or `range(..)` always yields a list, so stream it
        // without materialising (`eval_iter_expr`). Any other source is
        // checked here: `eval_iter_expr`'s UNWIND fallback would turn null
        // into no rows and a scalar into one, where a comprehension gives
        // null / a type error.
        let source = node.child(0);
        let streams = matches!(source.data(), ExprIR::List)
            || matches!(source.data(), ExprIR::FuncInvocation(func) if func.name == "range");
        if streams {
            if let Some(items) = self.eval_iter_expr(&source, env)? {
                self.list_loop_iter(&mut lp, e, agg_group_key, items, &mut sink)?;
            }
        } else {
            match self.eval_node(&source, env, agg_group_key)? {
                // Iterated in place: the list is usually also held by the row
                // it was read from, so taking it by value would deep-clone
                // every element.
                Value::List(values) => {
                    // The result has at most one entry per element: size it
                    // once instead of growing it by doubling (a copy of the
                    // list so far each time), and give back what the filter
                    // left unused.
                    if let LoopSink::Collect(acc) = &mut sink {
                        acc.reserve(values.len());
                    }
                    self.list_loop(&mut lp, e, agg_group_key, &values, &mut sink)?;
                    if acc.capacity() / 2 > acc.len() {
                        acc.shrink_to_fit();
                    }
                }
                Value::Null => return Ok(Value::Null),
                value => {
                    return Err(format!(
                        "Type mismatch: expected List or Null but was {}",
                        value.name()
                    ));
                }
            }
        }
        Ok(if count {
            Value::Int(passed as i64)
        } else {
            check_nesting(&acc)?;
            Value::List(Arc::new(acc))
        })
    }

    /// Runs `lp`'s body over a stored list, a chunk at a time.
    #[allow(
        clippy::inline_always,
        reason = "a per-row quantifier over a few elements pays this call; measured +1-2% instructions left out of line"
    )]
    #[inline(always)]
    fn list_loop<R: RowView + ?Sized>(
        &self,
        lp: &mut ListLoop<'_>,
        env: &R,
        agg_group_key: Option<u64>,
        values: &[Value],
        sink: &mut LoopSink<'_>,
    ) -> Result<(), String> {
        // A short list never takes the columnar path; for the few elements of
        // a typical per-row quantifier (`any(x IN [a, b, c] WHERE ..)`) the
        // chunk set-up is a measurable share of the whole call.
        if values.len() < LIST_LOOP_VECTOR_MIN {
            for value in values {
                self.list_loop_element(lp, env, agg_group_key, value, sink)?;
            }
            return Ok(());
        }
        for chunk in values.chunks(LIST_LOOP_CHUNK) {
            self.list_loop_chunk(lp, env, agg_group_key, chunk, sink)?;
        }
        Ok(())
    }

    /// Runs `lp`'s body over a streamed source (a list literal or
    /// `range(..)`). The elements are buffered into chunks only when the
    /// columnar path can take them, which needs a chunk as a batch column;
    /// otherwise each is evaluated as the source yields it.
    fn list_loop_iter<R: RowView + ?Sized>(
        &self,
        lp: &mut ListLoop<'_>,
        env: &R,
        agg_group_key: Option<u64>,
        mut items: RowIter<'_, Value>,
        sink: &mut LoopSink<'_>,
    ) -> Result<(), String> {
        if lp.predicate.is_none() && lp.projection.is_none() {
            match sink {
                LoopSink::Collect(acc) => acc.extend(items),
                LoopSink::Count(counts) => counts[0] += items.count(),
                LoopSink::Tally(n) => **n += items.count(),
            }
            return Ok(());
        }
        // Sized by the source when it reports its length: a short `range(..)`
        // in a nested comprehension runs once per outer element, and neither
        // a full chunk buffer nor a columnar plan pays for itself there.
        let cap = items
            .size_hint()
            .1
            .map_or(LIST_LOOP_CHUNK, |n| n.min(LIST_LOOP_CHUNK));
        if cap >= LIST_LOOP_VECTOR_MIN && self.runtime.is_some() && lp.vector_plan(env).is_some() {
            let mut chunk = Vec::with_capacity(cap);
            loop {
                chunk.extend(items.by_ref().take(LIST_LOOP_CHUNK));
                self.list_loop_chunk(lp, env, agg_group_key, &chunk, sink)?;
                if chunk.len() < LIST_LOOP_CHUNK {
                    return Ok(());
                }
                chunk.clear();
            }
        }
        for value in items {
            self.list_loop_element(lp, env, agg_group_key, &value, sink)?;
        }
        Ok(())
    }

    /// Runs `lp`'s body over one chunk of its list, feeding `sink`.
    ///
    /// Tries the columnar path first (see [`ListLoop`]). Anything it reports
    /// as an error is re-run per element instead, so the error raised is the
    /// one the per-element order meets first; the columnar path commits to
    /// `sink` only once the whole chunk has succeeded.
    #[inline]
    fn list_loop_chunk<R: RowView + ?Sized>(
        &self,
        lp: &mut ListLoop<'_>,
        env: &R,
        agg_group_key: Option<u64>,
        chunk: &[Value],
        sink: &mut LoopSink<'_>,
    ) -> Result<(), String> {
        if lp.predicate.is_none() && lp.projection.is_none() {
            match sink {
                LoopSink::Collect(acc) => acc.extend_from_slice(chunk),
                LoopSink::Count(counts) => counts[0] += chunk.len(),
                LoopSink::Tally(n) => **n += chunk.len(),
            }
            return Ok(());
        }
        // The columnar path, when the chunk is long enough to pay for a batch
        // and the body can take it.
        if chunk.len() >= LIST_LOOP_VECTOR_MIN
            && let Some(rt) = self.runtime
            && lp.vector_plan(env).is_some()
            && let ListLoop {
                var,
                predicate,
                projection,
                plan: Some(Some(outer)),
                ..
            } = &*lp
            && Self::list_loop_columnar(
                rt,
                var,
                predicate.as_ref(),
                projection.as_ref(),
                outer,
                chunk,
                sink,
            )
            .is_ok()
        {
            return Ok(());
        }
        for value in chunk {
            self.list_loop_element(lp, env, agg_group_key, value, sink)?;
        }
        Ok(())
    }

    /// Runs `lp`'s body for one element, through its owned row.
    #[allow(
        clippy::inline_always,
        reason = "runs once per list element; measured +2-3% instructions on short quantifiers left out of line"
    )]
    #[inline(always)]
    fn list_loop_element<R: RowView + ?Sized>(
        &self,
        lp: &mut ListLoop<'_>,
        env: &R,
        agg_group_key: Option<u64>,
        value: &Value,
        sink: &mut LoopSink<'_>,
    ) -> Result<(), String> {
        let ListLoop {
            var,
            predicate,
            projection,
            row,
            ..
        } = lp;
        let row = row.get_or_insert_with(|| env.to_owned_row());
        row.insert(var, value.clone());
        let slot = match predicate {
            Some(p) => {
                Self::check_predicate_result(&self.eval_node(p, Some(&*row), agg_group_key)?)?
            }
            None => 0,
        };
        match sink {
            LoopSink::Count(counts) => counts[slot] += 1,
            _ if slot != 0 => {}
            LoopSink::Collect(acc) => acc.push(match projection {
                Some(p) => self.eval_node(p, Some(&*row), agg_group_key)?,
                None => value.clone(),
            }),
            LoopSink::Tally(n) => {
                // Evaluated for its errors only.
                if let Some(p) = projection {
                    self.eval_node(p, Some(&*row), agg_group_key)?;
                }
                **n += 1;
            }
        }
        Ok(())
    }

    /// Where a predicate result counts, as a quantifier tallies them: `0` for
    /// `true`, `1` for `false`, `2` for null. Anything else is a type error.
    fn check_predicate_result(pass: &Value) -> Result<usize, String> {
        match pass {
            Value::Bool(true) => Ok(0),
            Value::Bool(false) => Ok(1),
            Value::Null => Ok(2),
            value => Err(format!(
                "Type mismatch: expected Boolean but was {}",
                value.name()
            )),
        }
    }

    /// The columnar half of [`list_loop_chunk`](Self::list_loop_chunk): one
    /// batch whose rows are the chunk's elements, the predicate evaluated over
    /// all of them, the projection over those that passed.
    #[inline(never)]
    fn list_loop_columnar(
        rt: &Runtime<'_>,
        var: &Variable,
        predicate: Option<&ExprNode<'_>>,
        projection: Option<&ExprNode<'_>>,
        outer: &[(u32, Value)],
        chunk: &[Value],
        sink: &mut LoopSink<'_>,
    ) -> Result<(), String> {
        let len = chunk.len();
        let mut batch = Batch::new(0);
        batch.set_column(var.id, classify_stored_slice(chunk));
        // An outer binding is the same value on every row: one row, gathered
        // `len` times, as the result emitter replicates a parent row.
        for (id, value) in outer {
            let column = classify_stored_slice(std::slice::from_ref(value));
            batch.set_column(*id, column.gather(std::iter::repeat_n(0, len)));
        }
        let ve = VectorEval::new(rt);
        let all: Vec<usize> = (0..len).collect();
        // One pass over the predicate's results: the elements that passed
        // when the sink reads them, the per-element tallies when it counts.
        let keep_rows = projection.is_some() || matches!(sink, LoopSink::Collect(_));
        let mut counts = [0usize; 3];
        let passed = match predicate {
            None => {
                counts[0] = len;
                all
            }
            Some(p) => {
                let tested = ve.eval(p, &batch, &all)?;
                let mut passed = all;
                match &tested {
                    // Bools columns hold only booleans. A sink that reads rows
                    // needs only those that passed (and so how many); one
                    // that counts never reads rows.
                    ExprColumn::Bools(mask, nulls) if keep_rows => {
                        passed.retain(|&i| mask[i] && !nulls.is_null(i));
                        counts[0] = passed.len();
                    }
                    ExprColumn::Bools(mask, nulls) => {
                        for (i, &b) in mask.iter().enumerate() {
                            counts[if nulls.is_null(i) { 2 } else { usize::from(!b) }] += 1;
                        }
                    }
                    column => {
                        let slots = (0..len)
                            .map(|i| Self::check_predicate_result(&column.get(i)))
                            .collect::<Result<Vec<_>, _>>()?;
                        for &slot in &slots {
                            counts[slot] += 1;
                        }
                        passed.retain(|&i| slots[i] == 0);
                    }
                }
                passed
            }
        };
        match sink {
            LoopSink::Count(total) => {
                for (t, n) in total.iter_mut().zip(counts) {
                    *t += n;
                }
            }
            LoopSink::Tally(n) => {
                // Evaluated for its errors only.
                if let Some(p) = projection
                    && !passed.is_empty()
                {
                    ve.eval(p, &batch, &passed)?;
                }
                **n += counts[0];
            }
            LoopSink::Collect(acc) => match projection {
                None if counts[0] == len => acc.extend_from_slice(chunk),
                None => acc.extend(passed.iter().map(|&i| chunk[i].clone())),
                Some(p) => {
                    if !passed.is_empty() {
                        acc.extend(ve.eval_values(p, &batch, &passed)?);
                    }
                }
            },
        }
        Ok(())
    }

    // -------------------------------------------------------------------
    // Companion methods
    // -------------------------------------------------------------------

    /// Evaluate a list-valued expression into an optional [`RowIter`] — the
    /// row-expanding shape consumed by `UNWIND` (via the batched emitter) and
    /// the list-comprehension decomposition. `range(..)` and list literals get
    /// dedicated lazy/inline shapes so neither materializes an intermediate
    /// `Value::List`:
    ///
    /// - an empty `range(..)` / a `null` / a `null` scalar -> `None` (the row
    ///   produces no output rows),
    /// - a single non-null scalar -> [`RowIter::one`],
    /// - a list *literal* -> [`RowIter::spread`] (inline smallvec, no boxing),
    /// - a lazy `range(..)` or a materialized list value -> [`RowIter::many`].
    pub(crate) fn eval_iter_expr<R: RowView + ?Sized>(
        &self,
        node: &ExprNode<'_>,
        env: Option<&R>,
    ) -> Result<Option<RowIter<'a, Value>>, String> {
        match node.data() {
            ExprIR::FuncInvocation(func) if func.name == "range" => {
                let start = self.eval_node(&node.child(0), env, None)?;
                let end = self.eval_node(&node.child(1), env, None)?;
                let step = node
                    .get_child(2)
                    .map_or_else(|| Ok(Value::Int(1)), |c| self.eval_node(&c, env, None))?;
                func.validate_args_type(&[&start, &end, &step])?;
                let (Value::Int(start), Value::Int(end), Value::Int(step)) = (start, end, step)
                else {
                    unreachable!();
                };
                if step == 0 {
                    return Err(String::from(
                        "ArgumentError: step argument to range() can't be 0",
                    ));
                }
                if (start > end && step > 0) || (start < end && step < 0) {
                    return Ok(None);
                }
                let span = if end >= start {
                    (end as i128) - (start as i128)
                } else {
                    (start as i128) - (end as i128)
                };
                let abs_step = (step as i128).unsigned_abs();
                let length = (span.unsigned_abs() / abs_step)
                    .checked_add(1)
                    .ok_or_else(|| String::from("Range too large"))?;
                if length > u32::MAX as u128 {
                    return Err(String::from("Range too large"));
                }
                let iter = RangeIter {
                    current: start,
                    step,
                    // Bounded by `u32::MAX` above.
                    remaining: length as u64,
                };
                Ok(Some(RowIter::many(Box::new(iter))))
            }
            ExprIR::List => {
                // Fuse `UNWIND [a, b, c]`: evaluate the element expressions
                // directly into inline storage instead of building a
                // `Value::List(Arc<ThinVec>)` only to immediately unwrap and
                // iterate it. This avoids the per-row `Arc` + `ThinVec`
                // allocation for the list literal.
                let mut values: SmallVec<[Value; 4]> = SmallVec::with_capacity(node.num_children());
                for child in node.children() {
                    values.push(self.eval_node(&child, env, None)?);
                }
                Ok(Some(RowIter::spread(values.into_iter())))
            }
            _ => {
                let res = self.eval_node(node, env, None)?;
                Ok(match res {
                    Value::List(arr) => Some(RowIter::many(Box::new(
                        Arc::unwrap_or_clone(arr).into_iter(),
                    ))),
                    Value::Null => None,
                    other => Some(RowIter::one(other)),
                })
            }
        }
    }

    /// Evaluate an [`ExprIR::CompiledRegex`] node: a regex function whose
    /// constant pattern was compiled at bind time (see
    /// `rewrite_compiled_regex` in the binder). Children are the remaining
    /// runtime arguments: `[text]` or `[text, replacement]` for `Replace`.
    /// Argument validation mirrors `validate_args_type`, which the generic
    /// `FuncInvocation` path runs before invoking the closure.
    fn eval_compiled_regex<R: RowView + ?Sized>(
        &self,
        rf: &RegexFn,
        node: &ExprNode<'_>,
        env: Option<&R>,
        agg_group_key: Option<u64>,
    ) -> Result<Value, String> {
        fn check_string_or_null(v: &Value) -> Result<(), String> {
            if let Some((actual, expected)) =
                v.value_of_type(&Type::union([Type::String, Type::Null]))
            {
                return Err(format!(
                    "Type mismatch: expected {expected} but was {actual}"
                ));
            }
            Ok(())
        }

        let text = self.eval_node(&node.child(0), env, agg_group_key)?;
        check_string_or_null(&text)?;
        match rf.kind {
            RegexFnKind::Matches => match text {
                Value::String(s) => Ok(Value::Bool(rf.regex.is_match(s.as_str()))),
                _ => Ok(Value::Null),
            },
            RegexFnKind::MatchList => match text {
                Value::String(s) => Ok(regex_captures_list(&rf.regex, s.as_str())),
                _ => Ok(Value::List(Arc::new(thin_vec![]))),
            },
            RegexFnKind::Replace => {
                let replacement = if node.num_children() > 1 {
                    let r = self.eval_node(&node.child(1), env, agg_group_key)?;
                    check_string_or_null(&r)?;
                    Some(r)
                } else {
                    None
                };
                let Value::String(text) = text else {
                    return Ok(Value::Null);
                };
                match replacement {
                    None => Ok(Value::String(ArcStr::from(
                        rf.regex.replace_all(text.as_str(), "").into_owned(),
                    ))),
                    Some(Value::Null) => Ok(Value::Null),
                    Some(Value::String(repl)) => Ok(Value::String(ArcStr::from(
                        rf.regex
                            .replace_all(text.as_str(), NoExpand(repl.as_str()))
                            .into_owned(),
                    ))),
                    Some(_) => unreachable!(),
                }
            }
        }
    }

    /// Evaluate a `shortestPath()` or `allShortestPaths()` expression.
    ///
    /// Children: [source_var_expr, dest_var_expr]
    /// Returns a `Path` value (alternating nodes and edges) or `Null`.
    #[allow(clippy::too_many_arguments)]
    fn eval_shortest_path<R: RowView + ?Sized>(
        &self,
        node: &ExprNode<'_>,
        env: Option<&R>,
        agg_group_key: Option<u64>,
        rel_types: &[ArcStr],
        min_hops: u32,
        max_hops: Option<u32>,
        directed: bool,
    ) -> Result<Value, String> {
        let src_val = self.eval_node(&node.child(0), env, agg_group_key)?;
        let dst_val = self.eval_node(&node.child(1), env, agg_group_key)?;

        let src_id = match &src_val {
            Value::Node(id) => *id,
            Value::Null => return Ok(Value::Null),
            _ => return Err("A shortestPath requires bound nodes".into()),
        };
        let dst_id = match &dst_val {
            Value::Node(id) => *id,
            Value::Null => return Ok(Value::Null),
            _ => return Err("A shortestPath requires bound nodes".into()),
        };

        let rt = self.rt()?;
        let g = rt.graph();

        // min_hops == 0: if src == dest, return single-node path
        if min_hops == 0 && src_id == dst_id {
            let path: ThinVec<Value> = thin_vec![Value::Node(src_id)];
            return Ok(Value::Path(Arc::new(path)));
        }

        // Fetch neighbours lazily, one matrix row at a time, scanning the
        // versioned adjacency / relationship matrices directly. This avoids
        // materializing a merged adjacency matrix per call (a full duplicate
        // of the base matrix) and keeps the per-query cost proportional to
        // the edges actually traversed by the search. For undirected
        // traversal the backward (transposed) tensor matrices supply incoming
        // neighbours; duplicates are removed in NeighborIter.
        let max_level = max_hops.map_or(u64::MAX, |m| m as u64);
        let node_cap = g.node_cap();

        // Single shortest path via bidirectional BFS. The backward side
        // follows incoming edges for directed traversal; for undirected
        // traversal neighbours are symmetric so both sides use the same
        // (separately-stateful) iterator construction.
        let mut fwd_nbrs = NeighborIter::new(&g, rel_types, directed);
        let mut bwd_nbrs = if directed {
            NeighborIter::new_reversed(&g, rel_types)
        } else {
            NeighborIter::new(&g, rel_types, false)
        };
        self.bfs_shortest_path(
            rt,
            &g,
            &mut fwd_nbrs,
            &mut bwd_nbrs,
            src_id,
            dst_id,
            max_level,
            node_cap,
            rel_types,
            min_hops,
            directed,
        )
    }

    /// Bidirectional BFS to find a single shortest path between two nodes.
    ///
    /// Expands the smaller frontier one full level at a time, alternating
    /// between a forward search from `src` (outgoing edges) and a backward
    /// search from `dst` (incoming edges; symmetric neighbours when
    /// undirected). This bounds the explored set by roughly
    /// `O(b^(d/2))` instead of `O(b^d)`, and lets no-path queries terminate
    /// as soon as the smaller side's reachable set is exhausted — the
    /// pathological cases where a unidirectional scalar BFS had to visit the
    /// entire graph.
    ///
    /// Correctness of the level-synchronised stop rule: after completing
    /// levels `(df, db)` with no meeting node, any path must be longer than
    /// `df + db` (a shortest path of length `D <= df + db` would have a node
    /// visited by both sides, detected when the second side discovered it).
    /// Hence after the first level whose expansion produces meeting
    /// candidates, the minimum candidate total equals the true shortest
    /// distance.
    #[allow(clippy::too_many_arguments)]
    fn bfs_shortest_path(
        &self,
        rt: &Runtime<'_>,
        g: &crate::graph::graph::Graph,
        fwd_nbrs: &mut NeighborIter,
        bwd_nbrs: &mut NeighborIter,
        src_id: crate::graph::graph::NodeId,
        dst_id: crate::graph::graph::NodeId,
        max_level: u64,
        _node_cap: u64,
        rel_types: &[ArcStr],
        min_hops: u32,
        directed: bool,
    ) -> Result<Value, String> {
        use crate::graph::graph::{NodeId, RelationshipId};

        let src = u64::from(src_id);
        let dst = u64::from(dst_id);

        // src == dst with min_hops > 0 (the zero-hop case is handled by the
        // caller): return the shortest cycle back to the same node, as
        // allShortestPaths already does, instead of Null.
        if src == dst {
            return Self::bfs_shortest_cycle(
                rt, g, src_id, max_level, rel_types, min_hops, directed,
            );
        }

        // (parent, depth) per visited node, keyed only by visited nodes
        // (SEC-3: bounded by visited count, not node_cap).
        let mut f_map: rustc_hash::FxHashMap<u64, (u64, u64)> = rustc_hash::FxHashMap::default();
        let mut b_map: rustc_hash::FxHashMap<u64, (u64, u64)> = rustc_hash::FxHashMap::default();
        f_map.insert(src, (src, 0));
        b_map.insert(dst, (dst, 0));

        let mut f_front: Vec<u64> = vec![src];
        let mut b_front: Vec<u64> = vec![dst];
        let mut next: Vec<u64> = Vec::new();
        let mut iters: u64 = 0;
        let mut df: u64 = 0; // completed forward depth
        let mut db: u64 = 0; // completed backward depth

        // Best meeting found in the level being expanded:
        // (other side's depth, meeting node).
        let mut meet: Option<(u64, u64)> = None;

        while meet.is_none() {
            // One timeout check per level: a large reachable component
            // must not hold the worker past the query deadline.
            rt.check_timeout()?;
            if f_front.is_empty() || b_front.is_empty() || df + db >= max_level {
                return Ok(Value::Null);
            }
            let expand_fwd = f_front.len() <= b_front.len();
            let (front, own, other, nbrs) = if expand_fwd {
                (&f_front, &mut f_map, &b_map, &mut *fwd_nbrs)
            } else {
                (&b_front, &mut b_map, &f_map, &mut *bwd_nbrs)
            };
            let depth = if expand_fwd { df } else { db } + 1;
            next.clear();
            for &cur in front {
                for &nb in nbrs.neighbors(rt, cur)? {
                    // Polled per relationship, not per level: one node with
                    // millions of relationships must not run unchecked.
                    iters += 1;
                    if iters.is_multiple_of(SHORTEST_PATH_CHECK_INTERVAL) {
                        rt.check_timeout()?;
                        rt.check_mem_capacity()?;
                    }
                    // Not using the Entry API: the common case is an
                    // already-visited neighbour, which Entry would allocate
                    // a hash slot probe closure for; contains+insert reads
                    // cleaner with the meet check in between.
                    #[allow(clippy::map_entry)]
                    if !own.contains_key(&nb) {
                        own.insert(nb, (cur, depth));
                        if let Some(&(_, od)) = other.get(&nb) {
                            if meet.is_none_or(|(best_od, _)| od < best_od) {
                                meet = Some((od, nb));
                            }
                        } else {
                            next.push(nb);
                        }
                    }
                }
            }
            std::mem::swap(
                if expand_fwd {
                    &mut f_front
                } else {
                    &mut b_front
                },
                &mut next,
            );
            if expand_fwd {
                df = depth;
            } else {
                db = depth;
            }
        }

        let (_, meet_node) = meet.expect("loop exits only with a meet");

        // Reconstruct: src -> meet via forward parents, then meet -> dst via
        // backward parents (each backward parent is one step closer to dst).
        let mut path_nodes: Vec<u64> = vec![meet_node];
        let mut cur = meet_node;
        while cur != src {
            cur = f_map.get(&cur).expect("BFS parent chain broken").0;
            path_nodes.push(cur);
        }
        path_nodes.reverse();
        cur = meet_node;
        while cur != dst {
            cur = b_map.get(&cur).expect("BFS parent chain broken").0;
            path_nodes.push(cur);
        }

        // Enforce min_hops: path must have at least min_hops edges
        if (path_nodes.len() - 1) < min_hops as usize {
            return Ok(Value::Null);
        }

        // Build alternating node/relationship path
        let mut path: ThinVec<Value> = ThinVec::with_capacity(path_nodes.len() * 2 - 1);
        path.push(Value::Node(NodeId::from(path_nodes[0])));
        for i in 0..path_nodes.len() - 1 {
            let from = NodeId::from(path_nodes[i]);
            let to = NodeId::from(path_nodes[i + 1]);
            // Find the relationship between consecutive path nodes
            let rel_id: Option<RelationshipId> = g
                .get_src_dest_relationships(from, to, rel_types)
                .next()
                .or_else(|| g.get_src_dest_relationships(to, from, rel_types).next());
            if let Some(rid) = rel_id {
                path.push(Value::Relationship(rid));
            }
            path.push(Value::Node(to));
        }

        Ok(Value::Path(Arc::new(path)))
    }

    /// Shortest cycle through `src_id` for a same-node `shortestPath()`.
    ///
    /// Directed: level BFS following outgoing edges; the first edge back to
    /// `src` closes a shortest directed cycle.
    ///
    /// Undirected: BFS tree from `src`, labelling each node by the first
    /// edge of its tree path. A non-tree edge joining nodes with different
    /// labels (or `src` itself) closes a cycle through `src` whose two
    /// tree paths are edge-disjoint except at `src`. This rejects reusing
    /// a single undirected edge as a two-hop cycle (the tree edge back to
    /// the parent is never a candidate), while parallel edges and longer
    /// cycles such as a triangle are found. Edge ids are carried through
    /// reconstruction so parallel relationships stay distinct.
    fn bfs_shortest_cycle(
        rt: &Runtime<'_>,
        g: &crate::graph::graph::Graph,
        src_id: crate::graph::graph::NodeId,
        max_level: u64,
        rel_types: &[ArcStr],
        min_hops: u32,
        directed: bool,
    ) -> Result<Value, String> {
        use crate::graph::graph::{EdgeDirection, NodeId, RelationshipId};

        let src = u64::from(src_id);
        let min_level = u64::from(min_hops);
        // node -> (parent, edge from parent, depth, first edge from src)
        let mut parent: rustc_hash::FxHashMap<
            u64,
            (u64, Option<RelationshipId>, u64, Option<RelationshipId>),
        > = rustc_hash::FxHashMap::default();
        parent.insert(src, (src, None, 0, None));
        let mut front: Vec<u64> = vec![src];
        let mut depth: u64 = 0;
        // Undirected best cycle: (length, from, to, closing edge).
        let mut best: Option<(u64, u64, u64, RelationshipId)> = None;
        let mut iters: u64 = 0;

        let build_path = |parent: &rustc_hash::FxHashMap<
            u64,
            (u64, Option<RelationshipId>, u64, Option<RelationshipId>),
        >,
                          from: u64,
                          to: u64,
                          closing: RelationshipId|
         -> Value {
            // src -> ... -> from, then `closing` to `to`, then to -> ... -> src.
            let mut left_nodes: Vec<u64> = vec![from];
            let mut left_edges: Vec<RelationshipId> = Vec::new();
            let mut cur = from;
            while cur != src {
                let &(par, edge, _, _) = parent.get(&cur).expect("BFS parent chain broken");
                left_edges.push(edge.expect("non-root BFS node has a parent edge"));
                cur = par;
                left_nodes.push(cur);
            }
            left_nodes.reverse();
            left_edges.reverse();
            let mut right_nodes: Vec<u64> = Vec::new();
            let mut right_edges: Vec<RelationshipId> = Vec::new();
            cur = to;
            while cur != src {
                right_nodes.push(cur);
                let &(par, edge, _, _) = parent.get(&cur).expect("BFS parent chain broken");
                right_edges.push(edge.expect("non-root BFS node has a parent edge"));
                cur = par;
            }
            right_nodes.push(src);
            let mut path: ThinVec<Value> =
                ThinVec::with_capacity((left_nodes.len() + right_nodes.len()) * 2);
            path.push(Value::Node(NodeId::from(left_nodes[0])));
            for (i, &edge) in left_edges.iter().enumerate() {
                path.push(Value::Relationship(edge));
                path.push(Value::Node(NodeId::from(left_nodes[i + 1])));
            }
            path.push(Value::Relationship(closing));
            for (i, &node) in right_nodes.iter().enumerate() {
                path.push(Value::Node(NodeId::from(node)));
                if i < right_edges.len() {
                    path.push(Value::Relationship(right_edges[i]));
                }
            }
            Value::Path(Arc::new(path))
        };

        while !front.is_empty() && depth < max_level {
            // One timeout check per level, as in the bidirectional search.
            rt.check_timeout()?;
            if let Some((best_len, _, _, _)) = best
                && 2 * depth + 1 >= best_len
            {
                break;
            }
            let mut next: Vec<u64> = Vec::new();
            for &cur in &front {
                let cur_node = NodeId::from(cur);
                let (_, cur_parent_edge, _, cur_first) = *parent.get(&cur).expect("frontier node");
                let direction = if directed {
                    EdgeDirection::Outgoing
                } else {
                    EdgeDirection::Both
                };
                for (edge_src, edge_dst, edge_id) in
                    g.get_node_relationships_by_type(cur_node, rel_types, direction)
                {
                    // Polled per relationship, not per level: one node with
                    // millions of relationships must not run unchecked.
                    iters += 1;
                    if iters.is_multiple_of(SHORTEST_PATH_CHECK_INTERVAL) {
                        rt.check_timeout()?;
                        rt.check_mem_capacity()?;
                    }
                    let nb = if directed {
                        if edge_src != cur_node {
                            continue;
                        }
                        u64::from(edge_dst)
                    } else if edge_src == cur_node {
                        u64::from(edge_dst)
                    } else {
                        u64::from(edge_src)
                    };
                    if directed {
                        if nb == src {
                            if depth + 1 >= min_level {
                                return Ok(build_path(&parent, cur, src, edge_id));
                            }
                            continue;
                        }
                        if !parent.contains_key(&nb) && depth + 1 < max_level {
                            parent.insert(nb, (cur, Some(edge_id), depth + 1, None));
                            next.push(nb);
                        }
                        continue;
                    }
                    // Undirected.
                    if Some(edge_id) == cur_parent_edge {
                        continue;
                    }
                    if let Some(&(_, nb_parent_edge, nb_depth, nb_first)) = parent.get(&nb) {
                        if Some(edge_id) == nb_parent_edge {
                            continue;
                        }
                        // Different first edges: the two tree paths meet
                        // only at src. `cur == src` (first edge None) also
                        // qualifies, e.g. a parallel edge or a self-loop.
                        if cur == src || cur_first != nb_first {
                            let len = depth + nb_depth + 1;
                            if len >= min_level
                                && len <= max_level
                                && best.is_none_or(|(best_len, _, _, _)| len < best_len)
                            {
                                best = Some((len, cur, nb, edge_id));
                            }
                        }
                    } else if depth + 1 < max_level {
                        let first = if cur == src { Some(edge_id) } else { cur_first };
                        parent.insert(nb, (cur, Some(edge_id), depth + 1, first));
                        next.push(nb);
                    }
                }
            }
            front = next;
            depth += 1;
        }

        Ok(best.map_or(Value::Null, |(_, from, to, closing)| {
            build_path(&parent, from, to, closing)
        }))
    }

    pub(crate) fn eval_map_projection<R: RowView + ?Sized>(
        &self,
        node: &ExprNode<'_>,
        env: Option<&R>,
        agg_group_key: Option<u64>,
    ) -> Result<Value, String> {
        let rt = self.rt()?;
        let base = self.eval_node(&node.child(0), env, agg_group_key)?;

        if matches!(base, Value::Null) {
            return Ok(Value::Null);
        }

        if !matches!(
            &base,
            Value::Node(_) | Value::Relationship(_) | Value::Map(_)
        ) {
            return Err("Encountered unhandled type evaluating map projection".to_string());
        }

        let mut result = OrderMap::default();

        for i in 1..node.num_children() {
            let item = node.child(i);
            match item.data() {
                ExprIR::MapProjection => match &base {
                    Value::Node(id) => {
                        for (k, v) in rt.get_node_attrs(*id) {
                            result.insert(k, v);
                        }
                    }
                    Value::Relationship(rel) => {
                        for (k, v) in rt.get_relationship_attrs(*rel) {
                            result.insert(k, v);
                        }
                    }
                    Value::Map(map) => {
                        for (k, v) in map.iter() {
                            result.insert(k.clone(), v.clone());
                        }
                    }
                    _ => {
                        return Err(
                            "Encountered unhandled type evaluating map projection".to_string()
                        );
                    }
                },
                ExprIR::Property(prop_name) => {
                    let value = match &base {
                        Value::Node(id) => {
                            rt.get_node_attribute(*id, prop_name).unwrap_or(Value::Null)
                        }
                        Value::Relationship(rel) => rt
                            .get_relationship_attribute(*rel, prop_name)
                            .unwrap_or(Value::Null),
                        Value::Map(map) => map.get(prop_name).cloned().unwrap_or(Value::Null),
                        _ => {
                            return Err(
                                "Encountered unhandled type evaluating map projection".to_string()
                            );
                        }
                    };
                    result.insert(prop_name.clone(), value);
                }
                ExprIR::Constant(Value::String(_)) => {
                    let key = if let ExprIR::Constant(Value::String(k)) = item.data() {
                        k.clone()
                    } else {
                        unreachable!();
                    };
                    let value = self.eval_node(&item.child(0), env, agg_group_key)?;
                    result.insert(key, value);
                }
                _ => {
                    return Err("Encountered unhandled type evaluating map projection".to_string());
                }
            }
        }

        check_nesting(result.values())?;
        Ok(Value::Map(Arc::new(result)))
    }
}

// ---------------------------------------------------------------------------
// Pure helper functions (no Runtime dependency)
// ---------------------------------------------------------------------------

pub(crate) const fn eval_quantifier(
    quantifier_type: &QuantifierType,
    true_count: usize,
    false_count: usize,
    null_count: usize,
) -> Value {
    match quantifier_type {
        QuantifierType::All => {
            if false_count > 0 {
                Value::Bool(false)
            } else if null_count > 0 {
                Value::Null
            } else {
                Value::Bool(true)
            }
        }
        QuantifierType::Any => {
            if true_count > 0 {
                Value::Bool(true)
            } else if null_count > 0 {
                Value::Null
            } else {
                Value::Bool(false)
            }
        }
        QuantifierType::None => {
            if true_count > 0 {
                Value::Bool(false)
            } else if null_count > 0 {
                Value::Null
            } else {
                Value::Bool(true)
            }
        }
        QuantifierType::Single => {
            if true_count == 1 && null_count == 0 {
                Value::Bool(true)
            } else if true_count > 1 {
                Value::Bool(false)
            } else if null_count > 0 {
                Value::Null
            } else {
                Value::Bool(false)
            }
        }
    }
}

// the semantic of Eq [1, 2, 3] is: 1 EQ 2 AND 2 EQ 3
pub(crate) fn all_equals<I>(mut iter: I) -> Result<Value, String>
where
    I: Iterator<Item = Result<Value, String>>,
{
    if let Some(first) = iter.next() {
        let prev = first?;
        for next in iter {
            let next = next?;
            match prev.compare_value(&next) {
                (_, DisjointOrNull::ComparedNull) => return Ok(Value::Null),
                (_, DisjointOrNull::NaN | DisjointOrNull::Disjoint) => {
                    return Ok(Value::Bool(false));
                }
                (Ordering::Equal, _) => {}
                _ => return Ok(Value::Bool(false)),
            }
        }
        Ok(Value::Bool(true))
    } else {
        Err(String::from("Eq operator requires at least two arguments"))
    }
}

pub(crate) fn all_not_equals<I>(mut iter: I) -> Result<Value, String>
where
    I: Iterator<Item = Result<Value, String>>,
{
    if let Some(first) = iter.next() {
        let prev = first?;
        for next in iter {
            let next = next?;
            // As C's `AR_NE`: null makes it null, and disjoint types or NaN
            // are unequal even when the ordering half reads `Equal` (a map
            // stops at its first disjoint value: `{a:1} <> {a:'x'}`).
            match prev.compare_value(&next) {
                (_, DisjointOrNull::ComparedNull) => return Ok(Value::Null),
                (_, DisjointOrNull::NaN | DisjointOrNull::Disjoint)
                | (Ordering::Less | Ordering::Greater, _) => {}
                (Ordering::Equal, DisjointOrNull::None) => return Ok(Value::Bool(false)),
            }
        }
        Ok(Value::Bool(true))
    } else {
        Err(String::from("Eq operator requires at least two arguments"))
    }
}

/// Shortest list worth hashing: below this the linear scan is as cheap as the
/// set build and lookup.
const IN_SET_MIN_LEN: usize = 16;

/// A hashed view of a row-invariant `IN` list, so `x IN $list` costs one
/// lookup per row instead of a scan of the whole list.
///
/// Only a list whose non-null members are all strings, or all integers, gets
/// one. Cypher equality across other types (`1 = 1.0`, `NaN`, nested lists
/// holding `NULL`) is not plain hash equality, so those lists, and a probe of
/// another type, keep the linear scan that defines the semantics.
pub enum InSet {
    Strings(rustc_hash::FxHashSet<ArcStr>, bool),
    Ints(rustc_hash::FxHashSet<i64>, bool),
}

impl InSet {
    fn build(list: &[Value]) -> Option<Self> {
        let has_null = list.iter().any(|v| matches!(v, Value::Null));
        if list
            .iter()
            .all(|v| matches!(v, Value::String(_) | Value::Null))
        {
            Some(Self::Strings(
                list.iter()
                    .filter_map(|v| match v {
                        Value::String(s) => Some(s.clone()),
                        _ => None,
                    })
                    .collect(),
                has_null,
            ))
        } else if list
            .iter()
            .all(|v| matches!(v, Value::Int(_) | Value::Null))
        {
            Some(Self::Ints(
                list.iter()
                    .filter_map(|v| match v {
                        Value::Int(i) => Some(*i),
                        _ => None,
                    })
                    .collect(),
                has_null,
            ))
        } else {
            None
        }
    }

    /// `x IN list` when `value` has the set's type; `None` leaves it to the scan.
    fn contains(
        &self,
        value: &Value,
    ) -> Option<Value> {
        let (found, has_null) = match (self, value) {
            (Self::Strings(set, n), Value::String(s)) => (set.contains(s), *n),
            (Self::Ints(set, n), Value::Int(i)) => (set.contains(i), *n),
            _ => return None,
        };
        Some(if found {
            Value::Bool(true)
        } else if has_null {
            Value::Null
        } else {
            Value::Bool(false)
        })
    }
}

impl ExprEval<'_> {
    /// `value IN list`, hashing the list when it is the same for every row (a
    /// parameter or a constant) and long enough to pay for it.
    fn in_list(
        &self,
        list_node: &ExprNode<'_>,
        list: &Value,
        value: Value,
    ) -> Result<Value, String> {
        if let Value::List(l) = list
            && l.len() >= IN_SET_MIN_LEN
            && matches!(list_node.data(), ExprIR::Parameter(_) | ExprIR::Constant(_))
            && let Ok(rt) = self.rt()
        {
            // The list stays alive for the query (the parameter map or the plan
            // holds it), so its address names it for the query's duration.
            let key = Arc::as_ptr(l) as usize;
            let set = rt
                .in_sets
                .borrow_mut()
                .entry(key)
                .or_insert_with(|| InSet::build(l).map(std::rc::Rc::new))
                .clone();
            if let Some(found) = set.as_ref().and_then(|s| s.contains(&value)) {
                return Ok(found);
            }
        }
        list_contains(list, value)
    }
}

pub(crate) fn list_contains(
    list: &Value,
    value: Value,
) -> Result<Value, String> {
    match list {
        Value::List(l) => Ok(Contains::contains(l.as_ref(), value)),
        Value::Null => Ok(Value::Null),
        _ => Err(format!(
            "Type mismatch: expected List or Null but was {}",
            list.name()
        )),
    }
}

pub(crate) fn get_elements(
    arr: &Value,
    start: &Value,
    end: &Value,
) -> Result<Value, String> {
    match (arr, start, end) {
        (Value::List(values), Value::Int(start), Value::Int(end)) => {
            let mut start = *start;
            let mut end = *end;
            if start < 0 {
                start = (values.len() as i64 + start).max(0);
            }
            if end < 0 {
                end = (values.len() as i64 + end).max(0);
            } else {
                end = end.min(values.len() as i64);
            }
            if start > end {
                return Ok(Value::List(Arc::new(thin_vec![])));
            }
            Ok(Value::List(Arc::new(
                values[start as usize..end as usize]
                    .iter()
                    .cloned()
                    .collect::<ThinVec<_>>(),
            )))
        }
        (Value::Null, _, _) | (_, Value::Null, _) | (_, _, Value::Null) => Ok(Value::Null),
        _ => Err(String::from("Invalid array range parameters.")),
    }
}

#[inline]
pub(crate) const fn logical_xor(
    a: bool,
    b: bool,
) -> bool {
    (a && !b) || (!a && b)
}

pub fn evaluate_param(expr: &DynNode<ExprIR<ArcStr>>) -> Result<Value, String> {
    match expr.data() {
        ExprIR::Constant(v) => Ok(v.clone()),
        ExprIR::List => Ok(Value::List(Arc::new(
            expr.children()
                .map(|c| evaluate_param(&c))
                .collect::<Result<ThinVec<_>, _>>()?,
        ))),
        ExprIR::Map => Ok(Value::Map(Arc::new(
            expr.children()
                .map(|ir| match ir.data() {
                    ExprIR::Constant(Value::String(key)) => {
                        Ok::<_, String>((key.clone(), evaluate_param(&ir.child(0))?))
                    }
                    _ => Err("Map parameter key must be a string".into()),
                })
                .collect::<Result<OrderMap<_, _>, _>>()?,
        ))),
        ExprIR::Negate => {
            let v = evaluate_param(&expr.child(0))?;
            match v {
                Value::Int(i) => Ok(Value::Int(i.checked_neg().ok_or_else(|| {
                    String::from("ArgumentError: integer overflow in unary minus")
                })?)),
                Value::Float(f) => Ok(Value::Float(-f)),
                _ => Ok(Value::Null),
            }
        }
        _ => Err(String::from("Invalid parameter expression.")),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn collect_range(
        current: i64,
        step: i64,
        remaining: u64,
    ) -> Vec<i64> {
        RangeIter {
            current,
            step,
            remaining,
        }
        .map(|v| match v {
            Value::Int(i) => i,
            v => panic!("expected Int, got {v:?}"),
        })
        .collect()
    }

    #[test]
    fn range_iter_stops_at_i64_bounds() {
        assert_eq!(collect_range(i64::MAX - 1, 1, 2), [i64::MAX - 1, i64::MAX]);
        assert_eq!(collect_range(i64::MIN + 1, -1, 2), [i64::MIN + 1, i64::MIN]);
        assert_eq!(collect_range(0, i64::MIN, 1), [0]);
        assert_eq!(collect_range(-1, i64::MAX, 2), [-1, i64::MAX - 1]);
    }
}
