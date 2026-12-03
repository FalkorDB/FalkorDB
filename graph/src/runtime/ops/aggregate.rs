//! Batch-mode aggregate operator — groups input rows and computes aggregate
//! functions.
//!
//! This is a *blocking* operator: it consumes all batches from the child on
//! the first `next()` call, groups rows by key expressions, runs
//! aggregation functions, and then yields one result row per group in batches.
//!
//! ```text
//!  Input rows (streamed from child)
//!       │
//!       ▼
//!  ┌─────────────────────────────────────┐
//!  │  Group by key exprs (hash map)      │
//!  │  key -> (key_env, accumulator_env)  │
//!  └──────────────────┬──────────────────┘
//!                     │  for each group:
//!                     │    finalize accumulators
//!                     ▼
//!            output one row per group
//! ```
//!
//! Key and aggregation-input expressions are evaluated in bulk: a variable
//! passthrough or `entity.property` is a single bulk attribute read, and any
//! other input tree (`sum(n.age * 3)`) goes through
//! [`VectorEval`](crate::runtime::vector_expr::VectorEval), which evaluates it
//! column at a time. This includes single-argument `DISTINCT` aggregations
//! (e.g. `count(DISTINCT n.id)`): the property column is still extracted in
//! bulk and per-group deduplication is applied during accumulation. Inputs
//! containing a nested aggregate, and multi-argument aggregations, still fall
//! back to per-row evaluation.

use crate::parser::ast::{ExprIR, QueryExpr, Variable};
use crate::planner::IR;
use crate::runtime::eval::ExprEval;
use crate::runtime::{
    batch::{BATCH_SIZE, Batch, BatchBuilder, BatchOp, BatchRow},
    functions::{FnType, GraphFn, Type},
    row::{Row, RowView},
    runtime::Runtime,
    value::{Value, ValuesDeduper},
    vector_expr::VectorEval,
};
use ahash::RandomState;
use arcstr::ArcStr;
use orx_tree::{Dfs, Dyn, DynNode, DynTree, NodeIdx, NodeRef};
use smallvec::SmallVec;
use std::cmp::Ordering;
use std::collections::HashMap;
use std::collections::hash_map::Entry;
use std::hash::{Hash, Hasher};
use std::sync::Arc;
use thin_vec::ThinVec;

/// Group-by accumulator map, keyed by the composite [`GroupKey`].
///
/// Uses ahash's seeded [`RandomState`] rather than a fixed/unseeded hasher:
/// the grouping keys are client-controlled, so an unseeded hasher (e.g.
/// FxHash) would let a caller craft keys that all collide, degrading grouping
/// to O(n^2) (algorithmic-complexity DoS). This mirrors the seeded hasher the
/// value-hash-join operator uses for the same reason, while staying far faster
/// than the std default SipHash.
///
/// The value is `(key row, accumulators, group id)`. The id is the group's
/// insertion index, unique within one map: it keys the group's DISTINCT state
/// in `Runtime::value_dedupers`, so two groups never share a seen-set (a hash
/// of the key row would merge colliding groups).
type GroupMap = HashMap<GroupKey, (Row, Row, u64), RandomState>;

// ---------------------------------------------------------------------------
// GroupKey — collision-free composite grouping key
// ---------------------------------------------------------------------------

/// Backing store for a [`GroupKey`]'s values.
///
/// The key is rebuilt for *every input row* so it can be looked up in
/// [`GroupMap`], but it is only retained for the first row of each group. With a
/// `Vec` that was one malloc/free pair per row whose result was thrown away as
/// soon as the group turned out to already exist: grouping 10k rows into 100
/// groups paid 10k allocations to keep 100.
///
/// One inline slot, not two. Every extra slot widens the key unconditionally
/// (`Value` is 16 bytes, so `SmallVec` measures 32 bytes at one slot and 48 at
/// two, against `Vec`'s 24), and that width is carried by every group of every
/// shape — including the empty key that *keyless* aggregation holds, which is
/// the most common shape of all. One slot covers single-key grouping, which is
/// where the allocations actually were; wider keys stay correct and merely keep
/// allocating, spilling to the heap past the inline capacity exactly as the
/// `Vec` always did.
type GroupKeyVec = SmallVec<[Value; 1]>;

/// A composite grouping key — a vector of evaluated key values.
///
/// Uses `Value::hash` for bucket placement and [`Value::sort_cmp`] equality for
/// collision resolution, eliminating the silent-merge bug of raw `u64` hash
/// keys. Grouping needs an equivalence, which `Value::eq` is not: NaN is not
/// equal to itself there, so every NaN key would open its own group (C puts
/// them in one).
struct GroupKey(GroupKeyVec);

impl PartialEq for GroupKey {
    fn eq(
        &self,
        other: &Self,
    ) -> bool {
        self.0.len() == other.0.len()
            && self
                .0
                .iter()
                .zip(other.0.iter())
                .all(|(a, b)| a.sort_cmp(b) == Ordering::Equal)
    }
}

impl Eq for GroupKey {}

impl Hash for GroupKey {
    fn hash<H: Hasher>(
        &self,
        state: &mut H,
    ) {
        for v in &self.0 {
            v.hash(state);
        }
    }
}

// ---------------------------------------------------------------------------
// Vectorizable expression analysis
// ---------------------------------------------------------------------------

/// How a key expression can be evaluated in bulk.
enum KeyExprKind {
    /// Simple variable passthrough: `GROUP BY n`
    Variable(Variable),
    /// Property access: `GROUP BY n.age`
    Property { var: Variable, attr: ArcStr },
    /// Any other key expression, `GROUP BY n.id % 5` included.
    ///
    /// The same treatment `AggInputKind::Computed` gives an aggregate's input,
    /// for the same reason: without it a single arithmetic key sent the *whole*
    /// operator down `consume_input_per_row`, so the aggregate inputs lost
    /// their bulk extraction too. Measured on `p.age` vs `p.age + 0` over
    /// 10,000 rows — same data, same groups — that cost 15.96 M instructions
    /// against 28.29 M.
    Computed(ComputedExpr),
}

/// An expression [`VectorEval`] evaluates as a column, and where to start.
///
/// The tree is carried whole because a node index means nothing without it, and
/// keys and aggregate inputs both need exactly this pair — they are the same
/// idea reached from two directions.
struct ComputedExpr {
    tree: QueryExpr<Variable>,
    idx: NodeIdx<Dyn<ExprIR<Variable>>>,
}

/// How an aggregation input expression can be evaluated in bulk.
enum AggInputKind {
    /// Simple variable: `sum(x)`
    Variable(Variable),
    /// Any other expression, `sum(n.age)` and `sum(i * 3)` alike.
    ///
    /// The column is built by [`VectorEval`], so the whole input tree is
    /// evaluated column at a time — a bare `n.age` is still one bulk attribute
    /// fetch — and the rest of the vectorized path (bulk key extraction, the
    /// columnar accumulate loop) is kept. Falling back to
    /// `consume_input_per_row` instead abandons those too and rebuilds a full
    /// owned `Row` per row.
    ///
    /// Property access had its own variant until #2555: it read the column
    /// through a hand-rolled node/relationship lookup that answered `null` for
    /// every other value, so `collect(row.t)` over map rows silently
    /// aggregated nothing. The variant is gone rather than fixed — one
    /// evaluator, nothing left to disagree with.
    Computed(ComputedExpr),
}

/// True if `node`'s subtree contains an aggregate call.
///
/// Such an input cannot be materialised as a column: the inner aggregate needs
/// the per-row path's group-aware evaluation, so those trees keep falling back.
fn subtree_has_aggregate(node: &DynNode<'_, ExprIR<Variable>>) -> bool {
    node.walk::<Dfs>()
        .any(|expr| matches!(expr, ExprIR::FuncInvocation(func) if func.is_aggregate()))
}

/// One implicit grouping key: an aggregate-free subtree of an aggregation item.
struct ImplicitKey {
    /// The aggregation item the subtree belongs to.
    item: usize,
    /// The subtree's root in that item's tree.
    idx: NodeIdx<Dyn<ExprIR<Variable>>>,
    /// The value evaluated when the group's first row is grouped is kept in
    /// the group under `slot`, and the item reads it from there, so a volatile
    /// subtree (`rand()`) reports the value it grouped by, not a fresh draw.
    slot: Variable,
    /// `Some(ok)` for a guarded subtree, one a `CASE`, `AND`, `OR`, map
    /// projection or loop body may skip: it must not be able to fail the
    /// query at grouping. An error groups as `null` and leaves `slot` unset,
    /// and `ok` records whether the value was evaluated. The item reads
    /// `CASE WHEN ok THEN slot ELSE <subtree> END`, so when the branch is
    /// taken after an error the subtree runs again from the group's first row
    /// (see [`ImplicitKeys::lazy_vars`]) and raises it.
    ok: Option<Variable>,
}

/// The implicit grouping keys of an aggregation and what finalizing them needs.
#[derive(Default)]
struct ImplicitKeys {
    keys: Vec<ImplicitKey>,
    /// The variables the guarded keys read. Each group keeps their values
    /// from its first row, under their (old-scope) ids, so a guarded key that
    /// failed at grouping can be evaluated again when the group is finalized.
    lazy_vars: Vec<Variable>,
    /// The aggregation items with each key replaced by a read of its slot;
    /// `None` when there are no keys.
    items: Option<Vec<(Variable, QueryExpr<Variable>)>>,
}

/// The highest variable id the tree reads or binds: a comprehension's,
/// quantifier's or `reduce`'s own variables take row slots while it is
/// evaluated, so a fresh slot must not reuse one either.
fn max_variable_id(node: &DynNode<'_, ExprIR<Variable>>) -> u32 {
    node.walk::<Dfs>()
        .flat_map(|expr| {
            let read = match expr {
                ExprIR::Variable(var) => Some(var),
                _ => None,
            };
            read.into_iter().chain(expr.loop_vars().0)
        })
        .map(|var| var.id)
        .max()
        .unwrap_or(0)
}

/// The variables `node` reads from the row, each once: those its own list
/// comprehensions, quantifiers and `reduce`s bind (`v` in `[v IN [1] | v]`)
/// are left out. The binder gives every loop variable a fresh id, read only
/// inside the node that binds it, so leaving out every id bound anywhere in
/// the subtree drops exactly those.
fn free_variables(node: &DynNode<'_, ExprIR<Variable>>) -> Vec<Variable> {
    let bound: Vec<&Variable> = node
        .walk::<Dfs>()
        .flat_map(|expr| expr.loop_vars().0)
        .collect();
    let mut read: Vec<Variable> = Vec::new();
    for expr in node.walk::<Dfs>() {
        if let ExprIR::Variable(var) = expr
            && !bound.contains(&var)
            && !read.contains(var)
        {
            read.push(var.clone());
        }
    }
    read
}

/// A copy of `tree` with each key's subtree replaced by a read of its slot
/// (see [`ImplicitKey::ok`] for a guarded key's).
///
/// Built in one pre-order pass that only pushes nodes: each node goes under
/// its parent's copy, a key's node is replaced by its read, and the nodes
/// inside a key have no parent copy, so they are left out.
fn replace_with_slots(
    tree: &DynTree<ExprIR<Variable>>,
    keys: &[&ImplicitKey],
) -> DynTree<ExprIR<Variable>> {
    // The root holds an aggregate, so it is never a key.
    let mut copy = DynTree::new(tree.root().data().clone());
    let mut copied = HashMap::from([(tree.root().idx(), copy.root().idx())]);
    for idx in tree.root().indices::<Dfs>().skip(1) {
        let node = tree.node(idx);
        let Some(&parent) = node.parent().and_then(|parent| copied.get(&parent.idx())) else {
            continue; // inside a key that was replaced
        };
        let mut parent = copy.node_mut(parent);
        match keys.iter().find(|key| key.idx == idx) {
            Some(key) => {
                parent.push_child_tree(slot_read(key, &node));
            }
            None => {
                copied.insert(idx, parent.push_child(node.data().clone()));
            }
        }
    }
    copy
}

/// What an item reads in place of `key`'s subtree `node`: its slot, or for a
/// guarded key `CASE WHEN ok THEN slot ELSE <subtree> END`.
fn slot_read(
    key: &ImplicitKey,
    node: &DynNode<'_, ExprIR<Variable>>,
) -> DynTree<ExprIR<Variable>> {
    let read = ExprIR::Variable(key.slot.clone());
    let Some(ok) = &key.ok else {
        return DynTree::new(read);
    };
    let mut arms = DynTree::new(ExprIR::List);
    arms.root_mut().push_child(ExprIR::Variable(ok.clone()));
    arms.root_mut().push_child(read);
    let mut case = DynTree::new(ExprIR::Case { has_subject: false });
    case.root_mut().push_child_tree(arms);
    case.root_mut()
        .push_child_tree(node.clone_as_tree::<Dyn<ExprIR<Variable>>>());
    case
}

/// Implicit grouping keys of the aggregation items.
///
/// In an item that mixes an aggregate with other terms (`x + sum(y)`,
/// `p.name + count(p)`), each maximal aggregate-free subtree that reads a
/// variable (`x`, `p.name`) is a grouping key too, as openCypher specifies:
/// the item is computed once per distinct value of those subtrees. The
/// aggregate arguments and accumulators are not included.
fn implicit_keys(
    keys: &[(Variable, QueryExpr<Variable>)],
    agg: &[(Variable, QueryExpr<Variable>)],
) -> ImplicitKeys {
    // `(item, subtree root, guarded)`, in depth-first order.
    let mut found = Vec::new();
    let mut lazy_vars: Vec<Variable> = Vec::new();
    for (item, (_, tree)) in agg.iter().enumerate() {
        // Every loop variable of the item. A subtree's free variables that
        // are among them are bound by an enclosing comprehension, quantifier
        // or `reduce` (see `free_variables`).
        let loop_vars: Vec<&Variable> = tree
            .root()
            .walk::<Dfs>()
            .flat_map(|expr| expr.loop_vars().0)
            .collect();
        // Depth-first, children pushed in reverse so they pop in order.
        let mut stack = vec![(tree.root(), false)];
        while let Some((node, guarded)) = stack.pop() {
            if subtree_has_aggregate(&node) {
                // An aggregate call's arguments are aggregated, not grouped by.
                if matches!(node.data(), ExprIR::FuncInvocation(func) if func.is_aggregate()) {
                    continue;
                }
            } else {
                let read = free_variables(&node);
                if read.is_empty() {
                    continue; // a constant: the same in every group
                }
                // A subtree reading a variable that an enclosing quantifier,
                // list comprehension or `reduce` binds (`ok` in
                // `all(ok IN collect(x) WHERE ok)`) has no value of its own in
                // the input row; only its other parts can be grouping terms.
                if !read.iter().any(|var| loop_vars.contains(&var)) {
                    found.push((item, node.idx(), guarded));
                    if guarded {
                        for var in read {
                            if !lazy_vars.contains(&var) {
                                lazy_vars.push(var);
                            }
                        }
                    }
                    continue;
                }
            }
            // Under a CASE any term may be skipped, the first condition
            // included when it is not the one that holds. AND / OR skip their
            // later operands, XOR its later ones after a null, a map
            // projection its entries when its base is null, and a
            // comprehension, quantifier or `reduce` body does not run on an
            // empty list, so those are guarded the same way.
            let guarded = guarded
                || matches!(
                    node.data(),
                    ExprIR::Case { .. }
                        | ExprIR::And
                        | ExprIR::Or
                        | ExprIR::Xor
                        | ExprIR::MapProjection
                        | ExprIR::Quantifier { .. }
                        | ExprIR::ListComprehension(_)
                        | ExprIR::Reduce(_)
                );
            // Nodes that only give the expression its shape are walked
            // through, so their parts, not they, can be keys: a map entry is a
            // key constant whose one child is the value, and a CASE's arms are
            // a list of its WHEN and THEN terms.
            let is_map = matches!(node.data(), ExprIR::Map | ExprIR::MapProjection);
            let arms = match node.data() {
                ExprIR::Case { has_subject } => Some(usize::from(*has_subject)),
                _ => None,
            };
            let mut parts = Vec::new();
            for (i, child) in node.children().enumerate() {
                if Some(i) == arms {
                    parts.extend(child.children());
                } else if is_map
                    && matches!(child.data(), ExprIR::Constant(Value::String(_)))
                    && child.num_children() == 1
                {
                    parts.push(child.child(0));
                } else {
                    parts.push(child);
                }
            }
            stack.extend(parts.into_iter().rev().map(|part| (part, guarded)));
        }
    }
    // Slots take ids above every id the aggregation reads, so a slot can never
    // be read as a variable of the old scope.
    let mut next_id = keys
        .iter()
        .chain(agg)
        .map(|(_, tree)| max_variable_id(&tree.root()))
        .max()
        .map_or(0, |id| id + 1);
    let mut fresh = || {
        let var = Variable {
            alias: None,
            id: next_id,
            scope_id: 0,
            ty: Type::Any,
        };
        next_id += 1;
        var
    };
    let keys = found
        .into_iter()
        .map(|(item, idx, guarded)| ImplicitKey {
            item,
            idx,
            slot: fresh(),
            ok: guarded.then(&mut fresh),
        })
        .collect::<Vec<_>>();
    let items = (!keys.is_empty()).then(|| {
        agg.iter()
            .enumerate()
            .map(|(item, (name, tree))| {
                let own: Vec<&ImplicitKey> = keys.iter().filter(|key| key.item == item).collect();
                if own.is_empty() {
                    (name.clone(), tree.clone())
                } else {
                    (name.clone(), Arc::new(replace_with_slots(tree, &own)))
                }
            })
            .collect()
    });
    ImplicitKeys {
        keys,
        lazy_vars,
        items,
    }
}

/// A single aggregation that can be evaluated via the vectorized path.
struct VectorizableAgg {
    /// The aggregation function (e.g., sum, count, min, max, collect).
    func: Arc<GraphFn>,
    /// How the aggregation input is computed.
    input: Option<AggInputKind>,
    /// The variable used as the accumulator slot in the acc Env.
    acc_var: Variable,
    /// `Some(distinct_node_idx)` when the aggregation argument is wrapped in
    /// `DISTINCT` (e.g. `count(DISTINCT n.id)`).  The node index keys the
    /// per-group dedup state in [`Runtime::value_dedupers`], matching the
    /// per-row evaluator so the two paths stay consistent within a query.
    distinct_idx: Option<NodeIdx<Dyn<ExprIR<Variable>>>>,
    /// Constant arguments after the first, for a multi-argument aggregation:
    /// the `0.5` of `percentileDisc(n.score, 0.5)`.
    ///
    /// Only constants qualify. A row-dependent second argument would have to be
    /// a column of its own, and no aggregation takes one — but more to the
    /// point, `percentileDisc(x, n.p)` is not a meaningful aggregate, so the
    /// per-row path stays the answer for it rather than a column nobody wants.
    extra_args: Vec<Value>,
}

impl VectorizableAgg {
    /// The argument list for one input value: `[value]`, or `[value, 0.5]` for
    /// a multi-argument aggregation, validated as the per-row path validates.
    ///
    /// `validate_args_domain` matters as much as the type check and used to be
    /// missing here: every aggregation on this path was single-argument and
    /// unconstrained until `percentileDisc` joined it, and its kernel indexes
    /// by the percentile — so an out-of-range constant crashed the server
    /// instead of raising.
    fn args_for(
        &self,
        value: Value,
    ) -> Result<ThinVec<Value>, String> {
        let mut inputs: ThinVec<Value> = ThinVec::with_capacity(1 + self.extra_args.len());
        inputs.push(value);
        inputs.extend(self.extra_args.iter().cloned());
        self.func.validate_args_type(&inputs)?;
        self.func.validate_args_domain(&inputs)?;
        Ok(inputs)
    }

    /// Fold `inputs` into the accumulator `prev`.
    ///
    /// Prefers `batch_agg`, for the reason `run_agg_expr` states: it takes the
    /// accumulator as an owned `Value`, so `collect` and the percentiles get a
    /// unique `Arc` and extend their list in place. Pushing `prev` into the
    /// argument slice instead leaves the accumulator behind a shared
    /// reference and every row deep-clones the whole list — O(n^2). Measured
    /// on `percentileDisc(p.score, 0.5)` over 10,000 rows: 1,787 M
    /// instructions that way against 26 M this way.
    fn fold(
        &self,
        runtime: &Runtime,
        inputs: ThinVec<Value>,
        prev: Value,
    ) -> Result<Value, String> {
        if let FnType::Aggregation {
            batch_agg: Some(batch_fn),
            ..
        } = &self.func.fn_type
        {
            batch_fn(runtime, &inputs, 1, prev)
        } else {
            let mut args = inputs;
            args.push(prev);
            self.func.func.call(runtime, &args)
        }
    }
}

/// Full analysis of a vectorizable aggregate operator.
struct AggAnalysis {
    key_kinds: Vec<KeyExprKind>,
    agg_kinds: Vec<VectorizableAgg>,
}

/// Cached analysis result.
/// `None` = not yet analyzed.
/// `Some(None)` = analyzed, not vectorizable (use per-row fallback).
/// `Some(Some(..))` = analyzed, vectorizable fast path.
type CachedAggAnalysis = Option<Option<AggAnalysis>>;

// ---------------------------------------------------------------------------
// AggregateOp
// ---------------------------------------------------------------------------

pub struct AggregateOp<'a> {
    pub(crate) runtime: &'a Runtime<'a>,
    pub(crate) child: Option<Box<BatchOp<'a>>>,
    keys: &'a [(Variable, QueryExpr<Variable>)],
    agg: &'a [(Variable, QueryExpr<Variable>)],
    copy_from_parent: &'a [(Variable, Variable)],
    /// Implicit grouping keys (see [`implicit_keys`]).
    implicit: ImplicitKeys,
    default_acc: Option<Row>,
    errors: std::vec::IntoIter<String>,
    groups: std::collections::hash_map::IntoIter<GroupKey, (Row, Row, u64)>,
    pub(crate) idx: NodeIdx<Dyn<IR>>,
    /// Lazily-initialized vectorizable analysis cache.
    vectorized: CachedAggAnalysis,
}

impl<'a> AggregateOp<'a> {
    pub fn new(
        runtime: &'a Runtime<'a>,
        child: Box<BatchOp<'a>>,
        keys: &'a [(Variable, QueryExpr<Variable>)],
        agg: &'a [(Variable, QueryExpr<Variable>)],
        copy_from_parent: &'a [(Variable, Variable)],
        idx: NodeIdx<Dyn<IR>>,
    ) -> Self {
        let mut default_acc = Row::new();
        for (_var, t) in agg {
            Self::set_agg_expr_zero(&t.root(), &mut default_acc);
        }
        let implicit = implicit_keys(keys, agg);

        Self {
            runtime,
            child: Some(child),
            keys,
            agg,
            copy_from_parent,
            implicit,
            default_acc: Some(default_acc),
            errors: Vec::new().into_iter(),
            groups: GroupMap::default().into_iter(),
            idx,
            vectorized: None,
        }
    }

    // -----------------------------------------------------------------------
    // Expression analysis
    // -----------------------------------------------------------------------

    /// Analyzes key and aggregation expression trees to determine if the
    /// vectorized fast path can be used.
    fn analyze(&self) -> Option<AggAnalysis> {
        // Implicit grouping keys are handled by the per-row path only.
        if !self.implicit.keys.is_empty() {
            return None;
        }
        let mut key_kinds = Vec::with_capacity(self.keys.len());
        for (_target, tree) in self.keys {
            let root = tree.root();
            match root.data() {
                ExprIR::Variable(var) => {
                    key_kinds.push(KeyExprKind::Variable(var.clone()));
                }
                ExprIR::Property(attr) => {
                    if root.num_children() != 1 {
                        return None;
                    }
                    if let ExprIR::Variable(var) = root.child(0).data() {
                        key_kinds.push(KeyExprKind::Property {
                            var: var.clone(),
                            attr: attr.clone(),
                        });
                    } else {
                        key_kinds.push(KeyExprKind::Computed(ComputedExpr {
                            tree: tree.clone(),
                            idx: root.idx(),
                        }));
                    }
                }
                // A key holding an aggregate is not a key; that shape belongs
                // to the per-row path, which recurses to find the aggregates.
                //
                // Defence, not a live branch — and this was checked rather than
                // assumed. Replacing all four `subtree_has_aggregate` guards in
                // this file with `panic!` leaves the whole corpus green: 1,485
                // flow tests, 124 e2e, 2,456 TCK scenarios, 187 unit tests.
                // Nothing reaches them, for two separate reasons: the binder
                // refuses an aggregate inside an aggregate ("Can't use
                // aggregate functions inside of aggregate functions"), and an
                // expression that merely *contains* one, like
                // `g.v % max(g.v)`, is routed as an aggregation rather than a
                // key, so it bails at the "root is not an aggregate" arm above.
                //
                // They stay because `analyze` is a syntactic check over an IR
                // tree and the invariant it would be leaning on lives in
                // another pass. Falling back costs the operator its columnar
                // path and nothing else; the guard being wrong the other way
                // would evaluate an aggregate per row inside a column build.
                _ if subtree_has_aggregate(&root) => return None,
                _ => key_kinds.push(KeyExprKind::Computed(ComputedExpr {
                    tree: tree.clone(),
                    idx: root.idx(),
                })),
            }
        }

        let mut agg_kinds = Vec::with_capacity(self.agg.len());
        for (_target, tree) in self.agg {
            {
                let agg = Self::analyze_agg_tree(tree)?;
                agg_kinds.push(agg);
            }
        }

        Some(AggAnalysis {
            key_kinds,
            agg_kinds,
        })
    }

    /// Analyzes a single aggregation expression tree.
    /// Returns `Some` if the root is a simple aggregate function call with
    /// a vectorizable input.  Falls back to per-row for complex trees
    /// (e.g., `{min: min(x), max: max(x)}`) where aggregates are nested.
    fn analyze_agg_tree(tree: &QueryExpr<Variable>) -> Option<VectorizableAgg> {
        let root = tree.root();
        let ExprIR::FuncInvocation(func) = root.data() else {
            // Root is not an aggregate function (e.g., Map, Add, etc.)
            // — fall back to per-row which can recurse to find all aggregates.
            return None;
        };
        if !func.is_aggregate() {
            return None;
        }

        let num_children = root.num_children();
        if num_children < 1 {
            return None;
        }

        // Last child is the accumulator variable.
        let ExprIR::Variable(acc_var) = root.child(num_children - 1).data() else {
            return None;
        };

        // DISTINCT: vectorize when the argument is `DISTINCT <var|property>`
        // with a single inner expression.  The property column is still
        // extracted in bulk (the expensive part); per-group deduplication is
        // applied row-by-row during accumulation via `Runtime::value_dedupers`,
        // keyed by the DISTINCT node index to match the per-row evaluator.
        if num_children == 2 && matches!(root.child(0).data(), ExprIR::Distinct) {
            let distinct = root.child(0);
            if distinct.num_children() != 1 {
                return None;
            }
            let inner = distinct.child(0);
            let input = match inner.data() {
                ExprIR::Variable(var) => AggInputKind::Variable(var.clone()),
                // Any other inner expression, `DISTINCT n.id % 100` included.
                // Deduplication is per-value and happens after the column is
                // built, so it does not care how the value was computed — the
                // shape restriction here was never load-bearing.
                //
                // The aggregate guard is defence, not a live branch — see the
                // key guard in `analyze` for the evidence and the reasoning.
                // Same for the two below.
                _ if subtree_has_aggregate(&inner) => return None,
                _ => AggInputKind::Computed(ComputedExpr {
                    tree: tree.clone(),
                    idx: inner.idx(),
                }),
            };
            return Some(VectorizableAgg {
                func: func.clone(),
                input: Some(input),
                acc_var: acc_var.clone(),
                distinct_idx: Some(distinct.idx()),
                extra_args: Vec::new(),
            });
        }

        // Analyze the input argument (child 0).
        let mut extra_args: Vec<Value> = Vec::new();
        let input = if num_children == 1 {
            // No input args — this is count(*) / count() — only the accumulator var.
            None
        } else if num_children == 2 {
            // Single argument: check if it's a simple variable or property.
            let arg = root.child(0);
            match arg.data() {
                ExprIR::Variable(var) => Some(AggInputKind::Variable(var.clone())),
                ExprIR::Constant(
                    Value::Bool(true) | Value::Int(_) | Value::Float(_) | Value::String(_),
                ) if func.name.eq_ignore_ascii_case("count") => {
                    // count(*) is represented as count(1) (or other non-null literal).
                    None
                }
                // Anything else: materialise the column by evaluating the
                // expression per row, keeping the rest of the vectorized path.
                // A nested aggregate still falls back — it needs the per-row
                // path's group-aware evaluation.
                _ => {
                    if subtree_has_aggregate(&arg) {
                        return None;
                    }
                    Some(AggInputKind::Computed(ComputedExpr {
                        tree: tree.clone(),
                        idx: arg.idx(),
                    }))
                }
            }
        } else {
            // Multi-argument aggregation: `percentileDisc(n.score, 0.5)`. The
            // first argument is the column; the rest must be constants, which
            // is what these functions take — a percentile is a property of the
            // aggregate, not of a row.
            // One pass: `extra_args` is local, so pushing before a later
            // argument turns out non-constant costs nothing — it is dropped
            // with the `None`. Validating in a separate loop first only bought
            // an `unreachable!`.
            for i in 1..num_children - 1 {
                let ExprIR::Constant(v) = root.child(i).data() else {
                    return None;
                };
                extra_args.push(v.clone());
            }
            let arg = root.child(0);
            match arg.data() {
                ExprIR::Variable(var) => Some(AggInputKind::Variable(var.clone())),
                _ if subtree_has_aggregate(&arg) => return None,
                _ => Some(AggInputKind::Computed(ComputedExpr {
                    tree: tree.clone(),
                    idx: arg.idx(),
                })),
            }
        };

        Some(VectorizableAgg {
            func: func.clone(),
            input,
            acc_var: acc_var.clone(),
            distinct_idx: None,
            extra_args,
        })
    }

    // -----------------------------------------------------------------------
    // Vectorized consume
    // -----------------------------------------------------------------------

    /// Consumes all input using the vectorized fast path.
    fn consume_input_vectorized(
        &mut self,
        analysis: &AggAnalysis,
    ) {
        let child = self.child.take().unwrap();
        let default_acc = self.default_acc.take().unwrap();

        let mut groups: GroupMap = GroupMap::with_hasher(RandomState::new());
        let mut errors: Vec<String> = Vec::new();

        // Pre-insert default group for keyless aggregation.
        if self.keys.is_empty() {
            let key_env = Row::new();
            groups.insert(
                GroupKey(GroupKeyVec::new()),
                (key_env, default_acc.clone(), 0),
            );
        }

        for batch_result in child {
            let batch = match batch_result {
                Ok(b) => b,
                Err(e) => {
                    errors.push(e);
                    break;
                }
            };

            let active: Vec<usize> = batch.active_indices().collect();
            let num_active = active.len();
            if num_active == 0 {
                continue;
            }

            // --- Phase 1: Extract key columns in bulk ---
            let Ok(key_columns) =
                Self::extract_key_columns(self.runtime, &batch, &active, &analysis.key_kinds)
            else {
                // Vectorized extraction failed for this batch.
                // Fall back to per-row for this batch only.
                Self::consume_batch_per_row(
                    self.runtime,
                    self.keys,
                    self.agg,
                    self.copy_from_parent,
                    // `analyze` refuses implicit keys, so there are none here.
                    &ImplicitKeys::default(),
                    &batch,
                    &default_acc,
                    &mut groups,
                    &mut errors,
                );
                continue;
            };

            // --- Phase 2: Extract aggregation input columns in bulk ---
            let agg_input_columns = match Self::extract_agg_input_columns(
                self.runtime,
                &batch,
                &active,
                &analysis.agg_kinds,
            ) {
                Ok(columns) => columns,
                // An input expression failed to evaluate: the query fails with
                // that error, exactly as it would on the per-row path.
                Err(e) => {
                    errors.push(e);
                    break;
                }
            };

            // --- Phase 3: Group rows and accumulate ---
            // Fast path: keyless aggregation where *every* aggregate registered
            // a `batch_agg` (and none use DISTINCT). Each aggregate consumes its
            // whole input column in a single batch call, skipping per-row
            // function calls, validation, and per-row `acc.take`/`acc.insert`.
            // Covers multi-aggregate queries like
            // `RETURN min(n.age), max(n.age), avg(n.age)`.
            if self.keys.is_empty()
                && self.copy_from_parent.is_empty()
                && !analysis.agg_kinds.is_empty()
                && analysis.agg_kinds.iter().all(|a| {
                    a.distinct_idx.is_none()
                        && matches!(
                            &a.func.fn_type,
                            FnType::Aggregation {
                                batch_agg: Some(_),
                                ..
                            }
                        )
                })
            {
                let entry = groups.get_mut(&GroupKey(GroupKeyVec::new())).unwrap();
                let acc = &mut entry.1;
                let mut batch_err: Option<String> = None;
                for (agg_idx, agg) in analysis.agg_kinds.iter().enumerate() {
                    let FnType::Aggregation {
                        batch_agg: Some(batch_fn),
                        ..
                    } = &agg.func.fn_type
                    else {
                        unreachable!("guarded by the `all` check above");
                    };
                    let prev = acc.take(&agg.acc_var).unwrap_or(Value::Null);
                    let inputs: &[Value] = if agg.input.is_some() {
                        &agg_input_columns[agg_idx]
                    } else {
                        &[]
                    };

                    // A multi-argument aggregation cannot hand its whole column
                    // to `batch_agg`, which reads the slice *as* the input
                    // values and would take the trailing `0.5` for another
                    // datum. It still belongs here rather than disqualifying the
                    // operator: gating the fast path on every aggregate being
                    // single-argument cost `agg in CALL` — six ordinary
                    // aggregates beside one `percentileDisc` — the fast path for
                    // all seven.
                    if !agg.extra_args.is_empty() {
                        let mut cur = prev;
                        let mut per_value_err: Option<String> = None;
                        for val in inputs {
                            if matches!(val, Value::Null) {
                                continue;
                            }
                            match agg
                                .args_for(val.clone())
                                .and_then(|args| agg.fold(self.runtime, args, cur))
                            {
                                Ok(next) => cur = next,
                                Err(e) => {
                                    per_value_err = Some(e);
                                    cur = Value::Null;
                                    break;
                                }
                            }
                        }
                        acc.insert(&agg.acc_var, cur);
                        if let Some(e) = per_value_err {
                            batch_err = Some(e);
                            break;
                        }
                        continue;
                    }
                    // Validate each input — the per-row path runs validate_args_type
                    // before each call; without this, batch kernels relying on
                    // `unreachable!()` for unexpected types would panic on bad data
                    // (e.g., `sum(n.flag)` where `flag` holds a Bool).
                    let mut validation_err: Option<String> = None;
                    for val in inputs {
                        if matches!(val, Value::Null) {
                            continue;
                        }
                        let single = std::slice::from_ref(val);
                        if let Err(e) = agg.func.validate_args_type(single) {
                            validation_err = Some(e);
                            break;
                        }
                        if let Err(e) = agg.func.validate_args_domain(single) {
                            validation_err = Some(e);
                            break;
                        }
                    }
                    if let Some(e) = validation_err {
                        acc.insert(&agg.acc_var, prev);
                        batch_err = Some(e);
                        break;
                    }
                    match batch_fn(self.runtime, inputs, num_active, prev) {
                        Ok(new_val) => acc.insert(&agg.acc_var, new_val),
                        Err(e) => {
                            batch_err = Some(e);
                            break;
                        }
                    }
                }
                if let Some(e) = batch_err {
                    errors.push(e);
                    break;
                }
                continue;
            }

            for row_idx in 0..num_active {
                let key_values: GroupKeyVec =
                    key_columns.iter().map(|col| col[row_idx].clone()).collect();
                let group_key = GroupKey(key_values);

                let next_group_id = groups.len() as u64;
                let entry = groups.entry(group_key).or_insert_with(|| {
                    let mut key_env = Row::new();
                    for (ki, (name, _tree)) in self.keys.iter().enumerate() {
                        key_env.insert(name, key_columns[ki][row_idx].clone());
                    }
                    // Capture copy_from_parent values from the first row of this group.
                    for (old_var, new_var) in self.copy_from_parent {
                        let val = batch
                            .value_at(old_var.id, active[row_idx])
                            .unwrap_or(Value::Null);
                        key_env.insert(new_var, val);
                    }
                    (key_env, default_acc.clone(), next_group_id)
                });

                // Group identifier for DISTINCT dedup, shared with the per-row
                // fallback through the map so the dedup state in
                // `Runtime::value_dedupers` stays consistent across both paths.
                let group_id = entry.2;

                let acc = &mut entry.1;
                for (agg_idx, agg) in analysis.agg_kinds.iter().enumerate() {
                    let input_val = match &agg.input {
                        Some(_) => agg_input_columns[agg_idx][row_idx].clone(),
                        None => Value::Bool(true), // count(*)
                    };

                    // Skip Null inputs for aggregation — standard Cypher behavior.
                    if matches!(input_val, Value::Null) {
                        continue;
                    }

                    // DISTINCT gating: deduplicate per (distinct node, group) so
                    // each distinct value is accumulated at most once per group,
                    // matching the per-row evaluator's `ExprIR::Distinct` branch.
                    if let Some(didx) = agg.distinct_idx {
                        let mut dedupers = self.runtime.value_dedupers.borrow_mut();
                        // Pre-size the per-group dedup set only for keyless
                        // aggregation, where a single deduper accumulates every
                        // distinct value and would otherwise rehash repeatedly
                        // as it grows. When grouping, leave it empty to avoid
                        // over-allocating across many (possibly high-cardinality)
                        // groups.
                        let deduper = dedupers.entry((didx, group_id)).or_insert_with(|| {
                            if self.keys.is_empty() {
                                ValuesDeduper::with_capacity(1024)
                            } else {
                                ValuesDeduper::default()
                            }
                        });
                        if deduper.is_seen(std::slice::from_ref(&input_val)) {
                            continue;
                        }
                    }

                    let prev = acc.take(&agg.acc_var).unwrap_or(Value::Null);

                    // Validate before the fold, so a bad argument puts the
                    // accumulator back rather than leaving the slot empty.
                    let inputs = match agg.args_for(input_val) {
                        Ok(inputs) => inputs,
                        Err(e) => {
                            acc.insert(&agg.acc_var, prev);
                            errors.push(e);
                            break;
                        }
                    };

                    match agg.fold(self.runtime, inputs, prev) {
                        Ok(new_val) => acc.insert(&agg.acc_var, new_val),
                        Err(e) => {
                            errors.push(e);
                            break;
                        }
                    }
                }
            }
        }

        self.runtime
            .aggregate_group_counts
            .borrow_mut()
            .entry(self.idx)
            .and_modify(|n| *n = (*n).max(groups.len() as u64))
            .or_insert(groups.len() as u64);
        self.errors = errors.into_iter();
        self.groups = groups.into_iter();
    }

    /// Extracts key values for all active rows in a batch.
    fn extract_key_columns(
        runtime: &'a Runtime<'a>,
        batch: &Batch<'a>,
        active: &[usize],
        key_kinds: &[KeyExprKind],
    ) -> Result<Vec<Vec<Value>>, ()> {
        let mut key_columns = Vec::with_capacity(key_kinds.len());
        for kind in key_kinds {
            match kind {
                KeyExprKind::Variable(var) => {
                    let col: Vec<Value> = active
                        .iter()
                        .map(|&row| batch.value_at(var.id, row).unwrap_or(Value::Null))
                        .collect();
                    key_columns.push(col);
                }
                KeyExprKind::Property { var, attr } => {
                    let node_ids = batch.extract_node_ids(var.id).ok_or(())?;
                    let active_ids: Vec<_> = active.iter().map(|&i| node_ids[i]).collect();
                    // Unclassified: a grouping key must be the stored value, and
                    // the classifier's float lane would promote a mixed
                    // int/float column, merging 9007199254740993 and
                    // 9007199254740992 into one group.
                    key_columns.push(runtime.materialize_node_property_values(&active_ids, attr));
                }
                KeyExprKind::Computed(ComputedExpr { tree, idx }) => {
                    // An evaluation error becomes `Err(())` — "this batch cannot
                    // take the bulk path" — rather than being reported here. The
                    // per-row path then re-evaluates and raises it, which keeps
                    // one authority for the error's text and its ordering
                    // relative to the other keys.
                    key_columns.push(
                        VectorEval::new(runtime)
                            .eval_values(&tree.node(*idx), batch, active)
                            .map_err(|_| ())?,
                    );
                }
            }
        }
        Ok(key_columns)
    }

    /// Extracts aggregation input values for all active rows in a batch.
    ///
    /// Unlike [`extract_key_columns`](Self::extract_key_columns), which reports
    /// "this batch cannot take the bulk path" with `Err(())`, every input shape
    /// is evaluable here — [`VectorEval`] is total. So an `Err` is a genuine
    /// evaluation error (`Division by zero`) and is returned as such, rather
    /// than sending the batch down the per-row path only to raise it again.
    fn extract_agg_input_columns(
        runtime: &'a Runtime<'a>,
        batch: &Batch<'a>,
        active: &[usize],
        agg_kinds: &[VectorizableAgg],
    ) -> Result<Vec<Vec<Value>>, String> {
        let mut agg_columns = Vec::with_capacity(agg_kinds.len());
        for agg in agg_kinds {
            match &agg.input {
                None => {
                    // count(*) — no input column needed, placeholder.
                    agg_columns.push(Vec::new());
                }
                Some(AggInputKind::Variable(var)) => {
                    let col: Vec<Value> = active
                        .iter()
                        .map(|&row| batch.value_at(var.id, row).unwrap_or(Value::Null))
                        .collect();
                    agg_columns.push(col);
                }
                Some(AggInputKind::Computed(ComputedExpr { tree, idx })) => {
                    // Evaluated columnarly: `sum(n.age * 3)` costs one bulk
                    // attribute fetch and one pass per operator, where the
                    // per-row path re-walked the tree — and re-read the
                    // property — for every row.
                    agg_columns.push(VectorEval::new(runtime).eval_values(
                        &tree.node(*idx),
                        batch,
                        active,
                    )?);
                }
            }
        }
        Ok(agg_columns)
    }

    // -----------------------------------------------------------------------
    // Per-row fallback
    // -----------------------------------------------------------------------

    /// Consumes all input using the per-row fallback path.
    fn consume_input_per_row(&mut self) {
        let child = self.child.take().unwrap();
        let default_acc = self.default_acc.take().unwrap();

        let mut groups: GroupMap = GroupMap::with_hasher(RandomState::new());
        let mut errors: Vec<String> = Vec::new();

        // Pre-insert default group for keyless aggregation. Implicit keys are
        // keys: with them an empty input has no group, so emits no row.
        if self.keys.is_empty() && self.implicit.keys.is_empty() {
            let key_env = Row::new();
            groups.insert(
                GroupKey(GroupKeyVec::new()),
                (key_env, default_acc.clone(), 0),
            );
        }

        for batch_result in child {
            let batch = match batch_result {
                Ok(b) => b,
                Err(e) => {
                    errors.push(e);
                    break;
                }
            };
            Self::consume_batch_per_row(
                self.runtime,
                self.keys,
                self.agg,
                self.copy_from_parent,
                &self.implicit,
                &batch,
                &default_acc,
                &mut groups,
                &mut errors,
            );
        }

        self.runtime
            .aggregate_group_counts
            .borrow_mut()
            .entry(self.idx)
            .and_modify(|n| *n = (*n).max(groups.len() as u64))
            .or_insert(groups.len() as u64);
        self.errors = errors.into_iter();
        self.groups = groups.into_iter();
    }

    /// Processes a single batch using per-row evaluation.
    /// Shared by both the per-row fallback path and the vectorized path
    /// (when a specific batch can't use bulk extraction).
    #[allow(clippy::too_many_arguments)]
    fn consume_batch_per_row(
        runtime: &'a Runtime<'a>,
        keys: &[(Variable, QueryExpr<Variable>)],
        agg: &[(Variable, QueryExpr<Variable>)],
        copy_from_parent: &[(Variable, Variable)],
        implicit: &ImplicitKeys,
        batch: &Batch<'a>,
        default_acc: &Row,
        groups: &mut GroupMap,
        errors: &mut Vec<String>,
    ) {
        for row in batch.active_indices() {
            let vars = BatchRow::new(batch, row).to_owned_row();
            let (key_values, key_env, evaluated) = match (|| {
                let mut key_values = GroupKeyVec::with_capacity(keys.len());
                // Per implicit key: whether its value was evaluated.
                let mut evaluated = SmallVec::<[bool; 4]>::new();
                let mut key_env = Row::new();
                for (name, tree) in keys {
                    let value = ExprEval::from_runtime(runtime).eval(
                        tree,
                        tree.root().idx(),
                        Some(&vars),
                        None,
                    )?;
                    key_env.insert(name, value.clone());
                    key_values.push(value);
                }
                // Implicit keys group like explicit ones but are not emitted.
                for key in &implicit.keys {
                    let tree = &agg[key.item].1;
                    let value =
                        ExprEval::from_runtime(runtime).eval(tree, key.idx, Some(&vars), None);
                    evaluated.push(value.is_ok());
                    key_values.push(match value {
                        Ok(value) => value,
                        // A guarded key's error is the item's to raise, if
                        // the branch is taken.
                        Err(_) if key.ok.is_some() => Value::Null,
                        Err(e) => return Err(e),
                    });
                }
                // A guarded key that failed and one that evaluated to null
                // group apart: the group's first row decides whether the item
                // reads the value or raises the error, so the two must not mix.
                for (key, &ok) in implicit.keys.iter().zip(&evaluated) {
                    if key.ok.is_some() {
                        key_values.push(Value::Bool(ok));
                    }
                }
                // Capture copy_from_parent values from the input row.
                for (old_var, new_var) in copy_from_parent {
                    if let Some(val) = vars.get(old_var) {
                        key_env.insert(new_var, val.clone());
                    }
                }
                Ok::<_, String>((key_values, key_env, evaluated))
            })() {
                Ok(kv) => kv,
                Err(e) => {
                    errors.push(e);
                    continue;
                }
            };

            let group_key = GroupKey(key_values);

            let next_group_id = groups.len() as u64;
            let entry = match groups.entry(group_key) {
                Entry::Occupied(group) => group.into_mut(),
                Entry::Vacant(group) => {
                    let mut acc = default_acc.clone();
                    // Each key keeps the value this row grouped by. The slots
                    // sit above every old-scope id, so they never collide with
                    // the accumulators.
                    let values = &group.key().0[keys.len()..keys.len() + implicit.keys.len()];
                    for ((key, value), &ok) in implicit.keys.iter().zip(values).zip(&evaluated) {
                        if ok {
                            acc.insert(&key.slot, value.clone());
                        }
                        if let Some(flag) = &key.ok {
                            acc.insert(flag, Value::Bool(ok));
                        }
                    }
                    // A guarded key that failed is evaluated again when the
                    // group is finalized, from the first row's values of the
                    // variables it reads.
                    for var in &implicit.lazy_vars {
                        if let Some(value) = vars.get(var) {
                            acc.insert(var, value.clone());
                        }
                    }
                    group.insert((key_env, acc, next_group_id))
                }
            };

            // Group identifier for DISTINCT tracking.
            let agg_group_key = entry.2;

            for (_, tree) in agg {
                if let Err(e) = Self::run_agg_expr(
                    runtime,
                    tree,
                    tree.root().idx(),
                    &vars,
                    &mut entry.1,
                    agg_group_key,
                ) {
                    errors.push(e);
                    break;
                }
            }
        }
    }

    // -----------------------------------------------------------------------
    // Aggregation expression evaluation (per-row)
    // -----------------------------------------------------------------------

    fn run_agg_expr(
        runtime: &Runtime,
        ir: &DynTree<ExprIR<Variable>>,
        idx: NodeIdx<Dyn<ExprIR<Variable>>>,
        curr: &Row,
        acc: &mut Row,
        agg_group_key: u64,
    ) -> Result<(), String> {
        match ir.node(idx).data() {
            ExprIR::FuncInvocation(func) if func.is_aggregate() => {
                let num_children = ir.node(idx).num_children();
                if num_children < 2 {
                    return Err(String::from(
                        "Aggregation function must have at least one argument",
                    ));
                }

                let ExprIR::Variable(key) = ir.node(idx).child(num_children - 1).data() else {
                    return Err(String::from(
                        "Aggregation function must end with a variable",
                    ));
                };

                let prev_value = acc.take(key).unwrap_or(Value::Null);

                let arg_results: Result<ThinVec<Value>, String> = (0..num_children - 1)
                    .map(|i| {
                        let child = ir.node(idx).child(i);

                        ExprEval::from_runtime(runtime).eval(
                            ir,
                            child.idx(),
                            Some(curr),
                            Some(agg_group_key),
                        )
                    })
                    .collect();

                let mut args = match arg_results {
                    Ok(a) => a,
                    Err(e) => {
                        acc.insert(key, prev_value);
                        return Err(e);
                    }
                };

                // Skip Null inputs for aggregation — standard Cypher behavior.
                // count(*) has no explicit args so num_children == 2 with Distinct
                // or 1 arg child; for functions with a single input, skip if Null.
                if args.len() == 1 && matches!(args[0], Value::Null) {
                    acc.insert(key, prev_value);
                    return Ok(());
                }

                if num_children == 2 && matches!(ir.node(idx).child(0).data(), ExprIR::Distinct) {
                    let arg = args.remove(0);
                    if let Value::List(values) = arg {
                        args = Arc::unwrap_or_clone(values);
                    } else {
                        acc.insert(key, prev_value);
                        return Err(String::from("DISTINCT should return a list"));
                    }
                }

                if let Err(e) = func.validate_args_type(&args) {
                    acc.insert(key, prev_value);
                    return Err(e);
                }

                if let Err(e) = func.validate_args_domain(&args) {
                    acc.insert(key, prev_value);
                    return Err(e);
                }

                // Prefer batch_agg when registered: it takes the accumulator
                // by owned `Value`, so functions like `collect` get a unique
                // `Arc` and avoid an O(n^2) deep clone per row caused by the
                // shared ref `args` would hold if we pushed `prev_value` and
                // called `func.func.call(&args)`.
                let new_value = if let FnType::Aggregation {
                    batch_agg: Some(batch_fn),
                    ..
                } = &func.fn_type
                {
                    let inputs: &[Value] = if args.is_empty() { &[] } else { &args[..] };
                    batch_fn(runtime, inputs, 1, prev_value)?
                } else {
                    args.push(prev_value);
                    func.func.call(runtime, &args)?
                };
                acc.insert(key, new_value);
            }
            _ => {
                for child in ir.node(idx).children() {
                    Self::run_agg_expr(runtime, ir, child.idx(), curr, acc, agg_group_key)?;
                }
            }
        }
        Ok(())
    }

    fn set_agg_expr_zero(
        ir: &DynNode<ExprIR<Variable>>,
        env: &mut Row,
    ) {
        match ir.data() {
            ExprIR::FuncInvocation(func) if func.is_aggregate() => {
                if let FnType::Aggregation { initial: zero, .. } = &func.fn_type {
                    let ExprIR::Variable(key) = ir.child(ir.num_children() - 1).data() else {
                        unreachable!();
                    };
                    env.insert(key, zero.clone());
                }
            }
            _ => {
                for child in ir.children() {
                    Self::set_agg_expr_zero(&child, env);
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Iterator
// ---------------------------------------------------------------------------

impl<'a> Iterator for AggregateOp<'a> {
    type Item = Result<Batch<'a>, String>;

    fn next(&mut self) -> Option<Self::Item> {
        // Consume all input on first call.
        if self.child.is_some() {
            // Lazily analyze expressions.
            if self.vectorized.is_none() {
                self.vectorized = Some(self.analyze());
            }

            if let Some(Some(ref analysis)) = self.vectorized {
                // SAFETY: We only read from `analysis` (an immutable reference
                // into `self.vectorized`), while `consume_input_vectorized`
                // mutates other fields (`child`, `default_acc`, `groups`,
                // `errors`).  Rust's borrow checker can't see that these are
                // disjoint, so we use a pointer cast to split the borrow.
                let analysis_ptr = analysis as *const AggAnalysis;
                unsafe {
                    self.consume_input_vectorized(&*analysis_ptr);
                }
            } else {
                self.consume_input_per_row();
            }
        }

        // Drain errors first.
        if let Some(e) = self.errors.next() {
            return Some(Err(e));
        }

        // Emit finalized groups in batches.
        let mut builder = BatchBuilder::new();
        for _ in 0..BATCH_SIZE {
            let Some((_group_key, (key, acc, _))) = self.groups.next() else {
                break;
            };
            match (|| {
                // The aggregation trees were bound against the scope *before*
                // the projection (accumulators included), whereas `key` is
                // keyed by the *new* scope's ids. The binder numbers each scope
                // from zero and `Row` is keyed by id alone, so the two must
                // never share a row: a new-scope key at id N would be read as
                // the old-scope variable N (`p.name + count(p)`, #3571).
                // `eval_env` therefore holds only old-scope bindings: the
                // accumulators, plus each grouping key that is a bare variable
                // at its original id.
                let mut eval_env = acc;
                for (name, tree) in self.keys {
                    if let ExprIR::Variable(original_var) = tree.root().data()
                        && let Some(value) = key.get(name)
                    {
                        eval_env.insert(original_var, value.clone());
                    }
                }
                // Every aggregation is evaluated against this same
                // `eval_env`; none reads another's output (a projection cannot
                // reference its own aliases), and writing an output back could
                // overwrite a later aggregation's accumulator that shares its
                // slot id (#3375).
                let mut agg_outputs: Vec<(&Variable, Value)> = Vec::with_capacity(self.agg.len());
                let items = self.implicit.items.as_deref().unwrap_or(self.agg);
                for (name, tree) in items {
                    let val = {
                        let this = &self.runtime;
                        let idx = tree.root().idx();
                        let env: &Row = &eval_env;
                        crate::runtime::eval::ExprEval::from_runtime(this).eval(
                            tree,
                            idx,
                            Some(env),
                            None,
                        )
                    }?;
                    agg_outputs.push((name, val));
                }
                // The emitted row binds only the new scope's ids: the keys
                // (and carried-over parent variables) and the aggregation
                // outputs. Nothing from the old scope -- accumulators or
                // pre-projection key ids -- may leak, or downstream operators
                // read it as an unrelated variable that reuses the slot id
                // (#3333, #3372). Outputs are inserted last so they win over a
                // key sharing an id; a Null output is still bound, so keyless
                // empty-input groups emit it.
                let mut out = key;
                for (name, val) in agg_outputs {
                    out.insert(name, val);
                }
                Ok::<Row, String>(out)
            })() {
                Ok(env) => builder.push_row(&env),
                Err(e) => return Some(Err(e)),
            }
        }

        if builder.is_empty() {
            None
        } else {
            Some(Ok(builder.finish()))
        }
    }
}
