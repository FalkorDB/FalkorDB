//! Scan node selection optimizer pass.
//!
//! Selects the optimal starting endpoint for chains of `CondTraverse`
//! operators and inserts (or replaces) the leaf scan accordingly. The chain
//! is then re-ordered to start from that endpoint, each hop oriented to run
//! from whichever of its endpoints is already bound — `transposed = true`
//! when that is the `to`, so the runtime transposes the relationship matrix
//! scan.
//!
//! ## Endpoint Scoring
//!
//! Each candidate endpoint is scored by (highest priority first):
//!
//! 1. **Bound** (score 3) -- already provided by a child operator (e.g.
//!    Project, Aggregate, Argument from an outer Apply)
//! 2. **Filtered** (score 2) -- referenced by a Filter ancestor above the
//!    chain, or has inline property attributes ({name: 'Alice'})
//! 3. **Labeled** (score 1) -- has at least one label
//! 4. **Cardinality** (tiebreaker) -- label with fewer nodes wins
//!
//! ## Single CondTraverse
//!
//! ```text
//! Before (to is better):          After (swap + transposed):
//!
//! CondTraverse (a)->(b:Person)    CondTraverse (b:Person)->(a)
//!                                   transposed = true
//!                                   |
//!                                   v
//!                                 NodeByLabelScan(:Person)
//! ```
//!
//! ## Hop Ordering
//!
//! For chains of CondTraverse operators (CT_0 -> CT_1 -> ... -> CT_n), the
//! hops are re-ordered greedily from the chosen endpoint: each round takes a
//! hop with an endpoint already bound (preferring one with *both* bound, then
//! the best-scoring newly bound endpoint) and orients it to start there. On a
//! simple path whose best endpoint sits at the top, that reverses the chain
//! and swaps every relationship's from/to:
//!
//! ```text
//! Before:                          After:
//!
//! CT_2: (c)->(d)                   CT_0': (d)->(c)  [transposed]
//!   |                                |
//!   v                                v
//! CT_1: (b)->(c)                   CT_1': (c)->(b)  [transposed]
//!   |                                |
//!   v                                v
//! CT_0: (a)->(b)                   CT_2': (b)->(a)  [transposed]
//!                                    |
//!                                    v
//!                                  NodeByLabelScan(:D)
//! ```
//!
//! Once the pattern branches — `(a)-->(b)-->(c), (b)-->(d)` — the hops
//! leaving the branch point no longer share a direction, so orientation is
//! decided per hop rather than for the chain. A chain no ordering can cover
//! is left as it is.
//!
//! Inter-chain Filter nodes (inline attribute filters on intermediate
//! destination nodes) are preserved and reattached as soon as the variables
//! they reference are bound.

use arcstr::ArcStr;
use std::collections::HashSet;
use std::sync::Arc;

use orx_tree::{Bfs, Dyn, DynNode, DynTree, NodeIdx, NodeRef};

use crate::{
    graph::graph::Graph,
    parser::ast::{
        AllShortestPaths, ExprIR, QueryExpr, QueryNode, QueryRelationship, VarKey, Variable,
    },
    tree,
};

use super::super::IR;
use super::Optimizer;
use super::{
    collect_expr_scoped_variables, collect_subtree_variables, endpoint_scan_score, min_label_count,
    walk_scans_to_endpoint,
};
use crate::runtime::runtime::GetVariables;

/// Scores a candidate scan endpoint for the scan node selection optimizer.
///
/// Higher score = better starting point. Priority:
/// - Bound variable (provided by child operator): score 3
/// - Filtered variable (referenced by a Filter ancestor): score 2
/// - Labeled variable: score 1
/// - Neither: score 0
///
/// `filter_runs_late` breaks ties between equally-constrained endpoints: it is
/// true when the endpoint's predicate sits *above* the chain, so it currently
/// runs only after the whole traversal. Scanning from there moves it to the
/// front, which is the larger win — `MATCH (A:L {v:1})-->(B)-->(C), (B)-->(D:L
/// {v:1})` should reach `D` before expanding to the unconstrained `C`. An
/// endpoint whose Filter already sits mid-chain gains much less from being
/// scanned first, and without this it would win on the chain-position tiebreak
/// purely for being nearer the leaf.
///
/// `has_equality` ranks above `filter_runs_late`: an endpoint pinned by a
/// conjunct `x.p = <constant or parameter>` is typically far more selective
/// than one held by a range or other predicate, and an equality is what a
/// later index or id seek turns into a point lookup. Without it, `MATCH (s:L
/// {id: $id})-->()-->()-->(n:L) WHERE n.age >= 18` started from a full label
/// scan of `n` (whose WHERE runs late) instead of seeking `s` (whose inline
/// filter the planner parks after the first hop): >20 s instead of ms.
///
/// When those are equal, the endpoint with fewer label nodes is preferred.
fn score_endpoint(
    node: &Arc<QueryNode<ArcStr, Variable>>,
    filtered_vars: &FilteredVars,
    bound_vars: &HashSet<u32>,
    graph: &Graph,
) -> (u32, bool, bool, u64) {
    let key = node.alias.key();
    let mut score = 0u32;
    if bound_vars.contains(&node.alias.id) {
        score += 3;
    }
    // Inline attrs (e.g. `{name: 'Nicolas Cage'}`) are lowered to Filters by
    // the planner and stripped from the pattern, so they arrive here through
    // `filtered_vars` like any other predicate rather than being counted
    // separately — which used to score such an endpoint twice.
    score += endpoint_scan_score(filtered_vars.all.contains(&key), !node.labels.is_empty());
    let has_equality = filtered_vars.equality.contains(&key);
    let filter_runs_late = filtered_vars.above.contains(&key);
    // Cardinality: minimum label node count (lower is better).
    // For nodes with no labels, use u64::MAX so labeled nodes win ties.
    let cardinality = min_label_count(node, graph).unwrap_or(u64::MAX);
    (score, has_equality, filter_runs_late, cardinality)
}

/// Collects the variables referenced by Filter nodes that are ancestors of the
/// given node index, up to the first non-Filter/non-CondTraverse ancestor.
///
/// Keyed on the full `VarKey`. Today the walk cannot leave the
/// traverse's own scope — every scope boundary (`Project` for `WITH`, `Apply`
/// for `CALL {}`, `Unwind`, `Aggregate`) falls into the `_ => break` arm below,
/// so bare ids would be unambiguous in practice. The full key is kept because two
/// callers use this set to prove an endpoint's inline attributes are still
/// enforced above before removing a scan that carried them, and `Variable::id`
/// is only an index into its own scope's env: that proof should not silently
/// rest on the walk never being widened.
/// Variables constrained by Filters around a chain, split by where the Filter
/// sits — see [`score_endpoint`], which ranks the two differently.
struct FilteredVars {
    /// Referenced by a Filter *above* the chain: the predicate runs only after
    /// the whole traversal.
    above: HashSet<VarKey>,
    /// `above` plus the variables referenced by Filters between the chain's
    /// own operators, whose predicates already run mid-traversal.
    all: HashSet<VarKey>,
    /// Subset of `all`: variables with a top-level conjunct
    /// `v.prop = <expression free of variables>` (either operand order).
    equality: HashSet<VarKey>,
}

/// Records `v` when `idx` is `v.prop = e` (or `e = v.prop`) and `e`
/// references no variable — a constant or parameter — descending only through
/// `AND`, since an equality under `OR`/`NOT` no longer pins the variable.
fn collect_equalities(
    filter: &crate::parser::ast::QueryExpr<Variable>,
    idx: NodeIdx<Dyn<ExprIR<Variable>>>,
    out: &mut HashSet<VarKey>,
) {
    let node = filter.node(idx);
    match node.data() {
        ExprIR::And => {
            for i in 0..node.num_children() {
                collect_equalities(filter, node.child(i).idx(), out);
            }
        }
        ExprIR::Eq if node.num_children() == 2 => {
            let var_free = |side: NodeIdx<Dyn<ExprIR<Variable>>>| {
                !filter
                    .node(side)
                    .indices::<Bfs>()
                    .any(|i| matches!(filter.node(i).data(), ExprIR::Variable(_)))
            };
            let property_var = |side: NodeIdx<Dyn<ExprIR<Variable>>>| {
                let prop = filter.node(side);
                if !matches!(prop.data(), ExprIR::Property(_)) || prop.num_children() != 1 {
                    return None;
                }
                match prop.child(0).data() {
                    ExprIR::Variable(v) => Some(v.key()),
                    _ => None,
                }
            };
            let (lhs, rhs) = (node.child(0).idx(), node.child(1).idx());
            if let Some(v) = property_var(lhs).filter(|_| var_free(rhs)) {
                out.insert(v);
            } else if let Some(v) = property_var(rhs).filter(|_| var_free(lhs)) {
                out.insert(v);
            }
        }
        _ => {}
    }
}

impl Optimizer {
    /// Records the variables `filter` reads in `vars`, and those it pins to a
    /// value in `equality`.
    fn collect_filter_variables(
        &mut self,
        filter: &QueryExpr<Variable>,
        vars: &mut HashSet<VarKey>,
        equality: &mut HashSet<VarKey>,
    ) {
        collect_equalities(filter, filter.root().idx(), equality);
        for idx in filter.root().indices_with(&mut self.traverser) {
            if let ExprIR::Variable(v) = filter.node(idx).data() {
                vars.insert(v.key());
            }
        }
    }

    fn collect_filtered_vars(
        &mut self,
        start_idx: NodeIdx<Dyn<IR>>,
    ) -> FilteredVars {
        let mut above = HashSet::new();
        let mut equality = HashSet::new();
        let mut current = start_idx;
        // The filters are `Arc` clones, and the walk goes by index: the collection
        // needs `&mut self`, which a borrow into `self.plan` would conflict with.
        while let Some(parent) = self.plan.node(current).parent() {
            let parent_idx = parent.idx();
            match parent.data() {
                IR::Filter(filter) => {
                    let filter = filter.clone();
                    self.collect_filter_variables(&filter, &mut above, &mut equality);
                }
                // Walk through transparent operators to find filters higher up
                IR::CondTraverse { .. } | IR::CondVarLenTraverse { .. } | IR::PathBuilder(_) => {}
                _ => break,
            }
            current = parent_idx;
        }

        // Descend the chain's single-child spine for the Filters the planner
        // parked between operators — an endpoint bound mid-chain has its
        // inline-attr Filter emitted directly above the operator that binds it, so
        // in `MATCH (a)-[]->(b {x:1})-[]->(c:C)` the Filter on `b` is below
        // `start_idx` and invisible to the upward walk. Without it `b` would score
        // as though nothing constrained it.
        let mut all = above.clone();
        let mut current = start_idx;
        loop {
            match self.plan.node(current).data() {
                IR::Filter(filter) => {
                    let filter = filter.clone();
                    self.collect_filter_variables(&filter, &mut all, &mut equality);
                }
                IR::CondTraverse { .. } | IR::CondVarLenTraverse { .. } | IR::PathBuilder(_) => {}
                _ => break,
            }
            let node = self.plan.node(current);
            if node.num_children() != 1 {
                break;
            }
            current = node.child(0).idx();
        }
        FilteredVars {
            above,
            all,
            equality,
        }
    }
}

/// Creates a scan subtree for the given node. Shape:
/// `[Filter →] [IncludePending →] Scan [→ Argument]`.
///
/// `include_pending` wraps the scan with `IncludePending`, required inside
/// MERGE match branches so the scan sees in-flight mutations. `argument`
/// attaches an `Argument` leaf below the scan, so correlated rows keep
/// flowing when the scan replaces a bare `Argument` child; it may be a whole
/// subtree (an `Unwind`, a `Project`) whose rows the scan then runs once per. `filters` are the
/// `Filter` operators salvaged from the subtree this one replaces — see
/// [`filters_of`].
fn make_scan_subtree(
    node: &Arc<QueryNode<ArcStr, Variable>>,
    include_pending: bool,
    argument: Option<DynTree<IR>>,
    filters: Vec<IR>,
) -> DynTree<IR> {
    let mut scan = if node.labels.is_empty() {
        DynTree::new(IR::AllNodeScan(node.clone()))
    } else {
        DynTree::new(IR::NodeByLabelScan { node: node.clone() })
    };
    if let Some(arg) = argument {
        let root_idx = scan.root().idx();
        scan.node_mut(root_idx).push_child_tree(arg);
    }
    if include_pending {
        scan = tree!(IR::IncludePending { node: node.clone() }, scan);
    }
    // Innermost first, so the original nesting order is preserved.
    for filter in filters.into_iter().rev() {
        scan = tree!(filter, scan);
    }
    scan
}

/// Returns the `Filter` operators on a scan subtree's single-child spine,
/// outermost first.
///
/// The sibling of [`argument_leaf_of`]: whatever the spine carried has to come
/// along when the subtree is pruned and rebuilt. This pass used to re-derive an
/// inline-attr filter from the rebuilt node's own `attrs`, but a MATCH
/// pattern's attrs are stripped once the planner has lowered them, so these
/// `Filter` nodes are now the predicate's only representation. Dropping one
/// drops the predicate — `MATCH (b:B) WHERE b.rn IN [..] MATCH (b)-[:H]->(c:C)`
/// stitches clause 1's `Filter → NodeByLabelScan` in as the traverse's child,
/// and this pass prunes and rebuilds it.
fn filters_of(
    plan: &DynTree<IR>,
    idx: NodeIdx<Dyn<IR>>,
) -> Vec<IR> {
    let mut filters = vec![];
    let mut node = plan.node(idx);
    loop {
        if matches!(node.data(), IR::Filter(_)) {
            filters.push(node.data().clone());
        }
        if node.num_children() != 1 {
            return filters;
        }
        node = node.child(0);
    }
}

/// Returns the `Argument` leaf of a scan subtree, if it has one.
///
/// `add_argument_to_leaves` attaches an `Argument` *below* the leaf scan of a
/// correlated sub-plan, and this pass builds the same shape itself, so a
/// planner-scan subtree can look like
/// `Filter → IncludePending → Scan → Argument`. Whenever such a subtree is
/// pruned and rebuilt the leaf has to come along: without it the rebuilt scan
/// stops replaying outer rows and the sub-plan loses its correlation (and
/// row multiplicity).
fn argument_leaf_of(
    plan: &DynTree<IR>,
    idx: NodeIdx<Dyn<IR>>,
) -> Option<IR> {
    let mut node = plan.node(idx);
    loop {
        if let IR::Argument(_) = node.data() {
            return Some(node.data().clone());
        }
        if node.num_children() != 1 {
            return None;
        }
        node = node.child(0);
    }
}

/// Returns true if `idx` sits inside the match branch (last child) of the
/// nearest enclosing `Merge`. Scans inserted there must be wrapped with
/// `IncludePending`, mirroring what the planner does for its own scans.
fn in_merge_match_branch(
    plan: &DynTree<IR>,
    idx: NodeIdx<Dyn<IR>>,
) -> bool {
    let mut current = plan.node(idx);
    while let Some(parent) = current.parent() {
        if matches!(parent.data(), IR::Merge { .. }) {
            return current.sibling_idx() == parent.num_children() - 1;
        }
        current = parent;
    }
    false
}

/// Returns true if the subtree rooted at `idx` is a planner-added scan: zero
/// or more single-child `Filter` / `IncludePending` wrappers terminating in an
/// `AllNodeScan` or `NodeByLabelScan` — the exact shape [`make_scan_subtree`]
/// (plus `IncludePending` wrapping) produces. A `Filter` wrapping an
/// outer-context operator (e.g. `ExpandInto`, another traversal) must NOT
/// match: pruning it would drop part of the query.
fn is_planner_scan_subtree(
    plan: &DynTree<IR>,
    idx: NodeIdx<Dyn<IR>>,
) -> bool {
    let mut node = plan.node(idx);
    loop {
        match node.data() {
            IR::AllNodeScan(_) | IR::NodeByLabelScan { .. } => return true,
            IR::Filter(_) | IR::IncludePending { .. } if node.num_children() == 1 => {
                node = node.child(0);
            }
            _ => return false,
        }
    }
}

/// Returns the alias id of the scan at the bottom of a planner-added scan
/// subtree (the shape [`is_planner_scan_subtree`] accepts), or `None` when
/// `idx` does not root such a subtree.
fn planner_scan_alias(
    plan: &DynTree<IR>,
    idx: NodeIdx<Dyn<IR>>,
) -> Option<VarKey> {
    let mut node = plan.node(idx);
    loop {
        match node.data() {
            IR::AllNodeScan(n) | IR::NodeByLabelScan { node: n, .. } => {
                return Some(n.alias.key());
            }
            IR::Filter(_) | IR::IncludePending { .. } if node.num_children() == 1 => {
                node = node.child(0);
            }
            _ => return None,
        }
    }
}

/// Returns the index of the scan at the bottom of a planner-added scan subtree
/// (the shape [`is_planner_scan_subtree`] accepts), or `None` when `idx` does
/// not root such a subtree.
fn planner_scan_idx(
    plan: &DynTree<IR>,
    idx: NodeIdx<Dyn<IR>>,
) -> Option<NodeIdx<Dyn<IR>>> {
    let mut node = plan.node(idx);
    loop {
        match node.data() {
            IR::AllNodeScan(_) | IR::NodeByLabelScan { .. } => return Some(node.idx()),
            IR::Filter(_) | IR::IncludePending { .. } if node.num_children() == 1 => {
                node = node.child(0);
            }
            _ => return None,
        }
    }
}

/// Creates a new `QueryRelationship` with from and to swapped.
fn swap_relationship(
    rel: &Arc<QueryRelationship<ArcStr, ArcStr, Variable>>,
    new_from: Arc<QueryNode<ArcStr, Variable>>,
    new_to: Arc<QueryNode<ArcStr, Variable>>,
) -> Arc<QueryRelationship<ArcStr, ArcStr, Variable>> {
    let mut swapped = QueryRelationship::new(
        rel.alias.clone(),
        rel.types.clone(),
        rel.attrs.clone(),
        new_from,
        new_to,
        rel.bidirectional,
        rel.min_hops,
        rel.max_hops,
    );
    swapped.all_shortest_paths = rel.all_shortest_paths;
    Arc::new(swapped)
}

/// Adds the `VarKey` of the variables a projection or a known
/// `Argument` writes, and nothing it merely reads: a copy `(old, new)` writes
/// `new`, and an aggregation writes its `names` and the `new` of its
/// projections. The one list [`collect_output_pairs`] and
/// [`collect_output_aliases`] both start from, so they cannot disagree about
/// what an operator outputs.
fn projected_outputs(
    ir: &IR,
    out: &mut HashSet<VarKey>,
) {
    match ir {
        IR::Project { exprs, copies } => {
            out.extend(exprs.iter().map(|(v, _)| v.key()));
            out.extend(copies.iter().map(|(_, new)| new.key()));
        }
        IR::Aggregate {
            names, projections, ..
        } => {
            out.extend(names.iter().map(Variable::key));
            out.extend(projections.iter().map(|(_, new)| new.key()));
        }
        IR::Argument(Some(vars)) => out.extend(vars.iter().copied()),
        _ => {}
    }
}

/// Adds the `VarKey` of the variables an IR node outputs through a
/// projection or a known `Argument`; the scope-aware counterpart of
/// [`collect_output_aliases`] for the operators `get_variables` does not cover.
/// A copy's source is listed as well: it is carried, and the pair keeps its
/// scope, so it cannot be mistaken for a variable of the chain.
fn collect_output_pairs(
    ir: &IR,
    out: &mut HashSet<VarKey>,
) {
    projected_outputs(ir, out);
    match ir {
        IR::Project { copies, .. } => {
            out.extend(copies.iter().map(|(old, _)| old.key()));
        }
        IR::Aggregate { projections, .. } => {
            out.extend(projections.iter().map(|(old, _)| old.key()));
        }
        _ => {}
    }
}

/// Collects output variable alias IDs from an IR node.
/// Used to detect which variables a child operator provides.
fn collect_output_aliases(ir: &IR) -> HashSet<u32> {
    let mut aliases = HashSet::new();
    match ir {
        IR::AllNodeScan(n) | IR::NodeByLabelScan { node: n, .. } => {
            aliases.insert(n.alias.id);
        }
        IR::NodeByIndexScan { node, .. }
        | IR::NodeByLabelAndIdScan { node, .. }
        | IR::NodeByIdSeek { node, .. } => {
            aliases.insert(node.alias.id);
        }
        IR::NodeByFulltextScan { node, score, .. } => {
            aliases.insert(node.id);
            if let Some(s) = score {
                aliases.insert(s.id);
            }
        }
        // Only the id is kept, and only of what the operator writes: ids are
        // per-scope, so a copy's source (a variable of the scope before the
        // projection) must not stand for a variable of the chain. This set
        // feeds `score_endpoint`'s `bound_vars`, a preference heuristic that
        // never decides plan validity; the scope-sensitive decision (whether
        // an `Argument` or a projection is transparent) compares full pairs.
        IR::Project { .. } | IR::Aggregate { .. } | IR::Argument(Some(_)) => {
            let mut outputs = HashSet::new();
            projected_outputs(ir, &mut outputs);
            aliases.extend(outputs.into_iter().map(|key| key.id));
        }
        IR::Unwind { var, .. } => {
            aliases.insert(var.id);
        }
        _ => {}
    }
    aliases
}

/// Computes the structural path (sequence of sibling indices from the root) to
/// the node at `idx`. Unlike a [`NodeIdx`], a path is immune to the tree's
/// `Auto` memory-reclaim reorganization that can occur after node removals, so
/// it can be used to re-resolve a node after the tree has been mutated.
fn node_path(
    plan: &DynTree<IR>,
    idx: NodeIdx<Dyn<IR>>,
) -> Vec<usize> {
    let mut path = Vec::new();
    let mut current = plan.node(idx);
    while let Some(parent) = current.parent() {
        path.push(current.sibling_idx());
        current = parent;
    }
    path.reverse();
    path
}

/// Re-resolves a structural path produced by [`node_path`] back into a fresh
/// [`NodeIdx`] for the current tree. Returns `None` if the path no longer
/// corresponds to an existing node (e.g. the structure changed beneath it).
fn resolve_path(
    plan: &DynTree<IR>,
    path: &[usize],
) -> Option<NodeIdx<Dyn<IR>>> {
    let mut node = plan.root();
    for &pos in path {
        node = node.get_child(pos)?;
    }
    Some(node.idx())
}

/// Whether `node`'s subtree contains an `Argument(None)` whose rows still
/// reach `node`'s output.
///
/// `Argument(None)` is opaque about which variables it carries, so one that
/// feeds the output means the subtree may bind anything. A `Project` or an
/// `Aggregate` ends that: its output holds exactly its own targets (a `WITH`
/// or `RETURN` list, a grouping key, an aggregate, a hidden-variable copy),
/// so an `Argument` beneath it, such as the one a `CALL {}` body starts from,
/// supplies rows to the projection and nothing past it. Without the cut, a
/// `CALL {}` anywhere under `WITH x, count(*)` made every later `MATCH` look
/// as if its endpoints might already be bound, so no scan was planned for a
/// variable that is new in that `MATCH` and the runtime read whatever a
/// dropped variable had left in its slot.
fn carries_opaque_argument(node: &DynNode<IR>) -> bool {
    match node.data() {
        IR::Argument(None) => true,
        IR::Project { .. } | IR::Aggregate { .. } => false,
        _ => node.children().any(|child| carries_opaque_argument(&child)),
    }
}

impl Optimizer {
    /// Does the subtree *beneath* `scan_idx` provably bind `alias`?
    ///
    /// `Argument(None)` is opaque about which variables it carries, so its presence
    /// anywhere below makes the answer unknown and this reports `false` — the
    /// caller then leaves the plan alone.
    fn child_subtree_binds(
        &mut self,
        scan_idx: NodeIdx<Dyn<IR>>,
        alias: &Variable,
    ) -> bool {
        use crate::runtime::runtime::GetVariables;
        let mut binds = false;
        for child in self.plan.node(scan_idx).children() {
            for ir in child.walk_with(&mut self.traverser) {
                if matches!(ir, IR::Argument(None)) {
                    return false;
                }
            }
            // `id` alone is ambiguous: it is an index into its own scope's env, so
            // the same number names different variables in different scopes.
            if child.get_variables().iter().any(|v| v.key() == alias.key()) {
                binds = true;
            }
        }
        binds
    }
}

/// Whether anything below the planner scan at `scan_idx` may bind `alias`:
/// one of its children binds it, or contains an `Argument(None)`, which is
/// opaque about what it carries. Unlike `child_subtree_binds`, an opaque
/// `Argument` counts as binding, since the caller is about to scan `alias`
/// on top of these children and must not rebind it.
fn subtree_may_bind(
    plan: &DynTree<IR>,
    scan_idx: NodeIdx<Dyn<IR>>,
    alias: &Variable,
) -> bool {
    use crate::runtime::runtime::GetVariables;
    plan.node(scan_idx).children().any(|child| {
        child
            .walk::<Bfs>()
            .any(|ir| matches!(ir, IR::Argument(None)))
            || child.get_variables().iter().any(|v| v.key() == alias.key())
    })
}

impl Optimizer {
    /// Picks which endpoint of a leaf `CondVarLenTraverse` to scan.
    ///
    /// The planner always scans the pattern's `from` endpoint. When `to` is the
    /// more selective one (labeled, or filtered by inline attributes / a `WHERE`
    /// predicate) scanning it instead is cheaper: `CondVarLenTraverseOp` sees a
    /// bound `to` with an unbound `from` and walks the relationship backwards, so
    /// the pattern still binds exactly the same rows. This mirrors what the
    /// `CondTraverse` chain logic does, and matches FalkorDB C — which likewise
    /// only reverses on selectivity, never on label cardinality.
    fn select_var_len_scan_node(
        &mut self,
        graph: &Graph,
    ) {
        // Paths rather than `NodeIdx`es, and deepest-first, for the same reason
        // `select_scan_node` uses them: `prune` can reorganize the tree.
        let mut vlt_paths = Vec::new();
        for idx in self.plan.root().indices_with(&mut self.traverser) {
            if matches!(self.plan.node(idx).data(), IR::CondVarLenTraverse { .. }) {
                vlt_paths.push(node_path(&self.plan, idx));
            }
        }
        vlt_paths.sort_by_key(|p| std::cmp::Reverse(p.len()));

        for path in vlt_paths {
            let Some(idx) = resolve_path(&self.plan, &path) else {
                continue;
            };
            let node = self.plan.node(idx);
            let IR::CondVarLenTraverse {
                relationship,
                expand_into,
                ..
            } = node.data()
            else {
                continue;
            };
            // Nothing to choose between: both endpoints are already bound, both
            // ends are the same variable, or the runtime has no backwards walk for
            // this pattern (allShortestPaths).
            if *expand_into
                || relationship.all_shortest_paths != AllShortestPaths::No
                || relationship.from.alias.id == relationship.to.alias.id
            {
                continue;
            }
            // The edge attributes are evaluated per edge, before the walk binds
            // anything: one that reads an endpoint sees it bound only when that
            // end is the one scanned (or bound by an input). Dropping the `from`
            // scan unbinds `from`; rescanning `to` flips which end is bound.
            let attr_vars = collect_expr_scoped_variables(&relationship.attrs);
            let attrs_read_from = attr_vars.contains(&relationship.from.alias.key());
            let attrs_read_to = attr_vars.contains(&relationship.to.alias.key());
            // Only rewrite when the planner put its own scan for `from` here.
            if node.num_children() != 1 {
                continue;
            }
            let child_idx = node.child(0).idx();
            if planner_scan_alias(&self.plan, child_idx) != Some(relationship.from.alias.key()) {
                continue;
            }
            let from = relationship.from.clone();
            let to = relationship.to.clone();

            // Non-leaf case: something below the planner's `from` scan may already
            // bind `to`. Then no scan is needed on either endpoint — dropping the
            // planner's scan leaves `to` bound and `from` free, and
            // `CondVarLenTraverseOp` walks the relationship backwards from that one
            // bound endpoint (`reversed`), enforcing `from`'s labels as the
            // destination filter. Keeping the scan instead seeds the DFS with every
            // node carrying `from`'s label, once per input row.
            //
            // This is the same decision `select_scan_node` makes for `CondTraverse`
            // chains via `bound_vars`, except the binding here sits *below* the
            // planner's scan rather than being the immediate child, so it has to be
            // looked for one level deeper.
            let filtered_vars = self.collect_filtered_vars(idx);

            // `planner_scan_alias` looks through `Filter` (inline attrs) and
            // `IncludePending` (MERGE) wrappers, so the scan to drop is not
            // necessarily `child_idx`. The whole wrapper chain goes with it, and
            // neither kind of wrapper can simply be discarded:
            //  - `IncludePending` carries MERGE pending-node visibility that has
            //    nowhere else to live;
            //  - a `Filter` there is now a predicate's only representation. This
            //    used to be allowed when the endpoint's inline attrs were also
            //    emitted as a duplicate Filter above the traverse, and the test was
            //    written against `attrs`. The planner lowers those attrs and strips
            //    them now, so an `attrs`-based test is vacuously true and would wave
            //    the drop through. Refuse the rewrite instead: dropping the scan is
            //    an optimization, and losing a predicate is not a trade worth making.
            let scan_idx = planner_scan_idx(&self.plan, child_idx)
                .expect("planner_scan_alias matched, so a scan is there");
            let (has_filter, has_include_pending) = {
                let mut node = self.plan.node(child_idx);
                let (mut filter, mut include_pending) = (false, false);
                while node.idx() != scan_idx {
                    match node.data() {
                        IR::Filter(_) => filter = true,
                        IR::IncludePending { .. } => include_pending = true,
                        _ => {}
                    }
                    node = node.child(0);
                }
                (filter, include_pending)
            };
            let wrapper_ok = !has_filter && !has_include_pending;
            if wrapper_ok && !attrs_read_from && self.child_subtree_binds(scan_idx, &to.alias) {
                let kept: Vec<DynTree<IR>> = self
                    .plan
                    .node(scan_idx)
                    .children()
                    .map(|c| c.clone_as_tree())
                    .collect();
                // Only rewrite when the scan actually has something under it; a
                // childless planner scan is the leaf case handled below.
                if !kept.is_empty() {
                    self.plan.node_mut(child_idx).prune();
                    let idx = resolve_path(&self.plan, &path)
                        .expect("pruning a child never changes the parent's path");
                    for t in kept {
                        self.plan.node_mut(idx).push_child_tree(t);
                    }
                    continue;
                }
            }

            if attrs_read_from || attrs_read_to {
                continue;
            }
            // A correlated sub-plan may already bind `to` from its outer context;
            // scanning it here would rebind it. `Argument(None)` is opaque about
            // what it carries, so treat it as binding everything.
            let argument = argument_leaf_of(&self.plan, child_idx);
            match &argument {
                Some(IR::Argument(None)) => continue,
                Some(IR::Argument(Some(vars))) if vars.contains(&to.alias.key()) => {
                    continue;
                }
                _ => {}
            }
            // A `Filter` in the wrapper chain is an earlier clause's predicate: the
            // planner no longer emits one around its own scan, so this is outer
            // context that happens to start with a scan of `from`. Rebuilding the
            // chain would drop the predicate (`MATCH (a) WHERE a.id = 99
            // MATCH (a)-[:R*1..2]->(b:B {id: 1})`).
            if has_filter {
                continue;
            }
            // The new scan of `to` sits on top of everything kept below, so if
            // that already binds `to` (an earlier clause, or a pattern predicate's
            // `SemiApply` that scans it: `MATCH (b:B) WHERE (b)-[:X]->()
            // MATCH (a)-[:R*1..2]->(b:B)`), the scan would rebind it for every
            // input row and lose the correlation. The non-leaf rewrite above
            // handles a provable binding; anything it could not prove stays as
            // planned.
            if subtree_may_bind(&self.plan, scan_idx, &to.alias) {
                continue;
            }
            // Whatever sits below the scan feeds it rows (an earlier clause, an
            // `UNWIND`, an `Argument`): the new scan keeps all of it, so their
            // multiplicity and bindings survive the reversal.
            let kept: Vec<DynTree<IR>> = self
                .plan
                .node(scan_idx)
                .children()
                .map(|c| c.clone_as_tree())
                .collect();

            // This used to refuse the reversal unless every endpoint carrying
            // inline attrs also had a Filter above the traverse — a cross-check
            // that the two representations agreed. There is only one representation
            // now: the planner lowers the attrs and strips them, so the check could
            // only ever be vacuously true. Replacing the scan subtree still cannot
            // lose the predicate, because it lives in a Filter above this traverse
            // and `push_filters_down` lands it back on the new scan.
            let bound = HashSet::new();
            let (from_score, _, _, _) = score_endpoint(&from, &filtered_vars, &bound, graph);
            let (to_score, _, _, _) = score_endpoint(&to, &filtered_vars, &bound, graph);
            // A tie keeps the pattern's own direction.
            if !walk_scans_to_endpoint(from_score, to_score) {
                continue;
            }

            let in_merge = in_merge_match_branch(&self.plan, idx);
            let mut scan = if to.labels.is_empty() {
                DynTree::new(IR::AllNodeScan(to.clone()))
            } else {
                DynTree::new(IR::NodeByLabelScan { node: to.clone() })
            };
            for t in kept {
                let root_idx = scan.root().idx();
                scan.node_mut(root_idx).push_child_tree(t);
            }
            if in_merge {
                scan = tree!(IR::IncludePending { node: to }, scan);
            }

            self.plan.node_mut(child_idx).prune();
            let idx = resolve_path(&self.plan, &path)
                .expect("pruning a child never changes the parent's path");
            self.plan.node_mut(idx).push_child_tree(scan);
        }
    }
}

/// Selects the optimal scan node for leaf `CondTraverse` operators.
///
/// For each bottom-of-chain CondTraverse (leaf or with a non-CT child),
/// determines the best endpoint to scan from based on: (1) bound variables
/// from child, (2) filter presence, (3) label presence, (4) label cardinality.
/// Adds a `NodeByLabelScan` or `AllNodeScan` child for leaf chains, and
/// optionally swaps from/to with `transposed=true` if the better endpoint is
/// at the other end.
///
/// For chains of CondTraverse operators, walks up to find the best endpoint
/// across the entire chain. If the best endpoint is not at the bottom, reverses
/// the chain direction.
impl Optimizer {
    pub(super) fn select_scan_node(
        &mut self,
        graph: &Graph,
    ) {
        // Collect all bottom-of-chain CondTraverse nodes as structural paths.
        // A "bottom CT" is a CT that either has no children (leaf) or whose
        // only child is not a CT (e.g., Project, AllNodeScan).
        //
        // We record paths rather than `NodeIdx`es because processing one chain
        // mutates the tree (prune / push_child_tree). Those removals can trigger
        // orx-tree's `Auto` memory-reclaim reorganization, which invalidates any
        // previously-collected `NodeIdx` for nodes that are still in the tree.
        // A structural path is re-resolved against the live tree just before use.
        //
        // Paths are processed deepest-first so that a processed chain's local
        // mutations (which only ever affect its own subtree) never shift the path
        // of a not-yet-processed, shallower chain.
        let mut bottom_ct_paths = Vec::new();
        for idx in self.plan.root().indices_with(&mut self.traverser) {
            let node = self.plan.node(idx);
            if !matches!(node.data(), IR::CondTraverse { .. }) {
                continue;
            }
            if node.num_children() == 0 {
                bottom_ct_paths.push(node_path(&self.plan, idx));
                continue;
            }
            if node.num_children() != 1 {
                continue;
            }
            // Walk through single-child Filter nodes to find the real child.
            let mut child = node.child(0);
            while matches!(child.data(), IR::Filter(_)) && child.num_children() == 1 {
                child = child.child(0);
            }
            if !matches!(child.data(), IR::CondTraverse { .. }) {
                bottom_ct_paths.push(node_path(&self.plan, idx));
            }
        }
        bottom_ct_paths.sort_by_key(|p| std::cmp::Reverse(p.len()));

        for path in bottom_ct_paths {
            // Re-resolve the path against the (possibly mutated) live tree. Skip if
            // the node no longer exists or is no longer a CondTraverse.
            let Some(bottom_idx) = resolve_path(&self.plan, &path) else {
                continue;
            };
            if !matches!(self.plan.node(bottom_idx).data(), IR::CondTraverse { .. }) {
                continue;
            }
            let is_leaf = self.plan.node(bottom_idx).num_children() == 0;
            // Detect if the child is a planner-added scan (not an outer-context op).
            let has_planner_scan = !is_leaf && {
                let child_idx = self.plan.node(bottom_idx).child(0).idx();
                is_planner_scan_subtree(&self.plan, child_idx)
            };
            // Treat CTs with planner-added scans like leaf CTs for scan selection.
            let effectively_leaf = is_leaf || has_planner_scan;

            // Walk up the chain of CondTraverse nodes to collect all endpoints.
            // The walk skips single-child Filter nodes between CTs (these are
            // inline attribute filters on destination nodes).
            let mut chain: Vec<NodeIdx<Dyn<IR>>> = vec![bottom_idx];
            {
                let mut current = bottom_idx;
                while let Some(parent) = self.plan.node(current).parent() {
                    if matches!(parent.data(), IR::CondTraverse { .. }) {
                        chain.push(parent.idx());
                        current = parent.idx();
                    } else if matches!(parent.data(), IR::Filter(_)) && parent.num_children() == 1 {
                        // Skip single-child Filter between CTs, but check if
                        // its parent is a CT to continue the chain.
                        let filter_idx = parent.idx();
                        if let Some(grandparent) = self.plan.node(filter_idx).parent()
                            && matches!(grandparent.data(), IR::CondTraverse { .. })
                        {
                            chain.push(grandparent.idx());
                            current = grandparent.idx();
                            continue;
                        }
                        break;
                    } else {
                        break;
                    }
                }
            }

            // Collect filtered variables from Filter ancestors above the chain.
            let top_of_chain = *chain.last().unwrap();
            let filtered_vars = self.collect_filtered_vars(top_of_chain);

            // For non-leaf chains, detect bound variables from the child.
            // Only consider vars as "bound" if they come from an outer context
            // (Project, Aggregate, Argument, etc.), NOT from scan children
            // added by the planner — those just provide starting nodes.
            let bound_vars = if is_leaf {
                HashSet::new()
            } else {
                let child_idx = self.plan.node(bottom_idx).child(0).idx();
                let child_data = self.plan.node(child_idx).data();
                match child_data {
                    IR::AllNodeScan(_)
                    | IR::NodeByLabelScan { .. }
                    | IR::NodeByIndexScan { .. }
                    | IR::NodeByLabelAndIdScan { .. }
                    | IR::Filter(_) => HashSet::new(),
                    _ => collect_output_aliases(child_data),
                }
            };

            // If the child is an Argument with a known bound-var set, capture the
            // set: when it binds none of the chain's endpoints, the Argument only
            // replays outer rows for correlation/multiplicity and a scan can be
            // inserted between the CT and the Argument.
            let child_argument_vars: Option<Vec<VarKey>> = if is_leaf {
                None
            } else {
                match self.plan.node(bottom_idx).child(0).data() {
                    IR::Argument(Some(vars)) => Some(vars.clone()),
                    _ => None,
                }
            };

            // Collect all candidate endpoints from the chain.
            // Each endpoint is (node, chain_position, is_from).
            // chain_position 0 = bottom, higher = closer to root.
            let mut candidates: Vec<(Arc<QueryNode<ArcStr, Variable>>, usize, bool)> = vec![];

            // Track which alias IDs we've already seen to avoid duplicates
            // (a node that is the `to` of one CT and `from` of the next).
            let mut seen_aliases = HashSet::new();

            for (pos, &ct_idx) in chain.iter().enumerate() {
                if let IR::CondTraverse { relationship, .. } = self.plan.node(ct_idx).data() {
                    if seen_aliases.insert(relationship.from.alias.id) {
                        candidates.push((relationship.from.clone(), pos, true));
                    }
                    if seen_aliases.insert(relationship.to.alias.id) {
                        candidates.push((relationship.to.clone(), pos, false));
                    }
                }
            }

            // The Argument is "transparent" when it provably binds none of the
            // chain's endpoint variables. Treat the CT like a leaf then: a scan
            // will be inserted with the Argument re-attached beneath it.
            let arg_transparent = child_argument_vars.as_ref().is_some_and(|vars| {
                candidates
                    .iter()
                    .all(|(node, _, _)| !vars.contains(&node.alias.key()))
            });
            // The same holds for any other outer-context child (an `Unwind`, a
            // `Project`, an earlier clause's plan) that provably binds none of the
            // chain's endpoints or edges: it only supplies rows. Leaving it as the
            // chain's child makes the bottom traverse enumerate every edge of its
            // type once per such row, however selective the endpoint is
            // (`UNWIND $ids AS i MATCH (d:L {id: i})-[r:R]->() ...`), so the scan
            // goes between the traverse and that child instead, as it does for a
            // bare `Argument`. The child rides beneath the new scan.
            //
            // A chain with no label and no predicate on any endpoint keeps the
            // edge-driven plan: a scan per row would cost every node, where the
            // bare traverse costs only the edges of its type.
            let constrained = candidates
                .iter()
                .any(|(node, _, _)| score_endpoint(node, &filtered_vars, &bound_vars, graph).0 > 0);
            let transparent_child: Option<DynTree<IR>> =
                if is_leaf || has_planner_scan || arg_transparent || !constrained {
                    None
                } else {
                    let child = self.plan.node(bottom_idx).child(0);
                    let opaque = carries_opaque_argument(&child);
                    // Everything the child binds or carries, as (id, scope) pairs:
                    // its own variables plus every operator's outputs (a known
                    // `Argument`'s bindings, a `Project`/`Aggregate`'s aliases), so
                    // a wrapped or projected endpoint is never mistaken for a bare
                    // row source. Scope-aware, since a variable the child dropped
                    // can share its id with a chain alias in a later scope.
                    let mut bound_here: HashSet<VarKey> =
                        child.get_variables().iter().map(Variable::key).collect();
                    for ir in child.walk::<Bfs>() {
                        collect_output_pairs(ir, &mut bound_here);
                    }
                    let binds_chain = |alias: &Variable| bound_here.contains(&alias.key());
                    let chain_aliases_bound = chain.iter().any(|&ct_idx| {
                    matches!(
                        self.plan.node(ct_idx).data(),
                        IR::CondTraverse { relationship, .. } if binds_chain(&relationship.alias)
                    )
                });
                    (!opaque
                        && !chain_aliases_bound
                        && !candidates
                            .iter()
                            .any(|(node, _, _)| binds_chain(&node.alias)))
                    .then(|| child.clone_as_tree())
                };
            let arg_transparent = arg_transparent || transparent_child.is_some();
            let effectively_leaf = effectively_leaf || arg_transparent;
            // Any scan this pass builds inside a MERGE match branch must see
            // in-flight mutations, mirroring the planner's
            // set_include_pending_on_scans. This depends only on where the
            // traversal sits, never on why we are rebuilding the scan: the
            // non-transparent paths below also replace planner-added scan
            // subtrees (which may already carry IncludePending), and rebuilding
            // one without the wrapper would silently stop it observing pending
            // mutations.
            let in_merge = in_merge_match_branch(&self.plan, bottom_idx);
            // The Argument leaf to re-attach beneath any scan that replaces it.
            let make_argument = || {
                transparent_child
                    .clone()
                    .unwrap_or_else(|| tree!(IR::Argument(child_argument_vars.clone())))
            };

            // Score each candidate and find the best.
            let best = candidates.iter().max_by(|a, b| {
                let (score_a, eq_a, late_a, card_a) =
                    score_endpoint(&a.0, &filtered_vars, &bound_vars, graph);
                let (score_b, eq_b, late_b, card_b) =
                    score_endpoint(&b.0, &filtered_vars, &bound_vars, graph);
                score_a
                    .cmp(&score_b)
                    // Equally constrained: an equality-pinned endpoint is the
                    // more selective start (and the one an index can seek).
                    .then_with(|| eq_a.cmp(&eq_b))
                    // Equally constrained: prefer the one whose predicate runs last
                    // today, since scanning from it moves that filter to the front.
                    .then_with(|| late_a.cmp(&late_b))
                    .then_with(|| card_b.cmp(&card_a)) // lower cardinality = better
                    // Prefer leaf position (0) and `from` side to preserve
                    // the original traversal direction when all else is equal.
                    .then_with(|| b.1.cmp(&a.1)) // lower chain pos = better
                    .then_with(|| {
                        // Prefer is_from=true (original `from` node)
                        a.2.cmp(&b.2)
                    })
            });

            let Some((best_node, best_pos, best_is_from)) = best.cloned() else {
                continue;
            };

            // Determine if we need to reverse the chain.
            // The best endpoint should become the `from` of the bottom CT.
            let need_swap = if best_pos == 0 {
                // Best is at the bottom CT. Swap only if it's the `to`.
                !best_is_from
            } else {
                // Best is at a parent CT. Need to reverse the chain.
                true
            };

            // Collect relationship data from each CT in the chain (bottom to root).
            let mut rels: Vec<(
                Arc<QueryRelationship<ArcStr, ArcStr, Variable>>,
                bool,
                Vec<u32>,
            )> = Vec::new();
            // Also collect Filter nodes between CTs (keyed by destination alias).
            // These are inline attribute filters on destination nodes.
            let mut inter_ct_filters: Vec<(usize, DynTree<IR>)> = Vec::new();
            let mut rels_snapshot: Vec<(Arc<QueryRelationship<ArcStr, ArcStr, Variable>>, bool)> =
                Vec::new();
            for (i, &ct_idx) in chain.iter().enumerate() {
                if let IR::CondTraverse {
                    relationship,
                    emit_relationship,
                    sibling_edges,
                    ..
                } = self.plan.node(ct_idx).data()
                {
                    rels.push((
                        relationship.clone(),
                        *emit_relationship,
                        sibling_edges.clone(),
                    ));
                }
                // The arrangement as it stands, to compare the computed one against.
                if let IR::CondTraverse {
                    relationship,
                    transposed,
                    ..
                } = self.plan.node(ct_idx).data()
                {
                    rels_snapshot.push((relationship.clone(), *transposed));
                }
                // Collect Filter nodes between this CT and the next CT in chain.
                if i < chain.len() - 1 {
                    let next_ct_idx = chain[i + 1];
                    // Walk from next_ct -> ... -> current_ct, collect Filters.
                    let mut walk = self.plan.node(next_ct_idx).child(0).idx();
                    while walk != ct_idx {
                        // Clone just the Filter node (without its children)
                        if let IR::Filter(expr) = self.plan.node(walk).data() {
                            inter_ct_filters.push((i, tree!(IR::Filter(expr.clone()))));
                        }
                        if self.plan.node(walk).num_children() > 0 {
                            walk = self.plan.node(walk).child(0).idx();
                        } else {
                            break;
                        }
                    }
                }
            }

            // Detach existing child of the bottom CT (if non-leaf) for reattachment,
            // but only if it's NOT a planner-added scan or a transparent
            // Argument (those get replaced by a new scan for best_node). When
            // it is replaced, carry over any Argument leaf it held.
            let mut preserved_argument = None;
            // Filters on the discarded subtree's spine, re-attached above the
            // re-ordered hops — see the single-CT path for why they cannot ride
            // along inside the new scan subtree.
            let mut salvaged_filters = vec![];
            let existing_child = if is_leaf {
                None
            } else {
                let child_idx = self.plan.node(bottom_idx).child(0).idx();
                let child_is_planner_scan = is_planner_scan_subtree(&self.plan, child_idx);
                if child_is_planner_scan || arg_transparent {
                    preserved_argument = if arg_transparent {
                        Some(make_argument())
                    } else {
                        argument_leaf_of(&self.plan, child_idx).map(|ir| tree!(ir))
                    };
                    salvaged_filters = if child_is_planner_scan {
                        filters_of(&self.plan, child_idx)
                    } else {
                        vec![]
                    };
                    None // Will create a new scan for best_node instead
                } else {
                    Some(self.plan.node_mut(child_idx).clone_as_tree())
                }
            };

            // Order and orient the hops.
            //
            // A hop is runnable only from an endpoint that something below it
            // already binds; a hop with neither endpoint bound stays correct but
            // costs the runtime every edge of the relationship type, once per
            // input row. And `transposed` — "start from `to`" — is a property of
            // a hop, not of the chain: where the pattern branches, as in
            // `(a)-->(b)-->(c), (b)-->(d)`, the two hops leaving `b` run in
            // opposite directions. So neither reversing the chain wholesale nor
            // keeping pattern order describes anything but a simple path.
            //
            // Order greedily instead: repeatedly take a hop with an endpoint
            // already bound, orient it to start from that endpoint, and mark its
            // other end bound. The chain is left alone if no such order exists.
            // `best_node` is bound only by the scan built for it. A kept child gets
            // no such scan, so only what the child binds counts: seeding
            // `best_node` anyway would place a filter on it before the hop that
            // binds it.
            let initial_bound: HashSet<u32> = {
                let mut b = existing_child.as_ref().map_or_else(
                    || HashSet::from([best_node.alias.id]),
                    |child| collect_subtree_variables(&child.root()),
                );
                // The outer subtree moved beneath the new scan binds its
                // variables too (`UNWIND ... AS x` feeding `{id: x}` filters).
                if let Some(outer) = &preserved_argument {
                    let mut outer_ids = collect_subtree_variables(&outer.root());
                    for ir in outer.root().walk::<Bfs>() {
                        outer_ids.extend(collect_output_aliases(ir));
                    }
                    if arg_transparent {
                        // The outer subtree provably binds none of the chain's
                        // variables, so an id it shares with one is a variable it
                        // dropped (ids are reused across scopes): not a binding
                        // the chain's hops may rely on.
                        for (rel, ..) in &rels {
                            for alias in [&rel.alias, &rel.from.alias, &rel.to.alias] {
                                outer_ids.remove(&alias.id);
                            }
                        }
                    }
                    b.extend(outer_ids);
                }
                b
            };
            let mut bound = initial_bound.clone();
            // Hops still to be placed, in pattern order. Each round removes the
            // one it picks, so what is left is both the candidate set and the
            // tiebreak order.
            let mut pending_hops = rels;
            let hop_count = pending_hops.len();
            let mut ordered: Vec<(
                Arc<QueryRelationship<ArcStr, ArcStr, Variable>>,
                bool,
                Vec<u32>,
                bool, // transposed
            )> = Vec::with_capacity(hop_count);
            let mut orderable = true;
            while ordered.len() < hop_count {
                // Among the hops that *can* run next, take the one that
                // constrains the most rather than the one the pattern happened
                // to mention first. Two tiers, mirroring what C's
                // `orderExpressions` achieves with its scored search:
                //
                // 1. a hop whose endpoints are both bound closes a cycle, so it
                //    can only filter rows — never expand them — and belongs
                //    first. (`reduce_expand_into` then turns it into an
                //    `ExpandInto`.)
                // 2. otherwise the hop whose newly bound endpoint scores best
                //    under the same `score_endpoint` used to pick the scan:
                //    bound, then filtered, then labelled, fewest label nodes
                //    breaking ties.
                //
                // Pattern order decides nothing but ties, so a selective hop
                // prunes before an unselective one fans out.
                let pick = pending_hops
                    .iter()
                    .enumerate()
                    .filter_map(|(i, (rel, ..))| {
                        let from_bound = bound.contains(&rel.from.alias.id);
                        let to_bound = bound.contains(&rel.to.alias.id);
                        if !from_bound && !to_bound {
                            return None;
                        }
                        if from_bound && to_bound {
                            // tier 1: cardinality is irrelevant, it cannot grow
                            return Some((i, 1u8, u32::MAX, 0u64));
                        }
                        let dest = if from_bound { &rel.to } else { &rel.from };
                        let (score, _, _, card) =
                            score_endpoint(dest, &filtered_vars, &bound_vars, graph);
                        Some((i, 0u8, score, card))
                    })
                    .max_by(|a, b| {
                        a.1.cmp(&b.1)
                            .then_with(|| a.2.cmp(&b.2))
                            .then_with(|| b.3.cmp(&a.3)) // lower cardinality = better
                            .then_with(|| b.0.cmp(&a.0)) // stable: earlier hop wins ties
                    })
                    .map(|(i, ..)| i);
                // No hop can start from what is bound so far: leave the plan
                // alone rather than emit an operator whose source nothing binds.
                let Some(i) = pick else {
                    orderable = false;
                    break;
                };
                let (rel, emit, edges) = pending_hops.remove(i);
                // Storage direction when `from` is bound (no transpose needed);
                // otherwise start from `to` and let the runtime walk the
                // relationship matrix backwards.
                let (new_rel, transposed) = if bound.contains(&rel.from.alias.id) {
                    (rel, false)
                } else {
                    let swapped = swap_relationship(&rel, rel.to.clone(), rel.from.clone());
                    (swapped, true)
                };
                bound.insert(new_rel.to.alias.id);
                bound.insert(new_rel.alias.id);
                ordered.push((new_rel, emit, edges, transposed));
            }

            // Rebuild only when the arrangement actually changes. Every multi-hop
            // chain goes through the ordering above, so a plan whose order the
            // scoring leaves alone would otherwise be pruned and reconstructed
            // into the shape it already had.
            let order_changed = orderable
                && ordered.len() == rels_snapshot.len()
                && ordered.iter().zip(rels_snapshot.iter()).any(
                    |((new_rel, .., trans), (old, old_trans))| {
                        *trans != *old_trans || !Arc::ptr_eq(new_rel, old)
                    },
                );

            if need_swap && (chain.len() == 1 || best_pos == 0) {
                // Best endpoint is the `to` of the bottom CT.  Swap the bottom
                // CT only — upper CTs in the chain remain unchanged because the
                // shared node (best_node) is still produced into env by the
                // transposed bottom CT and consumed by the next CT's `from`.
                let ct_idx = chain[0];
                if let IR::CondTraverse {
                    relationship,
                    emit_relationship,
                    sibling_edges,
                    ..
                } = self.plan.node(ct_idx).data()
                {
                    let new_from = relationship.to.clone();
                    let new_to = relationship.from.clone();
                    let new_rel = swap_relationship(relationship, new_from, new_to);
                    let emit = *emit_relationship;
                    let edges = sibling_edges.clone();
                    let scan_node = relationship.to.clone();

                    // Check if child is a planner-added scan before mutating, and
                    // capture any Argument leaf it carries so the rebuilt scan
                    // keeps replaying outer rows. Whatever `Filter`s the subtree
                    // carried are salvaged too, for the same reason: it is about to
                    // be discarded, and they may be the predicate's only copy.
                    let (child_is_planner_scan, preserved_argument, salvaged_filters) = if is_leaf {
                        (false, None, vec![])
                    } else {
                        let child_idx = self.plan.node(ct_idx).child(0).idx();
                        let is_scan = is_planner_scan_subtree(&self.plan, child_idx);
                        let arg = if arg_transparent {
                            Some(make_argument())
                        } else if is_scan {
                            argument_leaf_of(&self.plan, child_idx).map(|ir| tree!(ir))
                        } else {
                            None
                        };
                        // Only when the subtree is actually discarded below; if it
                        // is kept, its Filters stay with it.
                        let salvaged = if is_scan {
                            filters_of(&self.plan, child_idx)
                        } else {
                            vec![]
                        };
                        (is_scan, arg, salvaged)
                    };

                    // Remove the old child if it was a planner-added scan or a
                    // transparent Argument (re-attached beneath the new scan).
                    // `prune` can trigger `Auto` memory reclaim, invalidating
                    // every NodeIdx — re-resolve the CT via its structural path
                    // (`path`, which points at chain[0] and is unaffected by
                    // removing its own child).
                    let ct_idx = if child_is_planner_scan || arg_transparent {
                        let child_idx = self.plan.node(ct_idx).child(0).idx();
                        self.plan.node_mut(child_idx).prune();
                        resolve_path(&self.plan, &path)
                            .expect("pruning a child never changes the parent's path")
                    } else {
                        ct_idx
                    };

                    // Reversal moves the scan to the opposite endpoint, so the
                    // salvaged Filters cannot ride along inside the new scan
                    // subtree: they constrain the *old* scan endpoint, which this
                    // traverse now binds rather than scans. Below the traverse
                    // their variable is still unbound. They go back above it, where
                    // it is bound; `push_filters_down` then lowers them as far as
                    // is legal.
                    let scan_subtree =
                        make_scan_subtree(&scan_node, in_merge, preserved_argument, vec![]);

                    let new_ct = IR::CondTraverse {
                        relationship: new_rel,
                        emit_relationship: emit,
                        sibling_edges: edges,
                        transposed: true,
                        chain: Vec::new(),
                        optional: false,
                        bind_relationship: true,
                    };

                    if salvaged_filters.is_empty() {
                        let mut op = self.plan.node_mut(ct_idx);
                        *op.data_mut() = new_ct;
                        if is_leaf || child_is_planner_scan || arg_transparent {
                            op.push_child_tree(scan_subtree);
                        }
                        // else: child is from outer context, keep it.
                    } else {
                        // Non-empty only when the old child was pruned just above,
                        // so this node has no children left to preserve.
                        let mut wrapped = tree!(new_ct, scan_subtree);
                        // Innermost first, so the original nesting order survives.
                        for filter in salvaged_filters.into_iter().rev() {
                            wrapped = tree!(filter, wrapped);
                        }
                        let root = wrapped.root();
                        *self.plan.node_mut(ct_idx).data_mut() = root.data().clone();
                        for child in root.children() {
                            let child_tree: DynTree<IR> = child.clone_as_tree();
                            self.plan.node_mut(ct_idx).push_child_tree(child_tree);
                        }
                    }
                }
            } else if chain.len() > 1 && orderable && (need_swap || order_changed) {
                // Best is at a parent CT (best_pos > 0). Reverse the chain.

                // Inter-CT filters are keyed by the variables they read rather than
                // by their old chain position, so each one lands as soon as its
                // inputs are bound — "as early as possible" survives reordering.
                let mut pending_filters: Vec<(HashSet<u32>, DynTree<IR>)> = inter_ct_filters
                    .into_iter()
                    .map(|(_, filter_tree)| {
                        let vars = match filter_tree.root().data() {
                            IR::Filter(expr) => self.collect_expr_variables(expr),
                            _ => HashSet::new(),
                        };
                        (vars, filter_tree)
                    })
                    .collect();

                // Build the new subtree bottom-up. Nothing below mutates the plan,
                // so an unplaceable filter can still abandon the rewrite.
                let mut subtree = existing_child.unwrap_or_else(|| {
                    make_scan_subtree(&best_node, in_merge, preserved_argument.clone(), vec![])
                });
                if orderable {
                    let mut placed_bound = initial_bound;
                    for (rel, emit, edges, transposed) in ordered {
                        let dest_alias = rel.to.alias.id;
                        let edge_alias = rel.alias.id;
                        subtree = tree!(
                            IR::CondTraverse {
                                relationship: rel,
                                emit_relationship: emit,
                                sibling_edges: edges,
                                transposed,
                                chain: Vec::new(),
                                optional: false,
                                bind_relationship: true,
                            },
                            subtree
                        );
                        placed_bound.insert(dest_alias);
                        placed_bound.insert(edge_alias);
                        let mut f = 0;
                        while f < pending_filters.len() {
                            if pending_filters[f].0.is_subset(&placed_bound) {
                                let (_, filter_tree) = pending_filters.remove(f);
                                subtree = tree!(filter_tree.root().data().clone(), subtree);
                            } else {
                                f += 1;
                            }
                        }
                    }
                    // A filter left over reads something no hop binds; dropping it
                    // would silently widen the match, so abandon the rewrite.
                    if !pending_filters.is_empty() {
                        orderable = false;
                    }
                }
                if !orderable {
                    continue;
                }

                // The hops are re-ordered, so the salvaged predicates' variable is
                // bound somewhere among them rather than by the new scan. Above the
                // whole re-ordered chain is the one place it is certainly bound;
                // `push_filters_down` lowers them from there.
                for filter in salvaged_filters.into_iter().rev() {
                    subtree = tree!(filter, subtree);
                }

                // Replace the chain in the plan. Each `prune` below can trigger
                // `Auto` memory reclaim, invalidating every NodeIdx, so the top
                // CT is re-resolved via its structural path after each removal
                // (its own path is unaffected by removing its descendants).
                let top_path = node_path(&self.plan, *chain.last().unwrap());

                // Detach all children of the top CT (the old chain below it).
                let top_idx = loop {
                    let top_idx = resolve_path(&self.plan, &top_path)
                        .expect("pruning a descendant never changes the ancestor's path");
                    if self.plan.node(top_idx).num_children() == 0 {
                        break top_idx;
                    }
                    let child_idx = self.plan.node(top_idx).child(0).idx();
                    self.plan.node_mut(child_idx).prune();
                };

                // Replace the top CT with the root of the new subtree.
                let new_root = subtree.root();
                *self.plan.node_mut(top_idx).data_mut() = new_root.data().clone();

                // Add children of the new subtree root to the top CT node.
                for child in new_root.children() {
                    let child_tree: DynTree<IR> = child.clone_as_tree();
                    self.plan.node_mut(top_idx).push_child_tree(child_tree);
                }
            } else if effectively_leaf {
                // No swap needed. Add/replace a scan for the current `from` node.
                let ct_idx = chain[0];
                if let IR::CondTraverse { relationship, .. } = self.plan.node(ct_idx).data() {
                    let scan_node = relationship.from.clone();
                    let from_node = relationship.from.clone();
                    let to_node = relationship.to.clone();
                    let new_rel = swap_relationship(relationship, from_node, to_node);

                    if let IR::CondTraverse {
                        emit_relationship,
                        sibling_edges,
                        transposed,
                        ..
                    } = self.plan.node(ct_idx).data()
                    {
                        let emit = *emit_relationship;
                        let edges = sibling_edges.clone();
                        let trans = *transposed;

                        // Remove the old child if it was a planner-added scan or
                        // a transparent Argument (re-attached beneath the new
                        // scan). `prune` can trigger `Auto` memory reclaim,
                        // invalidating every NodeIdx — re-resolve the CT via its
                        // structural path (`path`, which points at chain[0] and
                        // is unaffected by removing its own child).
                        // Capture the pruned subtree's Argument leaf (if any)
                        // before it is dropped, so the rebuilt scan keeps it.
                        let preserved_argument = if arg_transparent {
                            Some(make_argument())
                        } else if has_planner_scan {
                            let child_idx = self.plan.node(ct_idx).child(0).idx();
                            argument_leaf_of(&self.plan, child_idx).map(|ir| tree!(ir))
                        } else {
                            None
                        };
                        // Not a swap, but the pruned scan is not always for the
                        // node the new one scans: an earlier clause stitched in
                        // as this traverse's child scans *its* node (`MATCH (a
                        // {v: 1}) MATCH (a)<-[]-(b {v: 0})` hangs `Filter(a.v) ->
                        // Scan(a)` under a traverse that starts from `b`). When
                        // the node is the same, the Filters go straight back
                        // inside the new subtree, their variable is bound there.
                        // When it is not, that variable is bound only by the
                        // traverse, so they go above it and `push_filters_down`
                        // lowers them as far as is legal. A transparent child is
                        // not discarded: it rides whole beneath the new scan and
                        // keeps its own Filters, so copying them out would run them
                        // twice, the copy above a projection that may have reused
                        // their variable's id (`... WITH i WHERE i > 1 WITH 0 AS z
                        // MATCH (d:L)-[:R]->()` read `z` as `i`).
                        let (salvaged_filters, filters_above) = if has_planner_scan {
                            let child_idx = self.plan.node(ct_idx).child(0).idx();
                            let filters = filters_of(&self.plan, child_idx);
                            if has_planner_scan
                                && planner_scan_alias(&self.plan, child_idx)
                                    .is_some_and(|alias| alias != scan_node.alias.key())
                            {
                                (vec![], filters)
                            } else {
                                (filters, vec![])
                            }
                        } else {
                            (vec![], vec![])
                        };

                        let ct_idx = if has_planner_scan || arg_transparent {
                            let child_idx = self.plan.node(ct_idx).child(0).idx();
                            self.plan.node_mut(child_idx).prune();
                            resolve_path(&self.plan, &path)
                                .expect("pruning a child never changes the parent's path")
                        } else {
                            ct_idx
                        };

                        let scan_subtree = make_scan_subtree(
                            &scan_node,
                            in_merge,
                            preserved_argument,
                            salvaged_filters,
                        );

                        let new_ct = IR::CondTraverse {
                            relationship: new_rel,
                            emit_relationship: emit,
                            sibling_edges: edges,
                            transposed: trans,
                            chain: Vec::new(),
                            optional: false,
                            bind_relationship: true,
                        };

                        if filters_above.is_empty() {
                            let mut op = self.plan.node_mut(ct_idx);
                            *op.data_mut() = new_ct;
                            op.push_child_tree(scan_subtree);
                        } else {
                            // The old child was pruned above, so this node has no
                            // children left to preserve. Innermost first, so the
                            // original nesting order survives.
                            let mut wrapped = tree!(new_ct, scan_subtree);
                            for filter in filters_above.into_iter().rev() {
                                wrapped = tree!(filter, wrapped);
                            }
                            debug_assert_eq!(
                                self.plan.node(ct_idx).num_children(),
                                0,
                                "the old child was pruned above"
                            );
                            let root = wrapped.root();
                            *self.plan.node_mut(ct_idx).data_mut() = root.data().clone();
                            for child in root.children() {
                                let child_tree: DynTree<IR> = child.clone_as_tree();
                                self.plan.node_mut(ct_idx).push_child_tree(child_tree);
                            }
                        }
                    }
                }
            }
            // else: no swap needed and non-leaf — nothing to do, child already attached.
        }

        self.select_var_len_scan_node(graph);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::runtime::functions::Type;
    use crate::runtime::value::Value;

    fn var(
        id: u32,
        scope_id: u32,
    ) -> Variable {
        Variable {
            alias: None,
            id,
            scope_id,
            ty: Type::Any,
        }
    }

    /// An `Argument(None)` under a `Project` or an `Aggregate` feeds that
    /// operator and stops there (a `CALL {}` body below `WITH x, count(*)`);
    /// anywhere else on the path to the output it is opaque.
    #[test]
    fn opaque_argument_stops_at_projections_and_aggregations() {
        let aggregate = IR::Aggregate {
            names: vec![],
            keys: vec![],
            aggregations: vec![],
            projections: vec![],
        };
        let project = IR::Project {
            exprs: vec![],
            copies: vec![],
        };
        let bare = tree!(IR::Argument(None));
        assert!(carries_opaque_argument(&bare.root()));
        let below_filter = tree!(
            IR::Filter(Arc::new(tree!(ExprIR::Constant(Value::Bool(true))))),
            tree!(IR::Argument(None))
        );
        assert!(carries_opaque_argument(&below_filter.root()));
        for barrier in [aggregate, project] {
            let cut = tree!(barrier, tree!(IR::Argument(None)));
            assert!(!carries_opaque_argument(&cut.root()));
        }
    }

    /// The variables a projection writes are the ones a traverse above it can
    /// start from. A copy is `(old, new)` and an aggregation carries its copies
    /// too; both helpers must report the `new` end, whatever the operator.
    #[test]
    fn output_aliases_cover_copies_of_projections_and_aggregations() {
        let (new, old) = (var(7, 1), var(3, 0));
        let project = IR::Project {
            exprs: vec![],
            copies: vec![(old.clone(), new.clone())],
        };
        assert!(collect_output_aliases(&project).contains(&new.id));
        let aggregate = IR::Aggregate {
            names: vec![var(9, 1)],
            keys: vec![],
            aggregations: vec![],
            projections: vec![(old.clone(), new.clone())],
        };
        let aliases = collect_output_aliases(&aggregate);
        assert!(aliases.contains(&new.id), "copy through an aggregation");
        assert!(aliases.contains(&9), "aggregate output");
        // The source of a copy is a variable of the scope before the
        // projection: carried (a pair keeps its scope), but not an output id.
        assert!(!collect_output_aliases(&project).contains(&old.id));
        assert!(!aliases.contains(&old.id));
        // The two helpers agree on every variant that projects: the id helper
        // lists what the scoped one does, less the copies' sources.
        for (ir, source) in [(&project, &old), (&aggregate, &old)] {
            let mut pairs = HashSet::new();
            collect_output_pairs(ir, &mut pairs);
            assert!(pairs.contains(&source.key()), "source carried");
            let ids: HashSet<u32> = pairs
                .iter()
                .filter(|&&p| p != source.key())
                .map(|key| key.id)
                .collect();
            assert_eq!(collect_output_aliases(ir), ids);
        }
    }
}
