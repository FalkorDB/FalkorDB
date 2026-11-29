//! Query plan optimization passes.
//!
//! The optimizer transforms the logical execution plan produced by the planner
//! to improve performance. It applies a fixed sequence of rewrite passes, each
//! making local transformations to the IR tree.
//!
//! ## Pass Ordering
//!
//! Passes run in the following order:
//!
//! ```text
//! Input plan (from Planner)
//!       |
//!       v
//! 1. eliminate_true_filters   -- Remove trivial Filter(true) nodes
//!       |
//!       v
//! 2. select_scan_node         -- Pick the best starting node for traversal
//!       |                        chains, possibly reversing chain direction
//!       v
//! 3. push_filters_down        -- Move Filter conjuncts closer to the
//!       |                        operators that produce their variables
//!       v
//! 4. replace_cartesian_       -- Feed an index-served scan branch of a
//!    with_index_seek              CartesianProduct with the other branches
//!       |
//!       v
//!    replace_cartesian_       -- Convert CartesianProduct + equality
//!    with_hash_join               Filter into ValueHashJoin
//!       |
//!       v
//! 5. absorb_edge_filters_     -- Fold edge-only filters into
//!    into_vlt                     CondVarLenTraverse's per-hop filter
//!       |
//!       v
//! 6. utilize_index            -- Replace NodeByLabelScan + Filter with
//!       |                        NodeByIndexScan when an index exists
//!       v
//! 7. utilize_node_by_id       -- Replace label scan + id() filter with
//!       |                        NodeByLabelAndIdScan or NodeByIdSeek
//!       v
//! Optimized plan
//! ```
//!
//! ## Implementation Pattern
//!
//! Each pass uses a collect-then-iterate loop: collect candidate node indices
//! via a BFS traversal, attempt one transformation, then restart the traversal
//! if the tree structure changed. This avoids issues with invalidated indices
//! after in-place tree mutations.

mod absorb_edge_filters_into_vlt;
mod eliminate_true_filters;
mod fuse_anonymous_traverse;
mod fuse_optional_traverse;
mod push_filters_down;
mod reduce_bound_edge;
mod reduce_count;
mod reduce_expand_into;
mod reduce_var_len_path;
pub(in crate::planner) mod references;
mod reorder_labels;
mod replace_cartesian_with_hash_join;
mod replace_cartesian_with_index_seek;
mod select_scan_node;
mod utilize_index;
mod utilize_node_by_id;

use arcstr::ArcStr;
use std::collections::{HashMap, HashSet};

use orx_tree::{Bfs, DynNode, DynTree, NodeRef, Traversal};

use crate::{
    graph::graph::Graph,
    parser::ast::{ExprIR, QueryNode, VarKey, Variable},
    runtime::value::Value,
};

use super::IR;

use absorb_edge_filters_into_vlt::absorb_edge_filters_into_vlt;
use eliminate_true_filters::eliminate_true_filters;
use fuse_anonymous_traverse::fuse_anonymous_traverse;
use fuse_optional_traverse::fuse_optional_traverse;
use push_filters_down::push_filters_down;
use reduce_bound_edge::reduce_bound_edge;
use reduce_count::reduce_count;
use reduce_expand_into::reduce_expand_into;
use reduce_var_len_path::reduce_var_len_path;
use reorder_labels::reorder_labels;
use replace_cartesian_with_hash_join::replace_cartesian_with_hash_join;
use replace_cartesian_with_index_seek::replace_cartesian_with_index_seek;
use select_scan_node::select_scan_node;
use utilize_index::utilize_index;
use utilize_node_by_id::utilize_node_by_id;

/// Collects all variable IDs referenced in an expression tree, walking with a
/// caller-owned traverser so a pass that calls it per conjunct reuses one queue
/// instead of allocating one per call — the reuse orx-tree documents for
/// repeated walks (`walk_with`).
pub(crate) fn collect_expr_variables_with(
    expr: &DynTree<ExprIR<Variable>>,
    traverser: &mut Bfs,
) -> HashSet<u32> {
    let mut vars = HashSet::new();
    for data in expr.root().walk_with(traverser) {
        if let ExprIR::Variable(var) = data {
            vars.insert(var.id);
        }
    }
    vars
}

/// Collects the `VarKey` of every variable an expression references.
/// Variable ids are only unique within a scope, so callers that mix scopes
/// (a pattern next to a `WHERE` with comprehension variables) key on both.
pub(crate) fn collect_expr_scoped_variables(expr: &DynTree<ExprIR<Variable>>) -> HashSet<VarKey> {
    let mut vars = HashSet::new();
    for idx in expr.root().indices::<Bfs>() {
        if let ExprIR::Variable(var) = expr.node(idx).data() {
            vars.insert(var.key());
        }
    }
    vars
}

/// Collects the `VarKey` of every variable that a top-level `AND`
/// conjunct of `expr` reads on its own: a conjunct over a single variable can
/// run as soon as that variable is bound, one that also reads another
/// (a path, a second node) has to wait for it. A conjunct holding a pattern
/// is left out: the aliases the pattern reads are not in the expression tree.
pub(crate) fn collect_single_variable_conjuncts(
    expr: &DynTree<ExprIR<Variable>>
) -> HashSet<VarKey> {
    fn walk(
        node: &DynNode<ExprIR<Variable>>,
        out: &mut HashSet<VarKey>,
    ) {
        match node.data() {
            ExprIR::And | ExprIR::Paren => {
                for child in node.children() {
                    walk(&child, out);
                }
            }
            _ => {
                let mut vars = HashSet::new();
                let mut has_pattern = false;
                for data in node.walk::<Bfs>() {
                    match data {
                        ExprIR::Variable(var) => {
                            vars.insert(var.key());
                        }
                        ExprIR::Pattern(_) | ExprIR::PatternComprehension(_) => has_pattern = true,
                        _ => {}
                    }
                }
                if !has_pattern && vars.len() == 1 {
                    out.extend(vars);
                }
            }
        }
    }
    let mut out = HashSet::new();
    walk(&expr.root(), &mut out);
    out
}

/// The part of a scan endpoint's score known before the plan is built: a
/// predicate that mentions the node (inline attributes included) counts 2, a
/// label 1. `select_scan_node` adds the bound-variable bonus and breaks ties on
/// label cardinality; the planner has neither, so it uses this alone.
pub(crate) fn endpoint_scan_score(
    filtered: bool,
    labelled: bool,
) -> u32 {
    u32::from(filtered) * 2 + u32::from(labelled)
}

/// Which end of a variable-length walk `select_var_len_scan_node` scans: the
/// `to` end only when it strictly outscores `from`, a tie keeps the pattern's
/// own direction. The planner asks the same question to decide whether a walk
/// can lead its component, so both read this one rule.
pub(crate) const fn walk_scans_to_endpoint(
    from_score: u32,
    to_score: u32,
) -> bool {
    to_score > from_score
}

/// Collects all variable IDs provided by a plan subtree.
pub(crate) fn collect_subtree_variables(node: &orx_tree::DynNode<IR>) -> HashSet<u32> {
    use crate::runtime::runtime::GetVariables;
    let mut vars = HashSet::new();
    for var in node.get_variables() {
        vars.insert(var.id);
    }
    vars
}

/// Optimizes a query execution plan.
///
/// Applies all optimization passes to the plan and returns the optimized version.
/// The original plan is not modified.
///
/// # Arguments
/// * `plan` - The unoptimized execution plan
/// * `graph` - The graph (needed to check for index availability)
///
/// # Returns
/// An optimized copy of the plan
#[must_use]
#[allow(clippy::implicit_hasher)]
pub fn optimize(
    plan: &DynTree<IR>,
    graph: &Graph,
    params: &HashMap<String, Value>,
) -> DynTree<IR> {
    // The query's plan and each nested plan are independent plans.
    if matches!(plan.root().data(), IR::NestedPlans) {
        let mut root = DynTree::new(IR::NestedPlans);
        for child in plan.root().children() {
            let optimized = optimize(&child.clone_as_tree(), graph, params);
            root.root_mut().push_child_tree(optimized);
        }
        return root;
    }
    let mut optimized_plan = plan.clone();
    // One breadth-first traverser shared by every pass: orx-tree's
    // `indices::<Bfs>()` / `walk::<Bfs>()` build a fresh traverser, and so a
    // fresh queue, on every walk, while `indices_with` / `walk_with` reuse
    // this one's. The passes walk the plan, and every expression they inspect,
    // many times over, and `optimize()` runs on every execution — a
    // plan-cache hit included.
    let mut traverser = Traversal.bfs();

    reduce_count(&mut optimized_plan, graph, &mut traverser);
    reduce_expand_into(&mut optimized_plan, &mut traverser);
    reduce_var_len_path(&mut optimized_plan, &mut traverser);
    eliminate_true_filters(&mut optimized_plan, params, &mut traverser);
    select_scan_node(&mut optimized_plan, graph, &mut traverser);
    push_filters_down(&mut optimized_plan, &mut traverser);
    fuse_anonymous_traverse(&mut optimized_plan, &mut traverser);
    replace_cartesian_with_index_seek(&mut optimized_plan, graph, params, &mut traverser);
    replace_cartesian_with_hash_join(&mut optimized_plan, &mut traverser);
    absorb_edge_filters_into_vlt(&mut optimized_plan, &mut traverser);
    // Re-run path reduction: folding an edge-only filter into a
    // CondVarLenTraverse can remove the last ancestor that consumed the path
    // alias, so a path kept by the first pass may now be skippable. Safe here
    // because `ir_references_variable` inspects `ValueHashJoin` keys, the only
    // path consumer `replace_cartesian_with_hash_join` adds in between.
    reduce_var_len_path(&mut optimized_plan, &mut traverser);
    utilize_index(&mut optimized_plan, graph, &mut traverser);
    utilize_node_by_id(&mut optimized_plan, &mut traverser);

    reorder_labels(&mut optimized_plan, graph, &mut traverser);

    // Runs last so no earlier pass has to reason about optional traverses.
    fuse_optional_traverse(&mut optimized_plan, &mut traverser);

    // After every pass that rebuilds a CondTraverse or moves its ancestors, so
    // the "does anything read this edge" answer is the final plan's.
    reduce_bound_edge(&mut optimized_plan, &mut traverser);

    optimized_plan
}

/// The top-level conjuncts of `expr`: the children of an `AND`, or `expr`
/// itself.
pub(super) fn conjuncts(expr: &DynTree<ExprIR<Variable>>) -> Vec<DynNode<'_, ExprIR<Variable>>> {
    let root = expr.root();
    if matches!(root.data(), ExprIR::And) {
        root.children().collect()
    } else {
        vec![root]
    }
}

/// The node count of the smallest of `node`'s labels, or `None` when it has
/// no label.
pub(super) fn min_label_count(
    node: &QueryNode<ArcStr, Variable>,
    graph: &Graph,
) -> Option<u64> {
    node.labels.iter().map(|l| graph.label_node_count(l)).min()
}
