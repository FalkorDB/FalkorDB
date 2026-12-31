//! Filter push-down optimizer pass.
//!
//! Moves filter conjuncts as close as possible to the operators that produce
//! their referenced variables. This reduces the number of intermediate rows
//! flowing through the plan by filtering early.
//!
//! ## Main Transformation
//!
//! Given a Filter with an AND predicate sitting above a multi-child operator
//! (e.g. CartesianProduct), each conjunct is routed to the deepest child
//! whose output variables fully cover the conjunct's referenced variables.
//!
//! ```text
//! Before:                              After:
//!
//! Filter(AND(cond_a, cond_b))          CartesianProduct
//!   |                                    |           |
//!   v                                    v           v
//! CartesianProduct                     Filter(a)   Filter(b)
//!   |           |                        |           |
//!   v           v                        v           v
//! ChildA      ChildB                   ChildA      ChildB
//! ```
//!
//! Conjuncts that reference variables from multiple children (cross-product
//! predicates) remain at the original Filter level.
//!
//! ## Additional behaviors
//!
//! - **Filter merging**: Two stacked Filter nodes are merged into a single
//!   AND filter before push-down is attempted.
//! - **Apply awareness**: When a Filter is inside an Apply's right branch,
//!   variables from the left branch (propagated via Argument) are included
//!   in the available variable set so that filters can be pushed down into
//!   sub-plans that receive those variables through Argument leaves.
//! - **Row-position barriers**: A Filter never moves below `Limit` or `Skip`.
//!   They keep rows by position, so filtering first would change which rows
//!   they keep. `Sort` is not a barrier: which rows pass a filter does not
//!   depend on their order.
//! - **Disjunction restrictions**: what a disjunction left above an operator
//!   implies for one of its inputs alone moves down to that input; see
//!   `add_implied_restrictions`.

use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use orx_tree::{Dyn, DynNode, DynTree, NodeIdx, NodeRef, Traversal, Traverser};

use crate::{
    parser::ast::{ExprIR, Variable},
    runtime::{functions::Type, value::Value},
    tree,
};

use super::super::{IR, subtree_contains};
use super::Optimizer;
use super::{collect_subtree_variables, conjuncts};

/// Variables a filter hoisted directly above `node` is allowed to reference,
/// for the env-resetting operators only.
///
/// `Project` and `Aggregate` establish a fresh environment: only the variables
/// they name survive them, so a filter placed above one cannot see anything
/// else — not the variables its own subtree matched, and not the variables an
/// enclosing `Apply` propagates through `Argument`. Returns `None` for
/// operators that pass their input environment through unchanged, where the
/// subtree's variables are the right answer.
fn branch_output_variables(
    node: &orx_tree::DynNode<IR>,
    include_copies: bool,
) -> Option<HashSet<u32>> {
    // A copy is `(read from, written to)`: a later reader finds it in the
    // written-to slot. The same-clause WHERE / ORDER BY reads it there, but no
    // later clause can name it, so `branch_visible_variables` leaves copies out.
    let copied = |copies: &[(Variable, Variable)]| -> Vec<u32> {
        if include_copies {
            copies.iter().map(|(_, v)| v.id).collect()
        } else {
            vec![]
        }
    };
    match node.data() {
        IR::Project { exprs, copies } => Some(
            exprs
                .iter()
                .map(|(v, _)| v.id)
                .chain(copied(copies))
                .collect(),
        ),
        IR::Aggregate {
            names, projections, ..
        } => Some(
            names
                .iter()
                .map(|v| v.id)
                .chain(copied(projections))
                .collect(),
        ),
        _ => None,
    }
}

/// Variables a branch makes visible to the right branch of an `Apply` or
/// `Optional`: every variable of the subtree, except those hidden beneath a
/// `Project`/`Aggregate`, which only exposes the variables it names (ids are
/// per scope, so a hidden variable's id may belong to a different variable
/// further up). A `SemiApply`/`AntiSemiApply`/`OrApplyMultiplexer` contributes only its first child.
fn branch_visible_variables(node: &orx_tree::DynNode<IR>) -> HashSet<u32> {
    if let Some(outputs) = branch_output_variables(node, false) {
        return outputs;
    }
    let mut vars = collect_subtree_variables(&DynTree::new(node.data().clone()).root());
    // A (anti) semi-join, or an `OrApplyMultiplexer`, emits only its first
    // child's rows: the others are existence sub-plans, whose variables never
    // reach the output.
    let output_children = if matches!(
        node.data(),
        IR::SemiApply | IR::AntiSemiApply | IR::OrApplyMultiplexer(_)
    ) {
        1
    } else {
        usize::MAX
    };
    for child in node.children().take(output_children) {
        vars.extend(branch_visible_variables(&child));
    }
    vars
}

/// Operators that change the graph (or its schema) when they run.
///
/// A `Filter` is never moved below one of these, nor into a branch that
/// feeds a sibling subtree containing one: the write must still happen for
/// every row that reaches it, whatever a later `WHERE` says.
const fn is_write(ir: &IR) -> bool {
    matches!(
        ir,
        IR::Create(_)
            | IR::Merge { .. }
            | IR::Delete { .. }
            | IR::Set(_)
            | IR::Remove(_)
            | IR::Commit
            | IR::ForEach { .. }
            | IR::CreateIndex { .. }
            | IR::DropIndex { .. }
    )
}

/// Pushes filter conjuncts down through nodes.
///
/// Transforms:
/// ```text
/// Filter(AND(cond_a, cond_b))
///   └─ CartesianProduct
///        ├─ ChildA
///        └─ ChildB
/// ```
/// Into:
/// ```text
/// CartesianProduct
///   ├─ Filter(cond_a)
///   │    └─ ChildA
///   └─ Filter(cond_b)
///        └─ ChildB
/// ```
///
/// Each conjunct is routed to the child whose variables fully cover the
/// conjunct's referenced variables. Conjuncts that span multiple children
/// remain at the current level.
///
impl Optimizer {
    pub(super) fn push_filters_down(
        &mut self,
        params: &HashMap<String, Value>,
    ) {
        self.push_conjuncts_down();
        if self.add_implied_restrictions(params) {
            self.push_conjuncts_down();
        }
    }
}

impl Optimizer {
    /// Moves every conjunct as far down as the variables it reads allow, until no
    /// conjunct can move.
    fn push_conjuncts_down(&mut self) {
        loop {
            let mut changed = false;
            let indices = self
                .plan
                .root()
                .indices_with(&mut self.traverser)
                .collect::<Vec<_>>();
            for idx in indices {
                let IR::Filter(filter) = self.plan.node(idx).data() else {
                    continue;
                };

                // Merge stacked filters: if this filter's child is also a filter,
                // combine their conjuncts into a single AND filter.
                if let Some(child) = self.plan.node(idx).get_child(0)
                    && let IR::Filter(child_filter) = child.data()
                {
                    let child_filter = child_filter.clone();
                    let filter = filter.clone();
                    let child_idx = child.idx();

                    // Flatten conjuncts from both filters. The child's conjuncts run first:
                    // it was evaluated first before the merge, and `And` stops at
                    // the first false conjunct, so a conjunct pushed down onto it
                    // must still be guarded by it (`n.v <> 1` before
                    // `1 / (n.v - 1) = 0`, or the merge raises "Division by zero").
                    // A `null` verdict does not stop `And`, here or in a single
                    // `WHERE a AND b`: the merged filter behaves like that one.
                    let mut conjuncts: Vec<DynTree<ExprIR<Variable>>> = vec![];
                    for f in [&child_filter, &filter] {
                        if matches!(f.root().data(), ExprIR::And) {
                            conjuncts.extend(f.root().children().map(|c| c.clone_as_tree()));
                        } else {
                            conjuncts.push((**f).clone());
                        }
                    }

                    let merged = Arc::new(ExprIR::and_of(conjuncts));
                    *self.plan.node_mut(idx).data_mut() = IR::Filter(merged);
                    self.plan.node_mut(child_idx).take_out();

                    changed = true;
                    break;
                }

                if !self.plan.node(idx).children().any(|c| c.num_children() > 0) {
                    continue; // Skip if filter already is downstream
                }
                let filter = filter.clone();

                // Split filter into individual conjuncts
                let conjuncts: Vec<DynTree<ExprIR<Variable>>> =
                    if matches!(filter.root().data(), ExprIR::And) {
                        filter
                            .root()
                            .children()
                            .map(|c| c.clone_as_tree())
                            .collect()
                    } else {
                        vec![(*filter).clone()]
                    };

                let targets = routing_targets(&self.plan, idx);

                // Route each conjunct to the child that provides all its variables
                let mut child_conjuncts: Vec<Vec<DynTree<ExprIR<Variable>>>> =
                    vec![vec![]; targets.len()];
                let mut remaining: Vec<DynTree<ExprIR<Variable>>> = vec![];

                for conjunct in conjuncts {
                    let conj_vars = self.collect_expr_variables(&conjunct);
                    let mut matched_any = false;
                    for (i, target) in targets.iter().enumerate() {
                        if !target.locked && conj_vars.iter().all(|v| target.vars.contains(v)) {
                            child_conjuncts[i].push(conjunct.clone());
                            matched_any = true;
                        }
                    }
                    if !matched_any {
                        remaining.push(conjunct);
                    }
                }

                // Try CP splitting for remaining cross-branch conjuncts.
                // When a conjunct references variables from a proper subset of CP
                // branches (>=2 but < all), extract those branches into an inner
                // CP wrapped with that conjunct as a filter.
                if !remaining.is_empty()
                    && child_conjuncts.iter().all(Vec::is_empty)
                    && !targets.iter().any(|target| target.writes)
                    && let Some(filter_child) = self.plan.node(idx).get_child(0)
                    && matches!(filter_child.data(), IR::CartesianProduct)
                    && filter_child.num_children() > 2
                {
                    let total_children = targets.len();
                    let mut split_idx = None;

                    for (ci, conjunct) in remaining.iter().enumerate() {
                        let conj_vars = self.collect_expr_variables(conjunct);
                        // Find solving branches: children that contribute >=1
                        // variable referenced by this conjunct.
                        let solving: Vec<usize> = targets
                            .iter()
                            .enumerate()
                            .filter(|(_, target)| conj_vars.iter().any(|v| target.vars.contains(v)))
                            .map(|(i, _)| i)
                            .collect();

                        if solving.len() >= 2 && solving.len() < total_children {
                            split_idx = Some((ci, solving));
                            break;
                        }
                    }

                    if let Some((ci, solving)) = split_idx {
                        // Rebuild the entire plan using a recursive approach
                        // to avoid in-place tree mutation issues with prune.
                        let split_filter_idx = idx;
                        let conjunct_to_split = remaining[ci].clone();
                        let solving_set: HashSet<usize> = solving.iter().copied().collect();
                        let mut remaining_conjuncts = remaining.clone();
                        remaining_conjuncts.remove(ci);

                        self.plan = rebuild_with_cp_split(
                            &self.plan,
                            split_filter_idx,
                            &conjunct_to_split,
                            &solving_set,
                            &remaining_conjuncts,
                        );

                        changed = true;
                        break;
                    }
                }

                // Skip if nothing can be pushed down
                if child_conjuncts.iter().all(Vec::is_empty) {
                    continue;
                }

                // For each child with matching conjuncts: add a Filter-wrapped
                // clone as a sibling, then prune the original.
                for (i, conjuncts) in child_conjuncts.into_iter().enumerate() {
                    if conjuncts.is_empty() {
                        continue;
                    }

                    let child_idx = targets[i].idx;

                    // Build the filter expression for this child
                    let filter_expr = Arc::new(ExprIR::and_of(conjuncts));

                    // Insert the new filter node above the child
                    self.plan
                        .node_mut(child_idx)
                        .push_parent(IR::Filter(filter_expr));
                }

                // Update or remove the original Filter
                if remaining.is_empty() {
                    self.plan.node_mut(idx).take_out();
                } else {
                    *self.plan.node_mut(idx).data_mut() =
                        IR::Filter(Arc::new(ExprIR::and_of(remaining)));
                }

                changed = true;
                break; // Restart traversal after structural modification
            }

            if !changed {
                break;
            }
        }
    }
}

/// Operators a `Filter` directly above never moves past.
///
/// `optimizer_depth_bound` reads this too: a filter can only be split over the
/// levels between it and the first of these.
pub(in crate::planner) const fn blocks_filters(ir: &IR) -> bool {
    matches!(
        ir,
        IR::Project { .. }
            | IR::Aggregate { .. }
            | IR::Limit(_)
            | IR::Skip(_)
            | IR::Merge { .. }
            | IR::Create(_)
            | IR::Delete { .. }
            | IR::Set(_)
            | IR::Remove(_)
            | IR::Commit
            | IR::ForEach { .. }
            | IR::Argument(_)
            | IR::IncludePending { .. }
            | IR::SemiApply
            | IR::AntiSemiApply
            | IR::OrApplyMultiplexer(_)
            | IR::Optional(_)
    )
}

/// A subtree the conjuncts of a `Filter` can move into: an input of the
/// operator directly beneath the `Filter`.
struct RoutingTarget {
    idx: NodeIdx<Dyn<IR>>,
    /// The variables the subtree's rows carry, including those an enclosing
    /// `Apply` feeds it through `Argument`.
    vars: HashSet<u32>,
    /// The subtree holds a write.
    writes: bool,
    /// A sibling subtree writes, so this one must not be filtered: that would
    /// starve the write of rows it must see.
    locked: bool,
}

/// The subtrees the conjuncts of the `Filter` at `idx` can move into, with the
/// variables each one binds.
fn routing_targets(
    plan: &DynTree<IR>,
    idx: NodeIdx<Dyn<IR>>,
) -> Vec<RoutingTarget> {
    // Collect children and the variables they provide
    let mut children = Vec::new();
    for child in plan
        .node(idx)
        .children()
        .filter(|c| c.num_children() > 0 && !blocks_filters(c.data()))
    {
        for grandchild in child.children() {
            // `resets_env` branches expose only their named outputs, so
            // they must not inherit Argument-propagated variables below.
            let (vars, resets_env) = branch_output_variables(&grandchild, true).map_or_else(
                || (collect_subtree_variables(&grandchild), false),
                |outputs| (outputs, true),
            );
            children.push((grandchild.idx(), vars, resets_env));
        }
    }

    // A branch is locked when a sibling subtree writes: filtering that
    // branch would starve the write of rows it must see (an `Apply`
    // runs its right side once per left row), e.g. `CALL { CREATE () }
    // MATCH () WHERE false` must still create its node.
    let holds_write: Vec<bool> = children
        .iter()
        .map(|(i, ..)| subtree_contains(plan, *i, is_write))
        .collect();

    // Compute inherited variables from Apply context.
    // When Apply propagates bound variables via Argument leaves,
    // the right branch effectively has access to the left branch's
    // variables. We augment variable sets accordingly so filters
    // referencing bound variables can be pushed down.
    let mut inherited = HashSet::new();

    // Case 1: Filter's child is Apply — left branch vars are
    // available in the right branch via Argument.
    if let Some(child) = plan.node(idx).get_child(0)
        && matches!(child.data(), IR::Apply)
        && let Some((_, left_vars, _)) = children.first()
    {
        inherited.extend(left_vars.iter());
    }

    // Case 2: Filter is inside the right branch of an Apply or an
    // Optional (both feed their left branch's rows to the right one
    // through Argument). The left branch's variables are available
    // in the right branch. Only applies when the filter is actually
    // in the right subtree (not the left subtree itself). The walk
    // stops at the nearest such operator: an outer one's variables
    // only reach this branch through the inner one's left branch, and
    // ids are per scope, so inheriting them directly would let a
    // `CALL {}` body variable pass for an outer one with the same id.
    // When the left branch is a `Project`/`Aggregate` (a `CALL {}`
    // import), only the variables it names are inherited.
    // Stop the ancestor walk at Merge nodes — Merge's internal
    // match sub-plan has its own Argument leaves that receive
    // variables from Merge's input, not from an enclosing Apply.
    {
        let mut ancestor = idx;
        while let Some(parent) = plan.node(ancestor).parent() {
            // A single-child `Optional` takes no input of its own: the
            // `Apply` above it feeds the row through, so keep walking.
            if matches!(parent.data(), IR::Apply)
                || (matches!(parent.data(), IR::Optional(_)) && parent.num_children() > 1)
            {
                // Only inherit left-branch variables if the filter
                // is NOT inside the left branch (child 0) itself.
                let left_child_idx = parent.child(0).idx();
                let filter_in_left = {
                    let mut cur = idx;
                    loop {
                        if cur == left_child_idx {
                            break true;
                        }
                        if let Some(p) = plan.node(cur).parent() {
                            if p.idx() == parent.idx() {
                                break false;
                            }
                            cur = p.idx();
                        } else {
                            break false;
                        }
                    }
                };
                if !filter_in_left {
                    let left = parent.child(0);
                    inherited.extend(branch_visible_variables(&left));
                }
                break;
            }
            if matches!(parent.data(), IR::Merge { .. }) {
                break;
            }
            ancestor = parent.idx();
        }
    }

    // Augment variable sets for subtrees containing Argument leaves.
    if !inherited.is_empty() {
        for (child_idx, vars, resets_env) in &mut children {
            if !*resets_env
                && subtree_contains(plan, *child_idx, |ir| matches!(ir, IR::Argument(_)))
            {
                vars.extend(&inherited);
            }
        }
    }

    children
        .into_iter()
        .enumerate()
        .map(|(i, (idx, vars, _))| RoutingTarget {
            idx,
            vars,
            writes: holds_write[i],
            locked: holds_write.iter().enumerate().any(|(j, w)| *w && j != i),
        })
        .collect()
}

impl Optimizer {
    /// Adds to each `Filter` what its disjunctions imply for each input beneath it
    /// alone, for `push_conjuncts_down` to move there: `(a.id = 1 AND b.id = 2) OR
    /// (a.id = 2 AND b.id = 1)` waits for `b`, but `a.id = 1 OR a.id = 2` can
    /// filter `a`, or seek its index, as soon as `a` is bound (#4079). An input
    /// below a `Skip` or `Limit` gets nothing, as the restriction would cross it,
    /// and neither do the inputs of a `CartesianProduct` that a conjunct joins,
    /// whose reads the join rewrites choose. Returns whether it added any.
    fn add_implied_restrictions(
        &mut self,
        params: &HashMap<String, Value>,
    ) -> bool {
        let mut added = false;
        for idx in self
            .plan
            .root()
            .indices_with(&mut self.traverser)
            .collect::<Vec<_>>()
        {
            let IR::Filter(filter) = self.plan.node(idx).data() else {
                continue;
            };
            let filter = filter.clone();
            let conjuncts = conjuncts(&filter);
            let (disjunctions, others): (Vec<_>, Vec<_>) = conjuncts
                .iter()
                .partition(|conjunct| matches!(conjunct.data(), ExprIR::Or));
            let joined = !others.is_empty()
                && matches!(self.plan.node(idx).child(0).data(), IR::CartesianProduct);
            if disjunctions.is_empty() || joined {
                continue;
            }
            let mut restrictions = Vec::new();
            for target in routing_targets(&self.plan, idx) {
                if target.locked
                    || subtree_contains(&self.plan, target.idx, |ir| {
                        matches!(ir, IR::Skip(_) | IR::Limit(_))
                    })
                {
                    continue;
                }
                restrictions.extend(disjunctions.iter().filter_map(|disjunction| {
                    self.implied_restriction(disjunction, &target.vars, params)
                }));
            }
            if !restrictions.is_empty() {
                let restricted = conjuncts
                    .iter()
                    .map(NodeRef::clone_as_tree)
                    .chain(restrictions);
                *self.plan.node_mut(idx).data_mut() =
                    IR::Filter(Arc::new(ExprIR::and_of(restricted)));
                added = true;
            }
        }
        added
    }

    /// What `disjunction` implies for rows that carry only `vars`: each disjunct
    /// keeps the conjuncts that read nothing else and cannot fail, and there is
    /// nothing to imply when one keeps none. The restriction runs on rows the
    /// disjunction never sees, so it must not fail where the disjunction would not.
    fn implied_restriction(
        &mut self,
        disjunction: &DynNode<ExprIR<Variable>>,
        vars: &HashSet<u32>,
        params: &HashMap<String, Value>,
    ) -> Option<DynTree<ExprIR<Variable>>> {
        let mut reads_only_vars = |conjunct: &DynNode<ExprIR<Variable>>| {
            conjunct
                .walk_with(&mut self.traverser)
                .all(|expr| !matches!(expr, ExprIR::Variable(var) if !vars.contains(&var.id)))
        };
        disjunction
            .children()
            .map(|disjunct| {
                let conjuncts = if matches!(disjunct.data(), ExprIR::And) {
                    disjunct.children().collect()
                } else {
                    vec![disjunct]
                };
                let kept = conjuncts
                    .iter()
                    .filter(|conjunct| cannot_fail(conjunct, params) && reads_only_vars(conjunct))
                    .map(NodeRef::clone_as_tree)
                    .collect::<Vec<_>>();
                (!kept.is_empty()).then(|| ExprIR::and_of(kept))
            })
            .collect::<Option<Vec<_>>>()
            .map(ExprIR::or_of)
    }
}

/// Whether `predicate` cannot fail: comparisons, and `IN` a list, of literals,
/// supplied parameters, variables and node or relationship properties, under
/// `AND`, `OR` and `NOT`. A variable-length relationship is left out, as
/// `absorb_edge_filters_into_vlt` would read it as a single relationship.
fn cannot_fail(
    predicate: &DynNode<ExprIR<Variable>>,
    params: &HashMap<String, Value>,
) -> bool {
    let is_comparison = |expr: &ExprIR<Variable>| {
        matches!(
            expr,
            ExprIR::Eq | ExprIR::Neq | ExprIR::Lt | ExprIR::Le | ExprIR::Gt | ExprIR::Ge
        )
    };
    let is_predicate = |expr: &ExprIR<Variable>| {
        is_comparison(expr) || matches!(expr, ExprIR::And | ExprIR::Or | ExprIR::Not | ExprIR::In)
    };
    is_predicate(predicate.data())
        && predicate
            .walk_with(&mut Traversal.bfs().over_nodes())
            .all(|node| match node.data() {
                ExprIR::And | ExprIR::Or | ExprIR::Not => {
                    node.children().all(|child| is_predicate(child.data()))
                }
                ExprIR::In => matches!(node.child(1).data(), ExprIR::List),
                ExprIR::Parameter(name) => params.contains_key(name),
                ExprIR::Variable(var) => var.ty != Type::Path,
                ExprIR::Property(_) => matches!(
                    node.child(0).data(),
                    ExprIR::Variable(var) if matches!(var.ty, Type::Node | Type::Relationship)
                ),
                expr => is_comparison(expr) || matches!(expr, ExprIR::List | ExprIR::Constant(_)),
            })
}

/// Rebuilds the plan tree, splitting one CP node at the given filter index.
///
/// Instead of in-place tree mutation (which can trigger crashes in
/// orx-tree's unsafe prune code), this rebuilds the entire tree,
/// substituting the target filter+CP node with the split version.
fn rebuild_with_cp_split(
    plan: &DynTree<IR>,
    target_filter_idx: orx_tree::NodeIdx<orx_tree::Dyn<IR>>,
    conjunct: &DynTree<ExprIR<Variable>>,
    solving_set: &HashSet<usize>,
    remaining_conjuncts: &[DynTree<ExprIR<Variable>>],
) -> DynTree<IR> {
    fn rebuild_node(
        node: &orx_tree::DynNode<IR>,
        target_filter_idx: orx_tree::NodeIdx<orx_tree::Dyn<IR>>,
        conjunct: &DynTree<ExprIR<Variable>>,
        solving_set: &HashSet<usize>,
        remaining_conjuncts: &[DynTree<ExprIR<Variable>>],
    ) -> DynTree<IR> {
        use orx_tree::DynTree;

        if node.idx() == target_filter_idx {
            // This is the filter node we want to transform.
            // Its child(0) is the CartesianProduct.
            let cp = node.child(0);
            let cp_children: Vec<DynTree<IR>> = cp.children().map(|c| c.clone_as_tree()).collect();

            let extracted: Vec<DynTree<IR>> = cp_children
                .iter()
                .enumerate()
                .filter(|(i, _)| solving_set.contains(i))
                .map(|(_, t)| t.clone())
                .collect();
            let others: Vec<DynTree<IR>> = cp_children
                .into_iter()
                .enumerate()
                .filter(|(i, _)| !solving_set.contains(i))
                .map(|(_, t)| t)
                .collect();

            let inner_cp = tree!(IR::CartesianProduct; extracted);
            let filter_expr = Arc::new(conjunct.clone());
            let inner_filtered = tree!(IR::Filter(filter_expr); [inner_cp]);

            let mut new_children = others;
            new_children.push(inner_filtered);

            if remaining_conjuncts.is_empty() {
                tree!(IR::CartesianProduct; new_children)
            } else {
                let remaining_filter = Arc::new(ExprIR::and_of(remaining_conjuncts.to_vec()));
                let cp = tree!(IR::CartesianProduct; new_children);
                tree!(IR::Filter(remaining_filter), cp)
            }
        } else {
            // Default: clone this node and recursively rebuild children.
            let mut new_tree = DynTree::new(node.data().clone());
            for child in node.children() {
                let child_tree = rebuild_node(
                    &child,
                    target_filter_idx,
                    conjunct,
                    solving_set,
                    remaining_conjuncts,
                );
                new_tree.root_mut().push_child_tree(child_tree);
            }
            new_tree
        }
    }

    rebuild_node(
        &plan.root(),
        target_filter_idx,
        conjunct,
        solving_set,
        remaining_conjuncts,
    )
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;

    use orx_tree::{Bfs, Dfs, DynTree, NodeRef};

    use super::super::Optimizer;
    use crate::graph::{graph::Graph, graphblas::test_init::ensure_init};
    use crate::parser::ast::{ExprIR, Variable};
    use crate::parser::cypher::Parser;
    use crate::planner::{IR, Planner, binder::Binder};

    /// One conjunct, written out node by node in pre-order: `a.p = 1` is
    /// `= property(p) a 1`.
    fn render(expr: &DynTree<ExprIR<Variable>>) -> String {
        expr.root()
            .indices::<Dfs>()
            .map(|idx| expr.node(idx).data().to_string())
            .collect::<Vec<_>>()
            .join(" ")
    }

    /// Plans `query` and merges its stacked filters, returning the conjuncts
    /// of each surviving `Filter`, rendered and sorted.
    ///
    /// Only the Graph-free part of the pipeline runs. `push_filters_down` is
    /// the pass that flattens stacked filters into one `And`, which is where a
    /// duplicated predicate would become visible.
    fn filters_after_merge(query: &str) -> Vec<Vec<String>> {
        // Binding a call resolves it against the process-global registry.
        let _ = crate::runtime::functions::init_functions();
        let mut parser = Parser::new(query);
        parser.parse_parameters().expect("parse parameters");
        let raw = parser.parse().expect("parse");
        let (ir, scope_vars) = Binder::default().bind(raw).expect("bind");
        let mut optimizer = Optimizer::new(Planner::new(scope_vars).plan(ir));
        optimizer.push_filters_down(&HashMap::new());
        let plan = optimizer.plan;

        plan.root()
            .indices::<Bfs>()
            .filter_map(|idx| match plan.node(idx).data() {
                IR::Filter(f) => {
                    let mut conjuncts: Vec<String> = if matches!(f.root().data(), ExprIR::And) {
                        f.root()
                            .children()
                            .map(|c| render(&c.clone_as_tree()))
                            .collect()
                    } else {
                        vec![render(f)]
                    };
                    conjuncts.sort();
                    Some(conjuncts)
                }
                _ => None,
            })
            .collect()
    }

    /// Both endpoints carrying attrs is two distinct predicates, not a
    /// duplicate. The planner stacks one `Filter` per endpoint and the pass
    /// merges them, so the merge must keep each one — not two copies of one.
    #[test]
    fn distinct_endpoint_attrs_both_survive() {
        assert_eq!(
            filters_after_merge("MATCH (a:L {p: 1})-[:R]->(b:L {q: 2}) RETURN b"),
            vec![vec!["= property(p) a 1", "= property(q) b 2"]],
        );
    }

    /// A user-written duplicate is legal Cypher and must be left alone: it is
    /// the planner's duplicates this file cares about, and the merge point
    /// cannot tell the two apart — another reason the check lives in a test.
    /// The inline `{p: 0}` gives the planner a `Filter` of its own under the
    /// WHERE, so the duplicate goes through the merge rather than around it.
    #[test]
    fn user_written_duplicate_is_not_touched() {
        assert_eq!(
            filters_after_merge("MATCH (a:L {p: 0}) WHERE a.p = 1 AND a.p = 1 RETURN a"),
            vec![vec![
                "= property(p) a 0",
                "= property(p) a 1",
                "= property(p) a 1",
            ]],
        );
    }
    /// A `WHERE` after a `CALL {}` that writes must not reach the rows feeding
    /// the write: the `Apply` runs its right side once per left row, so a
    /// filter on the left starves the write (#748, #997).
    #[test]
    fn filter_never_lands_on_the_input_of_a_write() {
        for query in [
            "CALL { CREATE () } UNWIND 0 AS x MATCH () WHERE false RETURN 0",
            "WITH 0 AS n0 CALL { MERGE () RETURN 0 AS n1 } MATCH () WHERE false RETURN 0",
        ] {
            let _ = crate::runtime::functions::init_functions();
            let mut parser = Parser::new(query);
            parser.parse_parameters().expect("parse parameters");
            let raw = parser.parse().expect("parse");
            let (ir, scope_vars) = Binder::default().bind(raw).expect("bind");
            let mut optimizer = Optimizer::new(Planner::new(scope_vars).plan(ir));
            optimizer.push_filters_down(&HashMap::new());
            let plan = optimizer.plan;

            for idx in plan.root().indices::<Bfs>() {
                let node = plan.node(idx);
                if !matches!(node.data(), IR::Apply) || node.num_children() != 2 {
                    continue;
                }
                let writes = node
                    .child(1)
                    .indices::<Bfs>()
                    .any(|i| super::is_write(plan.node(i).data()));
                let filtered_input = node
                    .child(0)
                    .indices::<Bfs>()
                    .any(|i| matches!(plan.node(i).data(), IR::Filter(_)));
                assert!(
                    !(writes && filtered_input),
                    "a Filter sits on the input of a write in {query}"
                );
            }
        }
    }

    /// Plans `query` and runs this pass on it. Only the Graph-free part of the
    /// pipeline runs.
    fn plan_and_push_down(query: &str) -> DynTree<IR> {
        // Binding a call resolves it against the process-global registry.
        let _ = crate::runtime::functions::init_functions();
        let mut parser = Parser::new(query);
        parser.parse_parameters().expect("parse parameters");
        let raw = parser.parse().expect("parse");
        let (ir, scope_vars) = Binder::default().bind(raw).expect("bind");
        let mut optimizer = Optimizer::new(Planner::new(scope_vars).plan(ir));
        optimizer.push_filters_down(&HashMap::new());
        optimizer.plan
    }

    /// The operators of a single-branch plan after this pass, root first.
    fn spine_after_push_down(query: &str) -> Vec<String> {
        let plan = plan_and_push_down(query);
        let mut spine = vec![];
        let mut idx = plan.root().idx();
        loop {
            let node = plan.node(idx);
            spine.push(node.data().to_string());
            if node.num_children() == 0 {
                return spine;
            }
            idx = node.child(0).idx();
        }
    }

    /// Where `op` sits on `spine`, counted from the root.
    fn depth_of(
        spine: &[String],
        op: &str,
    ) -> usize {
        spine
            .iter()
            .position(|name| name == op)
            .unwrap_or_else(|| panic!("no {op} in {spine:?}"))
    }

    fn assert_filter_above(
        query: &str,
        barrier: &str,
    ) {
        let spine = spine_after_push_down(query);
        assert!(
            depth_of(&spine, "Filter") < depth_of(&spine, barrier),
            "{query}: {spine:?}"
        );
    }

    /// `LIMIT` keeps rows by position, so a filter below it changes which rows
    /// it keeps (#3694). The last query's `WHERE` belongs to a later `MATCH`:
    /// it may move down to the earlier `LIMIT`, but not past it.
    #[test]
    fn filter_stays_above_limit() {
        for query in [
            "MATCH (n) WITH n LIMIT 2 WHERE n.v = 2 RETURN n",
            "MATCH (n) WITH n ORDER BY n.v LIMIT 2 WHERE n.v = 2 RETURN n",
            "MATCH (n) WITH n ORDER BY n.v SKIP 1 LIMIT 2 WHERE n.v = 2 RETURN n",
            "MATCH (n) WITH n.v AS v ORDER BY v LIMIT 2 WHERE v = 2 RETURN v",
            "MATCH (n) WITH n.v AS v, count(*) AS c ORDER BY v LIMIT 2 WHERE v = 2 RETURN c",
            "MATCH (n) WITH n LIMIT 2 MATCH (n)-[:R]->(m) WHERE n.v = 3 RETURN m",
        ] {
            assert_filter_above(query, "Limit");
        }
    }

    /// `SKIP` keeps rows by position too.
    #[test]
    fn filter_stays_above_skip() {
        for query in [
            "MATCH (n) WITH n SKIP 2 WHERE n.v = 2 RETURN n",
            "MATCH (n) WITH n ORDER BY n.v SKIP 2 WHERE n.v = 2 RETURN n",
        ] {
            assert_filter_above(query, "Skip");
        }
    }

    /// Which rows pass a filter does not depend on their order, so with no
    /// `LIMIT` or `SKIP` to cross the filter still moves below `Sort`.
    #[test]
    fn filter_still_moves_below_sort() {
        let spine = spine_after_push_down("MATCH (n) WITH n ORDER BY n.v WHERE n.v = 2 RETURN n");
        assert!(
            depth_of(&spine, "Sort") < depth_of(&spine, "Filter"),
            "{spine:?}"
        );
    }

    /// `query` planned on an empty graph up to and through the push-down, with
    /// its scans in place and no index seeks yet.
    fn pushed_down(query: &str) -> DynTree<IR> {
        ensure_init();
        let _ = crate::runtime::functions::init_functions();
        let mut parser = Parser::new(query);
        let (params, _) = parser.parse_parameters().expect("parse parameters");
        let raw = parser.parse().expect("parse");
        let (ir, scope_vars) = Binder::default().bind(raw).expect("bind");
        let mut optimizer = Optimizer::new(Planner::new(scope_vars).plan(ir));
        optimizer.select_scan_node(&Graph::new(16, 16, 0, 0, "push_filters_down"));
        optimizer.push_filters_down(&params);
        optimizer.plan
    }

    /// The sorted conjuncts of the `Filter` directly above the operator shown
    /// as `operator`; panics when `plan` has no such operator.
    fn filter_on(
        plan: &DynTree<IR>,
        operator: &str,
    ) -> Vec<String> {
        let idx = plan
            .root()
            .indices::<Bfs>()
            .find(|&idx| plan.node(idx).data().to_string() == operator)
            .unwrap_or_else(|| panic!("no `{operator}` in the plan"));
        let Some(IR::Filter(filter)) = plan.node(idx).parent().map(|parent| parent.data()) else {
            return vec![];
        };
        let mut conjuncts = super::conjuncts(filter)
            .iter()
            .map(|c| render(&c.clone_as_tree()))
            .collect::<Vec<_>>();
        conjuncts.sort();
        conjuncts
    }

    const SCAN_A: &str = "Node By Label Scan | (a:L)";
    const DISJUNCTION: &str =
        "or() and() = property(p) a 1 = property(p) b 2 and() = property(p) a 2 = property(p) b 1";

    #[test]
    fn a_disjunction_restricts_the_node_bound_before_it() {
        let plan = pushed_down(
            "MATCH (a:L)-[:R]->(b:L) WHERE (a.p = 1 AND b.p = 2) OR (a.p = 2 AND b.p = 1) RETURN 0",
        );
        assert_eq!(
            filter_on(&plan, SCAN_A),
            vec!["or() = property(p) a 1 = property(p) a 2"]
        );
        assert_eq!(
            filter_on(&plan, "Conditional Traverse | (a)->(b:L)"),
            vec![DISJUNCTION]
        );
    }

    #[test]
    fn a_disjunction_restricts_each_input_of_a_cartesian_product() {
        let plan = pushed_down(
            "MATCH (a:L), (b:L) WHERE (a.p = 1 AND b.p = 2) OR (a.p = 2 AND b.p = 1) RETURN 0",
        );
        assert_eq!(
            filter_on(&plan, SCAN_A),
            vec!["or() = property(p) a 1 = property(p) a 2"]
        );
        assert_eq!(
            filter_on(&plan, "Node By Label Scan | (b:L)"),
            vec!["or() = property(p) b 2 = property(p) b 1"]
        );
        assert_eq!(filter_on(&plan, "Cartesian Product"), vec![DISJUNCTION]);
    }

    /// No restriction when a disjunct says nothing about `a`, when one can
    /// fail (`1 / 0`, `x.p` of an integer, `IN` a non-list, `NOT` a non-boolean,
    /// an unsupplied `$x`; `b.p = 3` is
    /// false first on every row the disjunction sees), or when moving it would
    /// cross a `LIMIT` or `SKIP`, or take a joined input from the join rewrites.
    #[test]
    fn no_restriction_where_it_is_not_implied_or_not_safe() {
        for query in [
            "MATCH (a:L)-[:R]->(b:L) WHERE (a.p = 1 AND b.p = 2) OR b.p = 1 RETURN 0",
            "MATCH (a:L)-[:R]->(b:L) WHERE (b.p = 2 AND a.p = 1) OR (b.p = 3 AND a.p = 1 / 0) RETURN 0",
            "WITH 5 AS x MATCH (a:L)-[:R]->(b:L) WHERE (b.p = 2 AND a.p = 1) OR (b.p = 3 AND a.p = x.p) RETURN 0",
            "MATCH (a:L)-[:R]->(b:L) WHERE (b.p = 2 AND a.p = 1) OR (b.p = 3 AND a.p IN a.q) RETURN 0",
            "MATCH (a:L)-[:R]->(b:L) WHERE (b.p = 2 AND a.p = 1) OR (b.p = 3 AND NOT a.p) RETURN 0",
            "MATCH (a:L)-[:R]->(b:L) WHERE (b.p = 2 AND a.p = 1) OR (b.p = 3 AND a.p = $x) RETURN 0",
            "MATCH (a:L) WITH * LIMIT 1 MATCH (a)-[:R]->(b:L) WHERE (a.p = 1 AND b.p = 2) OR (a.p = 2 AND b.p = 1) RETURN 0",
            "MATCH (a:L) WITH * SKIP 1 MATCH (a)-[:R]->(b:L) WHERE (a.p = 1 AND b.p = 2) OR (a.p = 2 AND b.p = 1) RETURN 0",
            "MATCH (a:L), (b:L) WHERE a.q = b.q AND ((a.p = 1 AND b.p = 2) OR (a.p = 2 AND b.p = 1)) RETURN 0",
        ] {
            let plan = pushed_down(query);
            let filters = plan
                .root()
                .walk::<Bfs>()
                .filter(|ir| matches!(ir, IR::Filter(_)));
            assert_eq!(filters.count(), 1, "{query}");
        }
        // A variable-length `r` would be read per hop once on its traverse.
        let plan = pushed_down(
            "CYPHER x=1 MATCH (a:L {k: 0})-[r:R*1..2]->(b)-[:R]->(c) \
             WHERE (r <> $x AND c.p = 1) OR (r = $x AND c.p = 2) RETURN 0",
        );
        assert_eq!(
            filter_on(
                &plan,
                "Conditional Variable Length Traverse | (a)-[r:R*1..2]->(b)"
            ),
            Vec::<String>::new()
        );
        let query = "CYPHER x=5 MATCH (a:L)-[:R]->(b:L) WHERE (b.p = 2 AND a.p = 1) OR (b.p = 3 AND a.p = $x) RETURN 0";
        assert_eq!(
            filter_on(&pushed_down(query), SCAN_A),
            vec!["or() = property(p) a 1 = property(p) a @x"]
        );
    }
}
