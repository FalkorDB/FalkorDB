//! Hash join replacement optimizer pass.
//!
//! Replaces a `CartesianProduct` paired with an equality `Filter` by a
//! `ValueHashJoin`, turning an O(N*M) nested-loop cross product into an
//! O(N+M) hash-based equi-join.
//!
//! ## Transformation
//!
//! The pass looks for this pattern:
//!
//! ```text
//! Before:                               After:
//!
//! Filter(a.name = b.name)               ValueHashJoin(a.name, b.name)
//!   |                                     |           |
//!   v                                     v           v
//! CartesianProduct                      ChildA      ChildB
//!   |           |
//!   v           v
//! ChildA      ChildB
//! ```
//!
//! The equality conjunct's left-hand side must reference variables produced
//! exclusively by one CartesianProduct child, and the right-hand side must
//! reference variables produced exclusively by a different child.
//!
//! **AND filter with extra conjuncts:**
//!
//! When the filter is an AND, exactly one equality conjunct is consumed for
//! the hash join; the remaining conjuncts stay as a reduced Filter above the
//! new ValueHashJoin.
//!
//! **Multi-child CartesianProduct:**
//!
//! If the CartesianProduct has more than two children, the two children
//! involved in the join are pulled out into a ValueHashJoin and the rest
//! remain as CartesianProduct children:
//!
//! ```text
//! Before:                     After:
//!
//! Filter(a.x = b.x)          CartesianProduct
//!   |                           |           |
//!   v                           v           v
//! CartesianProduct            ChildC      ValueHashJoin(a.x, b.x)
//!   |     |     |                           |           |
//!   v     v     v                           v           v
//! ChildA ChildB ChildC                    ChildA      ChildB
//! ```
//!
//! The pass is applied recursively so nested join opportunities are found.
//!
//! **Correlated sub-plans:**
//!
//! A CartesianProduct under an `Apply`, `Optional` or `CALL {}` is rewritten
//! too. When such a sub-plan runs batched, its argument batch holds every
//! outer row, and `ValueHashJoinOp` keeps one table per outer row
//! (`origin_row`), so branch rows of different outer rows are never paired.

use std::collections::HashSet;
use std::mem;
use std::sync::Arc;

use orx_tree::{DynNode, DynTree, NodeRef};

use crate::{
    parser::ast::{ExprIR, QueryExpr, Variable},
    tree,
};

use super::super::IR;
use super::Optimizer;
use super::collect_subtree_variables;

/// Replaces `Filter(a = b) -> CartesianProduct(ChildA, ChildB)` with
/// `ValueHashJoin(ChildA, ChildB)` when the equality predicate's left side
/// references only variables from one child and the right side references
/// only variables from the other.
///
/// Uses a recursive tree-rebuild approach to cleanly restructure multi-child
/// CartesianProduct nodes.
impl Optimizer {
    pub(super) fn replace_cartesian_with_hash_join(&mut self) {
        // The rebuild clones every node of the plan, and on a plan with no
        // `Filter -> CartesianProduct` it reproduces its input exactly. Most plans
        // have none, and this runs on every execution — a plan-cache hit included —
        // so it was a quarter of `optimize()`'s time on plans it could not change.
        if !has_filter_over_cartesian(&self.plan.root()) {
            return;
        }
        // Out of `self` while it is rebuilt: the rebuild reads the old plan
        // through `&mut self` methods, and replaces it whole.
        let plan = mem::take(&mut self.plan);
        self.plan = self.rebuild_with_hash_joins(&plan.root());
    }
}

/// Whether any `Filter` in the subtree sits directly on a `CartesianProduct`,
/// the only shape `rebuild_with_hash_joins` rewrites. Recursive over
/// `children()`, so it allocates nothing.
fn has_filter_over_cartesian(node: &DynNode<IR>) -> bool {
    (matches!(node.data(), IR::Filter(_))
        && node
            .get_child(0)
            .is_some_and(|child| matches!(child.data(), IR::CartesianProduct)))
        || node
            .children()
            .any(|child| has_filter_over_cartesian(&child))
}

impl Optimizer {
    /// Recursively rebuilds the plan tree, converting Filter -> CartesianProduct
    /// patterns into ValueHashJoin where applicable.
    fn rebuild_with_hash_joins(
        &mut self,
        node: &DynNode<IR>,
    ) -> DynTree<IR> {
        if let IR::Filter(filter) = node.data()
            && let Some(child) = node.get_child(0)
            && matches!(child.data(), IR::CartesianProduct)
            && let Some(result) = self.try_hash_join_rewrite(filter, &child)
        {
            // Recursively apply to the result (may find more join opportunities).
            return self.rebuild_with_hash_joins(&result.root());
        }

        // Default: clone this node's data and recursively rebuild children.
        let mut new_tree = DynTree::new(node.data().clone());
        for child in node.children() {
            let child_tree = self.rebuild_with_hash_joins(&child);
            new_tree.root_mut().push_child_tree(child_tree);
        }
        new_tree
    }

    /// Attempts to find one equality conjunct in the filter that can be converted
    /// to a ValueHashJoin. Returns the rebuilt subtree if successful.
    fn try_hash_join_rewrite(
        &mut self,
        filter: &QueryExpr<Variable>,
        cp_node: &DynNode<IR>,
    ) -> Option<DynTree<IR>> {
        let conjuncts: Vec<DynTree<ExprIR<Variable>>> =
            if matches!(filter.root().data(), ExprIR::And) {
                filter
                    .root()
                    .children()
                    .map(|c| c.clone_as_tree())
                    .collect()
            } else {
                vec![(**filter).clone()]
            };

        let cp_children_vars: Vec<HashSet<u32>> = cp_node
            .children()
            .map(|c| collect_subtree_variables(&c))
            .collect();

        if cp_children_vars.len() < 2 {
            return None;
        }

        let mut found = None;
        for (ci, conjunct) in conjuncts.iter().enumerate() {
            if !matches!(conjunct.root().data(), ExprIR::Eq) || conjunct.root().num_children() < 2 {
                continue;
            }
            let lhs_tree = conjunct.root().child(0).clone_as_tree();
            let rhs_tree = conjunct.root().child(1).clone_as_tree();
            let lhs_vars = self.collect_expr_variables(&lhs_tree);
            let rhs_vars = self.collect_expr_variables(&rhs_tree);
            if lhs_vars.is_empty() || rhs_vars.is_empty() {
                continue;
            }

            'outer: for (li, l_vars) in cp_children_vars.iter().enumerate() {
                for (ri, r_vars) in cp_children_vars.iter().enumerate() {
                    if li == ri {
                        continue;
                    }
                    if lhs_vars.iter().all(|v| l_vars.contains(v))
                        && rhs_vars.iter().all(|v| r_vars.contains(v))
                    {
                        found = Some((ci, li, ri, Arc::new(lhs_tree), Arc::new(rhs_tree)));
                        break 'outer;
                    }
                    if rhs_vars.iter().all(|v| l_vars.contains(v))
                        && lhs_vars.iter().all(|v| r_vars.contains(v))
                    {
                        found = Some((ci, li, ri, Arc::new(rhs_tree), Arc::new(lhs_tree)));
                        break 'outer;
                    }
                }
            }
            if found.is_some() {
                break;
            }
        }

        let (conj_idx, left_pos, right_pos, lhs_exp, rhs_exp) = found?;

        let cp_child_trees: Vec<DynTree<IR>> =
            cp_node.children().map(|c| c.clone_as_tree()).collect();

        let vhj = tree!(
            IR::ValueHashJoin { lhs_exp, rhs_exp },
            cp_child_trees[left_pos].clone(),
            cp_child_trees[right_pos].clone()
        );

        let other_children: Vec<DynTree<IR>> = cp_child_trees
            .into_iter()
            .enumerate()
            .filter(|(i, _)| *i != left_pos && *i != right_pos)
            .map(|(_, t)| t)
            .collect();

        let join_subtree = if other_children.is_empty() {
            vhj
        } else {
            let mut children = other_children;
            children.push(vhj);
            tree!(IR::CartesianProduct; children)
        };

        let remaining: Vec<DynTree<ExprIR<Variable>>> = conjuncts
            .into_iter()
            .enumerate()
            .filter(|(i, _)| *i != conj_idx)
            .map(|(_, c)| c)
            .collect();

        if remaining.is_empty() {
            Some(join_subtree)
        } else {
            let remaining_filter = Arc::new(ExprIR::and_of(remaining));
            let mut result = DynTree::new(IR::Filter(remaining_filter));
            result.root_mut().push_child_tree(join_subtree);
            Some(result)
        }
    }
}
