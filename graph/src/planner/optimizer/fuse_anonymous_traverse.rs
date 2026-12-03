//! Fuses chains of anonymous-edge `CondTraverse` operators sharing
//! anonymous, unreferenced intermediate nodes into a single `CondTraverse`
//! whose runtime executes the chained traversal as a single F·A1·A2·…·An
//! matrix product, mirroring C FalkorDB's `_should_divide_expression`
//! decision (`src/arithmetic/algebraic_expression/algebraic_expression_construction.c`).
//!
//! ## Plan shape (before)
//!
//! ```text
//! CondTraverse{ rel = (b)-->(c), transposed=false, chain=[] }
//!   CondTraverse{ rel = (a)-->(b), transposed=false, chain=[] }
//!     <child>
//! ```
//!
//! ## Plan shape (after)
//!
//! ```text
//! CondTraverse{ rel = (a)-->(b),  // entry hop
//!               transposed = false,
//!               chain = [ (b)-->(c) ] }
//!   <child>
//! ```
//!
//! The intermediate variable `b` must be anonymous (unnamed), have no
//! labels (the v1 runtime does not apply mid-chain label filters), have no
//! inline attribute predicates, and not be referenced by any ancestor of the
//! outer CT. Both edges must be anonymous, non-bidirectional, non-variable-
//! length, and have no inline attribute predicates. Both ops must have empty
//! `sibling_edges` and `transposed = false`. When any condition fails the
//! pair is left alone and the fast/slow paths run as before.

use arcstr::ArcStr;
use orx_tree::{DynTree, NodeRef, Traversal};

use crate::parser::ast::VarKey;

use super::super::IR;
use super::Optimizer;
use super::references::ir_references_variable;
/// True when the QueryRelationship's inline-attrs tree is the empty `{}` map.
fn rel_attrs_empty(
    rel: &crate::parser::ast::QueryRelationship<ArcStr, ArcStr, crate::parser::ast::Variable>
) -> bool {
    use crate::parser::ast::ExprIR;
    let root = rel.attrs.root();
    matches!(root.data(), ExprIR::Map) && root.children().next().is_none()
}

/// True when no operator anywhere in the plan references the variable
/// `key`. Reuses the per-IR-node reference check from
/// [`ir_references_variable`], which reports false for the traversal
/// operators themselves, so the two hops being fused never veto their own
/// intermediate.
///
/// Whole-plan rather than the ancestor spine. The predicate that must not be
/// dropped is the intermediate's own inline attrs, and the planner emits that
/// Filter directly above the operator that binds it — i.e. *between* the two
/// hops, which is below the parent, not above it. Walking upwards from the
/// parent would miss it. Fusion happens to be blocked in that case anyway,
/// because the pass requires the child to be a direct CondTraverse child and
/// the interposed Filter breaks the adjacency, but that is a structural
/// accident: it protects the plan only for as long as nobody teaches this pass
/// to see through Filters. Checking the whole plan states the requirement
/// instead of relying on the shape.
fn intermediate_unreferenced(
    plan: &DynTree<IR>,
    key: VarKey,
) -> bool {
    // Two local traversers: the plan walk holds one while each node's check
    // walks its expressions with the other. Only reached for a candidate
    // CondTraverse pair, so these are not on the common path.
    let mut nodes = Traversal.bfs();
    let mut exprs = Traversal.bfs();
    !plan
        .root()
        .indices_with(&mut nodes)
        .any(|idx| ir_references_variable(plan.node(idx).data(), key, &mut exprs))
}

/// Returns true when `parent_ct` (outer) and `child_ct` (its only CT child)
/// can be fused into a single CondTraverse.
fn can_fuse(
    parent_ct: &IR,
    child_ct: &IR,
    plan: &DynTree<IR>,
) -> bool {
    let (
        IR::CondTraverse {
            relationship: p_rel,
            emit_relationship: p_emit,
            sibling_edges: p_sib,
            transposed: p_trans,
            chain: _p_chain,
            optional: p_opt,
            bind_relationship: true,
            ..
        },
        IR::CondTraverse {
            relationship: c_rel,
            emit_relationship: c_emit,
            sibling_edges: c_sib,
            transposed: c_trans,
            chain: c_chain,
            optional: c_opt,
            bind_relationship: true,
            ..
        },
    ) = (parent_ct, child_ct)
    else {
        return false;
    };

    // Optional traverses null-pad unmatched rows; fusing them into a chain
    // would lose that per-hop semantics.
    if *p_opt || *c_opt {
        return false;
    }

    // Direction simplification: only fuse when both hops are storage-direction.
    if *p_trans || *c_trans {
        return false;
    }
    // Anonymous edges only (criteria for skipping edge binding mid-chain and
    // for matching C's `_should_populate_edge` gate).
    if !p_rel.alias.is_unnamed() || !c_rel.alias.is_unnamed() {
        return false;
    }
    // emit_relationship must be off on both — non-anonymous edges aren't
    // collapsible (would lose per-edge bindings). reduce_expand_into has
    // already turned off emit for unreferenced anonymous edges.
    if *p_emit || *c_emit {
        return false;
    }
    // Sibling edge uniqueness needs per-edge inspection — skip.
    if !p_sib.is_empty() || !c_sib.is_empty() {
        return false;
    }
    // No bidirectional or variable-length hops.
    if p_rel.bidirectional || c_rel.bidirectional {
        return false;
    }
    if p_rel.min_hops.is_some() || c_rel.min_hops.is_some() {
        return false;
    }
    // No inline attribute predicates on edges or endpoints.
    if !rel_attrs_empty(p_rel) || !rel_attrs_empty(c_rel) {
        return false;
    }
    // Intermediate node = parent.from = child.to. Must be the same alias.
    if p_rel.from.alias.key() != c_rel.to.alias.key() {
        return false;
    }
    // Intermediate node anonymous, no labels, no inline attrs.
    let intermediate = &p_rel.from;
    if !intermediate.alias.is_unnamed() {
        return false;
    }
    if !intermediate.labels.is_empty() {
        return false;
    }
    // The intermediate's own inline attrs no longer live on the pattern; if it
    // had any they are a Filter now, which the reference check below catches.
    //
    // Endpoint inline attrs on the entry hop's `from` and the final `to` are
    // handled by the surrounding Filter nodes the planner emits, and those
    // endpoints survive fusion, so they need no check here.
    // The child's `from` and parent's `to` are external to the fused chain.
    // Already-fused chain entries on the child stay storage-direction by
    // construction (the pass only ever inserts non-transposed hops).
    let _ = c_chain;

    // The intermediate disappears from the binding set on fusion, so nothing
    // anywhere may still read it.
    if !intermediate_unreferenced(plan, intermediate.alias.key()) {
        return false;
    }
    // Neither may the edges. A fused chain binds no per-hop edge, so a
    // predicate on one has nothing left to test — an inline `-[{k: 1}]->` is a
    // Filter above the hop at this point (it only moves into the operator
    // after this pass has run), and that Filter is what this check sees. This
    // replaces the old `rel_attrs_empty` probe, which read the attrs directly
    // back when they were still on the pattern.
    for edge in [&p_rel.alias, &c_rel.alias] {
        if !intermediate_unreferenced(plan, edge.key()) {
            return false;
        }
    }
    true
}

impl Optimizer {
    pub(super) fn fuse_anonymous_traverse(&mut self) {
        let plan = &mut self.plan;
        let traverser = &mut self.traverser;
        // A node or edge deleted earlier in the query stays in the matrices until
        // commit. The fused F·A1·…·An product cannot tell such an entity from a
        // live one at an intermediate hop (nor can it skip a deleted edge), while
        // an unfused chain of traversals filters pending deletes at every hop.
        if plan
            .root()
            .indices_with(traverser)
            .any(|idx| matches!(plan.node(idx).data(), IR::Delete { .. }))
        {
            return;
        }
        loop {
            // Find one fusable pair (parent CT, child CT). Restart after each
            // mutation to avoid stale node indices.
            let mut fuse_target: Option<orx_tree::NodeIdx<orx_tree::Dyn<IR>>> = None;
            for idx in plan.root().indices_with(traverser) {
                let parent_node = plan.node(idx);
                if !matches!(parent_node.data(), IR::CondTraverse { .. }) {
                    continue;
                }
                if parent_node.num_children() != 1 {
                    continue;
                }
                let child_node = parent_node.child(0);
                if !matches!(child_node.data(), IR::CondTraverse { .. }) {
                    continue;
                }
                if can_fuse(parent_node.data(), child_node.data(), plan) {
                    fuse_target = Some(idx);
                    break;
                }
            }

            let Some(parent_idx) = fuse_target else { break };

            // Extract data we need before mutating.
            let parent_node = plan.node(parent_idx);
            let child_node = parent_node.child(0);
            let child_idx = child_node.idx();

            let (parent_rel, parent_emit, parent_sib, parent_chain) = if let IR::CondTraverse {
                relationship,
                emit_relationship,
                sibling_edges,
                chain,
                ..
            } = parent_node.data()
            {
                (
                    relationship.clone(),
                    *emit_relationship,
                    sibling_edges.clone(),
                    chain.clone(),
                )
            } else {
                unreachable!();
            };
            let (child_rel, child_chain) = if let IR::CondTraverse {
                relationship,
                chain,
                ..
            } = child_node.data()
            {
                (relationship.clone(), chain.clone())
            } else {
                unreachable!();
            };

            // Build the merged chain: child's existing chain (entry-side hops),
            // then the parent's relationship, then parent's existing chain.
            let mut merged_chain = child_chain;
            merged_chain.reserve_exact(parent_chain.len() + 1);
            merged_chain.push(parent_rel);
            merged_chain.extend(parent_chain);

            // Detach grandchildren (child CT's subtree) so we can reattach them
            // under the merged op.
            let grandchild_indices: Vec<_> =
                plan.node(child_idx).children().map(|c| c.idx()).collect();
            let grandchild_trees: Vec<DynTree<IR>> = grandchild_indices
                .into_iter()
                .map(|g_idx| plan.node_mut(g_idx).clone_as_tree())
                .collect();

            // Replace parent's data with the merged CondTraverse, then attach
            // grandchildren and prune the original child CT last — pruning may
            // invalidate other NodeIdx values under orx-tree's default memory
            // policy, so it must be the final mutation that uses parent_idx.
            *plan.node_mut(parent_idx).data_mut() = IR::CondTraverse {
                relationship: child_rel,
                emit_relationship: parent_emit,
                sibling_edges: parent_sib,
                transposed: false,
                chain: merged_chain,
                optional: false,
                bind_relationship: true,
            };
            // Attach the original grandchildren under the merged op (now parent
            // has [child_CT, g1, g2, ...]).
            for g_tree in grandchild_trees {
                plan.node_mut(parent_idx).push_child_tree(g_tree);
            }
            // Prune the original child CT, leaving [g1, g2, ...].
            plan.node_mut(child_idx).prune();
        }
    }
}
