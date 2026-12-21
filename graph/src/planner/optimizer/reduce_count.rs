//! Count reduction optimization pass.
//!
//! Replaces scan + aggregate patterns that simply count nodes or relationships
//! with a single `Project` node that reads the count directly from graph
//! metadata. This avoids scanning and aggregating all entities.
//!
//! ## Transformations
//!
//! **Node count (unlabeled):**
//!
//! ```text
//! Before:                     After:
//!
//! Aggregate(COUNT(n))         Project(node_count)
//!   AllNodeScan(n)
//! ```
//!
//! **Node count (labeled):**
//!
//! ```text
//! Before:                        After:
//!
//! Aggregate(COUNT(n))            Project(label_node_count)
//!   NodeByLabelScan(n:Label)
//! ```
//!
//! **Edge count:**
//!
//! ```text
//! Before:                                After:
//!
//! Aggregate(COUNT(r))                    Project(edge_count)
//!   CondTraverse(()-[r]->())
//! ```

use std::sync::Arc;

use orx_tree::{DynNode, DynTree, NodeRef};

use crate::{
    graph::graph::Graph,
    parser::ast::{ExprIR, Variable},
    runtime::value::Value,
    tree,
};

use super::super::IR;
use super::Optimizer;

/// Attempts to reduce a count aggregation to a direct graph metadata lookup.
///
/// Detects patterns where the entire query is a simple `MATCH ... RETURN COUNT(x)`
/// with no filters, and replaces the Aggregate + scan subtree with a Project
/// that emits the count as a constant integer.
impl Optimizer {
    pub(super) fn reduce_count(
        &mut self,
        graph: &Graph,
    ) {
        // Find the Aggregate to reduce; the walk ends before the plan changes.
        let Some((idx, (agg_var, count_value))) = self
            .plan
            .root()
            .indices_with(&mut self.traverser)
            .find_map(|idx| count_reduction(&self.plan.node(idx), graph).map(|r| (idx, r)))
        else {
            return;
        };

        // Replace the Aggregate subtree with a Project that emits the count
        // as a constant integer.
        let count_expr: Arc<DynTree<ExprIR<Variable>>> =
            Arc::new(tree!(ExprIR::Constant(Value::Int(count_value))));

        // First prune all children.
        while self.plan.node(idx).num_children() > 0 {
            let child_idx = self.plan.node(idx).child(0).idx();
            self.plan.node_mut(child_idx).prune();
        }

        // Then replace data. Only one reduction per plan: the plan shouldn't
        // have more than one such pattern.
        *self.plan.node_mut(idx).data_mut() = IR::Project {
            exprs: vec![(agg_var, count_expr)],
            copies: vec![],
        };
    }
}

/// The count `node` reduces to, with the variable it binds, when it is an
/// `Aggregate` computing only `count(x)` over a bare scan or traversal whose
/// count the graph keeps; `None` otherwise.
fn count_reduction(
    node: &DynNode<IR>,
    graph: &Graph,
) -> Option<(Variable, i64)> {
    let IR::Aggregate {
        keys,
        aggregations,
        projections,
        ..
    } = node.data()
    else {
        return None;
    };

    // Must have zero group-by keys, exactly one aggregation, zero projections.
    if !keys.is_empty() || aggregations.len() != 1 || !projections.is_empty() {
        return None;
    }

    let (agg_var, agg_expr) = &aggregations[0];

    // The aggregation expression must be a single count() function call
    // on a variable.
    let count_var_id = extract_count_variable(agg_expr)?;

    // Examine the child of the Aggregate node.
    if node.num_children() != 1 {
        return None;
    }
    let child = node.child(0);

    let count = match child.data() {
        // MATCH (n) RETURN COUNT(n)
        IR::AllNodeScan(node) if node.alias.id == count_var_id && child.num_children() == 0 => {
            Some(graph.node_count() as i64)
        }
        // MATCH (n:Label) RETURN COUNT(n)
        IR::NodeByLabelScan { node, .. }
            if node.alias.id == count_var_id
                && child.num_children() == 0
                && node.labels.len() == 1 =>
        {
            // Get count for the single label (the scan label).
            let label = node.labels.iter().next().unwrap();
            Some(graph.label_node_count(label.as_str()) as i64)
        }
        // MATCH ()-[r]->() RETURN COUNT(r) or MATCH ()-[r:Type]->() RETURN COUNT(r)
        // Also handles bidirectional: MATCH ()-[r]-() RETURN COUNT(r)
        // Plan shape: CondTraverse { rel } with optional source node scan as child
        // Only safe when both endpoints are unlabeled and direction is not reversed.
        IR::CondTraverse {
            relationship,
            transposed,
            ..
        } if relationship.alias.id == count_var_id && !transposed => {
            // The CondTraverse can optionally have a single source scan child
            // (AllNodeScan or NodeByLabelScan). Check that it's a simple scan pattern.
            let has_valid_child = if child.num_children() == 0 {
                true
            } else if child.num_children() == 1 {
                // Check if the single child is a simple scan node
                let grandchild = child.child(0);
                matches!(
                    grandchild.data(),
                    IR::AllNodeScan(_) | IR::NodeByLabelScan { .. }
                ) && grandchild.num_children() == 0
            } else {
                false
            };

            if !has_valid_child {
                return None;
            }

            // Skip when endpoints have labels — the graph-level count
            // doesn't account for endpoint label filtering.
            if !relationship.from.labels.is_empty() || !relationship.to.labels.is_empty() {
                return None;
            }
            // For bidirectional patterns, count is still the total directional count
            // since we're matching edges in either direction (all edges match).
            // Compute the edge count based on relationship types.
            if relationship.types.is_empty() {
                // Untyped: total relationship count.
                Some(graph.relationship_count() as i64)
            } else {
                // Typed: sum counts per type.
                let mut total: i64 = 0;
                for type_name in &relationship.types {
                    if let Some(type_id) = graph.get_type_id(type_name.as_str()) {
                        total += graph.type_edge_count(usize::from(type_id)) as i64;
                    }
                    // If the type doesn't exist, its count is 0.
                }
                Some(total)
            }
        }
        _ => None,
    };

    count.map(|count| (agg_var.clone(), count))
}

/// If the expression is `count(var)`, returns `Some(var.id)`.
/// Returns `None` for any other expression shape.
fn extract_count_variable(expr: &DynTree<ExprIR<Variable>>) -> Option<u32> {
    let ExprIR::FuncInvocation(func) = expr.root().data() else {
        return None;
    };
    if func.name != "count" {
        return None;
    }
    // count(var) has the counted variable as the first child.
    // There may be an additional __agg_order_by_placeholder__ child.
    let root = expr.root();
    if root.num_children() == 0 {
        return None;
    }
    let child = root.child(0);
    if let ExprIR::Variable(var) = child.data() {
        Some(var.id)
    } else {
        None
    }
}
