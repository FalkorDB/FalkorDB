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
//! **Cartesian product count:**
//!
//! ```text
//! Before:                            After:
//!
//! Aggregate(COUNT(*))                Project(product of label counts)
//!   CartesianProduct
//!     NodeByLabelScan(a:LabelA)
//!     NodeByLabelScan(b:LabelB)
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
/// Detects a simple `MATCH ... RETURN COUNT(x)` with no filters, and replaces
/// the Aggregate + scan subtree with a Project that emits the count as a
/// constant integer.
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

    // The aggregation expression must be count(var), count(non-null literal)
    // or count(*).
    let count_input = extract_count_input(agg_expr)?;

    // Examine the child of the Aggregate node.
    if node.num_children() != 1 {
        return None;
    }
    let child = node.child(0);

    let count = match child.data() {
        // MATCH (n) RETURN COUNT(n)
        IR::AllNodeScan(node) if count_input.matches(&node.alias) && child.num_children() == 0 => {
            Some(graph.node_count() as i64)
        }
        // MATCH (n:Label) RETURN COUNT(n)
        IR::NodeByLabelScan { node, .. }
            if count_input.matches(&node.alias)
                && child.num_children() == 0
                && node.labels.len() == 1 =>
        {
            // Get count for the single label (the scan label).
            let label = node.labels.iter().next().unwrap();
            Some(graph.label_node_count(label.as_str()) as i64)
        }
        // Independent, bare node scans form a Cartesian product whose row
        // count is the product of their graph-maintained cardinalities.
        IR::CartesianProduct => cartesian_product_count(&child, count_input, graph),
        // MATCH ()-[r]->() RETURN COUNT(r) or MATCH ()-[r:Type]->() RETURN COUNT(r)
        // Also handles bidirectional: MATCH ()-[r]-() RETURN COUNT(r)
        // Plan shape: CondTraverse { rel } with optional source node scan as child
        // Only safe when both endpoints are unlabeled and direction is not reversed.
        IR::CondTraverse {
            relationship,
            transposed,
            ..
        } if count_input.matches_variable(&relationship.alias) && !transposed => {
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

#[derive(Clone, Copy)]
enum CountInput {
    Variable { id: u32, scope_id: u32 },
    Rows,
}

impl CountInput {
    const fn matches(
        self,
        variable: &Variable,
    ) -> bool {
        match self {
            Self::Variable { id, scope_id } => variable.id == id && variable.scope_id == scope_id,
            Self::Rows => true,
        }
    }

    const fn matches_variable(
        self,
        variable: &Variable,
    ) -> bool {
        matches!(
            self,
            Self::Variable { id, scope_id }
                if variable.id == id && variable.scope_id == scope_id
        )
    }
}

/// The count of rows for an input expression that is a variable or a
/// non-null literal (including the no-argument form of `count(*)`).
fn extract_count_input(expr: &DynTree<ExprIR<Variable>>) -> Option<CountInput> {
    let ExprIR::FuncInvocation(func) = expr.root().data() else {
        return None;
    };
    if func.name != "count" {
        return None;
    }
    let root = expr.root();
    match root.num_children() {
        1 => Some(CountInput::Rows),
        2 => match root.child(0).data() {
            ExprIR::Variable(var) => Some(CountInput::Variable {
                id: var.id,
                scope_id: var.scope_id,
            }),
            ExprIR::Constant(value) if !matches!(value, Value::Null) => Some(CountInput::Rows),
            _ => None,
        },
        _ => None,
    }
}

/// Count a Cartesian product only when every branch is a bare node scan.
fn cartesian_product_count(
    node: &DynNode<IR>,
    count_input: CountInput,
    graph: &Graph,
) -> Option<i64> {
    if node.num_children() < 2 {
        return None;
    }

    let mut product = 1_u128;
    let mut counted_variable_found = matches!(count_input, CountInput::Rows);

    for branch in node.children() {
        if branch.num_children() != 0 {
            return None;
        }

        let (count, variable) = match branch.data() {
            IR::AllNodeScan(node) => (graph.node_count(), &node.alias),
            IR::NodeByLabelScan { node, .. } if node.labels.len() == 1 => {
                let label = node.labels.iter().next().unwrap();
                (graph.label_node_count(label.as_str()), &node.alias)
            }
            _ => return None,
        };

        counted_variable_found |= count_input.matches(variable);
        product = product.checked_mul(u128::from(count))?;
    }

    if !counted_variable_found {
        return None;
    }

    i64::try_from(product).ok()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::graph::graph::Graph;
    use crate::graph::graphblas::test_init;
    use crate::index::index_docs::IndexDocs;
    use crate::parser::cypher::Parser;
    use crate::planner::Planner;
    use crate::planner::binder::Binder;
    use crate::runtime::functions::init_functions;
    use roaring::RoaringTreemap;

    fn optimize_count(
        query: &str,
        graph: &Graph,
    ) -> DynTree<IR> {
        let mut parser = Parser::new(query);
        parser.parse_parameters().unwrap();
        let raw = parser.parse().unwrap();
        let (ir, scope_vars) = Binder::default().bind(raw).unwrap();
        let plan = Planner::new(scope_vars).plan(ir);
        super::super::optimize(&plan, graph, &std::collections::HashMap::new()).unwrap()
    }

    #[test]
    fn reduces_count_over_cartesian_node_scans() {
        test_init::ensure_init();
        let _ = init_functions();

        let mut graph = Graph::new(8, 0, 0, 0, "reduce_count_cartesian").new_version();
        let ids: RoaringTreemap = graph
            .node_id_space()
            .reserve(5, &RoaringTreemap::new())
            .unwrap()
            .into_iter()
            .collect();
        graph.create_nodes(&ids).unwrap();

        let first = graph.get_label_id_mut("First");
        let second = graph.get_label_id_mut("Second");
        let node_ids: Vec<u64> = ids.iter().collect();
        let mut docs = IndexDocs::default();
        graph.set_node_labels_product(
            &node_ids[..2],
            &[u64::try_from(first.0).unwrap()],
            &mut docs,
            true,
        );
        graph.set_node_labels_product(
            &node_ids[2..],
            &[u64::try_from(second.0).unwrap()],
            &mut docs,
            true,
        );

        let optimized = optimize_count("MATCH (a:First), (b:Second) RETURN count(*)", &graph);
        let IR::Project { exprs, .. } = optimized.root().data() else {
            panic!("Cartesian count was not reduced");
        };
        assert!(matches!(
            exprs[0].1.root().data(),
            ExprIR::Constant(Value::Int(6))
        ));

        let variable_count = optimize_count("MATCH (a:First), (b:Second) RETURN count(a)", &graph);
        let IR::Project { exprs, .. } = variable_count.root().data() else {
            panic!("Cartesian variable count was not reduced");
        };
        assert!(matches!(
            exprs[0].1.root().data(),
            ExprIR::Constant(Value::Int(6))
        ));

        let null_count = optimize_count("MATCH (a:First), (b:Second) RETURN count(NULL)", &graph);
        assert!(matches!(null_count.root().data(), IR::Aggregate { .. }));

        let pending_write = optimize_count(
            "CREATE (:First) WITH 1 AS x MATCH (a:First), (b:Second) RETURN count(*)",
            &graph,
        );
        assert!(matches!(pending_write.root().data(), IR::Aggregate { .. }));

        let write_then_union = optimize_count(
            "CREATE (:First) RETURN 0 AS c UNION ALL MATCH (a:First), (b:Second) RETURN count(*) AS c",
            &graph,
        );
        assert!(matches!(write_then_union.root().data(), IR::Union));
        let count_branch = write_then_union.root().child(1);
        assert!(
            count_branch
                .indices::<orx_tree::Bfs>()
                .any(|idx| matches!(write_then_union.node(idx).data(), IR::Aggregate { .. })),
            "count reduction must be disabled when another UNION branch writes"
        );

        let write_then_distinct_union = optimize_count(
            "CREATE (:First) RETURN 0 AS c UNION MATCH (a:First), (b:Second) RETURN count(*) AS c",
            &graph,
        );
        assert!(matches!(
            write_then_distinct_union.root().data(),
            IR::Distinct
        ));
        assert!(
            write_then_distinct_union
                .root()
                .indices::<orx_tree::Bfs>()
                .any(|idx| {
                    matches!(
                        write_then_distinct_union.node(idx).data(),
                        IR::Aggregate { .. }
                    )
                }),
            "count reduction must be disabled below a Distinct-wrapped UNION"
        );

        let empty_count = optimize_count("MATCH (a:Absent), (b:Second) RETURN count(*)", &graph);
        assert!(matches!(
            empty_count.root().data(),
            IR::Project { exprs, .. }
                if matches!(exprs[0].1.root().data(), ExprIR::Constant(Value::Int(0)))
        ));

        for (branches, should_reduce) in [(27, true), (28, false), (55, false), (56, false)] {
            let scans = (0..branches)
                .map(|index| format!("(n{index})"))
                .collect::<Vec<_>>()
                .join(", ");
            let query = format!("MATCH {scans} RETURN count(*)");
            let optimized = optimize_count(&query, &graph);
            if should_reduce {
                let expected_count = 5_i64.pow(27);
                assert!(matches!(
                    optimized.root().data(),
                    IR::Project { exprs, .. }
                        if matches!(
                            exprs[0].1.root().data(),
                            ExprIR::Constant(Value::Int(value)) if *value == expected_count
                        )
                ));
            } else {
                assert!(
                    optimized
                        .root()
                        .indices::<orx_tree::Bfs>()
                        .any(|idx| matches!(optimized.node(idx).data(), IR::Aggregate { .. })),
                    "count reduction must fall back when {branches} scans overflow"
                );
            }
        }
    }
}
