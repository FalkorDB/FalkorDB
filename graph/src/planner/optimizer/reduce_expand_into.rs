//! Reduces ExpandInto/CondTraverse `emit_relationship` to false when the
//! edge variable is not consumed by any ancestor operator.
//!
//! When `emit_relationship` is true, these operators produce one output row
//! per matching edge. When false, they collapse multi-edges into one row per
//! (src, dst) pair. The planner conservatively sets it to true for all
//! non-anonymous edges, but many queries name an edge variable without
//! actually consuming it (e.g. `MATCH (a)-[e]->(b) RETURN a, b`).
//!
//! This pass walks ancestors of each ExpandInto/CondTraverse to check
//! whether any expression references the edge alias. If the edge is never
//! consumed, `emit_relationship` is set to false.

use super::super::IR;
use orx_tree::NodeRef;

use super::Optimizer;

impl Optimizer {
    pub(super) fn reduce_expand_into(&mut self) {
        let mut unread = Vec::new();
        self.unread_by_ancestors(
            self.plan.root().idx(),
            &|ir| match ir {
                IR::ExpandInto {
                    emit_relationship: true,
                    relationship,
                    ..
                }
                | IR::CondTraverse {
                    emit_relationship: true,
                    relationship,
                    ..
                } => Some(relationship.alias.key()),
                _ => None,
            },
            &mut unread,
        );
        for idx in unread {
            match self.plan.node_mut(idx).data_mut() {
                IR::ExpandInto {
                    emit_relationship, ..
                }
                | IR::CondTraverse {
                    emit_relationship, ..
                } => {
                    *emit_relationship = false;
                }
                _ => {}
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use orx_tree::{Bfs, DynTree, NodeRef};

    use super::super::Optimizer;
    use crate::parser::cypher::Parser;
    use crate::planner::{IR, Planner, binder::Binder};
    use crate::runtime::functions::init_functions;

    /// Compiles `query` through parse → bind → plan, then runs only this
    /// pass. The skipped passes need a live GraphBLAS context and do not
    /// change which operators consume an edge alias.
    fn optimized_plan(query: &str) -> DynTree<IR> {
        let _ = init_functions();
        let mut parser = Parser::new(query);
        parser.parse_parameters().expect("parse parameters");
        let raw = parser.parse().expect("parse");
        let (ir, scope_vars) = Binder::default().bind(raw).expect("bind");
        let mut optimizer = Optimizer::new(Planner::new(scope_vars).plan(ir));
        optimizer.reduce_expand_into();
        optimizer.plan
    }

    fn emit_flags(plan: &DynTree<IR>) -> Vec<bool> {
        plan.root()
            .indices::<Bfs>()
            .filter_map(|idx| match plan.node(idx).data() {
                IR::CondTraverse {
                    emit_relationship, ..
                }
                | IR::ExpandInto {
                    emit_relationship, ..
                } => Some(*emit_relationship),
                _ => None,
            })
            .collect()
    }

    /// #4506: the edge is read only inside the `CALL {}` body, which sits in
    /// the `Apply` node's other subtree — not on the traverse's ancestor
    /// chain. Collapsing to one row per (src, dst) pair drops a parallel
    /// relationship the identity subquery should preserve.
    #[test]
    fn edge_read_only_inside_call_body_still_emits_per_edge() {
        let plan = optimized_plan(
            "MATCH ()-[n]->() CALL { WITH n RETURN n AS n1 } WITH n1 AS n RETURN n.i",
        );
        assert_eq!(emit_flags(&plan), vec![true]);
    }

    /// A `CALL {}` body that does not import the edge is not a reader:
    /// the edge still collapses. Guards against keeping every edge that
    /// merely has an `Apply` ancestor.
    #[test]
    fn edge_unread_inside_non_importing_call_collapses() {
        let plan = optimized_plan("MATCH ()-[n]->() CALL { RETURN 1 AS x } RETURN x");
        assert_eq!(emit_flags(&plan), vec![false]);
    }

    /// Same shape as the `CALL {}` case: the edge is read only inside the
    /// `FOREACH` body, the `ForEach` node's other subtree. Collapsing to
    /// one row per (src, dst) pair would run the body once for parallel
    /// relationships instead of once per relationship.
    #[test]
    fn edge_read_only_inside_foreach_body_still_emits_per_edge() {
        let plan = optimized_plan("MATCH ()-[n]->() FOREACH (x IN [1] | SET n.v = 1)");
        assert_eq!(emit_flags(&plan), vec![true]);
    }

    /// A `FOREACH` body that does not read the edge is not a reader: the
    /// edge still collapses. Guards against keeping every edge that merely
    /// has a `ForEach` ancestor.
    #[test]
    fn edge_unread_inside_foreach_body_collapses() {
        let plan = optimized_plan("MATCH ()-[n]->() FOREACH (x IN [1] | CREATE (:X))");
        assert_eq!(emit_flags(&plan), vec![false]);
    }

    #[test]
    fn named_but_unread_edge_collapses() {
        let plan = optimized_plan("MATCH (a:N)-[r:R]->(b:N) RETURN a.v, b.v");
        assert_eq!(emit_flags(&plan), vec![false]);
    }
}
