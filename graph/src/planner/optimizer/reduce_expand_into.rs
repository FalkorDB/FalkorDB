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
use super::Optimizer;
use super::references::unread_by_ancestors;

impl Optimizer {
    pub(super) fn reduce_expand_into(&mut self) {
        let mut unread = Vec::new();
        unread_by_ancestors(
            &self.plan.root(),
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
            &mut self.traverser,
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
