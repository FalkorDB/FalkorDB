//! Query plan generation from bound AST.
//!
//! The planner converts a bound Cypher AST into a logical execution plan (IR tree).
//! This phase determines the order of operations and which algorithms to use for
//! pattern matching.
//!
//! ## Plan Structure
//!
//! The plan is a tree where:
//! - Leaf nodes produce tuples (scans, argument)
//! - Internal nodes transform/filter tuples from children
//! - The root produces the final result
//!
//! ## Key Planning Decisions
//!
//! 1. **Scan selection**: Chooses between label scans, index scans, or ID lookups
//! 2. **Join ordering**: Determines order of pattern matching for efficiency
//! 3. **Projection placement**: Decides when to project/aggregate
//! 4. **Filter pushdown**: Places filters as early as possible
//!
//! ## IR Operators
//!
//! - **NodeByLabelScan**: Scan all nodes with a label
//! - **NodeByIndexScan**: Use an index for node lookup
//! - **CondTraverse**: Traverse relationships conditionally
//! - **ExpandInto**: Check for relationship between known nodes
//! - **Filter**: Apply predicate to filter tuples
//! - **Project**: Compute new values from existing
//! - **Aggregate**: Group and aggregate tuples
//! - **Sort/Skip/Limit**: Order and paginate results

use arcstr::ArcStr;
pub mod binder;
mod hop_order;
pub mod optimizer;
pub mod tree;

use std::{
    collections::{HashMap, HashSet},
    fmt::Display,
    sync::Arc,
};

use crate::parser::cypher::TOO_DEEP;
use crate::planner::hop_order::{HopShape, self_loops_after_binders};
use crate::planner::optimizer::collect_expr_scoped_variables;
use crate::planner::optimizer::collect_single_variable_conjuncts;
use crate::planner::optimizer::push_filters_down::blocks_filters;
use crate::planner::optimizer::references::ir_references_variable;
use crate::planner::optimizer::{endpoint_scan_score, walk_scans_to_endpoint};
use crate::runtime::functions::{FnType, Type, get_functions};
use crate::runtime::value::Value;
use crate::tree;

use orx_tree::{Bfs, Dyn, DynNode, DynTree, NodeIdx, NodeRef, Side, Traversal, Traverser};

use crate::{
    entity_type::EntityType,
    index::indexer::{IndexQuery, IndexType},
    parser::ast::{
        AllShortestPaths, BoundQueryIR, ExprIR, NestedPlanRef, QueryExpr, QueryGraph, QueryIR,
        QueryNode, QueryPath, QueryRelationship, SetItem, SupportAggregation, VarKey, Variable,
    },
    runtime::functions::GraphFn,
    runtime::orderset::OrderSet,
};

/// Intermediate Representation (IR) for execution plan operators.
///
/// Each variant represents a physical operation in the query execution plan.
/// The plan forms a tree where data flows from leaves to root.
#[derive(Clone, Debug)]
pub enum IR {
    /// Receives input from parent operator.
    ///
    /// The payload lists the variables the argument rows are known to bind,
    /// by their `VarKey`: `Some(vars)` means the incoming rows bind
    /// exactly these variables, `None` means unknown (optimizers must stay
    /// conservative). The scope must be carried — `fresh_var` numbers ids
    /// per scope (`id = scope_vars[scope_id].len()`), so a bare id is
    /// ambiguous across scopes.
    Argument(Option<Vec<VarKey>>),
    /// OPTIONAL MATCH - returns nulls if no match
    Optional(Vec<Variable>),
    /// CALL procedure with arguments, yielding outputs
    ProcedureCall {
        func: Arc<GraphFn>,
        args: Vec<QueryExpr<Variable>>,
        yields: Vec<Variable>,
    },
    /// UNWIND list AS variable
    Unwind {
        expr: QueryExpr<Variable>,
        var: Variable,
    },
    /// CREATE pattern. Boxed: `QueryGraph` is 72 bytes inline.
    Create(Box<QueryGraph<ArcStr, ArcStr, Variable>>),
    /// MERGE pattern with ON CREATE/ON MATCH actions.
    /// Pattern boxed: with the inline 72-byte `QueryGraph` plus the two
    /// `Vec`s this variant was 120 bytes — the size cap of the whole `IR`
    /// enum, which every plan-tree node carries.
    Merge {
        pattern: Box<QueryGraph<ArcStr, ArcStr, Variable>>,
        on_create: Vec<SetItem<ArcStr, Variable>>,
        on_match: Vec<SetItem<ArcStr, Variable>>,
    },
    /// DELETE entities (detach flag for relationships)
    Delete {
        exprs: Vec<QueryExpr<Variable>>,
        detach: bool,
    },
    /// SET properties/labels
    Set(Vec<SetItem<ArcStr, Variable>>),
    /// REMOVE properties/labels
    Remove(Vec<QueryExpr<Variable>>),
    /// Scan all nodes (no label filter)
    AllNodeScan(Arc<QueryNode<ArcStr, Variable>>),
    /// Scan nodes by label.
    /// Scan all nodes with a given label.
    NodeByLabelScan {
        node: Arc<QueryNode<ArcStr, Variable>>,
    },
    /// Wraps a scan to include pending-created nodes and exclude pending-deleted
    /// nodes. Used inside MERGE match sub-plans so they see in-flight mutations.
    /// The optimizer is free to rewrite the child scan (e.g. to an index scan).
    IncludePending {
        node: Arc<QueryNode<ArcStr, Variable>>,
    },
    /// Scan nodes using an index
    NodeByIndexScan {
        node: Arc<QueryNode<ArcStr, Variable>>,
        index: ArcStr,
        query: Arc<IndexQuery<QueryExpr<Variable>>>,
    },
    /// Scan edges using an index, replacing CondTraverse when a filter
    /// can be pushed into the edge index.
    EdgeByIndexScan {
        relationship: Arc<QueryRelationship<ArcStr, ArcStr, Variable>>,
        query: Arc<IndexQuery<QueryExpr<Variable>>>,
        transposed: bool,
    },
    /// Scan nodes using a fulltext index
    NodeByFulltextScan {
        node: Variable,
        label: QueryExpr<Variable>,
        query: QueryExpr<Variable>,
        score: Option<Variable>,
    },
    /// Scan edges using a fulltext index
    EdgeByFulltextScan {
        edge: Variable,
        label: QueryExpr<Variable>,
        query: QueryExpr<Variable>,
        score: Option<Variable>,
    },
    /// Scan nodes using a KNN vector index. Mirrors
    /// [`NodeByFulltextScan`] but takes four input expressions
    /// (label, attribute, k, vector) and yields rows ordered by
    /// ascending distance.
    NodeByVectorScan {
        node: Variable,
        label: QueryExpr<Variable>,
        attr: QueryExpr<Variable>,
        k: QueryExpr<Variable>,
        vector: QueryExpr<Variable>,
        score: Option<Variable>,
    },
    /// Scan edges using a KNN vector index. Mirrors
    /// [`EdgeByFulltextScan`] but for vector indexes.
    EdgeByVectorScan {
        edge: Variable,
        label: QueryExpr<Variable>,
        attr: QueryExpr<Variable>,
        k: QueryExpr<Variable>,
        vector: QueryExpr<Variable>,
        score: Option<Variable>,
    },
    /// Lookup node by label and id
    NodeByLabelAndIdScan {
        node: Arc<QueryNode<ArcStr, Variable>>,
        filter: Vec<(QueryExpr<Variable>, ExprIR<Variable>)>,
    },
    /// Lookup node by id only
    NodeByIdSeek {
        node: Arc<QueryNode<ArcStr, Variable>>,
        filter: Vec<(QueryExpr<Variable>, ExprIR<Variable>)>,
    },
    /// Traverse relationships from known nodes.
    /// `emit_relationship`: when false, anonymous edge optimization applies —
    /// only one row per (src, dst) pair is emitted instead of one per edge.
    CondTraverse {
        relationship: Arc<QueryRelationship<ArcStr, ArcStr, Variable>>,
        emit_relationship: bool,
        /// Alias IDs of other relationship variables in the same MATCH clause
        /// component. Only these are checked for relationship uniqueness.
        sibling_edges: Vec<u32>,
        /// When true, the optimizer has swapped from/to relative to the edge
        /// direction in the graph. The runtime transposes the relationship
        /// scan accordingly.
        transposed: bool,
        /// Additional hops fused by `fuse_anonymous_traverse`, in traversal
        /// order. Empty for a single-hop CondTraverse. Each chain hop is an
        /// anonymous-edge, anonymous-intermediate-node traversal — only the
        /// final hop's `to` alias is bound at runtime.
        chain: Vec<Arc<QueryRelationship<ArcStr, ArcStr, Variable>>>,
        /// When true this traverse carries OPTIONAL MATCH semantics (fused
        /// from an `Optional` wrapper by `fuse_optional_traverse`): input rows
        /// producing no expansion are emitted with the traverse-introduced
        /// variables (edge + destination) bound to NULL.
        optional: bool,
        /// When false, nothing above this operator reads the edge alias, so it
        /// skips the per-row tensor lookup that resolves a representative edge
        /// id and leaves the edge column unbound. Distinct from
        /// `emit_relationship`, which only decides row *multiplicity*: an
        /// anonymous edge inside a named path emits one row per pair yet still
        /// has to be bound, because `PathBuilder` reads it. Conservatively
        /// `true` at planning time; lowered to `false` by the
        /// `reduce_bound_edge` optimizer pass.
        bind_relationship: bool,
    },
    /// Variable-length traversal (BFS) from known nodes
    CondVarLenTraverse {
        relationship: Arc<QueryRelationship<ArcStr, ArcStr, Variable>>,
        /// Optional per-hop edge filter absorbed from a WHERE clause by the optimizer.
        edge_filter: Option<QueryExpr<Variable>>,
        /// When false, the path/relationship-list binding (`relationship.alias`)
        /// is not consumed by any ancestor, so the operator skips materializing
        /// the per-row `Value::Path`. Conservatively `true` at planning time;
        /// lowered to `false` by the `reduce_var_len_path` optimizer pass.
        emit_path: bool,
        /// Named-path variable this traverse binds directly (in addition to the
        /// relationship alias) when the whole named path is exactly this one
        /// var-len pattern, letting the planner skip the `PathBuilder` op.
        path_var: Option<Variable>,
        /// True when both endpoints were already bound at planning time, so the
        /// traverse only verifies reachability between two known nodes
        /// ("Expand Into" in EXPLAIN output).
        expand_into: bool,
    },
    /// All shortest paths between two known nodes
    AllShortestPaths(Arc<QueryRelationship<ArcStr, ArcStr, Variable>>),
    /// Check relationship between two known nodes.
    /// `emit_relationship`: when false, anonymous edge optimization applies.
    ExpandInto {
        relationship: Arc<QueryRelationship<ArcStr, ArcStr, Variable>>,
        emit_relationship: bool,
        /// Alias IDs of other relationship variables in the same MATCH clause
        /// component. Only these are checked for relationship uniqueness.
        sibling_edges: Vec<u32>,
    },
    /// Build path objects from matched patterns
    PathBuilder(Vec<Arc<QueryPath<Variable>>>),
    /// Apply filter predicate
    Filter(QueryExpr<Variable>),
    /// Cartesian product of child results
    CartesianProduct,
    /// Value Hash Join: replaces CartesianProduct + equality Filter.
    /// Children: child(0) = left sub-plan, child(1) = right sub-plan.
    /// The join expressions (lhs_exp evaluated on left rows, rhs_exp on right rows)
    /// are stored here so the runtime can build a hash table.
    ValueHashJoin {
        lhs_exp: QueryExpr<Variable>,
        rhs_exp: QueryExpr<Variable>,
    },
    /// Apply = correlated join: for each row from child 0, run child 1
    Apply,
    /// Semi-join: passes through left row when right produces at least one result
    SemiApply,
    /// Anti-semi-join: passes through left row when right produces NO results
    AntiSemiApply,
    /// Or-apply-multiplexer: for each row from child 0 (bound branch),
    /// test condition branches (children 1..N) with short-circuit OR semantics.
    /// Passes through the row if ANY branch succeeds.
    /// `Vec<bool>` has one entry per condition branch: true means invert the
    /// branch result (anti-semi-join semantics for NOT-pattern predicates).
    /// Scalar filter branches are placed before pattern branches for efficiency.
    OrApplyMultiplexer(Vec<bool>),
    /// Load CSV file
    LoadCsv {
        file_path: QueryExpr<Variable>,
        headers: bool,
        delimiter: QueryExpr<Variable>,
        var: Variable,
    },
    /// Sort by expressions (bool = descending)
    Sort(Vec<(QueryExpr<Variable>, bool)>),
    /// Skip first N rows
    Skip(QueryExpr<Variable>),
    /// Limit to N rows
    Limit(QueryExpr<Variable>),
    /// Aggregate with grouping keys, aggregations, copy_from_parent, and projections
    Aggregate {
        names: Vec<Variable>,
        keys: Vec<(Variable, QueryExpr<Variable>)>,
        aggregations: Vec<(Variable, QueryExpr<Variable>)>,
        projections: Vec<(Variable, Variable)>,
    },
    /// Project expressions to new variables
    Project {
        exprs: Vec<(Variable, QueryExpr<Variable>)>,
        copies: Vec<(Variable, Variable)>,
    },
    /// Remove duplicate rows
    Distinct,
    /// Root of a plan whose expressions hold nested plans
    /// (`ExprIR::NestedPlan`). Child 0 is the query's plan and runs as if it
    /// were the root; child `1 + id` is nested plan `id`, which the evaluator
    /// runs on demand.
    NestedPlans,
    /// UNION of multiple sub-query branches.
    /// Each child is a fully-planned branch.
    Union,
    /// Commit write operations to graph
    Commit,
    /// FOREACH(var IN list | body_plan)
    /// Children: child(0) = body sub-plan
    ForEach {
        list: QueryExpr<Variable>,
        var: Variable,
    },
    /// CREATE INDEX operation
    CreateIndex {
        label: ArcStr,
        attrs: Vec<ArcStr>,
        index_type: IndexType,
        entity_type: EntityType,
        options: Option<QueryExpr<Variable>>,
    },
    /// DROP INDEX operation
    DropIndex {
        label: ArcStr,
        attrs: Vec<ArcStr>,
        index_type: IndexType,
        entity_type: EntityType,
    },
}

/// Returns true if the subtree rooted at `idx` contains any node matching `predicate`.
pub fn subtree_contains(
    plan: &DynTree<IR>,
    idx: orx_tree::NodeIdx<orx_tree::Dyn<IR>>,
    predicate: fn(&IR) -> bool,
) -> bool {
    plan.node(idx)
        .walk_with(&mut Traversal.bfs().over_nodes())
        .any(|n| predicate(n.data()))
}

/// Formats a relationship for variable-length traverse display, e.g.
/// `(n)-[e:R*1..INF]->(m)`.
///
/// Unlike the fixed-length traversals the hop range is part of the printed
/// pattern, and the arrow always points along the traversal direction — an
/// undirected pattern is still expanded from `from` towards `to`.
fn fmt_var_len_rel(rel: &QueryRelationship<ArcStr, ArcStr, Variable>) -> String {
    use itertools::Itertools;

    let alias = &rel.alias;
    let types = if rel.types.is_empty() {
        String::new()
    } else {
        format!(":{}", rel.types.iter().join("|"))
    };

    let min_hops = rel.min_hops.unwrap_or(1);
    let hops = if min_hops == 1 && rel.max_hops == Some(1) {
        String::new()
    } else {
        let max_hops = rel
            .max_hops
            .map_or_else(|| "INF".to_owned(), |m| m.to_string());
        format!("*{min_hops}..{max_hops}")
    };

    format!(
        "({})-[{alias}{types}{hops}]->({})",
        rel.from.alias, rel.to.alias
    )
}

/// Formats a relationship for CondTraverse/ExpandInto display.
/// Shows node labels and hides anonymous edge aliases.
fn fmt_rel_with_labels(rel: &QueryRelationship<ArcStr, ArcStr, Variable>) -> String {
    fmt_rel_with_labels_dir(rel, false)
}

fn fmt_rel_with_labels_dir(
    rel: &QueryRelationship<ArcStr, ArcStr, Variable>,
    transposed: bool,
) -> String {
    use itertools::Itertools;

    let (left_arrow, right_arrow) = if rel.bidirectional {
        ("", "")
    } else if transposed {
        ("<", "")
    } else {
        ("", ">")
    };

    let fmt_node = |node: &QueryNode<ArcStr, Variable>| -> String {
        if node.labels.is_empty() {
            node.alias.to_string()
        } else {
            format!("{}:{}", node.alias, node.labels.iter().join(":"))
        }
    };
    let from_str = rel.from.alias.to_string();
    let to_str = fmt_node(&rel.to);

    if rel.alias.is_unnamed() {
        format!("({from_str}){left_arrow}-{right_arrow}({to_str})")
    } else if rel.types.is_empty() {
        let alias = &rel.alias;
        format!("({from_str}){left_arrow}-[{alias}]-{right_arrow}({to_str})")
    } else {
        let alias = &rel.alias;
        let types = rel.types.iter().join("|");
        format!("({from_str}){left_arrow}-[{alias}:{types}]-{right_arrow}({to_str})")
    }
}

#[cfg_attr(tarpaulin, skip)]
impl Display for IR {
    fn fmt(
        &self,
        f: &mut std::fmt::Formatter<'_>,
    ) -> std::fmt::Result {
        match self {
            Self::Argument(_) => write!(f, "Argument"),
            Self::Optional(_) => write!(f, "Optional"),
            Self::ProcedureCall { .. } => write!(f, "ProcedureCall"),
            Self::Unwind { .. } => {
                write!(f, "Unwind")
            }
            Self::Create(pattern) => write!(f, "Create | {pattern}"),
            Self::Merge { pattern, .. } => write!(f, "Merge | {pattern}"),
            Self::Delete { .. } => write!(f, "Delete"),
            Self::Set(_) | Self::Remove(_) => write!(f, "Update"),
            Self::AllNodeScan(node) => {
                write!(f, "All Node Scan | {node}")
            }
            Self::NodeByLabelScan { node, .. } => {
                write!(f, "Node By Label Scan | {node}")
            }
            Self::IncludePending { node } => {
                write!(f, "Include Pending | {node}")
            }
            Self::NodeByIndexScan { node, .. } => {
                write!(f, "Node By Index Scan | {node}")
            }
            Self::EdgeByIndexScan {
                relationship: rel, ..
            } => {
                write!(f, "Edge By Index Scan | {}", fmt_rel_with_labels(rel))
            }
            Self::NodeByFulltextScan { .. } => {
                write!(f, "Node By Fulltext Index Scan")
            }
            Self::EdgeByFulltextScan { .. } => {
                write!(f, "Edge By Fulltext Index Scan")
            }
            Self::NodeByVectorScan { .. } => {
                write!(f, "Node By Vector Index Scan")
            }
            Self::EdgeByVectorScan { .. } => {
                write!(f, "Edge By Vector Index Scan")
            }
            Self::NodeByLabelAndIdScan { node, .. } => {
                write!(f, "Node By Label and ID Scan | {node}")
            }
            Self::NodeByIdSeek { .. } => write!(f, "NodeByIdSeek"),
            Self::CondTraverse {
                relationship: rel,
                transposed,
                chain,
                optional,
                ..
            } => {
                let name = if *optional {
                    "Optional Conditional Traverse"
                } else {
                    "Conditional Traverse"
                };
                if chain.is_empty() {
                    write!(f, "{name} | {}", fmt_rel_with_labels_dir(rel, *transposed))
                } else {
                    write!(
                        f,
                        "{name} | {} (+ {} fused hop{})",
                        fmt_rel_with_labels_dir(rel, *transposed),
                        chain.len(),
                        if chain.len() == 1 { "" } else { "s" }
                    )
                }
            }
            Self::CondVarLenTraverse {
                relationship: rel,
                expand_into,
                ..
            } => {
                let name = if *expand_into {
                    "Conditional Variable Length Traverse (Expand Into)"
                } else {
                    "Conditional Variable Length Traverse"
                };
                write!(f, "{name} | {}", fmt_var_len_rel(rel))
            }
            Self::AllShortestPaths(rel) => write!(f, "All Shortest Paths | {rel}"),
            Self::ExpandInto {
                relationship: rel, ..
            } => {
                write!(f, "Expand Into | {}", fmt_rel_with_labels(rel))
            }
            Self::PathBuilder(_) => write!(f, "PathBuilder"),
            Self::Filter(_) => write!(f, "Filter"),
            Self::CartesianProduct => write!(f, "Cartesian Product"),
            Self::ValueHashJoin { .. } => write!(f, "Value Hash Join"),
            Self::Apply => write!(f, "Apply"),
            Self::SemiApply => write!(f, "Semi Apply"),
            Self::AntiSemiApply => write!(f, "Anti Semi Apply"),
            Self::OrApplyMultiplexer(_) => write!(f, "Or Apply Multiplexer"),
            Self::LoadCsv { .. } => write!(f, "Load CSV"),
            Self::Sort(_) => write!(f, "Sort"),
            Self::Skip(_) => write!(f, "Skip"),
            Self::Limit(_) => write!(f, "Limit"),
            Self::Aggregate { .. } => write!(f, "Aggregate"),
            Self::Project { .. } => write!(f, "Project"),
            Self::Commit => write!(f, "Commit"),
            Self::ForEach { var, .. } => write!(f, "ForEach | {var}"),
            Self::Union => write!(f, "Union"),
            Self::NestedPlans => write!(f, "Nested Plans"),
            Self::Distinct => write!(f, "Distinct"),
            Self::CreateIndex { label, attrs, .. } => {
                write!(f, "Create Index | :{label}({attrs:?})")
            }
            Self::DropIndex { label, attrs, .. } => {
                write!(f, "Drop Index | :{label}({attrs:?})")
            }
        }
    }
}

/// Builds an equality filter expression from inline attributes on a pattern.
///
/// Given an alias and attrs like `{name: 'Alice', age: 30}`, returns
/// `alias.name = 'Alice' AND alias.age = 30`. Returns `None` if empty.
pub(super) fn inline_attrs_to_filter(
    alias: &Variable,
    attrs: &DynTree<ExprIR<Variable>>,
) -> Option<DynTree<ExprIR<Variable>>> {
    let mut filters: Vec<DynTree<ExprIR<Variable>>> = vec![];

    for attr in attrs.root().children() {
        let ExprIR::Constant(Value::String(attr_str)) = attr.data() else {
            unreachable!("inline attrs map children must be ExprIR::Constant(Value::String) keys");
        };
        let eq = tree!(
            ExprIR::Eq,
            tree!(
                ExprIR::Property(attr_str.clone()),
                tree!(ExprIR::Variable(alias.clone()))
            ),
            attr.child(0).as_cloned_subtree()
        );
        filters.push(eq);
    }

    if filters.is_empty() {
        None
    } else {
        Some(ExprIR::and_of(filters))
    }
}

/// Splits an inline-attribute map into the entries that may be checked where
/// `alias` is matched and the rest, returned as an equality filter.
///
/// An entry stays inline unless its value reads a variable in `pending`, the
/// variables this pattern binds that are not bound when `alias` is matched
/// (`local` lists the ones that are). The planner orders scans and traversals
/// freely, so only the variables bound before the pattern, the entity itself
/// and, for a relationship, its endpoints are known to be bound there.
fn split_inline_attrs(
    alias: &Variable,
    attrs: &QueryExpr<Variable>,
    pending: &HashSet<VarKey>,
    local: &[&Variable],
    lifted: &mut Vec<DynTree<ExprIR<Variable>>>,
    seen: &mut HashSet<(VarKey, usize)>,
) -> Option<QueryExpr<Variable>> {
    let reads_pending = |entry: &DynNode<ExprIR<Variable>>| {
        entry.walk::<Bfs>().any(|data| {
            matches!(
                data,
                ExprIR::Variable(v) if pending.contains(&v.key())
                    && !local.iter().any(|l| l.key() == v.key())
            )
        })
    };
    let moves: Vec<bool> = attrs
        .root()
        .children()
        .map(|entry| reads_pending(&entry))
        .collect();
    if !moves.contains(&true) {
        return None;
    }
    let mut kept = tree!(ExprIR::Map);
    let mut moved = tree!(ExprIR::Map);
    for (entry, moves) in attrs.root().children().zip(moves) {
        let target = if moves { &mut moved } else { &mut kept };
        target.root_mut().push_child_tree(entry.as_cloned_subtree());
    }
    // The binder clones an endpoint for each occurrence that writes its own
    // attrs, but the clones share the map: lift each map's filter once, as
    // `lower_inline_attrs` does, or a non-deterministic predicate runs twice.
    if seen.insert((alias.key(), Arc::as_ptr(attrs) as usize)) {
        lifted.extend(inline_attrs_to_filter(alias, &moved));
    }
    Some(Arc::new(kept))
}

/// Whether an inline-attribute map of `pattern` reads a variable in `visited`.
fn pattern_attrs_read_visited(
    pattern: &QueryGraph<ArcStr, ArcStr, Variable>,
    visited: &HashSet<VarKey>,
) -> bool {
    let reads = |attrs: &QueryExpr<Variable>| {
        attrs
            .root()
            .walk::<Bfs>()
            .any(|data| matches!(data, ExprIR::Variable(v) if visited.contains(&v.key())))
    };
    pattern.nodes().iter().any(|n| reads(&n.attrs))
        || pattern.relationships().iter().any(|r| reads(&r.attrs))
}

/// Takes the inline-attribute entries that read another variable of the same
/// pattern out of `pattern` and appends them to `lifted` as filters.
///
/// `(b), (c {v: b.v})` (one clause, two components) is planned as separate
/// components joined by a Cartesian product, and `(a {v: b.v})-->(b)` may be scanned from
/// either end. Checked inline, `c.v = b.v` would run where `b` is not bound
/// yet, and no row would pass. Applied above the whole pattern, like `WHERE`,
/// it sees every variable, and the optimizer can still push it down or turn
/// it into a hash join. Variable-length and shortest-path relationships keep
/// their attrs: those are per-edge predicates, not a property of one entity.
///
/// Returns `None` when no entry has to move.
fn lift_cross_entity_attrs(
    pattern: &QueryGraph<ArcStr, ArcStr, Variable>,
    visited: &HashSet<VarKey>,
    lifted: &mut Vec<DynTree<ExprIR<Variable>>>,
    lifted_rels: &mut HashSet<VarKey>,
) -> Option<QueryGraph<ArcStr, ArcStr, Variable>> {
    let pending: HashSet<VarKey> = pattern
        .variables()
        .map(|v| v.key())
        .filter(|key| !visited.contains(key))
        .collect();
    let before = lifted.len();
    // Relationship endpoints for the same node can be distinct `QueryNode`s
    // sharing one inline-attrs map. Cache the kept map by `(alias, original
    // map address)` so endpoints that shared a map before the lift still share
    // one after it, and `lower_inline_attrs` lowers it only once.
    let mut rewritten: HashMap<(VarKey, usize), Option<QueryExpr<Variable>>> = HashMap::new();
    let mut seen: HashSet<(VarKey, usize)> = HashSet::new();
    let mut rewrite_node = |node: &Arc<QueryNode<ArcStr, Variable>>,
                            lifted: &mut Vec<DynTree<ExprIR<Variable>>>,
                            seen: &mut HashSet<(VarKey, usize)>| {
        let key = (node.alias.key(), Arc::as_ptr(&node.attrs) as usize);
        let kept = rewritten.entry(key).or_insert_with(|| {
            split_inline_attrs(
                &node.alias,
                &node.attrs,
                &pending,
                &[&node.alias],
                lifted,
                seen,
            )
        });
        kept.as_ref().map_or_else(
            || node.clone(),
            |attrs| {
                Arc::new(QueryNode::new(
                    node.alias.clone(),
                    node.labels.clone(),
                    attrs.clone(),
                ))
            },
        )
    };
    // Like the planner, lift an endpoint's attrs from the relationship that
    // carries it, and from `nodes()` only a node no relationship touches: the
    // binder gives the relationship's endpoint its own copy of the map, and
    // reading both would apply one predicate twice.
    let endpoints: HashSet<VarKey> = pattern
        .relationships()
        .iter()
        .flat_map(|rel| [&rel.from, &rel.to])
        .map(|n| n.alias.key())
        .collect();
    let mut hops = Vec::new();
    for rel in pattern.relationships() {
        let from = rewrite_node(&rel.from, lifted, &mut seen);
        let to = rewrite_node(&rel.to, lifted, &mut seen);
        let attrs = if rel.min_hops.is_none() && rel.all_shortest_paths == AllShortestPaths::No {
            split_inline_attrs(
                &rel.alias,
                &rel.attrs,
                &pending,
                &[&rel.alias, &rel.from.alias, &rel.to.alias],
                lifted,
                &mut seen,
            )
        } else {
            None
        };
        if attrs.is_some() {
            lifted_rels.insert(rel.alias.key());
        }
        hops.push((from, to, attrs));
    }
    let mut res = QueryGraph::default();
    let mut dropped = Vec::new();
    for node in pattern.nodes() {
        let target = if endpoints.contains(&node.alias.key()) {
            &mut dropped
        } else {
            &mut *lifted
        };
        res.add_node(rewrite_node(node, target, &mut seen));
    }
    for (rel, (from, to, attrs)) in pattern.relationships().iter().zip(hops) {
        let mut new_rel = QueryRelationship::new(
            rel.alias.clone(),
            rel.types.clone(),
            attrs.unwrap_or_else(|| rel.attrs.clone()),
            from,
            to,
            rel.bidirectional,
            rel.min_hops,
            rel.max_hops,
        );
        new_rel.all_shortest_paths = rel.all_shortest_paths;
        res.add_relationship(Arc::new(new_rel));
    }
    for path in pattern.paths() {
        res.add_path(path.clone());
    }
    (lifted.len() > before).then_some(res)
}

/// Lowers a MATCH pattern element's inline attributes to a predicate, at most
/// once per (alias, attrs map) pair.
///
/// The planner reaches the same pattern element from several branches — a
/// relationship endpoint is visible as `rel.from`/`rel.to` and again in the
/// component's node list — and every branch used to lower it independently.
/// Two copies of the same predicate survive as `And(p, p)` once
/// `push_filters_down` merges the stacked filters, and that shape is not
/// servable by an index, so the query silently drops to a scan.
///
/// Identity, not equality, is the right question here: the binder builds a
/// fresh enriched clone for each occurrence that writes its own attrs
/// (`binder.rs`, the `has_extra_attrs` paths), so `(a {x:1})-->(c), (a {y:2})-->(d)`
/// legitimately carries two distinct maps for one alias and both must be
/// lowered. Reaching one map twice must not.
///
/// Keying on the address is sound because every attrs map reachable here is
/// owned by the `&QueryGraph` being planned — nodes and relationships hold
/// their `Arc`s for the whole call — so none can be freed and its address
/// reused while the set is alive.
///
/// Only ever call this for predicate positions. Inline attrs on a CREATE or
/// MERGE pattern are a *constructor* — `runtime/ops/create.rs` builds the
/// property template from them and `runtime/ops/merge.rs` builds the merge
/// lookup hash key — and those patterns never pass through here.
fn lower_inline_attrs(
    lowered: &mut HashSet<(VarKey, usize)>,
    alias: &Variable,
    attrs: &QueryExpr<Variable>,
) -> Option<DynTree<ExprIR<Variable>>> {
    if !lowered.insert((alias.key(), Arc::as_ptr(attrs) as usize)) {
        return None;
    }
    inline_attrs_to_filter(alias, attrs)
}

/// Returns `node` with its inline attributes removed, for embedding in a
/// match-side IR operator once [`lower_inline_attrs`] has turned them into a
/// `Filter`.
///
/// The predicate then has exactly one representation in the plan. Leaving a
/// second copy on the pattern invites every pass that touches it to re-derive
/// the filter — which is how the plan ended up with `And(p, p)` — and lets the
/// two disagree.
///
/// Returns the same `Arc` when there is nothing to strip, so the common case
/// allocates nothing.
///
/// Never call this on a CREATE or MERGE pattern: there `attrs` is the property
/// template for the entity being built, not a predicate.
fn strip_node_attrs(node: &Arc<QueryNode<ArcStr, Variable>>) -> Arc<QueryNode<ArcStr, Variable>> {
    if node.attrs.root().num_children() == 0 {
        return node.clone();
    }
    Arc::new(QueryNode::new(
        node.alias.clone(),
        node.labels.clone(),
        Arc::new(tree!(ExprIR::Map)),
    ))
}

/// Returns `rel` with its own and both endpoints' inline attributes removed.
/// See [`strip_node_attrs`].
///
/// Every operator that can carry an edge pattern now lowers its attrs:
/// `CondTraverse` and `ExpandInto` into a `Filter` above themselves (with
/// the operator told not to collapse parallel edges), and
/// `CondVarLenTraverse` and `AllShortestPaths` prune per edge during the walk.
/// Which of those the runtime does is decided when operators are built.
fn strip_rel_attrs(
    rel: &Arc<QueryRelationship<ArcStr, ArcStr, Variable>>
) -> Arc<QueryRelationship<ArcStr, ArcStr, Variable>> {
    let from = strip_node_attrs(&rel.from);
    let to = strip_node_attrs(&rel.to);
    if rel.attrs.root().num_children() == 0
        && Arc::ptr_eq(&from, &rel.from)
        && Arc::ptr_eq(&to, &rel.to)
    {
        return rel.clone();
    }
    let mut stripped = QueryRelationship::new(
        rel.alias.clone(),
        rel.types.clone(),
        Arc::new(tree!(ExprIR::Map)),
        from,
        to,
        rel.bidirectional,
        rel.min_hops,
        rel.max_hops,
    );
    stripped.all_shortest_paths = rel.all_shortest_paths;
    Arc::new(stripped)
}

/// Like [`strip_rel_attrs`], but keeps the edge's own attrs, for the
/// var-length walks: they prune on those per edge, which a `Filter` above the
/// walk cannot express (it would test an assembled path). Only the endpoints'
/// attrs, which are lowered to Filters, are stripped.
fn strip_endpoint_attrs(
    rel: &Arc<QueryRelationship<ArcStr, ArcStr, Variable>>
) -> Arc<QueryRelationship<ArcStr, ArcStr, Variable>> {
    let from = strip_node_attrs(&rel.from);
    let to = strip_node_attrs(&rel.to);
    if Arc::ptr_eq(&from, &rel.from) && Arc::ptr_eq(&to, &rel.to) {
        return rel.clone();
    }
    let mut stripped = QueryRelationship::new(
        rel.alias.clone(),
        rel.types.clone(),
        rel.attrs.clone(),
        from,
        to,
        rel.bidirectional,
        rel.min_hops,
        rel.max_hops,
    );
    stripped.all_shortest_paths = rel.all_shortest_paths;
    Arc::new(stripped)
}

/// Build a `hasLabels(var, [label1, label2, ...])` filter expression.
fn has_labels_filter(
    var: &Variable,
    labels: &[ArcStr],
) -> DynTree<ExprIR<Variable>> {
    let has_labels_fn = get_functions()
        .get("hasLabels", &FnType::Function)
        .expect("hasLabels function must exist");
    tree!(
        ExprIR::FuncInvocation(has_labels_fn),
        tree!(ExprIR::Variable(var.clone())),
        tree!(ExprIR::List; labels.iter().map(|l| tree!(ExprIR::Constant(Value::String(l.clone())))))
    )
}

/// Tallest plan [`Planner::check_depth`] lets through.
///
/// A last resort, not the working limit: [`with_plan_stack`] gives a tall
/// plan the stack it needs, so this only stops a pathological query from
/// asking for an unbounded one. C runs 5000 chained `UNWIND`s; this is twice
/// that.
pub const MAX_PLAN_DEPTH: usize = 10_000;

/// Whether this build's frames are far larger than an optimized one's: the
/// dev profile (what the sanitizer image is built with) has `debug_assertions`
/// on and, under AddressSanitizer, redzones around every frame. A plan level
/// then costs about 19 KiB of stack instead of 7, measured on the ASan image:
/// 1000 chained `OPTIONAL MATCH`es overflowed a segment sized at 16 KiB a
/// level, 600 did not.
const INSTRUMENTED_FRAMES: bool = cfg!(debug_assertions);

/// Plans no taller than this run on the calling thread's own stack.
///
/// The costliest plan levels measured (`OPTIONAL MATCH ... WHERE`,
/// `CALL {}`, `MERGE` per clause) take about 7 KiB of stack each through the
/// optimizer and the runtime in a release build, so 128 of them fit a 2 MiB
/// pool worker with room to spare; with instrumented frames (about 19 KiB)
/// roughly 108 would fit, and the threshold is held at 32 as a deliberate
/// safety margin. Nearly every query is far below it.
const SHALLOW_PLAN: usize = if INSTRUMENTED_FRAMES { 32 } else { 128 };

/// Stack [`with_plan_stack`] reserves per plan level: about twice the
/// costliest level measured in a release build, and 3.4 times in an
/// instrumented one.
const STACK_PER_LEVEL: usize = if INSTRUMENTED_FRAMES {
    64 * 1024
} else {
    16 * 1024
};

/// Stack [`with_plan_stack`] reserves on top of the per-level share, for what
/// runs below and above the plan's own recursion.
const STACK_BASE: usize = 1024 * 1024;

/// Stack for a plan `levels` tall: the base plus the per-level share. Callers
/// have already rejected anything past [`MAX_PLAN_DEPTH`], so this cannot
/// overflow in practice; saturating keeps a wrap from ever shrinking it.
const fn stack_size_for(levels: usize) -> usize {
    STACK_BASE.saturating_add(levels.saturating_mul(STACK_PER_LEVEL))
}

/// Runs `f`, which walks `plan` recursively, on a stack sized for `plan`.
///
/// The optimizer passes, the runtime operator build, every `next()` pull and
/// the operator tree's drop recurse once per plan level, and every clause
/// adds a level. A shallow plan runs `f` right here. A taller one runs it on
/// a fresh stack segment, on this same thread, sized from the plan's height.
/// Thread-locals, the Redis context and the GIL state all stay valid. The
/// segment is address space, mapped for the call and unmapped after it, and
/// only the pages the query touches are ever committed.
///
/// The `len()` test is O(1), so a shallow query pays one comparison.
pub fn with_plan_stack<R>(
    plan: &DynTree<IR>,
    f: impl FnOnce() -> R,
) -> R {
    if plan.len() <= SHALLOW_PLAN {
        return f();
    }
    let height = plan.root().height();
    if height <= SHALLOW_PLAN {
        return f();
    }
    stacker::grow(stack_size_for(height), f)
}

/// Levels one `CartesianProduct` branch can add while the optimizer works:
/// `push_filters_down` nests it under a Filter and a `CartesianProduct`, and
/// the join rewrite then turns that into a hash join. Each such rewrite uses up
/// a conjunct of the `Filter` on the product, so one conjunct adds no more.
const LEVELS_PER_CP_BRANCH: usize = 3;

/// [`optimizer_depth_bound`] never exceeds this many levels per plan node, so a
/// small enough plan needs no walk to know it stays shallow.
const MAX_GROWTH: usize = 2 * (1 + LEVELS_PER_CP_BRANCH);

/// Filters `push_filters_down` can make of a `Filter` over `expr`: one per
/// conjunct, and one more for each `OR` among them, which stays where it is
/// while what it implies for the input below moves down.
fn split_filters(expr: &DynNode<ExprIR<Variable>>) -> usize {
    match expr.data() {
        ExprIR::And => expr.children().map(|c| split_filters(&c)).sum(),
        ExprIR::Or => 2,
        _ => 1,
    }
}

/// What the worst path below a plan node adds up to, for
/// [`optimizer_depth_bound`].
#[derive(Clone, Copy, Default)]
struct PathBound {
    /// Levels, with what the products on the path have nested into so far.
    levels: usize,
    /// Filters split off so far above the next blocking operator.
    splits: usize,
    /// Places above that operator where a split-off filter can land.
    places: usize,
    /// Levels the products above that operator still have branches for.
    nesting: usize,
}

impl PathBound {
    const fn total(self) -> usize {
        self.levels + self.splits
    }

    /// The worst of two sibling paths, component by component.
    fn max(
        self,
        other: Self,
    ) -> Self {
        Self {
            levels: self.levels.max(other.levels),
            splits: self.splits.max(other.splits),
            places: self.places.max(other.places),
            nesting: self.nesting.max(other.nesting),
        }
    }

    /// Adds a `Filter` that can be split into `filters` on top of the path.
    ///
    /// Filters only move down, so it settles here what it can add: each part
    /// nests a product below or is split off, and split-off filters that land in
    /// the same place are merged, so a path gets at most one for each.
    fn filter(
        &mut self,
        filters: usize,
    ) {
        let nested = self.nesting.min(LEVELS_PER_CP_BRANCH * filters);
        self.nesting -= nested;
        self.levels += nested;
        self.splits = (self.splits + filters.saturating_sub(1)).min(self.places);
    }
}

/// The tallest `plan` can be once the optimizer has rewritten it.
///
/// A pass can make a plan far taller than it came in. A wide `CartesianProduct`
/// of N connected patterns becomes a chain of nested levels, one set per
/// branch, and the passes after it recurse once per level. A `Filter` over an
/// `AND` of K conjuncts is split by `push_filters_down` into up to K filters,
/// one per operator that binds what a conjunct reads (`MATCH (a)-->(b)-->(c)
/// WHERE a.v > 0 AND b.v > 0 AND c.v > 0` doubles its height). So the bound is
/// the height of the input plus, on the deepest root-to-leaf path:
///
/// - [`LEVELS_PER_CP_BRANCH`] levels for each branch of a `CartesianProduct`,
///   but no more than that for each conjunct that can reach it: a product with
///   no filter above stays as flat as it is;
/// - the filters its `Filter`s can be split into ([`split_filters`]). A filter
///   never moves past an operator that [`blocks_filters`], and filters that
///   meet are merged, so those above one such operator get, together, at most
///   one new filter for each level between the topmost of them and it.
///
/// That is at most [`MAX_GROWTH`] levels per node: its own, 3 more as a branch,
/// and a filter for each of those 4.
///
/// Other passes add at most a level next to an operator (a scan, a label
/// check), which the per-level stack budget has room for. Sibling subtrees (the
/// branches of a `UNION`, the sub-plans of an `Apply`) are independent, so only
/// the worst of them counts, and a plan that is wide for any other reason stays
/// as short as it is. The walk is iterative.
fn optimizer_depth_bound(plan: &DynTree<IR>) -> usize {
    // Pre-order (by pop), so every node comes after its parent.
    let mut nodes = Vec::new();
    let mut stack = vec![(plan.root().idx(), usize::MAX)];
    while let Some((idx, parent)) = stack.pop() {
        let pos = nodes.len();
        nodes.push((idx, parent));
        stack.extend(plan.node(idx).children().map(|child| (child.idx(), pos)));
    }
    // Children before parents: fold each subtree's worst path into its parent.
    let mut below = vec![PathBound::default(); nodes.len()];
    for (pos, &(idx, parent)) in nodes.iter().enumerate().rev() {
        let node = plan.node(idx);
        let mut path = below[pos];
        if node.num_children() > 0 {
            path.levels += 1;
        }
        match node.data() {
            IR::Filter(expr) => path.filter(split_filters(&expr.root())),
            ir if blocks_filters(ir) => {
                path = PathBound {
                    levels: path.total(),
                    ..PathBound::default()
                };
            }
            ir => {
                let nested = match ir {
                    IR::CartesianProduct => LEVELS_PER_CP_BRANCH * node.num_children(),
                    _ => 0,
                };
                path.nesting += nested;
                path.places += 1 + nested;
            }
        }
        if parent == usize::MAX {
            return path.total();
        }
        below[parent] = below[parent].max(path);
    }
    0
}

/// Runs `optimize`, the optimizer passes over `plan`, on a stack sized for the
/// tallest plan they can build from it ([`optimizer_depth_bound`]).
///
/// The input's height says nothing about that, so [`Planner::check_depth`]
/// rejects a plan whose bound exceeds [`MAX_PLAN_DEPTH`] before this runs, which
/// also caps the stack it reserves. The stack is address space: only the pages a
/// query touches are committed.
pub fn with_optimizer_stack<R>(
    plan: &DynTree<IR>,
    f: impl FnOnce() -> R,
) -> R {
    if plan.len() * MAX_GROWTH <= SHALLOW_PLAN {
        return f();
    }
    let bound = optimizer_depth_bound(plan);
    if bound <= SHALLOW_PLAN {
        return f();
    }
    stacker::grow(stack_size_for(bound), f)
}

/// Converts a bound Cypher AST into a logical execution plan (IR tree).
///
/// The planner maintains state across clauses:
/// - `visited` tracks which variable IDs have already been bound by earlier
///   scans or traversals, so we know whether a node needs a fresh scan
///   or can be referenced from the existing stream.
/// - `scope_vars` holds the binder-assigned variables grouped by scope ID,
///   used to mint fresh variable IDs for synthetic variables introduced
///   during pattern-predicate decomposition without collisions.
#[derive(Default)]
pub struct Planner {
    /// Keys of the variables that are already bound in the current
    /// execution stream.  Tracking scope alongside id prevents inner-scope
    /// variables from shadowing outer-scope variables with the same id.
    visited: HashSet<VarKey>,
    /// Binder-assigned variables grouped by scope ID.
    /// Used to derive fresh variable IDs within each scope.
    scope_vars: Vec<Vec<Variable>>,
    /// Labels already enforced for each bound variable (by a scan, a
    /// traversal's label mask, or an explicit hasLabels filter).  Labels on
    /// an already-bound variable that are missing from this set (e.g.
    /// clause-local labels from an OPTIONAL MATCH on a bound alias) must be
    /// re-verified with a hasLabels filter.
    verified_labels: HashMap<VarKey, OrderSet<ArcStr>>,
    /// Plans for the `ExprIR::NestedPlan`s minted so far, by id; `finish`
    /// hangs them under the plan's root.
    nested_plans: Vec<DynTree<IR>>,
    /// Variables bound by the list comprehensions, quantifiers and `reduce`s
    /// enclosing the expression `extract_pattern_comprehensions` is visiting,
    /// innermost last. A pattern comprehension reading one of them cannot be
    /// hoisted out of the loop and becomes a nested plan instead.
    loop_vars: Vec<Variable>,
    /// Pattern variables of the pattern comprehensions enclosing that
    /// expression. A nested plan inside one runs on the enclosing
    /// comprehension's rows, where they are bound.
    pattern_vars: Vec<Variable>,
}

/// A pattern comprehension (or inline pattern) hoisted out of a projection
/// expression, together with the comprehensions nested inside its own predicate
/// and result expression.
struct ExtractedComprehension {
    /// Variable the comprehension's collected list is bound to.
    var: Variable,
    /// Pattern the comprehension iterates over.
    graph: QueryGraph<ArcStr, ArcStr, Variable>,
    /// Optional `WHERE` predicate.
    where_filter: Option<Arc<DynTree<ExprIR<Variable>>>>,
    /// Expression collected for each match.
    result_expr: Arc<DynTree<ExprIR<Variable>>>,
    /// Paths to materialize before evaluating `result_expr`.
    paths: Vec<Arc<QueryPath<Variable>>>,
    /// Comprehensions nested within `where_filter` / `result_expr`, which may
    /// reference variables bound by `graph` and so must be applied inside this
    /// comprehension's sub-plan.
    nested: Vec<Self>,
}

/// What `extract_pattern_comprehensions` does with a bare existential
/// `Pattern` node.  Pattern comprehensions are always extracted; only
/// existential patterns are ambiguous, because they are a boolean in a
/// predicate but a list of paths anywhere else.
#[derive(Clone, Copy, PartialEq, Eq)]
enum PatternMode {
    /// Collect the matched paths into a list variable.  Used where the
    /// expression's value is what matters: projections, UNWIND, FOREACH.
    Collect,
    /// Leave the pattern in place for `collect_patterns_and_rebuild`, which
    /// turns it into a SemiApply / AntiSemiApply.  This is the preferred
    /// form in a WHERE predicate: a semi-join stops at the first match
    /// instead of materializing every path.
    SemiApply,
    /// Collect as in `Collect`, but yield `size(paths) > 0` so the result
    /// still reads as a boolean.  A `SemiApply` filters the whole row, so it
    /// cannot stand in for one operand of an operator like `XOR`; `Predicate`
    /// degrades to this once the walk descends past such an operator.
    Exists,
}

impl PatternMode {
    /// The mode to use for the children of `parent`.
    ///
    /// `SemiApply` only survives under the operators `expr_to_plan` can take
    /// apart.  Anywhere else the pattern is an ordinary operand and has to
    /// become a value.
    fn descend(
        self,
        parent: &ExprIR<Variable>,
    ) -> Self {
        if self == Self::SemiApply && !matches!(parent, ExprIR::And | ExprIR::Or | ExprIR::Not) {
            Self::Exists
        } else {
            self
        }
    }
}

impl Planner {
    #[must_use]
    pub fn new(scope_vars: Vec<Vec<Variable>>) -> Self {
        Self {
            visited: HashSet::new(),
            scope_vars,
            verified_labels: HashMap::new(),
            nested_plans: vec![],
            loop_vars: vec![],
            pattern_vars: vec![],
        }
    }

    /// Complete a plan built by `plan`: when its expressions hold nested
    /// plans, root it at `IR::NestedPlans` with the query's plan first and
    /// each nested plan after it, in id order.
    pub fn finish(
        &mut self,
        plan: DynTree<IR>,
    ) -> DynTree<IR> {
        if self.nested_plans.is_empty() {
            return plan;
        }
        let mut root = tree!(IR::NestedPlans, plan);
        for nested in std::mem::take(&mut self.nested_plans) {
            root.root_mut().push_child_tree(nested);
        }
        root
    }

    /// Rejects a plan that is, or can become under the optimizer, taller than
    /// [`MAX_PLAN_DEPTH`] ([`optimizer_depth_bound`]).
    ///
    /// Clauses stack: every `UNWIND`, `WITH`, `OPTIONAL MATCH`, `CALL {}`
    /// ... puts its operator on top of the previous clause's, so a long
    /// query is a tall plan, which [`with_plan_stack`] runs on a stack sized
    /// to match. Parsing, binding and planning are iterative over clauses and
    /// get here fine; the height walk itself is iterative too.
    pub fn check_depth(plan: &DynTree<IR>) -> Result<(), String> {
        // O(1): a plan this short cannot reach the cap, so a shallow query
        // never pays for the walk.
        if plan.len() > SHALLOW_PLAN && optimizer_depth_bound(plan) > MAX_PLAN_DEPTH {
            return Err(format!("{TOO_DEEP} {MAX_PLAN_DEPTH}"));
        }
        Ok(())
    }

    /// Rejects an optimized plan taller than [`MAX_PLAN_DEPTH`]: its actual
    /// height, the optimizer's growth allowance having been spent already.
    pub fn check_height(plan: &DynTree<IR>) -> Result<(), String> {
        if plan.root().height() > MAX_PLAN_DEPTH {
            return Err(format!("{TOO_DEEP} {MAX_PLAN_DEPTH}"));
        }
        Ok(())
    }

    /// Mint a fresh variable with an ID unique within the given scope.
    fn fresh_var(
        &mut self,
        scope_id: u32,
        ty: Type,
    ) -> Variable {
        let id = self.scope_vars[scope_id as usize].len() as u32;
        let var = Variable {
            alias: None,
            id,
            scope_id,
            ty,
        };
        self.scope_vars[scope_id as usize].push(var.clone());
        var
    }

    /// Attach `Argument` nodes to every leaf in the plan tree.
    ///
    /// When a sub-plan is used inside a correlated join (Apply, SemiApply, etc.),
    /// its leaves must receive the current row from the outer stream.  `Argument`
    /// is the operator that feeds the outer row into the sub-plan.
    ///
    /// MERGE nodes are treated specially: their last child is the match sub-plan
    /// which has its own Argument taps managed by MERGE planning. We must NOT
    /// descend into it. If MERGE has 2+ children, child(0) is the input pipeline
    /// and we descend into that. If MERGE has only 1 child (match branch), the
    /// runtime creates an inline Argument for the input.
    fn add_argument_to_leaves(
        tree: &mut DynTree<IR>,
        bound_vars: Option<&[VarKey]>,
    ) {
        let mut leaves = Vec::new();

        // DFS walk, but skip MERGE's internal match-branch sub-plan.
        let mut stack = vec![tree.root().idx()];
        while let Some(idx) = stack.pop() {
            let node = tree.node(idx);
            if matches!(node.data(), IR::Merge { .. }) {
                // Only descend into the input pipeline (child 0), not the
                // match branch (last child). If MERGE has only 1 child
                // (match-only), skip entirely — the runtime creates an
                // inline Argument for its input.
                if node.num_children() > 1 {
                    stack.push(node.child(0).idx());
                }
                continue;
            }
            if node.is_leaf() && !matches!(node.data(), IR::Argument(_)) {
                leaves.push(idx);
            } else {
                for i in 0..node.num_children() {
                    stack.push(node.child(i).idx());
                }
            }
        }

        // Add Argument node as a child to each leaf.
        for leaf_idx in leaves {
            tree.node_mut(leaf_idx)
                .push_child(IR::Argument(bound_vars.map(<[_]>::to_vec)));
        }
    }

    /// Wrap every `NodeByLabelScan` (and `AllNodeScan`) in `tree` with an
    /// `IncludePending` parent node. Must be called BEFORE `add_argument_to_leaves`
    /// so scans are still leaves when we restructure them.
    fn set_include_pending_on_scans(tree: &mut DynTree<IR>) {
        let indices = tree.root().indices::<Bfs>().collect::<Vec<_>>();
        for idx in indices {
            if !matches!(
                tree.node(idx).data(),
                IR::NodeByLabelScan { .. } | IR::AllNodeScan(_)
            ) {
                continue;
            }
            let original_data = std::mem::replace(
                tree.node_mut(idx).data_mut(),
                IR::Argument(None), // temporary placeholder
            );
            let node = match &original_data {
                IR::NodeByLabelScan { node } | IR::AllNodeScan(node) => node.clone(),
                _ => unreachable!(),
            };
            *tree.node_mut(idx).data_mut() = IR::IncludePending { node };
            tree.node_mut(idx).push_child(original_data);
        }
    }

    /// Check whether a rebuilt expression subtree references any of the given
    /// inline-pattern variable IDs.
    fn contains_inline_var(
        node: &DynNode<ExprIR<Variable>>,
        inline_var_ids: &HashSet<u32>,
    ) -> bool {
        let mut tr = Traversal.bfs().over_nodes();
        node.walk_with(&mut tr)
            .any(|n| matches!(n.data(), ExprIR::Variable(v) if inline_var_ids.contains(&v.id)))
    }

    /// Does this expression tree contain a pattern comprehension or an
    /// existential pattern that has to be planned as a sub-plan?
    fn has_pattern_expr(node: &DynNode<ExprIR<Variable>>) -> bool {
        match node.data() {
            ExprIR::PatternComprehension(_) | ExprIR::Pattern(_) => true,
            _ => node.children().any(|c| Self::has_pattern_expr(&c)),
        }
    }

    /// Is this an `Apply` that already holds its input stream?
    ///
    /// A WHERE-predicate pattern comprehension is applied as
    /// `Apply(input, sub_plan)`, so stitching has to descend past it to reach
    /// the input's leaves.  A single-child `Apply` is the opposite case — it is
    /// still waiting for stitching to supply child(0) — so it must be left
    /// alone.
    fn is_saturated_apply(
        tree: &DynTree<IR>,
        idx: NodeIdx<Dyn<IR>>,
    ) -> bool {
        matches!(tree.node(idx).data(), IR::Apply) && tree.node(idx).num_children() > 1
    }

    /// Walk past the Apply chain a clause operator (`ForEach`, `Unwind`,
    /// `Set`, `Remove`, `Delete`, `LoadCsv`, a procedure call or index query) carries
    /// for pattern comprehensions in its expressions, so the
    /// preceding clause is stitched below the sub-plans rather than as an
    /// extra child.
    ///
    /// A freshly planned `ForEach` holds its body as the last child, so only a
    /// second child can be the chain; the others are planned with no child at
    /// all, so any child they have is the chain.
    fn descend_clause_expr_applies(
        tree: &DynTree<IR>,
        mut idx: NodeIdx<Dyn<IR>>,
    ) -> NodeIdx<Dyn<IR>> {
        loop {
            let next = Self::descend_one_clause_expr_chain(tree, idx);
            // An Apply still waiting for its input is where stitching goes.
            // A chain that already has one sits on the Set holding a SET's
            // earlier items (see `QueryIR::Set`), whose input slot is below.
            if next == idx || matches!(tree.node(next).data(), IR::Apply) {
                return next;
            }
            idx = next;
        }
    }

    fn descend_one_clause_expr_chain(
        tree: &DynTree<IR>,
        mut idx: NodeIdx<Dyn<IR>>,
    ) -> NodeIdx<Dyn<IR>> {
        let min_children = match tree.node(idx).data() {
            IR::ForEach { .. } => 2,
            IR::Unwind { .. }
            | IR::Set(_)
            | IR::Remove(_)
            | IR::Delete { .. }
            | IR::LoadCsv { .. }
            | IR::ProcedureCall { .. }
            | IR::NodeByFulltextScan { .. }
            | IR::EdgeByFulltextScan { .. }
            | IR::NodeByVectorScan { .. }
            | IR::EdgeByVectorScan { .. } => 1,
            _ => return idx,
        };
        if tree.node(idx).num_children() >= min_children
            && matches!(tree.node(idx).child(0).data(), IR::Apply)
        {
            idx = tree.node(idx).child(0).idx();
            while Self::is_saturated_apply(tree, idx) {
                idx = tree.node(idx).child(0).idx();
            }
        }
        idx
    }

    /// Feed `input` into an Apply chain built by
    /// `extract_clause_expr_comprehensions`, as child(0) of its innermost,
    /// still single-child Apply.
    fn stitch_below_apply_chain(
        mut chain: DynTree<IR>,
        input: DynTree<IR>,
    ) -> DynTree<IR> {
        let mut idx = chain.root().idx();
        while Self::is_saturated_apply(&chain, idx) {
            idx = chain.node(idx).child(0).idx();
        }
        chain
            .node_mut(idx)
            .child_mut(0)
            .push_sibling_tree(Side::Left, input);
        chain
    }

    /// The variables an `Argument` tapping the current row binds: everything
    /// visited so far. Read it *before* planning the correlated sub-plan,
    /// which marks the pattern's own variables visited too.
    ///
    /// Passing this to [`Self::add_argument_to_leaves`] instead of `None`
    /// lets `select_scan_node` see that an endpoint is already bound by the
    /// outer row and start the traversal there. An opaque `Argument(None)`
    /// hides that, so a labelled far endpoint would outscore the bound one
    /// and the sub-plan would walk every relationship into that label.
    fn argument_vars(&self) -> Vec<VarKey> {
        self.visited.iter().copied().collect()
    }

    /// Build a pattern sub-plan for a graph, saving and restoring visited state.
    fn build_pattern_sub_plan(
        &mut self,
        graph: &QueryGraph<ArcStr, ArcStr, Variable>,
    ) -> DynTree<IR> {
        let saved = self.visited.clone();
        let saved_verified = self.verified_labels.clone();
        let mut sub_plan = self.plan_match(graph, None);
        self.visited = saved;
        self.verified_labels = saved_verified;
        Self::add_argument_to_leaves(&mut sub_plan, Some(&self.argument_vars()));
        sub_plan
    }

    /// Walk an expression tree and replace `PatternComprehension` / `Pattern`
    /// nodes with fresh variable references.  Returns the rebuilt expression
    /// and a list of extracted comprehensions ready for plan building.
    ///
    /// Comprehensions found inside another comprehension's predicate or result
    /// expression are collected into that comprehension's `nested` list rather
    /// than the caller's, because their patterns may reference variables the
    /// enclosing comprehension binds (e.g. `p` in
    /// `[(i)-->(p) | [(p)-->(o) | o.name]]`).  Those sub-plans therefore have to
    /// be applied inside the enclosing comprehension's sub-plan.
    ///
    /// `mode` decides what happens to bare existential `Pattern` nodes; see
    /// [`PatternMode`].  Pattern comprehensions are always extracted.
    fn extract_pattern_comprehensions(
        &mut self,
        node: &DynNode<ExprIR<Variable>>,
        scope_id: u32,
        extracted: &mut Vec<ExtractedComprehension>,
        mode: PatternMode,
    ) -> DynTree<ExprIR<Variable>> {
        match node.data() {
            ExprIR::PatternComprehension(graph) => {
                let var = self.fresh_var(scope_id, Type::List(Box::new(Type::Any)));

                let mut nested = Vec::new();
                let outer_pattern_vars = self.pattern_vars.len();
                self.pattern_vars.extend(graph.variables());
                // The comprehension's own WHERE is a boolean per match and
                // its result a value, whatever context the comprehension
                // itself sits in.
                let where_tree = {
                    let t = self.extract_pattern_comprehensions(
                        &node.child(0),
                        scope_id,
                        &mut nested,
                        PatternMode::Exists,
                    );
                    if matches!(t.root().data(), ExprIR::Constant(Value::Bool(true))) {
                        None
                    } else {
                        Some(Arc::new(t))
                    }
                };
                let result_tree = Arc::new(self.extract_pattern_comprehensions(
                    &node.child(1),
                    scope_id,
                    &mut nested,
                    PatternMode::Collect,
                ));
                self.pattern_vars.truncate(outer_pattern_vars);

                let comprehension = ExtractedComprehension {
                    var,
                    graph: graph.as_ref().clone(),
                    where_filter: where_tree,
                    result_expr: result_tree,
                    paths: vec![],
                    nested,
                };
                self.hoist_or_nest(node, comprehension, extracted)
            }
            ExprIR::Pattern(graph) if mode != PatternMode::SemiApply => {
                let var = self.fresh_var(scope_id, Type::List(Box::new(Type::Any)));

                // Build a path variable and path component variables from the
                // graph's nodes and relationships in pattern order so the
                // sub-plan collects actual Path values instead of a
                // placeholder integer.
                let path_var = self.fresh_var(scope_id, Type::Path);
                let mut path_component_vars = Vec::new();
                let nodes = graph.nodes();
                let rels = graph.relationships();
                for i in 0..nodes.len() {
                    path_component_vars.push(nodes[i].alias.clone());
                    if i < rels.len() {
                        path_component_vars.push(rels[i].alias.clone());
                    }
                }
                let query_path = Arc::new(QueryPath::new(path_var.clone(), path_component_vars));

                let comprehension = ExtractedComprehension {
                    var,
                    graph: graph.as_ref().clone(),
                    where_filter: None,
                    result_expr: Arc::new(DynTree::new(ExprIR::Variable(path_var))),
                    paths: vec![query_path],
                    nested: vec![],
                };
                let list = self.hoist_or_nest(node, comprehension, extracted);
                if mode == PatternMode::Exists {
                    // The pattern was a predicate, so hand the caller a
                    // boolean rather than the list of matched paths.
                    let mut length = DynTree::new(ExprIR::Length);
                    length.root_mut().push_child_tree(list);
                    let mut gt = DynTree::new(ExprIR::Gt);
                    gt.root_mut().push_child_tree(length);
                    gt.root_mut().push_child(ExprIR::Constant(Value::Int(0)));
                    gt
                } else {
                    list
                }
            }
            _ => {
                let child_mode = mode.descend(node.data());
                // The loop variables this node binds, and the child from
                // which on they are in scope (the list itself is not).
                let (bound, first_scoped) = node.data().loop_vars();
                let bound: Vec<Variable> = bound.cloned().collect();
                let mut new_tree = DynTree::new(node.data().clone());
                for (i, child) in node.children().enumerate() {
                    let outer_len = self.loop_vars.len();
                    if i >= first_scoped {
                        self.loop_vars.extend(bound.iter().cloned());
                    }
                    // A list comprehension's WHERE and a quantifier's
                    // predicate are booleans per element: a bare pattern
                    // there is an existence test, never a list of paths.
                    let child_mode = if i == 1
                        && matches!(
                            node.data(),
                            ExprIR::ListComprehension(_) | ExprIR::Quantifier { .. }
                        ) {
                        PatternMode::Exists
                    } else {
                        child_mode
                    };
                    let child_tree = self
                        .extract_pattern_comprehensions(&child, scope_id, extracted, child_mode);
                    self.loop_vars.truncate(outer_len);
                    new_tree.root_mut().push_child_tree(child_tree);
                }
                new_tree
            }
        }
    }

    /// Stand-in for an extracted pattern comprehension: the variable its
    /// collected list is bound to, with the comprehension queued in
    /// `extracted` for its Apply sub-plan. When it reads a variable bound by
    /// an enclosing loop (see `loop_vars`) it cannot run before the loop, so
    /// it becomes a nested plan the evaluator runs for each iteration instead,
    /// as Neo4j's nested plan expressions do.
    fn hoist_or_nest(
        &mut self,
        node: &DynNode<ExprIR<Variable>>,
        comprehension: ExtractedComprehension,
        extracted: &mut Vec<ExtractedComprehension>,
    ) -> DynTree<ExprIR<Variable>> {
        let is_loop_var =
            |v: &Variable, loop_vars: &[Variable]| loop_vars.iter().any(|l| l.key() == v.key());
        let reads = Self::pattern_expr_variables(node);
        if !reads.iter().any(|v| is_loop_var(v, &self.loop_vars)) {
            let var = comprehension.var.clone();
            extracted.push(comprehension);
            return DynTree::new(ExprIR::Variable(var));
        }

        // The loop variables, and the pattern variables of any comprehension
        // it sits in, arrive in the argument row, bound like any variable of
        // the outer stream.
        let saved = self.visited.clone();
        for v in self.loop_vars.iter().chain(&self.pattern_vars) {
            self.visited.insert(v.key());
        }
        let plan = self.build_pattern_comprehension_plan(&comprehension);
        // What the nested plan reads from the row: variables bound outside
        // its own pattern. Listed as children so passes that ask what an
        // expression uses see them.
        let free: Vec<Variable> = reads
            .into_iter()
            .filter(|v| self.visited.contains(&v.key()))
            .collect();
        self.visited = saved;

        let id = self.nested_plans.len() as u32;
        self.nested_plans.push(plan);
        let mut res = DynTree::new(ExprIR::NestedPlan(Box::new(NestedPlanRef {
            id,
            result: comprehension.var,
        })));
        for v in free {
            res.root_mut().push_child(ExprIR::Variable(v));
        }
        res
    }

    /// Every variable a pattern comprehension or existential pattern
    /// mentions, in its pattern, predicate or result, nested ones included;
    /// each once.
    fn pattern_expr_variables(node: &DynNode<ExprIR<Variable>>) -> Vec<Variable> {
        let mut vars: Vec<Variable> = vec![];
        let mut add = |v: &Variable| {
            if !vars.iter().any(|w| w.key() == v.key()) {
                vars.push(v.clone());
            }
        };
        let mut stack = vec![node.clone()];
        while let Some(n) = stack.pop() {
            match n.data() {
                ExprIR::Variable(v) => add(v),
                ExprIR::PatternComprehension(graph) | ExprIR::Pattern(graph) => {
                    for v in graph.variables() {
                        add(&v);
                    }
                    for rel in graph.relationships() {
                        for attrs in [&rel.attrs, &rel.from.attrs, &rel.to.attrs] {
                            stack.push(attrs.root());
                        }
                    }
                    for n in graph.nodes() {
                        stack.push(n.attrs.root());
                    }
                }
                _ => {}
            }
            stack.extend(n.children());
        }
        vars
    }

    /// Extract the pattern comprehensions of a clause's list expression
    /// (`UNWIND`, `FOREACH`) into their own sub-plans.
    ///
    /// Returns the rewritten expression — each comprehension replaced by the
    /// variable holding its collected list — and an Apply chain to hang below
    /// the clause's operator.  The innermost Apply is deliberately left
    /// single-child: `plan_query` stitching inserts the preceding clause there
    /// as child(0) (see `descend_clause_expr_applies`).
    fn extract_list_expr_comprehensions(
        &mut self,
        mut expr: QueryExpr<Variable>,
        scope_id: u32,
    ) -> (QueryExpr<Variable>, Option<DynTree<IR>>) {
        let chain = self.extract_clause_expr_comprehensions([&mut expr], Some(scope_id));
        (expr, chain)
    }

    /// Extract the pattern comprehensions of a clause's expressions into
    /// their own sub-plans, rewriting each expression in place to reference
    /// the variable holding the collected list.
    ///
    /// Returns the Apply chain to hang below the clause's operator, left
    /// single-child for stitching as in `extract_list_expr_comprehensions`.
    /// With no `scope_id`, the fresh variables go in the scope of the
    /// pattern's first variable, as in `collect_patterns_and_rebuild`.
    fn extract_clause_expr_comprehensions<'a>(
        &mut self,
        exprs: impl IntoIterator<Item = &'a mut QueryExpr<Variable>>,
        scope_id: Option<u32>,
    ) -> Option<DynTree<IR>> {
        let mut extracted = Vec::new();
        for expr in exprs {
            let Some(pattern_scope) = Self::pattern_expr_scope(&expr.root()) else {
                continue;
            };
            let rebuilt = self.extract_pattern_comprehensions(
                &expr.root(),
                scope_id.unwrap_or(pattern_scope),
                &mut extracted,
                PatternMode::Collect,
            );
            *expr = Arc::new(rebuilt);
        }
        // Build the innermost Apply first (last comprehension), then wrap
        // outward, so the chain reads Apply(Apply(input, sub2), sub1).
        let mut chain: Option<DynTree<IR>> = None;
        for comprehension in extracted.iter().rev() {
            let sub_plan = self.build_pattern_comprehension_plan(comprehension);
            chain = Some(if let Some(inner) = chain {
                tree!(IR::Apply, inner, sub_plan)
            } else {
                tree!(IR::Apply, sub_plan)
            });
        }
        for c in &extracted {
            self.visited.insert(c.var.key());
        }
        chain
    }

    /// The scope of the first pattern comprehension or existential pattern
    /// in an expression tree, or `None` if it has neither.
    fn pattern_expr_scope(node: &DynNode<ExprIR<Variable>>) -> Option<u32> {
        match node.data() {
            ExprIR::PatternComprehension(graph) | ExprIR::Pattern(graph) => {
                graph.variables().next().map(|v| v.scope_id)
            }
            _ => node.children().find_map(|c| Self::pattern_expr_scope(&c)),
        }
    }

    /// Extract the parts of a WHERE predicate that need their own sub-plan:
    /// every pattern comprehension, plus any existential pattern sitting where
    /// `expr_to_plan` cannot reach it with a SemiApply (an `XOR` operand, a
    /// comparison, a function argument, …).  Each is replaced in the predicate
    /// by an expression over a variable, and returned as a sub-plan the caller
    /// must `Apply` below the `Filter` so that variable is bound by the time
    /// the predicate runs.
    ///
    /// Existential patterns the decomposer *can* reach are left alone, so the
    /// common `WHERE (a)-->(b)` shapes keep their cheaper semi-join plan.
    fn extract_filter_comprehensions(
        &mut self,
        filter: QueryExpr<Variable>,
        scope_id: u32,
    ) -> (QueryExpr<Variable>, Vec<DynTree<IR>>) {
        fn needs_extraction(
            node: &DynNode<ExprIR<Variable>>,
            mode: PatternMode,
        ) -> bool {
            match node.data() {
                ExprIR::PatternComprehension(_) => true,
                ExprIR::Pattern(_) => mode == PatternMode::Exists,
                other => {
                    let child_mode = mode.descend(other);
                    node.children().any(|c| needs_extraction(&c, child_mode))
                }
            }
        }
        if !needs_extraction(&filter.root(), PatternMode::SemiApply) {
            return (filter, vec![]);
        }

        let mut extracted = Vec::new();
        let rebuilt = self.extract_pattern_comprehensions(
            &filter.root(),
            scope_id,
            &mut extracted,
            PatternMode::SemiApply,
        );
        let sub_plans: Vec<DynTree<IR>> = extracted
            .iter()
            .map(|c| self.build_pattern_comprehension_plan(c))
            .collect();
        for c in &extracted {
            self.visited.insert(c.var.key());
        }
        (Arc::new(rebuilt), sub_plans)
    }

    /// Build the Apply + Aggregate sub-plan for a single pattern comprehension.
    ///
    /// Returns a plan tree:  `Aggregate(collect(result_expr)) -> traversal -> Argument`
    fn build_pattern_comprehension_plan(
        &mut self,
        comprehension: &ExtractedComprehension,
    ) -> DynTree<IR> {
        use crate::runtime::functions::{FnType, get_functions};

        let ExtractedComprehension {
            var,
            graph,
            where_filter,
            result_expr,
            paths,
            nested,
        } = comprehension;

        let saved = self.visited.clone();
        let saved_verified = self.verified_labels.clone();
        let mut sub_plan = self.plan_match(graph, None);

        // Add PathBuilder to construct Path values from matched variables.
        if !paths.is_empty() {
            sub_plan = tree!(IR::PathBuilder(paths.clone()), sub_plan);
        }

        // Nested comprehensions are planned while this comprehension's own
        // pattern variables are still marked visited, so their patterns bind to
        // them instead of re-scanning, and are applied above the traversal (but
        // below the WHERE filter, which may itself reference them).
        for inner in nested {
            let inner_plan = self.build_pattern_comprehension_plan(inner);
            sub_plan = tree!(IR::Apply, sub_plan, inner_plan);
        }

        self.visited = saved;
        self.verified_labels = saved_verified;

        // Add WHERE filter if present
        if let Some(filter) = where_filter {
            sub_plan = tree!(IR::Filter(filter.clone()), sub_plan);
        }

        Self::add_argument_to_leaves(&mut sub_plan, Some(&self.argument_vars()));

        // Build collect(result_expr) aggregation expression
        let collect_fn = get_functions()
            .get(
                "collect",
                &FnType::Aggregation {
                    initial: Value::Null,
                    finalizer: None,
                    batch_agg: None,
                },
            )
            .expect("collect function not registered");

        // Mint a fresh variable for the aggregation accumulator slot.
        // The aggregate runtime expects the last child of a FuncInvocation
        // (for aggregate functions) to be a Variable node that stores the
        // running accumulator value.
        let scope_id = var.scope_id;
        let agg_acc_var = self.fresh_var(scope_id, Type::Any);

        let mut collect_expr = DynTree::new(ExprIR::FuncInvocation(collect_fn));
        collect_expr
            .root_mut()
            .push_child_tree(result_expr.as_ref().clone());
        collect_expr
            .root_mut()
            .push_child_tree(DynTree::new(ExprIR::Variable(agg_acc_var)));
        let collect_expr = Arc::new(collect_expr);

        // Create Aggregate node: names=[var], group_by_keys=[], aggregations=[(var, collect(expr))]
        tree!(
            IR::Aggregate {
                names: vec![var.clone()],
                keys: vec![],
                aggregations: vec![(var.clone(), collect_expr)],
                projections: vec![]
            },
            sub_plan
        )
    }

    /// Recursively decompose an expression (that may contain inline-pattern
    /// variables) into an IR sub-plan.  `input` is the upstream data stream.
    /// The returned plan filters rows: only rows for which the expression
    /// evaluates to true are passed through.
    fn expr_to_plan(
        &mut self,
        node: &DynNode<ExprIR<Variable>>,
        inline_map: &HashMap<u32, QueryGraph<ArcStr, ArcStr, Variable>>,
        input: DynTree<IR>,
    ) -> DynTree<IR> {
        let inline_var_ids: HashSet<u32> = inline_map.keys().copied().collect();

        // Inline-pattern variable → SemiApply (pass if pattern exists)
        if let ExprIR::Variable(v) = node.data()
            && let Some(graph) = inline_map.get(&v.id)
        {
            let sub_plan = self.build_pattern_sub_plan(graph);
            return tree!(IR::SemiApply, input, sub_plan);
        }

        // NOT(inline-pattern variable) → AntiSemiApply
        if matches!(node.data(), ExprIR::Not)
            && let Some(child) = node.get_child(0)
            && let ExprIR::Variable(v) = child.data()
            && let Some(graph) = inline_map.get(&v.id)
        {
            let sub_plan = self.build_pattern_sub_plan(graph);
            return tree!(IR::AntiSemiApply, input, sub_plan);
        }

        // Pure scalar (no inline var refs) → Filter
        if !Self::contains_inline_var(node, &inline_var_ids) {
            let expr_tree = node.clone_as_tree();
            return tree!(IR::Filter(Arc::new(expr_tree)), input);
        }

        // OR → OrApplyMultiplexer
        if matches!(node.data(), ExprIR::Or) {
            return self.or_expr_to_plan(node, inline_map, input);
        }

        // AND → chain conditions sequentially
        if matches!(node.data(), ExprIR::And) {
            return self.and_expr_to_plan(node, inline_map, input);
        }

        // NOT(complex_expr) → AntiSemiApply(input, inner_plan)
        // inner_plan passes rows when the inner expression is true,
        // so AntiSemiApply inverts: passes when inner is false.
        if matches!(node.data(), ExprIR::Not)
            && let Some(child) = node.get_child(0)
        {
            let inner = self.expr_to_plan(&child, inline_map, tree!(IR::Argument(None)));
            return tree!(IR::AntiSemiApply, input, inner);
        }

        // Fallback for other operators (XOR etc.) with inline vars:
        // shouldn't happen in practice; treat as opaque filter.
        let expr_tree = node.clone_as_tree();
        tree!(IR::Filter(Arc::new(expr_tree)), input)
    }

    /// Build an `OrApplyMultiplexer` for an OR expression.
    /// `input` becomes the bound branch (child 0).
    fn or_expr_to_plan(
        &mut self,
        or_node: &DynNode<ExprIR<Variable>>,
        inline_map: &HashMap<u32, QueryGraph<ArcStr, ArcStr, Variable>>,
        input: DynTree<IR>,
    ) -> DynTree<IR> {
        let inline_var_ids: HashSet<u32> = inline_map.keys().copied().collect();

        // Collect OR children into owned trees so we can call &mut self freely.
        let child_trees: Vec<DynTree<ExprIR<Variable>>> =
            or_node.children().map(|c| c.clone_as_tree()).collect();

        // Classify branches: scalars first (cheap), then non-scalars.
        let mut scalar_branches: Vec<DynTree<IR>> = vec![];
        let mut other_branches: Vec<(DynTree<IR>, bool)> = vec![]; // (plan, is_anti)

        for child_tree in &child_trees {
            let child = child_tree.root();
            // Bare pattern variable → raw pattern sub-plan (anti=false)
            if let ExprIR::Variable(v) = child.data()
                && let Some(graph) = inline_map.get(&v.id)
            {
                let sub_plan = self.build_pattern_sub_plan(graph);
                other_branches.push((sub_plan, false));
                continue;
            }
            // NOT(pattern variable) → raw pattern sub-plan (anti=true)
            if matches!(child.data(), ExprIR::Not)
                && let Some(grandchild) = child.get_child(0)
                && let ExprIR::Variable(v) = grandchild.data()
                && let Some(graph) = inline_map.get(&v.id)
            {
                let sub_plan = self.build_pattern_sub_plan(graph);
                other_branches.push((sub_plan, true));
                continue;
            }
            // Pure scalar → Filter(expr, Argument)
            if !Self::contains_inline_var(&child, &inline_var_ids) {
                let expr_tree = child.clone_as_tree();
                let branch = tree!(IR::Filter(Arc::new(expr_tree)), tree!(IR::Argument(None)));
                scalar_branches.push(branch);
                continue;
            }
            // Complex child (AND with patterns, nested OR, etc.):
            // Recursively build a sub-plan starting from Argument.
            let branch = self.expr_to_plan(&child, inline_map, tree!(IR::Argument(None)));
            other_branches.push((branch, false));
        }

        // Assemble: bound branch first, then scalars, then others.
        let mut anti_flags = Vec::with_capacity(scalar_branches.len() + other_branches.len());
        let mut children = Vec::with_capacity(1 + scalar_branches.len() + other_branches.len());
        children.push(input);
        for branch in scalar_branches {
            anti_flags.push(false);
            children.push(branch);
        }
        for (branch, is_anti) in other_branches {
            anti_flags.push(is_anti);
            children.push(branch);
        }
        tree!(IR::OrApplyMultiplexer(anti_flags); children)
    }

    /// Build a chained plan for an AND expression.
    /// Scalars are applied first (cheap), then pattern / complex conditions.
    fn and_expr_to_plan(
        &mut self,
        and_node: &DynNode<ExprIR<Variable>>,
        inline_map: &HashMap<u32, QueryGraph<ArcStr, ArcStr, Variable>>,
        input: DynTree<IR>,
    ) -> DynTree<IR> {
        let inline_var_ids: HashSet<u32> = inline_map.keys().copied().collect();

        // Collect children into owned trees for borrow-safety.
        let child_trees: Vec<DynTree<ExprIR<Variable>>> =
            and_node.children().map(|c| c.clone_as_tree()).collect();

        let mut scalar_parts: Vec<DynTree<ExprIR<Variable>>> = vec![];
        let mut non_scalar_trees: Vec<&DynTree<ExprIR<Variable>>> = vec![];

        for child_tree in &child_trees {
            let child = child_tree.root();
            if Self::contains_inline_var(&child, &inline_var_ids) {
                non_scalar_trees.push(child_tree);
            } else {
                // Skip trivial Bool(true) from extractable pattern replacement
                if !matches!(child.data(), ExprIR::Constant(Value::Bool(true))) {
                    scalar_parts.push(child.clone_as_tree());
                }
            }
        }

        let mut plan = input;

        // Apply scalar filter first (cheapest).
        if !scalar_parts.is_empty() {
            let filter_expr = Arc::new(ExprIR::and_of(scalar_parts));
            plan = tree!(IR::Filter(filter_expr), plan);
        }

        // Apply non-scalar conditions sequentially (each filters the stream).
        for child_tree in non_scalar_trees {
            plan = self.expr_to_plan(&child_tree.root(), inline_map, plan);
        }

        plan
    }

    /// Walk a WHERE-clause expression tree and separate out pattern predicates
    /// (e.g. `WHERE EXISTS { (a)-[:KNOWS]->(b) }`) from scalar predicates.
    ///
    /// Pattern predicates cannot be evaluated as simple filters -- they require
    /// building a sub-plan (SemiApply / AntiSemiApply).  This function rebuilds
    /// the expression tree with patterns replaced by either:
    ///
    /// - **Extractable** patterns (`can_extract = true`): removed from the
    ///   expression and collected in `extractable`.  These are top-level AND
    ///   conjuncts that can each become their own SemiApply/AntiSemiApply.
    ///   The expression slot is replaced with `Bool(true)` (identity for AND).
    ///
    /// - **Inline** patterns (`can_extract = false`): replaced with a fresh
    ///   synthetic variable and collected in `inline`.  These appear under OR
    ///   or other operators where they cannot be independently extracted and
    ///   must be handled by `expr_to_plan` (OrApplyMultiplexer, etc.).
    ///
    /// `can_extract` propagates through AND (conjuncts are independently
    /// extractable) but resets to `false` under OR, NOT, and other operators.
    fn collect_patterns_and_rebuild(
        &mut self,
        node: &DynNode<ExprIR<Variable>>,
        extractable: &mut Vec<(QueryGraph<ArcStr, ArcStr, Variable>, bool)>,
        inline: &mut HashMap<u32, QueryGraph<ArcStr, ArcStr, Variable>>,
        can_extract: bool,
    ) -> DynTree<ExprIR<Variable>> {
        match node.data() {
            // Bare pattern: `EXISTS { ... }` or similar.
            ExprIR::Pattern(graph) => {
                if can_extract {
                    // Top-level conjunct: extract for SemiApply, replace with true.
                    extractable.push((graph.as_ref().clone(), false));
                    DynTree::new(ExprIR::Constant(Value::Bool(true)))
                } else {
                    // Under OR/NOT: replace with a fresh boolean variable and
                    // record for inline handling via expr_to_plan.
                    let current_scope = graph.variables().next().unwrap().scope_id;
                    let var = Variable {
                        alias: None,
                        id: self.scope_vars[current_scope as usize].len() as u32,
                        scope_id: current_scope,
                        ty: Type::Bool,
                    };
                    self.scope_vars[current_scope as usize].push(var.clone());
                    inline.insert(var.id, graph.as_ref().clone());
                    DynTree::new(ExprIR::Variable(var))
                }
            }
            // NOT(pattern): `NOT EXISTS { ... }`.
            ExprIR::Not => {
                // Special-case: NOT directly wrapping a pattern.
                if let Some(child) = node.get_child(0)
                    && let ExprIR::Pattern(graph) = child.data()
                {
                    if can_extract {
                        // Extract for AntiSemiApply (is_anti = true).
                        extractable.push((graph.as_ref().clone(), true));
                        return DynTree::new(ExprIR::Constant(Value::Bool(true)));
                    }
                    // Inline: create NOT(synth_var) so expr_to_plan can
                    // recognize the negation and use AntiSemiApply.
                    let current_scope = graph.variables().next().unwrap().scope_id;
                    let var = Variable {
                        alias: None,
                        id: self.scope_vars[current_scope as usize].len() as u32,
                        scope_id: current_scope,
                        ty: Type::Bool,
                    };
                    self.scope_vars[current_scope as usize].push(var.clone());
                    inline.insert(var.id, graph.as_ref().clone());
                    let mut new_tree = DynTree::new(ExprIR::Not);
                    new_tree
                        .root_mut()
                        .push_child_tree(DynTree::new(ExprIR::Variable(var)));
                    return new_tree;
                }
                // NOT wrapping something other than a bare pattern:
                // recurse into children with can_extract = false (NOT
                // blocks extraction since the pattern is negated).
                let mut new_tree = DynTree::new(node.data().clone());
                for child in node.children() {
                    let child_tree =
                        self.collect_patterns_and_rebuild(&child, extractable, inline, false);
                    new_tree.root_mut().push_child_tree(child_tree);
                }
                new_tree
            }
            // AND: propagate can_extract to children since each conjunct
            // can be independently extracted as its own SemiApply.
            ExprIR::And => {
                let mut new_tree = DynTree::new(ExprIR::And);
                for child in node.children() {
                    let child_tree =
                        self.collect_patterns_and_rebuild(&child, extractable, inline, can_extract);
                    new_tree.root_mut().push_child_tree(child_tree);
                }
                new_tree
            }
            // Any other expression node (comparisons, function calls, OR, etc.):
            // recurse with can_extract = false since patterns under these
            // operators cannot be independently extracted.
            _ => {
                let mut new_tree = DynTree::new(node.data().clone());
                for child in node.children() {
                    let child_tree =
                        self.collect_patterns_and_rebuild(&child, extractable, inline, false);
                    new_tree.root_mut().push_child_tree(child_tree);
                }
                new_tree
            }
        }
    }

    /// Record that `labels` have been enforced for `var` in the current stream.
    fn mark_labels_verified<'l>(
        &mut self,
        var: &Variable,
        labels: impl Iterator<Item = &'l ArcStr>,
    ) {
        let mut labels = labels.peekable();
        if labels.peek().is_none() {
            return;
        }
        let entry = self.verified_labels.entry(var.key()).or_default();
        for l in labels {
            if !entry.contains(l) {
                entry.insert(l.clone());
            }
        }
    }

    /// Labels on `node` that have not yet been enforced for its
    /// (already-bound) variable.
    fn unverified_labels(
        &self,
        node: &QueryNode<ArcStr, Variable>,
    ) -> Vec<ArcStr> {
        let verified = self.verified_labels.get(&node.alias.key());
        node.labels
            .iter()
            .filter(|l| !verified.is_some_and(|v| v.contains(*l)))
            .cloned()
            .collect()
    }

    /// Build an execution plan for a MATCH clause.
    ///
    /// The pattern graph is decomposed into connected components.  Each component
    /// produces a sub-plan (scan + traversals), and disconnected components are
    /// joined with a CartesianProduct.  The optional WHERE filter is then applied
    /// on top, with pattern predicates decomposed into SemiApply/AntiSemiApply.
    ///
    /// The `visited` set is updated as variables are bound, so subsequent clauses
    /// know which variables are already available in the stream.
    fn plan_match(
        &mut self,
        pattern: &QueryGraph<ArcStr, ArcStr, Variable>,
        filter: Option<QueryExpr<Variable>>,
    ) -> DynTree<IR> {
        // Each connected component of the pattern becomes a separate sub-plan.
        let mut vec = vec![];
        // Variables the WHERE predicate constrains. Used below to order the
        // hops of a component so constrained endpoints are reached first.
        let filter_vars: HashSet<VarKey> = filter
            .as_ref()
            .map_or_default(|f| collect_expr_scoped_variables(f));
        // The subset of those a promoted walk can start from: variables a WHERE
        // conjunct constrains by itself, evaluable as soon as the endpoint is
        // scanned (`p.id = length(r)` waits for the path, so it anchors nothing).
        let anchor_vars: HashSet<VarKey> = filter
            .as_ref()
            .map_or_default(|f| collect_single_variable_conjuncts(f));
        // Collect extra filters for bound variables with new constraints
        // (labels or inline properties). These are applied as top-level
        // filters rather than as plan components, so they don't interfere
        // with stitching.
        let mut bound_filters: Vec<DynTree<ExprIR<Variable>>> = vec![];
        // Relationships whose attrs were lifted: the Filter reads the edge, so
        // the traversal must emit every parallel edge for it to test.
        let mut lifted_rels: HashSet<VarKey> = HashSet::new();
        let lifted =
            lift_cross_entity_attrs(pattern, &self.visited, &mut bound_filters, &mut lifted_rels);
        let pattern = lifted.as_ref().unwrap_or(pattern);
        // Inline attrs already lowered to a Filter in this clause, keyed by
        // (alias, attrs map identity). See `lower_inline_attrs`.
        let mut lowered_attrs: HashSet<(VarKey, usize)> = HashSet::new();
        // Whether an earlier clause bound anything. Reversing a promoted walk
        // rebuilds its scan, which would drop an earlier clause's input if one
        // sits underneath. Components of this clause are independent of each
        // other, so what they bind does not count.
        let bound_before_clause = !self.visited.is_empty();
        // Computed once: the decomposition is a graph walk.
        let components = pattern.connected_components();
        let single_component = components.len() == 1
            && !filter
                .as_ref()
                .is_some_and(|f| Self::has_pattern_expr(&f.root()));
        for component in components {
            let relationships = component.relationships();
            // Endpoints already bound by earlier clauses may carry labels
            // that were never enforced by a scan or traversal (e.g.
            // clause-local labels from an OPTIONAL MATCH on a bound alias).
            // Verify them with an explicit hasLabels filter.
            for rel in relationships {
                for endpoint in [&rel.from, &rel.to] {
                    if self.visited.contains(&endpoint.alias.key()) {
                        let missing = self.unverified_labels(endpoint);
                        if !missing.is_empty() {
                            bound_filters.push(has_labels_filter(&endpoint.alias, &missing));
                            self.mark_labels_verified(&endpoint.alias, missing.iter());
                        }
                    }
                }
            }
            // Reorder relationships: put variable-length and AllShortestPaths
            // relationships after fixed-length ones so that fixed-length
            // traversals (especially self-loops / ExpandInto) are planned as
            // leaves and variable-length traversals sit above them.
            let mut sorted_rels: Vec<_> = relationships.to_vec();
            // An endpoint the query constrains (inline attributes, or a WHERE
            // predicate) is a cheap place to start: an index lookup or a short
            // scan rather than every node of a label.
            let is_constrained = |n: &Arc<QueryNode<ArcStr, Variable>>| {
                n.attrs.root().num_children() > 0 || anchor_vars.contains(&n.alias.key())
            };
            let anchored = |r: &QueryRelationship<ArcStr, ArcStr, Variable>| {
                is_constrained(&r.from) || is_constrained(&r.to)
            };
            // A variable-length hop on an anchored endpoint leads the component
            // when no fixed-length hop is anchored and nothing is bound yet.
            // Planned last, as the sort below does by default, it would sit
            // above a fixed-length hop that `select_scan_node` then starts from
            // an unrelated label scan, and the var-length expansion runs from
            // every candidate that scan finds (#2558).
            //
            // Only a walk that can start the plan leads, and the hops after it
            // follow the pattern outward (see below), so each one has a bound
            // endpoint when its turn comes:
            //   - no walk in the component reads a variable in its endpoint or
            //     edge attributes, so moving it loses no match;
            //   - the endpoint `select_var_len_scan_node` will scan is the
            //     anchored one. That pass scans the endpoint with the higher
            //     `endpoint_scan_score` (the `to` side only when strictly
            //     higher, since the walk can run either way), so the decision is
            //     made here with the same score and a predicate that mentions
            //     an endpoint at all (`a.x = c.x`) counts for it, anchored or not.
            // Otherwise a walk keeps its place after the fixed-length hops,
            // where its endpoints are bound by the hops before it.
            let var_len_anchor_leads = !bound_before_clause
                && !relationships.iter().any(|r| {
                    r.min_hops.is_none()
                        && r.all_shortest_paths == AllShortestPaths::No
                        && anchored(r)
                });
            let references_variable = |r: &QueryRelationship<ArcStr, ArcStr, Variable>| {
                [&r.attrs, &r.from.attrs, &r.to.attrs]
                    .into_iter()
                    .any(|attrs| !collect_expr_scoped_variables(attrs).is_empty())
            };
            // The WHERE sits above everything the clause plans. Scan selection
            // reads the Filters directly above the component (through its own
            // traversals), so a predicate is only visible to it when the
            // component is the clause's only one (no CartesianProduct between)
            // and is a tree (a cycle or self-loop plans an `ExpandInto`, which
            // hides it), and the WHERE holds no pattern (that plans an `Apply`
            // between). Otherwise only the inline attributes count here.
            let where_visible =
                single_component && relationships.len() + 1 == component.nodes().len();
            let scan_score = |n: &Arc<QueryNode<ArcStr, Variable>>| {
                endpoint_scan_score(
                    n.attrs.root().num_children() > 0
                        || (where_visible && filter_vars.contains(&n.alias.key())),
                    !n.labels.is_empty(),
                )
            };
            let is_anchored_end = |n: &Arc<QueryNode<ArcStr, Variable>>| {
                n.attrs.root().num_children() > 0
                    || (where_visible && anchor_vars.contains(&n.alias.key()))
            };
            let leads_from_anchor = |r: &QueryRelationship<ArcStr, ArcStr, Variable>| {
                let lead = if walk_scans_to_endpoint(scan_score(&r.from), scan_score(&r.to)) {
                    &r.to
                } else {
                    &r.from
                };
                is_anchored_end(lead)
            };
            // Every hop must be free to move: none reads a variable some other
            // hop binds (a fixed hop's edge filter or an endpoint's attrs would
            // run before the hop that binds it), and none is an allShortestPaths
            // (which needs both ends).
            let walks_can_move = relationships
                .iter()
                .all(|r| r.all_shortest_paths == AllShortestPaths::No && !references_variable(r));
            let leading_walk = if var_len_anchor_leads && walks_can_move {
                relationships
                    .iter()
                    .find(|r| {
                        r.min_hops.is_some()
                            && r.from.alias.id != r.to.alias.id
                            && leads_from_anchor(r)
                    })
                    .map(|r| r.alias.key())
            } else {
                None
            };
            sorted_rels.sort_by_key(|r| {
                let base = if r.all_shortest_paths == AllShortestPaths::No {
                    if leading_walk == Some(r.alias.key()) {
                        -1
                    } else {
                        i32::from(r.min_hops.is_some())
                    }
                } else {
                    2
                };
                // Within the same hop-type tier, prefer relationships that
                // touch an already-bound variable so that traversals start
                // from the known node (matches FalkorDB C behaviour).
                let has_bound = i32::from(
                    !(self.visited.contains(&r.from.alias.key())
                        || self.visited.contains(&r.to.alias.key())),
                );
                // Among the hops leaving that known node, prefer the one that
                // reaches a constrained endpoint, so its filter runs right
                // after the first hop instead of after the whole pattern has
                // been traversed (matches FalkorDB C behaviour). Components
                // with no bound entry point are left alone: there
                // `select_scan_node` picks the starting endpoint and reverses
                // the chain, so the order chosen here does not decide where
                // the filters land.
                let unfiltered = if has_bound == 0 {
                    i32::from(![&r.from, &r.to].iter().any(|n| {
                        n.attrs.root().num_children() > 0 || filter_vars.contains(&n.alias.key())
                    }))
                } else {
                    0
                };
                (base, has_bound, unfiltered)
            });
            // A promoted walk starts the plan, and every hop after it must touch
            // what is bound already, as in a walk outward from the anchor: a hop
            // sorted by tier alone could come first with neither end bound
            // (a second walk would then start from every node). The runtime
            // runs a walk from whichever end is bound, so the order is free.
            if let Some(lead) = leading_walk {
                let mut ordered = Vec::with_capacity(sorted_rels.len());
                let mut bound: HashSet<VarKey> = HashSet::new();
                let mut rest = sorted_rels;
                let first = rest
                    .iter()
                    .position(|r| r.alias.key() == lead)
                    .expect("the leading walk is one of the component's hops");
                let mut next = Some(rest.remove(first));
                while let Some(r) = next {
                    bound.insert(r.from.alias.key());
                    bound.insert(r.to.alias.key());
                    ordered.push(r);
                    let pos = rest.iter().position(|r| {
                        bound.contains(&r.from.alias.key()) || bound.contains(&r.to.alias.key())
                    });
                    next = pos
                        .or_else(|| (!rest.is_empty()).then_some(0))
                        .map(|i| rest.remove(i));
                }
                sorted_rels = ordered;
            }
            // Past the first hop, a fixed-length self-loop on a node nothing
            // has bound yet could only scan that node again and cross it with
            // the hops before it (the var-length hop that reaches it was
            // sorted later). Move it to just after the first later hop that
            // binds the node, so it becomes an ExpandInto on the bound node.
            let sorted_rels = self_loops_after_binders(
                sorted_rels,
                |r| HopShape {
                    from: r.from.alias.key(),
                    to: r.to.alias.key(),
                    self_loop: r.from.alias.id == r.to.alias.id,
                    fixed: r.min_hops.is_none() && r.all_shortest_paths == AllShortestPaths::No,
                },
                |node| self.visited.contains(node),
            );
            let mut iter = sorted_rels.iter();
            let Some(relationship) = iter.next() else {
                // Node-only component (no relationships).
                let nodes = component.nodes();
                debug_assert_eq!(nodes.len(), 1);
                let node = nodes[0].clone();
                if self.visited.contains(&node.alias.key()) {
                    // Already bound: check for inline property constraints and
                    // additional labels that need verifying.
                    let attr_filter =
                        lower_inline_attrs(&mut lowered_attrs, &node.alias, &node.attrs);
                    if let Some(filter_expr) = attr_filter {
                        bound_filters.push(filter_expr);
                    }
                    if node.labels.is_empty() {
                        vec.push(tree!(IR::Argument(None)));
                    } else {
                        // Additional labels on an already-bound node: create a
                        // synthetic self-loop ExpandInto to verify them.
                        let from_node = Arc::new(QueryNode::new(
                            node.alias.clone(),
                            OrderSet::default(),
                            Arc::new(tree!(ExprIR::Map)),
                        ));
                        let to_node = Arc::new(QueryNode::new(
                            node.alias.clone(),
                            node.labels.clone(),
                            Arc::new(tree!(ExprIR::Map)),
                        ));
                        let edge_alias = Variable {
                            alias: None,
                            id: u32::MAX - node.alias.id,
                            scope_id: node.alias.scope_id,
                            ty: Type::Relationship,
                        };
                        let rel = Arc::new(QueryRelationship::new(
                            edge_alias,
                            vec![],
                            Arc::new(tree!(ExprIR::Map)),
                            from_node,
                            to_node,
                            false,
                            None,
                            None,
                        ));
                        vec.push(tree!(
                            IR::ExpandInto {
                                relationship: rel,
                                emit_relationship: false,
                                sibling_edges: vec![],
                            },
                            tree!(IR::Argument(None))
                        ));
                        self.mark_labels_verified(&node.alias, node.labels.iter());
                    }
                } else {
                    let attr_filter =
                        lower_inline_attrs(&mut lowered_attrs, &node.alias, &node.attrs);
                    // The binder's post-processing already set the full
                    // accumulated label set on each QueryNode directly.
                    let scan_node = strip_node_attrs(&node);
                    let mut res = if node.labels.is_empty() {
                        tree!(IR::AllNodeScan(scan_node))
                    } else {
                        // Multi-label node: the runtime's get_nodes()
                        // intersects all label matrices, so we can pass
                        // all labels directly to NodeByLabelScan.
                        tree!(IR::NodeByLabelScan { node: scan_node })
                    };
                    if let Some(filter_expr) = attr_filter {
                        res = tree!(IR::Filter(Arc::new(filter_expr)), res);
                    }
                    self.visited.insert(node.alias.key());
                    self.mark_labels_verified(&node.alias, node.labels.iter());
                    let paths = component.paths();
                    if !paths.is_empty() {
                        res = tree!(IR::PathBuilder(paths.to_vec()), res);
                    }
                    vec.push(res);
                }
                continue;
            };
            // Plan the first relationship in this connected component.
            // The choice of operator depends on which endpoints are already bound:
            //   - Self-loop (from == to): scan the node, then ExpandInto
            //   - Both endpoints bound: ExpandInto (just check the edge exists)
            //   - Variable-length path: CondVarLenTraverse (BFS)
            //   - Otherwise: CondTraverse (fixed-length traversal)
            //
            // emit_relationship: true when the edge must be bound per-edge
            // (named edge or edge referenced in a named path). When false,
            // the runtime may collapse multi-edges into one row per (src, dst).
            let emit_rel = |rel: &QueryRelationship<ArcStr, ArcStr, Variable>| -> bool {
                !rel.alias.is_unnamed()
                    || lifted_rels.contains(&rel.alias.key())
                    || component
                        .paths()
                        .iter()
                        .any(|p| p.vars.iter().any(|v| v.id == rel.alias.id))
            };
            // Collect edge alias IDs for relationship uniqueness checking.
            // Only named (non-anonymous) edges participate in uniqueness constraints;
            // unnamed edges are excluded so the same physical edge
            // can be traversed by different anonymous bindings (matches FalkorDB C).
            let sibling_edges: Vec<u32> = relationships
                .iter()
                .filter(|r| !r.alias.is_unnamed())
                .map(|r| r.alias.id)
                .collect();
            // Inline attrs are lowered to Filters below; the operator embeds the
            // stripped pattern so the predicate has one representation only.
            // A var-length walk is the exception for its edge's own attrs: it
            // keeps them on the pattern and prunes per edge with them, as on
            // main, because above the walk `r` binds a list and a `Filter` there
            // would test an assembled path instead.
            let is_walk = relationship.all_shortest_paths != AllShortestPaths::No
                || relationship.min_hops.is_some();
            let rel = if is_walk {
                strip_endpoint_attrs(relationship)
            } else {
                strip_rel_attrs(relationship)
            };
            let edge_pred = if is_walk {
                None
            } else {
                lower_inline_attrs(&mut lowered_attrs, &relationship.alias, &relationship.attrs)
            };
            let mut res = if relationship.all_shortest_paths != AllShortestPaths::No {
                tree!(IR::AllShortestPaths(rel))
            } else if relationship.min_hops.is_some() {
                // Variable-length path — must use CVLT even for self-loops (a)-[*0]->(a).
                // Build scan child for the from-node when it's not yet visited
                // (i.e. this CVLT is the leaf of a component).
                let scan_child = if self.visited.contains(&relationship.from.alias.key()) {
                    None
                } else {
                    // No inline-attr Filter here: the endpoint blocks below
                    // lower both endpoints unconditionally, and
                    // `push_filters_down` lands the predicate back on this
                    // scan. Emitting it here too would duplicate it, and the
                    // copy on the scan is the one `select_var_len_scan_node`
                    // discards when it prunes and rebuilds.
                    Some(if rel.from.clone().labels.is_empty() {
                        tree!(IR::AllNodeScan(rel.from.clone()))
                    } else {
                        tree!(IR::NodeByLabelScan {
                            node: rel.from.clone(),
                        })
                    })
                };
                // Both endpoints already bound (and distinct): the traverse only
                // verifies reachability between two known nodes.
                let expand_into = scan_child.is_none()
                    && relationship.from.alias.id != relationship.to.alias.id
                    && self.visited.contains(&relationship.to.alias.key());
                scan_child.map_or_else(
                    || {
                        tree!(IR::CondVarLenTraverse {
                            relationship: rel.clone(),
                            edge_filter: None,
                            emit_path: true,
                            path_var: None,
                            expand_into,
                        })
                    },
                    |scan| {
                        tree!(
                            IR::CondVarLenTraverse {
                                relationship: rel.clone(),
                                edge_filter: None,
                                emit_path: true,
                                path_var: None,
                                expand_into,
                            },
                            scan
                        )
                    },
                )
            } else if relationship.from.alias.id == relationship.to.alias.id {
                // Self-loop with fixed-length edge: scan + ExpandInto.
                // If the node is already bound (visited), don't rescan — the
                // Argument from the surrounding Apply will provide the binding.
                let already_bound = self.visited.contains(&relationship.from.alias.key());
                if already_bound {
                    tree!(IR::ExpandInto {
                        relationship: rel,
                        emit_relationship: emit_rel(relationship) || edge_pred.is_some(),
                        sibling_edges: sibling_edges.clone(),
                    })
                } else {
                    let scan = if rel.from.clone().labels.is_empty() {
                        tree!(IR::AllNodeScan(rel.from.clone()))
                    } else {
                        tree!(IR::NodeByLabelScan {
                            node: rel.from.clone(),
                        })
                    };
                    tree!(
                        IR::ExpandInto {
                            relationship: rel,
                            emit_relationship: emit_rel(relationship) || edge_pred.is_some(),
                            sibling_edges: sibling_edges.clone(),
                        },
                        scan
                    )
                }
            } else if self.visited.contains(&relationship.from.alias.key())
                && self.visited.contains(&relationship.to.alias.key())
            {
                // Both endpoints already bound; their inline attrs are lowered
                // by the endpoint blocks below, which no longer skip visited
                // aliases.
                tree!(IR::ExpandInto {
                    relationship: rel,
                    emit_relationship: emit_rel(relationship) || edge_pred.is_some(),
                    sibling_edges: sibling_edges.clone(),
                })
            } else {
                tree!(IR::CondTraverse {
                    relationship: rel,
                    emit_relationship: emit_rel(relationship) || edge_pred.is_some(),
                    sibling_edges: sibling_edges.clone(),
                    transposed: false,
                    chain: Vec::new(),
                    optional: false,
                    bind_relationship: true,
                })
            };
            // Fixed-length traverses take the predicate as a `Filter`, the one
            // place it is evaluated. That Filter reads the edge, which is why
            // the operator above was planned with `emit_relationship` set: it
            // must emit every parallel edge for the Filter to test, not one
            // representative per (src, dst) pair. The walks never get one: they
            // keep the edge's attrs on their pattern and prune with them.
            if let Some(filter_expr) = edge_pred
                && matches!(
                    res.root().data(),
                    IR::CondTraverse { .. } | IR::ExpandInto { .. }
                )
            {
                res = tree!(IR::Filter(Arc::new(filter_expr)), res);
            }
            // Lower both endpoints' inline attributes (e.g. `(b {val: 'v2'})`)
            // into Filters above the operator. Both are lowered whether or not
            // the alias is already visited: an endpoint bound by an earlier
            // clause can still carry attrs on this occurrence
            // (`MATCH (a:A) MATCH (a {x:1})-[:R]->(b)`), and only `CondTraverse`
            // re-checks them at runtime — `CondVarLenTraverse` and
            // `AllShortestPaths` read the edge's attrs only, so skipping the
            // lowering there dropped the predicate outright.
            //
            // Above the operator rather than on the scan, so the optimizer's
            // chain reversal can see and reposition them; `push_filters_down`
            // lands them back on the scan afterwards.
            for endpoint in [&relationship.to, &relationship.from] {
                let attr_filter =
                    lower_inline_attrs(&mut lowered_attrs, &endpoint.alias, &endpoint.attrs);
                if let Some(filter_expr) = attr_filter {
                    res = tree!(IR::Filter(Arc::new(filter_expr)), res);
                }
            }
            self.visited.insert(relationship.from.alias.key());
            self.visited.insert(relationship.to.alias.key());
            self.visited.insert(relationship.alias.key());
            self.mark_labels_verified(&relationship.from.alias, relationship.from.labels.iter());
            self.mark_labels_verified(&relationship.to.alias, relationship.to.labels.iter());
            // Chain remaining relationships in the component, each one
            // stacking on top of the previous result using the same logic.
            for relationship in iter {
                // As above: a walk keeps its edge's own attrs on the pattern.
                let is_walk = relationship.all_shortest_paths != AllShortestPaths::No
                    || relationship.min_hops.is_some();
                let rel = if is_walk {
                    strip_endpoint_attrs(relationship)
                } else {
                    strip_rel_attrs(relationship)
                };
                let edge_pred = if is_walk {
                    None
                } else {
                    lower_inline_attrs(&mut lowered_attrs, &relationship.alias, &relationship.attrs)
                };
                res = if relationship.all_shortest_paths != AllShortestPaths::No {
                    tree!(IR::AllShortestPaths(rel), res)
                } else if relationship.min_hops.is_some() {
                    let expand_into = relationship.from.alias.id != relationship.to.alias.id
                        && self.visited.contains(&relationship.from.alias.key())
                        && self.visited.contains(&relationship.to.alias.key());
                    tree!(
                        IR::CondVarLenTraverse {
                            relationship: rel,
                            edge_filter: None,
                            emit_path: true,
                            path_var: None,
                            expand_into,
                        },
                        res
                    )
                } else if relationship.from.alias.id == relationship.to.alias.id {
                    let already_bound = self.visited.contains(&relationship.from.alias.key());
                    if already_bound {
                        tree!(
                            IR::ExpandInto {
                                relationship: rel,
                                emit_relationship: emit_rel(relationship) || edge_pred.is_some(),
                                sibling_edges: sibling_edges.clone(),
                            },
                            res
                        )
                    } else {
                        // The node is not bound yet: scan it once per row of
                        // the hops planned so far, so the scan sits on top of
                        // `res` and no earlier hop is dropped.
                        let scan = if rel.from.clone().labels.is_empty() {
                            tree!(IR::AllNodeScan(rel.from.clone()), res)
                        } else {
                            tree!(
                                IR::NodeByLabelScan {
                                    node: rel.from.clone(),
                                },
                                res
                            )
                        };
                        tree!(
                            IR::ExpandInto {
                                relationship: rel,
                                emit_relationship: emit_rel(relationship) || edge_pred.is_some(),
                                sibling_edges: sibling_edges.clone(),
                            },
                            scan
                        )
                    }
                } else if self.visited.contains(&relationship.from.alias.key())
                    && self.visited.contains(&relationship.to.alias.key())
                {
                    tree!(
                        IR::ExpandInto {
                            relationship: rel,
                            emit_relationship: emit_rel(relationship) || edge_pred.is_some(),
                            sibling_edges: sibling_edges.clone(),
                        },
                        res
                    )
                } else {
                    tree!(
                        IR::CondTraverse {
                            relationship: rel,
                            emit_relationship: emit_rel(relationship) || edge_pred.is_some(),
                            sibling_edges: sibling_edges.clone(),
                            transposed: false,
                            chain: Vec::new(),
                            optional: false,
                            bind_relationship: true,
                        },
                        res
                    )
                };
                // See the same block above the chained loop.
                if let Some(filter_expr) = edge_pred
                    && matches!(
                        res.root().data(),
                        IR::CondTraverse { .. } | IR::ExpandInto { .. }
                    )
                {
                    res = tree!(IR::Filter(Arc::new(filter_expr)), res);
                }
                // Both endpoints, unconditionally — see the same block above the
                // chained loop. The `from` endpoint had no lowering here at all,
                // so in `MATCH (a)-[:R]->(b)-[:R]->(c), (b {x:1})-[:S]->(d)` the
                // third hop's `b.x = 1` reached the plan only as `rp.from.attrs`
                // on the CondTraverse, enforced by its per-row re-check. That
                // still gave the right answer; it just left the predicate
                // invisible to the optimizer.
                for endpoint in [&relationship.to, &relationship.from] {
                    let attr_filter =
                        lower_inline_attrs(&mut lowered_attrs, &endpoint.alias, &endpoint.attrs);
                    if let Some(filter_expr) = attr_filter {
                        res = tree!(IR::Filter(Arc::new(filter_expr)), res);
                    }
                }
                self.visited.insert(relationship.from.alias.key());
                self.visited.insert(relationship.to.alias.key());
                self.visited.insert(relationship.alias.key());
                self.mark_labels_verified(
                    &relationship.from.alias,
                    relationship.from.labels.iter(),
                );
                self.mark_labels_verified(&relationship.to.alias, relationship.to.labels.iter());
            }
            let paths = component.paths();
            if !paths.is_empty() {
                // A named path covering exactly one forward var-len pattern is
                // bound directly by the CondVarLenTraverse (which already
                // materializes the full path value), skipping PathBuilder.
                let mut remaining = Vec::with_capacity(paths.len());
                for path in paths {
                    let rel = relationships.first();
                    let elidable = relationships.len() == 1
                        && rel.is_some_and(|rel| {
                            rel.min_hops.is_some()
                                && rel.all_shortest_paths == AllShortestPaths::No
                                && path.vars.len() == 3
                                && path.vars[0].id == rel.from.alias.id
                                && path.vars[1].id == rel.alias.id
                                && path.vars[2].id == rel.to.alias.id
                        });
                    if elidable {
                        let mut bound = false;
                        let indices: Vec<_> = res.root().indices::<Bfs>().collect();
                        for idx in indices {
                            if let IR::CondVarLenTraverse {
                                relationship,
                                path_var: path_var @ None,
                                ..
                            } = res.node_mut(idx).data_mut()
                                && relationship.alias.id == path.vars[1].id
                            {
                                *path_var = Some(path.var.clone());
                                bound = true;
                                break;
                            }
                        }
                        if bound {
                            continue;
                        }
                    }
                    remaining.push(path.clone());
                }
                if !remaining.is_empty() {
                    res = tree!(IR::PathBuilder(remaining), res);
                }
            }
            vec.push(res);
        }
        // Join disconnected components: single component uses its plan directly,
        // multiple components are joined via CartesianProduct.
        let mut res = if vec.len() == 1 {
            vec.pop().unwrap()
        } else {
            tree!(IR::CartesianProduct; vec)
        };
        // Apply the WHERE filter.  Pattern predicates are separated from scalar
        // predicates by collect_patterns_and_rebuild:
        //   - "extractable" patterns become SemiApply / AntiSemiApply wrappers
        //   - "inline" patterns (under OR, etc.) are handled by expr_to_plan
        //   - remaining scalar predicates become a Filter node
        if let Some(filter) = filter {
            let scope_id = pattern.variables().next().map_or(0, |v| v.scope_id);
            res = self.plan_filter(res, filter, scope_id);
        }
        // Apply filters for bound variables with new label/property
        // constraints. These are collected during component planning and
        // applied here so they sit above the stitching target, ensuring
        // the bound variable's env is available when the filter runs.
        if !bound_filters.is_empty() {
            let filter_expr = ExprIR::and_of(bound_filters);
            res = tree!(IR::Filter(Arc::new(filter_expr)), res);
        }
        res
    }

    /// Build a plan for WITH or RETURN clauses (projection / aggregation).
    ///
    /// This handles: projection, aggregation, DISTINCT, ORDER BY, SKIP, LIMIT,
    /// and an optional WHERE filter (only for WITH, not RETURN).
    ///
    /// The plan tree is built top-down: the root is Project/Aggregate, with
    /// Commit, Distinct, Sort, Skip, Limit, and Filter layered above as needed.
    /// The `visited` set is reset to only the projected variables, since
    /// WITH/RETURN starts a new scope.
    #[allow(clippy::too_many_arguments)]
    fn plan_project(
        &mut self,
        exprs: Vec<(Variable, QueryExpr<Variable>)>,
        copy_from_parent: Vec<(Variable, Variable)>,
        orderby: Vec<(QueryExpr<Variable>, bool)>,
        skip: Option<QueryExpr<Variable>>,
        limit: Option<QueryExpr<Variable>>,
        filter: Option<QueryExpr<Variable>>,
        distinct: bool,
        write: bool,
    ) -> DynTree<IR> {
        // Check if any expressions contain pattern comprehensions or patterns.
        // Only rebuild expressions if patterns need to be extracted.
        let needs_extraction = exprs.iter().any(|(_, e)| Self::has_pattern_expr(&e.root()));

        // Extract pattern comprehensions from all projection expressions BEFORE
        // clearing visited — the sub-plans need to know which variables are
        // already bound by preceding clauses (e.g., MATCH).
        let scope_id = exprs.first().map_or(0, |e| e.0.scope_id);
        // Pattern comprehension variables live in the pre-projection scope
        // because the Apply sub-plans execute and merge results into that
        // scope's Env (before the projection creates a new Env).
        let pre_scope_id = scope_id.saturating_sub(1);
        let mut all_extracted = Vec::new();
        let exprs: Vec<_> = if needs_extraction {
            exprs
                .into_iter()
                .map(|(var, expr)| {
                    let rebuilt = self.extract_pattern_comprehensions(
                        &expr.root(),
                        pre_scope_id,
                        &mut all_extracted,
                        PatternMode::Collect,
                    );
                    (var, Arc::new(rebuilt) as QueryExpr<Variable>)
                })
                .collect()
        } else {
            exprs
        };
        // Build Apply + Aggregate sub-plans for each extracted pattern comprehension.
        // This uses the CURRENT (pre-clear) visited set so plan_match knows which
        // variables are already bound by the outer stream.
        let mut apply_plans = Vec::new();
        for comprehension in &all_extracted {
            let sub_plan = self.build_pattern_comprehension_plan(comprehension);
            apply_plans.push((comprehension.var.clone(), sub_plan));
        }

        // Now clear visited set for the new scope — after WITH/RETURN, only the
        // projected (and copied) variables are in scope.
        self.visited.clear();
        for expr in &exprs {
            self.visited.insert(expr.0.key());
        }
        for (new_var, _) in &copy_from_parent {
            self.visited.insert(new_var.key());
        }
        for (var, _) in &apply_plans {
            self.visited.insert(var.key());
        }

        // Carry verified labels through the projection for node variables
        // projected as-is; everything else belongs to the old scope.
        let mut carried_verified = HashMap::new();
        for (new_var, expr) in &exprs {
            if let ExprIR::Variable(old) = expr.root().data()
                && let Some(v) = self.verified_labels.get(&old.key())
            {
                carried_verified.insert(new_var.key(), v.clone());
            }
        }
        for (new_var, old_var) in &copy_from_parent {
            if let Some(v) = self.verified_labels.get(&old_var.key()) {
                carried_verified.insert(new_var.key(), v.clone());
            }
        }
        self.verified_labels = carried_verified;

        // If any expression uses an aggregation function, produce an
        // Aggregate node that separates group-by keys from aggregations.
        // Otherwise, produce a simple Project node.
        let mut res = if exprs.iter().any(|e| e.1.is_aggregation()) {
            let mut group_by_keys = Vec::new();
            let mut aggregations = Vec::new();
            let mut names = Vec::new();
            for (name, expr) in exprs {
                names.push(name.clone());
                if expr.is_aggregation() {
                    aggregations.push((name, expr));
                } else {
                    group_by_keys.push((name, expr));
                }
            }
            tree!(IR::Aggregate {
                names,
                keys: group_by_keys,
                aggregations,
                projections: copy_from_parent
            })
        } else {
            tree!(IR::Project {
                exprs,
                copies: copy_from_parent
            })
        };
        // If this clause follows write operations, insert a Commit node
        // so mutations are flushed before the projection reads results.
        if write {
            res.root_mut().push_child(IR::Commit);
        }

        // Insert Apply + Aggregate sub-plans below the Project/Aggregate.
        // Each Apply wraps the input stream with one sub-plan: Apply(input, sub_plan).
        // Multiple pattern comprehensions chain:
        //   Project -> Apply_outer(Apply_inner(input, sub2), sub1)
        // Build bottom-up: last sub-plan is innermost (closest to input).
        if !apply_plans.is_empty() {
            // Find the deepest child slot: if res has a Commit child, go below it.
            let mut insert_idx = res.root().idx();
            if res.node(insert_idx).num_children() > 0
                && matches!(res.node(insert_idx).child(0).data(), IR::Commit)
            {
                insert_idx = res.node(insert_idx).child(0).idx();
            }
            // Build the innermost Apply first (last sub_plan), then wrap outward.
            // The innermost Apply starts with sub_plan as its sole child;
            // plan_query stitching inserts the preceding clause as child(0),
            // giving the standard 2-child layout: Apply(input, sub_plan).
            let mut apply_chain: Option<DynTree<IR>> = None;
            for (_var, sub_plan) in apply_plans.into_iter().rev() {
                let apply = if let Some(inner) = apply_chain {
                    tree!(IR::Apply, inner, sub_plan)
                } else {
                    tree!(IR::Apply, sub_plan)
                };
                apply_chain = Some(apply);
            }
            if let Some(chain) = apply_chain {
                res.node_mut(insert_idx).push_child_tree(chain);
            }
        }
        // An Aggregate emits one row per group, so its rows are already
        // distinct, unless an item mixing an aggregate with other terms
        // (`count(*) > x`) adds hidden grouping keys: two groups can then
        // project the same row.
        let rows_distinct = match res.root().data() {
            IR::Aggregate { aggregations, .. } => aggregations.iter().all(|(_, expr)| {
                matches!(expr.root().data(), ExprIR::FuncInvocation(func) if func.is_aggregate())
            }),
            _ => false,
        };
        if distinct && !rows_distinct {
            res = tree!(IR::Distinct, res);
        }
        if !orderby.is_empty() {
            // The binder resolves ORDER BY against the projected scope, so
            // its pattern comprehensions are planned above the projection,
            // now that `visited` holds just the projected variables.
            let mut orderby = orderby;
            let chain =
                self.extract_clause_expr_comprehensions(orderby.iter_mut().map(|(e, _)| e), None);
            if let Some(chain) = chain {
                res = Self::stitch_below_apply_chain(chain, res);
            }
            res = tree!(IR::Sort(orderby), res);
        }
        if let Some(skip_expr) = skip {
            res = tree!(IR::Skip(skip_expr), res);
        }
        if let Some(limit_expr) = limit {
            res = tree!(IR::Limit(limit_expr), res);
        }
        // WITH ... WHERE filter (not applicable to RETURN, which passes None).
        // Same pattern-predicate decomposition as in plan_match.
        if let Some(filter) = filter {
            // The predicate runs after the projection, so its pattern
            // comprehensions resolve against the projected scope.
            res = self.plan_filter(res, filter, scope_id);
        }
        res
    }

    /// Put a WHERE predicate on top of `res`.
    ///
    /// Pattern comprehensions in the predicate get their own sub-plans,
    /// applied below the Filter so their result lists are bound first;
    /// pattern predicates are separated from scalar ones by
    /// `collect_patterns_and_rebuild`:
    ///   - "extractable" patterns become SemiApply / AntiSemiApply wrappers
    ///   - "inline" patterns (under OR, etc.) are handled by `expr_to_plan`
    ///   - remaining scalar predicates become a Filter node
    fn plan_filter(
        &mut self,
        mut res: DynTree<IR>,
        filter: QueryExpr<Variable>,
        scope_id: u32,
    ) -> DynTree<IR> {
        let (filter, comprehension_plans) = self.extract_filter_comprehensions(filter, scope_id);
        for sub_plan in comprehension_plans {
            res = tree!(IR::Apply, res, sub_plan);
        }

        let mut extractable = vec![];
        let mut inline = HashMap::new();
        let rebuilt =
            self.collect_patterns_and_rebuild(&filter.root(), &mut extractable, &mut inline, true);

        // When there are inline patterns, recursively decompose the
        // rebuilt expression into multiplexer / semi-apply / filter nodes.
        if !inline.is_empty() {
            res = self.expr_to_plan(&rebuilt.root(), &inline, res);
        } else if !matches!(rebuilt.root().data(), ExprIR::Constant(Value::Bool(true))) {
            res = tree!(IR::Filter(Arc::new(rebuilt)), res);
        }

        // Apply SemiApply/AntiSemiApply for each extractable pattern
        for (graph, is_anti) in extractable {
            let saved = self.visited.clone();
            let saved_verified = self.verified_labels.clone();
            let mut sub_plan = self.plan_match(&graph, None);
            self.visited = saved;
            self.verified_labels = saved_verified;
            Self::add_argument_to_leaves(&mut sub_plan, Some(&self.argument_vars()));
            if is_anti {
                res = tree!(IR::AntiSemiApply, res, sub_plan);
            } else {
                res = tree!(IR::SemiApply, res, sub_plan);
            }
        }
        res
    }

    /// Renames the output variables of a subquery body's root `Project` to the
    /// outer scope's variables, so no extra `Project` is needed on top of it.
    ///
    /// Only the root operator is rewritten, so nothing above it can still refer
    /// to the inner names. Returns `false` — leaving `plan` untouched — when the
    /// root is not a plain `Project`, or when `remap` doesn't cover every one of
    /// its outputs; the caller then falls back to a dedicated remapping
    /// `Project`.
    fn rename_projection_outputs(
        plan: &mut DynTree<IR>,
        remap: &[(Variable, Variable)],
    ) -> bool {
        let outer = |v: &Variable| {
            remap
                .iter()
                .find(|(inner, _)| inner.key() == v.key())
                .map(|(_, outer)| outer.clone())
        };
        let idx = plan.root().idx();
        let IR::Project { exprs, copies } = plan.node(idx).data() else {
            return false;
        };
        if !exprs.iter().all(|(v, _)| outer(v).is_some())
            || !copies.iter().all(|(_, v)| outer(v).is_some())
        {
            return false;
        }
        let mut node = plan.node_mut(idx);
        let IR::Project { exprs, copies } = node.data_mut() else {
            unreachable!()
        };
        for (var, _) in exprs.iter_mut() {
            *var = outer(var).expect("checked above");
        }
        for (_, var) in copies.iter_mut() {
            *var = outer(var).expect("checked above");
        }
        true
    }

    /// True when an `OPTIONAL MATCH` clause contributes nothing to the plan.
    ///
    /// A pattern made only of already-bound nodes — no relationships, no named
    /// paths — cannot introduce a new variable, and `OPTIONAL MATCH` never
    /// drops an input row: with nothing to null-pad, every row passes through
    /// unchanged. Labels, inline properties and the clause's `WHERE` are
    /// therefore unobservable, so the whole clause is dropped rather than
    /// planned as an `Apply` over an `Optional` that always matches. Mirrors
    /// the early exit in FalkorDB C's `ExecutionPlan_ProcessPattern`.
    fn is_redundant_optional_match(
        &self,
        ir: &QueryIR<Variable>,
    ) -> bool {
        let QueryIR::Match {
            pattern,
            optional: true,
            ..
        } = ir
        else {
            return false;
        };
        pattern.relationships().is_empty()
            && pattern.paths().is_empty()
            && !pattern.nodes().is_empty()
            && pattern
                .nodes()
                .iter()
                .all(|n| self.visited.contains(&n.alias.key()))
    }

    /// Assemble a multi-clause query plan from individual clause plans.
    ///
    /// Each Cypher clause (MATCH, WITH, RETURN, CREATE, etc.) is planned
    /// independently first.  The resulting plan trees are then stitched
    /// together in reverse order: the last clause (typically RETURN) becomes
    /// the root, and earlier clauses are inserted as its deepest input.
    ///
    /// The "insertion point" (`idx`) walks past post-processing operators
    /// (Sort, Skip, Limit, Distinct, Filter, semi-apply variants) and past
    /// Project/Aggregate → Commit, to find the spot where the preceding
    /// clause's output should feed in.
    fn plan_query(
        &mut self,
        q: Vec<QueryIR<Variable>>,
        write: bool,
    ) -> DynTree<IR> {
        // Plan each clause independently. A redundant OPTIONAL MATCH is
        // skipped so no operators are emitted for it; `plans` still ends up
        // non-empty because a query can never conclude with a MATCH clause
        // (enforced by `QueryIR::inner_validate`). Skipping also leaves
        // `visited` untouched, which is correct: every variable the clause
        // mentions is already bound.
        let mut plans = Vec::with_capacity(q.len());
        let mut prev_is_match = false;
        for ir in q {
            if self.is_redundant_optional_match(&ir) {
                continue;
            }
            // A MATCH right after another MATCH that shares no variable with
            // anything bound so far is a Cartesian Product with it. Stitching
            // would instead hang the earlier clause under this clause's scan,
            // which drops it when the scan is later re-selected. Wrapping the
            // plan in a one-branch Cartesian Product makes the stitcher add
            // the earlier clause as a second branch, the plan the two clauses
            // had when the parser still folded them into one pattern.
            let bound = self.visited.clone();
            let disjoint_match = prev_is_match
                && matches!(
                    &ir,
                    QueryIR::Match { pattern, optional: false, .. }
                        if !pattern
                            .variables()
                            .any(|v| bound.contains(&v.key()))
                );
            prev_is_match = matches!(
                &ir,
                QueryIR::Match {
                    optional: false,
                    ..
                }
            );
            let mut plan = self.plan(ir);
            if disjoint_match {
                Self::join_as_cartesian_branch(&mut plan, &bound);
            }
            plans.push(plan);
        }
        // Stitch plans together in reverse: start from the last clause's plan
        // (the root), then insert each preceding plan at the deepest input slot.
        let mut iter = plans.into_iter().rev();
        let mut res = iter.next().unwrap();
        // Walk down to find the insertion point past post-processing operators.
        let mut idx = res.root().idx();
        while matches!(res.node(idx).data(), |IR::Sort(_)| IR::Skip(_)
            | IR::Limit(_)
            | IR::Distinct
            | IR::Filter(_)
            | IR::SemiApply
            | IR::AntiSemiApply
            | IR::OrApplyMultiplexer(_))
            || Self::is_saturated_apply(&res, idx)
        {
            idx = res.node(idx).child(0).idx();
        }
        // If we landed on a Project/Aggregate, walk past Commit and Apply
        // children — the preceding clause feeds below them.
        if matches!(
            res.node(idx).data(),
            |IR::Project { .. }| IR::Aggregate { .. }
        ) && res.node(idx).num_children() > 0
        {
            if matches!(res.node(idx).child(0).data(), IR::Commit) {
                idx = res.node(idx).child(0).idx();
            }
            while res.node(idx).num_children() > 0
                && matches!(res.node(idx).child(0).data(), IR::Apply)
            {
                idx = res.node(idx).child(0).idx();
            }
        }
        idx = Self::descend_clause_expr_applies(&res, idx);
        // Insert each remaining clause plan (in reverse order) at the
        // current insertion point, then walk down again to find the next
        // insertion point for the clause before it.
        for n in iter {
            if matches!(
                res.node(idx).data(),
                IR::CartesianProduct | IR::ValueHashJoin { .. }
            ) && Self::needs_apply_wrapping(&n)
            {
                // When stitching a data-producing clause (LOAD CSV, UNWIND,
                // WITH, etc.) into a CartesianProduct, wrap the CartesianProduct
                // in Apply so that bound variables from the preceding clause
                // propagate via Argument leaves.
                // This matches the FalkorDB C project's approach.
                let cp_children: Vec<_> = res.node(idx).children().map(|c| c.idx()).collect();
                let mut leaves = Vec::new();
                let mut stack: Vec<_> = cp_children;
                while let Some(n) = stack.pop() {
                    let node = res.node(n);
                    if matches!(node.data(), IR::Merge { .. }) {
                        if node.num_children() > 1 {
                            stack.push(node.child(0).idx());
                        }
                        continue;
                    }
                    if node.is_leaf() && !matches!(node.data(), IR::Argument(_)) {
                        leaves.push(n);
                    } else {
                        for i in 0..node.num_children() {
                            stack.push(node.child(i).idx());
                        }
                    }
                }
                for leaf in leaves {
                    res.node_mut(leaf).push_child(IR::Argument(None));
                }
                res.node_mut(idx).push_parent(IR::Apply);
                idx = res.node_mut(idx).push_sibling_tree(Side::Left, n);
            } else if res.node(idx).num_children() > 0 {
                idx = res
                    .node_mut(idx)
                    .child_mut(0)
                    .push_sibling_tree(Side::Left, n);
            } else {
                idx = res.node_mut(idx).push_child_tree(n);
            }
            while (res.node(idx).num_children() > 0
                && matches!(res.node(idx).data(), |IR::Sort(_)| IR::Skip(_)
                    | IR::Limit(_)
                    | IR::Distinct
                    | IR::Filter(_)
                    | IR::SemiApply
                    | IR::AntiSemiApply
                    | IR::OrApplyMultiplexer(_)
                    | IR::CondTraverse { .. }
                    | IR::CondVarLenTraverse { .. }
                    | IR::AllShortestPaths(_)
                    | IR::ExpandInto { .. }
                    | IR::EdgeByIndexScan { .. }
                    | IR::PathBuilder(_)))
                || Self::is_saturated_apply(&res, idx)
            {
                idx = res.node(idx).child(0).idx();
            }
            if matches!(
                res.node(idx).data(),
                |IR::Project { .. }| IR::Aggregate { .. }
            ) && res.node(idx).num_children() > 0
            {
                if matches!(res.node(idx).child(0).data(), IR::Commit) {
                    idx = res.node(idx).child(0).idx();
                }
                while res.node(idx).num_children() > 0
                    && matches!(res.node(idx).child(0).data(), IR::Apply)
                {
                    idx = res.node(idx).child(0).idx();
                }
            }
            idx = Self::descend_clause_expr_applies(&res, idx);
        }

        // For write queries without an explicit WITH/RETURN commit, wrap
        // the entire plan in a top-level Commit.
        if write {
            res = tree!(IR::Commit, res);
        }

        // Ensure every Apply node has exactly 2 children.  The innermost Apply
        // in a pattern-comprehension chain starts with only the sub-plan
        // (1 child) and relies on stitching to insert the preceding clause
        // as child(0).  When there is no preceding clause (bare RETURN), the
        // Apply stays single-child; add an Argument to supply one empty row.
        Self::ensure_apply_has_input(&mut res);

        res
    }

    /// Make `plan`, a `MATCH` clause that binds none of `bound`, the one branch
    /// of a Cartesian Product, below the filters that sit on top of it (its
    /// `WHERE`, which may read the variables of the clause stitched in as the
    /// other branch). Left as it is when an operator below those filters reads
    /// one of `bound`: that one needs the earlier clause's rows as its input.
    fn join_as_cartesian_branch(
        plan: &mut DynTree<IR>,
        bound: &HashSet<VarKey>,
    ) {
        let mut idx = plan.root().idx();
        // A WHERE pattern comprehension adds a saturated Apply above the
        // pattern, as `plan_query` also steps through.
        while (matches!(
            plan.node(idx).data(),
            IR::Filter(_) | IR::SemiApply | IR::AntiSemiApply | IR::OrApplyMultiplexer(_)
        ) && plan.node(idx).num_children() > 0)
            || Self::is_saturated_apply(plan, idx)
        {
            idx = plan.node(idx).child(0).idx();
        }
        let mut exprs = Traversal.bfs();
        let reads_bound = plan.node(idx).indices::<Bfs>().any(|i| {
            bound
                .iter()
                .any(|&key| ir_references_variable(plan.node(i).data(), key, &mut exprs))
        });
        if !reads_bound {
            plan.node_mut(idx).push_parent(IR::CartesianProduct);
        }
    }

    /// Does this `MATCH` plan join several components, i.e. is its operator
    /// below any filters a Cartesian Product?
    fn joins_components(plan: &DynTree<IR>) -> bool {
        let mut idx = plan.root().idx();
        // A WHERE pattern comprehension adds a saturated Apply above the
        // pattern, as `plan_query` also steps through.
        while (matches!(
            plan.node(idx).data(),
            IR::Filter(_) | IR::SemiApply | IR::AntiSemiApply | IR::OrApplyMultiplexer(_)
        ) && plan.node(idx).num_children() > 0)
            || Self::is_saturated_apply(plan, idx)
        {
            idx = plan.node(idx).child(0).idx();
        }
        matches!(plan.node(idx).data(), IR::CartesianProduct)
    }

    /// Returns true if a plan `n` being stitched into a CartesianProduct
    /// requires Apply wrapping. Plans from data-producing clauses (LOAD CSV,
    /// UNWIND, WITH/RETURN projections) produce variables that may be referenced
    /// inside the CartesianProduct — these need Apply + Argument propagation.
    /// Plans from MATCH components (scans, traversals) are just additional
    /// cross-product branches and should be inserted as CartesianProduct children.
    fn needs_apply_wrapping(n: &DynTree<IR>) -> bool {
        // Walk to the root of n and check its type.
        // Match-produced plans have scan/traversal/filter/argument at root.
        let mut idx = n.root().idx();
        loop {
            match n.node(idx).data() {
                // Scan/traversal nodes come from MATCH — add as CP child
                IR::NodeByLabelScan { .. }
                | IR::AllNodeScan(_)
                | IR::NodeByIndexScan { .. }
                | IR::NodeByIdSeek { .. }
                | IR::NodeByLabelAndIdScan { .. }
                | IR::CondTraverse { .. }
                | IR::CondVarLenTraverse { .. }
                | IR::AllShortestPaths(_)
                | IR::ExpandInto { .. }
                | IR::EdgeByIndexScan { .. }
                | IR::CartesianProduct
                | IR::ValueHashJoin { .. }
                | IR::Argument(_)
                | IR::PathBuilder(_) => return false,
                // Filter, SemiApply, etc. wrap scans — walk through
                IR::Filter(_) | IR::SemiApply | IR::AntiSemiApply | IR::OrApplyMultiplexer(_) => {
                    if n.node(idx).num_children() > 0 {
                        idx = n.node(idx).child(0).idx();
                    } else {
                        return false;
                    }
                }
                // Data-producing clauses need Apply wrapping
                _ => return true,
            }
        }
    }

    /// Walk the plan tree and insert an `Argument` node as child(0) of any
    /// `Apply` that only has one child (the sub-plan).
    fn ensure_apply_has_input(tree: &mut DynTree<IR>) {
        let apply_idxs: Vec<_> = {
            let mut tr = orx_tree::Traversal.bfs().over_nodes();
            tree.root()
                .walk_with(&mut tr)
                .filter(|n| matches!(n.data(), IR::Apply) && n.num_children() == 1)
                .map(|n| n.idx())
                .collect()
        };
        for idx in apply_idxs {
            let sub_plan_idx = tree.node(idx).child(0).idx();
            tree.node_mut(sub_plan_idx)
                .push_sibling_tree(Side::Left, DynTree::new(IR::Argument(None)));
        }
    }

    /// Main entry point: convert a single bound query IR node into an execution plan.
    ///
    /// Each `QueryIR` variant maps to one or more IR operators.  Compound
    /// queries (`QueryIR::Query`) are handled by `plan_query`, which stitches
    /// multiple clause plans together.
    #[must_use]
    pub fn plan(
        &mut self,
        ir: BoundQueryIR,
    ) -> DynTree<IR> {
        match ir {
            // CALL procedure: special-case fulltext index procedures into
            // native CreateIndex/DropIndex IR nodes.
            QueryIR::Call {
                func: proc,
                args: exprs,
                yields: named_outputs,
                yield_aliases: _,
                filter,
                explicit_yield: _yielded,
            } => {
                if proc.name == "db.idx.fulltext.drop" {
                    let ExprIR::Constant(Value::String(label)) = exprs[0].root().data() else {
                        unreachable!()
                    };
                    return tree!(IR::DropIndex {
                        label: label.clone(),
                        attrs: vec![],
                        index_type: IndexType::Fulltext,
                        entity_type: EntityType::Node,
                    });
                }
                // Resolve a yield slot by its canonical procedure-field name.
                // Variable.name carries the original field name (the alias-
                // before-AS) regardless of `YIELD … AS …` renaming, so this
                // lookup is order- and alias-independent. The binder
                // guarantees the entity field is yielded for these
                // procedures, so `node` / `relationship` are always present.
                let yield_by_field = |field: &str| -> Option<Variable> {
                    named_outputs
                        .iter()
                        .find(|v| v.name().is_some_and(|n| n.as_str() == field))
                        .cloned()
                };
                // Pattern comprehensions in the arguments get their own
                // sub-plans, applied below the call (see
                // `descend_clause_expr_applies`).
                let mut exprs = exprs;
                let chain = self.extract_clause_expr_comprehensions(&mut exprs, None);
                // The yielded columns are bound from here on, for the YIELD
                // ... WHERE predicate and the clauses that follow.
                for v in &named_outputs {
                    self.visited.insert(v.key());
                }
                let mut res = match proc.name.as_str() {
                    "db.idx.fulltext.queryNodes" => tree!(IR::NodeByFulltextScan {
                        node: yield_by_field("node")
                            .expect("binder ensures 'node' is yielded for queryNodes"),
                        label: exprs[0].clone(),
                        query: exprs[1].clone(),
                        score: yield_by_field("score"),
                    }),
                    "db.idx.fulltext.queryRelationships" => tree!(IR::EdgeByFulltextScan {
                        edge: yield_by_field("relationship").expect(
                            "binder ensures 'relationship' is yielded for queryRelationships"
                        ),
                        label: exprs[0].clone(),
                        query: exprs[1].clone(),
                        score: yield_by_field("score"),
                    }),
                    "db.idx.vector.queryNodes" => tree!(IR::NodeByVectorScan {
                        node: yield_by_field("node")
                            .expect("binder ensures 'node' is yielded for queryNodes"),
                        label: exprs[0].clone(),
                        attr: exprs[1].clone(),
                        k: exprs[2].clone(),
                        vector: exprs[3].clone(),
                        score: yield_by_field("score"),
                    }),
                    "db.idx.vector.queryRelationships" => tree!(IR::EdgeByVectorScan {
                        edge: yield_by_field("relationship").expect(
                            "binder ensures 'relationship' is yielded for queryRelationships"
                        ),
                        label: exprs[0].clone(),
                        attr: exprs[1].clone(),
                        k: exprs[2].clone(),
                        vector: exprs[3].clone(),
                        score: yield_by_field("score"),
                    }),
                    _ => tree!(IR::ProcedureCall {
                        func: proc,
                        args: exprs,
                        yields: named_outputs.clone()
                    }),
                };
                if let Some(chain) = chain {
                    res.root_mut().push_child_tree(chain);
                }
                // The YIELD ... WHERE predicate runs over the yielded columns.
                if let Some(filter) = filter {
                    let scope_id = named_outputs.first().map_or(0, |v| v.scope_id);
                    res = self.plan_filter(res, filter, scope_id);
                }
                res
            }
            // MATCH / OPTIONAL MATCH
            QueryIR::Match {
                pattern,
                filter,
                optional,
            } => {
                if optional {
                    // Compute optional variables BEFORE plan_match adds them to visited,
                    // so we know which variables to null-pad when no match is found.
                    let optional_vars: Vec<Variable> = pattern
                        .variables()
                        .filter(|v| !self.visited.contains(&v.key()))
                        .collect();
                    let any_visited = pattern.variables().any(|v| self.visited.contains(&v.key()));
                    // Label checks made inside an OPTIONAL MATCH only hold
                    // within its subplan (unmatched rows flow past them), so
                    // they are discarded once the clause is planned.
                    let saved_verified = self.verified_labels.clone();
                    let argument_vars = self.argument_vars();
                    let mut match_plan = self.plan_match(&pattern, filter);
                    self.verified_labels = saved_verified;
                    Self::add_argument_to_leaves(&mut match_plan, Some(&argument_vars));
                    // If all pattern variables are already bound from a prior clause,
                    // we need an Apply (correlated join) so the inner plan re-evaluates
                    // the pattern for each incoming row.  Otherwise, the Optional node
                    // directly wraps the match plan and handles null-padding.
                    if any_visited {
                        tree!(IR::Apply, tree!(IR::Optional(optional_vars), match_plan))
                    } else {
                        tree!(IR::Optional(optional_vars), match_plan)
                    }
                } else {
                    let all_visited = pattern.variables().all(|v| self.visited.contains(&v.key()));
                    // A variable read only by an inline attr (`(x {v: a.v})`) is
                    // not one the pattern binds, but it is as much a read of
                    // the earlier clause.
                    let any_visited = pattern.variables().any(|v| self.visited.contains(&v.key()))
                        || pattern_attrs_read_visited(&pattern, &self.visited);
                    // Taken before `plan_match` adds the pattern's own variables
                    // to `visited`: the Argument rows bind only these.
                    let bound: Vec<VarKey> = self.visited.iter().copied().collect();
                    let match_plan = self.plan_match(&pattern, filter);
                    // If all pattern variables are already bound, we need
                    // Apply so each incoming row feeds the inner plan via
                    // set_argument_batch (Argument leaves are runtime-only
                    // leaf nodes that don't pull from children).
                    //
                    // The same holds when the clause has several components and
                    // reads a variable an earlier clause bound: stitching would
                    // otherwise make the earlier clause one more Cartesian
                    // Product branch, and the components would rebind that
                    // variable on their own instead of reading it.
                    //
                    // Passing the bound variables lets the scan-selection pass see
                    // that a component sharing none of them is uncorrelated and
                    // needs a scan of its own, instead of expanding from the
                    // Argument row over every edge of its type.
                    if all_visited || (any_visited && Self::joins_components(&match_plan)) {
                        let mut inner = match_plan;
                        let argument_vars = if all_visited { None } else { Some(bound) };
                        Self::add_argument_to_leaves(&mut inner, argument_vars.as_deref());
                        tree!(IR::Apply, inner)
                    } else {
                        match_plan
                    }
                }
            }
            QueryIR::Unwind { expr, var: alias } => {
                // A pattern comprehension in the unwound expression needs its
                // own traversal sub-plan; extract it before the alias is bound,
                // since the comprehension resolves against the incoming stream.
                let (expr, apply_chain) =
                    self.extract_list_expr_comprehensions(expr, alias.scope_id);
                self.visited.insert(alias.key());
                let mut res = tree!(IR::Unwind { expr, var: alias });
                if let Some(chain) = apply_chain {
                    res.root_mut().push_child_tree(chain);
                }
                res
            }
            // MERGE: try to match the full pattern first; the Merge IR node
            // decides at runtime whether to create the missing parts.
            // filter_visited strips already-bound entities from the create pattern.
            QueryIR::Merge {
                pattern,
                on_create: on_create_set_items,
                on_match: on_match_set_items,
            } => {
                let create_pattern = pattern.filter_visited(&self.visited);
                // Snapshot before plan_match: it adds the pattern's own
                // variables to `visited`, which are NOT bound by the
                // incoming Argument rows. Keep the scope on each entry —
                // ids are only unique within a scope.
                let bound: Vec<VarKey> = self.visited.iter().copied().collect();
                let mut match_branch = self.plan_match(&pattern, None);
                Self::set_include_pending_on_scans(&mut match_branch);
                // The Argument rows bind exactly the variables visited so
                // far; passing them lets the scan-selection optimizer prove
                // when the match branch is uncorrelated and add a scan.
                Self::add_argument_to_leaves(&mut match_branch, Some(&bound));

                let paths = pattern.paths();
                let merge = tree!(
                    IR::Merge {
                        pattern: Box::new(create_pattern),
                        on_create: on_create_set_items,
                        on_match: on_match_set_items
                    },
                    match_branch
                );

                if paths.is_empty() {
                    merge
                } else {
                    tree!(IR::PathBuilder(paths.to_vec()), merge)
                }
            }
            // CREATE: only create entities not already bound.
            QueryIR::Create(pattern) => {
                let filtered = pattern.filter_visited(&self.visited);
                // Take the paths from `filtered`, not `pattern`: a path variable
                // already bound by an earlier clause is dropped by `filter_visited`,
                // and rebuilding it here would overwrite that binding. What is left
                // is exactly what this clause declares and creates.
                let paths = filtered.paths().to_vec();
                // Add created variables to visited so subsequent clauses
                // (e.g. FOREACH body) know they're already bound.
                for v in pattern.variables() {
                    self.visited.insert(v.key());
                }
                let create = tree!(IR::Create(Box::new(filtered)));
                if paths.is_empty() {
                    create
                } else {
                    tree!(IR::PathBuilder(paths), create)
                }
            }
            // A pattern comprehension in a DELETE or SET expression gets its
            // own sub-plan, applied below the operator (see
            // `descend_clause_expr_applies`).
            QueryIR::Delete {
                mut exprs,
                detach: is_detach,
            } => {
                let chain = self.extract_clause_expr_comprehensions(&mut exprs, None);
                let mut res = tree!(IR::Delete {
                    exprs,
                    detach: is_detach
                });
                if let Some(chain) = chain {
                    res.root_mut().push_child_tree(chain);
                }
                res
            }
            QueryIR::Set(items) => {
                // SET applies its items in order, and a later item sees what
                // the earlier ones set (`SET n.p = 1, n.q = n.p`), but a
                // comprehension's sub-plan runs before the operator it feeds.
                // So an item with one starts a new Set, fed by the Set holding
                // the items before it.
                let has_pattern = |item: &SetItem<ArcStr, Variable>| match item {
                    SetItem::Attribute { target, value, .. } => {
                        Self::has_pattern_expr(&target.root())
                            || Self::has_pattern_expr(&value.root())
                    }
                    SetItem::Label { .. } => false,
                };
                let mut groups: Vec<Vec<SetItem<ArcStr, Variable>>> = vec![];
                for item in items {
                    match groups.last_mut() {
                        Some(group) if !has_pattern(&item) => group.push(item),
                        _ => groups.push(vec![item]),
                    }
                }
                let mut res: Option<DynTree<IR>> = None;
                for mut group in groups {
                    let exprs = group.iter_mut().flat_map(|item| match item {
                        SetItem::Attribute { target, value, .. } => vec![target, value],
                        SetItem::Label { .. } => vec![],
                    });
                    let chain = self.extract_clause_expr_comprehensions(exprs, None);
                    let mut set = tree!(IR::Set(group));
                    let input = match (chain, res.take()) {
                        (Some(chain), Some(earlier)) => {
                            Some(Self::stitch_below_apply_chain(chain, earlier))
                        }
                        (chain, earlier) => chain.or(earlier),
                    };
                    if let Some(input) = input {
                        set.root_mut().push_child_tree(input);
                    }
                    res = Some(set);
                }
                res.expect("SET has at least one item")
            }
            QueryIR::Remove(mut items) => {
                let chain = self.extract_clause_expr_comprehensions(&mut items, None);
                let mut res = tree!(IR::Remove(items));
                if let Some(chain) = chain {
                    res.root_mut().push_child_tree(chain);
                }
                res
            }
            QueryIR::LoadCsv {
                mut file_path,
                headers,
                mut delimiter,
                var,
            } => {
                // As for SET: the path and delimiter are evaluated per input
                // row, so their pattern comprehensions are applied below.
                let chain =
                    self.extract_clause_expr_comprehensions([&mut file_path, &mut delimiter], None);
                self.visited.insert(var.key());
                let mut res = tree!(IR::LoadCsv {
                    file_path,
                    headers,
                    delimiter,
                    var,
                });
                if let Some(chain) = chain {
                    res.root_mut().push_child_tree(chain);
                }
                res
            }
            // WITH clause: projection that also introduces a new scope.
            // May include WHERE filter with pattern predicates.
            QueryIR::With {
                distinct,
                exprs,
                copy_from_parent,
                orderby,
                skip,
                limit,
                filter,
                write,
                ..
            } => self.plan_project(
                exprs,
                copy_from_parent,
                orderby,
                skip,
                limit,
                filter,
                distinct,
                write,
            ),
            // RETURN clause: final projection (no WHERE filter).
            QueryIR::Return {
                distinct,
                exprs,
                copy_from_parent,
                orderby,
                skip,
                limit,
                write,
                ..
            } => self.plan_project(
                exprs,
                copy_from_parent,
                orderby,
                skip,
                limit,
                None,
                distinct,
                write,
            ),
            QueryIR::CreateIndex {
                label,
                attrs,
                index_type,
                entity_type,
                options,
            } => tree!(IR::CreateIndex {
                label,
                attrs,
                index_type,
                entity_type,
                options
            }),
            QueryIR::DropIndex {
                label,
                attrs,
                index_type,
                entity_type,
            } => {
                tree!(IR::DropIndex {
                    label,
                    attrs,
                    index_type,
                    entity_type
                })
            }
            // Multi-clause query: plan each clause and stitch together.
            QueryIR::Query { clauses: q, write } => self.plan_query(q, write),
            QueryIR::Union { branches, all } => {
                let mut res = tree!(IR::Union; branches.into_iter().map(|branch| {
                    // Each branch is an independent stream (fresh `visited`),
                    // but must share the binder's scope table: pattern-predicate
                    // decomposition mints synthetic variables by indexing
                    // `scope_vars`, which panics on an empty Default table.
                    let mut planner = Self::new(self.scope_vars.clone());
                    // Nested plan ids are indices into one query-wide list.
                    planner.nested_plans = std::mem::take(&mut self.nested_plans);
                    let plan = planner.plan(branch);
                    self.nested_plans = std::mem::take(&mut planner.nested_plans);
                    plan
                }));
                if !all {
                    res = tree!(IR::Distinct, res);
                }
                res
            }
            QueryIR::CallSubquery {
                body,
                is_returning,
                remap,
            } => {
                let saved_visited = self.visited.clone();

                // Plan the inner body
                let mut inner_plan = self.plan(*body);

                // Add Argument leaves for correlated execution
                Self::add_argument_to_leaves(&mut inner_plan, None);

                // Restore visited, then add returned var IDs so subsequent
                // clauses know these variables are bound.
                self.visited = saved_visited;
                if is_returning {
                    if remap.is_empty() {
                        // No remapping needed (shouldn't happen for returning subqueries)
                        match inner_plan.root().data() {
                            IR::Project { exprs: vars, .. } => {
                                for (var, _) in vars {
                                    self.visited.insert(var.key());
                                }
                            }
                            IR::Aggregate { names, .. } => {
                                for var in names {
                                    self.visited.insert(var.key());
                                }
                            }
                            _ => {}
                        }
                        tree!(IR::Apply, inner_plan)
                    } else {
                        // The inner return IDs must become outer IDs, otherwise
                        // inner scope IDs collide with outer variable IDs in the
                        // Apply merge. Prefer renaming the body's own RETURN
                        // projection in place; only stack a dedicated remapping
                        // Project on top when that isn't possible (matches
                        // FalkorDB C's plan shape).
                        let renamed = Self::rename_projection_outputs(&mut inner_plan, &remap);
                        for (_, outer_var) in &remap {
                            self.visited.insert(outer_var.key());
                        }
                        if renamed {
                            tree!(IR::Apply, inner_plan)
                        } else {
                            let exprs: Vec<(Variable, QueryExpr<Variable>)> = remap
                                .iter()
                                .map(|(inner_var, outer_var)| {
                                    let expr =
                                        Arc::new(DynTree::new(ExprIR::Variable(inner_var.clone())));
                                    (outer_var.clone(), expr)
                                })
                                .collect();
                            tree!(
                                IR::Apply,
                                tree!(
                                    IR::Project {
                                        exprs,
                                        copies: vec![]
                                    },
                                    inner_plan
                                )
                            )
                        }
                    }
                } else {
                    // Non-returning: side-effect only. A keyless Aggregate
                    // drains the body and always yields exactly one row, so
                    // each outer row passes through once, however many rows
                    // the body produced (none included).
                    tree!(
                        IR::Apply,
                        tree!(
                            IR::Aggregate {
                                names: vec![],
                                keys: vec![],
                                aggregations: vec![],
                                projections: vec![],
                            },
                            inner_plan
                        )
                    )
                }
            }
            QueryIR::ForEach {
                list: list_expr,
                var,
                body,
            } => {
                // A pattern comprehension in the list expression can't be
                // evaluated inline — it needs its own traversal sub-plan.
                // Extract it while `visited` still reflects the outer scope
                // (the loop variable isn't bound in the list expression), so
                // the sub-plan binds to the variables the preceding clauses
                // produced.  Each extraction becomes an Apply below the
                // ForEach; the list expression is left referencing the
                // collected result variable.
                let (list_expr, apply_chain) =
                    self.extract_list_expr_comprehensions(list_expr, var.scope_id);

                // Add the loop variable to visited so body clauses (MERGE, CREATE)
                // know it's already bound and don't create new entities for it.
                // The comprehension variables are already in `visited`, and
                // stay there past the restore: their Apply sub-plans run below
                // the ForEach, on the outer stream.
                let saved_visited = self.visited.clone();
                self.visited.insert(var.key());

                // Plan the body clauses as a sub-plan
                let body_plans: Vec<DynTree<IR>> =
                    body.into_iter().map(|clause| self.plan(clause)).collect();

                // Restore visited to pre-FOREACH state
                self.visited = saved_visited;

                // Stitch body plans together (same as plan_query stitching)
                let mut body_iter = body_plans.into_iter().rev();
                let mut body_plan = body_iter.next().unwrap();
                let mut idx = Self::descend_clause_expr_applies(&body_plan, body_plan.root().idx());
                for n in body_iter {
                    if body_plan.node(idx).num_children() > 0 {
                        idx = body_plan
                            .node_mut(idx)
                            .child_mut(0)
                            .push_sibling_tree(Side::Left, n);
                    } else {
                        idx = body_plan.node_mut(idx).push_child_tree(n);
                    }
                    idx = Self::descend_clause_expr_applies(&body_plan, idx);
                }
                // Do NOT wrap in Commit — mutations accumulate in pending
                // across all iterations and are committed by the outer Commit
                // after the entire FOREACH completes.
                // Add Argument leaves so the body gets the loop env
                Self::add_argument_to_leaves(&mut body_plan, None);

                let mut res = tree!(IR::ForEach {
                    list: list_expr,
                    var
                });
                // The comprehension sub-plans go below the ForEach, on the
                // input stream, and must precede the body child.
                if let Some(chain) = apply_chain {
                    res.root_mut().push_child_tree(chain);
                }
                res.root_mut().push_child_tree(body_plan);
                res
            }
        }
    }
}

#[cfg(test)]
mod stack_tests {
    use super::*;

    /// A wide, shallow plan: one `root` over `n` leaves.
    fn wide_plan(
        root: IR,
        n: usize,
    ) -> DynTree<IR> {
        let leaves: Vec<DynTree<IR>> = (0..n).map(|_| tree!(IR::Argument(None))).collect();
        tree!(root; leaves)
    }

    /// `plan` under a filter of `conjuncts` conjuncts.
    fn filtered(
        conjuncts: usize,
        plan: DynTree<IR>,
    ) -> DynTree<IR> {
        let and = ExprIR::and_of(
            (0..conjuncts).map(|_| DynTree::new(ExprIR::Constant(Value::Bool(true)))),
        );
        tree!(IR::Filter(Arc::new(and)), plan)
    }

    #[test]
    fn optimizer_stack_follows_cartesian_product_branches() {
        // Height 2, but the passes can nest its 2000 branches into a chain
        // thousands of levels tall, so the optimizer gets the stack for that.
        let plan = filtered(1999, wide_plan(IR::CartesianProduct, 2000));
        let bound = optimizer_depth_bound(&plan);
        assert!(bound >= plan.root().height() + 3 * 1999, "{bound}");
        let remaining = with_optimizer_stack(&plan, stacker::remaining_stack);
        assert!(
            remaining.is_some_and(|r| r >= bound * STACK_PER_LEVEL),
            "remaining stack {remaining:?}"
        );
        assert!(Planner::check_depth(&plan).is_ok());
    }

    #[test]
    fn wide_plan_without_a_cartesian_product_reserves_nothing_extra() {
        // 10000 UNION branches never get deeper than they are.
        let plan = wide_plan(IR::Union, 10_000);
        assert_eq!(optimizer_depth_bound(&plan), plan.root().height());
        assert!(Planner::check_depth(&plan).is_ok());
        // `remaining_stack` is unavailable on some platforms: nothing to check then.
        let before = stacker::remaining_stack();
        let during = with_optimizer_stack(&plan, stacker::remaining_stack);
        if let (Some(before), Some(during)) = (before, during) {
            assert!(during <= before, "ran on a new stack: {during} > {before}");
        }
    }

    /// `Filter(AND(true, ..., true))` with `conjuncts` conjuncts over a chain of
    /// `levels` unary operators ending in a leaf.
    fn filter_over_chain(
        conjuncts: usize,
        levels: usize,
    ) -> DynTree<IR> {
        let mut plan = tree!(IR::Argument(None));
        for _ in 0..levels {
            plan = tree!(IR::Distinct, plan);
        }
        filtered(conjuncts, plan)
    }

    #[test]
    fn a_split_filter_adds_no_more_levels_than_it_has_below_it() {
        // The pass merges stacked filters, so a filter with 9900 conjuncts over
        // a 150-level chain can become at most 150 filters, not 9900.
        let plan = filter_over_chain(9900, 150);
        let height = plan.root().height();
        let bound = optimizer_depth_bound(&plan);
        assert!(bound >= height, "{bound} < {height}");
        assert!(bound <= 2 * height + 2, "{bound} for height {height}");
        assert!(Planner::check_depth(&plan).is_ok());
        // With room below it, every conjunct can still land on its own level.
        let plan = filter_over_chain(100, 150);
        assert_eq!(optimizer_depth_bound(&plan), 150 + 99 + 1);
    }

    #[test]
    fn sibling_cartesian_products_are_not_summed() {
        // 2000 UNION branches, each a filtered two-way CartesianProduct:
        // independent plans, so the worst one (height + 3) is the bound.
        let branches: Vec<DynTree<IR>> = (0..2000)
            .map(|_| filtered(1, wide_plan(IR::CartesianProduct, 2)))
            .collect();
        let plan = tree!(IR::Union; branches);
        assert_eq!(optimizer_depth_bound(&plan), 3 + 3);
        assert!(Planner::check_depth(&plan).is_ok());
        // nested ones on one path do add up
        let inner = wide_plan(IR::CartesianProduct, 4);
        let outer = tree!(IR::CartesianProduct, inner, tree!(IR::Argument(None)));
        assert!(optimizer_depth_bound(&filtered(100, outer)) >= 3 + 3 * 2 + 3 * 4);
    }

    #[test]
    fn cartesian_product_too_wide_to_optimize_is_rejected() {
        let plan = filtered(
            MAX_PLAN_DEPTH,
            wide_plan(IR::CartesianProduct, MAX_PLAN_DEPTH),
        );
        let err = Planner::check_depth(&plan).unwrap_err();
        assert!(err.starts_with(TOO_DEEP), "{err}");
    }

    #[test]
    fn a_cartesian_product_grows_only_by_the_conjuncts_above_it() {
        // Each rewrite of a product uses up a conjunct of the filter on it.
        let wide = || wide_plan(IR::CartesianProduct, MAX_PLAN_DEPTH);
        assert_eq!(optimizer_depth_bound(&wide()), 1);
        assert_eq!(optimizer_depth_bound(&filtered(1, wide())), 2 + 3);
        // A filter above a projection never reaches it.
        let project = IR::Project {
            exprs: vec![],
            copies: vec![],
        };
        let plan = filtered(5000, tree!(project, wide()));
        assert_eq!(optimizer_depth_bound(&plan), 3);
    }

    /// The optimized height of a query's plan next to the bound computed from
    /// the plan the optimizer starts from.
    fn bound_and_height(query: &str) -> (usize, usize) {
        use crate::graph::graph::Graph;
        use crate::graph::graphblas::test_init::ensure_init;
        use crate::parser::cypher::Parser;
        use crate::planner::binder::Binder;
        use crate::planner::optimizer::optimize;
        use crate::runtime::functions::init_functions;
        use std::collections::HashMap;

        ensure_init();
        let _ = init_functions();
        let graph = Graph::new(64, 64, 0, 0, "bound");
        let mut parser = Parser::new(query);
        parser.parse_parameters().expect("parse parameters");
        let raw = parser.parse().expect("parse");
        let (ir, scope_vars) = Binder::default().bind(raw).expect("bind");
        let mut planner = Planner::new(scope_vars);
        let plan = planner.plan(ir);
        let plan = planner.finish(plan);
        let optimized = optimize(&plan, &graph, &HashMap::new()).expect("optimize");
        (optimizer_depth_bound(&plan), optimized.root().height())
    }

    #[test]
    fn optimizer_bound_covers_what_disjunctions_imply() {
        // What each `OR` implies for the chain below it becomes a filter of its
        // own further down, next to the `OR` itself: one conjunct, two filters.
        for n in [5usize, 20, 80] {
            let chain = (0..n)
                .map(|i| format!("(a{i})-->"))
                .collect::<Vec<_>>()
                .concat();
            let all = (0..n)
                .step_by(2)
                .map(|i| {
                    let j = i + 1;
                    format!("((a{i}.v = 1 AND a{j}.v = 2) OR (a{i}.v = 2 AND a{j}.v = 1))")
                })
                .collect::<Vec<_>>()
                .join(" AND ");
            let (bound, height) =
                bound_and_height(&format!("MATCH {chain}(a{n}) WHERE {all} RETURN a{n}"));
            assert!(
                bound + 1 >= height,
                "n={n}: bound {bound} < optimized height {height} - 1"
            );
        }
    }

    #[test]
    fn filters_above_a_barrier_do_not_count_the_levels_below_it() {
        // `push_filters_down` never moves a filter past a projection, so each
        // of these 12 filters stays one filter, whatever is below.
        let unwinds = (0..150)
            .map(|i| format!("UNWIND [1] AS x{i}"))
            .collect::<Vec<_>>()
            .join(" ");
        let all = vec!["x149 > 0"; 1000].join(" AND ");
        let filters = format!(" WITH x149 WHERE {all}").repeat(12);
        let (bound, height) = bound_and_height(&format!("{unwinds}{filters} RETURN x149"));
        assert!(
            bound + 1 >= height && bound <= height + 1,
            "{bound} / {height}"
        );
    }

    #[test]
    fn a_filter_gets_no_allowance_for_the_levels_above_it() {
        // 200 `UNWIND`s on top of a filter that sits on a projection: filters
        // only move down, so none of its conjuncts can land among them.
        let all = vec!["seed > 0"; 300].join(" AND ");
        let unwinds = (0..200)
            .map(|i| format!("UNWIND [1] AS x{i}"))
            .collect::<Vec<_>>()
            .join(" ");
        let (bound, height) = bound_and_height(&format!(
            "WITH 1 AS seed WHERE {all} {unwinds} RETURN count(*)"
        ));
        assert!(
            bound + 1 >= height && bound <= height + 1,
            "{bound} / {height}"
        );
    }

    #[test]
    fn a_small_plan_that_gets_tall_is_optimized_on_a_grown_stack() {
        // Fewer nodes than `SHALLOW_PLAN`, but its joins nest past it.
        let branches = SHALLOW_PLAN - 8;
        let plan = filtered(branches - 1, wide_plan(IR::CartesianProduct, branches));
        assert!(plan.len() <= SHALLOW_PLAN);
        let bound = optimizer_depth_bound(&plan);
        assert!(bound > SHALLOW_PLAN, "{bound}");
        assert!(bound <= MAX_GROWTH * plan.len(), "{bound}");
        let remaining = with_optimizer_stack(&plan, stacker::remaining_stack);
        assert!(
            remaining.is_none_or(|r| r >= bound * STACK_PER_LEVEL),
            "remaining stack {remaining:?}"
        );
    }

    #[test]
    fn filters_over_the_same_levels_share_them() {
        // Filters that meet are merged, so 60 filters over one chain cannot
        // each leave a filter on every level of it.
        let matches = (0..60)
            .map(|i| {
                let all = vec![format!("a{}.v > 0", i + 1); 200].join(" AND ");
                format!("MATCH (a{i})-->(a{}) WHERE {all}", i + 1)
            })
            .collect::<Vec<_>>()
            .join(" ");
        let (bound, height) = bound_and_height(&format!("{matches} RETURN a60"));
        assert!(
            bound + 1 >= height && bound <= 2 * height + 2,
            "{bound} / {height}"
        );
    }

    #[test]
    fn optimizer_bound_covers_a_filter_on_every_node_of_a_chain() {
        // `push_filters_down` splits the one WHERE filter into one per node,
        // interleaving them with the traversals: about twice the height. The
        // optimizer also adds the scan the planner leaves out under the
        // chain, one level the bound does not count (the per-level stack
        // budget has far more room than that).
        for n in [5usize, 20, 80] {
            let chain = (0..n)
                .map(|i| format!("(a{i})-->"))
                .collect::<Vec<_>>()
                .concat();
            let all = (0..=n)
                .map(|i| format!("a{i}.v > 0"))
                .collect::<Vec<_>>()
                .join(" AND ");
            let (bound, height) =
                bound_and_height(&format!("MATCH {chain}(a{n}) WHERE {all} RETURN a{n}"));
            assert!(
                height >= 2 * n,
                "n={n}: the filters are no longer split, so this test checks nothing ({height})"
            );
            assert!(
                bound + 1 >= height,
                "n={n}: bound {bound} < optimized height {height} - 1"
            );

            // One conjunct stays one filter: the bound adds nothing for it.
            let (bound, height) =
                bound_and_height(&format!("MATCH {chain}(a{n}) WHERE a0.v > 0 RETURN a{n}"));
            assert!(
                bound + 1 >= height && height <= n + 3,
                "n={n}: {bound} / {height}"
            );
        }
    }

    fn plan_and_optimize(query: &str) -> (DynTree<IR>, DynTree<IR>) {
        use crate::graph::graph::Graph;
        use crate::graph::graphblas::test_init::ensure_init;
        use crate::parser::cypher::Parser;
        use crate::planner::binder::Binder;
        use crate::planner::optimizer::optimize;
        use crate::runtime::functions::init_functions;

        ensure_init();
        let _ = init_functions();
        let graph = Graph::new(64, 64, 0, 0, "inline_attrs_dedup");
        let mut parser = Parser::new(query);
        parser.parse_parameters().expect("parse parameters");
        let raw = parser.parse().expect("parse");
        let (ir, scope_vars) = Binder::default().bind(raw).expect("bind");
        let mut planner = Planner::new(scope_vars);
        let plan = planner.plan(ir);
        let plan = planner.finish(plan);
        let optimized = optimize(&plan, &graph, &HashMap::new()).expect("optimize");
        (plan, optimized)
    }

    fn count_filter_property(
        plan: &DynTree<IR>,
        prop: &str,
    ) -> usize {
        let mut count = 0;
        for op in plan.root().walk::<Bfs>() {
            if let IR::Filter(expr) = op {
                count += expr
                    .root()
                    .walk::<Bfs>()
                    .filter(|data| matches!(data, ExprIR::Property(p) if p.as_str() == prop))
                    .count();
            }
        }
        count
    }

    fn node_labels_in_plan(
        plan: &DynTree<IR>,
        alias: &str,
    ) -> HashSet<String> {
        let mut labels = HashSet::new();
        let mut record = |node: &QueryNode<ArcStr, Variable>| {
            if node.alias.name().is_some_and(|n| n.as_str() == alias) {
                for label in node.labels.iter() {
                    labels.insert(label.as_str().to_owned());
                }
            }
        };
        for op in plan.root().walk::<Bfs>() {
            match op {
                IR::NodeByLabelScan { node } | IR::AllNodeScan(node) => record(node),
                IR::CondTraverse {
                    relationship,
                    chain,
                    ..
                } => {
                    record(&relationship.from);
                    record(&relationship.to);
                    for hop in chain {
                        record(&hop.from);
                        record(&hop.to);
                    }
                }
                IR::ExpandInto { relationship, .. } => {
                    record(&relationship.from);
                    record(&relationship.to);
                }
                _ => {}
            }
        }
        labels
    }

    #[test]
    fn cross_entity_inline_attrs_are_lowered_once_per_shared_map() {
        let queries = [
            "MATCH (n3)-[r0]->(n1:B {k0: 1, k1: n3.v})-[r1]->() RETURN count(*)",
            "MATCH (n3)-[r0]->(n1:B {k0: rand() < 0.5, k1: n3.v})-[r1]->() RETURN count(*)",
            "MATCH (n3)-[r0]->(n1:B {k0: 1, k1: n3.v})-[r1]->(n2), (n1:C)-[r2]->(n4) RETURN count(*)",
        ];
        for query in queries {
            let (plan, optimized) = plan_and_optimize(query);
            for (stage, tree) in [("unoptimized", &plan), ("optimized", &optimized)] {
                assert_eq!(
                    count_filter_property(tree, "k0"),
                    1,
                    "{stage} plan duplicated k0 for: {query}"
                );
                assert_eq!(
                    count_filter_property(tree, "k1"),
                    1,
                    "{stage} plan duplicated k1 for: {query}"
                );
            }
        }

        let (plan, optimized) = plan_and_optimize(queries[2]);
        for (stage, tree) in [("unoptimized", &plan), ("optimized", &optimized)] {
            let labels = node_labels_in_plan(tree, "n1");
            assert!(
                labels.contains("B") && labels.contains("C"),
                "{stage} plan dropped labels on n1: {labels:?}"
            );
        }
    }
}
