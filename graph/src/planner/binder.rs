//! Semantic analysis and name resolution for Cypher queries.
//!
//! The binder performs the second phase of query processing, converting a raw
//! AST (with string variable names) into a bound AST (with resolved variable
//! IDs and types). This phase:
//!
//! 1. **Resolves variable references** - Links variable uses to their definitions
//! 2. **Manages scopes** - Handles variable visibility across clauses
//! 3. **Infers types** - Determines types for expressions and variables
//! 4. **Validates semantics** - Catches errors like undefined variables
//!
//! ## Scope Rules
//!
//! Cypher has specific scoping rules:
//! - Variables defined in MATCH/CREATE are visible in subsequent clauses
//! - WITH/RETURN create new scopes, only explicitly projected variables carry over
//! - CALL procedures can YIELD variables into scope
//!
//! ## Example
//!
//! ```text
//! MATCH (n:Person)     // Defines variable 'n' with id=0
//! WHERE n.age > 18     // References variable with id=0
//! WITH n, n.name AS name  // Creates new scope, projects n (id=1), defines name (id=2)
//! RETURN name          // References variable with id=2
//! ```

use crate::parser::ast::{
    Alias, AllShortestPaths, BoundQueryIR, ExprIR, QueryExpr, QueryGraph, QueryIR, QueryNode,
    QueryPath, QueryRelationship, RawQueryIR, ReduceVars, RegexFn, RegexFnKind, SetItem,
    SupportAggregation, VarKey, Variable,
};
use crate::runtime::functions::{FnArguments, FnType, Type};
use crate::runtime::orderset::OrderSet;
use crate::runtime::value::{Value, ValueTypeOf};
use crate::tree;
use arcstr::ArcStr;
use orx_tree::{Dfs, Dyn, DynNode, DynTree, NodeRef};
use std::collections::{HashMap, HashSet};
use std::mem::discriminant;
use std::sync::Arc;

/// The variables of one scope.
///
/// Variable ids are dense per scope (a new variable takes id `len()`), so the
/// scope holds every variable: the named ones by name, and the unnamed
/// pattern entities, which no name can reach, in a list of their own.
#[derive(Clone, Default)]
struct Scope {
    named: HashMap<ArcStr, Variable>,
    unnamed: Vec<Variable>,
}

impl Scope {
    fn get(
        &self,
        name: &ArcStr,
    ) -> Option<&Variable> {
        self.named.get(name)
    }

    fn contains_key(
        &self,
        name: &ArcStr,
    ) -> bool {
        self.named.contains_key(name)
    }

    fn insert(
        &mut self,
        name: ArcStr,
        var: Variable,
    ) -> Option<Variable> {
        self.named.insert(name, var)
    }

    fn remove(
        &mut self,
        name: &ArcStr,
    ) -> Option<Variable> {
        self.named.remove(name)
    }

    /// The unnamed pattern entity the parser numbered `id`. The parser's
    /// numbers are unique per query, so at most one variable matches.
    fn lookup_anon(
        &self,
        id: u32,
    ) -> Option<&Variable> {
        self.unnamed
            .iter()
            .find(|v| v.alias == Some(Alias::Anon(id)))
    }

    /// Adds a variable no name refers to.
    fn push_unnamed(
        &mut self,
        var: Variable,
    ) {
        self.unnamed.push(var);
    }

    /// The named variables in scope.
    fn iter(&self) -> impl Iterator<Item = (&ArcStr, &Variable)> {
        self.named.iter()
    }

    /// The names in scope; unnamed variables have none.
    fn keys(&self) -> impl Iterator<Item = &ArcStr> {
        self.named.keys()
    }

    /// Every variable in scope, named or not.
    fn values(&self) -> impl Iterator<Item = &Variable> {
        self.named.values().chain(&self.unnamed)
    }

    /// Every variable in scope, consuming the scope.
    fn into_values(self) -> impl Iterator<Item = Variable> {
        self.named.into_values().chain(self.unnamed)
    }

    fn len(&self) -> usize {
        self.named.len() + self.unnamed.len()
    }

    /// Keeps the named variables `keep` accepts; unnamed ones always stay.
    fn retain(
        &mut self,
        keep: impl FnMut(&ArcStr, &mut Variable) -> bool,
    ) {
        self.named.retain(keep);
    }
}

/// The binder performs semantic analysis on parsed Cypher queries.
///
/// It resolves variable references, manages scope, and converts the raw AST
/// (with string names) into a bound AST (with numeric variable IDs and types).
pub struct Binder {
    /// Stack of variable environments (name → Variable mapping)
    env_stack: Vec<Scope>,
    /// Whether to look up variables in parent scope
    use_parent_scope: bool,
    /// Variables copied from parent scope to current scope
    parent_to_child_scope: HashMap<ArcStr, Variable>,
    /// Track which variables need to be copied from parent
    copy_from_parent: HashMap<ArcStr, (Variable, Variable)>,
    /// Accumulated labels for each node variable across all MATCH clauses.
    /// When `MATCH (n:N) ... MATCH (n:O)` is encountered, this maps
    /// n's `VarKey` → {N, O} so the planner can create a single
    /// NodeByLabelScan with the full label set.
    node_labels: HashMap<VarKey, OrderSet<ArcStr>>,
    /// Labels a `REMOVE n:L` earlier in the query stripped. They stay in
    /// `node_labels`, whose full set is stamped on the MATCH before the
    /// REMOVE, but are not carried to a projected variable: the WITH commits
    /// the REMOVE, so a MATCH after it must not assume `L`. Kept per label
    /// rather than per variable, since `n` may be reachable under other names
    /// (`WITH n AS a, n AS b`, a CALL body's import).
    removed_labels: OrderSet<ArcStr>,
    /// Labels a clause wrote or matched on a variable after a `REMOVE` of the
    /// same label: that variable holds them again, so `removed_labels` must
    /// not strip them when it is projected (`CREATE (b:A) WITH b`). A later
    /// `REMOVE` of the label clears the entry.
    reasserted_labels: HashMap<VarKey, OrderSet<ArcStr>>,
    /// Variables bound from variable-length relationship patterns (e.g. `[r*]`).
    /// These are typed as `Type::Path` but represent a list of edges, so
    /// property access like `r.prop` is allowed (per-edge predicate)
    /// whereas it is rejected on named-path Path variables.
    varlen_rel_var_ids: std::collections::HashSet<VarKey>,
    /// Named relationships that a MATCH pattern bound, by `VarKey`. A
    /// later MATCH must not name one again (as C rejects): the repeat would
    /// not join on the bound edge but bind a second, unrelated one.
    match_rel_vars: std::collections::HashSet<VarKey>,
    /// Scope tables no longer on `env_stack`: the scopes of a CALL body,
    /// popped when the body closes, and those of UNION branches, each bound
    /// by its own binder. The planner mints fresh variables at
    /// `scope_vars[scope].len()`, so `bind` must report, for every scope, the
    /// largest table any of them used, or those ids collide with real
    /// variables (or index past the table).
    retired_scope_vars: Vec<Vec<Variable>>,
}

impl Default for Binder {
    fn default() -> Self {
        Self {
            env_stack: vec![Scope::default()],
            use_parent_scope: false,
            parent_to_child_scope: HashMap::new(),
            copy_from_parent: HashMap::new(),
            node_labels: HashMap::new(),
            removed_labels: OrderSet::default(),
            reasserted_labels: HashMap::new(),
            varlen_rel_var_ids: std::collections::HashSet::new(),
            match_rel_vars: std::collections::HashSet::new(),
            retired_scope_vars: vec![],
        }
    }
}

/// The type of projection clause (affects scope handling).
#[derive(Clone, Copy)]
enum ProjectionKind {
    With,
    Return,
}

/// The labels of a bound `REMOVE n:L1:L2` item, or `None` for a property
/// removal.
#[must_use]
pub(crate) fn removed_node_labels(item: &QueryExpr<Variable>) -> Option<Vec<ArcStr>> {
    let root = item.root();
    match root.data() {
        ExprIR::FuncInvocation(func) if func.name == "hasLabels" => Some(
            root.get_child(1)?
                .children()
                .filter_map(|c| match c.data() {
                    ExprIR::Constant(Value::String(label)) => Some(label.clone()),
                    _ => None,
                })
                .collect(),
        ),
        _ => None,
    }
}

/// `node_labels` and `reasserted_labels`, as saved around a clause-local binding.
type LabelSnapshot = (
    HashMap<VarKey, OrderSet<ArcStr>>,
    HashMap<VarKey, OrderSet<ArcStr>>,
);

impl Binder {
    /// Binds a raw query IR, resolving all variable references.
    ///
    /// This is the main entry point for semantic analysis.
    /// Returns the bound IR, scope variables, and accumulated node labels.
    pub fn bind(
        mut self,
        ir: RawQueryIR,
    ) -> Result<(BoundQueryIR, Vec<Vec<Variable>>), String> {
        let mut bound = self.bind_ir(ir)?;
        self.update_all_node_labels(&mut bound);
        let mut scope_vars = self.scope_vars();
        merge_scope_vars(
            &mut scope_vars,
            std::mem::take(&mut self.retired_scope_vars),
        );
        Ok((bound, scope_vars))
    }

    /// The live scopes' variables, indexed by scope id.
    fn scope_vars(&self) -> Vec<Vec<Variable>> {
        self.env_stack.iter().map(sorted_scope_vars).collect()
    }

    /// Post-process the bound IR: update every QueryNode's labels to the
    /// full accumulated set from `self.node_labels`.  This ensures that
    /// the first MATCH occurrence of a node has labels from all later
    /// MATCH clauses, so the planner can create efficient scans directly.
    fn update_all_node_labels(
        &self,
        ir: &mut BoundQueryIR,
    ) {
        match ir {
            QueryIR::Match {
                pattern, optional, ..
            } => {
                if self.removed_labels.is_empty() {
                    Self::update_graph_labels(pattern, &self.node_labels, *optional);
                } else {
                    // The accumulated set holds labels a later clause matched
                    // or a REMOVE stripped in between; stamp what the node
                    // still holds on top of the clause's own labels.
                    Self::update_graph_labels(pattern, &self.held_node_labels(), true);
                }
            }
            QueryIR::Create(graph) | QueryIR::Merge { pattern: graph, .. } => {
                if self.removed_labels.is_empty() {
                    Self::update_graph_labels(graph, &self.node_labels, false);
                } else {
                    // A label a REMOVE stripped is stamped on the clauses that
                    // match the node, not on a CREATE/MERGE that may run after
                    // the removal (`drop_removed_labels` left only what the
                    // clause writes), so the stamp adds to the clause's own
                    // labels without the removed ones.
                    let held = self.held_node_labels();
                    Self::update_graph_labels(graph, &held, true);
                }
            }
            QueryIR::Query { clauses, .. } => {
                for clause in clauses {
                    self.update_all_node_labels(clause);
                }
            }
            QueryIR::Union { branches, .. } => {
                for branch in branches {
                    self.update_all_node_labels(branch);
                }
            }
            QueryIR::ForEach { body, .. } => {
                for clause in body {
                    self.update_all_node_labels(clause);
                }
            }
            // Labels already applied in bind_call_subquery — skip to
            // avoid overwriting inner labels with colliding outer scope IDs.
            _ => {}
        }
    }

    /// A REMOVE (or a UNION branch's) stripped `labels`: no variable holds them
    /// any more, whatever a clause wrote earlier.
    fn record_removed_labels(
        &mut self,
        labels: Vec<ArcStr>,
    ) {
        for held in self.reasserted_labels.values_mut() {
            *held = held
                .iter()
                .filter(|l| !labels.contains(*l))
                .cloned()
                .collect();
        }
        self.removed_labels.extend(labels);
    }

    /// The body of a FOREACH may run zero times: a label it gave back to a
    /// variable (`SET n:L` after a REMOVE) is not held after it, but a REMOVE in
    /// the body stays. Keeps only the label facts `before` the body also holds.
    fn keep_only_body_removals(
        &mut self,
        (node_labels, reasserted_labels): &LabelSnapshot,
    ) {
        for (key, held) in &mut self.reasserted_labels {
            *held = held
                .iter()
                .filter(|l| reasserted_labels.get(key).is_some_and(|b| b.contains(*l)))
                .cloned()
                .collect();
        }
        for (key, labels) in &mut self.node_labels {
            let Some(before) = node_labels.get(key) else {
                continue;
            };
            *labels = labels
                .iter()
                .filter(|l| before.contains(*l) || !self.removed_labels.contains(*l))
                .cloned()
                .collect();
        }
    }

    /// Whether the variable `key` still holds `label`: it is in the labels
    /// accumulated for it and no REMOVE stripped it since it was written.
    fn label_held(
        &self,
        key: VarKey,
        accumulated: &OrderSet<ArcStr>,
        label: &ArcStr,
    ) -> bool {
        accumulated.contains(label)
            && (!self.removed_labels.contains(label)
                || self
                    .reasserted_labels
                    .get(&key)
                    .is_some_and(|r| r.contains(label)))
    }

    /// `node_labels` without the labels a REMOVE stripped.
    fn held_node_labels(&self) -> HashMap<VarKey, OrderSet<ArcStr>> {
        self.node_labels
            .iter()
            .map(|(key, labels)| {
                let kept = labels
                    .iter()
                    .filter(|l| !self.removed_labels.contains(*l))
                    .cloned()
                    .collect();
                (*key, kept)
            })
            .collect()
    }

    /// A MERGE after `REMOVE n:L` matches the node as it is now: the bound
    /// pattern carries the labels accumulated for `n`, `L` among them, which
    /// would be checked against a node that no longer has it. Drop the removed
    /// labels from the bound pattern unless this clause writes them itself.
    fn drop_removed_labels(
        &self,
        bound: &mut QueryGraph<ArcStr, ArcStr, Variable>,
        raw: &QueryGraph<ArcStr, ArcStr, ArcStr>,
    ) {
        if self.removed_labels.is_empty() {
            return;
        }
        let written = Self::written_labels(raw);
        let mut kept: HashMap<VarKey, OrderSet<ArcStr>> = HashMap::new();
        let bound_nodes = bound.nodes().iter().map(AsRef::as_ref).chain(
            bound
                .relationships()
                .iter()
                .flat_map(|r| [r.from.as_ref(), r.to.as_ref()]),
        );
        for node in bound_nodes {
            let own = node.alias.alias.as_ref().and_then(|a| written.get(a));
            let labels = node
                .labels
                .iter()
                .filter(|l| {
                    !self.removed_labels.contains(*l) || own.is_some_and(|w| w.contains(*l))
                })
                .cloned()
                .collect();
            kept.insert(node.alias.key(), labels);
        }
        Self::update_graph_labels(bound, &kept, false);
    }

    /// Replace QueryNode labels in the graph with the full accumulated set.
    /// When `union` is set (OPTIONAL MATCH patterns) the accumulated labels
    /// are merged into the node's own labels instead of replacing them, so
    /// clause-local optional labels are preserved.
    fn update_graph_labels(
        graph: &mut QueryGraph<ArcStr, ArcStr, Variable>,
        node_labels: &HashMap<VarKey, OrderSet<ArcStr>>,
        union: bool,
    ) {
        let merged_labels =
            |own: &OrderSet<ArcStr>, accumulated: &OrderSet<ArcStr>| -> OrderSet<ArcStr> {
                if union {
                    let mut merged = own.clone();
                    for l in accumulated.iter() {
                        if !merged.contains(l) {
                            merged.insert(l.clone());
                        }
                    }
                    merged
                } else {
                    accumulated.clone()
                }
            };
        for node in graph.nodes_mut() {
            let key = node.alias.key();
            if let Some(labels) = node_labels.get(&key) {
                let new_labels = merged_labels(&node.labels, labels);
                if node.labels != new_labels {
                    *node = Arc::new(QueryNode::new(
                        node.alias.clone(),
                        new_labels,
                        node.attrs.clone(),
                    ));
                }
            }
        }
        for rel in graph.relationships_mut() {
            let from_key = rel.from.alias.key();
            let to_key = rel.to.alias.key();
            let from_new = node_labels
                .get(&from_key)
                .map(|l| merged_labels(&rel.from.labels, l));
            let to_new = node_labels
                .get(&to_key)
                .map(|l| merged_labels(&rel.to.labels, l));
            let from_changed = from_new.as_ref().is_some_and(|l| rel.from.labels != *l);
            let to_changed = to_new.as_ref().is_some_and(|l| rel.to.labels != *l);
            if from_changed || to_changed {
                let from = if from_changed {
                    Arc::new(QueryNode::new(
                        rel.from.alias.clone(),
                        from_new.unwrap(),
                        rel.from.attrs.clone(),
                    ))
                } else {
                    rel.from.clone()
                };
                let to = if to_changed {
                    Arc::new(QueryNode::new(
                        rel.to.alias.clone(),
                        to_new.unwrap(),
                        rel.to.attrs.clone(),
                    ))
                } else {
                    rel.to.clone()
                };
                let mut new_rel = QueryRelationship::new(
                    rel.alias.clone(),
                    rel.types.clone(),
                    rel.attrs.clone(),
                    from,
                    to,
                    rel.bidirectional,
                    rel.min_hops,
                    rel.max_hops,
                );
                new_rel.all_shortest_paths = rel.all_shortest_paths;
                *rel = Arc::new(new_rel);
            }
        }
    }

    fn current_env(&self) -> &Scope {
        self.env_stack
            .last()
            .expect("env_stack should never be empty")
    }

    fn current_env_mut(&mut self) -> &mut Scope {
        self.env_stack
            .last_mut()
            .expect("env_stack should never be empty")
    }

    fn push_scope(&mut self) {
        self.env_stack.push(Scope::default());
        self.use_parent_scope = true;
    }

    fn commit_scope(&mut self) {
        self.use_parent_scope = false;
        self.parent_to_child_scope.clear();
    }

    #[allow(clippy::too_many_lines)]
    fn bind_ir(
        &mut self,
        ir: RawQueryIR,
    ) -> Result<BoundQueryIR, String> {
        match ir {
            QueryIR::Union { branches, all } => {
                // Each UNION branch is an independent sub-query with its own
                // variable scope, so each branch is bound with a fresh Binder.
                let mut bound_branches = Vec::with_capacity(branches.len());
                let mut first_columns: Option<Vec<String>> = None;
                for branch in branches {
                    let binder = Self::default();
                    let (bound, branch_scope_vars) = binder.bind(branch)?;
                    merge_scope_vars(&mut self.retired_scope_vars, branch_scope_vars);
                    let columns = bound.return_column_names();
                    if let Some(ref expected) = first_columns {
                        if columns != *expected {
                            return Err(String::from(
                                "All sub queries in a UNION must have the same column names.",
                            ));
                        }
                    } else {
                        first_columns = Some(columns);
                    }
                    bound_branches.push(bound);
                }
                Ok(QueryIR::Union {
                    branches: bound_branches,
                    all,
                })
            }
            QueryIR::Query { clauses, write } => {
                let mut bound = Vec::with_capacity(clauses.len());
                for clause in clauses {
                    bound.push(self.bind_ir(clause)?);
                }
                Ok(QueryIR::Query {
                    clauses: bound,
                    write,
                })
            }
            QueryIR::Match {
                pattern,
                filter,
                optional,
            } => {
                // Validate allShortestPaths: both source and destination of the overall
                // allShortestPaths pattern must already be resolved. Intermediate nodes
                // (endpoints shared with other relationships in the same pattern) are OK
                // since they'll be bound by preceding CondTraverse ops.
                for rel in pattern.relationships() {
                    if rel.all_shortest_paths != AllShortestPaths::No {
                        let from_name = &rel.from.alias;
                        let to_name = &rel.to.alias;
                        // Collect aliases of nodes that appear as endpoints of other
                        // relationships in the same pattern (i.e., intermediate nodes).
                        let pattern_bound: std::collections::HashSet<_> = pattern
                            .relationships()
                            .iter()
                            .filter(|r| r.all_shortest_paths == AllShortestPaths::No)
                            .flat_map(|r| [r.from.alias.clone(), r.to.alias.clone()])
                            .collect();
                        let from_ok = self.lookup_alias(from_name).is_some()
                            || pattern_bound.contains(from_name);
                        let to_ok =
                            self.lookup_alias(to_name).is_some() || pattern_bound.contains(to_name);
                        if !from_ok || !to_ok {
                            return Err(String::from(
                                "Source and destination must already be resolved to call allShortestPaths",
                            ));
                        }
                    }
                }
                // Labels appearing in an OPTIONAL MATCH constrain the alias
                // only within the optional clause; they must not leak into
                // the global accumulation and tighten earlier mandatory scans.
                let saved_labels = optional.then(|| self.label_snapshot());
                for rel in pattern.relationships() {
                    if let Some(name) = rel.alias.name()
                        && let Some(var) = self.current_env().get(name)
                        && self.match_rel_vars.contains(&var.key())
                    {
                        return Err(format!(
                            "Cannot use the same relationship variable '{}' for multiple patterns.",
                            rel.alias
                        ));
                    }
                }
                let pattern_result = self.bind_graph(&pattern, false, true);
                if let Some(saved) = saved_labels {
                    self.restore_labels(saved);
                }
                let mut bound_pattern = pattern_result?;
                // A MATCH after `REMOVE n:L` matches the node as it is now:
                // the accumulated `L` is not a constraint it writes.
                self.drop_removed_labels(&mut bound_pattern, &pattern);
                let pattern = bound_pattern;
                for rel in pattern.relationships() {
                    if !rel.alias.is_unnamed() {
                        self.match_rel_vars.insert(rel.alias.key());
                    }
                }
                let filter = filter.map(|expr| self.bind_expr(&expr)).transpose()?;
                if let Some(ref f) = filter
                    && !Self::expr_may_return_boolean(f.root())
                {
                    return Err(String::from("Expected boolean predicate"));
                }
                Ok(QueryIR::Match {
                    pattern,
                    filter,
                    optional,
                })
            }
            QueryIR::Unwind {
                expr,
                var: var_name,
            } => {
                let expr = self.bind_expr(&expr)?;
                let var = self.define_name_in_scope(var_name, Type::Any, false)?;
                Ok(QueryIR::Unwind { expr, var })
            }
            QueryIR::Merge {
                pattern,
                on_create,
                on_match,
            } => {
                // MERGE may create new entities, so validate that inline attrs
                // don't reference entities being merged.  Entity aliases are
                // not yet in scope, so any such reference is caught here, e.g.:
                //   MERGE (a:L {v: a.v})   → "'a' not defined"
                // Also validate that already-bound variables don't get new labels
                // in MERGE.  E.g. CREATE (a:Foo) MERGE (a)-[:R]->(a:Bar)
                // is illegal because `a` is already bound as :Foo.
                for node in pattern.nodes() {
                    self.bind_expr(&node.attrs)?;
                    if let Some(existing) = self.lookup_alias(&node.alias) {
                        let key = existing.key();
                        if let Some(existing_labels) = self.node_labels.get(&key) {
                            for label in node.labels.iter() {
                                if !self.label_held(key, existing_labels, label) {
                                    return Err(format!(
                                        "Variable `{}` can't be redeclared in a MERGE clause",
                                        node.alias
                                    ));
                                }
                            }
                        }
                    }
                }
                for relationship in pattern.relationships() {
                    self.bind_expr(&relationship.attrs)?;
                    // Check that the relationship variable itself is not already bound
                    if self.lookup_alias(&relationship.alias).is_some() {
                        return Err(format!(
                            "Variable `{}` can't be redeclared in a MERGE clause",
                            relationship.alias
                        ));
                    }
                    for endpoint in [&relationship.from, &relationship.to] {
                        if let Some(existing) = self.lookup_alias(&endpoint.alias) {
                            let key = existing.key();
                            if let Some(existing_labels) = self.node_labels.get(&key) {
                                for label in endpoint.labels.iter() {
                                    if !self.label_held(key, existing_labels, label) {
                                        return Err(format!(
                                            "Variable `{}` can't be redeclared in a MERGE clause",
                                            endpoint.alias
                                        ));
                                    }
                                }
                            }
                        }
                    }
                }

                let mut bound_pattern = self.bind_graph(&pattern, false, false)?;
                self.drop_removed_labels(&mut bound_pattern, &pattern);
                let pattern = bound_pattern;
                let on_create = self.bind_set_items(on_create)?;
                let on_match = self.bind_set_items(on_match)?;
                Ok(QueryIR::Merge {
                    pattern,
                    on_create,
                    on_match,
                })
            }
            QueryIR::Create(pattern) => {
                // Labels written in CREATE are labels to create, not
                // constraints: on a bound node they must not tighten the
                // MATCH that bound it (a new node cannot be referenced by a
                // later MATCH without a WITH in between).  Nodes the CREATE
                // itself introduces keep their labels, so a following MERGE
                // can still reject new labels on them (VariableAlreadyBound).
                let bound = self.with_node_labels_rolled_back(true, |binder| {
                    binder.bind_graph_create(&pattern)
                });
                Ok(QueryIR::Create(bound?))
            }
            QueryIR::CreateIndex {
                label,
                attrs,
                index_type,
                entity_type,
                options,
            } => {
                let options = options.map(|expr| self.bind_expr(&expr)).transpose()?;
                Ok(QueryIR::CreateIndex {
                    label,
                    attrs,
                    index_type,
                    entity_type,
                    options,
                })
            }
            QueryIR::DropIndex {
                label,
                attrs,
                index_type,
                entity_type,
            } => Ok(QueryIR::DropIndex {
                label,
                attrs,
                index_type,
                entity_type,
            }),
            QueryIR::Delete { exprs, detach } => {
                let exprs = exprs
                    .iter()
                    .map(|expr| self.bind_expr(expr))
                    .collect::<Result<Vec<_>, _>>()?;
                for expr in &exprs {
                    if !Self::expr_may_return_entity(expr.root()) {
                        return Err(String::from(
                            "DELETE can only be called on nodes, paths and relationships",
                        ));
                    }
                }
                Ok(QueryIR::Delete { exprs, detach })
            }
            QueryIR::Set(items) => {
                let items = self.bind_set_items(items)?;
                // `SET n:L` after a `REMOVE n:L` gives the node `L` again.
                for item in &items {
                    if let SetItem::Label { var, labels } = item {
                        for l in labels.iter().filter(|l| self.removed_labels.contains(*l)) {
                            // Also in `node_labels` when the variable has an
                            // entry: a projection since the REMOVE no longer
                            // lists it there. No entry is made, since one
                            // holding only `L` would read as the node's
                            // complete label set.
                            if let Some(held) = self.node_labels.get_mut(&var.key()) {
                                held.insert(l.clone());
                            }
                            self.reasserted_labels
                                .entry(var.key())
                                .or_default()
                                .insert(l.clone());
                        }
                    }
                }
                Ok(QueryIR::Set(items))
            }
            QueryIR::Remove(items) => {
                let items = items
                    .iter()
                    .map(|expr| self.bind_expr(expr))
                    .collect::<Result<Vec<_>, _>>()?;
                for item in &items {
                    if let Some(labels) = removed_node_labels(item) {
                        self.record_removed_labels(labels);
                    }
                }
                Ok(QueryIR::Remove(items))
            }
            QueryIR::LoadCsv {
                file_path,
                headers,
                delimiter,
                var,
            } => {
                let file_path = self.bind_expr(&file_path)?;
                let delimiter = self.bind_expr(&delimiter)?;
                let var = self.define_name_in_scope(var, Type::Any, true)?;
                Ok(QueryIR::LoadCsv {
                    file_path,
                    headers,
                    delimiter,
                    var,
                })
            }
            QueryIR::With {
                distinct,
                all,
                exprs,
                copy_from_parent: _,
                orderby,
                skip,
                limit,
                filter,
                write,
            } => self.bind_projection(
                ProjectionKind::With,
                distinct,
                all,
                &exprs,
                &orderby,
                skip,
                limit,
                filter,
                write,
            ),
            QueryIR::Return {
                distinct,
                all,
                exprs,
                copy_from_parent: _,
                orderby,
                skip,
                limit,
                write,
            } => {
                if all
                    && !self
                        .current_env()
                        .iter()
                        .any(|(key, _)| !key.starts_with('_'))
                {
                    return Err(String::from(
                        "RETURN * is not allowed when there are no variables in scope",
                    ));
                }
                self.bind_projection(
                    ProjectionKind::Return,
                    distinct,
                    all,
                    &exprs,
                    &orderby,
                    skip,
                    limit,
                    None,
                    write,
                )
            }
            QueryIR::Call {
                func,
                args,
                yields: vars,
                yield_aliases: aliases,
                filter,
                explicit_yield: yielded,
            } => {
                let args = args
                    .iter()
                    .map(|expr| self.bind_expr(expr))
                    .collect::<Result<Vec<_>, _>>()?;

                // Validate yield field names against procedure outputs
                if yielded && let FnType::Procedure(ref fields) = func.fn_type {
                    let mut seen_projected = std::collections::HashSet::new();
                    for (i, name) in vars.iter().enumerate() {
                        // The source field name is the alias (original field) if present,
                        // otherwise the yield name itself
                        let field_name = aliases.get(i).and_then(|a| a.as_ref()).unwrap_or(name);
                        if !fields.iter().any(|f| f.as_str() == field_name.as_str()) {
                            return Err(format!(
                                "Procedure `{}` does not yield output `{}`",
                                func.name, field_name
                            ));
                        }
                        // Deduplicate on the projected/output name (the name
                        // that enters scope), not the source field. This allows
                        // `YIELD node AS x, node AS y` (different projected
                        // names) while rejecting `YIELD node, node` and
                        // `YIELD node AS x, score AS x` (duplicate projected).
                        if !seen_projected.insert(name.as_str().to_lowercase()) {
                            return Err(format!(
                                "Duplicate yield field '{}' for procedure '{}'",
                                name, func.name
                            ));
                        }
                    }

                    // The fulltext / vector scan procedures are rewritten
                    // to dedicated scan operators in the planner; the
                    // rewrite needs the entity-field slot to bind the
                    // matched node/relationship into. Reject `YIELD score`
                    // (without the entity field) up-front so the planner
                    // doesn't have to handle it.
                    let required_entity = match func.name.as_str() {
                        "db.idx.fulltext.queryNodes" | "db.idx.vector.queryNodes" => Some("node"),
                        "db.idx.fulltext.queryRelationships"
                        | "db.idx.vector.queryRelationships" => Some("relationship"),
                        _ => None,
                    };
                    if let Some(entity) = required_entity {
                        let yielded_entity = vars.iter().enumerate().any(|(i, name)| {
                            let field_name =
                                aliases.get(i).and_then(|a| a.as_ref()).unwrap_or(name);
                            field_name.as_str() == entity
                        });
                        if !yielded_entity {
                            return Err(format!(
                                "Procedure '{}' requires YIELD of '{}'",
                                func.name, entity
                            ));
                        }
                    }
                }

                let mut bound_vars = Vec::with_capacity(vars.len());
                let mut bound_aliases: Vec<Option<Variable>> = Vec::with_capacity(vars.len());
                for (i, name) in vars.into_iter().enumerate() {
                    let alias = aliases.get(i).and_then(std::clone::Clone::clone);
                    if yielded {
                        if let Some(ref original_field) = alias {
                            // YIELD field AS alias: register in scope under the alias name,
                            // but set Variable.name to the original field for procedure map lookup.
                            let var = self.define_name_in_scope(name.clone(), Type::Any, true)?;
                            let var = Variable {
                                alias: Some(Alias::Named(original_field.clone())),
                                ..var
                            };
                            // Re-insert under alias name with the updated variable
                            self.current_env_mut().insert(name.clone(), var.clone());
                            bound_vars.push(var.clone());
                            // Record alias: a Variable whose name is the alias
                            bound_aliases.push(Some(Variable {
                                alias: Some(Alias::Named(name)),
                                ..var
                            }));
                        } else {
                            bound_vars.push(self.define_name_in_scope(name, Type::Any, true)?);
                            bound_aliases.push(None);
                        }
                    } else {
                        // Create a variable with the original name (for procedure map lookup)
                        // but store it in scope under a `_`-prefixed key so RETURN * doesn't see it.
                        let var = self.fresh_var(
                            Some(Alias::Named(name.clone())),
                            Type::Any,
                            self.env_stack.len() as u32 - 1,
                        );
                        let hidden_name = ArcStr::from(format!("_hidden_{}_{name}", var.id));
                        self.current_env_mut().insert(hidden_name, var.clone());
                        bound_vars.push(var);
                        bound_aliases.push(None);
                    }
                }
                let filter = filter.map(|expr| self.bind_expr(&expr)).transpose()?;
                if let Some(ref f) = filter
                    && !Self::expr_may_return_boolean(f.root())
                {
                    return Err(String::from("Expected boolean predicate"));
                }
                Ok(QueryIR::Call {
                    func,
                    args,
                    yields: bound_vars,
                    yield_aliases: bound_aliases,
                    filter,
                    explicit_yield: yielded,
                })
            }
            QueryIR::ForEach {
                list: list_expr,
                var: var_name,
                body,
            } => {
                let bound_list = self.bind_expr(&list_expr)?;
                // Save the current env so that names defined inside the
                // FOREACH body (loop variable, CREATE'd nodes, etc.) don't
                // leak into subsequent clauses after the FOREACH.
                let saved_env = self.current_env().clone();
                let var = self.define_name_in_scope(var_name, Type::Any, true)?;
                let before_body = self.label_snapshot();
                let mut bound_body = Vec::with_capacity(body.len());
                for clause in body {
                    bound_body.push(self.bind_ir(clause)?);
                }
                self.keep_only_body_removals(&before_body);
                // Restore the outer scope, but keep every ID slot allocated
                // inside the FOREACH reserved under a unique key.  IDs are
                // handed out as `env.len()`, so dropping those entries would
                // let a later variable in this scope — including the
                // planner's own fresh variables — reuse an ID the FOREACH
                // still uses, silently aliasing two variables in the record.
                let scope_id = self.env_stack.len() as u32 - 1;
                let inner_env = std::mem::replace(self.current_env_mut(), saved_env);
                let restored: HashSet<u32> = self.current_env().values().map(|v| v.id).collect();
                for v in inner_env.into_values() {
                    if restored.contains(&v.id) {
                        continue;
                    }
                    if v.is_unnamed() {
                        // A nameless variable keeps its slot without a key a
                        // query could spell.
                        self.current_env_mut().push_unnamed(v);
                        continue;
                    }
                    let key = ArcStr::from(format!("_foreach_{}_{}", scope_id, v.id));
                    self.current_env_mut().insert(key, v);
                }
                Ok(QueryIR::ForEach {
                    list: bound_list,
                    var,
                    body: bound_body,
                })
            }
            QueryIR::CallSubquery {
                body, is_returning, ..
            } => self.bind_call_subquery(*body, is_returning),
        }
    }

    fn bind_call_subquery(
        &mut self,
        body: RawQueryIR,
        is_returning: bool,
    ) -> Result<BoundQueryIR, String> {
        // 1. Save outer scope
        let saved_env = self.current_env().clone();
        let saved_env_stack_len = self.env_stack.len();

        // 2. Bind the inner body with scope isolation (also validates import WITH)
        let mut bound_body = self.bind_call_body(body, &saved_env)?;

        // 2b. Apply node labels to the inner body NOW, before the inner
        // scopes are popped.  This prevents scope_id reuse in the outer
        // query from overwriting the inner body's label entries.
        //
        // A UNION body is the exception: each branch is bound by its own binder
        // (scope ids restart at 0) and was labelled from that binder's own
        // `node_labels` already. Applying this binder's labels on top would
        // match the branch's inner `VarKey`s against the OUTER
        // query's entries and relabel a branch node that imports nothing —
        // `MATCH (a:N) CALL { RETURN 0 AS x UNION CREATE (:New) RETURN 1 AS x }`
        // created the node as `:N`.
        if !matches!(bound_body, QueryIR::Union { .. }) {
            self.update_all_node_labels(&mut bound_body);
        }

        // 2c. Remove inner-scope entries from node_labels so that a later
        // scope with one of these ids (one the outer query's later WITH or
        // RETURN opens, or a later CALL body) doesn't inherit stale labels
        // from this body.
        let inner_scope_ids: Vec<u32> =
            (saved_env_stack_len as u32..self.env_stack.len() as u32).collect();
        self.node_labels
            .retain(|key, _| !inner_scope_ids.contains(&key.scope_id));
        // Likewise the relationships the body's MATCH clauses bound: a later
        // scope with the same id must not see them as already matched.
        self.match_rel_vars
            .retain(|key| !inner_scope_ids.contains(&key.scope_id));
        // And the body's variable-length relationships: a named path that
        // later gets the same `VarKey` must still reject `p.prop`.
        self.varlen_rel_var_ids
            .retain(|key| !inner_scope_ids.contains(&key.scope_id));

        // 3. Capture subquery output, restore outer scope
        let subquery_env = self.current_env().clone();
        let mut inner_scopes = vec![vec![]; saved_env_stack_len];
        inner_scopes.extend(
            self.env_stack
                .drain(saved_env_stack_len..)
                .map(|env| sorted_scope_vars(&env)),
        );
        merge_scope_vars(&mut self.retired_scope_vars, inner_scopes);
        *self.current_env_mut() = saved_env;

        // 4. If returning, check for variable shadowing, allocate outer IDs,
        //    and build inner→outer remapping for the Planner.
        let mut remap = Vec::new();
        if is_returning {
            for name in subquery_env.keys() {
                // Filter out internal slot reservations
                if name.starts_with("_slot_")
                    || name.starts_with("__agg_placeholder_")
                    || name.starts_with("_quant_")
                    || name.starts_with("_lc_")
                    || name.starts_with("_reduce_")
                {
                    continue;
                }
                if self.current_env().contains_key(name) {
                    return Err(format!("Variable `{name}` already declared in outer scope"));
                }
            }
            for (name, inner_var) in subquery_env.iter() {
                // Skip internal slot reservations
                if name.starts_with("_slot_")
                    || name.starts_with("__agg_placeholder_")
                    || name.starts_with("_quant_")
                    || name.starts_with("_lc_")
                    || name.starts_with("_reduce_")
                {
                    continue;
                }
                // Allocate a fresh outer-scope ID for this returned variable
                let outer_var = self.project_name(name, inner_var.ty.clone());
                remap.push((inner_var.clone(), outer_var));
            }
        }

        Ok(QueryIR::CallSubquery {
            body: Box::new(bound_body),
            is_returning,
            remap,
        })
    }

    /// Bind the inner body of a CALL subquery with scope isolation.
    /// For Query bodies: set env to imported vars, bind normally.
    /// For Union bodies: create binders initialized with imported vars for each branch.
    ///
    /// # The body's entry projection
    ///
    /// Every body gets one, even a body that imports nothing, because it is
    /// the record boundary between the outer scope and the body — not merely
    /// the carrier for imported values.
    ///
    /// The body is bound in its own scope, so its variables are numbered from
    /// 0; a runtime row is a dense array indexed by `Variable.id` alone, with
    /// `scope_id` never reaching the row. The enclosing `Apply` feeds the
    /// outer row into the body through an `Argument` leaf, so without a
    /// boundary the body's variables are written over the outer bindings
    /// occupying those same slots — a body predicate is then tested against an
    /// outer value, and a body scan endpoint looks already bound.
    ///
    /// `Project` is that boundary: `ProjectOp` builds a fresh batch holding
    /// only what it projects and drops its input, so nothing below it reaches
    /// the body. An empty projection still carries row count and `origin_row`,
    /// which is all a body importing nothing needs from the outer stream.
    ///
    /// This mirrors the C engine, where an `Argument` is planted only beneath
    /// a childless `Project` (`_find_feeding_points`), so the outer record
    /// likewise only ever enters a body through a projection that rebuilds it.
    /// C can also omit the `Argument` entirely for a non-importing body, since
    /// its `Apply` is row-at-a-time and re-runs the body per outer record;
    /// Rust's `Apply` is batched and needs the `Argument` to carry cardinality
    /// and `origin_row` correlation, so it takes the projection route for
    /// every body.
    fn bind_call_body(
        &mut self,
        body: RawQueryIR,
        outer_env: &Scope,
    ) -> Result<BoundQueryIR, String> {
        match body {
            QueryIR::Query { clauses, write } => {
                let has_import = matches!(clauses.first(), Some(QueryIR::With { .. }));

                // Validate and extract imports
                let imported = if has_import {
                    self.validate_import_with(clauses.first().unwrap(), outer_env)?
                } else {
                    HashMap::new()
                };

                let skip_count = usize::from(has_import);
                let mut bound = Vec::with_capacity(clauses.len());

                // Create a new scope for the CALL body (NOT via push_scope —
                // the CALL body is isolated, not a child scope)
                self.env_stack.push(Scope::default());

                // Allocate fresh inner IDs for imported variables and build
                // projection pairs that map outer → inner. Emitted even when
                // nothing is imported: this clause is the body's entry
                // projection, and the body needs it as a record boundary
                // whether or not it carries a value across. See
                // `bind_call_body`'s note on why.
                let projections = self.build_import_projections(&imported);

                bound.push(QueryIR::With {
                    distinct: false,
                    all: false,
                    exprs: projections,
                    copy_from_parent: vec![],
                    orderby: vec![],
                    skip: None,
                    limit: None,
                    filter: None,
                    write: false,
                });

                // Bind remaining clauses (skip raw import WITH)
                for clause in clauses.into_iter().skip(skip_count) {
                    bound.push(self.bind_ir(clause)?);
                }
                Ok(QueryIR::Query {
                    clauses: bound,
                    write,
                })
            }
            QueryIR::Union { branches, all } => {
                // For UNION in CALL subquery, each branch is an independent query
                // that may have its own import WITH. Create binders with imported env.
                let mut bound_branches = Vec::with_capacity(branches.len());
                let mut first_columns: Option<Vec<String>> = None;
                let mut last_binder_env: Option<Scope> = None;
                for branch in branches {
                    let (has_import, imported) = match &branch {
                        QueryIR::Query { clauses, .. } => {
                            if let Some(first) = clauses.first() {
                                if matches!(first, QueryIR::With { .. }) {
                                    (true, self.validate_import_with(first, outer_env)?)
                                } else {
                                    (false, HashMap::new())
                                }
                            } else {
                                (false, HashMap::new())
                            }
                        }
                        _ => (false, HashMap::new()),
                    };
                    // The branch's scopes must not share ids with the live
                    // outer ones: a branch variable would read the outer
                    // variable's record slot. Start them where a plain CALL
                    // body starts, above the outer scopes, which stay empty
                    // placeholders here.
                    let mut binder = Self {
                        env_stack: vec![Scope::default(); self.env_stack.len() + 1],
                        use_parent_scope: false,
                        parent_to_child_scope: HashMap::new(),
                        copy_from_parent: HashMap::new(),
                        node_labels: HashMap::new(),
                        removed_labels: OrderSet::default(),
                        reasserted_labels: HashMap::new(),
                        varlen_rel_var_ids: std::collections::HashSet::new(),
                        match_rel_vars: std::collections::HashSet::new(),
                        retired_scope_vars: vec![],
                    };

                    // Build bound clauses: explicit import WITH + remaining
                    let mut bound = if let QueryIR::Query { clauses, write } = branch {
                        let skip_count = usize::from(has_import);
                        let mut bound_clauses = Vec::with_capacity(clauses.len());

                        // Entry projection for this branch, emitted even when
                        // the branch imports nothing (see `bind_call_body`).
                        let projections = binder.build_import_projections(&imported);
                        bound_clauses.push(QueryIR::With {
                            distinct: false,
                            all: false,
                            exprs: projections,
                            copy_from_parent: vec![],
                            orderby: vec![],
                            skip: None,
                            limit: None,
                            filter: None,
                            write: false,
                        });

                        for clause in clauses.into_iter().skip(skip_count) {
                            bound_clauses.push(binder.bind_ir(clause)?);
                        }
                        QueryIR::Query {
                            clauses: bound_clauses,
                            write,
                        }
                    } else {
                        binder.bind_ir(branch)?
                    };

                    // Post-process this branch's IR with its own accumulated labels
                    binder.update_all_node_labels(&mut bound);
                    let columns = bound.return_column_names();
                    if let Some(ref expected) = first_columns {
                        if columns != *expected {
                            return Err(String::from(
                                "All sub queries in a UNION must have the same column names.",
                            ));
                        }
                    } else {
                        first_columns = Some(columns);
                    }
                    let mut branch_scope_vars = binder.scope_vars();
                    merge_scope_vars(&mut branch_scope_vars, binder.retired_scope_vars.clone());
                    merge_scope_vars(&mut self.retired_scope_vars, branch_scope_vars);
                    // A label a branch removed is gone for the clauses after the
                    // whole UNION, whichever branch ran.
                    self.record_removed_labels(binder.removed_labels.iter().cloned().collect());
                    // Capture the binder's final env (RETURN-projected vars)
                    last_binder_env = Some(binder.current_env().clone());
                    bound_branches.push(bound);
                }
                // Set current env to the returned columns from the last branch
                if let Some(env) = last_binder_env {
                    *self.current_env_mut() = env;
                } else {
                    *self.current_env_mut() = Scope::default();
                }
                Ok(QueryIR::Union {
                    branches: bound_branches,
                    all,
                })
            }
            other => {
                *self.current_env_mut() = Scope::default();
                self.bind_ir(other)
            }
        }
    }

    /// Give the projected variable `to` the labels `from` still holds: the
    /// accumulated ones minus any a REMOVE stripped.
    fn carry_node_labels(
        &mut self,
        from: &Variable,
        to: &Variable,
    ) {
        let Some(labels) = self.node_labels.get(&from.key()) else {
            return;
        };
        let reasserted = self.reasserted_labels.get(&from.key());
        let held: OrderSet<ArcStr> = labels
            .iter()
            .filter(|l| {
                !self.removed_labels.contains(*l) || reasserted.is_some_and(|r| r.contains(*l))
            })
            .cloned()
            .collect();
        if let Some(reasserted) = reasserted {
            let carried: OrderSet<ArcStr> = reasserted
                .iter()
                .filter(|l| held.contains(*l))
                .cloned()
                .collect();
            self.reasserted_labels.insert(to.key(), carried);
        }
        self.node_labels.insert(to.key(), held);
    }

    /// Build projection pairs that map outer variables to fresh inner variables.
    /// For each imported variable, allocates a fresh inner ID via `project_name`
    /// and creates `(inner_var, ExprIR::Variable(outer_var))` pairs.
    /// Also carries forward `node_labels` for Node-typed imports.
    fn build_import_projections(
        &mut self,
        imported: &HashMap<ArcStr, Variable>,
    ) -> Vec<(Variable, QueryExpr<Variable>)> {
        let mut projections = Vec::with_capacity(imported.len());
        for (name, outer_var) in imported {
            let inner_var = self.project_name(name, outer_var.ty.clone());
            // Carry forward node_labels for Node-typed imports
            if outer_var.ty == Type::Node {
                self.carry_node_labels(outer_var, &inner_var);
            }
            let outer_expr = Arc::new(DynTree::new(ExprIR::Variable(outer_var.clone())));
            projections.push((inner_var, outer_expr));
        }
        projections.sort_by(|(a, _), (b, _)| a.name().cmp(&b.name()));
        projections
    }

    fn validate_import_with(
        &self,
        with: &RawQueryIR,
        outer_env: &Scope,
    ) -> Result<HashMap<ArcStr, Variable>, String> {
        let import_error =
            "WITH imports in CALL {} must consist of only simple references to outside variables";
        if let QueryIR::With {
            distinct,
            all,
            exprs,
            orderby,
            skip,
            limit,
            filter,
            ..
        } = with
        {
            // No ORDER BY, SKIP, LIMIT, WHERE, DISTINCT allowed on import WITH
            if *distinct
                || !orderby.is_empty()
                || skip.is_some()
                || limit.is_some()
                || filter.is_some()
            {
                return Err(import_error.to_string());
            }
            if *all {
                // WITH * — import all outer variables
                return Ok(outer_env.named.clone());
            }
            let mut imported = HashMap::new();
            for (alias, expr) in exprs {
                // Must be a simple variable reference where alias == variable name
                let root = expr.root();
                if let ExprIR::Variable(var_name) = root.data() {
                    if root.num_children() == 0 && var_name == alias {
                        if let Some(var) = outer_env.get(var_name) {
                            imported.insert(alias.clone(), var.clone());
                        } else {
                            return Err(format!("'{var_name}' not defined"));
                        }
                    } else {
                        return Err(import_error.to_string());
                    }
                } else {
                    return Err(import_error.to_string());
                }
            }
            Ok(imported)
        } else {
            Ok(HashMap::new())
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn bind_projection(
        &mut self,
        kind: ProjectionKind,
        distinct: bool,
        all: bool,
        exprs: &[(ArcStr, QueryExpr<ArcStr>)],
        orderby: &[(QueryExpr<ArcStr>, bool)],
        skip: Option<QueryExpr<ArcStr>>,
        limit: Option<QueryExpr<ArcStr>>,
        filter: Option<QueryExpr<ArcStr>>,
        write: bool,
    ) -> Result<QueryIR<Variable>, String> {
        let bound_exprs = exprs
            .iter()
            .map(|(name, expr)| {
                let bound = self.bind_expr(expr)?;
                Self::validate_boolean_operands(&bound)?;
                Ok((name.clone(), bound))
            })
            .collect::<Result<Vec<_>, String>>()?;

        let mut projected = Vec::with_capacity(bound_exprs.len());

        // If `all` is true, project all named (non-anonymous) variables from the current env
        if all {
            // Collect the names of explicitly provided projections so we can
            // skip duplicates when expanding *.
            let explicit_names: HashSet<ArcStr> =
                bound_exprs.iter().map(|(name, _)| name.clone()).collect();

            let env_copy = self
                .current_env()
                .iter()
                .map(|(a, b)| (a.clone(), b.clone()))
                .collect::<Vec<_>>(); // Clone to avoid borrowing issues
            self.push_scope();
            for (name, var) in env_copy {
                // Skip internal variables. Unnamed pattern entities are not in
                // `env_copy`: it only has the names in scope.
                if name.starts_with('_') {
                    continue;
                }
                // Skip variables that are explicitly listed after *
                if explicit_names.contains(&name) {
                    continue;
                }
                let bound_var = self.project_name(&name, var.ty.clone());
                // Carry forward labels for projected node variables.
                if var.ty == Type::Node {
                    self.carry_node_labels(&var, &bound_var);
                }
                let expr = Arc::new(DynTree::new(ExprIR::Variable(var)));
                projected.push((bound_var, expr));
            }
            projected.sort_by(|(name_a, _), (name_b, _)| name_a.name().cmp(&name_b.name()));

            // Now add the explicit projections after the star-expanded ones
            let mut seen_aliases: HashSet<ArcStr> = projected
                .iter()
                .filter_map(|(v, _)| v.name().cloned())
                .collect();
            for (name, expr) in bound_exprs {
                if !seen_aliases.insert(name.clone()) {
                    return Err(String::from(
                        "Error: Multiple result columns with the same name are not supported.",
                    ));
                }
                let bound_var = self.project_name(&name, Type::Any);
                if let ExprIR::Variable(var_name) = expr.root().data() {
                    self.parent_to_child_scope
                        .insert(var_name.name().unwrap().clone(), bound_var.clone());
                    // Carry forward node_labels for projected node variables.
                    if var_name.ty == Type::Node {
                        self.carry_node_labels(var_name, &bound_var);
                    }
                }
                projected.push((bound_var, expr));
            }
        } else {
            // Project explicitly listed expressions
            self.push_scope();
            let mut seen_aliases = HashSet::new();
            for (name, expr) in bound_exprs {
                if !seen_aliases.insert(name.clone()) {
                    return Err(String::from(
                        "Error: Multiple result columns with the same name are not supported.",
                    ));
                }
                let bound_var = self.project_name(&name, Type::Any);
                if let ExprIR::Variable(var_name) = expr.root().data() {
                    self.parent_to_child_scope
                        .insert(var_name.name().unwrap().clone(), bound_var.clone());
                    // Carry forward node_labels for projected node variables.
                    if var_name.ty == Type::Node {
                        self.carry_node_labels(var_name, &bound_var);
                    }
                }
                projected.push((bound_var, expr));
            }
        }

        // Collect variable names used in non-aggregation (group-by) projected
        // expressions.  These variables are allowed in ORDER BY even in an
        // aggregation scope because they form the grouping keys.
        let groupby_var_names: HashSet<ArcStr> = projected
            .iter()
            .filter(|(_, e)| !e.is_aggregation())
            .flat_map(|(_, e)| {
                e.root()
                    .indices::<Dfs>()
                    .filter_map(|idx| {
                        if let ExprIR::Variable(v) = e.node(idx).data() {
                            v.name().cloned()
                        } else {
                            None
                        }
                    })
                    .collect::<Vec<_>>()
            })
            .collect();

        // When an ORDER BY expression (or a sub-expression within it) is an
        // aggregation that matches a projected aggregation, rewrite it to
        // reference the projected alias before binding.
        // E.g. RETURN count(x) AS cnt ORDER BY count(x)  →  ORDER BY cnt
        // E.g. RETURN avg(x.age) AS a ORDER BY $p + avg(x.age) - 1000
        //   →  ORDER BY $p + a - 1000
        let orderby: Vec<_> = orderby
            .iter()
            .map(|(expr, desc)| {
                if expr.is_aggregation() {
                    let replaced = replace_agg_subtrees(&expr.root(), exprs);
                    (Arc::new(replaced), *desc)
                } else {
                    (expr.clone(), *desc)
                }
            })
            .collect();

        let orderby = orderby
            .iter()
            .map(|(expr, desc)| Ok((self.bind_expr(expr)?, *desc)))
            .collect::<Result<Vec<_>, String>>()?;

        // Reject aggregation functions inside ORDER BY expressions
        // that don't match any projected aggregation.
        for (expr, _) in &orderby {
            if expr.is_aggregation() {
                return Err(String::from("failed to map aggregation expression"));
            }
        }

        // When the projection contains aggregation(s), ORDER BY must not
        // reference variables that were not explicitly projected.
        // e.g. WITH count(X) AS cnt ORDER BY X  — X is not projected
        // But ORDER BY t.v is fine when RETURN t.v, count(t.v) — t is
        // used in the group-by key expression t.v.
        let has_aggregation = projected.iter().any(|(_, e)| e.is_aggregation());
        if has_aggregation {
            let has_disallowed = self
                .copy_from_parent
                .keys()
                .any(|k| !groupby_var_names.contains(k));
            if has_disallowed {
                return Err(String::from(
                    "ORDER BY cannot reference variables not projected",
                ));
            }
        }

        // Save env keys before binding filter/orderby/skip/limit so we can
        // remove variables that were only added by those clauses.
        let env_keys_before_filter: HashSet<ArcStr> = self.current_env().keys().cloned().collect();

        let skip = skip.map(|expr| self.bind_expr(&expr)).transpose()?;
        let limit = limit.map(|expr| self.bind_expr(&expr)).transpose()?;
        let filter = filter.map(|expr| self.bind_expr(&expr)).transpose()?;
        if let Some(ref f) = filter
            && !Self::expr_may_return_boolean(f.root())
        {
            return Err(String::from("Expected boolean predicate"));
        }

        // Remove from current env any variables added only by filter/orderby/skip/limit.
        // These should be available for the WHERE evaluation at runtime (kept in
        // copy_from_parent) but not visible to subsequent clauses (RETURN *).
        let filter_only_keys: Vec<ArcStr> = self
            .copy_from_parent
            .keys()
            .filter(|name| !env_keys_before_filter.contains(*name))
            .cloned()
            .collect();
        for key in &filter_only_keys {
            self.current_env_mut().remove(key);
        }

        let copy_from_parent = self
            .copy_from_parent
            .values()
            .cloned()
            .collect::<Vec<(Variable, Variable)>>();
        self.copy_from_parent.clear();
        self.commit_scope();

        Ok(match kind {
            ProjectionKind::With => QueryIR::With {
                distinct,
                all,
                exprs: projected,
                copy_from_parent,
                orderby,
                skip,
                limit,
                filter,
                write,
            },
            ProjectionKind::Return => QueryIR::Return {
                distinct,
                all,
                exprs: projected,
                copy_from_parent,
                orderby,
                skip,
                limit,
                write,
            },
        })
    }

    /// Binds a parsed graph pattern — resolving string variable names to
    /// numeric `Variable` IDs and checking that every referenced name is in
    /// scope.
    ///
    /// The function first defines every named relationship alias, then walks
    /// the nodes and the relationships.  For each entity it:
    ///   1. Defines the alias in the current scope via `define_name_in_scope`.
    ///   2. Binds the inline property expression (`attrs`).
    ///
    /// Because the alias is defined *before* its attrs are bound,
    /// self-referential inline properties resolve correctly in MATCH:
    ///
    /// ```cypher
    /// MATCH (a {age: a.age}) RETURN a.age   -- existential filter
    /// ```
    ///
    /// For CREATE / MERGE the callers perform their own pre-validation
    /// (see `bind_graph_create` and the Merge handler) *before* calling
    /// this function, so cross-entity and self-referential accesses are
    /// caught with the appropriate error messages before we get here.
    ///
    /// `is_create` controls `allow_reuse` when defining aliases:
    ///   - `false` (MATCH / MERGE) — an alias may shadow an outer-scope
    ///     definition (e.g. `MATCH (n) MATCH (n)` re-uses `n`).
    ///   - `true`  — redeclaration is an error.
    ///
    /// `merged_occurrences` says the parser folded every occurrence of a
    /// repeated node alias into its `nodes()` entry (MATCH and pattern
    /// predicates, see `Parser::add_pattern_node`). Then that entry's attrs
    /// are every predicate on the node, and a relationship endpoint that
    /// repeats the alias with attrs of its own shares that map instead of
    /// carrying only its own entries: the planner lowers only the endpoints'
    /// maps for a node that has relationships, so an entry written on another
    /// occurrence would otherwise never be checked. CREATE, MERGE and pattern
    /// comprehensions keep the first occurrence only, so their endpoints keep
    /// their own maps.
    fn bind_graph(
        &mut self,
        graph: &QueryGraph<ArcStr, ArcStr, ArcStr>,
        is_create: bool,
        merged_occurrences: bool,
    ) -> Result<QueryGraph<ArcStr, ArcStr, Variable>, String> {
        let mut bound: QueryGraph<ArcStr, ArcStr, Variable> = QueryGraph::default();

        // Pre-register path variables in scope so they can be resolved
        // when binding node/relationship inline properties below.
        let mut named_path_names: std::collections::HashSet<Alias> =
            std::collections::HashSet::new();
        for raw_path in graph.paths() {
            self.define_alias_in_scope(&raw_path.var, Type::Path, true)?;
            named_path_names.insert(raw_path.var.clone());
        }

        // Define the named relationship aliases before binding any node attrs.
        // The parts of one MATCH clause are one pattern, so in
        // `MATCH (a)-[r]->(b), (c {v: id(r)})` the node `c` is bound here
        // together with `r`, and must see it as it sees `a`. The planner
        // checks such attrs once every variable they read is bound. Nodes
        // are still defined one by one, so a node's attrs cannot read a node
        // that only appears later in the pattern.
        for relationship in graph.relationships() {
            if relationship.alias.name().is_some() {
                let ty = if relationship.min_hops.is_some() {
                    Type::Path
                } else {
                    Type::Relationship
                };
                self.define_alias_in_scope(&relationship.alias, ty, !is_create)?;
            }
        }

        // Bind all nodes in the graph, merging duplicates by alias.
        // Note: node aliases are defined BEFORE binding their attrs so that
        // self-referential inline properties resolve correctly, e.g.:
        //   MATCH (a {age: a.age}) RETURN a.age
        // Here a.age acts as an existential filter — matching nodes that have
        // the "age" property.  The alias "a" must be in scope when we bind
        // the attrs expression {age: a.age}.
        for node in graph.nodes() {
            let alias = self.define_alias_in_scope(&node.alias, Type::Node, !is_create)?;
            let attrs = self.bind_expr(&node.attrs)?;

            // Accumulate labels across MATCH clauses for this node variable.
            let labels = self.node_labels.entry(alias.key()).or_default();
            labels.extend(node.labels.iter().cloned());
            let all_labels = labels.clone();

            let bound_node = Arc::new(QueryNode::new(alias, all_labels, attrs));
            bound.add_node(bound_node);
        }

        // Bind relationships, binding any referenced nodes that weren't in the graph
        for relationship in graph.relationships() {
            if relationship.min_hops.is_some() && named_path_names.contains(&relationship.alias) {
                return Err(format!(
                    "The alias '{}' was specified for both a node and a relationship.",
                    relationship.alias
                ));
            }
            let alias = self.define_alias_in_scope(
                &relationship.alias,
                if relationship.min_hops.is_some() {
                    Type::Path
                } else {
                    Type::Relationship
                },
                !is_create,
            )?;
            if relationship.min_hops.is_some() {
                self.varlen_rel_var_ids.insert(alias.key());
            }
            let attrs = self.bind_expr(&relationship.attrs)?;

            // Resolve 'from' node by alias, binding if missing and merging labels if present
            let from_bound = if let Some(bound_node) = bound
                .nodes()
                .iter()
                .find(|n| denotes(&n.alias, &relationship.from.alias))
            {
                // Node already bound.  If the relationship endpoint carries
                // additional inline attrs or labels (e.g. reversed pattern
                // `(c:country)<-[:visited]-(f:person)` where `f` was already
                // bound by an earlier hop), create an enriched clone for the
                // relationship's from/to field so the planner can emit filters.
                let has_extra_labels = relationship
                    .from
                    .labels
                    .iter()
                    .any(|l| !bound_node.labels.contains(l));
                let has_extra_attrs = relationship.from.attrs.root().num_children() > 0;
                if has_extra_labels || has_extra_attrs {
                    let from_attrs = if merged_occurrences {
                        bound_node.attrs.clone()
                    } else {
                        self.bind_expr(&relationship.from.attrs)?
                    };
                    let mut merged_labels = bound_node.labels.clone();
                    for l in relationship.from.labels.iter() {
                        if !merged_labels.contains(l) {
                            merged_labels.insert(l.clone());
                        }
                    }
                    // Record the endpoint's labels as part of the alias'
                    // accumulated set, otherwise `update_graph_labels` would
                    // later overwrite this enriched endpoint with the stale
                    // accumulation and drop the extra labels.
                    self.node_labels
                        .entry(bound_node.alias.key())
                        .or_default()
                        .extend(merged_labels.iter().cloned());
                    Arc::new(QueryNode::new(
                        bound_node.alias.clone(),
                        merged_labels,
                        from_attrs,
                    ))
                } else {
                    bound_node.clone()
                }
            } else {
                let from_alias =
                    self.define_alias_in_scope(&relationship.from.alias, Type::Node, !is_create)?;
                let from_attrs = self.bind_expr(&relationship.from.attrs)?;
                let labels = self.node_labels.entry(from_alias.key()).or_default();
                labels.extend(relationship.from.labels.iter().cloned());
                let all_labels = labels.clone();
                let bound_node = Arc::new(QueryNode::new(from_alias, all_labels, from_attrs));
                bound.add_node(bound_node.clone());
                bound_node
            };

            // Resolve 'to' node by alias, binding if missing and merging labels if present
            let to_bound = if let Some(bound_node) = bound
                .nodes()
                .iter()
                .find(|n| denotes(&n.alias, &relationship.to.alias))
            {
                let has_extra_labels = relationship
                    .to
                    .labels
                    .iter()
                    .any(|l| !bound_node.labels.contains(l));
                let has_extra_attrs = relationship.to.attrs.root().num_children() > 0;
                if has_extra_labels || has_extra_attrs {
                    let to_attrs = if merged_occurrences {
                        bound_node.attrs.clone()
                    } else {
                        self.bind_expr(&relationship.to.attrs)?
                    };
                    let mut merged_labels = bound_node.labels.clone();
                    for l in relationship.to.labels.iter() {
                        if !merged_labels.contains(l) {
                            merged_labels.insert(l.clone());
                        }
                    }
                    // See the 'from' endpoint above: keep the accumulated set
                    // in sync so the labels survive `update_graph_labels`.
                    self.node_labels
                        .entry(bound_node.alias.key())
                        .or_default()
                        .extend(merged_labels.iter().cloned());
                    Arc::new(QueryNode::new(
                        bound_node.alias.clone(),
                        merged_labels,
                        to_attrs,
                    ))
                } else {
                    bound_node.clone()
                }
            } else {
                let to_alias =
                    self.define_alias_in_scope(&relationship.to.alias, Type::Node, !is_create)?;
                let to_attrs = self.bind_expr(&relationship.to.attrs)?;
                let labels = self.node_labels.entry(to_alias.key()).or_default();
                labels.extend(relationship.to.labels.iter().cloned());
                let all_labels = labels.clone();
                let bound_node = Arc::new(QueryNode::new(to_alias, all_labels, to_attrs));
                bound.add_node(bound_node.clone());
                bound_node
            };

            // Add to bound graph if not already there
            // Nodes already added via alias_to_bound; no duplicate insert needed

            let mut new_rel = QueryRelationship::new(
                alias,
                relationship.types.clone(),
                attrs,
                from_bound,
                to_bound,
                relationship.bidirectional,
                relationship.min_hops,
                relationship.max_hops,
            );
            new_rel.all_shortest_paths = relationship.all_shortest_paths;
            let rel = Arc::new(new_rel);
            bound.add_relationship(rel);
        }

        // Bind paths - path vars reference entities by name.
        // Stub paths (empty vars) come from pattern comprehension: derive
        // the ordered element list from the bound relationships.
        for raw_path in graph.paths() {
            let alias = self.define_alias_in_scope(&raw_path.var, Type::Path, true)?;

            let vars = if raw_path.vars.is_empty() {
                // Pattern comprehension stub: derive from bound relationships
                let mut v = Vec::new();
                if let Some(first_rel) = bound.relationships().first() {
                    v.push(first_rel.from.alias.clone());
                    for rel in bound.relationships() {
                        v.push(rel.alias.clone());
                        v.push(rel.to.alias.clone());
                    }
                }
                v
            } else {
                // Regular MATCH path: resolve by name
                let mut v = Vec::with_capacity(raw_path.vars.len());
                for name in &raw_path.vars {
                    if let Some(var) = self.lookup_alias(name) {
                        v.push(var.clone());
                    } else {
                        v.push(self.resolve_alias(name)?);
                    }
                }
                v
            };
            bound.add_path(Arc::new(QueryPath::new(alias, vars)));
        }

        self.note_reasserted_labels(&bound, graph);
        Ok(bound)
    }

    /// After a `REMOVE n:L`, a clause that writes or matches `L` on a variable
    /// gives that variable `L` again: record it so a projection keeps it.
    fn note_reasserted_labels(
        &mut self,
        bound: &QueryGraph<ArcStr, ArcStr, Variable>,
        raw: &QueryGraph<ArcStr, ArcStr, ArcStr>,
    ) {
        if self.removed_labels.is_empty() {
            return;
        }
        let written = Self::written_labels(raw);
        let bound_nodes = bound.nodes().iter().map(AsRef::as_ref).chain(
            bound
                .relationships()
                .iter()
                .flat_map(|r| [r.from.as_ref(), r.to.as_ref()]),
        );
        for node in bound_nodes {
            let Some(own) = node.alias.alias.as_ref().and_then(|a| written.get(a)) else {
                continue;
            };
            for l in own.iter().filter(|l| self.removed_labels.contains(*l)) {
                self.reasserted_labels
                    .entry(node.alias.key())
                    .or_default()
                    .insert(l.clone());
            }
        }
    }

    /// The labels a raw pattern writes on each alias.
    fn written_labels(
        raw: &QueryGraph<ArcStr, ArcStr, ArcStr>
    ) -> HashMap<Alias, OrderSet<ArcStr>> {
        let mut written: HashMap<Alias, OrderSet<ArcStr>> = HashMap::new();
        let raw_nodes = raw.nodes().iter().map(|n| (&n.alias, &n.labels)).chain(
            raw.relationships()
                .iter()
                .flat_map(|r| [(&r.from.alias, &r.from.labels), (&r.to.alias, &r.to.labels)]),
        );
        for (alias, labels) in raw_nodes {
            written
                .entry(alias.clone())
                .or_default()
                .extend(labels.iter().cloned());
        }
        written
    }

    /// Runs `bind`, then puts `node_labels` back as it was before the call, so
    /// the labels it wrote constrain only what it bound and not the MATCH that
    /// bound a shared node. With `keep_new`, entries `bind` introduced for
    /// nodes it declared itself are kept; entries for a node already in scope
    /// (bound by a MATCH or OPTIONAL MATCH, even one with no entry) and
    /// entries that already existed are always restored.
    fn with_node_labels_rolled_back<T>(
        &mut self,
        keep_new: bool,
        bind: impl FnOnce(&mut Self) -> T,
    ) -> T {
        let (mut saved, mut saved_reasserted) = self.label_snapshot();
        let in_scope: HashSet<VarKey> = self.current_env().values().map(Variable::key).collect();
        let result = bind(self);
        if keep_new {
            for (key, labels) in self.node_labels.drain() {
                if !in_scope.contains(&key) {
                    saved.entry(key).or_insert(labels);
                }
            }
            for (key, labels) in self.reasserted_labels.drain() {
                if !in_scope.contains(&key) {
                    saved_reasserted.entry(key).or_insert(labels);
                }
            }
        }
        self.restore_labels((saved, saved_reasserted));
        result
    }

    /// The label facts a clause-local binding must not leave behind.
    fn label_snapshot(&self) -> LabelSnapshot {
        (self.node_labels.clone(), self.reasserted_labels.clone())
    }

    fn restore_labels(
        &mut self,
        (node_labels, reasserted_labels): LabelSnapshot,
    ) {
        self.node_labels = node_labels;
        self.reasserted_labels = reasserted_labels;
    }

    fn bind_graph_create(
        &mut self,
        pattern: &QueryGraph<ArcStr, ArcStr, ArcStr>,
    ) -> Result<QueryGraph<ArcStr, ArcStr, Variable>, String> {
        // For CREATE clause validation: we need to detect when a variable is declared
        // multiple times OR when it shadows a previous declaration.
        //
        // Key insight: The parser includes ALL nodes in pattern.nodes(), including those
        // that only appear as endpoints of relationships. We need to distinguish:
        // - Bare node patterns: (a) - should be validated for redeclaration
        // - Endpoint-only nodes: x in (x)-[:R]->(y) - should NOT be validated (it's a reference)
        //
        // Strategy: A node should only be validated if it's NOT an endpoint of any relationship.
        // If a node ONLY appears as relationship endpoints, it's being referenced, not declared.

        // Collect all node aliases that are endpoints of relationships
        let mut endpoint_aliases = HashSet::new();
        for rel in pattern.relationships() {
            endpoint_aliases.insert(rel.from.alias.clone());
            endpoint_aliases.insert(rel.to.alias.clone());
        }

        // Track which names we've already processed in this CREATE clause
        let mut defined_in_create = HashSet::new();

        // Validate nodes - only check nodes that are NOT purely endpoints of relationships
        for node in pattern.nodes() {
            if node.alias.name().is_none() {
                continue; // Skip unnamed nodes
            }

            // If this node is ONLY an endpoint (not a bare pattern), skip validation
            // A node is "only an endpoint" if:
            // 1. It has no labels and no properties (standard bare node)
            // 2. It appears in endpoint_aliases
            // Actually, we should check: is there a bare pattern for this node?
            // The parser adds nodes when they're first encountered, either as:
            // - Bare pattern: (a)
            // - Relationship endpoint: (a) in (a)-[:R]->()
            //
            // We can't distinguish these just from the node. But we can use the fact that
            // if a node appears in a relationship, the relationship reference is likely
            // what added it, not a bare pattern.
            //
            // Actually, let me reconsider: the parser is called with the pattern as it appears
            // in the CREATE clause. If the user wrote (x)-[:R]->(y), then x and y in endpoints
            // are the FIRST and ONLY occurrence of x and y in the parsed pattern.
            // They should NOT be validated against env because they're references to matched vars.
            //
            // So the rule is: if a node is an endpoint of ANY relationship, treat it as a reference
            // and don't validate it against env.
            if endpoint_aliases.contains(&node.alias) {
                // This node is an endpoint - it's a reference, not a new declaration
                defined_in_create.insert(node.alias.clone());
                continue;
            }

            // This is a bare node pattern (not an endpoint)
            // Check if this is the first occurrence in CREATE of this name
            if !defined_in_create.contains(&node.alias) {
                // Check if it shadows an existing variable from a previous clause
                if self.lookup_alias(&node.alias).is_some() {
                    return Err(format!(
                        "The bound variable '{}' can't be redeclared in a CREATE clause",
                        node.alias
                    ));
                }
                // Mark it as defined in this clause
                defined_in_create.insert(node.alias.clone());
            }
        }

        // Check relationships for redeclaration
        for rel in pattern.relationships() {
            if rel.alias.name().is_none() {
                continue; // Skip unnamed relationships
            }

            // If this is the first occurrence in CREATE of this name
            if !defined_in_create.contains(&rel.alias) {
                // Check if it shadows an existing variable from a previous clause
                if self.lookup_alias(&rel.alias).is_some() {
                    return Err(format!(
                        "The bound variable '{}' can't be redeclared in a CREATE clause",
                        rel.alias
                    ));
                }
                // Mark it as defined in this clause
                defined_in_create.insert(rel.alias.clone());
            }
            // If it's a subsequent occurrence, it's allowed (it's a reference)
        }

        // Reject self-referential property access BEFORE binding.
        // A node being created has no properties yet, so referencing its own
        // attributes is invalid, e.g.:
        //   CREATE (a:L {v: a.v})   → "undefined attribute" (a.v during creation)
        // Cross-node references are checked separately below.
        for node in pattern.nodes() {
            Self::check_unbound_self_referential(&node.alias, &node.attrs)?;
        }
        for rel in pattern.relationships() {
            Self::check_unbound_self_referential(&rel.alias, &rel.attrs)?;
        }

        // Validate that inline attrs don't reference other entities being
        // created in the same CREATE clause.  Entity aliases are not yet in
        // scope, so any such reference produces "'x' not defined", e.g.:
        //   CREATE (a {v:1}), (z {v:a.v+2})   → "'a' not defined"
        for node in pattern.nodes() {
            self.bind_expr(&node.attrs)?;
        }
        for rel in pattern.relationships() {
            self.bind_expr(&rel.attrs)?;
        }

        // Bind the pattern - allow reuse since we've already validated
        self.bind_graph(pattern, false, false)
    }

    /// Checks whether an entity's unbound inline attrs contain a property
    /// access on the entity's own alias.  Used to reject self-referential
    /// property access in CREATE clauses before the general binding pass,
    /// e.g.:
    ///   CREATE (a:L {v: a.v})  → Attempted to access undefined attribute
    fn check_unbound_self_referential(
        entity_alias: &Alias,
        attrs: &QueryExpr<ArcStr>,
    ) -> Result<(), String> {
        let Alias::Named(entity_alias) = entity_alias else {
            return Ok(());
        };
        for idx in attrs.root().indices::<Dfs>() {
            // `Property` is a leaf (no operand) when it is a map-projection
            // selector such as the `.a` of `x {.a}`, so the operand is optional.
            let node = attrs.node(idx);
            if let ExprIR::Property(_) = node.data()
                && let Some(operand) = node.get_child(0)
                && let ExprIR::Variable(var_name) = operand.data()
                && var_name == entity_alias
            {
                return Err(format!("'{entity_alias}' not defined; undefined attribute"));
            }
        }
        Ok(())
    }

    fn bind_set_items(
        &mut self,
        items: Vec<SetItem<ArcStr, ArcStr>>,
    ) -> Result<Vec<SetItem<ArcStr, Variable>>, String> {
        let mut res = Vec::with_capacity(items.len());
        for item in items {
            match item {
                SetItem::Attribute {
                    target,
                    value,
                    replace: strict,
                } => res.push(SetItem::Attribute {
                    target: self.bind_expr(&target)?,
                    value: self.bind_expr(&value)?,
                    replace: strict,
                }),
                SetItem::Label { var: name, labels } => {
                    let var = self.resolve_name(&name, &[])?;
                    res.push(SetItem::Label { var, labels });
                }
            }
        }
        Ok(res)
    }

    fn bind_expr(
        &mut self,
        expr: &QueryExpr<ArcStr>,
    ) -> Result<QueryExpr<Variable>, String> {
        self.bind_expr_with_locals(expr, &mut vec![])
    }

    fn bind_expr_with_locals(
        &mut self,
        expr: &QueryExpr<ArcStr>,
        locals: &mut Vec<HashMap<ArcStr, Variable>>,
    ) -> Result<QueryExpr<Variable>, String> {
        let root = expr.root();
        Ok(Arc::new(self.bind_expr_node(expr, &root, locals)?))
    }

    #[allow(
        clippy::only_used_in_recursion,
        clippy::too_many_lines,
        clippy::needless_pass_by_value
    )]
    fn bind_expr_node(
        &mut self,
        expr: &DynTree<ExprIR<ArcStr>>,
        node_ref: &DynNode<ExprIR<ArcStr>>,
        locals: &mut Vec<HashMap<ArcStr, Variable>>,
    ) -> Result<DynTree<ExprIR<Variable>>, String> {
        match node_ref.data() {
            ExprIR::Variable(name) => {
                let var = self.resolve_name(name, locals)?;
                Ok(tree!(ExprIR::Variable(var)))
            }
            ExprIR::Quantifier {
                quantifier_type: qt,
                var: name,
            } => {
                let scope_id = self.env_stack.len() as u32 - 1;
                let bound_var: Variable =
                    self.fresh_var(Some(Alias::Named(name.clone())), Type::Any, scope_id);
                // Reserve the ID slot in env_stack with a unique key.
                let key = ArcStr::from(format!("_quant_{}_{}", scope_id, bound_var.id));
                self.env_stack[scope_id as usize].insert(key, bound_var.clone());

                // Bind child[0] (the iterable) BEFORE introducing the
                // quantifier variable so it resolves in the outer scope.
                let mut children_iter = node_ref.children();
                let iterable_child = children_iter.next().unwrap();
                let bound_iterable = self.bind_expr_node(expr, &iterable_child, locals)?;

                let mut local = HashMap::new();
                local.insert(name.clone(), bound_var.clone());
                locals.push(local);
                let rest_children = children_iter
                    .map(|child| self.bind_expr_node(expr, &child, locals))
                    .collect::<Result<Vec<_>, _>>()?;
                locals.pop();

                let mut children = vec![bound_iterable];
                children.extend(rest_children);

                let mut new_tree = DynTree::new(ExprIR::Quantifier {
                    quantifier_type: qt.clone(),
                    var: bound_var,
                });
                let mut root = new_tree.root_mut();
                for child in children {
                    root.push_child_tree(child);
                }
                Ok(new_tree)
            }
            ExprIR::ListComprehension(name) => {
                let scope_id = self.env_stack.len() as u32 - 1;
                let bound_var: Variable =
                    self.fresh_var(Some(Alias::Named(name.clone())), Type::Any, scope_id);
                // Reserve the ID slot in env_stack with a unique key.
                let key = ArcStr::from(format!("_lc_{}_{}", scope_id, bound_var.id));
                self.env_stack[scope_id as usize].insert(key, bound_var.clone());

                // Bind child[0] (the iterable) BEFORE introducing the
                // comprehension variable so that e.g. `[x IN nodes(x) | ...]`
                // resolves the iterable's `x` to the outer-scope path, not
                // to the comprehension variable.
                let mut children_iter = node_ref.children();
                let iterable_child = children_iter.next().unwrap();
                let bound_iterable = self.bind_expr_node(expr, &iterable_child, locals)?;

                let mut local = HashMap::new();
                local.insert(name.clone(), bound_var.clone());
                locals.push(local);
                let rest_children = children_iter
                    .map(|child| self.bind_expr_node(expr, &child, locals))
                    .collect::<Result<Vec<_>, _>>()?;
                locals.pop();

                let mut children = vec![bound_iterable];
                children.extend(rest_children);

                // Child 1 is the WHERE condition — validate it returns boolean
                if children.len() > 1 && !Self::expr_may_return_boolean(children[1].root()) {
                    return Err(String::from("Expected boolean predicate"));
                }

                let mut new_tree = DynTree::new(ExprIR::ListComprehension(bound_var));
                let mut root = new_tree.root_mut();
                for child in children {
                    root.push_child_tree(child);
                }
                Ok(new_tree)
            }
            ExprIR::Reduce(vars) => {
                let (acc_name, iter_name) = (&vars.accumulator, &vars.iterator);
                if acc_name == iter_name {
                    return Err(format!("Variable `{acc_name}` already declared"));
                }
                let scope_id = self.env_stack.len() as u32 - 1;
                let bound_acc: Variable =
                    self.fresh_var(Some(Alias::Named(acc_name.clone())), Type::Any, scope_id);
                let key = ArcStr::from(format!("_reduce_acc_{}_{}", scope_id, bound_acc.id));
                self.env_stack[scope_id as usize].insert(key, bound_acc.clone());
                let bound_iter: Variable =
                    self.fresh_var(Some(Alias::Named(iter_name.clone())), Type::Any, scope_id);
                let key = ArcStr::from(format!("_reduce_iter_{}_{}", scope_id, bound_iter.id));
                self.env_stack[scope_id as usize].insert(key, bound_iter.clone());

                let mut children_iter = node_ref.children();

                // child[0] = init expression — bind in outer scope
                let init_child = children_iter.next().unwrap();
                let bound_init = self.bind_expr_node(expr, &init_child, locals)?;

                // child[1] = list expression — bind in outer scope
                let list_child = children_iter.next().unwrap();
                let bound_list = self.bind_expr_node(expr, &list_child, locals)?;

                // child[2] = body expression — bind with acc + iter in scope
                let body_child = children_iter.next().unwrap();
                let mut local = HashMap::new();
                local.insert(acc_name.clone(), bound_acc.clone());
                local.insert(iter_name.clone(), bound_iter.clone());
                locals.push(local);
                let bound_body = self.bind_expr_node(expr, &body_child, locals)?;
                locals.pop();

                let mut new_tree = DynTree::new(ExprIR::Reduce(Box::new(ReduceVars {
                    accumulator: bound_acc,
                    iterator: bound_iter,
                })));
                let mut root = new_tree.root_mut();
                root.push_child_tree(bound_init);
                root.push_child_tree(bound_list);
                root.push_child_tree(bound_body);
                Ok(new_tree)
            }
            ExprIR::PatternComprehension(graph) => {
                // Where parent-scope variables are visible (ORDER BY), a name
                // the pattern shares with one must refer to it rather than
                // become a fresh pattern-local variable, as it would in an
                // ordinary expression. Copy such names in first, so
                // `bind_graph` reuses them and the cleanup below keeps them.
                if self.use_parent_scope {
                    for alias in graph.variables() {
                        if let Alias::Named(name) = alias
                            && !self.current_env().contains_key(&name)
                            && !locals.iter().any(|scope| scope.contains_key(&name))
                        {
                            // Not a parent variable either: the pattern binds it.
                            let _ = self.resolve_name(&name, locals);
                        }
                    }
                }

                // Snapshot outer scope so pattern-local aliases can be
                // cleaned up after binding (they must not leak outward).
                let outer_scope_names: HashSet<ArcStr> =
                    self.current_env().keys().cloned().collect();

                // Temporarily inject local comprehension variables into
                // the current env so bind_graph can resolve them (e.g.
                // a list comprehension variable used in the pattern).
                for scope in locals.iter() {
                    for (name, var) in scope {
                        self.current_env_mut().insert(name.clone(), var.clone());
                    }
                }

                // bind_graph uses define_name_in_scope which reuses
                // outer-scope variables (e.g. 'n' from MATCH) and creates
                // fresh variables only for new aliases (anonymous nodes/rels).
                // Labels inside a pattern comprehension constrain it only,
                // not the outer MATCH that bound a shared node.
                let bound_graph = self.with_node_labels_rolled_back(false, |binder| {
                    binder.bind_graph(graph, false, false)
                })?;

                let children = node_ref
                    .children()
                    .map(|child| self.bind_expr_node(expr, &child, locals))
                    .collect::<Result<Vec<_>, _>>()?;

                // Remove pattern-local aliases so they don't leak into outer scope.
                // Unnamed variables stay: their IDs must be visible to
                // scope_vars so the planner can avoid ID collisions.
                self.current_env_mut()
                    .retain(|name, _| outer_scope_names.contains(name));

                let mut new_tree =
                    DynTree::new(ExprIR::PatternComprehension(Box::new(bound_graph)));
                let mut root = new_tree.root_mut();
                for child in children {
                    root.push_child_tree(child);
                }
                Ok(new_tree)
            }
            _ => {
                // For ShortestPath, wrap child binding errors as "requires bound nodes"
                if let ExprIR::ShortestPath(info) = node_ref.data() {
                    let children = node_ref
                        .children()
                        .map(|child| self.bind_expr_node(expr, &child, locals))
                        .collect::<Result<Vec<_>, _>>()
                        .map_err(|_| "A shortestPath requires bound nodes".to_string())?;
                    let mut new_tree = DynTree::new(ExprIR::ShortestPath(info.clone()));
                    let mut root = new_tree.root_mut();
                    for child in children {
                        root.push_child_tree(child);
                    }
                    return Ok(new_tree);
                }

                let mut children = node_ref
                    .children()
                    .map(|child| self.bind_expr_node(expr, &child, locals))
                    .collect::<Result<Vec<_>, _>>()?;

                // Parentheses only group what the parser reads; the tree it
                // built already carries that grouping. Returning the single
                // operand gives `(x)` the same bound tree as `x`, so no bound
                // tree - and nothing downstream of the binder - ever holds an
                // `ExprIR::Paren`.
                if matches!(node_ref.data(), ExprIR::Paren) {
                    debug_assert_eq!(children.len(), 1, "`(...)` has one operand");
                    return children
                        .pop()
                        .ok_or_else(|| String::from("Empty parenthesised expression"));
                }

                let new_data = match node_ref.data().clone() {
                    ExprIR::Constant(v) => ExprIR::Constant(v),
                    ExprIR::List => ExprIR::List,
                    ExprIR::Map => ExprIR::Map,
                    ExprIR::MapProjection => ExprIR::MapProjection,
                    ExprIR::Case { has_subject } => ExprIR::Case { has_subject },
                    ExprIR::Parameter(p) => ExprIR::Parameter(p),
                    ExprIR::Length => ExprIR::Length,
                    ExprIR::GetElement => ExprIR::GetElement,
                    ExprIR::GetElements => ExprIR::GetElements,
                    ExprIR::IsNode => ExprIR::IsNode,
                    ExprIR::IsRelationship => ExprIR::IsRelationship,
                    ExprIR::Or => ExprIR::Or,
                    ExprIR::Xor => ExprIR::Xor,
                    ExprIR::And => ExprIR::And,
                    ExprIR::Not => ExprIR::Not,
                    ExprIR::Negate => ExprIR::Negate,
                    ExprIR::Eq => ExprIR::Eq,
                    ExprIR::Neq => ExprIR::Neq,
                    ExprIR::Lt => ExprIR::Lt,
                    ExprIR::Gt => ExprIR::Gt,
                    ExprIR::Le => ExprIR::Le,
                    ExprIR::Ge => ExprIR::Ge,
                    ExprIR::In => ExprIR::In,
                    ExprIR::Add => ExprIR::Add,
                    ExprIR::Sub => ExprIR::Sub,
                    ExprIR::Mul => ExprIR::Mul,
                    ExprIR::Div => ExprIR::Div,
                    ExprIR::Pow => ExprIR::Pow,
                    ExprIR::Modulo => ExprIR::Modulo,
                    ExprIR::Distinct => ExprIR::Distinct,
                    ExprIR::Property(prop) => {
                        // Property access is not valid on Path types,
                        // except when the Path comes from a variable-length
                        // relationship pattern (e.g. `[r*]`) — in that case
                        // `r.prop` is treated as a per-edge predicate.
                        if let Some(first_child) = children.first()
                            && let ExprIR::Variable(v) = first_child.root().data()
                            && v.ty == Type::Path
                            && !self.varlen_rel_var_ids.contains(&v.key())
                        {
                            return Err("Type mismatch: expected Map, Node, Edge, \
                                         Datetime, Date, Time, Duration, Null, \
                                         or Point but was Path"
                                .to_string());
                        }
                        ExprIR::Property(prop)
                    }
                    ExprIR::FuncInvocation(func) => {
                        // Traversal patterns are not valid function arguments
                        // (e.g. `exists((p)-->())`) — matches FalkorDB C,
                        // which rejects patterns inside exists(). Bare
                        // pattern predicates (`WHERE (p)-->()`) and pattern
                        // comprehensions remain supported.
                        if func.name == "exists"
                            && children
                                .iter()
                                .any(|c| matches!(c.root().data(), ExprIR::Pattern(_)))
                        {
                            return Err("Invalid input: traversal patterns are not allowed as \
                                 arguments to exists()"
                                .to_string());
                        }
                        // Compile-time type check: validate argument types
                        // against the function's declared parameter types.
                        // Skip hasLabels — it is generated internally by the parser
                        // for SET/REMOVE label operations, whose runtime operators
                        // handle type checking with more precise error messages.
                        if func.name != "hasLabels"
                            && let FnArguments::Fixed(arg_types) = &func.args_type
                        {
                            for (i, expected_ty) in arg_types.iter().enumerate() {
                                if let Some(child) = children.get(i)
                                    && let ExprIR::Variable(var) = child.root().data()
                                    && !var.ty.is_compatible_with(expected_ty)
                                {
                                    return Err(format!(
                                        "Type mismatch: expected {expected_ty} but was {}",
                                        var.ty
                                    ));
                                }
                            }
                        }
                        ExprIR::FuncInvocation(func)
                    }
                    ExprIR::Paren => unreachable!("returned above"),
                    ExprIR::NestedPlan(_) => {
                        return Err(String::from(
                            "A nested plan is created by the planner, never parsed",
                        ));
                    }
                    ExprIR::ShortestPath(info) => {
                        // Verify children (source/dest vars) are bound
                        for child in &children {
                            if let ExprIR::Variable(var) = child.root().data()
                                && var.is_unnamed()
                            {
                                return Err("A shortestPath requires bound nodes".to_string());
                            }
                        }
                        ExprIR::ShortestPath(info)
                    }
                    ExprIR::Variable(_)
                    | ExprIR::Quantifier { .. }
                    | ExprIR::ListComprehension(_)
                    | ExprIR::Reduce(_)
                    | ExprIR::PatternComprehension(_) => unreachable!("handled above"),
                    ExprIR::CompiledRegex(_) => {
                        unreachable!("produced only by the binder itself")
                    }
                    ExprIR::Pattern(pattern) => {
                        // Snapshot outer scope so pattern-local aliases can be
                        // cleaned up after binding (they must not leak outward).
                        let outer_scope_names: HashSet<ArcStr> =
                            self.current_env().keys().cloned().collect();

                        // Temporarily inject local comprehension variables into
                        // the current env so bind_graph can resolve them.
                        for scope in locals.iter() {
                            for (name, var) in scope {
                                self.current_env_mut().insert(name.clone(), var.clone());
                            }
                        }

                        // Save node_labels so labels from pattern predicates
                        // (e.g. in WHERE clause OR branches) don't leak into
                        // the outer MATCH pattern's label accumulation.
                        let saved_labels = self.label_snapshot();
                        let result = self.bind_graph(&pattern, false, true);
                        self.restore_labels(saved_labels);

                        // Remove pattern-local aliases so they don't leak into
                        // the outer scope.  Unnamed variables stay, since their
                        // IDs must remain visible in scope_vars.
                        self.current_env_mut()
                            .retain(|name, _| outer_scope_names.contains(name));

                        ExprIR::Pattern(Box::new(result?))
                    }
                };
                // Constructor rewrite: detect `duration({...})`, `date({...})`,
                // `localtime({...})`, `localdatetime({...})`, `point({...})`
                // with a single Map-literal argument whose keys are constant
                // strings. Rewrite to an internal positional-arg function so
                // the runtime skips per-row Map+Arc allocation.
                let (new_data, children) = rewrite_struct_constructor(new_data, children);

                // Regex compile hoisting: constant patterns compile once at
                // bind time and ride the plan cache (see rewrite_compiled_regex).
                let (new_data, children) = rewrite_compiled_regex(new_data, children);

                // Constant folding: when the bound node is a function
                // invocation whose arguments are already concrete constants
                // and the function exposes a Runtime-free `pure_fn`, evaluate
                // it now and replace the subtree with a single
                // `ExprIR::Constant(value)` leaf. The result lives in the
                // plan cache, so the evaluation cost is paid once.
                if let ExprIR::FuncInvocation(func) = &new_data
                    && let Some(pure_fn) = func.pure_fn
                    && let Some(args) = collect_constant_args(&children)
                    && args.len() == func.pure_args_type.len()
                    && args
                        .iter()
                        .zip(func.pure_args_type.iter())
                        .all(|(v, t)| v.value_of_type(t).is_none())
                    && let Ok(value) = pure_fn(&args)
                {
                    return Ok(DynTree::new(ExprIR::Constant(value)));
                }
                // AND and OR are associative, so a grouped run of the same
                // operator - `(a AND b) AND c` - joins its parent's operands
                // in place. Filters are then split into all their conjuncts.
                match new_data {
                    ExprIR::And => return Ok(ExprIR::and_of(children)),
                    ExprIR::Or => return Ok(ExprIR::or_of(children)),
                    _ => {}
                }
                let mut new_tree = DynTree::new(new_data);
                let mut root = new_tree.root_mut();
                for child in children {
                    root.push_child_tree(child);
                }
                Ok(new_tree)
            }
        }
    }

    fn define_name_in_scope(
        &mut self,
        name: ArcStr,
        ty: Type,
        allow_reuse: bool,
    ) -> Result<Variable, String> {
        if let Some(existing) = self.current_env().get(&name) {
            if !allow_reuse {
                return Err(format!("Variable `{name}` already declared"));
            }
            Self::ensure_type(existing, &ty)?;
            return Ok(existing.clone());
        }

        let var = self.fresh_var(
            Some(Alias::Named(name.clone())),
            ty,
            self.env_stack.len() as u32 - 1,
        );
        self.current_env_mut().insert(name, var.clone());
        Ok(var)
    }

    /// Binds a pattern entity's alias. A name is declared in the current
    /// scope; an unnamed entity gets a nameless variable kept in the scope's
    /// `unnamed` list, which only its own pattern can reach, by number.
    fn define_alias_in_scope(
        &mut self,
        alias: &Alias,
        ty: Type,
        allow_reuse: bool,
    ) -> Result<Variable, String> {
        match alias {
            Alias::Named(name) => self.define_name_in_scope(name.clone(), ty, allow_reuse),
            Alias::Anon(id) => {
                if let Some(existing) = self.current_env().lookup_anon(*id) {
                    return Ok(existing.clone());
                }
                let scope_id = self.env_stack.len() as u32 - 1;
                let var = self.fresh_var(Some(alias.clone()), ty, scope_id);
                self.current_env_mut().push_unnamed(var.clone());
                Ok(var)
            }
        }
    }

    /// The variable `alias` is already bound to, if any.
    fn lookup_alias(
        &self,
        alias: &Alias,
    ) -> Option<&Variable> {
        match alias {
            Alias::Named(name) => self.current_env().get(name),
            Alias::Anon(id) => self.current_env().lookup_anon(*id),
        }
    }

    /// Resolves a reference in a pattern: a name the way an expression would,
    /// an unnamed entity to the variable its own pattern bound.
    fn resolve_alias(
        &mut self,
        alias: &Alias,
    ) -> Result<Variable, String> {
        match alias {
            Alias::Named(name) => self.resolve_name(name, &[]),
            Alias::Anon(id) => self
                .current_env()
                .lookup_anon(*id)
                .cloned()
                .ok_or_else(|| format!("unnamed entity {alias} is not bound")),
        }
    }

    fn project_name(
        &mut self,
        name: &ArcStr,
        ty: Type,
    ) -> Variable {
        let var = self.fresh_var(
            Some(Alias::Named(name.clone())),
            ty,
            self.env_stack.len() as u32 - 1,
        );
        self.current_env_mut().insert(name.clone(), var.clone());
        var
    }

    fn resolve_name(
        &mut self,
        name: &ArcStr,
        locals: &[HashMap<ArcStr, Variable>],
    ) -> Result<Variable, String> {
        // Special placeholder for aggregate function ordering - always create a fresh variable
        if name.as_str() == "__agg_order_by_placeholder__" {
            let scope_id = self.env_stack.len() as u32 - 1;
            let var = self.fresh_var(Some(Alias::Named(name.clone())), Type::Any, scope_id);
            // Insert with a unique key so each placeholder occupies its own
            // slot in the env (keeping env.len() == next available ID).
            let key = ArcStr::from(format!("__agg_placeholder_{}", var.id));
            self.env_stack[scope_id as usize].insert(key, var.clone());
            return Ok(var);
        }

        for scope in locals.iter().rev() {
            if let Some(var) = scope.get(name) {
                return Ok(var.clone());
            }
        }

        if let Some(var) = self.current_env().get(name) {
            return Ok(var.clone());
        }

        if self.use_parent_scope {
            if let Some(var) = self.parent_to_child_scope.get(name) {
                return Ok(var.clone());
            } else if let Some((_, var)) = self.copy_from_parent.get(name) {
                return Ok(var.clone());
            } else if let Some(var) = self
                .env_stack
                .get(self.env_stack.len().saturating_sub(2))
                .and_then(|parent_env| parent_env.get(name))
                .cloned()
            {
                // Copy variable from parent scope into current scope
                let current_scope_id = self.env_stack.len() as u32 - 1;
                let var_id = self.env_stack[current_scope_id as usize].len() as u32;

                let copied_var = Variable {
                    alias: var.alias.clone(),
                    id: var_id,
                    scope_id: current_scope_id,
                    ty: var.ty.clone(),
                };
                self.current_env_mut()
                    .insert(name.clone(), copied_var.clone());
                self.copy_from_parent
                    .insert(name.clone(), (var, copied_var.clone()));
                return Ok(copied_var);
            }
        }

        Err(format!("'{}' not defined", name.as_str()))
    }

    fn fresh_var(
        &self,
        alias: Option<Alias>,
        ty: Type,
        scope_id: u32,
    ) -> Variable {
        let var_id = self.env_stack[scope_id as usize].len() as u32;

        Variable {
            alias,
            id: var_id,
            scope_id,
            ty,
        }
    }

    fn ensure_type(
        existing: &Variable,
        ty: &Type,
    ) -> Result<(), String> {
        if (ty == &Type::Relationship && (existing.ty == Type::Node || existing.ty == Type::Path))
            || (ty == &Type::Node
                && (existing.ty == Type::Relationship || existing.ty == Type::Path))
            || (ty == &Type::Path
                && (existing.ty == Type::Node || existing.ty == Type::Relationship))
        {
            return Err(format!(
                "The alias '{}' was specified for both a node and a relationship.",
                existing.as_str()
            ));
        }
        Ok(())
    }

    /// Walks an expression tree and validates that every AND/OR/XOR/NOT node
    /// has operands that can return boolean.  Produces a "Type mismatch"
    /// error for non-filter contexts (e.g. RETURN expressions).
    fn validate_boolean_operands(expr: &QueryExpr<Variable>) -> Result<(), String> {
        Self::validate_boolean_operands_impl(&expr.root())
    }

    fn validate_boolean_operands_impl(node: &DynNode<ExprIR<Variable>>) -> Result<(), String> {
        if matches!(
            node.data(),
            ExprIR::And | ExprIR::Or | ExprIR::Xor | ExprIR::Not
        ) {
            for child in node.children() {
                if !Self::expr_may_return_boolean(child) {
                    return Err(String::from("Type mismatch: expected Boolean"));
                }
            }
        }
        for child in node.children() {
            Self::validate_boolean_operands_impl(&child)?;
        }
        Ok(())
    }

    /// Recursively determines whether an expression tree node can return a
    /// boolean value at compile time. For nodes whose type cannot be
    /// determined statically (variables, parameters, properties), returns
    /// `true` (deferring to the runtime check).
    #[allow(clippy::needless_pass_by_value)]
    fn expr_may_return_boolean(node: DynNode<ExprIR<Variable>>) -> bool {
        match node.data() {
            // Logical operators – result is boolean, but each child must
            // also return boolean (mirrors the C recursive FilterTree_Valid)
            ExprIR::Or | ExprIR::And | ExprIR::Xor | ExprIR::Not => {
                node.children().all(Self::expr_may_return_boolean)
            }

            // Transparent wrapper – recurse into the single child
            ExprIR::Distinct => node.get_child(0).is_some_and(Self::expr_may_return_boolean),

            ExprIR::Paren => unreachable!("the binder removes every Paren"),

            // Function calls – use the registered return type
            ExprIR::FuncInvocation(func) => func.ret_type.can_return_boolean(),

            // CASE: the branch results decide the type, and they are not
            // inspected here. Defers to the runtime check, matching what the
            // internal `case` function's `Type::Any` return did before CASE
            // became its own variant — being stricter would reject queries
            // that used to reach the runtime.
            ExprIR::Case { .. }
            | ExprIR::Eq
            | ExprIR::Neq
            | ExprIR::Lt
            | ExprIR::Gt
            | ExprIR::Le
            | ExprIR::Ge
            | ExprIR::In
            | ExprIR::Add
            | ExprIR::Sub
            | ExprIR::Mul
            | ExprIR::Div
            | ExprIR::Pow
            | ExprIR::Modulo
            | ExprIR::IsNode
            | ExprIR::IsRelationship
            | ExprIR::Quantifier { .. }
            | ExprIR::Reduce(_)
            | ExprIR::Variable(_)
            | ExprIR::Parameter(_)
            | ExprIR::Property(_)
            | ExprIR::GetElement
            | ExprIR::ShortestPath(_)
            | ExprIR::Pattern(_)
            | ExprIR::CompiledRegex(_) => true,

            // Non-boolean: literals, unary arithmetic, slice, list comprehension
            ExprIR::List
            | ExprIR::Map
            | ExprIR::MapProjection
            | ExprIR::Negate
            | ExprIR::Length
            | ExprIR::GetElements
            | ExprIR::ListComprehension(_)
            | ExprIR::PatternComprehension(_)
            | ExprIR::NestedPlan(_) => false,

            // Boolean literals, comparisons, predicates, and runtime-typed
            // nodes (a subscript returns whatever the element is)
            // Pre-evaluated constant – only Bool/Null are boolean-shaped
            ExprIR::Constant(v) => matches!(v, Value::Bool(_) | Value::Null),
            // All regex kinds may return Null (and Matches returns Bool),
            // matching the original functions' declared return types
        }
    }

    #[allow(clippy::needless_pass_by_value)]
    fn expr_may_return_entity(node: DynNode<ExprIR<Variable>>) -> bool {
        match node.data() {
            // Variables – check the resolved type
            ExprIR::Variable(var) => var.ty.can_return_entity(),

            // Function calls – check the return type
            ExprIR::FuncInvocation(func) => func.ret_type.can_return_entity(),

            // CASE: as above, the branch results decide this and are not
            // inspected. `Type::Any::can_return_entity()` is true, so this
            // matches the pre-variant behaviour.
            ExprIR::Case { .. }
            | ExprIR::GetElement
            | ExprIR::Property(_)
            | ExprIR::Parameter(_)
            | ExprIR::Reduce(_) => true,

            // Transparent wrapper – recurse into the single child
            ExprIR::Distinct => node.get_child(0).is_some_and(Self::expr_may_return_entity),

            ExprIR::Paren => unreachable!("the binder removes every Paren"),

            // Subscript and property access could produce entities at runtime
            // Everything else cannot produce a graph entity
            ExprIR::List
            | ExprIR::Map
            | ExprIR::MapProjection
            | ExprIR::Negate
            | ExprIR::Length
            | ExprIR::GetElements
            | ExprIR::ListComprehension(_)
            | ExprIR::PatternComprehension(_)
            | ExprIR::NestedPlan(_)
            | ExprIR::Or
            | ExprIR::And
            | ExprIR::Xor
            | ExprIR::Not
            | ExprIR::Eq
            | ExprIR::Neq
            | ExprIR::Lt
            | ExprIR::Gt
            | ExprIR::Le
            | ExprIR::Ge
            | ExprIR::In
            | ExprIR::Add
            | ExprIR::Sub
            | ExprIR::Mul
            | ExprIR::Div
            | ExprIR::Pow
            | ExprIR::Modulo
            | ExprIR::IsNode
            | ExprIR::IsRelationship
            | ExprIR::Quantifier { .. }
            | ExprIR::ShortestPath(_)
            | ExprIR::CompiledRegex(_)
            | ExprIR::Pattern(_) => false,

            // Pre-evaluated constant – only Null and entity values count
            ExprIR::Constant(v) => {
                matches!(
                    v,
                    Value::Null | Value::Node(_) | Value::Relationship(_) | Value::Path(_)
                )
            }
        }
    }
}

/// Try to convert an already-bound expression subtree into a single concrete
/// [`Value`]. Used for inline constant-folding in the binder.
///
/// Returns `Some(value)` only for trees that consist entirely of `Constant`
/// leaves, plus structural `Map`/`List` whose children are all such leaves.
fn expr_tree_to_value(tree: &DynTree<ExprIR<Variable>>) -> Option<Value> {
    #[allow(clippy::needless_pass_by_value)]
    fn node_to_value(node: orx_tree::DynNode<ExprIR<Variable>>) -> Option<Value> {
        match node.data() {
            ExprIR::Constant(v) => Some(v.clone()),
            ExprIR::List => {
                let mut elements = thin_vec::ThinVec::with_capacity(node.num_children());
                for child in node.children() {
                    elements.push(node_to_value(child)?);
                }
                Some(Value::List(Arc::new(elements)))
            }
            ExprIR::Map => {
                let mut entries: Vec<(ArcStr, Value)> = Vec::with_capacity(node.num_children());
                for child in node.children() {
                    let ExprIR::Constant(Value::String(key)) = child.data() else {
                        return None;
                    };
                    let val_node = child.get_child(0)?;
                    entries.push((key.clone(), node_to_value(val_node)?));
                }
                Some(Value::Map(Arc::new(entries.into_iter().collect())))
            }
            _ => None,
        }
    }
    node_to_value(tree.root())
}

/// Collect concrete [`Value`]s from each child sub-expression when *all*
/// children are pure constants. Returns `None` if any child is non-constant.
fn collect_constant_args(
    children: &[DynTree<ExprIR<Variable>>]
) -> Option<thin_vec::ThinVec<Value>> {
    let mut args = thin_vec::ThinVec::with_capacity(children.len());
    for child in children {
        args.push(expr_tree_to_value(child)?);
    }
    Some(args)
}

/// If `new_data` is a constructor `FuncInvocation` (`duration`, `date`,
/// `localtime`, `localdatetime`, `point`) whose single argument child is a
/// Map literal with all-constant string keys, rewrite the call to pass
/// positional arguments instead of the Map. Each Map entry feeds the
/// matching positional slot; missing slots receive a `Constant(Null)` child.
/// eval.rs detects the rewritten form via `func.struct_fn.is_some() &&
/// num_children > 1` and dispatches through a stack `[Value; 10]` array.
/// Returns the (possibly rewritten) data + children.
fn rewrite_struct_constructor(
    new_data: ExprIR<Variable>,
    children: Vec<DynTree<ExprIR<Variable>>>,
) -> (ExprIR<Variable>, Vec<DynTree<ExprIR<Variable>>>) {
    let ExprIR::FuncInvocation(func) = &new_data else {
        return (new_data, children);
    };
    if func.struct_fn.is_none() || func.struct_slots.is_empty() {
        return (new_data, children);
    }
    let slots = func.struct_slots;
    if children.len() != 1 {
        return (new_data, children);
    }
    // Extract (key, value_tree) pairs in a scoped borrow so `children` can be
    // moved on the bail-out branches below.
    let entries: Option<HashMap<String, DynTree<ExprIR<Variable>>>> = {
        let map_tree = &children[0];
        if matches!(map_tree.root().data(), ExprIR::Map) {
            let map_root = map_tree.root();
            let mut entries: HashMap<String, DynTree<ExprIR<Variable>>> = HashMap::new();
            let mut ok = true;
            for key_node in map_root.children() {
                let ExprIR::Constant(Value::String(key)) = key_node.data() else {
                    ok = false;
                    break;
                };
                let Some(val_node) = key_node.get_child(0) else {
                    ok = false;
                    break;
                };
                entries.insert(key.as_str().to_string(), val_node.clone_as_tree());
            }
            if ok { Some(entries) } else { None }
        } else {
            None
        }
    };
    let Some(entries) = entries else {
        return (new_data, children);
    };

    // Build positional children: one per slot, missing entries → Constant(Null).
    let mut new_children: Vec<DynTree<ExprIR<Variable>>> = Vec::with_capacity(slots.len());
    let mut remaining = entries;
    for slot in slots {
        let child = remaining
            .remove(*slot)
            .unwrap_or_else(|| DynTree::new(ExprIR::Constant(Value::Null)));
        new_children.push(child);
    }
    // Unknown keys → bail (preserve original semantics).
    if !remaining.is_empty() {
        return (new_data, children);
    }

    (new_data, new_children)
}

/// If `new_data` is a regex function (`=~` / `string.matchRegEx` /
/// `string.replaceRegEx`) whose pattern argument (child 1) is a constant
/// string, compile the regex now and rewrite to [`ExprIR::CompiledRegex`] so
/// the compiled program lives in the plan cache instead of being rebuilt per
/// row. A pattern that fails to compile is left unrewritten: the runtime
/// path reports the error only if a row actually reaches the expression.
fn rewrite_compiled_regex(
    new_data: ExprIR<Variable>,
    children: Vec<DynTree<ExprIR<Variable>>>,
) -> (ExprIR<Variable>, Vec<DynTree<ExprIR<Variable>>>) {
    let ExprIR::FuncInvocation(func) = &new_data else {
        return (new_data, children);
    };
    let kind = match func.name.as_str() {
        "regex_matches" => RegexFnKind::Matches,
        "string.matchRegEx" => RegexFnKind::MatchList,
        "string.replaceRegEx" => RegexFnKind::Replace,
        _ => return (new_data, children),
    };
    let Some(ExprIR::Constant(Value::String(pattern))) = children.get(1).map(|c| c.root().data())
    else {
        return (new_data, children);
    };
    let Ok(regex) = regex::Regex::new(pattern.as_str()) else {
        return (new_data, children);
    };
    let mut children = children;
    children.remove(1);
    (
        ExprIR::CompiledRegex(RegexFn {
            kind,
            regex: Arc::new(regex),
        }),
        children,
    )
}

/// Recursively walk an ORDER BY expression tree and replace any aggregation
/// sub-tree that structurally matches a projected aggregation with a variable
/// reference to the projection alias.
fn replace_agg_subtrees(
    node: &DynNode<ExprIR<ArcStr>>,
    exprs: &[(ArcStr, QueryExpr<ArcStr>)],
) -> DynTree<ExprIR<ArcStr>> {
    // If this node is an aggregate function, check if the subtree rooted here
    // matches any projected aggregation.
    if let ExprIR::FuncInvocation(func) = node.data()
        && func.is_aggregate()
    {
        let subtree = node.clone_as_tree();
        for (name, proj_expr) in exprs {
            if proj_expr.is_aggregation() && raw_exprs_structurally_equal(&subtree, proj_expr) {
                return DynTree::new(ExprIR::Variable(name.clone()));
            }
        }
    }

    // Not a matching aggregation — reconstruct this node with recursively
    // processed children.
    let mut new_tree = DynTree::new(node.data().clone());
    for child in node.children() {
        let child_tree = replace_agg_subtrees(&child, exprs);
        new_tree.root_mut().push_child_tree(child_tree);
    }
    new_tree
}

/// 2^63: the first float above the `i64` range, and the negation of its first
/// float below it (`i64::MIN` is exactly `-2^63`).
const I64_RANGE_BOUND: f64 = 9_223_372_036_854_775_808.0;

/// Whether two constants are the same value. An `Int` and a `Float` match
/// only when the float is that exact integer: `Value`'s own equality rounds the
/// integer to `f64`, which would conflate neighbours past 2^53.
fn constants_equal(
    a: &Value,
    b: &Value,
) -> bool {
    match (a, b) {
        (Value::Int(i), Value::Float(f)) | (Value::Float(f), Value::Int(i)) => {
            f.fract() == 0.0 && *f >= -I64_RANGE_BOUND && *f < I64_RANGE_BOUND && *f as i64 == *i
        }
        _ => a == b,
    }
}

/// Compare two raw (pre-bind) expression trees structurally, ignoring
/// internal `__agg_order_by_placeholder__` variables that the parser
/// appends to aggregate functions.
fn raw_exprs_structurally_equal(
    a: &DynTree<ExprIR<ArcStr>>,
    b: &DynTree<ExprIR<ArcStr>>,
) -> bool {
    fn is_agg_placeholder(node: &ExprIR<ArcStr>) -> bool {
        matches!(node, ExprIR::Variable(v) if v.as_str() == "__agg_order_by_placeholder__")
    }

    fn nodes_eq(
        a: &DynTree<ExprIR<ArcStr>>,
        a_idx: orx_tree::NodeIdx<Dyn<ExprIR<ArcStr>>>,
        b: &DynTree<ExprIR<ArcStr>>,
        b_idx: orx_tree::NodeIdx<Dyn<ExprIR<ArcStr>>>,
    ) -> bool {
        let a_node = a.node(a_idx);
        let b_node = b.node(b_idx);

        let a_children: Vec<_> = (0..a_node.num_children())
            .filter(|&i| !is_agg_placeholder(a_node.child(i).data()))
            .collect();
        let b_children: Vec<_> = (0..b_node.num_children())
            .filter(|&i| !is_agg_placeholder(b_node.child(i).data()))
            .collect();

        if a_children.len() != b_children.len() {
            return false;
        }

        if !expr_ir_eq(a_node.data(), b_node.data()) {
            return false;
        }

        a_children
            .iter()
            .zip(b_children.iter())
            .all(|(&ai, &bi)| nodes_eq(a, a_node.child(ai).idx(), b, b_node.child(bi).idx()))
    }

    fn expr_ir_eq(
        a: &ExprIR<ArcStr>,
        b: &ExprIR<ArcStr>,
    ) -> bool {
        match (a, b) {
            // Constants match when they are equal values, as in C
            // (`SIValue_Compare`): `3` matches `3.0`, `null` matches only
            // `null`, and values of unrelated types never match.
            (ExprIR::Constant(va), ExprIR::Constant(vb)) => constants_equal(va, vb),
            (ExprIR::Variable(va), ExprIR::Variable(vb))
            | (ExprIR::ListComprehension(va), ExprIR::ListComprehension(vb)) => va == vb,
            (ExprIR::FuncInvocation(fa), ExprIR::FuncInvocation(fb)) => fa.name == fb.name,
            (ExprIR::Property(pa), ExprIR::Property(pb)) => pa == pb,
            (ExprIR::Parameter(pa), ExprIR::Parameter(pb)) => pa == pb,
            (ExprIR::Case { has_subject: sa }, ExprIR::Case { has_subject: sb }) => sa == sb,
            (
                ExprIR::Quantifier {
                    quantifier_type: qa,
                    var: va,
                },
                ExprIR::Quantifier {
                    quantifier_type: qb,
                    var: vb,
                },
            ) => qa == qb && va == vb,
            (ExprIR::Reduce(ra), ExprIR::Reduce(rb)) => {
                ra.accumulator == rb.accumulator && ra.iterator == rb.iterator
            }
            (ExprIR::ShortestPath(sa), ExprIR::ShortestPath(sb)) => {
                sa.rel_types == sb.rel_types
                    && sa.min_hops == sb.min_hops
                    && sa.max_hops == sb.max_hops
                    && sa.directed == sb.directed
            }
            (ExprIR::CompiledRegex(ra), ExprIR::CompiledRegex(rb)) => {
                ra.kind == rb.kind && ra.regex.as_str() == rb.regex.as_str()
            }
            // The remaining variants carry no payload, except the graph
            // patterns (`Pattern`, `PatternComprehension`, `NestedPlan`),
            // which are not compared: their anonymous elements get a fresh
            // name per occurrence, so two copies of the same pattern would
            // never compare equal.
            _ => discriminant(a) == discriminant(b),
        }
    }

    nodes_eq(a, a.root().idx(), b, b.root().idx())
}

/// One scope's variables, ordered by id.
/// Whether the bound `var` is the variable the parser wrote as `alias`.
fn denotes(
    var: &Variable,
    alias: &Alias,
) -> bool {
    var.alias.as_ref() == Some(alias)
}

fn sorted_scope_vars(env: &Scope) -> Vec<Variable> {
    let mut vars = env.values().cloned().collect::<Vec<_>>();
    vars.sort_by_key(|v| v.id);
    vars
}

/// Merge `other` into `scope_vars`, keeping for each scope whichever table is
/// longer, so ids minted at `len()` are fresh for both.
fn merge_scope_vars(
    scope_vars: &mut Vec<Vec<Variable>>,
    other: Vec<Vec<Variable>>,
) {
    if scope_vars.len() < other.len() {
        scope_vars.resize(other.len(), vec![]);
    }
    for (scope, vars) in other.into_iter().enumerate() {
        if vars.len() > scope_vars[scope].len() {
            scope_vars[scope] = vars;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::Binder;
    use crate::parser::{ast::Alias, cypher::Parser};
    use std::collections::HashMap;

    /// The bound IR of `query`, rendered with `Debug`.
    fn bound(query: &str) -> String {
        // Binding a call resolves it against the process-global registry.
        let _ = crate::runtime::functions::init_functions();
        let mut parser = Parser::new(query);
        parser.parse_parameters().expect("parse parameters");
        let raw = parser.parse().expect("parse");
        let (ir, _) = Binder::default().bind(raw).expect("bind");
        format!("{ir:?}")
    }

    /// Parentheses group the parse; once bound, `(x)` is the same tree as
    /// `x`, so the optimizer sees the same predicates either way (#3331,
    /// #3187).
    #[test]
    fn parentheses_bind_to_the_same_ir() {
        let same = [
            (
                "MATCH (n:A) WHERE (n.k = 7 AND n.s = 1) RETURN n",
                "MATCH (n:A) WHERE n.k = 7 AND n.s = 1 RETURN n",
            ),
            (
                "MATCH (n:A) WHERE (n.k = 7) AND n.s = 1 RETURN n",
                "MATCH (n:A) WHERE n.k = 7 AND n.s = 1 RETURN n",
            ),
            (
                "MATCH (n:A) WHERE ((n.k = $k) AND ((n.s = $s))) RETURN n",
                "MATCH (n:A) WHERE n.k = $k AND n.s = $s RETURN n",
            ),
            (
                "MATCH (n:A) WHERE (n.k = 7 AND n.s = 1) AND n.t = 2 RETURN n",
                "MATCH (n:A) WHERE n.k = 7 AND n.s = 1 AND n.t = 2 RETURN n",
            ),
            (
                "MATCH (n:A) WHERE n.k = 1 OR (n.s = 2 OR n.t = 3) RETURN n",
                "MATCH (n:A) WHERE n.k = 1 OR n.s = 2 OR n.t = 3 RETURN n",
            ),
            (
                "MATCH (n:A) WHERE NOT (n.k IN ([1, 2])) RETURN n",
                "MATCH (n:A) WHERE NOT n.k IN [1, 2] RETURN n",
            ),
            (
                "MATCH (a), (b) WHERE ((id(a) = 1) AND (id(b) = 2)) RETURN a, b",
                "MATCH (a), (b) WHERE id(a) = 1 AND id(b) = 2 RETURN a, b",
            ),
            (
                "MATCH (a) WHERE ((a)-->()) RETURN a",
                "MATCH (a) WHERE (a)-->() RETURN a",
            ),
            (
                "MATCH (n:A) SET n.v = (n.k + 1) RETURN n",
                "MATCH (n:A) SET n.v = n.k + 1 RETURN n",
            ),
        ];
        for (parenthesised, plain) in same {
            assert_eq!(bound(parenthesised), bound(plain), "{parenthesised}");
        }
    }

    /// Only the wrapper goes: grouping that changes the meaning still does.
    #[test]
    fn parentheses_that_regroup_still_bind_differently() {
        let different = [
            (
                "MATCH (n:A) WHERE (n.k = 1 OR n.s = 2) AND n.t = 3 RETURN n",
                "MATCH (n:A) WHERE n.k = 1 OR n.s = 2 AND n.t = 3 RETURN n",
            ),
            (
                "MATCH (n:A) WHERE n.k - (n.s - n.t) = 0 RETURN n",
                "MATCH (n:A) WHERE n.k - n.s - n.t = 0 RETURN n",
            ),
            (
                "MATCH (n:A) WHERE (n.k < n.s) < n.t RETURN n",
                "MATCH (n:A) WHERE n.k < n.s < n.t RETURN n",
            ),
        ];
        for (parenthesised, plain) in different {
            assert_ne!(bound(parenthesised), bound(plain), "{parenthesised}");
        }
    }

    /// Mixed `Int`/`Float` constants are equal only when the float is exactly
    /// that integer, so ids past 2^53 are not conflated.
    #[test]
    fn constants_equal_compares_mixed_numbers_exactly() {
        use super::constants_equal;
        use crate::runtime::value::Value;

        assert!(constants_equal(&Value::Int(3), &Value::Float(3.0)));
        assert!(constants_equal(&Value::Float(3.0), &Value::Int(3)));
        assert!(!constants_equal(&Value::Int(4), &Value::Float(3.0)));
        assert!(!constants_equal(&Value::Int(3), &Value::Float(3.5)));
        assert!(!constants_equal(
            &Value::Int(9_007_199_254_740_993),
            &Value::Float(9_007_199_254_740_992.0)
        ));
        assert!(constants_equal(
            &Value::Int(9_007_199_254_740_992),
            &Value::Float(9_007_199_254_740_992.0)
        ));
        assert!(!constants_equal(&Value::Int(1), &Value::Float(f64::NAN)));
        assert!(!constants_equal(&Value::Null, &Value::Int(0)));
    }

    /// An unnamed entity is a variable of its own: no name a query can write,
    /// backquoted or not, resolves to it.
    #[test]
    fn unnamed_entities_are_never_a_written_name() {
        for name in [
            "_anon_0",
            "_anonymous",
            "`@anon_0`",
            "`@anon_1`",
            "`@anon_2`",
        ] {
            let ir = bound(&format!("MATCH ({name}:A), (:B) RETURN count(*)"));
            // Two distinct node variables: ids 0 and 1 of scope 0.
            assert!(ir.matches("alias: Some(Named").count() >= 1, "{name}: {ir}");
            assert!(ir.contains("alias: Some(Anon(0))"), "{name}: {ir}");
            let named = name.trim_matches('`');
            assert!(ir.contains(&format!("\"{named}\"")), "{name}: {ir}");
        }
    }

    /// An unnamed entity is resolved through the scope that bound it, and every
    /// mention of it - a path's element list, a later hop's endpoint, a MERGE
    /// or comprehension that reuses it - lands on one variable that the scope
    /// table holds at that variable's own slot, however many scopes
    /// (WITH, CALL bodies, UNION branches, FOREACH) the query crosses.
    #[test]
    fn an_unnamed_entity_is_one_variable_in_its_own_scope() {
        let _ = crate::runtime::functions::init_functions();
        let queries = [
            "MATCH p = ()-[]->()-[]->() RETURN p",
            "MATCH p = (a)-[]->(:B)<-[]-(:C) RETURN p, a",
            "MATCH ()-[]->() WITH 1 AS x MATCH (:B)-[]->() RETURN x",
            "MATCH (a) WITH a MATCH p = (a)-[]->()-[]->() RETURN p",
            "MATCH (a) RETURN a ORDER BY size([(a)-[]->() | 1])",
            "MATCH (a) WITH a ORDER BY [(a)-[]->()-[]->() | 1] RETURN a",
            "MATCH (a) WHERE (a)-[]->() AND ()-[]->(a) RETURN a",
            "MATCH (a) RETURN [(a)-[]->() | [()-[]->(a) | 1]]",
            "MATCH (a) CALL { WITH a MATCH p = (a)-[]->()-[]->() RETURN p } RETURN p",
            "CALL { MATCH ()-[]->() RETURN 1 AS x } MATCH (:B)-[]->() RETURN x",
            "MATCH ()-[]->() RETURN 1 AS x UNION MATCH (:B)-[]->() RETURN 2 AS x",
            "MATCH (a) CALL { WITH a MATCH (a)-[]->() RETURN 1 AS x UNION MATCH ()-[]->(a) RETURN 2 AS x } RETURN x",
            "MERGE p = ()-[:R]->(:B) RETURN p",
            "MATCH (a) MERGE (a)-[:R]->() RETURN a",
            "CREATE p = ()-[:R]->()-[:R]->() RETURN p",
            "MATCH (a) FOREACH (x IN [1] | CREATE (a)-[:R]->()) RETURN a",
            "MATCH (a) FOREACH (x IN [1] | MERGE p = (a)-[:R]->()) WITH a MATCH ()-[]->() RETURN a",
            "MATCH (a) OPTIONAL MATCH (a)-[]->()-[]->() RETURN a",
            "MATCH (a:A) WITH a MATCH (a)-[]->() WITH a MATCH ()-[]->(a) RETURN a",
        ];
        for query in queries {
            let mut parser = Parser::new(query);
            parser.parse_parameters().expect("parse parameters");
            let raw = parser.parse().expect("parse");
            let (ir, scope_vars) = Binder::default().bind(raw).expect(query);
            let text = format!("{ir:?}");

            // Every unnamed mention in the bound IR, as (number, scope, id).
            let mut seen: HashMap<u32, (u32, u32)> = HashMap::new();
            for (at, _) in text.match_indices("alias: Some(Anon(") {
                let rest = &text[at + "alias: Some(Anon(".len()..];
                let number: u32 = rest[..rest.find(')').unwrap()].parse().unwrap();
                let field = |key: &str| -> u32 {
                    let from = rest.find(key).unwrap() + key.len();
                    let len = rest[from..].find(|c: char| !c.is_ascii_digit()).unwrap();
                    rest[from..from + len].parse().unwrap()
                };
                let place = (field("scope_id: "), field("id: "));
                assert_eq!(
                    *seen.entry(number).or_insert(place),
                    place,
                    "{query}: unnamed entity {number} bound twice"
                );
            }
            assert!(!seen.is_empty(), "{query}: expected an unnamed entity");

            // ... each sits at its own slot of its scope's table. (Branches of
            // a UNION bind in tables of their own, merged only by length.)
            for (number, (scope, id)) in seen.into_iter().filter(|_| !query.contains("UNION")) {
                let var = &scope_vars[scope as usize][id as usize];
                assert_eq!(
                    var.alias,
                    Some(Alias::Anon(number)),
                    "{query}: scope {scope} slot {id}"
                );
            }
            // ... and every table is dense: a variable's id is its index.
            for (scope, vars) in scope_vars
                .iter()
                .enumerate()
                .filter(|_| !query.contains("UNION"))
            {
                for (slot, var) in vars.iter().enumerate() {
                    assert_eq!(
                        (var.scope_id as usize, var.id as usize),
                        (scope, slot),
                        "{query}"
                    );
                }
            }
        }
    }
}
