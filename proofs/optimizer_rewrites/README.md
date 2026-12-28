# optimizer_rewrites: which optimizer passes keep the query result, and which do not

This project checks each optimizer pass in `graph/src/planner/optimizer/` against a reference meaning of the plan, and proves which rewrites keep the query result unchanged. It also gives concrete counterexamples where a rewrite changes the answer or makes a working query fail. Every query that goes through the optimizer depends on it. Examples:

- `WHERE` conjuncts are pushed down below joins, sorts and traversals;
- stacked filters are merged;
- `WHERE true`-style filters are removed;
- `id(n) = 5` becomes a NodeByIdSeek;
- a Cartesian product with `a.x = b.x` becomes a hash join;
- anonymous traversal chains are fused;
- an edge nobody reads is collapsed.

The passes for scans and indexes (`select_scan_node.rs`, `utilize_index.rs`) are in [`../optimizer_scan`](../optimizer_scan); only `select_scan_node`'s #2556 chain-rebuild model (`PushPlan.selectScan`) lives here. The full Lean↔Rust mapping (every Lean name next to the Rust `file:line` it models) is in the header of [`FalkorOptimizer.lean`](FalkorOptimizer.lean) and in the header of each file. This README explains *what* is proven and *why it matters*.

## What "correct" means here

The model gives the plan a reference meaning:

- **Rows** are association lists (`Row`).
- **Expressions** follow `eval.rs`: three-valued logic, errors short-circuit, and `AND` is evaluated exactly as the Rust n-ary loop (`eval_andL`).
- **Filter** keeps `true` and drops `false` and `null`.
- **Operators** are list functions: Cartesian product, extend, take, drop, sort.

A rewrite is correct if it keeps the multiset of result rows (and their order where ORDER BY applies), and does not make a query that succeeded start to fail.

That criterion ignores writes. Since 2026-10-20, `PushPlan.lean` also gives the plan a graph state that `CREATE`/`MERGE` of a bare node change (the node count only; label, relationship and attribute writes are not modelled), and states the stronger `EffectSound`: a rewrite keeps the rows **and** the graph state the query leaves behind (the node count). `run_readonly` proves a write-free plan leaves the graph unchanged, so between write-free plans `EffectSound` reduces to the rows criterion and the earlier theorems carry over.

## The questions this project answers

**1. Can a `WHERE` conjunct be pushed down safely?**

- **Below a Cartesian product, yes, into the branch that binds its variables, provided the other branch binds none of them** (`push_cp_left` needs the conjunct covered by the left rows; `push_cp_right` needs the left rows to bind none of its variables).
- **Below Unwind, CondTraverse, Apply and ProcedureCall, yes** (`push_extend`): they keep their input columns.
- **Below Sort, yes:** same rows, still sorted (`push_sort_perm`, `push_sort_sorted`).
- **Below LIMIT or SKIP, no.** It changes which rows the LIMIT keeps (`limit_not_transparent`, `skip_not_transparent`). The exclusion list in `push_filters_down.rs` does not exclude them (`limit_skip_not_excluded`). Rust and C both return the wrong count here, so it is a shared spec bug, not a Rust regression. The only safe case is a conjunct whose verdict is the same on every row (`push_limit_const`).
- **Routing by variable id and scope is sound** (`routesScoped_sound`): it only pushes where the variable is bound.
- **Main inherits `branch_visible_variables`, not bare ids** (`fixed3352_plan`, `fixed3352_rows_kept`).
- **A variable-free conjunct is not pushed into the rows that feed a write** (`main_748_fixed`, `main_997_fixed`).
- **Re-ordering a traversal chain can land an inline filter below the hop that binds its variable** (#2556, in `select_scan_node`): `bug2556_filter_below_binding`.

**2. Is merging two stacked filters exact?**

- **Only if the inner conjunct is evaluated first, and it gives a boolean.** `merge_child_first_row` proves child-first order is exact when the inner conjunct evaluates to `true` or `false` (not NULL, not an error) on the row.
- **On main, the inner conjunct is evaluated first** (`merge_rust_same`), so `MATCH (n:N) WHERE n.v <> 1 MATCH (m:N) WHERE 1/(n.v-1) = 0` returns 15, as C does.

**3. Is removing an always-true filter exact?**

- **Yes** (`constTrue_filter`, `andLoop_drop_constTrue`, `filter_true`, `filter_and_single`). The plan-time constant evaluator is the runtime `eval_node` with no row, so every variable is an error. `constEval_sound` proves that whenever it returns a value, every row gives that value. This holds because no modelled operator swallows a child's error.
- `^` is not constant when an operand is a variable: `x ^ true` is not constant (`pow_var_not_constTrue`), and at runtime it is C's type error (`pow_true_type_error`).
- The rebuilt filter goes through `ExprIR::and_of`, which keeps the verdict, errors included (`flat_passes`, `flat_eval`, `scL_splice`).
- Since #4101, `add_implied_restrictions` appends what each `OR` implies for one input alone (`(a.v = 1 AND b.v = 2) OR (a.v = 2 AND b.v = 1)` gives `a.v = 1 OR a.v = 2` for `a`). The restriction never fails and is true wherever the `OR` is, so the Filter's verdict is unchanged, errors included (`Implied.add_implied_sound`, `implied_holds`, `implied_total`, `implied_reads`). Which inputs receive one (`routing_targets`, the `Skip`/`Limit` and joined-`CartesianProduct` exclusions) is not modelled.

**4. Is the id seek exact?**

- **Yes, for every bound** (since #3017). `idFilter_correct` proves a node is in the seek range iff it satisfies every comparison, for any integer bound (negative ones included: `id(n) > -1` keeps every node, `id_gt_neg_all`; `id(n) <= -1` none, `id_le_neg_none`, where C returns every node, #2266), and `step_no_wrap` that the `+1`/`-1` adjustments never saturate and the range only narrows. A non-integer bound matches nothing (`idFilter_nonint`, `id_eq_null_empty`). Float bounds are proved in [`../optimizer_scan`](../optimizer_scan) (`IdSeek.seek_sound`).

**5. Does the hash join return the same rows as the filter it replaces?**

- **When key equality is Cypher `=`, yes** (`vhj_correct`).
- **Near 2⁵³, no.** The hash key compares integers and floats exactly, while `=` goes through `i as f64`. Two nodes with `x = 9007199254740993` and `x = 9007199254740992.0` give `MATCH (a:L),(b:L) WHERE a.x = b.x RETURN count(*)` → Rust 2, C 4 (`hash_join_drops_row`).

**6. When is a variable "read" by the rest of the plan?**

Several passes collapse an edge, a bound edge or a variable-length path when nobody reads it, using the oracle in `optimizer/references.rs`.

- **Per operator, yes.** `refsNew_complete` proves the oracle reports every read of every IR variant, for plans the planner builds; `refsNew_sound` proves it reports only variables the operator reads or binds (a binder's own variable only keeps a flag on).
- **For fusion, yes.** Fusion checks the whole plan (`anyRead_plug`, `wholeRead_covers`, `fuse_unread_sound`).
- **For the three `reduce_*` passes, no.** They walk ancestors only, so a reader in a sibling subtree is missed: `MATCH (a)-[r]->(b) CALL { WITH r RETURN r.w AS w } RETURN w` → Rust 1 row, C 3 (`main_misses_call_sibling`). The oracle also ignores `sibling_edges` (`refsNew_misses_sibling_edges`).

**7. Do the remaining passes keep the result?**

- `fuse_same_support`: anonymous-chain fusion keeps the set of rows. It collapses paths to (start, end) pairs exactly as C does (`fuse_changes_multiplicity`).
- `fuse_optional_correct`: Optional-over-traverse fusion is column-exact.
- `reorder_perm`, `reorder_preserves`: `reorder_labels` cannot change results.
- `reduce_count_correct`: `reduce_count` returns the label cardinality of the graph at plan time.
- `absorb_correct`: absorbing edge-only conjuncts into a variable-length traverse keeps the rows, under the per-edge reading of `r.w` that both engines use.
- `applyAll_sound`: if every pass preserves a relation, `optimize` as a whole does.

## The headline theorems

| Theorem | In plain words | File |
|---|---|---|
| `push_cp_left`, `push_cp_right`, `push_extend`, `push_sort_perm` | Push-down is exact below CP, per-row operators and Sort, for conjuncts that do not error (`NoErr`) | `Basic.lean` |
| `merge_child_first_row` | Merging stacked filters is exact when the inner conjunct runs first | `Basic.lean` |
| `merge_rust_same` | The merge (`mergeRust`, child first) gives the stacked outcome when the inner verdict is boolean | `Basic.lean` |
| `constEval_sound`, `constTrue_filter`, `andLoop_drop_constTrue` | The plan-time constant verdict is the runtime verdict on every row, so removing a constant-true filter or conjunct is exact | `ConstEval.lean` |
| `flat_passes` | Rebuilding a filter with `and_of` gives the same verdict, errors included | `AndOf.lean` |
| `add_implied_sound`, `implied_holds`, `implied_total`, `implied_reads` | Appending a disjunction's implied restriction (#4101) keeps the Filter's verdict, errors included; the restriction never fails and reads only its input | `Implied.lean` |
| `refsNew_complete`, `refsNew_sound` | The "is this variable read?" oracle is exact per operator | `References.lean` |
| `fuse_unread_sound` | Fusion's whole-plan check sees every reader | `References2.lean` |
| `mem_unreadByAncestors` | `unread_by_ancestors` (#3468, shared by the three `reduce_*` passes) picks exactly the nodes whose alias no ancestor reads | `References2.lean` |
| `idFilter_correct`, `step_no_wrap`, `idFilter_nonint` | The id seek is exact for every integer bound; a non-integer one matches nothing | `Passes.lean` |
| `vhj_correct` | The hash join equals Filter(=) over CP when key equality is `=` | `Passes.lean` |
| `fuse_same_support`, `fuse_optional_correct` | Traversal fusion keeps the rows | `Passes.lean` |
| `reorder_preserves`, `reduce_count_correct` | `reorder_labels` and `reduce_count` are exact | `Passes.lean` |
| `routesScoped_sound` | Push-down routing by `(id, scope)` only pushes where the variable is bound | `Passes.lean` |
| `applyAll_sound` | Pass-by-pass correctness gives correctness of `optimize` | `Sequence.lean` |
| `absorb_correct` | Absorbing edge filters into a var-length traverse keeps the rows (per-edge reading) | `Sequence.lean` |
| `replaceHJ_eq` | `replace_cartesian_with_hash_join`'s early return (no `Filter` over a `CartesianProduct`) gives the same plan as the full rebuild | `Sequence.lean` |

### How `push_cp_left` is proved

1. **Model the rows and the product.** `cp xs ys` is every left row extended with every right row, in order: `xs.flatMap (fun x => ys.map …)`.
2. **Model the filter.** `passB p` is the Filter verdict for conjunct `p`: keep only on `true`.
3. **State the precondition.** `Covers p xs` says every variable `p` reads is bound by the left rows. `eval_congr` proves an expression depends only on the variables it mentions, so evaluating `p` on a combined row gives the same verdict as on its left half.
4. **Induct on the left rows.** For each left row, either `p` holds and every combined row passes, or it fails and none does. That is exactly filtering the left side first.

The theorem needs no hypothesis about other Rust code. The one assumption to watch is about errors. `passB` reads an error as "drop the row", and `filterRows_noErr` connects it to the real, error-propagating Filter only under `NoErr` (the conjunct never errors on those rows). Pushing into one branch evaluates the conjunct even when the other branch is empty, so a conjunct that can raise an error may make a query fail that did not before (see [What the model does not cover](#what-the-model-does-not-cover)).

## Bugs found

Each bug has a Rust repro (`cargo test -p graph --test lean_optimizer_rewrites`, not committed) and was compared live against the C module (see [`../FINDINGS.md`](../FINDINGS.md)).

| # | Theorem (counterexample) | What it means | Status |
|---|---|---|---|
| 1 | `limit_skip_not_excluded`, `limit_not_transparent`, `skip_not_transparent` | A filter is pushed below LIMIT/SKIP: `… ORDER BY n.v LIMIT 2 MATCH (m:N) WHERE n.v > 1 RETURN count(*)` → 10 (openCypher 5) | **Open**, shared with C |
| 5 (W2-rewrites-3) | `hash_join_drops_row` | The hash join drops Int/Float pairs near 2⁵³: 2 rows where C gives 4 | **Open** |
| 7 | `main_misses_call_sibling`, `refsNew_misses_sibling_edges` | An edge read outside the traverse's ancestors is collapsed (#2896, W2-traverse-1) | **Open** (PR #2918 not merged) |
| #2556 | `bug2556_filter_below_binding`, `bug2556_t_seeded`, `bug2556_plan` (property `KeepsFiltersBound`) | `… WITH collect(x) AS fs UNWIND fs AS f MATCH (f)<-[:HAS_CREATOR]-(post:Post), (post)-[:HAS_TAG]->(t:Tag {id:100}), (post)-[:HAS_TAG]->(tag:Tag) RETURN count(post)`: `select_scan_node` picks `t` as the best endpoint, seeds it into `initial_bound` although the outer `Unwind` child is kept and no scan for `t` is built, and places `t.id = 100` after the first hop, before `t` is bound. Rust 0, C 3 (the issue's query: a type error). Not `push_filters_down` (`bug2556_push_not_cause`); `bug2556_fixed` gives the C plan | **Open** |

Shared with C, not Rust regressions: `reduce_count` bakes the count at plan time, so a count after a write in the same query reads 0 (`reduce_count_stale`); fusion returns one row per (start, end) pair (`fuse_changes_multiplicity`).

`refsNew_complete` also assumes `PlanInv`: inline property maps have already been turned into Filters. That is proven in [`../planner_build`](../planner_build) (`planMatch_stripped`), but the two projects are not linked, so here it is a stated assumption.

## Files

| File | What's in it |
|---|---|
| `FalkorOptimizer.lean` | The report header and imports |
| `Basic.lean` | Rows, `Val`, `eval` (three-valued, errors, `^`), Filter, push-down below CP/extend/Sort/Limit, filter merge, `eliminate_true_filters` |
| `ConstEval.lean` | The plan-time constant evaluator and its soundness (`constEval_sound`) |
| `AndOf.lean` | `ExprIR::and_of`: splicing an AND into an AND keeps the runtime value |
| `Implied.lean` | `add_implied_restrictions` / `implied_restriction` / `cannot_fail` (#4101): the implied restriction of an `OR` for one input |
| `Helpers.lean` | Syntactic helpers: parameters, variable references, count extraction, fusion preconditions, Project/Aggregate outputs |
| `Passes.lean` | Fusion, optional fusion, the id seek, `reduce_count`, `reorder_labels`, hash join, push-down routing and the exclusion list |
| `References.lean` | The "is this variable read?" oracle (`refsNew`) and the PR #2918 walk |
| `References2.lean` | The tree walks: ancestors only for the `reduce_*` passes, whole plan for fusion |
| `Sequence.lean` | `optimize` sequencing, the tree rebuilds (`rebuild_with_hash_joins`), edge-filter absorption |
| `CallBoundary.lean` | Push-down across the `CALL {}` entry projection (namespace `Pr2845`): the Case-2 walk stops at a two-child `Optional` (#3281) |
| `PushPlan.lean` | Gap closed 2026-10-20: push-down on a plan tree with graph writes (only creating a bare node, which bumps the node count; labels, relationships and attributes are not written) and main's id-only routing; `EffectSound` (rows and node count kept), `RowSound`. Also `select_scan_node`'s chain rebuild and `KeepsFiltersBound` (#2556) |
| `IndexSeek.lean` | `replace_cartesian_with_index_seek` (#3889): the `UNWIND range(..)` row estimate `unwound_len` (`rangeEst_exact`, `rangeEst_upper`; no estimate from 2^64, `usize::try_from`) |
| `SeekSyntax.lean` | The syntactic walks of `replace_cartesian_with_index_seek` on a tree of tags: `conjuncts`, `has_non_deterministic`, `may_fail`, `reads_node_bare`, `min_label_count` (`hasNonDet_iff`, `mayFail_iff`, `readsBare_iff`, `minLabelCount_spec`), and `mayFail_noErr`: an And-free expression `may_fail` rejects raises no error |
| `SeekRows.lean` | Row algebra for it: `cpN` (n-ary product), `Eqv`/`Bag` (rows up to column order and row order), `bag_cp_swap`, `passB_andL` (the verdict of an AND with no erroring conjunct is the conjunction of the verdicts) |
| `SeekRewrite.lean` | `replace_cartesian_with_index_seek` (#3889): the plan fragment, `scan_chain`, every decision of `try_seek_rewrite` with the graph/index/cost answers as an `Oracle`, `build_sound` (the rewritten plan produces the same rows as `Filter -> CartesianProduct`, as a bag, whatever the oracle answers), the post-order restart loop (`seekLoop_sound`), `estimate_rows` and `is_point_lookup` |
| `Pinned.lean` | Facts mutation testing found no other theorem checked |
| `-- RUST` comments | The coverage rows: one per Rust function, above the Lean that covers it, with its bucket and theorems |

The project has no Lake dependencies.

## Coverage

The project has 102 coverage rows:

| Bucket | Rows |
|---|---|
| PROVEN | 60 |
| NOT COVERED | 42 |

- **PROVEN:** every production function in the optimizer files this project owns. The five planner helpers in `optimizer/mod.rs` added by the var-length anchor change (#2558: `collect_expr_scoped_variables`, `collect_single_variable_conjuncts`, `walk`, `endpoint_scan_score`, `walk_scans_to_endpoint`) are proven in `planner_build` (`Anchor.lean`), next to the `plan_match` model that uses them.
- **NOT COVERED:** test or benchmark code only. 16 rows are `#[cfg(test)]` plan-shape unit tests in `reduce_bound_edge.rs` and `reduce_var_len_path.rs`. 26 rows are the GraphBLAS `*_bench.rs` harnesses, listed here only so `bash proofs/coverage.sh` can exclude them.

## Open PRs touching these files

- #2918: `variable_read_outside` for the three `reduce_*` passes (its per-operator oracle is superseded by `references.rs`): modelled as `readOutside` (`readOutside_iff`); would fix the sibling part of bug 7 (`main_misses_call_sibling`).
- #3092: `collect_subtree_variables` stops at Project/Aggregate (their outputs only) instead of `get_variables` of the whole subtree, the same direction as the Apply-left routing of `branch_visible_variables`; `mem_subtreeIds` describes origin/main.
- #3100: exports `ir_references_variable` for the planner's CP-correlation check (planner bug 2); no change to the oracle itself.
- #3054: `reduce_expand_into` removes a collapsed (no longer emitted) edge from its siblings' `sibling_edges` uniqueness lists (`forget_sibling_edge`); the emit-flag decision (`refsMain`) is unchanged.

## Suspected, unconfirmed

- `utilize_node_by_id.rs` `optimized_plan.node(idx).parent().unwrap()` panics on a root scan (`root_scan_has_no_parent`); no known query reaches it, since validation rejects `CALL db.labels() YIELD label MATCH (n)` (planner_build `call_then_match_rejected`). Hazard only.
- Filters on zero-variable conjuncts (`rand() < 0.5`) are pushed into every CP/Apply branch.
- Pushing into one CP branch evaluates the conjunct even when the other branch is empty, so a query can start to error (`push_cp_left` needs `NoErr`); observed on C (`MATCH (n:P),(m:Missing) WHERE 1/(n.v-n.v)=0`: C errors, Rust 0).
- `absorb_edge_filters_into_vlt` treats `WHERE r.w = 1` on a var-len list as per-hop (C semantics); unabsorbed Rust errors on `r.w` over a Path, so absorption turns an error into rows; `size(r) = 2` and `all(x IN r …)` are also absorbed per-hop and error on both engines.
- `MATCH ()-[r]-() RETURN count(r)` counts each edge once on both engines (openCypher: twice).

## What the model does not cover

- Row values are a four-constructor `Val`. Floats, lists, maps and nodes are abstract. Hash-join numbers use an explicit `toF`, exact on `[0, 2⁵⁴]`.
- The Filter operator is vectorized in Rust; the model evaluates row by row. The AND test queries agree with it.
- Laziness is not modelled: a LIMIT above that stops upstream errors early.
- Unbound variables read as NULL in the model. In Rust they are resolved by id, which is how id-only routing reads the outer `o1`.
- Tree rewrites (index bookkeeping, `take_out`, `prune`) are modelled as the algebraic identity they perform, not as tree mutations. `rebuild_with_hash_joins` re-processing is bounded by fuel; the Rust relies on each rewrite consuming one conjunct.
- `absorb_correct` assumes the per-edge reading of an edge-only conjunct. That is C's semantics and Rust's after absorption; openCypher would reject `r.w` on a list.
- Pushing into one CP branch evaluates the conjunct even when the other branch is empty, so an erroring conjunct can make a query fail. This is outside the push-down theorems; C shows the same behaviour.

## Build and check

```bash
(cd proofs/optimizer_rewrites && lake build)   # this project
bash proofs/lean_ci.sh optimizer_rewrites    # build + no sorry/admit/native_decide/unmarked axiom
bash proofs/coverage.sh                      # repo-wide coverage report
```

**When you change a pass in `graph/src/planner/optimizer/` (other than `utilize_index.rs` and, apart from its #2556 chain rebuild modelled in `PushPlan.lean`, `select_scan_node.rs`), or `references.rs`:**

1. Find the function's `-- RUST` comment in the Lean files.
2. Update its Lean model to match.
3. Re-run the build.

If a theorem stops holding, either the change introduced a bug or the theorem needs a new hypothesis. Either way, say which in the PR. A fix for one of the open bugs should turn its counterexample into a `pre<PR>_` history theorem and add the matching correctness theorem.

## `replace_cartesian_with_index_seek` (#3889, #3963)

`build_sound` is CONDITIONAL (the three `try_seek_rewrite` / `try_rewrite_at` / `replace_cartesian_with_index_seek` rows): `Cond` assumes no conjunct raises on a row of the new scan's input (the pass guards this with `safe_key`, `safeKey_noErr`), the CP branches bind disjoint variables, and the branch's own filters read none of the feeders' variables (the planner's CP invariant, as for `push_cp_right`). The rows are the same as a bag, not as a sequence: the feeders become the outer loop. `Expr` now has `OR` (`orStep`, `Basic.lean`, with `ConstEval`/`SeekSyntax` extended) and `safeKey` has the Rust's `Or`-root clause. The error case is stated on its own: `seek_error_original`/`seek_error_rewritten` show a nested `AND`/`OR` conjunct (which `may_fail` does not list, `andFree` is false for it) is evaluated first by the rewrite and raises a type error where the original's branch filter drops the row first and returns no rows. Live probes (Rust, with and without the index, and C) of `p.z = 99 AND (p.k = e.x AND e.y)` all raised the same type error in the single-MATCH form the seek does not fire on, and the two-MATCH form took the hash join, so the divergence is not reproduced end to end.
