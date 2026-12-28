# optimizer_scan: how FalkorDB picks the scan that starts a MATCH

This project proves that the optimizer passes which choose how a pattern is scanned return the same nodes as the plain plan they replace. It also gives concrete counterexamples where they do not. Every `MATCH` goes through these passes:

- **`select_scan_node`** picks the node to start from and the order to walk the hops.
- **`utilize_index`** replaces `Filter → NodeByLabelScan` with a range-index scan when a range index covers the property (`utilize_index.rs` handles range indexes only; fulltext scans are planned separately, by the procedure call, and are not part of this project).
- **`utilize_node_by_id`** turns `WHERE id(n) = 5` (and `<`, `>`, …) into a NodeByIdSeek.
- **`reorder_labels`** puts the cheapest label first.

It also covers the runtime pieces these rewrites hand their work to: `Runtime::evaluate_id_filter`, `NodeByIndexScanOp` (its index answer and its checked-scan fallback) and the exact-answer contract of the index (`build`, a RediSearch-shaped model of what a served query returns). The other optimizer passes are in [`../optimizer_rewrites`](../optimizer_rewrites). The full Lean↔Rust mapping (every Lean name next to the Rust `file:line` it models) is in the header of [`OptimizerScan.lean`](OptimizerScan.lean). This README explains *what* is proven and *why it matters*.

## What "correct" means here

A plan is a membership test on nodes: each scan yields a node at most once, and a hop chain is the conjunction of its hops. A rewrite is correct if it selects exactly the nodes that `Filter → NodeByLabelScan` (or `Filter → AllNodeScan`) selects under Cypher's three-valued comparison, where only `true` keeps a row.

## The questions this project answers

**1. Does an index scan return the same nodes as the filter it replaces?**

- **On the shapes the proof covers, yes.** `utilize_sound` is the headline. It covers a single-label scan whose property values are Null, Int or String, and filters built from `n.k op literal`, `literal op n.k`, `n.k IN [literals]` and unindexable conjuncts, combined by AND or OR, including (since #4101) an OR of them as a conjunct of an AND, which `served_disjunction` adds to the index query. For those, the rewritten plan selects exactly the nodes the original plan does.
- **The scan the rewrite builds keeps the rows the query holds on.** `NodeByIndexScanOp::next` (and `EdgeByIndexScanOp::next`) answer from the index, or, when `can_utilize_index` refuses the evaluated query (a date or an integer past 2^53, an `IN` list that is empty after the runtime drops its `NULL`s or that holds a member no kind holds, a point query's non-point centre), scan the label and keep the entities `Runtime::node_holds` / `relationship_holds` accept, i.e. `IndexQuery::holds`. `Plan.idxScan` models exactly that (`qholds` is `IndexQuery::holds`, with `raises` and `holds_values`; `inListItems` is the `InList` arm of `evaluate_index_query`). Before #3751 the fallback was every node of the label and only the kept Filter checked it; main's fallback also covers a Filter the planner dropped. `tryPushdown_holds` (with `pushAnd_holds`, `pushOr_holds`, `servedDisj_holds`, `conjScan_holds`, `trySingle_holds`, `holds_merge` in `IndexHolds.lean`) proves whatever `try_filter_pushdown` pushes is accepted by `qholds` on every node the filter accepts, so the fallback cannot lose a row; `utilize_sound` and `utilize_sound_ac` are re-proved with it. `idxScan_rows` / `idxScan_buildOp_rows` state the strengthening: the scan yields exactly the nodes of its labels that satisfy the query, whether or not the index serves it.
- The building blocks are proven one by one: `sel_eq` (equality), `sel_range` (one- and two-sided ranges), `sel_inList` (`IN`; the list reaches the index whole as `IndexQuery::InList`), `sel_and2` (an index AND is the intersection), `sel_merge` (merging range conditions), and `pushAnd_spec`/`pushOr_spec` (the AND and OR branches of `try_filter_pushdown`), and `servedDisj_spec`/`conjScan_spec` (an OR conjunct of an AND, #4101). `tryPushdown_or_one_label` proves that an OR is served only when every disjunct is served on one label (#4101).
- **Outside those shapes, no.** Each hypothesis of `utilize_sound` is there because the `IndexCex.lean` examples break the result without it: a computed constant ≥ 2⁵², a computed left side of `IN`, a list of properties on the right of `IN`, two labels, Bool or Date values. See [Bugs found](#bugs-found).

**2. Does the id seek return the same nodes as `WHERE id(n) …`?**

- **Yes, for every bound, on any well-formed graph** (since #3017). `seek_sound` (hypothesis: `g.wf`) proves `NodeByIdSeek` equals `Filter(id(n) op v …)` over `AllNodeScan` on every well-formed graph (`node_count` counts the live ids), including one that never held a node, for any operand: negative or huge integers, floats, NaN, null and other types (`id_gt_neg_all`, `id_le_neg_none`, `id_nonint_bounds`).
- A float bound is modelled by its `(first_id_ge, last_id_le)` pair; `cypherHolds_bounds` proves that pair decides every comparison. `firstIdWhere_spec` / `firstIdWhereRust_iff` prove the binary search `first_id_where` returns the least id where a monotone predicate holds. The `f64` fast paths of `first_id_ge`/`last_id_le` (`ceil`/`floor` below 2⁵³) are not modelled (no IEEE `f64` in core Lean).
- `step_some`, `step_none` and `step_nonempty` prove each arm of `evaluate_id_filter` keeps exactly the ids that satisfy it, that the `min > max` check is exact, and that the range only narrows; `fold_bounds` that the final `min as u64 ..= max as u64` casts are exact.
- On a graph that never held a node, no range is returned when `node_count() == 0` (`empty_graph_seek_none`).

**3. Does reordering the hops keep the rows?**

- **Yes.** `swap_holds` proves reversing a hop and flipping its `transposed` flag tests the same edge. `order_sound` and `pick_perm` prove the greedy hop ordering keeps every hop exactly once, correctly oriented. `run_perm` proves the order of the tests does not change the selected rows.
- `vl_reverse_sound` proves reversing a variable-length leaf binds the same (start, end) pairs.

**4. Is every filter placed after the variables it reads are bound?**

- **If the starting set of bound variables is honest, yes.** `place_wellScoped` and `runScoped_wellScoped` prove filter re-placement is sound **exactly when** the seed set only contains variables that really are bound. `salvage_wellScoped` covers filters re-attached above a re-ordered chain, assuming those filters read only variables the chain binds. `Salvage.lean` models what `filters_of` returns and the variables each filter reads: `premise_of_spine` gives a sufficient condition for the assumption (the scan subtree's filters read only the scanned node and the `Argument`'s variables; the converse is not proved), and the assumption **fails on main** for one concrete tree, a pruned `Filter → NodeByLabelScan → Unwind` (`premise_fails`, `salvage_loses_row`, whose filter is the equality `b.v = k` over a property store).
- **On main, pruning the scan's `Unwind`/`WITH` child loses rows: a salvaged filter can read an unbound variable, or the child's multiplicity is gone (#2972, fixed by open PR #3099).** `WITH 1 AS k MATCH (b:B) WHERE b.v = k MATCH (b)-[:H]->(c:C) RETURN count(*)` returns 0 where C returns 1: the pass prunes the scan's `Unwind`/`WITH` child with the scan but keeps the filter that reads `k`. `UNWIND [1,1] AS k MATCH (b:B) WHERE b.v = 1 MATCH (b)-[:H]->(c:C) RETURN count(*)` returns 1 where C returns 2 (its filter reads no variable, but the `Unwind` is gone from the plan).
- **On main, the seed is not always honest.** `select_scan_node` adds the start node to the seed even when it keeps an outer child and builds no scan for it. So `MATCH (b:A) WITH b LIMIT 1 MATCH (b)<-[]-(d)-[:R]->(c {v:1})-[:R]->(z) RETURN count(*)` returns 0; C returns 1.

**5. Do `reorder_labels` and the primary-label choice keep the scan?**

- **Yes.** `reorderLabels_sound` proves reordering labels cannot change the result. `withPrimary_sound` and `primary_split` prove scanning the indexed label first and checking the rest equals checking the full label set.

## The headline theorems

| Theorem | In plain words | File |
|---|---|---|
| `utilize_sound` | On single-label scans with Null/Int/String values and the listed filter shapes, the index rewrite selects exactly what the filter does | `IndexPipeline.lean` |
| `sel_eq`, `sel_range`, `sel_inList`, `sel_and2`, `sel_merge` | The pieces: equality, ranges, `IN`, AND, merged ranges | `IndexSound.lean` |
| `trySingle_spec`, `pushAnd_spec`, `pushOr_spec`, `servedDisj_spec`, `conjScan_spec` | Each branch of the index pushdown selects the right condition | `IndexSound.lean`, `IndexPipeline.lean` |
| `tryPushdown_or_one_label` | An OR is served only when all its disjuncts are served on one label (#4101; fixes C6) | `IndexPipeline.lean` |
| `tryPushdown_holds`, `idxScan_rows`, `idxScan_buildOp_rows` | The pushed query is accepted by `IndexQuery::holds` on every node the filter accepts; the index scan yields exactly the label's nodes that satisfy the query, served by the index or by the declined-scan fallback (#3751) | `IndexPipeline.lean`, `IndexHolds.lean` |
| `edge_utilize_sound` | EdgeByIndexScan plus the bound-endpoint filter equals Filter → CondTraverse | `EdgeInline.lean` |
| `distance_sound`, `distScan_bare` | A `distance()` index scan (node or edge, #2527) is sound, the Filter is always kept, and only the bare property is pushed | `EdgeInline.lean` |
| `utilizeIndex_sound`, `tryIndexRewrite_sound` | The whole `utilize_index` driver, including its fixed-point loop, preserves results | `Cleanup.lean` |
| `overPending_sound` | Over `IncludePending` the kept Filter makes the index scan exact for any set of pending writes | `Cleanup.lean` |
| `prune_sound` | Dropping the AllNodeScan child of an edge index scan keeps the edges | `Cleanup.lean` |
| `seek_sound` | NodeByIdSeek equals the id filter on every well-formed graph (empty included), for every bound | `IdSeek.lean` |
| `utilize_param_sound`, `needsPost_param`, `needsPost_var`, `hitSel_inList`, `param_needs_confirm` | `n.k IN $p` drops its Filter (#4198) and still selects exactly what the filter does, for any parameter, because a served hit that only shares a `Bool` key is dropped by `confirms_hit` (`hitSel`); a variable bound elsewhere keeps its Filter | `IndexPipeline.lean`, `Index.lean` |
| `needsPost_or_ac`, `tryPushdown_or_ac_keeps_filter` | An `OR` holding an array probe `x IN n.prop` keeps the Filter (`needs_post_filter`, #3751; W9-scan-1 fixed) | `IndexArray.lean`, `Index.lean` |
| `firstIdGe_spec`, `lastIdLe_spec` | `first_id_ge` / `last_id_le`: `(i as f64) >= f ↔ first_id_ge(f) <= i` and `(i as f64) <= f ↔ i <= last_id_le(f)` for every `i64` id and every (non-NaN, for `last_id_le`) `f64`, fast path and search alike; the IEEE facts are the hypothesis structure `Ieee` | `FloatBounds.lean` |
| `firstIdWhere_spec` | `first_id_where` finds the least id where a monotone predicate holds | `IdSeek.lean` |
| `empty_graph_seek_none` | A graph that never held a node seeks nothing | `IdSeek.lean` |
| `order_sound`, `run_perm`, `swap_holds` | Hop ordering and orientation keep the rows | `ScanOrder.lean` |
| `place_wellScoped`, `salvage_wellScoped` | Filters are placed after their variables are bound, given an honest seed | `ScanOrder.lean` |
| `reorderLabels_sound`, `withPrimary_sound` | Label order and the primary-label choice cannot change a scan | `ScanOrder.lean` |
| `score_bound_dominant` | A bound endpoint is never outscored as the start node | `ScanTree.lean` |
| `vl_reverse_sound` | Reversing a var-length leaf binds the same pairs | `ScanTree.lean` |

### How `utilize_sound` is proved

1. **Model the values and the index.** A node has labels and properties. Values are Null, Int, String, plus Bool and Date for the counterexamples. `Faithful n` says every stored value is Null, Int or String. Literals must be `goodV`: a String, or an Int the index can store without losing precision (`lossy` excludes the large ones).
2. **Model RediSearch as definitions.** `build` turns an index query into a node predicate: numeric range, exact tag, lexical range, union skips null, intersection is null on null. These are *definitions* of what RediSearch does, not proven against RediSearch.
3. **Model the rewrite.** `utilize` follows `utilize_index.rs`: `trySingle` for one atom, `pushAnd` and `pushOr` for AND and OR (`pushAnd` runs over the position-tagged conjuncts with ORs last and serves an OR conjunct through `servedDisj`, as #4101 does), `mergeRange` for two bounds on one property. `reference` is the original `Filter → NodeByLabelScan`.
4. **Split on the filter shape.** `goodF` lists the allowed shapes; AND additionally excludes a strict string bound. For a node without the label both sides are false. For a node with it, each atom reduces to one of the `sel_*` lemmas, and AND and OR reduce to `pushAnd_spec` and `pushOr_spec`.
5. **Hypotheses.** `goodF` and `Faithful` are real restrictions, and each one is needed: the counterexamples in `IndexCex.lean` break the theorem when it is dropped. The strict-string-bound exclusion could now be weakened.

## Bugs found

Each bug has a Rust repro (`cargo test -p graph --test lean_optimizer_scan`, not committed; `bug_*` tests fail today by design). Index repros need RediSearch, so they run live in [`repro.py`](repro.py) against a Rust module and a C module (see [`../FINDINGS.md`](../FINDINGS.md)).

| # | Counterexample | What it means | Status |
|---|---|---|---|
| W2-scan-6 (#2972) | `Salvage.premise_fails`, `salvage_loses_row`, `rebuilt_drops_unwind` | The pass prunes a planner scan whole but salvages only its `Filter`s and `Argument` leaf, so an `Unwind`/`WITH` child is lost: `WITH 1 AS k MATCH (b:B) WHERE b.v = k MATCH (b)-[:H]->(c:C) RETURN count(*)` returns 0 (C 1); `UNWIND [1,1] AS k MATCH (b:B) WHERE b.v = 1 MATCH (b)-[:H]->(c:C) RETURN count(*)` returns 1 (C 2) | **Open**, fix in PR #3099 |

The `IndexCex.lean` examples also reproduce bugs owned by [`../index_layer`](../index_layer) (the folded `date()`, `IN [.., date()]` and multi-label AND cases, formerly C3/C5/C9, are fixed by #3751 and their counterexamples removed; C6 fixed by #4101); Bool/Int conflation (C1, shared with C).

- `evaluate_id_filter` stops at the first empty conjunct, so an evaluation error in a later conjunct's expression is masked (not modelled: the model's operands are already evaluated). A non-integer bound no longer errors (#3017).

**Hazard, not a confirmed bug:** `utilize_node_by_id` calls `parent().unwrap()` on the scan it rewrites. W4-plan-4's repro (`CALL db.labels() YIELD label MATCH (n)`) is rejected by validation, but the `unwrap` remains. [`../optimizer_rewrites`](../optimizer_rewrites) models it as `root_scan_has_no_parent`.

There are no CONDITIONAL rows in this project.

## Files

| File | What's in it |
|---|---|
| `OptimizerScan.lean` | The report header and imports |
| `IdSeek.lean` | `get_id_filter`, the flip table, `first_id_where` (`firstIdWhere`), `evaluate_id_filter` (`bounds`, `step`, `fold`, `evalIdFilter`, `evalIdFilterMain`), `seek` vs `reference`, `seek_sound`, the id-seek examples |
| `Index.lean` | The value and node model, index encoding, query nodes (`build`), `utilize_index`'s helpers and rewrite (`utilize`); `can_seek_index`/`seek_index_label` (#3889: `canSeek_iff`, `seekLabel_sound`) |
| `IndexSound.lean` | `sel_*` lemmas for each query node, `trySingle_spec` |
| `IndexHolds.lean` | The conjunct shapes (`goodConj`, `goodAC`, `okA`, `goodFAC`), and the fallback's contract: `qholds` accepts whatever the pushdown pushes (`trySingle_holds`, `holds_merge`, `pushOr_holds`, `servedDisj_holds`, `conjScan_holds`, `pushAnd_holds`), `idxScan_rows`, `idxScan_buildOp_rows`, and a lossy-integer example where the scan declines |
| `IndexPipeline.lean` | The AND/OR pushdown, `goodF`, `tryPushdown_holds`, and the headline `utilize_sound` |
| `IndexCex.lean` | The `decide`d counterexamples C1–C11 (namespace `Cex`) |
| `EdgeInline.lean` | Edge index scans, `distance()` scans, `NodeByIndexScanOp`, the inline-attribute path as history |
| `Cleanup.lean` | BFS walkers, `prune_all_node_scan_child`, `add_to_labels_filter`, the fixed-point driver, `IncludePending` handling, `utilizeIndex_sound` |
| `ScanOrder.lean` | Hop orientation and ordering, filter placement (`place`, `runScoped`), `reorder_labels`, the primary label |
| `ScanTree.lean` | `select_scan_node` helpers on a path-addressed tree: endpoint scores, `make_scan_subtree`, `filters_of`, `select_var_len_scan_node` |
| `Pinned.lean` | Facts mutation testing found no other theorem checked |
| `repro.py` | Live repros for the index bugs, Rust vs C |
| `-- RUST` comments | The coverage rows: one per Rust function, above the Lean that covers it, with its bucket and theorems |

The project has no Lake dependencies.

## Coverage

The project has 75 coverage rows: `select_scan_node.rs`, `utilize_index.rs`, `utilize_node_by_id.rs`, `reorder_labels.rs` and four functions of `runtime.rs` (`NodeByIndexScanOp` is covered by `ops_traverse`, `Index::query` by `index_layer`/`native_index`; their behaviour that the rewrites rely on is modelled here as `Plan.idxScan`, `canUtilize` and `qholds`, not as rows).

| Bucket | Rows |
|---|---|
| PROVEN | 75 |

- `build` / `idxSel`, a support model, not a target function: the exact-answer contract of a served index query (numeric range, exact tag, lexical range, union, intersection), used by `sel_eq`, `sel_range` and `sel_and2`. It has the shape of the RediSearch query builder; main's Range kind is the native index, whose own contract is proved in [`../native_index`](../native_index) (`query_column`'s three outcomes, `ScanNew.lean`). Here the only refusal is `can_utilize_index`: a decline by the engine itself (`query_column` returning `None`: no column, a shape no kind serves) is the same checked scan, and is modelled there.

## What the model does not cover

- Bound sets are keyed on the variable id alone, as the Rust keys them (`HashSet<u32>`, `select_scan_node.rs:979-986`, `:1185`); a variable's `scope_id` never reaches the placement test.
- Floats, NaN, ±0, Point/geo values, maps and parameters are not modelled. Strings are numeric codes, and RediSearch's lexical order is taken to be Cypher's string order (the TAG encoding is not order-preserving; see [`../index_layer`](../index_layer) bug 7).
- The index engine's query semantics (`build`) are definitions, not proven against RediSearch or the native index; the checked-scan fallback (`qholds`) does not depend on them. Model values have no floats or points, so `qraises` has no `Point` arm and a point query's fallback is not modelled; the scan's still-building-column arm (`ScanFilter`) is `native_index`.
- Stored integers ≥ 2⁵³ (rounded to f64 on write) are treated as exact.
- `firstP` searches depth first and the Rust `extract_attribute_from_subtree` breadth first. They agree on every subtree used here (one property per depth).
- Scan selection is proven in a row-set model. Which operator binds a variable is modelled only for filter placement (`runScoped`). `CondTraverseOp` expansion, `IncludePending`, `Argument`, var-length traversal and the endpoint *scores* (cost only) are not modelled.
- `prune_sound` assumes the pruned AllNodeScan is a leaf. The Rust prunes the whole subtree; no live query was found where it is not a leaf.

## Build and check

```bash
(cd proofs/optimizer_scan && lake build)       # this project
bash proofs/lean_ci.sh optimizer_scan        # build + no sorry/admit/native_decide/unmarked axiom
bash proofs/coverage.sh                      # repo-wide coverage report
venv/bin/python proofs/optimizer_scan/repro.py   # live index repros (Rust on 18200, C on 18201)
```

**When you change `select_scan_node.rs`, `utilize_index.rs`, `utilize_node_by_id.rs`, `reorder_labels.rs`, `node_by_index_scan.rs`, `evaluate_id_filter` or `first_id_where`:**

1. Find the function's `-- RUST` comment in the Lean files.
2. Update its Lean model to match.
3. Re-run the build.

If a theorem stops holding, either the change introduced a bug or the theorem needs a new hypothesis. Either way, say which in the PR. If you widen what `utilize_index` accepts (a new value type, a new filter shape), extend `goodF` or `Faithful` and add the case to `utilize_sound`, or add an `IndexCex` example showing why it stays out.
