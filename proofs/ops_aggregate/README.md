# ops_aggregate: aggregation, DISTINCT, ORDER BY, SKIP and LIMIT

This project proves that the operators at the end of most read queries return what the query asks for. Several user-facing features depend on it:

- aggregation functions (`count`, `sum`, `avg`, `min`, `max`, `collect`, `stDev`, `percentileDisc`, `percentileCont`) and grouping;
- `DISTINCT` and `count(DISTINCT …)`;
- `ORDER BY`, including the top-k heap used for `ORDER BY … LIMIT k`;
- `SKIP` and `LIMIT`;
- `UNWIND` and `RETURN`/`WITH` projection;
- `LOAD CSV`'s URL and file checks.

The engine runs most of these operators a batch at a time, and the aggregate operator has a fast columnar path. The central question is whether the batched code gives the same answer as the simple row-by-row meaning of the query, wherever the batch boundaries fall.

The full Lean↔Rust mapping (every Lean name next to the Rust `file:line` it models) is in the header of [`FalkorAggOps.lean`](FalkorAggOps.lean) and in the table at the top of each file. This README explains *what* is proven and *why it matters*.

## The questions this project answers

**1. Does batching change an aggregate's result?**

No. Every aggregation kernel is a left fold over its input that skips `Null`. `vectorized_eq_rowwise` proves that feeding the column in any number of batches, split anywhere, gives the same accumulator as feeding it one row at a time. The per-function versions are `count_hom`, `sum_hom`, `collect_hom`, `avg_hom`, `stdev_hom` and `minmax_hom`.

Some consequences the project also proves directly:

- `count(x)` is the number of non-null values and `collect(x)` is the non-null values in order (`countBatch_spec`, `collectBatch_spec`);
- `avg` over an empty or all-null input is `null` (`avg_empty`), and below the overflow threshold it is a plain running sum (`avg_no_overflow_is_sum`);
- `stDev` of an empty input is 0 (`stdev_empty`).

**2. Is grouping correct?**

Yes. `groupAll_spec` proves that each group holds exactly the rows with its key, in arrival order, so the aggregate of group `k` is the aggregate of "rows where key = k". `null` is an ordinary key, as in C. A keyed aggregate over no rows has no groups (`keyed_empty`); a keyless one has exactly one (`keyless_one_row`), which is why `MATCH (n:Missing) RETURN count(n)` returns one row with 0. Since #3579 an aggregation item that mixes an aggregate with a variable-reading term (`n.x + count(n)`) groups by that term too (an implicit key), so it gets no default group (`preInsert_implicit`) and takes the per-row path (`analyzeOp_implicit`).

The emitted row satisfies the row property `AggRowSpec` under the ids the binder assigns (`aggRowSpec_main`, `aggRowSpec_layout`): since #3579 `next` evaluates every item over an old-scope-only environment and emits only the key row and the outputs, which fixed #3375, #3333, #3368 and #3369 (`SlotReuse.lean`).

Grouping uses a `HashMap<GroupKey, _>`, which is only correct if equal keys hash the same. `gk_hash_consistent_main` proves that on main, using `value_order`'s `main_hash_consistent`.

**3. Does `ORDER BY … SKIP s LIMIT k` return the right window?**

Yes. For `ORDER BY … LIMIT k` the engine does not sort everything; it keeps a bounded heap of `k + s` rows. `topk_eq_take_sort` proves that the heap returns exactly the first `cap` rows of the full sort, and `sort_skip_limit` proves the `SKIP s LIMIT k` window equals the same window of the full sort. `heapCmp_seq_strict` proves two rows with different arrival order never tie in the heap, so the result is fully determined.

All of this needs the value comparison to be a valid total order. On main it is `Value::sort_cmp`, and `lawful_main` imports that fact from `value_order` (`scMain_total`).

`LIMIT k` is `take k` and `SKIP s` is `drop s` over the row stream, whatever the batch sizes (`limitOp_spec`, `skipOp_spec`); `LIMIT 0` returns nothing (`limit_zero`).

**4. Does `DISTINCT` keep exactly one row per value?**

Only if the hash it keys on never collides. `dedup_injective` proves `DISTINCT` is correct when the hash is injective. `dedup_collision_drops` shows the other side: with a collision, a row is dropped. The engine keys on a 64-bit FxHash, so this is the known #2780. The project also found one new place where DISTINCT state is shared wrongly (see [Bugs found](#bugs-found)).

**5. Is `LOAD CSV` safe?**

For the parts that are modelled, yes:

- `validateRemote_spec`: an accepted remote URL is `https://` and every address it resolves to is public, so the request cannot reach an internal address (SSRF);
- `erRun_le`: a remote read never delivers more than the byte limit;
- `resolvePath_spec`: an accepted `file://` path stays inside the import folder, and only `file://` and `https://` are accepted.

DNS resolution and path canonicalisation are parameters of the model, not proven.

## The headline theorems

| Theorem | In plain words | File |
|---|---|---|
| `vectorized_eq_rowwise` | Any batching of an aggregate's input gives the same accumulator as row-at-a-time | `Agg.lean` |
| `count_hom` … `minmax_hom` | The same, for each concrete kernel | `Agg.lean` |
| `maxScalar_eq_batch` | The scalar `max` body and `max_batch` agree under an abstract comparison that is antisymmetric away from NaN (premises not instantiated for `Value`; nested-NaN lists break them; the scalar body is dead code) | `Agg.lean` |
| `groupAll_spec` | Each group holds exactly the rows with its key, in order | `Ops.lean` |
| `gk_hash_consistent_main` | On main, equal `GroupKey`s hash the same (the `HashMap` contract) | `Discharge.lean` |
| `topk_eq_take_sort`, `sort_skip_limit` | The top-k heap returns the first `k + s` rows of the full sort, so the `SKIP`/`LIMIT` window is right | `Ops.lean` |
| `lawful_main`, `cmpKey_lawful_main`, `heapCmp_main` | The sort comparators are lawful on main, because `sort_cmp` is | `Discharge.lean` |
| `classifySortKey_get` | The typed sort-key column reads back exactly the evaluated key, with nulls in place | `SortKey.lean` |
| `limitOp_spec`, `skipOp_spec` | `LIMIT` is `take`, `SKIP` is `drop`, for any batching | `Ops.lean` |
| `project_flatten`, `unwind_batches`, `unwind_null` | Project and Unwind do not depend on batching; `UNWIND null` gives no rows | `Ops.lean` |
| `dedup_injective` | `DISTINCT` is correct when its hash is injective (`dedup_collision_drops` is one counterexample for a collision, not the converse) | `Ops.lean` |
| `drain_all` | The aggregate's `next` emits every group once, 1024 per batch | `AggNext.lean` |
| `finishGroup_outputs` | Output bindings of a finished group take precedence | `AggNext.lean` |
| `aggRowSpec_main`, `aggRowSpec_layout` | `next`'s emitted row satisfies `OutputsOwnAcc`, `KeysBound` and `EmitsOnlyScope` for any ids the binder assigns (#3375, #3333, #3368, #3369 fixed by #3579; `fixed3579_*` re-check each issue's query) | `SlotReuse.lean` |
| `slot_fresh` | An implicit key's slot id is above every id the aggregation trees read or bind | `AggPlan.lean` |
| `freeVars_mem`, `freeVars_nodup` | `free_variables` lists, once each, exactly the ids a subtree reads that none of its loop variables bind | `AggPlan.lean` |
| `pctCmp_total` | The percentile sort comparator is a total preorder, so it cannot panic on NaN | `Ops.lean` |
| `pct_first_wins`, `pct_stable` | A per-row percentile argument is taken from the first non-null row and never overwritten, as in C | `Agg.lean` |
| `validateRemote_spec`, `erRun_le`, `resolvePath_spec` | LOAD CSV: public addresses only, byte cap, path containment | `LoadCsv.lean` |
| `fixed3443_eachHopValidated` | For a successful `loadRemote` (https_only, no redirects, pinned resolver) every connection is https to an address validated for its own host. A 3xx reply makes `loadRemote` an error without a connection list, so that trace is covered by `noRedirect_single` (the `fetch` trace) and `fixed3443_redirect_is_error` | `LoadCsvRedirect.lean` |
| `fixed_eachHopValidated` | The general fix shape: with `https_only` and a resolver that validates and pins per request, every hop of any redirect chain is https and goes to an address validated for its own host | `LoadCsvRedirect.lean` |
| `includePendingMain_exact` | main's `IncludePendingOp` (with #3751's extra reads: nodes whose watched attribute was updated also count as pending; `initPending_extra_reads`) (Phase 1 skipping deleted, label-removed and `extra_nodes`, Phase 2 emitting `extra_nodes`) shows MERGE's node scan each live matching node exactly once, for a non-empty pattern, an uncorrelated scan, and these hypotheses about `Pending`, not discharged here: committed node ids distinct, created ids apart from them, `set_labels`/`remove_labels` keyed uniquely, `set_labels` naming only committed-or-created nodes. The empty pattern (`MERGE (n)`: the planner wraps an `AllNodeScan` the same way) is `includePendingMain_empty` (what main emits, no hypothesis: the committed nodes not deleted and not created, then every created node, deleted or not) and `includePendingMain_exact_empty` (exact, given `created` is a set and holds no pending-deleted node); `includePendingMain_exact_any` covers every pattern. Those two facts are discharged in `PendingInv.lean`: `reach_inv` proves them for every state reachable by `created_nodes`/`reserve`, `delete_pending_node` and `deleted_node` over id_space's real `IdSpace.reserve`/`cancel` model, and `includePending_empty_reachable` gives the empty-pattern exactness with no hypothesis on those two sets. The one data-flow fact it takes is that a node value reaching DELETE names a real node (below the batch boundary, created, or cancelled by this query) | `ImplicitKeys.lean` | `implicit_keys`, `slot_read`, `replace_with_slots` (#3579): keys sound and complete, lazy vars, fresh slot ids, the reads of the rewritten items |
| `TopKKeys.lean` | #4012's bulk sort-key fetch in `build_top_k` against per-row evaluation: `newKey_eq_oldKey`, `topk_bulk_eq_take_sort` |
| `IncludePendingReads.lean` | `committed_reads` and the committed nodes an attribute update pulls into the pending set (`committedReads_spec`, `updatedNodes_mem`, `updatedNodes_nodup`) |
| `IncludePendingExact.lean` |
| `sound_visit`, `resid_visit`, `repl_reads` | Each implicit grouping key is aggregate-free, reads a variable and is not loop-bound; no outer read escapes the keys; the rewritten item reads only what it read plus the new slots (#3579) | `ImplicitKeys.lean` |
| `topk_bulk_eq_take_sort` | The top-k keys fetched in bulk per batch (#4012) give the same result as per-row evaluation | `TopKKeys.lean` |
| `topk_vec_skip_eq_take_sort` | #4306: top-k keys read from `VectorEval` columns, and the full heap skipping rows on the primary key (`OrderedKey::skip_after`, `Ops.topk_skip_eq_take_sort`), still give the first `cap` rows of the full sort | `TopKKeys.lean` |
| `finishGroup_keys_bound`, `keysBound_main`, `fixed3522_null_key_bound` | `AggregateOp::next` starts the emitted row from the key row and writes no accumulator (#3579; #3522 before it), so every grouping key stays bound, a null key included | `AggNext.lean`, `SlotReuse.lean` |

### How `vectorized_eq_rowwise` is proved

1. **Model the type.** `V` is the slice of `Value` the aggregates see: `null`, `int`, `flt` and `other` for any non-numeric value.
2. **Model the kernels.** Each `*_batch` kernel in `aggregation.rs` is a left fold over the batch slice that skips `Null`. That is `skipFold step`, where `step` is the kernel's per-value update. The concrete kernels (`countBatch`, `sumBatch`, `avgBatch`, `stdevBatch`, `mmBatch`, `collectBatch`) are written line by line from the Rust.
3. **Model the two drivers.** `rowDriver` is the per-row path (`run_agg_expr`): skip a null argument, else call the kernel on a one-element slice. `batchDriver` is the keyless fast path: one kernel call per input batch.
4. **Two small lemmas.** `skipFold_append` says folding over `xs ++ ys` is folding over `xs` then over `ys`. `rowDriver_eq_batch` says the per-row driver equals one fold over the whole list.
5. **Combine.** Folding batch by batch is folding over the concatenation (`batchDriver_eq_join`, by `skipFold_append`), which is the per-row driver (`rowDriver_eq_batch`).

There are no hypotheses: the result holds for every kernel shaped like a null-skipping fold, and every concrete kernel is one.

## Bugs found

Every bug was reproduced against a live server before it was recorded (see [`../FINDINGS.md`](../FINDINGS.md)). The Rust repros are in `graph/tests/lean_ops_aggregate.rs`, kept locally and not committed.

| # | Theorem (counterexample) | What it means | Status |
|---|---|---|---|
| W2-agg-1 | `distinct_fold_clear_overcounts` | `CALL {}` clears the runtime-wide DISTINCT state after each run (`apply.rs:283`), wiping an outer `count(DISTINCT)`'s state every batch. `UNWIND range(1,3000) AS i CALL { WITH i RETURN i % 2 AS v LIMIT 1 } RETURN count(DISTINCT v)` gives 6; C gives 2 | **Open** |
| — | `dedup_collision_drops` | `DISTINCT`, `count(DISTINCT)` and the MERGE cache keep only a 64-bit FxHash; a collision drops a row | **Present on main** (#2780 closed as not planned) |

## Gap closed 2026-10-20: slot ids shared across the projection

Until this date the aggregate model kept outputs, accumulators and pre-projection key aliases in separate slots, so `finishGroup_outputs` could not see that the binder gives them overlapping ids. `SlotReuse.lean` mints the ids as the binder does. Four issues came from this one cause (#3375, #3333, #3368, #3369); #3579 fixed them, and `aggRowSpec_layout` now proves the row property for every layout. The MERGE half of #3369 and #3368 (a value-only Int read as a bound node) lives in `merge.rs` and is not modelled here.

### CONDITIONAL rows, and how they were discharged

Two hypotheses about `Value` underlie the sort and grouping rows:

- `GroupKey::hash` assumes "`Value`'s hash agrees with key equality" (`hc` in `gkHash_consistent`).
- sort.rs `cmp_key` and the two `cmp`s assume the value comparison is lawful (`Lawful cv`).

On main, `Discharge.lean` proves both hypotheses from `value_order` (`hc_main` from `main_hash_consistent`, `lawful_main` from `scMain_total`), so the rows are PROVEN. This project has no CONDITIONAL rows today.

## Files

| File | What's in it |
|---|---|
| `Agg.lean` | The aggregate value type `V`, the null-skipping fold, both drivers, every `*_batch` kernel, the batch-independence theorems, `max` and NaN, the percentile first-row rule (`pct_first_wins`) |
| `LoadCsvRedirect.lean` | LOAD CSV's ureq redirect loop and pinned resolver: `fixed3443_eachHopValidated`, `fixed_eachHopValidated` |
| `PendingInv.lean` | `created_nodes ∩ deleted_nodes = ∅` and `created_nodes` a set, for every reachable pending state (`reach_inv`, `inv_reserve`, `inv_delPending`, `inv_delCommitted`), over id_space's `IdSpace`; `includePending_empty_reachable` |
| `IncludePendingExact.lean` | `IncludePendingOp` composed with `Pending`'s label scans: `includePendingMain_exact` (non-empty pattern), `includePendingMain_empty`, `includePendingMain_exact_empty`, `includePendingMain_exact_any`, the three repros as `fixed3453_*` |
| `Ops.lean` | Limit, Skip, the full sort and top-k heap, Project, Unwind, grouping, DISTINCT and its counterexamples, the stack-machine `return`, percentile index bounds and comparator |
| `SortCmp.lean` | `OrderedKey` and `HeapEntry` comparators, `compare_row_content`, `tiebreak`, over an abstract value comparison `cv` |
| `SortKey.lean` | `classify_sort_key`: the typed key column reads back the evaluated key |
| `AggPlan.lean` | Aggregate operator setup: `subtree_has_aggregate`, `analyze` (and its implicit-key guard `analyzeOp`), `analyze_agg_tree`, `max_variable_id`, `free_variables` |
| `AggState.lean` | Accumulator zeroing, `GroupKey` equality and hash, `args_for`, `new` |
| `AggNext.lean` | Column extraction and the aggregate's `next`: groups finished and emitted in batches |
| `SlotReuse.lean` | Binder ids for one projection (`projLayout`), what the emitted row stores and what a reader sees (`finishVals`, `cell`), the properties `OutputsOwnAcc`, `KeysBound`, `EmitsOnlyScope`, proved on main, and the #3375/#3333/#3369/#3368 queries re-checked |
| `Discharge.lean` | Instantiates `SortCmp` and `AggState` with main's `sort_cmp` and hash from `value_order` |
| `Bitmap.lean` | `NullBitmap` from `batch.rs`: set, clear, `all`, `from_values` |
| `Ctors.lean` | `new` of Limit, Skip, Distinct, Project, Unwind, Sort and Commit |
| `StreamOps.lean` | Filter, IncludePending and ProcedureCall |
| `LoadCsv.lean` | LOAD CSV: SSRF filter, byte cap, pinned resolver, CSV records, path containment |
| `-- RUST` comments | The coverage rows: one per Rust function, above the Lean that covers it, with its bucket and theorems |

This project depends on [`../value_order`](../value_order) (a Lake path dependency), which in turn depends on [`../core`](../core). `Value`, the float model, `sort_cmp` and the hash come from there; they are imported, not copied.

## Coverage

The project has 86 coverage rows of its own, all PROVEN:

| Bucket | Rows |
|---|---|
| PROVEN | 86 |
| NOT COVERED | 0 |

All operator files (`aggregate.rs`, `sort.rs`, `limit.rs`, `skip.rs`, `distinct.rs`, `project.rs`, `unwind.rs`, `load_csv.rs`, `filter.rs`, `include_pending.rs`, `procedure_call.rs`, `commit.rs`) are fully PROVEN. The implicit-grouping-key helpers #3579 added to `aggregate.rs` are proven in `ImplicitKeys.lean` over an `IT` model of the `ExprIR` shapes the walk looks at (a node's path stands for the `orx_tree` node index): `implicit_keys` (`sound_visit`, `resid_visit`, `lazyVars_mem`, `assign_ids`, `slots_fresh`), `slot_read` (`slotRead_reads`, `slotRead_guarded`) and `replace_with_slots` (`repl_key_unguarded`, `repl_key_guarded`, `repl_reads`). #4012's bulk sort-key fetch in `build_top_k` is proven equal to per-row evaluation (`TopKKeys.topk_bulk_eq_take_sort`), as are #4306's `VectorEval` key columns and primary-key skip (`TopKKeys.topk_vec_skip_eq_take_sort`, `Ops.skipStep_eq_rustStep`), and #3751's `committed_reads` and the extra pending nodes of `init_pending_state` in `IncludePendingReads.lean` / `IncludePendingExact.lean`. `max_variable_id` is PROVEN (`slot_fresh`), and `free_variables` (`freeVars_mem`, `freeVars_nodup`). The rest, which other projects own:

- **NOT COVERED, `batch.rs` (47 rows):** the model treats a batch as its list of active rows, so the typed columns, builders, `concat` and `gather` are abstracted away. `compare_at` and `compare_rows_at` are proven in `value_order` and `columnar` instead.
- **MODELLED, `batch.rs` (11 rows):** accessors such as `active_indices`, `value_at` and the row iterators are what "a batch is its active rows" stands for; the `agrees_*` Rust tests exercise them.
- **CONDITIONAL, `aggregation.rs` (1 row):** the scalar `max` body (`maxScalar_eq_batch`) rests on antisymmetry premises about `Value`'s comparison that are not instantiated here, and a list with a nested NaN breaks them.
- **NOT COVERED, `aggregation.rs` (10 rows):** the scalar aggregate bodies (`count`, `sum`, `min`, `avg`, `percentile`, `stdev`, `collect`) are dead code, because every aggregate also registers a batch kernel and the operator always prefers it. Also the registration table, `modf` (float library split) and `finalize_stdevp` (checked only by a Rust test).
- **MODELLED, `aggregation.rs` (2 rows):** `about_to_overflow` and `finalize_stdev` are modelled and checked against C with `#eval`, without float reasoning.

`bash proofs/coverage.sh` counts each function once, in its best bucket across all projects.

## What the model does not cover

- **Floats.** There is no IEEE reasoning in the aggregates. Overflow handling in `avg`, and the results of `sum` and `stDev` on floats, are checked against C with `#eval` only.
- **Sort keys.** The top-k proofs model rows by their position in the sort's total order (`Nat`). That the real comparator is a total order is proven separately, in `value_order`, and connected through `Discharge.lean`.
- **The columnar batch.** Typed lanes, builders, `concat` and `gather` are not modelled; `proofs/columnar` covers the batch layout.
- **`HashMap` iteration order.** Groups may come out in any order; the theorems hold for every order.
- **LOAD CSV I/O.** DNS, HTTP and path canonicalisation are parameters. The theorems say what the code does with their answers. The ureq agent's redirect loop is modelled (`LoadCsvRedirect.fetch`, with ureq 3.4.2's `max_redirects`/`https_only` defaults); TLS, the response body and `Location` parsing are not.

## Build and check

```bash
(cd proofs/ops_aggregate && lake build)    # this project (also builds ../value_order and ../core)
bash proofs/lean_ci.sh ops_aggregate     # build + no sorry/admit/native_decide/unmarked axiom
bash proofs/coverage.sh                  # repo-wide coverage report
```

**When you change `ops/aggregate.rs`, `functions/aggregation.rs`, `ops/sort.rs`, `ops/distinct.rs`, `ops/limit.rs`, `ops/skip.rs`, `ops/project.rs`, `ops/unwind.rs` or `ops/load_csv.rs`:**

1. Find the function's `-- RUST` comment in the Lean files.
2. Update its Lean model to match.
3. Re-run the build.

If you change `Value::sort_cmp` or `Hash for Value`, rebuild this project too: `Discharge.lean` depends on `value_order`'s theorems about them. If a theorem stops holding, either the change introduced a bug or the theorem needs a new hypothesis. Either way, say which in the PR.
