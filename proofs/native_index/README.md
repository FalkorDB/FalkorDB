# native_index: the native numeric index answers like a label scan plus a filter

This project proves that the native numeric index (#2350, with writes batched by #3307 and a build state with indexer batches since #2351) returns exactly the rows a full label scan plus a `WHERE` filter would return, and models the graph-write staging paths (what each write stages for the index) under the caller premises (`*_hit`: unique attribute ids) and the tree contract documented below; the graph store's own mutation is not modelled. Since #3751 the native Range index is the default; RediSearch keeps only Fulltext and Vector, and Range fields are not fed to it. It serves range and equality predicates, `IN` lists and same-attribute `OR`s on indexed numeric properties, answers a read on a column still being built by scanning, and, since #3751, a predicate it cannot serve is not an error: the scan op falls back to a label scan filtered by `IndexQuery::holds` (`ScanNew.lean`: `scanOpH_declined`). The `*_error_iff` theorems below describe the pre-#3751 error contract and are kept as the statement of *when the index declines*:

```cypher
CREATE INDEX FOR (p:Person) ON (p.age)
MATCH (p:Person) WHERE p.age > 30 RETURN p      -- Node By Index Scan, no post-filter
MATCH (p:Person) WHERE p.age = 42 RETURN p
```

`Node By Index Scan` does **not** re-check the predicate on the rows it returns, so the index has to be exactly right on its own. A value whose key sorts on the wrong side of the bound is a silently wrong query result, not a slow one.

Since #2383 the index also serves `IN [...]`, and an `OR` of equalities and `IN` lists on one attribute, as a union of point lookups (`MATCH (p:Person) WHERE p.age IN [30, 40]`).

The Rust is `graph/src/index/falkordb/{encode,numeric,falkordb_index,pending_writes,graph_writes,versioned,unique,mod}.rs`, the native-index parts of `graph/src/graph/graph.rs` (including `redisearch_fields`, `node_matches`, `relationship_matches`), and the index route of `graph/src/runtime/ops/{node,edge}_by_index_scan.rs`. The Lean↔Rust map is the `-- RUST` comments in the Lean files (every Rust fn with its Lean theorem). This README explains *what* is proven and *why it matters*.

## The questions this project answers

**1. Does the key encoding sort numbers the way Cypher compares them?**

Each indexed value becomes a `u64` key (`encode_f64`): set the sign bit of a non-negative double, flip all bits of a negative one, and map `-0.0` to `0.0`. `encodeF64_cmp` proves that for any two non-NaN doubles, comparing the keys gives exactly `f64::partial_cmp`: the encoding preserves *and* reflects order. `encodeF64_inj` proves two keys are equal only for the same bits or the two zeros. The model works on the real IEEE bit pattern, so it covers both zeros, every NaN sign and payload, and ±∞. NaN and the temporal types are not indexed at all (`nan_unindexed`, `temporal_unindexed`).

**2. Are integers safe, given they are stored as `f64`?**

An `Int` is indexed as `i as f64`, which loses precision above 2⁵³ (`p53_collision`: 2⁵³ and 2⁵³+1 get one key). The planner guards against this with `int_loses_f64_precision` on the query bound. `int_cmp_agrees` proves the guard is sound for bounds with `|b| < 2⁵²`: against such a bound, comparing the `f64` images gives the exact `i64` order for every stored integer. Since #4198 the guard passes exactly those bounds (`guard_exact`): `i64::MIN`, whose neighbours `i64::MIN+1 … i64::MIN+512` share its `f64`, falls back to the scan (`i64min_guarded`).

**3. Does an index scan return exactly what a label scan plus filter returns?**

Yes, for non-Bool data and a guarded numeric bound. `filter_iff_key` proves that for every data value (any variant, any NaN payload, `-0.0`, ±∞, any `i64`) and all five operators (`<`, `<=`, `>`, `>=`, `=`), the `WHERE` predicate holds iff the value is indexed and its key satisfies the same comparison against the bound's key. `range_keys` proves the inclusive key bounds `range` computes (including the `±1` steps for exclusive bounds) are exact. Then:

- `range_agrees` and `point_agrees`: a column built from `(value, id)` pairs answers a `Range` or an `Equal` with exactly the ids whose value passes the filter;
- `nodeScan_native_agrees`: the same, end to end, for `NodeByIndexScanOp` on the native route;
- `queryNumeric_spec`: `query_numeric`'s three-way answer (below): rows from a `Ready` column, a `ScanFilter` from a `Building` one, `None` for a shape the column does not serve.

**3b. Does an `IN` list (#2383) return what a label scan plus `IN` filter returns?**

Yes for a non-empty list whose members are all guarded numerics, and it declines rather than answering part. One open gap sits before the column: a mixed list such as `[date(..), 2]` loses its non-scalar members in the scan op before the native route sees them, so the column is asked about a shorter list and answers wrongly (W2-index-3, FINDINGS.md; not modelled here). `n.a IN [v1, ..]` reaches the column as one `InList`; `numeric.rs::in_list` encodes every member and returns them as a `KeySet::Keys` (sorted, deduplicated: `KeySet::distinct`) that `lookup` turns into the union of the point scans (since #2386 the keys are computed apart from the lookup).

- `inList_agrees`: a served list returns exactly the ids whose value equals some member (members guarded, no `Bool` data), via `point_agrees` per key;
- `inList_isSome_iff`: the column answers only a non-empty list whose members all encode. Serving the numeric subset would drop rows held by another kind (a string member), and an empty list must not mean "no rows"; the scan op does not re-check the predicate, so both are declined (`inListKeys_isSome_iff`), and under `index-falkordb` a decline is an error, not a RediSearch query;
- `union_agrees`, `union_nil`, `union_attr_mismatch`, `union_range_declines`: an `OR` is served only when every child is an `Equal` or a non-empty `IN` list on one attribute, and then returns the ids equal to some member. An empty `OR` is not match-all, and an `OR` over two attributes would return wrong rows from one column, so both are declined. A member `a = null` holds for nothing and adds no key (`union_null_only`, #2386);
- `unionNext_spec` (`UnionIter::next`): the lazy chain builds one cursor at a time and each `next` yields the head of what remains, so draining it enumerates the point scans in key order, and the eager model `lookup (.keys ks)` is exact (`unionIter_initial`). The tree snapshot is pinned when the union is built (the model tree is an immutable value);
- `queryNumeric_spec`: the facade routes an `IN` list to its attribute's column and an `OR` by its first member's attribute, which `unionKeys` rechecks;
- `nodeScan_native_inList_agrees`: end to end, a non-empty guarded `IN` list on a built column returns exactly the ids the filter keeps.

Order is deliberately unspecified (the chain is not merged into id order), so every statement is about membership. Uniqueness of ids rests on the encoder rejecting lists (a doc has one key per column) and is not modelled. A `Bool` member shares a key with `0`/`1` as in `bool_divergence`; since #4198 the scan op re-checks such hits: when `may_return_false_hits` (a `Bool`, `0` or `1` member) a served row is kept only if `confirms_hit` (`scanOpH_confirmed`), which drops every row whose value only shares the member's key (`falseHit_ambiguous`, `confirmsHit_drops`) and keeps every row the query holds on (`confirmsHit_of_holds`). The index and a building column's scan answer from the committed graph, so once the query has staged an attribute write (`has_staged_node_attrs`) their rows are confirmed too, and a hit whose read attribute is staged is kept iff the query holds on what the query sees (`scanOpH_staged`, `confirmsHit_staged`).

**4. Does batching writes per unit of work (#3307) change the result?**

No. #3307 stages index changes during a query and applies them once at commit: `last_write_wins` collapses each tuple's history, then one `remove_batch` and one `insert_batch` run per column. `lastWriteWins_spec` proves the collapse keeps exactly each tuple's last staged change, and `writerRecord_eq_sequential` proves the batched apply leaves the same tree as applying every staged change one by one (filtered by the column's build state; unfiltered for a `Ready` column), in order, for any interleaving of adds and removes.

**4b. Is a column that is still being built ever read, and do writes during the build get lost? (#2351)**

A column is created `Building` (`create_building`) and filled by indexer batches; the batch that reaches the end flips it `Ready`. While `Building`, `query_numeric` answers a shape the column serves with a `ScanFilter`, never with rows (`queryNumeric_building`), and the scan op scans instead (below; before #2386 it fell through to RediSearch); a `Ready` column answers from its tree (`queryNumeric_ready`). What is declined does not depend on the build state (`queryNumeric_isSome_iff`): an unservable shape is never turned into a quiet scan. Two things keep the part of the column below the cursor current while the rest is still unread:

- **Writes.** `writerRecord_eq_sequential` states what a unit of work does to a column at any state: its staged changes, filtered by `stateLog`, applied one by one. `stateLog_removes` / `stateLog_adds` say the filter keeps every removal and an addition only for an entity `place`d below the cursor (a node by its id, an edge by its `(src, dst)` pair, `None` for an edge deleted in the unit). The filter runs *before* the collapse: `building_reuse_removed` shows a removed-then-re-added tuple for an entity at or above the cursor (a reused edge id) is still removed, where collapsing first would have kept it (`collapse_first_would_keep`). Writes never move the cursor (`applyWrites_state`).
- **Batches.** `scanNodes_below_cursor` and `scanEdges_below_cursor` prove the entities a batch read are exactly those that `precede` the cursor it returns (with the matrices iterated in ascending order, a GraphBLAS fact), so "indexed" and "below the cursor" are the same set; a batch never stops inside a multi-edge `(src, dst)` pair (`edgeLoop_spec`). `prepareBatch_building` / `prepareBatch_idle` say a batch adds its tuples and moves the cursor (or flips `Ready`), and changes nothing on a column that is gone or not `Building`.
- **CREATE INDEX** creates each column `Building` for the background builder (#2355), or `Ready` and empty when the label has no entity: `createIndex_entry`, `createIndex_not_ready` (on a label with an entity it serves no reads until its build is over), and `createIndex_empty_ready` (an empty label's column serves at once, and holds `from_entries` of the live pairs, none). A caller that keeps the global lock finishes the build itself (`finish_build`): `createIndex_finish_ready` proves every listed column is then `Ready` and holds `from_entries` of the live pairs. The RDB load builds a column in one batch of unlimited size: `buildInOneBatch_entry` proves the column is then `Ready` and holds exactly `from_entries` of the live pairs, so `buildColumns_nodeScan_agrees` carries `nodeScan_native_agrees` over to the batch path.

**4c. What does a read do under `index-falkordb`, and is there a fallthrough? (#3547, #2386)**

`query_numeric` has three outcomes: `Some(Ok(rows))` (a `Ready` column), `Some(Err(scan_filter))` (a servable shape on a `Building` column) and `None` (anything else), on which the scan op falls back to a label scan filtered by the query itself (`scanOpH_declined`, `ScanNew.lean`). Nothing reads RediSearch for a Range index.

- `served_none_iff`, `nodeServed_none_iff`, `edgeServed_none_iff` (`ScanNew.lean`): the index declines exactly when it has no column or no kind serves the shape, never because a column is building; only then does the op take the checked label scan (`scanOpH_declined`);
- `queryNumeric_range_served`, `nodeServed_range`, `edgeServed_range`: a `Range` (bounds `Null` or encodable) on an existing column is never declined, so it is rows or a scan;
- `queryNumeric_null_equal`: `= null` holds for nothing and is answered with no rows, not declined as a value no column indexes (#2386);
- `nodeFilteredScan_agrees`, `edgeFilteredScan_agrees` (`node_matches` / `relationship_matches`): **the scan that stands in for a building column keeps exactly the ids the built column returns for the same keys**, because both use one `KeySet` (`lookup_fromEntries`). `nodeScan_building_agrees` / `edgeScan_building_agrees` state it for the whole read: if `query_numeric` answers with a `ScanFilter`, the scan equals what the column `CREATE INDEX` would build answers. The planner drops a predicate it hands to an index scan, so this filter is the only check the scanned rows get.

**4d. Who feeds RediSearch now? (`redisearch_fields`)**

With the feature, RediSearch gets every field except Range: `redisearchFields_no_range`, `redisearchFields_keeps_nonrange` (Fulltext/Vector fields stay, also on a label that has a Range field), `redisearchFields_nonempty` (a key left with no field is dropped), `redisearchFields_drops_range_only`, `redisearchFields_idem`. `native_owns_range`: an attribute with a Range field is built natively by `populate` (from every field) and never fed to RediSearch. Without the feature `redisearch_fields` is the identity (`redisearchFieldsAll_id`). `index_only_writes` (the `FALKORDB_INDEX_ONLY` measurement gate) is gone and its theorem with it.

**4e. Where does a unique-constraint check look? (`unique.rs`, #3334)**

`equalCandidates_some` / `_none`: a lookup is made exactly when there is a column, it is not `Building` (it has not seen every entity) and its kind indexes the value; an empty answer from a `Ready` column really means no entity holds the value (`equalCandidates_complete`, `rows_mem`). `nativeUniqueQuery_none_iff`: no lookups exactly when no column can answer exactly. `fewest_eq_minRow`, `fewest_mem`, `fewest_minimal`: the round-robin loop returns the first shortest lookup. `readOnce_first`, `readOnce_repeat`, `readOnce_skip_sound`: a lookup set is read once and a repeat reads nothing (the same ids give the same rows, `rows_eq_of_id_eq`).

**4f. Does the unique-constraint check use this pair correctly? (`UniqueCheck.lean`, `check_node_constraint` / `check_edge_constraint`)** `pending_commit` proves `unique_violated` against an abstract lookup contract `hIdx`; here the pair is the real one (`nativeQuery` = `native_unique_query`, stateful `ReadOnce::candidates`). The abstract `hIdx` is false of it (a skipped repeat returns nothing); `readRows_cover` is what holds: every entity in every row list of a gathered lookup set is among the rows read, read or skipped (`candidates_step`, `readRows_complete`). Unconditionally: `uniqueViolatedN_sound` (a rejection is a real violation, so the check never rejects a valid commit, whatever the index or label matrix holds), `uniqueViolatedN_declined` (a declined member sends the set to the scan; verdict = `UQ.uniqueViolated` over the scan listing for every index), `uniqueViolatedN_exact` (verdict = two members share a key or a row read collides). `uniqueViolatedN_iff`, `checkNodeN_unique_iff`, `checkEdgeN_unique_iff` (= `UQ.uniqueViolated_spec`, never misses a violation) take the two store invariants the Rust relies on and this project does not close: a column that answers holds every live unaffected entity carrying the value (`ColumnCovers`), and the label matrix / relationship tensor lists every live member (`ScanCovers`; an RDB load reads the matrices unchecked).

**5. Do `SET`, `DELETE` and label changes keep the index in step?**

Yes. Every staging function in `graph_writes.rs` is proven to stage exactly its ops (`nodeAttrsSet_changes` and the other `*_changes` theorems). `lastOp_ops` then says what one unit of work does to any index entry: the last op for that `(id, attribute)` decides. Per path:

- `SET n.age = 5` removes the old entry and adds the new one (`nodeAttrsSet_hit`, `edgeAttrsSetWith_hit`);
- `DELETE n` removes every entry of `n` and adds none (`nodesDeleted_hit`, `nodesDeleted_noadd`, and the edge versions);
- `REMOVE n:Person` and `SET n:Person` remove or add the label's entries (`labelsRemoved_hit`, `labelsAdded_hit`);
- `CREATE` adds the new node's entries (`newNodeAttrs_hit`).

**6. Can a reader see a write committed after it started?**

No. `snapshot_isolated` proves a reader holding version `v` gets the same answer to every index query after any sequence of later units of work, refused or not. `runUnit_spec` proves a committed unit publishes exactly its private copy of the index with its staged changes applied once, and a refused unit publishes nothing.

## The headline theorems

| Theorem | In plain words | File |
|---|---|---|
| `encodeF64_cmp` | For non-NaN doubles, key order = `f64::partial_cmp` (preserves and reflects order) | `Float.lean` |
| `encodeF64_inj` | Two keys are equal only for the same bits or `±0.0` | `Float.lean` |
| `int_cmp_agrees` | For a bound with `\|b\| < 2⁵²`, the `f64` image order is the exact `i64` order | `Value.lean` |
| `filter_iff_key` | The `WHERE` comparison holds iff the stored key satisfies it against the bound's key | `Agree.lean` |
| `range_agrees`, `point_agrees` | A built column answers `Range`/`Equal` with exactly the ids the filter keeps | `Numeric.lean` |
| `inList_agrees`, `union_agrees`, `inList_isSome_iff` | #2383: an `IN` list / same-attribute `OR` is a union of point lookups equal to the filter, and is declined unless served whole | `Numeric.lean` |
| `unionNext_spec` | The lazy cursor chain yields exactly the point scans in key order | `Numeric.lean` |
| `nodeScan_native_inList_agrees` | Node `IN` scan on the native route = label scan + `IN` filter | `Ddl.lean` |
| `nodeScan_native_agrees` | Node index scan on the native route = label scan + filter | `Ddl.lean` |
| `nodeFilteredScan_agrees`, `edgeFilteredScan_agrees`, `nodeScan_building_agrees` | The scan standing in for a building column keeps exactly what the built column returns | `Scan.lean` |
| `queryNumeric_isSome_iff`, `queryNumeric_range_served`, `nodeServed_none_iff` | A decline does not depend on the build state; a Range is never declined; the op takes the checked label scan exactly on a decline | `Query.lean`, `ScanNew.lean` |
| `redisearchFields_no_range`, `redisearchFields_keeps_nonrange` | RediSearch is fed every field but Range | `Scan.lean` |
| `nativeUniqueQuery_none_iff`, `fewest_eq_minRow`, `readOnce_repeat` | The unique-constraint lookups: declines exactly when no column can answer, reads the smallest, reads once | `Unique.lean` |
| `lastWriteWins_spec` | The collapse keeps exactly each tuple's last staged change | `Pending.lean` |
| `writerRecord_eq_sequential` | #3307's batched apply = applying each staged change one by one (filtered by the column's build state since #2351) | `Pending.lean` |
| `queryNumeric_building` | a `Building` column is answered with a `ScanFilter`, never rows | `Query.lean` |
| `scanNodes_below_cursor`, `scanEdges_below_cursor` | a batch reads exactly the entities that precede its returned cursor | `Build.lean` |
| `buildInOneBatch_entry` | The RDB load's one-batch build leaves a `Ready` column holding `from_entries` of the live pairs; CREATE INDEX leaves it `Building` on a label with an entity (`createIndex_entry`), and `Ready` after `finish_build` (`createIndex_finish_ready`) | `Ddl.lean` |
| `nodeAttrsSet_hit`, `nodesDeleted_hit` | An update replaces the old entry; a delete removes every entry | `Writes.lean` |
| `snapshot_isolated`, `runUnit_spec` | Readers keep their version's index; a commit publishes its staged changes once | `Ddl.lean` |
| `lookupSel_fromEntries`, `disjunction_agrees`, `combine_or_ok`, `combine_and_ok` | #2453 / #3736 / #3737: list values (a second, array tree), `Selection`, and several attributes: the scan that stands in for a building column keeps exactly what the built column returns | `Numeric.lean`, `Query.lean`, `Scan.lean` |
| `fit_after_other_batch`, `fit_after_writer`, `commit_swap`, `commit_not_stale` | #3566: an indexer batch commits as a version of its own; the fit against what was published meanwhile | `Batch.lean` |
| `rebase_inv`, `catchUp_inv`, `insert_inv`, `fit_catchUp_how` | #3567 / #3568: writers rebase onto indexer batches and a batch catches up on writers by Refresh or Insert (conditional on `Frame`, below) | `Rebase.lean`, `Batch.lean` |
| `memoryUsage_add`, `EN.memoryUsage_ready` | #3569: `GRAPH.MEMORY USAGE` counts every node and edge column (CCH not counted); #4544: and every native vector index | `Memory.lean` |
| `isWellFormed_iff`, `defNew_eq_of_same_members` | #3319: the CCH contract skeleton; every `unimplemented!()` body is an always-panicking function | `Cch.lean` |
| `topoBuild_correct`, `customize_correct`, `buildCch_correct`, `cch_query_end_to_end` | CCH phases 1-3: `Cch::query` returns a shortest path (over `Nat` weights in rank space) | `CchOrder.lean` to `CchSeq.lean` |

### How `range_agrees` is proved

1. **Model the doubles as bits.** An `f64` is its IEEE-754 encoding, a `Nat < 2⁶⁴` (`Float.lean`). `fpcmp` is IEEE comparison defined from the bits (sign-magnitude order, `±0` equal, NaN unordered). No float axiom is used.
2. **Model the integers.** `i64ToF64` is `i as f64`, built from the round-to-nearest-even `roundNat` in [`../core`](../core). `magBits_strictMono` proves the conversion exact and strictly increasing below 2⁵³.
3. **Model the values and the filter.** `Value` has `Int`, `Float`, `Bool`, the four temporals, `String`, `Null` and `other` for the rest. `compareValue` is `compare_value`, and `cmpPred` is the filter's comparison operators.
4. **Prove each comparison agrees with the keys** (`filter_iff_key`), splitting on the data variant: floats by `encodeF64_cmp`, ints by `int_cmp_agrees`, and every other variant is unindexed and never passes a numeric comparison.
5. **Prove the range bounds are exact** (`range_keys`). `encodeF64_bounds` proves every real key is strictly between 0 and `u64::MAX`, so the `checked_add`/`checked_sub` in the exclusive-bound steps never fire.
6. **Combine with the tree contents.** The tree is its sorted entry list, and `range` returns the entries between the two keys. `Contract.lean` proves each tree operation is exactly that list model, for every tree the index can hold (below).

The hypotheses on `range_agrees`:

- **No `Bool` data** (`NotBool`). A `Bool` shares a key with `0`/`1` (`bool_divergence`). This matches C and the RediSearch path, and is pinned in a Rust test.
- **A guarded bound** (`GoodBound`): a non-NaN float, or an int with `|b| < 2⁵²`. The planner only routes such bounds to the index (`guard_goodBound`).
- **The tree contents** follow `cow_btree`'s specs. Those are proven under `TreeWF`, and every tree the API can build satisfies it (`cow_btree` `Reachable_wf_asserted`), so well-formedness is not a hypothesis. Reachability alone is not the whole premise, though: `contract_insert`, `contract_remove`, `contract_insertBatch`, `contract_removeBatch` and `contract_range` also assume the configuration assertion `constAssert c.L c.B D = true`; the inserted key (and every batch element) must be below `HI` (`contract_removeBatch` has no key bound); `contract_insertBatch` and `contract_removeBatch` require a sorted batch (`SortedLe`); `contract_range` requires a collection bound `n` at least the tree's length; and `contract_fromSorted` requires a sorted input below `HI`. `Contract.lean` (`contract_insert`, `contract_remove`, `contract_insertBatch`, `contract_removeBatch`, `contract_fromSorted`, `contract_range`) proves each Rust tree operation equals its `Tree.lean` model on every reachable tree.

## Bugs found

| # | Theorem (counterexample) | What it means | Status |
|---|---|---|---|
| 1 | `bool_divergence` | `true` and `1` share a key, but `true = 1` is false in the filter | Harmless: C and the RediSearch path behave the same; pinned in `encode.rs` tests. Since #4198 an `IN` list's false hits are dropped by `confirms_hit` (`falseHit_ambiguous`, `confirmsHit_drops`, `scanOpH_confirmed`) |

Related: `guard_rejects_2p53` and `p53_collision` show the guard correctly rejects 2⁵³, whose collision with 2⁵³+1 is real.

**Tree-reading rows.** 13 `numeric.rs` and `falkordb_index.rs` rows read through the tree, whose content specs come from [`../cow_btree`](../cow_btree) under its invariant `TreeWF`. `cow_btree` proves `remove_batch`, `insert_batch` and `from_sorted` keep or build well-formed trees (`removeBatchTree_wf`, `insertBatch_wf`, `fromSorted_wf`, together `Reachable_wf_asserted`), and `Contract.lean` here connects each operation to its model. These rows are PROVEN.

## Files

| File | What's in it |
|---|---|
| `Float.lean` | `f64` as bits, `isNaN`, `fpcmp`, `encodeF64`; `encodeF64_cmp`, `encodeF64_inj`, `encodeF64_bounds` |
| `IntF.lean` | `i as f64` (`magBits`, `i64ToF64`), exact and monotone below 2⁵³ |
| `Value.lean` | `Value`, `compareValue`, `cmpPred`, `encodeNumeric`, the guard `intLosesPrecision`; `guard_sound`, `guard_exact`, `int_cmp_agrees` |
| `Agree.lean` | `filter_iff_key`, `guard_goodBound`, `i64min_guarded`; counterexamples `bool_divergence`, `p53_collision` |
| `Tree.lean` | The `CowBTree` contract as its contents (`tInsert`, `tRemoveBatch`, `tRange`, …) |
| `Contract.lean` | The contract discharged: on every reachable tree each `CowBTree` operation (the `cow_btree` model) equals its `Tree.lean` model (`contract_*`) |
| `Numeric.lean` | `NumericIndex`, `KeySet`, `rangeBounds`, `range_keys`, `range_agrees`, `point_agrees`, `IndexQuery` (with `inList` and `or`), `keysOf`, `lookup`, `inListKeys`, `unionKeys`, `unionNext`, `lookup_fromEntries`, per-write contents specs #2527 `KeySet::Windows`: `ofWindows_contains`, `windowsHold_spec`, `overlaps_contains`, `overlaps_ok`, `windowNext_spec`, `windowIter_initial` |
| `Index.lean` | `HashMap` as an association list, `IndexColumn`, `BuildCursor`, `BuildState`, `IndexEntry`, `FalkorDbIndex`, `rowsAt` |
| `Query.lean` | `ScanFilter`, `queryKey`, `queryNumeric` (three-way answer), `EqualCandidates`, `equalCandidates` |
| `Pending.lean` | Staged writes (`IndexWrite`, `IndexChanges`, `PendingIndexWrites`), `lastWriteWins`, `stateLog`, `writerRecord`, `writerRecord_eq_sequential`, `applyWrites_numeric` |
| `Writes.lean` | The staging functions of `graph_writes.rs` (`nodeAttrsSet`, `nodesDeleted`, `labelsAdded`, …), `lastOp_ops`, the per-path `*_hit` theorems |
| `Build.lean` | Indexer batches: `scan`/`scanNodes`/`scanEdges`/`edgeLoop`, `prepareBatch`, `scanNodes_below_cursor`, `scanEdges_below_cursor` |
| `Ddl.lean` | `createIndex`, `populate`, `finishBuild`, `buildInOneBatch`, `queryIndexNumericNodes/Edges`, `nodeScan_native_agrees`, `snapshot_isolated`, `runUnit_spec` |
| `Scan.lean` | `nodeMatches`, `relationshipMatches`, the filtered scans, `redisearchFields` |
| `Unique.lean` | `nativeUniqueQuery`, `fewest`, `ReadOnce` |
| `Decline.lean` | `Pred`, the full `IndexQuery`, and its fold `Pred.toQuery` |
| `Tag.lean` | #3738's tag (string) kind: `encodeValueK`, the four-kind `EncodedTuples` (`et_spec`), `lastWriteWinsT` over `(kind, ColumnKey, id)` |
| `TagSel.lean` | #3738's `Selection` with a string share (`StrSel`, `Scalars`, `SelT`): on numbers every builder and `lookup` is the old `Selection` (`matchesT_lift`, `equalT_numeric`, `rangeT_numeric`, `lookupT_lift`); on strings Cypher's semantics (`equalT_string_matches`, `rangeT_string_matches`, `rangeT_mixed`, `andT_matches`, `conjunctionT_matches`) #2527 adds a geo share (`Scalars.geo`, `geoIn`): a point equality reads its Morton cell (`equalT_point_matches`), a point range the whole grid (`rangeT_point`), `distance()` the abstract cover (`withinT_matches`, `withinT_null`, `withinT_not_point`) |
| `Indexed.lean` | the write hooks' `indexed` pre-filter (#3738, `Staging::indexed`, `indexed_labels`): a label no column names stages nothing (`storedKeys_not_indexed`), so filtering labels and skipping entities left with none stages what the `Writes.lean` models stage (`opChanges_indexedOnly`, `opsChanges_indexed`) |
| `RangeKinds.lean` | #3738's `RangeIndex { numeric, tag }`: `new`, `for_each_stored_key`, `push_encoded`, `add_encoded`, `remove_encoded`, `is_empty`, `memory_usage` are the old numeric model on the numeric share plus the tag kind's own (`pushEncoded_num`, `addEncoded_numeric`, `isEmpty_iff`, `memoryUsage_kinds`); the tag trees are parameters #2527 adds the geo kind (`geoKey`, `pushEncoded_geo`, `addEncoded_geo`, `removeEncoded_geo`) |
| `DistinctDisjoint.lean` | #3738's `DistinctIter` `dedupe` flag: on (`new`) it is `distinctGo` (`distinctGoD_true`); off (`disjoint`, the kinds of one column) it yields the chained streams (`distinctGoD_false_spec`), which is the deduplicated union when no doc occurs twice (`chainRem_disjoint`, `chainRem_initial`) |
| `Rows.lean`, `Bridge.lean`, `Online.lean` | `Selection` row lemmas, the `sizing_batch` / `query_range` glue, and the background builder (`online_build.rs`: a job reads a snapshot and publishes against the entry published at publish time, `publish_stale` / `publish_valid`) |
| `Batch.lean`, `Rebase.lean`, `Memory.lean` | Indexer batch commit and fit (#3566), rebase and catch-up (#3567, #3568), memory usage (#3569) |
| `Cch.lean`, `CchOrder.lean`, `CchTopo.lean`, `CchMetric.lean`, `CchPaths.lean`, `CchSearch.lean`, `CchRoute.lean`, `CchSmall.lean`, `CchSeq.lean` | The CCH path-index contract skeleton and phases 1-3 |
| `-- RUST` comments | The coverage rows: one per Rust function, above the Lean that covers it, with its bucket and theorems |

Path dependencies (`lakefile.toml`): [`../cow_btree`](../cow_btree) for the entry encoding `enc` and the sorted-list lemmas, and [`../core`](../core) for `roundNat`/`bitlen` (IEEE round-to-nearest-even).

## Coverage

The project has 192 coverage rows:

| Bucket | Rows |
|---|---|
| PROVEN | 189 |
| CONDITIONAL | 3 |

- The 13 rows that read or write the tree (`from_entries` (test-only since #2351), `add`, `remove`, `add_batch`, `remove_batch`, `add_encoded`, `remove_encoded`, `is_empty`, `point`, `range`, `empty`, and `FalkorDbIndex::apply` / `apply_writes`) are PROVEN: `cow_btree` proves every reachable tree is well-formed, and `Contract.lean` ties each operation to its model.
- Three CONDITIONAL rows (`node_attrs_set`, `new_node_attrs`, `edge_attrs_set_with`) state their per-entry result (`*_hit`) under an undischarged caller premise: each node's written attribute ids are unique. `Pending::set_node_attribute` keeps them sorted and unique; `set_node_attributes` only `debug_assert!`s it.

## What the model does not cover

- **Gap: string values (#3742).** Rust's `RangeIndex` also has the tag (string) kind, so `n.a = 'x'` and `n.a >= 'x'` are served from the tag trees. The column pipeline here (`IndexColumn`, `queryColumn`, `combineColumns`, `ScanFilter`, `equalCandidates`, the `EN` trees and every theorem built on them: `queryColumn_*`, `matches_resolve`, `nodeFilteredScan_agrees`, `writerRecord_eq_sequential`, ...) models **numeric values only**: a string is never stored and a string operand is declined (`numericOf_declines_string`). The tag trees, `StrSel` and the full `Selection::of` are modelled separately (`Tag.lean`, `TagIndex.lean`, `StrSel.lean`, `TagSel.lean`) and not connected to the column. Building the string pipeline is feature #3742, not done here.
- **Gap: the pipeline's `Selection::of` is the numeric one.** `Selection.of` (`Numeric.lean`), which `queryColumn`, `ScanFilter` and `combineColumns` use, declines an `OR` with a range member (`a = 1 OR a > 7`) and every point query, which Rust's `Selection::disjunction` / `Selection::within` serve (`numericOf_declines_or_range`, `numericOf_declines_point`). The full copy `Tag.ofFull` (`OfFull.lean`) answers them (`ofFull_serves_*`) and carries the coverage rows `Selection::of`, `::disjunction`, `::within`, `::conjunction`, but no pipeline theorem uses it; rebasing the pipeline on it needs the tag and geo shares in the column. A declined query is not an error and loses no row: the scan op falls back to a label scan filtered by the query (`scanOpH_declined`).
- **`BuildCursor::precedes` precondition.** Rust panics (`unreachable!`) on a node cursor against an edge cursor; `BuildCursor.precedes` answers `false` there, so every theorem about it holds under `SameKind` (`precedesChecked` is the panic: `precedesChecked_mixed`). Every column satisfies it: `kind_new`, `kind_place`, `scan_kind`, `sameKind_of_ofKind`, `place_precedes_ok`.
- **The tree's `assert!`s.** `from_sorted` and `insert_batch` panic on unsorted input (`cow_btree` `fromSortedTree`, `insertBatchTree`); `add_sorted` never trips them because every caller passes `sortDedup _` (`addSorted_no_panic`, `addSorted_sortDedup_no_panic`). The numeric tree's `DOC_BYTES` is 8, where the doc-width assert never fires.
- **The tree itself.** The tree is its sorted content list; the tree code is proven in `cow_btree` (including that every reachable tree is well-formed) and `index_layer` (the leaf bytes).
- **Caller uniqueness.** The `*_hit` theorems assume each node's written attribute ids are unique. Created nodes' `new_labels` and bulk/replica record labels are taken to be the node's labels, which is the Rust's own premise (documented in `graph_writes.rs`).
- **The graph's own stores.** How the graph mutates its attribute store, label matrices and `remove_all` is modelled in other projects; here each per-entry outcome is stated against the graph *before* the write.
- **`HashMap` order.** Iteration order is arbitrary, so theorems about a whole map are stated per key. The `bulk`, `rows` and `product` paths have exact staged-ops theorems (`*_changes`); their per-entry outcome follows from `lastOp_ops` as for the other paths.
- **Schema.** Attribute names are assumed unique (`attrNames.Nodup`), which the single `attrs_name` dictionary guarantees.
- **RediSearch.** Under `index-falkordb` nothing reads a Range index from RediSearch. Fulltext and Vector indexes still do (FFI, not modelled here).
- **Array tuples in `Rebase.lean`.** `refresh` and `indexer_insert` push both kinds (`refresh_array_mem`, `indexerInsert_array_mem`), but the invariant theorems (`Inv`, `refresh_inv`, `catchUp_inv`, `insert_inv`) are stated for the scalar tree only. They are also conditional on `Frame` (outside the written set, the two versions agree on what each entity contributes and where it sits); the unconditional specs carry the coverage rows.
- **CCH (`cch/`).** Weights are `Nat` (the f64 left-fold structure is not modelled); arcs are pair-indexed and linked to the slot arrays by `arc_via_slots`; the ordering backend is an arbitrary function (its permutation is checked by `invert`); node space and rank space are related by `invert_spec`, not composed into one statement. Not proven: the slot writes of `seed` (`seedA` is its pair-level result).
- **Counters.** The `u64` generation, commit, version and batch counters are unbounded `Nat`; a wrap at 2^64 is assumed unreachable.
- **Matrix order and size.** `scanNodes_below_cursor` / `scanEdges_below_cursor` assume the label matrix is iterated in ascending row order and a tensor by `(src, dst)` (hypotheses `hasc` / `G.Ordered`, an assumption about GraphBLAS), `buildInOneBatch_entry` that the entity count fits `usize::MAX` (`G.Fits`), and `nodeFilteredScan_agrees` that ids fit a `u64` (`hlt`). Not proven as one induction: "a `Building` column holds exactly the current tuples of the entities below its cursor" over interleaved batches and units of work; its parts are proven separately. `idx as u16` (attribute ids above 65535) is not modelled.
- **Scan op details.** The scan ops' label scan (the pattern's labels, `extra_labels`, the edge cache, undirected orientation) belongs to `ops_traverse`; here the scan is the index label's nodes / the type's edges.

## Build and check

```bash
(cd proofs/native_index && lake build)   # this project (also builds ../cow_btree and ../core)
bash proofs/lean_ci.sh native_index    # build + no sorry/admit/native_decide/unmarked axiom
bash proofs/coverage.sh                # repo-wide coverage report
```

**When you change `graph/src/index/falkordb/`, the native-index functions in `graph.rs`, or the native route of `node_by_index_scan.rs` / `edge_by_index_scan.rs`:**

1. Find the function's `-- RUST` comment in the Lean files.
2. Update its Lean model to match.
3. Re-run the build.

If you change the encoding or the precision guard, re-check `filter_iff_key`; it is the theorem that justifies having no post-filter. If you change `cow_btree`, rebuild this project too, since it imports `cow_btree`. If a theorem stops holding, either the change introduced a bug or the theorem needs a new hypothesis. Either way, say which in the PR.


## Wave 1203 additions (re-target to main @ add693e1a)

| Module | Models | Headline theorems |
|---|---|---|
| `StrSel.lean` | `tag.rs` `StrSel` (nested `Set`/`Window`/`Any`), `ranges`, `merge_ranges`, `intersect_ranges`, `intersect`, `or`/`or_all`, `is_empty` | `ranges_spec`, `mergeRanges_spec`, `mergeRanges_ord`, `intersectRanges_spec`, `intersect_contains`, `orAll_contains`, `isEmpty_contains` |
| `KeySetOr.lean` | `numeric.rs` `KeySet::or`/`or_all`, `Scalars::or_all` | `KeySet.orAll_contains` (WF members), `Scalars.orAll_kinds/_tag/_numeric/_geo` |
| `Disj.lean` | `Selection::disjunction` (member selection parameterised) | `disjunctionWith_spec`, `disjunctionWith_matches` |
| `TagIndex.lean` | `TagIndex` (scalar and array string trees, content model) | `tree_spec`, `rowsAt_mem`, `addEncoded_spec`, `removeEncoded_spec`, `scalars_mem`, `listsHolding_mem`, `isEmpty_iff` |
| `Labels.lean` | `FalkorDbIndex` label counts, `insert_column`/`drop_column`/`label_indexed` | `inv_insert`, `inv_drop`, `labelIndexed_iff` |
| `Staging.lean` | `graph_writes.rs` `Staging` (cached `label_indexed`) | `ask_spec`, `fresh_iff`, `add_spec`, `remove_spec` |
| `ScanNew.lean` | post-#3751 `NodeByIndexScanOp::next`; #4198 `may_return_false_hits`, `confirms_hit` | `scanOpH_declined`, `scanOpH_served`, `scanOpH_confirmed`, `scanOpH_staged`, `served_none_iff`, `nodeServed_none_iff`, `nodeServed_range`, `confirmsHit_of_holds`, `confirmsHit_staged`, `confirmsHit_exact`, `confirmsHit_unambiguous`, `confirmsHit_drops`, `falseHit_ambiguous` |

| `OfFull.lean` | `Selection::of` with the recursion through nested `AND`/`OR` unrolled (`ofF` with fuel, `ofFull`), `Selection::conjunction` generic in `of` | `ofFull_or`, `ofFull_and`, `ofF_fuel` (fuel never runs out), `atoms_sizeOf`, `conjunctionWith_matches`, `ofFull_and_matches` |
| `Geo.lean` | `geo.rs`: `spread`/`morton` on `BitVec`, quadtree `Cell` (`rect`, `interval`), BFS `cover` with the `MAX_RANGES` budget and the coalescing pass, `quantise`/`bounding_rect`/`cover_of` over abstract `f64` (`Ieee`, satisfiable by `Ieee.nat`; geodesy is the oracle `Edges`) | `spread_even/odd`, `morton_toNat`, `mortonN_split`, `Cell.interval_sound`, `coverGo_some`, `cover_superset`, `cover_spec` (sorted, disjoint, gapped, well-formed, at most `MAX_RANGES`), `cover_unique`, `mergeIv_spec`, `coverGo_len`, `quantise_mono`, `boundingRect_widen`, `coverOf_superset`, `coverOf_spec` |
| `Pinned.lean` | Facts mutation testing found no other theorem checked |

Known gaps: `TagSel.ofT`/`disjunctionT` (older, `=`/`IN`-only members) remain as lemmas about leaves; the rows `Selection::of`/`conjunction`/`disjunction` now cite `OfFull`/`Disj`. `cover`'s output is proved a superset of the box (`cover_superset`) and, as its doc promises, sorted by start, pairwise disjoint (indeed gapped: touching ranges are merged), well-formed and at most `MAX_RANGES` long (`cover_spec`, `cover_unique`; `coverOf_spec` for `cover_of`); the disjointness comes from the coalescing pass alone (`mergeIv_spec`), not from the BFS. The float geodesy of `bounding_rect` is an oracle, so that the box contains the disk is not proved (only what is done with the box).
