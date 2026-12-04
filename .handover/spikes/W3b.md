# W3b: id-keyed records, and how deletes are stored (#4030)

Branch `spike/vector-engine`, local only. Ran 00:44 to 01:45 IST by `date` (about 61 of 120 minutes).

## Built (`graph/src/index/falkordb/vector.rs` +911 / -280; `tests/test_native_vector_spike.py` +60; drivers in `spike/w3b/`)
- **Layout (`Records`, l. 294), close to the prototype.** Each block holds 32 ids, with a `u32` presence bitmap and fixed records packed by rank. A two-level directory leads to the blocks (`Arc<Vec<Option<Arc<DirPage>>>>` -> 64 `Arc<Block>`). Copy-on-write is per block, through `Arc::make_mut`. Dead state lives outside the blocks.
- **Where it differs from the prototype:**
  - A record is R + 10% = 71 `u32` (284 B), not 32.
  - A block's records are one `Vec<u32>`.
  - A record is never removed: a dead one keeps its links, so the search can pass through it.
  - In-degrees are an id-keyed `CowVec` (W only, dropped at freeze).
  - K frozen graphs instead of one frozen graph plus a main.
  - One roaring bitmap per graph, not per-block dead pages.
  - Slots and the two slot maps are gone; the search's visited stamps are by node id.
- **Switch `FALKORDB_VECTOR_TOMB`, read at CREATE INDEX: (a) = 0, (b) = 1.**
  - **(a) one dead bitmap per graph.** A removal (`remove_everywhere`, l. 1576) looks in every frozen graph's directory. It marks the id dead in each graph that holds a live record of it, which makes that frozen graph's struct and bitmap writable (links stay frozen). The reader checks the candidate's own graph only.
  - **(b) tombstones in W.** A removal writes only W's set, even when W has no record of the id. The set freezes with W.
  - **Reader rule in (b):** a record of x in graph i is dead iff graph i's set has x, or some newer graph has a tombstone **or a record** of x. A newer record means x was updated or reissued since.
  - **Lookups in (b):** each dead check in graph i makes up to 2 probes per newer graph (tombstone set, then directory), stopping at the first hit. With 2 frozen graphs: up to 4 probes per check in the oldest graph, 2 in the next, 0 in W.
- **Reissue or update while the old record is in W.** The insert overwrites the record (`insert`, l. 1135). Old targets left with no incoming link go into the new record, room permitting.
  - `FALKORDB_VECTOR_GHOST` (default 1) also keeps the overwritten record as a **ghost** under the same id. Search and prune pass through a ghost whenever the id is reached, so links that pointed at the old node still lead to its old neighbours.
  - Ghost links do not count in in-degree. Ghosts freeze with W.
  - The search passes through a dead entry; frozen entries can die.
- **Tests:**
  - Rust `reissue_and_update_across_graphs`, under (a) and (b), with 2 frozen graphs plus W, covers:
    - delete, then reissue of the same id, with the old record frozen and with it in W;
    - an update, old record frozen and in W;
    - an id that returns on a node outside the index;
    - a further freeze, then more churn.

    It asserts that KNN(k=all) equals the live set, that no node comes from two graphs (dedup counter), and that every node is found by its own vector.
  - Rust `churn_keeps_every_live_node_reachable`: 3,000 random create/update/delete operations, lowest free id first, F 0 and 100, both modes, both ghost settings.
  - Python `test_reissue_and_update_across_graphs`: the same cases through the engine, which did reissue the deleted id every time.
- **Broken on purpose** (reverted), the Rust test catches both:
  - (a) skips the frozen graphs on delete;
  - (b) ignores newer records.

  A first version of the test missed both, because the query's dedup by node hid the stale record. The dup counter assert now catches them.

## Correctness (release, `FALKORDB_VECTOR_DEAD` 1 = one hop; logs in `spike/w3b/logs/`)
- **P0 tests:** 7 of 7 (6 plus mine) for (a) and (b), F unset and F = 100.
- **Rust tests:** pass. Recall@10 = 0.909 / 0.982 / 1.0 at L 10/20/50; after 10% deleted, 0.980 / 0.999 / 1.0.
- **Every V0 run, (a) and (b) alike:** extra-in-KNN 0, no dead or doubled node returned. **The dead state is correct in both.** What fails is reachability.

| repro | (a) F unset | (a) F 100 | (b) F unset | (b) F 100 | ghost off (a / b, F unset) | W3a slots |
|---|---|---|---|---|---|---|
| 3a (6), 3b (3) | 6, 3 | 6, 3 (51 freezes) | 6, 3 | 6, 3 | 6, 3 | pass |
| check8 (k=all rows, self-query) | all, 0 missing | MISSING 2 at step 2250, 0 at end | all, 0 | same as (a) | all, 0 | all, 0 |
| check6 | 1300/1300 | 1300/1300 | 1300/1300 | 1300/1300 | 1300/1300 | 1300/1300 |
| check5 (dup vectors): violations / missing at end | 89 / 13 | 476 / 0 | 101 / 11 | 443 / 0 | 122 / 64, 141 / 52 | 0 / 0 |
| check5u (my copy, every vector unique) | 0 / 0 | 378 / 0 | 0 / 0 | 342 / 1 | 0 / 0, 0 / 0 | not run |

**Reading the table:**
- **check5 with F unset.** Its losses come from duplicate vectors (check7's bug). Id keys make that bug show where slots did not: an update overwrites the record that the old in-links lead to. Ghosts reduce the loss (13 missing at the end against 64 without them). With unique vectors (check5u) nothing is lost.
- **With F = 100, losses are transient**, in both (a) and (b), with or without ghosts. Frozen graphs are never repaired, and one hop does not get past clusters of dead nodes. check8 at F 100 with two hops: no MISSING, 0 of 320 not found.
- The Rust churn test at F 100 loses 2 nodes with ghosts off and 0 with ghosts on.

## Cost
Load average 5.4 to 8.4 during all timing (27 users; it was 3.4 to 7 before I started), one run per cell. Slot = W3a's binary, run in the same session.

**For insert-only cells, (a) and (b) run the same code**, so their differences are noise: up to 1.7x at p99, e.g. 4k/100/4 readers, 11.3 against 19.3 ms.

**W1 native cells, write latency p50/p99 in ms (m = max of 30):**

| start | vecs/q | readers | slot | id (a) | id (b) | KiB copied per write: slot / id |
|---|---|---|---|---|---|---|
| 1k | 1 | 0 | .15/.22 | .15/.40 | .16/.41 | 71 / 104 |
| 1k | 10 | 0 | .74/.92 | .77/3.3 | .81/1.0 | 308 / 384 |
| 1k | 100 | 0 | 6.9/7.5m | 7.8/8.9m | 7.5/8.1m | 713 / 693 |
| 4k | 1 | 0 | .18/.29 | .19/.74 | .19/.41 | 105 / 169 |
| 4k | 10 | 0 | .94/2.9 | 1.0/2.9 | 1.1/1.5 | 541 / 863 |
| 4k | 100 | 0 | 8.5/12.9m | 9.7/12.9m | 10.7/12.5m | 1492 / 1533 |
| 16k | 1 | 0 | .25/.42 | .26/1.5 | .25/1.1 | 163 / 234 |
| 16k | 10 | 0 | 1.4/2.9 | 1.4/3.0 | 1.5/6.0 | 743 / 1377 |
| 16k | 100 | 0 | 11.3/18.6m | 11.1/12.4m | 11.7/21.9m | 3404 / 4472 |

The 4-reader rows are in `spike/w3b/out/tables.md`: the same pattern, with more noise.

- **Apply time per vector at 100 vectors per write:** slot 50 / 66 / 96 µs, id 56 / 75 / 91 µs at 1k / 4k / 16k. The search is 37 / 50 / 74 µs against 43 / 58 / 70: each list read is a two-level directory step plus a popcount.
- **Copy-on-write:**
  - The id layout copies 1.25 to 1.85x the bytes of slots at 1 and 10 vectors per write, and 1.0 to 1.3x at 100.
  - That is 77 / 170 / 495 blocks per 100-vector write, 0.7 / 1.5 / 4.3 MiB. Directory pages add 1 to 5 KiB.
  - Why: a block is up to 9 KiB (32 × 284 B), while a slot page is 4 KiB.
  - Making W writable now copies only the in-degree page table.

**Deletes: 12,000 SIFT, F 4001, so 2 frozen graphs of 4,001 plus a W of 3,998. Random victims, about 2/3 of them frozen. No readers.**

| mode | dels/write | write p50/p99 ms | remove µs/write | directory probes/write | bitmap bytes cloned/write | frozen struct+list bytes/write |
|---|---|---|---|---|---|---|
| (a) | 1 / 10 / 100 | .10/.17, .10/.84, .28/.38m | 0.3 / 1.1 / 5.1 | 3 / 30 / 300 | 115 / 1008 / 2947 | 124 / 361 / 368 |
| (b) | 1 / 10 / 100 | .10/.16, .10/.17, .27/.33m | 0.2 / 0.7 / 5.0 | 1 / 10 / 100 | 315 / 1006 / 2916 | 0 |

**Reader, same graphs, 300 KNN, cells (a) | (b):**

| after | k (= L) | p50/p99 ms | dist evals/q | extra lookups/q, (b) only |
|---|---|---|---|---|
| 0 deletes | 10 | .20/1.98 \| .21/.84 | 881 | 1,808 |
| 0 deletes | 100 | .43/.51 \| .47/.91 | 2,764 | 5,721 |
| 3,000 deletes (25%) | 10 | .33/.42 \| .33/.41 | 2,600 | 12,605 |
| 3,000 deletes (25%) | 100 | .72/.90 \| .72/.89 | 4,341 | 22,925 |

- (b) makes about 2 lookups per distance evaluation with no deletes, and about 5 at 25% dead.
- At K = 2 the latency is the same within noise. The largest gap is +9% p50 at k 100 with no deletes.
- Pass-through raises evaluations about 3x at 25% dead, the same in both modes. No duplicates in any run.

## Pick
**(b).**
- A delete touches W only: 1 probe and 1 small bitmap, whatever K is.
- Frozen graphs stay fully immutable, links and dead state alike. A merge (W4) can then read them beside writers, and no version ever copies a frozen graph's struct or bitmap.
- (a)'s cost per write grows with the number of graphs a write touches, times the size of their dead bitmaps: every write clones each touched roaring whole, because the published version shares it. That cost is small here (3 KB per write) but unbounded until a merge.
- (b)'s price falls on the reader: about 2 to 5 probes per distance at K = 2, not measurable in latency. It grows with K and with the dead fraction, so it relies on merges keeping K small.
- A cheaper (b) is possible: one "touched" bitmap (records plus tombstones) per graph would halve the probes. Not tried.

**On the id-keyed layout itself:**
- Updates and reused ids are correct under both modes.
- Reissue in W must overwrite, and that loses paths that slots kept. Ghosts recover most of them, but not under duplicate vectors.
- It copies up to 1.85x more per small write.

## Not established
- Reader cost at K = 7 or 15, or at 100k to 1M ids, where (a)'s bitmap clones (8 KiB per dense 64K range) and (b)'s probes both grow.
- A quiet machine: load was 5 to 8, one run per cell, and (a) and (b) differ by up to 1.7x on identical code.
- Recall under churn with ghosts.
- Ghost memory: one extra record per reissued id, held until a merge.
- Whether ghosts are the right repair: a merge (W4) should drop them.
- check7 (identical vectors) is left open, and it is worse with id keys.
- Frozen-graph reachability needs two hops or a merge.
- Memory of `Records` against slot pages was not measured (`record_bytes()` exists).
- Clippy was already failing on the branch before W3b (K1's `attribute_store.rs`, B1's doc comments), and I left it.

Commit: `991533302` (code, tests, drivers, results); this line in a follow-up commit. Untracked: `spike/w3b/slot.dylib` (W3a binary) and `spike/w3b/idkeyed.dylib` for A/B reruns.
