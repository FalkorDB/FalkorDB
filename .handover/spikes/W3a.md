# W3a (following a deleted node's links)

Branch `spike/vector-engine`, local only. Ran 00:36 to 00:44 IST by `date` (about 8 of 45 minutes). Load average 4.7 (27 users logged in, not idle) at the timed run, so p50 is a side column.

## Changed
- `graph/src/index/falkordb/vector.rs` (+~110 lines): `DEAD_MODE` / `dead_mode()` (0 skip = P0, 1 one hop, 2 two hops; env `FALKORDB_VECTOR_DEAD`, default 1). `search_into`: a dead neighbour is stamped visited and passed through (its links are expanded; its live neighbours are scored with their own vectors and enter the list; it is never scored or listed; at two hops a dead neighbour of a dead one is passed through too, a dead one past the hop budget is left unstamped). New `live_with_dead_neighbours`, used by `back_edges` and `back_edges_grouped`: where the prune pool used to drop dead neighbours, it now adds their live neighbours (exact distances, deduplicated by `robust_prune`).
- `src/commands/debug.rs`: `GRAPH.DEBUG VDEAD [n]` sets/reads the mode at run time (one binary, three behaviours). Drivers: `spike/verify/w3a_run.sh` (repros per mode), `spike/w3a/w3a.py` (recall table). F and FALKORDB_VECTOR_BATCH unset throughout.

## Reachability (V0 repros, `FALKORDB_VECTOR_DEAD` set per server; found/live as V0 printed them)
| repro | skip | one hop | two hops |
|---|---|---|---|
| check8 create,update,delete,label (3000 writes; KNN(k=all) rows/live at step 1500, 2250, 3000) | 240/276, 270/274, 319/320; self-query 1 of 320 missing | 276/276, 274/274, 320/320; 0 missing | same as one hop, 0 missing |
| check6 (delete 500 in one write) | 1299/1300 | 1300/1300 | 1300/1300 |
| check5 (4 writers, 3 readers, 20 s; in-query violations) | 738 of 1624 reads | 0 of 1680 | 0 of 1966 |
| check7 (300 copies of ONE vector by writes, no deletes) | 1793/1800 | 1793/1800 | 1793/1800 |

Deletes and updates: every live node found with one hop (and two). check7 is not a delete problem (inserts only; 7 of 300 identical vectors unreachable in all modes: distance-0 ties in the prune, V0's repro 3, left open). check5's final snapshot: skip leaves 3,214 live nodes out of 11,660; one hop and two hops 0.

## Recall and distance evaluations (16k SIFT d128, M 32, efC 200, random cumulative deletes, 1,000 queries, recall@10 against numpy brute force over live nodes; cell = recall / dist evals per query / p50 ms)
One build, deletes by DELETE queries (no repair writes), mode switched by `VDEAD`; ef set by k = ef on an index with efRuntime 1 (L = max(efRuntime, k)).
| del% | ef | skip recall / evals / p50 | one hop | two hops |
|---|---|---|---|---|
| 0 | 10 | 0.9367 / 419 / 0.16 | 0.9367 / 419 / 0.16 | 0.9367 / 419 / 0.16 |
| 0 | 40 | 0.9977 / 882 / 0.22 | 0.9977 / 882 / 0.22 | 0.9977 / 882 / 0.22 |
| 0 | 100 | 0.9999 / 1517 / 0.33 | 0.9999 / 1517 / 0.33 | 0.9999 / 1517 / 0.33 |
| 5 | 10 | 0.9290 / 403 / 0.16 | 0.9628 / 820 / 0.17 | 0.9680 / 1302 / 0.19 |
| 5 | 40 | 0.9975 / 846 / 0.22 | 0.9986 / 1590 / 0.25 | 0.9990 / 2233 / 0.27 |
| 5 | 100 | 0.9998 / 1454 / 0.34 | 0.9998 / 2449 / 0.37 | 0.9998 / 3118 / 0.41 |
| 10 | 10 | 0.9216 / 384 / 0.17 | 0.9755 / 1169 / 0.19 | 0.9869 / 2469 / 0.24 |
| 10 | 40 | 0.9966 / 806 / 0.23 | 0.9991 / 2104 / 0.28 | 0.9994 / 3598 / 0.34 |
| 10 | 100 | 0.9998 / 1387 / 0.34 | 0.9999 / 3035 / 0.43 | 0.9999 / 4478 / 0.50 |
| 20 | 10 | 0.9061 / 347 / 0.16 | 0.9899 / 1571 / 0.22 | 0.9974 / 3942 / 0.34 |
| 20 | 40 | 0.9955 / 730 / 0.23 | 0.9998 / 2605 / 0.33 | 0.9998 / 4973 / 0.49 |
| 20 | 100 | 0.9996 / 1261 / 0.37 | 1.0000 / 3515 / 0.54 | 1.0000 / 5640 / 0.67 |
| 40 | 10 | 0.8642 / 283 / 0.16 | 0.9967 / 1798 / 0.21 | 0.9997 / 5286 / 0.36 |
| 40 | 40 | 0.9880 / 582 / 0.22 | 1.0000 / 2722 / 0.33 | 0.9998 / 5843 / 0.50 |
| 40 | 100 | 0.9986 / 1002 / 0.34 | 1.0000 / 3430 / 0.51 | 0.9998 / 6176 / 0.67 |
Read: skip loses recall as deletes grow (ef 10: 0.937 to 0.864 at 40%; ef 100: 0.9999 to 0.9986) but its evals drop (dead nodes are never scored). One hop holds ef 10 at 0.963 / 0.976 / 0.990 / 0.997 for 5/10/20/40% and ef 40 at 0.9986 or better, for 2.0x / 2.8x / 3.8x / 4.3x the distances of the 0% cell at ef 10 (820, 1169, 1571, 1798 vs 419) and about 1.7x to 3.4x at ef 100 (vs the 0% cell). Two hops adds recall only at ef 10 (0.987 / 0.997 / 0.9997 vs 0.976 / 0.990 / 0.997) and costs 1.6x to 2.9x more distances than one hop (5,286 vs 1,798 at 40%, ef 10); at ef 40 and 100 it is no better (slightly lower at 40%).

## Tests rerun (one hop on, the default)
- `tests/test_native_vector_spike.py`: 6 of 6 pass. V0 check 3a (`check3.py on a`): all 6 variants pass (write returns in 0.00 s beside a 3 s read; read equals the pre-write KNN). `cargo test -p graph vector` builds and passes (the filter matched no unit tests beyond those run by K1).

## What the numbers do not establish
- Reachability is shown by 4 repros at 300 to 2,000 nodes and one 20 s stress; no proof, and no run at the 16k scale with churn writes after the deletes. The recall table has no writes after the deletes, so it measures only the search-side pass-through; the prune-side change is tested only by the churn repros. I did not run each half alone to say which one fixes which repro.
- Dead slots are never recycled and never cleaned out of live lists except when a prune happens to rewrite a list; the dead set and the dead nodes' stale links grow without bound here (W3b territory). Pass-through reads the dead node's links from W, so freezing, merging or compacting must keep them.
- The eval cost is the extra work of a read at a given delete rate; it grows with the dead fraction (about 4x at 40% dead, ef 10). Latency p50 under load 4.7, one run per cell; the mode costs 0.03 to 0.2 ms at one hop.
- check7 (identical vectors) stays broken in all modes; one-at-a-time inserts only; no frozen graphs; single run per cell.

Commit: 3580590ce.
