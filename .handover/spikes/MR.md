# MR: the merge's insert rounds, capped as ParlayANN does (#4030)

Ran 21:18 to 21:31 IST by `date` (13 of 45 minutes, the build included). Mac, shared (load average 3.4-5.5 over the
runs, `spike/mr/load.log`, `run.env`, `mw_shape.env`). Binary: `cargo +1.100.0 test --release -p graph --no-run` on
`eb17cae17`.

**Built.** `mr::frac()` in `vector.rs`: `FALKORDB_VECTOR_MERGE_ROUND_FRAC` (unset or 0 = as built) caps each of the
merge's insert rounds at that share of main' as it grows (`max(1, frac x main'.count)`, read at each round, besides the
existing cap at main' itself, so a small main still doubles from a small first round as the build does). The test sets
`mr::OVERRIDE` per arm. Nothing else changes (seeds L1, prune, guard, walk, entry). Test `merge_rounds` (ignored,
measurement): main of SIFT1M's first `MR_MAIN` vectors (raw f32 from the scratchpad's `sift1m_base.bin`) built by the
CREATE INDEX path (`build_main`, 4 threads, batched, 2% prefix doubling); the next `MR_NEW` inserted one at a time into
W, F 5,000, frozen as W freezes them (`W_LBUILD=64` = R); per thread count and arm, one merge of every frozen graph into
that same main; recall@10 at ef 10 / 40 / 100 for main', for a fresh `build_main` of the same live set, and for the
state before the merge (main and every frozen graph), all against exact top 10 over the live set. Queries: the first
1,000 of SIFT1M's query set (`.handover/data/sift128_200000_query.bin`, checked equal to `sift_query.fvecs[:1000]`).
M 32, efC 200, alpha 1.1, no deletes; MW's switches that reach a merge or a query (`run.sh`).

## Bottom line
Folding 100k into 100k at 4 threads: recall@10 at ef 10 / 40 / 100 **.8264 / .9703 / .9948** as built,
**.8793 / .9860 / .9991** capped, a fresh build **.8688 / .9851 / .9981**; rounds **1 -> 35**; merge distance
computations **337.4M -> 361.3M (+7.1%)** (CPU 13.4 -> 16.3 s at 4 threads, 12.3 -> 14.1 s at 1; indicative). At 25k
into 100k: **.8801 / .9872 / .9991** as built, **.8850 / .9892 / .9992** capped, fresh **.8849 / .9863 / .9992**;
rounds **1 -> 12**; **78.9M -> 79.3M (+0.5%)** (CPU 3.3 -> 3.6 s at 4 threads, 3.1 -> 3.1 s at 1). Beyond the brief,
one cell at MW's 1-thread last merge's shape, **535k into 465k** at 4 threads: **.7550 / .9445 / .9874** as built,
**.8128 / .9692 / .9946** capped, fresh 1M **.8313 / .9697 / .9930**; rounds **2 -> 39**; **2,155M -> 2,305M (+7.0%)**
(CPU 124 -> 134 s). **So the cap does explain MW's last-merge recall, by reproduction**: that one uncapped merge alone
lands near MW's 1-thread graph (.7400 / .9399 / .9867) and the capped one near MW's 4-thread graph
(.8135 / .9681 / .9944); MW itself was not re-run, and the query sets differ (1,000 here, 10k there).

## Numbers (one run each; source `spike/mr/new100k.out`, `new25k.out`, `mw_shape.out`)
Recall and distance counts are identical at 1 and 4 threads (the merge's graph does not depend on the thread count);
CPU is the merge's own (`cpu_total`), indicative only.

| | 100k into 100k, as built | capped 0.02 | 25k into 100k, as built | capped 0.02 | 535k into 465k, as built | capped 0.02 |
|---|---|---|---|---|---|---|
| rounds | 1 | 35 | 1 | 12 | 2 | 39 |
| recall@10 ef 10 / 40 / 100 | .8264 / .9703 / .9948 | **.8793 / .9860 / .9991** | .8801 / .9872 / .9991 | .8850 / .9892 / .9992 | .7550 / .9445 / .9874 | **.8128 / .9692 / .9946** |
| fresh build, same live set | .8688 / .9851 / .9981 | | .8849 / .9863 / .9992 | | .8313 / .9697 / .9930 | |
| distances per query, ef 10 / 40 / 100 | 579 / 1,329 / 2,573 | 621 / 1,419 / 2,727 | 541 / 1,234 / 2,341 | 539 / 1,236 / 2,344 | 681 / 1,577 / 3,130 | 710 / 1,666 / 3,319 |
| fresh build, distances per query | 576 / 1,330 / 2,552 | | 541 / 1,217 / 2,294 | | 678 / 1,576 / 3,124 | |
| merge distance computations | 337,372,295 | 361,254,409 (+7.1%) | 78,920,834 | 79,293,523 (+0.5%) | 2,155,307,737 | 2,305,169,748 (+7.0%) |
| merge CPU s, 4 thr. (1 thr.) | 13.4 (12.3) | 16.3 (14.1) | 3.28 (3.13) | 3.61 (3.08) | 124.1 | 134.3 |
| of which reverse-link step, wall ms, 4 thr. | 532 | 1,168 | 168 | 265 | 4,116 | 8,292 |
| unreachable / stranded / lost after | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 |

Before the merge (main plus every frozen graph, each searched): ef 10 recall .9556 at 6,330 distances per query (20
graphs), .9202 at 1,892 (5), .9410 at 29,843 (107). Builds by the CREATE INDEX path, 4 threads: 100k 3.2 s, 125k 4.3 s,
200k 9.0 s, 465k 27.2 s, 1M 73.8 s. Peak RSS of the 1M cell 5.2 GB (`mw_shape.env`).

## What it does not establish
- **MW's own graph.** Not re-run. MW's 1-thread main grew from an empty index through 14 merges (one 245k into 220k),
  F 4,096, under a live writer and reader, on ARM, recall over 10k queries; here main is built by CREATE INDEX and
  folded once, F 5,000, 1,000 queries, on the Mac. The match of the two cells to MW's two graphs is close but is a
  reproduction of the shape, not of the run.
- **Equal work per query.** The capped graph spends 4-8% more distances per query than the as-built and fresh ones in
  the 100k and 535k cells (621 against 579 / 576; 710 against 681 / 678): why (its degree distribution) not measured.
  So "capped above fresh" at 100k is at unequal work; at 535k the capped graph still trails fresh by .019 at ef 10 and
  matches it at ef 40 and above: not explained.
- **The cap's form.** 2% of main' as it grows (count at each round), not ParlayANN's 2% of the final n; with main at
  100k or 465k the first round is already 2,000 / 9,300, so the doubling from a small round never happens in these
  cells. Only 0.02 was run; no sweep.
- **Cost in a live ingest.** +0.5-7% merge distances and -2% to +22% merge CPU (reverse-link step 1.6-2.2x) here; whether that
  changes MW's backlog (the merge already did not keep up) is not measured. Wall-clock: no claim.
- **Deletes.** None in any cell; the delete step and tombstones are untouched by the switch and untested here.
- **Repeats and checks.** One run per cell. Other Rust tests and clippy not run.

## Commits
`eb17cae17` the switch, the test and `run.sh`; then this report with `spike/mr/` (raw outputs, `run_mw_shape.sh`, the
build log). Local only, nothing pushed.
