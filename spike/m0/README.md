# M0: model check of the write/merge protocol (#4030)

`m0.py` explores every interleaving of a queued writer (fork, ops, freeze, publish with the
data-version check), a background merge (snapshot main + a frozen prefix, identity-checked publish
that keeps the data version) and the writer's rebase over a merge. After each publish, the ids a
reader sees must equal the live ids at that data version. Records only: no links, distances or
reachability. Standard library only: `python3 -I m0.py --mode b` (or `a`), `--bug NAME` to plant a bug.

Results (2026-12-05):
- (b) tombstones in W, and (a) a dead set per graph: no violation. Exhaustive at 2 ids, 4-5 ops,
  2 merges (138k-1.16M states); every trace up to 10-17 steps at 3 ids / 5 ops / 3 merges, 2 writers
  (stale check), or 2 concurrent merges.
- Planted bugs caught: rebase keeps the fork's index (consumed graphs come back); merge publish drops
  frozen graphs appended during it; no identity check with 2 concurrent merges (a write is lost);
  (a) delete of a frozen copy lost; (a) rebase without replaying its deletes onto the new main; (a)
  merge publish without carrying over deletes made during it (each: two live copies of an id).
- `b_no_tomb_on_update` is not a bug with `--reader newest` (a newer record hides older copies, W3b's
  rule); with `--reader tomb_only` it is caught, so tombstoning every update lets a reader check
  tombstones only.
