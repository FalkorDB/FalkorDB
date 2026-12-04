# Spike P1: off-lock seal and merge, the maintenance commit, writer rebase

Branch `claude/fulltext-spike-p1-aad6bb` (from the S1 branch at `58c54ec33`). Throwaway, never
merged. Code: `graph/src/index/falkordb/ftspike/maintenance.rs` (the store),
`maintenance_tests.rs` (tests and the measurement), `segment.rs` (`Segment::merge`).

## Result

The unbuilt half of the storage design works. Off-lock seal, off-lock merge, the maintenance
commit, writer rebase and readers on old versions are built and hold D1 to D4 against a
reference model over 20,000 replayable interleavings and 240 runs on real threads, with no
failing seed.

Two things in the design have to change for it to work this well, and one is a real problem:

1. **A merge must not rewrite the document table under the lock.** Rewriting each moved
   document's home costs about 3 µs per document: 3.1 s of commit lock for a 1M-document
   merge, during which no writer can commit. Recording `old id -> new id` instead holds the
   lock 0.44 ms for the same merge. See "Problems found", 1.
2. **The head needs a container id from birth**, and ids must come from one counter outside
   the versions. See 2 and 3.

## What was built

- **`Version`**: one immutable index version. Term table (term -> df), document table
  (id -> home container, maximum frequency), the active head, a list of containers, exact
  `live_documents` and `total_tokens`. A container is a *frozen* head or a *sealed* segment,
  each with its own delete set. Persistent maps as S1 recommended (`Hybrid`: `imbl` for terms
  and head, `CowBTree` for the document table); also run on plain `imbl`.
- **Freeze** (under the writer, in its fork): the head becomes a frozen container and an empty
  head starts. O(1), because the head's documents already carry its id as their home.
- **Off-lock seal**: `next_seal_job` hands out a frozen head under the commit lock, `run` builds
  the segment with no lock, `commit_maintenance` publishes. The segment keeps the frozen head's
  id and delete set, so the commit swaps one pointer and does not touch the document table.
  Writes go on into the new head throughout, deletes of frozen documents included.
- **Off-lock merge**: `next_merge_job` snapshots the chosen sealed containers and their delete
  sets; `Segment::merge` merges the encoded postings, dropping deleted documents (position
  bytes are copied, not decoded) and remapping the per-document term lists. Zero survivors
  gives no output segment.
- **The maintenance commit** is a function of the version it is applied to
  (`Version::apply_maintenance`). For a merge it removes the inputs, and gives the output a
  delete set equal to *what that version deleted from the inputs since the job's snapshot*
  (a diff of delete sets that skips the 2^16-id containers still shared by pointer). It never
  touches the term table or the statistics, so D4 holds by construction for those.
- **Writer rebase**, two strategies, both tested:
  - `ApplyResults`: the store keeps the maintenance results published while a writer is open;
    at commit the writer applies the ones it missed to its own fork, the same function the
    store applied to the published version.
  - `ReplayChanges`: the writer drops its fork, takes the published version and applies its
    own changes (last write per document) again. This is the shape of the engine's existing
    `VersionedIndex::writer_rebase`.
- **Readers** load the published `Arc` (`arc_swap`), no lock, and keep it.
- Home update on merge, two modes, both tested: `RewriteDocumentTable` and `Alias`.

"The writer lock" in this spike is the **commit lock**: held to publish (a writer's commit, a
maintenance commit) and to hand out a job. A writer's transaction between `begin` and `commit`
holds no lock that maintenance needs.

## What the tests cover

Reference model: a map document id -> analysed document, one per writer commit. After every
writer commit and every maintenance commit the published version is checked against it:

- **D1**: the live documents of the head and of every container are disjoint, their union is
  the model's key set, and each document-table home resolves to the container that holds it.
- **D2**: for every vocabulary term, `df` equals the model's count and the length of the
  version's posting list; the term table's size equals the model's distinct terms.
- Statistics (`live_documents`, `total_tokens`, per-container live counts, head counters), and
  every posting with frequency, maximum frequency and positions.
- **D4**: under the commit lock at each maintenance commit, everything a reader can observe of
  the version before equals the version after.
- **D3**: readers record what a version reads, hold it across later commits, and compare.

Tests (`cargo test -p graph --lib ftspike::maintenance_tests`):

| test | what | ran |
|---|---|---|
| `scripted_off_lock_seal`, `scripted_merge_drops_deleted`, `scripted_writer_rebase` | one scenario per build step, including a delete and an update of a document a seal and a merge moved behind an open writer | 4 configurations each |
| `model_interleaved` | one thread; writer transactions (with rollbacks), seal jobs, merge jobs of 1 to 3 random segments and readers are state machines advanced at random points, so a seed replays exactly | 5,000 seeds x 600 steps x 4 configurations = **12M operations**: 1.09M writer commits of which 341k rebased over 494k maintenance results, 301k seals, 553k merges, 1.82M version checks, 729k reader re-checks |
| `model_threads` | real threads: 1 writer, 1 sealer, 2 mergers, 3 readers | 60 seeds x 3,000 commits x 4 configurations = **720k writer commits**: 105k rebased, 121k seals, 377k merges, 869k version checks, 149k reader re-checks |

Configurations: {`RewriteDocumentTable`, `Alias`} x {`ApplyResults`, `ReplayChanges`}; every
fourth seed on the `imbl` backend, the rest on `Hybrid`. **No failing seed.** Document ids are
spread 40,003 apart, so a few dozen documents cover as many delete-set containers.

Do the tests have teeth? Six bugs planted one at a time were each caught: a merge that loses
deletes made while its job ran (D4, D1), a seal that resets the delete set (D4, D1), a writer
that publishes without rebasing, a merge that rewrites homes of deleted documents (D1), an
alias that forgets an input, alias chains not repointed on a second merge (D1; caught only by
the model tests, not the scripted ones).

Limits of the tests: corpora are tiny (at most 128 documents, 24 terms, documents of 1 to 10
tokens), so nothing here exercises large postings, and the threaded test finds logic races in
the store, not memory races (safe Rust rules those out).

## Problems found

1. **Merge and the document table (the one that matters).** The design stores each document's
   home in the document table. A merge moves documents, so its maintenance commit must fix
   their homes while holding the commit lock:
   - `RewriteDocumentTable` costs ~3 µs per moved document on the `CowBTree` table, one `set`
     at a time: 35 ms for 10k documents, 0.28 s for 89k, **3.06 s for 1M**. With
     `ApplyResults` a writer that forked before the merge pays it a second time in its own
     commit (3.3 s; worst write 6.4 s). A batched insert would be faster but still linear.
   - `Alias` leaves the table alone and records `input id -> output id` in the version:
     0.44 ms of lock for the 1M merge. Cost: a lookup through the alias map on every delete or
     update, and **aliases are never reclaimed** unless the output of a merge is empty; 167
     after 152 seals in the measurement. Bounded by the number of seals ever, not by the
     index size. Reclaiming one needs a live count per original id, or a table sweep.
   - Not built: a merged segment that keeps its largest input's id (only the smaller inputs'
     documents move), or no home at all (probe the segments' id lists on delete).
2. **The head needs its id before it is frozen.** If homes said "head" until the seal, freeze
   or the seal commit would have to write the home of every head document under the lock, and
   the seal commit would not be the pointer swap it is here. With an id from birth, a frozen
   head and the segment built from it are the same container.
3. **Container ids cannot be version state.** S1 kept `next_seg` in the index. A writer's fork
   (freezing its head) and a merge job allocate ids at the same time from different versions
   and would collide. One atomic counter in the store.
4. **A frozen head is a third kind of readable thing.** It is immutable but its documents get
   deleted, so it needs a delete set, and the query path needs head-shaped postings filtered
   by a delete set as well as the plain head and the segment. Any number of frozen heads can
   be outstanding when the sealer is behind; at 20 to 30 times the memory of sealed documents
   (S1), that needs a bound or back-pressure. None is built.
5. **A sealed or merged segment's own `df` and dictionary are not the truth.** The seal builds
   the head as it froze; documents deleted since arrive already dead, masked by the delete
   set. Only the version's term table is exact. The query path (P2) must not score from
   segment-local counts, and must expect a term whose postings are all deleted.
6. **Every exact statistic a delete subtracts must be stored per document in the segment.**
   `total_tokens` needed a per-document token count the S1 segment did not have (+4 B/doc).
7. **`ApplyResults` leans on there being one writer.** It asserts that the fork's delete sets
   contain the job's snapshot, which holds only because nothing but maintenance publishes
   while a writer is open. It also needs the store to keep the results (and through them the
   merged segments) while a writer is open. `ReplayChanges` needs neither, and costs what the
   writer changed (1.6 ms worst in the measurement) rather than what maintenance moved. The
   documents to replay are in the fork's own head, so no second analysis. Recommendation:
   `ReplayChanges`, as the engine already does for index builds.
8. **A test-harness defect, fixed.** The first threaded test hung instead of failing when a
   check failed on the writer thread, because the background threads were never told to stop.

Nothing made D4 itself hard: with the term table and statistics per version and delete sets
per container, a maintenance commit has nothing visible to change.

## Numbers

One run per configuration, no tuning, M5 Mac, release build with the counting allocator.
S1 corpus: 1M documents of 50 Zipf(1.0) words over 200k terms, built as one segment. One
writer does 200k single-document updates of random documents (begin + apply + commit, analysis
not timed), one maintenance thread seals every frozen head, merges segments under 100k
documents whenever there are 8, and halfway merges everything including the big segment; two
readers check `df` against posting counts on held versions throughout (they never failed).

| home update, rebase | write p50 | p99 | p99.9 | worst write | longest commit-lock hold by maintenance | longest rebase |
|---|---|---|---|---|---|---|
| `Alias`, `ApplyResults` | 112 µs | 376 µs | 499 µs | 2.1 ms | **0.44 ms** | 0.66 ms |
| `RewriteDocumentTable`, `ApplyResults` | 111 µs | 391 µs | 522 µs | 6.4 s | **3.06 s** | 3.3 s |
| `RewriteDocumentTable`, `ReplayChanges` | 84 µs | 332 µs | 676 µs | 2.8 s | **2.78 s** | 1.6 ms |

- Seal: 7 to 15 ms off the lock for a 64Ki-token head (1,311 documents); 1 to 3 µs of commit
  lock. 152 seals per run.
- Merge, off the lock: 40 to 60 ms for 10k documents, ~180 ms for 89k, 1.4 to 1.6 s for 1M.
  Commit lock with `Alias`: 6 to 34 µs for the small ones.
- Memory (live bytes over the index): 294 B/doc built, 349 B/doc at the end (7 segments with
  their dead documents and delete sets), **peak ~700 B/doc** while the merge of everything
  had inputs and output alive at once.
- The write times are not comparable with S1's 50 µs: they include `begin`, the publish and
  dropping the old version, with three other threads running. Where the p99 of ~380 µs comes
  from was not looked into.
- The merge policy here is naive and re-merges its own growing output (10k, 19k, 28k, ...);
  it is there to make merges happen, not as a proposal.

Run: `FTB_HOME=alias|rewrite FTB_REBASE=apply|replay cargo test --release -p graph --lib
ftspike_maintenance_measure -- --ignored --nocapture`.

## Not built, not verified

- **The engine.** The store is standalone; `FT_SPIKE` still routes to the S1 index. In the
  engine the index lives inside the graph version, so a maintenance commit has to publish a
  graph version and the rebase has to run in the graph's commit path. The index-build
  machinery in `versioned.rs` (indexer batches, `writer_rebase`) looks like the slot for it;
  that was read, not tried.
- Persistence, the segment checksum, postings in blocks of 128 (the merge copies per-document
  position bytes, which the block layout would change), crash or failure of a job (a job that
  dies leaves its containers marked in flight for ever).
- A merge policy, a bound on outstanding frozen heads, alias reclamation, the two alternatives
  in problem 1.
- More than one writer. Multi-document transactions are covered by the model tests but not
  measured.
- Large data under test: the model tests use tiny corpora; the 1M run checks only `df` against
  posting counts and the final live count.
- Query cost across many containers and through delete sets (P2's subject).
