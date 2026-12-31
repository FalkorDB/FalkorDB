import FalkorNativeIndex.Rows
set_option linter.unusedSimpArgs false

/-!
# The background index builder as a transition system (`online_build.rs`, #2355 / #3585)

A job builds one generation of one index: it reads a batch on a new build version (a snapshot of the
published entry), publishes it through the host's global lock, and runs again while the generation
is `Building`. Threads are an interleaving parameter: the pool runs any queued job next (`PoolStep`), what
is published when a job's publish runs is a free `World` (`mid`: writers, other commits, a drop and a
re-create may all have happened since the read), and whether a fitted batch is too large or refused is a
parameter (`Outcome`), so every statement holds for every interleaving. The published entry of the index is
the model `EN` (`Rebase.lean`: generation, state, `read`), a batch's commit is `EN.indexerApply`. A batch
carries the identity of the entry it was built on (`readPhase` returns the snapshot) and is fitted against
the entry published at publish time (`discardedAgainst`, `Batch.lean`) before anything is applied.
-/

namespace NI

/-- `Step` (`online_build.rs`): what a job's batch did. -/
inductive Step where
  | more | tooLarge | failed | done | cancelled
deriving DecidableEq, Repr

-- RUST graph/src/index/falkordb/online_build.rs `standing` [PROVEN] Online.lean standing: jobStep_standing, jobStep_recreated, jobStep_done, jobStep_dropped
/-- `standing`: `None` while the job's generation is `Building` here; `Done` once it is `Ready`;
    `Cancelled` when the index is gone or is another generation. -/
def standing (en : Option EN) (generation : Nat) : Option Step :=
  match en.map (fun e => (e.generation, e.isBuilding)) with
  | some (g, true) => if g = generation then none else some .cancelled
  | some (g, false) => if g = generation then some .done else some .cancelled
  | none => some .cancelled

/-- `Sizing`. -/
structure Sizing where
  floor : Nat
  cap : Nat
  catchUpMax : Nat

/-- `BuildJob`: the generation it builds and its batch limit (starts at `cap`). -/
structure Job where
  generation : Nat
  limit : Nat
deriving DecidableEq

-- RUST graph/src/index/falkordb/online_build.rs `BuildJob::new` [PROVEN] Online.lean Job.new (limit = cap)
def Job.new (sz : Sizing) (generation : Nat) : Job := ⟨generation, sz.cap⟩

/-! ### The test sizing (#4133, `GRAPH.DEBUG INDEX_BUILD`)

`set_test_sizing`, `Sizing::test`, `MAX_TEST_BATCH`, `TEST_BATCH` and the batch delay are in every
build (#4133 dropped the `test_hooks` feature); while `TEST_BATCH` is 0, as it is unless
`GRAPH.DEBUG INDEX_BUILD` set one, `Builder::sizing` is the builder's own, `builderSizing own 0`
(`builderSizing_own`). -/

-- RUST graph/src/index/falkordb/online_build.rs `Sizing::fixed` [PROVEN] Online.lean Sizing.fixed (floor = cap = n, catch-up u64::MAX; used by Sizing::test and the tests): builderSizing_floor_le_cap
/-- `Sizing::fixed(n)`: floor = cap = `n`, catch-up unlimited (`u64::MAX`). -/
def Sizing.fixed (n : Nat) : Sizing := ⟨n, n, 2 ^ 64 - 1⟩

-- RUST graph/src/index/falkordb/online_build.rs `set_test_sizing` [PROVEN] Online.lean setTestSizing (#4133, every build, called by GRAPH.DEBUG INDEX_BUILD; the two atomics it stores): setTestSizing_zero (batch 0 clears the delay)
/-- `set_test_sizing(batch, delay_ms)`: the `(TEST_BATCH, TEST_BATCH_DELAY_MS)` it stores. -/
def setTestSizing (batch delayMs : Nat) : Nat × Nat := (batch, if batch = 0 then 0 else delayMs)

/-- `SIZING`, the builder's own: floor 10,000, cap 4,000,000, catch-up at most 10,000. -/
def SIZING : Sizing := ⟨10000, 4000000, 10000⟩

/-- `MAX_TEST_BATCH` = `SIZING.cap`, the largest batch `GRAPH.DEBUG INDEX_BUILD` accepts. -/
def MAX_TEST_BATCH : Nat := SIZING.cap

-- RUST graph/src/index/falkordb/online_build.rs `Sizing::test` [PROVEN] Online.lean Sizing.test (#4133: Sizing::fixed(batch) up to SIZING.floor, else SIZING with cap = batch): sizingTest_floor_le_cap, sizingTest_small, sizingTest_large (floor and catch_up_max are SIZING's above the floor), sizingTest_cap_le (cap <= SIZING.cap for any batch <= MAX_TEST_BATCH)
/-- `Sizing::test(batch)`: `Sizing::fixed(batch)` up to `SIZING`'s floor, above it `SIZING` with `batch`
    as its cap (so its catch-up stays limited at `SIZING.catch_up_max`). -/
def Sizing.test (batch : Nat) : Sizing :=
  if batch ≤ SIZING.floor then Sizing.fixed batch else { SIZING with cap := batch }

-- RUST graph/src/index/falkordb/online_build.rs `Builder::sizing` [PROVEN] Online.lean builderSizing (#4133, own while TEST_BATCH = 0, else Sizing::test(TEST_BATCH); TEST_BATCH is 0 unless GRAPH.DEBUG INDEX_BUILD set one: builderSizing own 0): builderSizing_own, builderSizing_floor_le_cap
/-- `Builder::sizing`: the builder's own while `TEST_BATCH` is 0, else `Sizing::test(TEST_BATCH)`. -/
def builderSizing (own : Sizing) (testBatch : Nat) : Sizing :=
  if testBatch = 0 then own else Sizing.test testBatch

/-- Going back to the builder's sizing (`0`) clears the delay too: no test sleep is left behind. -/
theorem setTestSizing_zero (d : Nat) : setTestSizing 0 d = (0, 0) := rfl

theorem builderSizing_own (own : Sizing) : builderSizing own 0 = own := rfl

/-- `Sizing::test` keeps `floor ≤ cap`. -/
theorem sizingTest_floor_le_cap (b : Nat) : (Sizing.test b).floor ≤ (Sizing.test b).cap := by
  unfold Sizing.test; split
  · exact Nat.le_refl _
  · simp [SIZING] at *; omega

/-- Every sizing a step can use keeps `floor ≤ cap`, the premise of `jobStep_limit_le_cap`. -/
theorem builderSizing_floor_le_cap (own : Sizing) (hf : own.floor ≤ own.cap) (b : Nat) :
    (builderSizing own b).floor ≤ (builderSizing own b).cap := by
  unfold builderSizing; split
  · exact hf
  · exact sizingTest_floor_le_cap b

/-- A test batch up to the floor is fixed: floor = cap = `b`. -/
theorem sizingTest_small (b : Nat) (h : b ≤ SIZING.floor) : Sizing.test b = Sizing.fixed b := by
  simp [Sizing.test, h]

/-- A test batch above the floor is `SIZING` capped at `b`: the builder's floor and catch-up limit, so a
    batch reads at most `b` and limits its catch-up as a build's own does. -/
theorem sizingTest_large (b : Nat) (h : SIZING.floor < b) :
    (Sizing.test b).floor = SIZING.floor ∧ (Sizing.test b).cap = b ∧
      (Sizing.test b).catchUpMax = SIZING.catchUpMax := by
  have : ¬ b ≤ SIZING.floor := Nat.not_le.mpr h
  simp [Sizing.test, this]

/-- Any batch `GRAPH.DEBUG INDEX_BUILD` accepts (`b ≤ MAX_TEST_BATCH`) gives a cap no larger than `SIZING`'s. -/
theorem sizingTest_cap_le (b : Nat) (h : b ≤ MAX_TEST_BATCH) : (Sizing.test b).cap ≤ SIZING.cap := by
  unfold Sizing.test; split
  · simp [Sizing.fixed, SIZING] at *; omega
  · simpa [MAX_TEST_BATCH] using h

-- RUST graph/src/index/falkordb/online_build.rs `Builder::new` [PROVEN] Online.lean World (stopped = false initially), Sizing: the builder's state
/-- The system a job acts on: the published entry of its index, whether the builder was stopped, whether the
    graph is still alive (`Weak::upgrade`). -/
structure World where
  pub : Option EN
  stopped : Bool
  alive : Bool

-- RUST graph/src/index/falkordb/online_build.rs `BuildJob::read` [PROVEN] Online.lean readPhase (#4133: sizing = Builder::sizing (builderSizing, Sizing::test while set); limit clamped to the sizing's cap, `self.limit.min(sizing.cap)`; the test delay is a sleep, no state): readPhase_size (floor <= batch <= max limit floor), readPhase_size_cap (batch <= max cap floor under any sizing); stopped / dead graph / standing end the job before reading; #4321 a vector index's batch that cannot be made ends it Failed and one no longer wanted Cancelled, either with nothing published (a column's add never fails): jobStepAdd, jobStepAdd_error, jobStepAdd_added; tested by a_vector_batch_that_cannot_be_made_ends_the_build and a_vector_batch_nobody_wants_publishes_nothing
/-- `BuildJob::read`: the batch size and the snapshot entry the batch is built on (`new_build_version` then
    `indexer_prepare`: `Never None`, the index is `Building` in this version), or the step that ends the job
    before reading. Since #4133 the limit is clamped to the sizing's cap (`self.limit.min(sizing.cap)`), and
    `sz` is `Builder::sizing()`: the builder's own, or `Sizing::test(batch)` while `GRAPH.DEBUG INDEX_BUILD`
    set one (`TEST_BATCH`; `BuildJob::step` and `BuildJob::read` each load it, so a command between the two loads
    gives them different sizings: `jobStepRace`; the test delay is a sleep, no state). -/
def readPhase (sz : Sizing) (w : World) (j : Job) : Except Step (Nat × EN) :=
  if w.stopped then .error .cancelled
  else if !w.alive then .error .cancelled
  else match standing w.pub j.generation with
    | some st => .error st
    | none => match w.pub with
      | some e => .ok (sizingBatch sz.floor ((indexBuildRead w.pub).getD 0) (min j.limit sz.cap), e)
      | none => .error .cancelled

/-- What the host's commit does with a batch whose fit against the published entry was not discarded (a
    parameter): the catch-up was too large and the batch is discarded, it was published, or it was refused
    (`validate`, or the compare-and-swap). -/
inductive Outcome where
  | tooLarge | published | refused
deriving DecidableEq, Repr

/-- The entry after a published batch of `entities` that read to `next` (`commit_indexer_batch` on this
    index: the entry's `indexer_apply`, `read` counted). -/
def commitEntry (work : EncodedTuples) (next : Option BuildCursor) (entities : Nat) (w : World) : World :=
  { w with pub := w.pub.map (fun e => (e.indexerApply work next entities).1) }

/-- The entry the batch leaves in its build version: the snapshot with the batch applied (`indexer_prepare`). -/
def batchEntry (snap : EN) (work : EncodedTuples) (next : Option BuildCursor) (entities : Nat) : EN :=
  (snap.indexerApply work next entities).1

-- RUST graph/src/index/falkordb/online_build.rs `Builder::commit` [PROVEN] a batch's commit is the fit `fitDiscards` (= IndexEntry::discarded_against, Batch.lean) of the batch's own entry (`batchEntry`, built on the read snapshot) against the entry published now, then the parameter `Outcome` and, when published, commitEntry (= EN.indexerApply of Rebase.lean on the index's entry; the version fit itself is Batch.lean's commitIndexerBatch): publish_read, commitEntry_generation
/-- `Graph::indexer_fit`'s first test, `IndexEntry::discarded_against`: the batch's entry against what is
    published now. `none` iff the entry is there at the batch's generation and no other batch committed since
    the snapshot (`commits + 1`). -/
def fitDiscards (snap : EN) (work : EncodedTuples) (next : Option BuildCursor) (entities : Nat)
    (pub : Option EN) : Option Discarded :=
  discardedAgainst (batchEntry snap work next entities).proj (pub.map EN.proj)

-- RUST graph/src/index/falkordb/online_build.rs `BuildHost::publish` [PROVEN] Online.lean publishPhase: the host's global lock is the interleaving parameter (`Outcome`); the closure runs unless the builder stopped (jobStep_stopped, publish_noop), against the entry published at publish time (`mid`), not the read snapshot: publish_stale (dropped / re-created / another batch committed: nothing published, the replacement untouched), publish_valid (a valid batch keeps its generation and advances its commit count)
/-- `BuildJob::step` after the read: publish holding the host's lock, against the entry published *now* (`w`).
    After the stop, or once the graph is gone (the job does not hold it while it reads, #4321), nothing is
    published (`builder.stopped()` is checked again under the lock). A batch the
    fit discards (the index dropped, created again, or another batch committed) publishes nothing and the
    step is `standing` of what is published (`Ok(_)` arm); otherwise the outcome decides. -/
def publishPhase (snap : EN) (work : EncodedTuples) (next : Option BuildCursor) (entities : Nat)
    (generation : Nat) (o : Outcome) (w : World) : Step × World :=
  if w.stopped || !w.alive then (.cancelled, w)
  else match fitDiscards snap work next entities w.pub with
    | some _ => ((standing w.pub generation).getD .more, w)
    | none =>
      match o with
      | .tooLarge => (.tooLarge, w)
      | .published =>
        let w' := commitEntry work next entities w
        ((standing w'.pub generation).getD .more, w')
      | .refused => (.failed, w)

/-- The new limit. -/
def nextLimit (sz : Sizing) (st : Step) (entities limit : Nat) : Nat :=
  match st with
  | .more => min (limit * 2) sz.cap
  | .tooLarge => max (entities / 2) sz.floor
  | _ => limit

-- RUST graph/src/index/falkordb/online_build.rs `BuildJob::step` [PROVEN] Online.lean jobStep/publishPhase/nextLimit: jobStep (reads at `w`, publishes at `mid`, any world), jobStep_standing, jobStep_stopped, jobStep_dead, publish_dead, jobStep_dropped, jobStep_recreated, jobStep_done, publish_noop, publish_stale, publish_valid, jobStep_limit_le_cap, publish_read; completed batches compose to the full build: runBatches_cover (with Build.lean scanNodes_below_cursor); #4133 sizing = Builder::sizing() (builderSizing, floor <= cap kept: builderSizing_floor_le_cap); step and read each load Builder::sizing(), so GRAPH.DEBUG INDEX_BUILD between the loads gives two sizings: jobStepRace (= jobStep when equal: jobStepRace_same; limit bounded: jobStepRace_limit_le), the mvcc_stats record is a counter no theorem reads
/-- One whole `BuildJob::step`: it reads at `w` and publishes at `mid`, the world when the publish runs (anything:
    other jobs, writers, a drop, a re-create happened in between; `mid` is used only if the read succeeded). -/
def jobStep (sz : Sizing) (work : EncodedTuples) (next : Option BuildCursor) (o : Outcome) (w mid : World)
    (j : Job) : Step × World × Job :=
  match readPhase sz w j with
  | .error st => (st, w, j)
  | .ok (entities, snap) =>
    let r := publishPhase snap work next entities j.generation o mid
    (r.1, r.2, { j with limit := nextLimit sz r.1 entities j.limit })

/-! ## What a step does and does not do -/

/-- **A job whose generation is not the index's current `Building` one reads and publishes nothing**: the index
    is dropped or recreated (`Cancelled`), or already built (`Done`); the world and the job are unchanged. -/
theorem jobStep_standing (sz : Sizing) (work : EncodedTuples) (next : Option BuildCursor) (o : Outcome)
    (w mid : World) (j : Job) (st : Step) (h : standing w.pub j.generation = some st) (hs : w.stopped = false)
    (ha : w.alive = true) : jobStep sz work next o w mid j = (st, w, j) := by
  simp [jobStep, readPhase, hs, ha, h]

-- RUST graph/src/index/falkordb/online_build.rs `Builder::stopped` [PROVEN] Online.lean World.stopped: jobStep_stopped, stopped_persists
/-- After the stop nothing is read and nothing published. -/
theorem jobStep_stopped (sz : Sizing) (work : EncodedTuples) (next : Option BuildCursor) (o : Outcome)
    (w mid : World) (j : Job) (h : w.stopped = true) : jobStep sz work next o w mid j = (.cancelled, w, j) := by
  simp [jobStep, readPhase, h]

/-- A graph that went while the batch was read: nothing is published. -/
theorem publish_dead (snap : EN) (work : EncodedTuples) (next : Option BuildCursor) (entities generation : Nat)
    (o : Outcome) (w : World) (h : w.alive = false) :
    publishPhase snap work next entities generation o w = (.cancelled, w) := by
  simp [publishPhase, h]

-- RUST graph/src/index/falkordb/online_build.rs `BuildJob::is_wanted` [PROVEN] Online.lean isWanted: isWanted_iff_reads (a batch is wanted while the job would still start one: the builder runs, the graph lives, the generation is Building in what is published)
/-- `BuildJob::is_wanted`, which a vector index's batch asks before each round. -/
def isWanted (w : World) (generation : Nat) : Bool :=
  !w.stopped && w.alive && (standing w.pub generation).isNone

theorem isWanted_iff_reads (sz : Sizing) (w : World) (j : Job) :
    isWanted w j.generation = true ↔ ∃ r, readPhase sz w j = .ok r := by
  unfold isWanted readPhase
  cases hs : w.stopped <;> cases ha : w.alive <;> simp
  cases hp : w.pub with
  | none => simp [standing]
  | some e => cases standing (some e) j.generation <;> simp

/-- A graph that is gone ends its job. -/
theorem jobStep_dead (sz : Sizing) (work : EncodedTuples) (next : Option BuildCursor) (o : Outcome)
    (w mid : World) (j : Job) (hs : w.stopped = false) (h : w.alive = false) :
    jobStep sz work next o w mid j = (.cancelled, w, j) := by
  simp [jobStep, readPhase, hs, h]

-- RUST graph/src/index/falkordb/online_build.rs `BuildJob::warn` [PROVEN] the message of BuildHost::warn, the row below
-- RUST graph/src/index/falkordb/online_build.rs `BuildHost::warn` [PROVEN] logging only: no effect on the transition system (a refused batch is `Step.failed`: publish_noop)
/-- A refused or too-large batch changes the published entry not at all. -/
theorem publish_noop (snap : EN) (work : EncodedTuples) (next : Option BuildCursor) (entities generation : Nat)
    (w : World) :
    (publishPhase snap work next entities generation .refused w).2 = w ∧
    (publishPhase snap work next entities generation .tooLarge w).2 = w := by
  unfold publishPhase; split <;> try simp_all
  split <;> simp_all

/-- **A batch that went stale before its publish publishes nothing, and leaves what is published as it is**:
    the index was dropped (no entry), or created again (another generation), or another batch committed on
    it since the snapshot (`commits` moved). Whatever the replacement is, it is untouched; the step is
    `standing` of it (`Cancelled` for a drop or a re-create). -/
theorem publish_stale (snap : EN) (work : EncodedTuples) (next : Option BuildCursor) (entities generation : Nat)
    (o : Outcome) (w : World) (hs : w.stopped = false) (ha : w.alive = true) (hb : snap.isBuilding = true)
    (hst : w.pub = none ∨ ∃ e, w.pub = some e ∧ (e.generation ≠ snap.generation ∨ e.commits ≠ snap.commits)) :
    (publishPhase snap work next entities generation o w).2 = w ∧
    (publishPhase snap work next entities generation o w).1 = (standing w.pub generation).getD .more := by
  have hd : (fitDiscards snap work next entities w.pub).isSome = true := by
    have hg : (batchEntry snap work next entities).generation = snap.generation := by
      cases snap with | mk i st g c r => cases st <;> simp_all [batchEntry, EN.isBuilding, EN.indexerApply]
    have hc : (batchEntry snap work next entities).commits = snap.commits + 1 := by
      cases snap with | mk i st g c r => cases st <;> simp_all [batchEntry, EN.isBuilding, EN.indexerApply]
    unfold fitDiscards
    rcases hst with h | ⟨e, he, hne⟩
    · simp [h, discardedAgainst]
    · simp only [he, Option.map_some]
      simp only [discardedAgainst, EN.proj, hg, hc]
      rcases hne with h | h
      · simp [h]
      · by_cases h1 : e.generation = snap.generation <;> simp [h1]
        omega
  obtain ⟨why, hw⟩ := Option.isSome_iff_exists.1 hd
  simp [publishPhase, hs, ha, hw]

/-- **A valid batch still advances its own generation**: when the entry published now is the one the batch
    was built on (same generation, no other batch since: the fit passes, and it is still `Building`) and the
    host publishes, the entry stays at the batch's generation and takes exactly one more commit. -/
theorem publish_valid (snap : EN) (work : EncodedTuples) (next : Option BuildCursor) (entities : Nat)
    (w : World) (e : EN) (hs : w.stopped = false) (ha : w.alive = true) (hb : snap.isBuilding = true)
    (he : w.pub = some e)
    (hg : e.generation = snap.generation) (hc : e.commits = snap.commits) (heb : e.isBuilding = true) :
    ∃ e', (publishPhase snap work next entities snap.generation .published w).2.pub = some e' ∧
      e'.generation = snap.generation ∧ e'.commits = snap.commits + 1 := by
  have hg' : (batchEntry snap work next entities).generation = snap.generation := by
    cases snap with | mk i st g c r => cases st <;> simp_all [batchEntry, EN.isBuilding, EN.indexerApply]
  have hc' : (batchEntry snap work next entities).commits = snap.commits + 1 := by
    cases snap with | mk i st g c r => cases st <;> simp_all [batchEntry, EN.isBuilding, EN.indexerApply]
  have hn : fitDiscards snap work next entities w.pub = none := by
    unfold fitDiscards
    rw [discardedAgainst_none_iff]
    exact ⟨e.proj, by simp [he], by simp [EN.proj, hg, hg'], by simp [EN.proj, hc, hc']⟩
  refine ⟨(e.indexerApply work next entities).1, ?_, ?_, ?_⟩
  · rw [he] at hn
    simp [publishPhase, hs, ha, hn, commitEntry, he]
  · cases e with | mk i st g c r => cases st <;> simp_all [EN.isBuilding, EN.indexerApply]
  · cases e with | mk i st g c r => cases st <;> simp_all [EN.isBuilding, EN.indexerApply]

/-- **A step only ever changes the entry of its own generation, and only by a batch's `indexer_apply`**: when
    the job's standing check passes the entry exists and is `Building` at the job's generation; a published
    batch keeps the generation. -/
theorem commitEntry_generation (work : EncodedTuples) (next : Option BuildCursor) (entities : Nat) (w : World)
    (e : EN) (h : w.pub = some e) :
    ∃ e', (commitEntry work next entities w).pub = some e' ∧ e'.generation = e.generation := by
  refine ⟨(e.indexerApply work next entities).1, by simp [commitEntry, h], ?_⟩
  cases e with | mk i s g c r =>
    cases s <;> simp [EN.indexerApply]

/-- The batch the read phase sizes is at least the floor and at most the larger of the limit and the floor. -/
theorem readPhase_size (sz : Sizing) (w : World) (j : Job) (n : Nat) (e : EN) (h : readPhase sz w j = .ok (n, e)) :
    sz.floor ≤ n ∧ n ≤ max j.limit sz.floor := by
  unfold readPhase at h
  split at h
  · cases h
  · split at h
    · cases h
    · cases hs : standing w.pub j.generation <;> simp [hs] at h
      cases hp : w.pub <;> simp [hp] at h
      obtain ⟨rfl, _⟩ := h
      exact ⟨(sizingBatch_spec _ _ _).1, Nat.le_trans (sizingBatch_spec _ _ _).2.1 (by omega)⟩

/-- #4133: **a batch never reads more than the sizing in force allows**, whatever limit the job grew to
    under another sizing (`set_test_sizing` shrinking the cap): at most the larger of its cap and floor. -/
theorem readPhase_size_cap (sz : Sizing) (w : World) (j : Job) (n : Nat) (e : EN)
    (h : readPhase sz w j = .ok (n, e)) : n ≤ max sz.cap sz.floor := by
  unfold readPhase at h
  split at h
  · cases h
  · split at h
    · cases h
    · cases hs : standing w.pub j.generation <;> simp [hs] at h
      cases hp : w.pub <;> simp [hp] at h
      obtain ⟨rfl, _⟩ := h
      exact Nat.le_trans (sizingBatch_spec _ _ _).2.1 (by omega)

/-- **The limit stays within `[?, cap]`**: a `More` step doubles up to the cap, a `TooLarge` one halves the
    batch, never below the floor and never past the cap (given `floor ≤ cap` and `limit ≤ cap`). -/
theorem nextLimit_le_cap (sz : Sizing) (hf : sz.floor ≤ sz.cap) (st : Step) (entities limit : Nat)
    (hl : limit ≤ sz.cap) (he : entities ≤ max limit sz.floor) : nextLimit sz st entities limit ≤ sz.cap := by
  cases st <;> simp [nextLimit] <;> omega

/-- **Each worker step keeps the job's limit within the cap.** -/
theorem jobStep_limit_le_cap (sz : Sizing) (hf : sz.floor ≤ sz.cap) (work : EncodedTuples)
    (next : Option BuildCursor) (o : Outcome) (w mid : World) (j : Job) (hl : j.limit ≤ sz.cap) :
    (jobStep sz work next o w mid j).2.2.limit ≤ sz.cap := by
  unfold jobStep
  cases hr : readPhase sz w j with
  | error st => simpa using hl
  | ok r =>
    obtain ⟨_, h2⟩ := readPhase_size sz w j r.1 r.2 hr
    exact nextLimit_le_cap sz hf _ _ _ hl h2

/-- `BuildJob::step` exactly (#4133): `Builder::sizing()` is loaded once by `step` (`szStep`, for the next limit)
    and once more by `read` (`szRead`, for the batch), and `GRAPH.DEBUG INDEX_BUILD` (every build) may change
    `TEST_BATCH` between the two loads. With no such change it is `jobStep` (`jobStepRace_same`). -/
def jobStepRace (szStep szRead : Sizing) (work : EncodedTuples) (next : Option BuildCursor) (o : Outcome)
    (w mid : World) (j : Job) : Step × World × Job :=
  match readPhase szRead w j with
  | .error st => (st, w, j)
  | .ok (entities, snap) =>
    let r := publishPhase snap work next entities j.generation o mid
    (r.1, r.2, { j with limit := nextLimit szStep r.1 entities j.limit })

theorem jobStepRace_same (sz : Sizing) (work : EncodedTuples) (next : Option BuildCursor) (o : Outcome)
    (w mid : World) (j : Job) : jobStepRace sz sz work next o w mid j = jobStep sz work next o w mid j := rfl

/-- What `VersionedIndex::indexer_add` did with the batch `BuildJob::read` prepares: added it, or returned
    `BatchError::NotWanted` or another `BatchError`. A column's always adds it. -/
inductive Added where
  | added | notWanted | failed
deriving DecidableEq, Repr

/-- `BuildJob::step` when adding the batch can fail, as a vector index's can: the error ends the step inside
    `BuildJob::read`, before the publish. The world it leaves is `mid`, what others made of it while the batch
    ran: a batch is `notWanted` because of what they did. -/
def jobStepAdd (a : Added) (sz : Sizing) (work : EncodedTuples) (next : Option BuildCursor) (o : Outcome)
    (w mid : World) (j : Job) : Step × World × Job :=
  match readPhase sz w j, a with
  | .error st, _ => (st, w, j)
  | .ok _, .notWanted => (.cancelled, mid, j)
  | .ok _, .failed => (.failed, mid, j)
  | .ok _, .added => jobStep sz work next o w mid j

/-- **A batch that could not be added publishes nothing**: what is published stays as others left it, and the
    job is unchanged. The step is `Cancelled` if the batch is no longer wanted, else `Failed`. -/
theorem jobStepAdd_error (sz : Sizing) (work : EncodedTuples) (next : Option BuildCursor) (o : Outcome)
    (w mid : World) (j : Job) (r : Nat × EN) (h : readPhase sz w j = .ok r) :
    jobStepAdd .notWanted sz work next o w mid j = (.cancelled, mid, j) ∧
    jobStepAdd .failed sz work next o w mid j = (.failed, mid, j) := by
  simp [jobStepAdd, h]

/-- A batch that was added goes on as `jobStep`. -/
theorem jobStepAdd_added (sz : Sizing) (work : EncodedTuples) (next : Option BuildCursor) (o : Outcome)
    (w mid : World) (j : Job) : jobStepAdd .added sz work next o w mid j = jobStep sz work next o w mid j := by
  unfold jobStepAdd
  cases h : readPhase sz w j <;> simp [jobStep, h]

/-- Under a sizing change between the two loads the limit stays bounded by the two sizings and the old limit,
    and the next read clamps it to the sizing then in force anyway (`readPhase_size_cap`). -/
theorem jobStepRace_limit_le (szStep szRead : Sizing) (work : EncodedTuples) (next : Option BuildCursor)
    (o : Outcome) (w mid : World) (j : Job) :
    (jobStepRace szStep szRead work next o w mid j).2.2.limit ≤
      max j.limit (max szStep.cap (max szStep.floor (max szRead.cap szRead.floor))) := by
  unfold jobStepRace
  cases hr : readPhase szRead w j with
  | error st => exact Nat.le_max_left _ _
  | ok r =>
    have h := readPhase_size_cap szRead w j r.1 r.2 hr
    simp only
    generalize (publishPhase r.2 work next r.1 j.generation o mid).1 = st
    cases st <;> simp [nextLimit] <;> omega

/-- A published batch that did not reach the end adds its size to the entry's `read` count (saturating), so
    the next batch can be as large as everything read so far. -/
theorem publish_read (work : EncodedTuples) (n' : BuildCursor) (entities generation : Nat) (w : World)
    (e : EN) (hs : w.stopped = false) (he : w.pub = some e) (hb : e.isBuilding = true) :
    indexBuildRead (commitEntry work (some n') entities w).pub = some (min (e.read + entities) (W - 1)) := by
  have := (indexerApply_read e work n' entities hb).1
  simp [indexBuildRead, commitEntry, he, this]

/-! ## The pool: any queued job runs next -/

/-- The key of a job in the queue: its index and generation. -/
abbrev JobKey := Nat × Nat

/-- A queued job: a key (index id, generation) and its state. -/
structure QJob where
  key : JobKey
  job : Job
deriving DecidableEq

-- RUST graph/src/index/falkordb/online_build.rs `Builder::start` [PROVEN] the pool of workers is the interleaving parameter of Online.lean (PoolStep: any queued job runs next); thread creation itself is not modelled
-- RUST graph/src/index/falkordb/online_build.rs `Builder::run_steps` [PROVEN] Online.lean PoolStep, submit, which define it so: a step that returns true puts the job at the back of the queue again, under its key, and one that returns false ends it; poolStep_keys_nodup: no key is there twice; which of a build's steps return true is Builder::enqueue's, below; a fold's and a merge's are IndexJob::run's (proofs/vector_index's row); tested by jobs_take_turns_until_their_last_step
/-- One pool step of a build (`Builder::run_steps`): any queued job (the interleaving) runs a step;
    `more`/`tooLarge` put it back in the queue, the others end it. -/
def PoolStep (sz : Sizing) (work : EncodedTuples) (next : Option BuildCursor) (o : Outcome) (q : List QJob)
    (w mid : World) (qj : QJob) : List QJob × World :=
  let r := jobStep sz work next o w mid qj.job
  let rest := q.erase qj
  match r.1 with
  | .more | .tooLarge => (rest ++ [⟨qj.key, r.2.2⟩], r.2.1)
  | _ => (rest, r.2.1)

/-- **No two jobs build one index**: the queue's keys stay distinct under every pool step (a job goes back
    under its own key; the other keys are untouched). (Each generation is started once: the commit
    hands the builder `indexesToBuildSince`, `Rows.lean`.) -/
theorem poolStep_keys_nodup (sz : Sizing) (work : EncodedTuples) (next : Option BuildCursor) (o : Outcome)
    (q : List QJob) (w mid : World) (qj : QJob) (hm : qj ∈ q) (h : (q.map (·.key)).Nodup) :
    (((PoolStep sz work next o q w mid qj).1).map (·.key)).Nodup := by
  have hperm : (q.map (·.key)).Perm (qj.key :: (q.erase qj).map (·.key)) := by
    have := (List.perm_cons_erase hm).map (·.key)
    simpa using this
  have hn : (qj.key :: (q.erase qj).map (·.key)).Nodup := hperm.nodup_iff.1 h
  unfold PoolStep
  cases hst : (jobStep sz work next o w mid qj.job).1 <;> simp only [hst]
  all_goals first
    | (simp only [List.map_append, List.map_cons, List.map_nil]
       exact (List.perm_append_comm.nodup_iff.2 (by simpa using hn)))
    | exact (List.nodup_cons.1 hn).2

/-! ## Starting, submitting and stopping -/

/-- A job joins the pool's queue, at its back (`Builder::run_steps`, through `Builder::spawn`, which has its row
    in proofs/vector_index). -/
def submit (q : List QJob) (qj : QJob) : List QJob := q ++ [qj]

-- RUST graph/src/index/falkordb/online_build.rs `Builder::enqueue` [PROVEN] Online.lean enqueue (Job.new at the generation, submitted): enqueue_keys; the job runs again after More and TooLarge, as PoolStep's match: tested by a_build_goes_on_after_a_batch_too_large_to_commit and a_job_whose_batch_is_refused_fails_and_leaves_its_index_building
-- RUST graph/src/index/falkordb/online_build.rs `BuildJob::start_all` [NOT COVERED] the loop is not modelled: Builder::enqueue for each index of Graph::indexes_to_build_since, both proven; tested by the_end_of_a_build_seals_p_and_merges_it
-- RUST graph/src/index/falkordb/online_build.rs `enqueue_loaded` [PROVEN] free fn: BuildJob::start_all with no older version, if the builder was started, all vector indexes as a load fills the columns itself: Rows.lean vectorIndexesToBuild_load, Online.lean enqueue
/-- `Builder::enqueue`: a new job at the index's generation, limit `cap`, submitted. -/
def enqueue (sz : Sizing) (q : List QJob) (id generation : Nat) : List QJob :=
  submit q ⟨(id, generation), Job.new sz generation⟩

-- RUST graph/src/index/falkordb/online_build.rs `Builder::stop_within` [PROVEN] Online.lean stopWorld: stopped_persists, stopWorld_stops (the stop is for good); the bounded wait for the pool's workers is timing and is not modelled
-- RUST graph/src/index/falkordb/online_build.rs `stop` [PROVEN] Online.lean stopWorld (the stop is for good): stopped_persists
/-- `Builder::stop_within`: the stop is for good. (The bounded wait for the pool's workers is a
    timing statement and is not modelled.) -/
def stopWorld (w : World) : World := { w with stopped := true }

theorem enqueue_keys (sz : Sizing) (q : List QJob) (id generation : Nat)
    (h : (q.map (·.key)).Nodup) (hnew : (id, generation) ∉ q.map (·.key)) :
    ((enqueue sz q id generation).map (·.key)).Nodup := by
  simp only [enqueue, submit, List.map_append, List.map_cons, List.map_nil]
  exact List.nodup_append.2 ⟨h, (List.nodup_cons.2 ⟨by simp, List.nodup_nil⟩), by simpa using hnew⟩

/-- **The stop is for good**: no step undoes it, and a stopped builder publishes nothing. -/
theorem stopped_persists (sz : Sizing) (work : EncodedTuples) (next : Option BuildCursor) (o : Outcome)
    (w mid : World) (j : Job) (h : w.stopped = true) : (jobStep sz work next o w mid j).2.1.stopped = true := by
  rw [jobStep_stopped sz work next o w mid j h]; exact h

theorem stopWorld_stops (w : World) : (stopWorld w).stopped = true := rfl

/-! ## Drop and re-create leave the old job harmless -/

/-- **A dropped index ends its job**: no entry, so `Cancelled`, nothing read or published. -/
theorem jobStep_dropped (sz : Sizing) (work : EncodedTuples) (next : Option BuildCursor) (o : Outcome)
    (w mid : World) (j : Job) (hs : w.stopped = false) (ha : w.alive = true) (h : w.pub = none) :
    jobStep sz work next o w mid j = (.cancelled, w, j) :=
  jobStep_standing sz work next o w mid j .cancelled (by simp [standing, h]) hs ha

/-- **An index dropped and created again is another generation, so the old job ends** (and the new one's
    job, started by the commit that created it, builds it). -/
theorem jobStep_recreated (sz : Sizing) (work : EncodedTuples) (next : Option BuildCursor) (o : Outcome)
    (w mid : World) (j : Job) (e : EN) (hs : w.stopped = false) (ha : w.alive = true) (h : w.pub = some e)
    (hg : e.generation ≠ j.generation) : jobStep sz work next o w mid j = (.cancelled, w, j) := by
  apply jobStep_standing sz work next o w mid j .cancelled _ hs ha
  unfold standing
  rw [h]
  simp only [Option.map_some]
  cases hb : e.isBuilding <;> simp [hg]

/-- A finished index (`Ready`, same generation) ends its job as `Done`, changing nothing. -/
theorem jobStep_done (sz : Sizing) (work : EncodedTuples) (next : Option BuildCursor) (o : Outcome)
    (w mid : World) (j : Job) (e : EN) (hs : w.stopped = false) (ha : w.alive = true) (h : w.pub = some e)
    (hg : e.generation = j.generation) (hb : e.isBuilding = false) :
    jobStep sz work next o w mid j = (.done, w, j) := by
  apply jobStep_standing sz work next o w mid j .done _ hs ha
  simp [standing, h, hb, hg]

/-! ## Completed batches compose to the full build

A column's build reads its label's nodes in ascending order, `budget` of them from the cursor (`scan_nodes`,
`Build.lean`: `scanNodes_tuples`, `scanNodes_below_cursor`), whatever the batch sizes a job chose. Over any
sequence of budgets, the batches that end the build (the last returns no cursor) read every node exactly once. -/

/-- The cursor `scan_nodes` returns (`nodes.peek()`) and the nodes it read. -/
def nodeBatch (lm : List Nat) (m budget : Nat) : List Nat × Option Nat :=
  ((nodesFrom lm m).take budget, ((nodesFrom lm m).drop budget).head?)

/-- The nodes read by successive batches, with the budgets the job chose, from cursor `m`; the last cursor. -/
def runBatches (lm : List Nat) : Nat → List Nat → List Nat × Option Nat
  | m, [] => ([], some m)
  | m, b :: bs =>
    match nodeBatch lm m b with
    | (r, none) => (r, none)
    | (r, some m') => ((r ++ (runBatches lm m' bs).1), (runBatches lm m' bs).2)

theorem nodesFrom_head (lm : List Nat) (hs : lm.Pairwise (· < ·)) (m b : Nat) (m' : Nat)
    (hm : ((nodesFrom lm m).drop b).head? = some m') :
    nodesFrom lm m' = (nodesFrom lm m).drop b := by
  have hs' : (nodesFrom lm m).Pairwise (· < ·) := List.Pairwise.sublist List.filter_sublist hs
  have hsplit := List.take_append_drop b (nodesFrom lm m)
  obtain ⟨rest, hrest⟩ : ∃ rest, (nodesFrom lm m).drop b = m' :: rest := by
    cases h : (nodesFrom lm m).drop b with
    | nil => simp [h] at hm
    | cons a r => simp [h] at hm; exact ⟨r, by rw [hm]⟩
  have hmem : m' ∈ nodesFrom lm m := by
    rw [← hsplit]; exact List.mem_append_right _ (by rw [hrest]; simp)
  have hmge : m ≤ m' := by simpa [nodesFrom] using (List.mem_filter.1 hmem).2
  have hpa := hs'
  rw [← hsplit, List.pairwise_append, hrest] at hpa
  -- nodesFrom lm m' = filter (m' ≤) (filter (m ≤) lm)
  have h1 : nodesFrom lm m' = (nodesFrom lm m).filter (fun n => decide (m' ≤ n)) := by
    simp only [nodesFrom, List.filter_filter]
    apply List.filter_congr
    intro n _
    by_cases h : m' ≤ n <;> simp [h] <;> omega
  have ht : ((nodesFrom lm m).take b).filter (fun n => decide (m' ≤ n)) = [] := by
    rw [List.filter_eq_nil_iff]
    intro n hn
    have := hpa.2.2 n hn m' (by simp)
    simp; omega
  have hd : (m' :: rest).filter (fun n => decide (m' ≤ n)) = m' :: rest := by
    rw [List.filter_eq_self]
    intro n hn
    rcases List.mem_cons.1 hn with rfl | hn
    · simp
    · have := List.rel_of_pairwise_cons hpa.2.1 hn
      simp; omega
  have hf : (nodesFrom lm m).filter (fun n => decide (m' ≤ n)) =
      ((nodesFrom lm m).take b).filter (fun n => decide (m' ≤ n)) ++
      ((nodesFrom lm m).drop b).filter (fun n => decide (m' ≤ n)) := by
    rw [← List.filter_append, hsplit]
  rw [h1, hf, ht, List.nil_append, hrest]
  exact hd

/-- **Completed batches compose to the full build**: over any sequence of budgets, if the batches reach the
    end (the last returns no cursor), the nodes they read are exactly the label's nodes from the start
    cursor, each once and in order. -/
theorem runBatches_cover (lm : List Nat) (hs : lm.Pairwise (· < ·)) : ∀ (bs : List Nat) (m : Nat) (r : List Nat),
    runBatches lm m bs = (r, none) → r = nodesFrom lm m := by
  intro bs
  induction bs with
  | nil => intro m r h; simp [runBatches] at h
  | cons b bs ih =>
    intro m r h
    unfold runBatches at h
    cases hb : nodeBatch lm m b with
    | mk r0 c =>
      cases c with
      | none =>
        simp only [hb] at h
        simp only [Prod.mk.injEq, and_true] at h
        subst h
        have hn : ((nodesFrom lm m).drop b).head? = none := by simpa [nodeBatch, Prod.ext_iff] using (Prod.ext_iff.1 hb).2
        have hd : (nodesFrom lm m).drop b = [] := by
          cases h : (nodesFrom lm m).drop b with
          | nil => rfl
          | cons a t => simp [h] at hn
        have h0 : r0 = (nodesFrom lm m).take b := (Prod.ext_iff.1 hb).1.symm
        rw [h0]
        have := List.take_append_drop b (nodesFrom lm m)
        rw [hd, List.append_nil] at this
        exact this
      | some m' =>
        simp only [hb] at h
        have hm' : ((nodesFrom lm m).drop b).head? = some m' := (Prod.ext_iff.1 hb).2
        have h0 : r0 = (nodesFrom lm m).take b := (Prod.ext_iff.1 hb).1.symm
        obtain ⟨hr, hc⟩ := Prod.ext_iff.1 h
        simp only at hr hc
        have hrec := ih m' (runBatches lm m' bs).1 (Prod.ext rfl hc)
        rw [← hr, h0, hrec, nodesFrom_head lm hs m b m' hm']
        exact List.take_append_drop _ _

/-! ### The edge analogue

A relationship column's batch is `scan_edges` (`Build.lean`: `edgeLoop`, `skipEdges`): from the cursor pair
`(from_src, from_dst)` it reads edges in `(src, dst)` order up to the budget, then the rest of the pair it stopped in,
and returns the next pair. Over any sequence of budgets, the batches that end the build read every edge from the
start pair on exactly once, in order. The read edges are recorded here as their ids (`recIdx`: what
`push_encoded`'s result is, for `edgeLoop_spec`, abstracted to "the id was read"). -/

/-- Whether an edge's `(src, dst)` pair is at or after the pair `(s, d)`: the edges `scan_edges` starts with. -/
def atOrAfter (s d : Nat) (e : Nat × Nat × Nat) : Bool := decide (s < e.1 ∨ (s = e.1 ∧ d ≤ e.2.1))

/-- Reading an edge, recorded: its id is appended. -/
def recIdx (eid : Nat) (out : EncodedTuples) : EncodedTuples := ⟨out.scalar ++ [eid], out.array⟩

/-- One `scan_edges` batch from pair `(s, d)` with `budget`: the ids read and the pair to resume from. -/
def edgeBatch (t : List (Nat × Nat × Nat)) (s d budget : Nat) : List Nat × Option (Nat × Nat) :=
  let r := edgeLoop budget recIdx 0 (skipEdges t s d) ⟨[], []⟩
  (r.1.scalar, r.2.head?.map (fun e => (e.1, e.2.1)))

/-- The edges read by successive batches, with the budgets the job chose, from pair `(s, d)`; the last cursor. -/
def runEdgeBatches (t : List (Nat × Nat × Nat)) : Nat → Nat → List Nat → List Nat × Option (Nat × Nat)
  | s, d, [] => ([], some (s, d))
  | s, d, b :: bs =>
    match edgeBatch t s d b with
    | (r, none) => (r, none)
    | (r, some (s', d')) => (r ++ (runEdgeBatches t s' d' bs).1, (runEdgeBatches t s' d' bs).2)

/-- On edges in `(src, dst)` order, `skipEdges` is the filter "pair at or after the cursor". -/
theorem skipEdges_eq (t : List (Nat × Nat × Nat)) (hs : t.Pairwise pairLe) (s d : Nat) :
    skipEdges t s d = t.filter (atOrAfter s d) := by
  unfold skipEdges
  have hf : (t.filter (fun e => decide (s ≤ e.1))).Pairwise pairLe := List.Pairwise.sublist List.filter_sublist hs
  have key : ∀ l : List (Nat × Nat × Nat), l.Pairwise pairLe → (∀ e ∈ l, s ≤ e.1) →
      l.dropWhile (skipP s d) = l.filter (fun e => !skipP s d e) := by
    intro l
    induction l with
    | nil => intro _ _; rfl
    | cons x xs ih =>
      intro hp hge
      by_cases hx : skipP s d x = true
      · simp only [List.dropWhile_cons, hx, ite_true, List.filter_cons, Bool.not_true, Bool.false_eq_true,
          ite_false]
        exact ih hp.of_cons (fun e he => hge e (List.mem_cons_of_mem _ he))
      · have hx' : skipP s d x = false := by simpa using hx
        simp only [List.dropWhile_cons, hx', Bool.false_eq_true, ite_false, List.filter_cons, Bool.not_false,
          ite_true]
        congr 1
        symm
        rw [List.filter_eq_self]
        intro y hy
        have hxy := List.rel_of_pairwise_cons hp hy
        have hsx := hge x (List.mem_cons_self ..)
        simp only [skipP, decide_eq_true_eq, not_and, Nat.not_lt, decide_eq_false_iff_not] at hx'
        simp only [pairLe] at hxy
        simp only [skipP, Bool.not_eq_true', decide_eq_false_iff_not, not_and, Nat.not_lt]
        intro h1
        by_cases h2 : x.1 = s
        · have := hx' h2; omega
        · omega
  rw [key _ hf (fun e he => by simpa using (List.mem_filter.1 he).2), List.filter_filter]
  apply List.filter_congr
  intro e _
  simp only [skipP, atOrAfter]
  by_cases h1 : s ≤ e.1 <;> by_cases h2 : e.1 = s <;> by_cases h3 : e.2.1 < d <;> simp [h1, h2, h3] <;> omega

/-- **Completed edge batches compose to the full build** (the edge analogue of `runBatches_cover`): over any
    sequence of budgets, if the batches reach the end (the last returns no cursor), the edges they read are
    exactly those of the type from the start pair on, each once and in `(src, dst)` order. -/
theorem runEdgeBatches_cover (t : List (Nat × Nat × Nat)) (hs : t.Pairwise pairLe) :
    ∀ (bs : List Nat) (s d : Nat) (r : List Nat), runEdgeBatches t s d bs = (r, none) →
      r = ((t.filter (atOrAfter s d)).map (·.2.2)) := by
  intro bs
  induction bs with
  | nil => intro s d r h; simp [runEdgeBatches] at h
  | cons b bs ih =>
    intro s d r h
    have hF : skipEdges t s d = t.filter (atOrAfter s d) := skipEdges_eq t hs s d
    have hFs : (skipEdges t s d).Pairwise pairLe := by rw [hF]; exact List.Pairwise.sublist List.filter_sublist hs
    obtain ⟨c, hc1, hc2, _, hc4⟩ := edgeLoop_spec b recIdx (fun e => [e]) (fun e out => rfl) (skipEdges t s d) hFs 0 ⟨[], []⟩
    have hfl : ∀ l : List (Nat × Nat × Nat), l.flatMap (fun e => [e.2.2]) = l.map (·.2.2) := by
      intro l; induction l with
      | nil => rfl
      | cons x xs ih => simp [ih]
    have hcm : (edgeLoop b recIdx 0 (skipEdges t s d) ⟨[], []⟩).1.scalar = c.map (·.2.2) := by
      rw [hc2, hfl]; rfl
    rcases hL : (edgeLoop b recIdx 0 (skipEdges t s d) ⟨[], []⟩).2 with _ | ⟨h0, r'⟩
    · rw [hL] at hc1
      have hEB : edgeBatch t s d b = (c.map (·.2.2), none) := by simp [edgeBatch, hL, hcm]
      rw [runEdgeBatches, hEB] at h
      simp only [Prod.mk.injEq, and_true] at h
      subst h
      rw [← hF, ← hc1]; simp
    · rw [hL] at hc1 hc4
      have hEB : edgeBatch t s d b = (c.map (·.2.2), some (h0.1, h0.2.1)) := by simp [edgeBatch, hL, hcm]
      rw [runEdgeBatches, hEB] at h
      simp only [] at h
      have hc4' := hc4 h0 r' rfl
      have hmem : h0 ∈ skipEdges t s d := by rw [← hc1]; simp
      have hp : atOrAfter s d h0 = true := by rw [hF] at hmem; exact (List.mem_filter.1 hmem).2
      have hclaim : t.filter (atOrAfter h0.1 h0.2.1) = h0 :: r' := by
        have step1 : t.filter (atOrAfter h0.1 h0.2.1) = (t.filter (atOrAfter s d)).filter (atOrAfter h0.1 h0.2.1) := by
          rw [List.filter_filter]
          apply List.filter_congr
          intro e _
          simp only [atOrAfter, Bool.and_eq_true, decide_eq_true_eq] at hp ⊢
          by_cases h1 : (h0.1 < e.1 ∨ (h0.1 = e.1 ∧ h0.2.1 ≤ e.2.1)) <;> simp [h1] <;> omega
        rw [step1, ← hF, ← hc1, List.filter_append]
        have e1 : c.filter (atOrAfter h0.1 h0.2.1) = [] := by
          rw [List.filter_eq_nil_iff]
          intro e he
          have := hc4' e he
          simp only [pairLt] at this
          simp only [atOrAfter, decide_eq_true_eq, not_or, not_and, Nat.not_le]
          omega
        have hsorted : (c ++ h0 :: r').Pairwise pairLe := by rw [hc1]; exact hFs
        have e2 : (h0 :: r').filter (atOrAfter h0.1 h0.2.1) = h0 :: r' := by
          rw [List.filter_eq_self]
          intro e he
          simp only [atOrAfter, decide_eq_true_eq]
          rcases List.mem_cons.1 he with rfl | he
          · omega
          · have := List.rel_of_pairwise_cons (List.pairwise_append.1 hsorted).2.1 he
            simp only [pairLe] at this; omega
        rw [e1, e2]; rfl
      have hrec := ih h0.1 h0.2.1 (runEdgeBatches t h0.1 h0.2.1 bs).1
        (Prod.ext rfl (by have := (Prod.ext_iff.1 h).2; simpa using this))
      have hr := (Prod.ext_iff.1 h).1
      simp only at hr
      rw [← hr, hrec, hclaim, ← hF, ← hc1]
      simp

end NI
