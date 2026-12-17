import RedisLayer.Resp
/-!
# `src/graph_core.rs` — names, registry, write commit, dispatch decisions
-/
namespace RedisLayer.GraphCore

/-! ## Names -/

abbrev Bytes := List Nat

/-- Bytes before the first NUL. -/
def upToNulB : Bytes → Bytes
  | [] => []
  | b :: bs => if b = 0 then [] else b :: upToNulB bs

/-- `String::from_utf8_lossy` facts: NUL is ASCII and ends any partial sequence, so
lossy decoding splits at it. (Rust `core`, not FFI; a hypothesis structure.) -/
structure Lossy where
  dec : Bytes → List Char
  split : ∀ a b, 0 ∉ a → dec (a ++ 0 :: b) = dec a ++ '\x00' :: dec b
  nonul : ∀ a, 0 ∉ a → '\x00' ∉ dec a

def upToNulC : List Char → List Char
  | [] => []
  | c :: cs => if c = '\x00' then [] else c :: upToNulC cs

/-- `c_graph_key`: the key bytes before the first NUL. -/
def cGraphKey (key : Bytes) : Bytes := upToNulB key
-- RUST src/graph_core.rs `c_graph_name` [PROVEN] GraphCore.cGraphName: cGraphName_key (name = lossy(c_graph_key)); GraphCore.Lossy (from_utf8_lossy kept as a core-library hypothesis structure; KeyName.lossy is a separate concrete model, not bridged to it) — #2653: bug2653_nonutf8_key_mangled
/-- `c_graph_name`: `up_to_nul(to_string_lossy(key))`. -/
def cGraphName (L : Lossy) (key : Bytes) : List Char := upToNulC (L.dec key)

theorem upToNulB_nonul (k : Bytes) : 0 ∉ upToNulB k := by
  induction k with
  | nil => simp [upToNulB]
  | cons b bs ih => unfold upToNulB; split <;> simp_all; omega

theorem upToNulC_nofree (s : List Char) (h : '\x00' ∉ s) : upToNulC s = s := by
  induction s with
  | nil => rfl
  | cons c cs ih =>
    have hc : c ≠ '\x00' := fun e => h (by simp [e])
    simp [upToNulC, hc, ih (fun m => h (by simp [m]))]

theorem upToNulC_split (a b : List Char) (h : '\x00' ∉ a) : upToNulC (a ++ '\x00' :: b) = a := by
  induction a with
  | nil => simp [upToNulC]
  | cons c cs ih =>
    have hc : c ≠ '\x00' := fun e => h (by simp [e])
    simp [upToNulC, hc, ih (fun m => h (by simp [m]))]

theorem upToNulB_split (k : Bytes) :
    (0 ∈ k → ∃ tail, k = upToNulB k ++ 0 :: tail) ∧ (0 ∉ k → upToNulB k = k) := by
  induction k with
  | nil => simp [upToNulB]
  | cons b bs ih =>
    by_cases hb : b = 0
    · subst hb; simp [upToNulB]
    · simp only [upToNulB, hb, ite_false]
      refine ⟨fun h => ?_, fun h => ?_⟩
      · have : 0 ∈ bs := by simp at h; rcases h with h | h; exact absurd h.symm hb; exact h
        obtain ⟨t, ht⟩ := ih.1 this
        exact ⟨t, by simp; exact ht⟩
      · have : 0 ∉ bs := fun m => h (by simp [m])
        rw [ih.2 this]

/-- **The name C would see is the lossy decoding of the key C would build**: the two
helpers agree. -/
theorem cGraphName_key (L : Lossy) (key : Bytes) : cGraphName L key = L.dec (cGraphKey key) := by
  unfold cGraphName cGraphKey
  by_cases h0 : 0 ∈ key
  · obtain ⟨t, ht⟩ := (upToNulB_split key).1 h0
    conv => lhs; rw [ht]
    rw [L.split _ _ (upToNulB_nonul key)]
    exact upToNulC_split _ _ (L.nonul _ (upToNulB_nonul key))
  · rw [(upToNulB_split key).2 h0, upToNulC_nofree _ (L.nonul _ h0)]

/-! ## Registry (`GRAPH_REGISTRY`: key → graph allocation) -/

abbrev Reg := List (List Char × Nat)

def Reg.insert (r : Reg) (k : List Char) (g : Nat) : Reg := (k, g) :: r.filter (·.1 ≠ k)
def Reg.get (r : Reg) (k : List Char) : Option Nat := (r.find? (·.1 = k)).map (·.2)

-- RUST src/graph_core.rs `register_graph` [PROVEN] GraphCore.register: register_registered, register_get; MultiDb.query (registry keyed by name only, keyspace by (db,key)) — #2782 open: bug2782_same_name_other_db_aborts refutes KeyspaceRegistered/WritesSucceed
/-- `register_graph`; returns the displaced graph (dropped on another thread). -/
def register (r : Reg) (k : List Char) (g : Nat) : Reg × Option Nat := (r.insert k g, r.get k)
-- RUST src/graph_core.rs `graph_is_registered` [PROVEN] GraphCore.isRegistered: free_unregisters, free_keeps_others; MultiDb.existing_ok (under KeyspaceRegistered), bug2782_invariant_broken: OPEN BUG #2782 refutes KeyspaceRegistered on main (kept PROVEN, bug named)
/-- `graph_is_registered`: by allocation, under any key. -/
def isRegistered (r : Reg) (g : Nat) : Bool := r.any (·.2 = g)
/-- `rename_graph`: `remove(old).and_then(|arc| insert(new, arc))`. -/
def rename (r : Reg) (old new : List Char) : Reg × Option Nat :=
  match r.get old with
  | none => (r, none)
  | some g => let r' := r.filter (·.1 ≠ old); (Reg.insert r' new g, Reg.get r' new)
-- RUST src/graph_core.rs `graph_free` [PROVEN] GraphCore.free: free_unregisters, free_keeps_others; Telemetry.graphFree (#3844 queues the freed keys' streams): graphFree_registry, graphFree_queues, freed_stream_stripped
/-- `graph_free`: remove every key mapping to this allocation. -/
def free (r : Reg) (g : Nat) : Reg := r.filter (·.2 ≠ g)

theorem register_registered (r : Reg) (k : List Char) (g : Nat) : isRegistered (register r k g).1 g := by
  simp [register, Reg.insert, isRegistered]

theorem register_get (r : Reg) (k : List Char) (g : Nat) : (register r k g).1.get k = some g := by
  simp [register, Reg.insert, Reg.get]

theorem free_unregisters (r : Reg) (g : Nat) : isRegistered (free r g) g = false := by
  simp [free, isRegistered]

theorem free_keeps_others (r : Reg) (g h : Nat) (hne : h ≠ g) :
    isRegistered (free r g) h = isRegistered r h := by
  simp only [free, isRegistered, List.any_filter]
  congr 1; funext p; by_cases hp : p.2 = h <;> simp [hp, hne]

theorem rename_absent (r : Reg) (o n : List Char) (h : r.get o = none) : rename r o n = (r, none) := by
  simp [rename, h]

theorem get_filter_self (l : Reg) (o : List Char) : Reg.get (l.filter (·.1 ≠ o)) o = none := by
  unfold Reg.get
  rw [List.find?_eq_none.2]; · rfl
  intro x hx; simp at hx ⊢; exact hx.2

theorem rename_moves (r : Reg) (o n : List Char) (g : Nat) (h : r.get o = some g) :
    (rename r o n).1.get n = some g ∧ ((o ≠ n) → (rename r o n).1.get o = none) := by
  unfold rename; rw [h]; simp only
  refine ⟨by simp [Reg.insert, Reg.get], fun hne => ?_⟩
  unfold Reg.insert
  have e : Reg.get ((n, g) :: List.filter (fun x => decide (x.1 ≠ n)) (List.filter (fun x => decide (x.1 ≠ o)) r)) o
      = Reg.get (List.filter (fun x => decide (x.1 ≠ o)) (List.filter (fun x => decide (x.1 ≠ n)) r)) o := by
    simp only [Reg.get, List.find?_cons]
    have : (decide ((n, g).1 = o)) = false := by simp [Ne.symm hne]
    simp only [this, List.filter_filter]
    congr 2; congr 1; funext p; simp [Bool.and_comm]
  rw [e, get_filter_self]

/-! ## `key_of_write` (#3850/#3851): the key a write is published under

`ks k` is the graph allocation the keyspace holds at key `k` (`key_holds_graph`, `redis_type.rs`,
is `ks k = some g`: TelemetryLoop `keyHolds_iff`). `main` is `is_main_thread()`. The registry
lookup is `GRAPH_REGISTRY.iter().find(data_ptr = target)`; `'\uFFFD' ∈ admitted` is
`admitted.contains(char::REPLACEMENT_CHARACTER)` (a lossily decoded, non-UTF-8 key). `none` is
`Err(WriteAbort::GraphUnregistered)`. -/
-- RUST src/graph_core.rs `key_of_write` [PROVEN] GraphCore.keyOfWrite (#3850/#3851; key_holds_graph as keyspace lookup, TelemetryLoop.keyHolds_iff): keyOfWrite_main, keyOfWrite_admitted, keyOfWrite_renamed, keyOfWrite_holds, keyOfWrite_unheld
def keyOfWrite (main : Bool) (ks : List Char → Option Nat) (reg : Reg) (g : Nat)
    (admitted : List Char) : Option (List Char) :=
  if main || ks admitted == some g then some admitted
  else match reg.find? (·.2 = g) with
    | some (name, _) =>
      if ks name == some g then some name
      else if '\uFFFD' ∈ admitted then some admitted else none
    | none => none

/-- An inline (main-thread) write is published under the key the client named. -/
theorem keyOfWrite_main (ks : List Char → Option Nat) (reg : Reg) (g : Nat) (a : List Char) :
    keyOfWrite true ks reg g a = some a := by simp [keyOfWrite]

/-- The admitted key still holds the graph: that key. -/
theorem keyOfWrite_admitted (m : Bool) (ks : List Char → Option Nat) (reg : Reg) (g : Nat)
    (a : List Char) (h : ks a = some g) : keyOfWrite m ks reg g a = some a := by
  simp [keyOfWrite, h]

/-- **Renamed**: the admitted key no longer holds the graph, the registry's key does — the
write (and its `GRAPH.EFFECT`) goes to the key the graph lives at now. -/
theorem keyOfWrite_renamed (ks : List Char → Option Nat) (reg : Reg) (g : Nat) (a n : List Char)
    (ha : ks a ≠ some g) (hr : reg.find? (·.2 = g) = some (n, g)) (hn : ks n = some g) :
    keyOfWrite false ks reg g a = some n := by
  simp [keyOfWrite, ha, hr, hn]

/-- **Sound for UTF-8 keys**: a queued write is only ever published under a key that holds
its graph. -/
theorem keyOfWrite_holds (ks : List Char → Option Nat) (reg : Reg) (g : Nat) (a k : List Char)
    (hu : '\uFFFD' ∉ a) (h : keyOfWrite false ks reg g a = some k) : ks k = some g := by
  unfold keyOfWrite at h
  by_cases ha : ks a = some g
  · simp [ha] at h; exact h ▸ ha
  · simp only [Bool.false_or, ha, beq_iff_eq, ite_false] at h
    split at h
    · rename_i name _ _
      by_cases hn : ks name = some g
      · simp [hn] at h; exact h ▸ hn
      · simp [hn, hu] at h
    · simp at h

/-- **Refused**: no key holds the graph (deleted, flushed — even before the lazy-free thread
reaches `graph_free`): `GraphUnregistered`, whatever the registry still says. -/
theorem keyOfWrite_unheld (ks : List Char → Option Nat) (reg : Reg) (g : Nat) (a : List Char)
    (hu : '\uFFFD' ∉ a) (h : ∀ k, ks k ≠ some g) : keyOfWrite false ks reg g a = none := by
  cases e : keyOfWrite false ks reg g a with
  | none => rfl
  | some k => exact absurd (keyOfWrite_holds ks reg g a k hu e) (h k)

/-! ## Write bookkeeping -/

structure Stats where
  nodesCreated : Nat
  nodesDeleted : Nat
  relsCreated : Nat
  relsDeleted : Nat
  propsSet : Nat
  propsRemoved : Nat
  labelsAdded : Nat
  labelsRemoved : Nat
  idxCreated : Nat
  idxDropped : Nat

-- RUST src/graph_core.rs `WriteQueryOk::new` [PROVEN] GraphCore.modified: modified_zero, modified_replicates_or_warns
/-- `WriteQueryOk::new`'s `modified`. -/
def modified (s : Stats) (effects : Nat) : Bool :=
  s.nodesCreated > 0 || s.nodesDeleted > 0 || s.relsCreated > 0 || s.relsDeleted > 0
  || s.propsSet > 0 || s.propsRemoved > 0 || s.labelsAdded > 0 || s.labelsRemoved > 0
  || s.idxCreated > 0 || s.idxDropped > 0 || effects > 0

theorem modified_zero : modified ⟨0,0,0,0,0,0,0,0,0,0⟩ 0 = false := rfl

inductive Step | commit | signal | replicate | warnNoEffects | resync | release | reply
  deriving DecidableEq, Repr

-- RUST src/graph_core.rs `commit_and_replicate` [PROVEN] GraphCore.commitSteps: modified_replicates_or_warns, unmodified_silent; replicated key bytes = utf8(lossy(key)): KeyName.bug2653_nonutf8_key_mangled (#2653); #4133 returns Result, concurrent stale refusal before commit (the Fulltext/Vector-index refusal is publish_concurrent's, before this): GraphCore.commitStepsC: commitStepsC_writer (= commitStepsV when not concurrent), commitStepsC_stale; publish via MvccGraph::commit_concurrent: commitConcurrent_commitStepsC
/-- `commit_and_replicate`. -/
def commitSteps (mod : Bool) (hasBuf : Bool) : List Step :=
  [.commit, .signal] ++ (if !mod then [] else if hasBuf then [.replicate] else [.warnNoEffects])

/-- `commit_and_replicate` (graph_core.rs) since #2846: `MvccGraph::commit` validates
(and since #3657 refuses a stale fork too: `unreachable!` in `current_not_stale`, see
SearchConcurrency `Mvcc`), and a refusal here is `unreachable!()` — the panic step. The
argument it rests on: every write query ends its last segment through
`Pending::end_segment`, which verifies the batch and rolls it, so the batch reaching
here is fresh (proofs/graph_queries `rollIdBatches_spec`: `entry_bound = bound`,
`taken = []`); that such a batch verifies is the IdSpace contract (proofs/id_space). -/
def commitStepsV (valid mod hasBuf : Bool) : Option (List Step) :=
  if valid then some (commitSteps mod hasBuf) else none   -- `none` = `unreachable!` panic

theorem commitStepsV_valid (mod buf : Bool) : commitStepsV true mod buf = some (commitSteps mod buf) := rfl
theorem commitStepsV_refused (mod buf : Bool) : commitStepsV false mod buf = none := rfl

-- RUST src/graph_core.rs `abandon_write` [PROVEN] GraphCore.abandonSteps (resync only if version_is_current, nothing to release, #3657): failed_no_commit, stale_run_silent
/-- `abandon_write` since #3657: resync the index only if the session's version is
current (`version_is_current`: a version still matching, stale or refused at escalation
published no document), and nothing else: the version is dropped with the runtime, so there
is no slot to release and nothing to roll back. -/
def abandonSteps (cur : Bool) : List Step := if cur then [.resync] else []

-- RUST src/graph_core.rs `try_query_write` [PROVEN] GraphCore.writeSteps/abandonSteps (#3657 infallible write_version, Stale on abandon; #3850/#3851 refused finish_write abandons and fails; #3559 one timeout for all runs: a run past it fails before forking, no write step): reply_after_commit, reply_only_after_commit, failed_no_commit, unkeyed_refused, stale_run_silent, unregistered_not_stale; GraphCore.resolveT/runBudget (#3559): resolveT_kept, runBudget_le, runBudget_unlimited; #4133 allow_concurrent_write off the GIL without index DDL, a Stale publish re-runs: GraphCore.writeStepsConc/concAttempt: conc_stale_silent, conc_refused_no_commit; a NeedsWriteLock publish (Fulltext/Vector index at publish) re-runs like Stale: conc_rs_reruns, conc_rs_no_commit; allow_concurrent_write also on the main thread (#4133): QuerySession.allowQueryWrite: allow_no_ddl, allowQueryWrite_gil_worker, allowQueryWrite_main
-- RUST src/graph_core.rs `finish_write` [PROVEN] GraphCore.writeSteps (commit if escalated, else nothing: the version drops with the runtime, #3657; escalated: published under GraphCore.keyOfWrite's key, or refused, #3850/#3851): reply_after_commit, reply_only_after_commit, unkeyed_refused, unescalated_silent; #4133 concurrent writer through publish_concurrent: GraphCore.writeStepsConc: conc_reply_only_after_commit, conc_ok_eq_writer, conc_refused_no_commit, conc_reply_only_after_commit_rs, conc_rs_no_commit (publish_concurrent refuses NeedsWriteLock before key_of_write: QuerySession.publishConcurrent_rs)
/-- `try_query_write` from `runtime.query()` on: abandon on error; else `finish_write`
(`commit_and_replicate` if the session escalated; otherwise nothing, the version drops with
the runtime), release locks, then reply. Since #3850/#3851 an escalated `finish_write` first
asks `key_of_write` (`keyed` = `keyOfWrite … ≠ none`); refused, nothing is published and the
caller abandons the write (`abandon_write`) and returns `WriteAttempt::Failed`. A session still
in reader mode skips the check (`with_graph_mut` … `.unwrap_or(Ok(()))`). `record_mut` takes
the same two paths. -/
def writeSteps (ok writer keyed cur mod hasBuf : Bool) : List Step :=
  if !ok then abandonSteps cur
  else if writer && !keyed then abandonSteps cur
  else (if writer then commitSteps mod hasBuf else []) ++ [.release, .reply]

/-- The client is answered only after the commit is published and the locks are gone. -/
theorem reply_after_commit (h mod buf : Bool) :
    writeSteps true true true h mod buf = commitSteps mod buf ++ [.release, .reply] := by
  simp [writeSteps]

/-- The same, for every input: an escalated write that replies has committed first. -/
theorem reply_only_after_commit (ok k h mod buf : Bool)
    (hr : .reply ∈ writeSteps ok true k h mod buf) :
    writeSteps ok true k h mod buf = commitSteps mod buf ++ [.release, .reply] := by
  cases ok <;> cases k <;> cases h <;> simp_all [writeSteps, abandonSteps]

/-- A failed write never commits and never replies here (the caller sends the error, or
re-runs a stale one); it resyncs the index only for a current version. -/
theorem failed_no_commit (w k h m b : Bool) :
    .commit ∉ writeSteps false w k h m b ∧ .reply ∉ writeSteps false w k h m b ∧
    (.resync ∈ writeSteps false w k h m b ↔ h = true) := by
  cases h <;> simp [writeSteps, abandonSteps]

/-- **#3850/#3851**: an escalated write whose graph no key holds is undone like a failed
one: no commit, no `GRAPH.EFFECT`, no reply here (the caller sends `GraphUnregistered`). -/
theorem unkeyed_refused (h m b : Bool) :
    writeSteps true true false h m b = abandonSteps h ∧
    .commit ∉ writeSteps true true false h m b ∧ .replicate ∉ writeSteps true true false h m b ∧
    .reply ∉ writeSteps true true false h m b := by
  cases h <;> simp [writeSteps, abandonSteps]

/-- A write that never escalated (`LIMIT 0` short-circuits above `Commit`) publishes and
replicates nothing: the session answers and the version is dropped. -/
theorem unescalated_silent (k h m b : Bool) :
    writeSteps true false k h m b = [.release, .reply] := by simp [writeSteps]

/-! ### `execute_query_write`'s retry (#3290)

`try_query_write` returns `WriteAttempt::Stale` only from the error arm after
`abandon_write` when `session.is_stale()` — nothing mutated, published or replied — and the
loop re-runs on a fresh session (`QuerySession::begin_with`, or `begin_writer_checked` once the
bounded retry below escalates, #3559). -/

inductive Attempt | stale | failed (e : String) | ok
  deriving DecidableEq, Repr

-- RUST src/graph_core.rs `<WriteAttempt as From<String>>::from` [PROVEN] GraphCore.Attempt.ofString: ofString_not_stale
/-- `impl From<String> for WriteAttempt`: every other error is `Failed`. -/
def Attempt.ofString (e : String) : Attempt := .failed e
theorem ofString_not_stale (e : String) : Attempt.ofString e ≠ .stale := by simp [Attempt.ofString]

-- RUST src/graph_core.rs `execute_query_write` [PROVEN] GraphCore.executeWrite (#3290 retry loop): executeWrite_first, stale_run_silent; GraphCore.loopW/escalateNext (#3559 bounded retry): escalate_after_max, reader_before_max, loopW_readers, loopW_length, loopW_bounded, loopW_has_result, loopW_decided, loopW_not_stale, loopW_first (writer runs never stale: QuerySession.writer_never_stale); #4133 a stale concurrent publish reruns as the writer (rerun_as_writer): rerunAsWriter_loopW
/-- The loop over the outcomes of successive runs (`none`: still running). -/
def executeWrite : List Attempt → Option Attempt
  | [] => none
  | .stale :: rest => executeWrite rest
  | a :: _ => some a

/-- **A stale run is invisible**: the result is the first run that was not stale. -/
theorem executeWrite_first (k : Nat) (a : Attempt) (rest : List Attempt) (h : a ≠ .stale) :
    executeWrite (List.replicate k .stale ++ a :: rest) = some a := by
  induction k with
  | zero => cases a <;> simp_all [executeWrite]
  | succ k ih => simpa [List.replicate_succ, executeWrite] using ih

/-- A stale run took no write step a client could see: it is not `current`, so it resyncs
nothing, and it committed and replied nothing. -/
theorem stale_run_silent (w k m b : Bool) :
    writeSteps false w k false m b = [] := by simp [writeSteps, abandonSteps]

/-! ### Concurrent writers (#4133)

`commit_and_replicate(…, concurrent)` now returns a `Result`. Called with `concurrent = false`
(the escalated writer, as before) it is `commitStepsV`. A concurrent writer
(`QuerySession.publishConcurrent`) built its version beside every other publisher, so the
publish first refuses it as `Stale` when `is_stale(fork)` (`stale`), before committing anything;
otherwise it rebases onto the index builder's batches (no step here) and commits. A Fulltext or
Vector index that appeared meanwhile is refused before this, by `publish_concurrent` itself
(`WriteAbort::NeedsWriteLock`, `QuerySession.publishConcurrent_rs`). -/

/-- `commit_and_replicate`: `.error ()` is `Err(WriteAbort::Stale)`, `none` the panic. -/
def commitStepsC (conc stale valid mod hasBuf : Bool) : Option (Except Unit (List Step)) :=
  if conc && stale then some (.error ())
  else (commitStepsV valid mod hasBuf).map .ok

/-- With `concurrent = false` it is the old `commit_and_replicate`, never `Err`. -/
theorem commitStepsC_writer (st v m b : Bool) :
    commitStepsC false st v m b = (commitStepsV v m b).map .ok := by simp [commitStepsC]

/-- A concurrent writer's stale version is refused before the commit (nothing published). -/
theorem commitStepsC_stale (v m b : Bool) : commitStepsC true true v m b = some (.error ()) := rfl

-- RUST graph/src/graph/mvcc_graph.rs `MvccGraph::commit_concurrent` [PROVEN] GraphCore.commitConcurrent (#4133: refused Stale only when the graph moved since the fork, else validate + commit like commit_and_replicate; the Fulltext/Vector check is the caller's: QuerySession.publishConcurrent_rs, effectCmd2 rs): commitConcurrent_refused, commitConcurrent_commit, commitConcurrent_commitStepsC
/-- `MvccGraph::commit_concurrent` (`mvcc_graph.rs`, #4133): refused as `Stale` when the fork is
stale, before anything else; otherwise rebased (no step) and `commit`ted. Whether the graph has a
Fulltext or Vector index is no longer checked here but by the caller that chose to write beside
the readers (`QuerySession.publishConcurrent`, `GRAPH.EFFECT`'s `apply_beside_readers`). The
`Nat` is the `mvcc_stats` event it records: `ConcurrentPublish` (4) or
`ConcurrentPublishRefused` (5), by the result. -/
def commitConcurrent {E G : Type} (stale : Bool) (staleErr : E) (commit : Except E G) :
    Except E G × Nat :=
  let r := if stale then .error staleErr else commit
  (r, match r with | .ok _ => 4 | .error _ => 5)

/-- **Refused before the commit** when stale: nothing is published, the refusal is counted. -/
theorem commitConcurrent_refused {E G : Type} (e : E) (c : Except E G) :
    commitConcurrent true e c = (.error e, 5) := by
  simp [commitConcurrent]

/-- Otherwise it is `commit`'s result, counted as a publish when it succeeds. -/
theorem commitConcurrent_commit {E G : Type} (e : E) (c : Except E G) :
    (commitConcurrent false e c).1 = c ∧
      (commitConcurrent false e c).2 = (match c with | .ok _ => 4 | .error _ => 5) := by
  simp [commitConcurrent]

/-- Its refusals are `commitStepsC`'s for a concurrent writer; together with `publish_concurrent`'s
(`rs`, checked first) a concurrent writer is refused exactly when `st || rs`. -/
theorem commitConcurrent_commitStepsC (st rs v m b : Bool) :
    commitStepsC true (st || rs) v m b = some (.error ()) ↔ (st || rs) = true := by
  cases st <;> cases rs <;> cases v <;> cases m <;> cases b <;> simp [commitStepsC, commitStepsV]

/-- `finish_write` + `try_query_write` for a concurrent writer: `auth` = `authorize_write`
passed under the publish's GIL, `rs` = the graph had a Fulltext or Vector index then
(`NeedsWriteLock`, checked before `key_of_write`), `keyed` = `key_of_write` found the key,
`stale` as above. Every refusal abandons (`abandon_write`); a stale or `NeedsWriteLock` one
returns `WriteAttempt::Stale` and is re-run. -/
def writeStepsConc (ok auth keyed stale cur mod hasBuf : Bool) (rs : Bool := false) : List Step :=
  if !ok || !auth || rs || !keyed || stale then abandonSteps cur
  else commitSteps mod hasBuf ++ [.release, .reply]

/-- `try_query_write`'s outcome for a concurrent writer that ran (`ok`): a stale publish, or one
refused as `NeedsWriteLock` (`rs`), is `Stale` (re-run), another refusal `Failed`. -/
def concAttempt (auth keyed stale : Bool) (rs : Bool := false) : Attempt :=
  if !auth then .failed "refused" else if rs then .stale
  else if !keyed then .failed "refused" else if stale then .stale else .ok

/-- **A concurrent writer replies only after committing**, as an escalated one does. -/
theorem conc_reply_only_after_commit (ok a k st h m b : Bool)
    (hr : .reply ∈ writeStepsConc ok a k st h m b) :
    writeStepsConc ok a k st h m b = commitSteps m b ++ [.release, .reply] := by
  cases ok <;> cases a <;> cases k <;> cases st <;> cases h <;> simp_all [writeStepsConc, abandonSteps]

/-- The same with any `rs`. -/
theorem conc_reply_only_after_commit_rs (ok a k st h m b rs : Bool)
    (hr : .reply ∈ writeStepsConc ok a k st h m b rs) :
    writeStepsConc ok a k st h m b rs = commitSteps m b ++ [.release, .reply] := by
  cases ok <;> cases a <;> cases k <;> cases st <;> cases h <;> cases rs <;>
    simp_all [writeStepsConc, abandonSteps]

/-- Its successful publish takes the same steps as an escalated writer's. -/
theorem conc_ok_eq_writer (h m b : Bool) :
    writeStepsConc true true true false h m b = writeSteps true true true h m b := by
  simp [writeStepsConc, writeSteps]

/-- **A stale concurrent run is invisible** (its version is not `current`: nothing resynced,
committed or replied) and is re-run (`executeWrite` skips it). -/
theorem conc_stale_silent (a k m b : Bool) :
    writeStepsConc true a k true false m b = [] ∧
    (a = true → k = true → concAttempt a k true = .stale) := by
  refine ⟨by simp [writeStepsConc, abandonSteps], fun ha hk => by simp [concAttempt, ha, hk]⟩

/-- **A Fulltext or Vector index at the publish** (#4133, `NeedsWriteLock`): an authorized
concurrent run is invisible and re-run (`WriteAttempt::Stale`), whatever `key_of_write` and the
stale check would say; the re-run's `become_concurrent_writer` then declines
(`QuerySession.becomeConcurrent_rs`) and it takes the write lock. -/
theorem conc_rs_reruns (k st m b : Bool) :
    writeStepsConc true true k st false m b true = [] ∧ concAttempt true k st true = .stale := by
  simp [writeStepsConc, abandonSteps, concAttempt]

/-- A concurrent writer that is refused never commits or replies here. -/
theorem conc_refused_no_commit (ok a k st h m b : Bool) (hf : ok = false ∨ a = false ∨ k = false ∨ st = true) :
    .commit ∉ writeStepsConc ok a k st h m b ∧ .reply ∉ writeStepsConc ok a k st h m b := by
  rcases hf with rfl | rfl | rfl | rfl <;> cases h <;> simp [writeStepsConc, abandonSteps]

/-- Nor one refused as `NeedsWriteLock`. -/
theorem conc_rs_no_commit (ok a k st h m b : Bool) :
    .commit ∉ writeStepsConc ok a k st h m b true ∧ .reply ∉ writeStepsConc ok a k st h m b true := by
  cases h <;> simp [writeStepsConc, abandonSteps]

/-! ### The bounded retry (#3559)

`execute_query_write` counts stale runs; after `MAX_STALE_RETRIES` of them, or
at once after a stale run that took `SLOW_STALE_RUN` (10 ms) or longer, the next run
begins as a writer (`QuerySession::begin_writer_checked`) instead of a reader
(`begin_with`). A run is a function of the mode it begins in; a refused
`begin_writer_checked` is that run's `failed` outcome (`map_err(…)?`). Times are nanoseconds. -/

def maxStaleRetries : Nat := 3
def slowStaleRun : Nat := 10000000

/-- `stale_runs >= MAX_STALE_RETRIES || wasted >= SLOW_STALE_RUN`, after the increment. -/
def escalateNext (staleRuns wasted : Nat) : Bool :=
  decide (maxStaleRetries ≤ staleRuns) || decide (slowStaleRun ≤ wasted)

/-- One run's report: its outcome and how long it took. -/
structure Run where
  a : Attempt
  wasted : Nat

/-- The loop: `s` stale runs so far, `w` whether this run begins as a writer; `runs` the
successive runs, each given the mode it begins in. Returns the result (`none`: still
running) and the mode of every run taken. -/
def loopW (s : Nat) (w : Bool) : List (Bool → Run) → Option Attempt × List Bool
  | [] => (none, [])
  | f :: rest =>
    match (f w).a with
    | .stale =>
      let p := loopW (s + 1) (escalateNext (s + 1) (f w).wasted) rest
      (p.1, w :: p.2)
    | a => (some a, [w])

-- RUST src/graph_core.rs `rerun_as_writer` [PROVEN] GraphCore.rerunAsWriter (#4133): rerunAsWriter_loopW, rerunAsWriter_stats
/-- `rerun_as_writer` (#4133, the counting `execute_query_write` did inline): count the stale run,
then whether the next run begins as a writer. The `List Nat` is the `mvcc_stats` events recorded:
`StaleRerun` (0), then `StaleRerunAsWriter` (1) when it does. -/
def rerunAsWriter (staleRuns wasted : Nat) : Nat × Bool × List Nat :=
  let s := staleRuns + 1
  let w := escalateNext s wasted
  (s, w, if w then [0, 1] else [0])

/-- **It is the step `loopW` takes after a stale run**: the count goes up by one and the next
mode is `escalateNext` of the new count. -/
theorem rerunAsWriter_loopW (s wasted : Nat) :
    (rerunAsWriter s wasted).1 = s + 1 ∧ (rerunAsWriter s wasted).2.1 = escalateNext (s + 1) wasted := ⟨rfl, rfl⟩

theorem rerunAsWriter_stats (s wasted : Nat) :
    (rerunAsWriter s wasted).2.2 = if escalateNext (s + 1) wasted then [0, 1] else [0] := rfl

theorem escalate_after_max (n t : Nat) (h : maxStaleRetries ≤ n) : escalateNext n t = true := by
  simp [escalateNext, h]

theorem reader_before_max (n t : Nat) (h : n < maxStaleRetries) (ht : t < slowStaleRun) :
    escalateNext n t = false := by
  simp [escalateNext]; omega

/-- **Still the first run that was not stale** (as `executeWrite_first`), each run taken in the
mode the loop chose for it. -/
theorem loopW_first (s : Nat) (w : Bool) (runs : List (Bool → Run)) :
    (loopW s w runs).1 =
      executeWrite (List.zipWith (fun f m => (f m).a) runs (loopW s w runs).2) := by
  induction runs generalizing s w with
  | nil => simp [loopW, executeWrite]
  | cons f rest ih =>
    cases ha : (f w).a <;> simp [loopW, ha, executeWrite, ih]

/-- A stale run is never the result. -/
theorem loopW_not_stale (s : Nat) (w : Bool) (runs : List (Bool → Run)) :
    (loopW s w runs).1 ≠ some .stale := by
  induction runs generalizing s w with
  | nil => simp [loopW]
  | cons f rest ih =>
    cases ha : (f w).a <;> simp [loopW, ha, ih]

/-- **Bounded**: at most `MAX_STALE_RETRIES` runs begin as readers, whatever the outcomes. -/
theorem loopW_readers (s : Nat) (w : Bool) (runs : List (Bool → Run)) :
    ((loopW s w runs).2.filter (· = false)).length ≤
      (if w then 0 else 1) + (maxStaleRetries - 1 - s) := by
  induction runs generalizing s w with
  | nil => simp [loopW]
  | cons f rest ih =>
    cases ha : (f w).a
    case stale =>
      have h1 := ih (s + 1) (escalateNext (s + 1) (f w).wasted)
      simp only [loopW, ha]
      cases he : escalateNext (s + 1) (f w).wasted
      · have hlt : s + 1 < maxStaleRetries := by
          refine Nat.lt_of_not_le fun hc => ?_
          rw [escalate_after_max _ _ hc] at he; cases he
        rw [he] at h1
        simp only [maxStaleRetries] at hlt h1 ⊢
        cases w <;> simp at h1 ⊢ <;> omega
      · rw [he] at h1
        simp only [maxStaleRetries] at h1 ⊢
        cases w <;> simp at h1 ⊢ <;> omega
    all_goals cases w <;> simp [loopW, ha]

/-- The number of runs the loop takes when writer runs are never stale. -/
theorem loopW_length (s : Nat) (w : Bool) (runs : List (Bool → Run))
    (hw : ∀ f ∈ runs, (f true).a ≠ .stale) :
    (loopW s w runs).2.length ≤ (if w then 1 else max 2 (maxStaleRetries + 1 - s)) := by
  induction runs generalizing s w with
  | nil => cases w <;> simp [loopW]
  | cons f rest ih =>
    have hrest : ∀ g ∈ rest, (g true).a ≠ .stale := fun g hg => hw g (by simp [hg])
    cases ha : (f w).a
    case stale =>
      cases w
      · have h1 := ih (s + 1) (escalateNext (s + 1) (f false).wasted) hrest
        simp only [loopW, ha, List.length_cons]
        cases he : escalateNext (s + 1) (f false).wasted
        · have hlt : s + 1 < maxStaleRetries := by
            refine Nat.lt_of_not_le fun hc => ?_
            rw [escalate_after_max _ _ hc] at he; cases he
          rw [he] at h1
          simp only [maxStaleRetries] at hlt h1 ⊢
          simp at h1 ⊢; omega
        · rw [he] at h1; simp at h1 ⊢; omega
      · exact absurd ha (hw f (by simp))
    all_goals cases w <;> simp [loopW, ha] <;> omega

/-- Writer runs are never stale (`QuerySession.writer_never_stale`), so the loop takes at most
`MAX_STALE_RETRIES + 1` runs from a reader start, at most `MAX_STALE_RETRIES` of them readers. -/
theorem loopW_bounded (runs : List (Bool → Run)) (hw : ∀ f ∈ runs, (f true).a ≠ .stale) :
    (loopW 0 false runs).2.length ≤ maxStaleRetries + 1 ∧
    ((loopW 0 false runs).2.filter (· = false)).length ≤ maxStaleRetries := by
  refine ⟨?_, ?_⟩
  · have := loopW_length 0 false runs hw; simp [maxStaleRetries] at this ⊢; omega
  · have := loopW_readers 0 false runs; simpa [maxStaleRetries] using this

/-- The loop has its result once it has as many runs as `loopW_length` bounds. -/
theorem loopW_has_result (s : Nat) (w : Bool) (runs : List (Bool → Run))
    (hw : ∀ f ∈ runs, (f true).a ≠ .stale)
    (hl : (if w then 1 else max 2 (maxStaleRetries + 1 - s)) ≤ runs.length) :
    (loopW s w runs).1.isSome := by
  induction runs generalizing s w with
  | nil => simp at hl; split at hl <;> omega
  | cons f rest ih =>
    have hrest : ∀ g ∈ rest, (g true).a ≠ .stale := fun g hg => hw g (by simp [hg])
    cases ha : (f w).a
    case stale =>
      cases w
      · simp only [loopW, ha]
        apply ih _ _ hrest
        simp only [List.length_cons, Bool.false_eq_true, ite_false] at hl
        cases he : escalateNext (s + 1) (f false).wasted
        · have hlt : s + 1 < maxStaleRetries := by
            refine Nat.lt_of_not_le fun hc => ?_
            rw [escalate_after_max _ _ hc] at he; cases he
          simp only [maxStaleRetries] at hlt hl ⊢
          simp; omega
        · simp only [maxStaleRetries] at hl ⊢; simp; omega
      · exact absurd ha (hw f (by simp))
    all_goals simp [loopW, ha]

/-- **Decided**: given `MAX_STALE_RETRIES + 1` runs, the loop has its result. -/
theorem loopW_decided (runs : List (Bool → Run)) (hw : ∀ f ∈ runs, (f true).a ≠ .stale)
    (hl : maxStaleRetries + 1 ≤ runs.length) : (loopW 0 false runs).1.isSome :=
  loopW_has_result 0 false runs hw (by simp [maxStaleRetries] at hl ⊢; omega)

/-! ### One timeout for every run (#3559)

`try_query_write` resolves `WriteTimeout` on the first run only
(`compute_effective_timeout`, here its answer `cfg`) and keeps it for the retries; each run then
gets what is left since `started` (`spent` ms), or fails with `Query timed out` before forking. -/

inductive WTimeout | unresolved | unlimited | total (ms : Nat)
  deriving DecidableEq, Repr

/-- `if matches!(timeout, Unresolved) { *timeout = cfg.map_or(Unlimited, Total) }`. -/
def resolveT (t : WTimeout) (cfg : Option Nat) : WTimeout :=
  match t with
  | .unresolved => match cfg with | some n => .total n | none => .unlimited
  | t => t

/-- The run's `timeout_ms`: `.inl ()` is the `Query timed out` failure, `.inr` the budget. -/
def runBudget (t : WTimeout) (spent : Nat) : Unit ⊕ Option Nat :=
  match t with
  | .total total => if total ≤ spent then .inl () else .inr (some (total - spent))
  | _ => .inr none

/-- Once resolved, a config change during a retry cannot move the timeout. -/
theorem resolveT_kept (t : WTimeout) (cfg cfg' : Option Nat) :
    resolveT (resolveT t cfg) cfg' = resolveT t cfg := by
  cases t <;> try rfl
  cases cfg <;> rfl

/-- A run never gets more than the whole budget less what earlier runs spent, and is refused
exactly when the budget is gone. -/
theorem runBudget_le (total spent : Nat) :
    (runBudget (.total total) spent = .inl () ↔ total ≤ spent) ∧
    ∀ b, runBudget (.total total) spent = .inr (some b) → b + spent = total := by
  unfold runBudget
  constructor
  · by_cases h : total ≤ spent <;> simp [h]
  · intro b hb
    by_cases h : total ≤ spent <;> simp [h] at hb; omega

/-- With no timeout configured, no retry is ever refused for time. -/
theorem runBudget_unlimited (spent : Nat) : runBudget .unlimited spent = .inr none := rfl

/-- The refusal `try_query_write` returns (`WriteAttempt::Failed(abort.to_string())`) is not
`Stale`: `execute_query_write` surfaces it instead of re-running. -/
def unregisteredAttempt : Attempt :=
  .failed "graph was deleted or replaced while the query was running, aborting"
theorem unregistered_not_stale : unregisteredAttempt ≠ .stale := by simp [unregisteredAttempt]

/-- Every modified commit either replicates or logs that it could not. -/
theorem modified_replicates_or_warns (buf : Bool) :
    .replicate ∈ commitSteps true buf ∨ .warnNoEffects ∈ commitSteps true buf := by
  cases buf <;> simp [commitSteps]

/-- Unmodified writes replicate nothing. -/
theorem unmodified_silent (buf : Bool) : commitSteps false buf = [.commit, .signal] := by
  simp [commitSteps]

/-- `CtxSink::replicate`: `GRAPH.EFFECT key payload`. -/
def EFFECT_COMMAND := "GRAPH.EFFECT"
-- RUST src/graph_core.rs `<CtxSink as ReplicationSink>::replicate` [PROVEN] GraphCore.replicateArgv: replicateArgv_shape
def replicateArgv (key payload : Bytes) : String × List Bytes := (EFFECT_COMMAND, [key, payload])
theorem replicateArgv_shape (k p : Bytes) : replicateArgv k p = ("GRAPH.EFFECT", [k, p]) := rfl

/-! ## Errors and small replies -/

-- RUST src/graph_core.rs `ffi::sanitise_error` [PROVEN] GraphCore.sanitise: sanitise_nonul, sanitise_len, sanitise_id
/-- `sanitise_error`: NUL → space. -/
def sanitise (b : Bytes) : Bytes := b.map fun x => if x = 0 then 32 else x

theorem sanitise_nonul (b : Bytes) : 0 ∉ sanitise b := by
  simp [sanitise]; intro x _; split <;> omega
theorem sanitise_len (b : Bytes) : (sanitise b).length = b.length := by simp [sanitise]
theorem sanitise_id (b : Bytes) (h : 0 ∉ b) : sanitise b = b := by
  simp only [sanitise]
  conv => rhs; rw [← List.map_id b]
  apply List.map_congr_left; intro x hx; simp; intro e; subst e; exact absurd hx h

/-- `reply_invalid_graph_version`: `[error, current_version]`. -/
def invalidVersionBytes (v : Int) : String :=
  "*2\r\n" ++ "-ERR invalid graph version\r\n" ++ ":" ++ toString v ++ "\r\n"

theorem invalidVersion_shape : invalidVersionBytes 7 = "*2\r\n-ERR invalid graph version\r\n:7\r\n" := by decide

/-! ## `reply_profile`

Since #2390 (`d2c42e032`) every plan node is listed, `Commit` included, at its plain
tree depth — the same rows `GRAPH.EXPLAIN` prints. -/

/-- Depth printed for an op: `node.depth()`, the number of ancestors. `anc` lists, for
each ancestor, whether it is a `Commit` (no longer consulted). -/
def profileDepth (anc : List Bool) : Nat := anc.length

/-- The printed depth is the tree depth: a `Commit` ancestor counts like any other. -/
theorem profileDepth_eq (anc : List Bool) : profileDepth anc = anc.length := rfl

theorem profileDepth_commit_counts (anc : List Bool) :
    profileDepth (true :: anc) = profileDepth anc + 1 := by
  simp [profileDepth]

/-- Ops reported: `plan.root().indices::<Dfs>()`, every node. -/
def profileOps {α} (_isCommit : α → Bool) (ops : List α) : List α := ops

/-- PROFILE reports exactly the DFS node list (Commit included); the reply array
length `ops.len()` equals the plan size. -/
theorem profileOps_all {α} (isCommit : α → Bool) (ops : List α) :
    profileOps isCommit ops = ops ∧ (profileOps isCommit ops).length = ops.length :=
  ⟨rfl, rfl⟩

/-! ## Write detection (`execute_query` / `execute_profile`) -/

inductive Op | commit | createIndex | dropIndex | other
  deriving DecidableEq

def isWrite (plan : List Op) : Bool := plan.any fun o => o = .commit || o = .createIndex || o = .dropIndex

inductive Detect | readReplied | write
  deriving DecidableEq

/-- `execute_profile`: a write plan is handed to the write queue without running. -/
def profileDetect (plan : List Op) : Detect := if isWrite plan then .write else .readReplied

theorem profileDetect_write (plan : List Op) : profileDetect plan = .write ↔ isWrite plan = true := by
  unfold profileDetect; split <;> simp_all

/-- `execute_query`: RO on a write plan errors; QUERY on a write plan defers. -/
inductive QOut | roError | deferWrite | readRun
  deriving DecidableEq

def executeQuery (plan : List Op) (writeAllowed : Bool) : QOut :=
  if isWrite plan then (if !writeAllowed then .roError else .deferWrite) else .readRun

theorem ro_write_rejected (plan : List Op) (h : isWrite plan) : executeQuery plan false = .roError := by
  simp [executeQuery, h]

/-! ## `admit` and `query_mut` dispatch (#3014) -/

/-- `admit`: `QueueSlot::try_acquire(MAX_QUEUED_QUERIES)` (the count after admission), or
the reply "Max pending queries exceeded" (`none`). Never waits. -/
def admitQ (count maxQ : Nat) : Option Nat := if count < maxQ then some (count + 1) else none

theorem admit_bounded (c m n : Nat) (h : admitQ c m = some n) : n ≤ m := by
  unfold admitQ at h; split at h <;> simp at h; omega

inductive Disp | invalidVersion (cur : Nat) | inline | maxPending | spawn
  deriving DecidableEq

def dispatch (versionArg : Option Nat) (schemaVersion : Nat) (inline : Bool) (count maxQ : Nat) : Disp :=
  match versionArg with
  | some v => if v ≠ schemaVersion then .invalidVersion schemaVersion
      else if inline then .inline else if (admitQ count maxQ).isNone then .maxPending else .spawn
  | none => if inline then .inline else if (admitQ count maxQ).isNone then .maxPending else .spawn

/-- A stale `version` never reaches the planner. -/
theorem stale_version (v s : Nat) (i : Bool) (p m : Nat) (h : v ≠ s) :
    dispatch (some v) s i p m = .invalidVersion s := by simp [dispatch, h]
/-- The queue cap does not apply to inline (MULTI/Lua/replay) execution. -/
theorem inline_uncapped (s p m : Nat) : dispatch none s true p m = .inline := rfl
/-- With `MAX_QUEUED_QUERIES` queries queued (pool + every write queue), a new one is
refused at once. -/
theorem capped (s p m : Nat) (h : m ≤ p) : dispatch none s false p m = .maxPending := by
  simp [dispatch, admitQ]; omega

/-- Which admission slot a job still holds after `execute_query`/`execute_profile`
(`slot.filter(..)`): only a write keeps it, to carry into the write queue. -/
def admissionKept (ok isWrite : Bool) : Bool := ok && isWrite
theorem read_releases_admission (ok : Bool) : admissionKept ok false = false := by simp [admissionKept]

/-! ## Sync paths (`query_sync`, `profile_sync`, `profile_mut`) -/

inductive Out | errNoTelemetry | readTelemetry | writeTelemetry | writeErr | profileRead
  | readUnlogged | writeUnlogged
  deriving DecidableEq

-- RUST src/dispatch.rs `logs_telemetry` [PROVEN] GraphCore.logsTelemetry: logsTelemetry_iff, sync_unserved_silent
/-- `dispatch::logs_telemetry` (`dispatch.rs`, #3844): a query is this node's to log
unless it came from the master (`REPLICATED`) or from AOF replay (`LOADING`). -/
def logsTelemetry (replicated loading : Bool) : Bool := !(replicated || loading)

theorem logsTelemetry_iff (r l : Bool) : logsTelemetry r l = true ↔ r = false ∧ l = false := by
  cases r <;> cases l <;> decide

-- RUST src/graph_core.rs `query_sync` [PROVEN] GraphCore.syncOutcome/logsTelemetry (#3844 log_query): sync_err, sync_write_logs, sync_read_logs, sync_unserved_silent, sync_log_only
/-- `query_sync`: read errors return without telemetry; reads log a read entry; writes run
under `begin`, escalating or concurrent (#4133; `begin_writer` is gone), and log a write entry with zero wait, or fail through the divergence
guard. Since #3844 an entry is enqueued only if `log_query` (`logsTelemetry` of the
context); the reply is the same either way. -/
def syncOutcome (readOk isWrite writeOk logQuery : Bool) : Out :=
  if !readOk then .errNoTelemetry
  else if !isWrite then (if logQuery then .readTelemetry else .readUnlogged)
  else if writeOk then (if logQuery then .writeTelemetry else .writeUnlogged) else .writeErr

theorem sync_write_logs : syncOutcome true true true true = .writeTelemetry := rfl
theorem sync_read_logs : syncOutcome true false true true = .readTelemetry := rfl
theorem sync_err (w o l : Bool) : syncOutcome false w o l = .errNoTelemetry := rfl

/-- #3844: a replicated or replayed query is never logged on this node. -/
theorem sync_unserved_silent (rd w o r l : Bool) (h : r = true ∨ l = true) :
    syncOutcome rd w o (logsTelemetry r l) ≠ .readTelemetry ∧
    syncOutcome rd w o (logsTelemetry r l) ≠ .writeTelemetry := by
  cases r <;> cases l <;> simp at h <;> cases rd <;> cases w <;> cases o <;> decide

/-- …and the decision does not change what is executed: same outcome up to logging. -/
theorem sync_log_only (rd w o : Bool) :
    (syncOutcome rd w o true = .readTelemetry ↔ syncOutcome rd w o false = .readUnlogged) ∧
    (syncOutcome rd w o true = .writeTelemetry ↔ syncOutcome rd w o false = .writeUnlogged) := by
  cases rd <;> cases w <;> cases o <;> decide

-- RUST src/graph_core.rs `profile_mut` [PROVEN] GraphCore.profileOutcome/dispatch (admitQ, #3014): profile_write_runs_as_write, profile_read_replied, capped
/-- `profile_sync`/`profile_mut`: same detection, write plans run with `profile = true`. -/
def profileOutcome (detectOk : Bool) (d : Detect) (writeOk : Bool) : Out :=
  if !detectOk then .errNoTelemetry
  else match d with
    | .readReplied => .profileRead
    | .write => if writeOk then .writeTelemetry else .writeErr

theorem profile_write_runs_as_write (w : Bool) :
    profileOutcome true .write w = (if w then .writeTelemetry else .writeErr) := rfl
theorem profile_read_replied (w : Bool) : profileOutcome true .readReplied w = .profileRead := rfl

/-! ## `process_write_queued_query` exit protocol -/

/-- After `try_recv` finds nothing: release the flag, then return only if the queue is
still empty or another thread won the flag back; otherwise loop again as owner. -/
inductive Exit | ret | loop
  deriving DecidableEq

-- RUST src/graph_core.rs `process_write_queued_query` [PROVEN] GraphCore.loopExit: loopExit_safe (no stranded message on exit); slot dropped on dequeue: SearchConcurrency Pool.paths_release_once
def loopExit (emptyAfterRelease : Bool) (casWon : Bool) : Exit :=
  if emptyAfterRelease then .ret else if casWon then .loop else .ret

/-- **No stranded message**: a consumer leaves only having seen the queue empty after
releasing the flag, or having lost the flag to a thread that will drain. -/
theorem loopExit_safe (e c : Bool) (h : loopExit e c = .ret) : e = true ∨ c = false := by
  cases e <;> cases c <;> simp_all [loopExit]

/-! ## `ThreadedGraph` -/

/-- `capacity = none`: the write channel is unbounded since #3014 (bounded by admission). -/
structure TG where
  capacity : Option Nat
  writeLoop : Bool

-- RUST src/graph_core.rs `ThreadedGraph::new` [PROVEN] GraphCore.TG.new: TG.new_idle (unbounded write channel, #3014)
def TG.new : TG := ⟨none, false⟩
-- RUST src/graph_core.rs `ThreadedGraph::from_mvcc` [PROVEN] GraphCore.TG.fromMvcc: TG.new_idle (unbounded write channel, #3014)
def TG.fromMvcc : TG := ⟨none, false⟩
theorem TG.new_idle : TG.new.writeLoop = false ∧ TG.fromMvcc = TG.new ∧ TG.new.capacity = none := ⟨rfl, rfl, rfl⟩

end RedisLayer.GraphCore
