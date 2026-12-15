/-!
# `src/query_session.rs` — the per-query lock/GIL protocol

Single-thread view of one session; the RwLock, the Redis GIL and the per-graph
`WriterGate` enter as *events* (the lock implementations themselves are parking_lot /
Redis — AXIOMATISED rows for `lock_gil`/`release_gil`, which only call
`RedisModule_ThreadSafeContext{Lock,Unlock}`). Revision: PR #3816 (af228a34f).

**Write-lock escalation (#3816).** Off the main thread `escalate` waits for the write lock in
`WRITE_LOCK_POLL_INTERVAL` slices, giving the GIL back between them, and runs the
registry/role check (`authorize_write`) under each slice's GIL hold, *before* the lock is
taken. A refusal leaves the session a **reader** again (read lock re-taken), so a second
`upgrade_to_write` re-runs every check (`upgrade_refused_rechecks`). `escalate_writer` /
`upgrade_twice` speak of a *successful* escalation. `upgradeS`/`upgradeSt`
leave a refused session's `writer` flag false.
-/
namespace RedisLayer.QuerySession

inductive Ev | readLock | readUnlock | writeLock | writeUnlock | gilLock | gilUnlock
  | gateClose | gateOpen | gateWait
  deriving DecidableEq, Repr

/-- Thread-local state: main thread?, `GIL_CTX` set?, and the event log. -/
structure Th where
  main : Bool
  ctx : Bool
  log : List Ev

-- RUST src/query_session.rs `holds_gil` [PROVEN] QuerySession.holdsGil (main thread or GIL_CTX set): gil_main, gil_nested, gate_waiter_holds_nothing
/-- `holds_gil`: the main thread, or a thread whose own context is in `GIL_CTX`. -/
def holdsGil (t : Th) : Bool := t.main || t.ctx

-- RUST src/query_session.rs `hold_gil` [PROVEN] QuerySession.gilAcquire (via holdsGil): gil_nested, gil_stack, gil_main, gil_out_of_order
-- RUST src/query_session.rs `Gil::acquire` [PROVEN] QuerySession.gilAcquire (no-op iff holdsGil): gil_nested, gil_main, gil_stack
/-- `Gil::acquire`: a no-op guard when this thread already holds it (`holds_gil`). -/
def gilAcquire (t : Th) : Bool × Th :=
  if holdsGil t then (false, t) else (true, { t with ctx := true, log := t.log ++ [.gilLock] })

-- RUST src/query_session.rs `<Gil as Drop>::drop` [PROVEN] QuerySession.gilDrop: gil_stack, gil_out_of_order
/-- `Gil::drop`. -/
def gilDrop (needRelease : Bool) (t : Th) : Th :=
  if !needRelease then t
  else if t.ctx then { t with ctx := false, log := t.log ++ [.gilUnlock] } else t

/-- Nested guards: the inner one neither locks nor unlocks. -/
theorem gil_nested (t : Th) (h : t.ctx = true) : gilAcquire t = (false, t) := by
  simp [gilAcquire, holdsGil, h]

theorem gil_stack (t : Th) (hm : t.main = false) (hc : t.ctx = false) :
    let (o, t1) := gilAcquire t
    let (i, t2) := gilAcquire t1
    let t3 := gilDrop i t2
    t3.ctx = true ∧ (gilDrop o t3).ctx = false ∧
      (gilDrop o t3).log = t.log ++ [.gilLock, .gilUnlock] := by
  simp [gilAcquire, holdsGil, gilDrop, hm, hc]

/-- The main thread never touches the lock (it already holds it). -/
theorem gil_main (t : Th) (hm : t.main = true) : gilAcquire t = (false, t) := by
  simp [gilAcquire, holdsGil, hm]

/-- Out-of-order drops release the GIL under a still-live inner guard: correctness relies
on guards being dropped in stack order (Rust scoping guarantees this for `hold_gil()`
temporaries; the session's writer guard must not outlive an enclosing `hold_gil`). -/
theorem gil_out_of_order (t : Th) (hm : t.main = false) (hc : t.ctx = false) :
    let (o, t1) := gilAcquire t
    let (_i, t2) := gilAcquire t1
    (gilDrop o t2).ctx = false := by
  simp [gilAcquire, holdsGil, gilDrop, hm, hc]

/-- `concWriter` (#4133): `Mode::ConcurrentWriter(guard)`, a write that runs beside the readers
holding only the read lock, until `publish_concurrent`. -/
inductive Mode | reader | writer (needRelease : Bool) | concWriter
  deriving DecidableEq, Repr

structure S where
  mode : Option Mode
  th : Th

-- RUST src/query_session.rs `QuerySession::begin` [PROVEN] QuerySession.begin: escalate_order
def begin (t : Th) : S := ⟨some .reader, { t with log := t.log ++ [.readLock] }⟩

/-- Dropping the mode: `Mode::Writer { guard, _gil }` drops `guard` (declared first) and
then `_gil`, so the write lock goes before the GIL. -/
def dropMode (m : Option Mode) (t : Th) : Th :=
  match m with
  | none => t
  | some .reader => { t with log := t.log ++ [.readUnlock] }
  | some .concWriter => { t with log := t.log ++ [.readUnlock] }
  | some (.writer nr) => gilDrop nr { t with log := t.log ++ [.writeUnlock] }

-- RUST src/query_session.rs `QuerySession::release_locks` [PROVEN] QuerySession.release: release_none, release_order
-- RUST src/query_session.rs `<QuerySession as Drop>::drop` [PROVEN] QuerySession.release: release_none
def release (s : S) : S := ⟨none, dropMode s.mode s.th⟩

-- RUST src/query_session.rs `QuerySession::with_graph` [PROVEN] QuerySession.withGraph: withGraph_released, concWriter_graph (#4133)
/-- `with_graph`: `expect("session holds no lock")`. -/
def withGraph (s : S) : Option Unit := s.mode.map fun _ => ()
-- RUST src/query_session.rs `QuerySession::with_graph_mut` [PROVEN] QuerySession.withGraphMut: escalate_writer (after a successful escalation), escalate_refused_reader (refused: None), concWriter_graph (#4133: a concurrent writer gets None)
/-- `with_graph_mut`: only a writer. -/
def withGraphMut (s : S) : Bool :=
  match s.mode with
  | some (.writer _) => true
  | _ => false

/-- `WriteAbort` (query_session.rs). `stale` comes from two places: `check_fork`'s refusal and
`commit`'s stale refusal (`From<CommitError>`, `ofCommit`); `invalid` (#2846) is `commit`'s only. `WriteSlotBusy` is gone with the write slot (#3657).
`needsWriteLock` (#4133) is `publish_concurrent`'s refusal of a concurrent writer whose graph has a
Fulltext or Vector index at its publish. -/
inductive WriteAbort | replicaTrafficPaused | notAMaster | graphUnregistered | stale
  | needsWriteLock
  | invalid (msg : String)
  deriving DecidableEq, Repr

/-- `Display` (thiserror): `Invalid(e)` is `"{0}"`, the refusal verbatim. -/
def writeAbortMsg : WriteAbort → String
  | .replicaTrafficPaused => "Write query aborted: replica traffic is currently paused"
  | .notAMaster => "Write query aborted: this instance is not a master"
  | .graphUnregistered => "graph was deleted or replaced while the query was running, aborting"
  | .stale => "Write query aborted: the graph was written while this query was matching"
  | .needsWriteLock => "Write query aborted: a Fulltext or Vector index was created while this query ran"
  | .invalid m => m

theorem writeAbortMsg_invalid (m : String) : writeAbortMsg (.invalid m) = m := rfl

-- RUST src/query_session.rs `QuerySession::facts` [PROVEN] QuerySession.Facts (returns the facts it was begun with): reauth_replay
structure Facts where
  replicates : Bool
  originatedHere : Bool

/-- `reauthorize_write`: no thread-local GIL context (main thread) → nothing to check. -/
def reauthorize (f : Facts) (ctx : Option (Bool × Bool)) : Option WriteAbort :=
  match ctx with
  | none => none
  | some (paused, readonly) =>
    if f.replicates && paused then some .replicaTrafficPaused
    else if f.originatedHere && readonly then some .notAMaster
    else none

-- RUST src/query_session.rs `authorize_write` [PROVEN] QuerySession.authorize (#4133: the main thread skips the registry check, then reauthorize_write): authorize_main, authorize_unregistered, authorize_registered, upgrade_unregistered, upgrade_refused_rechecks
/-- `authorize_write`: the registry first, then the role/pause re-check. Since #4133 the
registry is not checked on the main thread (`main`): the command holds the GIL from the key
lookup on, so no key changes under it, and a write that creates its graph (MULTI, Lua) runs
before its key is set and the graph registered. -/
def authorize (main registered : Bool) (ctx : Option (Bool × Bool)) (f : Facts) : Option WriteAbort :=
  if !main && !registered then some .graphUnregistered else reauthorize f ctx

/-- Off the main thread, an unregistered graph is refused before any role check. -/
theorem authorize_unregistered (c : Option (Bool × Bool)) (f : Facts) :
    authorize false false c f = some .graphUnregistered := rfl

/-- **On the main thread the registry is not consulted** (#4133): only the role/pause
re-check runs, so a graph its own MULTI/Lua write creates is not refused. -/
theorem authorize_main (reg : Bool) (c : Option (Bool × Bool)) (f : Facts) :
    authorize true reg c f = reauthorize f c := by
  simp [authorize]

/-- A registered graph: the role/pause re-check alone, on any thread. -/
theorem authorize_registered (m : Bool) (c : Option (Bool × Bool)) (f : Facts) :
    authorize m true c f = reauthorize f c := by
  simp [authorize]

/-! ## Waiting for the write lock (#3816, `acquire_write`) -/

/-- One attempt of `acquire_write`: the verdict of `check_before_try` under that attempt's GIL
hold, and whether the write lock came within the slice. The world decides both. -/
structure Att where
  check : Option WriteAbort
  got : Bool

/-- `GATE_AFTER_SLICES`. -/
def gateAfter : Nat := 2

/-- Dropping the `closed` gate guard (if any). -/
def openGate (closed : Bool) (t : Th) : Th :=
  if closed then { t with log := t.log ++ [.gateOpen] } else t

/-- The sliced loop: GIL, check (an error ends the wait: `gil` drops, then `closed`),
`try_write_arc_for` (got: return with both locks, `closed` drops after), else give the GIL
back, count the miss, close the gate on the `gateAfter`-th, sleep, retry. `none`: still
waiting after the given attempts. -/
def pollLoop : Nat → Bool → Th → List Att → Option (Except WriteAbort Bool × Th)
  | _, _, _, [] => none
  | missed, closed, t, a :: rest =>
    let (nr, t1) := gilAcquire t
    match a.check with
    | some e => some (.error e, openGate closed (gilDrop nr t1))
    | none =>
      if a.got then some (.ok nr, openGate closed { t1 with log := t1.log ++ [.writeLock] })
      else
        let t2 := gilDrop nr t1
        if !closed && gateAfter ≤ missed + 1 then
          pollLoop (missed + 1) true { t2 with log := t2.log ++ [.gateClose] } rest
        else pollLoop (missed + 1) closed t2 rest

-- RUST src/query_session.rs `acquire_write` [PROVEN] QuerySession.acquireWrite/pollLoop (#3816; the world decides per slice whether the lock came and what the check says): pollLoop_spec, acquire_gate_open, acquire_blocking, one_miss_gate_stays_open, escalate_order_slices
/-- `acquire_write`: with the interval ≤ 0, or on a thread that already holds the GIL, one
blocking try (GIL, check, `write_arc`); otherwise the sliced loop. `.ok nr`: both locks
held, `nr` the GIL guard's `need_release`. -/
def acquireWrite (interval : Int) (t : Th) (atts : List Att) : Option (Except WriteAbort Bool × Th) :=
  if interval ≤ 0 || holdsGil t then
    match atts with
    | [] => none
    | a :: _ =>
      let (nr, t1) := gilAcquire t
      match a.check with
      | some e => some (.error e, gilDrop nr t1)
      | none => some (.ok nr, { t1 with log := t1.log ++ [.writeLock] })
  else pollLoop 0 false t atts

-- RUST src/query_session.rs `QuerySession::escalate` [PROVEN] QuerySession.escalate (#3816: refusal re-takes the read lock): escalate_order, escalate_order_slices, escalate_mode, escalate_writer, escalate_refused_reader, writer_holds_gil; #4133 from a concurrent writer like a reader: escalate_concWriter_order; the writer a read-begun session escalates to (begin_writer gone, #4133): release_order
/-- `escalate`: a writer stays (`Ok(false)`); otherwise drop the read lock *first*,
then `acquire_write`. On success a writer; on a refusal the read lock is re-taken directly
(not through the gate) and the session is a reader again. -/
def escalate (s : S) (interval : Int) (atts : List Att) : Option (Except WriteAbort Bool × S) :=
  match s.mode with
  | some (.writer _) => some (.ok false, s)
  | m =>
    match acquireWrite interval (dropMode m s.th) atts with
    | none => none
    | some (.ok nr, t) => some (.ok true, ⟨some (.writer nr), t⟩)
    | some (.error e, t) => some (.error e, ⟨some .reader, { t with log := t.log ++ [.readLock] }⟩)

/-- What the world shows one attempt: registered?, the GIL context's (paused, readonly)
flags (`none` on the main thread), and whether the lock came in the slice. -/
structure World where
  registered : Bool
  ctx : Option (Bool × Bool)
  got : Bool

def World.att (f : Facts) (main : Bool) (w : World) : Att := ⟨authorize main w.registered w.ctx f, w.got⟩

-- RUST src/query_session.rs `QuerySession::upgrade_to_write` [PROVEN] QuerySession.upgrade/upgradeS (#3816: authorize_write per slice before the lock; check_fork last, #3657): upgrade_twice (after success), upgrade_refused_rechecks, upgrade_unregistered, upgrade_state, upgrade_stale, upgradeSt_stale_visible (a Stale report leaves Version::Stale, so is_stale is true for the retry); #4133 `shared`: QuerySession.upgradeC: upgradeC_shared (= upgrade), upgradeC_declined, upgradeC_concurrent, upgradeC_concurrent_twice
-- RUST src/query_session.rs `<QuerySession as WriteEscalation>::upgrade_to_write` [PROVEN] QuerySession.upgrade: upgrade_twice, upgrade_refused_rechecks, upgrade_unregistered, upgrade_state; #4133 passes `shared`: upgradeC_shared, upgradeC_concurrent
/-- `upgrade_to_write` up to `check_fork` (which `upgradeS` adds): escalate with
`authorize_write` as the per-attempt check. -/
def upgrade (s : S) (interval : Int) (ws : List World) (f : Facts) : Option (Option WriteAbort × S) :=
  match escalate s interval (ws.map (World.att f s.th.main)) with
  | none => none
  | some (.ok _, s') => some (none, s')
  | some (.error e, s') => some (some e, s')

theorem escalate_of_writer (s : S) (nr : Bool) (i : Int) (a : List Att)
    (h : s.mode = some (.writer nr)) : escalate s i a = some (.ok false, s) := by
  simp [escalate, h]

/-- After a successful `escalate` the session is a writer. -/
theorem escalate_mode (s s' : S) (i : Int) (a : List Att) (b : Bool)
    (h : escalate s i a = some (.ok b, s')) : ∃ nr, s'.mode = some (.writer nr) := by
  unfold escalate at h
  split at h
  · rename_i nr hm; simp at h; obtain ⟨-, rfl⟩ := h; exact ⟨nr, hm⟩
  · split at h
    · simp at h
    · rename_i nr _ _; simp at h; obtain ⟨-, rfl⟩ := h; exact ⟨nr, rfl⟩
    · simp at h

/-- …so it may mutate (`with_graph_mut` is `Some`). -/
theorem escalate_writer (s s' : S) (i : Int) (a : List Att) (b : Bool)
    (h : escalate s i a = some (.ok b, s')) : withGraphMut s' = true := by
  obtain ⟨nr, h⟩ := escalate_mode s s' i a b h
  simp [withGraphMut, h]

/-- **A refused escalation leaves a reader** holding the read lock again (#3816), so
`with_graph` still works and `with_graph_mut` refuses. -/
theorem escalate_refused_reader (s s' : S) (i : Int) (a : List Att) (e : WriteAbort)
    (h : escalate s i a = some (.error e, s')) :
    s'.mode = some .reader ∧ withGraphMut s' = false ∧ s'.th.log.getLast? = some .readLock := by
  unfold escalate at h
  split at h
  · simp at h
  · split at h
    · simp at h
    · simp at h
    · simp at h; obtain ⟨-, rfl⟩ := h; simp [withGraphMut]

theorem upgrade_state (s : S) (i : Int) (ws : List World) (f : Facts) :
    (upgrade s i ws f).map (·.2) = (escalate s i (ws.map (World.att f s.th.main))).map (·.2) := by
  unfold upgrade
  split <;> rename_i h <;> simp [h]

/-- Escalating a reader releases the read lock before waiting for the GIL (no
read-lock-held-while-blocking-on-GIL, which could deadlock against a GIL holder waiting
for the write lock). Here the lock comes in the first slice. -/
theorem escalate_order (t : Th) (hm : t.main = false) (hc : t.ctx = false) (i : Int) (rest : List Att) :
    (escalate (begin t) i (⟨none, true⟩ :: rest)).map (·.2.th.log) =
      some (t.log ++ [.readLock, .readUnlock, .gilLock, .writeLock]) := by
  by_cases hi : i ≤ 0 <;>
    simp [escalate, begin, dropMode, acquireWrite, pollLoop, gilAcquire, holdsGil, openGate, hm, hc, hi]

/-- With misses: every slice takes and gives back the GIL holding no graph lock, the gate
closes after the second miss and opens once the lock is taken. -/
theorem escalate_order_slices (t : Th) (hm : t.main = false) (hc : t.ctx = false) (i : Int) (hi : 0 < i) :
    (escalate (begin t) i [⟨none, false⟩, ⟨none, false⟩, ⟨none, false⟩, ⟨none, true⟩]).map (·.2.th.log) =
      some (t.log ++ [.readLock, .readUnlock, .gilLock, .gilUnlock, .gilLock, .gilUnlock, .gateClose,
        .gilLock, .gilUnlock, .gilLock, .writeLock, .gateOpen]) := by
  have : ¬ i ≤ 0 := by omega
  simp [escalate, begin, dropMode, acquireWrite, pollLoop, gilAcquire, gilDrop, holdsGil, openGate,
    gateAfter, hm, hc, this]

/-- One miss does not close the gate (C's #3685: kept out of the common short wait). -/
theorem one_miss_gate_stays_open (t : Th) (hm : t.main = false) (hc : t.ctx = false) (i : Int) (hi : 0 < i) :
    (acquireWrite i t [⟨none, false⟩, ⟨none, true⟩]).map (·.2.log) =
      some (t.log ++ [.gilLock, .gilUnlock, .gilLock, .writeLock]) := by
  have : ¬ i ≤ 0 := by omega
  simp [acquireWrite, pollLoop, gilAcquire, gilDrop, holdsGil, openGate, gateAfter, hm, hc, this]

/-- A thread that already holds the GIL (main thread, or inside `hold_gil`) waits in one go,
whatever the interval; so does any thread when the interval is 0. -/
theorem acquire_blocking (t : Th) (i : Int) (a : Att) (rest : List Att) (h : i ≤ 0 ∨ holdsGil t = true) :
    acquireWrite i t (a :: rest) = acquireWrite 0 t [a] := by
  rcases h with h | h <;> simp [acquireWrite, h]

-- RUST src/query_session.rs `WriterGate::close` [AXIOMATISED] parking_lot Mutex<bool> + Condvar; QuerySession.Ev.gateClose/gateOpen (guard drop notifies all), gateBal balanced by pollLoop_spec
def gateBal (t : Th) : Int := (t.log.count .gateClose : Int) - t.log.count .gateOpen

/-- **The sliced wait**, on a thread that does not hold the GIL: on success it holds the GIL
(`need_release`) and took the write lock under the same GIL hold as its last check (the log
ends `gilLock, writeLock`, then at most the gate opening); on a refusal it holds the GIL no
more; either way the gate it closed is open again. -/
theorem pollLoop_spec : ∀ (atts : List Att) (missed : Nat) (closed : Bool) (t : Th) r t',
    t.main = false → t.ctx = false → pollLoop missed closed t atts = some (r, t') →
    gateBal t' = gateBal t - (if closed then 1 else 0) ∧
    (∀ nr, r = .ok nr → nr = true ∧ t'.ctx = true ∧
       ∃ pre, t'.log = pre ++ [.gilLock, .writeLock] ∨ t'.log = pre ++ [.gilLock, .writeLock, .gateOpen]) ∧
    (∀ e, r = .error e → t'.ctx = false)
  | [], _, _, _, _, _, _, _, h => by simp [pollLoop] at h
  | a :: rest, missed, closed, t, r, t', hm, hc, h => by
    have hg : gilAcquire t = (true, { t with ctx := true, log := t.log ++ [.gilLock] }) := by
      simp [gilAcquire, holdsGil, hm, hc]
    simp only [pollLoop, hg] at h
    cases hca : a.check with
    | some e =>
      simp only [hca] at h; simp at h; obtain ⟨rfl, rfl⟩ := h
      refine ⟨?_, by simp, ?_⟩
      · cases closed <;> simp [openGate, gilDrop, gateBal, List.count_append] <;> omega
      · intro e' _; cases closed <;> simp [openGate, gilDrop]
    | none =>
      simp only [hca] at h
      cases hgot : a.got with
      | true =>
        simp [hgot] at h; obtain ⟨rfl, rfl⟩ := h
        refine ⟨?_, ?_, by simp⟩
        · cases closed <;> simp [openGate, gateBal, List.count_append] <;> omega
        · intro nr hnr; simp at hnr; subst hnr
          refine ⟨rfl, by cases closed <;> simp [openGate], ?_⟩
          cases closed
          · exact ⟨t.log, Or.inl (by simp [openGate])⟩
          · exact ⟨t.log, Or.inr (by simp [openGate])⟩
      | false =>
        simp only [hgot] at h
        have hd : gilDrop true { t with ctx := true, log := t.log ++ [.gilLock] } =
            { t with ctx := false, log := t.log ++ [.gilLock, .gilUnlock] } := by simp [gilDrop]
        simp only [Bool.false_eq_true, ite_false, hd] at h
        split at h
        · have := pollLoop_spec rest (missed + 1) true { t with ctx := false, log := t.log ++ [.gilLock, .gilUnlock] ++ [.gateClose] } r t' hm rfl h
          refine ⟨?_, this.2⟩
          rw [this.1]; rename_i hcl
          have : closed = false := by simp at hcl; exact hcl.1
          subst this; simp [gateBal, List.count_append]; omega
        · have := pollLoop_spec rest (missed + 1) closed { t with ctx := false, log := t.log ++ [.gilLock, .gilUnlock] } r t' hm rfl h
          refine ⟨?_, this.2⟩
          rw [this.1]; simp [gateBal, List.count_append]

/-- `acquire_write` from a thread without the GIL, sliced: the gate is open on return. -/
theorem acquire_gate_open (t t' : Th) (i : Int) (hi : 0 < i) (atts : List Att) r
    (hm : t.main = false) (hc : t.ctx = false) (h : acquireWrite i t atts = some (r, t')) :
    gateBal t' = gateBal t := by
  have : ¬ i ≤ 0 := by omega
  simp [acquireWrite, holdsGil, hm, hc, this] at h
  simpa using (pollLoop_spec atts 0 false t r t' hm hc h).1

/-- A writer always holds the GIL (on a worker thread): an escalation that got the lock in its
first slice (`begin_writer`, which took both up front, is gone since #4133: `query_sync` and
`profile_sync` begin as readers; `begin_writer_checked` is `begin` then this escalation). -/
theorem writer_holds_gil (t : Th) (hm : t.main = false) (hc : t.ctx = false) (i : Int) (rest : List Att) :
    (escalate (begin t) i (⟨none, true⟩ :: rest)).map (·.2.th.ctx) = some true := by
  by_cases hi : i ≤ 0 <;>
    simp [escalate, begin, dropMode, acquireWrite, pollLoop, gilAcquire, holdsGil, openGate, hm, hc, hi]

/-- Releasing a writer unlocks the write lock before the GIL: the escalated writer
(read lock, its release, GIL, write lock), released. -/
theorem release_order (t : Th) (hm : t.main = false) (hc : t.ctx = false) (i : Int) (rest : List Att) :
    (escalate (begin t) i (⟨none, true⟩ :: rest)).map (fun r => (release r.2).th.log) =
      some (t.log ++ [.readLock, .readUnlock, .gilLock, .writeLock, .writeUnlock, .gilUnlock]) := by
  by_cases hi : i ≤ 0 <;>
    simp [release, escalate, begin, dropMode, acquireWrite, pollLoop, gilAcquire, holdsGil, gilDrop,
      openGate, hm, hc, hi]

-- RUST src/query_session.rs `QuerySession::begin_writer_checked` [PROVEN] QuerySession.beginWriterChecked (#3559, begin_with then escalate): beginWriterChecked_refusal (same refusal as upgrade_to_write), beginWriterChecked_ok, beginWriterChecked_refused_releases, writer_never_stale
/-- `begin_writer_checked` (#3559): `begin_with` (read lock), then `escalate` — the same
wait (`acquire_write`, so off the main thread the GIL is given back between slices) and the same
`authorize_write` check under the GIL hold the lock is taken under that `upgrade_to_write` makes.
On a refusal the session is returned out of scope inside the `Err`, so it is dropped: the read
lock `escalate` re-took goes. `none`: still waiting after the given attempts. -/
def beginWriterChecked (t : Th) (i : Int) (ws : List World) (f : Facts) :
    Option (Option WriteAbort × S) :=
  (upgrade (begin t) i ws f).map fun (a, s) => (a, if a.isNone then s else release s)

/-- **The same refusal escalation gives**: `begin_writer_checked` refuses exactly when, and with
exactly the abort that, `upgrade_to_write` on a reader session refuses (the version check apart:
this is the part of `upgrade_to_write` before `check_fork`, and a fresh writer has no fork to
check — `writer_never_stale`). -/
theorem beginWriterChecked_refusal (t : Th) (i : Int) (ws : List World) (f : Facts) :
    (beginWriterChecked t i ws f).map (·.1) = (upgrade (begin t) i ws f).map (·.1) := by
  unfold beginWriterChecked
  cases hu : upgrade (begin t) i ws f with
  | none => rfl
  | some p => obtain ⟨a, s⟩ := p; rfl

/-- Accepted, it is a writer holding both locks: it may mutate. -/
theorem beginWriterChecked_ok (t : Th) (i : Int) (ws : List World) (f : Facts) (s' : S)
    (h : beginWriterChecked t i ws f = some (none, s')) : withGraphMut s' = true := by
  unfold beginWriterChecked at h
  cases hu : upgrade (begin t) i ws f with
  | none => simp [hu] at h
  | some p =>
    obtain ⟨a, s⟩ := p
    simp only [hu, Option.map_some, Option.some.injEq, Prod.mk.injEq] at h
    obtain ⟨ha, hs⟩ := h
    subst ha
    simp only [Option.isNone_none, ite_true] at hs
    subst hs
    unfold upgrade at hu
    split at hu
    · simp at hu
    · rename_i b s2 hes
      simp at hu
      subst hu
      exact escalate_writer _ _ _ _ _ hes
    · simp at hu

/-- Refused, it holds nothing: the read lock `escalate` re-took is released, last. -/
theorem beginWriterChecked_refused_releases (t : Th) (i : Int) (ws : List World) (f : Facts)
    (a : WriteAbort) (s' : S) (h : beginWriterChecked t i ws f = some (some a, s')) :
    s'.mode = none ∧ s'.th.log.getLast? = some .readUnlock := by
  unfold beginWriterChecked at h
  cases hu : upgrade (begin t) i ws f with
  | none => simp [hu] at h
  | some p =>
    obtain ⟨a', s⟩ := p
    simp only [hu, Option.map_some, Option.some.injEq, Prod.mk.injEq] at h
    obtain ⟨ha, hs⟩ := h
    subst ha
    simp only [Option.isNone_some, Bool.false_eq_true, ite_false] at hs
    subst hs
    unfold upgrade at hu
    split at hu
    · simp at hu
    · simp at hu
    · rename_i e s2 hes
      simp at hu
      obtain ⟨-, rfl⟩ := hu
      obtain ⟨hm, -⟩ := escalate_refused_reader _ _ _ _ _ hes
      simp [release, hm, dropMode]

/-- A second escalation after a successful one is free and re-checks nothing. -/
theorem upgrade_twice (s s' : S) (i i' : Int) (ws ws' : List World) (f : Facts)
    (h : upgrade s i ws f = some (none, s')) : upgrade s' i' ws' f = some (none, s') := by
  have he : ∃ b, escalate s i (ws.map (World.att f s.th.main)) = some (.ok b, s') := by
    unfold upgrade at h; split at h
    · simp at h
    · rename_i b _ hs; simp at h; subst h; exact ⟨b, hs⟩
    · simp at h
  obtain ⟨b, he⟩ := he
  obtain ⟨nr, hm⟩ := escalate_mode s s' i _ b he
  simp [upgrade, escalate_of_writer s' nr _ _ hm]

/-- A deleted/replaced graph aborts before any role check, off the main thread (on it the
registry is not consulted: `authorize_main`). -/
theorem upgrade_unregistered (t : Th) (hm : t.main = false) (i : Int) (c : Option (Bool × Bool)) (g : Bool) (ws : List World) (f : Facts) :
    (upgrade (begin t) i (⟨false, c, g⟩ :: ws) f).map (·.1) = some (some .graphUnregistered) := by
  by_cases hi : i ≤ 0
  · by_cases hh : holdsGil t = true <;>
      simp_all [upgrade, escalate, begin, dropMode, acquireWrite, World.att, authorize, holdsGil,
        gilAcquire]
  · by_cases hh : holdsGil t = true <;>
      simp_all [upgrade, escalate, begin, dropMode, acquireWrite, pollLoop, World.att, authorize, holdsGil,
        gilAcquire, ite_eq_right hi]

theorem pollLoop_main_err : ∀ (atts : List Att) (missed : Nat) (closed : Bool) (t : Th)
    (r : Except WriteAbort Bool) (t' : Th), pollLoop missed closed t atts = some (r, t') →
    t'.main = t.main ∧ ∀ e, r = .error e → ∃ a ∈ atts, a.check = some e
  | [], _, _, _, _, _, h => by simp [pollLoop] at h
  | a :: rest, missed, closed, t, r, t', h => by
    unfold pollLoop at h
    cases hc : a.check with
    | some e =>
      simp only [hc] at h
      cases h
      refine ⟨by unfold openGate gilDrop gilAcquire; split <;> split <;> (try split) <;> simp_all, ?_⟩
      intro e' he; cases he; exact ⟨a, by simp, hc⟩
    | none =>
      simp only [hc] at h
      split at h
      · cases h
        refine ⟨by unfold openGate gilAcquire; split <;> split <;> simp_all, ?_⟩
        intro e' he; cases he
      · split at h
        all_goals
          obtain ⟨h1, h2⟩ := pollLoop_main_err rest _ _ _ r t' h
          refine ⟨by rw [h1]; unfold gilDrop gilAcquire; split <;> split <;> (try split) <;> simp_all, ?_⟩
          intro e he; obtain ⟨b, hb, hb'⟩ := h2 e he; exact ⟨b, by simp [hb], hb'⟩

/-- `escalate` keeps the thread (`main`), and a refusal is some attempt's check. -/
theorem escalate_main_err (s s' : S) (i : Int) (atts : List Att) (r : Except WriteAbort Bool)
    (h : escalate s i atts = some (r, s')) :
    s'.th.main = s.th.main ∧ ∀ e, r = .error e → ∃ a ∈ atts, a.check = some e := by
  have hd : ∀ m, (dropMode m s.th).main = s.th.main := by
    intro m; unfold dropMode gilDrop; split <;> (try split) <;> (try split) <;> simp_all
  unfold escalate at h
  split at h
  · cases h; exact ⟨rfl, by intro e he; cases he⟩
  · have key : ∀ r' t', acquireWrite i (dropMode s.mode s.th) atts = some (r', t') →
        t'.main = s.th.main ∧ ∀ e, r' = .error e → ∃ a ∈ atts, a.check = some e := by
      intro r' t' ha
      unfold acquireWrite at ha
      split at ha
      · split at ha
        · cases ha
        · rename_i a rest
          cases hc : a.check with
          | some e =>
            simp only [hc] at ha; cases ha
            refine ⟨by rw [← hd s.mode]; unfold gilDrop gilAcquire; split <;> split <;> (try split) <;> simp_all, ?_⟩
            intro e' he; cases he; exact ⟨a, by simp, hc⟩
          | none =>
            simp only [hc] at ha; cases ha
            refine ⟨by rw [← hd s.mode]; unfold gilAcquire; split <;> simp_all, ?_⟩
            intro e' he; cases he
      · obtain ⟨h1, h2⟩ := pollLoop_main_err atts 0 false _ r' t' ha
        exact ⟨h1.trans (hd s.mode), h2⟩
    split at h
    · cases h
    · rename_i nr t' ha; cases h; exact ⟨(key _ _ ha).1, by intro e he; cases he⟩
    · rename_i e0 t' ha; cases h; exact ⟨(key _ _ ha).1, (key _ _ ha).2⟩

theorem reauthorize_ne_unregistered (f : Facts) (c : Option (Bool × Bool)) :
    reauthorize f c ≠ some .graphUnregistered := by
  unfold reauthorize; split <;> (try split) <;> (try split) <;> simp

/-- **A refused upgrade re-checks** (#3816): the session is a reader again, so calling
`upgrade_to_write` again runs every check again and reports the same refusal while it
stands. -/
theorem upgrade_refused_rechecks (s s' : S) (i : Int) (c : Option (Bool × Bool)) (g : Bool)
    (ws : List World) (f : Facts) (h : upgrade s i (⟨false, c, g⟩ :: ws) f = some (some .graphUnregistered, s')) :
    (upgrade s' i (⟨false, c, g⟩ :: ws) f).map (·.1) = some (some .graphUnregistered) := by
  have he : escalate s i ((⟨false, c, g⟩ :: ws).map (World.att f s.th.main)) = some (.error .graphUnregistered, s') := by
    unfold upgrade at h; split at h
    · simp at h
    · simp at h
    · rename_i e _ hs; simp at h; obtain ⟨rfl, rfl⟩ := h; exact hs
  have hr := (escalate_refused_reader s s' i _ _ he).1
  obtain ⟨hmain, herr⟩ := escalate_main_err s s' i _ _ he
  have hm : s.th.main = false := by
    cases hm : s.th.main
    · rfl
    · obtain ⟨a, ha, hc⟩ := herr _ rfl
      simp only [List.map_cons, List.mem_cons, List.mem_map] at ha
      rcases ha with rfl | ⟨w, -, rfl⟩
      · simp [World.att, authorize, hm] at hc; exact absurd hc (reauthorize_ne_unregistered f c)
      · simp [World.att, authorize, hm] at hc; exact absurd hc (reauthorize_ne_unregistered f w.ctx)
  have hm' : s'.th.main = false := hmain.trans hm
  by_cases hi : i ≤ 0
  · by_cases hh : holdsGil (dropMode s'.mode s'.th) = true <;>
      simp_all [upgrade, escalate, dropMode, acquireWrite, World.att, authorize, holdsGil,
        gilAcquire]
  · by_cases hh : holdsGil (dropMode s'.mode s'.th) = true <;>
      simp_all [upgrade, escalate, dropMode, acquireWrite, pollLoop, World.att, authorize, holdsGil,
        gilAcquire, ite_eq_right hi]

/-! ## Readers and the writer gate (#3816, `read_past_gate`) -/

-- RUST src/query_session.rs `may_wait_at_gate` [PROVEN] QuerySession.mayWaitAtGate (pool worker without the GIL): gate_waiter_holds_nothing
/-- `may_wait_at_gate`: a pool worker that does not hold the GIL. -/
def mayWaitAtGate (pool : Bool) (t : Th) : Bool := pool && !holdsGil t

-- RUST src/query_session.rs `read_past_gate` [PROVEN] QuerySession.readPastGate: readPastGate_ends_reading, beginWith_open, beginWith_nowait
-- RUST src/query_session.rs `WriterGate::is_closed` [AXIOMATISED] parking_lot Mutex<bool> read; QuerySession.readPastGate input (the gate states it sees)
/-- `read_past_gate`: take the read lock; if the gate is closed (the list: what each try
sees) and this thread may wait, let the lock go and wait at the gate holding nothing. `none`:
still waiting. -/
def readPastGate (mayWait : Bool) : List Bool → Th → Option Th
  | [], _ => none
  | closed :: rest, t =>
    let t1 := { t with log := t.log ++ [.readLock] }
    if !closed || !mayWait then some t1
    else readPastGate mayWait rest { t1 with log := t1.log ++ [.readUnlock, .gateWait] }

-- RUST src/query_session.rs `QuerySession::begin_with` [PROVEN] QuerySession.beginWith/readPastGate (#3816: past the WriterGate first; facts parameter): beginWith_open, beginWith_nowait, readPastGate_ends_reading, upgrade_unregistered, reauth_replay
/-- `begin_with`: `begin` once the reader is past the gate. -/
def beginWith (mayWait : Bool) (gate : List Bool) (t : Th) : Option S :=
  (readPastGate mayWait gate t).map fun t => ⟨some .reader, t⟩

/-- An open gate, or a thread that may not wait, costs nothing: `begin`. -/
theorem beginWith_open (m : Bool) (rest : List Bool) (t : Th) : beginWith m (false :: rest) t = some (begin t) := by
  simp [beginWith, readPastGate, begin]
theorem beginWith_nowait (g : Bool) (rest : List Bool) (t : Th) : beginWith false (g :: rest) t = some (begin t) := by
  simp [beginWith, readPastGate, begin]

/-- A reader that waits at the gate does not hold the GIL, which the gate's writer needs
for every slice. -/
theorem gate_waiter_holds_nothing (pool : Bool) (t : Th) (h : mayWaitAtGate pool t = true) :
    t.main = false ∧ t.ctx = false := by
  simp [mayWaitAtGate, holdsGil] at h; exact ⟨h.2.1, h.2.2⟩

/-- Past the gate, the reader holds the read lock (the last event), and the wait changed
neither its GIL state nor its thread. -/
theorem readPastGate_ends_reading : ∀ (m : Bool) (g : List Bool) (t t' : Th),
    readPastGate m g t = some t' → t'.log.getLast? = some .readLock ∧ t'.ctx = t.ctx ∧ t'.main = t.main
  | _, [], _, _, h => by simp [readPastGate] at h
  | m, c :: rest, t, t', h => by
    simp only [readPastGate] at h
    split at h
    · simp at h; subst h; simp
    · have := readPastGate_ends_reading m rest _ t' h; simpa using this

/-- Precedence: replica pause, then not-a-master. -/
theorem reauth_paused (o ro : Bool) : reauthorize ⟨true, o⟩ (some (true, ro)) = some .replicaTrafficPaused := by
  simp [reauthorize]
theorem reauth_replica (ro : Bool) (h : ro = true) :
    reauthorize ⟨false, true⟩ (some (true, ro)) = some .notAMaster := by
  simp [reauthorize, h]
/-- Replayed writes (`originated_here = false`, e.g. `GRAPH.EFFECT` on a replica) pass. -/
theorem reauth_replay : reauthorize ⟨false, false⟩ (some (true, true)) = none := rfl
theorem reauth_main (f : Facts) : reauthorize f none = none := rfl

/-- `Drop` releases whatever is held. -/
theorem release_none (s : S) : (release s).mode = none := rfl
theorem withGraph_released (s : S) : withGraph (release s) = none := rfl

-- RUST src/query_session.rs `QuerySession::graph_arc` [PROVEN] QuerySession.graphArc: graphArc_id
/-- `graph_arc`: the session's graph handle, unchanged. -/
def graphArc (g : Nat) : Nat := g
theorem graphArc_id (g : Nat) : graphArc g = g := rfl

/-! ## The session's write version (#3657, `34a708cfa`)

`MvccGraph` enters as its committed `ver`sion only; `fork()` is the version `ver + 1`
(`new_version`) and `is_stale` is `ver + 1 != fork.version`. There is no slot to claim or
release: an uncommitted version is dropped with the runtime. -/

/-- `enum Version`. `unchecked` holds the fork's `version`. -/
inductive Version | none | unchecked (fv : Nat) | current | stale
  deriving DecidableEq, Repr

structure SS where
  writer : Bool          -- `is_writer`: `Mode::Writer`
  version : Version
  ver : Nat              -- published `Graph::version`
  deriving DecidableEq, Repr

-- RUST src/query_session.rs `QuerySession::write_version` [PROVEN] QuerySession.writeVersion: writeVersion_takes_nothing (infallible; reader Unchecked(ver+1), writer Current; #3657)
/-- `write_version`: always a fork (`MvccGraph::fork`, version `ver + 1`); in writer
mode it is `Current` from the start, in reader mode `Unchecked`. Infallible. -/
def writeVersion (s : SS) : SS :=
  { s with version := if s.writer then .current else .unchecked (s.ver + 1) }

-- RUST src/query_session.rs `QuerySession::is_stale` [PROVEN] QuerySession.isStale: stale_sticky
def isStale (s : SS) : Bool := s.version == .stale
-- RUST src/query_session.rs `QuerySession::version_is_current` [PROVEN] QuerySession.versionIsCurrent: writeVersion_takes_nothing, current_kept (abandonSteps resyncs iff current: GraphCore.failed_no_commit)
/-- `version_is_current`. -/
def versionIsCurrent (s : SS) : Bool := s.version == .current

-- RUST src/query_session.rs `QuerySession::check_fork` [PROVEN] QuerySession.checkFork: checkFork_spec, checkFork_noop, current_kept, stale_sticky, upgrade_stale; #3567 rebase_onto_indexer_batches (index progress only; native_index Rebase.V.rebased_keeps_data), unconditional since the `index-falkordb` gate was removed (#3751); since #3683 the rebase returns () so checkFork covers the whole function
/-- `check_fork`: only an `Unchecked` fork is looked at (`Current`/`Stale`/`None` return at once);
`MvccGraph::is_stale` (`mvcc_graph.rs`) is `ver + 1 ≠ fork.version`. Stale ⇒ `Version::Stale` and
`Err(Stale)`. Since #3567 an unchecked fork that is current is also rebased onto the indexer batches
published since (`rebase_onto_indexer_batches`, `mvcc_graph.rs`): index progress only, no data change
(native_index `Rebase.lean`: `V.rebased_keeps_data`). Since #3683 (08616ec29) that rebase returns `()`:
it has no `Err(Stale)` arm any more, and the fork is passed in by `&mut` (`upgrade_to_write(fork)`), so
the one assumption this model used to make (a rebase refusal never happens for an escalating writer's
fork) is gone: `checkFork` is the whole function. -/
def checkFork (s : SS) : Except Unit SS :=
  match s.version with
  | .unchecked fv =>
    if s.ver + 1 ≠ fv then .error () else .ok { s with version := .current }
  | _ => .ok s

/-- The state `check_fork` leaves on `Stale`: the fork dropped, `Version::Stale`. -/
def checkForkStale (s : SS) : SS := { s with version := .stale }

/-- `upgrade_to_write` since #3657: escalate; then registry and role checks; then
`check_fork`, under the write lock. `inr` is `WriteAbort::Stale`. -/
def upgradeS (s : SS) (registered : Bool) (auth : Option WriteAbort) : Option WriteAbort ⊕ Unit :=
  if s.writer then .inl none
  else if !registered then .inl (some .graphUnregistered)
  else match auth with
    | some a => .inl (some a)
    | none => match checkFork { s with writer := true } with
      | .ok _ => .inl none
      | .error _ => .inr ()

/-- `upgradeS` together with the state the session is left in: on `Stale` the version is
`Version::Stale` (`check_fork` sets it before returning `Err(Stale)`), which the retry loop reads
through `is_stale`; on success it is what `check_fork` left. -/
def upgradeSt (s : SS) (registered : Bool) (auth : Option WriteAbort) :
    (Option WriteAbort ⊕ Unit) × SS :=
  if s.writer then (.inl none, s)
  else if !registered then (.inl (some .graphUnregistered), s)
  else match auth with
    | some a => (.inl (some a), s)
    | none => match checkFork { s with writer := true } with
      | .ok t => (.inl none, t)
      | .error _ => (.inr (), checkForkStale { s with writer := true })

theorem upgradeSt_fst (s : SS) (registered : Bool) (auth : Option WriteAbort) :
    (upgradeSt s registered auth).1 = upgradeS s registered auth := by
  unfold upgradeSt upgradeS
  split
  · rfl
  · split
    · rfl
    · cases auth with
      | some a => rfl
      | none => cases checkFork { s with writer := true } <;> rfl

/-- **A stale refusal leaves the retry-visible state**: when `upgrade_to_write` reports `Stale`, the
session is `Version::Stale`, so `is_stale` is true and the retry loop reruns the write. -/
theorem upgradeSt_stale_visible (s : SS) (registered : Bool) (auth : Option WriteAbort) (e : Unit)
    (h : (upgradeSt s registered auth).1 = .inr e) :
    isStale (upgradeSt s registered auth).2 = true := by
  by_cases hw : s.writer = true
  · simp [upgradeSt, hw] at h
  · by_cases hr : registered = false
    · simp [upgradeSt, hw, hr] at h
    · cases auth with
      | some a => simp [upgradeSt, hw, hr] at h
      | none =>
        cases hc : checkFork { s with writer := true } with
        | ok t => simp [upgradeSt, hw, hr, hc] at h
        | error u => simp [upgradeSt, hw, hr, hc, isStale, checkForkStale]

-- RUST src/query_session.rs `QuerySession::is_writer` [PROVEN] QuerySession.SS.writer: writeVersion_takes_nothing
/-- A write version takes nothing, in either mode: an inline writer is never refused because a
queued write is matching (#3093, #3290), and no version needs releasing (#3657). A
writer's is `Current` at once. -/
theorem writeVersion_takes_nothing (s : SS) :
    (writeVersion s).ver = s.ver ∧ (writeVersion s).writer = s.writer ∧
    (s.writer = true → versionIsCurrent (writeVersion s) = true) ∧
    (s.writer = false → (writeVersion s).version = .unchecked (s.ver + 1)) := by
  cases h : s.writer <;> simp [writeVersion, versionIsCurrent, h]

/-- **A check succeeds only on a fork of the current version**: then the version is
`Current` and extends the published one. If anything committed since the fork, it is
`Stale`. -/
theorem checkFork_spec (s : SS) (fv : Nat) (hf : s.version = .unchecked fv) :
    (fv = s.ver + 1 → checkFork s = .ok { s with version := .current }) ∧
    (fv ≠ s.ver + 1 → checkFork s = .error ()) := by
  constructor
  · intro e; subst e; simp [checkFork, hf]
  · intro e; simp [checkFork, hf]; intro h; exact absurd h.symm e

/-- A session that is not `Unchecked` is unchanged by the check (a writer from `begin_writer`
is `Current` already; `attempt_settle` forks under the write lock itself). -/
theorem checkFork_noop (s : SS) (h : ∀ fv, s.version ≠ .unchecked fv) : checkFork s = .ok s := by
  unfold checkFork; split
  · rename_i fv hfv; exact absurd hfv (h fv)
  · rfl

/-- `Stale` is sticky: no step but a new `write_version` leaves it, so `is_stale` still
reports it to the retry loop. -/
theorem stale_sticky (s : SS) (h : s.version = .stale) : isStale (checkForkStale s) = true ∧ checkFork s = .ok s := by
  simp [checkForkStale, isStale, checkFork, h]

/-- **`Current` is never refused as stale**: a writer session is `Current` from its fork, and
`check_fork` keeps it so, so `commit` (which refuses only a stale fork) cannot refuse it —
`commit_and_replicate`'s `unreachable!`. -/
theorem current_kept (s : SS) (h : versionIsCurrent s = true) : checkFork s = .ok s := by
  have : s.version = .current := by simpa [versionIsCurrent] using h
  simp [checkFork, this]

/-- **A writer is never stale** (#3559): a session begun as a writer (`begin_writer_checked`) has a
`Current` version from its fork, and `upgrade_to_write` passes it without a check, so `is_stale`
stays false and the retry loop cannot rerun it. -/
theorem writer_never_stale (s : SS) (hw : s.writer = true) (r : Bool) (a : Option WriteAbort) :
    (upgradeSt (writeVersion s) r a).1 = .inl none ∧
    isStale (upgradeSt (writeVersion s) r a).2 = false := by
  simp [upgradeSt, writeVersion, hw, isStale]

/-- `upgrade_to_write` reports `Stale` exactly from the check. -/
theorem upgrade_stale (s : SS) (fv : Nat) (hw : s.writer = false) (hf : s.version = .unchecked fv)
    (hv : fv ≠ s.ver + 1) :
    upgradeS s true none = .inr () := by
  have := (checkFork_spec { s with writer := true } fv hf).2 hv
  simp [upgradeS, hw, this]

/-- `From<CommitError> for WriteAbort`. -/
inductive CommitError | stale | invalid (msg : String)
  deriving DecidableEq, Repr

-- RUST src/query_session.rs `<WriteAbort as From<CommitError>>::from` [PROVEN] QuerySession.WriteAbort.ofCommit: ofCommit_stale, ofCommit_invalid, ofCommit_ne (Stale ↦ retry, Invalid ↦ permanent)
def WriteAbort.ofCommit : CommitError → WriteAbort
  | .stale => .stale
  | .invalid m => .invalid m

theorem ofCommit_stale : WriteAbort.ofCommit .stale = .stale := rfl
theorem ofCommit_invalid (m : String) : WriteAbort.ofCommit (.invalid m) = .invalid m := rfl
/-- The two refusals map to different aborts, which the retry loops tell apart. -/
theorem ofCommit_ne (m : String) : WriteAbort.ofCommit .stale ≠ WriteAbort.ofCommit (.invalid m) := by
  simp [WriteAbort.ofCommit]

/-! ## Concurrent writers (#4133)

`try_query_write` calls `allow_concurrent_write` for a write off the GIL, or on the main thread
(#4133), that creates or drops no index (`allow`, `allowQueryWrite`). `upgrade_to_write(fork, shared)` with `shared = false` (a `Commit` with no
RediSearch document to publish, `Runtime::upgrade_to_commit`) first tries
`become_concurrent_writer`: a reader allowed to, whose graph has no Fulltext or Vector index
(`noRS`, `!fork.has_redisearch_indexes()`; `false` with no fork), becomes a concurrent writer
keeping its read lock and taking nothing else. Otherwise, and always with `shared`, the
escalation above runs unchanged. -/

/-- Who calls `allow_concurrent_write` (#4133): `try_query_write` for a write with no index DDL
on the main thread (MULTI, Lua, AOF replay: it holds the GIL for the whole command, so nothing
publishes before it) or on a thread that does not hold the GIL; `record_mut` for a write with no
index DDL on the main thread only. -/
def allowQueryWrite (main holdsGil ddl : Bool) : Bool := (main || !holdsGil) && !ddl
def allowRecord (isWrite main ddl : Bool) : Bool := isWrite && main && !ddl

/-- Index DDL is never allowed to run beside the readers. -/
theorem allow_no_ddl (m g w : Bool) : allowQueryWrite m g true = false ∧ allowRecord w m true = false := by
  cases m <;> cases g <;> cases w <;> decide

/-- A thread other than the main one that holds the GIL (inside `hold_gil`) is never allowed: it
could not let the GIL go to run beside the readers. -/
theorem allowQueryWrite_gil_worker (d : Bool) : allowQueryWrite false true d = false := by
  cases d <;> rfl

/-- On the main thread a DDL-free write is allowed (#4133). -/
theorem allowQueryWrite_main (g : Bool) : allowQueryWrite true g false = true := by cases g <;> rfl

/-- `GRAPH.RECORD` off the main thread keeps the write lock: it runs once and could not rerun a
stale publish. -/
theorem allowRecord_worker (w d : Bool) : allowRecord w false d = false := by cases w <;> rfl

-- RUST src/query_session.rs `QuerySession::become_concurrent_writer` [PROVEN] QuerySession.becomeConcurrent (#4133): becomeConcurrent_spec (no lock taken; only an allowed reader on a graph with no RediSearch index, or a concurrent writer), becomeConcurrent_not_allowed, becomeConcurrent_rs
/-- `become_concurrent_writer`: `some s'` = `true` with the new state. -/
def becomeConcurrent (allow noRS : Bool) (s : S) : Option S :=
  match s.mode with
  | some .concWriter => some s
  | some .reader => if allow && noRS then some ⟨some .concWriter, s.th⟩ else none
  | _ => none

/-- `upgrade_to_write(fork, shared)` up to `check_fork`. -/
def upgradeC (shared allow noRS : Bool) (s : S) (i : Int) (ws : List World) (f : Facts) :
    Option (Option WriteAbort × S) :=
  if !shared then
    match becomeConcurrent allow noRS s with
    | some s' => some (none, s')
    | none => upgrade s i ws f
  else upgrade s i ws f

-- RUST src/query_session.rs `QuerySession::is_concurrent_writer` [PROVEN] QuerySession.isConcurrentWriter (#4133): upgradeC_concurrent
/-- `is_concurrent_writer`. -/
def isConcurrentWriter (s : S) : Bool := s.mode == some .concWriter

/-- With `shared` (every caller but `upgrade_to_commit`, and that one when it has RediSearch
documents) the escalation is exactly the old one. -/
theorem upgradeC_shared (a n : Bool) (s : S) (i : Int) (ws : List World) (f : Facts) :
    upgradeC true a n s i ws f = upgrade s i ws f := rfl

-- RUST src/query_session.rs `QuerySession::allow_concurrent_write` [PROVEN] QuerySession.becomeConcurrent's `allow` (#4133): becomeConcurrent_not_allowed
/-- A session not allowed to (`allow_concurrent_write` not called: on the GIL, or index DDL)
never becomes a concurrent writer from a reader. -/
theorem becomeConcurrent_not_allowed (n : Bool) (s : S) (h : s.mode ≠ some .concWriter) :
    becomeConcurrent false n s = none := by
  unfold becomeConcurrent; split <;> simp_all

/-- Nor on a graph with a Fulltext or Vector index. -/
theorem becomeConcurrent_rs (a : Bool) (s : S) (h : s.mode ≠ some .concWriter) :
    becomeConcurrent a false s = none := by
  unfold becomeConcurrent; split <;> simp_all

/-- Becoming a concurrent writer takes no lock and no GIL (the log is untouched); only a
reader allowed to on a graph with no RediSearch index, or a concurrent writer, does. -/
theorem becomeConcurrent_spec (a n : Bool) (s s' : S) (h : becomeConcurrent a n s = some s') :
    s'.th = s.th ∧ s'.mode = some .concWriter ∧
      (s.mode = some .concWriter ∨ (s.mode = some .reader ∧ a = true ∧ n = true)) := by
  unfold becomeConcurrent at h
  split at h
  · rename_i hm; cases h; exact ⟨rfl, hm, .inl hm⟩
  · rename_i hm; split at h
    · rename_i hc; cases h; simp at hc; exact ⟨rfl, rfl, .inr ⟨hm, hc⟩⟩
    · cases h
  · cases h

/-- A concurrent-writer upgrade succeeds holding the read lock only. -/
theorem upgradeC_concurrent (a n : Bool) (s s' : S) (i : Int) (ws : List World) (f : Facts)
    (h : becomeConcurrent a n s = some s') :
    upgradeC false a n s i ws f = some (none, s') ∧ s'.th = s.th ∧ isConcurrentWriter s' = true := by
  have := becomeConcurrent_spec a n s s' h
  refine ⟨by simp [upgradeC, h], this.1, by simp [isConcurrentWriter, this.2.1]⟩

/-- Declined, it is the old escalation. -/
theorem upgradeC_declined (a n : Bool) (s : S) (i : Int) (ws : List World) (f : Facts)
    (h : becomeConcurrent a n s = none) : upgradeC false a n s i ws f = upgrade s i ws f := by
  simp [upgradeC, h]

/-- Idempotent: a concurrent writer asked again stays one, taking nothing. -/
theorem upgradeC_concurrent_twice (a n : Bool) (t : Th) (i : Int) (ws : List World) (f : Facts) :
    upgradeC false a n ⟨some .concWriter, t⟩ i ws f = some (none, ⟨some .concWriter, t⟩) := by
  simp [upgradeC, becomeConcurrent]

/-- A concurrent writer may read the graph (`with_graph`) but not mutate it
(`with_graph_mut` is `None`): it changes only its own version. -/
theorem concWriter_graph (t : Th) :
    withGraph ⟨some .concWriter, t⟩ = some () ∧ withGraphMut ⟨some .concWriter, t⟩ = false :=
  ⟨rfl, rfl⟩

/-- A concurrent writer that must escalate after all (a later `shared` upgrade) does so like a
reader: the read lock goes first, then the GIL, then the write lock. -/
theorem escalate_concWriter_order (t : Th) (hm : t.main = false) (hc : t.ctx = false) (i : Int)
    (rest : List Att) :
    (escalate ⟨some .concWriter, t⟩ i (⟨none, true⟩ :: rest)).map (·.2.th.log) =
      some (t.log ++ [.readUnlock, .gilLock, .writeLock]) := by
  by_cases hi : i ≤ 0 <;>
    simp [escalate, dropMode, acquireWrite, pollLoop, gilAcquire, holdsGil, openGate, hm, hc, hi]

-- RUST src/query_session.rs `QuerySession::publish_concurrent` [PROVEN] QuerySession.publishConcurrent (#4133): publishConcurrent_order (read lock dropped before the GIL, back under it, ends a reader without the GIL), publishConcurrent_refused, publishConcurrent_rs (a Fulltext/Vector index at publish: NeedsWriteLock, publish not run), publishConcurrent_ok, publishConcurrent_panics; SearchConcurrency Locks.concurrent_writer_ordered
/-- `publish_concurrent`: take the concurrent writer's read guard and drop it, take the GIL,
take the read lock back, run `authorize_write`; if it passes, refuse the write as
`NeedsWriteLock` when the graph has a Fulltext or Vector index now (`rs`,
`guard.graph.read().has_redisearch_indexes()`), else run `publish` (the stale check, commit,
WATCH and replication: `GraphCore.commitStepsC`); give the GIL back, and stay a reader holding
the read lock whatever the result. `none`: the panic on a session that is not a concurrent
writer. -/
def publishConcurrent {R : Type} (registered : Bool) (ctx : Option (Bool × Bool)) (f : Facts)
    (rs : Bool) (publish : Except WriteAbort R) (s : S) : Option (Except WriteAbort R × S) :=
  match s.mode with
  | some .concWriter =>
    let t0 := { s.th with log := s.th.log ++ [.readUnlock] }
    let (nr, t1) := gilAcquire t0
    let t2 := { t1 with log := t1.log ++ [.readLock] }
    let r : Except WriteAbort R :=
      match authorize s.th.main registered ctx f with
      | some e => .error e
      | none => if rs then .error .needsWriteLock else publish
    some (r, ⟨some .reader, gilDrop nr t2⟩)
  | _ => none

/-- **The publish takes the GIL holding no graph lock** (#726 order), takes the read lock back
under it, and leaves holding the read lock but not the GIL. -/
theorem publishConcurrent_order {R : Type} (reg : Bool) (c : Option (Bool × Bool)) (f : Facts)
    (rs : Bool) (p : Except WriteAbort R) (t : Th) (hm : t.main = false) (hc : t.ctx = false) :
    (publishConcurrent reg c f rs p ⟨some .concWriter, t⟩).map (fun r => (r.2.mode, r.2.th.ctx, r.2.th.log)) =
      some (some .reader, false, t.log ++ [.readUnlock, .gilLock, .readLock, .gilUnlock]) := by
  simp [publishConcurrent, gilAcquire, holdsGil, gilDrop, hm, hc]

/-- A refused authorization (graph deleted, replica paused, demoted) publishes nothing. -/
theorem publishConcurrent_refused {R : Type} (reg : Bool) (c : Option (Bool × Bool)) (f : Facts)
    (rs : Bool) (p : Except WriteAbort R) (t : Th) (e : WriteAbort) (h : authorize t.main reg c f = some e) :
    (publishConcurrent reg c f rs p ⟨some .concWriter, t⟩).map (·.1) = some (.error e) := by
  simp [publishConcurrent, h]

/-- **A Fulltext or Vector index at the publish refuses it** (#4133, moved here from
`commit_concurrent`): authorized, the write is refused as `NeedsWriteLock` before `publish` runs
(nothing committed or replicated), whatever `publish` would have done. -/
theorem publishConcurrent_rs {R : Type} (reg : Bool) (c : Option (Bool × Bool)) (f : Facts)
    (p : Except WriteAbort R) (t : Th) (h : authorize t.main reg c f = none) :
    (publishConcurrent reg c f true p ⟨some .concWriter, t⟩).map (·.1) = some (.error .needsWriteLock) := by
  simp [publishConcurrent, h]

/-- Authorized on a graph with no Fulltext or Vector index, the result is `publish`'s. -/
theorem publishConcurrent_ok {R : Type} (reg : Bool) (c : Option (Bool × Bool)) (f : Facts)
    (p : Except WriteAbort R) (t : Th) (h : authorize t.main reg c f = none) :
    (publishConcurrent reg c f false p ⟨some .concWriter, t⟩).map (·.1) = some p := by
  simp [publishConcurrent, h]

/-- Only a concurrent writer publishes this way; anything else panics. -/
theorem publishConcurrent_panics {R : Type} (reg : Bool) (c : Option (Bool × Bool)) (f : Facts)
    (rs : Bool) (p : Except WriteAbort R) (s : S) (h : s.mode ≠ some .concWriter) :
    publishConcurrent reg c f rs p s = none := by
  unfold publishConcurrent; split <;> simp_all

end RedisLayer.QuerySession
