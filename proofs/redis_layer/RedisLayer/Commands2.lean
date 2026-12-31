import RedisLayer.Commands
import RedisLayer.ModuleInit
import RedisLayer.Telemetry
import RedisLayer.GraphCore
import RedisLayer.QuerySession
/-!
# Constraint, record, copy, bulk and config-get handlers (`src/commands/*.rs`, `origin/main`)
-/
namespace RedisLayer.Commands

/-! ## GRAPH.CONSTRAINT -/

def isAlpha (c : Char) : Bool := ('a' ≤ c && c ≤ 'z') || ('A' ≤ c && c ≤ 'Z')
def isDigit (c : Char) : Bool := '0' ≤ c && c ≤ '9'

-- RUST src/commands/constraint.rs `is_valid_identifier` [PROVEN] Commands.validIdent: validIdent_nonempty, validIdent_no_digit_start
/-- `is_valid_identifier`: `[A-Za-z_][A-Za-z0-9_]*`. -/
def validIdent : List Char → Bool
  | [] => false
  | c :: cs => (isAlpha c || c == '_') && cs.all fun d => isAlpha d || isDigit d || d == '_'

theorem validIdent_nonempty (s : List Char) (h : validIdent s) : s ≠ [] := by
  intro e; subst e; simp [validIdent] at h
theorem validIdent_no_digit_start (c : Char) (cs : List Char) (h : isDigit c) (h2 : ¬ isAlpha c) (h3 : c ≠ '_') :
    validIdent (c :: cs) = false := by
  simp [validIdent, h2, h3]

inductive CT | unique | mandatory
  deriving DecidableEq, Repr
inductive ET | node | rel
  deriving DecidableEq, Repr

structure ConsReq where
  create : Bool
  ct : CT
  et : ET
  label : String
  props : List String
  deriving DecidableEq, Repr

/-- Redis `string2ll` (`util.c`), behind `RedisString::parse_integer` (`RedisModule_StringToLongLong`)
since #3053 (`fe619ac5f`): canonical decimal only — `"0"`, or an optional `-` then a digit
`1-9` then digits, within `i64`. No `+`, no leading zero, no `-0`, no blanks. This is the
documented C behaviour, stated as the spec of that FFI call. -/
def digitsVal (ds : List Char) : Option Nat :=
  ds.foldl (fun acc c => acc.bind fun n => if isDigit c then some (10 * n + (c.toNat - '0'.toNat)) else none) (some 0)

def string2ll (s : String) : Option Int :=
  match s.toList with
  | ['0'] => some 0
  | '-' :: d :: ds =>
    if '1' ≤ d && d ≤ '9' then (digitsVal (d :: ds)).bind fun n =>
      if n ≤ 2 ^ 63 then some (-(n : Int)) else none
    else none
  | d :: ds =>
    if '1' ≤ d && d ≤ '9' then (digitsVal (d :: ds)).bind fun n =>
      if n < 2 ^ 63 then some (n : Int) else none
    else none
  | [] => none

#guard string2ll "1" = some 1
#guard string2ll "255" = some 255
#guard string2ll "0" = some 0
#guard string2ll "-3" = some (-3)
#guard string2ll "+1" = none
#guard string2ll "01" = none
#guard string2ll "-0" = none
#guard string2ll " 1" = none
#guard string2ll "9223372036854775807" = some 9223372036854775807
#guard string2ll "9223372036854775808" = none

-- RUST src/commands/constraint.rs `graph_constraint` [PROVEN] Commands.consArgs/string2ll: consArgs_ok, cons_label_refused, cons_edge_refused, cons_count_noncanonical, cons_node_ok (#3053); pool path Commands.consWorker: consWorker_announce, consWorker_signal, consWorker_key_gone (#3819); registration = GraphCore.register on the selected db (#3424)
/-- The parser, from the token after the command name; `parse` is `parse_integer`
(`string2ll`, above) since #3053 — it was `str::parse::<i64>`, which takes `+1` and `01`. -/
def consArgs (parse : String → Option Int) : List String → Except String ConsReq
  | op :: _key :: ctS :: etS :: lbl :: kw :: cnt :: rest =>
    let op := up op
    if op ≠ "CREATE" ∧ op ≠ "DROP" then .error "Invalid constraint operation" else
    let ct := if up ctS = "UNIQUE" then some CT.unique else if up ctS = "MANDATORY" then some .mandatory else none
    match ct with
    | none => .error "Invalid constraint type"
    | some ct =>
    let et := if up etS = "NODE" then some ET.node
      else if up etS = "RELATIONSHIP" then some .rel else none
    match et with
    | none => .error "Invalid constraint entity type"
    | some et =>
    if !validIdent lbl.toList then .error ("Label name " ++ lbl ++ " is invalid") else
    if up kw ≠ "PROPERTIES" then .error "Expected PROPERTIES keyword" else
    match parse cnt with
    | none => .error "Number of properties must be an integer between 1 and 255"
    | some n =>
      if n < 1 ∨ n > 255 then .error "Number of properties must be an integer between 1 and 255"
      else if rest.length < n.toNat then .error "wrong arity"
      else if rest.length > n.toNat then .error "Unexpected extra arguments"
      else if rest.any (fun p => !validIdent p.toList) then .error "Property name is invalid"
      else if !rest.Nodup then .error "Properties cannot contain duplicates"
      else .ok ⟨op = "CREATE", ct, et, lbl, rest⟩
  | _ => .error "wrong arity"

/-- Every accepted request has 1..255 distinct, valid property names. -/
theorem consArgs_ok (parse : String → Option Int) (args : List String) (r : ConsReq)
    (h : consArgs parse args = .ok r) :
    1 ≤ r.props.length ∧ r.props.length ≤ 255 ∧ r.props.Nodup ∧ validIdent r.label.toList := by
  unfold consArgs at h
  split at h
  · rename_i op k ctS etS lbl kw cnt rest
    simp only at h
    split at h; · simp at h
    split at h; · simp at h
    rename_i ct _
    split at h; · simp at h
    rename_i et _
    split at h; · simp at h
    rename_i hv
    split at h; · simp at h
    split at h; · simp at h
    rename_i n _
    split at h; · simp at h
    rename_i hn
    split at h; · simp at h
    split at h; · simp at h
    split at h; · simp at h
    split at h; · simp at h
    rename_i hnd
    cases h
    simp at hv hnd ⊢
    refine ⟨by omega, by omega, hnd, hv⟩
  · simp at h

/-- **#3053**: `LABEL`/`EDGE` are no longer entity types (as in C). Historical: at
2c874022a `cons_label_alias` proved `LABEL` accepted as `NODE`. -/
theorem cons_label_refused :
    consArgs string2ll ["CREATE", "g", "UNIQUE", "LABEL", "L", "PROPERTIES", "1", "p"]
      = .error "Invalid constraint entity type" := by decide
theorem cons_edge_refused :
    consArgs string2ll ["CREATE", "g", "UNIQUE", "EDGE", "R", "PROPERTIES", "1", "p"]
      = .error "Invalid constraint entity type" := by decide

/-- **#3053**: the count is `string2ll`-canonical: `+1` and `01` are refused (C too). -/
theorem cons_count_noncanonical :
    consArgs string2ll ["CREATE", "g", "UNIQUE", "NODE", "L", "PROPERTIES", "+1", "p"]
      = .error "Number of properties must be an integer between 1 and 255" ∧
    consArgs string2ll ["CREATE", "g", "UNIQUE", "NODE", "L", "PROPERTIES", "01", "p"]
      = .error "Number of properties must be an integer between 1 and 255" := by decide

theorem cons_node_ok :
    consArgs string2ll ["create", "g", "unique", "node", "L", "properties", "1", "p"]
      = .ok ⟨true, .unique, .node, "L", ["p"]⟩ := by decide

-- RUST src/commands/constraint.rs `register_constraint_schema` [PROVEN] Commands.registerSchema: registerSchema_contains
/-- `register_constraint_schema`: interns the label/type and every property name, so a
constraint's properties are always in the attribute table (`Serial.cons_unknown_prop`
cannot arise from this path). -/
def registerSchema (attrs : List String) (props : List String) : List String :=
  attrs ++ props.filter (· ∉ attrs)

theorem registerSchema_contains (attrs props : List String) : ∀ p ∈ props, p ∈ registerSchema attrs props := by
  intro p hp
  by_cases h : p ∈ attrs
  · exact List.mem_append_left _ h
  · exact List.mem_append_right _ (List.mem_filter.2 ⟨hp, by simpa using h⟩)

-- RUST src/commands/constraint.rs `find_status` [PROVEN] Commands.findStatus: findStatus_none
/-- `find_status`: the status of the first matching constraint. -/
def findStatus {C S} (matches_ : C → Bool) (status : C → S) (cs : List C) : Option S :=
  (cs.find? matches_).map status

theorem findStatus_none {C S} (m : C → Bool) (st : C → S) (cs : List C) (h : ∀ c ∈ cs, m c = false) :
    findStatus m st cs = none := by
  unfold findStatus
  rw [List.find?_eq_none.2 (fun c hc => by simp [h c hc])]; rfl

/-! ### Settling (`settle_constraint` / `attempt_settle`) -/

/-- `WriteAbort` as the settle loop sees it (`WriteSlotBusy` is gone since #3657); `invalid` is
`WriteAbort::Invalid` (#2846) and `stale` is `WriteAbort::Stale`: the two refusals of
`MvccGraph::commit`, passed on by `?` through `From<CommitError>`. `needsWriteLock` (#4133) is
`WriteAbort::NeedsWriteLock`, a concurrent writer's refusal: `attempt_settle` holds the write
lock and never meets it, but `settle_constraint` retries it like `stale`. -/
inductive Abort | paused | unregistered | notMaster | invalid | stale | needsWriteLock
  deriving DecidableEq, Repr

-- RUST src/commands/constraint.rs `attempt_settle` [PROVEN] Commands.attempt (commit refusal passed on by `?` through From<CommitError>; #3657): attempt_nothing, attempt_ok, attempt_upgrade_fail, attempt_stale, attempt_invalid; Commands.announceTarget (#3424: Option, announced only in the graph's selected db under its registered exact key while it holds the graph, else kept local with a warning; select_db, no restore): announce_in_graph_db, announce_keeps_holding_key, announce_holding_key, announce_replaced_holds, announce_holds, announce_none_iff, announce_selects, announce_refused_stays
/-- `attempt_settle`'s outcome given: nothing pending, the upgrade result, and `commit`'s
refusal if any (constraint.rs, `tg.graph.commit(g_arc)?`). The closure forks under the write
lock, so its version is current: `commit` cannot report `stale` here
(`QuerySession.current_kept`), but the mapping is total. -/
def attempt (nothingPending : Bool) (upgrade : Option Abort) (commit : Option Abort := none) :
    Option Abort :=
  if nothingPending then none
  else match upgrade with
    | some a => some a
    | none => commit

theorem attempt_nothing (u c : Option Abort) : attempt true u c = none := rfl
theorem attempt_ok : attempt false none none = none := rfl
theorem attempt_upgrade_fail (a : Abort) (c : Option Abort) : attempt false (some a) c = some a := rfl
/-- A refused version is reported as `Invalid`, not flattened to a transient (constraint.rs: the comment on the mapping, then the `?`):
the retry loop must not spend its whole budget on a permanent engine fault. -/
theorem attempt_invalid : attempt false none (some .invalid) = some .invalid := rfl
theorem attempt_stale : attempt false none (some .stale) = some .stale := rfl

/-- Where `attempt_settle` announces (#2782): `some (database, key)`, or `none` when the settled
status is kept local (a warning is logged instead of `buf.replicate`). `loc` is
`registered_location(graph)`, `selOk` whether `select_db` into its database succeeded, `holds k`
whether key `k` (in the selected database) holds the graph. Since #3424 the key is the
registered one — the registry is keyed by the exact key bytes, so it names the key the graph is
at — announced only while it holds the graph (since a175f18aa: no effect reaches a key not
holding the graph). The command's own key (`key`) is no longer consulted: the theorems that
mention it assume the registry is current (`hcur`: any key holding the graph is the registered
one — `RENAME`/`MOVE`/`SWAPDB` keep it so, under the GIL `attempt_settle` holds). -/
def announceTarget (loc : Option (Nat × List Char)) (selOk : Bool)
    (holds : List Char → Bool) : Option (Nat × List Char) :=
  match loc with
  | some (db, name) => if selOk && holds name then some (db, name) else none
  | none => none

/-- A graph is only ever announced in its registered database, and only after that database
was selected — never in the detached context's default database 0. -/
theorem announce_in_graph_db (loc : Option (Nat × List Char)) (ok : Bool)
    (holds : List Char → Bool) (t : Nat × List Char)
    (h : announceTarget loc ok holds = some t) :
    ok = true ∧ ∃ name, loc = some (t.1, name) := by
  unfold announceTarget at h
  rcases loc with _ | ⟨db, name⟩
  · cases h
  · cases ok <;> cases hn : holds name <;> simp [hn] at h
    subst h; exact ⟨rfl, name, rfl⟩

/-- **a175f18aa**: whatever key is announced holds the graph. -/
theorem announce_holds (loc : Option (Nat × List Char)) (ok : Bool)
    (holds : List Char → Bool) (t : Nat × List Char)
    (ht : announceTarget loc ok holds = some t) : holds t.2 = true := by
  unfold announceTarget at ht
  rcases loc with _ | ⟨db, name⟩
  · cases ht
  · cases ok <;> cases hn : holds name <;> simp [hn] at ht
    subst ht; exact hn

/-- A key that still holds the graph is never replaced (a lossy name cannot steal it): what is
announced is that key. -/
theorem announce_keeps_holding_key (db : Nat) (name : List Char) (ok : Bool)
    (holds : List Char → Bool) (key : List Char)
    (hcur : ∀ k, holds k = true → k = name) (h : holds key = true) (t : Nat × List Char)
    (ht : announceTarget (some (db, name)) ok holds = some t) : t.2 = key := by
  rw [hcur key h]; exact hcur _ (announce_holds _ ok holds t ht)

/-- A registered graph whose database was selected is announced there under the key that
holds it. -/
theorem announce_holding_key (db : Nat) (name : List Char) (holds : List Char → Bool)
    (key : List Char) (hcur : ∀ k, holds k = true → k = name) (h : holds key = true) :
    announceTarget (some (db, name)) true holds = some (db, key) := by
  have := hcur key h; subst this
  simp [announceTarget, h]

/-- The announced key is replaced only by one that holds the graph. -/
theorem announce_replaced_holds (loc : Option (Nat × List Char)) (ok : Bool)
    (holds : List Char → Bool) (key : List Char) (t : Nat × List Char)
    (ht : announceTarget loc ok holds = some t) (_h : t.2 ≠ key) :
    holds t.2 = true := announce_holds loc ok holds t ht

/-- **a175f18aa**: the settle is kept local exactly when the graph is unregistered, its database
cannot be selected, or neither the command's key nor the registered name holds it. -/
theorem announce_none_iff (loc : Option (Nat × List Char)) (ok : Bool)
    (holds : List Char → Bool) (key : List Char)
    (hcur : ∀ db name, loc = some (db, name) → ∀ k, holds k = true → k = name) :
    announceTarget loc ok holds = none ↔
      loc = none ∨ ok = false ∨
        ∃ db name, loc = some (db, name) ∧ holds key = false ∧ holds name = false := by
  unfold announceTarget
  rcases loc with _ | ⟨db, name⟩
  · simp
  · have hc := hcur db name rfl
    cases ok
    · simp
    · by_cases hn : holds name = true
      · simp [hn]
      · have hk : holds key = false := by
          cases e : holds key
          · rfl
          · exact absurd (hc key e ▸ e) hn
        simp only [Bool.not_eq_true] at hn; simp [hn, hk]; exact ⟨db, name, ⟨rfl, rfl⟩, hn⟩

/-- The attempt leaves its own (detached) context on the graph's database when it could be
selected (no `SelectedDb` guard since #3424), else where it was. -/
def announceDb (orig db : Nat) (ok : Bool) : Nat := (Telemetry.inDb orig db ok ()).2
theorem announce_selects (orig db : Nat) : announceDb orig db true = db := rfl
theorem announce_refused_stays (orig db : Nat) : announceDb orig db false = orig := rfl

-- RUST src/commands/constraint.rs `settle_constraint` [PROVEN] Commands.settle (Stale/paused transient, Invalid permanent; #3657 dropped WriteSlotBusy): settle_bounded, settle_permanent, settle_stale_retries, settle_needsWriteLock_retries (NeedsWriteLock transient like Stale, #4133)
/-- The retry loop on a list of attempt outcomes, with `budget` retries left before the
deadline: returns the number of attempts and whether it settled. -/
def settle : List (Option Abort) → Nat → Nat × Bool
  | [], _ => (0, false)
  | o :: os, budget =>
    match o with
    | none => (1, true)
    | some .paused | some .stale | some .needsWriteLock =>   -- transient (constraint.rs)
      if budget = 0 then (1, false) else let r := settle os (budget - 1); (r.1 + 1, r.2)
    | some _ => (1, false)   -- unregistered, notMaster, invalid (constraint.rs): break

/-- The loop never makes more than `budget + 1` attempts. -/
theorem settle_bounded (os : List (Option Abort)) (b : Nat) : (settle os b).1 ≤ b + 1 := by
  induction os generalizing b with
  | nil => simp [settle]
  | cons o os ih =>
    simp only [settle]
    split
    · simp
    · split
      · simp
      · have := ih (b - 1); simp; omega
    · split
      · simp
      · have := ih (b - 1); simp; omega
    · split
      · simp
      · have := ih (b - 1); simp; omega
    · simp

/-- `NeedsWriteLock` is retried like a stale version (#4133). -/
theorem settle_needsWriteLock_retries (os : List (Option Abort)) (b : Nat) :
    settle (some .needsWriteLock :: os) (b + 1) = ((settle os b).1 + 1, (settle os b).2) := by
  simp [settle]

/-- A stale version is retried like a pause, never reported as settled. -/
theorem settle_stale_retries (os : List (Option Abort)) (b : Nat) :
    settle (some .stale :: os) (b + 1) = ((settle os b).1 + 1, (settle os b).2) := by
  simp [settle]

/-- A deleted graph or a demotion stops at once. -/
theorem settle_permanent (os : List (Option Abort)) (b : Nat) :
    settle (some .unregistered :: os) b = (1, false) ∧ settle (some .notMaster :: os) b = (1, false) ∧
    settle (some .invalid :: os) b = (1, false) :=
  ⟨rfl, rfl, rfl⟩

/-! ### Applying (`apply_constraint` , the pool path of `graph_constraint` , #3819) -/

/-- What `apply_constraint` does: its reply (`PENDING`/`OK` or an error message), whether it
spawns the validation thread, and whether it announces (replicates a `GRAPH.EFFECT`). -/
structure ApplyOut where
  reply : Except String String
  spawn : Bool
  announce : Bool
  deriving DecidableEq, Repr

-- RUST src/commands/constraint.rs `apply_constraint` [PROVEN] Commands.applyCons: applyCons_replayed_silent, applyCons_commit_refused, applyCons_aof_duplicate, applyCons_ok (#3819; create_constraint/drop_constraint/commit/find_status/build_constraint results are inputs)
/-- `apply_constraint` (:599-766). `result` is `create_constraint` (`Ok needs_background_validation`)
or `drop_constraint` (`Ok false`); `commit` is `tg.graph.commit`'s refusal, passed on by
`map_err(WriteAbort::from)?` (`abortMsg` = `WriteAbort`'s `Display`); `statusFound` is
`find_status` read back on an inline create; `buildOk` is `build_constraint`. -/
def applyCons (abortMsg : Abort → String) (isCreate isReplayed : Bool)
    (result : Except String Bool) (commit : Option Abort) (statusFound buildOk : Bool) : ApplyOut :=
  match result with
  | .ok bg =>
    match commit with
    | some a => ⟨.error (abortMsg a), false, false⟩
    | none =>
      ⟨.ok (if isCreate then "PENDING" else "OK"), bg,
       !isReplayed && (!isCreate || bg || statusFound) && buildOk⟩
  | .error e =>
    if isReplayed && e == "Constraint already exists" then ⟨.ok "OK", false, false⟩
    else ⟨.error e, false, false⟩

/-- A replayed command (v2-era AOF) never announces. -/
theorem applyCons_replayed_silent (m : Abort → String) (c : Bool) (r : Except String Bool)
    (k : Option Abort) (s b : Bool) : (applyCons m c true r k s b).announce = false := by
  unfold applyCons; split <;> (try split) <;> (try split) <;> rfl
/-- A refused commit replies the abort and neither spawns nor announces. -/
theorem applyCons_commit_refused (m : Abort → String) (c p : Bool) (bg : Bool) (a : Abort)
    (s b : Bool) : applyCons m c p (.ok bg) (some a) s b = ⟨.error (m a), false, false⟩ := rfl
/-- The second copy of a v2-era AOF pair loads as `OK`. -/
theorem applyCons_aof_duplicate (m : Abort → String) (c : Bool) (k : Option Abort) (s b : Bool) :
    (applyCons m c true (.error "Constraint already exists") k s b).reply = .ok "OK" := rfl
/-- A committed create replies `PENDING`, a drop `OK`; a validated create spawns the thread. -/
theorem applyCons_ok (m : Abort → String) (c p bg s b : Bool) :
    (applyCons m c p (.ok bg) none s b).reply = .ok (if c then "PENDING" else "OK") ∧
    (applyCons m c p (.ok bg) none s b).spawn = bg := ⟨rfl, rfl⟩

/-- The pool path of `graph_constraint` (:547-585): the reply, and whether the key is
signalled modified. `upgrade` is `upgrade_to_write`'s abort, `keyHolds` is
`key_holds_graph` on the key holding the graph (`Telemetry.keyHolds`), `apply` is
`applyCons` under the write lock. `must_run_inline` contexts call `apply` directly (:528-531). -/
def consWorker (abortMsg : Abort → String) (upgrade : Option Abort) (keyHolds : Bool)
    (apply : ApplyOut) : ApplyOut × Bool :=
  match upgrade with
  | some a => (⟨.error (abortMsg a), false, false⟩, false)
  | none =>
    if keyHolds then (apply, match apply.reply with | .ok _ => true | .error _ => false)
    else (⟨.error (abortMsg .unregistered), false, false⟩, false)

/-- Nothing is applied, announced or signalled unless the write lock was taken and the
addressed key still holds the graph (no announcement for a moved/flushed key). -/
theorem consWorker_announce (m : Abort → String) (u : Option Abort) (k : Bool) (a : ApplyOut)
    (h : (consWorker m u k a).1.announce = true) : u = none ∧ k = true ∧ a.announce = true := by
  unfold consWorker at h; split at h
  · simp at h
  · split at h
    · rename_i hk; exact ⟨rfl, hk, h⟩
    · simp at h
/-- The key is signalled modified exactly when the constraint was applied with an `Ok` reply. -/
theorem consWorker_signal (m : Abort → String) (u : Option Abort) (k : Bool) (a : ApplyOut) :
    (consWorker m u k a).2 = true ↔ u = none ∧ k = true ∧ ∃ s, a.reply = .ok s := by
  unfold consWorker; split
  · simp
  · split
    · rename_i hk; split <;> simp_all
    · simp_all
/-- A key that no longer holds the graph is refused as unregistered. -/
theorem consWorker_key_gone (m : Abort → String) (a : ApplyOut) :
    consWorker m none false a = (⟨.error (m .unregistered), false, false⟩, false) := rfl

/-! ## GRAPH.RECORD reply shape -/

-- RUST src/commands/record.rs `record_mut` [PROVEN] Commands.recordShape: recordShape_two, reply shape only (+ GraphCore.writeSteps: a refused finish_write is abandoned, unkeyed_refused; write_version: QuerySession.writeVersion_takes_nothing); rendering of recorded rows: RelLookup.recordDelete/s3449abort, #3449 fixed by #3462 (inspect || snapshot_required): fixed3449_record_snapshot, fixed3449_record_abort; #4133 allow_concurrent_write on the main thread only, never with index DDL: QuerySession.allowRecord: allowRecord_worker, allow_no_ddl
/-- `record_mut`'s reply: `[records, plan]`, one record `[op_index, ok, payload]` per
recorded step, one plan row `[index, parent|nil, op, vars]` per operator (BFS order). -/
def recordShape (records ops : Nat) : List Nat := [records, ops]

theorem recordShape_two (r o : Nat) : (recordShape r o).length = 2 := rfl

/-- `graph_record` creates the graph when the key is empty (like `GRAPH.QUERY`). -/
inductive RecOut | created | existing
  deriving DecidableEq
-- RUST src/commands/record.rs `graph_record` [PROVEN] Commands.recordKey: recordKey_creates
def recordKey (isGraph : Bool) : RecOut := if isGraph then .existing else .created

theorem recordKey_creates : recordKey false = .created := rfl

/-! ## GRAPH.COPY flow -/

section
open RedisLayer.QuerySession

/-- What `GRAPH.COPY` answers. `aborted` is a refusal of `reauthorize_write` at the store. -/
inductive CopyOut | wrongArity | notUtf8 | emptySrc | destExists | decodeErr
  | aborted (e : WriteAbort) | ok
  deriving DecidableEq, Repr

/-- `WriteFacts::CLIENT`: replicates, and originated here. -/
def clientFacts : Facts := ⟨true, true⟩

-- RUST src/commands/copy.rs `open_empty_key` [PROVEN] Commands.openEmpty: copy_dest_taken, copy_dest_taken_at_store
/-- `open_empty_key`: refused when a graph, or a value of any other type, is at the key. -/
def openEmpty (taken : Bool) : Option CopyOut := if taken then some .destExists else none

-- RUST src/commands/copy.rs `store` [PROVEN] Commands.copyStore (reauthorize_write CLIENT, then open_empty_key again): copy_ok_iff, copy_paused, copy_not_master, copy_dest_taken_at_store, copy_inline_no_recheck
/-- `store`, under the GIL: the role/pause re-check first (`ctx` is the thread's GIL
context: `none` on the main thread), then the destination must still be empty. -/
def copyStore (ctx : Option (Bool × Bool)) (takenAtStore : Bool) : CopyOut :=
  match reauthorize clientFacts ctx with
  | some e => .aborted e
  | none => (openEmpty takenAtStore).getD .ok

-- RUST src/commands/copy.rs `CopyJob::run` [PROVEN] Commands.copyRun (encode, decode, then store): copy_ok_iff, copy_decode_err
/-- `CopyJob::run`: decoding the encoded source can fail; otherwise the copy is stored. -/
def copyRun (decodeOk : Bool) (ctx : Option (Bool × Bool)) (takenAtStore : Bool) : CopyOut :=
  if !decodeOk then .decodeErr else copyStore ctx takenAtStore

-- RUST src/commands/copy.rs `graph_copy` [PROVEN] Commands.copyOut (admission checks, then CopyJob::run inline or on a worker; inline = no GIL context): copy_ok_iff, copy_dest_taken, copy_inline_no_recheck; replica gets GRAPH.RESTORE of VecWriter bytes: BufferedIO.vec_roundtrip
/-- `graph_copy`: the admission checks on the main thread, then `CopyJob::run`. `inline`
(`must_run_inline`) runs it on the main thread, where `reauthorize_write` has no GIL context;
on a worker `ctx` is the `(paused, readonly)` state seen under `hold_gil`. -/
def copyOut (argc : Nat) (utf8 srcGraph destTaken decodeOk inline : Bool)
    (ctx : Option (Bool × Bool)) (takenAtStore : Bool) : CopyOut :=
  if argc ≠ 3 then .wrongArity else if !utf8 then .notUtf8
  else if !srcGraph then .emptySrc else
  match openEmpty destTaken with
  | some e => e
  | none => copyRun decodeOk (if inline then none else ctx) takenAtStore

/-- Success needs every check to pass: arguments, source, an empty destination at admission
and still at the store, a successful decode, and (on a worker) neither a pause nor a
read-only replica. -/
theorem copy_ok_iff (argc : Nat) (utf8 src taken dec inl : Bool) (ctx : Option (Bool × Bool))
    (t2 : Bool) :
    copyOut argc utf8 src taken dec inl ctx t2 = .ok ↔
      (argc = 3 ∧ utf8 = true ∧ src = true ∧ taken = false ∧ dec = true ∧ t2 = false ∧
        reauthorize clientFacts (if inl then none else ctx) = none) := by
  cases utf8 <;> cases src <;> cases taken <;> cases dec <;> cases t2 <;>
    cases h : reauthorize clientFacts (if inl then none else ctx) <;>
    by_cases ha : argc = 3 <;>
    simp [copyOut, copyRun, copyStore, openEmpty, h, ha]

/-- A destination that exists when the command is received is refused. -/
theorem copy_dest_taken (dec inl : Bool) (ctx : Option (Bool × Bool)) (t2 : Bool) :
    copyOut 3 true true true dec inl ctx t2 = .destExists := rfl

/-- A destination another client created while the copy was made is not overwritten. -/
theorem copy_dest_taken_at_store (inl : Bool) (ctx : Option (Bool × Bool))
    (h : reauthorize clientFacts (if inl then none else ctx) = none) :
    copyOut 3 true true false true inl ctx true = .destExists := by
  simp [copyOut, copyRun, copyStore, openEmpty, h]

/-- A worker that finds replica traffic paused at the store stores and replicates nothing
(#2359: replicating then would kill the master). -/
theorem copy_paused (ro t2 : Bool) :
    copyOut 3 true true false true false (some (true, ro)) t2 = .aborted .replicaTrafficPaused := rfl

/-- A worker that finds this instance turned read-only replica stores nothing. -/
theorem copy_not_master (t2 : Bool) :
    copyOut 3 true true false true false (some (false, true)) t2 = .aborted .notAMaster := rfl

/-- Run inline (MULTI, Lua, replication, loading), nothing is re-checked: dispatch gated it. -/
theorem copy_inline_no_recheck (ctx : Option (Bool × Bool)) :
    copyOut 3 true true false true true ctx false = .ok := rfl

/-- A payload that does not decode is an error, and nothing is stored. -/
theorem copy_decode_err (inl : Bool) (ctx : Option (Bool × Bool)) (t2 : Bool) :
    copyOut 3 true true false false inl ctx t2 = .decodeErr := rfl

end

/-! ## GRAPH.BULK helpers -/

-- RUST src/commands/bulk_insert.rs `maybe_yield` [PROVEN] Commands.maybeYield: maybeYield_null
/-- `maybe_yield`: a no-op with no context. -/
def maybeYield (ctxNull : Bool) : List String := if ctxNull then [] else ["yield"]

inductive BOp | node (t : Nat) | edge (t : Nat) | yield | flush
  deriving DecidableEq, Repr

-- RUST src/commands/bulk_insert.rs `bulk_insert_sync` [PROVEN] Commands.processTokens false: sync_is_yield_without_yields
-- RUST src/commands/bulk_insert.rs `bulk_insert_sync_yield` [PROVEN] Commands.processTokens true: sync_is_yield_without_yields
/-- `bulk_insert_sync` = `bulk_insert_sync_yield` with every yield removed: same token
processing, same order. -/
def processTokens (yieldEach : Bool) (nodeToks relToks : List Nat) : List BOp :=
  (nodeToks.map fun t => BOp.node t :: (if yieldEach then [BOp.yield] else [])).flatten
  ++ (relToks.map fun t => BOp.edge t :: (if yieldEach then [BOp.yield] else [])).flatten
  ++ [BOp.flush]

def noYield (o : BOp) : Bool := o != .yield

theorem sync_is_yield_without_yields (n r : List Nat) :
    processTokens false n r = (processTokens true n r).filter noYield := by
  have h : ∀ (f : Nat → BOp) (l : List Nat), (∀ t, f t ≠ .yield) →
      (l.map fun t => f t :: ([] : List BOp)).flatten
        = ((l.map fun t => f t :: [BOp.yield]).flatten).filter noYield := by
    intro f l hf; induction l with
    | nil => rfl
    | cons x xs ih =>
      simp only [List.map_cons, List.flatten_cons, List.filter_append, ← ih]
      have h1 : noYield (f x) = true := by unfold noYield; simp [hf x]
      have h2 : noYield BOp.yield = false := rfl
      simp [List.filter, h1, h2]
  unfold processTokens
  simp only [Bool.false_eq_true, ite_false, ite_true, List.filter_append]
  rw [← h BOp.node n (fun t => by simp), ← h BOp.edge r (fun t => by simp)]
  rfl

-- RUST src/commands/bulk_insert.rs `HeldArgs::replicate` [PROVEN] Commands.heldReplicate: heldReplicate_verbatim
/-- `HeldArgs::replicate`: argv[0] is the command, the rest its arguments. -/
def heldReplicate (argv : List String) : Option (String × List String) :=
  match argv with
  | [] => none
  | c :: rest => some (c, rest)

theorem heldReplicate_verbatim (c : String) (rest : List String) :
    heldReplicate (c :: rest) = some (c, rest) := rfl

-- RUST src/commands/bulk_insert.rs `HeldArgs::rekey` [PROVEN] Commands.heldRekey/bulkArgv: bulkArgv_renamed, bulkArgv_admitted (RM_HoldString/RM_FreeString = FFI)
/-- `HeldArgs::rekey` (#3863): argument 1 (the graph key) is replaced by `key`. -/
def heldRekey (argv : List String) (key : String) : List String :=
  match argv with
  | c :: _ :: rest => c :: key :: rest
  | _ => argv

/-- The worker's replicated vector: rekeyed only when `key_of_write`'s `live`
differs from the `admitted` key. -/
def bulkArgv (admitted live : String) (argv : List String) : List String :=
  if live ≠ admitted then heldRekey argv live else argv

/-- Not renamed: the client's own arguments, verbatim (as before #3863). -/
theorem bulkArgv_admitted (a : String) (argv : List String) : bulkArgv a a argv = argv := by
  simp [bulkArgv]

/-- Renamed: the batch reaches the replica under the key the graph lives at now, the rest of
the arguments unchanged. -/
theorem bulkArgv_renamed (a l c k : String) (rest : List String) :
    heldReplicate (bulkArgv a l (c :: k :: rest)) = some (c, (if l ≠ a then l else k) :: rest) := by
  unfold bulkArgv; by_cases h : l ≠ a <;> simp [h, heldRekey, heldReplicate]

/-- The publish step of `graph_bulk_insert` (`g.commit_index_docs(&mut docs)`, :830 / :952;
`BulkIndexDocs::publish` before #3307): bulk only adds, so `node_removes`/`edge_removes` are
empty and `commit_index_docs` (graph.rs, `GQ.commitIndexDocs` in proofs/graph_queries)
applies the native index's remainder, then commits each non-empty RediSearch batch.
Each token already applied its native changes (`apply_index_writes` in
`process_node_token`  / `process_edge_token` ). -/
def publishOps (nodesEmpty edgesEmpty : Bool) : List String :=
  ["apply_index_writes"] ++
  (if nodesEmpty then [] else ["commit_index"]) ++
  (if edgesEmpty then [] else ["commit_edge_index"])

-- RUST src/commands/bulk_insert.rs `process_edge_token` [PROVEN] Commands.edgeRecords: edgeRecords_bound (+ Bulk.records/readN shared record loop); per-record values via PropColumns.readRecord (readRecord_enc, #3026)
/-- `process_edge_token`: records = 16-byte endpoints + properties; more records than
reserved ids is an error, `NULL` properties are dropped. -/
def edgeRecords (reserved : Nat) (records : List (List (Option Nat))) : Except String (List (List Nat)) :=
  if records.length > reserved then .error "bulk data contains more edge records than advertised count"
  else .ok (records.map fun props => props.filterMap id)

theorem edgeRecords_bound (r : Nat) (rs : List (List (Option Nat))) (out : List (List Nat))
    (h : edgeRecords r rs = .ok out) : out.length ≤ r := by
  unfold edgeRecords at h; split at h; · simp at h
  · cases h; simp; omega

/-- `discard_created_graph`: stream then key. Since #3863 the key deleted is `live`, the one
`key_of_write` finds holding the graph; the stream stays named after C's `name`. -/
def discardOps (name live : List Char) : List String :=
  ["DEL " ++ String.ofList (Telemetry.streamName name), "delete key " ++ String.ofList live]

-- RUST src/commands/bulk_insert.rs `discard_created_graph` [PROVEN] Commands.discardCreated/discardOps (#3863: key_of_write's key, nothing if none holds it): discardOps_stream_first, discardCreated_main, discardCreated_admitted, discardCreated_renamed, discardCreated_unheld, bulk_begin_failure_discards
/-- `discard_created_graph` (#3863): `key_of_write` first; `Err` deletes nothing. -/
def discardCreated (main : Bool) (sel : Nat) (ks : List Char → Option Nat) (reg : GraphCore.Reg) (g : Nat)
    (name : List Char) : List String :=
  match GraphCore.keyOfWrite main sel ks reg g name with
  | some live => discardOps name live
  | none => []

theorem discardOps_stream_first (n l : List Char) :
    (discardOps n l).head? = some ("DEL " ++ String.ofList (Telemetry.streamName n)) := rfl

/-- Inline (main thread): the addressed key, as before #3863. -/
theorem discardCreated_main (sel : Nat) (ks : List Char → Option Nat) (reg : GraphCore.Reg) (g : Nat) (n : List Char) :
    discardCreated true sel ks reg g n = discardOps n n := by
  simp [discardCreated, GraphCore.keyOfWrite_main]

/-- Worker, graph still at its key: that key. -/
theorem discardCreated_admitted (m : Bool) (sel : Nat) (ks : List Char → Option Nat) (reg : GraphCore.Reg) (g : Nat)
    (n : List Char) (h : ks n = some g) : discardCreated m sel ks reg g n = discardOps n n := by
  simp [discardCreated, GraphCore.keyOfWrite_admitted m sel ks reg g n h]

/-- Worker, graph renamed: the renamed key is deleted, not whatever now sits at the old one. -/
theorem discardCreated_renamed (sel : Nat) (ks : List Char → Option Nat) (reg : GraphCore.Reg) (g : Nat) (n : List Char)
    (e : GraphCore.Ent) (ha : ks n ≠ some g) (hr : reg.get g = some e) (hd : e.db = sel) (hn : ks e.name = some g) :
    discardCreated false sel ks reg g n = discardOps n e.name := by
  simp [discardCreated, GraphCore.keyOfWrite_renamed sel ks reg g n e ha hr hd hn]

/-- Worker, no key holds the graph (flushed, deleted, moved): nothing is deleted. -/
theorem discardCreated_unheld (sel : Nat) (ks : List Char → Option Nat) (reg : GraphCore.Reg) (g : Nat) (n : List Char)
    (h : ∀ k, ks k ≠ some g) : discardCreated false sel ks reg g n = [] := by
  simp [discardCreated, GraphCore.keyOfWrite_unheld sel ks reg g n h]
theorem maybeYield_null : maybeYield true = [] := rfl
theorem publishOps_empty : publishOps true true = ["apply_index_writes"] := rfl
/-- Nothing collected: no RediSearch indexer is called. -/
theorem publishOps_no_indexer : "commit_index" ∉ publishOps true true ∧
    "commit_edge_index" ∉ publishOps true true := by decide
theorem publishOps_nonempty (a b : Bool) :
    ("commit_index" ∈ publishOps a b ↔ a = false) ∧ ("commit_edge_index" ∈ publishOps a b ↔ b = false) := by
  cases a <;> cases b <;> decide

/-- `graph_bulk_insert` outcome (inline path, bulk_insert.rs; deferred path :964-975): since #2846 the version is
validated *before* the index documents are published, then committed; a refusal of
either joins the token error, so a failed `BEGIN` load removes the graph it created
and no RediSearch document outlives the discarded fork. -/
/- `keyed` (#3863): the worker's `key_of_write`, asked after escalation and before
`validate`; `false` = `Err`, the batch is refused. The inline path is on the main thread, where
`key_of_write` always answers (`GraphCore.keyOfWrite_main`), so it is `true` there. -/
-- RUST src/commands/bulk_insert.rs `graph_bulk_insert` [PROVEN] Commands.bulkFlow/bulkReply: publishOps (commit_index_docs since #3307): publishOps_nonempty, publishOps_no_indexer; bulk_begin_failure_discards, bulk_append_failure_keeps, bulk_unkeyed_refused, bulk_flushed_refused (worker key_of_write since #3863), bulkArgv_admitted, bulkArgv_renamed (replicated under the live key), bulk_index_failure_discards and bulkConc_index_failure (#4324: commit_index_docs / apply_index_writes may fail); bulk_reply_c (reply wording = C since #3301; rfl between two copies of the text, a record not a regression guard); Bulk.ceiling_sound; #4133 concurrent path (no Fulltext/Vector index): Commands2.bulkFlowConc: bulkConc_stale_reruns, bulkConc_same_as_locked, bulkConc_no_indexer; NeedsWriteLock at publish re-runs: bulkConc_rs_reruns, bulkConc_no_indexer_rs
def bulkFlow (begin ok : Bool) (valid : Bool := true) (keyed : Bool := true) (indexed : Bool := true) :
    List String :=
  if ok && keyed && valid && indexed then ["validate", "publish", "commit", "replicate", "reply"]
  else (if ok && keyed then ["validate"] else []) ++
    ((if begin then ["discard"] else []) ++ ["error"])

/-- #4324: `indexed = false` is a `commit_index_docs` that fails (an index that cannot take the
changes, a bug) after `validate`: its native apply fails before RediSearch is called, so nothing is
published, committed or replicated, and a `BEGIN` removes its key, as for a refused `validate`. -/
theorem bulk_index_failure_discards (b : Bool) :
    bulkFlow b true true true false = bulkFlow b true false ∧ "publish" ∉ bulkFlow b true true true false ∧
      "replicate" ∉ bulkFlow b true true true false ∧
      ("discard" ∈ bulkFlow b true true true false ↔ b = true) := by
  cases b <;> decide

theorem bulk_begin_failure_discards : "discard" ∈ bulkFlow true false := by decide
theorem bulk_append_failure_keeps : "discard" ∉ bulkFlow false false := by decide
/-- A version `validate` refuses is discarded like a failed load: nothing is
published to the index, nothing replicated, and a `BEGIN` removes its key. -/
theorem bulk_invalid_discards : "discard" ∈ bulkFlow true true false ∧ "publish" ∉ bulkFlow true true false ∧
    "replicate" ∉ bulkFlow true true false := by decide
/-- Documents are published only after validation and before the commit. -/
theorem bulk_publish_after_validate :
    bulkFlow true true true = ["validate", "publish", "commit", "replicate", "reply"] := rfl
/-- #3863: a batch whose graph no key holds any more publishes, commits and replicates
nothing; a `BEGIN` still runs its (then empty, `discardCreated_unheld`) cleanup. -/
theorem bulk_unkeyed_refused (b v : Bool) :
    "publish" ∉ bulkFlow b true v false ∧ "commit" ∉ bulkFlow b true v false ∧
    "replicate" ∉ bulkFlow b true v false ∧ "error" ∈ bulkFlow b true v false := by
  cases b <;> cases v <;> decide
/-- The worker's `keyed` is `key_of_write`'s answer: a flushed/deleted graph is refused. -/
theorem bulk_flushed_refused (sel : Nat) (ks : List Char → Option Nat) (reg : GraphCore.Reg) (g : Nat) (a : List Char)
    (b v : Bool) (h : ∀ k, ks k ≠ some g) :
    bulkFlow b true v (GraphCore.keyOfWrite false sel ks reg g a).isSome = (if b then ["discard"] else []) ++ ["error"] := by
  rw [GraphCore.keyOfWrite_unheld sel ks reg g a h]; cases b <;> cases v <;> rfl

/-- `graph_bulk_insert`'s worker as a concurrent writer (#4133): a batch that staged no RediSearch
document (`upgrade_to_write(fork, !docs.is_empty())` on a graph with no Fulltext or Vector index)
publishes through `publish_concurrent`: `authorize_write` (`auth`), `key_of_write` (`keyed`),
then `apply_index_writes` (native only: there is no RediSearch document) and `commit_concurrent` (`indexed`: whether
`apply_index_writes`, run on the fork just before the publish, succeeds; #4324),
which refuses a stale version (`stale`: rerun, `none`) and validates (`valid`), then replicate.
`rs`: the graph has a Fulltext or Vector index at the publish, which `publish_concurrent` refuses
after `auth` and before `key_of_write` (`NeedsWriteLock`: rerun, `none`).
A refusal joins the token error, as on the locked path (`bulkFlow`). -/
def bulkFlowConc (begin ok auth keyed stale valid : Bool) (rs : Bool := false) (indexed : Bool := true) :
    Option (List String) :=
  if ok && !indexed then some ((if begin then ["discard"] else []) ++ ["error"])
  else if ok && auth && rs then none
  else if ok && auth && keyed && stale then none
  else some (if ok && auth && keyed && valid then ["apply_index_writes", "commit", "replicate", "reply"]
    else (if begin then ["discard"] else []) ++ ["error"])

/-- #4324: `apply_index_writes` on the fork fails (`indexed = false`, a bug) before
`publish_concurrent`: the batch is refused, not rerun, and nothing is published or replicated. -/
theorem bulkConc_index_failure (b a k st v rs : Bool) :
    bulkFlowConc b true a k st v rs false = some ((if b then ["discard"] else []) ++ ["error"]) := rfl

/-- A stale concurrent publish publishes nothing and builds the batch again (`rerun_as_writer`). -/
theorem bulkConc_stale_reruns (b v : Bool) : bulkFlowConc b true true true true v = none := rfl

/-- A Fulltext or Vector index at the publish (#4133, `NeedsWriteLock`) publishes nothing and
builds the batch again, whatever the key and the stale check say. -/
theorem bulkConc_rs_reruns (b k st v : Bool) : bulkFlowConc b true true k st v true = none := by
  simp [bulkFlowConc]

/-- **The concurrent publish answers as the locked one**: when not stale, it replicates exactly
when `bulkFlow` (with `keyed` the authorization and the key both found) does, and a `BEGIN` that
fails discards its graph exactly when `bulkFlow` does. -/
theorem bulkConc_same_as_locked (b ok a k v : Bool) (l : List String)
    (h : bulkFlowConc b ok a k false v = some l) :
    ("replicate" ∈ l ↔ "replicate" ∈ bulkFlow b ok v (a && k)) ∧
    ("discard" ∈ l ↔ "discard" ∈ bulkFlow b ok v (a && k)) ∧
    ("error" ∈ l ↔ "error" ∈ bulkFlow b ok v (a && k)) := by
  cases b <;> cases ok <;> cases a <;> cases k <;> cases v <;> simp [bulkFlowConc] at h <;> subst h <;> decide

/-- No RediSearch indexer is called on the concurrent path. -/
theorem bulkConc_no_indexer (b ok a k st v : Bool) (l : List String) (h : bulkFlowConc b ok a k st v = some l) :
    "commit_index" ∉ l ∧ "commit_edge_index" ∉ l := by
  cases b <;> cases ok <;> cases a <;> cases k <;> cases st <;> cases v <;> simp [bulkFlowConc] at h <;> subst h <;> decide

/-- The same with any `rs`. -/
theorem bulkConc_no_indexer_rs (b ok a k st v rs : Bool) (l : List String)
    (h : bulkFlowConc b ok a k st v rs = some l) : "commit_index" ∉ l ∧ "commit_edge_index" ∉ l := by
  cases b <;> cases ok <;> cases a <;> cases k <;> cases st <;> cases v <;> cases rs <;>
    simp [bulkFlowConc] at h <;> subst h <;> decide

/-! ## GRAPH.CONFIG GET (`config_get_one`) -/

-- RUST src/commands/config_cmd.rs `config_get_one` [PROVEN] Commands.getNames/getOne/ompGet: get_covers_documented, get_extra, ompGet_pos, getOne_unknown_text
def getNames : List String :=
  ["TIMEOUT", "TIMEOUT_DEFAULT", "TIMEOUT_MAX", "CACHE_SIZE", "ASYNC_DELETE", "OMP_THREAD_COUNT",
   "THREAD_COUNT", "INDEX_WORKER_THREADS", "RESULTSET_SIZE", "VKEY_MAX_ENTITY_COUNT",
   "MAX_QUEUED_QUERIES", "QUERY_MEM_CAPACITY", "DELTA_MAX_PENDING_CHANGES", "NODE_CREATION_BUFFER",
   "CMD_INFO", "MAX_INFO_QUERIES", "EFFECTS_COMPRESSION", "EFFECTS_THRESHOLD", "BOLT_PORT",
   "DELAY_INDEXING", "IMPORT_FOLDER", "TEMP_FOLDER", "JS_HEAP_SIZE", "JS_STACK_SIZE",
   "WRITE_LOCK_POLL_INTERVAL"]   -- #3816

/-- Every documented name can be read back… -/
theorem get_covers_documented : ModuleInit.documented.all (· ∈ getNames) = true := by decide
/-- …plus three Rust-only ones. -/
theorem get_extra : getNames.filter (· ∉ ModuleInit.documented)
    = ["INDEX_WORKER_THREADS", "EFFECTS_COMPRESSION", "BOLT_PORT"] := by decide

/-- `config_get_one`: `[name, value]`, or the unknown-field error. -/
def getOne (val : String → Option Int) (name : String) : Except String (String × Int) :=
  if name ∈ getNames then match val name with
    | some v => .ok (name, v)
    | none => .error "unreadable"
  else .error "Unknown configuration field"

/-- Since #3021 the unknown-name reply is C's fixed text, without the name (was
`"Unknown configuration field 'X'"`). -/
theorem getOne_unknown_text (val : String → Option Int) :
    getOne val "NOPE" = .error "Unknown configuration field" := by
  simp [getOne, getNames]

/-- `OMP_THREAD_COUNT` falls back to the thread count when unset. -/
def ompGet (omp threads : Int) : Int := if omp > 0 then omp else threads
theorem ompGet_pos (o t : Int) (ht : t > 0) : ompGet o t > 0 := by unfold ompGet; split <;> omega

-- RUST src/commands/config_cmd.rs `ConfigValue::as_i64` [PROVEN] Commands.asI64: asI64_small
def asI64 : Int ⊕ Nat → Int
  | .inl v => v
  | .inr v => if v < 2^63 then v else (v : Int) - 2^64
-- RUST src/commands/config_cmd.rs `ConfigValue::as_u64` [PROVEN] Commands.asU64: asU64_nonneg, asU64_neg
def asU64 : Int ⊕ Nat → Nat
  | .inl v => (v % 2^64).toNat
  | .inr v => v

theorem asI64_small (v : Nat) (h : v < 2^63) : asI64 (.inr v) = v := by simp [asI64, h]
theorem asU64_nonneg (v : Int) (h0 : 0 ≤ v) (h : v < 2^64) : asU64 (.inl v) = v.toNat := by
  have e : v % 2^64 = v := Int.emod_eq_of_lt h0 h
  show (v % 2^64).toNat = v.toNat
  rw [e]
/-- A negative value read as unsigned wraps (`VKEY_MAX_ENTITY_COUNT -5` — known). -/
theorem asU64_neg : asU64 (.inl (-5)) = 2^64 - 5 := by decide

end RedisLayer.Commands
