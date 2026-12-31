import RedisLayer.QueryArgsSpec
/-!
# Small command handlers (`src/commands/*.rs`, `origin/main`)

Argument handling and reply shapes; key access, locks and replication calls are events.
-/
namespace RedisLayer.Commands

/-- `str::to_ascii_uppercase`: `Char.toUpper` folds only `a`–`z`, so a dotless `ı` (U+0131) stays. -/
def up (s : String) : String := String.ofList (s.toList.map Char.toUpper)

/-! ## GRAPH.DEBUG -/

inductive Res | int (i : Int) | ok | err (s : String) | wrongArity | noReply
  | stats (xs : List (String × Nat))
  deriving DecidableEq, Repr

/-! ### `mvcc_stats.rs` (#4133): process-wide counters, one per `Event`

`Event::ALL` in order with `Event::name`; the counts are a list in that order (`COUNTS`, one relaxed
atomic each: a `record` is one indivisible add, so the list is the state between any two calls). -/

-- RUST graph/src/mvcc_stats.rs `Event::name` [PROVEN] Commands.eventNames (#4133, over Event::ALL): eventNames_nodup, eventNames_length (a build without the feature `vector-index`); with it, `vector_fold`, `vector_seal` and `vector_merge_publish` at the end: Commands.eventNamesVector: eventNamesVector_nodup, eventNamesVector_length, eventNamesVector_prefix
/-- `Event::name` over `Event::ALL` (the `Event` discriminant is its index). -/
def eventNames : List String :=
  ["stale_rerun", "stale_rerun_as_writer", "locked_escalation", "concurrent_writer",
   "concurrent_publish", "concurrent_publish_refused", "batch_same", "batch_swap",
   "batch_catch_up_refresh", "batch_catch_up_insert", "batch_gone", "batch_another_batch",
   "batch_too_large", "batch_failed", "building_index_scan", "building_index_plan",
   "index_ddl_publish", "index_population_started", "index_population_stale", "index_spec_retired"]

/-- `COUNTS`. -/
abbrev Counts := List Nat

def countsZero : Counts := List.replicate eventNames.length 0

-- RUST graph/src/mvcc_stats.rs `record` [PROVEN] Commands.statsRecord (one relaxed fetch_add): statsRecord_get
/-- `record(event)`: `fetch_add(1)` on the event's counter (#4133, in every build). -/
def statsRecord (e : Nat) (c : Counts) : Counts := c.modify e (· + 1)

-- RUST graph/src/mvcc_stats.rs `reset` [PROVEN] Commands.statsReset: statsReset_snapshot
/-- `reset`: every count stored 0. -/
def statsReset (c : Counts) : Counts := c.map (fun _ => 0)

-- RUST graph/src/mvcc_stats.rs `snapshot` [PROVEN] Commands.statsSnapshot: statsSnapshot_names
/-- `snapshot`: `(name, count)` for every event, in `Event::ALL` order. -/
def statsSnapshot (c : Counts) : List (String × Nat) := eventNames.zip c

theorem eventNames_nodup : eventNames.Nodup := by decide

theorem eventNames_length : eventNames.length = 20 := rfl

/-- `Event::name` over `Event::ALL` in a build with the feature `vector-index`: `VectorFold`,
    `VectorSeal` and `VectorMerge` follow the 20 others. -/
def eventNamesVector : List String :=
  eventNames ++ ["vector_fold", "vector_seal", "vector_merge_publish"]

theorem eventNamesVector_nodup : eventNamesVector.Nodup := by decide

theorem eventNamesVector_length : eventNamesVector.length = 23 := rfl

/-- The feature changes no other event's place or name. -/
theorem eventNamesVector_prefix : eventNamesVector.take eventNames.length = eventNames := by decide

/-- A `record` adds one to its own event's count and changes no other. -/
theorem statsRecord_get (e i : Nat) (c : Counts) :
    (statsRecord e c)[i]? = if e = i then (c[i]?).map (· + 1) else c[i]? := by
  simp only [statsRecord, List.getElem?_modify]
  split <;> simp

/-- After `reset` every count the snapshot lists is 0. -/
theorem statsReset_snapshot (c : Counts) : ∀ p ∈ statsSnapshot (statsReset c), p.2 = 0 := by
  intro ⟨n, v⟩ hp
  have h2 := (List.of_mem_zip hp).2
  simp only [statsReset, List.mem_map] at h2
  obtain ⟨_, _, h⟩ := h2
  exact h.symm

/-- The snapshot of the counters lists every event once, by name, in order. -/
theorem statsSnapshot_names (c : Counts) (hc : c.length = eventNames.length) :
    (statsSnapshot c).map (·.1) = eventNames := by
  simp [statsSnapshot, List.map_fst_zip, hc]

-- RUST src/commands/debug.rs `debug_mvcc_stats` [PROVEN] Commands.debugMvccStats (#4133): debug_mvcc_stats_read, debug_mvcc_stats_reset, debug_mvcc_stats_bad
/-- `debug_mvcc_stats` (`GRAPH.DEBUG MVCC_STATS [RESET]`) on the arguments after the subcommand:
the reply and the counters after. `RESET` is matched with `eq_ignore_ascii_case` (= `up`, ASCII). -/
def debugMvccStats (rest : List String) (c : Counts) : Res × Counts :=
  match rest with
  | [] => (.stats (statsSnapshot c), c)
  | [a] => if up a = "RESET" then (.ok, statsReset c) else (.err "Usage: GRAPH.DEBUG MVCC_STATS [RESET]", c)
  | _ => (.err "Usage: GRAPH.DEBUG MVCC_STATS [RESET]", c)

/-- `debug_index_build` (`GRAPH.DEBUG INDEX_BUILD <batch> <delay_ms>`): `parseU` is
`ValkeyString::parse_unsigned_integer` (`next_u64`); the three `next`s run in order, so exactly two
arguments both parsing, else the usage error; then `batch` at most `online_build::MAX_TEST_BATCH`
(`SIZING.cap`, `usize::try_from(u64)` holds on 64-bit) and `delay_ms` at most `MAX_BUILD_DELAY_MS`,
in that order, each with its own error. `some (b, d)` is the `set_test_sizing(b, d)` call. -/
def maxBuildDelayMs : Nat := 1000

/-- `online_build::MAX_TEST_BATCH` = `SIZING.cap` (proofs/native_index `NI.MAX_TEST_BATCH`). -/
def maxTestBatch : Nat := 4000000

def debugIndexBuildUsage : String :=
  "Usage: GRAPH.DEBUG INDEX_BUILD <batch> <delay_ms>"

def debugIndexBuildBatchErr : String := "INDEX_BUILD batch is at most 4000000"

def debugIndexBuildDelayErr : String := "INDEX_BUILD delay_ms is at most 1000"

-- RUST src/commands/debug.rs `debug_index_build` [PROVEN] Commands.debugIndexBuild (#4133; parse_unsigned_integer a parameter; batch capped at online_build::MAX_TEST_BATCH = 4000000, then delay_ms at MAX_BUILD_DELAY_MS = 1000, each with its own error): debug_index_build_ok, debug_index_build_bad, debug_index_build_batch_capped, debug_index_build_delay_capped, debug_index_build_delay_le
def debugIndexBuild (parseU : String → Option Nat) (rest : List String) : Res × Option (Nat × Nat) :=
  match rest with
  | [b, d] => match parseU b, parseU d with
    | some b, some d =>
      if b > maxTestBatch then (.err debugIndexBuildBatchErr, none)
      else if d > maxBuildDelayMs then (.err debugIndexBuildDelayErr, none) else (.ok, some (b, d))
    | _, _ => (.err debugIndexBuildUsage, none)
  | _ => (.err debugIndexBuildUsage, none)

def coverageDumpUsage : String := "Usage: GRAPH.DEBUG COVERAGE_DUMP"

def coverageDumpWriteErr : String := "COVERAGE_DUMP: the profile file could not be written"

def coverageDumpNoFeature : String := "COVERAGE_DUMP needs a build with the coverage-dump feature"

-- RUST src/commands/debug.rs `debug_coverage_dump` [PROVEN] Commands.debugCoverageDump (#4539; both cfg bodies: `feature` is cfg(feature = "coverage-dump"), `writeRc` the FFI __llvm_profile_write_file's return): debug_coverage_dump_no_feature, debug_coverage_dump_bad, debug_coverage_dump_write_failed, debug_coverage_dump_ok, debug_coverage_dump_reset_iff
-- RUST src/commands/debug.rs `debug_coverage_dump::__llvm_profile_write_file` [AXIOMATISED] LLVM profile runtime FFI (writes the counters to LLVM_PROFILE_FILE; its return is debugCoverageDump's writeRc)
-- RUST src/commands/debug.rs `debug_coverage_dump::__llvm_profile_reset_counters` [AXIOMATISED] LLVM profile runtime FFI (zeroes the counters; debugCoverageDump's `true`)
/-- `debug_coverage_dump` (`GRAPH.DEBUG COVERAGE_DUMP`) on the arguments after the subcommand: the
reply and whether the counters were written and reset. Without the `coverage-dump` feature it is
always its own error. With it: any argument is the usage error (no write); else the profile is
written (`writeRc`, its C return) and, only if that returned 0, the counters reset and `OK`. -/
def debugCoverageDump (feature : Bool) (writeRc : Int) (rest : List String) : Res × Bool :=
  if !feature then (.err coverageDumpNoFeature, false) else
  match rest with
  | _ :: _ => (.err coverageDumpUsage, false)
  | [] => if writeRc ≠ 0 then (.err coverageDumpWriteErr, false) else (.ok, true)

theorem debug_coverage_dump_no_feature (writeRc : Int) (rest : List String) :
    debugCoverageDump false writeRc rest = (.err coverageDumpNoFeature, false) := rfl

theorem debug_coverage_dump_bad (writeRc : Int) (a : String) (rest : List String) :
    debugCoverageDump true writeRc (a :: rest) = (.err coverageDumpUsage, false) := rfl

theorem debug_coverage_dump_write_failed (writeRc : Int) (h : writeRc ≠ 0) :
    debugCoverageDump true writeRc [] = (.err coverageDumpWriteErr, false) := by
  simp [debugCoverageDump, h]

theorem debug_coverage_dump_ok : debugCoverageDump true 0 [] = (.ok, true) := rfl

/-- The counters are reset exactly when the build has the feature, there is no argument and the
profile write succeeded; then the reply is `OK`. -/
theorem debug_coverage_dump_reset_iff (feature : Bool) (writeRc : Int) (rest : List String) :
    (debugCoverageDump feature writeRc rest).2 = true ↔
      feature = true ∧ rest = [] ∧ writeRc = 0 := by
  cases feature <;> cases rest <;> simp [debugCoverageDump] <;> split <;> simp_all

-- RUST src/commands/debug.rs `graph_debug` [PROVEN] Commands.debugCmd (#4133: arity floor 2, AUX with no action WrongArity from next_str, MVCC_STATS / INDEX_BUILD never replicated): debug_start, debug_aux_no_action, debug_new_not_replicated, debug_dotless_i_unknown; MVCC_STATS and INDEX_BUILD in every build (test_hooks dropped): debug_mvcc_stats_dispatched, debug_index_build_dispatched; #4539 COVERAGE_DUMP dispatched (its handler gates on the feature), never replicated: debug_coverage_dump_dispatched, debug_coverage_dump_not_replicated
-- RUST src/commands/debug.rs `debug_aux` [PROVEN] Commands.debugCmd: debug_bad_action_replicated, debug_aux_non_ascii_unknown
/-- `graph_debug`: result and whether the command is replicated (`debug_aux` replicates verbatim on
every path past its action, the unknown-action error included; `next_str` with no action is
`WrongArity`, before the replicate). Since #4133 the arity floor is 2 and `MVCC_STATS` /
`INDEX_BUILD` (`debugMvccStats` / `debugIndexBuild`, this instance's own state) are never
replicated. Both ship in every build (#4133 dropped the `test_hooks` feature). #4539 adds
`COVERAGE_DUMP` (`debugCoverageDump`), dispatched in every build and never replicated. -/
def debugCmd (args : List String) : Res × Bool :=
  if args.length < 2 then (.wrongArity, false) else
  match args with
  | _ :: sub :: rest =>
    if up sub = "AUX" then
      match rest with
      | [] => (.wrongArity, false)
      | act :: _ =>
        if up act = "START" then (.int 1, true)
        else if up act = "END" then (.int 0, true)
        else (.err ("Unknown AUX action: " ++ act), true)
    else if up sub = "MVCC_STATS" then (.noReply, false)
    else if up sub = "INDEX_BUILD" then (.noReply, false)
    else if up sub = "COVERAGE_DUMP" then (.noReply, false)
    else (.err ("Unknown DEBUG subcommand: " ++ sub), false)
  | _ => (.wrongArity, false)

theorem debug_start : debugCmd ["GRAPH.DEBUG", "aux", "start"] = (.int 1, true) := by decide
theorem debug_bad_action_replicated : (debugCmd ["GRAPH.DEBUG", "AUX", "x"]).2 = true := by decide

/-- `GRAPH.DEBUG AUX` with no action is still `WrongArity`, and not replicated (now from
`next_str`, no longer the arity floor). -/
theorem debug_aux_no_action : debugCmd ["GRAPH.DEBUG", "AUX"] = (.wrongArity, false) := by decide

/-- **`MVCC_STATS` and `INDEX_BUILD` are dispatched in every build** (#4133, since the
`test_hooks` feature was dropped): any case of the name reaches its handler and is not
replicated; it is never the unknown-subcommand error. -/
theorem debug_mvcc_stats_dispatched (rest : List String) :
    debugCmd ("GRAPH.DEBUG" :: "mvcc_stats" :: rest) = (.noReply, false) ∧
    debugCmd ("GRAPH.DEBUG" :: "MVCC_STATS" :: rest) = (.noReply, false) := by
  constructor <;> simp [debugCmd, up]

theorem debug_index_build_dispatched (rest : List String) :
    debugCmd ("GRAPH.DEBUG" :: "index_build" :: rest) = (.noReply, false) ∧
    debugCmd ("GRAPH.DEBUG" :: "INDEX_BUILD" :: rest) = (.noReply, false) := by
  constructor <;> simp [debugCmd, up]

/-- The two #4133 subcommands are never replicated (their replies: `debugMvccStats`,
`debugIndexBuild`). -/
theorem debug_new_not_replicated (rest : List String) :
    (debugCmd ("GRAPH.DEBUG" :: "MVCC_STATS" :: rest)).2 = false ∧
    (debugCmd ("GRAPH.DEBUG" :: "INDEX_BUILD" :: rest)).2 = false := by
  constructor <;> simp [debugCmd, up] <;> split <;> rfl

/-- **`COVERAGE_DUMP` is dispatched** (#4539): any ASCII case reaches `debug_coverage_dump`
(which itself errors without the feature), never the unknown-subcommand error. -/
theorem debug_coverage_dump_dispatched (rest : List String) :
    debugCmd ("GRAPH.DEBUG" :: "coverage_dump" :: rest) = (.noReply, false) ∧
    debugCmd ("GRAPH.DEBUG" :: "COVERAGE_DUMP" :: rest) = (.noReply, false) := by
  constructor <;> simp [debugCmd, up]

/-- `COVERAGE_DUMP` is this process's own counters: never replicated. -/
theorem debug_coverage_dump_not_replicated (rest : List String) :
    (debugCmd ("GRAPH.DEBUG" :: "COVERAGE_DUMP" :: rest)).2 = false := by
  simp [debugCmd, up] <;> split <;> rfl

/-- Subcommand names fold ASCII case only: `ındex_build` (dotless `ı`) is not `INDEX_BUILD`. -/
theorem debug_dotless_i_unknown :
    debugCmd ["GRAPH.DEBUG", "ındex_build"] = (.err "Unknown DEBUG subcommand: ındex_build", false) := by
  decide

/-- AUX actions fold ASCII case only: `ſtart` (long `ſ`, U+017F, whose Unicode upper case is `S`)
is an unknown action, still replicated; `staRt` is START. -/
theorem debug_aux_non_ascii_unknown :
    debugCmd ["GRAPH.DEBUG", "AUX", "ſtart"] = (.err "Unknown AUX action: ſtart", true) ∧
    debugCmd ["GRAPH.DEBUG", "AUX", "staRt"] = (.int 1, true) := by
  decide

theorem debug_mvcc_stats_reset (c : Counts) :
    debugMvccStats ["reset"] c = (.ok, statsReset c) := by
  rw [debugMvccStats, if_pos (by decide)]

theorem debug_mvcc_stats_read (c : Counts) : debugMvccStats [] c = (.stats (statsSnapshot c), c) := rfl

/-- A usage error leaves the counters alone. -/
theorem debug_mvcc_stats_bad (a b : String) (rest : List String) (c : Counts) :
    (debugMvccStats (a :: b :: rest) c).2 = c := rfl

theorem debug_index_build_ok (parseU : String → Option Nat) (b d : String) (nb nd : Nat)
    (hb : parseU b = some nb) (hd : parseU d = some nd) (hbcap : nb ≤ maxTestBatch)
    (hcap : nd ≤ maxBuildDelayMs) :
    debugIndexBuild parseU [b, d] = (.ok, some (nb, nd)) := by
  simp [debugIndexBuild, hb, hd, Nat.not_lt.mpr hcap, Nat.not_lt.mpr hbcap]

/-- A `delay_ms` past `MAX_BUILD_DELAY_MS` is refused and sets nothing (#4133). -/
theorem debug_index_build_delay_capped (parseU : String → Option Nat) (b d : String) (nb nd : Nat)
    (hb : parseU b = some nb) (hd : parseU d = some nd) (hbcap : nb ≤ maxTestBatch)
    (hcap : maxBuildDelayMs < nd) :
    debugIndexBuild parseU [b, d] = (.err debugIndexBuildDelayErr, none) := by
  simp [debugIndexBuild, hb, hd, hcap, Nat.not_lt.mpr hbcap]

/-- A `batch` past `MAX_TEST_BATCH` is refused and sets nothing (#4133). -/
theorem debug_index_build_batch_capped (parseU : String → Option Nat) (b d : String) (nb nd : Nat)
    (hb : parseU b = some nb) (hd : parseU d = some nd) (hbcap : maxTestBatch < nb) :
    debugIndexBuild parseU [b, d] = (.err debugIndexBuildBatchErr, none) := by
  simp [debugIndexBuild, hb, hd, hbcap]

/-- Whatever `debug_index_build` sets, its delay is at most `MAX_BUILD_DELAY_MS` and its batch at most
`MAX_TEST_BATCH`. -/
theorem debug_index_build_delay_le (parseU : String → Option Nat) (rest : List String) (nb nd : Nat)
    (h : (debugIndexBuild parseU rest).2 = some (nb, nd)) :
    nd ≤ maxBuildDelayMs ∧ nb ≤ maxTestBatch := by
  unfold debugIndexBuild at h
  split at h
  · split at h
    · split at h
      · simp at h
      · split at h
        · simp at h
        · simp at h; omega
    · simp at h
  · simp at h

/-- Anything but exactly two numbers sets nothing. -/
theorem debug_index_build_bad (parseU : String → Option Nat) (rest : List String)
    (h : rest.length ≠ 2 ∨ ∃ b d, rest = [b, d] ∧ (parseU b = none ∨ parseU d = none)) :
    (debugIndexBuild parseU rest).2 = none := by
  rcases h with h | ⟨b, d, rfl, h⟩
  · match rest, h with
    | [], _ => rfl
    | [_], _ => rfl
    | _ :: _ :: _ :: _, _ => rfl
  · rcases h with h | h <;> simp [debugIndexBuild, h] <;> split <;> simp_all

/-! ## GRAPH.DELETE -/

inductive Ev | delStream (name : List Char) | delKey | replicate
  deriving DecidableEq, Repr

/-- `isGraph`: the key holds a graph; `name` is `c_graph_name(key)`. -/
def deleteCmd (argc : Nat) (isGraph : Bool) (name : List Char) : Option (List Ev) :=
  if argc ≠ 2 then none
  else if isGraph then some [.delStream name, .delKey, .replicate] else none

theorem delete_stream_first (n : List Char) : deleteCmd 2 true n = some [.delStream n, .delKey, .replicate] := rfl
theorem delete_nongraph (n : List Char) : deleteCmd 2 false n = none := rfl

/-! ## GRAPH.EFFECT -/

inductive EffOut | okNoop | okApplied | failed
  deriving DecidableEq, Repr

-- RUST src/commands/effect.rs `graph_effect` [PROVEN] Commands.effectCmd: effect_replicates_iff; #4133 off the main thread the effects run beside the readers unless they change shared state (apply_beside_readers, then apply_locked): Commands.effectCmd2: effectCmd2_eq, effect2_replicates_iff, effect2_needs_lock, effect2_stale
/-- `graph_effect`: an empty payload is a no-op; otherwise fork (nothing to take since #3657),
apply, commit and replicate, or drop the version and report through the divergence guard. Since
#2846 the commit is folded into the result (effect.rs): a version `Graph::validate`
refuses (`valid = false`) takes the same failure arm as a rejected buffer. -/
def effectCmd (empty applyOk : Bool) (valid : Bool := true) : EffOut × List String :=
  if empty then (.okNoop, [])
  else if applyOk then
    if valid then (.okApplied, ["commit", "replicate"])
    else (.failed, ["commit_refused", "divergence_guard"])
  else (.failed, ["divergence_guard"])

theorem effect_replicates_iff (e a v : Bool) :
    "replicate" ∈ (effectCmd e a v).2 ↔ e = false ∧ a = true ∧ v = true := by
  cases e <;> cases a <;> cases v <;> decide

/-- A refused commit forces the same resync as a rejected buffer (the replica must not
keep serving a graph that silently stopped following). -/
theorem effect_refused_resyncs :
    effectCmd false true false = (.failed, ["commit_refused", "divergence_guard"]) := rfl

/-! ### GRAPH.EFFECT beside the readers (#4133)

`graph_effect` now tries `apply_beside_readers` first (read lock only, a fork,
`EffectsPayload::apply_beside_readers`, `commit_concurrent`) and falls back to `apply_locked`
(the old path: write lock, `EffectsPayload::apply`, `commit`) when the graph has a Fulltext or
Vector index (`rs`) or the buffer meets an index or constraint record (`NeedsWriteLock`). A
record is `(shared, applies)`: whether `changes_shared_state` holds for it, and whether
`apply_record` accepts it. -/

-- RUST src/commands/effect.rs `apply_locked` [PROVEN] Commands.lockedApply = the pre-#4133 effectCmd body: effect_replicates_iff, effect_refused_resyncs, effectCmd2_eq
/-- The locked apply: every record applies. -/
def lockedApply (recs : List (Bool × Bool)) : Bool := recs.all (·.2)

-- RUST src/commands/effect.rs `apply_beside_readers` [PROVEN] Commands.besideApply/effectCmd2 (#4133): besideApply_some, effectCmd2_eq, effect2_stale, effect2_needs_lock
/-- `apply_effects_beside_readers` on the record stream: `none` is `NeedsWriteLock` (a shared
record met before any refusal), `some ok` the apply's own verdict. -/
def besideApply : List (Bool × Bool) → Option Bool
  | [] => some true
  | (sh, ok) :: rest => if sh then none else if !ok then some false else besideApply rest

/-- `graph_effect` since #4133. `rs`: `apply_beside_readers`' own check, before it forks, that the
graph has a Fulltext or Vector index (on the main thread nothing changes it until the commit).
`stale`: `commit_concurrent`'s refusal (another version published since the fork). -/
def effectCmd2 (empty rs stale valid : Bool) (recs : List (Bool × Bool)) : EffOut × List String :=
  if empty then (.okNoop, [])
  else
    let beside : Option (EffOut × List String) :=
      if rs then none
      else (besideApply recs).map fun ok =>
        if !ok then (.failed, ["divergence_guard"])
        else if stale then (.failed, ["commit_refused", "divergence_guard"])
        else effectCmd false true valid
    match beside with
    | some r => r
    | none => effectCmd false (lockedApply recs) valid

/-- When the beside-readers apply gives a verdict, it is the locked apply's. -/
theorem besideApply_some (recs : List (Bool × Bool)) (b : Bool) (h : besideApply recs = some b) :
    b = lockedApply recs := by
  induction recs with
  | nil => simp [besideApply] at h; simp [lockedApply, h]
  | cons r rest ih =>
    obtain ⟨sh, ok⟩ := r
    cases sh <;> cases ok <;> simp_all [besideApply, lockedApply]

/-- **GRAPH.EFFECT answers as before** (#4133): whichever path applies it, a buffer is
applied, committed and replicated, or refused through the divergence guard, exactly as the
locked apply of `effectCmd` does, unless `commit_concurrent` refuses it as stale. On the main
thread, holding the GIL, nothing else publishes between the fork and that commit, and a
Fulltext or Vector index can only appear through a command run there, so `stale` is false. -/
theorem effectCmd2_eq (empty rs valid : Bool) (recs : List (Bool × Bool)) :
    effectCmd2 empty rs false valid recs = effectCmd empty (lockedApply recs) valid := by
  unfold effectCmd2
  cases empty
  · cases rs
    · cases hb : besideApply recs with
      | none => simp [hb]
      | some b =>
        have := besideApply_some recs b hb
        subst this
        cases hl : lockedApply recs <;> simp [hb, hl, effectCmd]
    · simp
  · simp [effectCmd]

/-- So it replicates exactly when the buffer is non-empty, every record applies and the
version validates (`effect_replicates_iff`). -/
theorem effect2_replicates_iff (e rs v : Bool) (recs : List (Bool × Bool)) :
    "replicate" ∈ (effectCmd2 e rs false v recs).2 ↔ e = false ∧ lockedApply recs = true ∧ v = true := by
  rw [effectCmd2_eq]; exact effect_replicates_iff _ _ _

/-- An index or constraint record, met before any refusal, sends the whole buffer to the
locked apply; so does a graph with a Fulltext or Vector index. -/
theorem effect2_needs_lock (rs st v : Bool) (recs : List (Bool × Bool)) (hn : besideApply recs = none ∨ rs = true) :
    effectCmd2 false rs st v recs = effectCmd false (lockedApply recs) v := by
  rcases hn with h | h <;> simp [effectCmd2, h]

/-- A stale concurrent commit is reported as divergence (never on the main thread, see
`effectCmd2_eq`). -/
theorem effect2_stale (v : Bool) (recs : List (Bool × Bool)) (h : besideApply recs = some true) :
    effectCmd2 false false true v recs = (.failed, ["commit_refused", "divergence_guard"]) := by
  simp [effectCmd2, h]

/-! ## GRAPH.EXPLAIN -/

-- RUST src/commands/explain.rs `explain` [PROVEN] Commands.explainLine: explainLine_indent
/-- One plan line: four spaces per depth. -/
def explainLine (depth : Nat) (op : String) : String := String.ofList (List.replicate (depth * 4) ' ') ++ op

theorem explainLine_indent (d : Nat) (op : String) :
    (explainLine d op).toList.take (d * 4) = List.replicate (d * 4) ' ' := by
  simp [explainLine]

/-- `graph_explain`: missing graph → empty-key error; inline → reply now; else spawn. -/
inductive ExOut | emptyKey | inline | spawned
  deriving DecidableEq
-- RUST src/commands/explain.rs `graph_explain` [PROVEN] Commands.explainCmd/explainCmdA: explain_missing, explain_inline, explain_flags_first, explain_flags_ok; QueryArgs.explainFront (parse_query_flags, explain.rs:65): four_commands_share
def explainCmd (isGraph inline : Bool) : ExOut :=
  if !isGraph then .emptyKey else if inline then .inline else .spawned

theorem explain_missing (i : Bool) : explainCmd false i = .emptyKey := rfl
theorem explain_inline : explainCmd true true = .inline := rfl

/-! ## GRAPH.INFO -/

def lower (s : String) : String := String.ofList (s.toList.map Char.toLower)

-- RUST src/commands/info.rs `graph_info` [PROVEN] Commands.infoSections: info_all, info_unknown_only, info_case
/-- Which sections are requested: none named → all; unknown names ignored. -/
def infoSections (args : List String) : Bool × Bool × Bool :=
  let all := args.isEmpty
  let has (n : String) := args.any fun a => lower a == n
  (all || has "runningqueries", all || has "waitingqueries", all || has "objectpool")

theorem info_all : infoSections [] = (true, true, true) := rfl
theorem info_unknown_only : infoSections ["foo"] = (false, false, false) := by decide
theorem info_case : infoSections ["RunningQueries"] = (true, false, false) := by decide

-- RUST src/commands/info.rs `format_avg` [PROVEN] Commands.formatAvg: formatAvg_int
/-- `format_avg`: an integral average prints as an integer. -/
def formatAvg {F : Type} (fract : F → Bool) (asInt : F → Int) (show_ : F → String) (x : F) : String :=
  if fract x then toString (asInt x) else show_ x

theorem formatAvg_int {F : Type} (fr : F → Bool) (ai : F → Int) (sh : F → String) (x : F)
    (h : fr x = true) : formatAvg fr ai sh x = toString (ai x) := by simp [formatAvg, h]

/-! ## GRAPH.LIST -/

-- RUST src/commands/list.rs `c_reply_name` [PROVEN] Commands.cReplyName: cReplyName_nonul
/-- `c_reply_name`: graph names are cut at the first NUL (C's `graph_name`). -/
def cReplyName : List Nat → List Nat
  | [] => []
  | x :: xs => if x = 0 then [] else x :: cReplyName xs

theorem cReplyName_nonul (b : List Nat) : 0 ∉ cReplyName b := by
  induction b with
  | nil => simp [cReplyName]
  | cons x xs ih => unfold cReplyName; split <;> simp_all; omega

/-- One element of a `SCAN` reply as `call_ext` hands it over: a string (any bytes, not
necessarily UTF-8), another reply type, or an error. -/
inductive ScanElem | str (b : List Nat) | other | err
  deriving DecidableEq, Repr

-- RUST src/commands/list.rs `reply_bytes` [PROVEN] Commands.replyBytes: replyBytes_str, replyBytes_nonstr (CallReply string bytes = FFI input)
/-- `reply_bytes`: a string element's bytes, unconverted; anything else is `None`, which
`graph_list` turns into `ERR Failed to list graphs` instead of a panic. -/
def replyBytes : ScanElem → Option (List Nat)
  | .str b => some b
  | _ => none

theorem replyBytes_str (b : List Nat) : replyBytes (.str b) = some b := rfl
theorem replyBytes_nonstr (e : ScanElem) (h : ∀ b, e ≠ .str b) : replyBytes e = none := by
  cases e with
  | str b => exact absurd rfl (h b)
  | other => rfl
  | err => rfl

/-- One `SCAN` page as `graph_list` reads it: each element through `reply_bytes`, its
name through `c_reply_name`; one element that is not a string makes the whole command
`ERR Failed to list graphs` (`none`). -/
def scanPage : List ScanElem → Option (List (List Nat))
  | [] => some []
  | e :: es => (replyBytes e).bind fun b => (scanPage es).map (cReplyName b :: ·)

-- RUST src/commands/list.rs `graph_list` [PROVEN] Commands.scanLoop (each element through replyBytes): scanLoop_nonul, scanLoop_strs, scanPage_nonstr, scanLoop_page_none
/-- `graph_list`'s `SCAN … TYPE graphdata` loop over a finite cursor chain: the names of
every page, in order, or `none` as soon as a page has an element that is not a string.

Taken as given rather than modelled: the arity check (list.rs); the shape of each reply,
an array whose first two elements are the cursor and an array of keys; a reply that is not an
array, or lacks those two, is also `ERR Failed to list graphs` (:86-92); a
`SCAN` error reply, passed through as the server's own error (:86); the cursor, read through
`reply_bytes` as well and failing the same way if it is not a string (:96); and termination,
by handing the model the cursor chain as a finite list of pages. -/
def scanLoop : List (List ScanElem) → Option (List (List Nat))
  | [] => some []
  | p :: ps => (scanPage p).bind fun ns => (scanLoop ps).map (ns ++ ·)

theorem scanPage_nonul (p : List ScanElem) : ∀ ns, scanPage p = some ns → ∀ n ∈ ns, 0 ∉ n := by
  induction p with
  | nil => intro ns h; simp [scanPage] at h; subst h; simp
  | cons e es ih =>
    intro ns h n hn
    cases e with
    | str b =>
      simp [scanPage, replyBytes] at h
      cases hs : scanPage es with
      | none => simp [hs] at h
      | some ms =>
        simp [hs] at h
        subst h
        simp only [List.mem_cons] at hn
        rcases hn with rfl | hn
        · exact cReplyName_nonul b
        · exact ih ms hs n hn
    | other => simp [scanPage, replyBytes] at h
    | err => simp [scanPage, replyBytes] at h

/-- No name `GRAPH.LIST` replies holds a NUL. -/
theorem scanLoop_nonul (pages : List (List ScanElem)) :
    ∀ ns, scanLoop pages = some ns → ∀ n ∈ ns, 0 ∉ n := by
  induction pages with
  | nil => intro ns h; simp [scanLoop] at h; subst h; simp
  | cons p ps ih =>
    intro ns h n hn
    cases hp : scanPage p with
    | none => simp [scanLoop, hp] at h
    | some ms =>
      cases hs : scanLoop ps with
      | none => simp [scanLoop, hp, hs] at h
      | some rs =>
        simp [scanLoop, hp, hs] at h
        subst h
        rcases List.mem_append.mp hn with hn | hn
        · exact scanPage_nonul p ms hp n hn
        · exact ih rs hs n hn

theorem scanPage_strs (bs : List (List Nat)) :
    scanPage (bs.map ScanElem.str) = some (bs.map cReplyName) := by
  induction bs with
  | nil => rfl
  | cons b bs ih => simp [scanPage, replyBytes, ih]

/-- Pages of strings, any bytes: the reply is every key cut at its first NUL, page by
page — the key's bytes, never a lossy or failed conversion of them. -/
theorem scanLoop_strs (pages : List (List (List Nat))) :
    scanLoop (pages.map (List.map ScanElem.str)) = some (pages.map (List.map cReplyName)).flatten := by
  induction pages with
  | nil => rfl
  | cons p ps ih => simp [scanLoop, scanPage_strs, ih]

theorem scanPage_nonstr (e : ScanElem) (he : ∀ b, e ≠ .str b) :
    ∀ p : List ScanElem, e ∈ p → scanPage p = none := by
  intro p
  induction p with
  | nil => intro h; simp at h
  | cons x xs ih =>
    intro h
    simp only [List.mem_cons] at h
    rcases h with rfl | h
    · cases e with
      | str b => exact absurd rfl (he b)
      | other => simp [scanPage, replyBytes]
      | err => simp [scanPage, replyBytes]
    · cases x with
      | str b => simp [scanPage, replyBytes, ih h]
      | other => simp [scanPage, replyBytes]
      | err => simp [scanPage, replyBytes]

/-- A page that fails fails the whole listing (`ERR Failed to list graphs`), never a
partial reply. -/
theorem scanLoop_page_none (p : List ScanElem) (hp : scanPage p = none) :
    ∀ pages : List (List ScanElem), p ∈ pages → scanLoop pages = none := by
  intro pages
  induction pages with
  | nil => intro h; simp at h
  | cons q qs ih =>
    intro h
    simp only [List.mem_cons] at h
    rcases h with rfl | h
    · simp [scanLoop, hp]
    · cases hq : scanPage q with
      | none => simp [scanLoop, hq]
      | some ns => simp [scanLoop, hq, ih h]

/-! ## GRAPH.MEMORY -/

def MB : Nat := 2^20

/-- `up_to_nul` (`graph_core.rs`): the text before the first NUL, as C's `%s` prints it. -/
def upToNul (s : String) : String := String.ofList (s.toList.takeWhile (· ≠ '\x00'))

-- RUST src/commands/memory.rs `graph_memory` [PROVEN] Commands.memArgs: memArgs_default, memArgs_samples (SAMPLES 0 accepted, #3053), memArgs_samples_err, memArgs_subcmd_err, memArgs_kw_err (C error texts, PR #3257)
/-- `graph_memory` argument handling (`memory.rs`): arity 2 or 4, `USAGE`, optional
`SAMPLES n` with any non-negative `n` (#3053, `fe619ac5f`: `parse::<u64>`, `try_into` →
`unwrap_or(usize::MAX)`, the identity on 64-bit), default 100. `parse` is `str::parse::<u64>`.
The clamp to `1..=10000` happens later, in `memory_usage_report`. Since PR #3257 the error
texts are C's (`Graph_Memory`, cmd_memory.c): the bad word is echoed up to its first NUL, and
the `SAMPLES` count error has no `ERR ` prefix. -/
def memArgs (parse : String → Option Nat) (args : List String) : Except String Nat :=
  match args with
  | [sub, _key] =>
    if up sub = "USAGE" then .ok 100
    else .error ("ERR unknown subcommand '" ++ upToNul sub ++ "'. expecting GRAPH.MEMORY USAGE <key>")
  | [sub, _key, kw, cnt] =>
    if up sub ≠ "USAGE" then
      .error ("ERR unknown subcommand '" ++ upToNul sub ++ "'. expecting GRAPH.MEMORY USAGE <key>")
    else if up kw ≠ "SAMPLES" then
      .error ("ERR unknown subcommand '" ++ upToNul kw ++
        "'. expecting GRAPH.MEMORY USAGE <key> SAMPLES <x>")
    else match parse cnt with
      | some n => .ok n
      | none => .error "SAMPLES must be a non-negative integer"
  | _ => .error "wrong arity"

theorem memArgs_default (p : String → Option Nat) (k : String) : memArgs p ["usage", k] = .ok 100 := by
  simp [memArgs]; decide

/-- **#3053**: `SAMPLES n` is exactly what `parse::<u64>` yields — `SAMPLES 0` included (C
accepts it too; historical: at 2c874022a `memArgs_pos` proved every accepted count `≥ 1`). -/
theorem memArgs_samples (p : String → Option Nat) (k cnt : String) (n : Nat) (h : p cnt = some n) :
    memArgs p ["USAGE", k, "SAMPLES", cnt] = .ok n := by
  have h1 : up "USAGE" = "USAGE" := by decide
  have h2 : up "SAMPLES" = "SAMPLES" := by decide
  simp [memArgs, h, h1, h2]

/-- PR #3257: C's text, no `ERR ` prefix (historical: `"ERR SAMPLES must be …"` before). -/
theorem memArgs_samples_err (p : String → Option Nat) (k cnt : String) (h : p cnt = none) :
    memArgs p ["USAGE", k, "SAMPLES", cnt] = .error "SAMPLES must be a non-negative integer" := by
  have h1 : up "USAGE" = "USAGE" := by decide
  have h2 : up "SAMPLES" = "SAMPLES" := by decide
  simp [memArgs, h, h1, h2]

/-- PR #3257: an unknown subcommand is echoed back (up to its first NUL), as C does. -/
theorem memArgs_subcmd_err (p : String → Option Nat) (sub k : String) (rest : List String)
    (hs : up sub ≠ "USAGE") (hr : rest = [] ∨ rest.length = 2) :
    memArgs p (sub :: k :: rest) =
      .error ("ERR unknown subcommand '" ++ upToNul sub ++ "'. expecting GRAPH.MEMORY USAGE <key>") := by
  rcases hr with rfl | hr
  · simp [memArgs, hs]
  · match rest, hr with
    | [kw, cnt], _ => simp [memArgs, hs]

/-- PR #3257: a third word other than `SAMPLES` is echoed back, as C does. -/
theorem memArgs_kw_err (p : String → Option Nat) (k kw cnt : String) (hk : up kw ≠ "SAMPLES") :
    memArgs p ["USAGE", k, kw, cnt] =
      .error ("ERR unknown subcommand '" ++ upToNul kw ++
        "'. expecting GRAPH.MEMORY USAGE <key> SAMPLES <x>") := by
  have h1 : up "USAGE" = "USAGE" := by decide
  simp [memArgs, h1, hk]

-- The exact lines `tests/flow/test_memory_usage.py` reads off the wire.
example : memArgs (fun _ => none) ["FOO", "g"] =
    .error "ERR unknown subcommand 'FOO'. expecting GRAPH.MEMORY USAGE <key>" := by decide
example : memArgs (fun _ => none) ["USAGE", "g", "FOO", "3"] =
    .error "ERR unknown subcommand 'FOO'. expecting GRAPH.MEMORY USAGE <key> SAMPLES <x>" := by decide

/-- `memory_report`: each component floored to MB separately; the total is their sum. -/
structure Mem where
  labels : Nat
  rels : Nat
  nodeBlock : Nat
  unlabeled : Nat
  edgeBlock : Nat
  indices : Nat
  byLabel : List Nat
  byType : List Nat

def memFields (m : Mem) : List Nat :=
  [m.labels / MB, m.rels / MB, m.nodeBlock / MB, m.unlabeled / MB, m.edgeBlock / MB, m.indices / MB]
    ++ m.byLabel.map (· / MB) ++ m.byType.map (· / MB)

-- RUST src/commands/memory.rs `memory_report` [PROVEN] Commands.memTotal/memFields: memTotal_sum
def memTotal (m : Mem) : Nat :=
  m.indices / MB + m.nodeBlock / MB + m.unlabeled / MB + m.edgeBlock / MB + m.labels / MB
    + (m.byLabel.map (· / MB)).sum + (m.byType.map (· / MB)).sum + m.rels / MB

/-- The reported total is exactly the sum of the reported parts. -/
theorem memTotal_sum (m : Mem) : memTotal m = (memFields m).sum := by
  simp [memTotal, memFields]; omega

-- RUST src/commands/memory.rs `c_schema_name` [PROVEN] Commands.cSchemaName = cReplyName: cReplyName_nonul
/-- `c_schema_name`: schema names cut at NUL, like `c_reply_name`. -/
def cSchemaName (b : List Nat) : List Nat := cReplyName b

/-! ## GRAPH.SLOWLOG -/

inductive SlOut | wrongArity | emptyKey | reset | unknownSub | reply
  deriving DecidableEq

-- RUST src/commands/slowlog.rs `graph_slowlog` [PROVEN] Commands.slowlogCmd: slowlog_reset_ci
def slowlogCmd (args : List String) (isGraph : Bool) : SlOut :=
  if args.length < 1 ∨ args.length > 2 then .wrongArity
  else if !isGraph then .emptyKey
  else match args with
    | [_, sub] => if up sub = "RESET" then .reset else .unknownSub
    | _ => .reply

theorem slowlog_reset_ci : slowlogCmd ["g", "reset"] true = .reset := by decide

/-! ## GRAPH.UDF -/

inductive Udf | load (replace : Bool) (lib code : String) | delete (lib : String) | flush
  | list (filter : Option String) (withCode : Bool)
  deriving DecidableEq, Repr

def udfLoadParse : List String → Except String Udf
  | [] => .error "ERR wrong number of arguments for 'GRAPH.UDF LOAD' command"
  | [first] => if up first = "REPLACE" then .error "ERR wrong number of arguments for 'GRAPH.UDF LOAD' command"
               else .error "ERR wrong number of arguments for 'GRAPH.UDF LOAD' command"
  | first :: a :: rest =>
    if up first = "REPLACE" then
      match rest with
      | [code] => .ok (.load true a code)
      | [] => .error "ERR wrong number of arguments for 'GRAPH.UDF LOAD' command"
      | x :: _ => .error ("Unknown option given: '" ++ x ++ "'")
    else match rest with
      | [] => .ok (.load false first a)
      | x :: _ => .error ("Unknown option given: '" ++ x ++ "'")

/-- udf.rs (#3263, e860645bb): after the option parse, an empty library name and then an
empty script are refused (before it, `LOAD "" code` registered functions named `.f` that no
query can call: W5-udf-4). -/
def udfLoadCheck : Udf → Except String Udf
  | .load r lib code =>
    if lib = "" then .error "empty lib name"
    else if code = "" then .error "empty script"
    else .ok (.load r lib code)
  | u => .ok u

-- RUST src/commands/udf.rs `udf_load` [PROVEN] Commands.udfLoadArgs: udf_load_plain, udf_load_replace
/-- `udf_load`'s argument handling (udf.rs). -/
def udfLoadArgs (args : List String) : Except String Udf :=
  (udfLoadParse args).bind udfLoadCheck

-- RUST src/commands/udf.rs `udf_list` [PROVEN] Commands.udfListArgs: udf_list_two_filters, udf_list_withcode_anywhere, udf_list_dotless_i_filter
def udfListArgs : List String → Option String → Bool → Except String Udf
  | [], f, w => .ok (.list f w)
  | s :: rest, f, w =>
    if up s = "WITHCODE" then udfListArgs rest f true
    else match f with
      | some _ => .error ("Unknown option given: '" ++ s ++ "'")
      | none => udfListArgs rest (some s) w

-- RUST src/commands/udf.rs `graph_udf` [PROVEN] Commands.udfCmd: udf_unknown, udf_dotless_i_unknown
-- RUST src/commands/udf.rs `udf_delete` [PROVEN] Commands.udfCmd DELETE: udf_delete_one, udf_delete_extra
-- RUST src/commands/udf.rs `udf_flush` [PROVEN] Commands.udfCmd FLUSH: udf_flush_noargs
def udfCmd (args : List String) : Except String Udf :=
  match args with
  | [] | [_] => .error "wrong arity"
  | _ :: sub :: rest =>
    if up sub = "LOAD" then udfLoadArgs rest
    else if up sub = "DELETE" then
      (match rest with
       | [lib] => .ok (.delete lib)
       | _ => .error "ERR wrong number of arguments for 'GRAPH.UDF DELETE' command")
    else if up sub = "FLUSH" then
      (match rest with
       | [] => .ok .flush
       | _ => .error "ERR wrong number of arguments for 'GRAPH.UDF FLUSH' command")
    else if up sub = "LIST" then udfListArgs rest none false
    else .error ("Unknown UDF subcommand: " ++ sub)

theorem udf_load_plain : udfCmd ["GRAPH.UDF", "load", "lib", "code"] = .ok (.load false "lib" "code") := by decide
theorem udf_load_replace : udfCmd ["GRAPH.UDF", "LOAD", "replace", "lib", "code"] = .ok (.load true "lib" "code") := by decide
theorem udf_list_two_filters : udfCmd ["GRAPH.UDF", "LIST", "a", "b"] = .error "Unknown option given: 'b'" := by decide
theorem udf_list_withcode_anywhere : udfCmd ["GRAPH.UDF", "LIST", "WITHCODE", "a"] = .ok (.list (some "a") true) := by decide

/-- **Fixed by #3263**: an accepted LOAD names a non-empty library and has a non-empty script. -/
theorem udfLoad_nonempty (args : List String) (r : Bool) (l c : String)
    (h : udfLoadArgs args = .ok (.load r l c)) : l ≠ "" ∧ c ≠ "" := by
  unfold udfLoadArgs at h
  cases hp : udfLoadParse args with
  | error e => simp [hp, Except.bind] at h
  | ok u =>
    simp only [hp, Except.bind] at h
    cases u with
    | load r' l' c' =>
      simp only [udfLoadCheck] at h
      by_cases h1 : l' = ""
      · simp [h1] at h
      · by_cases h2 : c' = ""
        · simp [h1, h2] at h
        · simp only [h1, h2, ite_false, Except.ok.injEq, Udf.load.injEq] at h
          obtain ⟨_, rfl, rfl⟩ := h
          exact ⟨h1, h2⟩
    | delete _ => simp [udfLoadCheck] at h
    | flush => simp [udfLoadCheck] at h
    | list _ _ => simp [udfLoadCheck] at h

theorem fixed3263_empty_lib_name :
    udfCmd ["GRAPH.UDF", "LOAD", "", "code"] = .error "empty lib name" ∧
    udfCmd ["GRAPH.UDF", "LOAD", "REPLACE", "", "code"] = .error "empty lib name" := by decide

theorem fixed3263_empty_script :
    udfCmd ["GRAPH.UDF", "LOAD", "lib", ""] = .error "empty script" ∧
    udfCmd ["GRAPH.UDF", "LOAD", "REPLACE", "lib", ""] = .error "empty script" := by decide

theorem udf_delete_one : udfCmd ["GRAPH.UDF", "delete", "lib"] = .ok (.delete "lib") := by decide
theorem udf_delete_extra : (udfCmd ["GRAPH.UDF", "DELETE", "a", "b"]).toOption = none := by decide
theorem udf_flush_noargs : udfCmd ["GRAPH.UDF", "flush"] = .ok .flush := by decide
theorem udf_unknown : (udfCmd ["GRAPH.UDF", "x"]).toOption = none := by decide

/-- Subcommand names fold ASCII case only: `lıst` (dotless `ı`) is unknown, `list` is LIST. -/
theorem udf_dotless_i_unknown :
    udfCmd ["GRAPH.UDF", "lıst"] = .error "Unknown UDF subcommand: lıst" ∧
    udfCmd ["GRAPH.UDF", "list"] = .ok (.list none false) := by
  decide

/-- `wıthcode` (dotless `ı`) is not `WITHCODE`, so it is taken as the name filter. -/
theorem udf_list_dotless_i_filter :
    udfCmd ["GRAPH.UDF", "LIST", "wıthcode"] = .ok (.list (some "wıthcode") false) := by
  decide

/-! ## GRAPH.COPY: `waitpid` status (`copy.rs`) -/

/-- `i32::trailing_zeros`, as a bounded loop (32 for 0). -/
def tz : Nat → Nat → Nat
  | 0, _ => 0
  | k+1, s => if s % 2 = 1 then 0 else 1 + tz k (s / 2)

theorem tz_ge (j : Nat) : ∀ k s, j ≤ k → (j ≤ tz k s ↔ s % 2^j = 0) := by
  induction j with
  | zero => intros; simp [Nat.mod_one]
  | succ j ih =>
    intro k s hk
    obtain ⟨k', rfl⟩ : ∃ k', k = k' + 1 := ⟨k - 1, by omega⟩
    simp only [tz]
    by_cases hs : s % 2 = 1
    · simp only [hs, ite_true]
      constructor
      · intro h; omega
      · intro h
        have : s % 2 = 0 := by
          have := Nat.mod_mod_of_dvd s (show 2 ∣ 2^(j+1) from ⟨2^j, by rw [Nat.pow_succ]; omega⟩)
          rw [← this, h]
        omega
    · have he : s % 2 = 0 := by omega
      simp only [hs, ite_false]
      rw [show j + 1 ≤ 1 + tz k' (s / 2) ↔ j ≤ tz k' (s / 2) by omega, ih k' (s / 2) (by omega)]
      have hs2 : s = 2 * (s / 2) := by omega
      conv => rhs; rw [hs2, Nat.pow_succ, Nat.mul_comm (2^j) 2, Nat.mul_mod_mul_left]
      omega

/-- `status.trailing_zeros() >= 7` is `WIFEXITED` (`(status & 0x7f) == 0`). -/
theorem exited_iff (s : Nat) : 7 ≤ tz 32 s ↔ s % 128 = 0 := tz_ge 7 32 s (by decide)

def exitCode (s : Nat) : Nat := (s / 256) % 256

/-! ## GRAPH.RESTORE -/

inductive RsOut | wrongArity | notUtf8 | exists_ | decodeErr | ok
  deriving DecidableEq

-- RUST src/commands/restore.rs `graph_restore` [PROVEN] Commands.restoreCmd: restore_no_overwrite; #4120 on_failure on the decode Err only: restoreGuarded, restore_guard_iff_decodeErr (replication Guard.onFailure); payload via BufferedIO.vec_roundtrip/from_slice_past_end_err, Stream.stream_roundtrip/isTagged_vecWrite/stream_cut_vecWrite_err
def restoreCmd (argc : Nat) (utf8 keyTaken decodes : Bool) : RsOut :=
  if argc ≠ 3 then .wrongArity else if !utf8 then .notUtf8
  else if keyTaken then .exists_ else if !decodes then .decodeErr else .ok

/-- A restore never overwrites a key. -/
theorem restore_no_overwrite (u d : Bool) : restoreCmd 3 u true d ≠ .ok := by
  cases u <;> cases d <;> decide

/-- Whether `graph_restore` calls `divergence_guard::on_failure` (#4120): only in the `Err` arm
of `vec_load_graph`, after the arity, UTF-8 and existing-key checks passed (replication
`Guard.onFailure`: a full resync when replicated or replayed, nothing for a client). -/
def restoreGuarded (argc : Nat) (utf8 keyTaken decodes : Bool) : Bool :=
  if argc ≠ 3 then false else if !utf8 then false else if keyTaken then false else !decodes

/-- The guard runs exactly when the reply is the decode error: never on a refused key or a
bad argument, never on success. -/
theorem restore_guard_iff_decodeErr (a : Nat) (u k d : Bool) :
    restoreGuarded a u k d = true ↔ restoreCmd a u k d = .decodeErr := by
  unfold restoreGuarded restoreCmd
  by_cases ha : a ≠ 3 <;> cases u <;> cases k <;> cases d <;> simp [ha]

/-! ## GRAPH.BULK reply text -/

def bulkReply (n e : Nat) : String := toString n ++ " nodes created, " ++ toString e ++ " edges created"
/-- C's text (`bulk_insert.c`): `"%llu nodes created, %llu edges created"`. -/
def cBulkReply (n e : Nat) : String := toString n ++ " nodes created, " ++ toString e ++ " edges created"

/-- **Fixed by #3301 (dd333fe32)**: the success reply names relationships as C does
(`bulk_insert.rs`; both bulk paths). This is `rfl` between two copies of the text, so it
records the wording only; it would not notice a change to the `format!` in `bulk_insert.rs`. -/
theorem bulk_reply_c (n e : Nat) : bulkReply n e = cBulkReply n e := rfl

/-! ## GRAPH.PROFILE / GRAPH.EXPLAIN flags (`QueryArgs.profileFront`, `explainFront`)

Both go through `parse_query_flags` (`profile.rs`,
`explain.rs`). An earlier PROFILE loop silently dropped a garbage
timeout (historical `profile_timeout_garbage`, now `profile_timeout_garbage_rejected`), and EXPLAIN
validated no flags at all. -/

theorem profile_timeout_parsed :
    profileFront 0 (pre ++ [b "timeout", b "10"]) = .ok (some 10) := by decide
theorem profile_timeout_garbage_rejected :
    profileFront 0 (pre ++ [b "TIMEOUT", b "abc"]) = .error .timeoutParse := by decide
theorem profile_other_args_ignored :
    profileFront 0 (pre ++ [b "--compact"]) = .ok none := by decide

/-- `graph_explain` (`explain.rs`): the flags are checked first, then the key. -/
def explainCmdA (tmax : Int) (args : List Bytes) (isGraph inline : Bool) : Except QErr ExOut :=
  (explainFront tmax args).map fun _ => explainCmd isGraph inline

/-- A bad flag is reported before the graph is even looked up (as C). -/
theorem explain_flags_first (tmax : Int) (args : List Bytes) (e : QErr) (g i : Bool)
    (h : parseQueryFlags tmax args = .error e) : explainCmdA tmax args g i = .error e := by
  simp [explainCmdA, explainFront, h, Except.map]

theorem explain_flags_ok (tmax : Int) (args : List Bytes) (r : QFlags) (g i : Bool)
    (h : parseQueryFlags tmax args = .ok r) : explainCmdA tmax args g i = .ok (explainCmd g i) := by
  simp [explainCmdA, explainFront, h, Except.map]

end RedisLayer.Commands
