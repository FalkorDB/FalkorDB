import RedisLayer.TelemetryFreed
import RedisLayer.Serial
/-!
# Module load: configuration table and event handlers (`src/module_init.rs`, `src/lib.rs`)

Load-time configuration has one source: `graph_init`
(`module_init.rs`) collects the arguments (`to_string_lossy`) and calls
`config::apply_module_args`, refusing the load (`Status::Err`) on any error; `lib.rs` sets `module_args_as_configuration: false`, so redismodule-rs no
longer reads them. That function is modelled in `LoadArgs.lean`; `rust_c_same_accept` proves it
accepts exactly what C's `Config_Init` accepts, for arguments with no embedded NUL, no leading
whitespace in a value and no Rust-only name, given `FsOk` (`File::create` agrees with
`access(W_OK)`); `error_applies_nothing` is a separate property (a refused load applies nothing). `graph_init`'s own
work here is "args → `apply_module_args` → `Err` ⇒ `Status::Err`" (`graphInitArgs`).

`table` (the `redis_module!` `configurations:` list, `lib.rs`) still registers the
`graph.*` redis.conf configs; its defaults are checked below.
-/
namespace RedisLayer.ModuleInit

/-- C's configuration names (`config.c`). -/
def documented : List String :=
  ["TIMEOUT", "TIMEOUT_DEFAULT", "TIMEOUT_MAX", "CACHE_SIZE", "ASYNC_DELETE", "THREAD_COUNT",
   "RESULTSET_SIZE", "OMP_THREAD_COUNT", "VKEY_MAX_ENTITY_COUNT", "MAX_QUEUED_QUERIES",
   "QUERY_MEM_CAPACITY", "DELTA_MAX_PENDING_CHANGES", "NODE_CREATION_BUFFER", "CMD_INFO",
   "MAX_INFO_QUERIES", "EFFECTS_THRESHOLD", "DELAY_INDEXING", "IMPORT_FOLDER", "TEMP_FOLDER",
   "JS_HEAP_SIZE", "JS_STACK_SIZE", "WRITE_LOCK_POLL_INTERVAL"]

inductive Kind | i64 (dflt lo hi : Int) | str (dflt : String) | bool (dflt : Bool)
  deriving DecidableEq, Repr

/-- `redis_module!` `configurations:` (`lib.rs`): the `graph.*` redis.conf configs.
`VKEY_MAX_ENTITY_COUNT` is `0..i64::MAX` since #3419 (`8621212fc`; was `1..1073741824`). -/
def table : List (String × Kind) :=
  [("CACHE_SIZE", .i64 25 0 1000), ("THREAD_COUNT", .i64 0 0 1024),
   ("INDEX_WORKER_THREADS", .i64 0 0 1024), ("NODE_CREATION_BUFFER", .i64 16384 0 1073741824),
   ("VKEY_MAX_ENTITY_COUNT", .i64 100000 0 9223372036854775807), ("JS_HEAP_SIZE", .i64 268435456 0 4294967296),
   ("JS_STACK_SIZE", .i64 1048576 0 4294967296),
   ("IMPORT_FOLDER", .str "/var/lib/FalkorDB/import/"), ("TEMP_FOLDER", .str "/tmp"),
   ("CMD_INFO", .bool true), ("DELAY_INDEXING", .bool false),
   ("INDEX_BUILD_THREAD_COUNT", .i64 4 1 1024)]   -- #3585, `IMMUTABLE`; 4 since #4321

/-- Table defaults lie inside their declared bounds. -/
def defaultOk : Kind → Bool
  | .i64 d lo hi => decide (lo ≤ d ∧ d ≤ hi)
  | _ => true

theorem table_defaults_in_range : table.all (fun e => defaultOk e.2) = true := by decide

/-! ## `graph_init` -/

-- RUST src/module_init.rs `graph_init` [PROVEN] ModuleInit.graphInitHead (set_main_thread, banner::print #3973, set_hook, then args → apply_module_args; Err ⇒ Status::Err): graphInit_banner_first, graphInitArgs_refuses; LoadArgs.rust_c_same_accept; table_defaults_in_range
/-- `graph_init`'s first steps (`module_init.rs`): `set_main_thread`, then `banner::print`
(#3973, before anything can fail), then the panic hook, then the argument step: any
`apply_module_args` error is logged and refuses the load; otherwise initialisation continues.
Returns the steps done and whether the load went on. -/
def graphInitHead {ε α : Type} (applyArgs : Except ε α) : List String × Bool :=
  let pre := ["set_main_thread", "banner::print", "set_hook", "apply_module_args"]
  match applyArgs with
  | .ok _ => (pre, true)
  | .error _ => (pre ++ ["log_warning"], false)

/-- The argument step alone: refused iff `apply_module_args` failed. -/
def graphInitArgs {ε α : Type} (applyArgs : Except ε α) : Bool :=
  (graphInitHead applyArgs).2

theorem graphInitArgs_refuses {ε α : Type} (e : ε) : graphInitArgs (.error e : Except ε α) = false := rfl
theorem graphInitArgs_ok {ε α : Type} (a : α) : graphInitArgs (.ok a : Except ε α) = true := rfl

/-- The banner is printed on every load, including one the arguments then refuse, and before the
arguments are applied. -/
theorem graphInit_banner_first {ε α : Type} (r : Except ε α) :
    "banner::print" ∈ (graphInitHead r).1 ∧
    (graphInitHead r).1.take 2 = ["set_main_thread", "banner::print"] := by
  cases r <;> simp [graphInitHead]

/-! ## Event handlers -/

-- RUST src/module_init.rs `on_role_change` [PROVEN] ModuleInit.onRoleChange (no replica flag since #3844): onRoleChange_promote, onRoleChange_demote
/-- `on_role_change`: sticky consumer latch, promotion work. Since #3844 it no
longer sets a replica flag (telemetry does not ask about the role). -/
def onRoleChange (subevent : Nat) : Bool × Bool :=
  (true, subevent == 0)

theorem onRoleChange_promote : onRoleChange 0 = (true, true) := rfl
theorem onRoleChange_demote : onRoleChange 1 = (true, false) := rfl

-- RUST src/module_init.rs `on_replica_change` [PROVEN] ModuleInit.onReplicaChange: onReplicaChange_latches
/-- `on_replica_change`: always latches. -/
def onReplicaChange (_subevent : Nat) : Bool := true

theorem onReplicaChange_latches (s : Nat) : onReplicaChange s = true := rfl

-- RUST src/module_init.rs `on_loading` [PROVEN] ModuleInit.onLoading/onLoadingClearsDecode: onLoading_only_end; #4341 FAILED (4) also clears DECODE_STATE (a half-decoded graph is not picked up by the next load): onLoadingClearsDecode_only_failed, onLoading_clears_decode_state
/-- `on_loading`: finalize pending graphs and virtual-key cleanup after `ENDED` (3) or `FAILED` (4). -/
def onLoading (subevent : Nat) : Bool := subevent == 3 || subevent == 4
theorem onLoading_only_end (s : Nat) : onLoading s = true ↔ s = 3 ∨ s = 4 := by
  simp [onLoading]

/-- `on_loading` (#4341): `DECODE_STATE.lock().clear()` on `FAILED` (4) only. -/
def onLoadingClearsDecode (subevent : Nat) : Bool := subevent == 4

/-- The last step of `on_loading`: the clear, applied to `ds`, the decode state
`finalize_pending_graphs` and `delete_stale_virtual_keys` left (those two steps, which run
first on `ENDED` and `FAILED`, are not modelled here). -/
def onLoadingDecode {P H F} (subevent : Nat) (ds : Serial.DS P H F) : Serial.DS P H F :=
  if onLoadingClearsDecode subevent then ds.clear else ds

theorem onLoadingClearsDecode_only_failed (s : Nat) : onLoadingClearsDecode s = true ↔ s = 4 := by
  simp [onLoadingClearsDecode]

/-- After a failed load the decode state is empty again, as at start-up; on any other subevent
(`ENDED` included) the clear step leaves it as the earlier steps left it. -/
theorem onLoading_clears_decode_state {P H F} (s : Nat) (ds : Serial.DS P H F) :
    onLoadingDecode s ds = (if s = 4 then Serial.DS.new else ds) := by
  by_cases h : s = 4 <;> simp [onLoadingDecode, onLoadingClearsDecode, h, Serial.DS.clear_eq_new]

-- RUST src/module_init.rs `on_flush` [PROVEN] ModuleInit.onFlush (#3424: FLUSHDB_START unregisters the flushed db's graphs, GraphCore.flush; FLUSH_IN_PROGRESS gone): onFlush_start, onFlush_end, onFlush_db, onFlush_null
/-- `on_flush`: on `REDISMODULE_SUBEVENT_FLUSHDB_START` (0) with flush info, the graphs of the
flushed database (`dbnum`, `-1` for all) leave the registry (`unregister_flushed_graphs`),
before any of them is freed (see `Telemetry.flushed_freed_queues_nothing`); `..._END` (1) and
a null `data` do nothing. -/
def onFlush (r : GraphCore.Reg) (subevent : Nat) (dataNull : Bool) (dbnum : Int) : GraphCore.Reg :=
  if subevent ≠ 0 ∨ dataNull then r
  else GraphCore.flush r (if dbnum = -1 then none else some dbnum.toNat)
/-- `FLUSHALL`: nothing stays registered. -/
theorem onFlush_start (r : GraphCore.Reg) : onFlush r 0 false (-1) = [] := rfl
theorem onFlush_end (r : GraphCore.Reg) (n : Bool) (d : Int) : onFlush r 1 n d = r := by
  simp [onFlush]
/-- `FLUSHDB` of `d`: exactly that database's graphs go. -/
theorem onFlush_db (r : GraphCore.Reg) (d : Nat) : onFlush r 0 false (d : Int) = GraphCore.flush r (some d) := by
  simp [onFlush]
theorem onFlush_null (r : GraphCore.Reg) (s : Nat) (d : Int) : onFlush r s true d = r := by
  simp [onFlush]

-- RUST src/module_init.rs `on_shutdown` [PROVEN] ModuleInit.onShutdown (online_build::stop unconditional since #3751 removed the feature gate): onShutdown_flusher_first, onShutdown_builder_before_pool, onShutdown_no_teardown_under_a_left_worker, onShutdown_all_exited
/-- `on_shutdown`: the teardown order. The telemetry flusher stops first, then the native index
builder (`online_build::stop`, unconditional since the `index-falkordb` feature gate was removed),
then the pool; GraphBLAS and RediSearch are torn down only if every builder worker exited
(`builderExited`, what `online_build::stop` returns): one left behind may still read or free a
graph version. -/
def onShutdown (builderExited : Bool) : List String :=
  ["telemetry::shutdown_flusher_thread", "online_build::stop", "threadpool::shutdown"] ++
  (if builderExited then ["matrix::shutdown", "RediSearch_CleanupModule"] else [])
theorem onShutdown_flusher_first (b : Bool) :
    (onShutdown b).head? = some "telemetry::shutdown_flusher_thread" := by
  cases b <;> rfl
/-- The builder is stopped before the pool. -/
theorem onShutdown_builder_before_pool (b : Bool) :
    (onShutdown b).take 3 =
      ["telemetry::shutdown_flusher_thread", "online_build::stop", "threadpool::shutdown"] := by
  cases b <;> rfl
/-- GraphBLAS is torn down only once no builder worker is left: never under one still running. -/
theorem onShutdown_no_teardown_under_a_left_worker :
    "matrix::shutdown" ∉ onShutdown false := by decide
theorem onShutdown_all_exited :
    onShutdown true = ["telemetry::shutdown_flusher_thread", "online_build::stop",
      "threadpool::shutdown", "matrix::shutdown", "RediSearch_CleanupModule"] := rfl

-- RUST src/module_init.rs `on_fork_child` [PROVEN] ModuleInit.forkChildAborts: fork_gc_never_aborts, fork_all_synced
/-- `on_fork_child`: abort iff this is the main-thread (BGSAVE) fork and some
graph is not fully synced. -/
def forkChildAborts (mainThread : Bool) (synced : List Bool) : Bool :=
  mainThread && synced.any (! ·)
theorem fork_gc_never_aborts (s : List Bool) : forkChildAborts false s = false := rfl
theorem fork_all_synced (s : List Bool) (h : ∀ b ∈ s, b = true) : forkChildAborts true s = false := by
  simp only [forkChildAborts, Bool.true_and]
  rw [List.any_eq_false]; intro b hb; simp [h b hb]

-- RUST src/module_init.rs `enforce_pending_constraints_after_promotion` [PROVEN] ModuleInit.pendingPerGraph (registry entries' (name, graph), #3424): pending_only_uc
/-- `enforce_pending_constraints_after_promotion`: per registered graph, the
constraints still under construction; graphs with none are skipped. -/
def pendingPerGraph {G C} (underConstruction : C → Bool) (graphs : List (G × List C)) : List (G × List C) :=
  (graphs.map fun (g, cs) => (g, cs.filter underConstruction)).filter (fun p => !p.2.isEmpty)

theorem pending_only_uc {G C} (u : C → Bool) (gs : List (G × List C)) :
    ∀ p ∈ pendingPerGraph u gs, p.2 ≠ [] ∧ ∀ c ∈ p.2, u c := by
  intro p hp
  unfold pendingPerGraph at hp
  rw [List.mem_filter] at hp
  obtain ⟨hm, hne⟩ := hp
  rw [List.mem_map] at hm
  obtain ⟨⟨g, cs⟩, _, rfl⟩ := hm
  refine ⟨fun e => ?_, fun c hc => (List.mem_filter.1 hc).2⟩
  simp only at e
  obtain ⟨x, hx, hu⟩ := (by simpa using hne : ∃ x, x ∈ cs ∧ u x = true)
  have : x ∈ cs.filter u := List.mem_filter.2 ⟨hx, hu⟩
  rw [e] at this; simp at this

/-! ## `on_keyspace_event`, `relocate_graph_at_key`, `on_swapdb` (#2782)

The registry follows the graph's *value*: on `rename_to` / `move_to` the key now holds the
moved value, in the database `ctx` has selected (`db`), and `relocate_graph_at_key` moves the
registry entry of that value's graph id (`val`: `none` for a missing key, a key of another
type, or a null value) to the key, answering where it was. `rename_from` and `move_from` do
nothing. `deleted` records the `(db, graph name)` whose telemetry stream is deleted if it is
a stream (`delete_stream_if_stream`, `delete_stream_in_db`). -/

structure KS where
  registry : GraphCore.Reg
  deleted : List (Nat × List Char)

-- RUST src/module_init.rs `relocate_graph_at_key` [PROVEN] ModuleInit.relocAtKey (GraphCore.relocate of the value's graph id): rename_pair, move_to_moves, rename_to_alone, move_to_plain
/-- `relocate_graph_at_key`. -/
def relocAtKey (reg : GraphCore.Reg) (db : Nat) (key : List Char) (val : Option Nat) :
    GraphCore.Reg × Option (Nat × List Char) :=
  match val with
  | some g => GraphCore.relocate reg g db key
  | none => (reg, none)

-- RUST src/module_init.rs `on_keyspace_event` [PROVEN] ModuleInit.onKeyspace (#3424: rename_to/move_to relocate by graph id): from_events_noop, rename_to_alone, rename_pair, move_to_moves, move_to_plain, other_event
def onKeyspace (s : KS) (event : String) (db : Nat) (key : List Char) (val : Option Nat) : KS :=
  if event = "rename_to" then
    match relocAtKey s.registry db key val with
    | (r, some (odb, old)) =>
      ⟨r, if GraphCore.nameIsShared r odb old then s.deleted else s.deleted ++ [(db, old)]⟩
    | (r, none) => ⟨r, s.deleted⟩
  else if event = "move_to" then
    match relocAtKey s.registry db key val with
    | (r, some (sdb, sname)) =>
      ⟨r, if sdb ≠ db ∧ GraphCore.nameIsShared r sdb sname = false then s.deleted ++ [(sdb, sname)]
          else s.deleted⟩
    | (r, none) => ⟨r, s.deleted⟩
  else s

/-- `rename_from` and `move_from` change nothing: the old place comes from the registry entry
found by the value. -/
theorem from_events_noop (s : KS) (db : Nat) (k : List Char) (v : Option Nat) :
    onKeyspace s "rename_from" db k v = s ∧ onKeyspace s "move_from" db k v = s := by
  simp [onKeyspace]

/-- `rename_to` of a key that holds no registered graph (a plain key, whatever its name)
changes nothing: no registry entry moves, no stream is deleted. -/
theorem rename_to_alone (s : KS) (db : Nat) (k : List Char) (v : Option Nat)
    (h : ∀ g, v = some g → s.registry.get g = none) : onKeyspace s "rename_to" db k v = s := by
  unfold onKeyspace relocAtKey
  cases v with
  | none => simp
  | some g => simp [GraphCore.relocate_absent _ _ _ _ (h g rfl)]

/-- A full RENAME of a registered graph re-keys its entry to the new key and deletes the
stream of the old name — unless a graph is registered under that name again. -/
theorem rename_pair (s : KS) (db : Nat) (a b : List Char) (g : Nat) (v0 : Option Nat) (e : GraphCore.Ent)
    (h : s.registry.get g = some e) :
    let s' := onKeyspace (onKeyspace s "rename_from" db a v0) "rename_to" db b (some g)
    s'.registry.get g = some ⟨g, db, b⟩ ∧
    s'.deleted = (if GraphCore.nameIsShared s'.registry e.db e.name then s.deleted
      else s.deleted ++ [(db, e.name)]) := by
  have hm := GraphCore.relocate_moves s.registry g db b e h
  simp only [(from_events_noop s db a v0).1]
  unfold onKeyspace relocAtKey
  simp only [ite_true]
  rw [show GraphCore.relocate s.registry g db b = ((GraphCore.relocate s.registry g db b).1, some (e.db, e.name))
    from by rw [← hm.2]]
  exact ⟨hm.1, rfl⟩

/-- A MOVE re-keys the entry to the destination database, and deletes the source
database's stream when the graph left it and no graph there shares the name. -/
theorem move_to_moves (s : KS) (db : Nat) (k : List Char) (g : Nat) (e : GraphCore.Ent)
    (h : s.registry.get g = some e) :
    let s' := onKeyspace s "move_to" db k (some g)
    s'.registry.get g = some ⟨g, db, k⟩ ∧
    s'.deleted = (if e.db ≠ db ∧ GraphCore.nameIsShared s'.registry e.db e.name = false
      then s.deleted ++ [(e.db, e.name)] else s.deleted) := by
  have hm := GraphCore.relocate_moves s.registry g db k e h
  unfold onKeyspace relocAtKey
  simp only [show ("move_to" = "rename_to") = False from by decide, ite_false, ite_true]
  rw [show GraphCore.relocate s.registry g db k = ((GraphCore.relocate s.registry g db k).1, some (e.db, e.name))
    from by rw [← hm.2]]
  exact ⟨hm.1, rfl⟩

/-- A MOVE of a key that holds no registered graph changes nothing. -/
theorem move_to_plain (s : KS) (db : Nat) (k : List Char) (v : Option Nat)
    (h : ∀ g, v = some g → s.registry.get g = none) : onKeyspace s "move_to" db k v = s := by
  unfold onKeyspace relocAtKey
  cases v with
  | none => simp
  | some g => simp [GraphCore.relocate_absent _ _ _ _ (h g rfl)]

/-- Other events are ignored. -/
theorem other_event (s : KS) (e : String) (db : Nat) (k : List Char) (v : Option Nat)
    (h1 : e ≠ "rename_to") (h2 : e ≠ "move_to") : onKeyspace s e db k v = s := by
  simp [onKeyspace, h1, h2]

-- RUST src/module_init.rs `on_swapdb` [PROVEN] ModuleInit.onSwapdb: onSwapdb_follows, onSwapdb_inv
/-- `on_swapdb`: the registry and the queued stream deletions follow their databases. -/
def onSwapdb (reg : GraphCore.Reg) (q : Telemetry.FQ) (a b : Nat) : GraphCore.Reg × Telemetry.FQ :=
  (GraphCore.swapDbs reg a b, Telemetry.swapQueued q a b)

theorem onSwapdb_follows (reg : GraphCore.Reg) (q : Telemetry.FQ) (a b g : Nat) (e : GraphCore.Ent)
    (h : reg.get g = some e) :
    (onSwapdb reg q a b).1.get g = some { e with db := GraphCore.swapDb a b e.db } := by
  simp [onSwapdb, GraphCore.swapDbs_get, h]

theorem onSwapdb_inv (reg : GraphCore.Reg) (q : Telemetry.FQ) (a b : Nat) (h : q.Inv) :
    (onSwapdb reg q a b).2.Inv := Telemetry.FQ.swapDbs_inv q a b h

-- RUST src/module_init.rs `info_func` [PROVEN] ModuleInit.infoSections: info_normal
/-- `info_func`: nothing unless for a crash report. -/
def infoSections (forCrash : Bool) (running : List String) : List String :=
  if forCrash then "executing commands" :: running else []
theorem info_normal (r : List String) : infoSections false r = [] := rfl

/-! ## `src/config.rs` helpers -/

/-- `u64::next_power_of_two`, searched upward from `p` (fuel-bounded). -/
def npow : Nat → Nat → Nat → Nat
  | 0, p, _ => p
  | k+1, p, n => if n ≤ p then p else npow k (2 * p) n

-- RUST src/config.rs `normalize_node_creation_buffer` [PROVEN] ModuleInit.normalizeNCB: normalizeNCB_ge, normalizeNCB_examples
/-- `normalize_node_creation_buffer`: `max(val, 128).next_power_of_two()`. -/
def normalizeNCB (v : Int) : Nat := npow 64 1 (max v 128).toNat

theorem npow_ge (k p n : Nat) (hp : 1 ≤ p) (hk : n ≤ p * 2^k) : n ≤ npow k p n := by
  induction k generalizing p with
  | zero => simp [npow] at *; omega
  | succ k ih =>
    unfold npow; split
    · assumption
    · apply ih (2 * p) (by omega)
      have e : p * 2^(k+1) = 2 * p * 2^k := by
        rw [Nat.pow_succ, Nat.mul_comm (2^k) 2, ← Nat.mul_assoc, Nat.mul_comm p 2]
      rw [← e]; exact hk

theorem normalizeNCB_ge (v : Int) (h : v ≤ 2^63) : 128 ≤ normalizeNCB v := by
  have := npow_ge 64 1 ((max v 128).toNat) (by decide) (by omega)
  unfold normalizeNCB; omega

theorem normalizeNCB_examples :
    normalizeNCB 0 = 128 ∧ normalizeNCB 129 = 256 ∧ normalizeNCB 16384 = 16384 := by decide

-- RUST src/config.rs `get_thread_count` [PROVEN] ModuleInit.threadCount: threadCount_pos
/-- `get_thread_count`: the configured value, or the machine's parallelism (4 if unknown). -/
def threadCount (cfg : Int) (par : Option Nat) : Int := if cfg > 0 then cfg else (par.getD 4 : Int)
theorem threadCount_pos (c : Int) (p : Option Nat) (hp : ∀ n, p = some n → 0 < n) : 0 < threadCount c p := by
  unfold threadCount; split; · omega
  cases p with
  | none => simp
  | some n => have := hp n rfl; simp; omega

end RedisLayer.ModuleInit
