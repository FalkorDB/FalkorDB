import GraphPersist.RedisType.Db
/-! # Loading keys into the keyspace (redis_type.rs)

| here | there |
| --- | --- |
| `ioKeyName`           | `io_key_name`: NULL name → `b""`, else the key's exact bytes (a `KeyName`, #3424) |
| `MS`, `alloc`, `registerAt` | `GRAPH_REGISTRY` (`reg a` = where graph `a` lives, by its `graph_id`; `register_graph_at` = `registerAt`: the graph previously at that `(db, exact key)` is displaced, #3424), `DECODE_STATE.placeholders`, and the `Arc<RwLock<ThreadedGraph>>` values (`some none` = a placeholder `ThreadedGraph`, `some (some v)` = a loaded graph) |
| `loadWhole`           | `graph_rdb_load`, `LoadedKey::Graph` arm: `register_graph_at(db, key_name, arc)` |
| `loadPartial`         | `graph_rdb_load`, `LoadedKey::Partial` arm |
| `finalizePending`     | `finalize_pending_graphs` + `install_graph` |
| `metaLoad`            | `graphmeta_rdb_load` |
| `ioCacheSize`, `cacheOnLoad` | `io_cache_size`, which every RDB load passes to `rdb_load_graph` |

A key `Nm` here is a `DbKey` (serializers/mod.rs): the database `io_db` reports (`Db.ioDb`)
and the key's name. `placeholders`, `finalized` and `pending` are keyed by it (#3424), and
`register_graph_at` records it as the graph's location; a graph's virtual keys are in its
own database, so all keys of one graph share the database.

`fin` is `DECODE_STATE.finalized[(db, graph_name)]` as the decoder (`Persist.Pending`) leaves
it: `none` after every key but the last of a multi-key graph, the finished graph after the last.

* `load_main_last` / `load_main_first` — whichever position the graph's own key has in
  the load order, after `finalize_pending_graphs` exactly one registry entry is at the
  graph's key, and it is the `Arc` Redis holds under that key, holding the finished graph;
  no virtual key is registered; all placeholders are dropped.
* `load_same_name_two_dbs` — two graphs of one name in two databases are both registered,
  each at its own location (#2782: the name-keyed registry kept only the last).
* `load_same_key_displaces` — loading a graph at a key another graph is registered at (a
  second load into a key, `DEBUG RELOAD` after a non-flushing load) leaves only the new one.
* `cache_size_on_load` — a loaded graph's query cache has the configured `CACHE_SIZE`.
-/
namespace GraphPersist.RedisType

variable {Nm V : Type} [DecidableEq Nm]

-- RUST src/redis_type.rs `io_key_name` [PROVEN] RedisType.ioKeyName (#3424: exact bytes, KeyName::new(..).as_bytes() = the bytes, RedisLayer KeyName.asBytes_new): ioKeyName_spec (GetKeyNameFromIO/StringPtrLen results are inputs)
/-- `io_key_name`: `RedisModule_GetKeyNameFromIO` may return NULL (then `b""`); else the
key's bytes, exactly (a `KeyName`, compared by its bytes — no lossy step). -/
def ioKeyName (raw : Option (List UInt8)) : List UInt8 :=
  match raw with
  | none => []
  | some b => b

theorem ioKeyName_spec : ioKeyName none = [] ∧ ∀ b, ioKeyName (some b) = b := ⟨rfl, fun _ => rfl⟩

/-- Two keys whose bytes differ are two names, whatever their UTF-8 rendering. -/
theorem ioKeyName_inj (a b : List UInt8) (h : ioKeyName (some a) = ioKeyName (some b)) : a = b := h

def fupd {α β : Type} [DecidableEq α] (f : α → β) (a : α) (x : β) : α → β := fun b => if b = a then x else f b

/-- `register_graph_at(db, kn, arc)` = `GraphRegistry::insert`: graph `a` is at `kn`, and a
graph registered at `kn` before is displaced (no longer registered). -/
def registerAt (reg : Nat → Option Nm) (a : Nat) (kn : Nm) : Nat → Option Nm :=
  fun b => if b = a then some kn else if reg b = some kn then none else reg b

/-- Nothing at the key: nothing is displaced. -/
theorem regAt_fresh (reg : Nat → Option Nm) (a : Nat) (kn : Nm) (h : ∀ b, reg b ≠ some kn) :
    registerAt reg a kn = fupd reg a (some kn) := by
  funext b; simp [registerAt, fupd, h b]

structure MS (Nm V : Type) where
  reg : Nat → Option Nm
  ph : Nm → Option Nat
  heap : Nat → Option (Option V)
  next : Nat

/-- `Arc::new(RwLock::new(..))`. -/
def alloc (ms : MS Nm V) (c : Option V) : MS Nm V × Nat :=
  ({ ms with heap := fupd ms.heap ms.next (some c), next := ms.next + 1 }, ms.next)

-- RUST src/redis_type.rs `graph_rdb_load` [PROVEN] RedisType.loadWhole/loadPartial (register_graph_at = registerAt: by (db, exact key bytes), displacing; registry entries by graph id): load_main_last, load_main_first (registry entry = (db, key), key value = finished graph, no vkey registered, any key order), load_same_name_two_dbs (#2782), load_same_key_displaces; decoder Persist.multi_load, Persist.multi_load_db (DECODE_STATE keyed by (io_db, name)); cacheOnLoad: cache_size_on_load (W5-rdb-1 fixed by #3262 361f62ac1)
/-- `LoadedKey::Graph`: a fresh `Arc`, registered at the key, returned to Redis. -/
def loadWhole (ms : MS Nm V) (kn : Nm) (v : V) : MS Nm V × Nat :=
  let (ms1, a) := alloc ms (some v)
  ({ ms1 with reg := registerAt ms1.reg a kn }, a)

/-- `LoadedKey::Partial { is_virtual }`. Returns the state, what is left in
`finalized[graph_name]`, and the `Arc` handed to Redis. -/
def loadPartial (ms : MS Nm V) (fin : Option V) (gname kn : Nm) (isVirtual : Bool) : MS Nm V × Option V × Nat :=
  match (if kn = gname then fin else none) with
  | some v =>
    match ms.ph kn with
    | some p => ({ ms with heap := fupd ms.heap p (some (some v)), ph := fupd ms.ph kn none }, none, p)
    | none =>
      let (ms1, a) := alloc ms (some v)
      ({ ms1 with reg := registerAt ms1.reg a kn }, none, a)
  | none =>
    let (ms1, p) := alloc ms none
    let ms2 := { ms1 with ph := fupd ms1.ph kn (some p) }
    (if isVirtual then ms2 else { ms2 with reg := registerAt ms2.reg p kn }, fin, p)

-- RUST src/redis_type.rs `finalize_pending_graphs` [PROVEN] RedisType.finalizePending (pending keyed by (db, name), registry by graph id): load_main_first, load_main_last, load_same_name_two_dbs; #3643 finalize_pending_graph's Err logs and installs nothing (fin = none: the placeholder stays, the pending entry is dropped)
-- RUST src/redis_type.rs `install_graph` [PROVEN] RedisType.finalizePending (install arm): load_main_first
/-- `finalize_pending_graphs` for one graph, `pending` already empty (the decoder never
leaves a pending graph with `keys_remaining == 0`: it finalizes inline). -/
def finalizePending (ms : MS Nm V) (fin : Option V) (gname : Nm) : MS Nm V :=
  let ms1 := match fin with
    | some v =>
      match ms.ph gname with
      | some p => { ms with heap := fupd ms.heap p (some (some v)), ph := fupd ms.ph gname none }
      | none => ms   -- "no placeholder pointer … graph data will be lost"
    | none => ms
  { ms1 with ph := fun _ => none }

/-- The non-final keys: each gets a placeholder (registered iff it is the graph's own key). -/
def loadPrefix (ms : MS Nm V) (gname : Nm) : List Nm → MS Nm V
  | [] => ms
  | kn :: ks => loadPrefix (loadPartial ms none gname kn (decide (kn ≠ gname))).1 gname ks

/-- Fresh: nothing is registered at or placed under these keys, and the heap is empty from
`next` on. -/
structure Fresh (ms : MS Nm V) (names : List Nm) : Prop where
  reg : ∀ a, ∀ n ∈ names, ms.reg a ≠ some n
  ph : ∀ n ∈ names, ms.ph n = none
  heap : ∀ i, ms.next ≤ i → ms.heap i = none

theorem loadPrefix_virtual (ms : MS Nm V) (gname : Nm) (ks : List Nm) (hk : ∀ k ∈ ks, k ≠ gname) :
    (loadPrefix ms gname ks).reg = ms.reg ∧ (loadPrefix ms gname ks).ph gname = ms.ph gname ∧
    ms.next ≤ (loadPrefix ms gname ks).next ∧
    ∀ i, i < ms.next → (loadPrefix ms gname ks).heap i = ms.heap i := by
  induction ks generalizing ms with
  | nil => simp [loadPrefix]
  | cons k ks ih =>
    have hk0 : k ≠ gname := hk k (by simp)
    obtain ⟨i1, i2, i3, i4⟩ := ih (loadPartial ms none gname k (decide (k ≠ gname))).1 (fun x hx => hk x (by simp [hx]))
    have e : (loadPartial ms none gname k (decide (k ≠ gname))).1 =
        ⟨ms.reg, fupd ms.ph k (some ms.next), fupd ms.heap ms.next (some none), ms.next + 1⟩ := by
      simp [loadPartial, alloc, hk0]
    simp only [loadPrefix]
    rw [e] at i1 i2 i3 i4 ⊢
    refine ⟨i1, by rw [i2]; simp [fupd, Ne.symm hk0], by simp at i3; omega, fun i hi => ?_⟩
    rw [i4 i (by simp; omega)]; simp [fupd]; omega

theorem loadPrefix_append (ms : MS Nm V) (gname : Nm) (a b : List Nm) :
    loadPrefix ms gname (a ++ b) = loadPrefix (loadPrefix ms gname a) gname b := by
  induction a generalizing ms with
  | nil => rfl
  | cons k ks ih => simp only [List.cons_append, loadPrefix]; exact ih _

/-- **The graph's own key is the last to load.** It finds the finished graph in `finalized`,
gets a fresh `Arc` with it, and registers it at the key: the only entry there. -/
theorem load_main_last (ms : MS Nm V) (gname : Nm) (vkeys : List Nm) (R : V)
    (hv : ∀ k ∈ vkeys, k ≠ gname) (hf : Fresh ms (gname :: vkeys)) :
    let ms1 := loadPrefix ms gname vkeys
    let r := loadPartial ms1 (some R) gname gname false
    let ms3 := finalizePending r.1 r.2.1 gname
    ms3.reg r.2.2 = some gname ∧ (∀ a, ms3.reg a = some gname → a = r.2.2) ∧
    ms3.heap r.2.2 = some (some R) ∧ (∀ a, ∀ k ∈ vkeys, ms3.reg a ≠ some k) ∧
    (∀ n, ms3.ph n = none) ∧ r.2.1 = none := by
  intro ms1 r ms3
  obtain ⟨i1, i2, i3, i4⟩ := loadPrefix_virtual ms gname vkeys hv
  have hph : ms1.ph gname = none := by simp only [ms1]; rw [i2]; exact hf.ph gname (by simp)
  have hr : r = (⟨fupd ms1.reg ms1.next (some gname), ms1.ph, fupd ms1.heap ms1.next (some (some R)),
      ms1.next + 1⟩, none, ms1.next) := by
    simp [r, loadPartial, hph, alloc]
    exact regAt_fresh _ _ _ (fun b => by simp only [ms1]; rw [i1]; exact hf.reg b gname (by simp))
  have hreg1 : ∀ a, ms1.reg a = ms.reg a := fun a => by simp only [ms1]; rw [i1]
  refine ⟨?_, ?_, ?_, ?_, ?_, ?_⟩
  · simp [ms3, finalizePending, hr, fupd]
  · intro a ha
    simp only [ms3, finalizePending, hr, fupd] at ha
    by_cases hn : a = ms1.next
    · simp [hr, hn]
    · simp only [hn, ↓reduceIte, hreg1] at ha; exact absurd ha (hf.reg a gname (by simp))
  · simp [ms3, finalizePending, hr, fupd]
  · intro a k hk
    have hk0 : k ≠ gname := hv k hk
    simp only [ms3, finalizePending, hr, fupd]
    split
    · intro h; cases h; exact hk0 rfl
    · rw [hreg1]; exact hf.reg a k (by simp [hk])
  · intro n; simp [ms3, finalizePending, hr]
  · simp [hr]

/-- **The graph's own key loads before the last key.** It gets a placeholder `Arc`,
registered at the graph's key; the last (virtual) key finishes the graph, which waits
in `finalized` until `finalize_pending_graphs` writes it into that same placeholder. -/
theorem load_main_first (ms : MS Nm V) (gname : Nm) (pre post : List Nm) (last : Nm) (R : V)
    (hpre : ∀ k ∈ pre, k ≠ gname) (hpost : ∀ k ∈ post, k ≠ gname) (hlast : last ≠ gname)
    (hf : Fresh ms (gname :: (pre ++ post ++ [last]))) :
    let ms1 := loadPrefix ms gname (pre ++ gname :: post)
    let r := loadPartial ms1 (some R) gname last true
    let ms3 := finalizePending r.1 r.2.1 gname
    ∃ p, ms3.reg p = some gname ∧ (∀ a, ms3.reg a = some gname → a = p) ∧ ms3.heap p = some (some R) ∧
      (∀ a, ∀ k ∈ pre ++ post ++ [last], ms3.reg a ≠ some k) ∧ (∀ n, ms3.ph n = none) := by
  intro ms1 r ms3
  -- after `pre`
  obtain ⟨a1, a2, a3, a4⟩ := loadPrefix_virtual ms gname pre hpre
  let msA := loadPrefix ms gname pre
  -- the main key: a placeholder at `msA.next`, registered at and placed under `gname`
  have hmain : (loadPartial msA none gname gname (decide (gname ≠ gname))).1 =
      ⟨fupd msA.reg msA.next (some gname), fupd msA.ph gname (some msA.next),
        fupd msA.heap msA.next (some none), msA.next + 1⟩ := by
    simp [loadPartial, alloc]
    exact regAt_fresh _ _ _ (fun b => by simp only [msA]; rw [a1]; exact hf.reg b gname (by simp))
  let msB := (loadPartial msA none gname gname (decide (gname ≠ gname))).1
  obtain ⟨b1, b2, b3, b4⟩ := loadPrefix_virtual msB gname post hpost
  have hsplit : ms1 = loadPrefix msB gname post := by
    simp only [ms1, msB, msA, loadPrefix_append, loadPrefix]
  have hphg : ms1.ph gname = some msA.next := by
    rw [hsplit, b2]; simp only [msB, hmain, fupd]; simp
  have hreg1 : ∀ a, ms1.reg a = fupd ms.reg msA.next (some gname) a := by
    intro a; rw [hsplit, b1]; simp only [msB, hmain, fupd]; simp only [msA]; rw [a1]
  have hheap : ms1.heap msA.next = some none := by
    rw [hsplit, b4 _ (by simp only [msB, hmain]; omega)]; simp only [msB, hmain, fupd]; simp
  -- the last key: `finalized` is keyed by `gname`, so it stays; the key gets a placeholder
  have hr : r = (⟨ms1.reg, fupd ms1.ph last (some ms1.next), fupd ms1.heap ms1.next (some none),
      ms1.next + 1⟩, some R, ms1.next) := by
    simp [r, loadPartial, alloc, hlast]
  have hreg3 : ∀ a, ms3.reg a = fupd ms.reg msA.next (some gname) a := by
    intro a; rw [← hreg1]; simp [ms3, finalizePending, hr, fupd, Ne.symm hlast, hphg]
  refine ⟨msA.next, ?_, ?_, ?_, ?_, ?_⟩
  · rw [hreg3]; simp [fupd]
  · intro a ha
    rw [hreg3] at ha; simp only [fupd] at ha
    split at ha
    · assumption
    · exact absurd ha (hf.reg a gname (by simp))
  · simp [ms3, finalizePending, hr, fupd, Ne.symm hlast, hphg]
  · intro a k hk
    have hk0 : k ≠ gname := by
      simp only [List.mem_append, List.mem_singleton] at hk
      rcases hk with (hk | hk) | rfl
      · exact hpre k hk
      · exact hpost k hk
      · exact hlast
    rw [hreg3]; simp only [fupd]
    split
    · intro h; cases h; exact hk0 rfl
    · exact hf.reg a k (List.mem_cons_of_mem _ hk)
  · intro n; simp [ms3, finalizePending]

/-- **Two graphs of one name in two databases are both registered**, each at its own
`(db, name)` (#2782: the name-keyed registry kept only the one loaded last). -/
theorem load_same_name_two_dbs {N : Type} [DecidableEq N] (ms : MS (Int × N) V) (n : N) (d1 d2 : Int)
    (hd : d1 ≠ d2) (v w : V) :
    let r1 := loadWhole ms (d1, n) v
    let r2 := loadWhole r1.1 (d2, n) w
    r1.2 ≠ r2.2 ∧ r2.1.reg r1.2 = some (d1, n) ∧ r2.1.reg r2.2 = some (d2, n) ∧
      r2.1.heap r1.2 = some (some v) ∧ r2.1.heap r2.2 = some (some w) := by
  intro r1 r2
  simp [r1, r2, loadWhole, alloc, fupd, registerAt, hd]

/-- **Loading at a key displaces the graph registered there** (`GraphRegistry::insert`): one
key holds one value, so only the graph loaded last is registered at it. -/
theorem load_same_key_displaces (ms : MS Nm V) (kn : Nm) (v w : V) :
    let r1 := loadWhole ms kn v
    let r2 := loadWhole r1.1 kn w
    r2.1.reg r1.2 = none ∧ r2.1.reg r2.2 = some kn := by
  intro r1 r2
  simp [r1, r2, loadWhole, alloc, registerAt]

-- RUST src/redis_type.rs `log_rejected_key` [NOT COVERED] (#4341): logging only (a warning line naming the key, skipped when RedisModule_IsIOError, FFI, says the value ended early); no state, and both load callbacks return NULL either way (graph_rdb_load, metaLoad_spec)
-- RUST src/redis_type.rs `log_text` [NOT COVERED] (#4341): logging only (doubles `%` and escapes control characters, so a key or name reaches RedisModule_Log, FFI, as text); no state
-- RUST src/redis_type.rs `graphmeta_rdb_load` [PROVEN] RedisType.metaLoad: metaLoad_spec (decode = rdb_load_graph: Persist.key_rt/run_keys); cacheOnLoad: cache_size_on_load
/-- `graphmeta_rdb_load`: decode like a graph key (`rdb_load_graph(rdb, io_db(rdb), …)`), keep a dummy byte on success,
NULL (load failure) on error. -/
def metaLoad {E : Type} (res : Except E Unit) : Option Unit :=
  match res with
  | .ok _ => some ()
  | .error _ => none

theorem metaLoad_spec {E : Type} (e : E) : metaLoad (.ok () : Except E Unit) = some () ∧ metaLoad (.error e : Except E Unit) = none :=
  ⟨rfl, rfl⟩

/-! ## Cache size on load -/

-- RUST src/redis_type.rs `io_cache_size` [PROVEN] RedisType.ioCacheSize: ioCacheSize_spec, cache_size_on_load (RedisModule_GetContextFromIO = FFI; the configured CACHE_SIZE is the input)
/-- `io_cache_size`: `RedisModule_GetContextFromIO` (FFI) gives the context the
load callback runs under (main thread, GIL held), and `CONFIGURATION_CACHE_SIZE.lock(&ctx)`
reads the configured `CACHE_SIZE`; `configured` is that config value. -/
def ioCacheSize (configured : Nat) : Nat := configured

/-- The plan-cache size an RDB-loaded graph gets (`graph_rdb_load`  and its placeholder
:148, `graphmeta_rdb_load`  all pass `io_cache_size(rdb)`). Graphs created by
`GRAPH.QUERY` / `GRAPH.COPY` / effects get `CONFIGURATION_CACHE_SIZE`
(`commands/query.rs`, `copy.rs`, `effect.rs`). -/
def cacheOnLoad (configured : Nat) : Nat := ioCacheSize configured
def cacheOnCreate (configured : Nat) : Nat := configured

theorem ioCacheSize_spec (configured : Nat) : ioCacheSize configured = configured := rfl

/-- A graph loaded from an RDB (restart,
`DEBUG RELOAD`, a replica's full sync) gets the same plan-cache size as one created by a
query — the configured `CACHE_SIZE`, as in C. -/
theorem cache_size_on_load (configured : Nat) :
    cacheOnLoad configured = cacheOnCreate configured := rfl

end GraphPersist.RedisType
