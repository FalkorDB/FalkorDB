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
-- RUST src/graph_core.rs `c_graph_name` [PROVEN] GraphCore.cGraphName: cGraphName_key (name = lossy(c_graph_key)); GraphCore.Lossy (from_utf8_lossy kept as a core-library hypothesis structure); display only since #3424 — keys are KeyName bytes (KeyName.replicated_key_is_stored)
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

/-! ## Registry (`GRAPH_REGISTRY`: a `GraphRegistry`, `src/graph_registry.rs`, #2782/#3424)

Two maps kept each other's inverse: `by_key`, `(db, KeyName) → (graph_id, handle)`, and
`key_of`, `graph_id → (db, KeyName)`. Modelled as one list of entries `⟨g, db, name⟩`: `g` is
`graph_id` (the address of the graph's `Arc` allocation), `db` the logical database and `name`
the key's *exact bytes* (`KeyName::as_bytes`, compared and hashed by its bytes), each byte `b`
as the `Char` of code `b` — injective, NUL kept. The `HashMap` invariant is `Reg.Uniq`: no id and
no `(db, name)` occurs twice. -/

-- RUST src/graph_core.rs `graph_id` [AXIOMATISED] graph identity is Arc::as_ptr (the Nat graph id of GraphCore.Ent.g)
structure Ent where
  g : Nat
  db : Nat
  name : List Char
  deriving DecidableEq, Repr

abbrev Reg := List Ent

-- RUST src/graph_registry.rs `<GraphRegistry<G> as Default>::default` [PROVEN] GraphCore.Reg (the empty list): MultiDb.empty_registered, MultiDb.writes_succeed
-- RUST src/graph_registry.rs `GraphRegistry::key_of` [PROVEN] GraphCore.Reg.get (key_of map by graph id): get_some, register_get, isRegistered_iff_get
/-- `key_of.get(&id)`. -/
def Reg.get (r : Reg) (g : Nat) : Option Ent := r.find? (·.g = g)
-- RUST src/graph_registry.rs `GraphRegistry::at` [PROVEN] GraphCore.Reg.at (by_key map by (db, exact bytes)): register_at
/-- `by_key.get(&(db, name))`, as the id of the graph there. -/
def Reg.at (r : Reg) (db : Nat) (k : List Char) : Option Nat :=
  (r.find? fun e => e.db = db ∧ e.name = k).map (·.g)
/-- The `HashMap` invariants: one entry per id (`key_of`), one per key (`by_key`). -/
def Reg.Uniq (r : Reg) : Prop := (r.map (·.g)).Nodup ∧ (r.map fun e => (e.db, e.name)).Nodup

-- RUST src/graph_registry.rs `GraphRegistry::iter` [PROVEN] GraphCore.Reg (iteration over the entries; nameIsShared is `iter().any`): graphFree_shared_kept, rename_pair
-- RUST src/graph_registry.rs `GraphRegistry::insert` [PROVEN] GraphCore.registerAt (a graph recorded elsewhere moves; the graph at the key is displaced): register_registered, register_get, register_at, register_keeps_others, register_displaces, register_uniq
-- RUST src/graph_core.rs `register_graph_at` [PROVEN] GraphCore.registerAt (GraphRegistry::insert, then drop_elsewhere of the displaced handle): register_registered, register_get, register_at, register_keeps_others, register_displaces, register_uniq
/-- `register_graph_at` / `GraphRegistry::insert((db, k), g, _)`: `g`'s old entry goes, the
graph that was at `(db, k)` is displaced, and `g` is at `(db, k)`. -/
def registerAt (r : Reg) (db : Nat) (k : List Char) (g : Nat) : Reg :=
  ⟨g, db, k⟩ :: r.filter (fun e => e.g ≠ g ∧ (e.db, e.name) ≠ (db, k))
-- RUST src/graph_core.rs `register_graph` [PROVEN] GraphCore.register (= registerAt on the selected db; registry keyed by (db, exact key bytes), #3424): register_registered, register_get, register_keeps_others, register_uniq, isRegistered_register_mono; MultiDb.query: query_keeps, writes_succeed, repro_ok
/-- `register_graph(ctx, name, arc)`: `register_graph_at(selected_db(ctx), …)`. -/
def register (r : Reg) (sel : Nat) (k : List Char) (g : Nat) : Reg := registerAt r sel k g
-- RUST src/graph_core.rs `drop_elsewhere` [NOT COVERED] memory management only: drops the last handles of displaced/flushed graphs on a spawned thread; no registry or keyspace effect
-- RUST src/graph_core.rs `graph_is_registered` [PROVEN] GraphCore.isRegistered (key_of(id).is_some()): isRegistered_iff_get, free_unregisters, free_keeps_others; MultiDb.existing_ok (under KeyspaceRegistered, kept by every query: query_keeps, run_ok)
/-- `graph_is_registered`: `key_of(graph_id(arc)).is_some()`. -/
def isRegistered (r : Reg) (g : Nat) : Bool := r.any (·.g = g)
-- RUST src/graph_registry.rs `GraphRegistry::remove` [PROVEN] GraphCore.free (both maps): free_unregisters, free_keeps_others
-- RUST src/graph_core.rs `graph_free` [PROVEN] GraphCore.free: free_unregisters, free_keeps_others; Telemetry.graphFree/freedKeys (#3844 queues the freed graph's (db, name) unless a survivor shares the stream; a graph displaced or flushed first queues nothing, #3424): graphFree_registry, graphFree_queues, graphFree_shared_kept, freed_stream_stripped, flushed_freed_queues_nothing
/-- `graph_free`'s registry part: `remove(graph_id(&boxed))`. -/
def free (r : Reg) (g : Nat) : Reg := r.filter (·.g ≠ g)
-- RUST src/graph_core.rs `registered_location` [PROVEN] GraphCore.registeredLocation (key_of by id, (db, name)): get_some, get_none_of; Commands.announceTarget
/-- `registered_location`. -/
def registeredLocation (r : Reg) (g : Nat) : Option (Nat × List Char) :=
  (r.get g).map fun e => (e.db, e.name)
-- RUST src/graph_core.rs `bytes_up_to_nul` [PROVEN] GraphCore.upToNulB / upToNulC (on the byte-per-Char names): upToNulB_split, upToNulB_nonul, upToNulC_split
-- RUST src/graph_core.rs `name_is_shared` [PROVEN] GraphCore.nameIsShared (same db, exact bytes equal up to NUL): graphFree_shared_kept, freed_stream_stripped, rename_pair
/-- `name_is_shared`: some registered graph of `db` has this name, cut at the first NUL. -/
def nameIsShared (r : Reg) (db : Nat) (n : List Char) : Bool :=
  r.any fun e => e.db == db && upToNulC e.name == upToNulC n
-- RUST src/graph_registry.rs `GraphRegistry::relocate` [PROVEN] GraphCore.relocate (remove, then insert): relocate_absent, relocate_moves, relocate_keeps_others
-- RUST src/graph_core.rs `relocate_graph` [PROVEN] GraphCore.relocate (GraphRegistry::relocate, drop_elsewhere of the displaced): relocate_absent, relocate_moves, relocate_keeps_others
/-- `relocate_graph`: move the entry of `g` to key `k` of `db` (displacing the graph there);
where it was. `registerAt` drops `g`'s old entry itself, so `remove` then `insert` is it. -/
def relocate (r : Reg) (g db : Nat) (k : List Char) : Reg × Option (Nat × List Char) :=
  match r.get g with
  | none => (r, none)
  | some e => (registerAt (free r g) db k g, some (e.db, e.name))
/-- One database number under `SWAPDB a b`. -/
def swapDb (a b d : Nat) : Nat := if d = a then b else if d = b then a else d
-- RUST src/graph_registry.rs `GraphRegistry::swap_dbs` [PROVEN] GraphCore.swapDbs (both maps rebuilt with the dbs swapped): swapDb_swap, swapDb_invol, swapDbs_get
-- RUST src/graph_core.rs `swap_graph_dbs` [PROVEN] GraphCore.swapDbs/swapDb: swapDb_swap, swapDb_invol, swapDbs_get
/-- `swap_graph_dbs`. -/
def swapDbs (r : Reg) (a b : Nat) : Reg := r.map fun e => { e with db := swapDb a b e.db }
-- RUST src/graph_registry.rs `GraphRegistry::flush` [PROVEN] GraphCore.flush (db.is_none_or(d == entry db)): flush_all, flush_unregisters, flush_keeps_others
-- RUST src/graph_core.rs `unregister_flushed_graphs` [PROVEN] GraphCore.flush (GraphRegistry::flush, then drop_elsewhere): flush_all, flush_unregisters, flush_keeps_others; Telemetry.flushed_freed_queues_nothing
/-- `GraphRegistry::flush(db)`: forget every graph of `db`, or of every database (`none`). -/
def flush (r : Reg) : Option Nat → Reg
  | none => []
  | some d => r.filter (·.db ≠ d)

theorem isRegistered_iff_get (r : Reg) (g : Nat) : isRegistered r g = true ↔ (r.get g).isSome := by
  simp [isRegistered, Reg.get, List.find?_isSome]

theorem get_map_sameG (r : Reg) (f : Ent → Ent) (hf : ∀ e, (f e).g = e.g) (g : Nat) :
    Reg.get (r.map f) g = (r.get g).map f := by
  unfold Reg.get
  rw [List.find?_map]; congr 2; funext e; simp [hf]

theorem get_some (r : Reg) (g : Nat) (e : Ent) (h : r.get g = some e) : e ∈ r ∧ e.g = g := by
  unfold Reg.get at h
  exact ⟨List.mem_of_find?_eq_some h, by simpa using List.find?_some h⟩

theorem get_none_of (r : Reg) (g : Nat) (h : r.any (·.g = g) = false) : r.get g = none := by
  unfold Reg.get; rw [List.find?_eq_none]; intro x hx; simpa using List.any_eq_false.1 h x hx

/-- `find?` past a filter that keeps every element the search could find. -/
theorem find?_filter_of {α} (p q : α → Bool) (l : List α) (h : ∀ x ∈ l, p x = true → q x = true) :
    (l.filter q).find? p = l.find? p := by
  induction l with
  | nil => rfl
  | cons a as ih =>
    have ih' := ih (fun x hx => h x (by simp [hx]))
    by_cases hp : p a = true
    · have hq := h a (by simp) hp
      simp [hq, hp]
    · by_cases hq : q a = true
      · simp [hq, hp, ih']
      · simp [hq, hp, ih']

theorem register_registered (r : Reg) (sel : Nat) (k : List Char) (g : Nat) :
    isRegistered (register r sel k g) g := by
  simp [register, registerAt, isRegistered]

/-- The graph is found by its identity at the key and database it was registered at. -/
theorem register_get (r : Reg) (sel : Nat) (k : List Char) (g : Nat) :
    (register r sel k g).get g = some ⟨g, sel, k⟩ := by
  simp [register, registerAt, Reg.get]

/-- …and the key `(sel, k)` holds it (`GraphRegistry::at`). -/
theorem register_at (r : Reg) (sel : Nat) (k : List Char) (g : Nat) :
    (register r sel k g).at sel k = some g := by
  simp [register, registerAt, Reg.at]

/-- **No displacement across keys (#2782 fixed)**: registering one graph leaves every other
graph's entry — its database and name included — as it was, unless that graph was at exactly
the key `(sel, k)`, which the server is replacing (one key holds one value). Two keys whose
bytes differ never displace each other, whatever their lossy text, nor two databases. -/
theorem register_keeps_others (r : Reg) (sel : Nat) (k : List Char) (g h : Nat) (hne : h ≠ g)
    (hk : ∀ e ∈ r, e.g = h → (e.db, e.name) ≠ (sel, k)) :
    (register r sel k g).get h = r.get h := by
  unfold register registerAt Reg.get
  rw [List.find?_cons]
  have : (decide ((⟨g, sel, k⟩ : Ent).g = h)) = false := by simp [Ne.symm hne]
  rw [this]; simp only
  apply find?_filter_of
  intro x hx hp
  have hxg : x.g = h := by simpa using hp
  have := hk x hx hxg
  simp only [decide_eq_true_eq]; exact ⟨by rw [hxg]; exact hne, this⟩

/-- **The graph at the key is displaced** (`insert` returns it): a graph whose entries are all
at `(sel, k)` is no longer registered once another graph is registered there. -/
theorem register_displaces (r : Reg) (sel : Nat) (k : List Char) (g h : Nat) (hne : h ≠ g)
    (hk : ∀ e ∈ r, e.g = h → (e.db, e.name) = (sel, k)) :
    isRegistered (register r sel k g) h = false := by
  simp only [register, registerAt, isRegistered, List.any_cons, List.any_filter]
  simp only [Bool.or_eq_false_iff, decide_eq_false_iff_not]
  refine ⟨Ne.symm hne, ?_⟩
  rw [List.any_eq_false]; intro x hx
  simp only [Bool.and_eq_true, decide_eq_true_eq, not_and]
  intro ⟨_, hkx⟩ hxg; exact hkx (hk x hx hxg)

theorem nodup_map_filter {α β} (f : α → β) (p : α → Bool) (l : List α) (h : (l.map f).Nodup) :
    ((l.filter p).map f).Nodup :=
  h.sublist ((List.filter_sublist).map f)

/-- Registering keeps both `HashMap` invariants. -/
theorem register_uniq (r : Reg) (sel : Nat) (k : List Char) (g : Nat) (hu : r.Uniq) :
    (register r sel k g).Uniq := by
  unfold register registerAt Reg.Uniq at *
  refine ⟨?_, ?_⟩
  · simp only [List.map_cons, List.nodup_cons]
    refine ⟨?_, nodup_map_filter _ _ _ hu.1⟩
    simp only [List.mem_map, List.mem_filter, not_exists, not_and]
    intro x hx e; simp only [decide_eq_true_eq] at hx; exact hx.2.1 e
  · simp only [List.map_cons, List.nodup_cons]
    refine ⟨?_, nodup_map_filter _ _ _ hu.2⟩
    simp only [List.mem_map, List.mem_filter, not_exists, not_and]
    intro x hx e; simp only [decide_eq_true_eq] at hx; exact hx.2.2 e

theorem isRegistered_register_mono (r : Reg) (sel : Nat) (k : List Char) (g h : Nat)
    (hk : ∀ e ∈ r, e.g = h → (e.db, e.name) ≠ (sel, k))
    (hr : isRegistered r h) : isRegistered (register r sel k g) h := by
  by_cases e : h = g
  · subst e; exact register_registered r sel k h
  · rw [isRegistered_iff_get] at hr ⊢; rw [register_keeps_others r sel k g h e hk]; exact hr

theorem free_unregisters (r : Reg) (g : Nat) : isRegistered (free r g) g = false := by
  simp [free, isRegistered]

theorem free_keeps_others (r : Reg) (g h : Nat) (hne : h ≠ g) :
    isRegistered (free r g) h = isRegistered r h := by
  simp only [free, isRegistered, List.any_filter]
  congr 1; funext p; by_cases hp : p.g = h <;> simp [hp, hne]

/-- `relocate_graph` of an unregistered graph changes nothing and answers `None`. -/
theorem relocate_absent (r : Reg) (g db : Nat) (k : List Char) (h : r.get g = none) :
    relocate r g db k = (r, none) := by
  simp [relocate, h]

/-- `relocate_graph` moves the entry and answers where it was. -/
theorem relocate_moves (r : Reg) (g db : Nat) (k : List Char) (e : Ent) (h : r.get g = some e) :
    (relocate r g db k).1.get g = some ⟨g, db, k⟩ ∧ (relocate r g db k).2 = some (e.db, e.name) := by
  unfold relocate; rw [h]
  exact ⟨register_get (free r g) db k g, rfl⟩

/-- Relocating one graph leaves every other graph's entry as it was, unless that graph was at
exactly the destination key, which the moved value has replaced. -/
theorem relocate_keeps_others (r : Reg) (g db : Nat) (k : List Char) (h : Nat) (hne : h ≠ g)
    (hk : ∀ e ∈ r, e.g = h → (e.db, e.name) ≠ (db, k)) :
    (relocate r g db k).1.get h = r.get h := by
  unfold relocate; split
  · rfl
  · show (register (free r g) db k g).get h = r.get h
    rw [register_keeps_others (free r g) db k g h hne
      (fun e he => hk e (by unfold free at he; exact (List.mem_filter.1 he).1))]
    unfold free Reg.get
    apply find?_filter_of
    intro x _ hp; simp only [decide_eq_true_eq] at hp ⊢; rw [hp]; exact hne

theorem swapDb_swap (a b : Nat) : swapDb a b a = b ∧ swapDb a b b = a := by
  unfold swapDb; by_cases h : b = a <;> simp [h]

theorem swapDb_invol (a b d : Nat) : swapDb a b (swapDb a b d) = d := by
  unfold swapDb; by_cases h1 : d = a <;> by_cases h2 : d = b <;> by_cases h3 : b = a <;> simp_all

/-- `SWAPDB a b`: every graph follows its database, nothing else changes. -/
theorem swapDbs_get (r : Reg) (a b g : Nat) :
    (swapDbs r a b).get g = (r.get g).map fun e => { e with db := swapDb a b e.db } := by
  unfold swapDbs; exact get_map_sameG r (fun e => { e with db := swapDb a b e.db }) (fun _ => rfl) g

/-- `FLUSHALL`: nothing stays registered. -/
theorem flush_all (r : Reg) : flush r none = [] := rfl

/-- `FLUSHDB` of `d`: a graph of `d` (its only entry, `Uniq`) is unregistered as the flush
starts — not when the lazy-free thread later reaches `graph_free`. -/
theorem flush_unregisters (r : Reg) (d : Nat) (e : Ent) (hu : r.Uniq) (he : e ∈ r) (hd : e.db = d) :
    isRegistered (flush r (some d)) e.g = false := by
  simp only [flush, isRegistered, List.any_filter, List.any_eq_false]
  intro x hx
  simp only [Bool.and_eq_true, decide_eq_true_eq, not_and]
  intro hxd hxg
  -- one entry per id: `x` is `e`
  have : x = e := by
    have := hu.1
    clear hu
    induction r with
    | nil => cases hx
    | cons a as ih =>
      simp only [List.map_cons, List.nodup_cons, List.mem_map, not_exists, not_and] at this
      simp only [List.mem_cons] at hx he
      rcases hx with rfl | hx <;> rcases he with rfl | he
      · rfl
      · exact absurd hxg.symm (this.1 e he)
      · exact absurd hxg (this.1 x hx)
      · exact ih he hx this.2
  exact hxd (this ▸ hd)

/-- …and every graph of another database keeps its entry. -/
theorem flush_keeps_others (r : Reg) (d : Nat) (e : Ent) (he : e ∈ r) (hd : e.db ≠ d) :
    e ∈ flush r (some d) := by
  simp [flush, he, hd]

/-! ## `key_of_write` (#3850/#3851): the key a write is published under

`ks k` is the graph allocation the keyspace holds at key `k` of the database the write's
context has selected (`sel`; `key_holds_graph`, `redis_type.rs`, is `ks k = some g`:
TelemetryLoop `keyHolds_iff`). `main` is `is_main_thread()`. The registry lookup is
`registered_location(graph)` (#2782: by identity, the key's database and exact bytes). `none`
is `Err(WriteAbort::GraphUnregistered)`. -/
-- RUST src/graph_core.rs `key_of_write` [PROVEN] GraphCore.keyOfWrite (#3850/#3851; registered_location by graph id, only in the selected db, #3424; key_holds_graph as keyspace lookup, TelemetryLoop.keyHolds_iff): keyOfWrite_main, keyOfWrite_admitted, keyOfWrite_renamed, keyOfWrite_holds, keyOfWrite_unheld, keyOfWrite_other_db
def keyOfWrite (main : Bool) (sel : Nat) (ks : List Char → Option Nat) (reg : Reg) (g : Nat)
    (admitted : List Char) : Option (List Char) :=
  if main || ks admitted == some g then some admitted
  else match registeredLocation reg g with
    | some (db, n) => if db = sel ∧ ks n = some g then some n else none
    | none => none

/-- An inline (main-thread) write is published under the key the client named. -/
theorem keyOfWrite_main (sel : Nat) (ks : List Char → Option Nat) (reg : Reg) (g : Nat) (a : List Char) :
    keyOfWrite true sel ks reg g a = some a := by simp [keyOfWrite]

/-- The admitted key still holds the graph: that key. -/
theorem keyOfWrite_admitted (m : Bool) (sel : Nat) (ks : List Char → Option Nat) (reg : Reg) (g : Nat)
    (a : List Char) (h : ks a = some g) : keyOfWrite m sel ks reg g a = some a := by
  simp [keyOfWrite, h]

/-- **Renamed**: the admitted key no longer holds the graph, the registry's key (in the
write's database) does — the write (and its `GRAPH.EFFECT`) goes to the key the graph lives
at now. -/
theorem keyOfWrite_renamed (sel : Nat) (ks : List Char → Option Nat) (reg : Reg) (g : Nat) (a : List Char)
    (e : Ent) (ha : ks a ≠ some g) (hr : reg.get g = some e) (hd : e.db = sel) (hn : ks e.name = some g) :
    keyOfWrite false sel ks reg g a = some e.name := by
  simp [keyOfWrite, ha, registeredLocation, hr, hd, hn]

/-- **Sound**: a queued write is only ever published under a key that holds its graph — for
every key, UTF-8 or not (the `U+FFFD` fallback is gone, #3424). -/
theorem keyOfWrite_holds (sel : Nat) (ks : List Char → Option Nat) (reg : Reg) (g : Nat) (a k : List Char)
    (h : keyOfWrite false sel ks reg g a = some k) : ks k = some g := by
  unfold keyOfWrite at h
  by_cases ha : ks a = some g
  · simp [ha] at h; exact h ▸ ha
  · simp only [Bool.false_or, ha, beq_iff_eq, ite_false] at h
    split at h
    · split at h
      · rename_i hc; cases h; exact hc.2
      · cases h
    · cases h

/-- **Refused**: no key holds the graph (deleted, flushed, or moved to another database):
`GraphUnregistered`, whatever the registry still says. -/
theorem keyOfWrite_unheld (sel : Nat) (ks : List Char → Option Nat) (reg : Reg) (g : Nat) (a : List Char)
    (h : ∀ k, ks k ≠ some g) : keyOfWrite false sel ks reg g a = none := by
  cases e : keyOfWrite false sel ks reg g a with
  | none => rfl
  | some k => exact absurd (keyOfWrite_holds sel ks reg g a k e) (h k)

/-- A graph registered in another database than the write's is not published there, even
under a key of the same name. -/
theorem keyOfWrite_other_db (sel : Nat) (ks : List Char → Option Nat) (reg : Reg) (g : Nat) (a : List Char)
    (e : Ent) (ha : ks a ≠ some g) (hr : reg.get g = some e) (hd : e.db ≠ sel) :
    keyOfWrite false sel ks reg g a = none := by
  simp [keyOfWrite, ha, registeredLocation, hr, hd]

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

-- RUST src/graph_core.rs `WriteQueryOk::new` [PROVEN] GraphCore.modified: modified_zero, modified_replicates_or_warns; #4383 not `labels_added` (a label named but given to no entity, #2946): modified_ignores_labelsAdded
/-- `WriteQueryOk::new`'s `modified`. Since #4383 not `labels_added`: it counts labels new to
the schema, which naming one registers even when no entity gets it; a label that reached an
entity is counted by `effects`. -/
def modified (s : Stats) (effects : Nat) : Bool :=
  s.nodesCreated > 0 || s.nodesDeleted > 0 || s.relsCreated > 0 || s.relsDeleted > 0
  || s.propsSet > 0 || s.propsRemoved > 0 || s.labelsRemoved > 0
  || s.idxCreated > 0 || s.idxDropped > 0 || effects > 0

theorem modified_zero : modified ⟨0,0,0,0,0,0,0,0,0,0⟩ 0 = false := rfl

/-- **#4383**: a write that only registered labels is not `modified`. -/
theorem modified_ignores_labelsAdded (s : Stats) (n e : Nat) :
    modified { s with labelsAdded := n } e = modified s e := rfl

inductive Step | commit | signal | replicate | warnNoEffects | resync | release | reply
  deriving DecidableEq, Repr

-- RUST src/graph_core.rs `commit_and_replicate` [PROVEN] GraphCore.commitAndReplicate (#4383: an unmodified write whose current fork registered names is discarded, `Ok(true)`, nothing committed, signalled or replicated: car_discard, car_publish, car_modified, fixed2946_schema_only_discarded) over GraphCore.commitSteps: modified_replicates_or_warns, unmodified_silent; replicated key bytes = KeyName::as_bytes, the exact key (#2653 fixed by #3424): KeyName.replicated_key_is_stored, KeyName.asBytes_new; #4133 returns Result, concurrent stale refusal before commit (the Fulltext/Vector-index refusal is publish_concurrent's, before this): GraphCore.commitStepsC: commitStepsC_writer (= commitStepsV when not concurrent), commitStepsC_stale; publish via MvccGraph::commit_concurrent: commitConcurrent_commitStepsC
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

/-! ### Writes that only registered names (#2946, fixed by #4383)

`commit_and_replicate` now first asks whether an unmodified write registered names: its fork
is not stale and its schema hash differs from the committed version's (`named`; names are only
ever added). Such a write is not published: the runtime takes the committed version back
(`runtime.publish(|_| Ok(committed))`), nothing is committed, signalled or replicated, and it
returns `Ok(true)` ("discarded"). A stale fork is left to `commit_concurrent` to refuse. -/

/-- The discard test: `!wq.modified && !is_stale(fork) && hash(fork) != hash(committed)`. -/
def discards (stale mod named : Bool) : Bool := !mod && !stale && named

/-- `commit_and_replicate`'s steps once a non-concurrent publish succeeded or a write was
discarded (`disc`). -/
def commitStepsN (disc mod hasBuf : Bool) : List Step := if disc then [] else commitSteps mod hasBuf

/-- `finish_write` after the publish: `if discarded { stats.labels_added = 0 }`. -/
def finishStats (s : Stats) (disc : Bool) : Stats := if disc then { s with labelsAdded := 0 } else s

theorem finishStats_discarded (s : Stats) : (finishStats s true).labelsAdded = 0 := rfl
theorem finishStats_kept (s : Stats) : finishStats s false = s := rfl
/-- The reset changes nothing `modified` reads. -/
theorem finishStats_modified (s : Stats) (d : Bool) (e : Nat) :
    modified (finishStats s d) e = modified s e := by cases d <;> rfl

-- RUST src/graph_core.rs `abandon_write` [PROVEN] GraphCore.abandonSteps (resync only if version_is_current, nothing to release, #3657): failed_no_commit, stale_run_silent
/-- `abandon_write` since #3657: resync the index only if the session's version is
current (`version_is_current`: a version still matching, stale or refused at escalation
published no document), and nothing else: the version is dropped with the runtime, so there
is no slot to release and nothing to roll back. -/
def abandonSteps (cur : Bool) : List Step := if cur then [.resync] else []

-- RUST src/graph_core.rs `try_query_write` [PROVEN] GraphCore.writeSteps/abandonSteps (#3657 infallible write_version, Stale on abandon; #3850/#3851 refused finish_write abandons and fails; #3559 one timeout for all runs: a run past it fails before forking, no write step): reply_after_commit, reply_only_after_commit, failed_no_commit, unkeyed_refused, stale_run_silent, unregistered_not_stale; GraphCore.resolveT/runBudget (#3559): resolveT_kept, runBudget_le, runBudget_unlimited; #4133 allow_concurrent_write off the GIL without index DDL, a Stale publish re-runs: GraphCore.writeStepsConc/concAttempt: conc_stale_silent, conc_refused_no_commit; a NeedsWriteLock publish (Fulltext/Vector index at publish) re-runs like Stale: conc_rs_reruns, conc_rs_no_commit; allow_concurrent_write also on the main thread (#4133): QuerySession.allowQueryWrite: allow_no_ddl, allowQueryWrite_gil_worker, allowQueryWrite_main
-- RUST src/graph_core.rs `finish_write` [PROVEN] GraphCore.writeSteps (commit if escalated, else nothing: the version drops with the runtime, #3657; escalated: published under GraphCore.keyOfWrite's key, or refused, #3850/#3851): reply_after_commit, reply_only_after_commit, unkeyed_refused, unescalated_silent; #4133 concurrent writer through publish_concurrent: GraphCore.writeStepsConc: conc_reply_only_after_commit, conc_ok_eq_writer, conc_refused_no_commit, conc_reply_only_after_commit_rs, conc_rs_no_commit (publish_concurrent refuses NeedsWriteLock before key_of_write: QuerySession.publishConcurrent_rs); #4383 an unmodified write that registered names is discarded (commitAndReplicate's Ok(true): GraphCore.commitStepsN/discards, car_writer) and reports labels_added = 0 (GraphCore.finishStats): fixed2946_schema_only_discarded, reply_only_after_commit_modified, unnamed_published, finishStats_discarded, finishStats_modified
/-- `try_query_write` from `runtime.query()` on: abandon on error; else `finish_write`
(`commit_and_replicate` if the session escalated; otherwise nothing, the version drops with
the runtime), release locks, then reply. Since #3850/#3851 an escalated `finish_write` first
asks `key_of_write` (`keyed` = `keyOfWrite … ≠ none`); refused, nothing is published and the
caller abandons the write (`abandon_write`) and returns `WriteAttempt::Failed`. A session still
in reader mode skips the check (`with_graph_mut` … `.unwrap_or(Ok(false))`). `record_mut` takes
the same two paths. Since #4383 `named` = the write's fork registered names: an unmodified
such write is discarded (`commitStepsN`, `discards`; a writer's fork is never stale,
`QuerySession.writer_never_stale`). -/
def writeSteps (ok writer keyed cur mod hasBuf named : Bool) : List Step :=
  if !ok then abandonSteps cur
  else if writer && !keyed then abandonSteps cur
  else (if writer then commitStepsN (discards false mod named) mod hasBuf else []) ++ [.release, .reply]

/-- The client is answered only after the commit is published (or the write discarded) and
the locks are gone. -/
theorem reply_after_commit (h mod buf n : Bool) :
    writeSteps true true true h mod buf n =
      commitStepsN (discards false mod n) mod buf ++ [.release, .reply] := by
  simp [writeSteps]

/-- The same, for every input: an escalated write that replies has committed first, or was
discarded. -/
theorem reply_only_after_commit (ok k h mod buf n : Bool)
    (hr : .reply ∈ writeSteps ok true k h mod buf n) :
    writeSteps ok true k h mod buf n =
      commitStepsN (discards false mod n) mod buf ++ [.release, .reply] := by
  cases ok <;> cases k <;> cases h <;> simp_all [writeSteps, abandonSteps]

/-- A write that changed data and replies has committed first (the pre-#4383 statement). -/
theorem reply_only_after_commit_modified (ok k h buf n : Bool)
    (hr : .reply ∈ writeSteps ok true k h true buf n) :
    writeSteps ok true k h true buf n = commitSteps true buf ++ [.release, .reply] := by
  rw [reply_only_after_commit ok k h true buf n hr]; simp [commitStepsN, discards]

/-- **#2946 fixed by #4383**: `OPTIONAL MATCH (n:Nope) SET n:L6` (unmodified, names
registered) is answered without a commit, a WATCH signal or a `GRAPH.EFFECT`: the primary's
dictionary never holds a name the replica and the AOF were not told
(effects_emit_apply `Emit.next_payload_accepted`), and it reports no label added. -/
theorem fixed2946_schema_only_discarded (h b : Bool) (s : Stats) :
    writeSteps true true true h false b true = [.release, .reply] ∧
    .commit ∉ writeSteps true true true h false b true ∧
    .replicate ∉ writeSteps true true true h false b true ∧
    (finishStats s (discards false false true)).labelsAdded = 0 := by
  simp [writeSteps, commitStepsN, discards, finishStats]

/-- A write that registered no name is published as before, even if it changed nothing. -/
theorem unnamed_published (h m b : Bool) :
    writeSteps true true true h m b false = commitSteps m b ++ [.release, .reply] := by
  simp [writeSteps, commitStepsN, discards]

/-- A failed write never commits and never replies here (the caller sends the error, or
re-runs a stale one); it resyncs the index only for a current version. -/
theorem failed_no_commit (w k h m b n : Bool) :
    .commit ∉ writeSteps false w k h m b n ∧ .reply ∉ writeSteps false w k h m b n ∧
    (.resync ∈ writeSteps false w k h m b n ↔ h = true) := by
  cases h <;> simp [writeSteps, abandonSteps]

/-- **#3850/#3851**: an escalated write whose graph no key holds is undone like a failed
one: no commit, no `GRAPH.EFFECT`, no reply here (the caller sends `GraphUnregistered`). -/
theorem unkeyed_refused (h m b n : Bool) :
    writeSteps true true false h m b n = abandonSteps h ∧
    .commit ∉ writeSteps true true false h m b n ∧ .replicate ∉ writeSteps true true false h m b n ∧
    .reply ∉ writeSteps true true false h m b n := by
  cases h <;> simp [writeSteps, abandonSteps]

/-- A write that never escalated (`LIMIT 0` short-circuits above `Commit`) publishes and
replicates nothing: the session answers and the version is dropped. -/
theorem unescalated_silent (k h m b n : Bool) :
    writeSteps true false k h m b n = [.release, .reply] := by simp [writeSteps]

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
theorem stale_run_silent (w k m b n : Bool) :
    writeSteps false w k false m b n = [] := by simp [writeSteps, abandonSteps]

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

/-- `commit_and_replicate` since #4383 (`discards` above): `.ok (steps, discarded)`, `.error ()` = `Err(WriteAbort::Stale)`,
`none` the panic. -/
def commitAndReplicate (conc stale valid mod hasBuf named : Bool) :
    Option (Except Unit (List Step × Bool)) :=
  if discards stale mod named then some (.ok ([], true))
  else (commitStepsC conc stale valid mod hasBuf).map (Except.map (·, false))

/-- A discarded write takes no step and reports `true`. -/
theorem car_discard (c st v m b n : Bool) (h : discards st m n = true) :
    commitAndReplicate c st v m b n = some (.ok ([], true)) := by
  simp [commitAndReplicate, h]

/-- Otherwise it is the publish as before (`commitStepsC`), reporting `false`. -/
theorem car_publish (c st v m b n : Bool) (h : discards st m n = false) :
    commitAndReplicate c st v m b n = (commitStepsC c st v m b).map (Except.map (·, false)) := by
  simp [commitAndReplicate, h]

/-- A write that changed data is never discarded. -/
theorem car_modified (c st v b n : Bool) :
    commitAndReplicate c st v true b n = (commitStepsC c st v true b).map (Except.map (·, false)) :=
  car_publish c st v true b n (by simp [discards])

/-- The escalated writer (never stale, a valid batch): its steps are `commitStepsN`, and it
reports `discards`, which `finish_write` passes to `finishStats`. -/
theorem car_writer (v m b n : Bool) (hv : v = true) :
    commitAndReplicate false false v m b n =
      some (.ok (commitStepsN (discards false m n) m b, discards false m n)) := by
  subst hv; cases m <;> cases n <;> simp [commitAndReplicate, commitStepsC, commitStepsV, commitStepsN,
    discards, Except.map]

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
def writeStepsConc (ok auth keyed stale cur mod hasBuf named : Bool) (rs : Bool := false) :
    List Step :=
  if !ok || !auth || rs || !keyed || stale then abandonSteps cur
  else commitStepsN (discards false mod named) mod hasBuf ++ [.release, .reply]

/-- `try_query_write`'s outcome for a concurrent writer that ran (`ok`): a stale publish, or one
refused as `NeedsWriteLock` (`rs`), is `Stale` (re-run), another refusal `Failed`. -/
def concAttempt (auth keyed stale : Bool) (rs : Bool := false) : Attempt :=
  if !auth then .failed "refused" else if rs then .stale
  else if !keyed then .failed "refused" else if stale then .stale else .ok

/-- **A concurrent writer replies only after committing**, as an escalated one does. -/
theorem conc_reply_only_after_commit (ok a k st h m b n : Bool)
    (hr : .reply ∈ writeStepsConc ok a k st h m b n) :
    writeStepsConc ok a k st h m b n = commitStepsN (discards false m n) m b ++ [.release, .reply] := by
  cases ok <;> cases a <;> cases k <;> cases st <;> cases h <;> simp_all [writeStepsConc, abandonSteps]

/-- The same with any `rs`. -/
theorem conc_reply_only_after_commit_rs (ok a k st h m b n rs : Bool)
    (hr : .reply ∈ writeStepsConc ok a k st h m b n rs) :
    writeStepsConc ok a k st h m b n rs =
      commitStepsN (discards false m n) m b ++ [.release, .reply] := by
  cases ok <;> cases a <;> cases k <;> cases st <;> cases h <;> cases rs <;>
    simp_all [writeStepsConc, abandonSteps]

/-- Its successful publish takes the same steps as an escalated writer's. -/
theorem conc_ok_eq_writer (h m b n : Bool) :
    writeStepsConc true true true false h m b n = writeSteps true true true h m b n := by
  simp [writeStepsConc, writeSteps]

/-- **A stale concurrent run is invisible** (its version is not `current`: nothing resynced,
committed or replied) and is re-run (`executeWrite` skips it). -/
theorem conc_stale_silent (a k m b n : Bool) :
    writeStepsConc true a k true false m b n = [] ∧
    (a = true → k = true → concAttempt a k true = .stale) := by
  refine ⟨by simp [writeStepsConc, abandonSteps], fun ha hk => by simp [concAttempt, ha, hk]⟩

/-- **A Fulltext or Vector index at the publish** (#4133, `NeedsWriteLock`): an authorized
concurrent run is invisible and re-run (`WriteAttempt::Stale`), whatever `key_of_write` and the
stale check would say; the re-run's `become_concurrent_writer` then declines
(`QuerySession.becomeConcurrent_rs`) and it takes the write lock. -/
theorem conc_rs_reruns (k st m b n : Bool) :
    writeStepsConc true true k st false m b n true = [] ∧ concAttempt true k st true = .stale := by
  simp [writeStepsConc, abandonSteps, concAttempt]

/-- A concurrent writer that is refused never commits or replies here. -/
theorem conc_refused_no_commit (ok a k st h m b n : Bool) (hf : ok = false ∨ a = false ∨ k = false ∨ st = true) :
    .commit ∉ writeStepsConc ok a k st h m b n ∧ .reply ∉ writeStepsConc ok a k st h m b n := by
  rcases hf with rfl | rfl | rfl | rfl <;> cases h <;> simp [writeStepsConc, abandonSteps]

/-- Nor one refused as `NeedsWriteLock`. -/
theorem conc_rs_no_commit (ok a k st h m b n : Bool) :
    .commit ∉ writeStepsConc ok a k st h m b n true ∧ .reply ∉ writeStepsConc ok a k st h m b n true := by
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
