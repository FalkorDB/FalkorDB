import FalkorNativeIndex.Labels
import FalkorNativeIndex.Pending
set_option linter.unusedSimpArgs false

/-!
# `Staging` (`graph_writes.rs`): what one write call stages

A write function reads the graph and stages `IndexChanges`; `Staging` is its scratch: the entity kind, the
changes so far, and a cache of which label (node) or type (edge) ids have some column, asked of the index once
per id. The cache must be transparent: an entity under no indexed label costs no attribute reads, and the
answer a cached id gives is the answer a fresh ask gives (`indexed_fresh`).
-/

namespace NI

/-- `Staging`: the graph is the label/type names (`get_labels` / `get_types`) and the index's `LabelIdx`. -/
structure Staging where
  entity : EntityType
  /-- `indexed: RefCell<FxHashMap<usize, bool>>`. -/
  indexed : List (Nat × Bool)
  changes : IndexChanges

namespace Staging

-- RUST graph/src/index/falkordb/graph_writes.rs `Staging::new` [PROVEN] Staging.new: new_spec, cacheOk_new
/-- `Staging::new`: an empty cache and no changes, for one entity kind. -/
def new (entity : EntityType) : Staging := ⟨entity, [], IndexChanges.new entity⟩

/-- The uncached answer: label or type `id` has some column; an id the schema does not have yet has none
    (`names.get(id).is_some_and(|name| label_indexed(entity, name))`). -/
def fresh (names : List String) (lx : LabelIdx) (entity : EntityType) (id : Nat) : Bool :=
  (names[id]?).any (fun name => lx.labelIndexed entity name)

-- RUST graph/src/index/falkordb/graph_writes.rs `Staging::indexed` [PROVEN] Staging.ask: ask_spec, fresh_iff
/-- `Staging::indexed`: the cached answer, asking the index (and caching) on a miss
    (`entry(id).or_insert_with(..)`). -/
def ask (st : Staging) (names : List String) (lx : LabelIdx) (id : Nat) : Bool × Staging :=
  match hmGetN st.indexed id with
  | some b => (b, st)
  | none => let b := fresh names lx st.entity id; (b, { st with indexed := (id, b) :: st.indexed })
where
  hmGetN (m : List (Nat × Bool)) (k : Nat) : Option Bool := (m.find? (fun p => p.1 == k)).map (·.2)

-- RUST graph/src/index/falkordb/graph_writes.rs `Staging::name` [PROVEN] Staging.name: name_spec
/-- `Staging::name`: the name of label or type `id` (an id the schema lacks panics: `none`). -/
def name (names : List String) (id : Nat) : Option String := names[id]?

-- RUST graph/src/index/falkordb/graph_writes.rs `Staging::add` [PROVEN] Staging.add: add_spec, add_stages
/-- `Staging::add`: stage `(value, id)` going into column `(label, attr)` if there is one that indexes it. -/
def add (st : Staging) (lx : LabelIdx) (label attr : String) (v : Value) (id : Nat) : Staging :=
  { st with changes := st.changes.add lx.ix label attr v id }

-- RUST graph/src/index/falkordb/graph_writes.rs `Staging::remove` [PROVEN] Staging.remove: remove_spec
/-- `Staging::remove`. -/
def remove (st : Staging) (lx : LabelIdx) (label attr : String) (v : Value) (id : Nat) : Staging :=
  { st with changes := st.changes.remove lx.ix label attr v id }

/-- The cache never lies: every cached id holds its fresh answer. -/
def CacheOk (st : Staging) (names : List String) (lx : LabelIdx) : Prop :=
  ∀ id b, ask.hmGetN st.indexed id = some b → b = fresh names lx st.entity id

theorem new_spec (e : EntityType) :
    (new e).entity = e ∧ (new e).indexed = [] ∧ (new e).changes.entity = e ∧ (new e).changes.isEmpty = true :=
  ⟨rfl, rfl, rfl, rfl⟩

theorem cacheOk_new (e : EntityType) (names : List String) (lx : LabelIdx) : CacheOk (new e) names lx := by
  intro id b h; simp [new, ask.hmGetN] at h

/-- **A cached ask answers what a fresh ask does, and the cache stays right**: `indexed` returns
    `label_indexed` of the id's name (false for an id the schema lacks), whatever has been cached before. -/
theorem ask_spec (st : Staging) (names : List String) (lx : LabelIdx) (hc : CacheOk st names lx) (id : Nat) :
    (st.ask names lx id).1 = fresh names lx st.entity id ∧ CacheOk (st.ask names lx id).2 names lx ∧
      (st.ask names lx id).2.entity = st.entity ∧ (st.ask names lx id).2.changes = st.changes := by
  unfold ask
  cases h : ask.hmGetN st.indexed id with
  | some b => exact ⟨(hc id b h), hc, rfl, rfl⟩
  | none =>
    refine ⟨rfl, ?_, rfl, rfl⟩
    intro id' b' h'
    simp only [ask.hmGetN, List.find?_cons] at h'
    by_cases hi : id = id'
    · subst hi; simp at h'; subst h'; rfl
    · have hf : (id == id') = false := by simpa using hi
      simp only [hf] at h'
      exact hc id' b' (by simpa [ask.hmGetN] using h')

/-- **`indexed` says whether some column has the id's label** (the index's counts exact: `LabelIdx.Inv`). -/
theorem fresh_iff (names : List String) (lx : LabelIdx) (hx : LabelIdx.Inv lx) (e : EntityType) (id : Nat) :
    fresh names lx e id = true ↔
      ∃ name, names[id]? = some name ∧ ∃ attr, (name, attr) ∈ (lx.ix.columns e).map (·.1) := by
  unfold fresh
  cases h : names[id]? with
  | none => simp
  | some name => simp [LabelIdx.labelIndexed_iff lx hx e name]

theorem name_spec (names : List String) (id : Nat) (h : id < names.length) : name names id = some names[id] := by
  simp [name, h]

theorem add_spec (st : Staging) (lx : LabelIdx) (label attr : String) (v : Value) (id : Nat) :
    (st.add lx label attr v id).changes = st.changes.add lx.ix label attr v id ∧
    (st.add lx label attr v id).entity = st.entity ∧ (st.add lx label attr v id).indexed = st.indexed :=
  ⟨rfl, rfl, rfl⟩

theorem remove_spec (st : Staging) (lx : LabelIdx) (label attr : String) (v : Value) (id : Nat) :
    (st.remove lx label attr v id).changes = st.changes.remove lx.ix label attr v id ∧
    (st.remove lx label attr v id).entity = st.entity ∧ (st.remove lx label attr v id).indexed = st.indexed :=
  ⟨rfl, rfl, rfl⟩

/-- A staged add stages one write per key the column stores the value under (none without a column that
    indexes it), after the changes so far, in order. -/
theorem add_stages (st : Staging) (lx : LabelIdx) (label attr : String) (v : Value) (id : Nat) :
    (st.add lx label attr v id).changes.changes = st.changes.changes ++
      ((lx.ix.storedKeys st.changes.entity label attr v).map
        (fun kk => ((label, attr), ⟨kk.2, id, kk.1, true⟩))) := rfl

end Staging
end NI
