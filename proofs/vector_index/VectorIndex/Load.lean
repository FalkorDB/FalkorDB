import VectorIndex.Version

/-!
# A save and a load of one index (#4329)

#4329's claim, copied unchanged, and a model of what the RDB holds of a vector index: its definition
(`src/serializers/mod.rs`), and nothing of its graphs. A load reads the definition and the entities, and
then creates the index from them (`decoder::rebuild_indexes`), as CREATE does. So the index builds,
unless its label is empty.

`load_save` and `load_cases` are about any version whose definition fits in the file (`Storable`).
`Examples.lean` shows that every version a caller can reach is one, and there the claim is proved.

The definition is five words of 64 bits, in the file's order: the dimension, M, efConstruction,
efRuntime and the metric's number. A default is written as its value, so a loaded index is given it.

What the model leaves out:
- **The entities' bytes** (`Entities`): any codec that reads what it wrote. The real one is
  proofs/graph_persist's.
- **The rest of the file**: its tags, the label's other indexes and the index's own label and attribute.
  tests/flow/test_rdb_load.py's testVectorIndexOptions reads the words back from a saved graph.
- **When the build runs**: beside the server, tested by testVectorIndexLoadBuilds there.
-/

namespace VectorIndex4030

/-- #4329, for L5 and L6: a load reports the saved options and builds unless the label is
    empty. With the claims above, #4329 proves L1, L2, L3, L5, L6 and L7's examples. -/
def SaveLoad (M : Model) : Prop :=
  (∀ v, Published M.toEngine v → ∃ u, M.load (M.save v) = some u ∧ M.options u = M.options v) ∧
  ∀ b v, M.load b = some v → (M.options v ≠ none → M.ids v ≠ [] → M.building v = true) ∧
    (M.ids v = [] → M.building v = false ∧ ∀ o, M.options v = some o → Holds M o v)

end VectorIndex4030

namespace VectorIndex.Load

open VectorIndex4030 VectorIndex.Version

/-! ## Words -/

/-- The `count` lowest bytes of `n`, the lowest first. -/
def bytes : Nat → Nat → List UInt8
  | 0, _ => []
  | count + 1, n => UInt8.ofNat n :: bytes count (n / 256)

/-- The number in the first `count` bytes, and the bytes after them. -/
def number : Nat → List UInt8 → Option (Nat × List UInt8)
  | 0, rest => some (0, rest)
  | _ + 1, [] => none
  | count + 1, b :: rest => (number count rest).map fun read => (b.toNat + 256 * read.1, read.2)

theorem number_bytes (count n : Nat) (rest : List UInt8) (h : n < 256 ^ count) :
    number count (bytes count n ++ rest) = some (n, rest) := by
  induction count generalizing n with
  | zero =>
    have : n = 0 := by simpa using h
    simp [bytes, number, this]
  | succ count ih =>
    have hrest : n / 256 < 256 ^ count := by
      rw [Nat.pow_succ] at h
      exact Nat.div_lt_of_lt_mul (by rwa [Nat.mul_comm] at h)
    simp only [bytes, List.cons_append, number, ih _ hrest, Option.map_some, Option.some.injEq, Prod.mk.injEq,
      and_true, UInt8.toNat_ofNat']
    omega

theorem number_lt (count : Nat) (bs rest : List UInt8) (n : Nat) (h : number count bs = some (n, rest)) :
    n < 256 ^ count := by
  induction count generalizing bs rest n with
  | zero => simp only [number, Option.some.injEq, Prod.mk.injEq] at h; omega
  | succ count ih =>
    cases bs with
    | nil => simp [number] at h
    | cons b bs =>
      simp only [number, Option.map_eq_some_iff, Prod.mk.injEq] at h
      obtain ⟨⟨m, rest'⟩, hm, hn, _⟩ := h
      have hm := ih _ _ _ hm
      have hb := b.toNat_lt
      rw [Nat.pow_succ]
      simp only at hn
      omega

/-! ## The definition -/

def metricNumber (name : String) : Nat :=
  if name = "cosine" then 2 else if name = "ip" then 1 else 0

def metricName : Nat → Option String
  | 0 => some "euclidean"
  | 1 => some "ip"
  | 2 => some "cosine"
  | _ => none

def word (n : Nat) : List UInt8 := bytes 8 n

def definition (g : Given) : List UInt8 :=
  word g.dim ++ (word (g.m.getD 16) ++ (word (g.efConstruction.getD 200) ++
    (word (g.efRuntime.getD 10) ++ word (metricNumber g.metric.toLower))))

def readDefinition (bs : List UInt8) : Option (Given × List UInt8) := do
  let (dim, bs) ← number 8 bs
  let (m, bs) ← number 8 bs
  let (efConstruction, bs) ← number 8 bs
  let (efRuntime, bs) ← number 8 bs
  let (metric, bs) ← number 8 bs
  let metric ← metricName metric
  some ({ dim, metric, m := some m, efConstruction := some efConstruction, efRuntime := some efRuntime }, bs)

/-- What CREATE accepts, so what the file can hold: an integer literal of Cypher is below 2⁶³, the metric
    is one of the three, and the index takes the dimension and M together. -/
structure Storable (g : Given) : Prop where
  accepted : refuses g = false
  dim : g.dim < 2 ^ 64
  m : g.m.getD 16 < 2 ^ 64
  efConstruction : g.efConstruction.getD 200 < 2 ^ 64
  efRuntime : g.efRuntime.getD 10 < 2 ^ 64
  metric : g.metric.toLower = "euclidean" ∨ g.metric.toLower = "ip" ∨ g.metric.toLower = "cosine"

/-- The definition as a load gives it: the defaults filled in. -/
def filled (g : Given) : Given :=
  { dim := g.dim, metric := g.metric.toLower, m := some (g.m.getD 16)
    efConstruction := some (g.efConstruction.getD 200), efRuntime := some (g.efRuntime.getD 10) }

theorem lower_names : "euclidean".toLower = "euclidean" ∧ "ip".toLower = "ip" ∧ "cosine".toLower = "cosine" := by
  decide +kernel

theorem metric_reads {name : String} (h : name = "euclidean" ∨ name = "ip" ∨ name = "cosine") :
    metricName (metricNumber name) = some name ∧ metricNumber name < 256 ^ 8 ∧ name.toLower = name := by
  rcases h with rfl | rfl | rfl
  · exact ⟨by decide, by decide, lower_names.1⟩
  · exact ⟨by decide, by decide, lower_names.2.1⟩
  · exact ⟨by decide, by decide, lower_names.2.2⟩

theorem filled_resolve {g : Given} (h : Storable g) : (filled g).resolve = g.resolve := by
  simp [filled, Given.resolve, (metric_reads h.metric).2.2]

theorem filled_accepted {g : Given} (h : Storable g) : refuses (filled g) = false :=
  h.accepted

theorem readDefinition_definition {g : Given} (h : Storable g) (rest : List UInt8) :
    readDefinition (definition g ++ rest) = some (filled g, rest) := by
  obtain ⟨hname, hnumber, _⟩ := metric_reads h.metric
  have hword : ∀ n rest, n < 2 ^ 64 → number 8 (word n ++ rest) = some (n, rest) :=
    fun n rest hn => number_bytes 8 n rest (by simpa using hn)
  simp [readDefinition, definition, filled, List.append_assoc, hword _ _ h.dim, hword _ _ h.m,
    hword _ _ h.efConstruction, hword _ _ h.efRuntime, hword _ _ (by simpa using hnumber), hname]

/-! ## A version -/

/-- The entities of a version: what the index is built from. -/
structure Entities where
  ids : List EntityId
  fits : ∀ x ∈ ids, x < 2 ^ 64
  prop : EntityId → Option Val

/-- How the file holds the entities, after the definitions: any way that reads what it wrote. -/
structure Codec where
  save : Entities → List UInt8
  load : List UInt8 → Option Entities
  reads : ∀ e, (load (save e)).isSome = true

def entitiesOf (v : Version) : Entities := ⟨v.ids, v.fits, v.prop⟩

def save (c : Codec) (v : Version) : ByteArray :=
  ⟨((match v.index with
    | none => word 0
    | some i => word 1 ++ definition i.given) ++ c.save (entitiesOf v)).toArray⟩

def noIndex (e : Entities) : Version := { ids := e.ids, fits := e.fits, prop := e.prop, index := none }

/-- `decoder::rebuild_indexes`: the index is created once the entities are in the graph. A definition that
    CREATE refuses leaves the graph without the index. -/
def rebuild (e : Entities) (g : Given) : Version :=
  match create (noIndex e) g with
  | .ok v => v
  | .error _ => noIndex e

def load (c : Codec) (b : ByteArray) : Option Version := do
  let (indexes, bs) ← number 8 b.data.toList
  if indexes = 0 then
    (c.load bs).map noIndex
  else
    let (given, bs) ← readDefinition bs
    (c.load bs).map (rebuild · given)

theorem rebuild_accepted (e : Entities) (g : Given) (h : refuses g = false) :
    rebuild e g = { noIndex e with index := some (Index.new g (!e.ids.isEmpty)) } := by
  simp [rebuild, create, noIndex, h]

theorem rebuild_refused (e : Entities) (g : Given) (h : refuses g = true) : rebuild e g = noIndex e := by
  simp [rebuild, create, noIndex, h]

/-- A save and a load keep the options. -/
theorem load_save (c : Codec) (v : Version) (h : ∀ i, v.index = some i → Storable i.given) :
    ∃ u, load c (save c v) = some u ∧
      u.index.map (·.given.resolve) = v.index.map (·.given.resolve) := by
  obtain ⟨e, he⟩ := Option.isSome_iff_exists.1 (c.reads (entitiesOf v))
  cases hi : v.index with
  | none =>
    refine ⟨noIndex e, ?_, rfl⟩
    simp [load, save, hi, word, number_bytes, he]
  | some i =>
    have hs := h i hi
    refine ⟨rebuild e (filled i.given), ?_, ?_⟩
    · simp [load, save, hi, word, number_bytes, List.append_assoc, readDefinition_definition hs, he]
    · simp [rebuild_accepted _ _ (filled_accepted hs), Index.new, filled_resolve hs]

/-- What a load gives, from any bytes: no index, or a new one from a definition that fits in the file. -/
theorem load_cases (c : Codec) (b : ByteArray) (v : Version) (h : load c b = some v) :
    v.index = none ∨ ∃ g, Storable g ∧ v.index = some (Index.new g (!v.ids.isEmpty)) := by
  simp only [load, bind, Option.bind_eq_some_iff] at h
  obtain ⟨⟨indexes, bs⟩, _, h⟩ := h
  simp only at h
  split at h
  · obtain ⟨e, _, rfl⟩ := Option.map_eq_some_iff.1 h
    exact .inl rfl
  · obtain ⟨⟨g, bs'⟩, hg, h⟩ := Option.bind_eq_some_iff.1 h
    obtain ⟨e, _, rfl⟩ := Option.map_eq_some_iff.1 h
    cases hr : refuses g with
    | true => exact .inl (by simp [rebuild_refused e g hr, noIndex])
    | false =>
      refine .inr ⟨g, ?_, by simp [rebuild_accepted e g hr, noIndex]⟩
      simp only [readDefinition, bind, Option.bind_eq_some_iff] at hg
      obtain ⟨⟨dim, _⟩, h1, ⟨m, _⟩, h2, ⟨efc, _⟩, h3, ⟨efr, _⟩, h4, ⟨metric, _⟩, h5, name, h6, hg⟩ := hg
      simp only [Option.some.injEq, Prod.mk.injEq] at hg
      obtain ⟨rfl, _⟩ := hg
      have hname : name.toLower = "euclidean" ∨ name.toLower = "ip" ∨ name.toLower = "cosine" := by
        obtain ⟨l1, l2, l3⟩ := lower_names
        unfold metricName at h6
        split at h6 <;> simp only [Option.some.injEq, reduceCtorEq] at h6 <;> subst h6 <;> simp [l1, l2, l3]
      exact ⟨hr, by simpa using number_lt _ _ _ _ h1, by simpa using number_lt _ _ _ _ h2,
        by simpa using number_lt _ _ _ _ h3, by simpa using number_lt _ _ _ _ h4, hname⟩

end VectorIndex.Load
