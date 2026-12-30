/-
# `Field` and the `Index` metadata (`graph/src/index/mod.rs`)

Line numbers are from origin/main (5c7af54f2), located by item name.

A Rust `HashMap` is modelled as an association list with unique keys; its
iteration order is unspecified in Rust, so every theorem below is either
order-independent or about `field_order`, which is the order-carrying list.
-/
namespace IndexLayer.Meta

inductive IType | range | fulltext | vector
  deriving DecidableEq, Repr

-- RUST graph/src/index/mod.rs `IndexType::in_redisearch` [PROVEN] Meta.IType.inRedisearch (both cfgs; `vi` = the `vector-index` cargo feature): inRedisearch_default, inRedisearch_feature, inRedisearch_range, inRedisearch_fulltext
/-- `IndexType::in_redisearch` (`mod.rs`, #4544): whether RediSearch holds an index of this type.
`vi` is the `vector-index` cargo feature: off (the default build), every type but Range; on, only
Fulltext (Vector is then the native index's). -/
def IType.inRedisearch (vi : Bool) (t : IType) : Bool := if vi then t == .fulltext else t != .range

/-- The default build: what `!= Range` said before #4544, so every model written with it is unchanged. -/
theorem IType.inRedisearch_default (t : IType) : IType.inRedisearch false t = (t != .range) := rfl

theorem IType.inRedisearch_feature (t : IType) : IType.inRedisearch true t = (t == .fulltext) := rfl

/-- Range is never RediSearch's, Fulltext always is, whatever the build. -/
theorem IType.inRedisearch_range (vi : Bool) : IType.inRedisearch vi .range = false := by
  cases vi <;> decide

theorem IType.inRedisearch_fulltext (vi : Bool) : IType.inRedisearch vi .fulltext = true := by
  cases vi <;> decide

/-- `TextIndexOptions` (only the fields the index layer reads). -/
structure TextOpts where
  weight : Option Nat := none
  nostem : Option Bool := none
  phonetic : Option String := none
  language : Option String := none
  stopwords : Option (List String) := none
  deriving DecidableEq, Repr

/-- `PHONETIC_OFF` (`text_index_options.rs`): C's code for "phonetic matching off"
(`INDEX_FIELD_DEFAULT_PHONETIC`), written on every fulltext field C did not enable. -/
def PHONETIC_OFF : String := "no"

-- RUST graph/src/index/text_index_options.rs `TextIndexOptions::phonetic_enabled` [PROVEN] Meta.TextOpts.phoneticEnabled: phoneticEnabled_off_spellings, phoneticEnabled_code, phoneticEnabled_iff_ne_no; fixed3514_phonetic_no_is_off (#3514)
/-- `TextIndexOptions::phonetic_enabled` (`text_index_options.rs`, #3514): any code but
absent, empty or `"no"` turns RediSearch's phonetic flag on. -/
def TextOpts.phoneticEnabled (o : TextOpts) : Bool :=
  o.phonetic.any fun p => decide (p ≠ "" ∧ p ≠ PHONETIC_OFF)

/-- Mirror of the Rust unit test `phonetic_off_spellings` (`text_index_options.rs`). -/
theorem phoneticEnabled_off_spellings (o : TextOpts) (h : o.phonetic = none ∨ o.phonetic = some ""
    ∨ o.phonetic = some PHONETIC_OFF) : o.phoneticEnabled = false := by
  rcases h with h | h | h <;> simp [TextOpts.phoneticEnabled, h, PHONETIC_OFF]

theorem phoneticEnabled_code (o : TextOpts) (p : String) (h : o.phonetic = some p) (h1 : p ≠ "")
    (h2 : p ≠ PHONETIC_OFF) : o.phoneticEnabled = true := by
  simp [TextOpts.phoneticEnabled, h, h1, h2]

/-- Main now agrees with C on every string: enabled iff the code is not C's `"no"`
(empty / absent are off on our side only, C never writes them). -/
theorem phoneticEnabled_iff_ne_no (o : TextOpts) (p : String) (h : o.phonetic = some p) (h1 : p ≠ "") :
    o.phoneticEnabled = true ↔ p ≠ PHONETIC_OFF := by
  simp [TextOpts.phoneticEnabled, h, h1]

theorem fixed3514_phonetic_no_is_off : (TextOpts.phoneticEnabled ⟨none, none, some PHONETIC_OFF, none, none⟩) = false := by
  decide

/-- `VectorIndexOptions`. -/
structure VecOpts where
  dimension : Nat
  sim : Option String
  deriving DecidableEq, Repr

structure Field where
  name : String
  ty : IType
  options : Option TextOpts
  vopts : Option VecOpts
  deriving DecidableEq, Repr

/- #3751 removed `Field::make_arr_names` and the array sub-field names: RediSearch holds no Range
field, so a `Field` is its name, type and the two option records. -/

/-- `Field::new` (`mod.rs`). -/
def Field.new (name : String) (ty : IType) (o : Option TextOpts) : Field :=
  { name, ty, options := o, vopts := none }

/-- `Field::new_with_vector_options` (`mod.rs`). -/
def Field.newVec (name : String) (ty : IType) (v : VecOpts) : Field :=
  { name, ty, options := none, vopts := some v }

/-- `PartialEq for Field` (`mod.rs`): name and type only. -/
def Field.beqF (a b : Field) : Bool := a.name == b.name && a.ty == b.ty
/-- `Hash for Field` (`mod.rs`): hashes the name only (`H` = any hasher). -/
def Field.hashF (H : String → Nat) (f : Field) : Nat := H f.name

/-- `Field::new`: name/type/options kept, no vector options. -/
theorem Field.new_spec (n : String) (t : IType) (o : Option TextOpts) :
    (Field.new n t o).name = n ∧ (Field.new n t o).ty = t ∧ (Field.new n t o).options = o ∧
    (Field.new n t o).vopts = none := ⟨rfl, rfl, rfl, rfl⟩

theorem Field.newVec_spec (n : String) (t : IType) (v : VecOpts) :
    (Field.newVec n t v).name = n ∧ (Field.newVec n t v).ty = t ∧ (Field.newVec n t v).options = none ∧
    (Field.newVec n t v).vopts = some v := ⟨rfl, rfl, rfl, rfl⟩

-- RUST graph/src/index/mod.rs `Field::options` [PROVEN] Meta.Field.accessors
-- RUST graph/src/index/mod.rs `Field::vector_options` [PROVEN] Meta.Field.accessors
-- RUST graph/src/index/mod.rs `Index::fields` [PROVEN] Meta.Idx.accessors
-- RUST graph/src/index/mod.rs `Index::field_order` [PROVEN] Meta.Idx.accessors, Inv
/-- Accessors `options`/`vector_options` (`mod.rs`) return the stored components. -/
theorem Field.accessors (n : String) (t : IType) (o : Option TextOpts) (v : Option VecOpts) :
    let f : Field := ⟨n, t, o, v⟩
    f.options = o ∧ f.vopts = v := ⟨rfl, rfl⟩

-- RUST graph/src/index/mod.rs `<Field as Hash>::hash` [PROVEN] Meta.Field.eq_hash (Eq/Hash consistency)
/-- `Eq`/`Hash` consistency (the `HashMap`/`HashSet` contract): equal fields hash equal. -/
theorem Field.eq_hash (H : String → Nat) (a b : Field) (h : a.beqF b = true) :
    a.hashF H = b.hashF H := by
  simp [Field.beqF] at h; simp [Field.hashF, h.1]

-- RUST graph/src/index/mod.rs `<Field as PartialEq>::eq` [PROVEN] Meta.Field.beqF_refl/beqF_symm, Field.eq_hash
theorem Field.beqF_refl (a : Field) : a.beqF a = true := by simp [Field.beqF]
theorem Field.beqF_symm (a b : Field) : a.beqF b = b.beqF a := by
  unfold Field.beqF
  have e1 : (a.name == b.name) = (b.name == a.name) := by
    rw [Bool.eq_iff_iff]; simp only [beq_iff_eq]; exact ⟨Eq.symm, Eq.symm⟩
  have e2 : (a.ty == b.ty) = (b.ty == a.ty) := by
    rw [Bool.eq_iff_iff]; simp only [beq_iff_eq]; exact ⟨Eq.symm, Eq.symm⟩
  rw [e1, e2]

/-! ## Association maps (the `HashMap`) -/

abbrev AMap (β : Type) := List (String × β)

namespace AMap
variable {β : Type}

def keys (m : AMap β) : List String := m.map (·.1)
def get (m : AMap β) (a : String) : Option β := (m.find? (·.1 == a)).map (·.2)
def upd (m : AMap β) (a : String) (v : β) : AMap β :=
  if a ∈ keys m then m.map (fun p => if p.1 = a then (a, v) else p) else m ++ [(a, v)]
def modify (m : AMap β) (a : String) (f : β → β) : AMap β :=
  m.map (fun p => if p.1 = a then (p.1, f p.2) else p)
def erase (m : AMap β) (a : String) : AMap β := m.filter (fun p => p.1 != a)

theorem keys_map_upd (m : AMap β) (a : String) (v : β) :
    keys (m.map (fun p => if p.1 = a then (a, v) else p)) = keys m := by
  induction m with
  | nil => rfl
  | cons p m ih =>
    simp only [List.map_cons, keys] at *
    by_cases h : p.1 = a <;> simp [h, ih]

theorem keys_upd (m : AMap β) (a : String) (v : β) :
    keys (upd m a v) = if a ∈ keys m then keys m else keys m ++ [a] := by
  unfold upd; split
  · exact keys_map_upd m a v
  · simp [keys]

theorem keys_modify (m : AMap β) (a : String) (f : β → β) : keys (modify m a f) = keys m := by
  induction m with
  | nil => rfl
  | cons p m ih =>
    simp only [modify, List.map_cons, keys] at *
    by_cases h : p.1 = a <;> simp [h, ih]

theorem keys_erase (m : AMap β) (a : String) : keys (erase m a) = (keys m).filter (· != a) := by
  induction m with
  | nil => rfl
  | cons p m ih =>
    simp only [erase, keys, List.filter_cons, List.map_cons] at *
    by_cases h : p.1 = a <;> simp [h, ih]

theorem get_cons (p : String × β) (m : AMap β) (a : String) :
    get (p :: m) a = if p.1 = a then some p.2 else get m a := by
  by_cases h : p.1 = a <;> simp [get, h]

theorem get_isSome (m : AMap β) (a : String) : (get m a).isSome ↔ a ∈ keys m := by
  induction m with
  | nil => simp [get, keys]
  | cons p m ih =>
    rw [get_cons]; simp only [keys, List.map_cons, List.mem_cons] at *
    by_cases h : p.1 = a
    · simp [h]
    · simp [h, ih, Ne.symm h]

theorem get_mapupd (m : AMap β) (a b : String) (v : β) :
    get (m.map (fun p => if p.1 = a then (a, v) else p)) b =
      if b = a ∧ a ∈ keys m then some v else get m b := by
  induction m with
  | nil => simp [get, keys]
  | cons p m ih =>
    simp only [List.map_cons]
    by_cases h1 : p.1 = a
    · simp only [h1, ite_true, get_cons, ih, keys, List.map_cons, List.mem_cons, true_or, and_true]
      by_cases h2 : a = b
      · subst h2; simp
      · simp [h2, Ne.symm h2]
    · have hk : (a ∈ keys (p :: m)) ↔ a ∈ keys m := by
        simp only [keys, List.map_cons, List.mem_cons]; exact ⟨fun h => h.resolve_left (fun e => h1 e.symm), Or.inr⟩
      simp only [h1, ite_false, get_cons, ih]
      by_cases h2 : p.1 = b
      · have : ¬ b = a := fun e => h1 (h2.trans e)
        simp [h2, this]
      · simp only [h2, ite_false]
        by_cases h3 : b = a
        · simp [h3, hk]
        · simp [h3]

theorem get_append (m : AMap β) (a b : String) (v : β) :
    get (m ++ [(a, v)]) b = match get m b with | some x => some x | none => if a = b then some v else none := by
  induction m with
  | nil => by_cases h : a = b <;> simp [get, h]
  | cons p m ih =>
    simp only [List.cons_append, get_cons, ih]
    by_cases h : p.1 = b <;> simp [h]

theorem get_upd (m : AMap β) (a b : String) (v : β) :
    get (upd m a v) b = if b = a then some v else get m b := by
  unfold upd; split
  · next h => rw [get_mapupd]; by_cases hb : b = a <;> simp [hb, h]
  · next h =>
    rw [get_append]
    by_cases hb : b = a
    · subst hb
      have : get m b = none := by
        cases hg : get m b
        · rfl
        · exact absurd ((get_isSome m b).mp (by simp [hg])) h
      simp [this]
    · cases get m b <;> simp [hb, Ne.symm hb]

theorem get_modify (m : AMap β) (a b : String) (f : β → β) :
    get (modify m a f) b = if b = a then (get m b).map f else get m b := by
  induction m with
  | nil => simp [modify, get]
  | cons p m ih =>
    simp only [modify, List.map_cons] at *
    by_cases h1 : p.1 = a
    · simp only [h1, ite_true, get_cons, ih]
      by_cases h2 : a = b
      · subst h2; simp
      · simp [h2, Ne.symm h2]
    · simp only [h1, ite_false, get_cons, ih]
      by_cases h2 : p.1 = b
      · subst h2; simp [h1]
      · simp [h2]

theorem get_erase (m : AMap β) (a b : String) :
    get (erase m a) b = if b = a then none else get m b := by
  induction m with
  | nil => simp [erase, get]
  | cons p m ih =>
    by_cases h1 : p.1 = a
    · have e : erase (p :: m) a = erase m a := by simp [erase, h1]
      rw [e, ih, get_cons]
      by_cases h2 : b = a
      · simp [h2]
      · have : ¬ p.1 = b := fun h => h2 (h.symm.trans h1)
        simp [h2, this]
    · have e : erase (p :: m) a = p :: erase m a := by simp [erase, h1]
      rw [e, get_cons, ih, get_cons]
      by_cases h2 : p.1 = b
      · have : ¬ b = a := fun h => h1 (h2.trans h)
        simp [h2, this]
      · simp [h2]

theorem nodup_keys_upd (m : AMap β) (a : String) (v : β) (h : (keys m).Nodup) :
    (keys (upd m a v)).Nodup := by
  rw [keys_upd]; split
  · exact h
  · next ha => exact List.nodup_append.mpr ⟨h, by simp, by simp; intro x hx hxa; subst hxa; exact ha hx⟩

theorem nodup_keys_erase (m : AMap β) (a : String) (h : (keys m).Nodup) : (keys (erase m a)).Nodup := by
  rw [keys_erase]; exact h.filter _

end AMap
end IndexLayer.Meta
