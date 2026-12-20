/-!
# Vectors in the attribute store (`graph/src/graph/attribute_store.rs`)

An entity's span holds an entry for each attribute it has: a value stored in its block, or
a vector marker (`Tag::Vector`). The marked vector is in that attribute's `VectorStore`,
under the entity's id. This models one version of the store:
- spans and vector stores are functions, and an id and an attribute are `Nat`s;
- a vector is abstract (`V`), and so is every other value (`B`);
- bytes, blocks and copy-on-write are not modelled: versions are values, as in `Store.lean`.

The claim: every write keeps the markers and the vectors in step (`InStep`), and a read
returns what the last write of that attribute wrote.

`holds_vectors` answers from whether the stores keep a table, which is outside the model. The write theorems
take its contract as a hypothesis (`GuardSound`): it says "no vector" only when none is
held.
-/

namespace AttributeVectors

variable {V B : Type}

/-- The value a write carries: `Value::VecF32`, any other storable value, or `Value::Null`,
    which removes the attribute. -/
inductive Val (V B : Type) where
  | vec (v : V)
  | other (b : B)
  | null

/-- A span entry: a vector marker, or a value stored in the block. -/
inductive Entry (B : Type) where
  | marker
  | stored (b : B)

/-- One version of the store. `span k a` is entity `k`'s entry for attribute `a`;
    `store a k` is attribute `a`'s vector for entity `k`. -/
structure Attrs (V B : Type) where
  span : Nat → Nat → Option (Entry B)
  store : Nat → Nat → Option V

/-- Writes `x` at `(i, j)`. -/
def upd2 {α : Type} (f : Nat → Nat → α) (i j : Nat) (x : α) : Nat → Nat → α :=
  fun i' j' => if i' = i ∧ j' = j then x else f i' j'

@[simp] theorem upd2_same {α : Type} (f : Nat → Nat → α) (i j : Nat) (x : α) :
    upd2 f i j x i j = x := by
  simp [upd2]

theorem upd2_other {α : Type} (f : Nat → Nat → α) {i j i' j' : Nat} (x : α)
    (h : ¬ (i' = i ∧ j' = j)) : upd2 f i j x i' j' = f i' j' := by
  unfold upd2
  split
  · exact absurd ‹_› h
  · rfl

/-- Each marker has its vector, and each vector its marker. -/
def InStep (s : Attrs V B) : Prop :=
  ∀ k a, s.span k a = some .marker ↔ s.store a k ≠ none

-- RUST graph/src/graph/attribute_store.rs `<AttributeStore as Default>::default` [PROVEN] inStep_empty
/-- `AttributeStore::default`: no span and no vector. -/
def empty : Attrs V B := ⟨fun _ _ => none, fun _ _ => none⟩

theorem inStep_empty : InStep (empty : Attrs V B) := by
  intro k a
  simp [empty]

-- RUST graph/src/graph/attribute_store.rs `EntityVectors::get` [CONDITIONAL] marker_has_vector, read_setAttr_self. Rests on InStep, which the writes keep under GuardSound: holds_vectors is false only when no vector is held, tested by writes_keep_each_marker_and_its_vector_together
-- RUST graph/src/graph/attribute_store.rs `AttributeStore::vectors_of` [PROVEN] read (the entity's id, paired with its version's stores), read_setAttr_self
-- RUST graph/src/graph/attribute_store.rs `AttributeStore::vector_stores` [PROVEN] Attrs.store (`None` is the empty store), read_setAttr_self
/-- A read of `k`'s attribute `a` (`Block::unpack`): a marker reads its vector through
    `EntityVectors::get`, which expects the vector to be there. `marker_has_vector` shows it
    always is. -/
def read (s : Attrs V B) (k a : Nat) : Val V B :=
  match s.span k a with
  | some .marker =>
    match s.store a k with
    | some v => .vec v
    | none => .null
  | some (.stored b) => .other b
  | none => .null

/-- `EntityVectors::get`'s `expect` never fires: a marked vector is in its store. -/
theorem marker_has_vector (s : Attrs V B) (h : InStep s) (k a : Nat)
    (hm : s.span k a = some .marker) : ∃ v, s.store a k = some v := by
  have hs := (h k a).mp hm
  cases e : s.store a k with
  | none => exact absurd e hs
  | some v => exact ⟨v, rfl⟩

/-- `holds_vectors`'s contract: it says "no vector" only when no vector is held. -/
def GuardSound (guard : (Nat → Nat → Option V) → Bool) : Prop :=
  ∀ st, guard st = false → ∀ a k, st a k = none

/-- A guard that always says "held" is sound: `remove_vector` on its own removes
    unconditionally, which is a write at this guard. -/
theorem guardSound_true : GuardSound (V := V) (fun _ => true) := by
  intro st h
  simp at h

/-- One pair's effect on the span (`merge_span`): a vector leaves a marker, another value
    is stored, and null removes the entry. -/
def spanStep (span : Nat → Nat → Option (Entry B)) (k a : Nat) :
    Val V B → Nat → Nat → Option (Entry B)
  | .vec _ => upd2 span k a (some .marker)
  | .other b => upd2 span k a (some (.stored b))
  | .null => upd2 span k a none

-- RUST graph/src/graph/attribute_store.rs `AttributeStore::set_vector` [PROVEN] storeStep (its `vec` arm), read_setAttr_self, inStep_setAttr
-- RUST graph/src/graph/vector_store.rs `SharedVector::holders` [NOT COVERED] the holder count, and so which allocation set_vector stores (the write's own or a copy), is outside the model, where a stored value is the value written either way; tested by a_vector_nothing_else_holds_is_stored_not_copied and a_vector_set_from_another_entitys_is_its_own_allocation
-- RUST graph/src/graph/vector_store.rs `VectorStore::vector_bytes` [NOT COVERED] bytes are outside the model; checked against a walk of the tree by every test that calls walked, and against the markers by assert_in_step
-- RUST graph/src/graph/vector_store.rs `VectorStores::vector_bytes` [NOT COVERED] bytes are outside the model; checked against the markers by assert_in_step, and by a_vector_set_from_another_entitys_is_its_own_allocation, whose structural report subtracts it
-- RUST graph/src/graph/vector_store.rs `VectorStores::is_empty` [NOT COVERED] whether the table exists, outside the model; it is holds_vectors' answer, checked against the markers by assert_in_step and by vector_stores_find_each_attribute_and_copy_on_write
-- RUST graph/src/graph/vector_store.rs `VectorStores::remove` [NOT COVERED] the attribute table's search and the drop of an emptied store or table are outside the model, where a removal is storeStep's null arm at the always-true guard; tested by vector_stores_find_each_attribute_and_copy_on_write and by assert_in_step, which checks a store with no vector keeps no table
-- RUST graph/src/graph/attribute_store.rs `AttributeStore::remove_vector` [PROVEN] storeStep (its `other` and `null` arms) and clear at the always-true guard, since remove_vector itself checks nothing; inStep_setAttr and inStep_clear at that guard, whose GuardSound is guardSound_true
/-- One pair's effect on the stores (`update_vectors`): a vector goes in its attribute's
    store, and any other value, or null, takes the attribute's vector out, unless the guard
    says none is held. -/
def storeStep (guard : (Nat → Nat → Option V) → Bool) (store : Nat → Nat → Option V)
    (k a : Nat) : Val V B → Nat → Nat → Option V
  | .vec v => upd2 store a k (some v)
  | .other _ => if guard store then upd2 store a k none else store
  | .null => if guard store then upd2 store a k none else store

/-- One attribute's write, span and stores together. -/
def setAttr (guard : (Nat → Nat → Option V) → Bool) (s : Attrs V B) (k a : Nat)
    (v : Val V B) : Attrs V B :=
  ⟨spanStep s.span k a v, storeStep guard s.store k a v⟩

/-- A guarded removal changes nothing at `(a', k')` other than `(a, k)`. -/
theorem guarded_other (guard : (Nat → Nat → Option V) → Bool) (store : Nat → Nat → Option V)
    {a k a' k' : Nat} (h : ¬ (a' = a ∧ k' = k)) :
    (if guard store then upd2 store a k none else store) a' k' = store a' k' := by
  cases guard store <;> simp [upd2_other _ _ h]

/-- A guarded removal leaves no vector at `(a, k)`, when the guard is sound. -/
theorem guarded_self (guard : (Nat → Nat → Option V) → Bool) (hg : GuardSound guard)
    (store : Nat → Nat → Option V) (a k : Nat) :
    (if guard store then upd2 store a k none else store) a k = none := by
  cases e : guard store
  · simp only [Bool.false_eq_true, ↓reduceIte]
    exact hg store e a k
  · simp

theorem setAttr_span_other (guard : (Nat → Nat → Option V) → Bool) (s : Attrs V B)
    {k a k' a' : Nat} (v : Val V B) (h : ¬ (k' = k ∧ a' = a)) :
    (setAttr guard s k a v).span k' a' = s.span k' a' := by
  cases v <;> simp only [setAttr, spanStep, upd2_other _ _ h]

theorem setAttr_store_other (guard : (Nat → Nat → Option V) → Bool) (s : Attrs V B)
    {k a k' a' : Nat} (v : Val V B) (h : ¬ (k' = k ∧ a' = a)) :
    (setAttr guard s k a v).store a' k' = s.store a' k' := by
  have h' : ¬ (a' = a ∧ k' = k) := fun ⟨e1, e2⟩ => h ⟨e2, e1⟩
  cases v with
  | vec x => simp only [setAttr, storeStep, upd2_other _ _ h']
  | other b => exact guarded_other guard s.store h'
  | null => exact guarded_other guard s.store h'

/-- A write keeps the markers and the vectors in step. -/
theorem inStep_setAttr (guard : (Nat → Nat → Option V) → Bool) (hg : GuardSound guard)
    (s : Attrs V B) (h : InStep s) (k a : Nat) (v : Val V B) :
    InStep (setAttr guard s k a v) := by
  intro k' a'
  by_cases e : k' = k ∧ a' = a
  · obtain ⟨rfl, rfl⟩ := e
    cases v with
    | vec x => simp [setAttr, spanStep, storeStep]
    | other b =>
      have := guarded_self guard hg s.store a' k'
      simp [setAttr, spanStep, storeStep, this]
    | null =>
      have := guarded_self guard hg s.store a' k'
      simp [setAttr, spanStep, storeStep, this]
  · rw [setAttr_span_other guard s v e, setAttr_store_other guard s v e]
    exact h k' a'

/-- A read of the attribute just written returns the value written. -/
theorem read_setAttr_self (guard : (Nat → Nat → Option V) → Bool) (s : Attrs V B)
    (k a : Nat) (v : Val V B) : read (setAttr guard s k a v) k a = v := by
  cases v <;> simp [read, setAttr, spanStep, storeStep]

/-- A write changes no other entity's or attribute's read. -/
theorem read_setAttr_other (guard : (Nat → Nat → Option V) → Bool) (s : Attrs V B)
    {k a k' a' : Nat} (v : Val V B) (h : ¬ (k' = k ∧ a' = a)) :
    read (setAttr guard s k a v) k' a' = read s k' a' := by
  simp only [read, setAttr_span_other guard s v h, setAttr_store_other guard s v h]

-- RUST graph/src/graph/attribute_store.rs `AttributeStore::update_vectors` [CONDITIONAL] write's store half, every pair in turn; inStep_write, read_write_mem, read_write_absent. Rests on GuardSound: holds_vectors is false only when no vector is held, a byte count tested by writes_keep_each_marker_and_its_vector_together; and on each update naming an attribute at most once, the contract of every span write (debug-asserted in update_vectors), where the model's span, a function, keeps one entry per attribute
/-- `insert_attrs` and `insert_attrs_rows` for one entity: `update_vectors(updates)` over
    every pair, then `merge_span(updates)` over every pair. The Rust's updates name each
    attribute at most once; for those, the span the model keeps per attribute is the
    Rust's span. -/
def write (guard : (Nat → Nat → Option V) → Bool) (s : Attrs V B) (k : Nat)
    (ups : List (Nat × Val V B)) : Attrs V B :=
  ⟨ups.foldl (fun span p => spanStep span k p.1 p.2) s.span,
   ups.foldl (fun store p => storeStep guard store k p.1 p.2) s.store⟩

/-- The two passes touch disjoint state, so they are one write per pair, in order. -/
theorem write_cons (guard : (Nat → Nat → Option V) → Bool) (s : Attrs V B) (k : Nat)
    (p : Nat × Val V B) (ps : List (Nat × Val V B)) :
    write guard s k (p :: ps) = write guard (setAttr guard s k p.1 p.2) k ps := rfl

theorem inStep_write (guard : (Nat → Nat → Option V) → Bool) (hg : GuardSound guard)
    (k : Nat) (ups : List (Nat × Val V B)) :
    ∀ s : Attrs V B, InStep s → InStep (write guard s k ups) := by
  induction ups with
  | nil => intro s h; exact h
  | cons p ps ih =>
    intro s h
    rw [write_cons]
    exact ih _ (inStep_setAttr guard hg s h k p.1 p.2)

/-- An attribute no pair names reads as it did. -/
theorem read_write_absent (guard : (Nat → Nat → Option V) → Bool) (k : Nat)
    (ups : List (Nat × Val V B)) :
    ∀ (s : Attrs V B) (k' a : Nat), (k' ≠ k ∨ a ∉ ups.map Prod.fst) →
      read (write guard s k ups) k' a = read s k' a := by
  induction ups with
  | nil => intro s k' a _; rfl
  | cons p ps ih =>
    intro s k' a hn
    rw [write_cons]
    have hne : ¬ (k' = k ∧ a = p.1) := by
      intro ⟨e1, e2⟩
      cases hn with
      | inl hk => exact hk e1
      | inr ha => exact ha (by simp [e2])
    have hn' : k' ≠ k ∨ a ∉ ps.map Prod.fst := by
      cases hn with
      | inl hk => exact Or.inl hk
      | inr ha => exact Or.inr (fun hm => ha (List.mem_cons_of_mem _ hm))
    rw [ih _ k' a hn', read_setAttr_other guard s p.2 hne]

/-- With distinct attributes, each pair's attribute reads the pair's value. -/
theorem read_write_mem (guard : (Nat → Nat → Option V) → Bool) (k : Nat)
    (ups : List (Nat × Val V B)) :
    (ups.map Prod.fst).Nodup → ∀ (s : Attrs V B) (a : Nat) (v : Val V B), (a, v) ∈ ups →
      read (write guard s k ups) k a = v := by
  induction ups with
  | nil => intro _ s a v hm; cases hm
  | cons p ps ih =>
    intro hd s a v hm
    rw [write_cons]
    have hd2 : (p.1 :: ps.map Prod.fst).Nodup := hd
    have ⟨hp, hd'⟩ := List.nodup_cons.mp hd2
    rcases List.mem_cons.mp hm with e | hm'
    · subst e
      rw [read_write_absent guard k ps _ k a (Or.inr hp), read_setAttr_self]
    · exact ih hd' _ a v hm'

-- RUST graph/src/graph/attribute_store.rs `AttributeStore::remove_vectors` [CONDITIONAL] clear's store half; clear_removes_vectors, inStep_clear. Rests on GuardSound: holds_vectors is false only when no vector is held, a byte count tested by writes_keep_each_marker_and_its_vector_together
/-- Whether an entry is a vector marker. -/
def marked : Option (Entry B) → Bool
  | some .marker => true
  | _ => false

theorem marked_iff (e : Option (Entry B)) : marked e = true ↔ e = some .marker := by
  cases e with
  | none => simp [marked]
  | some x => cases x <;> simp [marked]

/-- `remove_all` for entity `k`: `remove_vectors` takes out the vector of every attribute
    `k`'s span marks (nothing, if the guard says no vector is held), then the span goes. -/
def clear (guard : (Nat → Nat → Option V) → Bool) (s : Attrs V B) (k : Nat) : Attrs V B :=
  ⟨fun k' a => if k' = k then none else s.span k' a,
   if guard s.store then
     fun a k' => if k' = k ∧ marked (s.span k a) = true then none else s.store a k'
   else s.store⟩

/-- Removing the marked vectors removes all of `k`'s vectors. -/
theorem clear_removes_vectors (guard : (Nat → Nat → Option V) → Bool) (hg : GuardSound guard)
    (s : Attrs V B) (h : InStep s) (k a : Nat) : (clear guard s k).store a k = none := by
  simp only [clear]
  cases e : guard s.store
  · simp only [Bool.false_eq_true, ↓reduceIte]
    exact hg s.store e a k
  · simp only [↓reduceIte]
    by_cases hm : s.span k a = some .marker
    · simp [(marked_iff _).mpr hm]
    · have hm' : ¬ (marked (s.span k a) = true) := fun h' => hm ((marked_iff _).mp h')
      simp only [true_and, hm']
      exact Classical.byContradiction fun hs => hm ((h k a).mpr hs)

theorem inStep_clear (guard : (Nat → Nat → Option V) → Bool) (hg : GuardSound guard)
    (s : Attrs V B) (h : InStep s) (k : Nat) : InStep (clear guard s k) := by
  intro k' a
  by_cases e : k' = k
  · subst e
    rw [clear_removes_vectors guard hg s h k' a]
    simp [clear]
  · have hspan : (clear guard s k).span k' a = s.span k' a := by simp [clear, e]
    have hstore : (clear guard s k).store a k' = s.store a k' := by
      simp only [clear]
      cases guard s.store <;> simp [e]
    rw [hspan, hstore]
    exact h k' a

theorem read_clear_self (guard : (Nat → Nat → Option V) → Bool) (s : Attrs V B) (k a : Nat) :
    read (clear guard s k) k a = .null := by
  simp [read, clear]

theorem read_clear_other (guard : (Nat → Nat → Option V) → Bool) (s : Attrs V B)
    {k k' : Nat} (a : Nat) (e : k' ≠ k) : read (clear guard s k) k' a = read s k' a := by
  have hspan : (clear guard s k).span k' a = s.span k' a := by simp [clear, e]
  have hstore : (clear guard s k).store a k' = s.store a k' := by
    simp only [clear]
    cases guard s.store <;> simp [e]
  simp only [read, hspan, hstore]

-- RUST graph/src/graph/attribute_store.rs `AttributeStore::set_span` [CONDITIONAL] replace; inStep_replace, read_replace_mem, read_replace_absent. Rests on GuardSound: holds_vectors is false only when no vector is held, a byte count tested by writes_keep_each_marker_and_its_vector_together; and on each update naming an attribute at most once, the contract of every span write (debug-asserted in update_vectors), where the model's span, a function, keeps one entry per attribute
/-- `set_span`: `k`'s attributes become exactly `pairs` (`import_attrs`,
    `import_attrs_resolved`, the decoder). `remove_vectors`, then `update_vectors(pairs)`,
    then `DataBlock::set_span`, which writes `pairs` over the emptied span. -/
def replace (guard : (Nat → Nat → Option V) → Bool) (s : Attrs V B) (k : Nat)
    (pairs : List (Nat × Val V B)) : Attrs V B :=
  write guard (clear guard s k) k pairs

theorem inStep_replace (guard : (Nat → Nat → Option V) → Bool) (hg : GuardSound guard)
    (s : Attrs V B) (h : InStep s) (k : Nat) (pairs : List (Nat × Val V B)) :
    InStep (replace guard s k pairs) :=
  inStep_write guard hg k pairs _ (inStep_clear guard hg s h k)

theorem read_replace_mem (guard : (Nat → Nat → Option V) → Bool) (s : Attrs V B) (k : Nat)
    (pairs : List (Nat × Val V B)) (hd : (pairs.map Prod.fst).Nodup) (a : Nat) (v : Val V B)
    (hm : (a, v) ∈ pairs) : read (replace guard s k pairs) k a = v :=
  read_write_mem guard k pairs hd _ a v hm

/-- An attribute the new set lacks is gone, its vector with it (`inStep_replace`). -/
theorem read_replace_absent (guard : (Nat → Nat → Option V) → Bool) (s : Attrs V B) (k : Nat)
    (pairs : List (Nat × Val V B)) (a : Nat) (ha : a ∉ pairs.map Prod.fst) :
    read (replace guard s k pairs) k a = .null := by
  rw [replace, read_write_absent guard k pairs _ k a (Or.inr ha), read_clear_self]

/-! ## Rust functions covered without a declaration of their own -/

-- RUST graph/src/graph/attribute_store.rs `AttributeStore::holds_vectors` [NOT COVERED] whether the stores keep a table, outside the model; its contract is GuardSound, the hypothesis of the CONDITIONAL rows; tested by writes_keep_each_marker_and_its_vector_together, whose assert_in_step checks it against the markers

end AttributeVectors
