import PendingCommit.Props
import PendingCommit.ContentCompact
/-
# `Pending` property staging, validation and reads (pending.rs: validation and `flatten_label_map` , node attributes :568-662, relationship attributes :979-1066)

* `rustUpsert_eq` — the `binary_search_by_key` + `entry[pos].1 = value` /
  `Vec::insert(pos, …)` in `set_node_attribute` (:595) and
  `set_relationship_attribute` (:1005) is `Props.upsert` on a sorted list, so
  `Props.stage_sorted_lastWrite` / `read_your_writes_*` apply to the Rust code.
* `lookupSorted_eq` — `lookup_sorted` (:144) is first-match `get`.
* `validate_spec`, `validate_depth`, `validate_nest` — `is_valid_property` (:79),
  `validate_list_property` (:98), `validate_property` (:107), `validate_*`:
  scalars, `String`, `Point`, `VecF32`, temporal values, and lists whose elements are
  (recursively) valid and non-null; `Null` only at top level. A value is accepted exactly when
  it is `isValid` (`validate_depth`). #4471 removed the depth bound (#3339) from the validator:
  every value a query holds is already at most `MAX_VALUE_NESTING` (4096) deep, because every
  place that builds a list or map calls `check_nesting` (proofs/core `FalkorCore.Nest`), so the
  validator accepts any depth it is handed (`validate_nest`). (Same as C on live servers: `[[1]]`
  accepted, `[1, null]`, maps and lists of maps rejected.)
* `flatten_spec` — `flatten_label_map` (:61) emits parallel arrays whose zip
  is every `(node, label)` pair, total length = Σ labels.
* `setAttr_spec`, `setAttrs_spec`, `clearAttrs_spec`, `getAttr_spec`,
  `updateAttrs_spec` — the node/relationship staging API.
-/
namespace PendingCommit.PA

/-! ## Finite maps (`FxHashMap<u64, V>`) as association lists with unique keys -/

abbrev FMap (V : Type) := List (Nat × V)

def fget {V : Type} : FMap V → Nat → Option V
  | [], _ => none
  | (a, b) :: m, k => if a = k then some b else fget m k
def fset {V : Type} (m : FMap V) (k : Nat) (v : V) : FMap V := (k, v) :: m.filter (·.1 != k)
def frem {V : Type} (m : FMap V) (k : Nat) : FMap V := m.filter (·.1 != k)

theorem fget_filter_ne {V : Type} (m : FMap V) (k j : Nat) :
    fget (m.filter (·.1 != k)) j = if j = k then none else fget m j := by
  induction m with
  | nil => simp [fget]
  | cons p m ih =>
    obtain ⟨a, b⟩ := p
    by_cases hak : a = k
    · subst hak
      simp only [List.filter_cons, bne_self_eq_false, Bool.false_eq_true, ite_false, ih, fget]
      by_cases hj : j = a
      · simp [hj]
      · simp [hj, Ne.symm hj]
    · simp only [List.filter_cons, bne_iff_ne, ne_eq, hak, not_false_eq_true, ite_true, fget, ih]
      by_cases hja : a = j
      · subst hja; simp [hak]
      · simp [hja]

@[simp] theorem fget_fset {V : Type} (m : FMap V) (k j : Nat) (v : V) :
    fget (fset m k v) j = if j = k then some v else fget m j := by
  unfold fset; simp only [fget, fget_filter_ne]
  by_cases hj : j = k
  · subst hj; simp
  · simp [hj, Ne.symm hj]

@[simp] theorem fget_frem {V : Type} (m : FMap V) (k j : Nat) :
    fget (frem m k) j = if j = k then none else fget m j := fget_filter_ne m k j

/-! ## `set_node_attribute`'s upsert -/

/-- The Rust upsert: `Ok(pos) => entry[pos].1 = value`, `Err(pos) => entry.insert(pos, …)`. -/
def rustUpsert (l : List Entry) (k : Nat) (v : Val) : List Entry :=
  match BinSearch.bsearch (l.map (·.1)) k with
  | .ok pos => l.set pos (k, v)
  | .err pos => l.take pos ++ (k, v) :: l.drop pos

theorem upsert_pre (pre post : List Entry) (k : Nat) (v : Val) (h : ∀ e ∈ pre, e.1 < k) :
    upsert (pre ++ post) k v = pre ++ upsert post k v := by
  induction pre with
  | nil => rfl
  | cons e es ih =>
    have he := h e (by simp)
    simp only [List.cons_append, upsert]
    rw [ite_eq_right (by omega), ite_eq_right (by omega), ih (fun x hx => h x (by simp [hx]))]

theorem upsert_lt (post : List Entry) (k : Nat) (v : Val) (h : ∀ e ∈ post, k < e.1) :
    upsert post k v = (k, v) :: post := by
  cases post with
  | nil => rfl
  | cons e es => simp only [upsert]; rw [ite_eq_left (h e (by simp))]

theorem keys_getD (l : List Entry) (j : Nat) (hj : j < l.length) : (l.map (·.1)).getD j 0 = l[j].1 := by
  simp [List.getD_eq_getElem?_getD, hj]

/-- **`rustUpsert_eq`**. -/
theorem rustUpsert_eq (l : List Entry) (hs : Sorted l) (k : Nat) (v : Val) : rustUpsert l k v = upsert l k v := by
  have hss := Content.sorted_keys l hs
  unfold rustUpsert
  cases e : BinSearch.bsearch (l.map (·.1)) k with
  | ok pos =>
    have ⟨hp, hk⟩ := (BinSearch.bsearch_ok_iff _ hss k pos).1 e
    simp only [List.length_map] at hp
    rw [keys_getD l pos hp] at hk
    have hpre : ∀ x ∈ l.take pos, x.1 < k := by
      intro x hx
      obtain ⟨j, hj, rfl⟩ := List.mem_iff_getElem.1 hx
      simp only [List.length_take] at hj
      rw [List.getElem_take, ← hk]
      exact (List.pairwise_iff_getElem.1 hs) j pos (by omega) hp (by omega)
    show l.set pos (k, v) = _
    conv => rhs; rw [← List.take_append_drop pos l]
    rw [upsert_pre _ _ k v hpre, List.drop_eq_getElem_cons hp, List.set_eq_take_append_cons_drop, ite_eq_left hp]
    congr 1
    simp only [upsert, hk]; simp
  | err pos =>
    have ⟨hp, hlo, hhi⟩ := BinSearch.bsearch_err _ hss k pos e
    simp only [List.length_map] at hp hhi
    have hpre : ∀ x ∈ l.take pos, x.1 < k := by
      intro x hx
      obtain ⟨j, hj, rfl⟩ := List.mem_iff_getElem.1 hx
      simp only [List.length_take] at hj
      rw [List.getElem_take, ← keys_getD l j (by omega)]; exact hlo j (by omega)
    have hpost : ∀ x ∈ l.drop pos, k < x.1 := by
      intro x hx
      obtain ⟨j, hj, rfl⟩ := List.mem_iff_getElem.1 hx
      simp only [List.length_drop] at hj
      rw [List.getElem_drop, ← keys_getD l (pos + j) (by omega)]; exact hhi (pos + j) (by omega) (by omega)
    show l.take pos ++ (k, v) :: l.drop pos = _
    conv => rhs; rw [← List.take_append_drop pos l]
    rw [upsert_pre _ _ k v hpre, upsert_lt _ k v hpost]

/-- `lookup_sorted` (:144): the same binary search, returning the value. -/
def lookupSorted (attrs : List Entry) (k : Nat) : Option Val := Content.spanGet attrs k

-- RUST graph/src/runtime/pending.rs `lookup_sorted` [PROVEN] PA.lookupSorted_eq
theorem lookupSorted_eq (attrs : List Entry) (h : Sorted attrs) (k : Nat) : lookupSorted attrs k = get attrs k :=
  Content.spanGet_eq attrs h k

/-! ## Property validation -/

/-- `Value` kinds as far as validation is concerned. -/
inductive PV where
  | null | bool | int | float | string | point | vecf32 | datetime | date | time | duration
  | list (xs : List PV)
  | map | node | rel | path | other

def MAX_VALUE_NESTING : Nat := 4096

-- RUST graph/src/runtime/pending.rs `is_valid_property` [PROVEN] PA.isValidP: validate_spec, validate_depth (lists moved to validate_list_property by #3339)
/-- `is_valid_property` (:79): a non-list primitive, or NULL when allowed (#3339 moved the
list arm into `validate_list_property`). -/
def isValidP : PV → Bool → Bool
  | .null, allowNull => allowNull
  | .bool, _ | .int, _ | .float, _ | .string, _ | .point, _ | .vecf32, _
  | .datetime, _ | .date, _ | .time, _ | .duration, _ => true
  | _, _ => false

/-- `INVALID_PROPERTY_MSG` (:74); `nesting` was the message #4471 removed and is no longer
returned. -/
inductive PErr | nesting | invalid
  deriving DecidableEq

mutual
/-- `validate_list_property(items)`'s `try_for_each`; a nested list is
`validate_list_property(inner)` (#4471: no `depth` argument, no depth check). -/
def validateItems : List PV → Except PErr Unit
  | [] => .ok ()
  | x :: xs => match validateItem x with
    | .ok () => validateItems xs
    | .error e => .error e
def validateItem : PV → Except PErr Unit
  | .list inner => validateItems inner
  | v => if isValidP v false then .ok () else .error .invalid
end

-- RUST graph/src/runtime/pending.rs `validate_list_property` [PROVEN] PA.validateListProperty/validateItems/validateItem (#4471: the depth argument and check are gone; the bound is check_nesting's, proofs/core FalkorCore.Nest.fits_list_iff): validateItem_ok (accepted ⇔ old-valid), validateItems_nest, validate_nest; save/load: value_math stored_roundtrip (for vectors that fit the u32 dimension, `VecsFit`: validation accepts vectors of any length; depth ≤ 4096 from check_nesting)
/-- `validate_list_property` (:98). -/
def validateListProperty (items : List PV) : Except PErr Unit := validateItems items

-- RUST graph/src/runtime/pending.rs `validate_property` [PROVEN] PA.validateProperty: validate_depth (accepted ⇔ isValid), validate_nest, validate_spec
-- RUST graph/src/runtime/pending.rs `validate_node_property` [PROVEN] PA.validateProperty (= validate_property): validate_depth, validate_spec
-- RUST graph/src/runtime/pending.rs `validate_relationship_property` [PROVEN] PA.validateProperty (= validate_property): validate_depth, validate_spec
/-- `validate_property` (:107); `validate_node_property` and
`validate_relationship_property` return it. -/
def validateProperty : PV → Except PErr Unit
  | .list items => validateListProperty items
  | v => if isValidP v true then .ok () else .error .invalid

def validate (v : PV) : Bool := (validateProperty v).toBool

/-- The shape check without the depth bound (what `is_valid_property` accepted before #3339): lists of any depth. -/
def isValid : PV → Bool → Bool
  | .null, allowNull => allowNull
  | .bool, _ | .int, _ | .float, _ | .string, _ | .point, _ | .vecf32, _
  | .datetime, _ | .date, _ | .time, _ | .duration, _ => true
  | .list xs, _ => isValidList xs
  | .map, _ | .node, _ | .rel, _ | .path, _ | .other, _ => false
where isValidList : List PV → Bool
  | [] => true
  | x :: xs => isValid x false && isValidList xs

theorem isValidList_iff (xs : List PV) : isValid.isValidList xs = true ↔ ∀ x ∈ xs, isValid x false = true := by
  induction xs with
  | nil => simp [isValid.isValidList]
  | cons x xs ih => simp [isValid.isValidList, ih]

mutual
/-- Nesting depth (`[]` is 1, scalars 0). -/
def depth : PV → Nat
  | .list xs => maxDepth xs + 1
  | _ => 0
def maxDepth : List PV → Nat
  | [] => 0
  | x :: xs => max (depth x) (maxDepth xs)
end

/-- An item is accepted exactly when it was valid before #3339 (the shape check, any depth). -/
theorem validateItem_ok : ∀ (n : Nat) (v : PV), sizeOf v < n →
    (validateItem v = .ok () ↔ isValid v false = true) := by
  intro n
  induction n with
  | zero => intro v h; omega
  | succ f ih =>
    intro v hs
    have hL : ∀ (l : List PV), sizeOf l < f →
        (validateItems l = .ok () ↔ isValid.isValidList l = true) := by
      intro l
      induction l with
      | nil => intro _; simp [validateItems, isValid.isValidList]
      | cons y ys ihl =>
        intro hsz
        have h1 := ih y (by simp at hsz; omega)
        have h2 := ihl (by simp at hsz; omega)
        simp only [validateItems, isValid.isValidList, Bool.and_eq_true]
        constructor
        · intro hok
          split at hok
          · rename_i hy; exact ⟨h1.1 hy, h2.1 hok⟩
          · cases hok
        · intro ⟨hy, hys⟩
          rw [h1.2 hy]; exact h2.2 hys
    cases v with
    | list xs =>
      simp only [validateItem, isValid]
      exact hL xs (by simp at hs; omega)
    | _ => simp [validateItem, isValidP, isValid]

/-- **`validate_depth`**: a property write accepts exactly the values that were valid before
#3339 (`isValid`, lists of any depth). The depth bound `MAX_VALUE_NESTING` that the RDB decoder
enforces is no longer checked here (#4471): it holds of every value a query holds because each
list or map is built through `check_nesting` (proofs/core `FalkorCore.Nest.fits_list_iff`), so
an accepted value still saves and loads back (proofs/value_math `stored_roundtrip`). -/
theorem validate_depth (v : PV) :
    validateProperty v = .ok () ↔ isValid v true = true := by
  cases v with
  | list xs =>
    have := validateItem_ok (sizeOf (PV.list xs) + 1) (.list xs) (by omega)
    simpa [validateProperty, validateListProperty, validateItem, isValid] using this
  | _ => simp [validateProperty, isValidP, isValid]

/-- `k` lists around an integer (the Rust tests' `nested(k)`). -/
def nest : Nat → PV
  | 0 => .int
  | k + 1 => .list [nest k]

theorem validateItems_nest (k : Nat) : validateItems [nest k] = .ok () := by
  induction k with
  | zero => rfl
  | succ k ih =>
    have e2 : validateItems [nest (k + 1)] = match validateItem (.list [nest k]) with
        | .ok () => validateItems [] | .error e => .error e := rfl
    have e3 : validateItem (.list [nest k]) = validateItems [nest k] := rfl
    rw [e2, e3, ih]; rfl

/-- **#4471**: `k` nested lists are a valid property at every `k` (the test
`a_property_past_the_cap_is_refused` is deleted): the cap moved to `check_nesting`, which refuses
to build a list nested past `MAX_VALUE_NESTING` (proofs/core `FalkorCore.Nest.fits_nest`). -/
theorem validate_nest (k : Nat) : validateProperty (nest (k + 1)) = .ok () :=
  validateItems_nest k

/-- **`isValid_spec`** (now `validate_spec`): NULL only at top level, lists of primitives, no
maps — as before #3339 — on concrete shapes. -/
theorem validate_spec :
    validateProperty .null = .ok () ∧ validateProperty (.list [.list [.int]]) = .ok () ∧
    validateProperty (.list [.int, .null]) = .error .invalid ∧
    validateProperty .map = .error .invalid ∧ validateProperty (.list [.map]) = .error .invalid ∧
    (∀ v, validate v = (validateProperty v).toBool) := by
  refine ⟨rfl, ?_, ?_, rfl, ?_, fun _ => rfl⟩ <;> rfl

/-! ## `flatten_label_map` -/

def flatten (m : FMap (List Nat)) : List Nat × List Nat :=
  (m.flatMap (fun p => p.2.map (fun _ => p.1)), m.flatMap (fun p => p.2))

-- RUST graph/src/runtime/pending.rs `flatten_label_map` [PROVEN] PA.flatten_spec
/-- **`flatten_spec`**. -/
theorem flatten_spec (m : FMap (List Nat)) :
    (flatten m).1.length = (m.map (·.2.length)).sum ∧ (flatten m).2.length = (m.map (·.2.length)).sum ∧
      (flatten m).1.zip (flatten m).2 = m.flatMap (fun p => p.2.map (p.1, ·)) := by
  induction m with
  | nil => simp [flatten]
  | cons p m ih =>
    obtain ⟨h1, h2, h3⟩ := ih
    simp only [flatten, List.flatMap_cons, List.length_append, List.length_map, List.map_cons, List.sum_cons] at *
    refine ⟨by omega, by omega, ?_⟩
    rw [List.zip_append (by simp), h3]
    congr 1
    induction p.2 with
    | nil => rfl
    | cons x xs ihx => simp [ihx]

end PendingCommit.PA
