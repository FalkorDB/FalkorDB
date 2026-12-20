/-!
# The vector store's tree (`graph/src/graph/vector_store.rs`)

A model of `VectorStore`'s radix tree: leaves of 32 slots under inner nodes of 256
children, the root's height growing with the largest id set. A vector is abstract (`V`):
the model says which vector each id holds in one version. The allocation, its count and
the byte count and the prefetch are not modelled (README, "What the model does not cover").

Each Rust array is a function `Nat → Option _`, and writing slot `i` is `upd`.
-/

namespace VectorStore

/-- Writes `x` at `i`: an array slot write. -/
def upd {α : Type} (f : Nat → α) (i : Nat) (x : α) : Nat → α :=
  fun j => if j = i then x else f j

@[simp] theorem upd_same {α : Type} (f : Nat → α) (i : Nat) (x : α) : upd f i x i = x := by
  simp [upd]

@[simp] theorem upd_other {α : Type} (f : Nat → α) {i j : Nat} (x : α) (h : j ≠ i) :
    upd f i x j = f j := by
  simp [upd, h]

-- RUST graph/src/graph/vector_store.rs `leaf_slot` [PROVEN] leafSlot_lt
/-- `leaf_slot`: the slot of `id` in its leaf, its low 5 bits. -/
def leafSlot (id : Nat) : Nat := id % 32

theorem leafSlot_lt (id : Nat) : leafSlot id < 32 := Nat.mod_lt _ (by decide)

-- RUST graph/src/graph/vector_store.rs `span_bits` [PROVEN] spanBits_eq
/-- `span_bits`: the id bits a node `h` levels above the leaves resolves: a leaf 5 bits,
    each inner level 8 more. -/
def spanBits : Nat → Nat
  | 0 => 5
  | h + 1 => spanBits h + 8

-- RUST graph/src/graph/vector_store.rs `index` [PROVEN] index_lt, mod_span_succ
/-- `index`: the child of `id` in an inner node whose children are `h` levels above the
    leaves, the Rust's `index(id, h + 1)`: bits `spanBits h` to `spanBits h + 7` of the
    id. -/
def index (h id : Nat) : Nat := id / 2 ^ spanBits h % 256

theorem index_lt (h id : Nat) : index h id < 256 := Nat.mod_lt _ (by decide)

/-- An id's low bits a node of height `h + 1` resolves are its child's index and the low
    bits the child resolves. -/
theorem mod_span_succ (h id : Nat) :
    id % 2 ^ spanBits (h + 1) = id % 2 ^ spanBits h + 2 ^ spanBits h * index h id := by
  simp only [spanBits, index, Nat.pow_add]
  exact Nat.mod_mul

/-- `Leaf`: 32 slots, and how many hold a vector. -/
structure Leaf (V : Type) where
  vectors : Nat → Option V
  live : Nat

/-- `Inner`: 256 children, and how many are present. -/
structure Inner (C : Type) where
  children : Nat → Option C
  live : Nat

/-- The node `h` levels above the leaves: a `Leaf` at 0, an `Inner` over the level below
    above it. The Rust keeps the root's height beside it and counts it down on each walk;
    an inner node's `Children` hold leaves at height 1 and inner nodes above. -/
def Tree (V : Type) : Nat → Type
  | 0 => Leaf V
  | h + 1 => Inner (Tree V h)

variable {V : Type}

-- RUST graph/src/graph/vector_store.rs `Leaf::empty` [PROVEN] get_empty
-- RUST graph/src/graph/vector_store.rs `Inner::empty` [PROVEN] get_empty
/-- `Leaf::empty`, `Inner::empty`: no vector, no child. -/
def empty : (h : Nat) → Tree V h
  | 0 => (⟨fun _ => none, 0⟩ : Leaf V)
  | _ + 1 => (⟨fun _ => none, 0⟩ : Inner _)

-- RUST graph/src/graph/vector_store.rs `Inner::leaf` [PROVEN] get_set_self, get_set_other
/-- `Inner::leaf`, then the slot: the vector of `id` under a node of height `h`. -/
def get : (h : Nat) → Tree V h → Nat → Option V
  | 0, t, id => Leaf.vectors t (leafSlot id)
  | h + 1, t, id =>
    match Inner.children t (index h id) with
    | none => none
    | some c => get h c id

theorem get_empty (h id : Nat) : get h (empty h : Tree V h) id = none := by
  cases h <;> rfl

-- RUST graph/src/graph/vector_store.rs `Leaf::put` [PROVEN] get_set_self, set_replaced, wf_set
/-- `Leaf::put`: `v` in `slot`, the live count one more if the slot was empty; and the
    vector it replaces. -/
def Leaf.put (t : Leaf V) (slot : Nat) (v : V) : Leaf V × Option V :=
  (⟨upd t.vectors slot (some v), if (t.vectors slot).isNone then t.live + 1 else t.live⟩,
    t.vectors slot)

-- RUST graph/src/graph/vector_store.rs `Inner::leaf_mut` [PROVEN] get_set_self, get_set_other, wf_set
-- RUST graph/src/graph/vector_store.rs `child_mut` [PROVEN] get_set_self, get_set_other, wf_set
/-- `Inner::leaf_mut` then `Leaf::put`: `id`'s vector set to `v` under a node of height
    `h`, each missing child created by `child_mut` (one more live child), and the vector
    replaced. -/
def set : (h : Nat) → Tree V h → Nat → V → Tree V h × Option V
  | 0, t, id, v => Leaf.put t (leafSlot id) v
  | h + 1, t, id, v =>
    let i := index h id
    let (child, live) : Tree V h × Nat :=
      match Inner.children t i with
      | some c => (c, Inner.live t)
      | none => (empty h, Inner.live t + 1)
    let (c', old) := set h child id v
    ((⟨upd (Inner.children t) i (some c'), live⟩ : Inner (Tree V h)), old)

theorem get_set_self (h : Nat) (t : Tree V h) (id : Nat) (v : V) :
    get h (set h t id v).1 id = some v := by
  induction h with
  | zero => simp [get, set, Leaf.put]
  | succ h ih =>
    change Inner (Tree V h) at t
    obtain ⟨ch, live⟩ := t
    simp only [get, set]
    cases ch (index h id) <;> simp [ih]

theorem set_replaced (h : Nat) (t : Tree V h) (id : Nat) (v : V) :
    (set h t id v).2 = get h t id := by
  induction h with
  | zero => simp [get, set, Leaf.put]
  | succ h ih =>
    change Inner (Tree V h) at t
    obtain ⟨ch, live⟩ := t
    simp only [get, set]
    cases ch (index h id) <;> simp [ih, get_empty]

/-- Setting `id` leaves every id whose low bits the node resolves differ from `id`'s. -/
theorem get_set_other (h : Nat) (t : Tree V h) (id id' : Nat) (v : V)
    (hne : id' % 2 ^ spanBits h ≠ id % 2 ^ spanBits h) :
    get h (set h t id v).1 id' = get h t id' := by
  induction h with
  | zero =>
    have : leafSlot id' ≠ leafSlot id := by simpa [leafSlot, spanBits] using hne
    simp [get, set, Leaf.put, this]
  | succ h ih =>
    change Inner (Tree V h) at t
    obtain ⟨ch, live⟩ := t
    rw [mod_span_succ, mod_span_succ] at hne
    simp only [get, set]
    by_cases hi : index h id' = index h id
    · have hlow : id' % 2 ^ spanBits h ≠ id % 2 ^ spanBits h := by
        intro e; exact hne (by rw [e, hi])
      rw [hi]
      cases ch (index h id) <;> simp [ih _ hlow, get_empty]
    · cases ch (index h id) <;> simp [hi]

/-! ## Well-formed trees

The Rust keeps each node's live count equal to its present slots, uses no slot past the
array's end, and never keeps a child that holds nothing. `holds_only` relies on the first,
and the store on the last: a version holding no vector has no root. -/

/-- How many of `f 0`, …, `f (n - 1)` are present. -/
def countSome {α : Type} (f : Nat → Option α) : Nat → Nat
  | 0 => 0
  | n + 1 => countSome f n + if (f n).isSome then 1 else 0

theorem countSome_congr {α : Type} (f g : Nat → Option α) (n : Nat)
    (h : ∀ j, j < n → f j = g j) : countSome f n = countSome g n := by
  induction n with
  | zero => rfl
  | succ n ih => simp only [countSome]; rw [ih (fun j hj => h j (by omega)), h n (by omega)]

theorem countSome_none {α : Type} (n : Nat) : countSome (fun _ => (none : Option α)) n = 0 := by
  induction n <;> simp_all [countSome]

/-- Writing slot `i < n` changes the count by what was there and what is written. -/
theorem countSome_upd {α : Type} (f : Nat → Option α) (i : Nat) (x : Option α) (n : Nat)
    (hi : i < n) :
    countSome (upd f i x) n + (if (f i).isSome then 1 else 0) =
      countSome f n + (if x.isSome then 1 else 0) := by
  induction n with
  | zero => omega
  | succ n ih =>
    simp only [countSome]
    by_cases h : i = n
    · subst h
      rw [countSome_congr (upd f i x) f i (fun j hj => upd_other _ _ (by omega)), upd_same]
      omega
    · rw [upd_other _ _ (Ne.symm h)]
      have := ih (by omega)
      omega

/-- A present slot below `n` counts. -/
theorem countSome_pos {α : Type} (f : Nat → Option α) (n i : Nat) (hi : i < n)
    (hs : (f i).isSome) : 1 ≤ countSome f n := by
  induction n with
  | zero => omega
  | succ n ih =>
    simp only [countSome]
    by_cases e : i = n
    · subst e; simp [hs]
    · have := ih (by omega); omega

/-- Two present slots below `n` count twice. -/
theorem countSome_two {α : Type} (f : Nat → Option α) (n i j : Nat) (hi : i < n) (hj : j < n)
    (hij : i ≠ j) (hsi : (f i).isSome) (hsj : (f j).isSome) : 2 ≤ countSome f n := by
  have h := countSome_upd f i none n hi
  have := countSome_pos (upd f i none) n j hj (by rw [upd_other _ _ (Ne.symm hij)]; exact hsj)
  simp [hsi] at h
  omega

/-- With one present slot below `n`, every other slot below `n` is empty. -/
theorem countSome_one {α : Type} (f : Nat → Option α) (n k : Nat) (hk : k < n)
    (hsome : (f k).isSome) (h1 : countSome f n = 1) (j : Nat) (hj : j < n) (hjk : j ≠ k) :
    f j = none := by
  cases e : f j with
  | none => rfl
  | some _ =>
    have := countSome_two f n j k hj hk hjk (by simp [e]) hsome
    omega

/-- The node's live count: a leaf's vectors, an inner node's children. -/
def liveOf : (h : Nat) → Tree V h → Nat
  | 0, t => Leaf.live t
  | _ + 1, t => Inner.live t

/-- Well-formed: live counts are exact, no slot past the array is used, and every child is
    well-formed and holds something (an empty node is dropped, never kept). -/
def WF : (h : Nat) → Tree V h → Prop
  | 0, t => Leaf.live t = countSome (Leaf.vectors t) 32 ∧ ∀ j, 32 ≤ j → Leaf.vectors t j = none
  | h + 1, t => Inner.live t = countSome (Inner.children t) 256 ∧
      (∀ j, 256 ≤ j → Inner.children t j = none) ∧
      ∀ i c, Inner.children t i = some c → WF h c ∧ 0 < liveOf h c

theorem wf_empty (h : Nat) : WF h (empty h : Tree V h) := by
  cases h with
  | zero => exact ⟨(countSome_none 32).symm, fun _ _ => rfl⟩
  | succ h => exact ⟨(countSome_none 256).symm, fun _ _ => rfl, fun _ _ e => nomatch e⟩

/-- A node holds something once a vector is set under it. -/
theorem set_live_pos (h : Nat) (t : Tree V h) (id : Nat) (v : V) (hw : WF h t) :
    0 < liveOf h (set h t id v).1 := by
  cases h with
  | zero =>
    change Leaf V at t
    obtain ⟨vs, live⟩ := t
    obtain ⟨hl, -⟩ := hw
    simp only [set, Leaf.put, liveOf]
    cases e : vs (leafSlot id) with
    | none => simp
    | some _ =>
      have := countSome_pos vs 32 _ (leafSlot_lt id) (by simp [e])
      simp only at hl
      simp; omega
  | succ h =>
    change Inner (Tree V h) at t
    obtain ⟨ch, live⟩ := t
    obtain ⟨hl, -, -⟩ := hw
    simp only [set, liveOf]
    cases e : ch (index h id) with
    | none => simp
    | some _ =>
      have := countSome_pos ch 256 _ (index_lt h id) (by simp [e])
      simp only at hl
      simp; omega

theorem wf_set (h : Nat) (t : Tree V h) (id : Nat) (v : V) (hw : WF h t) :
    WF h (set h t id v).1 := by
  induction h with
  | zero =>
    change Leaf V at t
    obtain ⟨vs, live⟩ := t
    obtain ⟨hl, hout⟩ := hw
    simp only at hl hout
    have hc := countSome_upd vs (leafSlot id) (some v) 32 (leafSlot_lt id)
    simp only [set, Leaf.put]
    refine ⟨?_, fun j hj => ?_⟩
    · cases e : vs (leafSlot id) <;> simp_all <;> omega
    · simp only
      rw [upd_other _ _ (by have := leafSlot_lt id; omega)]; exact hout j hj
  | succ h ih =>
    change Inner (Tree V h) at t
    obtain ⟨ch, live⟩ := t
    obtain ⟨hl, hout, hch⟩ := hw
    simp only at hl hout hch
    have hi := index_lt h id
    simp only [set]
    cases e : ch (index h id) with
    | some c =>
      have hc := countSome_upd ch (index h id) (some (set h c id v).1) 256 hi
      refine ⟨?_, fun j hj => ?_, fun i c' e' => ?_⟩
      · simp_all
      · simp only; rw [upd_other _ _ (by omega)]; exact hout j hj
      · simp only at e'
        by_cases hie : i = index h id
        · subst hie
          simp only [upd_same, Option.some.injEq] at e'
          subst e'
          exact ⟨ih c (hch _ c e).1, set_live_pos h c id v (hch _ c e).1⟩
        · rw [upd_other _ _ hie] at e'
          exact hch i c' e'
    | none =>
      have hc := countSome_upd ch (index h id) (some (set h (empty h) id v).1) 256 hi
      refine ⟨?_, fun j hj => ?_, fun i c' e' => ?_⟩
      · simp_all
      · simp only; rw [upd_other _ _ (by omega)]; exact hout j hj
      · simp only at e'
        by_cases hie : i = index h id
        · subst hie
          simp only [upd_same, Option.some.injEq] at e'
          subst e'
          exact ⟨ih _ (wf_empty h), set_live_pos h _ id v (wf_empty h)⟩
        · rw [upd_other _ _ hie] at e'
          exact hch i c' e'

/-! ## Removing -/

-- RUST graph/src/graph/vector_store.rs `Leaf::holds_only` [PROVEN] holdsOnly_spec
-- RUST graph/src/graph/vector_store.rs `Inner::holds_only` [PROVEN] holdsOnly_spec
-- RUST graph/src/graph/vector_store.rs `Root::holds_only` [PROVEN] holdsOnly_spec
/-- `Leaf::holds_only`, `Inner::holds_only`: one live entry, and it is on `id`'s path. -/
def holdsOnly : (h : Nat) → Tree V h → Nat → Bool
  | 0, t, id => Leaf.live t == 1 && (Leaf.vectors t (leafSlot id)).isSome
  | h + 1, t, id =>
    Inner.live t == 1 &&
      match Inner.children t (index h id) with
      | none => false
      | some c => holdsOnly h c id

/-- On a well-formed node, `holds_only` means: `id`'s vector is there, and every other id
    the node resolves has none. -/
theorem holdsOnly_spec (h : Nat) (t : Tree V h) (id : Nat) (hw : WF h t)
    (ho : holdsOnly h t id = true) :
    (get h t id).isSome ∧
      ∀ id', id' % 2 ^ spanBits h ≠ id % 2 ^ spanBits h → get h t id' = none := by
  induction h with
  | zero =>
    change Leaf V at t
    obtain ⟨vs, live⟩ := t
    obtain ⟨hl, -⟩ := hw
    simp only [holdsOnly, Bool.and_eq_true, beq_iff_eq] at ho hl
    refine ⟨ho.2, fun id' hne => ?_⟩
    have hs : leafSlot id' ≠ leafSlot id := by simpa [leafSlot, spanBits] using hne
    exact countSome_one _ 32 _ (leafSlot_lt id) ho.2 (hl ▸ ho.1) _ (leafSlot_lt id') hs
  | succ h ih =>
    change Inner (Tree V h) at t
    obtain ⟨ch, live⟩ := t
    obtain ⟨hl, -, hch⟩ := hw
    simp only [holdsOnly, Bool.and_eq_true, beq_iff_eq] at ho hl hch
    obtain ⟨h1, hm⟩ := ho
    simp only [get]
    cases hc : ch (index h id) with
    | none => simp [hc] at hm
    | some c =>
      simp only [hc] at hm
      obtain ⟨hsome, hothers⟩ := ih c (hch _ c hc).1 hm
      refine ⟨hsome, fun id' hne => ?_⟩
      rw [mod_span_succ, mod_span_succ] at hne
      by_cases hi : index h id' = index h id
      · rw [hi, hc]
        exact hothers id' (by intro e; exact hne (by rw [e, hi]))
      · have : ch (index h id') = none :=
          countSome_one _ 256 _ (index_lt h id) (by simp [hc]) (hl ▸ h1) _ (index_lt h id') hi
        simp [this]

-- RUST graph/src/graph/vector_store.rs `Leaf::remove` [PROVEN] remove_removed, get_remove_self, get_remove_other, wf_remove, remove_live_pos
-- RUST graph/src/graph/vector_store.rs `Inner::remove` [PROVEN] remove_removed, get_remove_self, get_remove_other, wf_remove, remove_live_pos
/-- `Inner::remove`, `Leaf::remove`: a child that holds only `id`'s vector is dropped whole (one live child
    fewer), any other is descended into; a leaf clears the slot. Returns the vector
    removed. -/
def remove : (h : Nat) → Tree V h → Nat → Tree V h × Option V
  | 0, t, id =>
    match Leaf.vectors t (leafSlot id) with
    | none => (t, none)
    | some v => ((⟨upd (Leaf.vectors t) (leafSlot id) none, Leaf.live t - 1⟩ : Leaf V), some v)
  | h + 1, t, id =>
    let i := index h id
    match Inner.children t i with
    | none => (t, none)
    | some c =>
      if holdsOnly h c id then
        ((⟨upd (Inner.children t) i none, Inner.live t - 1⟩ : Inner (Tree V h)), get h c id)
      else
        let (c', old) := remove h c id
        ((⟨upd (Inner.children t) i (some c'), Inner.live t⟩ : Inner (Tree V h)), old)

theorem remove_removed (h : Nat) (t : Tree V h) (id : Nat) :
    (remove h t id).2 = get h t id := by
  induction h with
  | zero =>
    change Leaf V at t
    obtain ⟨vs, live⟩ := t
    simp only [remove, get]
    cases vs (leafSlot id) <;> rfl
  | succ h ih =>
    change Inner (Tree V h) at t
    obtain ⟨ch, live⟩ := t
    simp only [remove, get]
    cases ch (index h id) with
    | none => rfl
    | some c => by_cases ho : holdsOnly h c id <;> simp [ho, ih]

theorem get_remove_self (h : Nat) (t : Tree V h) (id : Nat) :
    get h (remove h t id).1 id = none := by
  induction h with
  | zero =>
    change Leaf V at t
    obtain ⟨vs, live⟩ := t
    simp only [remove]
    cases e : vs (leafSlot id) <;> simp [get, e]
  | succ h ih =>
    change Inner (Tree V h) at t
    obtain ⟨ch, live⟩ := t
    simp only [remove]
    cases e : ch (index h id) with
    | none => simp [get, e]
    | some c => by_cases ho : holdsOnly h c id <;> simp [get, ho, ih]

theorem get_remove_other (h : Nat) (t : Tree V h) (id id' : Nat) (hw : WF h t)
    (hne : id' % 2 ^ spanBits h ≠ id % 2 ^ spanBits h) :
    get h (remove h t id).1 id' = get h t id' := by
  induction h with
  | zero =>
    change Leaf V at t
    obtain ⟨vs, live⟩ := t
    have : leafSlot id' ≠ leafSlot id := by simpa [leafSlot, spanBits] using hne
    simp only [remove]
    cases vs (leafSlot id) <;> simp [get, this]
  | succ h ih =>
    change Inner (Tree V h) at t
    obtain ⟨ch, live⟩ := t
    obtain ⟨-, -, hch⟩ := hw
    simp only at hch
    rw [mod_span_succ, mod_span_succ] at hne
    simp only [remove]
    cases hc : ch (index h id) with
    | none => rfl
    | some c =>
      by_cases hi : index h id' = index h id
      · have hlow : id' % 2 ^ spanBits h ≠ id % 2 ^ spanBits h := by
          intro e; exact hne (by rw [e, hi])
        by_cases ho : holdsOnly h c id
        · have := (holdsOnly_spec h c id (hch _ c hc).1 ho).2 id' hlow
          simp [get, ho, hi, hc, this]
        · simp [get, ho, hi, hc, ih c (hch _ c hc).1 hlow]
      · by_cases ho : holdsOnly h c id <;> simp [get, ho, hi]

/-- A node that held something and held more than `id`'s vector still holds something. -/
theorem remove_live_pos (h : Nat) (t : Tree V h) (id : Nat) (hpos : 0 < liveOf h t)
    (hh : holdsOnly h t id = false) : 0 < liveOf h (remove h t id).1 := by
  cases h with
  | zero =>
    change Leaf V at t
    obtain ⟨vs, live⟩ := t
    simp only [holdsOnly, liveOf] at hh hpos
    simp only [remove]
    cases e : vs (leafSlot id) with
    | none => simpa [liveOf] using hpos
    | some _ =>
      simp [e] at hh
      simp only [liveOf]; omega
  | succ h =>
    change Inner (Tree V h) at t
    obtain ⟨ch, live⟩ := t
    simp only [holdsOnly, liveOf] at hh hpos
    simp only [remove]
    cases e : ch (index h id) with
    | none => simpa [liveOf] using hpos
    | some c =>
      by_cases ho : holdsOnly h c id
      · simp [e, ho] at hh
        simp only [ho, liveOf, ite_true]; omega
      · simpa [ho, liveOf] using hpos

theorem wf_remove (h : Nat) (t : Tree V h) (id : Nat) (hw : WF h t) :
    WF h (remove h t id).1 := by
  induction h with
  | zero =>
    change Leaf V at t
    obtain ⟨vs, live⟩ := t
    obtain ⟨hl, hout⟩ := hw
    simp only at hl hout
    simp only [remove]
    cases e : vs (leafSlot id) with
    | none => exact ⟨hl, hout⟩
    | some _ =>
      have hc := countSome_upd vs (leafSlot id) none 32 (leafSlot_lt id)
      refine ⟨?_, fun j hj => ?_⟩
      · simp [e] at hc; simp only; omega
      · simp only; rw [upd_other _ _ (by have := leafSlot_lt id; omega)]; exact hout j hj
  | succ h ih =>
    change Inner (Tree V h) at t
    obtain ⟨ch, live⟩ := t
    obtain ⟨hl, hout, hch⟩ := hw
    simp only at hl hout hch
    have hi := index_lt h id
    simp only [remove]
    cases e : ch (index h id) with
    | none => exact ⟨hl, hout, hch⟩
    | some c =>
      by_cases ho : holdsOnly h c id
      · have hc := countSome_upd ch (index h id) none 256 hi
        simp only [ho, ite_true]
        refine ⟨?_, fun j hj => ?_, fun i c' e' => ?_⟩
        · show live - 1 = countSome (upd ch (index h id) none) 256
          simp [e] at hc; omega
        · show upd ch (index h id) none j = none
          rw [upd_other _ _ (by omega)]; exact hout j hj
        · change upd ch (index h id) none i = some c' at e'
          by_cases hie : i = index h id
          · subst hie; simp at e'
          · rw [upd_other _ _ hie] at e'; exact hch i c' e'
      · have hc := countSome_upd ch (index h id) (some (remove h c id).1) 256 hi
        simp only [ho]
        refine ⟨?_, fun j hj => ?_, fun i c' e' => ?_⟩
        · show live = countSome (upd ch (index h id) (some (remove h c id).1)) 256
          simp [e] at hc; omega
        · show upd ch (index h id) (some (remove h c id).1) j = none
          rw [upd_other _ _ (by omega)]; exact hout j hj
        · change upd ch (index h id) (some (remove h c id).1) i = some c' at e'
          by_cases hie : i = index h id
          · subst hie
            simp only [upd_same, Option.some.injEq] at e'
            subst e'
            exact ⟨ih c (hch _ c e).1,
              remove_live_pos h c id (hch _ c e).2 (by simpa using ho)⟩
          · rw [upd_other _ _ hie] at e'; exact hch i c' e'

/-! ## The directory, for the prefetch -/

-- RUST graph/src/graph/vector_store.rs `Inner::directory` [PROVEN] get_directory_span, get_directory
/-- `Inner::directory`: the node one level above the leaves on `id`'s path, if there is
    one; none for a leaf, which the Rust never asks. -/
def directory : (h : Nat) → Tree V h → Nat → Option (Tree V 1)
  | 0, _, _ => none
  | 1, t, _ => some t
  | h + 2, t, id =>
    match Inner.children t (index (h + 1) id) with
    | none => none
    | some c => directory (h + 1) c id

/-- The prefetch's walk, to the directory and then one slot down, reaches the leaf a read
    does. -/
theorem get_directory (h : Nat) (t : Tree V (h + 1)) (id : Nat) :
    get (h + 1) t id =
      match directory (h + 1) t id with
      | none => none
      | some d => get 1 d id := by
  induction h with
  | zero => rfl
  | succ h ih =>
    change Inner (Tree V (h + 1)) at t
    obtain ⟨ch, live⟩ := t
    simp only [get, directory]
    cases ch (index (h + 1) id) with
    | none => rfl
    | some c => exact ih c

/-! ## The root -/

theorem spanBits_eq (h : Nat) : spanBits h = 5 + 8 * h := by
  induction h with
  | zero => rfl
  | succ h ih => simp only [spanBits, ih]; omega

/-- Ids in one directory's span, the same bits from 13 up, take the same child at every
    level above it. -/
theorem index_of_same_directory (h id id' : Nat)
    (hs : id' / 2 ^ spanBits 1 = id / 2 ^ spanBits 1) : index (h + 1) id' = index (h + 1) id := by
  have key : ∀ x, x / 2 ^ spanBits (h + 1) = x / 2 ^ spanBits 1 / 2 ^ (8 * h) := by
    intro x
    rw [Nat.div_div_eq_div_mul, ← Nat.pow_add, spanBits_eq, spanBits_eq]
    congr 2
    omega
  simp only [index, key, hs]

/-- The directory the walk finds for `id` serves every id of its span: through it, then one
    slot down, each reads what a read does. A directory the walk missed would break this
    for any id of the span that holds a vector, and a well-formed tree keeps no empty
    node. -/
theorem get_directory_span (h : Nat) (t : Tree V (h + 1)) (id id' : Nat)
    (hs : id' / 2 ^ spanBits 1 = id / 2 ^ spanBits 1) :
    get (h + 1) t id' =
      match directory (h + 1) t id with
      | none => none
      | some d => get 1 d id' := by
  induction h with
  | zero => rfl
  | succ h ih =>
    change Inner (Tree V (h + 1)) at t
    obtain ⟨ch, live⟩ := t
    simp only [get, directory, index_of_same_directory h id id' hs]
    cases ch (index (h + 1) id) with
    | none => rfl
    | some c => exact ih c

-- RUST graph/src/graph/vector_store.rs `spans` [PROVEN] spans_heightFor, spans_mono
/-- `spans`: whether a root of height `h` resolves `id`, all its bits. The Rust tests
    `id >> span_bits(height) == 0`, true when the shift is past 64 bits: the same for every
    `u64`. -/
def spans (h id : Nat) : Bool := id < 2 ^ spanBits h

theorem spans_mono {h h' id : Nat} (hle : h ≤ h') (hs : spans h id) : spans h' id := by
  simp only [spans, decide_eq_true_eq] at *
  exact Nat.lt_of_lt_of_le hs
    (Nat.pow_le_pow_right (by decide) (by rw [spanBits_eq, spanBits_eq]; omega))

-- RUST graph/src/graph/vector_store.rs `height_for` [PROVEN] spans_heightFor, heightFor_le_eight
/-- `height_for`: the least height whose root spans `id`, from its significant bits. -/
def heightFor (id : Nat) : Nat :=
  let bits := if id = 0 then 0 else id.log2 + 1
  if bits ≤ 5 then 0 else (bits - 5 + 7) / 8

theorem spans_heightFor (id : Nat) : spans (heightFor id) id := by
  simp only [spans, decide_eq_true_eq]
  by_cases h0 : id = 0
  · subst h0; exact Nat.two_pow_pos _
  · have hlt : id < 2 ^ (id.log2 + 1) := Nat.lt_log2_self
    refine Nat.lt_of_lt_of_le hlt (Nat.pow_le_pow_right (by decide) ?_)
    simp only [heightFor, h0, ite_false, spanBits_eq]
    split <;> omega

/-- Every `u64` id fits under a root of height 8, so a root's height never passes 8 and
    `index` never shifts a `u64` by 64 bits or more. -/
theorem heightFor_le_eight (id : Nat) (h64 : id < 2 ^ 64) : heightFor id ≤ 8 := by
  simp only [heightFor]
  by_cases h0 : id = 0
  · simp [h0]
  · have := (Nat.log2_lt h0).2 h64
    simp only [h0, ite_false]
    split <;> omega

-- RUST graph/src/graph/vector_store.rs `Root::above` [PROVEN] getAt_above, wf_above
/-- `Root::above`: a new root one level up, whose first child is `t`. -/
def above (h : Nat) (t : Tree V h) : Tree V (h + 1) :=
  (⟨upd (fun _ => none) 0 (some t), 1⟩ : Inner (Tree V h))

-- RUST graph/src/graph/vector_store.rs `Root::leaf` [PROVEN] getAt_above, storeGet_set_self, storeGet_set_other, storeGet_remove_other
/-- `Root::leaf`, then the slot: `id`'s vector under a root of height `h`, none when the
    root does not span it. -/
def getAt (g : Σ h, Tree V h) (id : Nat) : Option V :=
  if spans g.1 id then get g.1 g.2 id else none

theorem getAt_above (h : Nat) (t : Tree V h) (id : Nat) :
    getAt ⟨h + 1, above h t⟩ id = getAt ⟨h, t⟩ id := by
  simp only [getAt, spans, decide_eq_true_eq]
  have hpow : 2 ^ spanBits (h + 1) = 2 ^ spanBits h * 256 := by
    simp only [spanBits, Nat.pow_add]
  have hp : 0 < 2 ^ spanBits h := Nat.two_pow_pos _
  by_cases hs : id < 2 ^ spanBits h
  · have hin : id < 2 ^ spanBits (h + 1) := by rw [hpow]; omega
    have hi : index h id = 0 := by simp [index, Nat.div_eq_of_lt hs]
    simp [hs, hin, get, above, hi]
  · simp only [hs, ite_false]
    split
    · next hin =>
      have hlo : 1 ≤ id / 2 ^ spanBits h := (Nat.le_div_iff_mul_le hp).2 (by omega)
      have hhi : id / 2 ^ spanBits h < 256 := (Nat.div_lt_iff_lt_mul hp).2 (by rw [hpow] at hin; omega)
      have hi : index h id ≠ 0 := by simp only [index, Nat.mod_eq_of_lt hhi]; omega
      simp [get, above, upd_other _ _ hi]
    · rfl

theorem wf_above (h : Nat) (t : Tree V h) (hw : WF h t) (hpos : 0 < liveOf h t) :
    WF (h + 1) (above h t) ∧ 0 < liveOf (h + 1) (above h t) := by
  have hc := countSome_upd (fun _ => (none : Option (Tree V h))) 0 (some t) 256 (by decide)
  rw [countSome_none] at hc
  refine ⟨⟨?_, fun j hj => ?_, fun i c e => ?_⟩, by simp [liveOf, above]⟩
  · show 1 = countSome (upd (fun _ => none) 0 (some t)) 256
    simp at hc; omega
  · show upd (fun _ => none) 0 (some t) j = none
    rw [upd_other _ _ (by omega)]
  · change upd (fun _ => none) 0 (some t) i = some c at e
    by_cases hi : i = 0
    · subst hi; simp at e; subst e; exact ⟨hw, hpos⟩
    · rw [upd_other _ _ hi] at e; exact nomatch e

/-! ## The store -/

-- RUST graph/src/graph/vector_store.rs `Root::height` [PROVEN] grow_height, getAt_grow
/-- `VectorStore`'s root: none (`Root::Empty`), or a tree with its height (`Root::height`). The vector count
    and the bytes beside it are not modelled. -/
abbrev Store (V : Type) := Option (Σ h, Tree V h)

/-- What the Rust keeps of a version: a root holds something, and is well-formed. -/
def StoreWF : Store V → Prop
  | none => True
  | some g => WF g.1 g.2 ∧ 0 < liveOf g.1 g.2

-- RUST graph/src/graph/vector_store.rs `VectorStore::get` [PROVEN] storeGet_new, storeGet_set_self, storeGet_set_other, storeGet_remove_self, storeGet_remove_other
/-- `VectorStore::get`: `id`'s vector at this version. -/
def storeGet : Store V → Nat → Option V
  | none, _ => none
  | some g, id => getAt g id

-- RUST graph/src/graph/vector_store.rs `VectorStore::new` [PROVEN] storeGet_new, storeWF_new
theorem storeGet_new (id : Nat) : storeGet (none : Store V) id = none := rfl

theorem storeWF_new : StoreWF (none : Store V) := trivial

/-- The root `n` levels up, each a new root above the last. -/
def raise : (h : Nat) → Tree V h → Nat → (Σ h, Tree V h)
  | h, t, 0 => ⟨h, t⟩
  | h, t, n + 1 => raise (h + 1) (above h t) n

-- RUST graph/src/graph/vector_store.rs `VectorStore::grow_to` [PROVEN] grow_height, getAt_grow, wf_grow
-- RUST graph/src/graph/vector_store.rs `Root::empty_of_height` [PROVEN] getAt_grow, wf_grow
/-- `VectorStore::grow_to`: an empty root of height `n` in an empty store; else the root
    raised until its height is at least `n`. -/
def grow : Store V → Nat → (Σ h, Tree V h)
  | none, n => ⟨n, empty n⟩
  | some g, n => raise g.1 g.2 (n - g.1)

theorem raise_height (h : Nat) (t : Tree V h) (k : Nat) : (raise h t k).1 = h + k := by
  induction k generalizing h with
  | zero => rfl
  | succ k ih => simp only [raise, ih]; omega

theorem grow_height (s : Store V) (n : Nat) : n ≤ (grow s n).1 := by
  cases s with
  | none => exact Nat.le_refl _
  | some g => simp only [grow, raise_height]; omega

theorem getAt_raise (h : Nat) (t : Tree V h) (k id : Nat) :
    getAt (raise h t k) id = getAt ⟨h, t⟩ id := by
  induction k generalizing h with
  | zero => rfl
  | succ k ih => simp only [raise, ih, getAt_above]

theorem getAt_grow (s : Store V) (n id : Nat) : getAt (grow s n) id = storeGet s id := by
  cases s with
  | none => simp [grow, getAt, storeGet, get_empty]
  | some g => exact getAt_raise g.1 g.2 _ id

theorem wf_raise (h : Nat) (t : Tree V h) (k : Nat) (hw : WF h t) (hpos : 0 < liveOf h t) :
    WF (raise h t k).1 (raise h t k).2 := by
  induction k generalizing h with
  | zero => exact hw
  | succ k ih => exact ih (h + 1) (above h t) (wf_above h t hw hpos).1 (wf_above h t hw hpos).2

theorem wf_grow (s : Store V) (n : Nat) (hw : StoreWF s) : WF (grow s n).1 (grow s n).2 := by
  cases s with
  | none => exact wf_empty n
  | some g => exact wf_raise g.1 g.2 _ hw.1 hw.2

-- RUST graph/src/graph/vector_store.rs `VectorStore::set` [PROVEN] run_refines, storeGet_set_self, storeGet_set_other, storeSet_replaced, storeWF_set
/-- `VectorStore::set`: grow the root to span `id`, then set; and the vector replaced. -/
def storeSet (s : Store V) (id : Nat) (v : V) : Store V × Option V :=
  let g := grow s (heightFor id)
  (some ⟨g.1, (set g.1 g.2 id v).1⟩, (set g.1 g.2 id v).2)

theorem spans_grow (s : Store V) (id : Nat) : spans (grow s (heightFor id)).1 id :=
  spans_mono (grow_height s _) (spans_heightFor id)

theorem storeGet_set_self (s : Store V) (id : Nat) (v : V) :
    storeGet (storeSet s id v).1 id = some v := by
  simp [storeSet, storeGet, getAt, spans_grow, get_set_self]

theorem storeSet_replaced (s : Store V) (id : Nat) (v : V) :
    (storeSet s id v).2 = storeGet s id := by
  rw [← getAt_grow s (heightFor id) id]
  simp [storeSet, getAt, spans_grow, set_replaced]

/-- Ids below `2 ^ spanBits h` are their own low bits. -/
theorem mod_of_spans {h id : Nat} (hs : spans h id) : id % 2 ^ spanBits h = id :=
  Nat.mod_eq_of_lt (by simpa [spans] using hs)

theorem storeGet_set_other (s : Store V) (id id' : Nat) (v : V) (hne : id' ≠ id) :
    storeGet (storeSet s id v).1 id' = storeGet s id' := by
  rw [← getAt_grow s (heightFor id) id']
  simp only [storeSet, storeGet, getAt]
  split
  · next hs =>
    rw [get_set_other _ _ _ _ _ (by rw [mod_of_spans hs, mod_of_spans (spans_grow s id)]; exact hne)]
  · rfl

theorem storeWF_set (s : Store V) (id : Nat) (v : V) (hw : StoreWF s) :
    StoreWF (storeSet s id v).1 :=
  ⟨wf_set _ _ id v (wf_grow s _ hw), set_live_pos _ _ id v (wf_grow s _ hw)⟩

-- RUST graph/src/graph/vector_store.rs `VectorStore::remove` [PROVEN] run_refines, storeRemove_removed, storeGet_remove_self, storeGet_remove_other, storeWF_remove
/-- `VectorStore::remove`: nothing changes when `id` holds no vector; a root that holds only
    `id`'s vector goes, leaving the store empty; else the tree's remove. And the vector
    removed. -/
def storeRemove (s : Store V) (id : Nat) : Store V × Option V :=
  match s with
  | none => (none, none)
  | some g =>
    if (getAt g id).isNone then (s, none)
    else if holdsOnly g.1 g.2 id then (none, get g.1 g.2 id)
    else (some ⟨g.1, (remove g.1 g.2 id).1⟩, (remove g.1 g.2 id).2)

/-- A vector found under a root is an id the root spans. -/
theorem spans_of_getAt {g : Σ h, Tree V h} {id : Nat} (hn : ¬(getAt g id).isNone = true) :
    spans g.1 id = true := by
  cases e : spans g.1 id
  · simp [getAt, e] at hn
  · rfl

theorem storeRemove_removed (s : Store V) (id : Nat) :
    (storeRemove s id).2 = storeGet s id := by
  cases s with
  | none => rfl
  | some g =>
    simp only [storeRemove, storeGet]
    by_cases hn : (getAt g id).isNone = true
    · rw [ite_eq_left hn]; exact (Option.isNone_iff_eq_none.1 hn).symm
    · rw [ite_eq_right hn]
      have hs := spans_of_getAt hn
      by_cases ho : holdsOnly g.1 g.2 id = true
      · rw [ite_eq_left ho]; simp [getAt, hs]
      · rw [ite_eq_right ho]; simp [getAt, hs, remove_removed]

theorem storeGet_remove_self (s : Store V) (id : Nat) :
    storeGet (storeRemove s id).1 id = none := by
  cases s with
  | none => rfl
  | some g =>
    simp only [storeRemove]
    by_cases hn : (getAt g id).isNone = true
    · rw [ite_eq_left hn]; exact Option.isNone_iff_eq_none.1 hn
    · rw [ite_eq_right hn]
      by_cases ho : holdsOnly g.1 g.2 id = true
      · rw [ite_eq_left ho]; rfl
      · rw [ite_eq_right ho]; simp [storeGet, getAt, get_remove_self]

theorem storeGet_remove_other (s : Store V) (id id' : Nat) (hw : StoreWF s) (hne : id' ≠ id) :
    storeGet (storeRemove s id).1 id' = storeGet s id' := by
  cases s with
  | none => rfl
  | some g =>
    obtain ⟨hwf, -⟩ := hw
    simp only [storeRemove]
    by_cases hn : (getAt g id).isNone = true
    · rw [ite_eq_left hn]
    · rw [ite_eq_right hn]
      have hs := spans_of_getAt hn
      by_cases ho : holdsOnly g.1 g.2 id = true
      · rw [ite_eq_left ho]
        simp only [storeGet, getAt]
        split
        · next hs' =>
          exact ((holdsOnly_spec _ _ id hwf ho).2 id'
            (by rw [mod_of_spans hs, mod_of_spans hs']; exact hne)).symm
        · rfl
      · rw [ite_eq_right ho]
        simp only [storeGet, getAt]
        split
        · next hs' =>
          exact get_remove_other _ _ id id' hwf (by rw [mod_of_spans hs, mod_of_spans hs']; exact hne)
        · rfl

theorem storeWF_remove (s : Store V) (id : Nat) (hw : StoreWF s) :
    StoreWF (storeRemove s id).1 := by
  cases s with
  | none => trivial
  | some g =>
    obtain ⟨hwf, hpos⟩ := hw
    simp only [storeRemove]
    by_cases hn : (getAt g id).isNone = true
    · rw [ite_eq_left hn]; exact ⟨hwf, hpos⟩
    · rw [ite_eq_right hn]
      by_cases ho : holdsOnly g.1 g.2 id = true
      · rw [ite_eq_left ho]; trivial
      · rw [ite_eq_right ho]
        exact ⟨wf_remove _ _ id hwf, remove_live_pos _ _ id hpos (by simpa using ho)⟩

-- RUST graph/src/graph/vector_store.rs `VectorStore::fetch` [PROVEN] storeFetch_length, storeFetch_getElem, fetchUnder_nil
/-- `VectorStore::fetch`: each id's vector at this version, in order. That each is the
    version's own allocation, not a copy, is the Rust's borrow, which the model leaves to
    its types and tests. -/
def storeFetch (s : Store V) (ids : List Nat) : List (Option V) := ids.map (storeGet s)

theorem storeFetch_length (s : Store V) (ids : List Nat) : (storeFetch s ids).length = ids.length :=
  List.length_map ..

theorem storeFetch_getElem (s : Store V) (ids : List Nat) (k : Nat)
    (hk : k < (storeFetch s ids).length) :
    (storeFetch s ids)[k] = storeGet s (ids[k]'(by simpa [storeFetch] using hk)) :=
  List.getElem_map ..

/-- `VectorStore::fetch`'s `extend`: appends each id's vector to what `out` holds. `fetch`
    clears `out` first. -/
def fetchUnder (s : Store V) (out : List (Option V)) (ids : List Nat) : List (Option V) :=
  out ++ storeFetch s ids

theorem fetchUnder_prefix (s : Store V) (out : List (Option V)) (ids : List Nat) :
    (fetchUnder s out ids).take out.length = out := by
  simp [fetchUnder]

theorem fetchUnder_suffix (s : Store V) (out : List (Option V)) (ids : List Nat) :
    (fetchUnder s out ids).drop out.length = storeFetch s ids := by
  simp [fetchUnder]

/-- `VectorStore::fetch`: clear `out`, then extend it. -/
theorem fetchUnder_nil (s : Store V) (ids : List Nat) : fetchUnder s [] ids = storeFetch s ids := rfl

/-! ## The store is a map

Any sequence of sets and removes from an empty store reads as a plain map from id to
vector updated the same way, and keeps the store well-formed. -/

/-- A write to the store. -/
inductive Op (V : Type) where
  | set (id : Nat) (v : V)
  | remove (id : Nat)

/-- The store after one write. -/
def Op.apply : Store V → Op V → Store V
  | s, .set id v => (storeSet s id v).1
  | s, .remove id => (storeRemove s id).1

/-- The plain map after one write. -/
def Op.applyMap (m : Nat → Option V) : Op V → Nat → Option V
  | .set id v => upd m id (some v)
  | .remove id => upd m id none

theorem run_refines (ops : List (Op V)) (s : Store V) (m : Nat → Option V) (hw : StoreWF s)
    (hm : ∀ id, storeGet s id = m id) :
    StoreWF (ops.foldl Op.apply s) ∧
      ∀ id, storeGet (ops.foldl Op.apply s) id = ops.foldl Op.applyMap m id := by
  induction ops generalizing s m with
  | nil => exact ⟨hw, hm⟩
  | cons op ops ih =>
    apply ih
    · cases op with
      | set id v => exact storeWF_set s id v hw
      | remove id => exact storeWF_remove s id hw
    · intro id'
      cases op with
      | set id v =>
        by_cases e : id' = id
        · subst e; simp [Op.apply, Op.applyMap, storeGet_set_self]
        · simp [Op.apply, Op.applyMap, storeGet_set_other _ _ _ _ e, hm, e]
      | remove id =>
        by_cases e : id' = id
        · subst e; simp [Op.apply, Op.applyMap, storeGet_remove_self]
        · simp [Op.apply, Op.applyMap, storeGet_remove_other _ _ _ hw e, hm, e]

/-- From an empty store. -/
theorem fresh_refines (ops : List (Op V)) :
    StoreWF (ops.foldl Op.apply none) ∧
      ∀ id, storeGet (ops.foldl Op.apply none) id = ops.foldl Op.applyMap (fun _ => none) id :=
  run_refines ops none _ trivial (fun _ => rfl)

/-! ## Rust functions covered without a declaration of their own -/

-- RUST graph/src/graph/vector_store.rs `SharedVector::new` [NOT COVERED] the allocation and its holder count are raw memory, outside the model; tested by a_shared_vector_is_one_cache_line_aligned_allocation and memory_usage_is_what_the_allocator_holds
-- RUST graph/src/graph/vector_store.rs `SharedVector::layout` [NOT COVERED] the allocation and its holder count are raw memory, outside the model; tested by a_shared_vector_is_one_cache_line_aligned_allocation and memory_usage_is_what_the_allocator_holds
-- RUST graph/src/graph/vector_store.rs `SharedVector::allocation_bytes` [NOT COVERED] bytes are outside the model; tested by memory_usage_is_what_the_allocator_holds
-- RUST graph/src/graph/vector_store.rs `SharedVector::header` [NOT COVERED] the allocation and its holder count are raw memory, outside the model; tested by a_shared_vector_is_one_cache_line_aligned_allocation and memory_usage_is_what_the_allocator_holds
-- RUST graph/src/graph/vector_store.rs `SharedVector::len` [NOT COVERED] the allocation and its holder count are raw memory, outside the model; tested by a_shared_vector_is_one_cache_line_aligned_allocation and memory_usage_is_what_the_allocator_holds
-- RUST graph/src/graph/vector_store.rs `SharedVector::as_ptr` [NOT COVERED] the allocation and its holder count are raw memory, outside the model; tested by a_shared_vector_is_one_cache_line_aligned_allocation and memory_usage_is_what_the_allocator_holds
-- RUST graph/src/graph/vector_store.rs `SharedVector::as_slice` [NOT COVERED] the allocation and its holder count are raw memory, outside the model; tested by a_shared_vector_is_one_cache_line_aligned_allocation and memory_usage_is_what_the_allocator_holds
-- RUST graph/src/graph/vector_store.rs `<SharedVector as Clone>::clone` [NOT COVERED] the allocation and its holder count are raw memory, outside the model; tested by a_shared_vector_is_one_cache_line_aligned_allocation and memory_usage_is_what_the_allocator_holds
-- RUST graph/src/graph/vector_store.rs `<SharedVector as Drop>::drop` [NOT COVERED] the allocation and its holder count are raw memory, outside the model; tested by a_shared_vector_is_one_cache_line_aligned_allocation and memory_usage_is_what_the_allocator_holds
-- RUST graph/src/graph/vector_store.rs `<SharedVector as Deref>::deref` [NOT COVERED] the allocation and its holder count are raw memory, outside the model; tested by a_shared_vector_is_one_cache_line_aligned_allocation and memory_usage_is_what_the_allocator_holds
-- RUST graph/src/graph/vector_store.rs `prefetch_line` [NOT COVERED] a cache hint: changes nothing a program observes but timing; tested by a_prefetch_changes_nothing_any_version_shows and a_prefetch_loads_the_lines_a_fetch_reads
-- RUST graph/src/graph/vector_store.rs `prefetch_lines` [NOT COVERED] a cache hint: changes nothing a program observes but timing; tested by a_prefetch_changes_nothing_any_version_shows, a_prefetch_loads_the_lines_a_fetch_reads and prefetch_lines_asks_for_every_line_its_range_touches
-- RUST graph/src/graph/vector_store.rs `prefetch_in_stages` [NOT COVERED] cache hints only: changes nothing a program observes but timing; the walk it takes is get_directory_span; tested by a_prefetch_changes_nothing_any_version_shows and a_prefetch_loads_the_lines_a_fetch_reads
-- RUST graph/src/graph/vector_store.rs `VectorStore::prefetch` [NOT COVERED] cache hints only: changes nothing a program observes but timing; the walk it takes is get_directory_span; tested by a_prefetch_changes_nothing_any_version_shows and a_prefetch_loads_the_lines_a_fetch_reads
-- RUST graph/src/graph/vector_store.rs `SharedVector::allocate` [NOT COVERED] raw allocation and header write are outside the model; tested through new and try_from_fn by a_shared_vector_is_one_cache_line_aligned_allocation and a_vector_built_in_place_allocates_once_and_an_error_frees_it
-- RUST graph/src/graph/vector_store.rs `SharedVector::try_from_fn` [NOT COVERED] allocation and in-place writes are outside the model; tested by a_vector_built_in_place_allocates_once_and_an_error_frees_it
-- RUST graph/src/graph/vector_store.rs `SharedVector::amortized_bytes` [NOT COVERED] bytes and the holder count are outside the model; tested by a_vector_counts_its_allocation_split_among_its_holders
-- RUST graph/src/graph/vector_store.rs `<SharedVector as Debug>::fmt` [NOT COVERED] formatting is outside the model; tested by a_vector_prints_as_its_floats
-- RUST graph/src/graph/vector_store.rs `chain_bytes` [NOT COVERED] bytes are outside the model; tested by memory_usage_is_what_the_allocator_holds
-- RUST graph/src/graph/vector_store.rs `VectorStore::memory_usage` [NOT COVERED] bytes are outside the model; tested by memory_usage_is_what_the_allocator_holds
-- RUST graph/src/graph/vector_store.rs `VectorStores::memory_usage` [NOT COVERED] bytes are outside the model; tested by memory_usage_is_what_the_allocator_holds
-- RUST graph/src/graph/vector_store.rs `VectorStore::len` [NOT COVERED] the vector count is outside the model; checked against a walk of the tree by every_height_reads_its_own_ids_and_no_others, versions_match_a_model_under_random_writes and a_write_changes_nothing_an_older_version_fetches, and against literal counts by vector_stores_find_each_attribute_and_copy_on_write
-- RUST graph/src/graph/vector_store.rs `VectorStore::is_empty` [NOT COVERED] the vector count is outside the model; every_height_reads_its_own_ids_and_no_others checks it once every id is removed
-- RUST graph/src/graph/vector_store.rs `VectorStores::attribute` [NOT COVERED] binary search over the attributes, outside the model; tested by vector_stores_find_each_attribute_and_copy_on_write
-- RUST graph/src/graph/vector_store.rs `VectorStores::attribute_mut` [NOT COVERED] sorted insert and copy-on-write of the attribute table, outside the model; tested by vector_stores_find_each_attribute_and_copy_on_write

end VectorStore
