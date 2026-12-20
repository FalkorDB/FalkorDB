/-!
# The vector store's tree (`graph/src/graph/vector_store.rs`)

A model of `VectorStore`'s radix tree: leaves of 32 slots under directories of 256 leaves
and upper nodes of 256 directories, under a root array with one upper node per 2^21 ids. A
vector is abstract (`V`):
the model says which vector each id holds in one version. The allocation, its count, the
byte count and the prefetch are not modelled (README, "What the model does not cover").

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

/-- `Node::SPAN_BITS`: the id bits a node `h` levels above the leaves resolves: a leaf 5
    bits, each inner level 8 more. -/
def spanBits : Nat → Nat
  | 0 => 5
  | h + 1 => spanBits h + 8

-- RUST graph/src/graph/vector_store.rs `Inner::index` [PROVEN] index_lt, mod_span_succ
/-- `Inner::index`: the child of `id` in an inner node whose children are `h` levels above
    the leaves: bits `spanBits h` to `spanBits h + 7` of the id. -/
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
    above it. The Rust's levels are `Leaf`, `Directory` (`Inner<Leaf>`) and `Upper`
    (`Inner<Directory>`), heights 0, 1 and 2; the model is generic in the height as
    `impl<Child: Node> Node for Inner<Child>` is generic in the child. -/
def Tree (V : Type) : Nat → Type
  | 0 => Leaf V
  | h + 1 => Inner (Tree V h)

variable {V : Type}

-- RUST graph/src/graph/vector_store.rs `Node::empty` [PROVEN] get_empty
-- RUST graph/src/graph/vector_store.rs `<Leaf as Node>::empty` [PROVEN] get_empty
-- RUST graph/src/graph/vector_store.rs `<Inner<Child> as Node>::empty` [PROVEN] get_empty
/-- `Node::empty`: no vector, no child. -/
def empty : (h : Nat) → Tree V h
  | 0 => (⟨fun _ => none, 0⟩ : Leaf V)
  | _ + 1 => (⟨fun _ => none, 0⟩ : Inner _)

-- RUST graph/src/graph/vector_store.rs `Node::leaf` [PROVEN] get_set_self, get_set_other
-- RUST graph/src/graph/vector_store.rs `<Leaf as Node>::leaf` [PROVEN] get_set_self, get_set_other
-- RUST graph/src/graph/vector_store.rs `<Inner<Child> as Node>::leaf` [PROVEN] get_set_self, get_set_other
/-- `Node::leaf`, then the slot: the vector of `id` under a node of height `h`. -/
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

-- RUST graph/src/graph/vector_store.rs `Node::leaf_mut` [PROVEN] get_set_self, get_set_other, wf_set
-- RUST graph/src/graph/vector_store.rs `<Leaf as Node>::leaf_mut` [PROVEN] get_set_self, get_set_other, wf_set
-- RUST graph/src/graph/vector_store.rs `<Inner<Child> as Node>::leaf_mut` [PROVEN] get_set_self, get_set_other, wf_set
/-- `Node::leaf_mut` then `Leaf::put`: `id`'s vector set to `v` under a node of height `h`,
    each missing child created (one more live child), and the vector replaced. -/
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
and the store on the last: an upper node that holds nothing leaves its root slot. -/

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

-- RUST graph/src/graph/vector_store.rs `Node::holds_only` [PROVEN] holdsOnly_spec
-- RUST graph/src/graph/vector_store.rs `<Leaf as Node>::holds_only` [PROVEN] holdsOnly_spec
-- RUST graph/src/graph/vector_store.rs `<Inner<Child> as Node>::holds_only` [PROVEN] holdsOnly_spec
/-- `Node::holds_only`: one live entry, and it is on `id`'s path. -/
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

-- RUST graph/src/graph/vector_store.rs `Node::remove` [PROVEN] remove_removed, get_remove_self, get_remove_other, wf_remove, remove_live_pos
-- RUST graph/src/graph/vector_store.rs `<Leaf as Node>::remove` [PROVEN] remove_removed, get_remove_self, get_remove_other, wf_remove, remove_live_pos
-- RUST graph/src/graph/vector_store.rs `<Inner<Child> as Node>::remove` [PROVEN] remove_removed, get_remove_self, get_remove_other, wf_remove, remove_live_pos
/-- `Node::remove`: in an inner node, a child that holds only `id`'s vector is dropped
    whole (one live child fewer), any other is descended into; a leaf clears the slot.
    Returns the vector removed. -/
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

/-! ## The store -/

-- RUST graph/src/graph/vector_store.rs `root_slot` [PROVEN] storeGet_set_self, storeGet_set_other, storeGet_remove_other
/-- `root_slot`: the root slot of `id`, its bits from 21 up. The slot's upper node, the
    tree of height 2, resolves the 21 bits below. -/
def rootSlot (id : Nat) : Nat := id / 2 ^ spanBits 2

/-- Two ids with the same root slot are the same id when their low 21 bits are the same. -/
theorem low_ne_of_rootSlot_eq {id id' : Nat} (hne : id' ≠ id) (hs : rootSlot id' = rootSlot id) :
    id' % 2 ^ spanBits 2 ≠ id % 2 ^ spanBits 2 := by
  intro e
  apply hne
  simp only [rootSlot] at hs
  calc id' = 2 ^ spanBits 2 * (id' / 2 ^ spanBits 2) + id' % 2 ^ spanBits 2 :=
        (Nat.div_add_mod _ _).symm
    _ = 2 ^ spanBits 2 * (id / 2 ^ spanBits 2) + id % 2 ^ spanBits 2 := by rw [hs, e]
    _ = id := Nat.div_add_mod _ _

/-- `VectorStore`'s root array: slot `i` holds the upper node of ids `i * 2^21` up to
    `(i + 1) * 2^21 - 1`, if there is one. A slot past the array's end reads as none, as
    `Vec::get` does, so the model's root is a function like every other array, and the
    Rust's empty store, which has no array, is the function that is none everywhere. The
    Rust frees the array when its vector count reaches 0, when every slot is already none:
    the same map. The count and the bytes are not modelled. -/
abbrev Store (V : Type) := Nat → Option (Tree V 2)

/-- What the Rust keeps of a version: every upper node in the root is well-formed and
    holds something; one left holding nothing leaves its slot. -/
def StoreWF (s : Store V) : Prop := ∀ i t, s i = some t → WF 2 t ∧ 0 < liveOf 2 t

-- RUST graph/src/graph/vector_store.rs `VectorStore::upper` [PROVEN] storeGet_new, storeGet_set_self, storeGet_set_other, storeGet_remove_self, storeGet_remove_other
-- RUST graph/src/graph/vector_store.rs `VectorStore::get` [PROVEN] storeGet_new, storeGet_set_self, storeGet_set_other, storeGet_remove_self, storeGet_remove_other
/-- `VectorStore::get`: `VectorStore::upper`, then `Node::leaf` and the slot: `id`'s vector
    at this version. -/
def storeGet (s : Store V) (id : Nat) : Option V :=
  match s (rootSlot id) with
  | none => none
  | some t => get 2 t id

-- RUST graph/src/graph/vector_store.rs `VectorStore::new` [PROVEN] storeGet_new, storeWF_new
/-- `VectorStore::new`: no root array. -/
def storeNew : Store V := fun _ => none

theorem storeGet_new (id : Nat) : storeGet (storeNew : Store V) id = none := rfl

theorem storeWF_new : StoreWF (storeNew : Store V) := fun _ _ e => nomatch e

/-- The upper node `VectorStore::set` writes for `id`: the slot's, or an empty one when the
    slot has none (the array grown to hold the slot, any new slots empty). -/
def upperFor (s : Store V) (id : Nat) : Tree V 2 :=
  match s (rootSlot id) with
  | some t => t
  | none => empty 2

-- RUST graph/src/graph/vector_store.rs `VectorStore::set` [PROVEN] run_refines, storeGet_set_self, storeGet_set_other, storeSet_replaced, storeWF_set
/-- `VectorStore::set`: the tree's set in `id`'s upper node, written back to its slot; and
    the vector replaced. -/
def storeSet (s : Store V) (id : Nat) (v : V) : Store V × Option V :=
  (upd s (rootSlot id) (some (set 2 (upperFor s id) id v).1), (set 2 (upperFor s id) id v).2)

theorem storeGet_set_self (s : Store V) (id : Nat) (v : V) :
    storeGet (storeSet s id v).1 id = some v := by
  simp [storeSet, storeGet, get_set_self]

theorem storeSet_replaced (s : Store V) (id : Nat) (v : V) :
    (storeSet s id v).2 = storeGet s id := by
  simp only [storeSet, storeGet, upperFor]
  cases s (rootSlot id) <;> simp [set_replaced, get_empty]

theorem storeGet_set_other (s : Store V) (id id' : Nat) (v : V) (hne : id' ≠ id) :
    storeGet (storeSet s id v).1 id' = storeGet s id' := by
  simp only [storeSet, storeGet]
  by_cases hs : rootSlot id' = rootSlot id
  · rw [hs, upd_same]
    simp only
    rw [get_set_other _ _ _ _ _ (low_ne_of_rootSlot_eq hne hs)]
    simp only [upperFor]
    cases s (rootSlot id) <;> simp [get_empty]
  · rw [upd_other _ _ hs]

theorem storeWF_set (s : Store V) (id : Nat) (v : V) (hw : StoreWF s) :
    StoreWF (storeSet s id v).1 := by
  have hu : WF 2 (upperFor s id) := by
    simp only [upperFor]
    cases e : s (rootSlot id) with
    | none => exact wf_empty 2
    | some t => exact (hw _ t e).1
  intro i t e
  simp only [storeSet] at e
  by_cases hi : i = rootSlot id
  · subst hi
    simp only [upd_same, Option.some.injEq] at e
    subst e
    exact ⟨wf_set 2 _ id v hu, set_live_pos 2 _ id v hu⟩
  · rw [upd_other _ _ hi] at e
    exact hw i t e

-- RUST graph/src/graph/vector_store.rs `VectorStore::remove` [PROVEN] run_refines, storeRemove_removed, storeGet_remove_self, storeGet_remove_other, storeWF_remove
/-- `VectorStore::remove`: nothing changes when `id` holds no vector; an upper node that
    holds only `id`'s vector leaves its slot; else the tree's remove in it. And the vector
    removed. -/
def storeRemove (s : Store V) (id : Nat) : Store V × Option V :=
  match s (rootSlot id) with
  | none => (s, none)
  | some t =>
    if (get 2 t id).isNone then (s, none)
    else if holdsOnly 2 t id then (upd s (rootSlot id) none, get 2 t id)
    else (upd s (rootSlot id) (some (remove 2 t id).1), (remove 2 t id).2)

theorem storeRemove_removed (s : Store V) (id : Nat) :
    (storeRemove s id).2 = storeGet s id := by
  simp only [storeRemove, storeGet]
  cases s (rootSlot id) with
  | none => rfl
  | some t =>
    simp only
    by_cases hn : (get 2 t id).isNone = true
    · rw [ite_eq_left hn]; exact (Option.isNone_iff_eq_none.1 hn).symm
    · rw [ite_eq_right hn]
      by_cases ho : holdsOnly 2 t id = true
      · rw [ite_eq_left ho]
      · rw [ite_eq_right ho]; exact remove_removed 2 t id

theorem storeGet_remove_self (s : Store V) (id : Nat) :
    storeGet (storeRemove s id).1 id = none := by
  unfold storeRemove
  cases e : s (rootSlot id) with
  | none => simp [storeGet, e]
  | some t =>
    simp only
    by_cases hn : (get 2 t id).isNone = true
    · rw [ite_eq_left hn]; simp only [storeGet, e]; exact Option.isNone_iff_eq_none.1 hn
    · rw [ite_eq_right hn]
      by_cases ho : holdsOnly 2 t id = true
      · rw [ite_eq_left ho]; simp [storeGet]
      · rw [ite_eq_right ho]; simp [storeGet, get_remove_self]

theorem storeGet_remove_other (s : Store V) (id id' : Nat) (hw : StoreWF s) (hne : id' ≠ id) :
    storeGet (storeRemove s id).1 id' = storeGet s id' := by
  unfold storeRemove
  cases e : s (rootSlot id) with
  | none => rfl
  | some t =>
    simp only
    by_cases hn : (get 2 t id).isNone = true
    · rw [ite_eq_left hn]
    · rw [ite_eq_right hn]
      by_cases hs : rootSlot id' = rootSlot id
      · have hlow := low_ne_of_rootSlot_eq hne hs
        have hwf := (hw _ t e).1
        by_cases ho : holdsOnly 2 t id = true
        · rw [ite_eq_left ho]
          simp only [storeGet, hs, upd_same, e]
          exact ((holdsOnly_spec 2 t id hwf ho).2 id' hlow).symm
        · rw [ite_eq_right ho]
          simp only [storeGet, hs, upd_same, e]
          exact get_remove_other 2 t id id' hwf hlow
      · by_cases ho : holdsOnly 2 t id = true
        · rw [ite_eq_left ho]; simp only [storeGet, upd_other _ _ hs]
        · rw [ite_eq_right ho]; simp only [storeGet, upd_other _ _ hs]

theorem storeWF_remove (s : Store V) (id : Nat) (hw : StoreWF s) :
    StoreWF (storeRemove s id).1 := by
  unfold storeRemove
  cases e : s (rootSlot id) with
  | none => exact hw
  | some t =>
    simp only
    by_cases hn : (get 2 t id).isNone = true
    · rw [ite_eq_left hn]; exact hw
    · rw [ite_eq_right hn]
      intro i c ec
      by_cases ho : holdsOnly 2 t id = true
      · rw [ite_eq_left ho] at ec
        simp only at ec
        by_cases hi : i = rootSlot id
        · subst hi; simp at ec
        · rw [upd_other _ _ hi] at ec; exact hw i c ec
      · rw [ite_eq_right ho] at ec
        simp only at ec
        by_cases hi : i = rootSlot id
        · subst hi
          simp only [upd_same, Option.some.injEq] at ec
          subst ec
          exact ⟨wf_remove 2 t id (hw _ t e).1,
            remove_live_pos 2 t id (hw _ t e).2 (by simpa using ho)⟩
        · rw [upd_other _ _ hi] at ec; exact hw i c ec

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
    StoreWF (ops.foldl Op.apply storeNew) ∧
      ∀ id, storeGet (ops.foldl Op.apply storeNew) id = ops.foldl Op.applyMap (fun _ => none) id :=
  run_refines ops storeNew _ storeWF_new (fun _ => rfl)

/-! ## Rust functions covered without a declaration of their own -/

-- RUST graph/src/graph/vector_store.rs `SharedVector::new` [NOT COVERED] the allocation and its holder count are raw memory, outside the model; tested by a_shared_vector_is_one_cache_line_aligned_allocation and memory_usage_is_what_the_allocator_holds
-- RUST graph/src/graph/vector_store.rs `SharedVector::layout` [NOT COVERED] the allocation and its holder count are raw memory, outside the model; tested by a_shared_vector_is_one_cache_line_aligned_allocation and memory_usage_is_what_the_allocator_holds
-- RUST graph/src/graph/vector_store.rs `SharedVector::allocation_bytes` [NOT COVERED] bytes are outside the model; tested by memory_usage_is_what_the_allocator_holds and a_vector_counts_its_whole_allocation_whoever_else_holds_it
-- RUST graph/src/graph/vector_store.rs `SharedVector::header` [NOT COVERED] the allocation and its holder count are raw memory, outside the model; tested by a_shared_vector_is_one_cache_line_aligned_allocation and memory_usage_is_what_the_allocator_holds
-- RUST graph/src/graph/vector_store.rs `SharedVector::len` [NOT COVERED] the allocation and its holder count are raw memory, outside the model; tested by a_shared_vector_is_one_cache_line_aligned_allocation and memory_usage_is_what_the_allocator_holds
-- RUST graph/src/graph/vector_store.rs `SharedVector::as_ptr` [NOT COVERED] the allocation and its holder count are raw memory, outside the model; tested by a_shared_vector_is_one_cache_line_aligned_allocation and memory_usage_is_what_the_allocator_holds
-- RUST graph/src/graph/vector_store.rs `SharedVector::as_slice` [NOT COVERED] the allocation and its holder count are raw memory, outside the model; tested by a_shared_vector_is_one_cache_line_aligned_allocation and memory_usage_is_what_the_allocator_holds
-- RUST graph/src/graph/vector_store.rs `<SharedVector as Clone>::clone` [NOT COVERED] the allocation and its holder count are raw memory, outside the model; tested by a_shared_vector_is_one_cache_line_aligned_allocation and memory_usage_is_what_the_allocator_holds
-- RUST graph/src/graph/vector_store.rs `<SharedVector as Drop>::drop` [NOT COVERED] the allocation and its holder count are raw memory, outside the model; tested by a_shared_vector_is_one_cache_line_aligned_allocation and memory_usage_is_what_the_allocator_holds
-- RUST graph/src/graph/vector_store.rs `<SharedVector as Deref>::deref` [NOT COVERED] the allocation and its holder count are raw memory, outside the model; tested by a_shared_vector_is_one_cache_line_aligned_allocation and memory_usage_is_what_the_allocator_holds
-- RUST graph/src/graph/vector_store.rs `prefetch_line` [NOT COVERED] a cache hint: changes nothing a program observes but timing; tested by a_prefetch_changes_nothing_any_version_shows and a_prefetch_loads_the_lines_a_fetch_reads
-- RUST graph/src/graph/vector_store.rs `prefetch_lines` [NOT COVERED] a cache hint: changes nothing a program observes but timing; tested by a_prefetch_changes_nothing_any_version_shows, a_prefetch_loads_the_lines_a_fetch_reads and prefetch_lines_asks_for_every_line_its_range_touches
-- RUST graph/src/graph/vector_store.rs `prefetch_in_stages` [NOT COVERED] cache hints only: changes nothing a program observes but timing; the walk it takes is storeGet's, the root slot and then get 2; tested by a_prefetch_changes_nothing_any_version_shows and a_prefetch_loads_the_lines_a_fetch_reads
-- RUST graph/src/graph/vector_store.rs `VectorStore::prefetch` [NOT COVERED] cache hints only: changes nothing a program observes but timing; the walk it takes is storeGet's, the root slot and then get 2; tested by a_prefetch_changes_nothing_any_version_shows and a_prefetch_loads_the_lines_a_fetch_reads
-- RUST graph/src/graph/vector_store.rs `SharedVector::allocate` [NOT COVERED] raw allocation and header write are outside the model; tested through new and try_from_fn by a_shared_vector_is_one_cache_line_aligned_allocation and a_vector_built_in_place_allocates_once_and_an_error_frees_it
-- RUST graph/src/graph/vector_store.rs `SharedVector::try_from_fn` [NOT COVERED] allocation and in-place writes are outside the model; tested by a_vector_built_in_place_allocates_once_and_an_error_frees_it
-- RUST graph/src/graph/vector_store.rs `<SharedVector as Debug>::fmt` [NOT COVERED] formatting is outside the model; tested by a_vector_prints_as_its_floats
-- RUST graph/src/graph/vector_store.rs `VectorStore::memory_usage` [NOT COVERED] bytes are outside the model; tested by memory_usage_is_what_the_allocator_holds
-- RUST graph/src/graph/vector_store.rs `VectorStores::memory_usage` [NOT COVERED] bytes are outside the model; tested by memory_usage_is_what_the_allocator_holds
-- RUST graph/src/graph/vector_store.rs `VectorStore::len` [NOT COVERED] the vector count is outside the model; checked against a walk of the tree by every_id_reads_its_own_vector_and_no_other, versions_match_a_model_under_random_writes and a_write_changes_nothing_an_older_version_fetches, and against literal counts by vector_stores_find_each_attribute_and_copy_on_write
-- RUST graph/src/graph/vector_store.rs `VectorStore::is_empty` [NOT COVERED] the vector count is outside the model; every_id_reads_its_own_vector_and_no_other checks it once every id is removed
-- RUST graph/src/graph/vector_store.rs `VectorStores::attribute` [NOT COVERED] binary search over the attributes, outside the model; tested by vector_stores_find_each_attribute_and_copy_on_write
-- RUST graph/src/graph/vector_store.rs `VectorStores::attribute_mut` [NOT COVERED] sorted insert and copy-on-write of the attribute table, outside the model; tested by vector_stores_find_each_attribute_and_copy_on_write

end VectorStore
