import FalkorOptimizer.Basic
/-
# Row algebra for the index-seek rewrite (`replace_cartesian_with_index_seek.rs`)

Support for `SeekRewrite`: the n-ary Cartesian product `cpN` (rows concatenated in child order),
rows up to the order of their columns (`Eqv`: the same value for every variable) and up to the
order of the rows (`Bag`), and the verdict of an `AND` filter when no conjunct raises an error:
`passB_andL`: the row is kept iff every conjunct keeps it, in any order.
-/
namespace Falkor.Opt.Seek
open Falkor.Opt

/-- Two rows hold the same value for every variable (a row is an environment). -/
def Eqv (r r' : Row) : Prop := ∀ v, r.get v = r'.get v

/-- Pointwise `Eqv` on two lists of rows. -/
inductive F2 : List Row → List Row → Prop
  | nil : F2 [] []
  | cons {x y xs ys} : Eqv x y → F2 xs ys → F2 (x :: xs) (y :: ys)

/-- The same rows, in any order and any column order. -/
def Bag (xs ys : List Row) : Prop := ∃ zs, xs.Perm zs ∧ F2 zs ys

theorem passB_eqv (p : Expr) {r r' : Row} (h : Eqv r r') : passB p r = passB p r' := by
  unfold passB passes
  rw [eval_congr p r r' (fun v _ => h v)]

theorem forall2_filter (P : Row → Bool) (hP : ∀ r r', Eqv r r' → P r = P r') :
    ∀ {zs ys : List Row}, F2 zs ys →
      F2 (zs.filter P) (ys.filter P)
  | _, _, F2.nil => F2.nil
  | _, _, F2.cons h t => by
    simp only [List.filter_cons, hP _ _ h]
    split
    · exact F2.cons h (forall2_filter P hP t)
    · exact forall2_filter P hP t

theorem bag_filter (P : Row → Bool) (hP : ∀ r r', Eqv r r' → P r = P r') {xs ys : List Row}
    (h : Bag xs ys) : Bag (xs.filter P) (ys.filter P) := by
  obtain ⟨zs, hp, hf⟩ := h
  exact ⟨zs.filter P, hp.filter P, forall2_filter P hP hf⟩

theorem bag_refl (xs : List Row) : Bag xs xs :=
  ⟨xs, List.Perm.refl _, by
    induction xs with
    | nil => exact F2.nil
    | cons x xs ih => exact F2.cons (fun _ => rfl) ih⟩

/-! ### Order of the loops of a product -/

theorem perm_flatMap_cons {α β : Type} (ys : List α) (a : α → β) (r : α → List β) :
    (ys.flatMap fun y => a y :: r y).Perm (ys.map a ++ ys.flatMap r) := by
  induction ys with
  | nil => exact List.Perm.refl _
  | cons y ys ih =>
    simp only [List.flatMap_cons, List.map_cons, List.cons_append]
    refine List.Perm.cons _ ?_
    refine (List.Perm.append_left _ ih).trans ?_
    exact List.perm_append_comm_assoc _ _ _

/-- A product's loops can be swapped: the same elements. -/
theorem perm_flatMap_swap {α β γ : Type} (xs : List α) (ys : List β) (f : α → β → γ) :
    (xs.flatMap fun x => ys.map (f x)).Perm (ys.flatMap fun y => xs.map (fun x => f x y)) := by
  induction xs with
  | nil => simp
  | cons x xs ih =>
    simp only [List.flatMap_cons, List.map_cons]
    refine ((List.Perm.append_left _ ih).trans ?_)
    exact (perm_flatMap_cons ys (f x) (fun y => xs.map (fun x => f x y))).symm

/-! ### Bags and pointwise `Eqv` -/

theorem f2_append {a b c d : List Row} (h1 : F2 a b) (h2 : F2 c d) : F2 (a ++ c) (b ++ d) := by
  induction h1 with
  | nil => exact h2
  | cons h _ ih => exact F2.cons h ih

theorem f2_map {α : Type} (l : List α) (f g : α → Row) (h : ∀ x ∈ l, Eqv (f x) (g x)) :
    F2 (l.map f) (l.map g) := by
  induction l with
  | nil => exact F2.nil
  | cons x l ih =>
    exact F2.cons (h x (List.mem_cons_self ..)) (ih fun y hy => h y (List.mem_cons_of_mem _ hy))

theorem f2_flatMap {α : Type} (l : List α) (f g : α → List Row) (h : ∀ x ∈ l, F2 (f x) (g x)) :
    F2 (l.flatMap f) (l.flatMap g) := by
  induction l with
  | nil => exact F2.nil
  | cons x l ih =>
    exact f2_append (h x (List.mem_cons_self ..)) (ih fun y hy => h y (List.mem_cons_of_mem _ hy))

theorem bag_append {a b c d : List Row} (h1 : Bag a b) (h2 : Bag c d) : Bag (a ++ c) (b ++ d) := by
  obtain ⟨z1, p1, f1⟩ := h1
  obtain ⟨z2, p2, f2⟩ := h2
  exact ⟨z1 ++ z2, p1.append p2, f2_append f1 f2⟩

theorem bag_flatMap {α : Type} (l : List α) (f g : α → List Row) (h : ∀ x ∈ l, Bag (f x) (g x)) :
    Bag (l.flatMap f) (l.flatMap g) := by
  induction l with
  | nil => exact bag_refl []
  | cons x l ih =>
    exact bag_append (h x (List.mem_cons_self ..)) (ih fun y hy => h y (List.mem_cons_of_mem _ hy))

theorem bag_trans_eq {a b c : List Row} (h : Bag a b) (e : b = c) : Bag a c := e ▸ h

theorem bag_of_perm_f2 {a b c : List Row} (hp : a.Perm b) (hf : F2 b c) : Bag a c := ⟨b, hp, hf⟩

/-! ### The n-ary product -/

/-- Rows of `CartesianProduct(c₁, …, cₙ)`: the first child's loop is the outermost. -/
def cpN : List (List Row) → List Row
  | [] => [[]]
  | xs :: rest => cp xs (cpN rest)

theorem cp_assoc (xs ys zs : List Row) : cp xs (cp ys zs) = cp (cp xs ys) zs := by
  simp only [cp, List.flatMap_assoc, List.flatMap_map, List.map_flatMap, List.map_map,
    List.append_assoc, Function.comp_def]

theorem cp_unit_left (ys : List Row) : cp [[]] ys = ys := by simp [cp]

theorem cp_unit_right (xs : List Row) : cp xs [[]] = xs := by simp [cp]

theorem cpN_append (a b : List (List Row)) : cpN (a ++ b) = cp (cpN a) (cpN b) := by
  induction a with
  | nil => simp [cpN, cp_unit_left]
  | cons x a ih => simp only [List.cons_append, cpN, ih, cp_assoc]

/-! ### The verdict of an `AND` of conjuncts -/

def valPass : Val → Bool
  | .bool b => b
  | _ => false

theorem passes_ok_cases (c : Expr) (r : Row) (b : Bool) (h : passes c r = .ok b) :
    (eval r c = .ok (.bool b)) ∨ (eval r c = .ok .null ∧ b = false) := by
  unfold passes at h
  split at h
  · rename_i b' hb; cases h; exact Or.inl hb
  · rename_i hb; cases h; exact Or.inr ⟨hb, rfl⟩
  · cases h
  · cases h

theorem andL_eval (r : Row) (cs : List Expr) (h : ∀ c ∈ cs, ∃ b, passes c r = .ok b) :
    ∃ v, eval r (andL cs) = .ok v ∧ (v = .null ∨ ∃ b, v = .bool b) ∧
      valPass v = cs.all (fun c => passB c r) := by
  induction cs with
  | nil => exact ⟨.bool true, rfl, Or.inr ⟨true, rfl⟩, rfl⟩
  | cons c cs ih =>
    obtain ⟨v, hv, hshape, hpass⟩ := ih (fun c' hc' => h c' (List.mem_cons_of_mem _ hc'))
    obtain ⟨b, hb⟩ := h c (List.mem_cons_self ..)
    have hpb : passB c r = b := by unfold passB; rw [hb]
    simp only [andL, eval, andStep, List.all_cons, hpb]
    rcases passes_ok_cases c r b hb with he | ⟨he, rfl⟩
    · rw [he]
      cases b
      · exact ⟨.bool false, rfl, Or.inr ⟨false, rfl⟩, rfl⟩
      · simp only [hv]
        exact ⟨v, rfl, hshape, by simpa using hpass⟩
    · rw [he]
      simp only [hv]
      rcases hshape with rfl | ⟨b', rfl⟩
      · exact ⟨.null, rfl, Or.inl rfl, by simp [valPass]⟩
      · cases b'
        · exact ⟨.bool false, rfl, Or.inr ⟨false, rfl⟩, by simpa [valPass] using hpass.symm ▸ rfl⟩
        · exact ⟨.null, rfl, Or.inl rfl, by simp [valPass]⟩

/-- **PROVEN**: when no conjunct raises an error on the row, the `AND` keeps the row exactly when
every conjunct keeps it (so in any order, and a conjunct can move to another `Filter`). -/
theorem passB_andL (r : Row) (cs : List Expr) (h : ∀ c ∈ cs, ∃ b, passes c r = .ok b) :
    passB (andL cs) r = cs.all (fun c => passB c r) := by
  obtain ⟨v, hv, hshape, hpass⟩ := andL_eval r cs h
  have : passB (andL cs) r = valPass v := by
    unfold passB passes
    rw [hv]
    rcases hshape with rfl | ⟨b, rfl⟩ <;> rfl
  rw [this]; exact hpass

end Falkor.Opt.Seek
