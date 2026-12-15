import FalkorAggOps.AggPlan
import FalkorAggOps.IncludePendingReads
/-
`implicit_keys`, `replace_with_slots`, `slot_read` (graph/src/runtime/ops/aggregate.rs, #3579).

In an aggregation item that mixes an aggregate with other terms (`n.x + count(n)`), each maximal
aggregate-free subtree that reads a variable is an implicit grouping key. `implicit_keys` finds them by a
depth-first walk, `replace_with_slots` copies the item with each key's subtree replaced by a read of its
slot, and `slot_read` builds that read. The slots take ids above every id the aggregation reads, so the
rewritten items read only the new slots (and, for a guarded key, the variables kept in `lazy_vars`),
which is what lets `next` evaluate them over its own scope (`SlotReuse.aggRowSpec_main`).

Model. An expression is an `IT`: a node kind (the part of `ExprIR` the walk looks at), the loop
variables it binds, its children. A `var v` node reads `v`. The explicit stack of `implicit_keys` is
its recursion (children pushed in reverse so they pop in order: a pre-order walk). A key is identified
by its path from the root, standing for orx_tree's `NodeIdx`. The walk through a CASE's arms list and a
map entry's key constant is `visitKids`.

Proven:
* `sound_visit`: every key is aggregate-free, reads a variable, and none of its free variables is
  bound by a loop in the item (`!read.any(loop_vars.contains)`), and its recorded reads are
  `free_variables`;
* `resid_visit`: every variable the walk neither puts under a key nor skips inside an aggregate call is
  loop-bound (completeness: no outer read escapes the keys);
* `lazyVars_mem`, `lazyVars_nodup`: `lazy_vars` holds every variable a guarded key reads, once;
* `assign_ids`, `slots_fresh`: the slot and `ok` ids, one above `max_variable_id`, are distinct and above every id the
  trees read or bind;
* `slotRead_*`, `repl_key_*`, `repl_reads`: the read built for a key, and the reads of the rewritten tree.
-/
namespace FalkorAggOps.ImplicitKeys
open FalkorAggOps.AggPlan
open FalkorAggOps.IncludePendingReads (sins foldl_sins foldl_sins_nodup)

inductive Kind where
  | var (v : Nat)
  | caseK (hasSubject : Bool)
  | and | or | xor | mapProj | map
  | quant (v : Nat) | listComp (v : Nat) | reduce (acc it : Nat)
  | strConst
  | aggCall
  | other
  deriving DecidableEq

inductive IT where
  | node (k : Kind) (binds : List Nat) (cs : List IT)

def Kind.read : Kind → Option Nat | .var v => some v | _ => none
def Kind.isAgg : Kind → Bool | .aggCall => true | _ => false
def Kind.isStrConst : Kind → Bool | .strConst => true | _ => false
/-- A CASE, AND, OR, XOR, map projection or loop body may skip a term. -/
def Kind.guard : Kind → Bool
  | .caseK _ | .and | .or | .xor | .mapProj | .quant _ | .listComp _ | .reduce _ _ => true
  | _ => false
def Kind.isMap : Kind → Bool | .map | .mapProj => true | _ => false
def Kind.arms : Kind → Option Nat | .caseK hs => some (if hs then 1 else 0) | _ => none

mutual
def toFT : IT → FT
  | .node k b cs => .node k.read b (toFTL cs)
def toFTL : List IT → List FT
  | [] => []
  | c :: cs => toFT c :: toFTL cs
end

mutual
/-- `subtree_has_aggregate`. -/
def hasA : IT → Bool
  | .node k _ cs => k.isAgg || hasAL cs
def hasAL : List IT → Bool
  | [] => false
  | c :: cs => hasA c || hasAL cs
end

-- Well-formed: a variable read is a leaf binding nothing.
mutual
def wf : IT → Bool
  | .node k b cs => (match k with | .var _ => cs.isEmpty && b.isEmpty | _ => true) && wfL cs
def wfL : List IT → Bool
  | [] => true
  | c :: cs => wf c && wfL cs
end

structure Found where
  path : List Nat
  guarded : Bool
  node : IT
  read : List Nat

mutual
/-- One pop of `implicit_keys`'s stack: the keys found below `n` (path `p`, `g` = guarded), and the
variables read at nodes the walk neither captured under a key nor skipped inside an aggregate call
(`resid`). `lv` = every loop variable of the item. -/
def visit (lv : List Nat) (p : List Nat) (g : Bool) : IT → List Found × List Nat
  | n@(.node k _ cs) =>
    let r := visitKids lv p (g || k.guard) k.isMap k.arms 0 cs
    let descend : List Found × List Nat := (r.1, k.read.toList ++ r.2)
    if hasA n then
      (if k.isAgg then ([], []) else descend)
    else
      let rd := freeVars (toFT n)
      if rd.isEmpty then ([], readsOf (toFT n))
      else if !(rd.any fun x => decide (x ∈ lv)) then ([⟨p, g, n, rd⟩], [])
      else descend
termination_by n => sizeOf n
/-- The pushed parts of a node's children: a CASE's arms list and a map entry's key constant are
walked through, so their children are the parts. -/
def visitKids (lv : List Nat) (p : List Nat) (g : Bool) (isMap : Bool) (arms : Option Nat) :
    Nat → List IT → List Found × List Nat
  | _, [] => ([], [])
  | i, c@(.node k _ ccs) :: cs =>
    let r1 : List Found × List Nat :=
      if some i = arms then visitList lv (p ++ [i]) g 0 ccs
      else if isMap && k.isStrConst && ccs.length == 1 then visitList lv (p ++ [i]) g 0 ccs
      else visit lv (p ++ [i]) g c
    let r2 := visitKids lv p g isMap arms (i + 1) cs
    (r1.1 ++ r2.1, r1.2 ++ r2.2)
termination_by _ l => sizeOf l
decreasing_by all_goals (simp_wf; try subst_vars; first | omega | (simp; omega) | (rename_i hh; injection hh with _ _ h3; subst h3; simp; omega) | skip)
def visitList (lv : List Nat) (p : List Nat) (g : Bool) : Nat → List IT → List Found × List Nat
  | _, [] => ([], [])
  | j, d :: ds =>
    let r1 := visit lv (p ++ [j]) g d
    let r2 := visitList lv p g (j + 1) ds
    (r1.1 ++ r2.1, r1.2 ++ r2.2)
termination_by _ l => sizeOf l
end


/-! ## Soundness: what a key is -/

/-- What `implicit_keys` guarantees of a key. -/
def Sound (lv : List Nat) (f : Found) : Prop :=
  hasA f.node = false ∧ f.read = freeVars (toFT f.node) ∧ f.read ≠ [] ∧ ∀ v ∈ f.read, v ∉ lv

mutual
-- RUST graph/src/runtime/ops/aggregate.rs `implicit_keys` [PROVEN] ImplicitKeys.sound_visit/sound_kids/sound_list (every key is aggregate-free, reads a variable, none loop-bound), resid_visit (no outer read escapes the keys), lazyVars_mem/_nodup, assign_ids, slots_fresh (fresh slot ids above max_variable_id)
theorem sound_visit (lv p g) : ∀ n : IT, ∀ f ∈ (visit lv p g n).1, Sound lv f
  | .node k b cs => by
    intro f hf
    rw [visit] at hf
    by_cases hA : hasA (.node k b cs) = true
    · rw [if_pos hA] at hf
      by_cases hk : k.isAgg = true
      · rw [if_pos hk] at hf; simp at hf
      · rw [if_neg hk] at hf
        exact sound_kids lv p _ _ _ 0 cs f hf
    · have hA' : hasA (.node k b cs) = false := by simpa using hA
      rw [if_neg hA] at hf
      by_cases he : (freeVars (toFT (.node k b cs))).isEmpty = true
      · rw [if_pos he] at hf; simp at hf
      · rw [if_neg he] at hf
        by_cases ho : (!((freeVars (toFT (.node k b cs))).any fun x => decide (x ∈ lv))) = true
        · rw [if_pos ho] at hf
          simp only [List.mem_singleton] at hf
          subst hf
          refine ⟨hA', rfl, fun h => he (by have h' : freeVars (toFT (.node k b cs)) = [] := h; simp [h']), fun v hv hl => ?_⟩
          have : ((freeVars (toFT (.node k b cs))).any fun x => decide (x ∈ lv)) = false := by simpa using ho
          have := List.any_eq_false.mp this v hv
          simp [hl] at this
        · rw [if_neg ho] at hf
          exact sound_kids lv p _ _ _ 0 cs f hf
  termination_by n => sizeOf n
  decreasing_by all_goals (simp_wf; omega)
theorem sound_kids (lv p g isMap arms) : ∀ (i : Nat) (cs : List IT), ∀ f ∈ (visitKids lv p g isMap arms i cs).1, Sound lv f
  | _, [] => by intro f hf; simp [visitKids] at hf
  | i, c@(.node k b ccs) :: cs => by
    intro f hf
    rw [visitKids] at hf
    simp only [List.mem_append] at hf
    rcases hf with hf | hf
    · by_cases h1 : some i = arms
      · simp only [h1, ite_true] at hf
        exact sound_list lv _ g 0 ccs f hf
      · simp only [h1, ite_false] at hf
        by_cases h2 : (isMap && k.isStrConst && ccs.length == 1) = true
        · simp only [h2, ite_true] at hf
          exact sound_list lv _ g 0 ccs f hf
        · simp only [h2, ite_false, Bool.false_eq_true] at hf
          exact sound_visit lv _ g _ f hf
    · exact sound_kids lv p g isMap arms (i + 1) cs f hf
  termination_by _ cs => sizeOf cs
  decreasing_by all_goals (simp_wf; try subst_vars; first | omega | (simp; omega) | skip)
theorem sound_list (lv p g) : ∀ (j : Nat) (ds : List IT), ∀ f ∈ (visitList lv p g j ds).1, Sound lv f
  | _, [] => by intro f hf; simp [visitList] at hf
  | j, d :: ds => by
    intro f hf
    rw [visitList] at hf
    simp only [List.mem_append] at hf
    rcases hf with hf | hf
    · exact sound_visit lv _ g d f hf
    · exact sound_list lv p g (j + 1) ds f hf
  termination_by _ ds => sizeOf ds
  decreasing_by all_goals (simp_wf; omega)
end


/-! ## Completeness: no outer read escapes the keys -/

theorem boundOf_node (k : Kind) (b : List Nat) (cs : List IT) :
    boundOf (toFT (.node k b cs)) = b ++ boundOfL (toFTL cs) := rfl
theorem boundOfL_cons (c : IT) (cs : List IT) :
    boundOfL (toFTL (c :: cs)) = boundOf (toFT c) ++ boundOfL (toFTL cs) := rfl
theorem readsOf_node (k : Kind) (b : List Nat) (cs : List IT) :
    readsOf (toFT (.node k b cs)) = k.read.toList ++ readsOfL (toFTL cs) := rfl

theorem read_of_hasA (k : Kind) (b : List Nat) (cs : List IT) (hw : wf (.node k b cs) = true)
    (hA : hasA (.node k b cs) = true) : k.read = none := by
  cases k <;> simp_all [wf, hasA, Kind.read, Kind.isAgg, hasAL]

/-- A leaf read of a variable that overlaps `lv` is itself in `lv`. -/
theorem read_in_lv (lv : List Nat) (k : Kind) (b : List Nat) (cs : List IT) (w : Nat)
    (hw : wf (.node k b cs) = true) (hr : k.read = some w)
    (ho : ((freeVars (toFT (.node k b cs))).any fun x => decide (x ∈ lv)) = true) : w ∈ lv := by
  cases k <;> simp [Kind.read] at hr
  rename_i v
  subst hr
  simp [wf] at hw
  obtain ⟨⟨hcs, hb⟩, _⟩ := hw
  subst hcs; subst hb
  obtain ⟨x, hx, hxl⟩ := List.any_eq_true.mp ho
  have := (freeVars_mem _ x).1 hx
  simp [readsOf_node, Kind.read, toFTL, readsOfL] at this
  simp at hxl
  rw [← this.1]; exact hxl

mutual
theorem resid_visit (lv p g) : ∀ n : IT, wf n = true → (∀ x ∈ boundOf (toFT n), x ∈ lv) →
    ∀ v ∈ (visit lv p g n).2, v ∈ lv
  | .node k b cs => by
    intro hw hb v hv
    have hwL : wfL cs = true := by simp [wf] at hw; exact hw.2
    have hbL : ∀ x ∈ boundOfL (toFTL cs), x ∈ lv := fun x hx => hb x (by rw [boundOf_node]; simp [hx])
    rw [visit] at hv
    by_cases hA : hasA (.node k b cs) = true
    · rw [if_pos hA] at hv
      by_cases hk : k.isAgg = true
      · rw [if_pos hk] at hv; simp at hv
      · rw [if_neg hk] at hv
        simp only [read_of_hasA k b cs hw hA, Option.toList_none, List.nil_append] at hv
        exact resid_kids lv p _ _ _ 0 cs hwL hbL v hv
    · rw [if_neg hA] at hv
      by_cases he : (freeVars (toFT (.node k b cs))).isEmpty = true
      · rw [if_pos he] at hv
        have hnil : freeVars (toFT (.node k b cs)) = [] := by simpa using he
        exact hb v ((freeVars_nil_iff _).1 hnil v hv)
      · rw [if_neg he] at hv
        by_cases ho : (!((freeVars (toFT (.node k b cs))).any fun x => decide (x ∈ lv))) = true
        · rw [if_pos ho] at hv; simp at hv
        · rw [if_neg ho] at hv
          have ho' : ((freeVars (toFT (.node k b cs))).any fun x => decide (x ∈ lv)) = true := by simpa using ho
          simp only [List.mem_append] at hv
          rcases hv with hv | hv
          · cases hr : k.read with
            | none => simp [hr] at hv
            | some w =>
              simp [hr] at hv; subst hv
              exact read_in_lv lv k b cs _ hw hr ho'
          · exact resid_kids lv p _ _ _ 0 cs hwL hbL v hv
  termination_by n => sizeOf n
  decreasing_by all_goals (simp_wf; omega)
theorem resid_kids (lv p g isMap arms) : ∀ (i : Nat) (cs : List IT), wfL cs = true →
    (∀ x ∈ boundOfL (toFTL cs), x ∈ lv) → ∀ v ∈ (visitKids lv p g isMap arms i cs).2, v ∈ lv
  | _, [] => by intro _ _ v hv; simp [visitKids] at hv
  | i, c@(.node k b ccs) :: cs => by
    intro hw hb v hv
    rw [visitKids] at hv
    simp only [List.mem_append] at hv
    have hwc : wf (.node k b ccs) = true := by simp [wfL] at hw; exact hw.1
    have hwcs : wfL cs = true := by simp [wfL] at hw; exact hw.2
    have hbc : ∀ x ∈ boundOf (toFT (.node k b ccs)), x ∈ lv := fun x hx => hb x (by rw [boundOfL_cons]; simp [hx])
    have hbcs : ∀ x ∈ boundOfL (toFTL cs), x ∈ lv := fun x hx => hb x (by rw [boundOfL_cons]; simp [hx])
    have hwcc : wfL ccs = true := by simp [wf] at hwc; exact hwc.2
    have hbcc : ∀ x ∈ boundOfL (toFTL ccs), x ∈ lv := fun x hx => hbc x (by rw [boundOf_node]; simp [hx])
    rcases hv with hv | hv
    · by_cases h1 : some i = arms
      · simp only [h1, ite_true] at hv
        exact resid_list lv _ g 0 ccs hwcc hbcc v hv
      · simp only [h1, ite_false] at hv
        by_cases h2 : (isMap && k.isStrConst && ccs.length == 1) = true
        · simp only [h2, ite_true] at hv
          exact resid_list lv _ g 0 ccs hwcc hbcc v hv
        · simp only [h2, ite_false, Bool.false_eq_true] at hv
          exact resid_visit lv _ g _ hwc hbc v hv
    · exact resid_kids lv p g isMap arms (i + 1) cs hwcs hbcs v hv
  termination_by _ cs => sizeOf cs
  decreasing_by all_goals (simp_wf; try subst_vars; first | omega | (simp; omega) | skip)
theorem resid_list (lv p g) : ∀ (j : Nat) (ds : List IT), wfL ds = true →
    (∀ x ∈ boundOfL (toFTL ds), x ∈ lv) → ∀ v ∈ (visitList lv p g j ds).2, v ∈ lv
  | _, [] => by intro _ _ v hv; simp [visitList] at hv
  | j, d :: ds => by
    intro hw hb v hv
    rw [visitList] at hv
    simp only [List.mem_append] at hv
    have hwd : wf d = true := by simp [wfL] at hw; exact hw.1
    have hwds : wfL ds = true := by simp [wfL] at hw; exact hw.2
    rcases hv with hv | hv
    · exact resid_visit lv _ g d hwd (fun x hx => hb x (by rw [boundOfL_cons]; simp [hx])) v hv
    · exact resid_list lv p g (j + 1) ds hwds (fun x hx => hb x (by rw [boundOfL_cons]; simp [hx])) v hv
  termination_by _ ds => sizeOf ds
  decreasing_by all_goals (simp_wf; omega)
end


/-! ## `lazy_vars` -/

/-- `lazy_vars` (implicit_keys): the variables the guarded keys read, appended in discovery order,
without repeats. -/
def lazyVars (fs : List Found) : List Nat :=
  fs.foldl (fun acc f => if f.guarded then f.read.foldl sins acc else acc) []

theorem lazyVars_mem_aux (fs : List Found) (acc : List Nat) (v : Nat) :
    v ∈ fs.foldl (fun acc f => if f.guarded then f.read.foldl sins acc else acc) acc ↔
      v ∈ acc ∨ ∃ f ∈ fs, f.guarded = true ∧ v ∈ f.read := by
  induction fs generalizing acc with
  | nil => simp
  | cons f fs ih =>
    rw [List.foldl_cons, ih]
    by_cases hg : f.guarded = true
    · simp only [hg, ite_true, foldl_sins, List.mem_cons]
      constructor
      · rintro ((h | h) | ⟨f', hf', h⟩)
        · exact Or.inl h
        · exact Or.inr ⟨f, Or.inl rfl, hg, h⟩
        · exact Or.inr ⟨f', Or.inr hf', h⟩
      · rintro (h | ⟨f', hf' | hf', h⟩)
        · exact Or.inl (Or.inl h)
        · exact Or.inl (Or.inr (hf' ▸ h.2))
        · exact Or.inr ⟨f', hf', h⟩
    · simp only [hg, Bool.false_eq_true, ite_false, List.mem_cons]
      constructor
      · rintro (h | ⟨f', hf', h⟩)
        · exact Or.inl h
        · exact Or.inr ⟨f', Or.inr hf', h⟩
      · rintro (h | ⟨f', hf' | hf', h⟩)
        · exact Or.inl h
        · exact absurd (hf' ▸ h.1) hg
        · exact Or.inr ⟨f', hf', h⟩

/-- **`lazy_vars` is complete and duplicate-free**: it holds exactly the variables a guarded key reads
(each group keeps their values from its first row, so a guarded key that failed at grouping can be evaluated
again when the group is finalized), once each. -/
theorem lazyVars_mem (fs : List Found) (v : Nat) :
    v ∈ lazyVars fs ↔ ∃ f ∈ fs, f.guarded = true ∧ v ∈ f.read := by
  unfold lazyVars; rw [lazyVars_mem_aux]; simp

theorem lazyVars_nodup (fs : List Found) : (lazyVars fs).Nodup := by
  have : ∀ (fs : List Found) (acc : List Nat), acc.Nodup →
      (fs.foldl (fun acc f => if f.guarded then f.read.foldl sins acc else acc) acc).Nodup := by
    intro fs
    induction fs with
    | nil => intro acc h; exact h
    | cons f fs ih =>
      intro acc h
      rw [List.foldl_cons]
      apply ih
      by_cases hg : f.guarded = true
      · simp only [hg, ite_true]; exact foldl_sins_nodup _ _ h
      · simpa [hg] using h
  exact this fs [] List.nodup_nil

/-! ## Fresh slot ids -/

/-- The `fresh` closure: a key's `slot` is the next id, its `ok` (a guarded key's) the one after. -/
def assign : Nat → List Found → List (Nat × Option Nat)
  | _, [] => []
  | n, f :: fs =>
    if f.guarded then (n, some (n + 1)) :: assign (n + 2) fs else (n, none) :: assign (n + 1) fs

def slotIds (a : List (Nat × Option Nat)) : List Nat := a.flatMap fun e => e.1 :: e.2.toList

theorem slotIds_g (n : Nat) (f : Found) (fs : List Found) (hg : f.guarded = true) :
    slotIds (assign n (f :: fs)) = n :: (n + 1) :: slotIds (assign (n + 2) fs) := by
  simp [assign, hg, slotIds]
theorem slotIds_ng (n : Nat) (f : Found) (fs : List Found) (hg : f.guarded = false) :
    slotIds (assign n (f :: fs)) = n :: slotIds (assign (n + 1) fs) := by
  simp [assign, hg, slotIds]

theorem assign_ids (fs : List Found) : ∀ (n : Nat),
    (∀ x ∈ slotIds (assign n fs), n ≤ x) ∧ (slotIds (assign n fs)).Nodup := by
  induction fs with
  | nil => intro n; simp [assign, slotIds]
  | cons f fs ih =>
    intro n
    cases hg : f.guarded with
    | true =>
      obtain ⟨h1, h2⟩ := ih (n + 2)
      rw [slotIds_g n f fs hg]
      refine ⟨?_, ?_⟩
      · intro x hx
        simp only [List.mem_cons] at hx
        rcases hx with rfl | rfl | hx
        · exact Nat.le_refl _
        · omega
        · have := h1 x hx; omega
      · simp only [List.nodup_cons, List.mem_cons, not_or]
        exact ⟨⟨by omega, fun hx => by have := h1 _ hx; omega⟩, fun hx => by have := h1 _ hx; omega, h2⟩
    | false =>
      obtain ⟨h1, h2⟩ := ih (n + 1)
      rw [slotIds_ng n f fs hg]
      refine ⟨?_, ?_⟩
      · intro x hx
        simp only [List.mem_cons] at hx
        rcases hx with rfl | hx
        · exact Nat.le_refl _
        · have := h1 x hx; omega
      · simp only [List.nodup_cons]
        exact ⟨fun hx => by have := h1 _ hx; omega, h2⟩

-- An expression tree for `max_variable_id`'s view of an `IT`.
mutual
def toVT : IT → VT
  | .node k b cs => .node (k.read.toList ++ b) (toVTL cs)
def toVTL : List IT → List VT
  | [] => []
  | c :: cs => toVT c :: toVTL cs
end

/-- **The slot ids are fresh** (#3579): with the first slot one above `max_variable_id` of every key and
aggregation tree, the slot and `ok` ids of all the keys are distinct and above every id any of those trees
reads or binds, so a slot is never read as a variable of the old scope. -/
theorem slots_fresh (ts : List IT) (fs : List Found) :
    let n0 := (ts.map fun t => maxVarId (toVT t)).foldl max 0 + 1
    (slotIds (assign n0 fs)).Nodup ∧
    ∀ y ∈ slotIds (assign n0 fs), ∀ t ∈ ts, ∀ x ∈ allIds (toVT t), x < y := by
  intro n0
  obtain ⟨h1, h2⟩ := assign_ids fs n0
  refine ⟨h2, fun y hy t ht x hx => ?_⟩
  have := slot_fresh (ts.map toVT) 0 (toVT t) (List.mem_map_of_mem ht) x hx
  have h3 := h1 y hy
  simp only [List.map_map, Function.comp_def] at this
  omega

/-! ## `slot_read` and `replace_with_slots` -/

/-- `slot_read`: a key's slot, or for a guarded key `CASE WHEN ok THEN slot ELSE <subtree> END`
(a searched CASE: its arms list `[ok, slot]` then the ELSE). -/
def slotRead (slot : Nat) (ok : Option Nat) (sub : IT) : IT :=
  match ok with
  | none => .node (.var slot) [] []
  | some o => .node (.caseK false) [] [.node .other [] [.node (.var o) [] [], .node (.var slot) [] []], sub]

-- RUST graph/src/runtime/ops/aggregate.rs `slot_read` [PROVEN] ImplicitKeys.slotRead_unguarded, slotRead_guarded (CASE WHEN ok THEN slot ELSE sub END), slotRead_reads, slotRead_noAgg
theorem slotRead_unguarded (slot : Nat) (sub : IT) : slotRead slot none sub = .node (.var slot) [] [] := rfl

theorem slotRead_guarded (slot o : Nat) (sub : IT) :
    slotRead slot (some o) sub =
      .node (.caseK false) [] [.node .other [] [.node (.var o) [] [], .node (.var slot) [] []], sub] := rfl

/-- What a key's replacement reads: its slot (and `ok` and the original subtree when guarded). -/
theorem slotRead_reads (slot : Nat) (ok : Option Nat) (sub : IT) :
    readsOf (toFT (slotRead slot ok sub)) =
      (match ok with | none => [slot] | some o => [o, slot] ++ readsOf (toFT sub)) := by
  cases ok <;> simp [slotRead, toFT, toFTL, readsOf, readsOfL, Kind.read]

/-- An unguarded replacement is a leaf; a guarded one is a searched CASE whose ELSE is the subtree, so
the subtree's own reads (`lazy_vars`) stay evaluable. -/
theorem slotRead_noAgg (slot : Nat) (ok : Option Nat) (sub : IT) (h : hasA sub = false) :
    hasA (slotRead slot ok sub) = false := by
  cases ok <;> simp [slotRead, hasA, hasAL, Kind.isAgg, h]

mutual
/-- `replace_with_slots` on the node at path `p`: a key's node (`so p = some (slot, ok)`) becomes its
`slot_read`; any other node is copied with its children treated the same way (the nodes inside a key
have no copied parent, so they are left out). -/
def repl (so : List Nat → Option (Nat × Option Nat)) (p : List Nat) : IT → IT
  | n@(.node k b cs) =>
    match so p with
    | some (s, o) => slotRead s o n
    | none => .node k b (replL so p 0 cs)
def replL (so : List Nat → Option (Nat × Option Nat)) (p : List Nat) : Nat → List IT → List IT
  | _, [] => []
  | i, c :: cs => repl so (p ++ [i]) c :: replL so p (i + 1) cs
end

/-- `replace_with_slots`: the root holds an aggregate, so it is never a key. -/
def replaceWithSlots (so : List Nat → Option (Nat × Option Nat)) : IT → IT
  | .node k b cs => .node k b (replL so [] 0 cs)

-- RUST graph/src/runtime/ops/aggregate.rs `replace_with_slots` [PROVEN] ImplicitKeys.repl_key_unguarded, repl_key_guarded, repl_reads (the rewritten item reads only what the original read plus slot/ok ids; a key becomes its slot_read); path of a node stands for orx_tree NodeIdx
/-- A key replaced by an unguarded slot reads nothing but the slot: the subtree's reads are gone. -/
theorem repl_key_unguarded (so : List Nat → Option (Nat × Option Nat)) (p : List Nat) (n : IT) (s : Nat)
    (h : so p = some (s, none)) : readsOf (toFT (repl so p n)) = [s] := by
  cases n with
  | node k b cs => simp [repl, h, slotRead, toFT, toFTL, readsOf, readsOfL, Kind.read]

/-- A key's replacement that is guarded reads `ok`, the slot, then the subtree. -/
theorem repl_key_guarded (so : List Nat → Option (Nat × Option Nat)) (p : List Nat) (n : IT) (s o : Nat)
    (h : so p = some (s, some o)) : readsOf (toFT (repl so p n)) = [o, s] ++ readsOf (toFT n) := by
  cases n with
  | node k b cs =>
    simp only [repl, h]
    rw [slotRead_reads]

mutual
/-- **The rewritten tree reads only what the original read, plus the slot and `ok` ids**: no new
old-scope variable appears. -/
theorem repl_reads (so : List Nat → Option (Nat × Option Nat)) (p : List Nat) :
    ∀ n : IT, ∀ v ∈ readsOf (toFT (repl so p n)),
      v ∈ readsOf (toFT n) ∨ ∃ q s o, so q = some (s, o) ∧ (v = s ∨ o = some v)
  | .node k b cs => by
    intro v hv
    rw [repl] at hv
    cases hs : so p with
    | some e =>
      obtain ⟨s0, o⟩ := e
      rw [hs] at hv
      simp only at hv
      rw [slotRead_reads] at hv
      cases o with
      | none =>
        simp only [List.mem_cons, List.not_mem_nil, or_false] at hv
        exact Or.inr ⟨p, s0, none, hs, Or.inl hv⟩
      | some o' =>
        simp only [List.mem_append, List.mem_cons, List.not_mem_nil, or_false] at hv
        rcases hv with (h | h) | hv
        · exact Or.inr ⟨p, s0, some o', hs, Or.inr (by rw [h])⟩
        · exact Or.inr ⟨p, s0, some o', hs, Or.inl h⟩
        · exact Or.inl hv
    | none =>
      rw [hs] at hv
      rw [readsOf_node] at hv ⊢
      simp only [List.mem_append] at hv ⊢
      rcases hv with hv | hv
      · exact Or.inl (Or.inl hv)
      · rcases repl_reads_list so p 0 cs v hv with h | h
        · exact Or.inl (Or.inr h)
        · exact Or.inr h
  termination_by n => sizeOf n
  decreasing_by all_goals (simp_wf; omega)
theorem repl_reads_list (so : List Nat → Option (Nat × Option Nat)) (p : List Nat) :
    ∀ (i : Nat) (cs : List IT), ∀ v ∈ readsOfL (toFTL (replL so p i cs)),
      v ∈ readsOfL (toFTL cs) ∨ ∃ q s o, so q = some (s, o) ∧ (v = s ∨ o = some v)
  | _, [] => by intro v hv; simp [replL, toFTL, readsOfL] at hv
  | i, c :: cs => by
    intro v hv
    rw [replL] at hv
    simp only [toFTL, readsOfL, List.mem_append] at hv ⊢
    rcases hv with hv | hv
    · rcases repl_reads so (p ++ [i]) c v hv with h | h
      · exact Or.inl (Or.inl h)
      · exact Or.inr h
    · rcases repl_reads_list so p (i + 1) cs v hv with h | h
      · exact Or.inl (Or.inr h)
      · exact Or.inr h
  termination_by _ cs => sizeOf cs
  decreasing_by all_goals (simp_wf; omega)
end

end FalkorAggOps.ImplicitKeys
