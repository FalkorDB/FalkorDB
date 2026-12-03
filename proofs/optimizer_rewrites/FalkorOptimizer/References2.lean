/-
# Where the oracle is asked: the tree walks of the four passes

Theorems: `anyRead_iff`, `readOutside_iff` (the PR's walk is exactly "some operator outside the
subtree reads v"), `anyRead_plug` (whole plan = subtree ∪ outside), `wholeRead_covers` (the
fusion check sees every reader anywhere, hence `fuse_unread_sound` with `refsNew_complete`),
`ancestors_le_outside`, `mem_unreadByAncestors` (#3468 `unread_by_ancestors`); still open: `main_misses_call_sibling` (#2896's sibling case: the three
`reduce_*` passes still walk ancestors only — live `MATCH (a)-[r]->(b) CALL { WITH r RETURN r.w AS w }
RETURN w` → Rust 1 row, C 3).
-/
import FalkorOptimizer.References

namespace Falkor.Opt.Refs

open Falkor.Opt

inductive Plan where
  | node (ir : IR) (children : List Plan)

def Plan.anyRead (v : Var) (refs : IR → Var → Bool) : Plan → Bool
  | .node ir cs => refs ir v || (cs.attach.map fun ⟨c, _⟩ => c.anyRead v refs).any id

/-- One level of the zipper: the parent operator and its *other* children. -/
structure Frame where
  parent : IR
  others : List Plan

abbrev Ctx := List Frame   -- innermost first

/-- Rebuild the whole plan from a subtree and its context. -/
def plug : Ctx → Plan → Plan
  | [], t => t
  | f :: ctx, t => plug ctx (.node f.parent (t :: f.others))

/-- reduce_expand_into / reduce_bound_edge / reduce_var_len_path:
`while let Some(parent) = … { if ir_references_variable(parent) … }`. -/
def ancestorsRead (refs : IR → Var → Bool) (ctx : Ctx) (v : Var) : Bool :=
  ctx.any (fun f => refs f.parent v)

/-- PR #2918 `variable_read_outside`: parent, then every sibling subtree. -/
def readOutside (refs : IR → Var → Bool) (ctx : Ctx) (v : Var) : Bool :=
  ctx.any (fun f => refs f.parent v || f.others.any (fun s => s.anyRead v refs))

/-- `intermediate_unreferenced` since #2390: `!plan.root().indices::<Bfs>().any(|idx|
ir_references_variable(..))` — every operator of the plan. -/
def wholeRead (refs : IR → Var → Bool) (plan : Plan) (v : Var) : Bool := plan.anyRead v refs

/-- Operators of a plan (spec side). -/
def Plan.ops : Plan → List IR
  | .node ir cs => ir :: (cs.attach.flatMap fun ⟨c, _⟩ => c.ops)

def outsideOps (ctx : Ctx) : List IR :=
  ctx.flatMap (fun f => f.parent :: f.others.flatMap Plan.ops)

theorem anyRead_iff (refs : IR → Var → Bool) (v : Var) (p : Plan) :
    p.anyRead v refs = true ↔ ∃ ir ∈ p.ops, refs ir v = true := by
  induction p using Plan.rec (motive_2 := fun cs => ∀ c ∈ cs,
      c.anyRead v refs = true ↔ ∃ ir ∈ c.ops, refs ir v = true) with
  | node ir cs ih =>
    simp only [Plan.anyRead, Plan.ops, Bool.or_eq_true, List.any_eq_true, List.mem_map,
      List.mem_attach, true_and, Subtype.exists, id_eq, List.mem_cons, List.mem_flatMap]
    constructor
    · rintro (h | ⟨b, ⟨c, hc, rfl⟩, hb⟩)
      · exact ⟨ir, Or.inl rfl, h⟩
      · obtain ⟨ir', h1, h2⟩ := (ih c hc).1 hb
        exact ⟨ir', Or.inr ⟨c, hc, h1⟩, h2⟩
    · rintro ⟨ir', h | ⟨c, hc, h1⟩, h2⟩
      · subst h; exact Or.inl h2
      · exact Or.inr ⟨_, ⟨c, hc, rfl⟩, (ih c hc).2 ⟨ir', h1, h2⟩⟩
  | nil => rename_i h; cases h
  | cons c cs ihc ihcs =>
    rename_i c' hc'
    rcases List.mem_cons.1 hc' with rfl | h
    · exact ihc
    · exact ihcs c' h

/-- **`variable_read_outside` is exactly the specification** "some operator
outside the traverse's subtree reads `v`", relative to the per-node oracle. -/
theorem readOutside_iff (refs : IR → Var → Bool) (ctx : Ctx) (v : Var) :
    readOutside refs ctx v = true ↔ ∃ ir ∈ outsideOps ctx, refs ir v = true := by
  simp only [readOutside, outsideOps, List.any_eq_true, Bool.or_eq_true, List.mem_flatMap,
    List.mem_cons]
  constructor
  · rintro ⟨f, hf, h | ⟨s, hs, hr⟩⟩
    · exact ⟨f.parent, ⟨f, hf, Or.inl rfl⟩, h⟩
    · obtain ⟨ir, h1, h2⟩ := (anyRead_iff refs v s).1 hr
      exact ⟨ir, ⟨f, hf, Or.inr ⟨s, hs, h1⟩⟩, h2⟩
  · rintro ⟨ir, ⟨f, hf, rfl | ⟨s, hs, h1⟩⟩, h2⟩
    · exact ⟨f, hf, Or.inl h2⟩
    · exact ⟨f, hf, Or.inr ⟨s, hs, (anyRead_iff refs v s).2 ⟨ir, h1, h2⟩⟩⟩

/-- **The whole plan is the subtree plus everything outside it.** -/
theorem anyRead_plug (refs : IR → Var → Bool) (v : Var) (ctx : Ctx) (t : Plan) :
    (plug ctx t).anyRead v refs = (t.anyRead v refs || readOutside refs ctx v) := by
  induction ctx generalizing t with
  | nil => simp [plug, readOutside]
  | cons f ctx ih =>
    rw [plug, ih]
    have : (Plan.node f.parent (t :: f.others)).anyRead v refs =
        (refs f.parent v || t.anyRead v refs || f.others.any (fun s => s.anyRead v refs)) := by
      simp only [Plan.anyRead]
      cases h1 : refs f.parent v <;> simp [List.attach_cons]
    rw [this]
    simp only [readOutside, List.any_cons]
    cases refs f.parent v <;> cases t.anyRead v refs <;>
      cases f.others.any (fun s => s.anyRead v refs) <;> simp

/-- With the complete oracle, PR #2918 keeps the flag whenever the spec says the
variable is read anywhere outside the traverse's subtree. -/
theorem pr_keeps_flag_when_read (ctx : Ctx) (v : Var)
    (h : ∃ ir ∈ outsideOps ctx, v ∈ reads ir) : readOutside refsPR ctx v = true :=
  (readOutside_iff refsPR ctx v).2 (by
    obtain ⟨ir, h1, h2⟩ := h; exact ⟨ir, h1, refsPR_complete ir v h2⟩)

/-- Ancestor-only walk implies the full walk (it is weaker). -/
theorem ancestors_le_outside (refs : IR → Var → Bool) (ctx : Ctx) (v : Var)
    (h : ancestorsRead refs ctx v = true) : readOutside refs ctx v = true := by
  simp only [ancestorsRead, readOutside, List.any_eq_true, Bool.or_eq_true] at *
  obtain ⟨f, hf, h⟩ := h; exact ⟨f, hf, Or.inl h⟩

/-- **`fuse_anonymous_traverse` since #2390**: the whole-plan check sees every reader outside
the traversal *and* inside it — strictly more than PR #2918's walk. -/
theorem wholeRead_covers (refs : IR → Var → Bool) (ctx : Ctx) (t : Plan) (v : Var)
    (h : readOutside refs ctx v = true ∨ t.anyRead v refs = true) :
    wholeRead refs (plug ctx t) v = true := by
  rw [wholeRead, anyRead_plug]; rcases h with h | h <;> simp [h]

/-- …so when it fuses (the intermediate is unreferenced), no operator of the plan that obeys
the planner's invariant reads the intermediate at all. -/
theorem fuse_unread_sound (plan : Plan) (v : Var) (hu : wholeRead refsNew plan v = false)
    (hinv : ∀ ir ∈ plan.ops, PlanInv ir) : ∀ ir ∈ plan.ops, v ∉ reads ir := by
  intro ir hir hv
  have := (anyRead_iff refsNew v plan).2 ⟨ir, hir, refsNew_complete ir v (hinv ir hir) hv⟩
  simp_all [wholeRead]

/-- `MATCH (a)-[r]->(b) CALL { WITH r RETURN r.w AS w } RETURN w`: the reader is the CALL
body's projection, in Apply's right child — a *sibling* of the traverse. -/
def wV : Var := ⟨7, 0⟩
def callCtx : Ctx := [⟨.apply, [.node (.project [(wV, [r])] []) [.node .argument []]]⟩, ⟨.commit, []⟩]

/-- **#2896, sibling case — still present on 8743953a8.** The per-operator oracle is now
complete, but `reduce_expand_into` / `reduce_bound_edge` / `reduce_var_len_path` still walk
ancestors only, so the reader in the sibling subtree is missed and `r` collapses (live: Rust
`w = 1` only, C 1, 2, 3; pattern comprehension `[(a)-->(b) | r.w]` likewise). -/
theorem main_misses_call_sibling :
    ancestorsRead refsNew callCtx r = false ∧ readOutside refsNew callCtx r = true := by
  refine ⟨rfl, (readOutside_iff refsNew callCtx r).2 ⟨.project [(wV, [r])] [], ?_, ?_⟩⟩
  · simp [outsideOps, callCtx, Plan.ops]
  · decide

/-! ## `reduce_expand_into` since #3054: which edges collapse, and their sibling flag -/

/-- The flag a collapsed edge gets in its siblings' lists (`COLLAPSED_SIBLING` /
`COLLAPSED_SIBLING_ANY_TYPE`, `runtime/ops/mod.rs`). -/
inductive SibFlag where
  | single
  | anyType
deriving DecidableEq

/-- The type guard of `reduce_expand_into`: `none` = the edge is never collapsed (the
`alias_of` closure returns `None` for `types.len() > 1 && sibling_edges.len() > 2`),
`some f` = it may collapse, flagged `f` by `match relationship.types.len()` (`none`:
unflagged, a multi-type hop among at most two siblings). -/
def collapseFlag (ntypes nsibs : Nat) : Option (Option SibFlag) :=
  match ntypes with
  | 0 => some (some .anyType)
  | 1 => some (some .single)
  | _ => if nsibs > 2 then none else some none

/-- `reduce_expand_into`: the edge `v` (with `ntypes` types and `nsibs` sibling entries)
is collapsed iff the type guard lets it through and no ancestor reads it. -/
def collapses (refs : IR → Var → Bool) (ctx : Ctx) (v : Var) (ntypes nsibs : Nat) : Bool :=
  (collapseFlag ntypes nsibs).isSome && !ancestorsRead refs ctx v

/-- **PROVEN**: #3054 only removes collapses: an edge is still collapsed only when the
ancestor walk finds no reader, so every theorem about `ancestorsRead` carries over. -/
theorem collapses_imp_unread (refs : IR → Var → Bool) (ctx : Ctx) (v : Var) (nt ns : Nat)
    (h : collapses refs ctx v nt ns = true) : ancestorsRead refs ctx v = false := by
  simp only [collapses, Bool.and_eq_true, Bool.not_eq_true'] at h; exact h.2

/-- **PROVEN**: an untyped or single-type edge collapses exactly as before #3054. -/
theorem collapses_le_one_type (refs : IR → Var → Bool) (ctx : Ctx) (v : Var) (nt ns : Nat)
    (hn : nt ≤ 1) : collapses refs ctx v nt ns = !ancestorsRead refs ctx v := by
  rcases Nat.le_one_iff_eq_zero_or_eq_one.1 hn with rfl | rfl <;> simp [collapses, collapseFlag]

/-- **PROVEN**: a hop over several types among three or more siblings is never collapsed
(its types cannot be told apart at run time). -/
theorem multi_type_many_siblings_emits (refs : IR → Var → Bool) (ctx : Ctx) (v : Var)
    (nt ns : Nat) (hn : 2 ≤ nt) (hs : 2 < ns) : collapses refs ctx v nt ns = false := by
  obtain ⟨k, rfl⟩ : ∃ k, nt = k + 2 := ⟨nt - 2, by omega⟩
  simp [collapses, collapseFlag, hs]

/-- The untyped `r` of `main_misses_call_sibling` still collapses after #3054 (bug 7 open). -/
theorem main_misses_call_sibling_collapses : collapses refsNew callCtx r 0 0 = true := by
  rw [collapses_le_one_type _ _ _ _ _ (by decide), main_misses_call_sibling.1]; rfl

/-- `starts_plan`: is the child at position `pos` of `parent` the root of a plan of its own? -/
def startsPlan : IR → Nat → Bool
  | .union, _ | .nestedPlans, _ => true
  | .apply, pos | .semiApply, pos | .antiSemiApply, pos | .orApplyMultiplexer, pos => decide (0 < pos)
  | _, _ => false

/-- **PROVEN**: a plan starts below a `Union` or `NestedPlans`, and below every child of an
apply but the first (the one feeding it). -/
theorem startsPlan_spec (ir : IR) (pos : Nat) :
    startsPlan ir pos = true ↔
      (ir = .union ∨ ir = .nestedPlans) ∨
      ((ir = .apply ∨ ir = .semiApply ∨ ir = .antiSemiApply ∨ ir = .orApplyMultiplexer) ∧
        0 < pos) := by
  cases ir <;> simp [startsPlan]

/-- `branch_root`: the ancestors of the operator, innermost first, each as the parent and
the position of the child the walk comes from (`sibling_idx`). The result is the number of
steps the `while let` loop climbs before `starts_plan` breaks it or the root is reached. -/
def branchDepth : List (IR × Nat) → Nat
  | [] => 0
  | (p, pos) :: fs => if startsPlan p pos then 0 else branchDepth fs + 1

/-- **PROVEN**: `branch_root` climbs over exactly the parents that do not start a plan:
none of the frames it crosses starts one, and it stops either at the plan's root or at a
frame that does. -/
theorem branchDepth_spec :
    ∀ fs : List (IR × Nat),
      (∀ f ∈ fs.take (branchDepth fs), startsPlan f.1 f.2 = false) ∧
      (branchDepth fs = fs.length ∨
        ∃ f, fs[branchDepth fs]? = some f ∧ startsPlan f.1 f.2 = true)
  | [] => by simp [branchDepth]
  | (p, pos) :: fs => by
    obtain ⟨ih1, ih2⟩ := branchDepth_spec fs
    by_cases h : startsPlan p pos = true
    · simp [branchDepth, h]
    · simp only [Bool.not_eq_true] at h
      simp only [branchDepth, h, Bool.false_eq_true, ite_false, List.take_succ_cons,
        List.mem_cons, List.length_cons, List.getElem?_cons_succ]
      refine ⟨?_, ?_⟩
      · rintro f (rfl | hf)
        · exact h
        · exact ih1 f hf
      · rcases ih2 with h2 | h2
        · exact Or.inl (by omega)
        · exact Or.inr h2

/-! ## `references::unread_by_ancestors` (#3468)

The shared walk of `reduce_expand_into` / `reduce_var_len_path` / `reduce_bound_edge`: recursion
over `children()`, pushing every node whose `alias_of` names a variable no ancestor reads. Nodes
are identified by their zipper context. -/

mutual
/-- `unread_by_ancestors(node, alias_of, ..)`: the node itself, then each child in order. -/
def unreadByAncestors (aliasOf : IR → Option Var) (refs : IR → Var → Bool) :
    Ctx → Plan → List (Ctx × IR)
  | ctx, .node ir cs =>
    (match aliasOf ir with
     | some v => if ancestorsRead refs ctx v then [] else [(ctx, ir)]
     | none => []) ++ unreadKids aliasOf refs ctx ir [] cs
/-- `for child in node.children()`; `pre` are the children already visited. -/
def unreadKids (aliasOf : IR → Option Var) (refs : IR → Var → Bool) :
    Ctx → IR → List Plan → List Plan → List (Ctx × IR)
  | _, _, _, [] => []
  | ctx, ir, pre, c :: post =>
    unreadByAncestors aliasOf refs (⟨ir, pre ++ post⟩ :: ctx) c ++
      unreadKids aliasOf refs ctx ir (pre ++ [c]) post
end

mutual
/-- Every node of the plan with its context (the old `indices_with(traverser)` collect, up to
order). -/
def positions : Ctx → Plan → List (Ctx × IR)
  | ctx, .node ir cs => (ctx, ir) :: positionsKids ctx ir [] cs
def positionsKids : Ctx → IR → List Plan → List Plan → List (Ctx × IR)
  | _, _, _, [] => []
  | ctx, ir, pre, c :: post =>
    positions (⟨ir, pre ++ post⟩ :: ctx) c ++ positionsKids ctx ir (pre ++ [c]) post
end

/-- The per-node test the pre-#3468 loop ran on each collected index. -/
def unreadAt (aliasOf : IR → Option Var) (refs : IR → Var → Bool) (p : Ctx × IR) : Bool :=
  match aliasOf p.2 with
  | some v => !ancestorsRead refs p.1 v
  | none => false

mutual
theorem unreadByAncestors_eq (aliasOf : IR → Option Var) (refs : IR → Var → Bool) :
    ∀ (ctx : Ctx) (p : Plan),
      unreadByAncestors aliasOf refs ctx p = (positions ctx p).filter (unreadAt aliasOf refs)
  | ctx, .node ir cs => by
    rw [unreadByAncestors, positions, List.filter_cons, unreadKids_eq aliasOf refs ctx ir [] cs]
    cases h : aliasOf ir with
    | none => simp [unreadAt, h]
    | some v => cases ha : ancestorsRead refs ctx v <;> simp [unreadAt, h, ha]
theorem unreadKids_eq (aliasOf : IR → Option Var) (refs : IR → Var → Bool) :
    ∀ (ctx : Ctx) (ir : IR) (pre cs : List Plan),
      unreadKids aliasOf refs ctx ir pre cs =
        (positionsKids ctx ir pre cs).filter (unreadAt aliasOf refs)
  | _, _, _, [] => by simp [unreadKids, positionsKids]
  | ctx, ir, pre, c :: post => by
    rw [unreadKids, positionsKids, List.filter_append,
      unreadByAncestors_eq aliasOf refs _ c, unreadKids_eq aliasOf refs ctx ir (pre ++ [c]) post]
end

/-- **`unread_by_ancestors` collects exactly the nodes the old per-index loop rewrote**: a node
is pushed iff `alias_of` names a variable `v` and no ancestor reads `v` (the visit order, and
the rewrites of the flags no oracle reads, do not change any node's answer). -/
theorem mem_unreadByAncestors (aliasOf : IR → Option Var) (refs : IR → Var → Bool)
    (ctx : Ctx) (p : Plan) (q : Ctx × IR) :
    q ∈ unreadByAncestors aliasOf refs ctx p ↔
      q ∈ positions ctx p ∧ ∃ v, aliasOf q.2 = some v ∧ ancestorsRead refs q.1 v = false := by
  rw [unreadByAncestors_eq, List.mem_filter]
  apply and_congr_right; intro _
  unfold unreadAt
  cases aliasOf q.2 <;> simp

/-- The `alias_of` closure `reduce_expand_into` passes to `unread_by_ancestors` since #3054:
`edge ir` is `(alias, types.len(), sibling_edges.len())` of an emitting `ExpandInto` /
`CondTraverse` (`none` for any other operator); a multi-type hop among three or more
siblings is no candidate. -/
def expandIntoAlias (edge : IR → Option (Var × Nat × Nat)) (ir : IR) : Option Var :=
  match edge ir with
  | some (v, nt, ns) => if nt > 1 && ns > 2 then none else some v
  | none => none

/-- **PROVEN**: the operators `reduce_expand_into` collapses (the `unread` list it sets
`emit_relationship = false` on) are exactly the emitting traverses for which `collapses`
holds: the type guard lets them through and no ancestor reads the edge. -/
theorem mem_reduceExpandInto (edge : IR → Option (Var × Nat × Nat)) (refs : IR → Var → Bool)
    (ctx : Ctx) (p : Plan) (q : Ctx × IR) :
    q ∈ unreadByAncestors (expandIntoAlias edge) refs ctx p ↔
      q ∈ positions ctx p ∧
        ∃ v nt ns, edge q.2 = some (v, nt, ns) ∧ collapses refs q.1 v nt ns = true := by
  rw [mem_unreadByAncestors]
  apply and_congr_right; intro _
  unfold expandIntoAlias
  cases edge q.2 with
  | none => simp
  | some t =>
    obtain ⟨v, nt, ns⟩ := t
    have hg : (collapseFlag nt ns).isSome = !(decide (nt > 1) && decide (ns > 2)) := by
      unfold collapseFlag
      match nt with
      | 0 => simp
      | 1 => simp
      | k + 2 => by_cases h : ns > 2 <;> simp [h]
    by_cases hc : nt > 1 ∧ ns > 2
    · have hf : (collapseFlag nt ns).isSome = false := by simp [hg, hc.1, hc.2]
      simp [collapses, hf, hc.1, hc.2]
    · have hf : (collapseFlag nt ns).isSome = true := by
        rw [hg]; by_cases h1 : nt > 1 <;> simp_all <;> omega
      have hi : (if (decide (nt > 1) && decide (ns > 2)) = true then none else some v) =
          some v := by
        by_cases h1 : nt > 1 <;> simp_all <;> omega
      dsimp only
      rw [hi]
      constructor
      · rintro ⟨w, h, hr⟩; cases h; exact ⟨_, nt, ns, rfl, by simp [collapses, hf, hr]⟩
      · rintro ⟨w, a, b, h, hr⟩
        cases h
        simp only [collapses, Bool.and_eq_true, Bool.not_eq_true'] at hr
        exact ⟨_, rfl, hr.2⟩

end Falkor.Opt.Refs
