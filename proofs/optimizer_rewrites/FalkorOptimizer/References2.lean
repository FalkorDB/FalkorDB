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

-- RUST graph/src/planner/optimizer/fuse_anonymous_traverse.rs `intermediate_unreferenced` [PROVEN] References2.wholeRead (whole-plan BFS since #2390): anyRead_plug, wholeRead_covers (sees readers inside and outside the hops), fuse_unread_sound (with refsNew_complete)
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

/-! ## `references::unread_by_ancestors` (#3468)

The shared walk of `reduce_expand_into` / `reduce_var_len_path` / `reduce_bound_edge`: recursion
over `children()`, pushing every node whose `alias_of` names a variable no ancestor reads. Nodes
are identified by their zipper context. -/

mutual
-- RUST graph/src/planner/optimizer/reduce_bound_edge.rs `Optimizer::reduce_bound_edge` [PROVEN] References2.unreadByAncestors (#3468: one shared walk collects the nodes no ancestor reads, mem_unreadByAncestors) over ancestorsRead refsNew (ancestor walk), ancestors_le_outside; main_misses_call_sibling (#2896 sibling case, still open); References.refsNew_complete
-- RUST graph/src/planner/optimizer/reduce_expand_into.rs `Optimizer::reduce_expand_into` [PROVEN] References2.unreadByAncestors (#3468: one shared walk collects the nodes no ancestor reads, mem_unreadByAncestors) over ancestorsRead refsNew vs readOutside_iff, main_misses_call_sibling (still open); References.refsNew_misses_sibling_edges (W2-traverse-1, still open)
-- RUST graph/src/planner/optimizer/reduce_var_len_path.rs `Optimizer::reduce_var_len_path` [PROVEN] References2.unreadByAncestors (#3468: one shared walk collects the nodes no ancestor reads, mem_unreadByAncestors) over ancestorsRead refsNew (same oracle and walk); References.refsNew_complete (CVLT edge attrs/edge_filter/path_var seen); UNWIND r loss fixed by #2390
-- RUST graph/src/planner/optimizer/references.rs `Optimizer::unread_by_ancestors` [PROVEN] References2.unreadByAncestors: mem_unreadByAncestors, unreadByAncestors_eq (exactly the nodes whose alias no ancestor reads = ancestorsRead false, the old per-index loop, #3468)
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

end Falkor.Opt.Refs
