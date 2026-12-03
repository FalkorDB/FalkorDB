/-
# Where the oracle is asked: the tree walks of the four passes

Theorems: `anyRead_iff`, `readOutside_iff` (the PR's walk is exactly "some operator outside the
subtree reads v"), `anyRead_plug` (whole plan = subtree ∪ outside), `wholeRead_covers` (the
fusion check sees every reader anywhere, hence `fuse_unread_sound` with `refsNew_complete`),
`ancestors_le_outside`, `mem_unreadByAncestors` (`unread_by_ancestors`, #3468; since #3639 a
read in any other node of the plan keeps the node: `otherRead_iff`), `unread_call_sibling_kept`
(#2896's sibling case, fixed by #3639: `MATCH (a)-[r]->(b) CALL { WITH r RETURN r.w AS w } RETURN w`).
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

/-! ## `references::unread_by_ancestors` (#3468; #3639 reads anywhere in the plan)

The shared walk of `reduce_expand_into` / `reduce_var_len_path` / `reduce_bound_edge`: recursion
over `children()`, pushing every node whose `alias_of` names a variable no other node of the plan
reads: first the ancestor walk, then (#3639) a `Bfs` over the whole plan skipping the node itself,
i.e. its ancestors, the sibling subtrees along the way (`readOutside`) and its own descendants.
Nodes are identified by their zipper context and subtree. -/

/-- The `Bfs` over every node of the plan but this one: everything outside the node's subtree
(`readOutside`), and the node's descendants. -/
def otherRead (refs : IR → Var → Bool) (ctx : Ctx) (cs : List Plan) (v : Var) : Bool :=
  readOutside refs ctx v || cs.any (fun c => c.anyRead v refs)

/-- The `referenced` flag: the ancestor walk, then (if still false) the whole-plan walk. -/
def referenced (refs : IR → Var → Bool) (ctx : Ctx) (cs : List Plan) (v : Var) : Bool :=
  ancestorsRead refs ctx v || otherRead refs ctx cs v

mutual
/-- `unread_by_ancestors(node, alias_of, ..)`: the node itself, then each child in order. -/
def unreadByAncestors (aliasOf : IR → Option Var) (refs : IR → Var → Bool) :
    Ctx → Plan → List (Ctx × Plan)
  | ctx, .node ir cs =>
    (match aliasOf ir with
     | some v => if referenced refs ctx cs v then [] else [(ctx, .node ir cs)]
     | none => []) ++ unreadKids aliasOf refs ctx ir [] cs
/-- `for child in node.children()`; `pre` are the children already visited. -/
def unreadKids (aliasOf : IR → Option Var) (refs : IR → Var → Bool) :
    Ctx → IR → List Plan → List Plan → List (Ctx × Plan)
  | _, _, _, [] => []
  | ctx, ir, pre, c :: post =>
    unreadByAncestors aliasOf refs (⟨ir, pre ++ post⟩ :: ctx) c ++
      unreadKids aliasOf refs ctx ir (pre ++ [c]) post
end

mutual
/-- Every node of the plan with its context (the old `indices_with(traverser)` collect, up to
order). -/
def positions : Ctx → Plan → List (Ctx × Plan)
  | ctx, .node ir cs => (ctx, .node ir cs) :: positionsKids ctx ir [] cs
def positionsKids : Ctx → IR → List Plan → List Plan → List (Ctx × Plan)
  | _, _, _, [] => []
  | ctx, ir, pre, c :: post =>
    positions (⟨ir, pre ++ post⟩ :: ctx) c ++ positionsKids ctx ir (pre ++ [c]) post
end

/-- The per-node test, run on each position. -/
def unreadAt (aliasOf : IR → Option Var) (refs : IR → Var → Bool) (p : Ctx × Plan) : Bool :=
  match p.2 with
  | .node ir cs =>
    match aliasOf ir with
    | some v => !referenced refs p.1 cs v
    | none => false

mutual
theorem unreadByAncestors_eq (aliasOf : IR → Option Var) (refs : IR → Var → Bool) :
    ∀ (ctx : Ctx) (p : Plan),
      unreadByAncestors aliasOf refs ctx p = (positions ctx p).filter (unreadAt aliasOf refs)
  | ctx, .node ir cs => by
    rw [unreadByAncestors, positions, List.filter_cons, unreadKids_eq aliasOf refs ctx ir [] cs]
    cases h : aliasOf ir with
    | none => simp [unreadAt, h]
    | some v => cases ha : referenced refs ctx cs v <;> simp [unreadAt, h, ha]
theorem unreadKids_eq (aliasOf : IR → Option Var) (refs : IR → Var → Bool) :
    ∀ (ctx : Ctx) (ir : IR) (pre cs : List Plan),
      unreadKids aliasOf refs ctx ir pre cs =
        (positionsKids ctx ir pre cs).filter (unreadAt aliasOf refs)
  | _, _, _, [] => by simp [unreadKids, positionsKids]
  | ctx, ir, pre, c :: post => by
    rw [unreadKids, positionsKids, List.filter_append,
      unreadByAncestors_eq aliasOf refs _ c, unreadKids_eq aliasOf refs ctx ir (pre ++ [c]) post]
end

/-- **The `referenced` flag is exactly the specification** "some operator of the plan other than
the node reads `v`": an operator outside the node's subtree, or one of its descendants. -/
theorem otherRead_iff (refs : IR → Var → Bool) (ctx : Ctx) (cs : List Plan) (v : Var) :
    referenced refs ctx cs v = true ↔
      ∃ ir ∈ outsideOps ctx ++ cs.flatMap Plan.ops, refs ir v = true := by
  have hanc : referenced refs ctx cs v = otherRead refs ctx cs v := by
    unfold referenced
    cases h : ancestorsRead refs ctx v
    · simp
    · simp [otherRead, ancestors_le_outside refs ctx v h]
  rw [hanc, otherRead, Bool.or_eq_true, readOutside_iff]
  simp only [List.any_eq_true, List.mem_append, List.mem_flatMap]
  constructor
  · rintro (⟨ir, h1, h2⟩ | ⟨c, hc, hr⟩)
    · exact ⟨ir, Or.inl h1, h2⟩
    · obtain ⟨ir, h1, h2⟩ := (anyRead_iff refs v c).1 hr
      exact ⟨ir, Or.inr ⟨c, hc, h1⟩, h2⟩
  · rintro ⟨ir, h1 | ⟨c, hc, h1⟩, h2⟩
    · exact Or.inl ⟨ir, h1, h2⟩
    · exact Or.inr ⟨c, hc, (anyRead_iff refs v c).2 ⟨ir, h1, h2⟩⟩

/-- **`unread_by_ancestors` collects exactly the nodes whose alias no other operator of the plan
reads** (#3639; before it, no ancestor): a node is pushed iff `alias_of` names a variable `v`
and no operator outside its subtree nor below it reads `v` (the visit order, and the rewrites of
the flags no oracle reads, do not change any node's answer). -/
theorem mem_unreadByAncestors (aliasOf : IR → Option Var) (refs : IR → Var → Bool)
    (ctx : Ctx) (p : Plan) (q : Ctx × Plan) :
    q ∈ unreadByAncestors aliasOf refs ctx p ↔
      q ∈ positions ctx p ∧ ∃ ir cs v, q.2 = .node ir cs ∧ aliasOf ir = some v ∧
        ∀ op ∈ outsideOps q.1 ++ cs.flatMap Plan.ops, refs op v = false := by
  rw [unreadByAncestors_eq, List.mem_filter]
  apply and_congr_right; intro _
  obtain ⟨c, ⟨ir, cs⟩⟩ := q
  simp only [unreadAt, Plan.node.injEq]
  cases h : aliasOf ir with
  | none => simp [h]
  | some v =>
    simp only [Bool.not_eq_true']
    constructor
    · intro hr
      refine ⟨ir, cs, v, ⟨rfl, rfl⟩, h, fun op hop => ?_⟩
      cases hx : refs op v
      · rfl
      · have := (otherRead_iff refs c cs v).2 ⟨op, hop, hx⟩
        rw [hr] at this; cases this
    · rintro ⟨ir', cs', v', ⟨rfl, rfl⟩, hv, hall⟩
      rw [h] at hv; cases hv
      cases hx : referenced refs c cs v
      · rfl
      · obtain ⟨op, hop, h2⟩ := (otherRead_iff refs c cs v).1 hx
        rw [hall op hop] at h2; cases h2

/-- The traverse binding `r` in `MATCH (a)-[r]->(b) CALL { WITH r RETURN r.w AS w } RETURN w`. -/
def rRel : QRel := ⟨r, [], nd ⟨5, 0⟩, nd ⟨6, 0⟩⟩
def travAlias : IR → Option Var
  | .condTraverse q _ _ => some q.alias
  | _ => none

/-- **#2896, sibling case — fixed by #3639.** The reader of `r` is the CALL body's projection in
Apply's right child, not an ancestor of the traverse: no ancestor reads `r`, but the whole-plan
walk finds it, so `unread_by_ancestors` keeps the traverse and `r` is not collapsed. -/
theorem unread_call_sibling_kept :
    ancestorsRead refsNew callCtx r = false ∧
    unreadByAncestors travAlias refsNew callCtx (.node (.condTraverse rRel [] []) []) = [] := by
  refine ⟨rfl, ?_⟩
  have : referenced refsNew callCtx [] r = true :=
    (otherRead_iff refsNew callCtx [] r).2 ⟨.project [(wV, [r])] [], by
      simp [outsideOps, callCtx, Plan.ops], by decide⟩
  simp [unreadByAncestors, unreadKids, travAlias, rRel, this]

end Falkor.Opt.Refs
