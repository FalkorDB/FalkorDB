import FalkorOptimizer.Basic
/-
# `replace_cartesian_with_index_seek` (#3889): the syntactic walks

The pass reads expression trees through five small helpers: `conjuncts` (`optimizer/mod.rs`),
`has_non_deterministic`, `may_fail`, `reads_node_bare` (`replace_cartesian_with_index_seek.rs`)
and `min_label_count` (`optimizer/mod.rs`). They look only at the tag of each node and, for
`reads_node_bare`, at the tag of its parent, so the model is a tree of tags.

`any` over the Rust `walk::<Bfs>()` / `indices::<Bfs>()` does not depend on the visiting order,
so the model enumerates the nodes in pre-order (`tags`); the walk visiting each node once is the
`orx_tree` contract.

* `hasNonDet_iff`, `mayFail_iff`: true exactly when a node with such a tag occurs.
* `readsBare_iff`: a `Variable(p)` node whose parent is not a `Property`.
* `conjuncts_and`, `conjuncts_other`, `mem_conjuncts`: the children of an `And`, else the tree.
* `mayFail_noErr` (links the syntax to the `Expr` semantics of `Basic`): an `And`-free expression
  that `may_fail` rejects never raises an error, so a conjunct the pass moves below the branch's own
  filters cannot raise one there.
* `minLabelCount_spec`: the minimum of the label counts, `None` exactly when there is no label.
-/
namespace Falkor.Opt.Seek
open Falkor.Opt

/-- The `ExprIR` variants the helpers distinguish. -/
inductive Tag
  | variable (id : Nat)
  | property
  /-- `FuncInvocation(f)`, with `f.is_deterministic()`. -/
  | func (det : Bool)
  | add | sub | mul | negate | div | modulo | pow | getElement | getElements
  | and | or | other
  deriving DecidableEq, Repr

inductive Tree
  | node (tag : Tag) (cs : List Tree)

mutual
/-- Every node of the tree (`walk::<Bfs>()`, order aside). -/
def Tree.tags : Tree → List Tag
  | .node t cs => t :: Tree.tagsL cs
def Tree.tagsL : List Tree → List Tag
  | [] => []
  | c :: cs => c.tags ++ Tree.tagsL cs
end

mutual
/-- Every node with its parent's tag (`None` for the root): `node.parent()`. -/
def Tree.withParent (par : Option Tag) : Tree → List (Option Tag × Tag)
  | .node t cs => (par, t) :: Tree.withParentL t cs
def Tree.withParentL (par : Tag) : List Tree → List (Option Tag × Tag)
  | [] => []
  | c :: cs => c.withParent (some par) ++ Tree.withParentL par cs
end

-- RUST graph/src/planner/optimizer/replace_cartesian_with_index_seek.rs `has_non_deterministic` [PROVEN] SeekSyntax.hasNonDet: hasNonDet_iff
/-- `has_non_deterministic`: a `FuncInvocation` whose function is not deterministic. -/
def hasNonDet (t : Tree) : Bool :=
  t.tags.any fun | .func false => true | _ => false

-- RUST graph/src/planner/optimizer/replace_cartesian_with_index_seek.rs `may_fail` [PROVEN] SeekSyntax.mayFail: mayFail_iff; mayFail_noErr (an And-free expression it rejects raises no error)
/-- `may_fail`: arithmetic, a call, an element access. -/
def mayFail (t : Tree) : Bool :=
  t.tags.any fun
    | .add | .sub | .mul | .negate | .div | .modulo | .pow | .getElement | .getElements => true
    | .func _ => true
    | _ => false

-- RUST graph/src/planner/optimizer/replace_cartesian_with_index_seek.rs `reads_node_bare` [PROVEN] SeekSyntax.readsBare: readsBare_iff, readsBare_examples
/-- `reads_node_bare`: a `Variable(p)` node whose parent is not a `Property`. -/
def readsBare (t : Tree) (p : Nat) : Bool :=
  (t.withParent none).any fun (par, tag) => tag == .variable p && !(par == some .property)

-- RUST graph/src/planner/optimizer/mod.rs `conjuncts` [PROVEN] SeekSyntax.conjuncts: conjuncts_and, conjuncts_other, conjuncts_ne_nil
/-- `conjuncts` (`optimizer/mod.rs`): the children of an `And`, else the expression itself. -/
def conjuncts : Tree → List Tree
  | .node .and cs => cs
  | t => [t]

/-! ### What the walks return -/

theorem hasNonDet_iff (t : Tree) : hasNonDet t = true ↔ .func false ∈ t.tags := by
  unfold hasNonDet
  rw [List.any_eq_true]
  constructor
  · rintro ⟨a, ha, h⟩
    cases a with
    | func d => cases d <;> simp_all
    | _ => simp at h
  · intro h; exact ⟨_, h, rfl⟩

theorem mayFail_iff (t : Tree) : mayFail t = true ↔
    ∃ a ∈ t.tags, a = .add ∨ a = .sub ∨ a = .mul ∨ a = .negate ∨ a = .div ∨ a = .modulo ∨
      a = .pow ∨ a = .getElement ∨ a = .getElements ∨ ∃ d, a = .func d := by
  unfold mayFail
  rw [List.any_eq_true]
  constructor
  · rintro ⟨a, ha, h⟩; refine ⟨a, ha, ?_⟩; cases a <;> first | (exfalso; revert h; simp; done) | simp
  · rintro ⟨a, ha, h⟩; refine ⟨a, ha, ?_⟩; rcases h with h | h | h | h | h | h | h | h | h | ⟨d, h⟩ <;> subst h <;> rfl

theorem readsBare_iff (t : Tree) (p : Nat) : readsBare t p = true ↔
    ∃ par, (par, Tag.variable p) ∈ t.withParent none ∧ par ≠ some Tag.property := by
  unfold readsBare
  rw [List.any_eq_true]
  constructor
  · rintro ⟨⟨par, tag⟩, hm, h⟩
    simp only [Bool.and_eq_true, beq_iff_eq, Bool.not_eq_true', beq_eq_false_iff_ne, ne_eq] at h
    obtain ⟨rfl, h2⟩ := h
    exact ⟨par, hm, h2⟩
  · rintro ⟨par, hm, h⟩
    exact ⟨(par, .variable p), hm, by simp [h]⟩

/-- A variable under a `Property` (`p.k`) is not a bare read; `id(p)` and `p` itself are. -/
theorem readsBare_examples :
    readsBare (.node .property [.node (.variable 3) []]) 3 = false ∧
    readsBare (.node (.func true) [.node (.variable 3) []]) 3 = true ∧
    readsBare (.node (.variable 3) []) 3 = true ∧
    readsBare (.node .property [.node (.variable 4) []]) 3 = false := by decide

theorem conjuncts_and (cs : List Tree) : conjuncts (.node .and cs) = cs := rfl

theorem conjuncts_other (t : Tree) (h : ∀ cs, t ≠ .node .and cs) : conjuncts t = [t] := by
  cases t with
  | node tag cs => cases tag <;> first | rfl | exact absurd rfl (h cs)

theorem conjuncts_ne_nil (t : Tree) (h : t ≠ .node .and []) : conjuncts t ≠ [] := by
  cases t with
  | node tag cs => cases tag <;> first | (simp [conjuncts]; done) | (simp [conjuncts]; intro hh; subst hh; exact h rfl)

/-! ### `min_label_count` -/

-- RUST graph/src/planner/optimizer/mod.rs `min_label_count` [PROVEN] SeekSyntax.minLabelCount: minLabelCount_none, minLabelCount_spec
/-- `min_label_count`: the node count of the smallest of the node's labels. -/
def minLabelCount (labels : List Nat) (count : Nat → Nat) : Option Nat :=
  (labels.map count).min?

theorem minLabelCount_none (labels : List Nat) (count : Nat → Nat) :
    minLabelCount labels count = none ↔ labels = [] := by
  unfold minLabelCount
  cases labels <;> simp [List.min?]

theorem minLabelCount_spec (labels : List Nat) (count : Nat → Nat) (m : Nat)
    (h : minLabelCount labels count = some m) :
    (∃ l ∈ labels, count l = m) ∧ ∀ l ∈ labels, m ≤ count l := by
  unfold minLabelCount at h
  rw [List.min?_eq_some_iff] at h
  refine ⟨?_, fun l hl => h.2 _ (List.mem_map_of_mem hl)⟩
  simpa using h.1

/-! ### The `may_fail` guard: no error from an `And`-free expression it rejects -/

-- RUST graph/src/planner/optimizer/reduce_bound_edge.rs `tests::optimized_plan` [NOT COVERED] TEST-ONLY: #[cfg(test)] mod tests (plan-shape unit test)
-- RUST graph/src/planner/optimizer/reduce_bound_edge.rs `tests::bound_edges` [NOT COVERED] TEST-ONLY: #[cfg(test)] mod tests (plan-shape unit test)
-- RUST graph/src/planner/optimizer/reduce_bound_edge.rs `tests::unread_edge_is_not_bound` [NOT COVERED] TEST-ONLY: #[cfg(test)] mod tests (plan-shape unit test)
-- RUST graph/src/planner/optimizer/reduce_bound_edge.rs `tests::named_but_unread_edge_is_not_bound` [NOT COVERED] TEST-ONLY: #[cfg(test)] mod tests (plan-shape unit test)
-- RUST graph/src/planner/optimizer/reduce_bound_edge.rs `tests::returned_edge_is_bound` [NOT COVERED] TEST-ONLY: #[cfg(test)] mod tests (plan-shape unit test)
-- RUST graph/src/planner/optimizer/reduce_bound_edge.rs `tests::filtered_edge_is_bound` [NOT COVERED] TEST-ONLY: #[cfg(test)] mod tests (plan-shape unit test)
-- RUST graph/src/planner/optimizer/reduce_bound_edge.rs `tests::deleted_edge_is_bound` [NOT COVERED] TEST-ONLY: #[cfg(test)] mod tests (plan-shape unit test)
-- RUST graph/src/planner/optimizer/reduce_bound_edge.rs `tests::anonymous_edge_in_a_named_path_is_bound` [NOT COVERED] TEST-ONLY: #[cfg(test)] mod tests (plan-shape unit test)
-- RUST graph/src/planner/optimizer/reduce_bound_edge.rs `tests::edge_read_after_a_with_barrier_is_bound` [NOT COVERED] TEST-ONLY: #[cfg(test)] mod tests (plan-shape unit test)
-- RUST graph/src/planner/optimizer/reduce_bound_edge.rs `tests::optional_traverse_keeps_the_distinction` [NOT COVERED] TEST-ONLY: #[cfg(test)] mod tests (plan-shape unit test)
-- RUST graph/src/planner/optimizer/reduce_var_len_path.rs `tests::optimized_varlen_plan` [NOT COVERED] TEST-ONLY: #[cfg(test)] mod tests (plan-shape unit test)
-- RUST graph/src/planner/optimizer/reduce_var_len_path.rs `tests::emit_paths` [NOT COVERED] TEST-ONLY: #[cfg(test)] mod tests (plan-shape unit test)
-- RUST graph/src/planner/optimizer/reduce_var_len_path.rs `tests::has_value_hash_join` [NOT COVERED] TEST-ONLY: #[cfg(test)] mod tests (plan-shape unit test)
-- RUST graph/src/planner/optimizer/reduce_var_len_path.rs `tests::absorbed_edge_filter_lets_unused_path_be_skipped` [NOT COVERED] TEST-ONLY: #[cfg(test)] mod tests (plan-shape unit test)
-- RUST graph/src/planner/optimizer/reduce_var_len_path.rs `tests::consumed_path_is_kept_despite_absorption` [NOT COVERED] TEST-ONLY: #[cfg(test)] mod tests (plan-shape unit test)
-- RUST graph/src/planner/optimizer/reduce_var_len_path.rs `tests::path_consumed_through_value_hash_join_is_kept` [NOT COVERED] TEST-ONLY: #[cfg(test)] mod tests (plan-shape unit test)
/-- The tag tree of an `Expr` (`Basic`): subtraction, division and `^` are the failing arithmetic. -/
def shape : Expr → Tree
  | .lit _ => .node .other []
  | .var v => .node (.variable v.id) []
  | .eq a b | .neq a b | .lt a b | .gt a b => .node .other [shape a, shape b]
  | .sub a b => .node .sub [shape a, shape b]
  | .div a b => .node .div [shape a, shape b]
  | .pow a b => .node .pow [shape a, shape b]
  | .and a b => .node .and [shape a, shape b]
  | .or a b => .node .or [shape a, shape b]

/-- No `AND` anywhere (`AND` raises a type error on a non-boolean operand, which `may_fail` does
not list). -/
def andFree : Expr → Bool
  | .lit _ | .var _ => true
  | .eq a b | .neq a b | .lt a b | .gt a b | .sub a b | .div a b | .pow a b =>
    andFree a && andFree b
  | .and _ _ | .or _ _ => false

theorem shape_tags_ne (e : Expr) (h : mayFail (shape e) = false) :
    (∀ a b, e ≠ .sub a b) ∧ (∀ a b, e ≠ .div a b) ∧ (∀ a b, e ≠ .pow a b) := by
  refine ⟨fun a b => ?_, fun a b => ?_, fun a b => ?_⟩ <;> intro heq <;> subst heq <;>
    simp [mayFail, shape, Tree.tags, Tree.tagsL] at h

theorem mayFail_noErr : ∀ (e : Expr), andFree e = true → mayFail (shape e) = false →
    ∀ r : Row, ∃ v, eval r e = .ok v := by
  intro e
  induction e with
  | lit v => intro _ _ r; exact ⟨v, rfl⟩
  | var v => intro _ _ r; exact ⟨_, rfl⟩
  | and a b => intro h; simp [andFree] at h
  | or a b => intro h; simp [andFree] at h
  | sub a b => intro _ h; exact absurd rfl ((shape_tags_ne _ h).1 a b)
  | div a b => intro _ h; exact absurd rfl ((shape_tags_ne _ h).2.1 a b)
  | pow a b => intro _ h; exact absurd rfl ((shape_tags_ne _ h).2.2 a b)
  | eq a b iha ihb | neq a b iha ihb | lt a b iha ihb | gt a b iha ihb =>
    intro hf hm r
    simp only [andFree, Bool.and_eq_true] at hf
    have hma : mayFail (shape a) = false := by
      revert hm; simp only [mayFail, shape, Tree.tags, Tree.tagsL, List.any_eq_false,
        List.mem_cons, List.mem_append]
      intro hm x hx; exact hm x (Or.inr (Or.inl hx))
    have hmb : mayFail (shape b) = false := by
      revert hm; simp only [mayFail, shape, Tree.tags, Tree.tagsL, List.any_eq_false,
        List.mem_cons, List.mem_append, List.append_nil]
      intro hm x hx; exact hm x (Or.inr (Or.inr hx))
    obtain ⟨x, hx⟩ := iha hf.1 hma r
    obtain ⟨y, hy⟩ := ihb hf.2 hmb r
    simp only [eval, hx, hy]
    exact ⟨_, rfl⟩

end Falkor.Opt.Seek
