import FalkorAggOps.StreamOps
/-
`IncludePendingOp::committed_reads` and the `attr_matters` predicate of `init_pending_state`
(include_pending.rs, #3751).

`get_pending_nodes_with_labels` (pending.rs) hands back, besides the nodes that gain a pattern
label, the *committed* nodes whose attributes were written earlier in the query, when a written
attribute `attr_matters`: the wrapped scan reads the committed graph (an index) and would still see the
old value, so a lookup on the new one would miss the node. Enumerating every updated node would pair each
with every later row, so only those with a written attribute the scan reads are enumerated. `committed_reads`
says which attributes those are, from the scan under the operator:

* an index scan: its query keys; * a label scan or all-node scan: none (it returns every node the
pattern's labels hold, whatever its attributes); * anything else, or no single child: every indexed column
of the pattern's labels.

Proven: the three arms (`committedReads_*`), the predicate they induce (`attrMatters_*`), and the set of
nodes it enumerates (`updatedNodes_mem`): exactly the nodes with a written attribute that matters.
-/
namespace FalkorAggOps.IncludePendingReads

/-- `CommittedReads` (include_pending.rs). -/
inductive CR where
  | nothing
  | keys (ks : List String)
  | indexedColumns
  deriving DecidableEq

/-- The wrapped scan, as `committed_reads` sees it: `node.child(0).data()`. -/
inductive Child where
  | indexScan (ks : List String)   -- `IR::NodeByIndexScan { query }`, `ks` = `query.keys`
  | labelScan                      -- `IR::NodeByLabelScan`
  | allNodeScan                    -- `IR::AllNodeScan`
  | other
  deriving DecidableEq

/-- `IncludePendingOp::committed_reads`: more or fewer than one child, or any other scan, assume every
indexed column is read. -/
def committedReads (numChildren : Nat) (child : Option Child) : CR :=
  if numChildren ≠ 1 then .indexedColumns
  else match child with
    | some (.indexScan ks) => .keys ks
    | some .labelScan | some .allNodeScan => .nothing
    | _ => .indexedColumns

-- RUST graph/src/runtime/ops/include_pending.rs `IncludePendingOp::committed_reads` [PROVEN] IncludePendingReads.committedReads_spec (nothing / keys / unnamed from the child scan), attrMatters_nothing/_keys/_unnamed, updatedNodes_mem/_nodup/_nothing (#3751)
theorem committedReads_spec (n : Nat) (c : Option Child) :
    (n ≠ 1 → committedReads n c = .indexedColumns) ∧
    (∀ ks, committedReads 1 (some (.indexScan ks)) = .keys ks) ∧
    committedReads 1 (some .labelScan) = .nothing ∧ committedReads 1 (some .allNodeScan) = .nothing ∧
    committedReads 1 (some .other) = .indexedColumns ∧ committedReads 1 none = .indexedColumns := by
  refine ⟨fun h => by simp [committedReads, h], fun _ => rfl, rfl, rfl, rfl, rfl⟩

/-- The `attr_matters` closure of `init_pending_state`: the attribute has a name
(`node_attr_name`), and it is one the scan reads: a key of the index query, or an indexed column of one
of the pattern's labels (`has_column(Node, label, name)`). -/
def attrMatters (attrName : Nat → Option String) (cr : CR) (labels : List String)
    (hasColumn : String → String → Bool) (attr : Nat) : Bool :=
  match attrName attr with
  | none => false
  | some name =>
    match cr with
    | .nothing => false
    | .keys ks => ks.contains name
    | .indexedColumns => labels.any fun l => hasColumn l name

theorem attrMatters_nothing (attrName : Nat → Option String) (labels : List String)
    (hc : String → String → Bool) (a : Nat) : attrMatters attrName .nothing labels hc a = false := by
  unfold attrMatters; cases attrName a <;> rfl

theorem attrMatters_keys (attrName : Nat → Option String) (ks labels : List String)
    (hc : String → String → Bool) (a : Nat) (name : String) (h : attrName a = some name) :
    attrMatters attrName (.keys ks) labels hc a = ks.contains name := by
  simp [attrMatters, h]

theorem attrMatters_unnamed (attrName : Nat → Option String) (cr : CR) (labels : List String)
    (hc : String → String → Bool) (a : Nat) (h : attrName a = none) :
    attrMatters attrName cr labels hc a = false := by
  simp [attrMatters, h]

/-- `RoaringTreemap` insert: a set. -/
def sins (s : List Nat) (x : Nat) : List Nat := if x ∈ s then s else s ++ [x]

theorem mem_sins (s : List Nat) (x y : Nat) : y ∈ sins s x ↔ y ∈ s ∨ y = x := by
  unfold sins
  by_cases h : x ∈ s
  · simp only [h, ite_true]; constructor
    · exact Or.inl
    · rintro (h' | rfl) <;> simp_all
  · simp only [h, ite_false, List.mem_append, List.mem_singleton]

theorem foldl_sins (xs s : List Nat) (y : Nat) : y ∈ xs.foldl sins s ↔ y ∈ s ∨ y ∈ xs := by
  induction xs generalizing s with
  | nil => simp
  | cons x xs ih =>
    rw [List.foldl_cons, ih, mem_sins, List.mem_cons]
    constructor
    · rintro ((h | h) | h)
      · exact Or.inl h
      · exact Or.inr (Or.inl h)
      · exact Or.inr (Or.inr h)
    · rintro (h | h | h)
      · exact Or.inl (Or.inl h)
      · exact Or.inl (Or.inr h)
      · exact Or.inr h

theorem foldl_sins_nodup (xs s : List Nat) (hs : s.Nodup) : (xs.foldl sins s).Nodup := by
  induction xs generalizing s with
  | nil => exact hs
  | cons x xs ih =>
    rw [List.foldl_cons]
    apply ih
    unfold sins
    by_cases h : x ∈ s
    · simpa only [h, ite_true] using hs
    · simp only [h, ite_false]
      rw [List.nodup_append]
      exact ⟨hs, by simp, by intro a ha b hb; simp at hb; subst hb; intro hab; exact h (hab ▸ ha)⟩

/-- The nodes `get_pending_nodes_with_labels` enumerates for their written attributes: the union, over
the attributes that matter, of `existing_nodes_by_attr[attr]` (`updated |= nodes`, a set). -/
def updatedNodes (byAttr : List (Nat × List Nat)) (matters : Nat → Bool) : List Nat :=
  ((byAttr.filter fun e => matters e.1).flatMap (·.2)).foldl sins []

theorem updatedNodes_mem (byAttr : List (Nat × List Nat)) (matters : Nat → Bool) (n : Nat) :
    n ∈ updatedNodes byAttr matters ↔ ∃ e ∈ byAttr, matters e.1 = true ∧ n ∈ e.2 := by
  simp only [updatedNodes, foldl_sins, List.not_mem_nil, false_or, List.mem_flatMap, List.mem_filter]
  constructor
  · rintro ⟨e, ⟨he, hm⟩, hn⟩; exact ⟨e, he, hm, hn⟩
  · rintro ⟨e, he, hm, hn⟩; exact ⟨e, ⟨he, hm⟩, hn⟩

theorem updatedNodes_nodup (byAttr : List (Nat × List Nat)) (matters : Nat → Bool) :
    (updatedNodes byAttr matters).Nodup := foldl_sins_nodup _ _ List.nodup_nil

/-- A scan that reads no committed attribute (label scan, all-node scan) enumerates no updated node: the
pending set is what it was before #3751. -/
theorem updatedNodes_nothing (attrName : Nat → Option String) (labels : List String)
    (hc : String → String → Bool) (byAttr : List (Nat × List Nat)) :
    updatedNodes byAttr (attrMatters attrName .nothing labels hc) = [] := by
  have : (byAttr.filter fun e => attrMatters attrName .nothing labels hc e.1) = [] := by
    rw [List.filter_eq_nil_iff]; intro e _; simp [attrMatters_nothing]
  simp [updatedNodes, this]

end FalkorAggOps.IncludePendingReads
