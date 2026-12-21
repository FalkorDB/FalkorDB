import FalkorNativeIndex.Writes

/-!
# The write hooks' `indexed` pre-filter (`graph_writes.rs` `Staging::indexed`, `stage`;
`falkordb_index.rs` `FalkorDbIndex::indexed_labels`)

Since #3738 every write hook first keeps only the labels (types) some column of the entity kind
indexes (`indexed_labels`: the label of each column key), and skips an entity left with none. The
staging models in `Writes.lean` run over all labels; this file proves the filter changes nothing
they stage: a label no column names stages no key (`storedKeys` is empty without a column), so
filtering it out, or skipping an op whose filtered label list is empty, is invisible.
-/

namespace NI
namespace FalkorDbIndex

/-- `indexed_labels` membership: some column of entity kind `e` is under label `l`. -/
def indexedL (x : FalkorDbIndex) (e : EntityType) (l : String) : Bool :=
  (x.columns e).any (fun kc => kc.1.1 == l)

theorem entry_none_of_not_indexed (x : FalkorDbIndex) (e : EntityType) (l a : String)
    (h : x.indexedL e l = false) : x.entry e l a = none := by
  unfold entry hmGet indexedL at *
  rw [List.any_eq_false] at h
  cases hf : (x.columns e).find? (fun p => p.1 == (l, a)) with
  | none => rfl
  | some p =>
    have hm := List.mem_of_find?_eq_some hf
    have hp := List.find?_some hf
    have : p.1 = (l, a) := by simpa using hp
    exact absurd (by simp [this]) (h p hm)

theorem storedKeys_not_indexed (x : FalkorDbIndex) (e : EntityType) (l a : String) (v : Value)
    (h : x.indexedL e l = false) : x.storedKeys e l a v = [] := by
  simp [storedKeys, entry_none_of_not_indexed x e l a h]

end FalkorDbIndex

theorem pushL_not_indexed (ix : FalkorDbIndex) (ent : EntityType) (l a : String) (v : Value) (id : Nat)
    (add : Bool) (h : ix.indexedL ent l = false) : pushL ix ent l a v id add = [] := by
  simp [pushL, FalkorDbIndex.storedKeys_not_indexed ix ent l a v h]

/-- `Staging::indexed` keeps the op's labels some column indexes; what it stages is unchanged. -/
def StageOp.indexedOnly (ix : FalkorDbIndex) (ent : EntityType) (op : StageOp) : StageOp :=
  { op with labels := op.labels.filter (ix.indexedL ent) }

theorem opChanges_indexedOnly (ix : FalkorDbIndex) (ent : EntityType) (op : StageOp) :
    opChanges ix ent (op.indexedOnly ix ent) = opChanges ix ent op := by
  unfold opChanges StageOp.indexedOnly
  simp only
  induction op.labels with
  | nil => rfl
  | cons l ls ih =>
    by_cases hl : ix.indexedL ent l = true
    · simp [hl, ih]
    · have hf : ix.indexedL ent l = false := by simpa using hl
      simp only [List.filter_cons, hf, Bool.false_eq_true, ite_false, List.flatMap_cons]
      rw [ih]
      cases op.old <;> cases op.new <;> simp [pushL_not_indexed ix ent l _ _ _ _ hf]

/-- `stage`'s skip: an op left with no indexed label stages nothing. -/
theorem opChanges_none_indexed (ix : FalkorDbIndex) (ent : EntityType) (op : StageOp)
    (h : op.labels.filter (ix.indexedL ent) = []) : opChanges ix ent op = [] := by
  rw [← opChanges_indexedOnly]
  simp [StageOp.indexedOnly, h, opChanges]

-- RUST graph/src/index/falkordb/graph_writes.rs `stage` [PROVEN] Indexed: opsChanges_indexed (filtering labels and skipping ops left with none stages the same changes as Writes models), opChanges_none_indexed; no-columns early return = hasColumns guard of each Writes *_changes theorem
/-- The hooks' filter over a whole op list: filter each op's labels and drop the ops left empty. -/
theorem opsChanges_indexed (ix : FalkorDbIndex) (ent : EntityType) (ops : List StageOp) :
    opsChanges ix ent ((ops.map (StageOp.indexedOnly ix ent)).filter (fun op => !op.labels.isEmpty)) =
      opsChanges ix ent ops := by
  unfold opsChanges
  induction ops with
  | nil => rfl
  | cons op rest ih =>
    simp only [List.map_cons, List.flatMap_cons]
    rw [← ih, ← opChanges_indexedOnly ix ent op]
    by_cases he : (op.indexedOnly ix ent).labels.isEmpty = true
    · rw [List.filter_cons_of_neg (by simp [he])]
      have : (op.indexedOnly ix ent).labels = [] := List.isEmpty_iff.mp he
      simp [opChanges, this]
    · rw [List.filter_cons_of_pos (by simpa using he)]
      simp

end NI
