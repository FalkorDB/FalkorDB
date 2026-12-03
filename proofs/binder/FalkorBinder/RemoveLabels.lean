import FalkorBinder.Stack
/-!
# `REMOVE n:L` and the accumulated label set (#3450, fixed by #3457)

Rust source of truth: `graph/src/planner/binder.rs` (PR #3457).

* `removed_node_labels` reads the labels of a bound `REMOVE n:L1:L2` item (a `hasLabels`
  call); `bind_ir`'s `QueryIR::Remove` arm adds them to the binder-wide `removed_labels`
  (per label, not per variable: `n` may be reachable under other names). `node_labels` itself
  is left alone, so the first MATCH of `n` still scans with the full accumulated set.
* `record_removed_labels` adds them to `removed_labels` and clears them from every variable's
  `reasserted_labels` (`recordRemovedLabels`, `removeArm`); `bind_call_body` adds every UNION
  branch's removals the same way (`unionRecord`).
* `reasserted_labels[v]`: the removed labels `v` regained since, by `SET v:L` (`setReassert`,
  which also puts them back into `node_labels[v]`) or by a MATCH/CREATE that writes them
  (`note_reasserted_labels` over `written_labels`). OPTIONAL MATCH, predicates and pattern
  comprehensions restore it with `node_labels` (`label_snapshot`/`restore_labels`,
  `with_node_labels_rolled_back`: `LSt`, `rolledBack`), a FOREACH body keeps only its
  removals (`keep_only_body_removals`: `LSt.keepOnly`), since the body may not run.
* `carry_node_labels` (called by `bind_projection` for `WITH`/`RETURN` and by
  `build_import_projections` for a `CALL {}` import) gives the projected variable the
  accumulated labels of its source minus the removed ones it did not regain (`carriedLabels`).
* `drop_removed_labels` (the MATCH and MERGE arms of `bind_ir`) drops removed labels from the
  bound pattern unless the clause writes them itself, and `update_all_node_labels`, once a
  label was removed, stamps every node with its own labels plus `held_node_labels` (the
  accumulated ones that were not removed, `union = true`: `cmStamp`, `matchStamp`).

`VS`/`VStep` follow one node variable through the query (`VS.run`) against the labels its node
is guaranteed to carry (`heldAll`), with the invariant `VS.Inv` (`run_Inv`): a label in
`node_labels[v]` that was not removed, or that `v` regained, is held. So a MERGE on `v` after a
projection is accepted only with labels `v` holds (`carried_labels_held`), and the MATCH stamp
is held (`stampAfter_held`). In the scope of the REMOVE, the MERGE arm's redeclaration check
`label_held` (`labelHeld`, `labelHeld_iff`) accepts a label on a bound variable only if it was not
removed or the variable regained it (`BindIR.merge_removed_label_rejected`). Not modelled in `VS`:
nested FOREACH bodies, and the MERGE step itself.

`rsStamp before own extra` (`stampAfter`) is the label set stamped on the node of the first MATCH
after the `WITH`: `before` are the clauses ahead of the `WITH` (as seen by this variable), `own` the
labels written in that MATCH and `extra` the labels other variables' REMOVEs added to the
binder-wide set. The property `StampedLabelsHeld`: every stamped label is one the MATCH wrote,
or one the node is guaranteed to still carry when the MATCH runs (`held`, point-in-time: MATCH
and CREATE add, REMOVE removes; OPTIONAL MATCH, predicates and comprehensions guarantee
nothing). The `WITH` before the MATCH commits the REMOVE.

Repro of the fixed bug, after `CREATE (:A)-[:R]->(:B)`:
`MATCH (a:A) REMOVE a:A WITH a MATCH (a)-[:R]->(b) RETURN labels(b)`: before #3457 0 rows,
now `[B]` as in C (`remove_label_dropped_across_with`).
-/
namespace FalkorBinder

/-! ## `removed_node_labels` -/

/-- A child of the `hasLabels` label list: a string constant or anything else. -/
inductive LArg
  | str (s : Name)
  | other
  deriving Repr, DecidableEq

def LArg.str? : LArg → Option Name
  | .str s => some s
  | .other => none

/-- The root of a bound REMOVE item: a function call `name(children…)`, each child given by
its own children (only child 1's, the label list, are read), or any other expression. -/
inductive RItem
  | func (name : String) (children : List (List LArg))
  | other
  deriving Repr

/-- `removed_node_labels`: `Some` the string constants of child 1 of a `hasLabels` call,
`None` for a property removal or a malformed call without child 1. -/
def removedNodeLabels : RItem → Option (List Name)
  | .func n cs => if n = "hasLabels" then (cs[1]?).map (·.filterMap LArg.str?) else none
  | .other => none

theorem removedNodeLabels_spec :
    removedNodeLabels (.func "hasLabels" [[], [.str "A", .str "B"]]) = some ["A", "B"] ∧
    removedNodeLabels (.func "hasLabels" [[]]) = none ∧
    removedNodeLabels (.func "hasLabels" [[], [.str "A", .other]]) = some ["A"] ∧
    removedNodeLabels .other = none := by decide

theorem removedNodeLabels_not_hasLabels (n : String) (cs : List (List LArg)) (h : n ≠ "hasLabels") :
    removedNodeLabels (.func n cs) = none := by
  simp [removedNodeLabels, h]

/-- Every label returned is a string constant of the label list. -/
theorem removedNodeLabels_mem (it : RItem) (ls : List Name) (h : removedNodeLabels it = some ls)
    (l : Name) (hl : l ∈ ls) : ∃ n cs, it = .func n cs ∧ ∃ c, cs[1]? = some c ∧ LArg.str l ∈ c := by
  cases it with
  | other => simp [removedNodeLabels] at h
  | func n cs =>
    simp only [removedNodeLabels] at h
    split at h
    · cases hc : cs[1]? with
      | none => simp [hc] at h
      | some c =>
        rw [hc] at h
        simp only [Option.map_some, Option.some.injEq] at h
        subst h
        obtain ⟨a, ha, he⟩ := List.mem_filterMap.1 hl
        cases a with
        | other => simp [LArg.str?] at he
        | str s =>
          simp only [LArg.str?, Option.some.injEq] at he
          subst he
          exact ⟨n, cs, rfl, c, hc, ha⟩
    · cases h

/-! ## `bind_ir` `QueryIR::Remove`: the binder-wide `removed_labels` -/

def recordRemoved (removed : List Name) : List RItem → List Name
  | [] => removed
  | it :: r => match removedNodeLabels it with
    | some ls => recordRemoved (addLabels removed ls) r
    | none => recordRemoved removed r

theorem mem_addLabels (acc ls : List Name) (l : Name) : l ∈ addLabels acc ls ↔ l ∈ acc ∨ l ∈ ls := by
  simp only [addLabels, List.mem_append, List.mem_filter]
  constructor
  · rintro (h | ⟨h, _⟩)
    · exact .inl h
    · exact .inr h
  · rintro (h | h)
    · exact .inl h
    · by_cases ha : l ∈ acc
      · exact .inl ha
      · exact .inr ⟨h, by simpa using ha⟩

theorem recordRemoved_mono (removed : List Name) (its : List RItem) (l : Name) (h : l ∈ removed) :
    l ∈ recordRemoved removed its := by
  induction its generalizing removed with
  | nil => exact h
  | cons it r ih =>
    simp only [recordRemoved]
    split
    · exact ih _ ((mem_addLabels _ _ _).2 (.inl h))
    · exact ih _ h

/-- After the REMOVE every label of every `n:L…` item is in `removed_labels`. -/
theorem recordRemoved_covers (removed : List Name) (its : List RItem) (it : RItem) (hit : it ∈ its)
    (ls : List Name) (h : removedNodeLabels it = some ls) (l : Name) (hl : l ∈ ls) :
    l ∈ recordRemoved removed its := by
  induction its generalizing removed with
  | nil => cases hit
  | cons i r ih =>
    rcases List.mem_cons.1 hit with e | e
    · subst e
      simp only [recordRemoved, h]
      exact recordRemoved_mono _ _ _ ((mem_addLabels _ _ _).2 (.inr hl))
    · simp only [recordRemoved]
      split
      · exact ih _ e
      · exact ih _ e

/-! ## `bind_call_body` (UNION): branches' removals reach the outer binder -/

def unionRemoved (outer : List Name) (branches : List (List Name)) : List Name :=
  branches.foldl addLabels outer

theorem unionRemoved_covers (outer : List Name) (branches : List (List Name)) (l : Name) :
    (l ∈ outer ∨ ∃ b ∈ branches, l ∈ b) → l ∈ unionRemoved outer branches := by
  induction branches generalizing outer with
  | nil => rintro (h | ⟨b, hb, _⟩); exact h; cases hb
  | cons b bs ih =>
    rintro (h | ⟨c, hc, hl⟩)
    · exact ih _ (.inl ((mem_addLabels _ _ _).2 (.inl h)))
    · rcases List.mem_cons.1 hc with e | e
      · subst e; exact ih _ (.inl ((mem_addLabels _ _ _).2 (.inr hl)))
      · exact ih _ (.inr ⟨c, e, hl⟩)


/-! ## Label maps

`node_labels` and `reasserted_labels` (`HashMap<VarKey, OrderSet<ArcStr>>`) as association
lists: the first entry for a key wins, so an insert is a cons. A map read as a label set
(`get`) holds nothing for an absent key, as `get(k).is_some_and(|s| s.contains(l))` reads it. -/

abbrev LMap := List (VKey × List Name)

def LMap.get (m : LMap) (k : VKey) : List Name := (m.lookup k).getD []

theorem lookup_cons_eq {α : Type} [DecidableEq α] (k : α) (v : List Name) (t : List (α × List Name)) :
    ((k, v) :: t).lookup k = some v := by simp [List.lookup]

theorem lookup_cons_ne {α : Type} [DecidableEq α] (k a : α) (v : List Name) (t : List (α × List Name))
    (h : a ≠ k) : ((k, v) :: t).lookup a = t.lookup a := by
  have : (a == k) = false := by simpa using h
  simp [List.lookup, this]

theorem lookup_mapv (m : LMap) (f : VKey → List Name → List Name) (k : VKey) :
    (m.map fun p => (p.1, f p.1 p.2)).lookup k = (m.lookup k).map (f k) := by
  induction m with
  | nil => rfl
  | cons p t ih =>
    obtain ⟨a, b⟩ := p
    by_cases h : k = a
    · subst h; simp
    · simp only [List.map_cons]
      rw [lookup_cons_ne _ _ _ _ h, lookup_cons_ne _ _ _ _ h, ih]

theorem get_mapv (m : LMap) (f : VKey → List Name → List Name) (k : VKey) (hf : f k [] = []) :
    LMap.get (m.map fun p => (p.1, f p.1 p.2)) k = f k (m.get k) := by
  simp only [LMap.get, lookup_mapv]
  cases m.lookup k <;> simp [hf]

theorem get_cons_eq (k : VKey) (v : List Name) (t : LMap) : LMap.get ((k, v) :: t) k = v := by
  simp [LMap.get]

theorem get_cons_ne (k a : VKey) (v : List Name) (t : LMap) (h : a ≠ k) :
    LMap.get ((k, v) :: t) a = t.get a := by
  simp [LMap.get, lookup_cons_ne _ _ _ _ h]

/-! ## `record_removed_labels` and the `bind_ir` `QueryIR::Remove` arm -/

/-- `record_removed_labels`: no variable holds `ls` any more, whatever a clause wrote earlier:
strip them from every `reasserted_labels` entry and add them to `removed_labels`. -/
def recordRemovedLabels (re : LMap) (removed ls : List Name) : LMap × List Name :=
  (re.map fun p => (p.1, p.2.filter fun l => !ls.contains l), addLabels removed ls)

theorem recordRemovedLabels_get (re : LMap) (removed ls : List Name) (k : VKey) :
    (recordRemovedLabels re removed ls).1.get k = (re.get k).filter fun l => !ls.contains l :=
  get_mapv re (fun _ v => v.filter fun l => !ls.contains l) k rfl

/-- After `REMOVE n:L` no variable is recorded as holding `L` again. -/
theorem recordRemovedLabels_clears (re : LMap) (removed ls : List Name) (k : VKey) (l : Name)
    (hl : l ∈ ls) : l ∉ (recordRemovedLabels re removed ls).1.get k := by
  rw [recordRemovedLabels_get, List.mem_filter]
  simp [hl]

theorem recordRemovedLabels_removed (re : LMap) (removed ls : List Name) :
    (recordRemovedLabels re removed ls).2 = addLabels removed ls := rfl

/-- `bind_ir` `QueryIR::Remove`: `record_removed_labels` for each `n:L…` item. -/
def removeArm (re : LMap) (removed : List Name) : List RItem → LMap × List Name
  | [] => (re, removed)
  | it :: r => match removedNodeLabels it with
    | some ls => removeArm (recordRemovedLabels re removed ls).1 (recordRemovedLabels re removed ls).2 r
    | none => removeArm re removed r

theorem removeArm_removed (re : LMap) (removed : List Name) (its : List RItem) :
    (removeArm re removed its).2 = recordRemoved removed its := by
  induction its generalizing re removed with
  | nil => rfl
  | cons it r ih =>
    simp only [removeArm, recordRemoved]
    split <;> simp [ih, recordRemovedLabels_removed]

theorem removeArm_sub (re : LMap) (removed : List Name) (its : List RItem) (k : VKey) (l : Name)
    (h : l ∈ (removeArm re removed its).1.get k) : l ∈ re.get k := by
  induction its generalizing re removed with
  | nil => exact h
  | cons it r ih =>
    simp only [removeArm] at h
    split at h
    · have := ih _ _ h
      rw [recordRemovedLabels_get, List.mem_filter] at this
      exact this.1
    · exact ih _ _ h

/-- After the REMOVE no variable is recorded as holding a label any item removed. -/
theorem removeArm_clears (re : LMap) (removed : List Name) (its : List RItem) (it : RItem)
    (hit : it ∈ its) (ls : List Name) (h : removedNodeLabels it = some ls) (l : Name) (hl : l ∈ ls)
    (k : VKey) : l ∉ (removeArm re removed its).1.get k := by
  induction its generalizing re removed with
  | nil => cases hit
  | cons i r ih =>
    rcases List.mem_cons.1 hit with e | e
    · subst e
      intro hm
      simp only [removeArm, h] at hm
      exact recordRemovedLabels_clears re removed ls k l hl (removeArm_sub _ _ _ _ _ hm)
    · simp only [removeArm]
      split
      · exact ih _ _ e
      · exact ih _ _ e

/-- `bind_call_body` (UNION): each branch's `removed_labels` goes through
`record_removed_labels` of the outer binder. -/
def unionRecord (re : LMap) (removed : List Name) (branches : List (List Name)) : LMap × List Name :=
  branches.foldl (fun p b => recordRemovedLabels p.1 p.2 b) (re, removed)

theorem unionRecord_removed (re : LMap) (removed : List Name) (bs : List (List Name)) :
    (unionRecord re removed bs).2 = unionRemoved removed bs := by
  induction bs generalizing re removed with
  | nil => rfl
  | cons b r ih => exact ih _ _

theorem unionRecord_sub (re : LMap) (removed : List Name) (bs : List (List Name)) (k : VKey)
    (l : Name) (h : l ∈ (unionRecord re removed bs).1.get k) : l ∈ re.get k := by
  induction bs generalizing re removed with
  | nil => exact h
  | cons b r ih =>
    have := ih (recordRemovedLabels re removed b).1 (recordRemovedLabels re removed b).2 h
    rw [recordRemovedLabels_get, List.mem_filter] at this
    exact this.1

/-- A label any UNION branch removed is held by no variable after the UNION (#3457). -/
theorem unionRecord_clears (re : LMap) (removed : List Name) (bs : List (List Name))
    (b : List Name) (hb : b ∈ bs) (l : Name) (hl : l ∈ b) (k : VKey) :
    l ∉ (unionRecord re removed bs).1.get k := by
  induction bs generalizing re removed with
  | nil => cases hb
  | cons c r ih =>
    rcases List.mem_cons.1 hb with e | e
    · subst e
      intro hm
      exact recordRemovedLabels_clears re removed b k l hl (unionRecord_sub _ _ r k l hm)
    · exact ih _ _ e

/-! ## `carry_node_labels` -/

/-- The labels a variable holds without the removed ones (`held_node_labels`, per entry). -/
def heldLabels (removed acc : List Name) : List Name := acc.filter (fun l => !removed.contains l)

/-- The labels `carry_node_labels` gives the projected variable: its source's accumulated set
minus the removed labels, except those the source regained after the REMOVE (`re`, its
`reasserted_labels` entry). -/
def carriedLabels (removed re acc : List Name) : List Name :=
  acc.filter (fun l => !removed.contains l || re.contains l)

/-- `carry_node_labels from to`: nothing without a `node_labels` entry for `src`; else `dst` gets
the carried labels and, if `src` has a `reasserted_labels` entry, the part of it carried. -/
def carryNodeLabels (nl re : LMap) (removed : List Name) (src dst : VKey) : LMap × LMap :=
  match nl.lookup src with
  | none => (nl, re)
  | some ls =>
    let held := carriedLabels removed (re.get src) ls
    ((dst, held) :: nl,
     match re.lookup src with
     | some r => (dst, r.filter fun l => held.contains l) :: re
     | none => re)

theorem carry_dst (nl re : LMap) (removed : List Name) (src dst : VKey) (ls : List Name)
    (h : nl.lookup src = some ls) :
    (carryNodeLabels nl re removed src dst).1.lookup dst = some (carriedLabels removed (re.get src) ls) := by
  simp [carryNodeLabels, h]

theorem carry_none (nl re : LMap) (removed : List Name) (src dst : VKey) (h : nl.lookup src = none) :
    carryNodeLabels nl re removed src dst = (nl, re) := by
  simp [carryNodeLabels, h]

/-- The reasserted labels `dst` gets: the source's, as far as they were carried. -/
theorem carry_re_dst (nl re : LMap) (removed : List Name) (src dst : VKey) (ls r : List Name)
    (h : nl.lookup src = some ls) (hr : re.lookup src = some r) :
    (carryNodeLabels nl re removed src dst).2.get dst =
      r.filter fun l => (carriedLabels removed r ls).contains l := by
  simp [carryNodeLabels, h, hr, LMap.get]

theorem mem_heldLabels (removed acc : List Name) (l : Name) :
    l ∈ heldLabels removed acc ↔ l ∈ acc ∧ l ∉ removed := by
  simp [heldLabels]

theorem mem_carriedLabels (removed re acc : List Name) (l : Name) :
    l ∈ carriedLabels removed re acc ↔ l ∈ acc ∧ (l ∉ removed ∨ l ∈ re) := by
  unfold carriedLabels
  rw [List.mem_filter]
  by_cases h : l ∈ removed <;> by_cases h' : l ∈ re <;> simp [h, h']

/-- Without a regained label the carry is the accumulated set minus the removed labels. -/
theorem carriedLabels_nil (removed acc : List Name) : carriedLabels removed [] acc = heldLabels removed acc := by
  simp [carriedLabels, heldLabels]

/-- Without a REMOVE the carry copies the set as before #3457. -/
theorem heldLabels_nil (acc : List Name) : heldLabels [] acc = acc := by simp [heldLabels]

theorem carriedLabels_no_remove (re acc : List Name) : carriedLabels [] re acc = acc := by
  simp [carriedLabels]

/-! ## `held_node_labels` -/

def heldNodeLabels (removed : List Name) (nl : LMap) : LMap :=
  nl.map fun p => (p.1, heldLabels removed p.2)

theorem lookup_heldNodeLabels (removed : List Name) (nl : LMap) (k : VKey) :
    (heldNodeLabels removed nl).lookup k = (nl.lookup k).map (heldLabels removed) :=
  lookup_mapv nl (fun _ v => heldLabels removed v) k

/-! ## `label_held` (the MERGE arm of `bind_ir`) -/

/-- `label_held key accumulated label`: `label` is in the accumulated set and either no REMOVE
stripped it or the variable regained it since (`reasserted_labels[key]`). -/
def labelHeld (removed : List Name) (re : LMap) (k : VKey) (acc : List Name) (l : Name) : Bool :=
  acc.contains l && (!removed.contains l || (re.get k).contains l)

/-- `label_held` accepts exactly the labels `carry_node_labels` would carry. -/
theorem labelHeld_iff (removed : List Name) (re : LMap) (k : VKey) (acc : List Name) (l : Name) :
    labelHeld removed re k acc l = true ↔ l ∈ carriedLabels removed (re.get k) acc := by
  rw [mem_carriedLabels]
  by_cases h : l ∈ removed <;> by_cases h' : l ∈ re.get k <;> simp [labelHeld, h, h']

/-- Without a REMOVE, `label_held` is the pre-#3457 `existing_labels.contains(label)`. -/
theorem labelHeld_no_remove (re : LMap) (k : VKey) (acc : List Name) (l : Name) :
    labelHeld [] re k acc l = acc.contains l := by simp [labelHeld]

/-- A removed label the variable did not regain is not held. -/
theorem labelHeld_removed (removed : List Name) (re : LMap) (k : VKey) (acc : List Name)
    (l : Name) (hr : l ∈ removed) (hre : l ∉ re.get k) : labelHeld removed re k acc l = false := by
  simp [labelHeld, hr, hre]

/-- A label that is not accumulated is never held. -/
theorem labelHeld_acc (removed : List Name) (re : LMap) (k : VKey) (acc : List Name) (l : Name)
    (h : labelHeld removed re k acc l = true) : l ∈ acc :=
  ((mem_carriedLabels _ _ _ _).1 ((labelHeld_iff _ _ _ _ _).1 h)).1

theorem labelHeld_examples :
    labelHeld ["A"] [] (0, 0) ["A"] "A" = false ∧
    labelHeld ["A"] [((0, 0), ["A"])] (0, 0) ["A"] "A" = true ∧
    labelHeld ["A"] [] (0, 0) ["A", "B"] "B" = true := by decide

/-! ## `label_snapshot`, `restore_labels`, `keep_only_body_removals` -/

/-- The binder's label state: `node_labels`, `reasserted_labels`, `removed_labels`. -/
structure LSt where
  nl : LMap
  re : LMap
  removed : List Name

/-- `label_snapshot`. -/
def LSt.snapshot (s : LSt) : LMap × LMap := (s.nl, s.re)

/-- `restore_labels`. -/
def LSt.restore (s : LSt) (snap : LMap × LMap) : LSt := { s with nl := snap.1, re := snap.2 }

/-- A clause-local binding (OPTIONAL MATCH, a pattern predicate) leaves `node_labels` and
`reasserted_labels` as they were, and keeps any removal. -/
theorem restore_snapshot (s t : LSt) :
    t.restore s.snapshot = { nl := s.nl, re := s.re, removed := t.removed } := rfl

theorem restore_snapshot_self (s : LSt) : s.restore s.snapshot = s := rfl

/-- `keep_only_body_removals`, on one `node_labels` entry: with an entry in `before` it keeps
the labels `before` had and those not removed. -/
def keepNl (before : LMap) (removed : List Name) (k : VKey) (v : List Name) : List Name :=
  match before.lookup k with
  | none => v
  | some b => v.filter fun l => b.contains l || !removed.contains l

/-- `keep_only_body_removals before`: a `reasserted_labels` entry keeps only what `before` had,
a `node_labels` entry goes through `keepNl`. -/
def LSt.keepOnly (s : LSt) (before : LMap × LMap) : LSt :=
  { s with
    re := s.re.map fun p => (p.1, p.2.filter fun l => (before.2.get p.1).contains l)
    nl := s.nl.map fun p => (p.1, keepNl before.1 s.removed p.1 p.2) }

theorem keepOnly_re (s : LSt) (before : LMap × LMap) (k : VKey) :
    (s.keepOnly before).re.get k = (s.re.get k).filter fun l => (before.2.get k).contains l :=
  get_mapv s.re (fun k v => v.filter fun l => (before.2.get k).contains l) k rfl

theorem keepOnly_nl (s : LSt) (before : LMap × LMap) (k : VKey) :
    (s.keepOnly before).nl.lookup k = (s.nl.lookup k).map (keepNl before.1 s.removed k) :=
  lookup_mapv s.nl (keepNl before.1 s.removed) k

/-! ## `with_node_labels_rolled_back` -/

/-- After `bind`, put a map back as it was; with `keep_new`, entries of keys not in scope
before the call are kept where the snapshot has none (`or_insert`). -/
def rolledBack (keepNew : Bool) (inScope : List VKey) (saved after : LMap) : LMap :=
  if keepNew then saved ++ after.filter (fun p => !inScope.contains p.1) else saved

theorem lookup_append_or (a b : LMap) (k : VKey) : (a ++ b).lookup k = (a.lookup k).or (b.lookup k) := by
  induction a with
  | nil => simp
  | cons p t ih =>
    obtain ⟨x, v⟩ := p
    by_cases h : k = x
    · subst h; simp
    · simp only [List.cons_append]; rw [lookup_cons_ne _ _ _ _ h, lookup_cons_ne _ _ _ _ h, ih]

theorem lookup_filter_scope (m : LMap) (inScope : List VKey) (k : VKey) :
    (m.filter fun p => !inScope.contains p.1).lookup k = if k ∈ inScope then none else m.lookup k := by
  induction m with
  | nil => split <;> rfl
  | cons p t ih =>
    obtain ⟨x, v⟩ := p
    by_cases hx : x ∈ inScope
    · have hf : (!inScope.contains x) = false := by simp [hx]
      rw [List.filter_cons, hf]
      simp only [Bool.false_eq_true, ↓reduceIte]
      rw [ih]
      by_cases h : k = x
      · subst h; simp [hx]
      · rw [lookup_cons_ne _ _ _ _ h]
    · have hf : (!inScope.contains x) = true := by simp [hx]
      rw [List.filter_cons, hf]
      simp only [↓reduceIte]
      by_cases h : k = x
      · subst h; simp [hx]
      · rw [lookup_cons_ne _ _ _ _ h, lookup_cons_ne _ _ _ _ h, ih]

/-- An in-scope key gets its saved entry back, in both maps; with `keep_new` a new key keeps what
`bind` gave it unless the snapshot had one. -/
theorem rolledBack_lookup (keepNew : Bool) (inScope : List VKey) (saved after : LMap) (k : VKey) :
    (rolledBack keepNew inScope saved after).lookup k =
      if keepNew ∧ k ∉ inScope then (saved.lookup k).or (after.lookup k) else saved.lookup k := by
  cases keepNew
  · simp [rolledBack]
  · simp only [rolledBack, ↓reduceIte, lookup_append_or, lookup_filter_scope, true_and]
    by_cases h : k ∈ inScope <;> simp [h]

/-- `with_node_labels_rolled_back` on the label state (a CREATE or a comprehension holds no
REMOVE, so `removed_labels` is left as `bind` left it). -/
def LSt.rollBack (keepNew : Bool) (inScope : List VKey) (saved : LMap × LMap) (s : LSt) : LSt :=
  { s with nl := rolledBack keepNew inScope saved.1 s.nl, re := rolledBack keepNew inScope saved.2 s.re }

theorem rollBack_inScope (keepNew : Bool) (inScope : List VKey) (saved : LMap × LMap) (s : LSt)
    (k : VKey) (hk : k ∈ inScope) :
    (s.rollBack keepNew inScope saved).nl.lookup k = saved.1.lookup k ∧
    (s.rollBack keepNew inScope saved).re.lookup k = saved.2.lookup k := by
  simp [LSt.rollBack, rolledBack_lookup, hk]

theorem rollBack_comprehension (inScope : List VKey) (saved : LMap × LMap) (s : LSt) :
    (s.rollBack false inScope saved).snapshot = saved := by
  simp [LSt.rollBack, LSt.snapshot, rolledBack]

/-! ## `written_labels` and `note_reasserted_labels` -/

/-- `written_labels`: the raw pattern's (alias, labels) occurrences (nodes, then each
relationship's two endpoints), merged per alias. -/
def writtenLabels (raw : List (Name × List Name)) : List (Name × List Name) :=
  raw.foldl (fun w p => (p.1, addLabels ((w.lookup p.1).getD []) p.2) :: w) []

theorem writtenLabels_foldl (raw : List (Name × List Name)) (w : List (Name × List Name)) (a l : Name) :
    l ∈ ((raw.foldl (fun w p => (p.1, addLabels ((w.lookup p.1).getD []) p.2) :: w) w).lookup a).getD [] ↔
      l ∈ (w.lookup a).getD [] ∨ ∃ ls, (a, ls) ∈ raw ∧ l ∈ ls := by
  induction raw generalizing w with
  | nil => simp
  | cons p r ih =>
    obtain ⟨x, ls⟩ := p
    rw [List.foldl_cons, ih]
    by_cases h : a = x
    · subst h
      simp only [lookup_cons_eq, Option.getD_some, mem_addLabels, List.mem_cons, Prod.mk.injEq, true_and]
      constructor
      · rintro ((h | h) | ⟨ls', h1, h2⟩)
        · exact .inl h
        · exact .inr ⟨ls, .inl rfl, h⟩
        · exact .inr ⟨ls', .inr h1, h2⟩
      · rintro (h | ⟨ls', (rfl | h1), h2⟩)
        · exact .inl (.inl h)
        · exact .inl (.inr h2)
        · exact .inr ⟨ls', h1, h2⟩
    · rw [lookup_cons_ne _ _ _ _ h]
      simp only [List.mem_cons, Prod.mk.injEq, h, false_and, false_or]

/-- A label is written for an alias iff one of the alias's occurrences in the raw pattern carries it. -/
theorem writtenLabels_mem (raw : List (Name × List Name)) (a l : Name) :
    l ∈ ((writtenLabels raw).lookup a).getD [] ↔ ∃ ls, (a, ls) ∈ raw ∧ l ∈ ls := by
  rw [writtenLabels, writtenLabels_foldl]; simp

/-- `note_reasserted_labels`: after a REMOVE, each bound node (key, raw alias) whose alias the
raw pattern writes gets the removed labels it writes in `reasserted_labels`. -/
def noteStep (removed : List Name) (written : List (Name × List Name)) (re : LMap)
    (n : VKey × Option Name) : LMap :=
  match n.2.bind (fun a => written.lookup a) with
  | none => re
  | some own => (n.1, addLabels (re.get n.1) (own.filter fun l => removed.contains l)) :: re

def noteReasserted (removed : List Name) (written : List (Name × List Name))
    (nodes : List (VKey × Option Name)) (re : LMap) : LMap :=
  if removed.isEmpty then re else nodes.foldl (noteStep removed written) re

theorem noteFold_mem (removed : List Name) (written : List (Name × List Name))
    (nodes : List (VKey × Option Name)) (re : LMap) (k : VKey) (l : Name) :
    l ∈ (nodes.foldl (noteStep removed written) re).get k ↔
      l ∈ re.get k ∨ ∃ n ∈ nodes, n.1 = k ∧ ∃ a own, n.2 = some a ∧ written.lookup a = some own ∧
        l ∈ own ∧ l ∈ removed := by
  induction nodes generalizing re with
  | nil => simp
  | cons n r ih =>
    rw [List.foldl_cons, ih]
    obtain ⟨key, al⟩ := n
    have step : l ∈ (noteStep removed written re (key, al)).get k ↔ l ∈ re.get k ∨
        (key = k ∧ ∃ a own, al = some a ∧ written.lookup a = some own ∧ l ∈ own ∧ l ∈ removed) := by
      simp only [noteStep]
      cases ha : al with
      | none => simp
      | some a =>
        cases hw : written.lookup a with
        | none => simp [hw]
        | some own =>
          simp only [Option.bind_some, hw]
          by_cases hk : k = key
          · subst hk
            rw [get_cons_eq, mem_addLabels, List.mem_filter]
            simp [hw]
          · rw [get_cons_ne _ _ _ _ hk]
            simp [Ne.symm hk]
    rw [step]
    constructor
    · rintro ((h | h) | ⟨m, hm, h⟩)
      · exact .inl h
      · exact .inr ⟨(key, al), .head _, h⟩
      · exact .inr ⟨m, .tail _ hm, h⟩
    · rintro (h | ⟨m, hm, h⟩)
      · exact .inl (.inl h)
      · rcases List.mem_cons.1 hm with e | e
        · subst e; exact .inl (.inr h)
        · exact .inr ⟨m, e, h⟩

/-- After `note_reasserted_labels` a variable holds as regained exactly what it held before plus
the removed labels the clause writes on one of its nodes. -/
theorem noteReasserted_mem (removed : List Name) (written : List (Name × List Name))
    (nodes : List (VKey × Option Name)) (re : LMap) (k : VKey) (l : Name) :
    l ∈ (noteReasserted removed written nodes re).get k ↔
      l ∈ re.get k ∨ ∃ n ∈ nodes, n.1 = k ∧ ∃ a own, n.2 = some a ∧ written.lookup a = some own ∧
        l ∈ own ∧ l ∈ removed := by
  unfold noteReasserted
  split
  · rename_i h
    have : removed = [] := List.isEmpty_iff.1 h
    subst this; simp
  · exact noteFold_mem _ _ _ _ _ _

/-! ## `bind_ir` `QueryIR::Set`: `SET n:L` after `REMOVE n:L` -/

/-- Each bound `SET v:ls` item: the removed labels among `ls` go into `node_labels` and
`reasserted_labels` of `v` (entries made only for such labels). -/
def setReassert (removed : List Name) (nl re : LMap) : List (VKey × List Name) → LMap × LMap
  | [] => (nl, re)
  | (k, ls) :: r =>
    let back := ls.filter fun l => removed.contains l
    if back = [] then setReassert removed nl re r
    else setReassert removed ((k, addLabels (nl.get k) back) :: nl) ((k, addLabels (re.get k) back) :: re) r

theorem setReassert_mono (removed : List Name) (nl re : LMap) (items : List (VKey × List Name))
    (k : VKey) (l : Name) :
    (l ∈ nl.get k → l ∈ (setReassert removed nl re items).1.get k) ∧
    (l ∈ re.get k → l ∈ (setReassert removed nl re items).2.get k) := by
  induction items generalizing nl re with
  | nil => exact ⟨id, id⟩
  | cons it r ih =>
    obtain ⟨x, ls⟩ := it
    simp only [setReassert]
    split
    · exact ih _ _
    · refine ⟨fun h => (ih _ _).1 ?_, fun h => (ih _ _).2 ?_⟩
      · by_cases hk : k = x
        · subst hk; rw [get_cons_eq, mem_addLabels]; exact .inl h
        · rw [get_cons_ne _ _ _ _ hk]; exact h
      · by_cases hk : k = x
        · subst hk; rw [get_cons_eq, mem_addLabels]; exact .inl h
        · rw [get_cons_ne _ _ _ _ hk]; exact h

/-- `SET v:L` with `L` removed: `v` holds `L` again in both maps. -/
theorem setReassert_mem (removed : List Name) (nl re : LMap) (items : List (VKey × List Name))
    (k : VKey) (ls : List Name) (hit : (k, ls) ∈ items) (l : Name) (hl : l ∈ ls) (hr : l ∈ removed) :
    l ∈ (setReassert removed nl re items).1.get k ∧ l ∈ (setReassert removed nl re items).2.get k := by
  induction items generalizing nl re with
  | nil => cases hit
  | cons it r ih =>
    obtain ⟨x, ms⟩ := it
    rcases List.mem_cons.1 hit with e | e
    · cases e
      simp only [setReassert]
      have hb : l ∈ ls.filter fun l => removed.contains l := List.mem_filter.2 ⟨hl, by simpa using hr⟩
      split
      · rename_i h; rw [h] at hb; cases hb
      · exact ⟨(setReassert_mono _ _ _ _ _ _).1 (by rw [get_cons_eq, mem_addLabels]; exact .inr hb),
          (setReassert_mono _ _ _ _ _ _).2 (by rw [get_cons_eq, mem_addLabels]; exact .inr hb)⟩
    · simp only [setReassert]
      split
      · exact ih _ _ e
      · exact ih _ _ e
/-! ## The guaranteed labels -/

/-- Labels the node is guaranteed to carry after the clauses (point-in-time). -/
def held (acc : List Name) : List LClause → List Name
  | [] => acc
  | .match_ ls :: r | .create ls :: r => held (acc ++ ls.filter (fun l => !acc.contains l)) r
  | .remove ls :: r => held (acc.filter (fun l => !ls.contains l)) r
  | .optMatch _ :: r | .predicate _ :: r | .comprehension _ :: r => held acc r

/-- The labels this variable's REMOVEs record (`bind_ir` QueryIR::Remove). -/
def removedIn : List LClause → List Name
  | [] => []
  | .remove ls :: r => ls ++ removedIn r
  | _ :: r => removedIn r

/-- **Property `StampedLabelsHeld`**: a label stamped onto a post-`WITH` MATCH node is one
that MATCH wrote or one the node still carries at that point. -/
def StampedLabelsHeld (stamp : List LClause → List Name → List Name) : Prop :=
  ∀ before own, ∀ l ∈ stamp before own, l ∈ own ∨ l ∈ held [] before

/-! ## `drop_removed_labels` and the stamp of `update_all_node_labels` -/

/-- `drop_removed_labels`, per bound node: keep a label unless it was removed and the clause
does not write it (`written`: the raw pattern's labels for the node's alias, `none` if the
alias is not in the raw pattern). Applied to the bound MATCH and MERGE patterns. -/
def dropLabels (removed : List Name) (written : Option (List Name)) (labels : List Name) :
    List Name :=
  labels.filter fun l => !removed.contains l || (written.map (·.contains l)).getD false

theorem dropLabels_nil (w : Option (List Name)) (labels : List Name) :
    dropLabels [] w labels = labels := by simp [dropLabels]

theorem dropLabels_sub (removed : List Name) (w : Option (List Name)) (labels : List Name)
    (l : Name) (h : l ∈ dropLabels removed w labels) : l ∈ labels :=
  (List.mem_filter.1 h).1

/-- A removed label survives only if the clause writes it. -/
theorem dropLabels_removed_written (removed : List Name) (w : Option (List Name))
    (labels : List Name) (l : Name) (h : l ∈ dropLabels removed w labels) (hr : l ∈ removed) :
    ∃ ws, w = some ws ∧ l ∈ ws := by
  have h2 := (List.mem_filter.1 h).2
  have hc : removed.contains l = true := List.contains_iff_mem.2 hr
  simp only [hc, Bool.not_true, Bool.false_or] at h2
  cases w with
  | none => simp at h2
  | some ws => exact ⟨ws, rfl, by simpa using h2⟩

/-- A label the clause writes is kept. -/
theorem dropLabels_keeps_written (removed : List Name) (ws labels : List Name) (l : Name)
    (h : l ∈ labels) (hw : l ∈ ws) : l ∈ dropLabels removed (some ws) labels := by
  simp only [dropLabels, List.mem_filter, h, true_and]
  simp [hw]

/-- `update_all_node_labels` on a CREATE/MERGE: the accumulated map as before while no label
was removed; else `held_node_labels`, merged into the clause's own labels. -/
def cmMap (removed : List Name) (nl : LMap) : LMap :=
  if removed.isEmpty then nl else heldNodeLabels removed nl

def cmStamp (removed : List Name) (nl : LMap) (n : VKey × List Name) : VKey × List Name :=
  updNode (cmMap removed nl) (!removed.isEmpty) n

theorem cmStamp_no_remove (nl : LMap) (n : VKey × List Name) :
    cmStamp [] nl n = updNode nl false n := rfl

theorem lookup_map_held (removed : List Name) (nl : LMap) (k : VKey) :
    (nl.map fun p => (p.1, heldLabels removed p.2)).lookup k =
      (nl.lookup k).map (heldLabels removed) := lookup_heldNodeLabels removed nl k

/-- Once a label was removed, a CREATE/MERGE node is stamped only with its own labels and
accumulated labels that were not removed. -/
theorem cmStamp_removed_own (removed : List Name) (nl : LMap)
    (n : VKey × List Name) (hne : removed ≠ []) (l : Name) (hl : l ∈ (cmStamp removed nl n).2)
    (hr : l ∈ removed) : l ∈ n.2 := by
  have hne' : removed.isEmpty = false := by cases removed <;> simp_all
  simp only [cmStamp, cmMap, hne', Bool.not_false, Bool.false_eq_true, ↓reduceIte, updNode,
    lookup_heldNodeLabels] at hl
  cases hk : nl.lookup n.1 with
  | none => simp only [hk, Option.map_none] at hl; exact hl
  | some acc =>
    simp only [hk, Option.map_some, mergedLabels, ↓reduceIte, List.mem_append,
      List.mem_filter] at hl
    rcases hl with h | ⟨h, _⟩
    · exact h
    · exact absurd hr ((mem_heldLabels _ _ _).1 h).2

/-- **MERGE after `REMOVE n:L`** (#3457): a removed label is stamped on a MERGE node only if
the MERGE writes it itself (`drop_removed_labels`, then the stamp), so
`MATCH (a:A), (b:B) REMOVE a:A MERGE (a)-[:R]->(b)` matches the existing edge. -/
theorem merge_removed_label_written (removed : List Name) (nl : LMap)
    (k : VKey) (w : Option (List Name)) (labels : List Name) (hne : removed ≠ []) (l : Name)
    (hl : l ∈ (cmStamp removed nl (k, dropLabels removed w labels)).2) (hr : l ∈ removed) :
    ∃ ws, w = some ws ∧ l ∈ ws :=
  dropLabels_removed_written removed w labels l
    (cmStamp_removed_own removed nl _ hne l hl hr) hr

theorem merge_after_remove_example :
    cmStamp ["A"] [((0, 0), ["A"])] ((0, 0), dropLabels ["A"] (some []) ["A"]) = ((0, 0), []) ∧
    cmStamp ["A"] [((1, 0), ["A"])] ((1, 0), dropLabels ["A"] (some ["A"]) ["A"]) =
      ((1, 0), ["A"]) := by decide

/-- `update_all_node_labels` on a MATCH node (`optional` for OPTIONAL MATCH): as before #3457
while no label was removed; else, like a CREATE/MERGE, `held_node_labels` merged into the
node's own labels. -/
def matchStamp (removed : List Name) (nl : LMap) (optional : Bool) (n : VKey × List Name) :
    VKey × List Name :=
  if removed.isEmpty then updNode nl optional n else cmStamp removed nl n

theorem matchStamp_no_remove (nl : LMap) (o : Bool) (n : VKey × List Name) :
    matchStamp [] nl o n = updNode nl o n := rfl

/-- **MATCH after `REMOVE n:L`** (#3457): the MATCH arm's `drop_removed_labels` and the stamp
leave a removed label on a MATCH node only if the MATCH writes it. -/
theorem match_removed_label_written (removed : List Name) (nl : LMap) (o : Bool)
    (k : VKey) (w : Option (List Name)) (labels : List Name) (hne : removed ≠ []) (l : Name)
    (hl : l ∈ (matchStamp removed nl o (k, dropLabels removed w labels)).2) (hr : l ∈ removed) :
    ∃ ws, w = some ws ∧ l ∈ ws := by
  have hne' : removed.isEmpty = false := by cases removed <;> simp_all
  simp only [matchStamp, hne', Bool.false_eq_true, ↓reduceIte] at hl
  exact merge_removed_label_written removed nl k w labels hne l hl hr

/-! ## One node variable through the query

The binder's label state for one variable `v` (`VS`: `node_labels[v]`, `reasserted_labels[v]`
and the binder-wide `removed_labels`) against the labels its node is guaranteed to carry
(`held`, point-in-time). `VStep` are the clauses that touch them: the `LClause`s on `v`, `SET v:L`,
a REMOVE through another name or of another node (`removeOther`: the binder records it the same
way), a FOREACH body and a projection (`WITH v`, a `CALL {}` import: `carry_node_labels`).
A FOREACH body holds only updating clauses, and a CREATE/MERGE in it cannot add labels to a bound
variable, so on `v` it is SET/REMOVE (`FB`); nested FOREACH bodies are not modelled. A MERGE
that writes labels on a bound `v` is not modelled either: it is accepted only when `node_labels`
already lists them (the redeclaration check in `bind_ir`), and does not give the node the
labels when it creates the path. -/

inductive FB
  | set (ls : List Name)
  | remove (ls : List Name)
  | removeOther (ls : List Name)
  deriving Repr, DecidableEq

inductive VStep
  | base (c : LClause)
  | set (ls : List Name)
  | removeOther (ls : List Name)
  | foreach (body : List FB)
  | with_
  deriving Repr

structure VS where
  bound : Bool
  acc : Option (List Name)
  re : List Name
  removed : List Name
  deriving Repr, DecidableEq

def VS.init : VS := ⟨false, none, [], []⟩

def VS.accL (s : VS) : List Name := s.acc.getD []

/-- A MATCH or CREATE writing `ls` on `v`: `bind_graph` extends `node_labels[v]` and
`note_reasserted_labels` records the removed labels among them. -/
def VS.write (s : VS) (ls : List Name) : VS :=
  { s with bound := true, acc := some (addLabels s.accL ls),
           re := if s.removed.isEmpty then s.re else addLabels s.re (ls.filter fun l => s.removed.contains l) }

/-- `record_removed_labels ls`, seen from `v`. -/
def VS.recordRemoved (s : VS) (ls : List Name) : VS :=
  { s with re := s.re.filter (fun l => !ls.contains l), removed := addLabels s.removed ls }

/-- The `QueryIR::Set` arm on `SET v:ls` (`setReassert`). -/
def VS.setL (s : VS) (ls : List Name) : VS :=
  if (ls.filter fun l => s.removed.contains l) = [] then s else
  { s with acc := some (addLabels s.accL (ls.filter fun l => s.removed.contains l)),
           re := addLabels s.re (ls.filter fun l => s.removed.contains l) }

/-- The `LClause`s: OPTIONAL MATCH and predicates restore the label snapshot, a CREATE of a
bound variable is rolled back (`with_node_labels_rolled_back(true, …)`), a comprehension too. -/
def VS.stepBase (s : VS) : LClause → VS
  | .match_ ls => s.write ls
  | .create ls => if s.bound then s else s.write ls
  | .optMatch _ => { s with bound := true }
  | .predicate _ | .comprehension _ => s
  | .remove ls => s.recordRemoved ls

def VS.stepFB (s : VS) : FB → VS
  | .set ls => s.setL ls
  | .remove ls | .removeOther ls => s.recordRemoved ls

/-- `keep_only_body_removals` for `v`, `s0` the snapshot before the body (`LSt.keepOnly`). -/
def VS.keepOnly (s0 s1 : VS) : VS :=
  { s1 with re := s1.re.filter (fun l => s0.re.contains l),
            acc := match s0.acc with
              | none => s1.acc
              | some b => s1.acc.map (List.filter fun l => b.contains l || !s1.removed.contains l) }

/-- `carry_node_labels` onto the projected variable (`carryNodeLabels`). -/
def VS.carry (s : VS) : VS :=
  { s with bound := true, acc := s.acc.map (carriedLabels s.removed s.re),
           re := s.re.filter (fun l => ((s.acc.map (carriedLabels s.removed s.re)).getD []).contains l) }

def VS.step (s : VS) : VStep → VS
  | .base c => s.stepBase c
  | .set ls => s.setL ls
  | .removeOther ls => s.recordRemoved ls
  | .foreach b => VS.keepOnly s (b.foldl VS.stepFB s)
  | .with_ => s.carry

def VS.run (s : VS) (cs : List VStep) : VS := cs.foldl VS.step s

/-- The labels the node is guaranteed to carry. A FOREACH body may run zero times or more; it
only adds and strips fixed label sets, so running it twice is running it once, and what is
guaranteed after it is what holds both before and after one run. -/
def heldFB (h : List Name) : FB → List Name
  | .set ls => addLabels h ls
  | .remove ls => h.filter (fun l => !ls.contains l)
  | .removeOther _ => h

def heldR (h : List Name) : VStep → List Name
  | .base c => held h [c]
  | .set ls => addLabels h ls
  | .removeOther _ | .with_ => h
  | .foreach b => (b.foldl heldFB h).filter (fun l => h.contains l)

def heldAll (h : List Name) (cs : List VStep) : List Name := cs.foldl heldR h

/-- The invariant: a label `node_labels[v]` lists and that was not removed, or that `v`
regained, is held; what `v` regained is listed. -/
def VS.Inv (s : VS) (h : List Name) : Prop :=
  (∀ l, l ∈ s.accL → (l ∉ s.removed ∨ l ∈ s.re) → l ∈ h) ∧ (∀ l ∈ s.re, l ∈ s.accL)

theorem Inv_mono (s : VS) (h h' : List Name) (hs : s.Inv h) (hh : ∀ l ∈ h, l ∈ h') : s.Inv h' :=
  ⟨fun l a b => hh l (hs.1 l a b), hs.2⟩

theorem mem_filter_not (ls xs : List Name) (l : Name) :
    l ∈ xs.filter (fun l => !ls.contains l) ↔ l ∈ xs ∧ l ∉ ls := by
  simp [List.mem_filter]

theorem mem_filter_in (ls xs : List Name) (l : Name) :
    l ∈ xs.filter (fun l => ls.contains l) ↔ l ∈ xs ∧ l ∈ ls := by
  simp [List.mem_filter]

theorem write_Inv (s : VS) (h ls : List Name) (hs : s.Inv h) : (s.write ls).Inv (addLabels h ls) := by
  have hre : ∀ l, l ∈ (s.write ls).re → l ∈ s.re ∨ l ∈ ls := by
    intro l hl
    simp only [VS.write] at hl
    split at hl
    · exact .inl hl
    · rcases (mem_addLabels _ _ _).1 hl with h1 | h1
      · exact .inl h1
      · exact .inr (List.mem_filter.1 h1).1
  refine ⟨fun l hl hc => ?_, fun l hl => ?_⟩
  · simp only [VS.write, VS.accL, Option.getD_some] at hl
    rcases (mem_addLabels _ _ _).1 hl with ha | ha
    · by_cases hls : l ∈ ls
      · exact (mem_addLabels _ _ _).2 (.inr hls)
      · refine (mem_addLabels _ _ _).2 (.inl (hs.1 l ha ?_))
        rcases hc with hc | hc
        · exact .inl hc
        · exact .inr ((hre l hc).resolve_right hls)
    · exact (mem_addLabels _ _ _).2 (.inr ha)
  · simp only [VS.write, VS.accL, Option.getD_some]
    rcases hre l hl with h1 | h1
    · exact (mem_addLabels _ _ _).2 (.inl (hs.2 l h1))
    · exact (mem_addLabels _ _ _).2 (.inr h1)

theorem recordRemoved_Inv (s : VS) (h ls : List Name) (hs : s.Inv h) :
    (s.recordRemoved ls).Inv h ∧ (s.recordRemoved ls).Inv (h.filter fun l => !ls.contains l) := by
  have key : ∀ l, l ∈ (s.recordRemoved ls).accL → (l ∉ (s.recordRemoved ls).removed ∨
      l ∈ (s.recordRemoved ls).re) → l ∈ h ∧ l ∉ ls := by
    intro l ha hc
    simp only [VS.recordRemoved, VS.accL, mem_addLabels, not_or, mem_filter_not] at ha hc
    rcases hc with ⟨h1, h2⟩ | ⟨h1, h2⟩
    · exact ⟨hs.1 l ha (.inl h1), h2⟩
    · exact ⟨hs.1 l ha (.inr h1), h2⟩
  have h2 : ∀ l ∈ (s.recordRemoved ls).re, l ∈ (s.recordRemoved ls).accL := by
    intro l hl
    simp only [VS.recordRemoved, mem_filter_not] at hl
    exact hs.2 l hl.1
  exact ⟨⟨fun l a b => (key l a b).1, h2⟩,
    ⟨fun l a b => (mem_filter_not _ _ _).2 (key l a b), h2⟩⟩

theorem setL_Inv (s : VS) (h ls : List Name) (hs : s.Inv h) : (s.setL ls).Inv (addLabels h ls) := by
  unfold VS.setL
  split
  · exact Inv_mono _ _ _ hs (fun l hl => (mem_addLabels _ _ _).2 (.inl hl))
  · refine ⟨fun l hl hc => ?_, fun l hl => ?_⟩
    · simp only [VS.accL, Option.getD_some, mem_addLabels, mem_filter_in] at hl hc
      rcases hl with ha | ⟨hb, _⟩
      · rcases hc with hc | hc | ⟨hb, _⟩
        · exact (mem_addLabels _ _ _).2 (.inl (hs.1 l ha (.inl hc)))
        · exact (mem_addLabels _ _ _).2 (.inl (hs.1 l ha (.inr hc)))
        · exact (mem_addLabels _ _ _).2 (.inr hb)
      · exact (mem_addLabels _ _ _).2 (.inr hb)
    · simp only [VS.accL, Option.getD_some, mem_addLabels] at hl ⊢
      rcases hl with h1 | h1
      · exact .inl (hs.2 l h1)
      · exact .inr h1

theorem stepFB_Inv (s : VS) (h : List Name) (b : FB) (hs : s.Inv h) :
    (s.stepFB b).Inv (heldFB h b) := by
  cases b with
  | set ls => exact setL_Inv s h ls hs
  | remove ls => exact (recordRemoved_Inv s h ls hs).2
  | removeOther ls => exact (recordRemoved_Inv s h ls hs).1

/-- What a FOREACH body adds to `node_labels[v]` was removed: SET lists only removed labels. -/
theorem stepFB_facts (s : VS) (b : FB) :
    (∀ l ∈ (s.stepFB b).accL, l ∈ s.accL ∨ l ∈ (s.stepFB b).removed) ∧
    (∀ l ∈ s.removed, l ∈ (s.stepFB b).removed) ∧
    ((s.stepFB b).acc = none → s.acc = none) := by
  cases b with
  | set ls =>
    simp only [VS.stepFB, VS.setL]
    split
    · exact ⟨fun l hl => .inl hl, fun _ h => h, id⟩
    · refine ⟨fun l hl => ?_, fun _ h => h, by simp⟩
      simp only [VS.accL, Option.getD_some, mem_addLabels, mem_filter_in] at hl
      rcases hl with h1 | h1
      · exact .inl h1
      · exact .inr h1.2
  | remove ls | removeOther ls =>
    exact ⟨fun l hl => .inl hl, fun l h => (mem_addLabels _ _ _).2 (.inl h), id⟩

theorem runFB_facts (s : VS) (h : List Name) (body : List FB) (hs : s.Inv h) :
    (body.foldl VS.stepFB s).Inv (body.foldl heldFB h) ∧
    (∀ l ∈ (body.foldl VS.stepFB s).accL, l ∈ s.accL ∨ l ∈ (body.foldl VS.stepFB s).removed) ∧
    (∀ l ∈ s.removed, l ∈ (body.foldl VS.stepFB s).removed) := by
  induction body generalizing s h with
  | nil => exact ⟨hs, fun l hl => .inl hl, fun _ h => h⟩
  | cons b r ih =>
    simp only [List.foldl_cons]
    obtain ⟨i1, i2, i3⟩ := ih (s.stepFB b) (heldFB h b) (stepFB_Inv s h b hs)
    obtain ⟨f1, f3, _⟩ := stepFB_facts s b
    refine ⟨i1, fun l hl => ?_, fun l hl => i3 l (f3 l hl)⟩
    rcases i2 l hl with h1 | h1
    · rcases f1 l h1 with h2 | h2
      · exact .inl h2
      · exact .inr (i3 l h2)
    · exact .inr h1

theorem keepOnly_Inv (s0 s1 : VS) (h0 h1 : List Name) (hs0 : s0.Inv h0) (hs1 : s1.Inv h1)
    (hadd : ∀ l ∈ s1.accL, l ∈ s0.accL ∨ l ∈ s1.removed) (hrem : ∀ l ∈ s0.removed, l ∈ s1.removed) :
    (VS.keepOnly s0 s1).Inv (h1.filter fun l => h0.contains l) := by
  have hacc : ∀ l, l ∈ (VS.keepOnly s0 s1).accL ↔ l ∈ s1.accL ∧
      (s0.acc = none ∨ l ∈ s0.accL ∨ l ∉ s1.removed) := by
    intro l
    simp only [VS.keepOnly, VS.accL]
    cases h : s0.acc with
    | none => simp
    | some b =>
      cases h' : s1.acc with
      | none => simp
      | some a => simp [List.mem_filter]
  have hre : ∀ l, l ∈ (VS.keepOnly s0 s1).re ↔ l ∈ s1.re ∧ l ∈ s0.re := by
    intro l; simp [VS.keepOnly, List.mem_filter]
  refine ⟨fun l hl hc => ?_, fun l hl => ?_⟩
  · obtain ⟨ha1, _⟩ := (hacc l).1 hl
    have hrm : (VS.keepOnly s0 s1).removed = s1.removed := rfl
    rw [hrm, hre] at hc
    refine (mem_filter_in _ _ _).2 ⟨hs1.1 l ha1 (hc.imp id (·.1)), ?_⟩
    rcases hc with hc | hc
    · have ha0 : l ∈ s0.accL := (hadd l ha1).resolve_right hc
      exact hs0.1 l ha0 (.inl fun h => hc (hrem l h))
    · exact hs0.1 l (hs0.2 l hc.2) (.inr hc.2)
  · obtain ⟨r1, r0⟩ := (hre l).1 hl
    exact (hacc l).2 ⟨hs1.2 l r1, .inr (.inl (hs0.2 l r0))⟩

theorem carry_Inv (s : VS) (h : List Name) (hs : s.Inv h) : s.carry.Inv h := by
  have hacc : ∀ l, l ∈ s.carry.accL → l ∈ s.accL ∧ (l ∉ s.removed ∨ l ∈ s.re) := by
    intro l hl
    simp only [VS.carry, VS.accL] at hl
    cases ha : s.acc with
    | none => simp [ha] at hl
    | some a =>
      simp only [ha, Option.map_some, Option.getD_some, mem_carriedLabels] at hl
      simpa [VS.accL, ha] using hl
  refine ⟨fun l hl _ => ?_, fun l hl => ?_⟩
  · exact hs.1 l (hacc l hl).1 (hacc l hl).2
  · simp only [VS.carry, List.mem_filter, List.contains_iff_mem] at hl
    exact hl.2

/-- Every clause keeps the invariant against the node's guaranteed labels. -/
theorem step_Inv (s : VS) (h : List Name) (c : VStep) (hs : s.Inv h) : (s.step c).Inv (heldR h c) := by
  cases c with
  | base c =>
    cases c with
    | match_ ls => exact write_Inv s h ls hs
    | create ls =>
      simp only [VS.step, VS.stepBase, heldR, held]
      split
      · exact Inv_mono _ _ _ hs (fun l hl => (mem_addLabels _ _ _).2 (.inl hl))
      · exact write_Inv s h ls hs
    | optMatch _ => exact ⟨hs.1, hs.2⟩
    | predicate _ => exact hs
    | comprehension _ => exact hs
    | remove ls => exact (recordRemoved_Inv s h ls hs).2
  | set ls => exact setL_Inv s h ls hs
  | removeOther ls => exact (recordRemoved_Inv s h ls hs).1
  | foreach b =>
    obtain ⟨i1, i2, i3⟩ := runFB_facts s h b hs
    exact keepOnly_Inv s _ h _ hs i1 i2 i3
  | with_ => exact carry_Inv s h hs

theorem run_Inv (s : VS) (h : List Name) (cs : List VStep) (hs : s.Inv h) :
    (s.run cs).Inv (heldAll h cs) := by
  induction cs generalizing s h with
  | nil => exact hs
  | cons c r ih => exact ih _ _ (step_Inv s h c hs)

theorem init_Inv : VS.init.Inv [] := ⟨fun l hl => by simp [VS.init, VS.accL] at hl, fun l hl => by cases hl⟩

/-- After a projection `node_labels[v]` lists only labels the node holds: the redeclaration
check of a MERGE that writes them on `v` accepts a label only if `v` still carries it. -/
theorem carried_labels_held (cs : List VStep) (l : Name) (hl : l ∈ (VS.init.run (cs ++ [.with_])).accL) :
    l ∈ heldAll [] (cs ++ [.with_]) := by
  have hi := run_Inv VS.init [] (cs ++ [.with_]) init_Inv
  have hrun : VS.init.run (cs ++ [.with_]) = (VS.init.run cs).carry := by
    simp [VS.run, List.foldl_append, VS.step]
  rw [hrun] at hl hi
  refine hi.1 l hl ?_
  generalize VS.init.run cs = s at hl
  simp only [VS.carry, VS.accL] at hl ⊢
  cases ha : s.acc with
  | none => simp [ha] at hl
  | some a =>
    simp only [ha, Option.map_some, Option.getD_some, mem_carriedLabels] at hl
    rcases hl.2 with h | h
    · exact .inl h
    · refine .inr (List.mem_filter.2 ⟨h, ?_⟩)
      simp only [Option.map_some, Option.getD_some, List.contains_iff_mem, mem_carriedLabels]
      exact ⟨hl.1, .inr h⟩

/-! ## The stamp on a MATCH -/

/-- The stamp `update_all_node_labels` puts on `MATCH (v:own)` after the clauses `cs` (no
later clause): `bind_graph` gives the bound node `node_labels[v]` plus `own`, the MATCH arm's
`drop_removed_labels` drops the removed labels `own` does not write, and `matchStamp` stamps it
with the final `node_labels[v]`. -/
def stampAfter (cs : List VStep) (own : List Name) : List Name :=
  let s := VS.init.run cs
  let acc := addLabels s.accL own
  (matchStamp s.removed [((0, 0), acc)] false ((0, 0), dropLabels s.removed (some own) acc)).2

/-- A label stamped on a MATCH node is one that MATCH writes or one the node is guaranteed to
carry, whatever clauses (SET, REMOVE through other names, FOREACH bodies, projections) came
before. -/
theorem stampAfter_held (cs : List VStep) (own : List Name) (l : Name) (hl : l ∈ stampAfter cs own) :
    l ∈ own ∨ l ∈ heldAll [] cs := by
  have hi := run_Inv VS.init [] cs init_Inv
  simp only [stampAfter] at hl
  generalize VS.init.run cs = s at hi hl
  by_cases hlo : l ∈ own
  · exact .inl hlo
  suffices h : l ∈ s.accL ∧ l ∉ s.removed from .inr (hi.1 l h.1 (.inl h.2))
  cases he : s.removed.isEmpty
  · simp only [matchStamp, he, cmStamp, cmMap, Bool.false_eq_true, ↓reduceIte, Bool.not_false,
      updNode, lookup_heldNodeLabels, lookup_cons_eq, Option.map_some, mergedLabels,
      List.mem_append, List.mem_filter] at hl
    rcases hl with h1 | ⟨h1, _⟩
    · have h2 := (List.mem_filter.1 h1).2
      refine ⟨((mem_addLabels _ _ _).1 (dropLabels_sub _ _ _ _ h1)).resolve_right hlo, fun hr => ?_⟩
      simp [hlo] at h2
      exact h2 hr
    · have h4 := (mem_heldLabels _ _ _).1 h1
      exact ⟨((mem_addLabels _ _ _).1 h4.1).resolve_right hlo, h4.2⟩
  · have : s.removed = [] := List.isEmpty_iff.1 he
    simp only [matchStamp, he, ↓reduceIte, updNode, lookup_cons_eq, mergedLabels,
      Bool.false_eq_true, mem_addLabels] at hl
    exact ⟨hl.resolve_right hlo, by simp [this]⟩

/-! ## The stamp on the first MATCH after `WITH` (#3450) -/

theorem heldAll_base (h : List Name) (cs : List LClause) : heldAll h (cs.map .base) = held h cs := by
  induction cs generalizing h with
  | nil => rfl
  | cons c r ih =>
    simp only [List.map_cons, heldAll, List.foldl_cons, heldR] at ih ⊢
    rw [ih]
    cases c <;> rfl

/-- The stamp `update_all_node_labels` puts on the first MATCH after `WITH`: the variable's
clauses `before`, the removals of other names or nodes (`extra`), then the projection
(`carry_node_labels`) and the MATCH (`stampAfter`). -/
def rsStamp (before : List LClause) (own extra : List Name) : List Name :=
  stampAfter (before.map .base ++ [.removeOther extra, .with_]) own

/-- **#3457 fixes #3450 (binder half)**: whatever other variables removed (`extra`), the
stamp is held. -/
theorem rsStamp_held (extra : List Name) : StampedLabelsHeld (fun b o => rsStamp b o extra) := by
  intro before own l hl
  have := stampAfter_held _ own l hl
  simpa [heldAll, List.foldl_append, heldR, ← heldAll_base] using this

/-- The repro of #3450: `MATCH (a:A) REMOVE a:A WITH a MATCH (a)-[:R]->(b)` no longer stamps
`(a:A)` on the second MATCH (before #3457 the stamp was `["A"]`: 0 rows, C 1), and a label the
MATCH writes itself is still stamped. -/
theorem remove_label_dropped_across_with :
    rsStamp [.match_ ["A"], .remove ["A"]] [] [] = [] ∧
    rsStamp [.match_ ["A"], .remove ["A"]] ["A"] [] = ["A"] ∧
    held [] [.match_ ["A"], .remove ["A"]] = [] := by decide

/-- `WITH n AS a, n AS c REMOVE c:A WITH a MATCH (a)…`: the removal through the other name
(`extra`) drops the label too. -/
theorem remove_through_alias_dropped :
    rsStamp [.match_ ["A"]] [] ["A"] = [] := by decide

theorem run_base_no_remove (s : VS) (cs : List LClause) (hs : s.removed = []) (h : removedIn cs = []) :
    (s.run (cs.map .base)).accL = accumulateFrom s.bound s.accL cs ∧
    (s.run (cs.map .base)).removed = [] := by
  induction cs generalizing s with
  | nil => exact ⟨rfl, hs⟩
  | cons c r ih =>
    simp only [VS.run, List.map_cons, List.foldl_cons] at ih ⊢
    cases c with
    | match_ ls =>
      exact ih _ hs (by simpa [removedIn] using h)
    | create ls =>
      simp only [VS.step, VS.stepBase, accumulateFrom]
      cases hb : s.bound
      · exact ih _ hs (by simpa [removedIn] using h)
      · have := ih s hs (by simpa [removedIn] using h); rw [hb] at this; exact this
    | optMatch ls => exact ih _ hs (by simpa [removedIn] using h)
    | predicate ls => exact ih _ hs (by simpa [removedIn] using h)
    | comprehension ls => exact ih _ hs (by simpa [removedIn] using h)
    | remove ls =>
      simp only [removedIn, List.append_eq_nil_iff] at h
      have h2 := ih (s.recordRemoved ls) (by simp [VS.recordRemoved, hs, h.1, addLabels]) h.2
      simpa [VS.step, VS.stepBase, accumulateFrom, VS.recordRemoved, VS.accL] using h2

/-- Without a REMOVE the stamp is the accumulation as before #3457. -/
theorem stamp_no_remove (before : List LClause) (own : List Name) (h : removedIn before = []) :
    rsStamp before own [] = accumulate (accumulate [] before) [.match_ own] := by
  obtain ⟨h1, h2⟩ := run_base_no_remove VS.init before rfl h
  simp only [rsStamp, stampAfter, VS.run, List.foldl_append] at h1 h2 ⊢
  generalize List.foldl VS.step VS.init (List.map VStep.base before) = s at h1 h2
  have h1' : s.acc.getD [] = accumulateFrom false [] before := h1
  have hf : List.foldl VS.step s [.removeOther [], .with_] = (s.recordRemoved []).carry := rfl
  have hrm : (s.recordRemoved []).carry.removed = [] := by
    simp [VS.carry, VS.recordRemoved, h2, addLabels]
  have hac : (s.recordRemoved []).carry.acc.getD [] = s.acc.getD [] := by
    simp only [VS.carry, VS.recordRemoved, h2]
    cases s.acc <;> simp [addLabels, carriedLabels_no_remove]
  rw [hf, matchStamp, hrm]
  simp only [List.isEmpty_nil, ↓reduceIte, updNode, lookup_cons_eq, mergedLabels, Bool.false_eq_true, VS.accL, hac, h1',
    accumulate, accumulateFrom]

/-- The repros of #3457's tests, after `MATCH (a:A) REMOVE a:A`: `SET a:A` keeps `A` in
`node_labels[a]` across `WITH` (a later `MERGE (a:A)-[:R]->(b)` passes the redeclaration check;
the MATCH stamp still drops `A`, which only widens the scan); a FOREACH body that may not run
or a pattern comprehension does not give `A` back; a MATCH that writes `A` does; a later
REMOVE through another name undoes the SET; and without any of these `A` stays lost. -/
theorem reasserted_examples :
    (VS.init.run [.base (.match_ ["A"]), .base (.remove ["A"]), .set ["A"], .with_]).accL = ["A"] ∧
    heldAll [] [.base (.match_ ["A"]), .base (.remove ["A"]), .set ["A"], .with_] = ["A"] ∧
    stampAfter [.base (.match_ ["A"]), .base (.remove ["A"]), .set ["A"], .with_] [] = [] ∧
    (VS.init.run [.base (.match_ ["A"]), .base (.remove ["A"]), .foreach [.set ["A"]], .with_]).accL
      = [] ∧
    (VS.init.run [.base (.match_ ["A"]), .base (.remove ["A"]), .base (.comprehension ["A"]),
      .with_]).accL = [] ∧
    (VS.init.run [.base (.match_ ["A"]), .base (.remove ["A"]), .with_, .base (.match_ ["A"]),
      .with_]).accL = ["A"] ∧
    (VS.init.run [.base (.match_ ["A"]), .base (.remove ["A"]), .set ["A"], .removeOther ["A"],
      .with_]).accL = [] ∧
    (VS.init.run [.base (.match_ ["A"]), .base (.remove ["A"]), .with_]).accL = [] := by decide

end FalkorBinder
