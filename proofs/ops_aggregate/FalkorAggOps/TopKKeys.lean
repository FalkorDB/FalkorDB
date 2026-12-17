import FalkorAggOps.Ops

/-
`build_top_k` (sort.rs), sort-key fetch (#4012).

Before #4012 every active row evaluated every key tree with `ExprEval::eval`. Now, per batch,
`try_eval_batch_property` (eval.rs) runs once per key tree. For a `var.attr` over a node column
it bulk-fetches the attribute for every active row (`materialize_node_property_values`) and
classifies it with `classify_join_keys` (`classify_numeric(_, true, FloatLane::None)`, plus a
`NullBitmap`); for any other tree it returns `None`. Row `pos`'s key is then `Null` where the bitmap
says null, else `Column::get(pos)`, and the per-row `eval` for a `None` tree.

Proven: that key is the key the per-row evaluation gives (`keyAt_classify`, `newKey_eq_oldKey`), so
the key sequence fed to the heap, hence the top-k result, is unchanged (`topk_bulk_eq_take_sort`,
over `Ops.topk_eq_take_sort`).

#4306 replaced the bulk fetch with one `VectorEval::eval` column per key tree and added a
primary-key skip on a full heap: `VecKeys`, `vecKeys_unchanged`, `topk_vec_skip_eq_take_sort`
(the #4012 lemmas above model the code before it).
-/
namespace FalkorAggOps.TopKKeys

/-- The engine values a sort key can take, as far as `classify_numeric` looks. -/
inductive KV where
  | null
  | int (i : Int)
  | other (n : Nat)
  deriving DecidableEq

/-- The `Column` classify_join_keys returns: `Ints` or `Values` only (`FloatLane::None`). -/
inductive JCol where
  | ints (v : List Int)
  | values (v : List KV)

/-- `Column::get` (batch.rs). -/
def JCol.get : JCol → Nat → KV
  | .ints v, i => .int (v.getD i 0)
  | .values v, i => v.getD i .null

/-- `NullBitmap::from_values`, as a flag per row. -/
def nullsOf (vs : List KV) : List Bool :=
  vs.map fun v => match v with | .null => true | _ => false

/-- The `all(..)` of `classify_numeric(_, allow_null = true, _)`: an `Int` is pushed, a `Null`
pushes the placeholder 0. -/
def intsOrNull : List KV → Option (List Int)
  | [] => some []
  | .int i :: t => (intsOrNull t).map (i :: ·)
  | .null :: t => (intsOrNull t).map (0 :: ·)
  | .other _ :: _ => none

/-- `classify_join_keys` (eval.rs). -/
def classifyJoin (vs : List KV) : JCol × List Bool :=
  ((match intsOrNull vs with
    | some is => .ints is
    | none => .values vs), nullsOf vs)

/-- The key sort.rs reads from a classified column at active position `pos`:
`nulls.is_null(pos) => Value::Null`, else `col.get(pos)`. -/
def keyAt (c : JCol × List Bool) (pos : Nat) : KV :=
  if c.2.getD pos false then .null else c.1.get pos

theorem intsOrNull_len (vs : List KV) (is : List Int) (h : intsOrNull vs = some is) :
    is.length = vs.length := by
  induction vs generalizing is with
  | nil => simp [intsOrNull] at h; subst h; rfl
  | cons v t ih =>
    cases v with
    | other n => simp [intsOrNull] at h
    | null =>
      cases ht : intsOrNull t with
      | none => simp [intsOrNull, ht] at h
      | some is' => simp [intsOrNull, ht] at h; subst h; simp [ih is' ht]
    | int i =>
      cases ht : intsOrNull t with
      | none => simp [intsOrNull, ht] at h
      | some is' => simp [intsOrNull, ht] at h; subst h; simp [ih is' ht]

/-- Where the value is not `Null`, the `Ints` lane holds it. -/
theorem intsOrNull_get (vs : List KV) (is : List Int) (h : intsOrNull vs = some is) :
    ∀ pos, vs.getD pos .null ≠ .null → vs.getD pos .null = .int (is.getD pos 0) := by
  induction vs generalizing is with
  | nil => intro pos hp; simp at hp
  | cons v t ih =>
    intro pos hp
    cases v with
    | other n => simp [intsOrNull] at h
    | null =>
      cases ht : intsOrNull t with
      | none => simp [intsOrNull, ht] at h
      | some is' =>
        simp [intsOrNull, ht] at h; subst h
        cases pos with
        | zero => simp at hp
        | succ p => simpa using ih is' ht p (by simpa using hp)
    | int i =>
      cases ht : intsOrNull t with
      | none => simp [intsOrNull, ht] at h
      | some is' =>
        simp [intsOrNull, ht] at h; subst h
        cases pos with
        | zero => simp
        | succ p => simpa using ih is' ht p (by simpa using hp)

theorem nullsOf_get (vs : List KV) (pos : Nat) (hp : pos < vs.length) :
    (nullsOf vs).getD pos false = true ↔ vs.getD pos .null = .null := by
  unfold nullsOf
  have : vs[pos]? = some vs[pos] := List.getElem?_eq_getElem hp
  simp only [List.getD_eq_getElem?_getD, List.getElem?_map, this, Option.map_some, Option.getD_some]
  cases vs[pos] <;> simp

/-- **Lossless**: the key read from the classified column at `pos` is the value that was
classified, so the bulk path loses nothing (`classify_join_keys`, eval.rs). -/
theorem keyAt_classify (vs : List KV) (pos : Nat) (hp : pos < vs.length) :
    keyAt (classifyJoin vs) pos = vs.getD pos .null := by
  unfold keyAt classifyJoin
  simp only
  by_cases hn : vs.getD pos .null = .null
  · simp only [(nullsOf_get vs pos hp).2 hn, hn, ite_true]
  · have hn' : ¬ (nullsOf vs).getD pos false = true := fun h => hn ((nullsOf_get vs pos hp).1 h)
    simp only [hn', ite_false]
    cases hi : intsOrNull vs with
    | none => simp [JCol.get]
    | some is => simp only [JCol.get]; exact (intsOrNull_get vs is hi pos hn).symm

/-- One key tree of a batch: its per-row evaluation `ev` (over the active rows), and the
bulk-fetch result of `try_eval_batch_property` (`some` only for `var.attr` over a node column,
else `none`). When it is `some`, it is `classify_join_keys` of the attribute fetched for
every active row, and `materialize_node_property_values` is the per-id attribute read
(`attr`), which is what `ev` computes for that tree (expr_semantics `evalBatch_eq_perRow`). -/
structure TreeKeys where
  /-- `eval(tree, row)` for the active position. -/
  ev : Nat → KV
  /-- Is this tree a `var.attr` over a node column? -/
  bulk : Bool
  /-- The row's attribute read: `get_node_attribute(node id of the row, attr)`. -/
  attr : Nat → KV
  /-- For a `var.attr` tree, evaluating it per row is that read. -/
  ev_attr : bulk = true → ∀ pos, ev pos = attr pos

/-- `try_eval_batch_property` over the `n` active rows. -/
def TreeKeys.column (t : TreeKeys) (n : Nat) : Option (JCol × List Bool) :=
  if t.bulk then some (classifyJoin ((List.range n).map t.attr)) else none

/-- The new key of `build_top_k`'s match: bitmap null, else column value, else per-row eval. -/
def newKey (t : TreeKeys) (n pos : Nat) : KV :=
  match t.column n with
  | some c => keyAt c pos
  | none => t.ev pos

/-- The pre-#4012 key: always the per-row `eval`. -/
def oldKey (t : TreeKeys) (pos : Nat) : KV := t.ev pos

/-- **#4012 does not change any sort key**: for every active position the key taken from the
bulk fetch (or per-row eval for other shapes) is the per-row evaluation. -/
theorem newKey_eq_oldKey (t : TreeKeys) (n pos : Nat) (hp : pos < n) :
    newKey t n pos = oldKey t pos := by
  unfold newKey oldKey TreeKeys.column
  by_cases hb : t.bulk = true
  · simp only [hb, ite_true]
    rw [keyAt_classify _ pos (by simpa using hp)]
    simp [t.ev_attr hb pos, List.getD_eq_getElem?_getD, hp]
  · simp [hb]

/-- The key sequence (over the `n` active positions) fed to the heap is unchanged. -/
theorem keys_unchanged (t : TreeKeys) (n : Nat) :
    (List.range n).map (newKey t n) = (List.range n).map (oldKey t) := by
  apply List.map_congr_left
  intro pos hp
  exact newKey_eq_oldKey t n pos (List.mem_range.mp hp)

/-- Hence `build_top_k` still returns the first `cap` rows of the full sort: the heap
folds `rustStep` over the ranks of the (unchanged) keys. -/
theorem topk_bulk_eq_take_sort (t : TreeKeys) (n c : Nat) (rk : KV → Nat) :
    (((List.range n).map (newKey t n)).map rk).foldl (rustStep c) [] =
      (isort (((List.range n).map (oldKey t)).map rk)).take c := by
  rw [keys_unchanged]
  exact topk_eq_take_sort c _

/-! ## #4306: keys from `VectorEval` columns, primary-key skip

Since #4306 `build_top_k` evaluates every key tree once per batch with `VectorEval::eval` over
the active rows and reads row `pos`'s key as `column.get(pos)`; with the heap full it skips rows
on the primary key (`Ops.skipStep`). -/

/-- One key tree's column over the `n` active rows. `col pos` is `column.get(pos)`; `sound` is
what proofs/columnar `CoreBridge.vec_sound` proves of `VectorEval::eval` (entry `pos` is
`eval_node` of the tree on active row `pos`). -/
structure VecKeys (n : Nat) where
  ev : Nat → KV
  col : Nat → KV
  sound : ∀ pos, pos < n → col pos = ev pos

/-- **#4306 does not change any sort key**: the key read from the column is the per-row one. -/
theorem vecKeys_unchanged {n : Nat} (t : VecKeys n) :
    (List.range n).map t.col = (List.range n).map t.ev := by
  apply List.map_congr_left
  intro pos hp
  exact t.sound pos (List.mem_range.mp hp)

/-- So `build_top_k` (column keys, primary-key skip with `p` the rank's primary key) returns the
first `cap` rows of the full sort of the per-row keys. -/
theorem topk_vec_skip_eq_take_sort {n : Nat} (t : VecKeys n) (c : Nat) (rk : KV → Nat)
    (p : Nat → Nat) (hp : ∀ x y, x ≤ y → p x ≤ p y) :
    (((List.range n).map t.col).map rk).foldl (skipStep c p) [] =
      (isort (((List.range n).map t.ev).map rk)).take c := by
  rw [vecKeys_unchanged]
  exact topk_skip_eq_take_sort c p hp _

end FalkorAggOps.TopKKeys
