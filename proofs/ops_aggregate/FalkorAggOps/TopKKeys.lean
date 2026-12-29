import FalkorAggOps.Ops
import FalkorAggOps.SortCmp
import FalkorValueOrder.Main

/-
`build_top_k` (sort.rs): the sort keys as columns, and the primary-key skip (#4382).

Per batch, every key tree is evaluated once over the active rows with `VectorEval::eval`
(vector_expr.rs), giving an `ExprColumn`; row `pos`'s key is `column.get(pos)`. When the heap
is full, `OrderedKey::skip_after` jumps over the rows whose *primary* key sorts strictly after
the primary key of the heap's worst entry (`peek`), reading the column in place (an `i64` lane,
an `f64` lane, a `Values` slice, or `get(i)` otherwise). The heap only changes on a row that is
not skipped, so the worst entry is fixed while the scan runs. A row's `seq` is
`base + pos`, the same arrival number the old per-row loop gave it.

Proven:
* keys: the key fed to the heap is the per-row evaluation of the tree (`newKey_eq_oldKey`,
  `keys_unchanged`), given that `VectorEval::eval`'s column reads back the per-row value
  (proofs/columnar `VecEval.vec_sound`, the `VectorEval::eval` row);
* `skip_after`: every lane arm is the generic `sort_cmp` scan (`skipAfter_eq_findFrom`), and every
  row it jumps over has its first key strictly after the worst's (`skipAfter_sound`), so the
  heap would reject it (`primary_after_rejects`: the key vector, hence the `HeapEntry`, sorts
  after the worst);
* the loop with the skip still returns the first `cap` rows of the full sort, batch by batch
  (`topkLoop_eq_foldl`, `topk_skip_eq_take_sort`, `topk_bulk_eq_take_sort`).
-/
namespace FalkorAggOps.TopKKeys
open FalkorCore ValueOrder ValueOrder.SC ValueOrder.Main FalkorAggOps.SortCmp

/-! ## The key columns -/

/-- One key tree of a batch: its per-row evaluation `ev` and the read `col` of the column
`VectorEval::eval` returns for it (`ExprColumn::get`). That the column reads back the
per-row value at every active position is proofs/columnar `VecEval.vec_sound`. -/
structure TreeKeys (K : Type) where
  /-- `ExprEval::eval(tree, row)` at the active position. -/
  ev : Nat → K
  /-- `VectorEval::eval(tree, batch, active).get(pos)`. -/
  col : Nat → K
  /-- columnar `vec_sound`: the column is the per-row evaluation mapped over the rows. -/
  col_ev : ∀ pos, col pos = ev pos

/-- The key of `build_top_k`: `column.get(pos)`. -/
def newKey {K : Type} (t : TreeKeys K) (pos : Nat) : K := t.col pos

/-- The per-row key (before #4012): `eval` of the tree on the row. -/
def oldKey {K : Type} (t : TreeKeys K) (pos : Nat) : K := t.ev pos

/-- **The column key is the per-row key**, at every active position. -/
theorem newKey_eq_oldKey {K : Type} (t : TreeKeys K) (pos : Nat) :
    newKey t pos = oldKey t pos := t.col_ev pos

/-- The key sequence (over the `n` active positions) fed to the heap is unchanged. -/
theorem keys_unchanged {K : Type} (t : TreeKeys K) (n : Nat) :
    (List.range n).map (newKey t) = (List.range n).map (oldKey t) := by
  apply List.map_congr_left
  intro pos _
  exact newKey_eq_oldKey t pos

/-! ## `OrderedKey::skip_after` -/

/-- `ExprColumn` (vector_expr.rs), as far as `skip_after` looks: the `i64` and `f64` lanes with
their null bitmaps, a `Values` slice, and every other shape (`Scalar`, `Bools`, …) through
`get`. -/
inductive ECol where
  | ints (data : List Int) (nulls : List Bool)
  | floats (data : List F) (nulls : List Bool)
  | values (data : List V)
  | other (get : Nat → V)

/-- `NullBitmap::is_null`. -/
def isNull (nulls : List Bool) (i : Nat) : Bool := nulls.getD i false

/-- `NullBitmap::any_null`. -/
def anyNull (nulls : List Bool) : Bool := nulls.any id

/-- `ExprColumn::get`. -/
def ECol.get : ECol → Nat → V
  | .ints data nulls, i => if isNull nulls i then .null else
      match data[i]? with | some x => .int x | none => .null
  | .floats data nulls, i => if isNull nulls i then .null else
      match data[i]? with | some x => .flt x | none => .null
  | .values data, i => data.getD i .null
  | .other g, i => g i

/-- A lane column holds one value per row. -/
def ECol.HasLen : ECol → Nat → Prop
  | .ints data _, n => data.length = n
  | .floats data _, n => data.length = n
  | .values data, n => data.length = n
  | .other _, _ => True

/-- `Iterator::position`. -/
def position {α : Type} (q : α → Bool) : List α → Option Nat
  | [] => none
  | a :: t => if q a then some 0 else (position q t).map (· + 1)

/-- `Iterator::find` over a range. -/
def findL (p : Nat → Bool) : List Nat → Option Nat
  | [] => none
  | i :: t => if p i then some i else findL p t

/-- `data[from..].iter().position(q).map_or(len, |i| from + i)`. -/
def lanePos {α : Type} (q : α → Bool) (data : List α) (frm len : Nat) : Nat :=
  ((position q (data.drop frm)).map (frm + ·)).getD len

/-- `(from..len).find(p).unwrap_or(len)`. -/
def findFrom (p : Nat → Bool) (frm len : Nat) : Nat :=
  (findL p (List.range' frm (len - frm))).getD len

-- RUST graph/src/runtime/ops/sort.rs `OrderedKey::skip_after` [PROVEN] TopKKeys.skipAfter: skipAfter_eq_findFrom (each lane arm = the generic sort_cmp scan), skipAfter_sound (every skipped row's key sorts strictly after the worst's), primary_after_rejects
/-- `skip_after` (sort.rs): `after` is `Less` (ASC) or `Greater` (DESC); the result is the first
position at or past `from` whose value `v` has `key.sort_cmp(v) != after`. -/
def skipAfter (key : OKey V) (c : ECol) (frm len : Nat) : Nat :=
  let after : Ordering := if key.desc then .gt else .lt
  let generic := findFrom (fun i => scMain key.value (c.get i) != after) frm len
  match key.value, c with
  | .int k, .ints data nulls =>
      if anyNull nulls then generic else lanePos (fun v => cmpI k v != after) data frm len
  | .flt k, .floats data nulls =>
      if anyNull nulls then generic else lanePos (fun v => scF64 k v != after) data frm len
  | key, .values data => lanePos (fun v => scMain key v != after) data frm len
  | _, _ => generic

theorem position_eq_findL {α : Type} (q : α → Bool) (p : Nat → Bool) :
    ∀ (ds : List α) (k : Nat), (∀ j (h : j < ds.length), p (k + j) = q ds[j]) →
      (position q ds).map (k + ·) = findL p (List.range' k ds.length)
  | [], _, _ => rfl
  | a :: t, k, h => by
    have h0 : p k = q a := h 0 (by simp)
    have ht : ∀ j (hj : j < t.length), p (k + 1 + j) = q t[j] := by
      intro j hj
      have := h (j + 1) (by simp; omega)
      simp only [List.getElem_cons_succ] at this
      rw [show k + 1 + j = k + (j + 1) by omega]; exact this
    have ih := position_eq_findL q p t (k + 1) ht
    simp only [List.length_cons, List.range'_succ, position, findL, h0]
    by_cases hq : q a = true
    · simp [hq]
    · simp only [hq, Bool.false_eq_true, ite_false]
      rw [← ih, Option.map_map]
      congr 1
      funext x; simp only [Function.comp]; omega

/-- A lane scan is the generic scan over `get`, when `get` reads the lane. -/
theorem lanePos_eq_findFrom {α : Type} (q : α → Bool) (p : Nat → Bool) (data : List α)
    (frm len : Nat) (hl : data.length = len)
    (hq : ∀ i (h : i < data.length), p i = q data[i]) :
    lanePos q data frm len = findFrom p frm len := by
  unfold lanePos findFrom
  have hd : (data.drop frm).length = len - frm := by simp [hl]
  rw [← hd, ← position_eq_findL q p (data.drop frm) frm]
  intro j hj
  simp only [List.getElem_drop]
  exact hq (frm + j) (by simp at hj; omega)

theorem isNull_of_not_any (nulls : List Bool) (h : anyNull nulls = false) (i : Nat) :
    isNull nulls i = false := by
  unfold isNull
  unfold anyNull at h
  rw [List.getD_eq_getElem?_getD]
  cases hi : nulls[i]? with
  | none => rfl
  | some b =>
    have hm : b ∈ nulls := List.mem_of_getElem? hi
    simp only [List.any_eq_false, id] at h
    simpa using h b hm

theorem scMain_int (a b : Int) : scMain (.int a) (.int b) = cmpI a b := by
  simp [scMain, sc]

theorem scMain_flt (a b : F) : scMain (.flt a) (.flt b) = scF64 a b := by
  simp [scMain, sc]

/-- **Every lane arm of `skip_after` is the generic `sort_cmp` scan** over `ExprColumn::get`:
the `i64` lane (`i64::cmp`) and the `f64` lane (`sort_cmp_f64`) only run without nulls, where
`get` is the lane value, and `Values` is read in place. -/
theorem skipAfter_eq_findFrom (key : OKey V) (c : ECol) (frm len : Nat) (hc : c.HasLen len) :
    skipAfter key c frm len =
      findFrom (fun i => scMain key.value (c.get i) != (if key.desc then .gt else .lt)) frm len := by
  unfold skipAfter
  generalize hkv : key.value = kv
  cases c with
  | ints data nulls =>
    cases kv <;> try rfl
    rename_i k
    simp only
    cases hn : anyNull nulls
    · simp only [Bool.false_eq_true, ite_false]
      apply lanePos_eq_findFrom _ _ data frm len hc
      intro i hi
      simp [ECol.get, isNull_of_not_any nulls hn i, List.getElem?_eq_getElem hi, scMain_int]
    · rfl
  | floats data nulls =>
    cases kv <;> try rfl
    rename_i k
    simp only
    cases hn : anyNull nulls
    · simp only [Bool.false_eq_true, ite_false]
      apply lanePos_eq_findFrom _ _ data frm len hc
      intro i hi
      simp [ECol.get, isNull_of_not_any nulls hn i, List.getElem?_eq_getElem hi, scMain_flt]
    · rfl
  | values data =>
    simp only
    apply lanePos_eq_findFrom _ _ data frm len hc
    intro i hi
    simp [ECol.get, List.getD_eq_getElem?_getD, List.getElem?_eq_getElem hi]
  | other g => cases kv <;> rfl

theorem findL_range'_skipped (p : Nat → Bool) :
    ∀ (n k : Nat) (i : Nat), k ≤ i → i < (findL p (List.range' k n)).getD (k + n) → p i = false
  | 0, k, i, h1, h2 => by simp [findL] at h2; omega
  | n + 1, k, i, h1, h2 => by
    simp only [List.range'_succ, findL] at h2
    by_cases hk : p k = true
    · simp [hk] at h2; omega
    · simp only [hk, Bool.false_eq_true, ite_false] at h2
      by_cases hik : i = k
      · subst hik; simpa using hk
      · exact findL_range'_skipped p n (k + 1) i (by omega) (by rw [show k + 1 + n = k + (n + 1) by omega]; exact h2)

/-- Every position `findFrom` passes over fails the test. -/
theorem findFrom_skipped (p : Nat → Bool) (frm len i : Nat) (hf : frm ≤ len) (h1 : frm ≤ i)
    (h2 : i < findFrom p frm len) : p i = false := by
  unfold findFrom at h2
  exact findL_range'_skipped p (len - frm) frm i h1 (by rw [show frm + (len - frm) = len by omega]; exact h2)

/-- **`skip_after` only passes over rows whose first key sorts strictly after the worst's**:
for each skipped position, `cmp_key(row key, worst key) = Greater` (in either direction), on
well-formed values. -/
theorem skipAfter_sound (key : OKey V) (c : ECol) (frm len i : Nat) (hc : c.HasLen len)
    (hf : frm ≤ len) (h1 : frm ≤ i) (h2 : i < skipAfter key c frm len)
    (wk : wf key.value = true) (wi : wf (c.get i) = true) :
    SortCmp.cmpKey scMain ⟨c.get i, key.desc⟩ key = .gt := by
  rw [skipAfter_eq_findFrom key c frm len hc] at h2
  have hp := findFrom_skipped _ frm len i hf h1 h2
  have hs := (scMain_total key.value (c.get i) (c.get i) wk wi wi).2.1
  simp only [bne_eq_false_iff_eq] at hp
  unfold SortCmp.cmpKey
  cases hd : key.desc <;> simp only [hd, Bool.false_eq_true, ite_false, ite_true] at hp ⊢ <;>
    rw [hs, hp] <;> rfl

/-- **A row whose first key sorts after the worst's would be rejected**: its key vector compares
`Greater` with the worst's (`[OrderedKey]::cmp`), so the `HeapEntry` order (keys first) also puts
it after the worst; the reject branch of the full heap (`Ordering::Greater => None`). -/
theorem primary_after_rejects {W : Type} (cv : W → W → Ordering) (nul : W) (x w : HEntry W)
    (k0 w0 : OKey W) (ks ws : List (OKey W)) (hx : x.keys = k0 :: ks) (hw : w.keys = w0 :: ws)
    (h : SortCmp.cmpKey cv k0 w0 = .gt) :
    lexCmp (SortCmp.cmpKey cv) x.keys w.keys = .gt ∧ heapCmp cv nul x w = .gt := by
  have hl : lexCmp (SortCmp.cmpKey cv) x.keys w.keys = .gt := by
    rw [hx, hw]; simp [lexCmp, h, Ordering.then]
  exact ⟨hl, by simp [heapCmp, hl, Ordering.then]⟩

/-! ## The loop, on ranks

As in `Ops.lean`, a row is its rank in the `HeapEntry` total order (`Nat`), and `p` is the rank of
its first key: a row whose first key sorts strictly after another's sorts after it
(`primary_after_rejects`), i.e. `p` is monotone. -/

/-- The rows `skip_after` passes over when the heap `h` is full: those whose first key sorts
strictly after the worst's (`peek`, the last of the sorted view). -/
def skipFull (c : Nat) (p : Nat → Nat) (h xs : List Nat) : List Nat :=
  if h.length = c then
    match h.getLast? with
    | some w => xs.dropWhile (fun x => decide (p w < p x))
    | none => xs
  else xs

theorem length_dropWhile_le' {α : Type} (q : α → Bool) :
    ∀ xs : List α, (xs.dropWhile q).length ≤ xs.length
  | [] => Nat.le_refl _
  | x :: t => by
    simp only [List.dropWhile_cons]
    split
    · have := length_dropWhile_le' q t; simp; omega
    · exact Nat.le_refl _

theorem skipFull_length (c : Nat) (p : Nat → Nat) (h xs : List Nat) :
    (skipFull c p h xs).length ≤ xs.length := by
  unfold skipFull
  split
  · split
    · exact length_dropWhile_le' _ _
    · exact Nat.le_refl _
  · exact Nat.le_refl _

/-- One batch of `build_top_k`'s loop (sort.rs): when the heap is full, skip; take the next row
(`active.get(pos)`, else `break`); the heap step `rustStep` (`Ops.lean`). -/
def topkLoop (c : Nat) (p : Nat → Nat) (h xs : List Nat) : List Nat :=
  match hm : skipFull c p h xs with
  | [] => h
  | x :: rest => topkLoop c p (rustStep c h x) rest
termination_by xs.length
decreasing_by
  have := skipFull_length c p h xs
  rw [hm] at this
  simp at this
  omega

/-- A row after the full heap's worst leaves the heap as it is. -/
theorem rustStep_skip (c : Nat) (p : Nat → Nat) (hp : ∀ x y, x ≤ y → p x ≤ p y)
    (h : List Nat) (w x : Nat) (hc : h.length = c) (hw : h.getLast? = some w) (hx : p w < p x) :
    rustStep c h x = h := by
  have hne : h ≠ [] := by intro e; subst e; simp at hw
  have c0 : c ≠ 0 := by intro e; subst e; exact hne (List.length_eq_zero_iff.mp hc)
  have hxw : ¬ x < w := by
    intro hlt; have := hp x w (Nat.le_of_lt hlt); omega
  unfold rustStep
  simp [c0, hc, hw, hxw]

theorem foldl_dropWhile (c : Nat) (p : Nat → Nat) (hp : ∀ x y, x ≤ y → p x ≤ p y)
    (h : List Nat) (w : Nat) (hc : h.length = c) (hw : h.getLast? = some w) :
    ∀ xs : List Nat,
      xs.foldl (rustStep c) h = (xs.dropWhile (fun x => decide (p w < p x))).foldl (rustStep c) h
  | [] => rfl
  | x :: t => by
    simp only [List.dropWhile_cons]
    by_cases hx : p w < p x
    · simp only [hx, decide_true, ite_true, List.foldl_cons]
      rw [rustStep_skip c p hp h w x hc hw hx]
      exact foldl_dropWhile c p hp h w hc hw t
    · simp [hx]

/-- **The skip changes nothing**: one batch of the loop is the plain heap fold. -/
theorem topkLoop_eq_foldl (c : Nat) (p : Nat → Nat) (hp : ∀ x y, x ≤ y → p x ≤ p y) :
    ∀ (n : Nat) (xs h : List Nat), xs.length = n → topkLoop c p h xs = xs.foldl (rustStep c) h := by
  intro n
  induction n using Nat.strongRecOn with
  | ind n ih =>
    intro xs h hn
    have hskip : xs.foldl (rustStep c) h = (skipFull c p h xs).foldl (rustStep c) h := by
      unfold skipFull
      split
      · rename_i hc
        split
        · rename_i w hw
          exact foldl_dropWhile c p hp h w hc hw xs
        · rfl
      · rfl
    rw [hskip, topkLoop]
    split
    · rename_i hm; rw [hm]; rfl
    · rename_i x rest hm
      rw [hm, List.foldl_cons]
      have hl := skipFull_length c p h xs
      rw [hm] at hl
      simp at hl
      exact ih rest.length (by omega) rest _ rfl

/-- **Headline**: the batched loop with the primary-key skip returns exactly the first `cap`
rows of the full sort of all the rows, whatever the batching. -/
theorem topk_skip_eq_take_sort (c : Nat) (p : Nat → Nat) (hp : ∀ x y, x ≤ y → p x ≤ p y)
    (bs : List (List Nat)) :
    bs.foldl (fun h b => topkLoop c p h b) [] = (isort bs.flatten).take c := by
  rw [← topk_eq_take_sort c bs.flatten]
  have : ∀ (bs : List (List Nat)) (h : List Nat),
      bs.foldl (fun h b => topkLoop c p h b) h = bs.flatten.foldl (rustStep c) h := by
    intro bs
    induction bs with
    | nil => intro h; rfl
    | cons b bs ih =>
      intro h
      simp only [List.foldl_cons, List.flatten_cons, List.foldl_append]
      rw [topkLoop_eq_foldl c p hp b.length b h rfl]
      exact ih _
  exact this bs []

/-- Hence `build_top_k` returns the first `cap` rows of the full sort of the per-row keys: the
heap folds over the ranks `rk` of the column keys, which are the per-row keys. -/
theorem topk_bulk_eq_take_sort {K : Type} (t : TreeKeys K) (n c : Nat) (rk : K → Nat)
    (p : Nat → Nat) (hp : ∀ x y, x ≤ y → p x ≤ p y) :
    topkLoop c p [] (((List.range n).map (newKey t)).map rk) =
      (isort (((List.range n).map (oldKey t)).map rk)).take c := by
  rw [topkLoop_eq_foldl c p hp _ _ [] rfl, keys_unchanged]
  exact topk_eq_take_sort c _

end FalkorAggOps.TopKKeys
