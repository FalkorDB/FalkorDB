import OpsTraverse.Drive
/-
Index and vector scans (graph/src/runtime/ops/node_by_index_scan.rs, node_by_vector_scan.rs).

| here | there |
| --- | --- |
| `IQ`, `evalIQ`        | `IndexQuery`, `NodeByIndexScanOp::evaluate_index_query` (node_by_index_scan.rs) |
| `indexable`, `canUse` | `can_utilize_index` and its inner `is_indexable` (node and edge op) |
| `canUseE`             | `EdgeByIndexScanOp::can_utilize_index` |
| `extraLabels`, `IxSt.new` | `NodeByIndexScanOp::new` |
| `scanRow`             | the per-row closure of `NodeByIndexScanOp::next` |
| `servedE`, `edgeRow`  | the per-row closure of `EdgeByIndexScanOp::next` |
| `searchRadius`        | `search_radius` (index/mod.rs) |
| `vecArgs`             | `eval_vector_args` (node_by_vector_scan.rs) |
| `VecSt.new`           | `NodeByVectorScanOp::new` (:47) |
| `vecRow`              | the per-row closure of `NodeByVectorScanOp::next` (:83) |

FFI boundary (RediSearch / the vector index): `get_indexed_nodes(index, q)` and
`vector_query_nodes` are parameters; their contract is the hypothesis `IndexSound`
(the index answers exactly the label's nodes satisfying the evaluated query).
-/
namespace OpsTraverse.IndexScan

/-- Value kinds that matter to the index. -/
inductive V where
  | int (i : Int) | float | str (s : String) | bool (b : Bool) | point | null | list | other
  deriving DecidableEq

inductive IQ (E : Type) where
  | eq (key : String) (v : E)
  | range (key : String) (lo hi : Option E) (incLo incHi : Bool)
  | pt (key : String) (p r : E)
  | and (qs : List (IQ E))
  | or (qs : List (IQ E))
  | arr (key : String) (v : E)
  | inList (key : String) (l : E)
  /-- `IndexQuery::InList { list: Value::List(items) }`, the evaluated form (#2383): only the
  scalar items of the list are kept, in order, instead of being expanded to `Or(Equal, ..)`. Only
  `evalIQ` produces it. -/
  | inListV (key : String) (items : List V)

def isScalar : V → Bool
  | .int _ | .float | .str _ | .bool _ => true
  | _ => false

/-- The `keep` closure of the `InList` arm of `evaluate_index_query`: a scalar or a point (the native
index also holds points, #3751). -/
def keepV (v : V) : Bool := isScalar v || v == .point

/-- The evaluated `InList` members that reach the index: when some member is one no kind holds
(a date, a map: neither kept nor `NULL`) the list is kept whole, so `can_utilize_index` sends the query
to a scan whose filter checks every member; otherwise the members the index cannot hold (`NULL`) are
dropped. -/
def inListItems (items : List V) : List V :=
  let unservable := items.any fun v => !keepV v && v != .null
  if unservable || items.all keepV then items else items.filter keepV

-- RUST graph/src/runtime/ops/node_by_index_scan.rs `NodeByIndexScanOp::evaluate_index_query` [PROVEN] IndexScan.evalIQ: evalIQ_eq, evalIQ_inList (one InList since #2383; members through inListItems), evalIQ_inList_err (a non-list IN operand errors); W2-index-3 fixed: canUse_inListItems
-- RUST graph/src/runtime/ops/edge_by_index_scan.rs `EdgeByIndexScanOp::evaluate_index_query` [PROVEN] IndexScan.evalIQ (identical to node version): evalIQ_eq, evalIQ_inList, evalIQ_inList_err
/-- `NodeByIndexScanOp::evaluate_index_query` and `EdgeByIndexScanOp::evaluate_index_query` (the two
bodies are the same). `ev` = `ExprEval::eval` on the row; `asList` = the `Value::List` match of
the `InList` arm. -/
def evalIQ {E : Type} (ev : E → Except String V) (asList : E → Except String (Option (List V))) :
    IQ E → Except String (IQ V)
  | .eq k v => do pure (.eq k (← ev v))
  | .range k lo hi a b => do
    let lo' ← match lo with | some e => (some <$> ev e) | none => pure none
    let hi' ← match hi with | some e => (some <$> ev e) | none => pure none
    pure (.range k lo' hi' a b)
  | .pt k p r => do let p' ← ev p; let r' ← ev r; pure (.pt k p' r')
  | .and qs => do pure (.and (← evalL ev asList qs))
  | .or qs => do pure (.or (← evalL ev asList qs))
  | .arr k v => do pure (.arr k (← ev v))
  | .inList k l => do
    match ← asList l with
    | some items => pure (.inListV k (inListItems items))
    | none => throw "IN operator requires a list"
  | .inListV k items => pure (.inListV k items)
where
  evalL ev asList : List (IQ E) → Except String (List (IQ V))
  | [] => pure []
  | q :: qs => do let a ← evalIQ ev asList q; let b ← evalL ev asList qs; pure (a :: b)

/-- `Index::int_loses_f64_precision` (index/mod.rs): `i.unsigned_abs() & 0xFFF0_0000_0000_0000 != 0`
(conservative: any `i64` with |i| ≥ 2^52 falls back, `i64::MIN` included since #4198). -/
def losesPrecision (i : Int) : Bool := (i.natAbs &&& 0xFFF0000000000000) != 0

/-- `i64::MIN` falls back to the checked scan (#4198). -/
theorem losesPrecision_i64_min : losesPrecision (-9223372036854775808) = true := by decide

-- RUST graph/src/runtime/ops/node_by_index_scan.rs `NodeByIndexScanOp::can_utilize_index::is_indexable` [PROVEN] IndexScan.indexable: indexable_spec, canUse_spec; a point is indexable since #3751: canUse_point
-- RUST graph/src/runtime/ops/edge_by_index_scan.rs `EdgeByIndexScanOp::can_utilize_index::is_indexable` [PROVEN] IndexScan.indexable: indexable_spec, canUse_spec, canUseE_spec; points indexable: canUse_point
/-- `is_indexable` (node_by_index_scan.rs; the edge op's is the same): an integer the index holds exactly,
a float, string, bool, `NULL` or point (since #3751 the native index holds points: its geo kind); a
list, map, node, path ... is not. -/
def indexable : V → Bool
  | .int i => !losesPrecision i
  | .float | .str _ | .bool _ | .null | .point => true
  | _ => false

theorem indexable_spec (i : Int) :
    indexable (.int i) = !losesPrecision i ∧ indexable .point = true ∧ indexable .null = true ∧
    indexable .list = false ∧ indexable .other = false ∧ indexable (.int (2 ^ 53 + 1)) = false := by
  refine ⟨rfl, rfl, rfl, rfl, rfl, by simp only [indexable]; decide⟩

/-- `IndexQuery::Point` arm of `can_utilize_index`: a centre that is a point and a numeric radius;
anything else (a `NULL` or non-numeric radius, a non-point centre) is checked by a scan, so a property
`distance()` that rejects its operands still raises. -/
def ptServed (c r : V) : Bool :=
  match c, r with
  | .point, .int _ | .point, .float => true
  | _, _ => false

-- RUST graph/src/runtime/ops/node_by_index_scan.rs `NodeByIndexScanOp::can_utilize_index` [PROVEN] IndexScan.canUse: canUse_spec, canUseL_iff; InList arm: canUse_inListV_eq_or, canUse_inListV_empty, canUse_inList_nonlist, canUse_inListItems; point arms (#3751: the native Range index serves points): canUse_point, canUse_pt (ptServed)
/-- `NodeByIndexScanOp::can_utilize_index` (node_by_index_scan.rs). -/
def canUse : IQ V → Bool
  | .eq _ v => indexable v
  | .range _ lo hi _ _ => (lo.all indexable) && (hi.all indexable)
  | .and qs => !qs.isEmpty && canUseL qs
  | .or qs => !qs.isEmpty && canUseL qs
  | .arr _ v => isScalar v
  -- #2383: `matches!(list, Value::List(items) if !items.is_empty() && items.iter().all(is_indexable))`
  | .inListV _ items => !items.isEmpty && items.all indexable
  -- an `InList` whose payload is not a list never reaches the index
  | .inList _ _ => false
  | .pt _ p r => ptServed p r
where
  canUseL : List (IQ V) → Bool
  | [] => true
  | q :: qs => canUse q && canUseL qs

theorem canUseL_iff (qs : List (IQ V)) : canUse.canUseL qs = qs.all canUse := by
  induction qs with
  | nil => rfl
  | cons q qs ih => simp [canUse.canUseL, ih]

/-- The index is consulted only for values it stores losslessly; a 2^53+1 integer, a list,
a map, a node… falls back to a label scan (the planner keeps the `Filter` above). -/
theorem canUse_spec (k : String) (v : V) (qs : List (IQ V)) :
    canUse (.eq k v) = indexable v ∧
    canUse (.eq k (.int (2 ^ 53 + 1))) = false ∧ canUse (.eq k .list) = false ∧
    canUse (.or qs) = (!qs.isEmpty && qs.all canUse) ∧ canUse (.or []) = false := by
  refine ⟨rfl, by simp only [canUse, indexable]; decide, rfl, by simp [canUse, canUseL_iff], rfl⟩

/-- `IN list` is one `InList` (since #2383; before it was an `Or` of equalities over the same members,
which `canUse_inListV_eq_or` shows decides alike), its members `inListItems`. -/
theorem evalIQ_inList {E : Type} (ev : E → Except String V) (asList : E → Except String (Option (List V)))
    (k : String) (l : E) (items : List V) (h : asList l = .ok (some items)) :
    evalIQ ev asList (.inList k l) = .ok (.inListV k (inListItems items)) := by
  simp [evalIQ, h, bind, Except.bind, pure, Except.pure]

/-- **W2-index-3 is fixed.** The index is asked about an `IN` list only when nothing but `NULL` members
(which match nothing) were dropped from it: a member no kind holds (a date, a list ...) keeps the list whole,
and `can_utilize_index` then refuses it, so the scan's own filter checks every member (`IN [date, 2]`
returns the `2` row and the date row, as C). -/
theorem canUse_inListItems (k : String) (items : List V)
    (h : canUse (.inListV k (inListItems items)) = true) :
    inListItems items = items.filter (· != .null) := by
  have hf : ∀ v ∈ items, (!keepV v && v != .null) = false → (keepV v = true ∨ v = .null) := by
    intro v _ hv
    cases v <;> simp_all [keepV, isScalar]
  by_cases hu : (items.any fun v => !keepV v && v != .null) = true
  · -- an unservable member stays in the list, and the index cannot hold it
    exfalso
    have e : inListItems items = items := by
      unfold inListItems; simp [hu]
    rw [e] at h
    simp only [canUse, Bool.and_eq_true, List.all_eq_true] at h
    obtain ⟨v, hv, hvp⟩ := List.any_eq_true.mp hu
    have := h.2 v hv
    cases v <;> simp_all [keepV, isScalar, indexable]
  · have hu0 : (items.any fun v => !keepV v && v != .null) = false := by simpa using hu
    have hall : ∀ v ∈ items, (!keepV v && v != .null) = false := by
      intro v hv
      have := List.any_eq_false.mp hu0 v hv
      simpa using this
    by_cases ha : items.all keepV = true
    · have e : inListItems items = items := by
        unfold inListItems; simp [hu0, ha]
      rw [e]
      symm; apply List.filter_eq_self.mpr
      intro v hv
      have := List.all_eq_true.mp ha v hv
      cases v <;> simp_all [keepV, isScalar]
    · have e : inListItems items = items.filter keepV := by
        unfold inListItems; simp [hu0, ha]
      rw [e]
      apply List.filter_congr
      intro v hv
      have h1 := hall v hv
      clear hall hu hu0 ha e h hf
      cases v <;> simp [keepV, isScalar] at h1 ⊢

/-- **#2383 keeps the fallback rule.** A list reaches the index iff its members, as an `Or` of
`Equal`s, would have (the Rust test `in_list_reaches_the_index_on_the_same_terms_as_an_or_of_its_members`):
non-empty and every member indexable. Hence `IN [NULL]` (filtered to empty) falls back to a label scan. -/
theorem canUse_inListV_eq_or (k : String) (items : List V) :
    canUse (.inListV k items) = canUse (.or (items.map (.eq k))) := by
  simp only [canUse, canUseL_iff, List.isEmpty_map, List.all_map]
  rfl

theorem canUse_inListV_empty (k : String) : canUse (.inListV k []) = false := rfl

/-- **A point is indexable since #3751** (the native index holds points; #2527's RediSearch build
declined them, W2-index-2): a point equality, range bound or `IN` member reaches the index. -/
theorem canUse_point (k : String) (a b : Bool) :
    canUse (.eq k .point) = true ∧ canUse (.range k (some .point) (some .point) a b) = true ∧
    canUse (.inListV k [.point]) = true := by
  refine ⟨rfl, by simp [canUse, indexable], by simp [canUse, indexable]⟩

/-- **A radius query is sent to the index exactly when its centre is a point and its radius a
number** (`IndexQuery::Point` arm). Any other centre or radius (`NULL` included) is checked by a scan.
The edge op decides alike (`canUseE_pt`). -/
theorem canUse_pt (k : String) (c r : V) :
    canUse (.pt k c r) = ptServed c r ∧
    (∀ i, ptServed .point (.int i) = true) ∧ ptServed .point .float = true ∧
    ptServed .point .null = false ∧ (c ≠ .point → ptServed c r = false) := by
  refine ⟨rfl, fun _ => rfl, rfl, rfl, fun h => ?_⟩
  cases c <;> simp_all [ptServed]

theorem canUse_inList_nonlist (k : String) (v : V) : canUse (.inList k v) = false := rfl

theorem evalIQ_inList_err {E : Type} (ev : E → Except String V) (asList : E → Except String (Option (List V)))
    (k : String) (l : E) (h : asList l = .ok none) :
    evalIQ ev asList (.inList k l) = .error "IN operator requires a list" := by
  simp [evalIQ, h, bind, Except.bind, throw, throwThe, MonadExceptOf.throw]

/-- Every leaf expression is evaluated in place; the query shape is kept. -/
theorem evalIQ_eq {E : Type} (ev : E → Except String V) (asList : E → Except String (Option (List V)))
    (k : String) (e : E) (v : V) (h : ev e = .ok v) :
    evalIQ ev asList (.eq k e) = .ok (.eq k v) ∧ evalIQ ev asList (.arr k e) = .ok (.arr k v) := by
  simp [evalIQ, h, bind, Except.bind, pure, Except.pure]

/-! ## `new` and the per-row node set -/

/-- node_by_index_scan.rs: labels after the first are post-filtered. -/
def extraLabels {L : Type} (labels : List L) : Option (List L) :=
  if labels.length > 1 then some labels.tail else none

structure IxSt (L : Type) where
  alias : Nat
  extra : Option (List L)

-- RUST graph/src/runtime/ops/node_by_index_scan.rs `NodeByIndexScanOp::new` [PROVEN] IndexScan.IxSt.new/extraLabels: ixNew_spec
def IxSt.new {L : Type} (alias : Nat) (labels : List L) : IxSt L := ⟨alias, extraLabels labels⟩

theorem ixNew_spec {L : Type} (alias : Nat) (l : L) (ls : List L) :
    (IxSt.new alias [l]).extra = none ∧ (IxSt.new alias (l :: ls)).extra = (if ls = [] then none else some ls) := by
  refine ⟨rfl, ?_⟩
  cases ls <;> simp [IxSt.new, extraLabels]

/-- node_by_index_scan.rs: what the index answers (rows, or `None`), else a label scan that checks
the predicate itself (`node_holds`, since #3751: the planner dropped it), then the extra-label filter.
`idx q` is the served rows (the index's, or a building column's filtered scan) after the
`node_hit_confirmed` filter #4198 applies when the query may return `Bool` false hits or has staged
attribute writes (native_index `scanOpH_confirmed`, `scanOpH_staged`, `falseHit_ambiguous`). -/
def scanRow {N L : Type} (idx : IQ V → List N) (byLabel : List N) (holds : IQ V → N → Bool)
    (hasLabel : N → L → Bool) (extra : Option (List L)) (q : IQ V) : List N :=
  let base := if canUse q then idx q else byLabel.filter (holds q)
  match extra with
  | some ls => base.filter fun n => ls.all (hasLabel n)
  | none => base

/-- Index contract (FFI) and the fallback's: the index answers the first label's nodes satisfying `q`
when `canUse q`; otherwise `holds` decides exactly as `sat`. -/
def IndexSound {N : Type} (idx : IQ V → List N) (byLabel : List N) (holds sat : IQ V → N → Bool) : Prop :=
  ∀ q n, (canUse q = true → (n ∈ idx q ↔ n ∈ byLabel ∧ sat q n = true)) ∧
    (canUse q = false → holds q n = sat q n)

/-- **Index scan is exact** (the planner drops the predicate it hands an index scan since #3751, so the
scan checks it itself): every node of the first label that satisfies the query and carries the extra
labels is emitted, and only nodes of the first label are. -/
theorem scanRow_spec {N L : Type} (idx : IQ V → List N) (byLabel : List N) (hasLabel : N → L → Bool)
    (holds sat : IQ V → N → Bool) (hs : IndexSound idx byLabel holds sat) (extra : Option (List L))
    (q : IQ V) (n : N) :
    (n ∈ byLabel → sat q n = true → (extra.all fun ls => ls.all (hasLabel n)) →
      n ∈ scanRow idx byLabel holds hasLabel extra q) ∧
    (n ∈ scanRow idx byLabel holds hasLabel extra q → n ∈ byLabel) := by
  have base_in : n ∈ byLabel → sat q n = true →
      n ∈ (if canUse q then idx q else byLabel.filter (holds q)) := by
    intro h1 h2; split
    · rename_i hc; exact ((hs q n).1 hc).mpr ⟨h1, h2⟩
    · rename_i hc
      have hf : canUse q = false := by simpa using hc
      exact List.mem_filter.mpr ⟨h1, by rw [(hs q n).2 hf]; exact h2⟩
  have base_sub : n ∈ (if canUse q then idx q else byLabel.filter (holds q)) → n ∈ byLabel := by
    split
    · rename_i hc; exact fun h => (((hs q n).1 hc).mp h).1
    · exact fun h => (List.mem_filter.mp h).1
  unfold scanRow
  constructor
  · intro h1 h2 h3
    cases extra with
    | none => exact base_in h1 h2
    | some ls => simp only [Option.all_some] at h3; exact List.mem_filter.mpr ⟨base_in h1 h2, h3⟩
  · intro h
    cases extra with
    | none => exact base_sub h
    | some ls => exact base_sub (List.mem_filter.mp h).1

/-! ## Vector scan -/

inductive VA where
  | str (s : String) | int (i : Int) | vec (n : Nat) | other

-- RUST graph/src/runtime/ops/node_by_vector_scan.rs `eval_vector_args` [PROVEN] IndexScan.vecArgs: vecArgs_ok, vecArgs_bad_k
/-- node_by_vector_scan.rs: label, attribute (strings), `k > 0`, a `vecf32`;
anything else is "Invalid arguments for procedure '…'"; evaluation errors pass through. -/
def vecArgs (proc : String) (l a k v : Except String VA) : Except String (String × String × Nat × Nat) := do
  let invalid := s!"Invalid arguments for procedure '{proc}'"
  let ls ← match ← l with | .str s => pure s | _ => throw invalid
  let as ← match ← a with | .str s => pure s | _ => throw invalid
  let kv ← match ← k with | .int n => if n > 0 then pure n.toNat else throw invalid | _ => throw invalid
  let vv ← match ← v with | .vec n => pure n | _ => throw invalid
  pure (ls, as, kv, vv)

theorem vecArgs_ok (proc ls as : String) (n : Int) (vv : Nat) (hn : n > 0) :
    vecArgs proc (.ok (.str ls)) (.ok (.str as)) (.ok (.int n)) (.ok (.vec vv)) = .ok (ls, as, n.toNat, vv) := by
  simp [vecArgs, hn, bind, Except.bind, pure, Except.pure]

theorem vecArgs_bad_k (proc ls as : String) (n : Int) (v : Except String VA) (hn : ¬ n > 0) :
    vecArgs proc (.ok (.str ls)) (.ok (.str as)) (.ok (.int n)) v =
      .error s!"Invalid arguments for procedure '{proc}'" := by
  simp [vecArgs, hn, bind, Except.bind, throw, throwThe, MonadExceptOf.throw, pure, Except.pure]

/-- node_by_vector_scan.rs: bind the node id, plus the score column when named. -/
structure VecSt where
  nodeCol : Nat
  scoreCol : Option Nat
  cap : Option Nat

-- RUST graph/src/runtime/ops/node_by_vector_scan.rs `NodeByVectorScanOp::new` [PROVEN] IndexScan.VecSt.new: vecNew_spec
def VecSt.new (node : Nat) (score : Option Nat) : VecSt := ⟨node, score, none⟩

theorem vecNew_spec (n : Nat) (s : Option Nat) :
    (VecSt.new n s).nodeCol = n ∧ (VecSt.new n s).scoreCol = s ∧ (VecSt.new n s).cap = none :=
  ⟨rfl, rfl, rfl⟩

-- RUST graph/src/runtime/ops/node_by_vector_scan.rs `<NodeByVectorScanOp as Iterator>::next` [PROVEN] IndexScan.vecRow: vecRow_spec, scans_stream
/-- One row of `NodeByVectorScanOp::next`: arguments, then the index's `(node, score)`
answer (FFI) emitted as is. -/
def vecRow {N : Type} (q : String → String → Nat → Nat → Except String (List (N × Float)))
    (args : Except String (String × String × Nat × Nat)) : Except String (List (N × Float)) := do
  let (l, a, k, v) ← args
  q l a v k

theorem vecRow_spec {N : Type} (q : String → String → Nat → Nat → Except String (List (N × Float)))
    (l a : String) (k v : Nat) :
    vecRow q (.ok (l, a, k, v)) = q l a v k ∧ ∀ e, vecRow q (.error e) = .error e :=
  ⟨rfl, fun _ => rfl⟩

/-- Both scans drive the shared loop: output rows = per-child-batch expansions, in order
(`Drive.drive_flatten`). -/
theorem scans_stream {C R : Type} (pack : C → List (List R)) (cs : List C) :
    (Drive.drive pack [] cs).flatten = (cs.flatMap pack).flatten := by
  rw [Drive.drive_flatten]; simp

/-! ## Edge index scan (edge_by_index_scan.rs) -/

-- RUST graph/src/runtime/ops/edge_by_index_scan.rs `EdgeByIndexScanOp::can_utilize_index` [PROVEN] IndexScan.canUseE: canUseE_spec; InList arm: canUseE_inListV_eq_or; Point arm: canUseE_pt
/-- `EdgeByIndexScanOp::can_utilize_index` (edge_by_index_scan.rs): as `canUse`, except `ArrayContains` also
refuses integers that lose precision as `f64`. -/
def canUseE : IQ V → Bool
  | .arr _ v => match v with
    | .int i => !losesPrecision i
    | .float | .str _ | .bool _ => true
    | _ => false
  | .and qs => !qs.isEmpty && canUseEL qs
  | .or qs => !qs.isEmpty && canUseEL qs
  | .eq k v => canUse (.eq k v)
  | .range k lo hi a b => canUse (.range k lo hi a b)
  | .pt _ p r => ptServed p r   -- as the node op
  | .inListV _ items => !items.isEmpty && items.all indexable   -- #2383, as the node op
  | .inList _ _ => false
where
  canUseEL : List (IQ V) → Bool
  | [] => true
  | q :: qs => canUseE q && canUseEL qs

/-- The edge op's `IN` rule (#2383) is the node op's, and decides as the `Or` of `Equal`s it replaced. -/
theorem canUseE_inListV_eq_or (k : String) (items : List V) :
    canUseE (.inListV k items) = canUseE (.or (items.map (.eq k))) := by
  have h : ∀ qs : List V, canUseE.canUseEL (qs.map (.eq k)) = qs.all (fun v => indexable v) := by
    intro qs; induction qs with
    | nil => rfl
    | cons v vs ih => simp [canUseE.canUseEL, canUseE, canUse, ih]
  simp only [canUseE, h, List.isEmpty_map]

theorem canUseE_spec (k : String) (v : V) (lo hi : Option V) (a b : Bool) :
    canUseE (.eq k v) = canUse (.eq k v) ∧ canUseE (.range k lo hi a b) = canUse (.range k lo hi a b) ∧
    canUseE (.arr k (.int (2 ^ 60))) = false ∧ canUse (.arr k (.int (2 ^ 60))) = true := by
  refine ⟨by simp [canUseE], by simp [canUseE], by simp only [canUseE]; decide, rfl⟩

theorem canUseE_pt (k : String) (c r : V) : canUseE (.pt k c r) = canUse (.pt k c r) := rfl

/-- edge_by_index_scan.rs: `to` is not bound separately for a self-loop alias. -/
structure EdgeCfg where
  fromA : Nat
  toA : Option Nat
  edge : Nat
  transposed : Bool
  cap : Option Nat

-- RUST graph/src/runtime/ops/edge_by_index_scan.rs `EdgeByIndexScanOp::new` [PROVEN] IndexScan.edgeIxNew: edgeIxNew_spec
def edgeIxNew (fromA toA edge : Nat) (transposed : Bool) : EdgeCfg :=
  ⟨fromA, if toA ≠ fromA then some toA else none, edge, transposed, none⟩

theorem edgeIxNew_spec (f t e : Nat) (tr : Bool) :
    ((edgeIxNew f t e tr).toA = none ↔ t = f) ∧ (edgeIxNew f t e tr).cap = none := by
  refine ⟨by by_cases h : t = f <;> simp [edgeIxNew, h], rfl⟩

/-- edge_by_index_scan.rs (#3081, `ff3d24ba7`): an undirected pattern
(`rp.bidirectional`) sees each edge the index yields once, `src -> dst`, in both
orientations — a self-loop once — as `CondTraverse` does. -/
def orient (bidir : Bool) (base : List (Nat × Nat × Nat)) : List (Nat × Nat × Nat) :=
  if bidir then base.flatMap fun (s, d, e) => (s, d, e) :: (if s ≠ d then [(d, s, e)] else [])
  else base

/-- What `EdgeByIndexScanOp::next` takes as the base of a row: nothing unless `can_utilize_index`; then the
index's answer, or the filtered type scan of a column still building (`Some(Err(scan_filter))`, the rows
`g.relationship_matches` keeps, `[]` when the filter names an attribute no edge has), or `None` when the
native index declines the shape. Same shape as native_index's `scanOp`, which proves this part. -/
def servedE {E : Type} (utilize : Bool) (answer : Option (Except (List E) (List E)))
    (confirm : Option (E → Bool)) : Option (List E) :=
  if utilize then
    match answer with
    | some (.ok rows) => some (match confirm with | some c => rows.filter c | none => rows)
    | some (.error scanned) => some (match confirm with | some c => scanned.filter c | none => scanned)
    | none => none
  else none

-- RUST graph/src/runtime/ops/edge_by_index_scan.rs `<EdgeByIndexScanOp as Iterator>::next` [PROVEN] IndexScan.edgeRow/servedE/orient: edgeBase_spec (index answer, or the holds filter when the index declines), edgeBase_confirmed, edgeBase_building (#4198: index rows and a building column's scan filtered by relationship_hit_confirmed when may_return_false_hits || has_staged_relationship_attrs), edgeRow_sound, orient_mem, orient_length (undirected: both orientations, self-loop once, since #3081), scans_stream
/-- edge_by_index_scan.rs: what the index serves, else the cached full edge list checked by
`relationship_holds`; oriented (`orient`), then the bound-endpoint and same-alias filter
(orientation by `transposed`). `confirm` is `some (relationship_hit_confirmed ..)` when
`q.may_return_false_hits() || runtime.has_staged_relationship_attrs()` (#4198; decided on the float
payload `V` does not keep and on the staged writes, so a parameter here; native_index
`mayReturnFalseHits`, `edgeScanOpH` model it), else `none`; it filters the index's rows and a
building column's filtered scan alike. -/
def edgeRow (answer : Option (Except (List (Nat × Nat × Nat)) (List (Nat × Nat × Nat))))
    (all : List (Nat × Nat × Nat)) (holds : Nat × Nat × Nat → Bool)
    (confirm : Option (Nat × Nat × Nat → Bool)) (q : IQ V)
    (bFrom bTo : Option Nat) (sameAlias transposed bidir : Bool) : List (Nat × Nat × Nat) :=
  let base := orient bidir ((servedE (canUseE q) answer confirm).getD (all.filter holds))
  if bFrom.isSome || bTo.isSome || sameAlias then
    base.filter fun (s, d, _) =>
      let (f, t) := if transposed then (d, s) else (s, d)
      (bFrom.all (· == f)) && (bTo.all (· == t)) && (!sameAlias || f == t)
  else base

/-- The base set of an edge row: when the index is consulted and answers, its rows; when the shape is
declined (or the value is one no index answers exactly), every edge of the type that
`relationship_holds` accepts. -/
theorem edgeBase_spec {E : Type} (utilize : Bool) (answer : Option (Except (List E) (List E)))
    (all : List E) (holds : E → Bool) (rows : List E) (confirm : Option (E → Bool)) :
    (utilize = false → (servedE utilize answer confirm).getD (all.filter holds) = all.filter holds) ∧
    (answer = some (.ok rows) → (servedE true answer none).getD (all.filter holds) = rows) ∧
    (answer = none → (servedE utilize answer confirm).getD (all.filter holds) = all.filter holds) := by
  refine ⟨fun h => by simp [servedE, h], fun h => by simp [servedE, h], fun h => ?_⟩
  cases utilize <;> simp [servedE, h]

/-- **#4198**: when the query may return `Bool` false hits or has staged attribute writes, the index's
rows are kept only if `relationship_hit_confirmed` confirms them. -/
theorem edgeBase_confirmed {E : Type} (answer : Option (Except (List E) (List E)))
    (all : List E) (holds c : E → Bool) (rows : List E) (h : answer = some (.ok rows)) :
    (servedE true answer (some c)).getD (all.filter holds) = rows.filter c := by
  simp [servedE, h]

/-- **#4198**: …and so are the rows of a building column's filtered scan; unconfirmed, they are served
as they are. -/
theorem edgeBase_building {E : Type} (answer : Option (Except (List E) (List E)))
    (all : List E) (holds : E → Bool) (scanned : List E) (h : answer = some (.error scanned)) :
    (∀ c, (servedE true answer (some c)).getD (all.filter holds) = scanned.filter c) ∧
    (servedE true answer none).getD (all.filter holds) = scanned := by
  simp [servedE, h]

/-- Every emitted edge agrees with the bound endpoints (in pattern orientation) and is a loop
when both endpoints share an alias. -/
theorem edgeRow_sound (answer : Option (Except (List (Nat × Nat × Nat)) (List (Nat × Nat × Nat))))
    (all : List (Nat × Nat × Nat)) (holds : Nat × Nat × Nat → Bool)
    (confirm : Option (Nat × Nat × Nat → Bool)) (q : IQ V)
    (bf bt : Option Nat) (sa tr bd : Bool) (s d e : Nat)
    (h : (s, d, e) ∈ edgeRow answer all holds confirm q bf bt sa tr bd) :
    (∀ x, bf = some x → x = (if tr then d else s)) ∧ (∀ x, bt = some x → x = (if tr then s else d)) ∧
    (sa = true → (if tr then d else s) = (if tr then s else d)) := by
  unfold edgeRow at h
  generalize orient bd ((servedE (canUseE q) answer confirm).getD (all.filter holds)) = base at h
  by_cases hc : (bf.isSome || bt.isSome || sa) = true
  · rw [ite_eq_left hc, List.mem_filter] at h
    obtain ⟨_, hp⟩ := h
    cases tr <;> simp only [Bool.and_eq_true, Bool.or_eq_true, Bool.not_eq_true', beq_iff_eq] at hp <;>
      simp only [Bool.false_eq_true, ite_false, ite_true] <;>
      obtain ⟨⟨h1, h2⟩, h3⟩ := hp <;>
      refine ⟨fun x hx => ?_, fun x hx => ?_, fun hs => ?_⟩ <;> simp_all
  · rw [ite_eq_right hc] at h
    simp only [Bool.or_eq_true, not_or, Bool.not_eq_true, Option.isSome_eq_false_iff, Option.isNone_iff_eq_none] at hc
    obtain ⟨⟨h1, h2⟩, h3⟩ := hc
    refine ⟨fun x hx => by simp [h1] at hx, fun x hx => by simp [h2] at hx, fun hs => by simp [h3] at hs⟩

/-- **Undirected scans see both orientations** (#3081): an oriented hit is an index hit read
either way round. -/
theorem orient_mem (base : List (Nat × Nat × Nat)) (x y e : Nat) :
    (x, y, e) ∈ orient true base ↔ (x, y, e) ∈ base ∨ (y, x, e) ∈ base := by
  simp only [orient, ite_true, List.mem_flatMap]
  constructor
  · rintro ⟨⟨s, d, e'⟩, hm, hx⟩
    simp only [List.mem_cons] at hx
    rcases hx with h | h
    · simp at h; obtain ⟨rfl, rfl, rfl⟩ := h; exact Or.inl hm
    · split at h
      · simp at h; obtain ⟨rfl, rfl, rfl⟩ := h; exact Or.inr hm
      · simp at h
  · rintro (h | h)
    · exact ⟨_, h, by simp⟩
    · refine ⟨_, h, ?_⟩
      by_cases hxy : y = x
      · subst hxy; simp
      · simp [hxy]

/-- ... and each index hit yields two rows, a self-loop one: the row count is the hit count
plus the non-loop hit count. A directed scan is unchanged. -/
theorem orient_length (base : List (Nat × Nat × Nat)) :
    (orient true base).length = base.length + (base.filter fun (s, d, _) => s ≠ d).length ∧
    orient false base = base := by
  refine ⟨?_, rfl⟩
  induction base with
  | nil => rfl
  | cons hd tl ih =>
    obtain ⟨s, d, e⟩ := hd
    simp only [orient, ite_true, List.flatMap_cons, List.length_append, List.length_cons] at ih ⊢
    rw [ih]
    by_cases h : s = d
    · simp [h]; omega
    · simp [h]; omega

/-! ## Fulltext scans and the edge vector scan -/

-- RUST graph/src/runtime/ops/node_by_fulltext_scan.rs `<NodeByFulltextScanOp as Iterator>::next` [PROVEN] IndexScan.ftArgs (fulltext index = FFI): ftArgs_spec, ftArgs_ok_iff, ftArgs_nonstring_empty, scans_stream
-- RUST graph/src/runtime/ops/edge_by_fulltext_scan.rs `<EdgeByFulltextScanOp as Iterator>::next` [PROVEN] IndexScan.ftArgs (fulltext index = FFI): ftArgs_spec, ftArgs_ok_iff, ftArgs_nonstring_empty, scans_stream
/-- node_by_fulltext_scan.rs / edge_by_fulltext_scan.rs: label and query must be
strings; a non-string one matches nothing (`.ok none`: the parent row yields no rows, as C);
otherwise the index answer (FFI) is emitted with its scores. -/
def ftArgs (_what : String) (label query : Option String) : Except String (Option (String × String)) :=
  match label with
  | none => .ok none
  | some l => match query with
    | none => .ok none
    | some q => .ok (some (l, q))

theorem ftArgs_spec (w l q : String) :
    ftArgs w (some l) (some q) = .ok (some (l, q)) ∧ ftArgs w none (some q) = .ok none ∧
    ftArgs w (some l) none = .ok none := ⟨rfl, rfl, rfl⟩

/-- `ftArgs` never errors; it queries the index exactly when both arguments are strings. -/
theorem ftArgs_ok_iff (w : String) (l q : Option String) (a : String × String) :
    ftArgs w l q = .ok (some a) ↔ l = some a.1 ∧ q = some a.2 := by
  cases l <;> cases q <;> simp [ftArgs] <;> constructor <;> (try rintro rfl) <;> simp_all

/-- A non-string label/type or query: the parent row expands to no rows (not an error). -/
theorem ftArgs_nonstring_empty (w : String) (l q : Option String) (h : l = none ∨ q = none) :
    ftArgs w l q = .ok none := by
  cases l <;> cases q <;> simp_all [ftArgs]

-- RUST graph/src/runtime/ops/node_by_fulltext_scan.rs `NodeByFulltextScanOp::new` [PROVEN] IndexScan.ftNew: ftNew_spec
-- RUST graph/src/runtime/ops/edge_by_fulltext_scan.rs `EdgeByFulltextScanOp::new` [PROVEN] IndexScan.ftNew: ftNew_spec
-- RUST graph/src/runtime/ops/edge_by_vector_scan.rs `EdgeByVectorScanOp::new` [PROVEN] IndexScan.ftNew/VecSt.new: ftNew_spec
/-- `NodeByFulltextScanOp::new` (:42) / `EdgeByFulltextScanOp::new` (:47): scored column with the
operator's record cap; `EdgeByVectorScanOp::new` (:40): scored column, no cap. -/
def ftNew (ent : Nat) (score : Option Nat) (cap : Option Nat) : VecSt := ⟨ent, score, cap⟩

theorem ftNew_spec (e : Nat) (s c : Option Nat) :
    (ftNew e s c).nodeCol = e ∧ (ftNew e s c).scoreCol = s ∧ (ftNew e s c).cap = c ∧
    VecSt.new e s = ftNew e s none := ⟨rfl, rfl, rfl, rfl⟩

-- RUST graph/src/runtime/ops/edge_by_vector_scan.rs `<EdgeByVectorScanOp as Iterator>::next` [PROVEN] IndexScan.edgeVecRow/vecArgs: edgeVecRow_spec, vecArgs_ok
/-- edge_by_vector_scan.rs: the relationship KNN answer `(src, dst, edge, score)` is
projected to `(edge, score)`. -/
def edgeVecRow (q : String → String → Nat → Nat → Except String (List (Nat × Nat × Nat × Float)))
    (args : Except String (String × String × Nat × Nat)) : Except String (List (Nat × Float)) := do
  let (l, a, k, v) ← args
  let rs ← q l a v k
  pure (rs.map fun (_, _, e, s) => (e, s))

theorem edgeVecRow_spec (q : String → String → Nat → Nat → Except String (List (Nat × Nat × Nat × Float)))
    (l a : String) (k v : Nat) (rs : List (Nat × Nat × Nat × Float)) (h : q l a v k = .ok rs) :
    edgeVecRow q (.ok (l, a, k, v)) = .ok (rs.map fun (_, _, e, s) => (e, s)) := by
  simp [edgeVecRow, h, bind, Except.bind, pure, Except.pure]

end OpsTraverse.IndexScan
