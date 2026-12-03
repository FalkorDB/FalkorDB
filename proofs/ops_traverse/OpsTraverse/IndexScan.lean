import OpsTraverse.Drive
/-
Index and vector scans (graph/src/runtime/ops/node_by_index_scan.rs, node_by_vector_scan.rs).

| here | there |
| --- | --- |
| `IQ`, `evalIQ`        | `IndexQuery`, `NodeByIndexScanOp::evaluate_index_query` (node_by_index_scan.rs) |
| `indexable`, `canUse` | `can_utilize_index` (:264) and its inner `is_indexable` (:267) |
| `servesRadius`        | `Index::serves_radius` (index/mod.rs, default build) |
| `extraLabels`, `IxSt.new` | `NodeByIndexScanOp::new` (:56) |
| `scanRow`             | the per-row closure of `NodeByIndexScanOp::next` (:293) |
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

/-- node_by_index_scan.rs. `ev` = `ExprEval::eval` on the row; `asList` = the
`Value::List` match of the `InList` arm. -/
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
    | some items => pure (.inListV k (items.filter isScalar))
    | none => throw "IN operator requires a list"
  | .inListV k items => pure (.inListV k items)
where
  evalL ev asList : List (IQ E) → Except String (List (IQ V))
  | [] => pure []
  | q :: qs => do let a ← evalIQ ev asList q; let b ← evalL ev asList qs; pure (a :: b)

/-- `Index::int_loses_f64_precision` (index/mod.rs): `i.unsigned_abs() & 0x7FF0_0000_0000_0000 != 0`
(conservative: any |i| ≥ 2^52 except 2^63 falls back). -/
def losesPrecision (i : Int) : Bool := (i.natAbs &&& 0x7FF0000000000000) != 0

/-- node_by_index_scan.rs. A point is `Index::holds_point_keys()` (#2527): false in the default
(RediSearch) build modelled here, whose GEO field answers only a radius. -/
def indexable : V → Bool
  | .int i => !losesPrecision i
  | .float | .str _ | .bool _ | .null => true
  | _ => false

/-- Whether RediSearch's circle around a point centre reaches past its ±85.05112878° latitude
limit (`|lat| + degrees(search_radius(r) / Point::EARTH_RADIUS) >= GEO_LAT_MAX`, the circle
`distance()` accepts, on its own 6378140 m sphere, widened by the slack). Float geodesy over
coordinates `V` does not keep: left abstract. -/
opaque pastMercator : V → V → Bool

/-- `Index::serves_radius` (index/mod.rs, default build, #2527): a point centre with a numeric radius
is served unless the circle reaches past the latitudes RediSearch indexes; any other centre or
radius (`NULL`, not a number) is served, the index answering empty. -/
def servesRadius (c r : V) : Bool :=
  match c, r with
  | .point, .int _ | .point, .float => !pastMercator c r
  | _, _ => true

/-- node_by_index_scan.rs -/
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
  -- #2527: `IndexQuery::Point { point, radius, .. } => Index::serves_radius(point, radius)`
  | .pt _ p r => servesRadius p r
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

/-- `IN list` keeps only the scalar items, in order, as one `InList` (since #2383; before it was an
`Or` of equalities over the same members, which `canUse_inListV_eq_or` shows decides alike). Known W2-index-3, still open on main:
a non-scalar item — date, array — is dropped before the index is asked. -/
theorem evalIQ_inList {E : Type} (ev : E → Except String V) (asList : E → Except String (Option (List V)))
    (k : String) (l : E) (items : List V) (h : asList l = .ok (some items)) :
    evalIQ ev asList (.inList k l) = .ok (.inListV k (items.filter isScalar)) := by
  simp [evalIQ, h, bind, Except.bind, pure, Except.pure]

/-- **#2383 keeps the fallback rule.** A list reaches the index iff its members, as an `Or` of
`Equal`s, would have (the Rust test `in_list_reaches_the_index_on_the_same_terms_as_an_or_of_its_members`):
non-empty and every member indexable. Hence `IN [NULL]` (filtered to empty) falls back to a label scan. -/
theorem canUse_inListV_eq_or (k : String) (items : List V) :
    canUse (.inListV k items) = canUse (.or (items.map (.eq k))) := by
  simp only [canUse, canUseL_iff, List.isEmpty_map, List.all_map]
  rfl

theorem canUse_inListV_empty (k : String) : canUse (.inListV k []) = false := rfl

/-- **A point equality, range or `IN` list is not sent to the index** (#2527; was W2-index-2): RediSearch
holds no point keys, so `n.loc = point(..)` scans the label and the retained `Filter` decides. Before,
the index was asked and answered nothing. -/
theorem canUse_point (k : String) (lo hi : Option V) (a b : Bool) (items : List V) :
    canUse (.eq k .point) = false ∧ canUse (.range k (some .point) hi a b) = false ∧
    canUse (.range k lo (some .point) a b) = false ∧ (.point ∈ items → canUse (.inListV k items) = false) := by
  refine ⟨rfl, by simp [canUse, indexable], by simp [canUse, indexable], fun h => ?_⟩
  simp only [canUse, Bool.and_eq_false_iff, List.all_eq_false]
  exact Or.inr ⟨_, h, by simp [indexable]⟩

/-- **A radius query is sent to the index exactly when `serves_radius`** (#2527): a non-point or
`NULL` centre, or a non-numeric radius, always; a point centre with a numeric radius unless the
circle passes RediSearch's latitude limit. The edge op decides alike (`canUseE_pt`). -/
theorem canUse_pt (k : String) (c r : V) :
    canUse (.pt k c r) = servesRadius c r ∧
    (c ≠ .point → servesRadius c r = true) ∧ servesRadius .point .null = true ∧
    (∀ i, servesRadius .point (.int i) = !pastMercator .point (.int i)) := by
  refine ⟨rfl, fun h => ?_, rfl, fun _ => rfl⟩
  cases c <;> simp_all [servesRadius]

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

def IxSt.new {L : Type} (alias : Nat) (labels : List L) : IxSt L := ⟨alias, extraLabels labels⟩

theorem ixNew_spec {L : Type} (alias : Nat) (l : L) (ls : List L) :
    (IxSt.new alias [l]).extra = none ∧ (IxSt.new alias (l :: ls)).extra = (if ls = [] then none else some ls) := by
  refine ⟨rfl, ?_⟩
  cases ls <;> simp [IxSt.new, extraLabels]

/-- node_by_index_scan.rs: index answer (or label scan), then the extra-label filter. -/
def scanRow {N L : Type} (idx : IQ V → List N) (byLabel : List N) (hasLabel : N → L → Bool)
    (extra : Option (List L)) (q : IQ V) : List N :=
  let base := if canUse q then idx q else byLabel
  match extra with
  | some ls => base.filter fun n => ls.all (hasLabel n)
  | none => base

/-- Index contract (FFI): the index answers the first label's nodes satisfying `q`. -/
def IndexSound {N : Type} (idx : IQ V → List N) (byLabel : List N) (sat : IQ V → N → Bool) : Prop :=
  ∀ q n, canUse q → (n ∈ idx q ↔ n ∈ byLabel ∧ sat q n = true)

/-- **Index scan is a sound pre-filter**: every node of the first label that satisfies the
query and carries the extra labels is emitted, and only nodes of the first label are
(the `Filter` the planner keeps above then makes the result exact). -/
theorem scanRow_spec {N L : Type} (idx : IQ V → List N) (byLabel : List N) (hasLabel : N → L → Bool)
    (sat : IQ V → N → Bool) (hs : IndexSound idx byLabel sat) (extra : Option (List L)) (q : IQ V) (n : N) :
    (n ∈ byLabel → sat q n = true → (extra.all fun ls => ls.all (hasLabel n)) →
      n ∈ scanRow idx byLabel hasLabel extra q) ∧
    (n ∈ scanRow idx byLabel hasLabel extra q → n ∈ byLabel) := by
  have base_in : n ∈ byLabel → sat q n = true → n ∈ (if canUse q then idx q else byLabel) := by
    intro h1 h2; split
    · rename_i hc; exact (hs q n hc).mpr ⟨h1, h2⟩
    · exact h1
  have base_sub : n ∈ (if canUse q then idx q else byLabel) → n ∈ byLabel := by
    split
    · rename_i hc; exact fun h => ((hs q n hc).mp h).1
    · exact id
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

def VecSt.new (node : Nat) (score : Option Nat) : VecSt := ⟨node, score, none⟩

theorem vecNew_spec (n : Nat) (s : Option Nat) :
    (VecSt.new n s).nodeCol = n ∧ (VecSt.new n s).scoreCol = s ∧ (VecSt.new n s).cap = none :=
  ⟨rfl, rfl, rfl⟩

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

/-- edge_by_index_scan.rs: as `canUse`, except `ArrayContains` also refuses integers that
lose precision as `f64`. -/
def canUseE : IQ V → Bool
  | .arr _ v => match v with
    | .int i => !losesPrecision i
    | .float | .str _ | .bool _ => true
    | _ => false
  | .and qs => !qs.isEmpty && canUseEL qs
  | .or qs => !qs.isEmpty && canUseEL qs
  | .eq k v => canUse (.eq k v)
  | .range k lo hi a b => canUse (.range k lo hi a b)
  | .pt _ p r => servesRadius p r   -- #2527, as the node op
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

/-- edge_by_index_scan.rs: the index answer (or the cached full edge list), oriented
(`orient`), then the bound-endpoint and same-alias filter (orientation by `transposed`). -/
def edgeRow (idx : IQ V → List (Nat × Nat × Nat)) (all : List (Nat × Nat × Nat)) (q : IQ V)
    (bFrom bTo : Option Nat) (sameAlias transposed bidir : Bool) : List (Nat × Nat × Nat) :=
  let base := orient bidir (if canUseE q then idx q else all)
  if bFrom.isSome || bTo.isSome || sameAlias then
    base.filter fun (s, d, _) =>
      let (f, t) := if transposed then (d, s) else (s, d)
      (bFrom.all (· == f)) && (bTo.all (· == t)) && (!sameAlias || f == t)
  else base

/-- Every emitted edge agrees with the bound endpoints (in pattern orientation) and is a loop
when both endpoints share an alias. -/
theorem edgeRow_sound (idx : IQ V → List (Nat × Nat × Nat)) (all : List (Nat × Nat × Nat)) (q : IQ V)
    (bf bt : Option Nat) (sa tr bd : Bool) (s d e : Nat)
    (h : (s, d, e) ∈ edgeRow idx all q bf bt sa tr bd) :
    (∀ x, bf = some x → x = (if tr then d else s)) ∧ (∀ x, bt = some x → x = (if tr then s else d)) ∧
    (sa = true → (if tr then d else s) = (if tr then s else d)) := by
  unfold edgeRow at h
  generalize orient bd (if canUseE q = true then idx q else all) = base at h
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

/-! ### Hit cache of a row-invariant edge index query (#3592) -/

/-- `collect_hits` (edge_by_index_scan.rs): the hits oriented as `orient` does, refused (`none`)
when appending one more would pass `max` (checked before each append). -/
def collectHitsGo (bidir : Bool) (max : Nat) :
    List (Nat × Nat × Nat) → List (Nat × Nat × Nat) → Option (List (Nat × Nat × Nat))
  | acc, [] => some acc
  | acc, (s, d, e) :: rest =>
    if acc.length = max then none
    else if bidir && s != d then
      if (acc ++ [(s, d, e)]).length = max then none
      else collectHitsGo bidir max (acc ++ [(s, d, e)] ++ [(d, s, e)]) rest
    else collectHitsGo bidir max (acc ++ [(s, d, e)]) rest

def collectHits (hits : List (Nat × Nat × Nat)) (bidir : Bool) (max : Nat) :
    Option (List (Nat × Nat × Nat)) :=
  collectHitsGo bidir max [] hits

/-- The part of `orient` one hit contributes. -/
theorem orient_cons (bidir : Bool) (s d e : Nat) (tl : List (Nat × Nat × Nat)) :
    orient bidir ((s, d, e) :: tl) =
      (if bidir && s != d then [(s, d, e), (d, s, e)] else [(s, d, e)]) ++ orient bidir tl := by
  cases bidir
  · simp [orient]
  · by_cases h : s = d
    · subst h; simp [orient]
    · simp [orient, h]

theorem collectHitsGo_sound (bidir : Bool) (max : Nat) :
    ∀ (hits acc l : List (Nat × Nat × Nat)), collectHitsGo bidir max acc hits = some l →
      acc.length ≤ max → l = acc ++ orient bidir hits ∧ l.length ≤ max := by
  intro hits
  induction hits with
  | nil =>
    intro acc l h hm
    simp only [collectHitsGo, Option.some.injEq] at h; subst h
    exact ⟨by cases bidir <;> simp [orient], hm⟩
  | cons hd tl ih =>
    intro acc l h hm
    obtain ⟨s, d, e⟩ := hd
    rw [orient_cons]
    simp only [collectHitsGo] at h
    split at h
    · simp at h
    · rename_i h0
      split at h
      · rename_i hb
        split at h
        · simp at h
        · rename_i h1
          simp only [List.length_append, List.length_cons, List.length_nil] at h1
          obtain ⟨rfl, hl⟩ := ih _ _ h (by simp; omega)
          exact ⟨by simp [hb], hl⟩
      · rename_i hb
        obtain ⟨rfl, hl⟩ := ih _ _ h (by simp; omega)
        exact ⟨by simp [hb], hl⟩

/-- A kept hit list is exactly what the per-row scan orients (`orient`), within the budget. -/
theorem collectHits_sound (hits l : List (Nat × Nat × Nat)) (bidir : Bool) (max : Nat)
    (h : collectHits hits bidir max = some l) : l = orient bidir hits ∧ l.length ≤ max := by
  obtain ⟨rfl, hl⟩ := collectHitsGo_sound bidir max hits [] l h (by simp)
  exact ⟨by simp, by simpa using hl⟩

theorem collectHitsGo_fits (bidir : Bool) (max : Nat) :
    ∀ (hits acc : List (Nat × Nat × Nat)), acc.length + (orient bidir hits).length ≤ max →
      collectHitsGo bidir max acc hits = some (acc ++ orient bidir hits) := by
  intro hits
  induction hits with
  | nil => intro acc _; cases bidir <;> simp [collectHitsGo, orient]
  | cons hd tl ih =>
    intro acc hle
    obtain ⟨s, d, e⟩ := hd
    rw [orient_cons] at hle ⊢
    simp only [collectHitsGo]
    by_cases hb : (bidir && s != d) = true
    · simp only [hb, ite_true, List.length_append, List.length_cons, List.length_nil] at hle ⊢
      rw [ite_eq_right (by omega), ite_eq_right (by simp; omega), ih _ (by simp; omega)]; simp
    · simp only [hb, Bool.false_eq_true, ite_false, List.length_append, List.length_cons,
        List.length_nil] at hle ⊢
      rw [ite_eq_right (by omega), ih _ (by simp; omega)]; simp

/-- `collect_hits` refuses (`none`) exactly when the oriented hits pass the budget. -/
theorem collectHits_some_iff (hits : List (Nat × Nat × Nat)) (bidir : Bool) (max : Nat) :
    (collectHits hits bidir max).isSome ↔ (orient bidir hits).length ≤ max := by
  constructor
  · intro h
    cases hk : collectHits hits bidir max with
    | none => simp [hk] at h
    | some l =>
      obtain ⟨rfl, hl⟩ := collectHits_sound _ _ _ _ hk
      exact hl
  · intro h
    unfold collectHits
    rw [collectHitsGo_fits bidir max hits [] (by simpa using h)]
    rfl

/-- `HitCache::lookup`'s endpoint key: the pattern's `from` is the edge's dst when transposed. -/
def endpointOf (transposed wantFrom : Bool) : Nat × Nat × Nat → Nat
  | (s, d, _) => if wantFrom == transposed then d else s

/-- `HitCache::lookup` (edge_by_index_scan.rs): streams (`none`) when the query writes, reads the
row, went over budget, binds no endpoint, or this is the first bound row; else the kept hits'
bucket of the bound `from` (else `to`) endpoint, which `Bucket::next` walks in order (an absent
bucket is empty). The by-endpoint `HashMap` keeps each bucket in hit order: it is the filter. -/
def hitLookup (write rowInv overBudget : Bool) (seen : Nat) (kept : Option (List (Nat × Nat × Nat)))
    (bFrom bTo : Option Nat) (transposed : Bool) : Option (List (Nat × Nat × Nat)) :=
  if write || !rowInv || overBudget || (bFrom.isNone && bTo.isNone) || seen == 0 then none
  else match kept with
    | none => none
    | some all =>
      match bFrom, bTo with
      | some id, _ => some (all.filter fun h => endpointOf transposed true h == id)
      | none, some id => some (all.filter fun h => endpointOf transposed false h == id)
      | none, none => none

/-- `EdgeByIndexScanOp::next` per row since #3592: a usable query first asks the hit cache
(hits kept = `collect_hits` of the index answer), then filters the bucket as `edgeRow` filters;
otherwise the per-row scan `edgeRow`. -/
def edgeRowCached (idx : IQ V → List (Nat × Nat × Nat)) (all : List (Nat × Nat × Nat)) (q : IQ V)
    (bFrom bTo : Option Nat) (sameAlias transposed bidir : Bool)
    (write rowInv overBudget : Bool) (seen max : Nat) : List (Nat × Nat × Nat) :=
  match (if canUseE q then hitLookup write rowInv overBudget seen (collectHits (idx q) bidir max)
      bFrom bTo transposed else none) with
  | some bucket =>
    bucket.filter fun (s, d, _) =>
      let (f, t) := if transposed then (d, s) else (s, d)
      (bFrom.all (· == f)) && (bTo.all (· == t)) && (!sameAlias || f == t)
  | none => edgeRow idx all q bFrom bTo sameAlias transposed bidir

/-- **The hit cache changes no row** (#3592): whether a row is served from the kept hits'
bucket or by re-running the index query, it gets exactly `edgeRow`'s edges, in order (the
cache is built from the same evaluated query, which `query_is_row_invariant` makes
row-independent). So `edgeRow_sound`, `orient_mem`, `orient_length` hold for the cached path. -/
theorem edgeRowCached_eq (idx : IQ V → List (Nat × Nat × Nat)) (all : List (Nat × Nat × Nat))
    (q : IQ V) (bf bt : Option Nat) (sa tr bd w ri ob : Bool) (seen max : Nat) :
    edgeRowCached idx all q bf bt sa tr bd w ri ob seen max = edgeRow idx all q bf bt sa tr bd := by
  unfold edgeRowCached
  cases hq : canUseE q
  · simp
  · simp only [ite_true]
    by_cases hg : (w || !ri || ob || (bf.isNone && bt.isNone) || seen == 0) = true
    · simp only [hitLookup, hg, ite_true]
    · simp only [hitLookup, hg, Bool.false_eq_true, ite_false]
      cases hk : collectHits (idx q) bd max with
      | none => rfl
      | some kept =>
        obtain ⟨rfl, _⟩ := collectHits_sound _ _ _ _ hk
        unfold edgeRow
        cases bf with
        | some id =>
          simp only [hq, ite_true, Option.isSome_some, Bool.true_or, List.filter_filter]
          apply List.filter_congr
          rintro ⟨s, d, e⟩ _
          cases tr <;> by_cases h1 : id = s <;> by_cases h2 : id = d <;> simp_all [endpointOf]
        | none =>
          cases bt with
          | none => simp at hg
          | some id =>
            simp only [hq, ite_true, Option.isSome_some, Bool.or_true, Bool.true_or, List.filter_filter]
            apply List.filter_congr
            rintro ⟨s, d, e⟩ _
            cases tr <;> by_cases h1 : id = s <;> by_cases h2 : id = d <;> simp_all [endpointOf]

/-- A row served from the cache is sound as `edgeRow_sound` states. -/
theorem edgeRowCached_sound (idx : IQ V → List (Nat × Nat × Nat)) (all : List (Nat × Nat × Nat))
    (q : IQ V) (bf bt : Option Nat) (sa tr bd w ri ob : Bool) (seen max : Nat) (s d e : Nat)
    (h : (s, d, e) ∈ edgeRowCached idx all q bf bt sa tr bd w ri ob seen max) :
    (∀ x, bf = some x → x = (if tr then d else s)) ∧ (∀ x, bt = some x → x = (if tr then s else d)) ∧
    (sa = true → (if tr then d else s) = (if tr then s else d)) := by
  rw [edgeRowCached_eq] at h; exact edgeRow_sound idx all q bf bt sa tr bd s d e h

/-! ## Fulltext scans and the edge vector scan -/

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

/-- `NodeByFulltextScanOp::new` (:42) / `EdgeByFulltextScanOp::new` (:47): scored column with the
operator's record cap; `EdgeByVectorScanOp::new` (:40): scored column, no cap. -/
def ftNew (ent : Nat) (score : Option Nat) (cap : Option Nat) : VecSt := ⟨ent, score, cap⟩

theorem ftNew_spec (e : Nat) (s c : Option Nat) :
    (ftNew e s c).nodeCol = e ∧ (ftNew e s c).scoreCol = s ∧ (ftNew e s c).cap = c ∧
    VecSt.new e s = ftNew e s none := ⟨rfl, rfl, rfl, rfl⟩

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
