import FalkorNativeIndex.Scan
set_option linter.unusedSimpArgs false

/-!
# The index scan ops after #3751: a decline is a checked scan, not an error

`NodeByIndexScanOp::next` / `EdgeByIndexScanOp::next` ask the native index first. Its rows are served as they
are; a still-building column is served by the filtered scan standing in for it (`ScanFilter`); and everything
else (the predicate is not index-shaped, or the index declines it: no column in this version, a shape no kind
serves) is a **label (type) scan that keeps the entities whose attributes satisfy the query**
(`node_holds` / `relationship_holds`, i.e. `IndexQuery::holds`). The op never raises `unsupported_by_native_index`
(that error is gone), so a decline costs a scan but not a wrong or a missing row. The extra labels of the node
pattern filter every path.

Since #4198 the index's rows for a query that `may_return_false_hits` (an `IN` list holding a `Bool`, or a
number sharing a `Bool`'s key: `0`, `1`, `±0.0`, `1.0`) are filtered by `confirms_hit`: a hit whose value is
ambiguous (a `Bool`, or such a number) is kept only if the query `holds` on it. `falseHit_ambiguous` proves
every false hit the key folding produces is ambiguous, so the confirm drops exactly the false hits.

The index (and the filtered scan of a building column) answers from the committed graph. So the served rows,
on both paths, are also confirmed once the query has staged an attribute write (`has_staged_node_attrs`): a
hit whose read attribute is staged (`staged`) is kept iff the query `holds` on what this query sees
(`confirmsHit_staged`); the others pass as before.
-/

namespace NI

/-! ## False hits of the `Bool` key folding (#4198, `index/mod.rs`) -/

-- RUST graph/src/index/mod.rs `IndexQuery::shares_bool_key` [PROVEN] ScanNew.sharesBoolKey (Int 0/1, Float 0.0/-0.0/1.0; optimizer_scan Index.boolKey): falseHit_ambiguous
/-- `IndexQuery::shares_bool_key`: a number whose key is the one `false` or `true` has
    (`0`, `1`, `0.0`, `-0.0`, `1.0`; `+1.0` is `0x3FF0_0000_0000_0000`). -/
def sharesBoolKey : Value → Bool
  | .int i => i == 0 || i == 1
  | .float f => f == 0 || f == SIGN || f == 4607182418800017408
  | _ => false

/-- A value a key lookup may confuse with one of another kind: a `Bool`, or a number sharing its key. -/
def ambiguousV (v : Value) : Bool :=
  (match v with | .bool _ => true | _ => false) || sharesBoolKey v

mutual
-- RUST graph/src/index/mod.rs `IndexQuery::may_return_false_hits` [PROVEN] ScanNew.mayReturnFalseHits/mayReturnFalseHitsAny (also optimizer_scan Index.mayFalse): falseHit_ambiguous (a false hit only shares a Bool key), scanOpH_confirmed
/-- `IndexQuery::may_return_false_hits`: an `IN` list holding an ambiguous member, anywhere in the query. -/
def mayReturnFalseHits : IndexQuery → Bool
  | .inList _ (some items) => items.any ambiguousV
  | .and cs => mayReturnFalseHitsAny cs
  | .or cs => mayReturnFalseHitsAny cs
  | _ => false
def mayReturnFalseHitsAny : List IndexQuery → Bool
  | [] => false
  | c :: cs => mayReturnFalseHits c || mayReturnFalseHitsAny cs
end

mutual
/-- `IndexQuery::keys`: the attributes the query reads (duplicates do not matter to `confirmsHit`). -/
def queryKeys : IndexQuery → List String
  | .equal k _ | .range k _ _ _ _ | .inList k _ | .arrayContains k _ | .point k _ _ => [k]
  | .and cs => queryKeysAll cs
  | .or cs => queryKeysAll cs
def queryKeysAll : List IndexQuery → List String
  | [] => []
  | c :: cs => queryKeys c ++ queryKeysAll cs
end

-- RUST graph/src/index/mod.rs `IndexQuery::confirms_hit` [PROVEN] ScanNew.confirmsHit/queryKeys/ambiguousV (staged: holds; else !may_return_false_hits: kept; else the Bool-key check): confirmsHit_of_holds, confirmsHit_staged, confirmsHit_exact, confirmsHit_unambiguous, confirmsHit_drops; optimizer_scan Index.confirmHit/hitSel: hitSel_eq, hitSel_confirms, hitSel_inList, utilize_param_sound
/-- `IndexQuery::confirms_hit`: a hit with a staged read attribute (`staged`) is kept iff the query `holds`
    on it; else a query that cannot return false hits keeps it; else a hit whose attributes (`get`) are all
    unambiguous passes, and any other is kept iff the query `holds` on it (`holds` is `IndexQuery::holds` on
    the same `get`). -/
def confirmsHit (q : IndexQuery) (staged : Bool) (get : String → Option Value) (holds : Bool) : Bool :=
  if staged then holds
  else if !mayReturnFalseHits q then true
  else !((queryKeys q).any fun k => (get k).any ambiguousV) || holds

/-- A hit the query holds on is always kept. -/
theorem confirmsHit_of_holds (q : IndexQuery) (staged : Bool) (get : String → Option Value) :
    confirmsHit q staged get true = true := by
  cases staged <;> cases mayReturnFalseHits q <;> simp [confirmsHit]

/-- **A hit with a staged read attribute is kept iff the query holds on what this query sees** (#4198). -/
theorem confirmsHit_staged (q : IndexQuery) (get : String → Option Value) (holds : Bool) :
    confirmsHit q true get holds = holds := by simp [confirmsHit]

/-- A hit of a query that cannot return false hits, none of whose read attributes is staged, is kept. -/
theorem confirmsHit_exact (q : IndexQuery) (get : String → Option Value) (holds : Bool)
    (hm : mayReturnFalseHits q = false) : confirmsHit q false get holds = true := by
  simp [confirmsHit, hm]

/-- A hit with no ambiguous attribute and no staged one is kept without evaluating the query. -/
theorem confirmsHit_unambiguous (q : IndexQuery) (get : String → Option Value) (holds : Bool)
    (h : ∀ k ∈ queryKeys q, ∀ v, get k = some v → ambiguousV v = false) :
    confirmsHit q false get holds = true := by
  simp only [confirmsHit, Bool.false_eq_true, ↓reduceIte]
  split; · rfl
  simp only [Bool.or_eq_true, Bool.not_eq_true', List.any_eq_false]
  left; intro k hk hv
  cases hg : get k with
  | none => simp [hg] at hv
  | some v => simp [hg, h k hk v hg] at hv

/-- An ambiguous hit of a query that may return false hits, which the query does not hold on, is dropped
    (staged or not). -/
theorem confirmsHit_drops (q : IndexQuery) (staged : Bool) (get : String → Option Value) (k : String)
    (v : Value) (hm : mayReturnFalseHits q = true) (hk : k ∈ queryKeys q) (hv : get k = some v)
    (ha : ambiguousV v = true) : confirmsHit q staged get false = false := by
  cases staged
  · simp only [confirmsHit, Bool.false_eq_true, ↓reduceIte, hm, Bool.not_true, Bool.or_false,
      Bool.not_eq_false', List.any_eq_true]
    exact ⟨k, hk, by simp [hv, ha]⟩
  · rfl

/-- **Every false hit of the key folding is ambiguous** (#4198): a stored value `d` sharing its key with a
    `Bool` is a `Bool` or `shares_bool_key`. With `confirmsHit_unambiguous`, `confirms_hit` re-checks every
    hit that may be false and no other. -/
theorem falseHit_ambiguous (d : Value) (hd : d.WF) (b : Bool)
    (h : encodeNumeric d = encodeNumeric (.bool b)) : ambiguousV d = true := by
  have hint : ∀ (i c : Int), c = 0 ∨ c = 1 → I64 i → encodeNumeric (.int i) = encodeNumeric (.int c) → i = c := by
    intro i c hc hi he
    have hb : GoodBound (.int c) := by
      refine ⟨?_, ?_⟩ <;> rcases hc with rfl | rfl
      all_goals first | (unfold I64; omega) | decide
    obtain ⟨kb, hkb⟩ : ∃ kb, encodeNumeric (.int c) = some kb := by
      rcases hc with rfl | rfl <;> exact ⟨_, rfl⟩
    have := (filter_iff_key .eq (.int i) (.int c) hi trivial hb kb hkb).2 ⟨kb, he.trans hkb, by simp [keyPred]⟩
    simp only [cmpPred, compareValue, cmpI] at this
    by_cases h1 : i < c
    · simp [h1] at this
    · by_cases h2 : i = c
      · exact h2
      · simp [h1, h2] at this
  cases d with
  | bool _ => rfl
  | int i =>
    cases b
    · have := hint i 0 (.inl rfl) hd (h.trans (by decide)); simp [ambiguousV, sharesBoolKey, this]
    · have := hint i 1 (.inr rfl) hd (h.trans (by decide)); simp [ambiguousV, sharesBoolKey, this]
  | float f =>
    have hw : f < W := hd
    cases hn : isNaN f
    · cases b
      · have h' : encodeF64 f = encodeF64 0 := by simp [encodeNumeric, hn] at h; exact h.2
        rcases (encodeF64_inj f 0 hw (by decide) hn (by decide)).1 h' with h1 | ⟨h1, _⟩
        · simp [ambiguousV, sharesBoolKey, h1]
        · have : f = 0 ∨ f = SIGN := by simp only [W, SIGN] at hw h1 ⊢; omega
          rcases this with rfl | rfl <;> decide
      · have h' : encodeF64 f = encodeF64 4607182418800017408 := by
          simp [encodeNumeric, hn] at h; exact h.2
        rcases (encodeF64_inj f _ hw (by decide) hn (by decide)).1 h' with h1 | ⟨_, h2⟩
        · simp [ambiguousV, sharesBoolKey, h1]
        · exact absurd h2 (by decide)
    · cases b <;> simp [encodeNumeric, hn] at h <;> exact absurd h (by decide)
  | _ => cases b <;> simp [encodeNumeric] at h <;> exact absurd h (by decide)

/-- What the index serves for one row: its rows or the filtered scan of a building column (since #4198 both
    filtered by `confirm` when the query may return false hits or has staged attribute writes), or nothing
    (`served`). -/
def served {α} (utilize : Bool) (answer : Option (Except (ScanFilter String) (List α)))
    (filtered : ScanFilter String → List α) (confirm : Option (α → Bool)) : Option (List α) :=
  if utilize then
    match answer with
    | some (.ok rows) => some (match confirm with | some c => rows.filter c | none => rows)
    | some (.error f) => some (match confirm with | some c => (filtered f).filter c | none => filtered f)
    | none => none
  else none

-- RUST graph/src/runtime/ops/node_by_index_scan.rs `<NodeByIndexScanOp as Iterator>::next` [PROVEN] scanOpH: scanOpH_declined, scanOpH_served, served_none_iff (the index declines iff `served` is empty), nodeServed_none_iff, edgeServed_none_iff, nodeServed_range, edgeServed_range, nodeScanOpH_declined, edgeScanOpH_declined (post-#3751: a decline is a filtered label scan, never an error); #4198: scanOpH_confirmed, scanOpH_staged (index rows and a building column's scan filtered by node_hit_confirmed when mayReturnFalseHits || has_staged_node_attrs; nodeScanOpH staged)
/-- `next`'s source of entities for one row: what is served, else the scan keeping what `holds` (the
    query's `node_holds` / `relationship_holds` on each entity); then the extra-label filter. `confirm` is
    `some (node_hit_confirmed …)` when `q.may_return_false_hits()`, else `none`. -/
def scanOpH {α} (utilize : Bool) (answer : Option (Except (ScanFilter String) (List α)))
    (filtered : ScanFilter String → List α) (confirm : Option (α → Bool)) (all : List α)
    (holds extra : α → Bool) : List α :=
  (match served utilize answer filtered confirm with
    | some rows => rows
    | none => all.filter holds).filter extra

/-- **A decline is the checked scan**: when the predicate is not index-shaped or the index declines it, the
    op returns exactly the entities of the label (type) that satisfy the query and carry the extra labels. -/
theorem scanOpH_declined {α} (utilize : Bool) (answer : Option (Except (ScanFilter String) (List α)))
    (filtered : ScanFilter String → List α) (confirm : Option (α → Bool)) (all : List α) (holds extra : α → Bool)
    (h : utilize = false ∨ answer = none) :
    scanOpH utilize answer filtered confirm all holds extra = (all.filter holds).filter extra := by
  rcases h with rfl | rfl <;> simp [scanOpH, served]

/-- **What the index serves is returned as is** (rows, or the filtered scan of a building column), then
    the extra labels filter it, when the query cannot return false hits (`confirm = none`). -/
theorem scanOpH_served {α} (answer : Option (Except (ScanFilter String) (List α)))
    (filtered : ScanFilter String → List α) (all : List α) (holds extra : α → Bool) :
    (∀ rows, answer = some (.ok rows) → scanOpH true answer filtered none all holds extra = rows.filter extra) ∧
    (∀ f, answer = some (.error f) → scanOpH true answer filtered none all holds extra = (filtered f).filter extra) := by
  constructor <;> intro r h <;> subst h <;> simp [scanOpH, served]

/-- **#4198: a confirmed query keeps only the confirmed rows**, of the index and of a building column's
    filtered scan alike. -/
theorem scanOpH_confirmed {α} (answer : Option (Except (ScanFilter String) (List α)))
    (filtered : ScanFilter String → List α) (c : α → Bool) (all : List α) (holds extra : α → Bool) :
    (∀ rows, answer = some (.ok rows) →
      scanOpH true answer filtered (some c) all holds extra = (rows.filter c).filter extra) ∧
    (∀ f, answer = some (.error f) →
      scanOpH true answer filtered (some c) all holds extra = ((filtered f).filter c).filter extra) := by
  constructor <;> intro r h <;> subst h <;> simp [scanOpH, served]

/-- **#4198: once the query has staged an attribute write, every served row is confirmed** (index rows and
    the building scan alike), whatever the query; with no staged write and no possible false hit, the rows
    are served as they are. -/
theorem scanOpH_staged {α} (q : IndexQuery) (staged : Bool) (answer : Option (Except (ScanFilter String) (List α)))
    (filtered : ScanFilter String → List α) (c : α → Bool) (all : List α) (holds extra : α → Bool) :
    (staged = true → ∀ rows, answer = some (.ok rows) →
      scanOpH true answer filtered (if mayReturnFalseHits q || staged then some c else none) all holds extra =
        (rows.filter c).filter extra) ∧
    (staged = true → ∀ f, answer = some (.error f) →
      scanOpH true answer filtered (if mayReturnFalseHits q || staged then some c else none) all holds extra =
        ((filtered f).filter c).filter extra) ∧
    (staged = false → mayReturnFalseHits q = false →
      (if mayReturnFalseHits q || staged then some c else none) = none) := by
  refine ⟨fun hs r h => ?_, fun hs r h => ?_, fun hs hm => by simp [hs, hm]⟩ <;>
    subst hs h <;> simp [scanOpH, served]

/-- **The index declines exactly when `served` is empty**: `served` answers `none` for a non-index-shaped
    predicate or a declined one, and only then does the op fall back to the checked label scan. -/
theorem served_none_iff {α} (answer : Option (Except (ScanFilter String) (List α)))
    (filtered : ScanFilter String → List α) (confirm : Option (α → Bool)) :
    served true answer filtered confirm = none ↔ answer = none := by
  cases answer with
  | none => simp [served]
  | some a => cases a <;> simp [served]

/-- `NodeByIndexScanOp::next`, one row: `utilize` is `can_utilize_index`, the answer is
    `query_index_nodes`, the label scan is the pattern's labels' nodes; `confirm` is `node_hit_confirmed`,
    applied (to the index's rows and a building column's filtered scan alike) when
    `q.may_return_false_hits() || runtime.has_staged_node_attrs()` (`staged`, #4198). -/
def nodeScanOpH (g : G) (utilize : Bool) (label : String) (q : IndexQuery) (staged : Bool)
    (holds confirm extra : Nat → Bool) : List Nat :=
  scanOpH utilize (queryIndexNumericNodes g label q) (nodeFilteredScan g label)
    (if mayReturnFalseHits q || staged then some confirm else none) ((g.labelNodes label).getD []) holds extra

/-- `EdgeByIndexScanOp::next`, one row (`confirm` is `relationship_hit_confirmed`, `staged` is
    `has_staged_relationship_attrs`). -/
def edgeScanOpH (g : G) (ep : Nat → Option (Nat × Nat)) (utilize : Bool) (t : String) (q : IndexQuery)
    (staged : Bool) (holds confirm extra : Nat × Nat × Nat → Bool) : List (Nat × Nat × Nat) :=
  scanOpH utilize (queryIndexNumericEdges g ep t q) (edgeFilteredScan g t)
    (if mayReturnFalseHits q || staged then some confirm else none) ((g.typeEdges t).getD []) holds extra

/-- **A node scan the native index declines returns the label's nodes that satisfy the query.** -/
theorem nodeScanOpH_declined (g : G) (label : String) (q : IndexQuery) (staged : Bool)
    (holds confirm extra : Nat → Bool) (h : g.idx.queryColumn .node label q = none) :
    nodeScanOpH g true label q staged holds confirm extra = (((g.labelNodes label).getD []).filter holds).filter extra := by
  apply scanOpH_declined; right
  simp [queryIndexNumericNodes, h]

theorem edgeScanOpH_declined (g : G) (ep : Nat → Option (Nat × Nat)) (t : String) (q : IndexQuery)
    (staged : Bool) (holds confirm extra : Nat × Nat × Nat → Bool)
    (h : g.idx.queryColumn .relationship t q = none) :
    edgeScanOpH g ep true t q staged holds confirm extra = (((g.typeEdges t).getD []).filter holds).filter extra := by
  apply scanOpH_declined; right
  exact (queryIndexNumericEdges_none g ep t q).2 h

/-- The native index declines (`none`) exactly when it has no column or no kind serves the shape: never
    because a column is building. Only then does `nodeScanOpH` take the checked label scan. -/
theorem nodeServed_none_iff (g : G) (label : String) (q : IndexQuery) (c : Option (Nat → Bool)) :
    served true (queryIndexNumericNodes g label q) (nodeFilteredScan g label) c = none ↔
      g.idx.queryColumn .node label q = none := by
  rw [served_none_iff, queryIndexNumericNodes_spec]

theorem edgeServed_none_iff (g : G) (ep : Nat → Option (Nat × Nat)) (t : String) (q : IndexQuery)
    (c : Option (Nat × Nat × Nat → Bool)) :
    served true (queryIndexNumericEdges g ep t q) (edgeFilteredScan g t) c = none ↔
      g.idx.queryColumn .relationship t q = none := by
  rw [served_none_iff, queryIndexNumericEdges_none]

/-- A `Range` on an existing column is never declined and never read from RediSearch (there is none): the
    index serves the node op (rows or the filtered scan) whatever the column's build state, so the label
    scan is not taken. -/
theorem nodeServed_range (g : G) (label key : String) (mn mx : Option Value) (a b : Bool) (c : Option (Nat → Bool))
    (en : IndexEntry) (hen : g.idx.entry .node label key = some en)
    (hmn : ∀ v, mn = some v → isNumericKind v = true ∨ v = .null)
    (hmx : ∀ v, mx = some v → isNumericKind v = true ∨ v = .null) :
    (served true (queryIndexNumericNodes g label (.range key mn mx a b)) (nodeFilteredScan g label) c).isSome = true := by
  have h := queryColumn_range_served g.idx .node label key mn mx a b en hen hmn hmx
  have hn : served true (queryIndexNumericNodes g label (.range key mn mx a b)) (nodeFilteredScan g label) c ≠ none := by
    rw [Ne, nodeServed_none_iff]; intro h0; rw [h0] at h; simp at h
  cases hh : served true (queryIndexNumericNodes g label (.range key mn mx a b)) (nodeFilteredScan g label) c with
  | none => exact absurd hh hn
  | some _ => rfl

theorem edgeServed_range (g : G) (ep : Nat → Option (Nat × Nat)) (t key : String) (mn mx : Option Value)
    (a b : Bool) (c : Option (Nat × Nat × Nat → Bool)) (en : IndexEntry) (hen : g.idx.entry .relationship t key = some en)
    (hmn : ∀ v, mn = some v → isNumericKind v = true ∨ v = .null)
    (hmx : ∀ v, mx = some v → isNumericKind v = true ∨ v = .null) :
    (served true (queryIndexNumericEdges g ep t (.range key mn mx a b)) (edgeFilteredScan g t) c).isSome = true := by
  have h := queryColumn_range_served g.idx .relationship t key mn mx a b en hen hmn hmx
  have hn : served true (queryIndexNumericEdges g ep t (.range key mn mx a b)) (edgeFilteredScan g t) c ≠ none := by
    rw [Ne, edgeServed_none_iff]; intro h0; rw [h0] at h; simp at h
  cases hh : served true (queryIndexNumericEdges g ep t (.range key mn mx a b)) (edgeFilteredScan g t) c with
  | none => exact absurd hh hn
  | some _ => rfl

end NI
