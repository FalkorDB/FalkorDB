import OpsTraverse.CondTraverse
import OpsTraverse.UnionGlue
/-
# CondTraverse typed-hop fast path (#4401)

| here | there |
| --- | --- |
| `Inline`, `Ent`          | one entry of `Tensor::fwd_iter`: `(src, dst, inline)`, `inline` the pair's only edge id or `MULTI_EDGE` |
| `FwdIter`, `seek`, `next` | `FwdIter::{Pairs, Edges}`, `FwdIter::seek`, `<FwdIter as Iterator>::next` (`cond_traverse.rs`) |
| `buildFwd`               | `build_fwd_iter` |
| `hopRows`, `typedHop`    | `CondTraverseOp::expand_typed_hop` (untransposed; the transposed arm only swaps the item, as `expand_row` does) |
| `rowOut`                 | the per-row closure `<CondTraverseOp as Iterator>::next` hands `emit_into` |

`Graph` is the edge list of the pattern's one type (as for `expandRow`). Labels are the
`LabelProbe` answers `srcOk` / `dstOk` (`OpsTraverse.LabelProbe.test_correct`: each is the
`labels.all(node_has_label_id)` that `process_pairs` asks).
-/

namespace OpsTraverse.TypedHop
open OpsTraverse OpsTraverse.UnionGlue

inductive Inline where
  | single (e : Nat)
  | multi
deriving DecidableEq, Repr

abbrev Ent := Nat × Nat × Inline

def pairOf (e : Ent) : Nat × Nat := (e.1, e.2.1)

/-- `FwdIter`: the iterator's whole matrix (`all`) and what is left of its current range (`cur`). -/
inductive FwdIter where
  | pairs (all cur : List (Nat × Nat))
  | edges (all cur : List Ent)

def inRange (lo hi s : Nat) : Bool := decide (lo ≤ s) && decide (s ≤ hi)

-- RUST graph/src/runtime/ops/cond_traverse.rs `FwdIter::seek` [PROVEN] TypedHop.FwdIter.seek: seek_rest (both arms restart on rows [lo, hi] of the same pairs)
/-- `FwdIter::seek`: both arms re-seek their iterator to rows `[lo, hi]`. -/
def FwdIter.seek (lo hi : Nat) : FwdIter → FwdIter
  | .pairs all _ => .pairs all (all.filter (fun p => inRange lo hi p.1))
  | .edges all _ => .edges all (all.filter (fun e => inRange lo hi e.1))

-- RUST graph/src/runtime/ops/cond_traverse.rs `<FwdIter as Iterator>::next` [PROVEN] TypedHop.FwdIter.next: next_some, next_none (the Edges arm yields its pairs, dropping the edge id)
/-- `<FwdIter as Iterator>::next`: `Edges` drops the inline id. -/
def FwdIter.next : FwdIter → Option (Nat × Nat) × FwdIter
  | .pairs all [] => (none, .pairs all [])
  | .pairs all (p :: ps) => (some p, .pairs all ps)
  | .edges all [] => (none, .edges all [])
  | .edges all (e :: es) => (some (pairOf e), .edges all es)

/-- The pairs left to yield. -/
def FwdIter.rest : FwdIter → List (Nat × Nat)
  | .pairs _ c => c
  | .edges _ c => c.map pairOf

/-- The pairs of the whole matrix. -/
def FwdIter.allPairs : FwdIter → List (Nat × Nat)
  | .pairs a _ => a
  | .edges a _ => a.map pairOf

theorem next_some {it it' : FwdIter} {p : Nat × Nat} (h : it.next = (some p, it')) :
    it.rest = p :: it'.rest := by
  cases it with
  | pairs a c => cases c <;> simp_all [FwdIter.next, FwdIter.rest] <;> (obtain ⟨rfl, rfl⟩ := h; rfl)
  | edges a c => cases c <;> simp_all [FwdIter.next, FwdIter.rest] <;> (obtain ⟨rfl, rfl⟩ := h; rfl)

theorem next_none {it it' : FwdIter} (h : it.next = (none, it')) : it.rest = [] := by
  cases it with
  | pairs a c => cases c <;> simp_all [FwdIter.next, FwdIter.rest]
  | edges a c => cases c <;> simp_all [FwdIter.next, FwdIter.rest]

/-- **PROVEN**: after `seek(lo, hi)` both arms yield exactly the matrix's pairs in rows `[lo, hi]`, in
order: an `Edges` iterator is the `Pairs` iterator over the same matrix, plus ids. -/
theorem seek_rest (lo hi : Nat) (it : FwdIter) :
    (it.seek lo hi).rest = it.allPairs.filter (fun p => inRange lo hi p.1) ∧
    (it.seek lo hi).allPairs = it.allPairs := by
  cases it with
  | pairs a c => exact ⟨rfl, rfl⟩
  | edges a c =>
    refine ⟨?_, rfl⟩
    simp only [FwdIter.seek, FwdIter.rest, FwdIter.allPairs, List.filter_map]
    rfl

-- RUST graph/src/runtime/ops/cond_traverse.rs `build_fwd_iter` [PROVEN] TypedHop.buildFwd: buildFwd_spec (untyped = build_unrestricted_iter's Pairs; one type = Tensor::fwd_iter over the same pairs; None exactly when build_unrestricted_iter is None)
/-- `build_fwd_iter`: untyped is `build_unrestricted_iter` as `Pairs`; otherwise the first type's
`fwd_iter(0, u64::MAX)` (`None` when the type does not exist). -/
def buildFwd {Ty : Type} (adj : List (Nat × Nat)) (relE : Ty → Option (List Ent)) :
    List Ty → Option FwdIter
  | [] => (buildUnrestricted adj (fun _ => none) ([] : List Ty)).map (fun a => .pairs a a)
  | t :: _ => (relE t).map (fun es => .edges es es)

/-- **PROVEN**: `build_fwd_iter` exists exactly when `build_unrestricted_iter` does and walks the
same pairs, given that a type's `fwd_iter` reads the pairs of its structural iterator
(`Tensor::fwd_iter` and `structural_iter` both walk the `m`/`dp`/`dm` layers). -/
theorem buildFwd_spec {Ty : Type} (adj : List (Nat × Nat)) (relE : Ty → Option (List Ent))
    (relP : Ty → Option (List (Nat × Nat)))
    (hrel : ∀ t, (relE t).map (fun es => es.map pairOf) = relP t) (types : List Ty) :
    (buildFwd adj relE types).map FwdIter.allPairs = buildUnrestricted adj relP types := by
  cases types with
  | nil => rfl
  | cons t ts =>
    simp only [buildFwd, buildUnrestricted]
    rw [← hrel t]
    cases relE t <;> rfl

/-- One entry of the typed hop: an inline id is used as is; a `MULTI_EDGE` pair reads its ids
(`tensor.get`), stopping after the first free one when the edge is not emitted. -/
def hopRows (g : Graph) (used : List Nat) (emit : Bool) : Ent → List (Nat × Nat × Nat)
  | (s, d, .single id) => if used.contains id then [] else [(s, d, id)]
  | (s, d, .multi) =>
    let es := (edgesBetween g s d).filter (fun x => !used.contains x)
    (if emit then es else es.take 1).map (fun x => (s, d, x))

/-- What the typed hop pushes from a valid `Edges` iterator for source `src`. -/
def hopOut (g : Graph) (srcOk : Bool) (dstOk : Nat → Bool) (src : Nat) (used : List Nat)
    (emit : Bool) (all : List Ent) : List (Nat × Nat × Nat) :=
  if srcOk then
    ((all.filter (fun e => inRange src src e.1)).filter (fun e => dstOk e.2.1)).flatMap
      (hopRows g used emit)
  else []

-- RUST graph/src/runtime/ops/cond_traverse.rs `CondTraverseOp::expand_typed_hop` [PROVEN] TypedHop.typedHop: typedHop_eq_expandRow (pushes exactly expand_row's rows for a bound source, unbound destination, one type, one direction), typedHop_noMatch, rowOut_eq_expandRow; premise InlineOk = the iterator was built in the current mutation epoch (checked: QueryGraph.epoch_unchanged_no_mut); LabelProbe.test_correct for the label checks
/-- `expand_typed_hop`: `none` = it returned `false` (wrong shape, stale epoch, or an untyped
iterator) and the caller falls back to `expand_row`; `some out` = it returned `true` having pushed
`out`. -/
def typedHop (g : Graph) (shapeOk noMatch epochOk srcOk : Bool) (dstOk : Nat → Bool) (src : Nat)
    (used : List Nat) (emit : Bool) (it : FwdIter) : Option (List (Nat × Nat × Nat)) :=
  if !shapeOk then none
  else if noMatch then some []
  else if !epochOk then none
  else match it with
    | .pairs _ _ => none
    | .edges all _ => some (hopOut g srcOk dstOk src used emit all)

/-- The per-row closure `next` hands `emit_into`: the typed hop, else `expand_row`. -/
def rowOut (hop : Option (List (Nat × Nat × Nat))) (expand : List (Nat × Nat × Nat)) :
    List (Nat × Nat × Nat) :=
  match hop with
  | some out => out
  | none => expand

/-- The iterator matches the graph: its pairs are the type's pairs, and an inline id is the
pair's only edge. Holds for an iterator built in the current epoch. -/
def InlineOk (g : Graph) (all : List Ent) : Prop :=
  all.map pairOf = pairs g ∧ ∀ s d id, (s, d, Inline.single id) ∈ all → edgesBetween g s d = [id]

theorem inRange_self (src s : Nat) : inRange src src s = (src == s) := by
  unfold inRange
  cases h : (src == s)
  · have : src ≠ s := by simpa using h
    rw [Bool.eq_false_iff]; intro hc; simp at hc; omega
  · have : src = s := by simpa using h
    subst this; simp

theorem filter_map_const (s d : Nat) (p : Nat → Bool) (l : List Nat) :
    (l.map (fun x => (s, d, x))).filter (fun x => p x.2.1) = if p d then l.map (fun x => (s, d, x)) else [] := by
  by_cases h : p d
  · simp only [h, ite_true]
    rw [List.filter_eq_self]; intro a ha
    obtain ⟨x, -, rfl⟩ := List.mem_map.1 ha; exact h
  · simp only [h, Bool.false_eq_true, ite_false]
    rw [List.filter_eq_nil_iff]; intro a ha
    obtain ⟨x, -, rfl⟩ := List.mem_map.1 ha; simp [h]

theorem hop_key (g : Graph) (dstOk : Nat → Bool) (src : Nat) (used : List Nat) (emit : Bool) :
    ∀ all : List Ent, (∀ s d id, (s, d, Inline.single id) ∈ all → edgesBetween g s d = [id]) →
      ((all.filter (fun e => inRange src src e.1)).filter (fun e => dstOk e.2.1)).flatMap
          (hopRows g used emit) =
        ((all.map pairOf).flatMap (pairRows g false ⟨some src, none, used⟩ emit)).filter
          (fun x => dstOk x.2.1)
  | [], _ => rfl
  | (s, d, inl) :: rest, h => by
    have ih := hop_key g dstOk src used emit rest (fun s' d' id hm => h s' d' id (List.mem_cons_of_mem _ hm))
    have hpr : pairRows g false ⟨some src, none, used⟩ emit (pairOf (s, d, inl)) =
        if src == s then
          (if emit then pes g ⟨some src, none, used⟩ (s, d)
           else (pes g ⟨some src, none, used⟩ (s, d)).take 1).map (fun e => (s, d, e))
        else [] := by
      unfold pairRows
      simp only [pcond, okBound, pf, pt, pairOf, Option.all_some, Option.all_none, Bool.and_true,
        Bool.false_eq_true, ite_false]
    rw [List.map_cons, List.flatMap_cons, List.filter_append, hpr, ← ih]
    rw [List.filter_cons, inRange_self]
    by_cases hs : (src == s) = true
    · simp only [hs, ite_true]
      rw [filter_map_const, List.filter_cons]
      by_cases hd : dstOk d = true
      · simp only [hd, ite_true, List.flatMap_cons]
        congr 1
        cases inl with
        | single id =>
          have he := h s d id (List.mem_cons_self ..)
          simp only [hopRows, pes, he]
          cases emit <;> by_cases hu : id ∈ used <;> simp [hu]
        | multi => simp [hopRows, pes]
      · simp only [hd, Bool.false_eq_true, ite_false, List.nil_append]
    · simp only [hs, Bool.false_eq_true, ite_false, List.filter_nil, List.nil_append]

/-- **PROVEN** (typed hop = `expand_row`): on its shape, from an iterator of the current epoch,
the typed hop pushes exactly the rows `expand_row` gives (forward scan of a directed pattern from a
bound source to an unbound destination), restricted to destinations that pass the label probe —
the restriction `process_pairs` applies with the same probe. -/
theorem typedHop_eq_expandRow (g : Graph) (dstOk : Nat → Bool) (src : Nat) (used : List Nat)
    (emit : Bool) (all cur : List Ent) (hok : InlineOk g all) :
    typedHop g true false true true dstOk src used emit (.edges all cur) =
      some ((expandRow g false emit ⟨some src, none, used⟩).filter (fun x => dstOk x.2.1)) := by
  simp only [typedHop, Bool.not_true, Bool.false_eq_true, ite_false, hopOut, ite_true]
  congr 1
  rw [hop_key g dstOk src used emit all hok.2]
  simp [expandRow, processPairs, hok.1]

/-- A source that fails its label probe yields nothing, as in `process_pairs`. -/
theorem typedHop_src_fails (g : Graph) (dstOk : Nat → Bool) (src : Nat) (used : List Nat)
    (emit : Bool) (all cur : List Ent) :
    typedHop g true false true false dstOk src used emit (.edges all cur) = some [] := rfl

/-- `no_match` (a label or type that does not exist): nothing, as `expand_row` returns early. -/
theorem typedHop_noMatch (g : Graph) (epochOk srcOk : Bool) (dstOk : Nat → Bool) (src : Nat)
    (used : List Nat) (emit : Bool) (it : FwdIter) :
    typedHop g true true epochOk srcOk dstOk src used emit it = some [] := rfl

/-- A stale epoch or an untyped iterator falls back to `expand_row`. -/
theorem typedHop_fallback (g : Graph) (shapeOk srcOk : Bool) (dstOk : Nat → Bool) (src : Nat)
    (used : List Nat) (emit : Bool) (it : FwdIter) :
    typedHop g shapeOk false false srcOk dstOk src used emit it = none ∧
    typedHop g false false true srcOk dstOk src used emit it = none := by
  cases shapeOk <;> simp [typedHop]

/-- **PROVEN**: the row `next` pushes into the sink is `expand_row`'s, whichever path ran. -/
theorem rowOut_eq_expandRow (g : Graph) (shapeOk noMatch epochOk srcOk : Bool) (dstOk : Nat → Bool)
    (src : Nat) (used : List Nat) (emit : Bool) (it : FwdIter) (expand : List (Nat × Nat × Nat))
    (hshape : shapeOk = true → noMatch = false → epochOk = true → srcOk = true →
      ∀ all cur, it = .edges all cur → InlineOk g all ∧
        expand = (expandRow g false emit ⟨some src, none, used⟩).filter (fun x => dstOk x.2.1))
    (hsrc : shapeOk = true → noMatch = false → epochOk = true → srcOk = false →
      ∀ all cur, it = .edges all cur → expand = [])
    (hnm : shapeOk = true → noMatch = true → expand = []) :
    rowOut (typedHop g shapeOk noMatch epochOk srcOk dstOk src used emit it) expand = expand := by
  cases shapeOk
  · rfl
  cases noMatch
  · cases epochOk
    · rfl
    cases it with
    | pairs a c => rfl
    | edges all cur =>
      cases srcOk
      · rw [typedHop_src_fails]; exact (hsrc rfl rfl rfl rfl all cur rfl).symm
      · obtain ⟨hok, he⟩ := hshape rfl rfl rfl rfl all cur rfl
        rw [typedHop_eq_expandRow g dstOk src used emit all cur hok, he]; rfl
  · rw [typedHop_noMatch]; exact (hnm rfl rfl).symm

end OpsTraverse.TypedHop
