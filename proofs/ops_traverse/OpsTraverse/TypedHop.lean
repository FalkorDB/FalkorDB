import OpsTraverse.CondTraverse
import OpsTraverse.UnionGlue
/-
# #4306: the forward iterator with edge ids, and the typed-hop fast path

| here | there (`cond_traverse.rs`) |
| --- | --- |
| `FwdIt`, `FwdIt.pairsOf` | `enum FwdIter` and `<FwdIter as Iterator>::next` (`Edges` drops the id) |
| `FwdIt.seek`  | `FwdIter::seek` |
| `buildFwd`    | `build_fwd_iter` |
| `typedHop`    | `CondTraverseOp::expand_typed_hop` |

An iterator is modelled by the list it yields from where it stands (as in `UnionStream`):
`seek lo hi` keeps the entries whose row is in `[lo, hi]`. The label tests both paths make
(`LabelProbe::test`, `LabelProbe.test_eq`: = "has every label") are the same filter on either
side and are left out.
-/
namespace OpsTraverse.TypedHop

/-- The pairs of a forward iterator: `Pairs` alone, or one type's pairs with their inline value
(`Tensor::fwd_iter`, versioned_matrix `VMTensorOps.fwdIter`). -/
inductive FwdIt (V : Type) where
  | pairs (l : List (Nat × Nat))
  | edges (l : List ((Nat × Nat) × V))

-- RUST graph/src/runtime/ops/cond_traverse.rs `<FwdIter as Iterator>::next` [PROVEN] TypedHop.FwdIt.pairsOf: pairsOf_edges (the `Edges` arm yields the type's structural pairs, VMTensorOps.structuralIter = fwdIter.map fst)
/-- What `next` yields, in order: the `Edges` arm drops the edge id. -/
def FwdIt.pairsOf {V : Type} : FwdIt V → List (Nat × Nat)
  | .pairs l => l
  | .edges l => l.map (·.1)

theorem pairsOf_edges {V : Type} (l : List ((Nat × Nat) × V)) :
    (FwdIt.edges l).pairsOf = l.map Prod.fst := rfl

def inRange (lo hi : Nat) (p : Nat × Nat) : Bool := decide (lo ≤ p.1) && decide (p.1 ≤ hi)

-- RUST graph/src/runtime/ops/cond_traverse.rs `FwdIter::seek` [PROVEN] TypedHop.FwdIt.seek: pairsOf_seek (either arm seeks the same row range)
def FwdIt.seek {V : Type} (lo hi : Nat) : FwdIt V → FwdIt V
  | .pairs l => .pairs (l.filter (inRange lo hi))
  | .edges l => .edges (l.filter (fun x => inRange lo hi x.1))

theorem pairsOf_seek {V : Type} (it : FwdIt V) (lo hi : Nat) :
    (it.seek lo hi).pairsOf = it.pairsOf.filter (inRange lo hi) := by
  cases it with
  | pairs l => rfl
  | edges l => simp [FwdIt.seek, FwdIt.pairsOf, List.filter_map, Function.comp_def]

-- RUST graph/src/runtime/ops/cond_traverse.rs `build_fwd_iter` [PROVEN] TypedHop.buildFwd: buildFwd_pairs (its pairs are build_unrestricted_iter's, UnionGlue.buildUnrestricted_spec)
/-- `build_fwd_iter`: untyped = the adjacency pairs; a type = its `fwd_iter` (pairs with edge ids),
`None` when the type does not exist. -/
def buildFwd {V Ty : Type} (adj : List (Nat × Nat)) (relEdges : Ty → Option (List ((Nat × Nat) × V))) :
    List Ty → Option (FwdIt V)
  | [] => some (.pairs adj)
  | t :: _ => (relEdges t).map .edges

/-- Its pairs are the ones `build_unrestricted_iter` iterates (a type's structural iterator
being its `fwd_iter` without the values). -/
theorem buildFwd_pairs {V Ty : Type} (adj : List (Nat × Nat))
    (relEdges : Ty → Option (List ((Nat × Nat) × V))) (types : List Ty) :
    (buildFwd adj relEdges types).map FwdIt.pairsOf =
      UnionGlue.buildUnrestricted adj (fun t => (relEdges t).map (List.map Prod.fst)) types := by
  cases types with
  | nil => rfl
  | cons t _ =>
    simp only [buildFwd, UnionGlue.buildUnrestricted]
    cases relEdges t <;> rfl

/-- One pair of the typed hop. `inline = some i`: the pair has the one edge `i` (pushed if free,
whatever `emit_relationship`); `none` is `MULTI_EDGE`: the pair's edges are looked up
(`tensor.get`), the free ones pushed, only the first when `!emit_relationship`. -/
def hopPair (g : Graph) (r : RowIn) (emit : Bool) (p : Nat × Nat) (inline : Option Nat) :
    List (Nat × Nat × Nat) :=
  match inline with
  | some i => if !(r.used.contains i) then [(p.1, p.2, i)] else []
  | none => (if emit then pes g r p else (pes g r p).take 1).map fun e => (p.1, p.2, e)

-- RUST graph/src/runtime/ops/cond_traverse.rs `CondTraverseOp::expand_typed_hop` [PROVEN] TypedHop.typedHop: typedHop_eq_processPairs (= process_pairs on its shape: one type, forward, src bound, dst unbound; taken only while the epoch the ids were read in stands, else expand_row runs), buildFwd_pairs
/-- `expand_typed_hop` (untransposed; transposed swaps the pattern ends of each item, as
`expand_row` does): seek the source's row, then each pair with its inline value. -/
def typedHop (g : Graph) (r : RowIn) (emit : Bool) (src : Nat)
    (es : List ((Nat × Nat) × Option Nat)) : List (Nat × Nat × Nat) :=
  (es.filter (fun x => x.1.1 == src)).flatMap fun x => hopPair g r emit x.1 x.2

/-- **The fast path is `process_pairs`**: on a row with the source bound to `src` and the
destination unbound, when an inline id stands for the pair's single edge (the tensor's encoding,
valid while the epoch stands), it yields what `process_pairs` yields over the same pairs. -/
theorem typedHop_eq_processPairs (g : Graph) (r : RowIn) (emit : Bool) (src : Nat)
    (es : List ((Nat × Nat) × Option Nat)) (hf : r.fromId = some src) (ht : r.toId = none)
    (hinl : ∀ p i, (p, some i) ∈ es → edgesBetween g p.1 p.2 = [i]) :
    typedHop g r emit src es = processPairs g (es.map Prod.fst) false r emit := by
  induction es with
  | nil => rfl
  | cons x t ih =>
    obtain ⟨p, inl⟩ := x
    have ih' := ih (fun q i h => hinl q i (List.mem_cons_of_mem _ h))
    simp only [typedHop, processPairs, List.map_cons, List.flatMap_cons, List.filter_cons] at ih' ⊢
    have hpc : pcond r false p = (p.1 == src) := by
      simp only [pcond, okBound, hf, ht, pf, pt, Option.all_some, Option.all_none, Bool.and_true,
        Bool.false_eq_true, ite_false]
      by_cases hh : p.1 = src
      · simp [hh]
      · have : (src == p.1) = false := by simpa using Ne.symm hh
        rw [this]; simpa using hh
    by_cases hs : (p.1 == src) = true
    · simp only [hs, ite_true, List.flatMap_cons]
      rw [← ih']
      congr 1
      unfold pairRows
      simp only [hpc, hs, ite_true, pf, pt, Bool.false_eq_true, ite_false]
      cases inl with
      | none => rfl
      | some i =>
        have he := hinl p i (by simp)
        simp only [hopPair, pes, he]
        by_cases hm : i ∈ r.used
        · cases emit <;> simp [List.filter, hm]
        · cases emit <;> simp [List.filter, hm]
    · simp only [hs, Bool.false_eq_true, ite_false]
      rw [ih']
      have : pairRows g false r emit p = [] := by
        unfold pairRows; simp [hpc, hs]
      simp [this]

end OpsTraverse.TypedHop
