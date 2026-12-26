import FalkorOptimizer.SeekSyntax
import FalkorOptimizer.SeekRows
import FalkorOptimizer.Sequence
/-
# `replace_cartesian_with_index_seek` (#3889): the rewrite

`Filter(F) -> CartesianProduct(.., [Filter* ->] Scan(p), ..)` becomes
`Filter(kept) -> Filter(f₁) -> … -> Filter(moved) -> Scan(p) <- feeders`: the scan reads the other
branches' rows, with the moved conjuncts directly on it (where `utilize_index` /
`utilize_node_by_id` turn them into a seek) and the branch's own filters above them.

This module proves that the rewrite keeps exactly the rows of the original Filter-over-product:
`build_sound` (rows), `seekAt_sound` (the decisions of `try_seek_rewrite` feed it), plus the plan
walk (`scan_chain`, `try_rewrite_at`, the fixed-point loop `replace_cartesian_with_index_seek`).
-/
namespace Falkor.Opt.Seek
open Falkor.Opt

/-- Rows are environments: rows of different CP branches bind disjoint variables. -/
def Disj (xs ys : List Row) : Prop := ∀ x ∈ xs, ∀ y ∈ ys, ∀ v, ¬(x.binds v ∧ y.binds v)

theorem bapp (x y : Row) (v : Var) : (x ++ y).binds v ↔ x.binds v ∨ y.binds v := by
  simp [Row.binds, List.map_append]

theorem get_of_not_binds (x : Row) (v : Var) (h : ¬ x.binds v) : x.get v = .null := by
  unfold Row.get
  have : x.find? (fun p => p.1 == v) = none := by
    rw [List.find?_eq_none]
    intro p hp hpv
    exact h (by simp only [Row.binds, List.mem_map]; exact ⟨p, hp, by simpa using hpv⟩)
  simp [this]

theorem eqv_swap3 (p s q : Row) (hps : ∀ v, ¬(p.binds v ∧ s.binds v))
    (hsq : ∀ v, ¬(s.binds v ∧ q.binds v)) (hpq : ∀ v, ¬(p.binds v ∧ q.binds v)) :
    Eqv (p ++ (s ++ q)) ((p ++ q) ++ s) := by
  intro v
  by_cases hp : p.binds v
  · have hpq' : (p ++ q).binds v := (bapp p q v).2 (Or.inl hp)
    rw [get_append_left p _ v hp, get_append_left _ s v hpq', get_append_left p q v hp]
  · by_cases hs : s.binds v
    · have hq : ¬ q.binds v := fun h => hsq v ⟨hs, h⟩
      have hpq' : ¬ (p ++ q).binds v := fun h => ((bapp p q v).1 h).elim hp hq
      rw [get_append_right p _ v hp, get_append_left s q v hs, get_append_right _ s v hpq']
    · by_cases hq : q.binds v
      · have hpq' : (p ++ q).binds v := (bapp p q v).2 (Or.inr hq)
        rw [get_append_right p _ v hp, get_append_right s q v hs, get_append_left _ s v hpq',
          get_append_right p q v hp]
      · have hpq' : ¬ (p ++ q).binds v := fun h => ((bapp p q v).1 h).elim hp hq
        rw [get_append_right p _ v hp, get_append_right s q v hs, get_append_right _ s v hpq',
          get_of_not_binds q v hq, get_of_not_binds s v hs]

/-- The loops of `cp Pr (cp S Qr)` and `cp (cp Pr Qr) S` visit the same rows, and each pair is the
same environment (the three branches bind disjoint variables). -/
theorem bag_cp_swap (Pr S Qr : List Row) (hps : Disj Pr S) (hsq : Disj S Qr) (hpq : Disj Pr Qr) :
    Bag (cp Pr (cp S Qr)) (cp (cp Pr Qr) S) := by
  have h1 : cp Pr (cp S Qr) =
      Pr.flatMap fun p => S.flatMap fun s => Qr.map fun q => p ++ (s ++ q) := by
    simp [cp, List.map_flatMap, List.map_map, Function.comp_def]
  have h2 : cp (cp Pr Qr) S =
      Pr.flatMap fun p => Qr.flatMap fun q => S.map fun s => (p ++ q) ++ s := by
    simp [cp, List.flatMap_assoc, List.flatMap_map, Function.comp_def]
  rw [h1, h2]
  apply bag_flatMap
  intro p hp
  refine bag_of_perm_f2 (perm_flatMap_swap S Qr (fun s q => p ++ (s ++ q))) ?_
  apply f2_flatMap
  intro q hq
  apply f2_map
  intro s hs
  exact eqv_swap3 p s q (hps p hp s hs) (hsq s hs q hq) (hpq p hp q hq)


/-! ## The plan fragment -/

/-- The operators of the fragment: a `Filter` carries the conjuncts of its predicate (`And(cs)`, or
the lone predicate), `labelScan p nl` is `NodeByLabelScan` of node `p` with `nl` labels, `allScan` is
`AllNodeScan`, `other i` any other sub-plan (its rows are given by `E i`). -/
inductive Op
  | filter (cs : List Expr)
  | cp
  | argument
  | labelScan (p nl : Nat)
  | allScan (p : Nat)
  | other (i : Nat)

abbrev Plan := Seq.T Op

/-- The rows of one operator over its children's rows. A scan with no child reads the node set
`N p`; with a child it reads it once per input row. -/
def combine (E N : Nat → List Row) : Op → List (List Row) → List Row
  | .filter cs, [rows] => rows.filter (fun r => passB (andL cs) r)
  | .cp, ks => cpN ks
  | .labelScan p _, [] => N p
  | .labelScan p _, [feed] => cp feed (N p)
  | .allScan p, [] => N p
  | .allScan p, [feed] => cp feed (N p)
  | .other i, _ => E i
  | _, _ => []

mutual
def evalP (E N : Nat → List Row) : Plan → List Row
  | .node d cs => combine E N d (evalPL E N cs)
def evalPL (E N : Nat → List Row) : List Plan → List (List Row)
  | [] => []
  | c :: cs => evalP E N c :: evalPL E N cs
end

mutual
/-- `child.walk_with(..).any(|d| matches!(d, IR::Argument(_)))`. -/
def hasArg : Plan → Bool
  | .node d cs => (match d with | .argument => true | _ => false) || hasArgL cs
def hasArgL : List Plan → Bool
  | [] => false
  | c :: cs => hasArg c || hasArgL cs
end

-- RUST graph/src/planner/optimizer/replace_cartesian_with_index_seek.rs `scan_chain` [PROVEN] SeekRewrite.scanChain: scanChain_wrap, scanChain_some (a Filter* chain above a childless NodeByLabelScan/AllNodeScan, exactly)
/-- `scan_chain`: the `Filter*` chain above a childless scan: the filters (top first), the scan
and the scanned node. -/
def scanChain : Plan → Option (List (List Expr) × Op × Nat)
  | .node (.filter f) [c] =>
    (scanChain c).map fun (fs, s, p) => (f :: fs, s, p)
  | .node (.labelScan p nl) [] => some ([], .labelScan p nl, p)
  | .node (.allScan p) [] => some ([], .allScan p, p)
  | _ => none

/-- The scan operators `scan_chain` accepts, with their node. -/
def scanVar : Op → Option Nat
  | .labelScan p _ => some p
  | .allScan p => some p
  | _ => none

/-- `Filter(f₁, Filter(f₂, … t))`. -/
def wrapF : List (List Expr) → Plan → Plan
  | [], t => t
  | f :: fs, t => .node (.filter f) [wrapF fs t]

theorem scanChain_wrap (fs : List (List Expr)) (s : Op) (p : Nat) (h : scanVar s = some p) :
    scanChain (wrapF fs (.node s [])) = some (fs, s, p) := by
  induction fs with
  | nil => cases s <;> simp_all [scanVar, wrapF, scanChain]
  | cons f fs ih => simp [wrapF, scanChain, ih]

theorem scanChain_some : ∀ (t : Plan) (fs : List (List Expr)) (s : Op) (p : Nat),
    scanChain t = some (fs, s, p) → t = wrapF fs (.node s []) ∧ scanVar s = some p
  | .node d cs, fs, s, p, h => by
    match d, cs, h with
    | .filter f, [c], h =>
      simp only [scanChain, Option.map_eq_some_iff] at h
      obtain ⟨⟨fs', s', p'⟩, hc, he⟩ := h
      simp only [Prod.mk.injEq] at he
      obtain ⟨rfl, rfl, rfl⟩ := he
      obtain ⟨h1, h2⟩ := scanChain_some c fs' s' p' hc
      exact ⟨by simp [wrapF, h1], h2⟩
    | .labelScan p' nl, [], h =>
      simp only [scanChain, Option.some.injEq, Prod.mk.injEq] at h
      obtain ⟨rfl, rfl, rfl⟩ := h
      exact ⟨rfl, rfl⟩
    | .allScan p', [], h =>
      simp only [scanChain, Option.some.injEq, Prod.mk.injEq] at h
      obtain ⟨rfl, rfl, rfl⟩ := h
      exact ⟨rfl, rfl⟩
    | .filter _, [], h => simp [scanChain] at h
    | .filter _, _ :: _ :: _, h => simp [scanChain] at h
    | .cp, _, h => simp [scanChain] at h
    | .argument, _, h => simp [scanChain] at h
    | .labelScan _ _, _ :: _, h => simp [scanChain] at h
    | .allScan _, _ :: _, h => simp [scanChain] at h
    | .other _, _, h => simp [scanChain] at h


/-! ## Rows -/

theorem evalPL_single (E N : Nat → List Row) (c : Plan) : evalPL E N [c] = [evalP E N c] := rfl

theorem evalPL_append (E N : Nat → List Row) (a b : List Plan) :
    evalPL E N (a ++ b) = evalPL E N a ++ evalPL E N b := by
  induction a with
  | nil => rfl
  | cons x a ih => simp [evalPL, ih]

theorem evalP_wrapF (E N : Nat → List Row) (fs : List (List Expr)) (t : Plan) :
    evalP E N (wrapF fs t) = (evalP E N t).filter (fun r => fs.all (fun f => passB (andL f) r)) := by
  induction fs with
  | nil => exact (List.filter_eq_self.2 (fun _ _ => rfl)).symm
  | cons f fs ih =>
    simp only [wrapF, evalP, evalPL, combine, ih, List.filter_filter, List.all_cons]

theorem evalP_scan (E N : Nat → List Row) (s : Op) (p : Nat) (h : scanVar s = some p) :
    evalP E N (.node s []) = N p := by
  cases s <;> simp_all [scanVar, evalP, evalPL, combine]

/-- A one-branch feed is the branch, several are their product. -/
def feedOf : List Plan → Plan
  | [f] => f
  | l => .node .cp l

theorem evalP_feedOf (E N : Nat → List Row) (l : List Plan) :
    evalP E N (feedOf l) = cpN (evalPL E N l) := by
  match l with
  | [] => rfl
  | [f] => simp [feedOf, evalPL, cpN, cp_unit_right]
  | _ :: _ :: _ => simp [feedOf, evalP, combine]

/-- The replacement: `Filter(kept) -> Filter(f₁) … -> Filter(moved) -> Scan <- feed`
(the `kept` filter only when it is not empty). -/
def build (fs : List (List Expr)) (scan : Op) (feed : Plan) (moved kept : List Expr) : Plan :=
  let chain := wrapF fs (.node (.filter moved) [.node scan [feed]])
  if kept.isEmpty then chain else .node (.filter kept) [chain]

theorem filter_cp_right (P : Row → Bool) (A S : List Row) (h : ∀ a ∈ A, ∀ s, P (a ++ s) = P s) :
    (cp A S).filter P = cp A (S.filter P) := by
  unfold cp
  rw [List.filter_flatMap]
  induction A with
  | nil => rfl
  | cons a A ih =>
    simp only [List.flatMap_cons]
    rw [ih (fun a' ha' => h a' (List.mem_cons_of_mem _ ha'))]
    congr 1
    rw [List.filter_map]
    congr 1
    apply List.filter_congr
    intro s _
    simp [h a (List.mem_cons_self ..) s]

theorem vars_andL (f : List Expr) : (andL f).vars = f.flatMap Expr.vars := by
  induction f with
  | nil => rfl
  | cons c f ih => simp [andL, Expr.vars, ih]

/-- The rows of both plans, with the loops of the product named. -/
theorem build_rows (Pr Qr Ns : List Row) (fs : List (List Expr))
    (F moved kept : List Expr) (hperm : F.Perm (moved ++ kept))
    (hne : ∀ r ∈ cp (cp Pr Qr) Ns, ∀ c ∈ F, ∃ b, passes c r = .ok b)
    (hdis : ∀ a ∈ cp Pr Qr, ∀ f ∈ fs, ∀ c ∈ f, ∀ v ∈ c.vars, ¬ a.binds v)
    (hD1 : Disj Pr Ns) (hD2 : Disj Ns Qr) (hD3 : Disj Pr Qr) :
    Bag ((cp Pr (cp (Ns.filter (fun r => fs.all (fun f => passB (andL f) r))) Qr)).filter
          (fun r => passB (andL F) r))
      ((((cp (cp Pr Qr) Ns).filter (fun r => passB (andL moved) r)).filter
          (fun r => fs.all (fun f => passB (andL f) r))).filter
          (fun r => if kept.isEmpty then true else passB (andL kept) r)) := by
  have hsub : ∀ {S : List Row}, S ⊆ Ns → Disj Pr S ∧ Disj S Qr := fun {S} hS =>
    ⟨fun x hx y hy => hD1 x hx y (hS hy), fun x hx y hy => hD2 x (hS hx) y hy⟩
  have hsub' := hsub (S := Ns.filter (fun r => fs.all (fun f => passB (andL f) r)))
    (fun x hx => (List.mem_filter.1 hx).1)
  refine bag_trans_eq (bag_filter _ (fun r r' h => passB_eqv _ h)
    (bag_cp_swap Pr (Ns.filter _) Qr hsub'.1 hsub'.2 hD3)) ?_
  -- the chain filters read nothing the feeders bind
  have hchain : ∀ a ∈ cp Pr Qr, ∀ s, (fs.all fun f => passB (andL f) (a ++ s)) =
      fs.all (fun f => passB (andL f) s) := by
    intro a ha s
    have hf' : ∀ f ∈ fs, passB (andL f) (a ++ s) = passB (andL f) s := by
      intro f hf
      apply passB_append_right
      intro v hv
      rw [vars_andL, List.mem_flatMap] at hv
      obtain ⟨c, hc, hv'⟩ := hv
      exact hdis a ha f hf c hc v hv'
    rw [Bool.eq_iff_iff]
    simp only [List.all_eq_true]
    exact ⟨fun h f hf => (hf' f hf) ▸ h f hf, fun h f hf => (hf' f hf).symm ▸ h f hf⟩
  rw [← filter_cp_right (fun r => fs.all fun f => passB (andL f) r) _ _ (fun a ha s => by
    exact hchain a ha s)]
  have hsplit : ∀ r ∈ cp (cp Pr Qr) Ns, passB (andL F) r =
      (passB (andL moved) r && (if kept.isEmpty then true else passB (andL kept) r)) := by
    intro r hr
    have hF := hne r hr
    have hmem : ∀ c, c ∈ moved ++ kept → c ∈ F := fun c hc => hperm.mem_iff.2 hc
    rw [passB_andL r F hF, hperm.all_eq, List.all_append,
      passB_andL r moved (fun c hc => hF c (hmem c (List.mem_append_left _ hc)))]
    by_cases hk : kept.isEmpty
    · simp [hk, List.isEmpty_iff.1 hk]
    · simp only [hk, Bool.false_eq_true, ↓reduceIte]
      rw [passB_andL r kept (fun c hc => hF c (hmem c (List.mem_append_right _ hc)))]
  rw [List.filter_filter, List.filter_filter, List.filter_filter]
  apply List.filter_congr
  intro r hr
  rw [hsplit r hr]
  cases passB (andL moved) r <;> cases (fs.all fun f => passB (andL f) r) <;>
    cases (if kept.isEmpty then true else passB (andL kept) r) <;> rfl


theorem evalP_scan_feed (E N : Nat → List Row) (s : Op) (p : Nat) (h : scanVar s = some p)
    (feed : Plan) : evalP E N (.node s [feed]) = cp (evalP E N feed) (N p) := by
  cases s <;> simp_all [scanVar, evalP, evalPL, combine]

theorem evalP_filter (E N : Nat → List Row) (cs : List Expr) (c : Plan) :
    evalP E N (.node (.filter cs) [c]) = (evalP E N c).filter (fun r => passB (andL cs) r) := rfl

theorem evalP_build (E N : Nat → List Row) (fs : List (List Expr)) (s : Op) (p : Nat)
    (hs : scanVar s = some p) (feed : Plan) (moved kept : List Expr) :
    evalP E N (build fs s feed moved kept) =
      (((cp (evalP E N feed) (N p)).filter (fun r => passB (andL moved) r)).filter
          (fun r => fs.all (fun f => passB (andL f) r))).filter
        (fun r => if kept.isEmpty then true else passB (andL kept) r) := by
  unfold build
  have hin : evalP E N (wrapF fs (.node (.filter moved) [.node s [feed]])) =
      (((cp (evalP E N feed) (N p)).filter (fun r => passB (andL moved) r)).filter
          (fun r => fs.all (fun f => passB (andL f) r))) := by
    rw [evalP_wrapF, evalP_filter, evalP_scan_feed E N s p hs feed]
  by_cases hk : kept.isEmpty
  · simp only [hk, ↓reduceIte, hin]
    exact (List.filter_eq_self.2 (fun _ _ => rfl)).symm
  · simp only [hk, Bool.false_eq_true, ↓reduceIte]
    rw [evalP_filter, hin]


/-- **The rewrite keeps exactly the rows.** `F` is the conjuncts of the original filter, split into
the conjuncts `moved` onto the scan and the `kept` above; the branch is `Filter* -> Scan p` among
`pre`/`post`. Provided no conjunct raises an error (`hne`; the guard `safe_key` is `safeKey_noErr`),
the branches bind disjoint variables (`hD*`) and the branch's own filters read none of the
feeders' variables (`hdis`), the rewritten plan produces the same rows as
`Filter(F) -> CartesianProduct(pre, branch, post)`, as a bag (the loops of the product are
reordered: the feeders become the outer loop). -/
theorem build_sound (E N : Nat → List Row) (pre post : List Plan) (fs : List (List Expr))
    (s : Op) (p : Nat) (hs : scanVar s = some p) (F moved kept : List Expr)
    (hperm : F.Perm (moved ++ kept))
    (hne : ∀ r ∈ cp (cpN (evalPL E N (pre ++ post))) (N p), ∀ c ∈ F, ∃ b, passes c r = .ok b)
    (hdis : ∀ a ∈ cpN (evalPL E N (pre ++ post)), ∀ f ∈ fs, ∀ c ∈ f, ∀ v ∈ c.vars, ¬ a.binds v)
    (hD1 : Disj (cpN (evalPL E N pre)) (N p)) (hD2 : Disj (N p) (cpN (evalPL E N post)))
    (hD3 : Disj (cpN (evalPL E N pre)) (cpN (evalPL E N post))) :
    Bag (evalP E N (.node (.filter F) [.node .cp (pre ++ wrapF fs (.node s []) :: post)]))
      (evalP E N (build fs s (feedOf (pre ++ post)) moved kept)) := by
  have hAeq : cpN (evalPL E N (pre ++ post)) = cp (cpN (evalPL E N pre)) (cpN (evalPL E N post)) := by
    rw [evalPL_append, cpN_append]
  rw [hAeq] at hne hdis
  have horig : evalP E N (.node (.filter F) [.node .cp (pre ++ wrapF fs (.node s []) :: post)]) =
      (cp (cpN (evalPL E N pre)) (cp ((N p).filter (fun r => fs.all (fun f => passB (andL f) r)))
        (cpN (evalPL E N post)))).filter (fun r => passB (andL F) r) := by
    rw [evalP_filter]
    have : evalP E N (.node .cp (pre ++ wrapF fs (.node s []) :: post)) =
        cp (cpN (evalPL E N pre)) (cp ((N p).filter (fun r => fs.all (fun f => passB (andL f) r)))
          (cpN (evalPL E N post))) := by
      simp only [evalP, combine]
      rw [show evalPL E N (pre ++ wrapF fs (.node s []) :: post) =
        evalPL E N pre ++ evalP E N (wrapF fs (.node s [])) :: evalPL E N post from by
          rw [evalPL_append]; rfl, cpN_append, evalP_wrapF, evalP_scan E N s p hs]
      rfl
    rw [this]
  rw [horig, evalP_build E N fs s p hs, evalP_feedOf, hAeq]
  exact build_rows _ _ _ fs F moved kept hperm hne hdis hD1 hD2 hD3


/-! ## The decisions of `try_seek_rewrite` -/

/-- What depends on the graph, the indexes and the parameters, as functions: the variables of a
branch (`collect_subtree_variables`), `get_id_filter` (the key and whether the operator is `=`),
`seek_index_label`, `can_seek_index`, and the row-count heuristic (`estimate_rows`): the pass
is sound whatever they answer. -/
structure Oracle where
  vars : Plan → List Nat
  idFilter : Expr → Nat → Option (Expr × Bool)
  seekLabel : Expr → Option Nat
  canSeek : List Expr → Bool
  costSkip : Bool → Bool

def exprVars (c : Expr) : List Nat := c.vars.map (·.id)

/-- The `partition` of `try_seek_rewrite`: a conjunct that reads the scanned node `p` and a variable
of the other branches, and nothing else. -/
def movedPred (p : Nat) (others : List Nat) (c : Expr) : Bool :=
  (exprVars c).contains p && (exprVars c).any (fun v => others.contains v) &&
    (exprVars c).all (fun v => v == p || others.contains v)

/-- The root of the conjunct is an `Or`. -/
def isOrE : Expr → Bool
  | .or _ _ => true
  | _ => false

/-- `safe_key`: not non-deterministic, and not (`may_fail` under a chain of filters or at the root
of an `Or`). -/
def safeKey (fs : List (List Expr)) (c : Expr) : Bool :=
  !hasNonDet (shape c) && !((!fs.isEmpty || isOrE c) && mayFail (shape c))

/-- The index-served `partition`: sequential, all conjuncts on the first served label. -/
def splitSeek (O : Oracle) (fs : List (List Expr)) (p : Nat) :
    Option Nat → List Expr → List Expr × List Expr
  | _, [] => ([], [])
  | lab, c :: cs =>
    let l := if safeKey fs c && !readsBare (shape c) p then O.seekLabel c else none
    match l with
    | none => ((splitSeek O fs p lab cs).1, c :: (splitSeek O fs p lab cs).2)
    | some l =>
      match lab with
      | none => (c :: (splitSeek O fs p (some l) cs).1, (splitSeek O fs p (some l) cs).2)
      | some f =>
        if f == l then (c :: (splitSeek O fs p lab cs).1, (splitSeek O fs p lab cs).2)
        else ((splitSeek O fs p lab cs).1, c :: (splitSeek O fs p lab cs).2)

theorem splitSeek_perm (O : Oracle) (fs : List (List Expr)) (p : Nat) :
    ∀ (lab : Option Nat) (cs : List Expr),
      ((splitSeek O fs p lab cs).1 ++ (splitSeek O fs p lab cs).2).Perm cs
  | _, [] => by simp [splitSeek]
  | lab, c :: cs => by
    have ih := fun lab' => splitSeek_perm O fs p lab' cs
    simp only [splitSeek]
    split
    · exact (List.perm_middle).trans ((ih _).cons c)
    · split
      · exact (ih _).cons c
      · split
        · exact (ih _).cons c
        · exact (List.perm_middle).trans ((ih _).cons c)

theorem partition_perm {α : Type} (g : α → Bool) (l : List α) :
    ((l.partition g).1 ++ (l.partition g).2).Perm l := by
  rw [List.partition_eq_filter_filter]
  exact List.filter_append_perm g l

/-- The `id()` key of a conjunct, when the seek can evaluate it (`safe_id_key`). -/
def safeId (O : Oracle) (fs : List (List Expr)) (p : Nat) (c : Expr) : Option (Expr × Bool) :=
  (O.idFilter c p).filter (fun kb => safeKey fs kb.1)

/-- The `partition` into the conjuncts moved onto the scan and the rest: by id, or served by one
label's index. -/
def splitFor (O : Oracle) (fs : List (List Expr)) (p : Nat) (byId : Bool) (moved0 : List Expr) :
    List Expr × List Expr :=
  if byId then moved0.partition (fun c => (safeId O fs p c).isSome)
  else splitSeek O fs p none moved0

theorem splitFor_perm (O : Oracle) (fs : List (List Expr)) (p : Nat) (byId : Bool)
    (moved0 : List Expr) :
    ((splitFor O fs p byId moved0).1 ++ (splitFor O fs p byId moved0).2).Perm moved0 := by
  unfold splitFor
  split
  · exact partition_perm _ _
  · exact splitSeek_perm O fs p none moved0

/-- The checks after the `partition`: something moved, an index can serve it (unless by id), and
the cost heuristic does not prefer the hash join. -/
def seekEnd (O : Oracle) (fs : List (List Expr)) (scan : Op) (feeders : List Plan) (byId : Bool)
    (moved kept : List Expr) : Option Plan :=
  if moved.isEmpty then none
  else if !byId && !O.canSeek moved then none
  else if O.costSkip byId then none
  else some (build fs scan (feedOf feeders) moved kept)

theorem seekEnd_some (O : Oracle) (fs : List (List Expr)) (scan : Op) (feeders : List Plan)
    (byId : Bool) (moved kept : List Expr) (t : Plan)
    (h : seekEnd O fs scan feeders byId moved kept = some t) :
    t = build fs scan (feedOf feeders) moved kept := by
  unfold seekEnd at h
  split at h
  · cases h
  split at h
  · cases h
  split at h
  · cases h
  exact (Option.some.inj h).symm

def seekFinish (O : Oracle) (fs : List (List Expr)) (scan : Op) (p : Nat) (feeders : List Plan)
    (moved0 kept0 : List Expr) : Option Plan :=
  let nl := match scan with | .labelScan _ n => n | _ => 0
  let byId := decide (nl ≤ 1) &&
    moved0.any (fun c => (safeId O fs p c).map (·.2) == some true)
  let sp := splitFor O fs p byId moved0
  seekEnd O fs scan feeders byId sp.1 (kept0 ++ sp.2)

theorem seekFinish_spec (O : Oracle) (fs : List (List Expr)) (scan : Op) (p : Nat)
    (feeders : List Plan) (moved0 kept0 : List Expr) (t : Plan)
    (h : seekFinish O fs scan p feeders moved0 kept0 = some t) :
    ∃ moved rest, (moved ++ rest).Perm moved0 ∧
      t = build fs scan (feedOf feeders) moved (kept0 ++ rest) := by
  unfold seekFinish at h
  simp only at h
  exact ⟨_, _, splitFor_perm O fs p _ moved0, seekEnd_some _ _ _ _ _ _ _ _ h⟩

/-- The step for the branch at position `bi` (one iteration of the `for` loop of `try_seek_rewrite`;
`none` is `continue`). -/
def seekAt (O : Oracle) (F : List Expr) (kids : List Plan) (bi : Nat) : Option Plan :=
  match kids[bi]? with
  | none => none
  | some branch =>
    match scanChain branch with
    | none => none
    | some (fs, scan, p) =>
      let feeders := kids.take bi ++ kids.drop (bi + 1)
      let part := F.partition (movedPred p (feeders.flatMap O.vars))
      if part.1.isEmpty then none
      else if fs.any (fun f => f.any (fun c => hasNonDet (shape c))) then none
      else seekFinish O fs scan p feeders part.1 part.2

-- RUST graph/src/planner/optimizer/replace_cartesian_with_index_seek.rs `Optimizer::try_seek_rewrite` [CONDITIONAL] SeekRewrite.trySeek/seekAt/seekFinish/seekEnd/splitSeek (every decision, oracle-parametrised): build_sound (rows kept, as a bag, whatever the oracle answers), seekAt_sound, trySeek_sound, trySeek_needs_two, splitSeek_perm, safeKey_noErr; CONDITIONAL on `Cond` (SeekRewrite): (a) the cartesian branches bind pairwise disjoint variables, (b) the branch's own filters read none of the feeders' variables (both planner invariants; the rewrite checks only `has_non_deterministic` on the chain filters), (c) no conjunct raises an evaluation error on the new scan's input rows. The error case is its own theorems seek_error_original/seek_error_rewritten: an AND/OR-nested type error (which `may_fail` omits) is evaluated first by the rewrite and raises, where the original's chain filter drops the row first and returns no rows (live probes did not reproduce it: the rewrite did not fire on those shapes)
/-- `try_seek_rewrite`: the first branch that yields a rewrite; needs two branches. -/
def trySeek (O : Oracle) (F : List Expr) (kids : List Plan) : Option Plan :=
  if kids.length < 2 then none else (List.range kids.length).findSome? (seekAt O F kids)

-- RUST graph/src/planner/optimizer/replace_cartesian_with_index_seek.rs `Optimizer::try_rewrite_at` [CONDITIONAL] SeekRewrite.tryRewriteAt: tryRewriteAt_sound (fires only on Filter over a CartesianProduct, keeps the rows via seekAt_sound), tryRewriteAt_none_of_arg (an Argument below blocks it); CONDITIONAL on `Cond` (SeekRewrite): (a) the cartesian branches bind pairwise disjoint variables, (b) the branch's own filters read none of the feeders' variables (both planner invariants; the rewrite checks only `has_non_deterministic` on the chain filters), (c) no conjunct raises an evaluation error on the new scan's input rows. The error case is its own theorems seek_error_original/seek_error_rewritten: an AND/OR-nested type error (which `may_fail` omits) is evaluated first by the rewrite and raises, where the original's chain filter drops the row first and returns no rows (live probes did not reproduce it: the rewrite did not fire on those shapes)
/-- `try_rewrite_at`: a `Filter` over a `CartesianProduct` with no `Argument` below. -/
def tryRewriteAt (O : Oracle) : Plan → Option Plan
  | .node (.filter F) [.node .cp kids] => if hasArgL kids then none else trySeek O F kids
  | _ => none

/-- What the rows theorem needs of the data: no conjunct raises an error on a row of the new
scan's input, the branches bind disjoint variables, and the branch's own filters read none of the
feeders' variables. -/
def Cond (E N : Nat → List Row) (F : List Expr) (pre post : List Plan) (fs : List (List Expr))
    (p : Nat) : Prop :=
  (∀ r ∈ cp (cpN (evalPL E N (pre ++ post))) (N p), ∀ c ∈ F, ∃ b, passes c r = .ok b) ∧
  (∀ a ∈ cpN (evalPL E N (pre ++ post)), ∀ f ∈ fs, ∀ c ∈ f, ∀ v ∈ c.vars, ¬ a.binds v) ∧
  Disj (cpN (evalPL E N pre)) (N p) ∧ Disj (N p) (cpN (evalPL E N post)) ∧
  Disj (cpN (evalPL E N pre)) (cpN (evalPL E N post))

theorem seekAt_sound (O : Oracle) (F : List Expr) (kids : List Plan) (bi : Nat) (t : Plan)
    (h : seekAt O F kids bi = some t) (E N : Nat → List Row) :
    ∃ pre post fs s p, kids = pre ++ wrapF fs (.node s []) :: post ∧ scanVar s = some p ∧
      (Cond E N F pre post fs p →
        Bag (evalP E N (.node (.filter F) [.node .cp kids])) (evalP E N t)) := by
  unfold seekAt at h
  split at h
  · cases h
  rename_i branch hbr
  split at h
  · cases h
  rename_i fs scan p hsc
  obtain ⟨hw, hv⟩ := scanChain_some branch fs scan p hsc
  have hlt : bi < kids.length := (List.getElem?_eq_some_iff.1 hbr).1
  have hk : kids = kids.take bi ++ branch :: kids.drop (bi + 1) := by
    obtain ⟨_, hb⟩ := List.getElem?_eq_some_iff.1 hbr
    have := List.take_append_drop bi kids
    rw [List.drop_eq_getElem_cons hlt, hb] at this
    exact this.symm
  refine ⟨kids.take bi, kids.drop (bi + 1), fs, scan, p, by rw [← hw]; exact hk, hv, fun hc => ?_⟩
  simp only at h
  split at h
  · cases h
  split at h
  · cases h
  obtain ⟨moved, rest, hmr, rfl⟩ := seekFinish_spec _ _ _ _ _ _ _ _ h
  obtain ⟨hne, hdis, hD1, hD2, hD3⟩ := hc
  have hF := partition_perm (movedPred p ((kids.take bi ++ kids.drop (bi + 1)).flatMap O.vars)) F
  have hperm : F.Perm (moved ++ ((F.partition (movedPred p
      ((kids.take bi ++ kids.drop (bi + 1)).flatMap O.vars))).2 ++ rest)) := by
    refine hF.symm.trans ?_
    refine List.Perm.trans ?_ (List.perm_append_comm_assoc _ _ _).symm
    refine List.Perm.trans (List.perm_append_comm) ?_
    exact List.Perm.append_left _ hmr.symm
  rw [hw] at hk
  have hbs := build_sound E N (kids.take bi) (kids.drop (bi + 1)) fs scan p hv F moved _ hperm hne hdis
    hD1 hD2 hD3
  have hl : (Seq.T.node (Op.filter F) [Seq.T.node Op.cp kids] : Plan) =
      .node (.filter F) [.node .cp (kids.take bi ++ wrapF fs (.node scan []) :: kids.drop (bi + 1))] :=
    congrArg (fun l => (Seq.T.node (Op.filter F) [Seq.T.node Op.cp l] : Plan)) hk
  rw [hl]
  exact hbs


theorem trySeek_sound (O : Oracle) (F : List Expr) (kids : List Plan) (t : Plan)
    (h : trySeek O F kids = some t) (E N : Nat → List Row) :
    ∃ pre post fs s p, kids = pre ++ wrapF fs (.node s []) :: post ∧ scanVar s = some p ∧
      2 ≤ kids.length ∧
      (Cond E N F pre post fs p →
        Bag (evalP E N (.node (.filter F) [.node .cp kids])) (evalP E N t)) := by
  unfold trySeek at h
  split at h
  · cases h
  rename_i hlen
  obtain ⟨l1, bi, l2, -, hb, -⟩ := List.findSome?_eq_some_iff.1 h
  obtain ⟨pre, post, fs, s, p, h1, h2, h3⟩ := seekAt_sound O F kids bi t hb E N
  exact ⟨pre, post, fs, s, p, h1, h2, by omega, h3⟩

/-- **`try_rewrite_at`**: a rewrite fires only on a `Filter` over a `CartesianProduct` with no
`Argument` below, and then keeps the rows (`seekAt_sound`). -/
theorem tryRewriteAt_sound (O : Oracle) (t t' : Plan) (h : tryRewriteAt O t = some t')
    (E N : Nat → List Row) :
    ∃ F kids pre post fs s p, t = .node (.filter F) [.node .cp kids] ∧ hasArgL kids = false ∧
      kids = pre ++ wrapF fs (.node s []) :: post ∧ scanVar s = some p ∧
      (Cond E N F pre post fs p → Bag (evalP E N t) (evalP E N t')) := by
  unfold tryRewriteAt at h
  split at h
  · rename_i F kids
    split at h
    · cases h
    · rename_i hA
      obtain ⟨pre, post, fs, s, p, h1, h2, -, h4⟩ := trySeek_sound O F kids t' h E N
      exact ⟨F, kids, pre, post, fs, s, p, rfl, by simpa using hA, h1, h2, h4⟩
  · cases h

theorem tryRewriteAt_none_of_arg (O : Oracle) (F : List Expr) (kids : List Plan)
    (h : hasArgL kids = true) : tryRewriteAt O (.node (.filter F) [.node .cp kids]) = none := by
  simp [tryRewriteAt, h]

/-! ## The post-order walk and its fixed point (`replace_cartesian_with_index_seek`) -/

section Walk
variable {D : Type}

mutual
/-- `plan.root().indices::<PostOrder>().find_map(try_rewrite_at)`, with the replacement done. -/
def replaceFirst (rw : Seq.T D → Option (Seq.T D)) : Seq.T D → Option (Seq.T D)
  | .node d cs =>
    match replaceFirstL rw cs with
    | some cs' => some (.node d cs')
    | none => rw (.node d cs)
def replaceFirstL (rw : Seq.T D → Option (Seq.T D)) : List (Seq.T D) → Option (List (Seq.T D))
  | [] => none
  | c :: cs =>
    match replaceFirst rw c with
    | some c' => some (c' :: cs)
    | none => (replaceFirstL rw cs).map (c :: ·)
end

/-- The `loop`: rewrite, restart, until a walk finds nothing (fuel bounds the restarts; the Rust
relies on each rewrite consuming a product). -/
def seekLoop (rw : Seq.T D → Option (Seq.T D)) : Nat → Seq.T D → Seq.T D
  | 0, t => t
  | n + 1, t =>
    match replaceFirst rw t with
    | none => t
    | some t' => seekLoop rw n t'

theorem seekLoop_fixed (rw : Seq.T D → Option (Seq.T D)) (t : Seq.T D)
    (h : replaceFirst rw t = none) (n : Nat) : seekLoop rw n t = t := by
  cases n <;> simp [seekLoop, h]

mutual
theorem replaceFirst_sound (rw : Seq.T D → Option (Seq.T D)) (R : Seq.T D → Seq.T D → Prop)
    (hrefl : ∀ t, R t t)
    (hcong : ∀ d (cs cs' : List (Seq.T D)), cs.length = cs'.length →
      (∀ i (h1 : i < cs.length) (h2 : i < cs'.length), R cs[i] cs'[i]) →
        R (.node d cs) (.node d cs'))
    (hrw : ∀ t t', rw t = some t' → R t t') :
    ∀ (t t' : Seq.T D), replaceFirst rw t = some t' → R t t'
  | .node d cs, t', h => by
    unfold replaceFirst at h
    split at h
    · rename_i cs' hc
      obtain ⟨hl, hi⟩ := replaceFirstL_sound rw R hrefl hcong hrw cs cs' hc
      cases h
      exact hcong d cs cs' hl hi
    · exact hrw _ _ h
theorem replaceFirstL_sound (rw : Seq.T D → Option (Seq.T D)) (R : Seq.T D → Seq.T D → Prop)
    (hrefl : ∀ t, R t t)
    (hcong : ∀ d (cs cs' : List (Seq.T D)), cs.length = cs'.length →
      (∀ i (h1 : i < cs.length) (h2 : i < cs'.length), R cs[i] cs'[i]) →
        R (.node d cs) (.node d cs'))
    (hrw : ∀ t t', rw t = some t' → R t t') :
    ∀ (cs cs' : List (Seq.T D)), replaceFirstL rw cs = some cs' →
      cs.length = cs'.length ∧ ∀ i (h1 : i < cs.length) (h2 : i < cs'.length), R cs[i] cs'[i]
  | [], cs', h => by simp [replaceFirstL] at h
  | c :: cs, cs', h => by
    unfold replaceFirstL at h
    split at h
    · rename_i c' hc
      cases h
      refine ⟨rfl, fun i h1 h2 => ?_⟩
      cases i with
      | zero => exact replaceFirst_sound rw R hrefl hcong hrw c c' hc
      | succ j => exact hrefl _
    · rename_i hc
      simp only [Option.map_eq_some_iff] at h
      obtain ⟨cs2, hcs2, rfl⟩ := h
      obtain ⟨hl, hi⟩ := replaceFirstL_sound rw R hrefl hcong hrw cs cs2 hcs2
      refine ⟨by simp [hl], fun i h1 h2 => ?_⟩
      cases i with
      | zero => exact hrefl _
      | succ j => exact hi j (by simpa using h1) (by simpa using h2)
end

/-- **The fixed-point loop is sound**: with a congruence `R` and local rewrites that are `R`-sound,
the plan after any number of restarts is `R`-equal to the input. -/
theorem seekLoop_sound (rw : Seq.T D → Option (Seq.T D)) (R : Seq.T D → Seq.T D → Prop)
    (hrefl : ∀ t, R t t) (htrans : ∀ a b c, R a b → R b c → R a c)
    (hcong : ∀ d (cs cs' : List (Seq.T D)), cs.length = cs'.length →
      (∀ i (h1 : i < cs.length) (h2 : i < cs'.length), R cs[i] cs'[i]) →
        R (.node d cs) (.node d cs'))
    (hrw : ∀ t t', rw t = some t' → R t t') : ∀ (n : Nat) (t : Seq.T D), R t (seekLoop rw n t)
  | 0, t => hrefl t
  | n + 1, t => by
    unfold seekLoop
    split
    · exact hrefl t
    · rename_i t' ht'
      exact htrans _ _ _ (replaceFirst_sound rw R hrefl hcong hrw t t' ht')
        (seekLoop_sound rw R hrefl htrans hcong hrw n t')

end Walk

-- RUST graph/src/planner/optimizer/replace_cartesian_with_index_seek.rs `Optimizer::replace_cartesian_with_index_seek` [CONDITIONAL] SeekRewrite.replaceCartesianWithIndexSeek (the restart loop over the post-order walk `replaceFirst`): seekLoop_sound (sound under a congruence and sound local steps), seekLoop_fixed, replaceCartesianWithIndexSeek_sound; Sequence.passes_index_seek_before_hash_join; CONDITIONAL on `Cond` (SeekRewrite): (a) the cartesian branches bind pairwise disjoint variables, (b) the branch's own filters read none of the feeders' variables (both planner invariants; the rewrite checks only `has_non_deterministic` on the chain filters), (c) no conjunct raises an evaluation error on the new scan's input rows. The error case is its own theorems seek_error_original/seek_error_rewritten: an AND/OR-nested type error (which `may_fail` omits) is evaluated first by the rewrite and raises, where the original's chain filter drops the row first and returns no rows (live probes did not reproduce it: the rewrite did not fire on those shapes)
/-- `Optimizer::replace_cartesian_with_index_seek`: the loop of `try_rewrite_at`. -/
def replaceCartesianWithIndexSeek (O : Oracle) (fuel : Nat) (plan : Plan) : Plan :=
  seekLoop (tryRewriteAt O) fuel plan


/-- **`safe_key`, the guard for a branch with filters**: a moved conjunct that `may_fail` rejects (and
without an `AND`) raises no error wherever it is evaluated, so moving it below the branch's own
filters cannot add an error the original plan did not raise. -/
theorem safeKey_noErr (fs : List (List Expr)) (hfs : fs ≠ []) (c : Expr)
    (h : safeKey fs c = true) (hc : andFree c = true) : ∀ r : Row, ∃ v, eval r c = .ok v := by
  unfold safeKey at h
  have hne : fs.isEmpty = false := by cases fs <;> simp_all
  simp only [hne, Bool.not_false, Bool.true_or, Bool.true_and, Bool.and_eq_true, Bool.not_eq_true'] at h
  exact mayFail_noErr c hc h.2

theorem trySeek_needs_two (O : Oracle) (F : List Expr) (kids : List Plan) (h : kids.length < 2) :
    trySeek O F kids = none := by
  simp [trySeek, h]

/-- The rewrite of the whole plan is sound, given that its local steps are (the `hrw` of
`seekLoop_sound`, discharged by `tryRewriteAt_sound` where `Cond` holds) and `R` is a congruence. -/
theorem replaceCartesianWithIndexSeek_sound (O : Oracle) (R : Plan → Plan → Prop)
    (hrefl : ∀ t, R t t) (htrans : ∀ a b c, R a b → R b c → R a c)
    (hcong : ∀ d (cs cs' : List Plan), cs.length = cs'.length →
      (∀ i (h1 : i < cs.length) (h2 : i < cs'.length), R cs[i] cs'[i]) →
        R (.node d cs) (.node d cs'))
    (hrw : ∀ t t', tryRewriteAt O t = some t' → R t t') (fuel : Nat) (plan : Plan) :
    R plan (replaceCartesianWithIndexSeek O fuel plan) :=
  seekLoop_sound _ R hrefl htrans hcong hrw fuel plan

/-! ## `estimate_rows` and `is_point_lookup` (the cost heuristic) -/

/-- The operators `estimate_rows` distinguishes. `unwind len`: the length `unwound_len` finds
(`IndexSeek.rangeEst` for `range`), `none` when it cannot tell. `scan count`: the node count of its
smallest label (all nodes when unlabelled). `filter pt`: whether `is_point_lookup` holds for the scan
under it. -/
inductive Kind
  | unwind (len : Option Nat)
  | scan (count : Nat)
  | indexScan
  | filter (pt : Bool)
  | project | aggregate | cp
  | other

inductive ENode
  | node (k : Kind) (cs : List ENode)

mutual
-- RUST graph/src/planner/optimizer/replace_cartesian_with_index_seek.rs `Optimizer::estimate_rows` [PROVEN] SeekRewrite.estimate/estL: estimate_scan, estimate_unwind, estimate_passthrough, estimate_other (None for an unmodelled operator), estL_none, estL_cons_some (the product; a None child makes it None); the `unwound_len` argument is IndexSeek.rangeEst
/-- `estimate_rows` (`pp`: the parent is a `Filter` whose scan becomes a point lookup). -/
def estimate (pp : Bool) : ENode → Option Nat
  | .node k cs =>
    match k with
    | .unwind len => (estL false cs).bind fun i => len.map (i * ·)
    | .scan count => if pp then estL false cs else (estL false cs).map (· * count)
    | .indexScan => estL false cs
    | .filter pt => estL pt cs
    | .project | .aggregate | .cp => estL false cs
    | .other => none
/-- The product of the children's estimates (`try_fold`): `None` as soon as one is. -/
def estL (pp : Bool) : List ENode → Option Nat
  | [] => some 1
  | c :: cs => (estimate pp c).bind fun a => (estL pp cs).map (a * ·)
end

theorem estimate_other (pp : Bool) (cs : List ENode) : estimate pp (.node .other cs) = none := rfl

theorem estimate_passthrough (pp : Bool) (cs : List ENode) :
    estimate pp (.node .project cs) = estL false cs ∧ estimate pp (.node .aggregate cs) = estL false cs ∧
    estimate pp (.node .cp cs) = estL false cs ∧ estimate pp (.node .indexScan cs) = estL false cs ∧
    estimate pp (.node (.filter true) cs) = estL true cs := ⟨rfl, rfl, rfl, rfl, rfl⟩

/-- A scan under a filter that becomes a point lookup counts one row per input row; otherwise it
multiplies the input by the nodes it reads. -/
theorem estimate_scan (pp : Bool) (count : Nat) (cs : List ENode) :
    estimate pp (.node (.scan count) cs) =
      if pp then estL false cs else (estL false cs).map (· * count) := rfl

theorem estimate_unwind (pp : Bool) (len : Option Nat) (cs : List ENode) (n : Nat) :
    estimate pp (.node (.unwind len) cs) = some n ↔
      ∃ i l, estL false cs = some i ∧ len = some l ∧ n = i * l := by
  simp only [estimate]
  cases h : estL false cs <;> cases len <;> simp [h, eq_comm]

theorem estL_none (pp : Bool) (c : ENode) (cs : List ENode) (h : estimate pp c = none) :
    estL pp (c :: cs) = none := by simp [estL, h]

theorem estL_cons_some (pp : Bool) (c : ENode) (cs : List ENode) (n : Nat) :
    estL pp (c :: cs) = some n ↔ ∃ a b, estimate pp c = some a ∧ estL pp cs = some b ∧ n = a * b := by
  simp only [estL]
  cases h : estimate pp c <;> cases h2 : estL pp cs <;> simp [eq_comm]

/-- `is_point_lookup`: one conjunct is `id(node) = key`, or an index serves the filter and one of
its conjuncts is an equality the index serves. A range lookup can return the whole label, so it does
not count. -/
def isEqE : Expr → Bool
  | .eq _ _ => true
  | _ => false

-- RUST graph/src/planner/optimizer/replace_cartesian_with_index_seek.rs `Optimizer::is_point_lookup` [PROVEN] SeekRewrite.isPointLookup: isPointLookup_of_id, not_point_of_range
def isPointLookup (O : Oracle) (p : Nat) (F : List Expr) : Bool :=
  F.any (fun c => (O.idFilter c p).map (·.2) == some true) ||
    (O.canSeek F && F.any (fun c => isEqE c && O.canSeek [c]))

theorem isPointLookup_of_id (O : Oracle) (p : Nat) (F : List Expr) (c : Expr) (hc : c ∈ F)
    (k : Expr) (h : O.idFilter c p = some (k, true)) : isPointLookup O p F = true := by
  simp only [isPointLookup, Bool.or_eq_true, List.any_eq_true]
  exact Or.inl ⟨c, hc, by simp [h]⟩

theorem not_point_of_range (O : Oracle) (p : Nat) (F : List Expr)
    (hid : ∀ c ∈ F, (O.idFilter c p).map (·.2) ≠ some true)
    (heq : ∀ c ∈ F, isEqE c = false) : isPointLookup O p F = false := by
  simp only [isPointLookup, Bool.or_eq_false_iff]
  refine ⟨?_, ?_⟩
  · rw [List.any_eq_false]; intro c hc; simpa using hid c hc
  · rw [Bool.and_eq_false_iff]; right
    rw [List.any_eq_false]; intro c hc; simp [heq c hc]

/-! ### The error case (what `Cond`'s `hne` excludes)

The rewrite evaluates the moved conjunct on every (feeder, scan) pair, before the branch's own
filters; the original evaluates the branch's filters first and the conjunct only on the rows they
keep. When a branch filter drops the row and the conjunct raises an error (an `AND` the `safe_key`
guard does not constrain, `mayFail` omits `AND`), the original plan returns no rows and the
rewritten plan raises the error. This is a documented difference, not an equality: -/

/-- The original: the branch filter `false` drops the scan row, so the moved conjunct (a non-Boolean
literal, a type mismatch if evaluated) is never evaluated. -/
theorem seek_error_original :
    (do let rs ← filterRows (.lit (.bool false)) [[]]
        filterRows (.lit (.int 5)) rs) = .ok [] := by rfl

/-- The rewritten plan evaluates the moved conjunct first, on the same row. -/
theorem seek_error_rewritten :
    (do let rs ← filterRows (.lit (.int 5)) [[]]
        filterRows (.lit (.bool false)) rs) = .error .typeMismatch := by rfl


end Falkor.Opt.Seek
