import FalkorIndexLayer.IndexerM
import FalkorIndexLayer.Iter
/-
# Gaps closed 2026-10-20: #3166 (stopwords, fixed by #3680) and the vector-query gate

Both were invisible to the model: `IndexerM` recorded the label's stopwords
but not the ones its RediSearch spec was created with, and the query entry points
were proven sound against the RS table without ever asking whether that table was
fully populated.
-/
namespace IndexLayer.Meta
namespace Ixr
open IndexLayer.Iter (RIter Key scoredIds KnnSpec)

/-! ## #3166: the stopwords recorded are the ones the spec applies (fixed by #3680) -/

/-- **Property (#3166).** An index that has a live RediSearch spec reports the
stopword list that spec was created with: `Index::stopwords` (shown by
`db.indexes()` and written to the RDB) equals the list RediSearch applies. -/
def StopwordsAgree (x : Idx) : Prop := x.hasRsIndex = true → x.rsStop = x.stopwords

instance (x : Idx) : Decidable (StopwordsAgree x) := by unfold StopwordsAgree; infer_instance

/-- **Property (#3166), lifted to `create_index`.** A successful `create_index`
leaves the label's entry in agreement whenever it was in agreement before. -/
def CreateIndexKeepsStopwords (E : Env) : Prop :=
  ∀ (I : Ixr) (t : IType) (l : String) (as : List String) (tot : Nat) (o : Option IdxOptions)
    (ow : Bool) (I' : Ixr) (x : Idx),
    (∀ y, I.map.get l = some y → StopwordsAgree y) →
    createIndex E I t l as tot o ow = .ok I' → I'.map.get l = some x → StopwordsAgree x

theorem addAttrs_stop (t : IType) (fo : Option TextOpts) (vo : Option VecOpts) :
    ∀ (as : List String) (x : Idx) (nf : AMap (List Field)) (y : Idx) (nf' : AMap (List Field)),
      addAttrs t fo vo x nf as = .ok (y, nf') →
        y.stopwords = x.stopwords ∧ y.rsStop = x.rsStop ∧ y.spec = x.spec
  | [], x, nf, y, nf', h => by simp [addAttrs] at h; obtain ⟨rfl, -⟩ := h; exact ⟨rfl, rfl, rfl⟩
  | a :: as, x, nf, y, nf', h => by
    simp only [addAttrs] at h
    split at h; · cases h
    have ih := addAttrs_stop t fo vo as _ _ y nf' h
    refine ⟨ih.1.trans ?_, ih.2.1.trans ?_, ih.2.2.trans ?_⟩ <;>
      (split <;> simp [Idx.addFieldToExisting, Idx.insertField] <;> split <;> rfl)

theorem createRsIndex_stop (x : Idx) (label : String) (stop : Option (List String))
    (lang : Option String) (langOk : String → Bool) (fresh : Nat) (y : Idx)
    (h : x.createRsIndex label stop lang langOk fresh = .ok y) :
    y.rsStop = stop ∧ y.stopwords = x.stopwords := by
  unfold Idx.createRsIndex at h
  split at h; · cases h
  split at h
  · split at h; · cases h
    split at h; · cases h
    split at h; · cases h
    cases h; exact ⟨rfl, rfl⟩
  · split at h; · cases h
    cases h; exact ⟨rfl, rfl⟩

theorem finish_stop (t : IType) (l : Option String) (s : Option (List String)) (n : Nat) (x : Idx) :
    (finish t l s n x).rsStop = x.rsStop ∧ (finish t l s n x).stopwords = s.or x.stopwords ∧
    (finish t l s n x).spec = x.spec := by
  simp only [finish]; repeat' split
  all_goals simp_all [Idx.setLanguage, Idx.setStopwords, Idx.setProgress]
  all_goals (cases s <;> simp_all)

theorem agree_owe (x : Idx) (ow : Bool) :
    StopwordsAgree (if ow then x.owePopulation else x) ↔ StopwordsAgree x := by
  cases ow <;> exact Iff.rfl

/-- Text options pass `preCheck` only on a fulltext index, and only they carry stopwords. -/
theorem preCheck_stop (ex : Option Idx) (t : IType) (lw : String → String) (o : Option IdxOptions) (label : String)
    (h : preCheck ex t label (optParts lw o) = .ok ()) (ht : t ≠ .fulltext) : (optParts lw o).2.1 = none := by
  unfold preCheck at h
  split at h; · cases h
  split at h; · cases h
  split at h; · cases h
  next h3 =>
  have : (t != .fulltext) = true := by cases t <;> simp_all
  cases o with
  | none => rfl
  | some o => cases o with
    | vector v => rfl
    | text o => simp [optParts, this] at h3

/-- **Fixed (#3680), the property for every input**: a successful `create_index` keeps the
label's stopwords in agreement with its spec's. A statement that sets stopwords is never
given the label's spec (`shareSpec`): it builds a fresh one with them; one that shares the
spec (a Range index, or only new fields, deferred or registered at once) sets none. -/
theorem createIndex_keeps_stopwords (E : Env) : CreateIndexKeepsStopwords E := by
  intro I t l as tot o ow I' x hpre h hx
  unfold createIndex at h
  simp only at h
  split at h; · cases h
  next hpc =>
  split at h; · cases h
  split at h; · cases h
  unfold build at h
  simp only at h
  split at h; · cases h
  next x1 nf hr1 =>
  obtain ⟨st1, rs1, sp1⟩ := addAttrs_stop t _ _ as _ [] x1 nf hr1
  split at h; · cases h
  next x2 hx2 =>
  cases h
  simp only [AMap.get_upd, ↓reduceIte, Option.some.injEq] at hx
  subst hx
  rw [agree_owe]
  obtain ⟨f1, f2, f3⟩ := finish_stop t (optParts E.lower o).1 (optParts E.lower o).2.1 tot x2
  intro hrs
  rw [f1, f2]
  have hrs2 : x2.hasRsIndex = true := by simpa [Idx.hasRsIndex, f3] using hrs
  have hfork : (shareSpec (I.map.get l) t (optParts E.lower o) as.length = true → StopwordsAgree x1) ∧
      (shareSpec (I.map.get l) t (optParts E.lower o) as.length = false → x1.spec = none) := by
    cases hex : I.map.get l with
    | none =>
      simp only [hex] at sp1
      exact ⟨fun hsh => by simp [shareSpec] at hsh, fun _ => by rw [sp1]; rfl⟩
    | some y =>
      simp only [hex] at sp1 st1 rs1
      obtain ⟨-, -, -, -, -, fst, fsp, frs, -⟩ :=
        Idx.forkForDdl_spec y (shareSpec (some y) t (optParts E.lower o) as.length) E.regenTo
      refine ⟨fun hsh h1 => ?_, fun hsh => ?_⟩
      · rw [rs1, st1, frs hsh, fst]
        apply hpre y hex
        have e : (y.forkForDdl (shareSpec (some y) t (optParts E.lower o) as.length) E.regenTo).spec = y.spec := by
          rw [fsp]; simp [hsh]
        unfold Idx.hasRsIndex at h1 ⊢; rw [sp1, e] at h1; exact h1
      · rw [sp1, fsp, hsh]; rfl
  unfold specStep at hx2
  by_cases hr : t = .range
  · simp only [hr, ite_true] at hx2
    cases hx2
    have hs0 := preCheck_stop _ _ E.lower o l hpc (by rw [hr]; decide)
    rw [hs0]
    cases hsh : shareSpec (I.map.get l) t (optParts E.lower o) as.length
    · have := hfork.2 hsh; simp [Idx.hasRsIndex, this] at hrs2
    · exact hfork.1 hsh hrs2
  · simp only [hr, ite_false] at hx2
    split at hx2
    · next hsh =>
      have hs0 : (optParts E.lower o).2.1 = none := by
        simp only [shareSpec, Bool.and_eq_true, Bool.or_eq_true, beq_iff_eq, hr, false_or,
          Option.isNone_iff_eq_none] at hsh
        exact hsh.2.1.2
      rw [hs0]
      have hx1 : StopwordsAgree x1 := hfork.1 hsh
      split at hx2
      · cases hx2; exact hx1 (by simpa [Idx.deferFields, Idx.hasRsIndex] using hrs2)
      · obtain ⟨r, rfl⟩ := Idx.registerFields_eq _ _ _ _ _ hx2
        exact hx1 (by simpa [Idx.hasRsIndex] using hrs2)
    · split at hx2
      · cases hx2
      · next x' hx' =>
        obtain ⟨c1, c2⟩ := createRsIndex_stop _ _ _ _ _ _ _ hx'
        obtain ⟨-, -, -, -, -, r1, r2, -, -⟩ := Idx.registerAllFields_ok _ _ _ hx2
        rw [r1, r2, c1, c2]

/-- On a label with no entry yet, `create_index` creates the spec with the same stopwords
it records, so the two agree. -/
theorem createIndex_fresh_stopwords_agree (E : Env) (I : Ixr) (t : IType) (l : String)
    (as : List String) (tot : Nat) (o : Option IdxOptions) (ow : Bool) (I' : Ixr) (x : Idx)
    (hnew : I.map.get l = none) (h : createIndex E I t l as tot o ow = .ok I')
    (hx : I'.map.get l = some x) : StopwordsAgree x :=
  createIndex_keeps_stopwords E I t l as tot o ow I' x (fun y hy => by rw [hnew] at hy; cases hy) h hx

/-- The live repro (a Vector index first, then a fulltext one with stopwords):
`CREATE VECTOR INDEX FOR (n:L) ON (n.v) OPTIONS {dimension: 2, similarityFunction: 'euclidean'}`,
then `CREATE FULLTEXT INDEX FOR (n:L) ON (n.name) OPTIONS {stopwords: ['router']}`.
Observed: (has spec, stopwords the spec applies, stopwords the label reports). -/
def obs3166 (r : Except String Ixr) : Option (Bool × Option (List String) × Option (List String)) :=
  match r with
  | .ok I => (I.map.get "L").map (fun y => (y.hasRsIndex, y.rsStop, y.stopwords))
  | .error _ => none

def opt3166 : Option IdxOptions := some (.text { stopwords := some ["router"] })

def vopt3166 : Option IdxOptions := some (.vector ⟨2, some "euclidean"⟩)

def step1_3166 : Except String Ixr := createIndex E0 I0 .vector "L" ["v"] 0 vopt3166 true
def step2_3166 : Except String Ixr :=
  match step1_3166 with
  | .ok I1 => createIndex E0 I1 .fulltext "L" ["name"] 0 opt3166 true
  | .error e => .error e

/-- **Fixed #3166 (#3680)**: both `CREATE`s succeed and the second builds a fresh spec with
`['router']`, the list the label reports (it was created with the default list before). -/
theorem fixed3166_stopwords_applied :
    obs3166 step1_3166 = some (true, none, none) ∧
    obs3166 step2_3166 = some (true, some ["router"], some ["router"]) := by decide

/-! ## A vector query answers while the index is UNDER CONSTRUCTION -/

/-- `Indexer::vector_query` (`indexer.rs`) → `Index::vector_query`
(`mod.rs`): route by label (no index ⇒ `Ok(empty)`), `CString::new` of
`vector:{field}` (NUL ⇒ `Err`), then `Iter.vectorQ` with the FFI outcomes
`cloneOk` (`try_clone_ref`), `nodeOk` (`CreateVecSimNode`), `iterOk`
(`GetResultsIterator`) and RediSearch's answer `res`. Nothing consults
`is_operational`. -/
def vectorQuery (I : Ixr) (l a : String) (cloneOk nodeOk iterOk : Bool) (res : List (Key × Nat)) :
    Except String RIter :=
  match I.route l with
  | none => .ok RIter.empty
  | some x =>
    if Idx.hasNul (Iter.vectorField a) then .error "nul byte"
    else .ok (Iter.vectorQ x.spec cloneOk nodeOk iterOk res)

/-- **Property (#3382), the gate.** A KNN query on a label whose index is not
OPERATIONAL (a population ticket of the current generation is pending) is refused,
as in C, instead of answered from the documents populated so far. `q I l a` is the
query entry point with every FFI outcome fixed. -/
def VectorQueryRequiresOperational (q : Ixr → String → String → Except String RIter) : Prop :=
  ∀ I l a x, I.map.get l = some x → operational x = false → ∃ e, q I l a = .error e

/-- **Property (#3382), the result.** An `Ok` answer with `k` at least the number
of labelled nodes carrying a vector is all of them (the true top-`k`). -/
def VectorQueryComplete (nodes : List Nat) (k : Nat) (r : Except String RIter) : Prop :=
  k ≥ nodes.length → ∀ it, r = .ok it → ∀ n ∈ nodes, n ∈ (scoredIds it).map (·.1)

/-- The shape a fix can prove: check `is_operational` before querying. -/
def vectorQueryGuarded (I : Ixr) (l a : String) (c n i : Bool) (res : List (Key × Nat)) :
    Except String RIter :=
  match I.route l with
  | some x => if operational x then vectorQuery I l a c n i res
              else .error "Invalid arguments for procedure"
  | none => vectorQuery I l a c n i res

theorem vectorQueryGuarded_requires_operational (c n i : Bool) (res : List (Key × Nat)) :
    VectorQueryRequiresOperational (fun I l a => vectorQueryGuarded I l a c n i res) := by
  intro I l a x hx hop
  refine ⟨"Invalid arguments for procedure", ?_⟩
  simp [vectorQueryGuarded, route, hx, hop]

-- RUST graph/src/index/indexer.rs `Indexer::is_operational` [PROVEN] Meta.Ixr.isOperational: isOperational_none, isOperational_some, vectorQueryGuarded_eq_isOperational (#3382 gate used by Graph::vector_query_nodes/_edges)
/-- `Indexer::is_operational` (`indexer.rs`, PR #3581): no index on the label ⇒
`true` (`is_none_or`), else `Index::is_operational` (`mod.rs`, `operational`). -/
def isOperational (I : Ixr) (l : String) : Bool :=
  match I.route l with
  | some x => operational x
  | none => true

theorem isOperational_none (I : Ixr) (l : String) (h : I.map.get l = none) :
    isOperational I l = true := by
  simp [isOperational, route, h]

theorem isOperational_some (I : Ixr) (l : String) (x : Idx) (h : I.map.get l = some x) :
    isOperational I l = operational x := by
  simp [isOperational, route, h]

/-- PR #3581's gate in `Graph::vector_query_nodes`/`_edges` (`graph.rs`):
`if !indexer.is_operational(label) { Err } else indexer.vector_query ..` is exactly the
fix shape `vectorQueryGuarded`, so it satisfies `VectorQueryRequiresOperational`. -/
theorem vectorQueryGuarded_eq_isOperational (I : Ixr) (l a : String) (c n i : Bool)
    (res : List (Key × Nat)) :
    vectorQueryGuarded I l a c n i res =
      (if isOperational I l then vectorQuery I l a c n i res
       else .error "Invalid arguments for procedure") := by
  unfold vectorQueryGuarded isOperational
  cases route I l <;> simp

/-- **Fixed (#3581): the entry point on main, `Graph::vector_query_nodes`/`_edges`**
(`graph.rs`): `if !indexer.is_operational(label) { Err } else indexer.vector_query ..`.
It refuses a label whose index is not OPERATIONAL, for every FFI outcome and every RediSearch
answer. -/
def gated3581 (I : Ixr) (l a : String) (c n i : Bool) (res : List (Key × Nat)) : Except String RIter :=
  if isOperational I l then vectorQuery I l a c n i res else .error "Invalid arguments for procedure"

theorem gated3581_requires_operational (c n i : Bool) (res : List (Key × Nat)) :
    VectorQueryRequiresOperational (fun I l a => gated3581 I l a c n i res) := by
  intro I l a x hx hop
  refine ⟨"Invalid arguments for procedure", ?_⟩
  simp [gated3581, isOperational_some I l x hx, hop]

/-- `CREATE VECTOR INDEX FOR (n:V) ON (n.e) OPTIONS {dimension:2, similarityFunction:'euclidean'}`:
the entry owes its population, whose ticket it holds (`owe_population`) until the job ends. -/
def I3382 : Ixr :=
  match createIndex E0 I0 .vector "V" ["e"] 3 (some (.vector ⟨2, some "euclidean"⟩)) true with
  | .ok I1 => I1
  | .error _ => I0

/-- The state of the live repro: the index exists, has a spec, and is not
OPERATIONAL (one ticket pending; `db.indexes()` says UNDER CONSTRUCTION). -/
theorem i3382_under_construction :
    (I3382.map.get "V").map (fun x => (x.hasRsIndex, operational x)) = some (true, false) := by
  decide

/-- The live state, `I3382` (one ticket pending: UNDER CONSTRUCTION), is now refused:
`vector_query_nodes` replies the error instead of 0 rows. -/
theorem gated3581_i3382_refused (c n i : Bool) (res : List (Key × Nat)) :
    ∃ e, gated3581 I3382 "V" "e" c n i res = .error e := by
  have e := i3382_under_construction
  simp only [Option.map_eq_some_iff, Prod.mk.injEq] at e
  obtain ⟨x, hx, -, hop⟩ := e
  exact gated3581_requires_operational c n i res I3382 "V" "e" x hx hop

end Ixr
end IndexLayer.Meta
