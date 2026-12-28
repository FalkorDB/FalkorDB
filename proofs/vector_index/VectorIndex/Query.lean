import VectorIndex.Search
import VectorIndex.Version

/-!
# The KNN query on one version: its checks, then the search (#4322)

#4322's claim, copied unchanged, and a model of `VectorIndexVersion::query`
(`graph/src/index/falkordb/vector/version.rs`) with the lookup and the checks before it, over
`Version.lean`'s index and `Search.lean`'s search, that proves it (`queryIsSearch`).

| here | there |
| --- | --- |
| `query`, `k = 0` | `eval_vector_args` (`node_by_vector_scan.rs`), before the graph is asked |
| `query`, the index and its `building` | `FalkorDbIndex::vector_index`, called by `Graph::vector_query` |
| `query`, the dimension and the elements | the checks of `VectorIndexVersion::query` |
| `searchOf` | the clamp of `k` in `VectorIndexVersion::query`, then `search` |
| `rows` | the end of `search`: each id's score, and the rows' order (`row_order`) |

The claim's `search` reads the graphs alone, so that #4314's claims apply to it. The Rust search
also reads the version's vectors, its entity count and the index's metric and efRuntime: `Reads` is
what it takes from those. The claim holds with any one `Reads` (`queryIsSearch`), and at each version
with that version's own (`queryIsSearch_own`).

What the model leaves out:
- A live id with no valid vector. L1 rules it out, but only once writes reach the index (#4324): until
  then a write after the build can leave one. `rows` drops it from the ids found. The Rust passes over
  one with no vector of the dimension before it cuts to `k`, and does not follow its links, so it can
  miss ids behind it. It can return one whose vector now has an element that is not finite.
- A relationship's endpoints, which `Graph::vector_query_edges` adds to each id found. Tested by
  a_knn_on_a_built_index_returns_exact_searchs_rows.
- `search`'s own errors: for a query of another dimension, which the check before it refuses, and for
  a found id with no score, which none is, as each vector it reads is of the dimension.
- The texts of the errors for a wrong `k` and a wrong dimension: the claim fixes the other two. All
  four are tested, by a_malformed_query_is_refused_by_its_dimension_then_its_elements,
  a_query_finds_only_the_built_index_on_its_key and tests/flow/test_vecsim.py.
- An index whose attribute has no id, for which `Graph::vector_query` gives no rows: there is none,
  as CREATE and a load both register the attribute's name.
- That one query reads one version (Constraint 2): `query` takes one here. Tested by
  a_knn_reads_one_version_while_a_writer_publishes_others.
-/

namespace VectorIndex4030

/-- #4322, for L2, L3 and L5: a query refuses in L2's order, then returns the search's ids
    with their `vecDistance` scores, ascending by `rowBefore`. -/
def QueryIsSearch (M : Model) (search : Stack → Array Float → Nat → List EntityId) : Prop :=
  ∀ v k q, (k = 0 → ∃ m, M.query v k q = .error m) ∧ (0 < k →
    (M.options v = none → M.query v k q = .ok []) ∧
    (M.options v ≠ none → M.building v = true → M.query v k q = .error (underConstruction M.label)) ∧
    ∀ o, M.options v = some o → M.building v = false →
      (q.size ≠ o.dim → ∃ m, m ≠ nonFiniteQuery ∧ M.query v k q = .error m) ∧
      (q.size = o.dim → q.all Float.isFinite = false → M.query v k q = .error nonFiniteQuery) ∧
      (q.size = o.dim → q.all Float.isFinite = true → ∃ rows, M.query v k q = .ok rows ∧
        rows.Pairwise (fun a b => rowBefore a b = true) ∧
        rows.Perm ((search (M.stack v) q k).filterMap fun x =>
          (valid o (M.prop v x)).map fun xs => (x, vecDistance o.metric q xs))))

end VectorIndex4030

namespace VectorIndex.Query

open VectorIndex4030 VectorIndex.Version

/-! ## The rows' order

`Float`'s `≤`, in Lean's own model, compares unpacked floats. Off NaN it is the order of a triple of
integers, `place`, and `scoreLe` puts a NaN after them all. So `scoreLe` is total and transitive, and
`rowBefore` orders rows of distinct ids strictly. -/

open Float.Model (UnpackedFloat) in
/-- A float's place in `scoreLe`'s order: its class, from −∞ to +∞ and then NaN, then its exponent
    and its mantissa, both negated below zero. −0.0 and +0.0 have one place. -/
def place : UnpackedFloat → Int × Int × Int
  | .infinity .negative => (-2, 0, 0)
  | .finite .negative m e _ => (-1, -e, -(m : Int))
  | .zero _ => (0, 0, 0)
  | .finite .positive m e _ => (1, e, m)
  | .infinity .positive => (2, 0, 0)
  | .notANumber => (3, 0, 0)

def PlaceLe (a b : Int × Int × Int) : Prop :=
  a.1 < b.1 ∨ a.1 = b.1 ∧ (a.2.1 < b.2.1 ∨ a.2.1 = b.2.1 ∧ a.2.2 ≤ b.2.2)

theorem isLE_then (e f : Int) (m n : Nat) :
    ((compare e f).then (compare m n)).isLE = true ↔ e < f ∨ e = f ∧ m ≤ n := by
  rcases Int.lt_trichotomy e f with h | h | h
  · simp [Int.compare_eq_lt.2 h, h]
  · subst h; simp [Nat.isLE_compare]
  · have h1 : ¬ e < f := by omega
    have h2 : ¬ e = f := by omega
    simp [Int.compare_eq_gt.2 h, h1, h2]

theorem isGE_then (e f : Int) (m n : Nat) :
    ((compare e f).then (compare m n)).isGE = true ↔ f < e ∨ e = f ∧ n ≤ m := by
  rcases Int.lt_trichotomy e f with h | h | h
  · have h1 : ¬ f < e := by omega
    have h2 : ¬ e = f := by omega
    simp [Int.compare_eq_lt.2 h, h1, h2]
  · subst h; simp [Nat.isGE_compare]
  · simp [Int.compare_eq_gt.2 h, h]

open Float.Model (UnpackedFloat) in
theorem le_iff_place (a b : UnpackedFloat) (ha : a.isNaN = false) (hb : b.isNaN = false) :
    a.le b = true ↔ PlaceLe (place a) (place b) := by
  rcases a with (_ | _) | _ | _ | ⟨_ | _, m, e, h⟩ <;>
    rcases b with (_ | _) | _ | _ | ⟨_ | _, n, f, h'⟩ <;>
    simp_all [UnpackedFloat.isNaN, UnpackedFloat.le, UnpackedFloat.compare, place, PlaceLe, compare]
  · exact isGE_then e f m n
  · exact isLE_then e f m n

/-- A score's place. -/
def placeOf (a : Float) : Int × Int × Int := place a.toModel.unpack

open Float.Model (UnpackedFloat) in
theorem place_nan (a : UnpackedFloat) : a.isNaN = true ↔ (place a).1 = 3 := by
  rcases a with (_ | _) | _ | _ | ⟨_ | _, m, e, h⟩ <;> simp [UnpackedFloat.isNaN, place]

open Float.Model (UnpackedFloat) in
theorem place_class (a : UnpackedFloat) : (place a).1 ≤ 3 ∧ ((place a).1 = 3 → (place a).2 = (0, 0)) := by
  rcases a with (_ | _) | _ | _ | ⟨_ | _, m, e, h⟩ <;> simp [place]

theorem scoreLe_iff (a b : Float) : scoreLe a b = true ↔ PlaceLe (placeOf a) (placeOf b) := by
  have hna : a.isNaN = a.toModel.unpack.isNaN := rfl
  have hnb : b.isNaN = b.toModel.unpack.isNaN := rfl
  have hle : (decide (a ≤ b) = true) ↔ a.toModel.unpack.le b.toModel.unpack = true := by
    rw [decide_eq_true_iff]
    show (decide (a.toModel.unpack.le b.toModel.unpack = true)) = true ↔ _
    simp
  have ha := place_nan a.toModel.unpack
  have hb := place_nan b.toModel.unpack
  have hca := place_class a.toModel.unpack
  have hcb := place_class b.toModel.unpack
  unfold scoreLe placeOf
  rw [hna, hnb]
  cases hbn : b.toModel.unpack.isNaN with
  | true =>
    have h3 := hb.1 hbn
    have h0 := hcb.2 h3
    simp only [ite_true, true_iff, PlaceLe]
    by_cases h : (place a.toModel.unpack).1 = 3
    · simp [h, h3, hca.2 h, h0]
    · left; omega
  | false =>
    have h3 : (place b.toModel.unpack).1 ≠ 3 := fun h => by simp [hb.2 h] at hbn
    cases han : a.toModel.unpack.isNaN with
    | true =>
      have := ha.1 han
      simp only [Bool.false_eq_true, ite_false, ite_true, false_iff, PlaceLe]
      omega
    | false =>
      simp only [Bool.false_eq_true, ite_false]
      exact hle.trans (le_iff_place _ _ han hbn)

theorem rowBefore_iff (a b : Nat × Float) :
    rowBefore a b = true ↔ PlaceLe (placeOf a.2) (placeOf b.2) ∧
      (PlaceLe (placeOf b.2) (placeOf a.2) → a.1 < b.1) := by
  have hab := scoreLe_iff a.2 b.2
  have hba := scoreLe_iff b.2 a.2
  unfold rowBefore
  cases h1 : scoreLe a.2 b.2 <;> cases h2 : scoreLe b.2 a.2 <;> simp_all

/-- The order the sort takes: `a` may stand before `b`. -/
def rowLe (a b : Nat × Float) : Bool := !rowBefore b a

theorem rowLe_iff (a b : Nat × Float) : rowLe a b = true ↔
    (PlaceLe (placeOf b.2) (placeOf a.2) → PlaceLe (placeOf a.2) (placeOf b.2) ∧ a.1 ≤ b.1) := by
  have h := rowBefore_iff b a
  unfold rowLe
  cases hb : rowBefore b a <;> simp only [hb, Bool.not_false, Bool.not_true, Bool.false_eq_true,
    false_iff, true_iff, PlaceLe] at h ⊢ <;> omega

theorem rowLe_trans (a b c : Nat × Float) (h : rowLe a b = true) (h' : rowLe b c = true) :
    rowLe a c = true := by
  rw [rowLe_iff] at *
  unfold PlaceLe at *
  omega

theorem rowLe_total (a b : Nat × Float) : (rowLe a b || rowLe b a) = true := by
  rw [Bool.or_eq_true, rowLe_iff, rowLe_iff]
  unfold PlaceLe
  omega

/-- Rows of distinct ids, sorted, are in `rowBefore`'s order strictly. -/
theorem sorted_rowBefore (l : List (Nat × Float)) (h : (l.map (·.1)).Nodup) :
    (l.mergeSort rowLe).Pairwise (fun a b => rowBefore a b = true) := by
  have hs := List.pairwise_mergeSort rowLe_trans rowLe_total l
  have hn : ((l.mergeSort rowLe).map (·.1)).Nodup :=
    ((List.mergeSort_perm l rowLe).map (·.1)).nodup_iff.2 h
  refine (hs.and (List.pairwise_map.1 hn)).imp fun {a b} hab => ?_
  have h1 := (rowLe_iff a b).1 hab.1
  have hne : ¬ (a.1 : Nat) = b.1 := hab.2
  rw [rowBefore_iff]
  unfold PlaceLe at *
  omega

/-! ## The query -/

/-- What a search takes from its version besides the graphs: the entity count, which cuts `k`,
    efRuntime, 10 for a 0, and the two distances to an entity's vector, any functions here:
    the kernel's and `vec_distance::distance`. -/
structure Reads where
  count : Nat
  ef : Nat
  score : Array Float → EntityId → Float
  rescore : Array Float → EntityId → Float

def searchOf (r : Reads) (s : Stack) (q : Array Float) (k : Nat) : List EntityId :=
  Search.search r.ef r.score r.rescore s q (min k r.count)

/-- The found ids with their scores, in the rows' order. The Rust search returns them so. -/
def rows (o : Options) (prop : EntityId → Option Val) (q : Array Float) (found : List EntityId) :
    List (EntityId × Float) :=
  (found.filterMap fun x =>
    (valid o (prop x)).map fun xs => (x, vecDistance o.metric q xs)).mergeSort rowLe

-- RUST graph/src/index/falkordb/vector/version.rs `VectorIndexVersion::query` [CONDITIONAL] Query.query, Query.searchOf: queryIsSearch and queryIsSearch_own (#4322's QueryIsSearch, at each version with its own `Reads`: the dimension, then the elements, both before the clamp; the search's ids with vecDistance's scores, by rowBefore), searchOf_sound and searchOf_complete (the clamp keeps #4314's SearchSound, and its SearchComplete when the entity count is no less than the records), built_rows (min k n rows on a built index of one graph); on Search.search's conditions, and for built_rows on `Holds`, which is the build's to give, each entity once, and an entity count no less than the entities the index must hold; the texts tested by a_malformed_query_is_refused_by_its_dimension_then_its_elements
-- RUST graph/src/index/falkordb/falkordb_index.rs `FalkorDbIndex::vector_index` [CONDITIONAL] Query.query, `v.index` and its `building`: queryIsSearch (no index: no rows; building: refused, before the query vector is looked at); the lookup by entity kind, label and attribute, one index in the model, tested by a_query_finds_only_the_built_index_on_its_key
-- RUST graph/src/graph/graph.rs `Graph::vector_query` [CONDITIONAL] Query.query: queryIsSearch; the entity count is the graph's, `Reads.count`; an index's attribute has an id, as create_index and create_index_sync register its name; tested by a_knn_on_a_built_index_returns_exact_searchs_rows and knn_checks_run_in_order_on_the_index_queried
-- RUST graph/src/graph/graph.rs `Graph::vector_query_nodes` [CONDITIONAL] with the `vector-index` feature: Query.query: queryIsSearch, `Graph::vector_query`'s ids as node ids; the default build's body: proofs/search_concurrency's Knn.lean
-- RUST graph/src/graph/graph.rs `Graph::vector_query_edges` [CONDITIONAL] with the `vector-index` feature: Query.query: queryIsSearch, `Graph::vector_query`'s ids as relationship ids, each with its endpoints; the default build's body: proofs/search_concurrency's Knn.lean
/-- `db.idx.vector.queryNodes` or `queryRelationships`, on the index with this label. -/
def query (label : String) (r : Reads) (v : Version) (k : Nat) (q : Array Float) :
    Except String (List (EntityId × Float)) :=
  if k = 0 then .error "Invalid arguments for procedure" else
  match v.index with
  | none => .ok []
  | some i =>
    if i.building then .error (underConstruction label)
    else if q.size ≠ i.given.resolve.dim then .error "Vector dimension mismatch"
    else if q.all Float.isFinite = false then .error nonFiniteQuery
    else .ok (rows i.given.resolve v.prop q (searchOf r (stack v) q k))

/-- `Version.lean`'s model with this query, one `Reads` for every version, the other operations
    still any at all. -/
def modelWithQuery (l : Later) (r : Reads) : Model := model { l with query := query l.label r }

/-- The model of the code: each version's query takes that version's own `Reads`. -/
def ownModel (l : Later) (reads : Version → Reads) : Model :=
  model { l with query := fun v => query l.label (reads v) v }

theorem searchOf_sound (r : Reads) : SearchSound (searchOf r) := by
  intro s q k
  obtain ⟨h1, h2, h3⟩ := Search.search_sound r.ef r.score r.rescore s q (min k r.count)
  exact ⟨Nat.le_trans h1 (Nat.min_le_left _ _), h2, h3⟩

/-- With at least as many entities as records, the clamp cuts no row. -/
theorem searchOf_complete (r : Reads) (g : Graph) (q : Array Float) (k : Nat)
    (recs : List EntityId) (hc : Connected g) (hn : recs.Nodup)
    (hr : ∀ x, x ∈ recs ↔ g.entry x = some .record) (hcount : recs.length ≤ r.count) :
    (searchOf r [g] q k).length = min k recs.length := by
  have := Search.search_complete r.ef r.score r.rescore g q (min k r.count) recs hc hn hr
  simp only [searchOf, this]
  omega

theorem found_ids (o : Options) (prop : EntityId → Option Val) (q : Array Float) :
    ∀ found : List EntityId, (found.filterMap fun x =>
      (valid o (prop x)).map fun xs => (x, vecDistance o.metric q xs)).map (·.1)
        = found.filter fun x => (valid o (prop x)).isSome
  | [] => rfl
  | x :: found => by
    cases h : valid o (prop x) <;> simp [h, found_ids o prop q found]

/-- #4322's claim, with any `Reads` and whatever the other operations are. -/
theorem queryIsSearch (l : Later) (r : Reads) :
    QueryIsSearch (modelWithQuery l r) (searchOf r) := by
  intro v k q
  refine ⟨fun hk => ⟨_, by simp [modelWithQuery, model, query, hk]; rfl⟩, fun hk => ?_⟩
  have hk0 : k ≠ 0 := by omega
  cases hi : v.index with
  | none => simp [modelWithQuery, model, query, hk0, hi]
  | some i =>
    refine ⟨by simp [modelWithQuery, model, hi], fun _ hb => ?_, fun o ho hb => ?_⟩
    · have : i.building = true := by simpa [modelWithQuery, model, hi] using hb
      simp [modelWithQuery, model, query, hk0, hi, this]
    · have hb' : i.building = false := by simpa [modelWithQuery, model, hi] using hb
      have ho' : i.given.resolve = o := by simpa [modelWithQuery, model, hi] using ho
      subst ho'
      refine ⟨fun hd => ⟨"Vector dimension mismatch", by decide, ?_⟩, fun hd hf => ?_, fun hd hf => ?_⟩
      · simp [modelWithQuery, model, query, hk0, hi, hb', hd]
      · simp [-Array.all_eq_false, modelWithQuery, model, query, hk0, hi, hb', hf, ← hd]
      · refine ⟨rows i.given.resolve v.prop q (searchOf r (stack v) q k), ?_, ?_, ?_⟩
        · simp [-Array.all_eq_true, modelWithQuery, model, query, hk0, hi, hb', hf, ← hd]
        · refine sorted_rowBefore _ ?_
          rw [found_ids]
          exact (searchOf_sound r _ q k).2.1.filter _
        · exact List.mergeSort_perm _ _

/-- `QueryIsSearch`'s body, copied: the claim at one version. -/
def QueryIsSearchAt (M : Model) (search : Stack → Array Float → Nat → List EntityId) (v : M.V) :
    Prop :=
  ∀ k q, (k = 0 → ∃ m, M.query v k q = .error m) ∧ (0 < k →
    (M.options v = none → M.query v k q = .ok []) ∧
    (M.options v ≠ none → M.building v = true → M.query v k q = .error (underConstruction M.label)) ∧
    ∀ o, M.options v = some o → M.building v = false →
      (q.size ≠ o.dim → ∃ m, m ≠ nonFiniteQuery ∧ M.query v k q = .error m) ∧
      (q.size = o.dim → q.all Float.isFinite = false → M.query v k q = .error nonFiniteQuery) ∧
      (q.size = o.dim → q.all Float.isFinite = true → ∃ rows, M.query v k q = .ok rows ∧
        rows.Pairwise (fun a b => rowBefore a b = true) ∧
        rows.Perm ((search (M.stack v) q k).filterMap fun x =>
          (valid o (M.prop v x)).map fun xs => (x, vecDistance o.metric q xs))))

/-- The copy is the claim's body: the claim is this at every version. -/
theorem queryIsSearch_iff (M : Model) (search : Stack → Array Float → Nat → List EntityId) :
    QueryIsSearch M search ↔ ∀ v, QueryIsSearchAt M search v := Iff.rfl

/-- The claim at every version, with that version's own `Reads`. -/
theorem queryIsSearch_own (l : Later) (reads : Version → Reads) (v : Version) :
    QueryIsSearchAt (ownModel l reads) (searchOf (reads v)) v :=
  queryIsSearch l (reads v) v

/-- The search at each version, with its own `Reads`, keeps #4314's `SearchSound`. -/
theorem own_sound (reads : Version → Reads) (v : Version) : SearchSound (searchOf (reads v)) :=
  searchOf_sound (reads v)

/-- Constraint 16 on a built index of one graph: min k n rows, n the entities with a valid
    vector, when the entity count is no smaller. -/
theorem built_rows (l : Later) (r : Reads) (v : Version) (o : Options) (g : Graph) (k : Nat)
    (q : Array Float) (hk : 0 < k) (ho : (modelWithQuery l r).options v = some o)
    (hb : (modelWithQuery l r).building v = false) (hs : (modelWithQuery l r).stack v = [g])
    (hh : Holds (modelWithQuery l r) o v) (hids : v.ids.Nodup)
    (hcount : ((modelWithQuery l r).expected o v).length ≤ r.count)
    (hd : q.size = o.dim) (hf : q.all Float.isFinite = true) :
    ∃ found, (modelWithQuery l r).query v k q = .ok found ∧
      found.length = min k ((modelWithQuery l r).expected o v).length := by
  obtain ⟨found, hq, -, hp⟩ := (((queryIsSearch l r v k q).2 hk).2.2 o ho hb).2.2 hd hf
  refine ⟨found, hq, ?_⟩
  obtain ⟨hlive, g', hg', hconn⟩ := hh
  have : g = g' := by simpa [hs] using hg'
  subst this
  have hrecs : ∀ x, x ∈ (modelWithQuery l r).expected o v ↔ g.entry x = some .record := by
    intro x
    rw [← hlive x, hs]
    cases h : g.entry x <;> simp [Live, newest, h]
  have hvalid : ∀ x ∈ searchOf r [g] q k,
      (valid o ((modelWithQuery l r).prop v x)).isSome = true := by
    intro x hx
    have hx' := (hlive x).1 (hs ▸ (searchOf_sound r _ q k).2.2 x hx)
    exact (List.mem_filter.1 hx').2
  have hlen := found_ids o ((modelWithQuery l r).prop v) q (searchOf r [g] q k)
  rw [List.filter_eq_self.2 hvalid] at hlen
  rw [hp.length_eq, hs, ← List.length_map (f := (·.1)), hlen]
  exact searchOf_complete r g q k _ hconn (hids.filter _) hrecs hcount

end VectorIndex.Query
