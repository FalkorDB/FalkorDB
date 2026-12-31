import VectorIndex.Graph

/-!
# The KNN search over a version's graphs (#4314)

#4314's claims, copied unchanged, and a model of `graph/src/index/falkordb/vector/search.rs`
over #4313's `Graph` that proves them: `search_sound` (L2's part: at most k ids, each once, each
live) and `search_complete` (L3's part: on one connected graph with n records, min k n ids).

| here | there |
| --- | --- |
| `met` | `VectorSearchGraph::met`: what an id is in the graph searched, given the newer graphs |
| `meet` | `Searcher::meet`, with the batch it appends to |
| `gather` | the loop over an expanded record's links in `Searcher::search_graph`, and the entry point, met as a link is |
| `insertBeam` | `Beam::insert`: kept while the list is short; else it replaces the farthest, if before it |
| `nextOf` | `Beam::expand_next`: the nearest candidate kept and not expanded yet |
| `addBatch` | `Searcher::score_batch`'s inserts, every batch id having a vector |
| `loop` | `Searcher::search_graph`'s expansions, at most `fuel` of them |
| `searchGraph` | `Searcher::search_graph` |
| `searchAll` | the loop over the graphs in `search` |
| `search` | `search`: the k first by the kernels' distance, rescored, then ordered by `rowBefore` |

What the model leaves out:
- The distances. `score q x` stands for the kernels' distance from `q` to x's vector, and
  `rescore q x` for `vec_distance::distance`; both are any functions, so the claims hold whatever
  they compute. Every candidate has a vector: the Rust skips one with none, which #4030's L1 rules
  out.
- The ids met, a list here (`St.met`): the Rust keeps them in a hash set, emptied at each graph
  and read only for membership.
- The prefetch, which changes nothing a program observes.
- The bound on expansions. Rust expands until every candidate in the list is expanded; each
  expansion takes a different id, so a graph of u64 ids takes at most 2⁶⁴. The model stops after
  `fuel k` = 2⁶⁴ + k expansions, so the claims hold for every graph, its ids unbounded.
-/

namespace VectorIndex4030

/-- #4314, for L2: the search returns at most k ids, each once, each live. -/
def SearchSound (search : Stack → Array Float → Nat → List EntityId) : Prop :=
  ∀ s q k, (search s q k).length ≤ k ∧ (search s q k).Nodup ∧ ∀ x ∈ search s q k, Live s x

/-- #4314, for L3: on one connected graph with n records, the search returns min k n ids. -/
def SearchComplete (search : Stack → Array Float → Nat → List EntityId) : Prop :=
  ∀ g q k (recs : List EntityId), Connected g → recs.Nodup →
    (∀ x, x ∈ recs ↔ g.entry x = some .record) → (search [g] q k).length = min k recs.length

end VectorIndex4030

namespace VectorIndex.Search

open VectorIndex4030

/-- What an id is in graph `g`, the newer graphs being `newer` (Rust's `Met`). -/
inductive Met where
  | live
  | dead
  | absent
deriving DecidableEq

-- RUST graph/src/index/falkordb/vector/search.rs `VectorSearchGraph::met` [CONDITIONAL] Search.met: isLive_iff (live: a record here and no entry in a newer graph), searchAll_sound (a live id's newest entry is that record, and no other graph has it live); VectorSearchGraph's `entry` and `links` are #4313's `Graph` (their CONDITIONAL rows in SearchGraph.lean)
def met (newer : Stack) (g : Graph) (x : EntityId) : Met :=
  match g.entry x with
  | none => .absent
  | some .tombstone => .dead
  | some .record => if newer.any (fun h => (h.entry x).isSome) then .dead else .live

def isLive (newer : Stack) (g : Graph) (x : EntityId) : Bool := met newer g x == .live

-- RUST graph/src/index/falkordb/vector/search.rs `Searcher::meet` [CONDITIONAL] Search.meet: meet_ginv (the batch is the new live ids, in the order met; one hop: a dead id's live links), meet_mono; VectorSearchGraph's `entry` and `links` are #4313's `Graph` (their CONDITIONAL rows in SearchGraph.lean)
/-- `meet`: `x`, just met, given the ids met and the batch: a live `x` joins the batch; a dead
    one's live links not met yet are met and join it (one hop); an absent one gives nothing. -/
def meet (newer : Stack) (g : Graph) (s : List EntityId × List EntityId) (x : EntityId) :
    List EntityId × List EntityId :=
  match met newer g x with
  | .live => (s.1, s.2 ++ [x])
  | .dead => (g.links x).foldl (fun s z =>
      if z ∉ s.1 ∧ isLive newer g z = true then (z :: s.1, s.2 ++ [z]) else s) s
  | .absent => s

/-- One link of an expanded record: met, unless met already. -/
def gatherStep (newer : Stack) (g : Graph) (s : List EntityId × List EntityId) (y : EntityId) :
    List EntityId × List EntityId :=
  if y ∈ s.1 then s else meet newer g (y :: s.1, s.2) y

def gather (newer : Stack) (g : Graph) (links : List EntityId) (s : List EntityId × List EntityId) :
    List EntityId × List EntityId :=
  links.foldl (gatherStep newer g) s

/-- The id of `l` that `prefer` puts first: with `before`, the nearest (`unexpanded`'s top); with
    `before` turned round, the farthest (`kept`'s top). -/
def best (prefer : EntityId → EntityId → Bool) : List EntityId → Option EntityId
  | [] => none
  | y :: ys =>
    match best prefer ys with
    | none => some y
    | some m => if prefer y m then some y else some m

-- RUST graph/src/index/falkordb/vector/search.rs `Beam::insert` [MODELLED] Search.insertBeam: insertBeam_mem, insertBeam_nodup, insertBeam_length, insertBeam_keeps, addBatch_spec; the Rust's `kept` heap: below w it keeps every candidate, at w a candidate replaces the farthest if before it, else it is skipped; that the heap's top is `best` by `before` turned round rests on `Ord` for `Ordered` being `row_order`'s total order, which Query.lean proves of `rowBefore` on Float (rowLe_total, rowLe_trans) and this model does not use; tested by the_heaps_expand_as_a_sorted_list_does
-- RUST graph/src/index/falkordb/vector/search.rs `Beam::restart` [MODELLED] Search.searchGraph: the empty list each graph's search starts from; the heaps' reserve is not modelled; tested by any_ef_runtime_and_k_are_searched
-- RUST graph/src/index/falkordb/vector/search.rs `Beam::expand_next` [MODELLED] Search.nextOf: nextOf_spec, nextOf_none (the nearest candidate kept and not expanded yet, returned whole; the model returns its id); the Rust pops `unexpanded`'s nearest and stops once it is after the farthest kept: nextOf's candidate as `row_order` is a total order, which Query.lean proves of `rowBefore` on Float (rowLe_total, rowLe_trans) and this model does not use; tested by the_heaps_expand_as_a_sorted_list_does (heaps against a list in row_order, expansion by expansion)
def insertBeam (w : Nat) (before : EntityId → EntityId → Bool) (beam : List EntityId) (x : EntityId) :
    List EntityId :=
  if beam.length < w then x :: beam
  else
    match best (fun a b => before b a) beam with
    | some m => if before x m then (x :: beam.erase m).take w else beam.take w
    | none => beam.take w

-- RUST graph/src/index/falkordb/vector/search.rs `Searcher::score_batch` [CONDITIONAL] Search.addBatch: addBatch_spec, after_gather; every batch id has a vector of the dimension (#4030's L1), else it is skipped; the prefetch, the batch read and the kernels' distances are `score`, any function
def addBatch (w : Nat) (before : EntityId → EntityId → Bool) (beam batch : List EntityId) :
    List EntityId :=
  batch.foldl (insertBeam w before) beam

/-- One graph's search: the ids met, the list, and the ids expanded (the Rust's flags). -/
structure St where
  met : List EntityId
  beam : List EntityId
  done : List EntityId

def nextOf (before : EntityId → EntityId → Bool) (st : St) : Option EntityId :=
  best before (st.beam.filter (fun x => !st.done.contains x))

def loop (newer : Stack) (g : Graph) (w : Nat) (before : EntityId → EntityId → Bool) :
    Nat → St → St
  | 0, st => st
  | n + 1, st =>
    match nextOf before st with
    | none => st
    | some p =>
      let s := gather newer g (g.links p) (st.met, [])
      loop newer g w before n { met := s.1, beam := addBatch w before st.beam s.2, done := p :: st.done }

/-- The model's bound on expansions: more than a graph of u64 ids can take. -/
def fuel (k : Nat) : Nat := 2 ^ 64 + k

-- RUST graph/src/index/falkordb/vector/search.rs `row_order` [MODELLED] #4030's rowBefore (Statements.lean) on f64: a NaN last, partial_cmp, then the id; tested by rows_are_ordered_as_row_before
-- RUST graph/src/index/falkordb/vector/search.rs `Candidate::order` [MODELLED] Search.before, #4030's rowBefore on (id, kernel distance as f64): (key, id), the key `distance_key`'s; tested against `row_order` by the_heaps_expand_as_a_sorted_list_does
-- RUST graph/src/index/falkordb/vector/search.rs `Candidate::order_with` [NOT COVERED] the order of a prune's and a repair's candidates, equal distances by a hash of the ids; tested by a_list_keeps_one_copy_and_owners_differ_in_which and a_repair_spreads_its_links_over_copies
-- RUST graph/src/index/falkordb/vector/search.rs `distance_key` [MODELLED] Search.before: a u32 in `row_order`'s order on distances (a NaN after every number, −0.0 equal to +0.0); tested against `row_order` on ±0, ±1, 2, ±∞, ±the least subnormal and NaN by the_heaps_expand_as_a_sorted_list_does
-- RUST graph/src/index/falkordb/vector/search.rs `Candidate::new` [MODELLED] Search.before: a candidate's place in the order, its key computed once; the vector and the distance kept beside the key are not modelled
-- RUST graph/src/index/falkordb/vector/search.rs `<Ordered as Ord>::cmp` [MODELLED] Search.before: `Candidate::order`, for the heaps; tested by the_heaps_expand_as_a_sorted_list_does
-- RUST graph/src/index/falkordb/vector/search.rs `<Ordered as PartialOrd>::partial_cmp` [MODELLED] Search.before: `cmp`, always Some
-- RUST graph/src/index/falkordb/vector/search.rs `<Ordered as PartialEq>::eq` [MODELLED] Search.before: `cmp` is Equal, the same id in one graph's search
/-- The candidates' order: `rowBefore` on (id, kernel distance). -/
def before (score : EntityId → Float) (a b : EntityId) : Bool := rowBefore (a, score a) (b, score b)

-- RUST graph/src/index/falkordb/vector/search.rs `Searcher::search_graph` [CONDITIONAL] Search.searchGraph, Search.loop, Search.gather: loop_spec, searchGraph_sound (each once, each live here), searchGraph_complete (at least min k n on a connected graph alone); VectorSearchGraph's `entry` and `links` are #4313's `Graph` (their CONDITIONAL rows in SearchGraph.lean); the ids met, a hash set, are `St.met`; `Beam` is `insertBeam`'s list with `nextOf`'s pick (its MODELLED rows); every live record has a vector of the dimension (#4030's L1), else it is skipped; the `expanded` it fills for an insert is not modelled, tested by the_expanded_ids_hold_the_closest_found
def searchGraph (w : Nat) (score : EntityId → Float) (k : Nat) (newer : Stack) (g : Graph) :
    List EntityId :=
  match g.entryPoint with
  | none => []
  | some e =>
    let s := gather newer g [e] ([], [])
    (loop newer g w (before score) (fuel k)
      { met := s.1, beam := addBatch w (before score) [] s.2, done := [] }).beam

def searchAll (w : Nat) (score : EntityId → Float) (k : Nat) : Stack → Stack → List EntityId
  | _, [] => []
  | newer, g :: gs => searchGraph w score k newer g ++ searchAll w score k (newer ++ [g]) gs

-- RUST graph/src/index/falkordb/vector/search.rs `search` [CONDITIONAL] Search.search, Search.searchAll: search_sound (#4314's SearchSound), search_complete (#4314's SearchComplete), for any kernel distance and any rescore; on `Searcher::search_graph`'s conditions; its refusal of a query of another dimension is tested by a_query_of_another_dimension_is_refused
def search (ef : Nat) (score rescore : Array Float → EntityId → Float) (s : Stack)
    (q : Array Float) (k : Nat) : List EntityId :=
  if k = 0 then [] else
  let found := searchAll (max ef k) (score q) k [] s
  let top := (found.mergeSort (fun a b => !before (score q) b a)).take k
  ((top.map fun x => (x, rescore q x)).mergeSort (fun a b => !rowBefore b a)).map (·.1)

/-! ## The list: `best`, `insertBeam`, `addBatch` -/

theorem best_mem {prefer : EntityId → EntityId → Bool} :
    ∀ {l : List EntityId} {m : EntityId}, best prefer l = some m → m ∈ l
  | [], _, h => by simp [best] at h
  | y :: ys, m, h => by
    simp only [best] at h
    split at h
    · cases h; simp
    · rename_i m' hm'
      split at h
      · cases h; simp
      · cases h; exact List.mem_cons_of_mem y (best_mem hm')

theorem best_none {prefer : EntityId → EntityId → Bool} :
    ∀ {l : List EntityId}, best prefer l = none → l = []
  | [], _ => rfl
  | y :: ys, h => by
    simp only [best] at h
    split at h
    · cases h
    · split at h <;> cases h

theorem insertBeam_mem {w : Nat} {before : EntityId → EntityId → Bool} {beam : List EntityId}
    {x z : EntityId} (h : z ∈ insertBeam w before beam x) : z = x ∨ z ∈ beam := by
  unfold insertBeam at h
  split at h
  · simpa using h
  · split at h
    · split at h
      · rcases List.mem_cons.mp (List.mem_of_mem_take h) with h | h
        · exact .inl h
        · exact .inr (List.mem_of_mem_erase h)
      · exact .inr (List.mem_of_mem_take h)
    · exact .inr (List.mem_of_mem_take h)

theorem insertBeam_nodup {w : Nat} {before : EntityId → EntityId → Bool} {beam : List EntityId}
    {x : EntityId} (hx : x ∉ beam) (hb : beam.Nodup) : (insertBeam w before beam x).Nodup := by
  unfold insertBeam
  split
  · exact List.nodup_cons.mpr ⟨hx, hb⟩
  · split
    · split
      · refine (List.nodup_cons.mpr ⟨fun h => hx (List.mem_of_mem_erase h), ?_⟩).sublist
          (List.take_sublist _ _)
        exact hb.sublist (List.erase_sublist ..)
      · exact hb.sublist (List.take_sublist _ _)
    · exact hb.sublist (List.take_sublist _ _)

theorem insertBeam_length (w : Nat) (before : EntityId → EntityId → Bool) (beam : List EntityId)
    (x : EntityId) : (insertBeam w before beam x).length = min w (beam.length + 1) := by
  unfold insertBeam
  split
  · simp; omega
  · split
    · rename_i m hm
      split
      · have := List.length_erase_of_mem (a := m) (best_mem hm)
        have hpos : 0 < beam.length := List.length_pos_of_mem (best_mem hm)
        simp only [List.length_take, List.length_cons, this]; omega
      · simp only [List.length_take]; omega
    · simp only [List.length_take]; omega

/-- With room for one more, nothing is cut: `x` and the whole list are kept. -/
theorem insertBeam_keeps {w : Nat} {before : EntityId → EntityId → Bool} {beam : List EntityId}
    {x : EntityId} (h : beam.length + 1 ≤ w) (z : EntityId) (hz : z = x ∨ z ∈ beam) :
    z ∈ insertBeam w before beam x := by
  have hlt : beam.length < w := by omega
  simp only [insertBeam, hlt, ite_true]
  simpa using hz

/-- `addBatch` of a batch of new ids: each kept at most once, the list as long as it can be, and
    while it is not full, nothing cut. -/
theorem addBatch_spec (w : Nat) (before : EntityId → EntityId → Bool) :
    ∀ (batch beam : List EntityId), beam.length ≤ w → beam.Nodup → batch.Nodup →
      (∀ x ∈ batch, x ∉ beam) →
      (addBatch w before beam batch).Nodup ∧
      (∀ z ∈ addBatch w before beam batch, z ∈ beam ∨ z ∈ batch) ∧
      (addBatch w before beam batch).length = min w (beam.length + batch.length) ∧
      ((addBatch w before beam batch).length < w →
        ∀ z, z ∈ beam ∨ z ∈ batch → z ∈ addBatch w before beam batch)
  | [], beam, hw, hb, _, _ => by
    refine ⟨hb, fun z hz => .inl hz, ?_, fun _ z hz => ?_⟩
    · simp only [addBatch, List.foldl_nil, List.length_nil, Nat.add_zero]; omega
    · simpa [addBatch] using hz
  | x :: xs, beam, hw, hb, hn, hd => by
    have hx : x ∉ beam := hd x (by simp)
    obtain ⟨hxs, hnxs⟩ := List.nodup_cons.mp hn
    have h1len := insertBeam_length w before beam x
    have h1w : (insertBeam w before beam x).length ≤ w := by omega
    have h1d : ∀ y ∈ xs, y ∉ insertBeam w before beam x := by
      intro y hy hy1
      rcases insertBeam_mem hy1 with h | h
      · exact hxs (h ▸ hy)
      · exact hd y (by simp [hy]) h
    obtain ⟨n2, m2, l2, k2⟩ :=
      addBatch_spec w before xs (insertBeam w before beam x) h1w (insertBeam_nodup hx hb) hnxs h1d
    have heq : addBatch w before beam (x :: xs) = addBatch w before (insertBeam w before beam x) xs :=
      rfl
    rw [heq]
    refine ⟨n2, fun z hz => ?_, ?_, fun hlt z hz => ?_⟩
    · rcases m2 z hz with h | h
      · rcases insertBeam_mem h with h | h
        · exact .inr (by simp [h])
        · exact .inl h
      · exact .inr (by simp [h])
    · rw [l2, h1len, List.length_cons]; omega
    · rw [l2] at hlt
      apply k2 (by rw [l2]; omega)
      rcases hz with h | h
      · exact .inl (insertBeam_keeps (by omega) z (.inr h))
      · rcases List.mem_cons.mp h with h | h
        · exact .inl (insertBeam_keeps (by omega) z (.inl h))
        · exact .inr h

/-! ## Meeting ids: `meet` and `gather` -/

theorem foldl_inv {α β : Type} (P : α → Prop) (f : α → β → α) :
    ∀ (l : List β) (a : α), P a → (∀ a b, b ∈ l → P a → P (f a b)) → P (l.foldl f a)
  | [], _, h, _ => h
  | b :: bs, a, h, step =>
    foldl_inv P f bs (f a b) (step a b (by simp) h) (fun a' b' hb' => step a' b' (by simp [hb']))

/-- What meeting keeps true, from the ids met `v0`: the ids met are the new ones, then `v0`, each
    once, and the batch is the new live ones, in the order met. -/
def GInv (newer : Stack) (g : Graph) (v0 : List EntityId) (s : List EntityId × List EntityId) : Prop :=
  ∃ added, s.1 = added ++ v0 ∧ s.1.Nodup ∧ added.filter (isLive newer g) = s.2.reverse

theorem ginv_cons {newer : Stack} {g : Graph} {v0 : List EntityId} {s : List EntityId × List EntityId}
    {x : EntityId} (h : GInv newer g v0 s) (hx : x ∉ s.1) :
    GInv newer g v0 (x :: s.1, if isLive newer g x then s.2 ++ [x] else s.2) := by
  obtain ⟨added, h1, h2, h3⟩ := h
  refine ⟨x :: added, by simp [h1], List.nodup_cons.mpr ⟨hx, h2⟩, ?_⟩
  by_cases hl : isLive newer g x = true <;> simp [hl, h3]

theorem meet_ginv {newer : Stack} {g : Graph} {v0 : List EntityId} {s : List EntityId × List EntityId}
    {x : EntityId} (h : GInv newer g v0 s) (hx : x ∉ s.1) :
    GInv newer g v0 (meet newer g (x :: s.1, s.2) x) := by
  have hc := ginv_cons h hx
  cases hm : met newer g x with
  | live => simpa [meet, hm, isLive] using hc
  | absent => simpa [meet, hm, isLive] using hc
  | dead =>
    simp only [meet, hm]
    have hc' : GInv newer g v0 (x :: s.1, s.2) := by simpa [isLive, hm] using hc
    refine foldl_inv (GInv newer g v0) _ _ _ hc' fun t z _ ht => ?_
    split
    · rename_i hz
      have := ginv_cons ht hz.1
      simpa [hz.2] using this
    · exact ht

theorem gather_ginv {newer : Stack} {g : Graph} {v0 links : List EntityId}
    {s : List EntityId × List EntityId} (h : GInv newer g v0 s) :
    GInv newer g v0 (gather newer g links s) := by
  refine foldl_inv (GInv newer g v0) _ _ _ h fun t y _ ht => ?_
  simp only [gatherStep]
  split
  · exact ht
  · rename_i hy; exact meet_ginv ht hy

theorem meet_mono (newer : Stack) (g : Graph) (s : List EntityId × List EntityId) (x : EntityId) :
    s.1 ⊆ (meet newer g s x).1 := by
  cases hm : met newer g x with
  | live => simp [meet, hm]
  | absent => simp [meet, hm]
  | dead =>
    simp only [meet, hm]
    refine foldl_inv (fun t : List EntityId × List EntityId => s.1 ⊆ t.1) _ _ _
      (List.Subset.refl _) fun t z _ ht => ?_
    split
    · exact fun y hy => List.mem_cons_of_mem z (ht hy)
    · exact ht

theorem gatherStep_mono (newer : Stack) (g : Graph) (s : List EntityId × List EntityId)
    (y : EntityId) : s.1 ⊆ (gatherStep newer g s y).1 ∧ y ∈ (gatherStep newer g s y).1 := by
  simp only [gatherStep]
  split
  · exact ⟨List.Subset.refl _, by assumption⟩
  · have := meet_mono newer g (y :: s.1, s.2) y
    exact ⟨fun z hz => this (List.mem_cons_of_mem y hz), this (List.mem_cons_self ..)⟩

/-- Gathering meets every link, and forgets no id met. -/
theorem gather_mono (newer : Stack) (g : Graph) :
    ∀ (links : List EntityId) (s : List EntityId × List EntityId),
      s.1 ⊆ (gather newer g links s).1 ∧ ∀ y ∈ links, y ∈ (gather newer g links s).1
  | [], s => ⟨List.Subset.refl _, by simp⟩
  | y :: ys, s => by
    have h1 := gatherStep_mono newer g s y
    have h2 := gather_mono newer g ys (gatherStep newer g s y)
    have heq : gather newer g (y :: ys) s = gather newer g ys (gatherStep newer g s y) := rfl
    rw [heq]
    refine ⟨fun z hz => h2.1 (h1.1 hz), fun z hz => ?_⟩
    rcases List.mem_cons.mp hz with rfl | hz
    · exact h2.1 h1.2
    · exact h2.2 z hz

/-! ## One graph's search -/

/-- What one graph's search keeps true: its list and the ids it expanded are live ids it met,
    each once; the list is as long as it can be; while it is not full it holds every live id met;
    and every link of an expanded id is met. -/
structure Inv (newer : Stack) (g : Graph) (w : Nat) (st : St) : Prop where
  metNodup : st.met.Nodup
  beamLive : ∀ x ∈ st.beam, x ∈ st.met ∧ isLive newer g x = true
  beamNodup : st.beam.Nodup
  doneLive : ∀ x ∈ st.done, x ∈ st.met ∧ isLive newer g x = true
  doneNodup : st.done.Nodup
  beamLength : st.beam.length = min w (st.met.filter (isLive newer g)).length
  notFull : st.beam.length < w → ∀ x ∈ st.met, isLive newer g x = true → x ∈ st.beam
  closed : ∀ p ∈ st.done, ∀ y ∈ g.links p, y ∈ st.met

/-- A gather from the ids met `v`, then its batch added to a list of live ids met: the batch is
    new to the list, and the list gains what the batch can give. -/
theorem after_gather {newer : Stack} {g : Graph} {w : Nat} {before : EntityId → EntityId → Bool}
    {v beam : List EntityId} {s : List EntityId × List EntityId}
    (hs : GInv newer g v s) (hbeam : ∀ x ∈ beam, x ∈ v ∧ isLive newer g x = true)
    (hbn : beam.Nodup) (hlen : beam.length = min w (v.filter (isLive newer g)).length)
    (hfull : beam.length < w → ∀ x ∈ v, isLive newer g x = true → x ∈ beam) :
    s.1.Nodup ∧
    (∀ x ∈ addBatch w before beam s.2, x ∈ s.1 ∧ isLive newer g x = true) ∧
    (addBatch w before beam s.2).Nodup ∧
    (addBatch w before beam s.2).length = min w (s.1.filter (isLive newer g)).length ∧
    ((addBatch w before beam s.2).length < w →
      ∀ x ∈ s.1, isLive newer g x = true → x ∈ addBatch w before beam s.2) ∧
    v ⊆ s.1 := by
  obtain ⟨added, h1, h2, h3⟩ := hs
  have hbatch : ∀ x, x ∈ s.2 ↔ x ∈ added ∧ isLive newer g x = true := by
    intro x
    rw [← List.mem_reverse, ← h3, List.mem_filter]
  have hdisj : ∀ x ∈ added, x ∉ v := by
    rw [h1] at h2
    exact fun x hx hxv => (List.nodup_append.mp h2).2.2 x hx x hxv rfl
  have hbatchNodup : s.2.Nodup := by
    have : s.2.reverse.Nodup := by
      rw [← h3]
      rw [h1] at h2
      exact (List.nodup_append.mp h2).1.sublist List.filter_sublist
    exact (List.reverse_perm _).nodup_iff.mp this
  have hnew : ∀ x ∈ s.2, x ∉ beam := fun x hx hxb =>
    hdisj x ((hbatch x).mp hx).1 (hbeam x hxb).1
  obtain ⟨n2, m2, l2, k2⟩ := addBatch_spec w before s.2 beam (by omega) hbn hbatchNodup hnew
  have hfl : (s.1.filter (isLive newer g)).length = s.2.length + (v.filter (isLive newer g)).length := by
    rw [h1, List.filter_append, List.length_append, h3, List.length_reverse]
  refine ⟨h2, fun x hx => ?_, n2, ?_, fun hlt x hx hl => ?_, fun x hx => by simp [h1, hx]⟩
  · rcases m2 x hx with h | h
    · exact ⟨by simp [h1, (hbeam x h).1], (hbeam x h).2⟩
    · exact ⟨by simp [h1, ((hbatch x).mp h).1], ((hbatch x).mp h).2⟩
  · rw [l2, hfl, hlen]; omega
  · apply k2 hlt
    rw [h1, List.mem_append] at hx
    rcases hx with hx | hx
    · exact .inr ((hbatch x).mpr ⟨hx, hl⟩)
    · exact .inl (hfull (by rw [l2] at hlt; omega) x hx hl)

theorem nextOf_spec {before : EntityId → EntityId → Bool} {st : St} {p : EntityId}
    (h : nextOf before st = some p) : p ∈ st.beam ∧ p ∉ st.done := by
  have := List.mem_filter.mp (best_mem h)
  exact ⟨this.1, by simpa using this.2⟩

theorem nextOf_none {before : EntityId → EntityId → Bool} {st : St} (h : nextOf before st = none) :
    ∀ x ∈ st.beam, x ∈ st.done := by
  intro x hx
  have := List.filter_eq_nil_iff.mp (best_none h) x hx
  simpa using this

theorem loop_step {newer : Stack} {g : Graph} {w : Nat} {before : EntityId → EntityId → Bool}
    {st : St} {p : EntityId} (h : Inv newer g w st) (hp : nextOf before st = some p) :
    let s := gather newer g (g.links p) (st.met, [])
    Inv newer g w { met := s.1, beam := addBatch w before st.beam s.2, done := p :: st.done } ∧
      st.met ⊆ s.1 := by
  intro s
  have hg : GInv newer g st.met s := gather_ginv ⟨[], by simp, h.metNodup, by simp⟩
  obtain ⟨hn, hl, hbn, hlen, hfull, hsub⟩ :=
    after_gather (before := before) hg h.beamLive h.beamNodup h.beamLength h.notFull
  obtain ⟨hpb, hpd⟩ := nextOf_spec hp
  have hlinks := (gather_mono newer g (g.links p) (st.met, [])).2
  refine ⟨⟨hn, hl, hbn, fun x hx => ?_, List.nodup_cons.mpr ⟨hpd, h.doneNodup⟩, hlen, hfull,
    fun q hq y hy => ?_⟩, hsub⟩
  · rcases List.mem_cons.mp hx with rfl | hx
    · exact ⟨hsub (h.beamLive x hpb).1, (h.beamLive x hpb).2⟩
    · exact ⟨hsub (h.doneLive x hx).1, (h.doneLive x hx).2⟩
  · rcases List.mem_cons.mp hq with rfl | hq
    · exact hlinks y hy
    · exact hsub (h.closed q hq y hy)

/-- The search's expansions keep `Inv`, forget no id met, and end with every id of the list
    expanded or with `n` more ids expanded. -/
theorem loop_spec (newer : Stack) (g : Graph) (w : Nat) (before : EntityId → EntityId → Bool) :
    ∀ (n : Nat) (st : St), Inv newer g w st →
      Inv newer g w (loop newer g w before n st) ∧ st.met ⊆ (loop newer g w before n st).met ∧
      (nextOf before (loop newer g w before n st) = none ∨
        st.done.length + n ≤ (loop newer g w before n st).done.length)
  | 0, st, h => ⟨h, List.Subset.refl _, .inr (by simp [loop])⟩
  | n + 1, st, h => by
    cases hp : nextOf before st with
    | none => exact ⟨by simpa [loop, hp] using h, by simp [loop, hp], .inl (by simp [loop, hp])⟩
    | some p =>
      obtain ⟨h1, hsub⟩ := loop_step (before := before) h hp
      obtain ⟨i2, s2, d2⟩ := loop_spec newer g w before n _ h1
      simp only [loop, hp]
      refine ⟨i2, fun x hx => s2 (hsub hx), ?_⟩
      rcases d2 with d2 | d2
      · exact .inl d2
      · exact .inr (by simp at d2; omega)

/-! ## The claims -/

theorem isLive_iff (newer : Stack) (g : Graph) (x : EntityId) :
    isLive newer g x = true ↔ g.entry x = some .record ∧ ∀ h ∈ newer, h.entry x = none := by
  have hany : newer.any (fun h => (h.entry x).isSome) = false ↔ ∀ h ∈ newer, h.entry x = none := by
    simp [List.any_eq_false]
  unfold isLive met
  cases hx : g.entry x with
  | none => simp
  | some e =>
    cases e with
    | tombstone => simp
    | record =>
      cases ha : newer.any (fun h => (h.entry x).isSome)
      · simpa using hany.mp ha
      · simp only [ite_true, true_and]
        constructor
        · intro h
          cases h
        · intro hn
          have := hany.mpr hn
          simp [ha] at this

theorem inv_start (newer : Stack) (g : Graph) (w : Nat) (before : EntityId → EntityId → Bool)
    (e : EntityId) :
    let s := gather newer g [e] ([], [])
    Inv newer g w { met := s.1, beam := addBatch w before [] s.2, done := [] } := by
  intro s
  have hg : GInv newer g [] s := gather_ginv ⟨[], by simp, by simp, by simp⟩
  obtain ⟨hn, hl, hbn, hlen, hfull, _⟩ :=
    after_gather (before := before) (beam := []) hg (by simp) (by simp) (by simp) (by simp)
  exact ⟨hn, hl, hbn, by simp, by simp, hlen, hfull, by simp⟩

/-- One graph's search returns live ids of that graph, each once. -/
theorem searchGraph_sound (w : Nat) (score : EntityId → Float) (k : Nat) (newer : Stack)
    (g : Graph) : (searchGraph w score k newer g).Nodup ∧
      ∀ x ∈ searchGraph w score k newer g, isLive newer g x = true := by
  unfold searchGraph
  split
  · simp
  · rename_i e _
    have h := (loop_spec newer g w (before score) (fuel k) _ (inv_start newer g w (before score) e)).1
    exact ⟨h.beamNodup, fun x hx => (h.beamLive x hx).2⟩

/-- Ids met and live in an expanded, connected graph reach every record. -/
theorem reach_met {g : Graph} {w : Nat} {before : EntityId → EntityId → Bool} {st : St}
    (h : Inv [] g w st) (hnext : nextOf before st = none)
    (hlt : st.beam.length < w) :
    ∀ x z, Reach g x z → x ∈ st.met → isLive [] g x = true → z ∈ st.met := by
  intro x z hr
  induction hr with
  | refl => exact fun hx _ => hx
  | step x y z hy hyr _ ih =>
    intro hx hl
    have hdone := nextOf_none hnext x (h.notFull hlt x hx hl)
    exact ih (h.closed x hdone y hy) ((isLive_iff [] g y).mpr ⟨hyr, by simp⟩)

/-- On one connected graph with n records, the search of that graph alone returns at least
    min k n ids, and at most n. -/
theorem searchGraph_complete (w : Nat) (score : EntityId → Float) (k : Nat) (g : Graph)
    (recs : List EntityId) (hk : k ≤ w) (hconn : Connected g) (hrn : recs.Nodup)
    (hrecs : ∀ x, x ∈ recs ↔ g.entry x = some .record) :
    min k recs.length ≤ (searchGraph w score k [] g).length ∧
      (searchGraph w score k [] g).length ≤ recs.length := by
  obtain ⟨hnodup, hlive⟩ := searchGraph_sound w score k [] g
  refine ⟨?_, hnodup.length_le_of_subset fun x hx =>
    (hrecs x).mpr ((isLive_iff [] g x).mp (hlive x hx)).1⟩
  unfold searchGraph
  split
  · rename_i hnone
    have : recs = [] := List.eq_nil_iff_forall_not_mem.mpr fun x hx => by
      obtain ⟨e, he, _⟩ := hconn.2 x ((hrecs x).mp hx)
      simp [hnone] at he
    simp [this]
  · rename_i e he
    let st0 : St := { met := (gather [] g [e] ([], [])).1,
                      beam := addBatch w (before score) [] (gather [] g [e] ([], [])).2, done := [] }
    have h0 : Inv [] g w st0 := inv_start [] g w (before score) e
    have hem : e ∈ st0.met := (gather_mono [] g [e] ([], [])).2 e (by simp)
    show min k recs.length ≤ (loop [] g w (before score) (fuel k) st0).beam.length
    obtain ⟨h, hsub, hend⟩ := loop_spec [] g w (before score) (fuel k) st0 h0
    generalize loop [] g w (before score) (fuel k) st0 = st at h hsub hend ⊢
    have hlen := h.beamLength
    rcases hend with hnext | hmany
    · by_cases hlt : st.beam.length < w
      · have hall : recs ⊆ st.beam := fun x hx => by
          obtain ⟨e', he', he'r, hr⟩ := hconn.2 x ((hrecs x).mp hx)
          rw [he] at he'
          cases he'
          have hxm := reach_met h hnext hlt e x hr (hsub hem) ((isLive_iff [] g e).mpr ⟨he'r, by simp⟩)
          exact h.notFull hlt x hxm ((isLive_iff [] g x).mpr ⟨(hrecs x).mp hx, by simp⟩)
        have := hrn.length_le_of_subset hall
        omega
      · omega
    · have hdone : st.done.length ≤ (st.met.filter (isLive [] g)).length :=
        h.doneNodup.length_le_of_subset fun x hx =>
          List.mem_filter.mpr ⟨(h.doneLive x hx).1, (h.doneLive x hx).2⟩
      have : st0.done.length = 0 := rfl
      simp only [fuel] at hmany
      omega

theorem newest_append (newer rest : Stack) (x : EntityId) (h : ∀ g ∈ newer, g.entry x = none) :
    newest (newer ++ rest) x = newest rest x := by
  induction newer with
  | nil => rfl
  | cons g gs ih =>
    simp only [List.cons_append, newest, h g (by simp), Option.orElse_none]
    exact ih fun g' hg' => h g' (by simp [hg'])

/-- Every graph's search: each id once, each live in the stack, and absent from the graphs
    before `newer`'s end. -/
theorem searchAll_sound (w : Nat) (score : EntityId → Float) (k : Nat) :
    ∀ (gs newer : Stack), (searchAll w score k newer gs).Nodup ∧
      ∀ x ∈ searchAll w score k newer gs,
        newest (newer ++ gs) x = some .record ∧ ∀ h ∈ newer, h.entry x = none
  | [], _ => by simp [searchAll]
  | g :: gs, newer => by
    obtain ⟨n1, l1⟩ := searchGraph_sound w score k newer g
    obtain ⟨n2, l2⟩ := searchAll_sound w score k gs (newer ++ [g])
    simp only [searchAll]
    have hA : ∀ x ∈ searchGraph w score k newer g,
        newest (newer ++ g :: gs) x = some .record ∧ ∀ h ∈ newer, h.entry x = none := by
      intro x hx
      obtain ⟨hr, hn⟩ := (isLive_iff newer g x).mp (l1 x hx)
      refine ⟨?_, hn⟩
      rw [newest_append newer (g :: gs) x hn]
      simp [newest, hr]
    refine ⟨List.nodup_append.mpr ⟨n1, n2, fun a ha b hb hab => ?_⟩, fun x hx => ?_⟩
    · subst hab
      have := (l2 a hb).2 g (by simp)
      simp [((isLive_iff newer g a).mp (l1 a ha)).1] at this
    · rcases List.mem_append.mp hx with hx | hx
      · exact hA x hx
      · obtain ⟨h1, h2⟩ := l2 x hx
        exact ⟨by simpa using h1, fun h hh => h2 h (by simp [hh])⟩

/-- The rows, as ids, are the k first found, in another order. -/
theorem search_perm (ef : Nat) (score rescore : Array Float → EntityId → Float) (s : Stack)
    (q : Array Float) (k : Nat) (hk : k ≠ 0) :
    (search ef score rescore s q k).Perm
      ((searchAll (max ef k) (score q) k [] s).mergeSort
        (fun a b => !before (score q) b a) |>.take k) := by
  simp only [search, hk, ite_false]
  refine ((List.mergeSort_perm _ _).map Prod.fst).trans ?_
  simp [List.map_map, Function.comp_def]

theorem search_sound (ef : Nat) (score rescore : Array Float → EntityId → Float) :
    SearchSound (search ef score rescore) := by
  intro s q k
  by_cases hk : k = 0
  · simp [search, hk]
  have hp := search_perm ef score rescore s q k hk
  obtain ⟨hn, hl⟩ := searchAll_sound (max ef k) (score q) k s []
  have hsorted := List.mergeSort_perm (searchAll (max ef k) (score q) k [] s)
    (fun a b => !before (score q) b a)
  refine ⟨?_, ?_, fun x hx => ?_⟩
  · rw [hp.length_eq, List.length_take]; omega
  · exact hp.nodup_iff.mpr ((hsorted.nodup_iff.mpr hn).sublist (List.take_sublist _ _))
  · have := hsorted.mem_iff.mp (List.mem_of_mem_take (hp.mem_iff.mp hx))
    simpa [Live] using (hl x this).1

theorem search_complete (ef : Nat) (score rescore : Array Float → EntityId → Float) :
    SearchComplete (search ef score rescore) := by
  intro g q k recs hconn hrn hrecs
  by_cases hk : k = 0
  · simp [search, hk]
  rw [(search_perm ef score rescore [g] q k hk).length_eq, List.length_take, List.length_mergeSort]
  have := searchGraph_complete (max ef k) (score q) k g recs (Nat.le_max_right _ _) hconn hrn hrecs
  simp only [searchAll, List.append_nil]
  omega

/-! ## Rows with no model of their own -/

-- RUST graph/src/index/falkordb/vector/search.rs `Searcher::new` [NOT COVERED] the query, its norm and the buffers; tested by any_ef_runtime_and_k_are_searched
-- RUST graph/src/index/falkordb/vector/search.rs `Scorer::new` [NOT COVERED] the store, the kernel and what to read; tested by the_expanded_ids_hold_the_closest_found
-- RUST graph/src/index/falkordb/vector/search.rs `Scorer::vector` [NOT COVERED] a read of the attribute store; tested by a_repair_links_each_side_to_its_3_closest_on_the_other
-- RUST graph/src/index/falkordb/vector/search.rs `Scorer::read` [NOT COVERED] a read of the attribute store; tested by the_expanded_ids_hold_the_closest_found
-- RUST graph/src/index/falkordb/vector/search.rs `Scorer::score` [NOT COVERED] the kernels' f32 distances of the ids that have a vector, in order; what a search does with them is `Searcher::score_batch`'s row; tested by the_expanded_ids_hold_the_closest_found and a_record_without_a_vector_is_skipped
-- RUST graph/src/index/falkordb/vector/search.rs `Buffers::take_candidates` [NOT COVERED] an empty list; tested by an_insert_allocates_only_for_what_is_kept and the_expanded_ids_hold_the_closest_found
-- RUST graph/src/index/falkordb/vector/search.rs `Buffers::keep_candidates` [NOT COVERED] a field write; tested by an_insert_allocates_only_for_what_is_kept
-- RUST graph/src/index/falkordb/vector/search.rs `Buffers::recycled` [NOT COVERED] the same buffers, empty; tested by an_insert_allocates_only_for_what_is_kept and the_lists_are_the_same_in_every_version
-- RUST graph/src/index/falkordb/vector/search.rs `recycle` [NOT COVERED] an empty buffer of another lifetime; tested as Buffers::recycled
-- RUST graph/src/index/falkordb/vector/search.rs `VectorSearchGraph::expanded` [NOT COVERED] the ids one graph's search expands, its newer graphs' entries hiding its own as in `met`, for an insert to pick links from; #4315's claim holds whatever it picks; tested by the_expanded_ids_hold_the_closest_found
-- RUST graph/src/index/falkordb/vector/search.rs `metric_name` [NOT COVERED] the kernel's metric to `vec_distance`'s name; every test checks each row's score against `vec_distance::distance` bit for bit

end VectorIndex.Search
