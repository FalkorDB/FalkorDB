import FalkorNativeIndex.Unique
import PendingCommit.UniqueIndex
set_option linter.unusedSimpArgs false

/-!
# `check_node_constraint` / `check_edge_constraint`: the UNIQUE check over the native pair

`pending_commit` (`UQ.checkNode2`, `UQ.checkEdge2`) models `unique_violated` against an abstract
`(query_for, lookup)` pair and proves the verdict from a *contract* `hIdx` ("`lookup q` returns every live
unaffected candidate carrying the key `q` was built for"). Since #3751 the pair is `native_unique_query` +
`ReadOnce::candidates` (`graph/src/index/falkordb/unique.rs`), which this project models (`Unique.lean`) but
`pending_commit` cannot import. So the final theorems are here, over both models:

* The pair is the real one, not a contract: `query_for` is `nativeUniqueQuery`, and `lookup` is the
  *stateful* `ReadOnce::candidates` (a lookup set read once is not read again, then the `fewest_candidates`
  loop reads one lookup). The abstract `hIdx` is **false** of that pair as it stands (a skipped repeat returns
  nothing), which is why it cannot just be instantiated: `readRows_cover` proves what replaces it, that every
  entity in *every* row list of a gathered key's lookups is among the rows actually read, whether its
  lookup set was read or skipped as a repeat.
* `uniqueViolatedN`: `unique_violated` with that pair. The rows read are `readRows` (the Rust's lazy
  `lookups.into_iter().any(..)` stops at the first collision; the Bool is the same).
* `uniqueViolatedN_sound`: **unconditional**: a rejection is a real violation (two members share a key, or an
  unaffected live candidate carries a member's key): the check never rejects a valid commit, whatever the
  index or the label matrix holds.
* `uniqueViolatedN_declined`: **unconditional**: when `native_unique_query` declines any member (a column
  missing, building, or not indexing the value) the verdict is exactly `UQ.uniqueViolated`'s scan branch over
  the listing the scan reads, for every index.
* `uniqueViolatedN_exact`: **unconditional**: the verdict is exactly "two members share a key, or some read
  row (a lookup's rows, or the scan listing) collides".
* `uniqueViolatedN_iff`: the verdict equals the specification of `UQ.uniqueViolated_spec` (and, with
  `UQ.uniqueViolated_agrees`, the old label-scan verdict) under the two *graph invariants* the Rust relies on and this
  project does not close: `ColumnCovers` (a column that answers a lookup holds every live unaffected
  entity carrying the value: `equalCandidates_complete` for a column built from the live pairs, kept by the
  staged writes `writerRecord_eq_sequential`; an RDB load rebuilds it, `buildInOneBatch_entry`) and
  `ScanCovers` (the label matrix / relationship tensor lists every live member; an RDB load reads both from
  the file unchecked, `graph_queries` `LabCons`). Both are about what the stores hold, not about the check.
* `checkNodeN` / `checkEdgeN` and their theorems: the wrappers of `UQ.checkNode2` / `checkEdge2` over it.
-/

namespace NI
open PendingCommit

/-! ## The pair -/

/-- `query_for` of `check_node_constraint` / `check_edge_constraint`: `native_unique_query` over the
    constraint's properties (`pn` maps a property id to its name) and one member's values. -/
def nativeQuery (x : FalkorDbIndex) (e : EntityType) (label : String) (pn : Nat → String) (props : List Nat)
    (vals : List Value) : Option (List EqualCandidates) :=
  nativeUniqueQuery x e label (props.map pn) vals

/-- The rows the `lookup` closure yields over a run of lookups (`ReadOnce::candidates`, state threaded
    through `read_once`, which starts empty). -/
def readRows : ReadOnce → List (List EqualCandidates) → List Nat
  | _, [] => []
  | st, q :: qs => (st.candidates q).1 ++ readRows (st.candidates q).2 qs

/-- The candidates of `unique_violated` that collide: unaffected, live, carrying one of the gathered keys. -/
def collidesN {V : Type} [DecidableEq V] (props : List Nat) (attr : Nat → Nat → Option V)
    (affected : Nat → Bool) (isCand : Nat → Bool) (keys : List (List V)) : Nat → Bool :=
  fun o => !affected o && isCand o &&
    (match props.mapM (attr o) with | some k => decide (k ∈ keys) | none => false)

/-- `unique_violated` with the native `(query_for, lookup)` pair: `UQ.uniqueViolated` with `qf :=
    nativeQuery` and the stateful lookup. `scan` is what the label matrix / tensor iteration yields. -/
def uniqueViolatedN (x : FalkorDbIndex) (e : EntityType) (label : String) (pn : Nat → String)
    (props members : List Nat) (affected : Nat → Bool) (attr : Nat → Nat → Option Value)
    (isCand : Nat → Bool) (scan : List Nat) : Bool :=
  match UQ.gather props attr (nativeQuery x e label pn props) members [] [] true with
  | none => true
  | some (keys, lks, ui) =>
    if keys = [] then false
    else
      let collides := collidesN props attr affected isCand keys
      if ui then (readRows ⟨[]⟩ lks).any collides
      else scan.any collides

/-! ## Reading a run of lookups -/

/-- What the earlier reads left behind: each recorded lookup set is some lookups' ids, and one of them was
    read in full (`fewest`) without meeting `p`. -/
def ReadInv (x : FalkorDbIndex) (p : Nat → Bool) (st : ReadOnce) : Prop :=
  ∀ s ∈ st.seen, ∃ L0 : List EqualCandidates, L0.map EqualCandidates.id = s ∧ L0 ≠ [] ∧
    (∀ c ∈ L0, FromIndex x c) ∧ ∃ c' ∈ L0, c'.rows.any p = false

theorem readInv_nil (x : FalkorDbIndex) (p : Nat → Bool) : ReadInv x p ⟨[]⟩ := by
  intro s hs; simp at hs

/-- One `ReadOnce::candidates` call. (1) If it read nothing that meets `p`, the invariant holds after it.
    (2) If some `o` meeting `p` is in every one of its lookups' rows, it reads one: a repeat is
    impossible there (the earlier read of the same lookup ids covered `o` and would have met `p`). -/
theorem candidates_step (x : FalkorDbIndex) (p : Nat → Bool) (st : ReadOnce) (q : List EqualCandidates)
    (hI : ReadInv x p st) (hq : q ≠ []) (hF : ∀ c ∈ q, FromIndex x c) :
    ((st.candidates q).1.any p = false → ReadInv x p (st.candidates q).2) ∧
    ((∃ o, p o = true ∧ ∀ c ∈ q, o ∈ c.rows) → (st.candidates q).1.any p = true) := by
  by_cases hs : ∃ s ∈ st.seen, s.Perm (q.map EqualCandidates.id)
  · obtain ⟨s, hsm, hp⟩ := hs
    rw [readOnce_repeat st q s hsm hp]
    refine ⟨fun _ => hI, ?_⟩
    rintro ⟨o, ho, hall⟩
    exfalso
    obtain ⟨L0, hL0, -, hFL, c', hc', hany⟩ := hI s hsm
    have hid : c'.id ∈ q.map EqualCandidates.id :=
      hp.subset (hL0 ▸ List.mem_map.2 ⟨c', hc', rfl⟩)
    obtain ⟨c, hcq, hcid⟩ := List.mem_map.1 hid
    have hrows := rows_eq_of_id_eq x c c' (hF c hcq) (hFL c' hc') hcid
    have : c'.rows.any p = true := List.any_eq_true.2 ⟨o, hrows ▸ hall c hcq, ho⟩
    rw [hany] at this; cases this
  · have hs' : ∀ s ∈ st.seen, ¬ s.Perm (q.map EqualCandidates.id) := fun s h hp => hs ⟨s, h, hp⟩
    rw [readOnce_first st q hs']
    have hne : q.map EqualCandidates.rows ≠ [] := by simpa using hq
    obtain ⟨r, hrq, hr⟩ := List.mem_map.1 (fewest_mem _ hne)
    refine ⟨fun hany => ?_, ?_⟩
    · intro s hsm
      rcases List.mem_cons.1 hsm with rfl | hsm
      · exact ⟨q, rfl, hq, hF, r, hrq, by rw [hr]; exact hany⟩
      · exact hI s hsm
    · rintro ⟨o, ho, hall⟩
      exact List.any_eq_true.2 ⟨o, hr ▸ hall r hrq, ho⟩

/-- **Whatever a run of lookups would have found, the reads find**: if some lookup set in the run has an
    `o` meeting `p` in all of its rows, then some row read meets `p` (the set may have been skipped as a
    repeat of an earlier one: that one was read, and its rows are the same). -/
theorem readRows_complete (x : FalkorDbIndex) (p : Nat → Bool) :
    ∀ (lks : List (List EqualCandidates)) (st : ReadOnce), ReadInv x p st →
      (∀ q ∈ lks, q ≠ [] ∧ ∀ c ∈ q, FromIndex x c) →
      (∃ q ∈ lks, ∃ o, p o = true ∧ ∀ c ∈ q, o ∈ c.rows) → (readRows st lks).any p = true
  | [], _, _, _, ⟨q, hq, _⟩ => by simp at hq
  | q :: qs, st, hI, hg, hw => by
    obtain ⟨hq0, hqF⟩ := hg q (by simp)
    obtain ⟨h1, h2⟩ := candidates_step x p st q hI hq0 hqF
    simp only [readRows, List.any_append, Bool.or_eq_true]
    by_cases hr : (st.candidates q).1.any p = true
    · exact Or.inl hr
    · have hr' : (st.candidates q).1.any p = false := by simpa using hr
      right
      apply readRows_complete x p qs _ (h1 hr') (fun q' hq' => hg q' (by simp [hq']))
      obtain ⟨q', hq', hw'⟩ := hw
      rcases List.mem_cons.1 hq' with rfl | hq'
      · exact absurd (h2 hw') (by simp [hr'])
      · exact ⟨q', hq', hw'⟩

/-- **Cover**: an entity in every row list of one gathered lookup set is among the rows read, so a
    collision with it is seen (the `hIdx` that the stateful pair actually satisfies). -/
theorem readRows_cover (x : FalkorDbIndex) (lks : List (List EqualCandidates))
    (hg : ∀ q ∈ lks, q ≠ [] ∧ ∀ c ∈ q, FromIndex x c) (q : List EqualCandidates) (hq : q ∈ lks) (o : Nat)
    (ho : ∀ c ∈ q, o ∈ c.rows) : o ∈ readRows ⟨[]⟩ lks := by
  have := readRows_complete x (fun n => decide (n = o)) lks ⟨[]⟩ (readInv_nil x _) hg
    ⟨q, hq, o, by simp, ho⟩
  obtain ⟨n, hn, hno⟩ := List.any_eq_true.1 this
  simp only [decide_eq_true_eq] at hno
  exact hno ▸ hn

/-- Every row read is a row of some lookup of the run (the read never invents an entity). -/
theorem readRows_sub (st : ReadOnce) (lks : List (List EqualCandidates)) (hne : ∀ q ∈ lks, q ≠ []) :
    ∀ o ∈ readRows st lks, ∃ q ∈ lks, ∃ c ∈ q, o ∈ c.rows := by
  induction lks generalizing st with
  | nil => simp [readRows]
  | cons q qs ih =>
    intro o ho
    simp only [readRows, List.mem_append] at ho
    rcases ho with ho | ho
    · refine ⟨q, by simp, ?_⟩
      unfold ReadOnce.candidates at ho
      by_cases hs : (st.seen.any fun s => decide (s.Perm (q.map EqualCandidates.id))) = true
      · simp [hs] at ho
      · simp only [hs, Bool.false_eq_true, ite_false] at ho
        have hq : q.map EqualCandidates.rows ≠ [] := by simpa using hne q (by simp)
        obtain ⟨c, hc, hcr⟩ := List.mem_map.1 (fewest_mem _ hq)
        exact ⟨c, hc, hcr ▸ ho⟩
    · obtain ⟨q', hq', r⟩ := ih (st.candidates q).2 (fun q' hq' => hne q' (by simp [hq'])) o ho
      exact ⟨q', by simp [hq'], r⟩

/-! ## The gathered lookups come from `native_unique_query` -/

theorem gather_lks (props : List Nat) (attr : Nat → Nat → Option Value) (qf : List Value → Option (List EqualCandidates)) :
    ∀ (ms : List Nat) (keys : List (List Value)) (lk : List (List EqualCandidates)) (ui : Bool) r,
      (ui = true → ∀ q ∈ lk, ∃ k, qf k = some q) → UQ.gather props attr qf ms keys lk ui = some r →
      (r.2.2 = true → ∀ q ∈ r.2.1, ∃ k, qf k = some q)
  | [], keys, lk, ui, r, hi, h => by
    simp only [UQ.gather, Option.some.injEq] at h; subst h; exact hi
  | m :: ms, keys, lk, ui, r, hi, h => by
    simp only [UQ.gather] at h
    cases hk : props.mapM (attr m) with
    | none => rw [hk] at h; exact gather_lks props attr qf ms keys lk ui r hi h
    | some vals =>
      rw [hk] at h; simp only at h
      by_cases hv : vals ∈ keys
      · rw [ite_eq_left hv] at h; cases h
      rw [ite_eq_right hv] at h
      by_cases hu : ui = true
      · rw [ite_eq_left hu] at h
        cases hq : qf vals with
        | some q =>
          rw [hq] at h; dsimp only at h
          refine gather_lks props attr qf ms _ _ true r (fun _ q' hq' => ?_) h
          simp only [List.mem_append, List.mem_singleton] at hq'
          rcases hq' with h1 | rfl
          · exact hi hu q' h1
          · exact ⟨vals, hq⟩
        | none =>
          rw [hq] at h; dsimp only at h
          exact gather_lks props attr qf ms _ [] false r (fun h => by cases h) h
      · rw [ite_eq_right hu] at h
        exact gather_lks props attr qf ms _ lk false r (fun h => by cases h) h

/-- Every lookup `nativeQuery` makes is non-empty and comes from the index. -/
theorem nativeQuery_good (x : FalkorDbIndex) (e : EntityType) (label : String) (pn : Nat → String)
    (props : List Nat) (vals : List Value) (L : List EqualCandidates)
    (h : nativeQuery x e label pn props vals = some L) : L ≠ [] ∧ ∀ c ∈ L, FromIndex x c := by
  refine ⟨((nativeUniqueQuery_some x e label _ vals L).1 h).2, fun c hc => ?_⟩
  obtain ⟨av, -, hav⟩ := (nativeUniqueQuery_mem x e label _ vals L h c).1 hc
  exact fromIndex_equalCandidates x e label av.1 av.2 c hav

/-! ## The verdict -/

section
variable (x : FalkorDbIndex) (e : EntityType) (label : String) (pn : Nat → String)
  (props members : List Nat) (affected : Nat → Bool) (attr : Nat → Nat → Option Value)
  (isCand : Nat → Bool) (scan : List Nat)

/-- The disjunction `UQ.uniqueViolated_spec` proves the verdict equal to. -/
def Violation : Prop :=
  ¬ (members.filterMap fun e => props.mapM (attr e)).Nodup ∨
    ∃ m ∈ members, ∃ k, props.mapM (attr m) = some k ∧
      ∃ o, affected o = false ∧ isCand o = true ∧ props.mapM (attr o) = some k

/-- A collision with a gathered key is a violation (the member that gave the key is its witness). -/
theorem violation_of_collides {keys : List (List Value)} {lks ui}
    (hg : UQ.gather props attr (nativeQuery x e label pn props) members [] [] true = some (keys, lks, ui))
    (o : Nat) (ho : collidesN props attr affected isCand keys o = true) :
    Violation props members affected attr isCand := by
  obtain ⟨hmem, -, -, -⟩ := UQ.gather_some props attr (nativeQuery x e label pn props) members [] [] true _
    (fun _ k hk => by cases hk) hg
  simp only [List.not_mem_nil, false_or] at hmem
  right
  unfold collidesN at ho
  cases hk : props.mapM (attr o) with
  | none => simp [hk] at ho
  | some k =>
    simp only [hk, Bool.and_eq_true, Bool.not_eq_true', decide_eq_true_eq] at ho
    obtain ⟨⟨ha, hc⟩, hkk⟩ := ho
    obtain ⟨m, hm, hmk⟩ := List.mem_filterMap.1 ((hmem k).1 hkk)
    exact ⟨m, hm, k, hmk, o, ha, hc, hk⟩

/-- **`uniqueViolatedN_sound`, unconditional**: a rejection is a real violation. Whatever the index columns
    hold and whatever the label matrix / tensor lists, the check never rejects a commit in which no two
    members share a key and no live candidate outside the commit carries a member's key. -/
theorem uniqueViolatedN_sound
    (h : uniqueViolatedN x e label pn props members affected attr isCand scan = true) :
    Violation props members affected attr isCand := by
  unfold uniqueViolatedN at h
  cases hg : UQ.gather props attr (nativeQuery x e label pn props) members [] [] true with
  | none =>
    left
    have := (UQ.gather_none props attr (nativeQuery x e label pn props) members [] [] true List.nodup_nil).1 hg
    simpa using this
  | some r =>
    obtain ⟨keys, lks, ui⟩ := r
    rw [hg] at h
    dsimp only at h
    by_cases hk : keys = []
    · simp [hk] at h
    · simp only [hk, ite_false] at h
      split at h
      · obtain ⟨o, -, ho⟩ := List.any_eq_true.1 h
        exact violation_of_collides x e label pn props members affected attr isCand hg o ho
      · obtain ⟨o, -, ho⟩ := List.any_eq_true.1 h
        exact violation_of_collides x e label pn props members affected attr isCand hg o ho

/-- **`uniqueViolatedN_declined`, unconditional**: if `native_unique_query` declines the key of any member,
    the whole set goes to the scan and the verdict is `UQ.uniqueViolated`'s over the scan listing, for every
    index (no lookup is read). -/
theorem uniqueViolatedN_declined
    (hdecl : ∃ k ∈ members.filterMap (fun e => props.mapM (attr e)),
      nativeQuery x e label pn props k = none) :
    uniqueViolatedN x e label pn props members affected attr isCand scan =
      UQ.uniqueViolated props members affected attr isCand (nativeQuery x e label pn props)
        (fun _ => []) scan := by
  unfold uniqueViolatedN UQ.uniqueViolated
  cases hg : UQ.gather props attr (nativeQuery x e label pn props) members [] [] true with
  | none => rfl
  | some r =>
    obtain ⟨keys, lks, ui⟩ := r
    obtain ⟨-, -, -, hiff⟩ := UQ.gather_some props attr (nativeQuery x e label pn props) members [] [] true _
      (fun _ k hk => by cases hk) hg
    have hui : ui = false := by
      cases hu : ui
      · rfl
      · obtain ⟨-, h2⟩ := hiff.1 hu
        obtain ⟨k, hk, hq⟩ := hdecl
        obtain ⟨q, hq'⟩ := h2 k hk
        rw [hq] at hq'; cases hq'
    subst hui
    by_cases hk : keys = [] <;> simp [hk] <;> rfl

/-- **`uniqueViolatedN_exact`, unconditional**: the verdict is "two members share a key, or some row read
    collides", the rows read being the lookups' rows (`readRows`) when every member was answered, and the
    scan listing otherwise. -/
theorem uniqueViolatedN_exact :
    uniqueViolatedN x e label pn props members affected attr isCand scan = true ↔
      (¬ (members.filterMap fun e => props.mapM (attr e)).Nodup ∨
       ∃ keys lks ui, UQ.gather props attr (nativeQuery x e label pn props) members [] [] true =
          some (keys, lks, ui) ∧ keys ≠ [] ∧
          ((if ui then readRows ⟨[]⟩ lks else scan).any (collidesN props attr affected isCand keys) = true)) := by
  unfold uniqueViolatedN
  cases hg : UQ.gather props attr (nativeQuery x e label pn props) members [] [] true with
  | none =>
    have := (UQ.gather_none props attr (nativeQuery x e label pn props) members [] [] true List.nodup_nil).1 hg
    simp only [List.append_nil] at this
    simp [this]
  | some r =>
    obtain ⟨keys, lks, ui⟩ := r
    have hnd : (members.filterMap fun e => props.mapM (attr e)).Nodup := by
      have := UQ.gather_none props attr (nativeQuery x e label pn props) members [] [] true List.nodup_nil
      simp only [List.append_nil] at this
      exact Classical.byContradiction fun hc => by rw [this.2 hc] at hg; cases hg
    simp only [hnd, not_true_eq_false, false_or]
    constructor
    · intro h
      by_cases hk : keys = []
      · simp [hk] at h
      · simp only [hk, ite_false] at h
        refine ⟨keys, lks, ui, rfl, hk, ?_⟩
        cases ui <;> simpa using h
    · rintro ⟨k', l', u', hg', hk, h⟩
      simp only [Option.some.injEq, Prod.mk.injEq] at hg'
      obtain ⟨rfl, rfl, rfl⟩ := hg'
      simp only [hk, ite_false]
      cases ui <;> simpa using h

/-- **`uniqueViolatedN_iff`**: under `ColumnCovers` (a lookup the index answers returns, in each of its
    rows, every live unaffected candidate carrying the values it was asked for) and `ScanCovers` (the scan
    lists every live unaffected candidate with a full key), the verdict is the specification of
    `UQ.uniqueViolated_spec`. -/
theorem uniqueViolatedN_iff
    (hCov : ∀ vals L, nativeQuery x e label pn props vals = some L → ∀ o, affected o = false →
      isCand o = true → props.mapM (attr o) = some vals → ∀ c ∈ L, o ∈ c.rows)
    (hScan : ∀ o, affected o = false → isCand o = true → (props.mapM (attr o)).isSome → o ∈ scan) :
    uniqueViolatedN x e label pn props members affected attr isCand scan = true ↔
      Violation props members affected attr isCand := by
  refine ⟨uniqueViolatedN_sound x e label pn props members affected attr isCand scan, fun hv => ?_⟩
  unfold uniqueViolatedN
  cases hg : UQ.gather props attr (nativeQuery x e label pn props) members [] [] true with
  | none => rfl
  | some r =>
    obtain ⟨keys, lks, ui⟩ := r
    have hnd := (UQ.gather_none props attr (nativeQuery x e label pn props) members [] [] true List.nodup_nil)
    simp only [List.append_nil] at hnd
    have hnd' : (members.filterMap fun e => props.mapM (attr e)).Nodup :=
      Classical.byContradiction fun hc => by rw [hnd.2 hc] at hg; cases hg
    obtain ⟨hmem, hinv, hui, -⟩ := UQ.gather_some props attr (nativeQuery x e label pn props) members [] [] true _
      (fun _ k hk => by cases hk) hg
    have hlks := gather_lks props attr (nativeQuery x e label pn props) members [] [] true _
      (fun _ q hq => by cases hq) hg
    simp only [List.not_mem_nil, false_or] at hmem
    rcases hv with hv | ⟨m, hm, k, hmk, o, ha, hc, hok⟩
    · exact absurd hnd' hv
    have hkk : k ∈ keys := (hmem k).2 (List.mem_filterMap.2 ⟨m, hm, hmk⟩)
    have hk : keys ≠ [] := fun h => by rw [h] at hkk; cases hkk
    have hco : collidesN props attr affected isCand keys o = true := by
      unfold collidesN; simp [ha, hc, hok, hkk]
    dsimp only
    simp only [hk, ite_false]
    split
    · rename_i hu
      obtain ⟨L, hL, hLm⟩ := hinv hu k hkk
      have hgood : ∀ q ∈ lks, q ≠ [] ∧ ∀ c ∈ q, FromIndex x c := fun q hq => by
        obtain ⟨k', hk'⟩ := hlks hu q hq
        exact nativeQuery_good x e label pn props k' q hk'
      have := readRows_cover x lks hgood L hLm o (hCov k L hL o ha hc hok)
      exact List.any_eq_true.2 ⟨o, this, hco⟩
    · exact List.any_eq_true.2 ⟨o, hScan o ha hc (by simp [hok]), hco⟩

end

/-! ## `check_node_constraint` / `check_edge_constraint` -/

/-- UNIQUE: `!unique_violated` over the members `affected.filter member`. -/
def checkUniqueN (x : FalkorDbIndex) (e : EntityType) (label : String) (pn : Nat → String)
    (props affected : List Nat) (member : Nat → Bool) (attr : Nat → Nat → Option Value)
    (isCand : Nat → Bool) (scan : List Nat) : Bool :=
  !uniqueViolatedN x e label pn props (affected.filter member) (fun o => decide (o ∈ affected)) attr isCand scan

-- RUST graph/src/runtime/pending.rs `Pending::check_node_constraint` [PROVEN] checkNodeN/checkUniqueN (UniqueCheck.lean; UQ.checkNode2 with the native pair from the real model of unique.rs (nativeQuery = native_unique_query, stateful ReadOnce::candidates + fewest_candidates): uniqueViolatedN_sound (UNCONDITIONAL: a rejection is a real violation, whatever the index and the label matrix hold), uniqueViolatedN_declined (UNCONDITIONAL: a member native_unique_query declines sends the set to the label-matrix scan, verdict = UQ.uniqueViolated scan branch for every index), uniqueViolatedN_exact (UNCONDITIONAL: verdict = two members share a key or a row read, readRows or the scan listing, collides), readRows_cover/readRows_complete (what replaces the abstract hIdx, which is FALSE of the stateful pair: a skipped repeat returns nothing; every row list of a gathered lookup set is covered by the rows read, read or skipped), uniqueViolatedN_iff / checkNodeN_unique_sound / checkNodeN_unique_iff: verdict = UQ.uniqueViolated_spec under the two store invariants ColumnCovers (a column answering a lookup holds every live unaffected node carrying the value: equalCandidates_complete for a column built from the live pairs) and ScanCovers (the label matrix lists every live member; not closed here: an RDB load reads it unchecked, graph_queries LabCons), stated as hypotheses of the iff and not assumed by the sound/exact theorems; MANDATORY = UQ.checkMandatory (checkMandatory_eq_old))
/-- `check_node_constraint` with the native pair: no such label ⇒ `Ok`; MANDATORY as `UQ.checkMandatory`;
    UNIQUE as `checkUniqueN` with `isCand = !deleted_nodes.contains(n) && constraint_node_has_label(n)`
    and `scan` the label matrix's listing. -/
def checkNodeN (x : FalkorDbIndex) (label : String) (pn : Nat → String) (labelExists : Bool) (ct : PC.CT)
    (props affected : List Nat) (member : Nat → Bool) (present : Nat → Nat → Bool)
    (attr : Nat → Nat → Option Value) (isCand : Nat → Bool) (scan : List Nat) : Bool :=
  !labelExists || match ct with
    | .mandatory => UQ.checkMandatory props affected member present
    | .unique => checkUniqueN x .node label pn props affected member attr isCand scan

-- RUST graph/src/runtime/pending.rs `Pending::check_edge_constraint` [PROVEN] checkEdgeN/checkUniqueN (UniqueCheck.lean; UQ.checkEdge2 with the native pair from the real model of unique.rs (nativeQuery = native_unique_query, stateful ReadOnce::candidates + fewest_candidates): uniqueViolatedN_sound (UNCONDITIONAL: a rejection is a real violation, whatever the index and the relationship tensor hold), uniqueViolatedN_declined (UNCONDITIONAL: a member native_unique_query declines sends the set to the tensor scan, verdict = UQ.uniqueViolated scan branch for every index), uniqueViolatedN_exact (UNCONDITIONAL: verdict = two members share a key or a row read, readRows or the scan listing, collides), readRows_cover/readRows_complete (what replaces the abstract hIdx, which is FALSE of the stateful pair: a skipped repeat returns nothing; every row list of a gathered lookup set is covered by the rows read, read or skipped), uniqueViolatedN_iff / checkEdgeN_unique_sound / checkEdgeN_unique_iff: verdict = UQ.uniqueViolated_spec under the two store invariants ColumnCovers (a column answering a lookup holds every live unaffected edge carrying the value: equalCandidates_complete for a column built from the live pairs) and ScanCovers (the tensor lists every live member; not closed here: an RDB load reads it unchecked, graph_queries LabCons), stated as hypotheses of the iff and not assumed by the sound/exact theorems; MANDATORY = UQ.checkMandatory (checkMandatory_eq_old))
/-- `check_edge_constraint` with the native pair: `isCand = !deleted_relationships.contains(e)`, `scan` the
    tensor's listing. -/
def checkEdgeN (x : FalkorDbIndex) (type : String) (pn : Nat → String) (ct : PC.CT)
    (props affected : List Nat) (member : Nat → Bool) (present : Nat → Nat → Bool)
    (attr : Nat → Nat → Option Value) (isCand : Nat → Bool) (scan : List Nat) : Bool :=
  match ct with
  | .mandatory => UQ.checkMandatory props affected member present
  | .unique => checkUniqueN x .relationship type pn props affected member attr isCand scan

/-- The UNIQUE check's rejection reason. -/
def UniqueFails (props affected : List Nat) (member : Nat → Bool) (attr : Nat → Nat → Option Value)
    (isCand : Nat → Bool) : Prop :=
  Violation props (affected.filter member) (fun o => decide (o ∈ affected)) attr isCand

/-- **Unconditional**: a failed UNIQUE check is a real violation. -/
theorem checkUniqueN_sound (x : FalkorDbIndex) (e : EntityType) (label : String) (pn : Nat → String)
    (props affected : List Nat) (member : Nat → Bool) (attr : Nat → Nat → Option Value)
    (isCand : Nat → Bool) (scan : List Nat)
    (h : checkUniqueN x e label pn props affected member attr isCand scan = false) :
    UniqueFails props affected member attr isCand := by
  unfold checkUniqueN at h
  exact uniqueViolatedN_sound x e label pn props _ _ attr isCand scan (by simpa using h)

/-- **The UNIQUE check passes iff no violation**, under `ColumnCovers` and `ScanCovers`. -/
theorem checkUniqueN_iff (x : FalkorDbIndex) (e : EntityType) (label : String) (pn : Nat → String)
    (props affected : List Nat) (member : Nat → Bool) (attr : Nat → Nat → Option Value)
    (isCand : Nat → Bool) (scan : List Nat)
    (hCov : ∀ vals L, nativeQuery x e label pn props vals = some L → ∀ o, o ∉ affected →
      isCand o = true → props.mapM (attr o) = some vals → ∀ c ∈ L, o ∈ c.rows)
    (hScan : ∀ o, o ∉ affected → isCand o = true → (props.mapM (attr o)).isSome → o ∈ scan) :
    checkUniqueN x e label pn props affected member attr isCand scan = true ↔
      ¬ UniqueFails props affected member attr isCand := by
  unfold checkUniqueN
  rw [Bool.not_eq_true', ← Bool.not_eq_true,
    uniqueViolatedN_iff x e label pn props _ _ attr isCand scan
      (fun vals L hL o ho hc hk => hCov vals L hL o (by simpa using ho) hc hk)
      (fun o ho hc hs => hScan o (by simpa using ho) hc hs)]
  rfl

/-- `check_node_constraint`: no such label passes. -/
theorem checkNodeN_no_label (x : FalkorDbIndex) (label : String) (pn : Nat → String) (ct : PC.CT)
    (props affected : List Nat) (member : Nat → Bool) (present : Nat → Nat → Bool)
    (attr : Nat → Nat → Option Value) (isCand : Nat → Bool) (scan : List Nat) :
    checkNodeN x label pn false ct props affected member present attr isCand scan = true := by
  simp [checkNodeN]

/-- MANDATORY is `UQ.checkMandatory` (so `UQ.checkMandatory_eq_old`), node and edge. -/
theorem checkNodeN_mandatory (x : FalkorDbIndex) (label : String) (pn : Nat → String)
    (props affected : List Nat) (member : Nat → Bool) (present : Nat → Nat → Bool)
    (attr : Nat → Nat → Option Value) (isCand : Nat → Bool) (scan : List Nat) :
    checkNodeN x label pn true .mandatory props affected member present attr isCand scan =
      UQ.checkMandatory props affected member present := by
  simp [checkNodeN]

theorem checkEdgeN_mandatory (x : FalkorDbIndex) (type : String) (pn : Nat → String)
    (props affected : List Nat) (member : Nat → Bool) (present : Nat → Nat → Bool)
    (attr : Nat → Nat → Option Value) (isCand : Nat → Bool) (scan : List Nat) :
    checkEdgeN x type pn .mandatory props affected member present attr isCand scan =
      UQ.checkMandatory props affected member present := rfl

/-- **`check_node_constraint`, UNIQUE, unconditional**: a rejection is a real violation. -/
theorem checkNodeN_unique_sound (x : FalkorDbIndex) (label : String) (pn : Nat → String)
    (props affected : List Nat) (member : Nat → Bool) (present : Nat → Nat → Bool)
    (attr : Nat → Nat → Option Value) (isCand : Nat → Bool) (scan : List Nat)
    (h : checkNodeN x label pn true .unique props affected member present attr isCand scan = false) :
    UniqueFails props affected member attr isCand :=
  checkUniqueN_sound x .node label pn props affected member attr isCand scan (by simpa [checkNodeN] using h)

/-- **`check_node_constraint`, UNIQUE**: passes iff no violation, under `ColumnCovers` / `ScanCovers`. -/
theorem checkNodeN_unique_iff (x : FalkorDbIndex) (label : String) (pn : Nat → String)
    (props affected : List Nat) (member : Nat → Bool) (present : Nat → Nat → Bool)
    (attr : Nat → Nat → Option Value) (isCand : Nat → Bool) (scan : List Nat)
    (hCov : ∀ vals L, nativeQuery x .node label pn props vals = some L → ∀ o, o ∉ affected →
      isCand o = true → props.mapM (attr o) = some vals → ∀ c ∈ L, o ∈ c.rows)
    (hScan : ∀ o, o ∉ affected → isCand o = true → (props.mapM (attr o)).isSome → o ∈ scan) :
    checkNodeN x label pn true .unique props affected member present attr isCand scan = true ↔
      ¬ UniqueFails props affected member attr isCand := by
  simpa [checkNodeN] using checkUniqueN_iff x .node label pn props affected member attr isCand scan hCov hScan

/-- **`check_edge_constraint`, UNIQUE, unconditional**: a rejection is a real violation. -/
theorem checkEdgeN_unique_sound (x : FalkorDbIndex) (type : String) (pn : Nat → String)
    (props affected : List Nat) (member : Nat → Bool) (present : Nat → Nat → Bool)
    (attr : Nat → Nat → Option Value) (isCand : Nat → Bool) (scan : List Nat)
    (h : checkEdgeN x type pn .unique props affected member present attr isCand scan = false) :
    UniqueFails props affected member attr isCand :=
  checkUniqueN_sound x .relationship type pn props affected member attr isCand scan (by simpa [checkEdgeN] using h)

/-- **`check_edge_constraint`, UNIQUE**: passes iff no violation, under `ColumnCovers` / `ScanCovers`. -/
theorem checkEdgeN_unique_iff (x : FalkorDbIndex) (type : String) (pn : Nat → String)
    (props affected : List Nat) (member : Nat → Bool) (present : Nat → Nat → Bool)
    (attr : Nat → Nat → Option Value) (isCand : Nat → Bool) (scan : List Nat)
    (hCov : ∀ vals L, nativeQuery x .relationship type pn props vals = some L → ∀ o, o ∉ affected →
      isCand o = true → props.mapM (attr o) = some vals → ∀ c ∈ L, o ∈ c.rows)
    (hScan : ∀ o, o ∉ affected → isCand o = true → (props.mapM (attr o)).isSome → o ∈ scan) :
    checkEdgeN x type pn .unique props affected member present attr isCand scan = true ↔
      ¬ UniqueFails props affected member attr isCand := by
  simpa [checkEdgeN] using checkUniqueN_iff x .relationship type pn props affected member attr isCand scan hCov hScan

end NI
