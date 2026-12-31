import VectorIndex.Load
import VectorIndex.Build
import VectorIndex.Merge
import VectorIndex.Query

/-!
# #4030's examples L1, L2, L3, L5, L6 and L7, for the whole model (#4329)

#4030 states each example over any `Engine`, unnamed. Here each is a definition with the same text, and a
theorem says that the model of the index has it. L4 is `Write.lean`'s, the first half of `writeKeeps`.

`index` is the model with every operation in place: each is the one its own file defines, whatever links,
batches and walks it picks (`Choices`). So each file's claim is about it as it stands.

The step that joins them is `published_right`: every version a caller can reach, whatever came before it,
has a definition that a save can hold, and, once built, an index that `Holds`. L1, L2 and L3 read their
entities off that; L5, L6 and L7 are the claims' own parts.

What it assumes beside the files' own conditions:
- `Choices.counted`: the graph has at least as many entities as the label. The query cuts `k` to that
  count.
- `Choices.folds`: a fold takes at least one graph when there is one to take and no P. The job's own count
  does (`Jobs.nextFold_pos`).
- CREATE refuses a definition that is not `Load.Storable`. The parser reads an integer below 2⁶³, and
  `map_to_index_options` takes one of the three metrics; tested by tests/flow/test_index_create.py's
  test29_vector_option_limits.
-/

namespace VectorIndex4030

def L1 (E : Engine) : Prop :=
  (∀ v o, Published E v → E.options v = some o → E.building v = false →
    (E.held v).Nodup ∧ ∀ e, e ∈ E.held v ↔ e ∈ E.expected o v) ∧
  (∀ v, E.ids (E.fold v) = E.ids v ∧ E.prop (E.fold v) = E.prop v) ∧
  (∀ v, E.ids (E.merge v) = E.ids v ∧ E.prop (E.merge v) = E.prop v) ∧
  (∀ v, E.ids (E.build v) = E.ids v ∧ E.prop (E.build v) = E.prop v) ∧
  (∀ v, E.ids (E.drop v) = E.ids v ∧ E.prop (E.drop v) = E.prop v) ∧
  (∀ v, E.ids (E.sealOpen v) = E.ids v ∧ E.prop (E.sealOpen v) = E.prop v) ∧
  (∀ v, (∀ e, e ∈ E.held (E.sealOpen v) ↔ e ∈ E.held v) ∧
    E.graphs (E.sealOpen v) = E.graphs v ∧
    ∀ k q, E.query (E.sealOpen v) k q = E.query v k q) ∧
  (∀ v g u, E.create v g = .ok u → E.ids u = E.ids v ∧ E.prop u = E.prop v)

def L2 (E : Engine) : Prop :=
  ∀ v o k q rows, Published E v → E.options v = some o → E.building v = false →
    q.all Float.isFinite = true → E.query v k q = .ok rows →
      rows.length ≤ k ∧
      (rows.map (·.1)).Nodup ∧
      rows.Pairwise (fun a b => rowBefore a b = true) ∧
      ∀ r ∈ rows, r.1 ∈ E.expected o v ∧
        ∃ x, valid o (E.prop v r.1) = some x ∧ r.2 = vecDistance o.metric q x

/-- L2, a malformed query vector. -/
def L2Malformed (E : Engine) : Prop :=
  ∀ v o k q, Published E v → E.options v = some o → E.building v = false → 0 < k →
    q.size = o.dim → q.all Float.isFinite = false → E.query v k q = .error nonFiniteQuery

def L3 (E : Engine) : Prop :=
  (∀ u o k q, Published E u → E.options u = some o → E.building u = false →
    E.graphs u = 1 → (E.ids u).Nodup → q.size = o.dim → q.all Float.isFinite = true →
      0 < k → ∃ rows, E.query u k q = .ok rows ∧
        rows.length = min k (E.expected o u).length ∧
        ((E.expected o u).length ≤ k → ∀ e ∈ E.expected o u, e ∈ rows.map (·.1))) ∧
  (∀ v o, Published E v → E.options v = some o → E.building v = false →
    ∃ n, E.graphs (Nat.repeat (fun x => E.merge (E.sealOpen (E.fold x))) n v) = 1)

def L5 (E : Engine) : Prop :=
  (∀ v g u, E.create v g = .ok u → E.ids v ≠ [] → E.building u = true) ∧
  (∀ v g u, E.create v g = .ok u → E.ids v = [] → E.building u = false) ∧
  (∀ b v, E.load b = some v → E.options v ≠ none → E.ids v ≠ [] → E.building v = true) ∧
  (∀ b v, E.load b = some v → E.ids v = [] → E.building v = false) ∧
  (∀ v w, E.building v = true → E.building (E.write v w).1 = true) ∧
  (∀ v w, E.building v = true → E.building (E.replay v w) = true) ∧
  (∀ v, E.building v = true → E.building (E.fold v) = true) ∧
  (∀ v, E.building v = true → E.building (E.merge v) = true) ∧
  (∀ v w, E.building v = false → E.building (E.write v w).1 = false) ∧
  (∀ v, E.building v = false → E.building (E.fold v) = false) ∧
  (∀ v, E.building v = false → E.building (E.merge v) = false) ∧
  (∀ v, E.building (E.sealOpen v) = E.building v) ∧
  (∀ v, E.building (E.build v) = false) ∧
  (∀ v k q, E.options v ≠ none → E.building v = true → 0 < k →
     E.query v k q = .error (underConstruction E.label)) ∧
  (∀ v k q, E.options v = none → 0 < k → E.query v k q = .ok [])

def L6 (E : Engine) : Prop :=
  ∀ v, Published E v → ∃ u, E.load (E.save v) = some u ∧ E.options u = E.options v

def L7 (E : Engine) : Prop :=
  (∀ v g u, E.create v g = .ok u → E.options u = some g.resolve) ∧
  (∀ v w, E.options (E.write v w).1 = E.options v) ∧
  (∀ v w, E.options (E.replay v w) = E.options v) ∧
  (∀ v, E.options (E.drop v) = none) ∧
  (∀ v, E.options (E.build v) = E.options v) ∧
  (∀ v, E.options (E.fold v) = E.options v) ∧
  (∀ v, E.options (E.merge v) = E.options v) ∧
  (∀ v, E.options (E.sealOpen v) = E.options v)

end VectorIndex4030

namespace VectorIndex.Examples

open VectorIndex4030 VectorIndex.Version VectorIndex.Write

/-- What the operations pick, and what they read beside the index. The examples hold for any. -/
structure Choices where
  label : String
  write : Insert.Choice
  build : Build.Choices
  fold : Fold.FoldChoice
  merge : Index → Merge.Choices
  /-- How many graphs a fold takes. -/
  count : Index → Nat
  folds : ∀ i, i.unfolded ≠ [] → i.opened = none → 0 < count i
  reads : Data → Option Given → Query.Reads
  counted : ∀ d g, d.ids.length ≤ (reads d g).count
  codec : Load.Codec

/-- What a query at `v` reads beside the graphs. -/
def Choices.readsAt (c : Choices) (v : Version) : Query.Reads := c.reads (dataOf v) (v.index.map (·.given))

def operations (c : Choices) : Later where
  W := Write
  label := c.label
  query v := Query.query c.label (c.readsAt v) v
  write := Write.write c.write
  replay := Write.replay
  build := Build.build c.build
  fold := Jobs.fold c.fold c.count
  sealOpen := Jobs.sealOpen
  merge := Merge.merge c.merge
  save := Load.save c.codec
  load := Load.load c.codec

open Classical in
/-- CREATE, of a definition that the parser and the runtime let through. -/
noncomputable def create (v : Version) (g : Given) : Except String Version :=
  if Load.Storable g then Version.create v g else .error "refused options"

/-- The model of the index, every operation in place. -/
noncomputable def index (c : Choices) : Model := { model (operations c) with create := create }

/-! ## The files' claims, about this model -/

theorem create_ok {v u : Version} {g : Given} (h : create v g = .ok u) :
    Version.create v g = .ok u ∧ Load.Storable g := by
  unfold create at h
  split at h
  · rename_i hs
    exact ⟨h, hs⟩
  · cases h

theorem createDrop (c : Choices) : CreateDrop (index c) := by
  obtain ⟨h1, h2, h3⟩ := Version.createDrop (operations c)
  exact ⟨fun v g u h => h1 v g u (create_ok h).1, h2, h3⟩

theorem buildPublishes (c : Choices) : BuildPublishes (index c) :=
  Build.buildPublishes (operations c) c.build

theorem writeKeeps (c : Choices) : WriteKeeps (index c) := Write.writeKeeps (operations c) c.write

theorem replayKeeps (c : Choices) (v : Version) (w : Write) :
    (index c).options (Write.replay v w) = (index c).options v ∧
      ((index c).building v = true → (index c).building (Write.replay v w) = true) ∧
      ∀ o, (index c).options v = some o → (index c).building (Write.replay v w) = false →
        Holds (index c) o v → Holds (index c) o (Write.replay v w) :=
  Write.replayKeeps (operations c) c.write v w

theorem foldSealKeep (c : Choices) : FoldSealKeep (index c) :=
  Jobs.foldSealKeep (operations c) c.fold c.count c.reads

theorem mergeKeeps (c : Choices) : MergeKeeps (index c) :=
  Merge.mergeKeeps (operations c) c.fold c.count c.merge c.folds

theorem queryIsSearch (c : Choices) (v : Version) :
    Query.QueryIsSearchAt (index c) (Query.searchOf (c.readsAt v)) v :=
  Query.queryIsSearch_own (operations c) c.readsAt v

/-! ## Every version a caller can reach -/

/-- No operation but CREATE, DROP and a load changes the definition. -/
theorem given_kept (c : Choices) (v : Version) :
    (∀ w, (Write.write c.write v w).1.index.map (·.given) = v.index.map (·.given)) ∧
    (Build.build c.build v).index.map (·.given) = v.index.map (·.given) ∧
    (Jobs.fold c.fold c.count v).index.map (·.given) = v.index.map (·.given) ∧
    (Jobs.sealOpen v).index.map (·.given) = v.index.map (·.given) ∧
    (Merge.merge c.merge v).index.map (·.given) = v.index.map (·.given) := by
  refine ⟨fun w => ?_, ?_, ?_, ?_, ?_⟩
  · unfold Write.write
    split
    · cases hi : v.index <;> simp [Version.with, hi]
    · rfl
  · cases hi : v.index <;> simp [Build.build, hi]
  · cases hi : v.index <;> simp [Jobs.fold, hi, Jobs.Index.takeFold]
  · cases hi : v.index <;> simp [Jobs.sealOpen, hi, Jobs.Index.sealOpen]
  · cases hi : v.index with
    | none => simp [Merge.merge, hi]
    | some i =>
      simp only [Merge.merge, hi, Option.map_some, Option.some.injEq]
      split
      · rfl
      · split <;> simp [Merge.Index.takeMerge]

theorem replay_given (v : Version) (w : Write) :
    (Write.replay v w).index.map (·.given) = v.index.map (·.given) := by
  unfold Write.replay
  split
  · cases hi : v.index <;> rfl
  · rfl

/-- A save can hold the definition, and once built the index holds what it must. -/
def Right (c : Choices) (v : Version) : Prop :=
  (∀ g, v.index.map (·.given) = some g → Load.Storable g) ∧
    ∀ o, (index c).options v = some o → (index c).building v = false → Holds (index c) o v

theorem published_right (c : Choices) (v : (index c).V) (h : Published (index c).toEngine v) : Right c v := by
  induction h with
  | create v u g h =>
    have hc := (createDrop c).1 v g u h
    refine ⟨fun g' hg => ?_, fun o ho hb => ?_⟩
    · obtain ⟨hcreate, hs⟩ := create_ok h
      have : u.index.map (·.given) = some g := by
        simp only [Version.create] at hcreate
        split at hcreate
        · cases hcreate
        split at hcreate
        · cases hcreate
        cases hcreate
        rfl
      rw [this] at hg
      cases hg
      exact hs
    · have ho' : g.resolve = o := by simpa using hc.1.symm.trans ho
      subst ho'
      refine hc.2.2.2.2 (Classical.byContradiction fun hids => ?_)
      have := hc.2.1.2 hids
      rw [hb] at this
      cases this
  | load b v h =>
    rcases Load.load_cases c.codec b v h with hi | ⟨g, hs, hi⟩
    · refine ⟨fun g hg => by simp [hi] at hg, fun o ho _ => ?_⟩
      have : v.index.map (·.given.resolve) = some o := ho
      simp [hi] at this
    · refine ⟨fun g' hg => ?_, fun o ho hb => ?_⟩
      · have : g = g' := by simpa [hi, Index.new] using hg
        exact this ▸ hs
      · have ho : v.index.map (·.given.resolve) = some o := ho
        have hb : (v.index.map Index.building).getD false = false := hb
        have hids : v.ids = [] := by simpa [hi, Index.new] using hb
        have ho : g.resolve = o := by simpa [hi, Index.new] using ho
        subst ho
        have := holds_new (operations c) v g (!v.ids.isEmpty) hids
        rw [← hi] at this
        exact this
  | write v w _ ih =>
    obtain ⟨hoptions, hbuilding, hholds⟩ := (writeKeeps c).2 v w
    refine ⟨fun g hg => ih.1 g (((given_kept c v).1 w).symm.trans hg), fun o ho hb => ?_⟩
    rw [hoptions] at ho
    rw [hbuilding] at hb
    exact hholds o ho hb (ih.2 o ho hb)
  | replay v w _ ih =>
    obtain ⟨hoptions, hbuilding, hholds⟩ := replayKeeps c v w
    refine ⟨fun g hg => ih.1 g ((replay_given v w).symm.trans hg), fun o ho hb => ?_⟩
    have ho := hoptions.symm.trans ho
    refine hholds o ho hb (ih.2 o ho (Bool.eq_false_iff.2 fun hv => ?_))
    have := hbuilding hv
    rw [show (index c).building (Write.replay v w) = false from hb] at this
    cases this
  | build v _ ih =>
    obtain ⟨_, hoptions, _, _, hholds⟩ := buildPublishes c v
    exact ⟨fun g hg => ih.1 g ((given_kept c v).2.1.symm.trans hg),
      fun o ho _ => hholds o (hoptions ▸ ho)⟩
  | fold v _ ih =>
    obtain ⟨_, hoptions, hbuilding, _, _, hholds⟩ := (foldSealKeep c v).1 (index c).fold (by simp)
    exact ⟨fun g hg => ih.1 g ((given_kept c v).2.2.1.symm.trans hg),
      fun o ho hb => hholds o (ih.2 o (hoptions ▸ ho) (hbuilding ▸ hb))⟩
  | sealOpen v _ ih =>
    obtain ⟨_, hoptions, hbuilding, _, _, hholds⟩ := (foldSealKeep c v).1 (index c).sealOpen (by simp)
    exact ⟨fun g hg => ih.1 g ((given_kept c v).2.2.2.1.symm.trans hg),
      fun o ho hb => hholds o (ih.2 o (hoptions ▸ ho) (hbuilding ▸ hb))⟩
  | merge v _ ih =>
    obtain ⟨hoptions, hbuilding, _, _, hholds⟩ := (mergeKeeps c).1 v
    exact ⟨fun g hg => ih.1 g ((given_kept c v).2.2.2.2.symm.trans hg),
      fun o ho hb => hholds o (ih.2 o (hoptions ▸ ho) (hbuilding ▸ hb))⟩
  | drop v _ _ =>
    refine ⟨fun g hg => ?_, fun o ho _ => ?_⟩
    · have : (none : Option Given) = some g := hg
      cases this
    · rw [((createDrop c).2.1 v).1] at ho
      cases ho

/-- #4329's claim. -/
theorem saveLoad (c : Choices) : SaveLoad (index c) := by
  refine ⟨fun v hv => ?_, fun b v h => ?_⟩
  · refine Load.load_save c.codec v fun i hi => (published_right c v hv).1 i.given ?_
    rw [hi]
    rfl
  · have hright := (published_right c v (.load b v h)).2
    have hbuilding : (index c).building v = (v.index.map Index.building).getD false := rfl
    have hoptions : (index c).options v = v.index.map (·.given.resolve) := rfl
    rcases Load.load_cases c.codec b v h with hi | ⟨g, _, hi⟩
    · exact ⟨fun ho => absurd (by simp [hoptions, hi]) ho,
        fun _ => ⟨by simp [hbuilding, hi], fun o ho => hright o ho (by simp [hbuilding, hi])⟩⟩
    · refine ⟨fun _ hids => ?_, fun hids => ?_⟩
      · have : v.ids ≠ [] := hids
        simp [hbuilding, hi, Index.new, this]
      · have : v.ids = [] := hids
        have hb : (index c).building v = false := by simp [hbuilding, hi, Index.new, this]
        exact ⟨hb, fun o ho => hright o ho hb⟩

/-! ## The examples -/

theorem l1 (c : Choices) : L1 (index c).toEngine := by
  obtain ⟨hcreate, hdrop, hheld⟩ := createDrop c
  refine ⟨fun v o hv ho hb => ⟨(hheld v).1, fun e => ?_⟩, fun v => ?_, fun v => ?_, fun v => ?_, fun v => ?_,
    fun v => ?_, fun v => ⟨fun e => ?_, (foldSealKeep c v).2⟩, fun v g u h => ?_⟩
  · exact ((hheld v).2.1 e).trans (((published_right c v hv).2 o ho hb).1 e)
  · have h := (foldSealKeep c v).1 (index c).fold (by simp)
    exact ⟨h.2.2.2.1, h.2.2.2.2.1⟩
  · have h := (mergeKeeps c).1 v
    exact ⟨h.2.2.1, h.2.2.2.1⟩
  · have h := buildPublishes c v
    exact ⟨h.2.2.1, h.2.2.2.1⟩
  · exact (hdrop v).2
  · have h := (foldSealKeep c v).1 (index c).sealOpen (by simp)
    exact ⟨h.2.2.2.1, h.2.2.2.2.1⟩
  · have h := (foldSealKeep c v).1 (index c).sealOpen (by simp)
    exact ((hheld _).2.1 e).trans ((h.1 e).trans ((hheld v).2.1 e).symm)
  · have h := hcreate v g u h
    exact ⟨h.2.2.1, h.2.2.2.1⟩

/-- The rows of a query on a built index: the search's ids, each with its score. -/
theorem rows_of_query (c : Choices) (v : Version) (o : Options) (k : Nat) (q : Array Float)
    (rows : List (EntityId × Float)) (ho : (index c).options v = some o) (hb : (index c).building v = false)
    (hf : q.all Float.isFinite = true) (h : (index c).query v k q = .ok rows) :
    0 < k ∧ q.size = o.dim ∧ rows.Pairwise (fun a b => rowBefore a b = true) ∧
      rows.Perm ((Query.searchOf (c.readsAt v) ((index c).stack v) q k).filterMap fun x =>
        (valid o ((index c).prop v x)).map fun xs => (x, vecDistance o.metric q xs)) := by
  obtain ⟨hzero, hquery⟩ := queryIsSearch c v k q
  have hk : 0 < k := by
    refine Nat.pos_of_ne_zero fun hk => ?_
    obtain ⟨m, hm⟩ := hzero hk
    rw [h] at hm
    cases hm
  obtain ⟨hdim, _, hrows⟩ := (hquery hk).2.2 o ho hb
  have hd : q.size = o.dim := Classical.byContradiction fun hd => by
    obtain ⟨m, _, hm⟩ := hdim hd
    rw [h] at hm
    cases hm
  obtain ⟨found, hfound, hsorted, hperm⟩ := hrows hd hf
  rw [h] at hfound
  cases hfound
  exact ⟨hk, hd, hsorted, hperm⟩

theorem l2 (c : Choices) : L2 (index c).toEngine := by
  intro v o k q rows hv ho hb hf h
  obtain ⟨_, _, hsorted, hperm⟩ := rows_of_query c v o k q rows ho hb hf h
  obtain ⟨hlength, hnodup, hlive⟩ := Query.searchOf_sound (c.readsAt v) ((index c).stack v) q k
  have hids := Query.found_ids o ((index c).prop v) q (Query.searchOf (c.readsAt v) ((index c).stack v) q k)
  refine ⟨?_, ?_, hsorted, fun r hr => ?_⟩
  · rw [hperm.length_eq]
    exact Nat.le_trans (List.length_filterMap_le _ _) hlength
  · rw [(hperm.map (·.1)).nodup_iff, hids]
    exact hnodup.filter _
  · obtain ⟨x, hx, hrow⟩ := List.mem_filterMap.1 (hperm.mem_iff.1 hr)
    obtain ⟨xs, hxs, rfl⟩ := Option.map_eq_some_iff.1 hrow
    exact ⟨(((published_right c v hv).2 o ho hb).1 x).1 (hlive x hx), xs, hxs, rfl⟩

theorem l2Malformed (c : Choices) : L2Malformed (index c).toEngine :=
  fun v o k q _ ho hb hk => (((queryIsSearch c v k q).2 hk).2.2 o ho hb).2.1

/-- `Query.built_rows`, about this model. -/
theorem built_rows (c : Choices) (v : Version) (o : Options) (g : Graph) (k : Nat) (q : Array Float)
    (hk : 0 < k) (ho : (index c).options v = some o) (hb : (index c).building v = false)
    (hs : (index c).stack v = [g]) (hh : Holds (index c) o v) (hids : v.ids.Nodup)
    (hcount : ((index c).expected o v).length ≤ (c.readsAt v).count) (hd : q.size = o.dim)
    (hf : q.all Float.isFinite = true) :
    ∃ found, (index c).query v k q = .ok found ∧ found.length = min k ((index c).expected o v).length := by
  obtain ⟨found, hq, -, hp⟩ := (((queryIsSearch c v k q).2 hk).2.2 o ho hb).2.2 hd hf
  refine ⟨found, hq, ?_⟩
  obtain ⟨hlive, g', hg', hconn⟩ := hh
  have : g = g' := by simpa [hs] using hg'
  subst this
  rw [hs] at hconn
  have hrecs : ∀ x, x ∈ (index c).expected o v ↔ g.entry x = some .record := by
    intro x
    rw [← hlive x, hs]
    cases h : g.entry x <;> simp [Live, newest, h]
  have hvalid : ∀ x ∈ Query.searchOf (c.readsAt v) [g] q k,
      (valid o ((index c).prop v x)).isSome = true := by
    intro x hx
    have hx' := (hlive x).1 (hs ▸ (Query.searchOf_sound (c.readsAt v) _ q k).2.2 x hx)
    exact (List.mem_filter.1 hx').2
  have hlen := Query.found_ids o ((index c).prop v) q (Query.searchOf (c.readsAt v) [g] q k)
  rw [List.filter_eq_self.2 hvalid] at hlen
  rw [hp.length_eq, hs, ← List.length_map (f := (·.1)), hlen]
  exact Query.searchOf_complete (c.readsAt v) g q k _ hconn.alone (hids.filter _) hrecs hcount

theorem l3 (c : Choices) : L3 (index c).toEngine := by
  refine ⟨fun v o k q hv ho hb hgraphs hids hd hf hk => ?_, fun v o _ ho hb =>
    (mergeKeeps c).2 v (by rw [ho]; exact Option.some_ne_none o) hb⟩
  obtain ⟨g, hg⟩ : ∃ g, (index c).stack v = [g] :=
    List.length_eq_one_iff.1 (((createDrop c).2.2 v).2.2.symm.trans hgraphs)
  have hholds := (published_right c v hv).2 o ho hb
  have hcount : ((index c).expected o v).length ≤ (c.readsAt v).count :=
    Nat.le_trans (List.length_filter_le _ _) (c.counted (dataOf v) _)
  obtain ⟨found, hquery, hlength⟩ := built_rows c v o g k q hk ho hb hg hholds hids hcount hd hf
  refine ⟨found, hquery, hlength, fun hall e he => Classical.byContradiction fun hmissing => ?_⟩
  obtain ⟨_, hnodup, _, hrows⟩ := l2 c v o k q found hv ho hb hf hquery
  have hmore : (e :: found.map (·.1)).length ≤ ((index c).expected o v).length :=
    (List.nodup_cons.2 ⟨hmissing, hnodup⟩).length_le_of_subset fun x hx => by
      rcases List.mem_cons.1 hx with rfl | hx
      · exact he
      · obtain ⟨r, hr, rfl⟩ := List.mem_map.1 hx
        exact (hrows r hr).1
  have hlength : found.length = min k ((index c).expected o v).length := hlength
  have hall : ((index c).expected o v).length ≤ k := hall
  simp only [List.length_cons, List.length_map] at hmore
  omega

theorem l5 (c : Choices) : L5 (index c).toEngine := by
  have hcreate := (createDrop c).1
  have hload := (saveLoad c).2
  have hwrite : ∀ v w, (index c).building ((index c).write v w).1 = (index c).building v :=
    fun v w => ((writeKeeps c).2 v w).2.1
  have hfold : ∀ v, (index c).building ((index c).fold v) = (index c).building v :=
    fun v => ((foldSealKeep c v).1 (index c).fold (by simp)).2.2.1
  have hmerge : ∀ v, (index c).building ((index c).merge v) = (index c).building v :=
    fun v => ((mergeKeeps c).1 v).2.1
  refine ⟨fun v g u h hids => (hcreate v g u h).2.1.2 hids, fun v g u h hids => ?_,
    fun b v h => (hload b v h).1, fun b v h hids => ((hload b v h).2 hids).1,
    fun v w h => (hwrite v w).trans h, fun v w h => (replayKeeps c v w).2.1 h, fun v h => (hfold v).trans h,
    fun v h => (hmerge v).trans h, fun v w h => (hwrite v w).trans h, fun v h => (hfold v).trans h, fun v h => (hmerge v).trans h,
    fun v => ((foldSealKeep c v).1 (index c).sealOpen (by simp)).2.2.1, fun v => (buildPublishes c v).1,
    fun v k q ho hb hk => ((queryIsSearch c v k q).2 hk).2.1 ho hb,
    fun v k q ho hk => ((queryIsSearch c v k q).2 hk).1 ho⟩
  exact Bool.eq_false_iff.2 fun hb => (hcreate v g u h).2.1.1 hb hids

theorem l6 (c : Choices) : L6 (index c).toEngine := (saveLoad c).1

theorem l7 (c : Choices) : L7 (index c).toEngine :=
  ⟨fun v g u h => ((createDrop c).1 v g u h).1, fun v w => ((writeKeeps c).2 v w).1,
    fun v w => (replayKeeps c v w).1,
    fun v => ((createDrop c).2.1 v).1, fun v => (buildPublishes c v).2.1,
    fun v => ((foldSealKeep c v).1 (index c).fold (by simp)).2.1, fun v => ((mergeKeeps c).1 v).1,
    fun v => ((foldSealKeep c v).1 (index c).sealOpen (by simp)).2.1⟩

end VectorIndex.Examples
