import FalkorCowBTree.StrLeafWriter

/-!
# The string page, part 4: the rest of `PageTuples`, and the batch merge (`str_leaf.rs`, #3738)

`PageTuples::{skip_docs, docs_below, peek_doc}` and their specs on the reader state of
`StrLeafFormat.lean` (`Rep`), then the abstract `Sink` interface the merge writes to, `carry_below`,
and `merge`: a page's tuples with a sorted batch added or removed, in one pass that copies every
group the batch does not touch as stored bytes.
-/

namespace StrLeaf

/-! ## `PageTuples`: skipping and bounded reads -/

/-- Skip one varint: drop bytes through the first one below `0x80`. -/
def skipVar : List Nat → List Nat
  | [] => []
  | b :: s => if b < 128 then s else skipVar s

def skipN : Nat → List Nat → List Nat
  | 0, s => s
  | n + 1, s => skipN n (skipVar s)

theorem skipVar_put (v : Nat) (s : List Nat) : skipVar (putVarint v ++ s) = s := by
  induction v using Nat.strongRecOn generalizing s with
  | ind v ih =>
    rw [putVarint]
    by_cases hv : v < 128
    · simp [hv, skipVar]
    · simp only [hv, ↓reduceIte, List.cons_append, skipVar]
      have : ¬ (v % 128 + 128 < 128) := by omega
      simp only [this, ↓reduceIte]
      exact ih (v / 128) (by omega) s

theorem skipN_deltaBytes (s : List Nat) : ∀ (ds : List Nat) (b : Nat), skipN ds.length (deltaBytes b ds ++ s) = s
  | [], _ => by simp [skipN, deltaBytes]
  | d :: ds, b => by
    simp only [deltaBytes, List.length_cons, skipN, List.append_assoc, skipVar_put]
    exact skipN_deltaBytes s ds d

namespace PT

/-- `PageTuples::key`. -/
def keyOf (p : PT) : Bytes := p.key

-- RUST graph/src/index/falkordb/data_structures/cow_btree/str_leaf.rs `PageTuples::skip_docs` [PROVEN] PT.skipDocs: skipDocs_rep (StrLeafMerge)
/-- `PageTuples::skip_docs`: the rest of the current group's docs as stored, skipped over. -/
def skipDocs (p : PT) : List Nat × PT :=
  let rest' := skipN p.docsLeft p.rest
  (p.rest.take (p.rest.length - rest'.length), { p with rest := rest', docsLeft := 0 })

/-- The loop of `docs_below`: read docs while `docs_left > 0` and the doc is below `bound`. -/
def docsBelowGo (bound : Option Nat) : Nat → PT → Nat → Nat × PT
  | 0, p, n => (n, p)
  | f + 1, p, n =>
    if p.docsLeft = 0 then (n, p)
    else
      let (dv, rest') := rdV p.rest
      let doc := p.doc + dv
      if (bound.map (fun b => decide (b ≤ doc))).getD false then (n, p)
      else docsBelowGo bound f { p with rest := rest', doc := doc, docsLeft := p.docsLeft - 1 } (n + 1)

-- RUST graph/src/index/falkordb/data_structures/cow_btree/str_leaf.rs `PageTuples::docs_below` [PROVEN] PT.docsBelow: docsBelow_rep (StrLeafMerge)
/-- `PageTuples::docs_below`: the current group's docs below `bound` (all for `none`), as stored:
    how many, their bytes, the last of them (the reader's `doc`), and the reader past them. -/
def docsBelow (bound : Option Nat) (p : PT) : Nat × List Nat × Nat × PT :=
  let (n, p') := docsBelowGo bound p.docsLeft p 0
  (n, p.rest.take (p.rest.length - p'.rest.length), p'.doc, p')

-- RUST graph/src/index/falkordb/data_structures/cow_btree/str_leaf.rs `PageTuples::peek_doc` [PROVEN] PT.peekDoc: peekDoc_rep (StrLeafMerge)
/-- `PageTuples::peek_doc`: the current group's next doc, not read past. -/
def peekDoc (p : PT) : Option Nat := if 0 < p.docsLeft then some (p.doc + (rdV p.rest).1) else none

end PT

/-- Whether a doc is below the bound. -/
def below (bound : Option Nat) (d : Nat) : Bool := (bound.map (fun b => decide (d < b))).getD true

theorem skipDocs_rep {p : PT} {base : Nat} {ds : List Nat} {e : Enc} {gs : List Group}
    (h : Rep p base ds e gs) :
    (p.skipDocs).1 = deltaBytes base ds ∧ Rep (p.skipDocs).2 base [] e gs := by
  obtain ⟨h1, h2, h3, h4, h5⟩ := h
  have hs : skipN p.docsLeft p.rest = stream e gs := by rw [h5, h2]; exact skipN_deltaBytes _ ds base
  simp only [PT.skipDocs, hs]
  refine ⟨?_, h1, by simp, h3, h4, by simp [deltaBytes]⟩
  rw [h5]
  have : (deltaBytes base ds ++ stream e gs).length - (stream e gs).length = (deltaBytes base ds).length := by
    simp
  rw [this]; exact List.take_left' rfl

theorem peekDoc_rep {p : PT} {base : Nat} {ds : List Nat} {e : Enc} {gs : List Group}
    (h : Rep p base ds e gs) (hi : Inc base ds) : p.peekDoc = ds.head? := by
  obtain ⟨h1, h2, h3, h4, h5⟩ := h
  cases ds with
  | nil => simp [PT.peekDoc, h2]
  | cons d ds =>
    have hbd := hi.1 d (by simp)
    have hs : p.rest = putVarint (d - base) ++ (deltaBytes d ds ++ stream e gs) := by rw [h5]; simp [deltaBytes]
    simp only [PT.peekDoc, h2, List.length_cons, Nat.succ_pos, ↓reduceIte, hs, rdV_put, h1]
    simp; omega

theorem docsBelowGo_rep (bound : Option Nat) : ∀ (f : Nat) (p : PT) (base : Nat) (ds : List Nat) (e : Enc)
    (gs : List Group) (n : Nat), Inc base ds → Rep p base ds e gs → ds.length ≤ f →
    (PT.docsBelowGo bound f p n).1 = n + (ds.takeWhile (below bound)).length ∧
    Rep (PT.docsBelowGo bound f p n).2 ((ds.takeWhile (below bound)).getLastD base)
      (ds.dropWhile (below bound)) e gs := by
  intro f
  induction f with
  | zero =>
    intro p base ds e gs n hi hr hf
    have : ds = [] := List.eq_nil_of_length_eq_zero (by omega)
    subst this
    simpa [PT.docsBelowGo] using hr
  | succ f ih =>
    intro p base ds e gs n hi hr hf
    cases ds with
    | nil =>
      have hz : p.docsLeft = 0 := by simpa using hr.2.1
      simpa [PT.docsBelowGo, hz] using hr
    | cons d ds =>
      obtain ⟨h1, h2, h3, h4, h5⟩ := hr
      have hbd := hi.1 d (by simp)
      have hnz : p.docsLeft ≠ 0 := by simp [h2]
      have hs : p.rest = putVarint (d - base) ++ (deltaBytes d ds ++ stream e gs) := by rw [h5]; simp [deltaBytes]
      have hdoc : p.doc + (d - base) = d := by omega
      simp only [PT.docsBelowGo, hnz, ↓reduceIte, hs, rdV_put, hdoc]
      by_cases hb : below bound d = true
      · have hnb : (bound.map (fun b => decide (b ≤ d))).getD false = false := by
          cases bound with
          | none => rfl
          | some b => simpa [below] using hb
        simp only [hnb, Bool.false_eq_true, ↓reduceIte]
        have hi' : Inc d ds := ⟨fun x hx => (List.pairwise_cons.1 hi.2).1 x hx, (List.pairwise_cons.1 hi.2).2⟩
        have := ih { p with rest := deltaBytes d ds ++ stream e gs, doc := d, docsLeft := p.docsLeft - 1 } d ds e gs (n + 1) hi'
          ⟨rfl, by simp [h2], h3, h4, rfl⟩ (by simp at hf; omega)
        simp only [List.takeWhile_cons, hb, ↓reduceIte, List.dropWhile_cons, List.length_cons,
          List.getLastD_cons]
        constructor
        · rw [this.1]; omega
        · exact this.2
      · have hnb : (bound.map (fun b => decide (b ≤ d))).getD false = true := by
          cases bound with
          | none => simp [below] at hb
          | some b => simp [below] at hb ⊢; omega
        simp only [hnb, ↓reduceIte]
        simp only [List.takeWhile_cons, hb, Bool.false_eq_true, ↓reduceIte, List.dropWhile_cons,
          List.length_nil, List.getLastD_nil, Nat.add_zero]
        refine ⟨?_, ?_⟩ <;> simp [Rep, h1, h2, h3, h4, h5]

/-- **`docs_below` reads the docs below the bound, as stored**: how many, their stored bytes, the last
    of them, and leaves the reader at the first doc not below the bound, in step with the stream. -/
theorem docsBelow_rep {p : PT} {base : Nat} {ds : List Nat} {e : Enc} {gs : List Group}
    (bound : Option Nat) (hi : Inc base ds) (h : Rep p base ds e gs) :
    let r := p.docsBelow bound
    r.1 = (ds.takeWhile (below bound)).length ∧
    r.2.1 = deltaBytes base (ds.takeWhile (below bound)) ∧
    r.2.2.1 = (ds.takeWhile (below bound)).getLastD base ∧
    Rep r.2.2.2 ((ds.takeWhile (below bound)).getLastD base) (ds.dropWhile (below bound)) e gs := by
  have hr := docsBelowGo_rep bound p.docsLeft p base ds e gs 0 hi h (by simp [h.2.1])
  simp only [PT.docsBelow]
  obtain ⟨hn, hrep⟩ := hr
  refine ⟨by simpa using hn, ?_, hrep.1, hrep⟩
  have hs := h.2.2.2.2
  have hs' := hrep.2.2.2.2
  rw [hs]
  rw [hs']
  have hsplit : deltaBytes base ds = deltaBytes base (ds.takeWhile (below bound)) ++
      deltaBytes ((ds.takeWhile (below bound)).getLastD base) (ds.dropWhile (below bound)) := by
    have := deltaBytes_append base (ds.takeWhile (below bound)) (ds.dropWhile (below bound))
    rwa [List.takeWhile_append_dropWhile] at this
  rw [hsplit, List.append_assoc]
  have : (deltaBytes base (ds.takeWhile (below bound)) ++
        (deltaBytes ((ds.takeWhile (below bound)).getLastD base) (ds.dropWhile (below bound)) ++ stream e gs)).length -
      (deltaBytes ((ds.takeWhile (below bound)).getLastD base) (ds.dropWhile (below bound)) ++ stream e gs).length
      = (deltaBytes base (ds.takeWhile (below bound))).length := by simp
  rw [this]; exact List.take_left' rfl

/-! ## The `Sink` interface -/

/-- Where the tuples of a merge go (`trait Sink`): its four methods as functions on a state `S`. -/
structure Sink (S : Type) where
  tuple : S → Bytes → Nat → S
  group : S → Bytes → Nat → List Nat → S
  open_ : S → Bytes → Nat → List Nat → Nat → S
  extend : S → Bytes → Nat → List Nat → Nat → S

/-- A tuple sorts before `(k, d)`, or has the same string and a doc no later (`TupLt` up to equality). -/
def LeK (t : Tup) (k : Bytes) (d : Nat) : Prop := lexLt t.1 k = true ∨ (t.1 = k ∧ t.2 ≤ d)

theorem LeK_of_lt {t : Tup} {k : Bytes} {d : Nat} (h : TupLt t (k, d)) : LeK t k d := by
  rcases h with h | ⟨h, h'⟩
  · exact Or.inl h
  · exact Or.inr ⟨h, Nat.le_of_lt h'⟩

/-- What a `Sink` promises. `rel s em`: the state holds exactly the tuples `em`; `opn s em k d`: and
    the group of `k` is open, its last doc `d`, so the next `extend` continues it. `tuple` appends
    one tuple that sorts after everything written; `group`/`open_` a group's docs as stored from `0`;
    `extend` more docs for the open group, deltas counted from its last doc. -/
structure SinkLaws {S : Type} (O : Sink S) (rel : S → List Tup → Prop)
    (opn : S → List Tup → Bytes → Nat → Prop) : Prop where
  opn_rel : ∀ s em k d, opn s em k d → rel s em
  tuple : ∀ s em k d, rel s em → (∀ t ∈ em, TupLt t (k, d)) →
    opn (O.tuple s k d) (em ++ [(k, d)]) k d
  group : ∀ s em k ds n deltas, rel s em → PW.Stored 0 ds n deltas → (∀ t ∈ em, ∀ d ∈ ds, LeK t k d) →
    rel (O.group s k n deltas) (em ++ ds.map (fun d => (k, d)))
  open_ : ∀ s em k ds n deltas, rel s em → PW.Stored 0 ds n deltas → (∀ t ∈ em, ∀ d ∈ ds, LeK t k d) →
    opn (O.open_ s k n deltas (lastD ds)) (em ++ ds.map (fun d => (k, d))) k (lastD ds)
  extend : ∀ s em k b ds n deltas, opn s em k b → PW.Stored b ds n deltas →
    (∀ t ∈ em, ∀ d ∈ ds, LeK t k d) →
    opn (O.extend s k n deltas (lastD ds)) (em ++ ds.map (fun d => (k, d))) k (lastD ds)

/-- `SinkLaws` for a sink that also knows when it can take a new string without starting a second group
    of the same string. `rdy s k`: the sink may be handed a tuple of string `k` (everything it holds sorts
    strictly below `k`, or the group of `k` is the open one). `group` / `open_` start a new group, so they
    need every held string strictly below `k`; `tuple` needs `rdy`. -/
structure SinkLawsK {S : Type} (O : Sink S) (rel : S → List Tup → Prop)
    (opn : S → List Tup → Bytes → Nat → Prop) (rdy : S → Bytes → Prop) : Prop where
  opn_rel : ∀ s em k d, opn s em k d → rel s em
  opn_rdy : ∀ s em k d, opn s em k d → rdy s k
  rdy_mono : ∀ s k k', rdy s k → lexLt k k' = true → rdy s k'
  rdy_lt : ∀ s em k, rel s em → (∀ t ∈ em, lexLt t.1 k = true) → rdy s k
  tuple : ∀ s em k d, rel s em → rdy s k → (∀ t ∈ em, TupLt t (k, d)) →
    opn (O.tuple s k d) (em ++ [(k, d)]) k d
  group : ∀ s em k ds n deltas, rel s em → (∀ t ∈ em, lexLt t.1 k = true) → PW.Stored 0 ds n deltas →
    (∀ t ∈ em, ∀ d ∈ ds, LeK t k d) → rel (O.group s k n deltas) (em ++ ds.map (fun d => (k, d)))
  open_ : ∀ s em k ds n deltas, rel s em → (∀ t ∈ em, lexLt t.1 k = true) → PW.Stored 0 ds n deltas →
    (∀ t ∈ em, ∀ d ∈ ds, LeK t k d) →
    opn (O.open_ s k n deltas (lastD ds)) (em ++ ds.map (fun d => (k, d))) k (lastD ds)
  extend : ∀ s em k b ds n deltas, opn s em k b → PW.Stored b ds n deltas →
    (∀ t ∈ em, ∀ d ∈ ds, LeK t k d) →
    opn (O.extend s k n deltas (lastD ds)) (em ++ ds.map (fun d => (k, d))) k (lastD ds)

/-- The old laws give the new ones with the trivial readiness. -/
theorem SinkLaws.toK {S : Type} {O : Sink S} {rel opn} (h : SinkLaws O rel opn) :
    SinkLawsK O rel opn (fun _ _ => True) where
  opn_rel := h.opn_rel
  opn_rdy := fun _ _ _ _ _ => trivial
  rdy_mono := fun _ _ _ _ _ => trivial
  rdy_lt := fun _ _ _ _ _ => trivial
  tuple := fun s em k d hr _ hl => h.tuple s em k d hr hl
  group := fun s em k ds n deltas hr _ hs hl => h.group s em k ds n deltas hr hs hl
  open_ := fun s em k ds n deltas hr _ hs hl => h.open_ s em k ds n deltas hr hs hl
  extend := h.extend

/-- The `PageWriter` sink. -/
def pwSink : Sink PW := ⟨PW.tuple, PW.group, PW.open_, PW.extend⟩

def pwRel (w : PW) (em : List Tup) : Prop := ∃ gs, PW.Act w gs ∧ GOK gs ∧ flat gs = em

def pwOpn (w : PW) (em : List Tup) (k : Bytes) (d : Nat) : Prop :=
  ∃ gs0 g, PW.Opened w gs0 g ∧ GOK (gs0 ++ [g]) ∧ flat (gs0 ++ [g]) = em ∧ g.key = k ∧ lastD g.docs = d

theorem pw_cont_le {w : PW} {gs : List Group} (h : PW.Act w gs) (k : Bytes) (d : Nat)
    (hlt : ∀ t ∈ flat gs, TupLt t (k, d)) : w.continues k = true → w.lastDoc ≤ d := by
  intro hc
  simp only [PW.continues, decide_eq_true_eq] at hc
  rcases h with h | ⟨gs0, g, rfl, h⟩
  · exact absurd h.1 (by omega)
  · obtain ⟨h0, h1, h2, h3, h4, h5, h6, h7, h8⟩ := h
    have hm : (g.key, lastD g.docs) ∈ flat (gs0 ++ [g]) := by
      rw [flat_append]
      apply List.mem_append_right
      simp only [flat, List.flatMap_cons, List.flatMap_nil, List.append_nil, List.mem_map]
      exact ⟨lastD g.docs, lastD_mem h0, rfl⟩
    have := hlt _ hm
    rw [h3]
    rcases this with h | ⟨h, h'⟩
    · have : g.key = k := by rw [← h4]; exact hc.2.symm
      rw [this] at h; simp [lexLt_irrefl] at h
    · exact Nat.le_of_lt h'

theorem pwSink_laws : SinkLaws pwSink pwRel pwOpn where
  opn_rel := by
    intro w em k d ⟨gs0, g, ho, hg, hf, _, _⟩
    exact ⟨gs0 ++ [g], Or.inr ⟨gs0, g, rfl, ho⟩, hg, hf⟩
  tuple := by
    intro w em k d ⟨gs, ha, hg, hf⟩ hlt
    subst hf
    obtain ⟨gs0, g, ho, hg', hf', hk, hl⟩ := PW.tuple_opn ha hg k d (pw_cont_le ha k d hlt)
    exact ⟨gs0, g, ho, hg', hf', hk, hl⟩
  group := by
    intro w em k ds n deltas ⟨gs, ha, hg, hf⟩ hs _
    subst hf
    obtain ⟨h1, h2, h3⟩ := PW.group_act ha hg k ds n deltas hs
    exact ⟨_, h1, h3, h2⟩
  open_ := by
    intro w em k ds n deltas ⟨gs, ha, hg, hf⟩ hs _
    subst hf
    refine ⟨gs, ⟨k, ds⟩, PW.open_opened ha k ds n deltas hs, ?_, by simp [flat_append, flat], rfl, rfl⟩
    intro x hx
    simp only [List.mem_append, List.mem_singleton] at hx
    rcases hx with hx | rfl
    · exact hg x hx
    · exact ⟨hs.1, hs.2.1.2⟩
  extend := by
    intro w em k b ds n deltas ⟨gs0, g, ho, hg, hf, hk, hl⟩ hs _
    subst hf; subst hk
    have := PW.extend_act ho hg ds n deltas (by rw [hl]; exact hs)
    refine ⟨gs0, ⟨g.key, g.docs ++ ds⟩, this.1, this.2, ?_, rfl, ?_⟩
    · simp [flat_append, flat]
    · exact PW.lastD_append _ _ hs.1

/-! ## `carry_below` and `merge` -/

/-- Where a merge stands in a touched group (`Carry`). -/
inductive Carry where
  | fresh | inStep | shifted
deriving DecidableEq

section Model

variable {S : Type} (O : Sink S)

/-- The second half of `PageTuples::carry_below`: copy the group's docs below `bound` as stored. -/
def carryTail (p : PT) (bound : Option Nat) (st : Carry) (s : S) : Carry × PT × S :=
  match p.docsBelow bound with
  | (n, deltas, last, p') =>
    if n = 0 then (st, p', s)
    else match st with
      | .fresh => (.inStep, p', O.open_ s p'.key n deltas last)
      | _ => (.inStep, p', O.extend s p'.key n deltas last)

-- RUST graph/src/index/falkordb/data_structures/cow_btree/str_leaf.rs `PageTuples::carry_below` [PROVEN] carryBelow: carryBelow_spec, carryTail_spec (StrLeafMerge)
/-- `PageTuples::carry_below`: write the current group's docs below `bound` to the sink, copying their
    stored bytes where `state` allows, and say where that leaves the merge. -/
def carryBelow (p : PT) (bound : Option Nat) (st : Carry) (s : S) : Carry × PT × S :=
  match st with
  | .shifted =>
    match p.peekDoc with
    | some d =>
      if below bound d then
        let p1 := (p.groupDoc).2
        carryTail O p1 bound .inStep (O.tuple s p1.key d)
      else (.shifted, p, s)
    | none => (.shifted, p, s)
  | st => carryTail O p bound st s

end Model

-- RUST graph/src/index/falkordb/data_structures/cow_btree/str_leaf.rs `next_op` [PROVEN] nextOp: nextOp_cons, dd_split (StrLeafMerge)
/-- `next_op`: the next batch tuple, past any repeats of it. -/
def nextOp : List Tup → Option (Tup × List Tup)
  | [] => none
  | o :: r => some (o, r.dropWhile (fun x => decide (x = o)))

section Model2

variable {S : Type} (O : Sink S) (add : Bool)

/-- The first loop of `merge`: batch tuples whose string sorts before the group's. -/
def lessOps (key : Bytes) : Nat → List Tup → Bool → S → List Tup × Bool × S
  | 0, ops, ch, s => (ops, ch, s)
  | f + 1, ops, ch, s =>
    match ops with
    | [] => ([], ch, s)
    | (k, _) :: _ =>
      if lexLt k key then
        match nextOp ops with
        | none => (ops, ch, s)
        | some ((k', d), ops') =>
          if add then lessOps key f ops' true (O.tuple s k' d) else lessOps key f ops' ch s
      else (ops, ch, s)

/-- The inner loop of `merge` on a group the batch touches. -/
def touched : Nat → PT → List Tup → Carry → Bool → S → PT × List Tup × Bool × S
  | 0, p, ops, _, ch, s => (p, ops, ch, s)
  | f + 1, p, ops, st, ch, s =>
    let bound : Option Nat :=
      match ops with
      | (k, d) :: _ => if k = p.key then some d else none
      | [] => none
    match carryBelow O p bound st s with
    | (st1, p1, s1) =>
      match bound with
      | none => (p1, ops, ch, s1)
      | some doc =>
        let ops1 := (nextOp ops).elim [] Prod.snd
        let present := p1.peekDoc = some doc
        let p2 := if present then (p1.groupDoc).2 else p1
        if add then
          touched f p2 ops1 (if present then .inStep else .shifted) (ch || !present) (O.tuple s1 p2.key doc)
        else if present then touched f p2 ops1 .shifted true s1
        else touched f p2 ops1 st1 ch s1

/-- The outer loop of `merge`: one pass per group of the page. Returns the batch not yet reached. -/
def mergeGroups : Nat → PT → List Tup → Bool → S → List Tup × Bool × S
  | 0, _, ops, ch, s => (ops, ch, s)
  | f + 1, p, ops, ch, s =>
    match p.nextGroup with
    | (none, _) => (ops, ch, s)
    | (some docs, p1) =>
      match lessOps O add p1.key (ops.length + 1) ops ch s with
      | (ops1, ch1, s1) =>
        let touchedGroup : Bool :=
          match ops1 with
          | (k, _) :: _ => decide (k = p1.key)
          | [] => false
        if touchedGroup then
          match touched O add (ops1.length + 1) p1 ops1 .fresh ch1 s1 with
          | (p2, ops2, ch2, s2) => mergeGroups f p2 ops2 ch2 s2
        else
          match p1.skipDocs with
          | (deltas, p2) => mergeGroups f p2 ops1 ch1 (O.group s1 p1.key docs deltas)

/-- The last loop of `merge`: batch tuples past the last group. -/
def tailOps : Nat → List Tup → Bool → S → Bool × S
  | 0, _, ch, s => (ch, s)
  | f + 1, ops, ch, s =>
    match nextOp ops with
    | none => (ch, s)
    | some ((k, d), ops') => if add then tailOps f ops' true (O.tuple s k d) else tailOps f ops' ch s

/-- **`merge`** (`str_leaf.rs`): the page's tuples with the sorted `batch` added (`add`) or removed,
    in order, into the sink `s`; whether the batch changed anything. -/
def merge (blob : List Nat) (batch : List Tup) (s : S) : Bool × S :=
  let p := PT.new blob
  match mergeGroups O add p.groupsLeft p batch false s with
  | (ops, ch, s1) => tailOps O add (ops.length + 1) ops ch s1

end Model2

/-! ## What a merge computes -/

theorem TupLt_total {a b : Tup} (h : a ≠ b) : TupLt a b ∨ TupLt b a := by
  obtain ⟨k, d⟩ := a
  obtain ⟨k', d'⟩ := b
  by_cases hk : k = k'
  · subst hk
    have : d ≠ d' := fun e => h (by rw [e])
    rcases Nat.lt_or_gt_of_ne this with h | h
    · exact Or.inl (Or.inr ⟨rfl, h⟩)
    · exact Or.inr (Or.inr ⟨rfl, h⟩)
  · rcases lexLt_total k k' hk with h | h
    · exact Or.inl (Or.inl h)
    · exact Or.inr (Or.inl h)

/-- `a ≤ b` in the tuple order. -/
def TupLe (a b : Tup) : Prop := a = b ∨ TupLt a b

/-- A batch: sorted, repeats allowed. -/
def SB (l : List Tup) : Prop := l.Pairwise TupLe

/-- `R` is the sorted result of adding `B` to `P` (`add`) or removing it: strictly sorted, with exactly
    the members of the set union / difference. -/
def IsMerge (add : Bool) (P B R : List Tup) : Prop :=
  SS R ∧ ∀ x, x ∈ R ↔ (if add then (x ∈ P ∨ x ∈ B) else (x ∈ P ∧ x ∉ B))

/-- Whether the batch changes the page: an added tuple not there, or a removed one that is. -/
def Changed (add : Bool) (P B : List Tup) : Prop :=
  if add then ∃ e ∈ B, e ∉ P else ∃ e ∈ B, e ∈ P

/-- Everything of `A` sorts before everything of `C`. -/
def Sep (A C : List Tup) : Prop := ∀ x ∈ A, ∀ y ∈ C, TupLt x y

theorem ss_ext : ∀ {a b : List Tup}, SS a → SS b → (∀ x, x ∈ a ↔ x ∈ b) → a = b
  | [], [], _, _, _ => rfl
  | [], y :: ys, _, _, h => by have := (h y).2 (by simp); simp at this
  | x :: xs, [], _, _, h => by have := (h x).1 (by simp); simp at this
  | x :: xs, y :: ys, ha, hb, h => by
    have ha' := List.pairwise_cons.1 ha
    have hb' := List.pairwise_cons.1 hb
    have hxy : x = y := by
      by_cases hne : x = y
      · exact hne
      rcases TupLt_total hne with hlt | hlt
      · have : x ∈ y :: ys := (h x).1 (by simp)
        rcases List.mem_cons.1 this with e | hm
        · exact absurd e hne
        · exact absurd (TupLt_trans hlt (hb'.1 x hm)) (TupLt_irrefl _)
      · have : y ∈ x :: xs := (h y).2 (by simp)
        rcases List.mem_cons.1 this with e | hm
        · exact absurd e.symm hne
        · exact absurd (TupLt_trans hlt (ha'.1 y hm)) (TupLt_irrefl _)
    subst hxy
    have : xs = ys := by
      apply ss_ext ha'.2 hb'.2
      intro z
      constructor
      · intro hz
        have := (h z).1 (List.mem_cons_of_mem _ hz)
        rcases List.mem_cons.1 this with e | hm
        · subst e; exact absurd (ha'.1 _ hz) (TupLt_irrefl _)
        · exact hm
      · intro hz
        have := (h z).2 (List.mem_cons_of_mem _ hz)
        rcases List.mem_cons.1 this with e | hm
        · subst e; exact absurd (hb'.1 _ hz) (TupLt_irrefl _)
        · exact hm
    rw [this]

theorem isMerge_unique {add : Bool} {P B R R' : List Tup} (h : IsMerge add P B R) (h' : IsMerge add P B R') :
    R = R' := ss_ext h.1 h'.1 (fun x => (h.2 x).trans (h'.2 x).symm)

theorem isMerge_nil (add : Bool) : IsMerge add [] [] [] := by
  refine ⟨List.Pairwise.nil, fun x => ?_⟩
  cases add <;> simp

theorem isMerge_comb {add : Bool} {P1 B1 R1 P2 B2 R2 : List Tup} (h1 : IsMerge add P1 B1 R1)
    (h2 : IsMerge add P2 B2 R2) (hsep : Sep (P1 ++ B1 ++ R1) (P2 ++ B2 ++ R2)) :
    IsMerge add (P1 ++ P2) (B1 ++ B2) (R1 ++ R2) := by
  refine ⟨?_, fun x => ?_⟩
  · refine List.pairwise_append.2 ⟨h1.1, h2.1, fun a ha b hb => hsep a ?_ b ?_⟩
    · simp [ha]
    · simp [hb]
  · simp only [List.mem_append]
    cases add
    · simp only [Bool.false_eq_true, ↓reduceIte] at *
      rw [h1.2 x, h2.2 x]
      constructor
      · rintro (⟨a, b⟩ | ⟨a, b⟩)
        · refine ⟨Or.inl a, ?_⟩
          rintro (hb | hb)
          · exact b hb
          · exact TupLt_irrefl _ (hsep x (by simp [a]) x (by simp [hb]))
        · refine ⟨Or.inr a, ?_⟩
          rintro (hb | hb)
          · exact TupLt_irrefl _ (hsep x (by simp [hb]) x (by simp [a]))
          · exact b hb
      · rintro ⟨(a | a), hb⟩
        · exact Or.inl ⟨a, fun h => hb (Or.inl h)⟩
        · exact Or.inr ⟨a, fun h => hb (Or.inr h)⟩
    · simp only [↓reduceIte] at *
      rw [h1.2 x, h2.2 x]
      grind

theorem changed_nil_iff (add : Bool) (L : List Tup) : Changed add [] L ↔ (add = true ∧ L ≠ []) := by
  cases add
  · simp [Changed]
  · simp only [Changed, ↓reduceIte, List.not_mem_nil, not_false_eq_true, and_true, true_and]
    constructor
    · rintro ⟨e, he⟩; intro h; subst h; simp at he
    · intro h; cases L with | nil => exact absurd rfl h | cons e es => exact ⟨e, by simp⟩

/-! ## `tail_ops` and `lessOps` -/

theorem TupLe_lt_trans {a b c : Tup} (h1 : TupLe a b) (h2 : TupLt b c) : TupLt a c := by
  rcases h1 with rfl | h1
  · exact h2
  · exact TupLt_trans h1 h2

theorem TupLt_le_trans {a b c : Tup} (h1 : TupLt a b) (h2 : TupLe b c) : TupLt a c := by
  rcases h2 with rfl | h2
  · exact h1
  · exact TupLt_trans h1 h2

theorem SB_cons {a : Tup} {l : List Tup} : SB (a :: l) ↔ (∀ b ∈ l, TupLe a b) ∧ SB l := List.pairwise_cons

theorem SB_sublist {l l' : List Tup} (h : l.Sublist l') (hs : SB l') : SB l := List.Pairwise.sublist h hs

/-- `next_op` skips the repeats of the batch tuple it returns, and what is left sorts after it. -/
theorem dd_props {o : Tup} {r : List Tup} (h : SB (o :: r)) :
    (∀ x ∈ r.dropWhile (fun y => decide (y = o)), TupLt o x) ∧
    (∀ x, x ∈ o :: r ↔ x = o ∨ x ∈ r.dropWhile (fun y => decide (y = o))) ∧
    SB (r.dropWhile (fun y => decide (y = o))) := by
  induction r with
  | nil => simp [SB]
  | cons b r' ih =>
    have hb := SB_cons.1 h
    by_cases hbo : b = o
    · subst hbo
      have h' : SB (b :: r') := SB_sublist (by simp) h
      have := ih h'
      simp only [List.dropWhile_cons, decide_true, ↓reduceIte]
      refine ⟨this.1, fun x => ?_, this.2.2⟩
      have := this.2.1 x
      simp only [List.mem_cons] at this ⊢
      grind
    · have hne : (decide (b = o)) = false := by simpa using hbo
      simp only [List.dropWhile_cons, hne, Bool.false_eq_true, ↓reduceIte]
      have hlt : TupLt o b := by
        rcases hb.1 b (by simp) with e | e
        · exact absurd e.symm hbo
        · exact e
      refine ⟨fun x hx => ?_, fun x => ?_, SB_sublist (l := b :: r') (l' := o :: b :: r') (by simp) h⟩
      · rcases List.mem_cons.1 hx with rfl | hx
        · exact hlt
        · have : TupLe b x := (SB_cons.1 (SB_cons.1 h).2).1 x hx
          exact TupLt_le_trans hlt this
      · simp only [List.mem_cons]

theorem nextOp_cons (o : Tup) (r : List Tup) : nextOp (o :: r) = some (o, r.dropWhile (fun x => decide (x = o))) := rfl

theorem dropWhile_length_le {p : Tup → Bool} (l : List Tup) : (l.dropWhile p).length ≤ l.length :=
  (List.dropWhile_sublist p).length_le

/-- After a tuple `(k, d)` the sink is ready for every string of a batch that sorts after it. -/
theorem rdy_next {S : Type} {O : Sink S} {rel opn rdy} (hL : SinkLawsK O rel opn rdy) {s : S} {em : List Tup}
    {k : Bytes} {d : Nat} (hop : opn s em k d) {ops : List Tup} (h : ∀ x ∈ ops, TupLt (k, d) x) :
    ∀ x ∈ ops, rdy s x.1 := by
  intro x hx
  rcases h x hx with h1 | ⟨h1, _⟩
  · exact hL.rdy_mono _ _ _ (hL.opn_rdy _ _ _ _ hop) h1
  · simp only at h1; rw [← h1]; exact hL.opn_rdy _ _ _ _ hop

theorem tailOps_false {S : Type} (O : Sink S) : ∀ (f : Nat) (ops : List Tup) (ch : Bool) (s : S),
    tailOps O false f ops ch s = (ch, s) := by
  intro f
  induction f with
  | zero => intro ops ch s; rfl
  | succ f ih =>
    intro ops ch s
    cases ops with
    | nil => rfl
    | cons o r => simp [tailOps, nextOp_cons, ih]

/-- **`tail_ops`**: the batch past the last group, tuple by tuple (nothing for a removal). -/
theorem tailOps_spec {S : Type} {O : Sink S} {rel opn rdy} (hL : SinkLawsK O rel opn rdy) (add : Bool) :
    ∀ (f : Nat) (ops : List Tup), ops.length ≤ f → SB ops → ∀ (ch : Bool) (s : S) (em : List Tup),
    rel s em → (∀ x ∈ ops, rdy s x.1) → (∀ t ∈ em, ∀ x ∈ ops, TupLt t x) →
    ∃ R, IsMerge add [] ops R ∧ rel (tailOps O add f ops ch s).2 (em ++ R) ∧
      ((tailOps O add f ops ch s).1 = true ↔ (ch = true ∨ Changed add [] ops)) := by
  cases add with
  | false =>
    intro f ops _ _ ch s em hr _ _
    refine ⟨[], ⟨List.Pairwise.nil, fun x => by simp⟩, ?_, ?_⟩
    · simpa [tailOps_false] using hr
    · simp [tailOps_false, Changed]
  | true =>
    intro f
    induction f with
    | zero =>
      intro ops hl _ ch s em hr _ _
      have : ops = [] := List.eq_nil_of_length_eq_zero (by omega)
      subst this
      refine ⟨[], isMerge_nil true, ?_, ?_⟩
      · simpa [tailOps] using hr
      · simp [tailOps, changed_nil_iff]
    | succ f ih =>
      intro ops hl hsb ch s em hr hrd hfr
      cases ops with
      | nil =>
        refine ⟨[], isMerge_nil true, ?_, ?_⟩
        · simpa [tailOps, nextOp] using hr
        · simp [tailOps, nextOp, changed_nil_iff]
      | cons o r =>
        obtain ⟨hd1, hd2, hd3⟩ := dd_props hsb
        have hlen : (r.dropWhile (fun x => decide (x = o))).length ≤ f := by
          have := dropWhile_length_le (p := fun x => decide (x = o)) r
          simp at hl; omega
        have hop := hL.tuple s em o.1 o.2 hr (hrd o (by simp)) (fun t ht => hfr t ht o (by simp))
        have hrel1 := hL.opn_rel _ _ _ _ hop
        obtain ⟨R, hR, hrel, hch⟩ := ih _ hlen hd3 true (O.tuple s o.1 o.2) (em ++ [(o.1, o.2)]) hrel1
          (rdy_next hL hop (fun x hx => hd1 x hx))
          (by
            intro t ht x hx
            rcases List.mem_append.1 ht with ht | ht
            · exact hfr t ht x (List.mem_cons.2 (Or.inr ((List.dropWhile_sublist _).subset hx)))
            · simp at ht; subst ht; exact hd1 x hx)
        simp only [tailOps, nextOp_cons, ↓reduceIte]
        refine ⟨o :: R, ⟨?_, fun x => ?_⟩, ?_, ?_⟩
        · refine List.pairwise_cons.2 ⟨fun y hy => ?_, hR.1⟩
          have := (hR.2 y).1 hy
          simp only [↓reduceIte, List.not_mem_nil, false_or] at this
          exact hd1 y this
        · have := hR.2 x
          simp only [↓reduceIte, List.not_mem_nil, false_or] at this ⊢
          rw [List.mem_cons, this, hd2 x]
        · simpa using hrel
        · simp only [hch]; simp [Changed]

theorem isMerge_false_nil {L R : List Tup} (h : IsMerge false [] L R) : R = [] := by
  apply List.eq_nil_iff_forall_not_mem.2
  intro x hx
  have := (h.2 x).1 hx
  simp at this

theorem key_mono {a b : Tup} (h : TupLe a b) {key : Bytes} (ha : lexLt a.1 key = false) :
    lexLt b.1 key = false := by
  cases hb : lexLt b.1 key with
  | false => rfl
  | true =>
    exfalso
    rcases h with rfl | h
    · rw [ha] at hb; exact absurd hb (by decide)
    · rcases h with h | ⟨h, _⟩
      · have := lexLt_trans _ _ _ h hb; rw [ha] at this; exact absurd this (by decide)
      · rw [h] at ha; rw [ha] at hb; exact absurd hb (by decide)

/-- Splitting off the repeats of the head of a batch. -/
theorem dd_split (o : Tup) (r : List Tup) :
    ∃ T, r = T ++ r.dropWhile (fun x => decide (x = o)) ∧ ∀ x ∈ T, x = o := by
  induction r with
  | nil => exact ⟨[], by simp⟩
  | cons b r ih =>
    by_cases hb : b = o
    · subst hb
      obtain ⟨T, hT, hT'⟩ := ih
      refine ⟨b :: T, ?_, ?_⟩
      · simp only [List.dropWhile_cons, decide_true, ↓reduceIte, List.cons_append]
        exact congrArg _ hT
      · intro x hx; rcases List.mem_cons.1 hx with rfl | hx
        · rfl
        · exact hT' x hx
    · refine ⟨[], ?_, by simp⟩
      simp [List.dropWhile_cons, hb]

/-- **The first loop of `merge`**: the batch tuples whose string sorts before the group's string go
    to the sink (additions) or are dropped (removals: they cannot be in the page). -/
theorem lessOps_spec {S : Type} {O : Sink S} {rel opn rdy} (hL : SinkLawsK O rel opn rdy) (add : Bool) (key : Bytes) :
    ∀ (f : Nat) (ops : List Tup), ops.length ≤ f → SB ops → ∀ (ch : Bool) (s : S) (em : List Tup),
    rel s em → (∀ x ∈ ops, rdy s x.1) → (∀ t ∈ em, ∀ x ∈ ops, TupLt t x) →
    ∃ L RL, ops = L ++ (lessOps O add key f ops ch s).1 ∧ (∀ x ∈ L, lexLt x.1 key = true) ∧
      (∀ x ∈ (lessOps O add key f ops ch s).1, lexLt x.1 key = false) ∧ IsMerge add [] L RL ∧
      rel (lessOps O add key f ops ch s).2.2 (em ++ RL) ∧
      ((lessOps O add key f ops ch s).2.1 = true ↔ (ch = true ∨ Changed add [] L)) := by
  intro f
  induction f with
  | zero =>
    intro ops hl _ ch s em hr _ _
    have : ops = [] := List.eq_nil_of_length_eq_zero (by omega)
    subst this
    refine ⟨[], [], by simp [lessOps], by simp, by simp [lessOps], isMerge_nil add, ?_, ?_⟩
    · simpa [lessOps] using hr
    · simp [lessOps, changed_nil_iff]
  | succ f ih =>
    intro ops hl hsb ch s em hr hrd hfr
    cases ops with
    | nil =>
      refine ⟨[], [], by simp [lessOps], by simp, by simp [lessOps], isMerge_nil add, ?_, ?_⟩
      · simpa [lessOps] using hr
      · simp [lessOps, changed_nil_iff]
    | cons o r =>
      obtain ⟨k, d⟩ := o
      by_cases hk : lexLt k key = true
      · obtain ⟨hd1, hd2, hd3⟩ := dd_props hsb
        obtain ⟨T, hT, hT'⟩ := dd_split (k, d) r
        have hlen : (r.dropWhile (fun x => decide (x = (k, d)))).length ≤ f := by
          have := dropWhile_length_le (p := fun x => decide (x = (k, d))) r
          simp only [List.length_cons] at hl
          exact Nat.le_trans this (by omega)
        cases add with
        | false =>
          simp only [lessOps, hk, ↓reduceIte, nextOp_cons, Bool.false_eq_true]
          obtain ⟨L', RL', h1, h2, h3, h4, h5, h6⟩ := ih _ hlen hd3 ch s em hr
            (fun x hx => hrd x (List.mem_cons.2 (Or.inr ((List.dropWhile_sublist _).subset hx))))
            (fun t ht x hx => hfr t ht x (List.mem_cons.2 (Or.inr ((List.dropWhile_sublist _).subset hx))))
          refine ⟨(k, d) :: (T ++ L'), [], ?_, ?_, h3, ⟨List.Pairwise.nil, fun x => by simp⟩, by simpa [isMerge_false_nil h4] using h5, ?_⟩
          · rw [List.cons_append, List.append_assoc, ← h1, ← hT]
          · intro x hx
            rcases List.mem_cons.1 hx with rfl | hx
            · exact hk
            · rcases List.mem_append.1 hx with hx | hx
              · rw [hT' x hx]; exact hk
              · exact h2 x hx
          · simpa [Changed] using h6
        | true =>
          simp only [lessOps, hk, ↓reduceIte, nextOp_cons]
          have hop := hL.tuple s em k d hr (hrd (k, d) (by simp)) (fun t ht => hfr t ht (k, d) (by simp))
          have hrel1 := hL.opn_rel _ _ _ _ hop
          obtain ⟨L', RL', h1, h2, h3, h4, h5, h6⟩ := ih _ hlen hd3 true (O.tuple s k d) (em ++ [(k, d)]) hrel1
            (rdy_next hL hop (fun x hx => hd1 x hx))
            (by
              intro t ht x hx
              rcases List.mem_append.1 ht with ht | ht
              · exact hfr t ht x (List.mem_cons.2 (Or.inr ((List.dropWhile_sublist _).subset hx)))
              · simp at ht; subst ht; exact hd1 x hx)
          refine ⟨(k, d) :: (T ++ L'), (k, d) :: RL', ?_, ?_, h3, ⟨?_, fun x => ?_⟩, ?_, ?_⟩
          · rw [List.cons_append, List.append_assoc, ← h1, ← hT]
          · intro x hx
            rcases List.mem_cons.1 hx with rfl | hx
            · exact hk
            · rcases List.mem_append.1 hx with hx | hx
              · rw [hT' x hx]; exact hk
              · exact h2 x hx
          · refine List.pairwise_cons.2 ⟨fun y hy => ?_, h4.1⟩
            have := (h4.2 y).1 hy
            simp only [↓reduceIte, List.not_mem_nil, false_or] at this
            have hy' : y ∈ r.dropWhile (fun x => decide (x = (k, d))) := by
              rw [h1]; exact List.mem_append_left _ this
            exact hd1 y hy'
          · have := h4.2 x
            simp only [↓reduceIte, List.not_mem_nil, false_or] at this ⊢
            rw [List.mem_cons, this]
            constructor
            · rintro (rfl | hx)
              · exact List.mem_cons_self
              · exact List.mem_cons_of_mem _ (List.mem_append_right _ hx)
            · intro hx
              rcases List.mem_cons.1 hx with rfl | hx
              · exact Or.inl rfl
              · rcases List.mem_append.1 hx with hx | hx
                · exact Or.inl (hT' x hx)
                · exact Or.inr hx
          · simpa using h5
          · simp only [h6]; simp [Changed]
      · have hk' : lexLt k key = false := by simpa using hk
        simp only [lessOps, hk', Bool.false_eq_true, ↓reduceIte]
        refine ⟨[], [], by simp, by simp, ?_, isMerge_nil add, by simpa using hr, ?_⟩
        · intro x hx
          rcases List.mem_cons.1 hx with rfl | hx
          · exact hk'
          · exact key_mono ((SB_cons.1 hsb).1 x hx) hk'
        · simp [changed_nil_iff]

/-! ## `carry_below` -/

/-- Docs of a group as tuples. -/
def gt (k : Bytes) (ds : List Nat) : List Tup := ds.map (fun d => (k, d))

/-- The sink side of a touched group's loop invariant: `Fresh` (nothing of the group written, the reader
    at its start), `InStep` (the group open in the sink, its last doc the reader's), `Shifted`
    (the sink holds the tuples, the group's next doc must be re-encoded). -/
def SOK {S : Type} (rel : S → List Tup → Prop) (opn : S → List Tup → Bytes → Nat → Prop)
    (rdy : S → Bytes → Prop) :
    Carry → S → List Tup → Bytes → Nat → Prop
  | .fresh, s, em, k, doc => rel s em ∧ doc = 0 ∧ ∀ t ∈ em, lexLt t.1 k = true
  | .inStep, s, em, k, doc => opn s em k doc
  | .shifted, s, em, k, _ => rel s em ∧ rdy s k

theorem SOK_rel {S : Type} {rel : S → List Tup → Prop} {opn : S → List Tup → Bytes → Nat → Prop}
    {rdy : S → Bytes → Prop}
    (hopn : ∀ s em k d, opn s em k d → rel s em) {st : Carry} {s : S} {em : List Tup} {k : Bytes} {doc : Nat}
    (h : SOK rel opn rdy st s em k doc) : rel s em := by
  cases st
  · exact h.1
  · exact hopn _ _ _ _ h
  · exact h.1

theorem SOK_rdy {S : Type} {O : Sink S} {rel opn rdy} (hL : SinkLawsK O rel opn rdy) {st : Carry} {s : S}
    {em : List Tup} {k : Bytes} {doc : Nat} (h : SOK rel opn rdy st s em k doc) : rdy s k := by
  cases st
  · exact hL.rdy_lt _ _ _ h.1 h.2.2
  · exact hL.opn_rdy _ _ _ _ h
  · exact h.2

theorem takeWhile_cons_of {p : Nat → Bool} {d : Nat} (ds : List Nat) (h : p d = true) :
    (d :: ds).takeWhile p = d :: ds.takeWhile p := by simp [List.takeWhile_cons, h]

/-- What `carry_below` / its tail promise (see `carryBelow_spec`). -/
def CarryPost {S : Type} (opn : S → List Tup → Bytes → Nat → Prop) (k : Bytes) (bound : Option Nat)
    (st : Carry) (base : Nat) (ds : List Nat) (e : Enc) (gs : List Group) (s : S) (em : List Tup)
    (res : Carry × PT × S) : Prop :=
  ∃ base1, Rep res.2.1 base1 (ds.dropWhile (below bound)) e gs ∧
    (match ds.takeWhile (below bound) with
     | [] => res.1 = st ∧ res.2.2 = s ∧ base1 = base
     | ds1 => res.1 = .inStep ∧ base1 = lastD ds1 ∧ opn res.2.2 (em ++ gt k ds1) k base1)

theorem Inc_takeWhile {base : Nat} {ds : List Nat} (h : Inc base ds) (q : Nat → Bool) :
    Inc base (ds.takeWhile q) :=
  ⟨fun d hd => h.1 d ((List.takeWhile_sublist _).subset hd), List.Pairwise.sublist (List.takeWhile_sublist _) h.2⟩

theorem getLastD_eq_lastD {ds : List Nat} (b : Nat) (h : ds ≠ []) : ds.getLastD b = lastD ds := by
  simp only [lastD, List.getLastD_eq_getLast?]
  cases hl : ds.getLast? with
  | none => simp at hl; exact absurd hl h
  | some x => simp

theorem carryTail_spec {S : Type} {O : Sink S} {rel opn rdy} (hL : SinkLawsK O rel opn rdy)
    (k : Bytes) (bound : Option Nat) (st : Carry) (hst : st ≠ .shifted) {p : PT} {base : Nat}
    {ds : List Nat} {e : Enc} {gs : List Group} (hr : Rep p base ds e gs) (hi : Inc base ds)
    (hk : p.key = k) (s : S) (em : List Tup) (hs : SOK rel opn rdy st s em k base)
    (hfr : ∀ t ∈ em, ∀ d ∈ ds, LeK t k d) :
    CarryPost opn k bound st base ds e gs s em (carryTail O p bound st s) := by
  have hdb := docsBelow_rep bound hi hr
  unfold carryTail CarryPost
  generalize hq : p.docsBelow bound = q at hdb
  obtain ⟨n, deltas, last, p'⟩ := q
  obtain ⟨h1, h2, h3, h4⟩ := hdb
  simp only at h1 h2 h3 h4
  have hkey : p'.key = k := by rw [← hk, ← h4.2.2.2.1, ← hr.2.2.2.1]
  have hinc1 := Inc_takeWhile hi (below bound)
  have hfr1 : ∀ t ∈ em, ∀ d ∈ ds.takeWhile (below bound), LeK t k d :=
    fun t ht d hd => hfr t ht d ((List.takeWhile_sublist _).subset hd)
  generalize ds.takeWhile (below bound) = ds1 at *
  generalize ds.dropWhile (below bound) = ds2 at *
  by_cases hn : n = 0
  · have hds1 : ds1 = [] := List.eq_nil_of_length_eq_zero (by omega)
    subst hds1
    simp only [hn, ↓reduceIte]
    refine ⟨_, h4, ?_⟩
    simp
  · have hne : ds1 ≠ [] := by
      intro h; subst h; simp at h1; omega
    simp only [hn, ↓reduceIte]
    have hlast : last = lastD ds1 := by rw [h3]; exact getLastD_eq_lastD _ hne
    rw [getLastD_eq_lastD _ hne] at h4
    obtain ⟨d, ds', hd⟩ := List.exists_cons_of_ne_nil hne
    have hmatch : ∀ P : List Nat → Prop, P ds1 → P (d :: ds') := by intro P h; rw [hd] at h; exact h
    cases st with
    | fresh =>
      obtain ⟨hrel, hdoc, hstr⟩ := hs
      have hb0 : base = 0 := hdoc
      have hst0 : PW.Stored 0 ds1 n deltas := by
        refine ⟨hne, ?_, by omega, by rw [h2, hb0]⟩
        rw [hb0] at hinc1; exact hinc1
      have := hL.open_ s em k ds1 n deltas hrel hstr hst0 hfr1
      rw [hkey, hlast]
      refine ⟨lastD ds1, h4, ?_⟩
      rw [hd]
      exact ⟨rfl, rfl, by rw [← hd]; exact this⟩
    | inStep =>
      have hst0 : PW.Stored base ds1 n deltas := ⟨hne, hinc1, by omega, h2⟩
      have := hL.extend s em k base ds1 n deltas hs hst0 hfr1
      rw [hkey, hlast]
      refine ⟨lastD ds1, h4, ?_⟩
      rw [hd]
      exact ⟨rfl, rfl, by rw [← hd]; exact this⟩
    | shifted => exact absurd rfl hst

/-- **`carry_below`**: it writes the group's docs below `bound` to the sink (as stored where the state
    allows, else the first re-encoded), and leaves the reader at the first doc not below it. If it
    wrote something the group is `InStep`; otherwise nothing changed. -/
theorem carryBelow_spec {S : Type} {O : Sink S} {rel opn rdy} (hL : SinkLawsK O rel opn rdy)
    (k : Bytes) (bound : Option Nat) (st : Carry) {p : PT} {base : Nat} {ds : List Nat} {e : Enc}
    {gs : List Group} (hr : Rep p base ds e gs) (hi : Inc base ds) (hk : p.key = k)
    (s : S) (em : List Tup) (hs : SOK rel opn rdy st s em k base)
    (hfr : ∀ t ∈ em, ∀ d ∈ ds, TupLt t (k, d)) :
    CarryPost opn k bound st base ds e gs s em (carryBelow O p bound st s) := by
  cases st with
  | fresh =>
    have hf' : ∀ t ∈ em, ∀ d ∈ ds, LeK t k d := fun t ht d hd => LeK_of_lt (hfr t ht d hd)
    simpa [carryBelow] using carryTail_spec hL k bound .fresh (by simp) hr hi hk s em hs hf'
  | inStep =>
    have hf' : ∀ t ∈ em, ∀ d ∈ ds, LeK t k d := fun t ht d hd => LeK_of_lt (hfr t ht d hd)
    simpa [carryBelow] using carryTail_spec hL k bound .inStep (by simp) hr hi hk s em hs hf'
  | shifted =>
    have hpk := peekDoc_rep hr hi
    unfold carryBelow
    simp only [hpk]
    cases ds with
    | nil =>
      simp only [List.head?_nil]
      unfold CarryPost
      refine ⟨base, ?_, ?_⟩
      · simpa using hr
      · simp
    | cons d ds' =>
      simp only [List.head?_cons]
      by_cases hb : below bound d = true
      · simp only [hb, ↓reduceIte]
        have hbd : base ≤ d := hi.1 d (by simp)
        obtain ⟨hd1, hd2, hd3⟩ := groupDoc_rep p base d ds' e gs hbd hr
        have hk1 : (p.groupDoc).2.key = k := by rw [hd3, hk]
        have hrel : rel s em := hs.1
        have hop := hL.tuple s em k d hrel hs.2 (fun t ht => hfr t ht d (by simp))
        have hinc' : Inc d ds' := ⟨fun x hx => (List.pairwise_cons.1 hi.2).1 x hx, (List.pairwise_cons.1 hi.2).2⟩
        have := carryTail_spec hL k bound .inStep (by simp) hd2 hinc' hk1 (O.tuple s k d) (em ++ [(k, d)])
          (by simpa [SOK] using hop)
          (by
            intro t ht d' hd'
            rcases List.mem_append.1 ht with h | h
            · exact LeK_of_lt (hfr t h d' (List.mem_cons_of_mem _ hd'))
            · have : t = (k, d) := by simpa using h
              subst this
              exact Or.inr ⟨rfl, (List.pairwise_cons.1 hi.2).1 d' hd'⟩)
        rw [hk1]
        unfold CarryPost at this ⊢
        simp only [List.dropWhile_cons, hb, ↓reduceIte, takeWhile_cons_of ds' hb]
        obtain ⟨base1, hrep1, hpost⟩ := this
        refine ⟨base1, hrep1, ?_⟩
        generalize ds'.takeWhile (below bound) = t1 at hpost ⊢
        cases t1 with
        | nil =>
          obtain ⟨h1, h2, h3⟩ := hpost
          refine ⟨h1, h3.trans (by simp [lastD]) , ?_⟩
          rw [h2, h3]; simpa [gt] using hop
        | cons x xs =>
          obtain ⟨h1, h2, h3⟩ := hpost
          refine ⟨h1, ?_, ?_⟩
          · rw [h2]; exact (PW.lastD_append [d] (x :: xs) (by simp)).symm
          · simpa [gt, List.append_assoc] using h3
      · have hb' : below bound d = false := by simpa using hb
        simp only [hb', Bool.false_eq_true, ↓reduceIte]
        unfold CarryPost
        refine ⟨base, ?_, ?_⟩
        · simpa [List.dropWhile_cons, hb'] using hr
        · simp [List.takeWhile_cons, hb']

/-! ## One touched group, at the level of docs -/

theorem mem_gt {k k' : Bytes} {d : Nat} {ds : List Nat} : (k', d) ∈ gt k ds ↔ k' = k ∧ d ∈ ds := by
  simp only [gt, List.mem_map, Prod.mk.injEq]
  constructor
  · rintro ⟨x, hx, rfl, rfl⟩; exact ⟨rfl, hx⟩
  · rintro ⟨rfl, hd⟩; exact ⟨d, hd, rfl, rfl⟩

theorem mem_gt' {k : Bytes} {x : Tup} {ds : List Nat} : x ∈ gt k ds ↔ x.1 = k ∧ x.2 ∈ ds := by
  obtain ⟨a, b⟩ := x; exact mem_gt

theorem gt_append (k : Bytes) (a b : List Nat) : gt k (a ++ b) = gt k a ++ gt k b := by simp [gt]

theorem TupLt_same_key {k : Bytes} {a b : Nat} : TupLt (k, a) (k, b) ↔ a < b := by
  constructor
  · rintro (h | ⟨_, h⟩)
    · simp [lexLt_irrefl] at h
    · exact h
  · intro h; exact Or.inr ⟨rfl, h⟩

theorem ss_gt {k : Bytes} {ds : List Nat} : SS (gt k ds) ↔ ds.Pairwise (· < ·) := by
  unfold SS gt
  rw [List.pairwise_map]
  exact ⟨fun h => List.Pairwise.imp (fun h => TupLt_same_key.1 h) h,
         fun h => List.Pairwise.imp (fun h => TupLt_same_key.2 h) h⟩

/-- Doc-level merge result. -/
def IsMergeD (add : Bool) (ds Ed Rd : List Nat) : Prop :=
  Rd.Pairwise (· < ·) ∧ ∀ d, d ∈ Rd ↔ (if add then (d ∈ ds ∨ d ∈ Ed) else (d ∈ ds ∧ d ∉ Ed))

def ChangedD (add : Bool) (ds Ed : List Nat) : Prop :=
  if add then ∃ e ∈ Ed, e ∉ ds else ∃ e ∈ Ed, e ∈ ds

theorem isMerge_of_D {add : Bool} {k : Bytes} {ds Ed Rd : List Nat} (h : IsMergeD add ds Ed Rd) :
    IsMerge add (gt k ds) (gt k Ed) (gt k Rd) := by
  refine ⟨ss_gt.2 h.1, fun x => ?_⟩
  obtain ⟨a, b⟩ := x
  simp only [mem_gt, h.2 b]
  cases add <;> simp <;> grind

theorem changed_of_D {add : Bool} {k : Bytes} {ds Ed : List Nat} :
    Changed add (gt k ds) (gt k Ed) ↔ ChangedD add ds Ed := by
  unfold Changed ChangedD
  cases add
  · simp only [Bool.false_eq_true, ↓reduceIte]
    constructor
    · rintro ⟨⟨a, b⟩, h1, h2⟩
      rw [mem_gt] at h1 h2
      exact ⟨b, h1.2, h2.2⟩
    · rintro ⟨b, h1, h2⟩
      exact ⟨(k, b), mem_gt.2 ⟨rfl, h1⟩, mem_gt.2 ⟨rfl, h2⟩⟩
  · simp only [↓reduceIte]
    constructor
    · rintro ⟨⟨a, b⟩, h1, h2⟩
      rw [mem_gt] at h1
      exact ⟨b, h1.2, fun h => h2 (mem_gt.2 ⟨h1.1, h⟩)⟩
    · rintro ⟨b, h1, h2⟩
      exact ⟨(k, b), mem_gt.2 ⟨rfl, h1⟩, fun h => h2 (mem_gt.1 h).2⟩

theorem Inc_split {base : Nat} {ds : List Nat} (h : Inc base ds) (q : Nat → Bool) :
    Inc ((ds.takeWhile q).getLastD base) (ds.dropWhile q) := by
  have hsplit := List.takeWhile_append_dropWhile (p := q) (l := ds)
  have hp := h.2
  rw [← hsplit] at hp
  rw [List.pairwise_append] at hp
  refine ⟨fun d hd => ?_, List.Pairwise.sublist (List.dropWhile_sublist _) h.2⟩
  cases htw : ds.takeWhile q with
  | nil => simp; exact h.1 d ((List.dropWhile_sublist _).subset hd)
  | cons a as =>
    have hne : (a :: as) ≠ [] := by simp
    rw [getLastD_eq_lastD _ hne]
    rw [htw] at hp
    exact hp.2.2 _ (lastD_mem hne) d hd

theorem dropWhile_ge {doc : Nat} {ds : List Nat} (hs : ds.Pairwise (· ≤ ·)) :
    ∀ x ∈ ds.dropWhile (below (some doc)), doc ≤ x := by
  induction ds with
  | nil => simp
  | cons d ds ih =>
    intro x hx
    by_cases hb : d < doc
    · have : below (some doc) d = true := by simp [below, hb]
      simp only [List.dropWhile_cons, this, ↓reduceIte] at hx
      exact ih (List.Pairwise.sublist (by simp) hs) x hx
    · have : below (some doc) d = false := by simp [below, hb]
      simp only [List.dropWhile_cons, this, Bool.false_eq_true, ↓reduceIte] at hx
      rcases List.mem_cons.1 hx with rfl | hx
      · omega
      · have := (List.pairwise_cons.1 hs).1 x hx
        omega

theorem takeWhile_lt {doc : Nat} {ds : List Nat} : ∀ x ∈ ds.takeWhile (below (some doc)), x < doc := by
  induction ds with
  | nil => simp
  | cons d ds ih =>
    intro x hx
    by_cases hb : d < doc
    · have : below (some doc) d = true := by simp [below, hb]
      rw [takeWhile_cons_of ds this] at hx
      rcases List.mem_cons.1 hx with rfl | hx
      · exact hb
      · exact ih x hx
    · have : below (some doc) d = false := by simp [below, hb]
      simp only [List.takeWhile_cons, this, Bool.false_eq_true, ↓reduceIte] at hx
      simp at hx

theorem below_none : ∀ d, below none d = true := fun _ => rfl

theorem takeWhile_below_none (ds : List Nat) : ds.takeWhile (below none) = ds := by
  induction ds with
  | nil => rfl
  | cons d ds ih => rw [takeWhile_cons_of ds (below_none d), ih]

theorem dropWhile_below_none (ds : List Nat) : ds.dropWhile (below none) = [] := by
  induction ds with
  | nil => rfl
  | cons d ds ih => simp [List.dropWhile_cons, below_none, ih]

theorem carryPost_sok {S : Type} {rel : S → List Tup → Prop} {opn : S → List Tup → Bytes → Nat → Prop} {rdy : S → Bytes → Prop}
    {k : Bytes} {bound : Option Nat} {st : Carry} {base : Nat} {ds : List Nat} {e : Enc}
    {gs : List Group} {s : S} {em : List Tup} {res : Carry × PT × S}
    (h : CarryPost opn k bound st base ds e gs s em res) (hs : SOK rel opn rdy st s em k base) :
    ∃ base1, Rep res.2.1 base1 (ds.dropWhile (below bound)) e gs ∧
      SOK rel opn rdy res.1 res.2.2 (em ++ gt k (ds.takeWhile (below bound))) k base1 := by
  obtain ⟨base1, hr, hp⟩ := h
  refine ⟨base1, hr, ?_⟩
  cases hc : ds.takeWhile (below bound) with
  | nil =>
    rw [hc] at hp
    obtain ⟨h1, h2, h3⟩ := hp
    rw [h1, h2, h3]; simpa [gt] using hs
  | cons x xs =>
    rw [hc] at hp
    obtain ⟨h1, h2, h3⟩ := hp
    rw [h1]
    exact h3

theorem carryPost_inc {S : Type} {opn : S → List Tup → Bytes → Nat → Prop}
    {k : Bytes} {bound : Option Nat} {st : Carry} {base : Nat} {ds : List Nat} {e : Enc}
    {gs : List Group} {s : S} {em : List Tup} {res : Carry × PT × S}
    (h : CarryPost opn k bound st base ds e gs s em res) (hi : Inc base ds) :
    ∃ base1, Rep res.2.1 base1 (ds.dropWhile (below bound)) e gs ∧
      Inc base1 (ds.dropWhile (below bound)) := by
  obtain ⟨base1, hr, hp⟩ := h
  refine ⟨base1, hr, ?_⟩
  have hsp := Inc_split hi (below bound)
  cases hc : ds.takeWhile (below bound) with
  | nil =>
    rw [hc] at hp
    obtain ⟨h1, h2, h3⟩ := hp
    rw [hc] at hsp
    rw [h3]; simpa using hsp
  | cons x xs =>
    rw [hc] at hp
    obtain ⟨h1, h2, h3⟩ := hp
    rw [hc] at hsp
    have hne : (x :: xs) ≠ [] := by simp
    rw [h2]
    rw [getLastD_eq_lastD _ hne] at hsp
    exact hsp

theorem split23 {doc : Nat} {ds23 : List Nat} (hs : ds23.Pairwise (· < ·)) (hge : ∀ x ∈ ds23, doc ≤ x) :
    (ds23.head? ≠ some doc ∧ ∀ x ∈ ds23, doc < x) ∨
    ∃ ds3, ds23 = doc :: ds3 ∧ ∀ x ∈ ds3, doc < x := by
  cases ds23 with
  | nil => exact Or.inl ⟨by simp, by simp⟩
  | cons x r =>
    have hc := List.pairwise_cons.1 hs
    by_cases hx : x = doc
    · subst hx
      exact Or.inr ⟨r, rfl, hc.1⟩
    · left
      refine ⟨by simpa using hx, fun y hy => ?_⟩
      rcases List.mem_cons.1 hy with rfl | hy
      · have := hge y (by simp); omega
      · have := hge x (by simp); have := hc.1 y hy; omega

/-- One step of the touched-group loop, at the level of docs: the docs below `doc` are copied, then
    the batch doc `doc` is added or removed, and what follows is merged by the rest of the loop. -/
theorem isMergeD_step (add : Bool) (ds1 ds2 ds3 Ed' RKd' T : List Nat) (doc : Nat) (present : Bool)
    (hs1 : ds1.Pairwise (· < ·)) (h1 : ∀ x ∈ ds1, x < doc)
    (hT : ∀ x ∈ T, x = doc) (hEd' : ∀ x ∈ Ed', doc < x)
    (hd3 : ∀ x ∈ ds3, doc < x) (hmem : ∀ x, x ∈ ds2 ↔ ((present = true ∧ x = doc) ∨ x ∈ ds3))
    (hR : IsMergeD add ds3 Ed' RKd') :
    IsMergeD add (ds1 ++ ds2) (doc :: (T ++ Ed')) (ds1 ++ (if add then doc :: RKd' else RKd')) ∧
    (ChangedD add (ds1 ++ ds2) (doc :: (T ++ Ed')) ↔
      ((add = true ∧ present = false) ∨ (add = false ∧ present = true) ∨ ChangedD add ds3 Ed')) := by
  have hRmem := hR.2
  have hRlt : ∀ y ∈ RKd', doc < y := by
    intro y hy
    have := (hRmem y).1 hy
    cases add <;> simp at this
    · exact hd3 y this.1
    · rcases this with h | h
      · exact hd3 y h
      · exact hEd' y h
  constructor
  · refine ⟨?_, fun x => ?_⟩
    · rw [List.pairwise_append]
      refine ⟨hs1, ?_, ?_⟩
      · cases add
        · exact List.Pairwise.imp (fun h => h) hR.1 |>.sublist (by simp)
        · simp only [↓reduceIte]
          exact List.pairwise_cons.2 ⟨hRlt, hR.1⟩
      · intro a ha b hb
        have := h1 a ha
        cases add
        · simp at hb; have := hRlt b hb; omega
        · simp at hb; rcases hb with rfl | hb
          · exact this
          · have := hRlt b hb; omega
    · have hxmem := hmem x
      have hRx := hRmem x
      cases add
      · simp only [Bool.false_eq_true, ↓reduceIte, List.mem_append, List.mem_cons] at hRx ⊢
        have hh1 : x ∈ ds1 → x < doc := h1 x
        have hh2 : x ∈ T → x = doc := hT x
        have hh3 : x ∈ Ed' → doc < x := hEd' x
        have hh4 : x ∈ ds3 → doc < x := hd3 x
        grind
      · simp only [↓reduceIte, List.mem_append, List.mem_cons] at hRx ⊢
        have hh1 : x ∈ ds1 → x < doc := h1 x
        have hh2 : x ∈ T → x = doc := hT x
        have hh3 : x ∈ Ed' → doc < x := hEd' x
        have hh4 : x ∈ ds3 → doc < x := hd3 x
        grind
  · unfold ChangedD
    cases add
    · simp only [Bool.false_eq_true, ↓reduceIte, false_and, false_or, true_and]
      constructor
      · rintro ⟨e, he, hed⟩
        have he' : e = doc ∨ e ∈ Ed' := by
          simp only [List.mem_cons, List.mem_append] at he
          rcases he with h | h | h
          · exact Or.inl h
          · exact Or.inl (hT e h)
          · exact Or.inr h
        rcases he' with rfl | he'
        · have : e ∈ ds2 := by
            rcases List.mem_append.1 hed with h | h
            · exact absurd (h1 _ h) (by omega)
            · exact h
          rcases (hmem e).1 this with ⟨hp, _⟩ | h
          · exact Or.inl hp
          · exact absurd (hd3 e h) (by omega)
        · rcases List.mem_append.1 hed with h | h
          · exact absurd (h1 _ h) (by have := hEd' e he'; omega)
          · rcases (hmem e).1 h with ⟨_, rfl⟩ | h3
            · exact absurd (hEd' _ he') (by omega)
            · exact Or.inr ⟨e, he', h3⟩
      · rintro (hp | ⟨e, he, hd⟩)
        · exact ⟨doc, by simp, List.mem_append_right _ ((hmem doc).2 (Or.inl ⟨hp, rfl⟩))⟩
        · exact ⟨e, by simp [he], List.mem_append_right _ ((hmem e).2 (Or.inr hd))⟩
    · simp only [↓reduceIte, Bool.true_eq_false, false_and, or_false, false_or, true_and]
      constructor
      · rintro ⟨e, he, hed⟩
        have he' : e = doc ∨ e ∈ Ed' := by
          simp only [List.mem_cons, List.mem_append] at he
          rcases he with h | h | h
          · exact Or.inl h
          · exact Or.inl (hT e h)
          · exact Or.inr h
        rcases he' with rfl | he'
        · cases hp : present
          · exact Or.inl rfl
          · exact absurd (List.mem_append_right _ ((hmem e).2 (Or.inl ⟨hp, rfl⟩))) hed
        · right
          refine ⟨e, he', fun h3 => hed (List.mem_append_right _ ((hmem e).2 (Or.inr h3)))⟩
      · rintro (hp | ⟨e, he, hd⟩)
        · refine ⟨doc, by simp, fun h => ?_⟩
          rcases List.mem_append.1 h with h | h
          · exact absurd (h1 _ h) (by omega)
          · rcases (hmem doc).1 h with ⟨hp', _⟩ | h3
            · rw [hp] at hp'; exact absurd hp' (by decide)
            · exact absurd (hd3 _ h3) (by omega)
        · refine ⟨e, by simp [he], fun h => ?_⟩
          rcases List.mem_append.1 h with h | h
          · exact absurd (h1 _ h) (by have := hEd' e he; omega)
          · rcases (hmem e).1 h with ⟨_, rfl⟩ | h3
            · exact absurd (hEd' _ he) (by omega)
            · exact hd h3

theorem ddn (doc : Nat) : ∀ Ed1 : List Nat, (doc :: Ed1).Pairwise (· ≤ ·) →
    ∃ T, Ed1 = T ++ Ed1.dropWhile (fun y => decide (y = doc)) ∧ (∀ x ∈ T, x = doc) ∧
      (∀ x ∈ Ed1.dropWhile (fun y => decide (y = doc)), doc < x) ∧
      (Ed1.dropWhile (fun y => decide (y = doc))).Pairwise (· ≤ ·) := by
  intro Ed1
  induction Ed1 with
  | nil => intro _; exact ⟨[], by simp, by simp, by simp, List.Pairwise.nil⟩
  | cons y Ed1 ih =>
    intro h
    have hc := List.pairwise_cons.1 h
    by_cases hy : y = doc
    · subst hy
      obtain ⟨T, h1, h2, h3, h4⟩ := ih (List.Pairwise.sublist (by simp) h)
      refine ⟨y :: T, ?_, ?_, ?_, ?_⟩
      · simp only [List.dropWhile_cons, decide_true, ↓reduceIte, List.cons_append]
        exact congrArg _ h1
      · intro x hx; rcases List.mem_cons.1 hx with rfl | hx
        · rfl
        · exact h2 x hx
      · simpa [List.dropWhile_cons] using h3
      · simpa [List.dropWhile_cons] using h4
    · have hne : decide (y = doc) = false := by simpa using hy
      refine ⟨[], by simp [List.dropWhile_cons, hne], by simp, ?_, ?_⟩
      · simp only [List.dropWhile_cons, hne, Bool.false_eq_true, ↓reduceIte]
        intro x hx
        rcases List.mem_cons.1 hx with rfl | hx
        · have := hc.1 x (by simp); omega
        · have h1 := hc.1 y (by simp)
          have h2 := (List.pairwise_cons.1 hc.2).1 x hx
          omega
      · simp only [List.dropWhile_cons, hne, Bool.false_eq_true, ↓reduceIte]
        exact hc.2

theorem ops_after (k : Bytes) (doc : Nat) (ops2 : List Tup) (h2 : ∀ x ∈ ops2, lexLt k x.1 = true) :
    ∀ Ed1 : List Nat, (gt k Ed1 ++ ops2).dropWhile (fun x => decide (x = (k, doc))) =
      gt k (Ed1.dropWhile (fun y => decide (y = doc))) ++ ops2 := by
  intro Ed1
  induction Ed1 with
  | nil =>
    cases ops2 with
    | nil => simp [gt]
    | cons x r =>
      have hx := h2 x (by simp)
      have : decide (x = (k, doc)) = false := by
        simp only [decide_eq_false_iff_not]
        intro h; rw [h] at hx; simp [lexLt_irrefl] at hx
      simp [gt, List.dropWhile_cons, this]
  | cons y Ed1 ih =>
    by_cases hy : y = doc
    · subst hy
      simp only [gt, List.map_cons, List.cons_append, List.dropWhile_cons, decide_true, ↓reduceIte] at ih ⊢
      exact ih
    · have : decide ((k, y) = (k, doc)) = false := by simpa using hy
      have h' : decide (y = doc) = false := by simpa using hy
      simp [gt, List.dropWhile_cons, this, h']

theorem isMerge_sub {add : Bool} {P B R : List Tup} (h : IsMerge add P B R) : ∀ x ∈ R, x ∈ P ∨ x ∈ B := by
  intro x hx
  have := (h.2 x).1 hx
  cases add <;> simp at this <;> grind

theorem sep_keys {A C : List Tup} (h : ∀ x ∈ A, ∀ y ∈ C, lexLt x.1 y.1 = true) : Sep A C :=
  fun x hx y hy => Or.inl (h x hx y hy)

theorem lexLt_of_ge {a k x : Bytes} (ha : lexLt a k = true) (hx : lexLt x k = false) : lexLt a x = true := by
  by_cases h : x = k
  · rw [h]; exact ha
  · rcases lexLt_total k x (fun e => h e.symm) with h' | h'
    · exact lexLt_trans _ _ _ ha h'
    · rw [hx] at h'; exact absurd h' (by decide)

theorem changed_comb {add : Bool} {P1 B1 P2 B2 : List Tup} (hsep : Sep (P1 ++ B1) (P2 ++ B2)) :
    Changed add (P1 ++ P2) (B1 ++ B2) ↔ Changed add P1 B1 ∨ Changed add P2 B2 := by
  have hne : ∀ x y, x ∈ P1 ++ B1 → y ∈ P2 ++ B2 → x ≠ y := fun x y hx hy h => by
    subst h; exact TupLt_irrefl _ (hsep x hx x hy)
  unfold Changed
  cases add
  · simp only [Bool.false_eq_true, ↓reduceIte, List.mem_append]
    constructor
    · rintro ⟨e, he | he, hp | hp⟩
      · exact Or.inl ⟨e, he, hp⟩
      · exact absurd rfl (hne e e (by simp [he, hp]) (by simp [he, hp]))
      · exact absurd rfl (hne e e (by simp [he, hp]) (by simp [he, hp]))
      · exact Or.inr ⟨e, he, hp⟩
    · rintro (⟨e, he, hp⟩ | ⟨e, he, hp⟩)
      · exact ⟨e, Or.inl he, Or.inl hp⟩
      · exact ⟨e, Or.inr he, Or.inr hp⟩
  · simp only [↓reduceIte, List.mem_append]
    constructor
    · rintro ⟨e, he | he, hp⟩
      · exact Or.inl ⟨e, he, fun h => hp (Or.inl h)⟩
      · exact Or.inr ⟨e, he, fun h => hp (Or.inr h)⟩
    · rintro (⟨e, he, hp⟩ | ⟨e, he, hp⟩)
      · refine ⟨e, Or.inl he, ?_⟩
        rintro (h | h)
        · exact hp h
        · exact hne e e (by simp [he]) (by simp [h]) rfl
      · refine ⟨e, Or.inr he, ?_⟩
        rintro (h | h)
        · exact hne e e (by simp [h]) (by simp [he]) rfl
        · exact hp h

/-- A sorted batch whose strings are all `≥ key` splits into the docs for `key` itself, then a
    remainder strictly above `key`. -/
theorem split_ops (key : Bytes) : ∀ ops : List Tup, SB ops → (∀ x ∈ ops, lexLt x.1 key = false) →
    ∃ Ed ops2, ops = gt key Ed ++ ops2 ∧ Ed.Pairwise (· ≤ ·) ∧ ∀ x ∈ ops2, lexLt key x.1 = true := by
  intro ops
  induction ops with
  | nil => intro _ _; exact ⟨[], [], by simp [gt], List.Pairwise.nil, by simp⟩
  | cons x r ih =>
    intro hsb hge
    have hc := SB_cons.1 hsb
    by_cases hx : x.1 = key
    · obtain ⟨Ed, ops2, h1, h2, h3⟩ := ih hc.2 (fun y hy => hge y (List.mem_cons_of_mem _ hy))
      refine ⟨x.2 :: Ed, ops2, ?_, ?_, h3⟩
      · rw [h1]; obtain ⟨a, b⟩ := x; simp only at hx; subst hx; simp [gt]
      · refine List.pairwise_cons.2 ⟨fun e he => ?_, h2⟩
        have hm : (key, e) ∈ r := by
          have : (key, e) ∈ gt key Ed ++ ops2 := List.mem_append_left _ (mem_gt.2 ⟨rfl, he⟩)
          rw [← h1] at this; exact this
        rcases hc.1 _ hm with h | h
        · exact Nat.le_of_eq (by rw [h])
        · rcases h with h | ⟨_, h⟩
          · rw [hx] at h; simp [lexLt_irrefl] at h
          · exact Nat.le_of_lt h
    · refine ⟨[], x :: r, by simp [gt], List.Pairwise.nil, fun y hy => ?_⟩
      have hxk : lexLt key x.1 = true := by
        rcases lexLt_total key x.1 (fun h => hx h.symm) with h | h
        · exact h
        · rw [hge x (by simp)] at h; exact absurd h (by decide)
      rcases List.mem_cons.1 hy with rfl | hy
      · exact hxk
      · rcases hc.1 y hy with h | h
        · rw [← h]; exact hxk
        · rcases h with h | ⟨h, _⟩
          · exact lexLt_trans _ _ _ hxk h
          · rw [← h]; exact hxk

/-- **The loop on a group the batch touches** (`merge`'s inner `loop`): all the batch docs `Ed` for the
    group's string are applied to the group's docs `ds`, and what the sink receives is `RKd`, the
    sorted union or difference, with the group's docs copied as stored wherever the carry state
    allows. The batch past the group (`ops2`) is left alone. -/
theorem touched_spec {S : Type} {O : Sink S} {rel opn rdy} (hL : SinkLawsK O rel opn rdy) (add : Bool)
    (k : Bytes) :
    ∀ (f : Nat) (Ed : List Nat) (ops2 : List Tup), Ed.length + 1 ≤ f → Ed.Pairwise (· ≤ ·) →
    (∀ x ∈ ops2, lexLt k x.1 = true) →
    ∀ (p : PT) (base : Nat) (ds : List Nat) (e : Enc) (gs : List Group) (st : Carry) (ch : Bool) (s : S)
      (em : List Tup), Rep p base ds e gs → Inc base ds → ds.Pairwise (· < ·) → p.key = k →
      SOK rel opn rdy st s em k base → (∀ t ∈ em, ∀ d ∈ ds ++ Ed, TupLt t (k, d)) →
    ∃ RKd base', IsMergeD add ds Ed RKd ∧ (touched O add f p (gt k Ed ++ ops2) st ch s).2.1 = ops2 ∧
      Rep (touched O add f p (gt k Ed ++ ops2) st ch s).1 base' [] e gs ∧
      rel (touched O add f p (gt k Ed ++ ops2) st ch s).2.2.2 (em ++ gt k RKd) ∧
      ((touched O add f p (gt k Ed ++ ops2) st ch s).2.2.1 = true ↔ (ch = true ∨ ChangedD add ds Ed)) := by
  intro f
  induction f with
  | zero => intro Ed ops2 hf; omega
  | succ f ih =>
    intro Ed ops2 hf hEs hops2 p base ds e gs st ch s em hr hi hstrict hk hs hfr
    have hfr1 : ∀ t ∈ em, ∀ d ∈ ds, TupLt t (k, d) := fun t ht d hd => hfr t ht d (List.mem_append_left _ hd)
    cases Ed with
    | nil =>
      have hb : (match (gt k [] ++ ops2) with
          | (k', d) :: _ => if k' = p.key then some d else none
          | [] => none) = none := by
        cases ops2 with
        | nil => rfl
        | cons x r =>
          have := hops2 x (by simp)
          simp only [gt, List.map_nil, List.nil_append]
          have hne : ¬ x.1 = p.key := by
            intro h; rw [h, hk] at this; simp [lexLt_irrefl] at this
          simp [hne]
      have hcb := carryBelow_spec hL k none st hr hi hk s em hs hfr1
      have hcp := carryPost_sok hcb hs
      simp only [touched, hb]
      generalize carryBelow O p none st s = res at hcp
      obtain ⟨st1, p1, s1⟩ := res
      obtain ⟨base1, hrep, hsok⟩ := hcp
      simp only [takeWhile_below_none, dropWhile_below_none] at hrep hsok
      refine ⟨ds, base1, ⟨hstrict, fun d => ?_⟩, ?_, hrep, ?_, ?_⟩
      · cases add <;> simp
      · simp [gt]
      · simpa [gt] using SOK_rel hL.opn_rel hsok
      · simp [ChangedD]
    | cons doc Ed1 =>
      obtain ⟨T, hT1, hT2, hEd'1, hEd'2⟩ := ddn doc Ed1 hEs
      have hgt : gt k (doc :: Ed1) ++ ops2 = (k, doc) :: (gt k Ed1 ++ ops2) := by simp [gt]
      have hops1 : (nextOp (gt k (doc :: Ed1) ++ ops2)).elim [] Prod.snd =
          gt k (Ed1.dropWhile (fun y => decide (y = doc))) ++ ops2 := by
        rw [hgt, nextOp_cons]; simp only [Option.elim]; exact ops_after k doc ops2 hops2 Ed1
      have hbound : (match (gt k (doc :: Ed1) ++ ops2) with
          | (k', d) :: _ => if k' = p.key then some d else none
          | [] => none) = some doc := by rw [hgt]; simp [hk]
      have hcb := carryBelow_spec hL k (some doc) st hr hi hk s em hs hfr1
      have hcp := carryPost_sok hcb hs
      have hci := carryPost_inc hcb hi
      have hlen : (Ed1.dropWhile (fun y => decide (y = doc))).length ≤ Ed1.length := (List.dropWhile_sublist _).length_le
      simp only [touched, hbound, hops1]
      generalize hres : carryBelow O p (some doc) st s = res at hcp hci
      obtain ⟨st1, p1, s1⟩ := res
      obtain ⟨base1, hrep, hsok⟩ := hcp
      obtain ⟨base1', hrep', hinc⟩ := hci
      have hbb : base1 = base1' := by
        exact hrep.1.symm.trans hrep'.1
      subst hbb
      have hdsplit : ds = ds.takeWhile (below (some doc)) ++ ds.dropWhile (below (some doc)) :=
        (List.takeWhile_append_dropWhile).symm
      have hs1 : (ds.takeWhile (below (some doc))).Pairwise (· < ·) :=
        List.Pairwise.sublist (List.takeWhile_sublist _) hstrict
      have hs23 : (ds.dropWhile (below (some doc))).Pairwise (· < ·) :=
        List.Pairwise.sublist (List.dropWhile_sublist _) hstrict
      have hlt1 : ∀ x ∈ ds.takeWhile (below (some doc)), x < doc := takeWhile_lt
      have hge23 : ∀ x ∈ ds.dropWhile (below (some doc)), doc ≤ x :=
        dropWhile_ge (List.Pairwise.imp (fun h => Nat.le_of_lt h) hstrict)
      generalize ds.takeWhile (below (some doc)) = ds1 at *
      generalize ds.dropWhile (below (some doc)) = ds23 at *
      generalize Ed1.dropWhile (fun y => decide (y = doc)) = Ed' at *
      have hk1 : p1.key = k := by rw [← hk, ← hr.2.2.2.1, ← hrep.2.2.2.1]
      have hpk := peekDoc_rep hrep hinc
      have hem' : ∀ t ∈ em ++ gt k ds1, TupLt t (k, doc) := by
        intro t ht
        rcases List.mem_append.1 ht with h | h
        · exact hfr t h doc (List.mem_append_right _ (by simp))
        · obtain ⟨a, b⟩ := t
          rw [mem_gt] at h
          obtain ⟨rfl, hb⟩ := h
          exact TupLt_same_key.2 (hlt1 b hb)
      have hrelS := SOK_rel hL.opn_rel hsok
      have hrdyS := SOK_rdy hL hsok
      have hge' : ∀ x ∈ Ed', doc < x := hEd'1
      have hEdall : ∀ x, x ∈ doc :: Ed1 ↔ x = doc ∨ x ∈ T ∨ x ∈ Ed' := by
        intro x
        constructor
        · intro hx
          rcases List.mem_cons.1 hx with h | h
          · exact Or.inl h
          · rw [hT1] at h
            rcases List.mem_append.1 h with h | h
            · exact Or.inr (Or.inl h)
            · exact Or.inr (Or.inr h)
        · intro hx
          rcases hx with h | h | h
          · simp [h]
          · exact List.mem_cons_of_mem _ (by rw [hT1]; exact List.mem_append_left _ h)
          · exact List.mem_cons_of_mem _ (by rw [hT1]; exact List.mem_append_right _ h)

      have hlen' : Ed'.length + 1 ≤ f := by simp only [List.length_cons] at hf; omega
      have hlt_tr : ∀ t, (TupLt t (k, doc) ∨ t = (k, doc)) → ∀ d, doc < d → TupLt t (k, d) := by
        intro t ht d hd
        rcases ht with h | rfl
        · exact TupLt_trans h (TupLt_same_key.2 hd)
        · exact TupLt_same_key.2 hd
      have hEdle : ∀ x ∈ Ed', doc < x := hEd'1
      have hfrA : ∀ t ∈ em ++ gt k ds1, ∀ d, doc < d → TupLt t (k, d) :=
        fun t ht d hd => hlt_tr t (Or.inl (hem' t ht)) d hd
      have hfrB : ∀ t ∈ em ++ gt k ds1 ++ [(k, doc)], ∀ d, doc < d → TupLt t (k, d) := by
        intro t ht d hd
        rcases List.mem_append.1 ht with h | h
        · exact hfrA t h d hd
        · exact hlt_tr t (Or.inr (by simpa using h)) d hd
      have hkey : ∀ q : PT, q.key = p1.key → q.key = k := fun q hq => hq.trans hk1
      rcases split23 hs23 hge23 with ⟨hnp, hgtall⟩ | ⟨ds3, hds23, hds3⟩
      · have hnp' : ¬ (p1.peekDoc = some doc) := by rw [hpk]; exact hnp
        have hI : Inc base1 ds23 := hinc
        have hmem0 : ∀ x, x ∈ ds23 ↔ ((false = true ∧ x = doc) ∨ x ∈ ds23) := by intro x; simp
        simp only [hnp', ↓reduceIte, decide_false, Bool.false_eq_true]
        cases add
        · simp only [Bool.false_eq_true, ↓reduceIte]
          obtain ⟨RKd', base', hM, hops, hrepF, hrel, hch⟩ := ih Ed' ops2 hlen' hEd'2 hops2 p1 base1
            ds23 e gs st1 ch s1 (em ++ gt k ds1) hrep hI hs23 hk1 hsok
            (fun t ht d hd => by
              rcases List.mem_append.1 hd with h | h
              · exact hfrA t ht d (hgtall d h)
              · exact hfrA t ht d (hEdle d h))
          have hst := isMergeD_step false ds1 ds23 ds23 Ed' RKd' T doc false hs1 hlt1 hT2 hEd'1 hgtall hmem0 hM
          rw [hdsplit, hT1]
          refine ⟨ds1 ++ RKd', base', hst.1, hops, hrepF, ?_, ?_⟩
          · rw [gt_append, ← List.append_assoc]; exact hrel
          · rw [hch, hst.2]; simp
        · simp only [↓reduceIte]
          have hop : opn (O.tuple s1 p1.key doc) (em ++ gt k ds1 ++ [(k, doc)]) k doc := by
            rw [hk1]; exact hL.tuple s1 (em ++ gt k ds1) k doc hrelS hrdyS hem'
          obtain ⟨RKd', base', hM, hops, hrepF, hrel, hch⟩ := ih Ed' ops2 hlen' hEd'2 hops2 p1 base1
            ds23 e gs .shifted (ch || !false) (O.tuple s1 p1.key doc) (em ++ gt k ds1 ++ [(k, doc)]) hrep hI hs23 hk1
            ⟨hL.opn_rel _ _ _ _ hop, hL.opn_rdy _ _ _ _ hop⟩
            (fun t ht d hd => by
              rcases List.mem_append.1 hd with h | h
              · exact hfrB t ht d (hgtall d h)
              · exact hfrB t ht d (hEdle d h))
          have hst := isMergeD_step true ds1 ds23 ds23 Ed' RKd' T doc false hs1 hlt1 hT2 hEd'1 hgtall hmem0 hM
          rw [hdsplit, hT1]
          refine ⟨ds1 ++ doc :: RKd', base', hst.1, hops, hrepF, ?_, ?_⟩
          · have : em ++ gt k ds1 ++ [(k, doc)] ++ gt k RKd' = em ++ gt k (ds1 ++ doc :: RKd') := by simp [gt]
            rw [← this]; exact hrel
          · rw [hch, hst.2]; simp
      · subst hds23
        have hpk' : p1.peekDoc = some doc := by rw [hpk]; rfl
        obtain ⟨hg1, hg2, hg3⟩ := groupDoc_rep p1 base1 doc ds3 e gs (hinc.1 doc (by simp)) hrep
        have hs3 : ds3.Pairwise (· < ·) := (List.pairwise_cons.1 hs23).2
        have hI3 : Inc doc ds3 := ⟨fun d hd => Nat.le_of_lt (hds3 d hd), List.Pairwise.imp Nat.le_of_lt hs3⟩
        have hkk : p1.groupDoc.snd.key = k := hg3.trans hk1
        have hmem1 : ∀ x, x ∈ doc :: ds3 ↔ ((true = true ∧ x = doc) ∨ x ∈ ds3) := by intro x; simp
        simp only [hpk', ↓reduceIte, decide_true]
        cases add
        · simp only [Bool.false_eq_true, ↓reduceIte]
          obtain ⟨RKd', base', hM, hops, hrepF, hrel, hch⟩ := ih Ed' ops2 hlen' hEd'2 hops2
            p1.groupDoc.snd doc ds3 e gs .shifted true s1 (em ++ gt k ds1) hg2 hI3 hs3 hkk ⟨hrelS, hrdyS⟩
            (fun t ht d hd => by
              rcases List.mem_append.1 hd with h | h
              · exact hfrA t ht d (hds3 d h)
              · exact hfrA t ht d (hEdle d h))
          have hst := isMergeD_step false ds1 (doc :: ds3) ds3 Ed' RKd' T doc true hs1 hlt1 hT2 hEd'1 hds3 hmem1 hM
          rw [hdsplit, hT1]
          refine ⟨ds1 ++ RKd', base', hst.1, hops, hrepF, ?_, ?_⟩
          · rw [gt_append, ← List.append_assoc]; exact hrel
          · rw [hch, hst.2]; simp
        · simp only [↓reduceIte]
          have hop : opn (O.tuple s1 p1.groupDoc.snd.key doc) (em ++ gt k ds1 ++ [(k, doc)]) k doc := by
            have := hL.tuple s1 (em ++ gt k ds1) k doc hrelS hrdyS hem'
            rw [hkk]; exact this
          obtain ⟨RKd', base', hM, hops, hrepF, hrel, hch⟩ := ih Ed' ops2 hlen' hEd'2 hops2
            p1.groupDoc.snd doc ds3 e gs .inStep (ch || !true) (O.tuple s1 p1.groupDoc.snd.key doc)
            (em ++ gt k ds1 ++ [(k, doc)]) hg2 hI3 hs3 hkk hop
            (fun t ht d hd => by
              rcases List.mem_append.1 hd with h | h
              · exact hfrB t ht d (hds3 d h)
              · exact hfrB t ht d (hEdle d h))
          have hst := isMergeD_step true ds1 (doc :: ds3) ds3 Ed' RKd' T doc true hs1 hlt1 hT2 hEd'1 hds3 hmem1 hM
          rw [hdsplit, hT1]
          refine ⟨ds1 ++ doc :: RKd', base', hst.1, hops, hrepF, ?_, ?_⟩
          · have : em ++ gt k ds1 ++ [(k, doc)] ++ gt k RKd' = em ++ gt k (ds1 ++ doc :: RKd') := by simp [gt]
            rw [← this]; exact hrel
          · rw [hch, hst.2]; simp

/-- Putting a merge together: the batch tuples below a group's string, the group itself, and the groups
    after it. -/
theorem step_comb {add : Bool} {k : Bytes} {L RL PG E RG Q B2 R2 : List Tup}
    (hML : IsMerge add [] L RL) (hMG : IsMerge add PG E RG) (hM2 : IsMerge add Q B2 R2)
    (hL : ∀ x ∈ L, lexLt x.1 k = true) (hPG : ∀ x ∈ PG, x.1 = k) (hE : ∀ x ∈ E, x.1 = k)
    (hRG : ∀ x ∈ RG, x.1 = k) (hQ : ∀ x ∈ Q, lexLt k x.1 = true) (hB2 : ∀ x ∈ B2, lexLt k x.1 = true) :
    IsMerge add (PG ++ Q) (L ++ (E ++ B2)) (RL ++ (RG ++ R2)) ∧
    (Changed add (PG ++ Q) (L ++ (E ++ B2)) ↔ Changed add [] L ∨ Changed add PG E ∨ Changed add Q B2) := by
  have hR2 : ∀ x ∈ R2, lexLt k x.1 = true := by
    intro x hx
    rcases isMerge_sub hM2 x hx with h | h
    · exact hQ x h
    · exact hB2 x h
  have hRL : ∀ x ∈ RL, lexLt x.1 k = true := by
    intro x hx
    rcases isMerge_sub hML x hx with h | h
    · simp at h
    · exact hL x h
  have hMid : IsMerge add (PG ++ Q) (E ++ B2) (RG ++ R2) := by
    refine isMerge_comb hMG hM2 (sep_keys fun x hx y hy => ?_)
    have hx1 : x.1 = k := by
      simp only [List.mem_append] at hx
      rcases hx with (h | h) | h
      · exact hPG x h
      · exact hE x h
      · exact hRG x h
    have hy1 : lexLt k y.1 = true := by
      simp only [List.mem_append] at hy
      rcases hy with (h | h) | h
      · exact hQ y h
      · exact hB2 y h
      · exact hR2 y h
    rw [hx1]; exact hy1
  have hge : ∀ y ∈ (PG ++ Q) ++ (E ++ B2) ++ (RG ++ R2), y.1 = k ∨ lexLt k y.1 = true := by
    intro y hy
    simp only [List.mem_append] at hy
    rcases hy with ((h | h) | (h | h)) | (h | h)
    · exact Or.inl (hPG y h)
    · exact Or.inr (hQ y h)
    · exact Or.inl (hE y h)
    · exact Or.inr (hB2 y h)
    · exact Or.inl (hRG y h)
    · exact Or.inr (hR2 y h)
  have hlow : ∀ x ∈ L, ∀ y ∈ (PG ++ Q) ++ (E ++ B2) ++ (RG ++ R2), lexLt x.1 y.1 = true := by
    intro x hx y hy
    rcases hge y hy with h | h
    · rw [h]; exact hL x hx
    · exact lexLt_trans _ _ _ (hL x hx) h
  have hlow' : ∀ x ∈ [] ++ L ++ RL, ∀ y ∈ (PG ++ Q) ++ (E ++ B2) ++ (RG ++ R2), lexLt x.1 y.1 = true := by
    intro x hx y hy
    simp only [List.nil_append, List.mem_append] at hx
    rcases hx with h | h
    · exact hlow x h y hy
    · rcases hge y hy with h' | h'
      · rw [h']; exact hRL x h
      · exact lexLt_trans _ _ _ (hRL x h) h'
  have hAll := isMerge_comb hML hMid (sep_keys hlow')
  refine ⟨by simpa using hAll, ?_⟩
  have hs1 : Sep ([] ++ L) ((PG ++ Q) ++ (E ++ B2)) := sep_keys fun x hx y hy => hlow x (by simpa using hx) y (by
    simp only [List.mem_append] at hy ⊢; grind)
  have hs2 : Sep (PG ++ E) (Q ++ B2) := sep_keys fun x hx y hy => by
    have hx1 : x.1 = k := by
      simp only [List.mem_append] at hx
      rcases hx with h | h
      · exact hPG x h
      · exact hE x h
    have hy1 : lexLt k y.1 = true := by
      simp only [List.mem_append] at hy
      rcases hy with h | h
      · exact hQ y h
      · exact hB2 y h
    rw [hx1]; exact hy1
  have e1 := changed_comb (add := add) hs1
  have e2 := changed_comb (add := add) hs2
  simp only [List.nil_append] at e1
  rw [e1, e2]

/-- **The outer loop of `merge`** over a group list `gs` the reader is positioned at: the batch is split
    into `B1` (consumed here) and the rest (strictly past every group's string); the sink gets the
    sorted merge `R` of `flat gs` with `B1`. -/
theorem mergeGroups_spec {S : Type} {O : Sink S} {rel opn rdy} (hL : SinkLawsK O rel opn rdy) (add : Bool) :
    ∀ (gs : List Group) (f : Nat), gs.length ≤ f → GWF gs →
    ∀ (p : PT) (base : Nat) (e : Enc) (ops : List Tup) (ch : Bool) (s : S) (em : List Tup),
    Rep p base [] e gs → SB ops → rel s em → (∀ t ∈ em, ∀ x ∈ ops, TupLt t x) →
    (∀ t ∈ em, ∀ g ∈ gs, lexLt t.1 g.key = true) → (∀ t ∈ em, ∀ x ∈ ops, lexLt t.1 x.1 = true) →
    ∃ B1 R, ops = B1 ++ (mergeGroups O add f p ops ch s).1 ∧ IsMerge add (flat gs) B1 R ∧
      rel (mergeGroups O add f p ops ch s).2.2 (em ++ R) ∧
      ((mergeGroups O add f p ops ch s).2.1 = true ↔ (ch = true ∨ Changed add (flat gs) B1)) ∧
      (∀ x ∈ (mergeGroups O add f p ops ch s).1, ∀ g ∈ gs, lexLt g.key x.1 = true) ∧
      (∀ x ∈ B1, ∃ g ∈ gs, lexLt x.1 g.key = true ∨ x.1 = g.key) := by
  intro gs
  induction gs with
  | nil =>
    intro f _ _ p base e ops ch s em hr hsb hrel _ _ _
    have hg0 : p.groupsLeft = 0 := hr.2.2.1
    have hmg : mergeGroups O add f p ops ch s = (ops, ch, s) := by
      cases f with
      | zero => rfl
      | succ f => simp [mergeGroups, PT.nextGroup, hg0]
    rw [hmg]
    refine ⟨[], [], by simp, by simpa [flat] using isMerge_nil add, by simpa using hrel, ?_, by simp, by simp⟩
    simp [flat, changed_nil_iff]
  | cons g gs' ih =>
    intro f hf hwf p base e ops ch s em hr hsb hrel hemops hemkey hemk
    cases f with
    | zero => simp at hf
    | succ f =>
    obtain ⟨hn1, hn2, hn3⟩ := nextGroup_rep p e g gs' base hr
    simp only [mergeGroups]
    generalize hP : p.nextGroup = P at hn1 hn2 hn3 ⊢
    obtain ⟨o, p1⟩ := P
    simp only at hn1 hn2 hn3
    subst hn1
    dsimp only
    simp only [hn3]
    obtain ⟨hlk, hgood⟩ := hwf
    have hgs' : GWF gs' := ⟨(List.pairwise_cons.1 hlk).2, fun g' hg' => hgood g' (List.mem_cons_of_mem _ hg')⟩
    have hgd := hgood g (by simp)
    obtain ⟨L, RL, hopsL, hLk, hge1, hML, hrel1, hch1⟩ :=
      lessOps_spec hL add g.key (ops.length + 1) ops (by omega) hsb ch s em hrel
        (fun x hx => hL.rdy_lt _ _ _ hrel (fun t ht => hemk t ht x hx)) hemops
    rcases hl : lessOps O add g.key (ops.length + 1) ops ch s with ⟨ops1, ch1, s1⟩
    rw [hl] at hopsL hge1 hrel1 hch1
    simp only at hopsL hge1 hrel1 hch1 ⊢
    have hsb1 : SB ops1 := by
      rw [hopsL] at hsb
      exact List.Pairwise.sublist (by simp) hsb
    have hRLsub : ∀ x ∈ RL, lexLt x.1 g.key = true := by
      intro x hx
      rcases isMerge_sub hML x hx with h | h
      · simp at h
      · exact hLk x h
    have hem1key : ∀ t ∈ em ++ RL, lexLt t.1 g.key = true := by
      intro t ht
      rcases List.mem_append.1 ht with h | h
      · exact hemkey t h g (by simp)
      · exact hRLsub t h
    have hem1ops : ∀ t ∈ em ++ RL, ∀ x ∈ ops1, TupLt t x := by
      intro t ht x hx
      rcases List.mem_append.1 ht with h | h
      · exact hemops t h x (by rw [hopsL]; exact List.mem_append_right _ hx)
      · exact Or.inl (lexLt_of_ge (hRLsub t h) (hge1 x hx))
    obtain ⟨Ed, ops2, hops1, hEd, hops2⟩ := split_ops g.key ops1 hsb1 hge1
    have hstrict : g.docs.Pairwise (· < ·) := (hgood g (by simp)).2
    have hI0 : Inc 0 g.docs := ⟨fun _ _ => Nat.zero_le _, List.Pairwise.imp Nat.le_of_lt hstrict⟩
    have hrel1' : rel s1 (em ++ RL) := hrel1
    have hflat : flat (g :: gs') = gt g.key g.docs ++ flat gs' := by simp [flat, gt]
    have hgtk : ∀ x ∈ gt g.key g.docs, x.1 = g.key := fun x hx => (mem_gt'.1 hx).1
    have hflatk : ∀ y ∈ flat gs', lexLt g.key y.1 = true := by
      intro y hy
      simp only [flat, List.mem_flatMap, List.mem_map] at hy
      obtain ⟨g', hg', d, _, rfl⟩ := hy
      exact (List.pairwise_cons.1 hlk).1 g' hg'
    have hf' : gs'.length ≤ f := by simp at hf; omega
    have hMG0 : IsMerge add (gt g.key g.docs) [] (gt g.key g.docs) :=
      ⟨ss_gt.2 hstrict, fun x => by cases add <;> simp⟩
    cases Ed with
    | nil =>
      have hops1' : ops1 = ops2 := by simpa [gt] using hops1
      have hops2' : ∀ x ∈ ops1, lexLt g.key x.1 = true := by rw [hops1']; exact hops2
      rw [if_neg]
      rotate_left
      · intro h
        cases ops1 with
        | nil => simp at h
        | cons x r =>
          obtain ⟨a, b⟩ := x
          have := hops2' (a, b) (by simp)
          simp only [decide_eq_true_eq] at h
          simp only at this
          rw [h] at this; simp [lexLt_irrefl] at this
      obtain ⟨hs1, hs2⟩ := skipDocs_rep hn2
      generalize p1.skipDocs = SK at hs1 hs2 ⊢
      obtain ⟨dl, p2⟩ := SK
      simp only at hs1 hs2
      have hrelG : rel (O.group s1 g.key g.docs.length dl) (em ++ RL ++ gt g.key g.docs) :=
        hL.group s1 (em ++ RL) g.key g.docs g.docs.length dl hrel1' hem1key ⟨hgd.1, hI0, rfl, hs1⟩
          (fun t ht d _ => Or.inl (hem1key t ht))
      obtain ⟨B2, R2, hops, hM2, hrel2, hch2, hlast2, hB2'⟩ := ih f hf' hgs' p2 0 (e.step g) ops1 ch1
        (O.group s1 g.key g.docs.length dl) (em ++ RL ++ gt g.key g.docs) hs2 hsb1 hrelG
        (by
          intro t ht x hx
          rcases List.mem_append.1 ht with h | h
          · exact hem1ops t h x hx
          · exact Or.inl (by rw [(mem_gt'.1 h).1]; exact hops2' x hx))
        (by
          intro t ht g' hg'
          rcases List.mem_append.1 ht with h | h
          · rcases List.mem_append.1 h with h | h
            · exact hemkey t h g' (List.mem_cons_of_mem _ hg')
            · exact lexLt_trans _ _ _ (hRLsub t h) ((List.pairwise_cons.1 hlk).1 g' hg')
          · rw [(mem_gt'.1 h).1]; exact (List.pairwise_cons.1 hlk).1 g' hg')
        (by
          intro t ht x hx
          rcases List.mem_append.1 ht with h | h
          · rcases List.mem_append.1 h with h | h
            · exact hemk t h x (by rw [hopsL]; exact List.mem_append_right _ hx)
            · exact lexLt_of_ge (hRLsub t h) (hge1 x hx)
          · rw [(mem_gt'.1 h).1]; exact hops2' x hx)
      have hB2k : ∀ y ∈ B2, lexLt g.key y.1 = true := fun y hy => hops2' y (by rw [hops]; exact List.mem_append_left _ hy)
      have hsc := step_comb (add := add) (k := g.key) hML hMG0 hM2 hLk hgtk (by simp) hgtk
        (fun x hx => hflatk x hx) hB2k
      dsimp only
      refine ⟨L ++ ([] ++ B2), RL ++ (gt g.key g.docs ++ R2), ?_, ?_, ?_, ?_, ?_, ?_⟩
      · rw [List.nil_append, List.append_assoc, ← hops]; exact hopsL
      · rw [hflat]; exact hsc.1
      · simpa [List.append_assoc] using hrel2
      · rw [hflat, hsc.2, hch2, hch1]
        simp [Changed]
        grind
      · intro x hx g'' hg''
        rcases List.mem_cons.1 hg'' with rfl | hg''
        · exact hops2' x (by rw [hops]; exact List.mem_append_right _ hx)
        · exact hlast2 x hx g'' hg''
      · intro x hx
        simp only [List.nil_append, List.mem_append] at hx
        rcases hx with h | h
        · exact ⟨g, by simp, Or.inl (hLk x h)⟩
        · obtain ⟨g', hg', h'⟩ := hB2' x h
          exact ⟨g', List.mem_cons_of_mem _ hg', h'⟩
    | cons d Ed1 =>
      subst hops1
      rw [if_pos]
      rotate_left
      · simp [gt]
      have hfr : ∀ t ∈ em ++ RL, ∀ d' ∈ g.docs ++ (d :: Ed1), TupLt t (g.key, d') :=
        fun t ht _ _ => Or.inl (hem1key t ht)
      obtain ⟨RKd, base', hMD, hopsT, hrepT, hrelT, hchT⟩ :=
        touched_spec hL add g.key ((gt g.key (d :: Ed1) ++ ops2).length + 1) (d :: Ed1) ops2
          (by simp [gt]) hEd hops2 p1 0 g.docs (e.step g) gs' .fresh ch1 s1 (em ++ RL) hn2 hI0 hstrict
          hn3 ⟨hrel1', rfl, hem1key⟩ hfr
      generalize touched O add ((gt g.key (d :: Ed1) ++ ops2).length + 1) p1 (gt g.key (d :: Ed1) ++ ops2)
        .fresh ch1 s1 = T at hopsT hrepT hrelT hchT ⊢
      obtain ⟨p2, ops2', ch2, s2⟩ := T
      simp only at hopsT hrepT hrelT hchT ⊢
      rw [hopsT]
      have hsb2 : SB ops2 := List.Pairwise.sublist (by simp) hsb1
      obtain ⟨B2, R2, hops, hM2, hrel2, hch2, hlast2, hB2'⟩ := ih f hf' hgs' p2 base' (e.step g) ops2 ch2 s2
        (em ++ RL ++ gt g.key RKd) hrepT hsb2 hrelT
        (by
          intro t ht x hx
          rcases List.mem_append.1 ht with h | h
          · exact hem1ops t h x (by rw [] ; exact List.mem_append_right _ hx)
          · exact Or.inl (by rw [(mem_gt'.1 h).1]; exact hops2 x hx))
        (by
          intro t ht g' hg'
          rcases List.mem_append.1 ht with h | h
          · rcases List.mem_append.1 h with h | h
            · exact hemkey t h g' (List.mem_cons_of_mem _ hg')
            · exact lexLt_trans _ _ _ (hRLsub t h) ((List.pairwise_cons.1 hlk).1 g' hg')
          · rw [(mem_gt'.1 h).1]; exact (List.pairwise_cons.1 hlk).1 g' hg')
        (by
          intro t ht x hx
          rcases List.mem_append.1 ht with h | h
          · rcases List.mem_append.1 h with h | h
            · exact hemk t h x (by rw [hopsL]; exact List.mem_append_right _ (List.mem_append_right _ hx))
            · exact lexLt_of_ge (hRLsub t h) (hge1 x (List.mem_append_right _ hx))
          · rw [(mem_gt'.1 h).1]; exact hops2 x hx)
      have hB2k : ∀ y ∈ B2, lexLt g.key y.1 = true := fun y hy => hops2 y (by rw [hops]; exact List.mem_append_left _ hy)
      have hMG := isMerge_of_D (k := g.key) hMD
      have hsc := step_comb (add := add) (k := g.key) hML hMG hM2 hLk hgtk
        (fun x hx => (mem_gt'.1 hx).1) (fun x hx => (mem_gt'.1 hx).1)
        (fun x hx => hflatk x hx) hB2k
      refine ⟨L ++ (gt g.key (d :: Ed1) ++ B2), RL ++ (gt g.key RKd ++ R2), ?_, ?_, ?_, ?_, ?_, ?_⟩
      · rw [List.append_assoc, List.append_assoc, ← hops]; exact hopsL
      · rw [hflat]; exact hsc.1
      · simpa [List.append_assoc] using hrel2
      · rw [hflat, hsc.2, hch2, hchT, hch1, changed_of_D]
        grind
      · intro x hx g'' hg''
        rcases List.mem_cons.1 hg'' with rfl | hg''
        · exact hops2 x (by rw [hops]; exact List.mem_append_right _ hx)
        · exact hlast2 x hx g'' hg''
      · intro x hx
        simp only [List.mem_append] at hx
        rcases hx with h | h | h
        · exact ⟨g, by simp, Or.inl (hLk x h)⟩
        · exact ⟨g, by simp, Or.inr (mem_gt'.1 h).1⟩
        · obtain ⟨g', hg', h'⟩ := hB2' x h
          exact ⟨g', List.mem_cons_of_mem _ hg', h'⟩

/-- **`merge`** (`str_leaf.rs`) on the page `encodePage gs`: whatever sink it is run into ends up holding
    exactly `R`, the strictly sorted union (add) or difference (remove) of the page's tuples and the
    batch, and it reports a change exactly when the batch adds a tuple not there / removes one that is. -/
theorem merge_spec {S : Type} {O : Sink S} {rel opn rdy} (hL : SinkLawsK O rel opn rdy) (add : Bool)
    (gs : List Group) (hwf : GWF gs) (ht : tot gs < 65536) (hn : gs.length < 65536)
    (batch : List Tup) (hsb : SB batch) (s : S) (hs : rel s []) :
    ∃ R, IsMerge add (flat gs) batch R ∧ rel (merge O add (encodePage gs) batch s).2 R ∧
      ((merge O add (encodePage gs) batch s).1 = true ↔ Changed add (flat gs) batch) := by
  have hrepgl : Rep (PT.new (encodePage gs)) 0 [] Enc.init gs ∧ (PT.new (encodePage gs)).groupsLeft = gs.length := by
    by_cases hne : gs = []
    · subst hne
      simp [encodePage, PT.new, Header.read, Rep, Enc.init, deltaBytes, stream]
    · have hpt := new_encodePage gs hne ht hn
      refine ⟨?_, by rw [hpt]⟩
      rw [hpt]
      refine ⟨rfl, rfl, rfl, rfl, ?_⟩
      simp [encGroups, foldl_out, Enc.init, deltaBytes]
  obtain ⟨hrep, hgl⟩ := hrepgl
  obtain ⟨B1, R1, hops, hM1, hrel1, hch1, hlast, hB1⟩ :=
    mergeGroups_spec hL add gs gs.length (Nat.le_refl _) hwf _ 0 Enc.init batch false s [] hrep hsb hs
      (by simp) (by simp) (by simp)
  unfold merge
  simp only [hgl]
  rcases hm : mergeGroups O add gs.length (PT.new (encodePage gs)) batch false s with ⟨rest, ch, s1⟩
  rw [hm] at hops hrel1 hch1 hlast
  simp only at hops hrel1 hch1 hlast ⊢
  have hsbr : SB rest := by rw [hops] at hsb; exact List.Pairwise.sublist (by simp) hsb
  have hsepK : ∀ t ∈ [] ++ R1, ∀ x ∈ rest, lexLt t.1 x.1 = true := by
    intro t ht' x hx
    simp only [List.nil_append] at ht'
    rcases isMerge_sub hM1 t ht' with h | h
    · simp only [flat, List.mem_flatMap, List.mem_map] at h
      obtain ⟨g, hg, d, _, rfl⟩ := h
      exact hlast x hx g hg
    · obtain ⟨g, hg, h'⟩ := hB1 t h
      rcases h' with h' | h'
      · exact lexLt_trans _ _ _ h' (hlast x hx g hg)
      · rw [h']; exact hlast x hx g hg
  have hsepR : ∀ t ∈ [] ++ R1, ∀ x ∈ rest, TupLt t x := fun t ht x hx => Or.inl (hsepK t ht x hx)
  obtain ⟨R2, hM2, hrel2, hch2⟩ := tailOps_spec hL add (rest.length + 1) rest (by omega) hsbr ch s1 ([] ++ R1)
    (by simpa using hrel1) (fun x hx => hL.rdy_lt _ _ _ (by simpa using hrel1) (fun t ht => hsepK t ht x hx)) hsepR
  have hsep : Sep (flat gs ++ B1 ++ R1) ([] ++ rest ++ R2) := by
    have hlt : ∀ y ∈ rest, ∀ x ∈ flat gs ++ B1 ++ R1, TupLt x y := by
      intro y hy x hx
      simp only [List.mem_append] at hx
      rcases hx with (h | h) | h
      · simp only [flat, List.mem_flatMap, List.mem_map] at h
        obtain ⟨g, hg, d, _, rfl⟩ := h
        exact Or.inl (hlast y hy g hg)
      · obtain ⟨g, hg, h'⟩ := hB1 x h
        rcases h' with h' | h'
        · exact Or.inl (lexLt_trans _ _ _ h' (hlast y hy g hg))
        · exact Or.inl (by rw [h']; exact hlast y hy g hg)
      · exact hsepR x (by simpa using h) y hy
    intro x hx y hy
    simp only [List.nil_append, List.mem_append] at hy
    rcases hy with h | h
    · exact hlt y h x hx
    · rcases isMerge_sub hM2 y h with h' | h'
      · simp at h'
      · exact hlt y h' x hx
  have hcomb := isMerge_comb hM1 hM2 hsep
  have hbatch : batch = B1 ++ rest := hops
  refine ⟨R1 ++ R2, ?_, ?_, ?_⟩
  · rw [hbatch]; simpa using hcomb
  · simpa using hrel2
  · have hs2 : Sep (flat gs ++ B1) ([] ++ rest) := fun x hx y hy =>
      hsep x (by simp only [List.mem_append] at hx ⊢; grind) y (by simp only [List.mem_append] at hy ⊢; grind)
    have e := changed_comb (add := add) hs2
    rw [hch2, hch1, hbatch]
    simp only [List.append_nil] at e
    rw [e]
    simp

end StrLeaf
