import VectorIndex.Search

/-!
# The reachability walk and the entry point (#4318)

#4318's claim, copied unchanged, and a model of `graph/src/index/falkordb/vector/reachability.rs`
that proves it: the walk changes no entry and leaves the graph connected (L3's part at the merge).

| here | there |
| --- | --- |
| `leads` | the two loops over a record's links in `Walk::mark_from`: its live links, and a dead one's |
| `Pairs`, `isFree` | who led to each marked record, newest first. `Walk::through` holds the links they were marked through |
| `marked` | `Walk::marked`, the newest first (`Walk::last`), the entry point last |
| `markLeads`, `markFrom` | `Walk::mark_from`: one record's links, and the records still open |
| `giveUp` | `Walk::spare`, and the link put in its place |
| `linkTo` | `Walk::link` |
| `walk` | `GraphWriter::connect` |

**It ends.** `markFrom` ends because each step marks a record or closes one, which Lean checks
(`termination_by`). The walk then makes one step for each record left unmarked. A step needs no
second try: the last record marked led to no other (`last_leads_to_none`), so it can always take the
link (`last_spare`), also when the search met no marked record, or only full ones whose links all led
to another.

What the model leaves out:
- Every choice, which the claim does not depend on. `Choice` holds them, as any functions: the
  records a search meets, the live record that becomes the entry point, the links the old one's
  relinking changes, and which records have no incoming link.
- The ids. A graph here is a function, so the model walks the ids it is given, `ids`. The Rust
  reads them from the graph's blocks. For the claim they are every u64.
- The bits of `Walk::through`. Of the links of a host that lead to a record it led to, the Rust marks
  it through the first, and keeps that link's bit. The model looks for the first again. It is the same
  link: a list changes only at a link that is not such a first one or at its end, and only to an id
  that was not marked.
- `Walk::passed`. The Rust reads a dead id's list once: all it leads to is marked then, and stays so,
  and no dead id's list changes. The model reads it at each link, and finds nothing new after the first.
- The order `mark_from` takes the open records in. The Rust takes all that one link leads to, ascending,
  then all that two do; the model takes the newest first. Each marks a record once, before any it
  leads to, which is all the proof uses.
-/

namespace VectorIndex4030

/-- #4318, for L3: on a graph with no tombstone, whose ids fit in a u64, the walk changes no entry
    and leaves the graph connected. `walk` is defined without `partial`, so Lean checks that it
    ends. -/
def WalkConnects (walk : Graph → Graph) : Prop :=
  ∀ g, (∀ x, 2 ^ 64 ≤ x → g.entry x = none) → (∀ x, g.entry x ≠ some .tombstone) →
    (∀ x, (walk g).entry x = g.entry x) ∧ Connected (walk g)

end VectorIndex4030

namespace VectorIndex.Reachability

open VectorIndex4030 VectorIndex.Search

/-! ## The model -/

section Model

variable (newer : Stack) (ids : List EntityId)

/-- A live record of the graph: `GraphWriter::is_live`, which `Walk::live` holds as a set. -/
def live (g : Graph) (x : EntityId) : Bool := ids.contains x && isLive newer g x

/-- The live records one link leads to: itself, or a dead id's live links. -/
def hop (g : Graph) (y : EntityId) : List EntityId :=
  if live newer ids g y then [y]
  else if met newer g y = .dead then (g.links y).filter (live newer ids g) else []

/-- What a search meets from `x`'s record. -/
def leads (g : Graph) (x : EntityId) : List EntityId := (g.links x).flatMap (hop newer ids g)

/-- Each record marked after the entry point, with the one it was reached from, newest first. -/
abbrev Pairs := List (EntityId × EntityId)

def marked (e : EntityId) (led : Pairs) : List EntityId := led.map (·.1) ++ [e]

/-- Marks what `host` leads to and is not marked yet. Each goes on the stack too. -/
def markLeads (e host : EntityId) (zs : List EntityId) (s : Pairs × List EntityId) :
    Pairs × List EntityId :=
  zs.foldl (fun s z => if z ∈ marked e s.1 then s else ((z, host) :: s.1, z :: s.2)) s

/-- How many ids are not marked. -/
def unmarked (e : EntityId) (led : Pairs) : Nat :=
  (ids.filter fun x => decide (x ∉ marked e led)).length

theorem filter_lt {p q : EntityId → Bool} (l : List EntityId) (h : ∀ x, p x = true → q x = true)
    (z : EntityId) (hz : z ∈ l) (hq : q z = true) (hp : p z = false) :
    (l.filter p).length < (l.filter q).length := by
  have hle : ∀ l : List EntityId, (l.filter p).length ≤ (l.filter q).length := by
    intro l
    induction l with
    | nil => simp
    | cons a l ih =>
      cases hpa : p a <;> cases hqa : q a <;> simp [hpa, hqa] <;> first | omega | skip
      simp [h a hpa] at hqa
  induction l with
  | nil => cases hz
  | cons a l ih =>
    rcases List.mem_cons.mp hz with rfl | hz
    · have := hle l
      simp [hp, hq]; omega
    · have := ih hz
      cases hpa : p a <;> cases hqa : q a <;> simp [hpa, hqa] <;> first | omega | skip
      simp [h a hpa] at hqa

theorem markLeads_measure (e host : EntityId) (zs : List EntityId) (hz : ∀ z ∈ zs, z ∈ ids)
    (s : Pairs × List EntityId) :
    2 * unmarked ids e (markLeads e host zs s).1 + (markLeads e host zs s).2.length
      ≤ 2 * unmarked ids e s.1 + s.2.length := by
  induction zs generalizing s with
  | nil => exact Nat.le_refl _
  | cons z zs ih =>
    refine Nat.le_trans (ih (fun z hz' => hz z (by simp [hz'])) _) ?_
    by_cases hm : z ∈ marked e s.1
    · simp [hm]
    · have : unmarked ids e ((z, host) :: s.1) < unmarked ids e s.1 := by
        refine filter_lt ids ?_ z (hz z (by simp)) (by simpa using hm) (by simp [marked])
        intro x hx
        have hx := of_decide_eq_true hx
        exact decide_eq_true fun hm => hx (List.mem_cons_of_mem _ hm)
      simp only [hm, ite_false, List.length_cons]
      omega

theorem leads_live {g : Graph} {x z : EntityId} (h : z ∈ leads newer ids g x) :
    live newer ids g z = true := by
  simp only [leads, List.mem_flatMap] at h
  obtain ⟨y, _, hz⟩ := h
  unfold hop at hz
  split at hz
  · simp only [List.mem_singleton] at hz; subst hz; assumption
  · split at hz
    · exact (List.mem_filter.mp hz).2
    · cases hz

theorem live_mem {g : Graph} {x : EntityId} (h : live newer ids g x = true) : x ∈ ids := by
  simp only [live, Bool.and_eq_true, List.contains_iff_mem] at h
  exact h.1

-- RUST graph/src/index/falkordb/vector/reachability.rs `Walk::mark_from` [CONDITIONAL] Reachability.markFrom: markFrom_spec (what is marked stays, each new one is led to by a marked one, and at the end all that a marked one leads to is marked); it ends, by termination_by; VectorSearchGraph's `entry` and `links` are #4313's `Graph` (their CONDITIONAL rows in SearchGraph.lean); `marked` and `through` are RoaringTreemaps, sets
-- RUST graph/src/index/falkordb/vector/reachability.rs `Walk::mark` [CONDITIONAL] Reachability.markLeads: markLeads_spec; as Walk::mark_from; `last` is the head of `marked`, last_leads_to_none
/-- Marks all that the records on the stack lead to. -/
def markFrom (g : Graph) (e : EntityId) (led : Pairs) (stack : List EntityId) : Pairs :=
  match stack with
  | [] => led
  | host :: rest =>
    let s := markLeads e host (leads newer ids g host) (led, rest)
    markFrom g e s.1 s.2
termination_by 2 * unmarked ids e led + stack.length
decreasing_by
  have := markLeads_measure ids e host (leads newer ids g host)
    (fun z hz => live_mem newer ids (leads_live newer ids hz)) (led, rest)
  simp only [List.length_cons] at this ⊢
  omega

/-- `x`'s links become `links`. -/
def setLinks (g : Graph) (x : EntityId) (links : List EntityId) : Graph :=
  { g with links := fun y => if y = x then links else g.links y }

-- RUST graph/src/index/falkordb/vector/reachability.rs `Walk::spare` [CONDITIONAL] Reachability.giveUp: giveUp_some (every link that led to a record stays), giveUp_none; as Walk::mark_from; `isFree` finds the first link to a record again where the Rust kept its bit (`link_bit`), see the header
/-- `links` with its last free one replaced by `id`. `none` if none is free. -/
def giveUp (free : EntityId → Bool) (id : EntityId) : List EntityId → Option (List EntityId)
  | [] => none
  | y :: ys =>
    match giveUp free id ys with
    | some ys' => some (y :: ys')
    | none => if free y then some (id :: ys) else none

-- RUST graph/src/index/falkordb/vector/reachability.rs `GraphWriter::link_bit` [CONDITIONAL] Reachability.isFree: giveUp_some; as Walk::spare; distinct links have distinct bits, as a place is below max_links, while id * max_links + place is below 2^64. The engine's ids are dense, so only a huge M passes that, where the Rust wraps: no list is full then, and only a full list's bits are read
/-- Whether the walk marked nothing through `host`'s link to `y`: each record of `host`'s that `y` leads
    to was marked through a link before it. -/
def isFree (g : Graph) (led : Pairs) (host y : EntityId) : Bool :=
  (hop newer ids g y).all fun z => !(led.contains (z, host) &&
    (g.links host).find? (fun y => decide (z ∈ hop newer ids g y)) == some y)

/-- `host`'s list with `id` in place of its last free link. -/
def spare (g : Graph) (led : Pairs) (id host : EntityId) : Option (List EntityId) :=
  giveUp (isFree newer ids g led host) id (g.links host)

/-- `host`'s list with `id` in it: in its room, or else in place of its last free link. -/
def withLink (maxLinks : Nat) (g : Graph) (led : Pairs) (id host : EntityId) : List EntityId :=
  if (g.links host).length < maxLinks then g.links host ++ [id]
  else (spare newer ids g led id host).getD (g.links host)

structure St where
  g : Graph
  led : Pairs

/-- What the walk needs of an index's definition, and the choices the claim does not depend on. -/
structure Choice where
  maxLinks : Nat
  /-- ⌈1.1R⌉ is at least 3: M is at least 1. -/
  hasRoom : 0 < maxLinks
  /-- The entry point, main's or a new one: one of the live records. -/
  entry : Graph → List EntityId → Option EntityId
  entry_mem : ∀ g l, l ≠ [] → ∃ e ∈ l, entry g l = some e
  /-- The links once the old entry point, if it moved, is linked to: any at all. -/
  relinked : Graph → EntityId → List EntityId
  /-- The records with no incoming link. -/
  stranded : Graph → EntityId → Bool
  /-- What a search for an id's vector meets, the closest first. -/
  near : Graph → EntityId → List EntityId

variable (c : Choice)

/-- The host of a new link to `id`: the first marked one met with room, or else the first with a
    link to spare, or else the last one marked. -/
def hostOf (e : EntityId) (st : St) (id : EntityId) : EntityId :=
  let met := (c.near st.g id).filter fun x => decide (x ∈ marked e st.led)
  match met.find? fun host => decide ((st.g.links host).length < c.maxLinks) with
  | some host => host
  | none => ((met.find? fun host => (spare newer ids st.g st.led id host).isSome).or (marked e st.led).head?).getD e

-- RUST graph/src/index/falkordb/vector/reachability.rs `Walk::link` [CONDITIONAL] Reachability.linkTo: linkTo_spec (the id is marked, what was marked still is, and no entry changes), hostOf_spec (the host is marked, and its new list cuts nothing off); as Walk::mark_from; GraphWriter's link_if_room and set_links are `withLink`
/-- Links to `id`, not marked yet, and marks what it leads to. -/
def linkTo (e : EntityId) (st : St) (id : EntityId) : St :=
  let host := hostOf newer ids c e st id
  let g := setLinks st.g host (withLink newer ids c.maxLinks st.g st.led id host)
  { g := g, led := markFrom newer ids g e ((id, host) :: st.led) [id] }

def step (e : EntityId) (st : St) (id : EntityId) : St :=
  if id ∈ marked e st.led then st else linkTo newer ids c e st id

-- RUST graph/src/index/falkordb/vector/reachability.rs `Walk::new` [CONDITIONAL] Reachability.start: start_ok; as Walk::mark_from
def start (g : Graph) (e : EntityId) : St :=
  { g := g, led := markFrom newer ids g e [] [e] }

-- RUST graph/src/index/falkordb/vector/reachability.rs `GraphWriter::connect` [CONDITIONAL] Reachability.walk: walk_connects (#4318's WalkConnects), walk_found (with graphs newer than main, every live record is led to from the entry point through live links, and dead ids in one hop, as `Searcher::search_graph` goes), for any choice; as Walk::mark_from; the entry point, main's or the one `GraphWriter::choose_entry_point` picks, is a live record, tested by every_live_record_is_found_after_the_walk and mains_entry_point_stays_unless_the_merge_deleted_it
def walk (g : Graph) : Graph :=
  match c.entry g (ids.filter (live newer ids g)) with
  | none => g
  | some e =>
    let g := { g with entryPoint := some e, links := c.relinked g }
    let st := start newer ids g e
    let left := (ids.filter (live newer ids g)).filter fun x => decide (x ∉ marked e st.led)
    let order := left.filter (c.stranded g) ++ left.filter fun x => !c.stranded g x
    (order.foldl (step newer ids c e) st).g

end Model

/-! ## What the walk keeps true -/

section Proofs

variable {newer : Stack} {ids : List EntityId}

/-- Every marked record is live, marked once, and led to by one marked before it. -/
def Tree (newer : Stack) (ids : List EntityId) (g : Graph) (e : EntityId) : Pairs → Prop
  | [] => live newer ids g e = true
  | (z, h) :: led => z ∉ marked e led ∧ h ∈ marked e led ∧ z ∈ leads newer ids g h ∧
      Tree newer ids g e led

/-- All that a marked record leads to is marked, but for the records still on the stack. -/
def Closed (newer : Stack) (ids : List EntityId) (g : Graph) (e : EntityId) (led : Pairs)
    (stack : List EntityId) : Prop :=
  ∀ h ∈ marked e led, h ∉ stack → ∀ z ∈ leads newer ids g h, z ∈ marked e led

theorem marked_cons (e z h : EntityId) (led : Pairs) :
    marked e ((z, h) :: led) = z :: marked e led := rfl

theorem entry_marked (e : EntityId) (led : Pairs) : e ∈ marked e led := by simp [marked]

theorem tree_live {g : Graph} {e : EntityId} {led : Pairs} (h : Tree newer ids g e led) :
    ∀ x ∈ marked e led, live newer ids g x = true := by
  induction led with
  | nil => intro x hx; simp only [marked, List.map_nil, List.nil_append, List.mem_singleton] at hx
           exact hx ▸ h
  | cons p led ih =>
    obtain ⟨z, host⟩ := p
    intro x hx
    rw [marked_cons, List.mem_cons] at hx
    rcases hx with rfl | hx
    · exact leads_live newer ids h.2.2.1
    · exact ih h.2.2.2 x hx

/-- A record and the one it was reached from: both marked, and the one leads to the other. -/
theorem tree_pair {g : Graph} {e : EntityId} {led : Pairs} (h : Tree newer ids g e led) :
    ∀ p ∈ led, p.2 ∈ marked e led ∧ p.1 ∈ leads newer ids g p.2 := by
  induction led with
  | nil => simp
  | cons p led ih =>
    obtain ⟨z, host⟩ := p
    intro q hq
    rw [marked_cons]
    rcases List.mem_cons.mp hq with rfl | hq
    · exact ⟨List.mem_cons_of_mem _ h.2.1, h.2.2.1⟩
    · exact ⟨List.mem_cons_of_mem _ (ih h.2.2.2 q hq).1, (ih h.2.2.2 q hq).2⟩

/-- The tree stays one in any graph where each pair's host still leads to its record. -/
theorem tree_congr {g g' : Graph} {e : EntityId} {led : Pairs} (h : Tree newer ids g e led)
    (he : live newer ids g' e = true)
    (hp : ∀ p ∈ led, p.1 ∈ leads newer ids g' p.2) : Tree newer ids g' e led := by
  induction led with
  | nil => exact he
  | cons p led ih =>
    obtain ⟨z, host⟩ := p
    exact ⟨h.1, h.2.1, hp (z, host) (by simp), ih h.2.2.2 fun q hq => hp q (by simp [hq])⟩

/-- The last record marked led to no other. -/
theorem last_leads_to_none {g : Graph} {e : EntityId} {led : Pairs}
    (h : Tree newer ids g e led) (last : EntityId) (hl : (marked e led).head? = some last)
    (z : EntityId) : (z, last) ∉ led := by
  cases led with
  | nil => simp
  | cons p led =>
    obtain ⟨x, host⟩ := p
    simp only [marked_cons, List.head?_cons, Option.some.injEq] at hl
    subst hl
    intro hm
    rcases List.mem_cons.mp hm with heq | hm
    · simp only [Prod.mk.injEq] at heq
      exact h.1 (heq.2 ▸ h.2.1)
    · exact h.1 (tree_pair h.2.2.2 _ hm).1

theorem markLeads_spec {g : Graph} {e host : EntityId} (zs : List EntityId)
    (s : Pairs × List EntityId) (ht : Tree newer ids g e s.1) (hh : host ∈ marked e s.1)
    (hz : ∀ z ∈ zs, z ∈ leads newer ids g host) :
    let s' := markLeads e host zs s
    Tree newer ids g e s'.1 ∧ (∀ x ∈ marked e s.1, x ∈ marked e s'.1) ∧
      (∀ z ∈ zs, z ∈ marked e s'.1) ∧ (∀ x ∈ s.2, x ∈ s'.2) ∧
      ∀ x ∈ marked e s'.1, x ∈ marked e s.1 ∨ x ∈ s'.2 := by
  induction zs generalizing s with
  | nil => exact ⟨ht, fun _ h => h, by simp, fun _ h => h, fun _ h => .inl h⟩
  | cons z zs ih =>
    have hz' : ∀ y ∈ zs, y ∈ leads newer ids g host := fun y hy => hz y (by simp [hy])
    by_cases hm : z ∈ marked e s.1
    · have hs : markLeads e host (z :: zs) s = markLeads e host zs s := by simp [markLeads, hm]
      obtain ⟨h1, h2, h3, h4, h5⟩ := ih s ht hh hz'
      simp only [hs]
      refine ⟨h1, h2, fun y hy => ?_, h4, h5⟩
      rcases List.mem_cons.mp hy with rfl | hy
      · exact h2 _ hm
      · exact h3 y hy
    · have hs : markLeads e host (z :: zs) s
          = markLeads e host zs ((z, host) :: s.1, z :: s.2) := by simp [markLeads, hm]
      obtain ⟨h1, h2, h3, h4, h5⟩ := ih ((z, host) :: s.1, z :: s.2)
        ⟨hm, hh, hz z (by simp), ht⟩ (List.mem_cons_of_mem _ hh) hz'
      simp only [hs]
      refine ⟨h1, fun x hx => h2 x (List.mem_cons_of_mem _ hx), fun y hy => ?_,
        fun x hx => h4 x (List.mem_cons_of_mem _ hx), fun x hx => ?_⟩
      · rcases List.mem_cons.mp hy with rfl | hy
        · exact h2 _ (by simp [marked_cons])
        · exact h3 y hy
      · rcases h5 x hx with h | h
        · rcases List.mem_cons.mp h with rfl | h
          · exact .inr (h4 _ (by simp))
          · exact .inl h
        · exact .inr h

/-- Marking from a stack ends with nothing left open, and forgets nothing. -/
theorem markFrom_spec (g : Graph) (e : EntityId) (led : Pairs) (stack : List EntityId)
    (ht : Tree newer ids g e led) (hs : ∀ x ∈ stack, x ∈ marked e led)
    (hc : Closed newer ids g e led stack) :
    Tree newer ids g e (markFrom newer ids g e led stack) ∧
      Closed newer ids g e (markFrom newer ids g e led stack) [] ∧
      ∀ x ∈ marked e led, x ∈ marked e (markFrom newer ids g e led stack) := by
  fun_induction markFrom newer ids g e led stack with
  | case1 led => exact ⟨ht, hc, fun _ h => h⟩
  | case2 led host rest s ih =>
    have hspec := markLeads_spec (leads newer ids g host) (led, rest) ht (hs host (by simp))
      (fun _ h => h)
    obtain ⟨h1, h2, h3, h4, h5⟩ := hspec
    have hstack : ∀ x ∈ s.2, x ∈ marked e s.1 := by
      have key : ∀ (zs : List EntityId) (s : Pairs × List EntityId),
          (∀ x ∈ s.2, x ∈ marked e s.1) →
          ∀ x ∈ (markLeads e host zs s).2, x ∈ marked e (markLeads e host zs s).1 := by
        intro zs
        induction zs with
        | nil => exact fun _ h => h
        | cons z zs ih =>
          intro s h
          refine ih _ ?_
          by_cases hm : z ∈ marked e s.1
          · simpa [hm] using h
          · simp only [hm, ite_false, marked_cons]
            intro x hx
            rcases List.mem_cons.mp hx with rfl | hx
            · simp
            · exact List.mem_cons_of_mem _ (h x hx)
      exact key _ (led, rest) fun x hx => hs x (by simp [hx])
    have hclosed : Closed newer ids g e s.1 s.2 := by
      intro h hm hopen z hz
      rcases h5 h hm with hold | hnew
      · by_cases heq : h = host
        · subst heq; exact h3 z hz
        · refine h2 z (hc h hold ?_ z hz)
          intro hin
          rcases List.mem_cons.mp hin with hin | hin
          · exact heq hin
          · exact hopen (h4 h hin)
      · exact absurd hnew hopen
    obtain ⟨r1, r2, r3⟩ := ih h1 hstack hclosed
    exact ⟨r1, r2, fun x hx => r3 x (h2 x hx)⟩

/-- A closed set with the entry point holds every record any tree does. -/
theorem closed_all {g : Graph} {e : EntityId} {led led' : Pairs}
    (hc : Closed newer ids g e led' []) (ht : Tree newer ids g e led) :
    ∀ x ∈ marked e led, x ∈ marked e led' := by
  induction led with
  | nil => intro x hx; simp only [marked, List.map_nil, List.nil_append, List.mem_singleton] at hx
           exact hx ▸ entry_marked e led'
  | cons p led ih =>
    obtain ⟨z, host⟩ := p
    intro x hx
    rcases List.mem_cons.mp hx with rfl | hx
    · exact hc host (ih ht.2.2.2 host ht.2.1) (by simp) _ ht.2.2.1
    · exact ih ht.2.2.2 x hx

/-! ## One link more -/

theorem live_setLinks (g : Graph) (h : EntityId) (links : List EntityId) (x : EntityId) :
    live newer ids (setLinks g h links) x = live newer ids g x := rfl

/-- A live record's list is no part of what a dead id leads to. -/
theorem hop_setLinks {g : Graph} {h : EntityId} (links : List EntityId)
    (hl : live newer ids g h = true) (y : EntityId) :
    hop newer ids (setLinks g h links) y = hop newer ids g y := by
  by_cases hy : y = h
  · subst hy
    have : live newer ids (setLinks g y links) y = true := hl
    simp [hop, hl, this]
  · have hlinks : (setLinks g h links).links y = g.links y := by simp [setLinks, hy]
    unfold hop
    rw [hlinks]
    rfl

theorem leads_setLinks {g : Graph} {h : EntityId} (links : List EntityId)
    (hl : live newer ids g h = true) (x : EntityId) :
    leads newer ids (setLinks g h links) x
      = if x = h then links.flatMap (hop newer ids g) else leads newer ids g x := by
  have : hop newer ids (setLinks g h links) = hop newer ids g := funext (hop_setLinks links hl)
  unfold leads
  rw [this]
  by_cases hx : x = h <;> simp [setLinks, hx]

theorem giveUp_some {free : EntityId → Bool} {id : EntityId} :
    ∀ {links new : List EntityId}, giveUp free id links = some new →
      id ∈ new ∧ (∀ y ∈ new, y = id ∨ y ∈ links) ∧ ∀ y ∈ links, free y = false → y ∈ new := by
  intro links
  induction links with
  | nil => intro new h; cases h
  | cons y ys ih =>
    intro new h
    unfold giveUp at h
    split at h
    · rename_i ys' heq
      cases h
      obtain ⟨h1, h2, h3⟩ := ih heq
      refine ⟨by simp [h1], fun x hx => ?_, fun x hx hf => ?_⟩
      · rcases List.mem_cons.mp hx with rfl | hx
        · simp
        · rcases h2 x hx with h | h <;> simp [h]
      · rcases List.mem_cons.mp hx with rfl | hx
        · simp
        · simp [h3 x hx hf]
    · split at h
      · rename_i hfree
        cases h
        refine ⟨by simp, fun x hx => ?_, fun x hx hf => ?_⟩
        · rcases List.mem_cons.mp hx with rfl | hx <;> simp [*]
        · rcases List.mem_cons.mp hx with rfl | hx
          · simp [hfree] at hf
          · simp [hx]
      · cases h

theorem giveUp_none {free : EntityId → Bool} {id : EntityId} :
    ∀ {links : List EntityId}, giveUp free id links = none → ∀ y ∈ links, free y = false := by
  intro links
  induction links with
  | nil => simp
  | cons y ys ih =>
    intro h
    unfold giveUp at h
    split at h
    · cases h
    · rename_i heq
      split at h
      · cases h
      · rename_i hfree
        intro x hx
        rcases List.mem_cons.mp hx with rfl | hx
        · simpa using hfree
        · exact ih heq x hx

/-- A list `host` may take: `id` and links it had, and every link that led to a record. -/
def Keeps (newer : Stack) (ids : List EntityId) (g : Graph) (led : Pairs) (id host : EntityId)
    (links : List EntityId) : Prop :=
  id ∈ links ∧ (∀ y ∈ links, y = id ∨ y ∈ g.links host) ∧
    ∀ z, (z, host) ∈ led → z ∈ leads newer ids g host → z ∈ links.flatMap (hop newer ids g)

theorem spare_spec {g : Graph} {led : Pairs} {id host : EntityId} {new : List EntityId}
    (h : spare newer ids g led id host = some new) : Keeps newer ids g led id host new := by
  obtain ⟨h1, h2, h3⟩ := giveUp_some h
  refine ⟨h1, h2, fun z hp hz => ?_⟩
  simp only [leads, List.mem_flatMap] at hz ⊢
  obtain ⟨y, hy, hzy⟩ := hz
  cases hf : (g.links host).find? (fun y => decide (z ∈ hop newer ids g y)) with
  | none => exact absurd hzy (by simpa using List.find?_eq_none.mp hf y hy)
  | some first =>
    have hzf : z ∈ hop newer ids g first := by simpa using List.find?_some hf
    refine ⟨first, h3 first (List.mem_of_find?_eq_some hf) ?_, hzf⟩
    simp only [isFree, List.all_eq_false]
    exact ⟨z, hzf, by simp [hf, hp]⟩

/-- The last record marked, if full, has a link to spare: all its links are. -/
theorem last_spare {maxLinks : Nat} (hroom : 0 < maxLinks) {g : Graph} {e : EntityId}
    {led : Pairs} (ht : Tree newer ids g e led) (id last : EntityId)
    (hl : (marked e led).head? = some last) (hfull : ¬ (g.links last).length < maxLinks) :
    (spare newer ids g led id last).isSome := by
  cases heq : spare newer ids g led id last with
  | some _ => rfl
  | none =>
    have hnone := giveUp_none heq
    have : g.links last = [] := List.eq_nil_iff_forall_not_mem.mpr fun y hy => by
      have hf := hnone y hy
      simp only [isFree, List.all_eq_false] at hf
      obtain ⟨z, _, hz⟩ := hf
      have := last_leads_to_none ht last hl z
      simp [this] at hz
    simp [this] at hfull
    omega

/-- The host a link goes to is marked, and its new list cuts nothing off. -/
theorem hostOf_spec (c : Choice) {e : EntityId} {st : St} (ht : Tree newer ids st.g e st.led)
    (id : EntityId) :
    hostOf newer ids c e st id ∈ marked e st.led ∧
      Keeps newer ids st.g st.led id (hostOf newer ids c e st id)
        (withLink newer ids c.maxLinks st.g st.led id (hostOf newer ids c e st id)) := by
  have hkeeps : ∀ host, ((st.g.links host).length < c.maxLinks ∨
      (spare newer ids st.g st.led id host).isSome) →
      Keeps newer ids st.g st.led id host
        (withLink newer ids c.maxLinks st.g st.led id host) := by
    intro host h
    by_cases hlt : (st.g.links host).length < c.maxLinks
    · simp only [withLink, hlt, ite_true]
      refine ⟨by simp, fun y hy => ?_, fun z _ hz => ?_⟩
      · rcases List.mem_append.mp hy with hy | hy
        · exact .inr hy
        · exact .inl (by simpa using hy)
      · simp only [leads] at hz ⊢
        rw [List.flatMap_append]
        exact List.mem_append_left _ hz
    · obtain ⟨new, hnew⟩ := Option.isSome_iff_exists.mp (h.resolve_left hlt)
      simp only [withLink, hlt, ite_false, hnew, Option.getD_some]
      exact spare_spec hnew
  simp only [hostOf]
  split
  · rename_i host heq
    exact ⟨by simpa using (List.mem_filter.mp (List.mem_of_find?_eq_some heq)).2,
      hkeeps host (.inl (by simpa using List.find?_some heq))⟩
  · cases heq : ((c.near st.g id).filter fun x => decide (x ∈ marked e st.led)).find?
        fun host => (spare newer ids st.g st.led id host).isSome with
    | some host =>
      exact ⟨by simpa using (List.mem_filter.mp (List.mem_of_find?_eq_some heq)).2,
        hkeeps host (.inr (by simpa using List.find?_some heq))⟩
    | none =>
      cases hm : marked e st.led with
      | nil => simp [marked] at hm
      | cons last rest =>
        refine ⟨by simp, hkeeps last ?_⟩
        by_cases hlt : (st.g.links last).length < c.maxLinks
        · exact .inl hlt
        · exact .inr (last_spare c.hasRoom ht id last (by simp [hm]) hlt)

/-- What the walk keeps true between two steps. -/
structure Ok (newer : Stack) (ids : List EntityId) (e : EntityId) (st : St) : Prop where
  tree : Tree newer ids st.g e st.led
  closed : Closed newer ids st.g e st.led []

theorem start_ok (g : Graph) (e : EntityId) (he : live newer ids g e = true) :
    Ok newer ids e (start newer ids g e) := by
  have h := markFrom_spec (newer := newer) (ids := ids) g e [] [e] he (by simp [marked])
    (fun h hm hn => absurd hm (by simpa [marked] using hn))
  exact ⟨h.1, h.2.1⟩

/-- One link to a live record not marked yet, then marking from it. -/
theorem link_ok {g : Graph} {e : EntityId} {led : Pairs} {id host : EntityId}
    {links : List EntityId} (ht : Tree newer ids g e led) (hc : Closed newer ids g e led [])
    (hid : live newer ids g id = true) (hnew : id ∉ marked e led) (hh : host ∈ marked e led)
    (hk : Keeps newer ids g led id host links) :
    let g' := setLinks g host links
    let led' := markFrom newer ids g' e ((id, host) :: led) [id]
    Tree newer ids g' e led' ∧ Closed newer ids g' e led' [] ∧ id ∈ marked e led' ∧
      ∀ x ∈ marked e led, x ∈ marked e led' := by
  intro g' led'
  have hhl := tree_live ht host hh
  have hleads := leads_setLinks (newer := newer) (ids := ids) links hhl
  have hhop : hop newer ids g id = [id] := by simp [hop, hid]
  have htree : Tree newer ids g' e ((id, host) :: led) := by
    refine ⟨hnew, hh, ?_, tree_congr ht (tree_live ht e (entry_marked e led)) fun p hp => ?_⟩
    · rw [hleads, ite_eq_left rfl, List.mem_flatMap]
      exact ⟨id, hk.1, by simp [hhop]⟩
    · rw [hleads]
      split
      · rename_i heq
        have hpair := (tree_pair ht p hp).2
        rw [heq] at hpair
        exact hk.2.2 p.1 (by rw [← heq]; exact hp) hpair
      · exact (tree_pair ht p hp).2
  have hclosed : Closed newer ids g' e ((id, host) :: led) [id] := by
    intro h hm hn z hz
    rw [marked_cons] at hm ⊢
    have hm : h ∈ marked e led := by
      rcases List.mem_cons.mp hm with rfl | hm
      · simp at hn
      · exact hm
    rw [hleads] at hz
    split at hz
    · rename_i heq
      subst heq
      obtain ⟨y, hy, hzy⟩ := List.mem_flatMap.mp hz
      rcases hk.2.1 y hy with rfl | hy
      · rw [hhop] at hzy; simp at hzy; simp [hzy]
      · exact List.mem_cons_of_mem _
          (hc h hm (by simp) z (List.mem_flatMap.mpr ⟨y, hy, hzy⟩))
    · exact List.mem_cons_of_mem _ (hc h hm (by simp) z hz)
  obtain ⟨r1, r2, r3⟩ := markFrom_spec g' e ((id, host) :: led) [id] htree
    (by simp [marked_cons]) hclosed
  exact ⟨r1, r2, r3 id (by simp [marked_cons]),
    fun x hx => r3 x (by rw [marked_cons]; exact List.mem_cons_of_mem _ hx)⟩

theorem linkTo_spec (c : Choice) {e : EntityId} {st : St} (h : Ok newer ids e st)
    (id : EntityId) (hid : live newer ids st.g id = true) (hnew : id ∉ marked e st.led) :
    let st' := linkTo newer ids c e st id
    Ok newer ids e st' ∧ st'.g.entry = st.g.entry ∧ st'.g.entryPoint = st.g.entryPoint ∧
      id ∈ marked e st'.led ∧ ∀ x ∈ marked e st.led, x ∈ marked e st'.led := by
  obtain ⟨hh, hk⟩ := hostOf_spec c h.tree id
  obtain ⟨h1, h2, h3, h4⟩ := link_ok h.tree h.closed hid hnew hh hk
  exact ⟨⟨h1, h2⟩, rfl, rfl, h3, h4⟩

/-- Every id in turn: each is marked at the end, and no entry changed. -/
theorem steps_spec (c : Choice) {e : EntityId} (todo : List EntityId) {st : St}
    (h : Ok newer ids e st) (hl : ∀ x ∈ todo, live newer ids st.g x = true) :
    let st' := todo.foldl (step newer ids c e) st
    Ok newer ids e st' ∧ st'.g.entry = st.g.entry ∧ st'.g.entryPoint = st.g.entryPoint ∧
      (∀ x ∈ marked e st.led, x ∈ marked e st'.led) ∧ ∀ x ∈ todo, x ∈ marked e st'.led := by
  induction todo generalizing st with
  | nil => exact ⟨h, rfl, rfl, fun _ h => h, by simp⟩
  | cons id todo ih =>
    have hstep : Ok newer ids e (step newer ids c e st id) ∧
        (step newer ids c e st id).g.entry = st.g.entry ∧
        (step newer ids c e st id).g.entryPoint = st.g.entryPoint ∧
        id ∈ marked e (step newer ids c e st id).led ∧
        ∀ x ∈ marked e st.led, x ∈ marked e (step newer ids c e st id).led := by
      unfold step
      split
      · rename_i hm; exact ⟨h, rfl, rfl, hm, fun _ h => h⟩
      · rename_i hm; exact linkTo_spec c h id (hl id (by simp)) hm
    obtain ⟨h1, h2, h3, h4, h5⟩ := hstep
    have hl' : ∀ x ∈ todo, live newer ids (step newer ids c e st id).g x = true := by
      intro x hx
      have := hl x (by simp [hx])
      simpa only [live, isLive, met, h2] using this
    obtain ⟨r1, r2, r3, r4, r5⟩ := ih h1 hl'
    refine ⟨r1, r2.trans h2, r3.trans h3, fun x hx => r4 x (h5 x hx), fun x hx => ?_⟩
    rcases List.mem_cons.mp hx with rfl | hx
    · exact r4 _ h4
    · exact r5 x hx

/-! ## The walk -/

/-- What a search with no bound on its list meets from `e`: live links, and a dead id's in one hop. -/
inductive Found (newer : Stack) (ids : List EntityId) (g : Graph) (e : EntityId) : EntityId → Prop
  | entry : Found newer ids g e e
  | led (x z : EntityId) : Found newer ids g e x → z ∈ leads newer ids g x → Found newer ids g e z

theorem tree_found {g : Graph} {e : EntityId} {led : Pairs} (h : Tree newer ids g e led) :
    ∀ x ∈ marked e led, Found newer ids g e x := by
  induction led with
  | nil => intro x hx; simp only [marked, List.map_nil, List.nil_append, List.mem_singleton] at hx
           exact hx ▸ .entry
  | cons p led ih =>
    obtain ⟨z, host⟩ := p
    intro x hx
    rcases List.mem_cons.mp hx with rfl | hx
    · exact .led host _ (ih h.2.2.2 host h.2.1) h.2.2.1
    · exact ih h.2.2.2 x hx

/-- Whatever graphs are newer than main, the walk changes no entry, and its entry point, a live
    record, leads to every live record. -/
theorem walk_found (newer : Stack) (ids : List EntityId) (c : Choice) (g : Graph) :
    (∀ x, (walk newer ids c g).entry x = g.entry x) ∧
      ∀ x, live newer ids g x = true → ∃ e, (walk newer ids c g).entryPoint = some e ∧
        live newer ids g e = true ∧ Found newer ids (walk newer ids c g) e x := by
  unfold walk
  split
  · rename_i hnone
    refine ⟨fun _ => rfl, fun x hx => ?_⟩
    obtain ⟨e, _, he⟩ := c.entry_mem g (ids.filter (live newer ids g))
      (List.ne_nil_of_mem (List.mem_filter.mpr ⟨live_mem newer ids hx, hx⟩))
    simp [hnone] at he
  · rename_i e he
    by_cases hempty : ids.filter (live newer ids g) = []
    · -- No live record: the walk has nothing to do, whatever the entry point.
      have hno : ∀ x, live newer ids g x = false := fun x => by
        cases hx : live newer ids g x with
        | false => rfl
        | true =>
          have := List.mem_filter.mpr ⟨live_mem newer ids hx, hx⟩
          simp [hempty] at this
      have hsame : ∀ x, live newer ids
          { g with entryPoint := some e, links := c.relinked g } x = live newer ids g x :=
        fun _ => rfl
      have hfil : ids.filter (live newer ids
          { g with entryPoint := some e, links := c.relinked g }) = [] := hempty
      refine ⟨fun x => ?_, fun x hx => by simp [hno x] at hx⟩
      simp [hfil, start]
    · obtain ⟨e', hmem, he'⟩ := c.entry_mem g _ hempty
      rw [he] at he'
      cases he'
      have hel : live newer ids g e = true := (List.mem_filter.mp hmem).2
      generalize hg : ({ g with entryPoint := some e, links := c.relinked g } : Graph) = g1
      have hentry : g1.entry = g.entry := by rw [← hg]
      have hpoint : g1.entryPoint = some e := by rw [← hg]
      have hlive : ∀ x, live newer ids g1 x = live newer ids g x := fun x => by
        simp only [live, isLive, met, hentry]
      have hok := start_ok g1 e ((hlive e).trans hel)
      simp only
      generalize hleft : (ids.filter (live newer ids g1)).filter
        (fun x => decide (x ∉ marked e (start newer ids g1 e).led)) = left
      have hleftLive : ∀ x ∈ left.filter (c.stranded g1) ++
          left.filter (fun x => !c.stranded g1 x),
          live newer ids (start newer ids g1 e).g x = true := by
        intro x hx
        have hx : x ∈ left := by
          rcases List.mem_append.mp hx with h | h <;> exact (List.mem_filter.mp h).1
        rw [← hleft] at hx
        exact (List.mem_filter.mp (List.mem_filter.mp hx).1).2
      obtain ⟨r1, r2, r3, r4, r5⟩ := steps_spec c _ hok hleftLive
      refine ⟨fun x => (congrFun r2 x).trans (congrFun hentry x), fun x hx => ?_⟩
      refine ⟨e, r3.trans hpoint, hel, tree_found r1.tree x ?_⟩
      by_cases hm : x ∈ marked e (start newer ids g1 e).led
      · exact r4 x hm
      · refine r5 x ?_
        have hx' : x ∈ left := by
          rw [← hleft]
          exact List.mem_filter.mpr
            ⟨List.mem_filter.mpr ⟨live_mem newer ids hx, (hlive x).trans hx⟩, by simpa using hm⟩
        cases hs : c.stranded g1 x
        · exact List.mem_append_right _ (List.mem_filter.mpr ⟨hx', by simp [hs]⟩)
        · exact List.mem_append_left _ (List.mem_filter.mpr ⟨hx', hs⟩)

theorem reach_snoc {g : Graph} {a b z : EntityId} (h : Reach g a b) (hz : z ∈ g.links b)
    (hr : g.entry z = some .record) : Reach g a z := by
  induction h with
  | refl x => exact .step x z z hz hr (.refl z)
  | step x y w hy hyr _ ih => exact .step x y z hy hyr (ih hz)

/-- With no newer graph and no tombstone, no id is dead: what a search meets is `Reach`. -/
theorem found_reach {g : Graph} {e x : EntityId} (ht : ∀ x, g.entry x ≠ some .tombstone)
    (h : Found [] ids g e x) : Reach g e x := by
  induction h with
  | entry => exact .refl e
  | led x z _ hz ih =>
    obtain ⟨y, hy, hzy⟩ := List.mem_flatMap.mp hz
    unfold hop at hzy
    split at hzy
    · rename_i hl
      simp only [List.mem_singleton] at hzy
      subst hzy
      simp only [live, Bool.and_eq_true] at hl
      exact reach_snoc ih hy ((isLive_iff [] g z).mp hl.2).1
    · split at hzy
      · rename_i hd
        exfalso
        cases hent : g.entry y with
        | none => simp [met, hent] at hd
        | some entry =>
          cases entry with
          | record => simp [met, hent] at hd
          | tombstone => exact ht y hent
      · cases hzy

/-- #4318's claim, whatever the walk picks. -/
theorem walk_connects (c : Choice) : WalkConnects (walk [] (List.range (2 ^ 64)) c) := by
  intro g hfit ht
  obtain ⟨hentry, hfound⟩ := walk_found [] (List.range (2 ^ 64)) c g
  refine ⟨hentry, fun x => by rw [hentry]; exact ht x, fun x hx => ?_⟩
  rw [hentry] at hx
  have hlt : x < 2 ^ 64 := Nat.lt_of_not_le fun hle => by simp [hfit x hle] at hx
  have hl : live [] (List.range (2 ^ 64)) g x = true := by
    simp only [live, Bool.and_eq_true, List.contains_iff_mem, List.mem_range]
    exact ⟨hlt, (isLive_iff [] g x).mpr ⟨hx, by simp⟩⟩
  obtain ⟨e, he, hel, hf⟩ := hfound x hl
  simp only [live, Bool.and_eq_true] at hel
  refine ⟨e, he, by rw [hentry]; exact ((isLive_iff [] g e).mp hel.2).1, found_reach ?_ hf⟩
  exact fun y => by rw [hentry]; exact ht y

end Proofs

/-! ## Not covered -/

-- RUST graph/src/index/falkordb/vector/reachability.rs `GraphWriter::near` [NOT COVERED] a search by f32 distances, `Choice.near`: the claim holds whatever it meets; tested by every_live_record_is_found_after_the_walk

end VectorIndex.Reachability
