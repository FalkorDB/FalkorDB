import VectorIndex.Statements

/-!
# The graphs of a vector index, for membership and reachability

The Lean definitions of #4313, copied unchanged: one graph's entries and links, the stack of
graphs a query searches, and what a built index keeps true. The claims of the pull requests
after #4313 are stated over them.
-/

namespace VectorIndex4030

/-- One graph's entry for an id: a record, or a tombstone. A graph whose tombstone set
    holds x reads as a tombstone for x, even while x's record keeps its links. -/
inductive Entry where
  | record
  | tombstone
deriving DecidableEq

/-- One Vamana graph, for membership and reachability (`VectorSearchGraph`). -/
structure Graph where
  entry : EntityId → Option Entry
  links : EntityId → List EntityId
  entryPoint : Option EntityId

/-- The graphs a query searches, newest first: W, the frozen graphs, the open P, the
    sealed Ps, main last. -/
abbrev Stack := List Graph

/-- The newest graph with an entry for x decides. -/
def newest : Stack → EntityId → Option Entry
  | [], _ => none
  | g :: gs, x => (g.entry x).orElse fun _ => newest gs x

/-- x is live when its newest entry is a record (#4030's `held`). -/
def Live (s : Stack) (x : EntityId) : Prop := newest s x = some .record

/-- z is reachable from x in g, through records only. -/
inductive Reach (g : Graph) : EntityId → EntityId → Prop
  | refl (x) : Reach g x x
  | step (x y z) : y ∈ g.links x → g.entry y = some .record → Reach g y z → Reach g x z

/-- Main's shape when it is the only graph: no tombstone, and every record reachable from
    the entry point, itself a record. -/
def Connected (g : Graph) : Prop :=
  (∀ x, g.entry x ≠ some .tombstone) ∧ ∀ x, g.entry x = some .record →
    ∃ e, g.entryPoint = some e ∧ g.entry e = some .record ∧ Reach g e x

/-- Main's shape under `newer`, the graphs newer than it: no tombstone, and main leads to
    each of its records that no newer graph has an entry for, from its entry point, itself a
    record. With no newer graph it is `Connected`. -/
def ConnectedUnder (newer : Stack) (g : Graph) : Prop :=
  (∀ x, g.entry x ≠ some .tombstone) ∧ ∀ x, g.entry x = some .record → newest newer x = none →
    ∃ e, g.entryPoint = some e ∧ g.entry e = some .record ∧ Reach g e x

/-- The Rust engine's model: #4030's `Engine`, plus each version's graphs. -/
structure Model extends Engine where
  stack : V → Stack

/-- What a built index keeps true (L1, and L3's main): the live ids are `expected`, and
    main, the last graph, leads to each of its records that no newer graph has an entry
    for. -/
def Holds (M : Model) (o : Options) (v : M.V) : Prop :=
  (∀ x, Live (M.stack v) x ↔ x ∈ M.expected o v) ∧
    ∃ g, (M.stack v).getLast? = some g ∧ ConnectedUnder (M.stack v).dropLast g

theorem Connected.under {g : Graph} (h : Connected g) (newer : Stack) : ConnectedUnder newer g :=
  ⟨h.1, fun x hx _ => h.2 x hx⟩

theorem ConnectedUnder.alone {g : Graph} (h : ConnectedUnder [] g) : Connected g :=
  ⟨h.1, fun x hx => h.2 x hx rfl⟩

/-- Main stays so under other newer graphs, if no id lost its entry in them. -/
theorem ConnectedUnder.mono {newer newer' : Stack} {g : Graph} (h : ConnectedUnder newer g)
    (hids : ∀ x, newest newer' x = none → newest newer x = none) : ConnectedUnder newer' g :=
  ⟨h.1, fun x hx hn => h.2 x hx (hids x hn)⟩

end VectorIndex4030
