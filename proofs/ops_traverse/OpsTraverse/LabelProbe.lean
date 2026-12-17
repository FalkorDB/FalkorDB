/-
# #4306: `LabelProbe` ("does this node have all of these labels?")

| here | there (`runtime/ops/label_probe.rs`) |
| --- | --- |
| `Probe`, `new` | `struct LabelProbe`, `LabelProbe::new` |
| `atEpoch`      | `LabelProbe::at_epoch` |
| `test`         | `LabelProbe::test` |
| `lookup`       | `LabelProbe::lookup` |
| `buildIfWorth` | `LabelProbe::build_if_worth_it` |

The graph is seen through `GView`: `has n l` is `node_has_label_id` (the node-labels matrix),
`nodesOf l` is `label_node_ids` (the label's own matrix, graph_queries
`GQ.mem_labelNodeIds`), `count` is `label_node_count_by_idx`. The two agree (`Cons`, graph_queries
`GQ.LabCons`). The bitmap is modelled by the set of ids whose bit is set: bit `id % 64` of word
`id / 64` is one bit per id, and an id past the end reads as unset.

Proven: every `test` answers "has every label" (`test_eq`) and keeps the bitmap exact
(`test_valid`), whatever the cost heuristic decides; `atEpoch` makes a probe exact for the graph
of the new epoch (`atEpoch_valid`), and the epoch moves on every graph change (runtime_core
`QueryGraph.epoch_same_iff`).
-/
namespace OpsTraverse.LabelProbe

structure GView where
  has : Nat → Nat → Bool
  count : Nat → Nat
  cap : Nat
  nodesOf : Nat → List Nat

/-- `labels_matices[l]` and the node-labels matrix agree (`GQ.LabCons`). -/
def Cons (G : GView) : Prop := ∀ l n, n ∈ G.nodesOf l ↔ G.has n l = true

def allHas (G : GView) (labels : List Nat) (n : Nat) : Bool := labels.all (G.has n)

structure Probe where
  labels : List Nat
  checks : Nat
  nextLook : Nat
  bitmap : Option (List Nat)
  epoch : Nat

def CHECKS_PER_LOOK : Nat := 1024
def CHECK_COST : Nat := 32
def NODE_COST : Nat := 4

-- RUST graph/src/runtime/ops/label_probe.rs `LabelProbe::new` [PROVEN] LabelProbe.new: new_valid
def new (labels : List Nat) (epoch : Nat) : Probe := ⟨labels, 0, CHECKS_PER_LOOK, none, epoch⟩

/-- The bitmap, when there is one, is exactly the nodes with every label. -/
def Valid (G : GView) (p : Probe) : Prop :=
  ∀ bm, p.bitmap = some bm → ∀ n, n ∈ bm ↔ allHas G p.labels n = true

theorem new_valid (G : GView) (ls : List Nat) (e : Nat) : Valid G (new ls e) := by
  intro bm h; simp [new] at h

-- RUST graph/src/runtime/ops/label_probe.rs `LabelProbe::at_epoch` [PROVEN] LabelProbe.atEpoch: atEpoch_valid, atEpoch_labels
def atEpoch (p : Probe) (e : Nat) : Probe :=
  if p.epoch ≠ e then { p with epoch := e, checks := 0, nextLook := CHECKS_PER_LOOK, bitmap := none }
  else p

/-- `Gat e` is the graph while the runtime is in epoch `e`. A probe exact for the graph of its
own epoch is, after `at_epoch e`, exact for the graph of `e`. -/
theorem atEpoch_valid (Gat : Nat → GView) (p : Probe) (e : Nat) (h : Valid (Gat p.epoch) p) :
    Valid (Gat e) (atEpoch p e) ∧ (atEpoch p e).epoch = e := by
  unfold atEpoch
  by_cases he : p.epoch = e
  · subst he; simp [h]
  · simp only [he, ne_eq, not_false_eq_true, ite_true, and_true]
    intro bm hb; simp at hb

theorem atEpoch_labels (p : Probe) (e : Nat) : (atEpoch p e).labels = p.labels := by
  unfold atEpoch; split <;> rfl

/-- `min_by_key` of the label sizes: the first smallest. -/
def minLab (G : GView) : List Nat → Option Nat
  | [] => none
  | l :: t => match minLab G t with
    | none => some l
    | some m => if G.count m < G.count l then some m else some l

theorem minLab_mem (G : GView) : ∀ (ls : List Nat) (m : Nat), minLab G ls = some m → m ∈ ls
  | [], _, h => by simp [minLab] at h
  | l :: t, m, h => by
    unfold minLab at h
    cases ht : minLab G t with
    | none => simp [ht] at h; simp [h]
    | some m' =>
      simp only [ht] at h
      split at h
      · cases h; exact List.mem_cons_of_mem _ (minLab_mem G t m ht)
      · cases h; simp

theorem minLab_none (G : GView) (ls : List Nat) (h : minLab G ls = none) : ls = [] := by
  cases ls with
  | nil => rfl
  | cons l t =>
    unfold minLab at h
    cases hm : minLab G t with
    | none => simp [hm] at h
    | some m => simp only [hm] at h; split at h <;> simp at h

/-- The bitmap read from the smallest label: its nodes that have all the other labels. -/
def buildBitmap (G : GView) (labels : List Nat) (sm : Nat) : List Nat :=
  (G.nodesOf sm).filter fun n => labels.all fun l => l == sm || G.has n l

theorem mem_buildBitmap (G : GView) (hc : Cons G) (labels : List Nat) (sm : Nat)
    (hsm : sm ∈ labels) (n : Nat) : n ∈ buildBitmap G labels sm ↔ allHas G labels n = true := by
  simp only [buildBitmap, List.mem_filter, List.all_eq_true, Bool.or_eq_true, beq_iff_eq, allHas,
    hc sm n]
  constructor
  · rintro ⟨h0, h1⟩ l hl
    rcases h1 l hl with h | h
    · subst h; exact h0
    · exact h
  · intro h; exact ⟨h sm hsm, fun l hl => Or.inr (h l hl)⟩

-- RUST graph/src/runtime/ops/label_probe.rs `LabelProbe::build_if_worth_it` [PROVEN] LabelProbe.buildIfWorth: buildIfWorth_valid (whatever the cost test decides, a bitmap it builds is exact), buildIfWorth_labels
def buildIfWorth (G : GView) (p : Probe) : Probe :=
  match minLab G p.labels with
  | none => p
  | some sm =>
    if p.checks * CHECK_COST <
        G.cap + G.count sm * (NODE_COST + (p.labels.length - 1) * CHECK_COST) then p
    else { p with bitmap := some (buildBitmap G p.labels sm) }

theorem buildIfWorth_labels (G : GView) (p : Probe) : (buildIfWorth G p).labels = p.labels := by
  unfold buildIfWorth; split
  · rfl
  · split <;> rfl

theorem buildIfWorth_valid (G : GView) (hc : Cons G) (p : Probe) (h : Valid G p) :
    Valid G (buildIfWorth G p) := by
  unfold buildIfWorth
  split
  · exact h
  · rename_i sm hm
    split
    · exact h
    · intro bm hb n
      simp only [Option.some.injEq] at hb; subst hb
      exact mem_buildBitmap G hc p.labels sm (minLab_mem G _ _ hm) n

/-- Labels looked up for `n`: up to and including the first it does not have. -/
def countChecks (G : GView) (n : Nat) : List Nat → Nat
  | [] => 0
  | l :: t => 1 + if G.has n l then countChecks G n t else 0

-- RUST graph/src/runtime/ops/label_probe.rs `LabelProbe::lookup` [PROVEN] LabelProbe.lookup: lookup_eq, lookup_valid
def lookup (G : GView) (p : Probe) (n : Nat) : Bool × Probe :=
  let p1 := if p.checks ≥ p.nextLook
    then buildIfWorth G { p with nextLook := p.checks + CHECKS_PER_LOOK } else p
  (allHas G p1.labels n, { p1 with checks := p1.checks + countChecks G n p1.labels })

theorem lookup_eq (G : GView) (p : Probe) (n : Nat) :
    (lookup G p n).1 = allHas G p.labels n ∧ (lookup G p n).2.labels = p.labels := by
  unfold lookup
  split <;> simp [buildIfWorth_labels]

theorem lookup_valid (G : GView) (hc : Cons G) (p : Probe) (n : Nat) (h : Valid G p) :
    Valid G (lookup G p n).2 := by
  unfold lookup
  split
  · have := buildIfWorth_valid G hc { p with nextLook := p.checks + CHECKS_PER_LOOK } h
    intro bm hb; exact this bm hb
  · intro bm hb; exact h bm hb

-- RUST graph/src/runtime/ops/label_probe.rs `LabelProbe::test` [PROVEN] LabelProbe.test: test_eq (= every label: node_has_label_id for each), test_valid, test_labels
def test (G : GView) (p : Probe) (n : Nat) : Bool × Probe :=
  if p.labels = [] then (true, p) else
  match p.bitmap with
  | some bm => (decide (n ∈ bm), p)
  | none => lookup G p n

theorem test_labels (G : GView) (p : Probe) (n : Nat) : (test G p n).2.labels = p.labels := by
  unfold test; split
  · rfl
  · split
    · rfl
    · exact (lookup_eq G p n).2

/-- **The probe answers "has every label"**, by bitmap or by lookup. -/
theorem test_eq (G : GView) (p : Probe) (n : Nat) (h : Valid G p) :
    (test G p n).1 = allHas G p.labels n := by
  unfold test
  split
  · rename_i he; simp [he, allHas]
  · split
    · rename_i bm hb
      simp only
      have := h bm hb n
      by_cases hm : n ∈ bm
      · simp [hm, this.1 hm]
      · cases ha : allHas G p.labels n
        · simp [hm]
        · exact absurd (this.2 ha) hm
    · exact (lookup_eq G p n).1

theorem test_valid (G : GView) (hc : Cons G) (p : Probe) (n : Nat) (h : Valid G p) :
    Valid G (test G p n).2 := by
  unfold test
  split
  · exact h
  · split
    · exact h
    · exact lookup_valid G hc p n h

/-- A run of tests (one `at_epoch`, then a scan) answers each node as "has every label". -/
def testAll (G : GView) (p : Probe) : List Nat → List Bool × Probe
  | [] => ([], p)
  | n :: t =>
    let (b, p') := test G p n
    let (bs, p'') := testAll G p' t
    (b :: bs, p'')

theorem testAll_eq (G : GView) (hc : Cons G) :
    ∀ (ns : List Nat) (p : Probe), Valid G p →
      (testAll G p ns).1 = ns.map (allHas G p.labels) ∧ Valid G (testAll G p ns).2
  | [], p, h => ⟨rfl, h⟩
  | n :: t, p, h => by
    have ih := testAll_eq G hc t (test G p n).2 (test_valid G hc p n h)
    simp only [testAll, List.map_cons]
    rw [test_labels] at ih
    exact ⟨by rw [ih.1, test_eq G p n h], ih.2⟩

end OpsTraverse.LabelProbe
