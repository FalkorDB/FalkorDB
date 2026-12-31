import GraphQueries.Schema
/-!
# `LabelProbe` (`runtime/ops/label_probe.rs`, #4381): a cached "has every label" check

`CondTraverseOp` asks whether an endpoint has all of a pattern's labels. Since #4381 it asks a
`LabelProbe`, which answers by `node_has_label_id` lookups until they have cost about what reading
the smallest label would, then reads that label once into a bitmap. The CT models
(`CondTraverse`, `UnionGlue`, `CTGlue.buildState`) keep the label-id lists (`fwdSrc`, …) the probe
wraps and abstract the check itself; this file proves the probe answers it exactly.

| here | there |
| --- | --- |
| `labelNodeIds` | `Graph::label_node_ids` (graph.rs): the rows of `labels_matices[label]` (`none`: index panic) |
| `Probe`, `new` | `LabelProbe`, `LabelProbe::new` |
| `atEpoch` | `LabelProbe::at_epoch` |
| `test`, `lookup`, `allCount` | `LabelProbe::test`, `lookup` (the `checks` counting `all`) |
| `countsOf`, `minByKey`, `build` | `build_if_worth_it` (`map(label_node_count_by_idx).min_by_key`, the cost test, the bitmap read) |

`R = Option`: `none` is a panic (an out-of-range `labels_matices` / bitmap index). The bitmap is
`(words, bit)`: `bitmap.get(id / 64).is_some_and(bit)` is `id / 64 < words && bit id`. u64 counters
are `Nat`: the cost product could wrap only for a label of ~2^59 nodes, and the cost test only
decides *when* the bitmap is built, never what it answers (`build_valid` holds for any outcome).

Proven: with no bitmap the answer is exactly the `all(node_has_label_id)` the code had before #4381
(`test_noBitmap`), unconditionally. A bitmap is `Valid` (it answers that same check for every node)
when built from a graph whose label matrices agree with its node-labels matrix and whose labelled
ids are below `node_cap` (`Sync`, maintained by graph.rs's label writers, which set both): `build_valid`,
`build_total`; so `test` always answers the all-labels check (`test_spec`) and never panics
(`test_total`). The epoch protocol: `new` starts valid (`new_valid`), and `at_epoch` drops a bitmap
from another epoch (`atEpoch_moved`) and is the identity in the same one (`atEpoch_same`): a bitmap
survives only while `Runtime::mutation_epoch` has not moved, i.e. no `graph_mut` ran
(`RuntimeCore.QG.graphMut_epoch`), so it is `Valid` for the graph the CT reads.
-/
namespace OpsTraverse.LabelProbe
open GQ

variable {V : Type}

/-! ## `Graph::label_node_ids` -/

-- RUST graph/src/graph/graph.rs `Graph::label_node_ids` [PROVEN] LabelProbe.labelNodeIds: labelNodeIds_spec, mem_labelNodeIds
/-- `labels_matices[label].iter(0, u64::MAX).map(|(node, _)| node)`. -/
def labelNodeIds (g : G V) (l : Nat) : Option (List Nat) :=
  g.labelMs[l]?.map fun m => (m.rowsFrom 0).map (·.1)

theorem labelNodeIds_spec (g : G V) (l : Nat) :
    labelNodeIds g l = g.labelMs[l]?.map fun m => m.ents.map (·.1) := by
  have hf : ∀ es : List (Nat × Nat), es.filter (fun _ => true) = es := by
    intro es; induction es <;> simp_all [List.filter]
  unfold labelNodeIds Mat.rowsFrom
  cases g.labelMs[l]? <;> simp [hf]

theorem mem_labelNodeIds {g : G V} {l : Nat} {m : Mat} {ns : List Nat}
    (hm : g.labelMs[l]? = some m) (h : labelNodeIds g l = some ns) (n : Nat) :
    n ∈ ns ↔ ∃ c, (n, c) ∈ m.ents := by
  rw [labelNodeIds_spec, hm] at h
  simp only [Option.map_some, Option.some.injEq] at h
  subst h
  simp

/-! ## The probe -/

def checksPerLook : Nat := 1024
def checkCost : Nat := 32
def nodeCost : Nat := 4

structure Probe where
  labels : List Nat
  checks : Nat
  nextLook : Nat
  /-- `(words, bit)`: `Vec<u64>` of `words` words; `bit i` is bit `i`. -/
  bitmap : Option (Nat × (Nat → Bool))
  epoch : Nat

-- RUST graph/src/runtime/ops/label_probe.rs `LabelProbe::new` [PROVEN] LabelProbe.new: new_valid, new_labels
def new (labels : List Nat) (epoch : Nat) : Probe :=
  ⟨labels, 0, checksPerLook, none, epoch⟩

-- RUST graph/src/runtime/ops/label_probe.rs `LabelProbe::at_epoch` [PROVEN] LabelProbe.atEpoch: atEpoch_moved, atEpoch_same, atEpoch_valid
def atEpoch (e : Nat) (p : Probe) : Probe :=
  if p.epoch ≠ e then { p with epoch := e, checks := 0, nextLook := checksPerLook, bitmap := none }
  else p

/-- `labels.iter().all(|&l| { *checks += 1; g.node_has_label_id(node, l) })`. -/
def allCount (g : G V) (n : Nat) : List Nat → Nat → Bool × Nat
  | [], c => (true, c)
  | l :: ls, c => if nodeHasLabelId g n l then allCount g n ls (c + 1) else (false, c + 1)

/-- `labels.iter().map(|&l| (l, g.label_node_count_by_idx(l.0)))` (an out-of-range index panics). -/
def countsOf (g : G V) : List Nat → Option (List (Nat × Nat))
  | [] => some []
  | l :: ls =>
    match labelNodeCountByIdx g l, countsOf g ls with
    | some c, some cs => some ((l, c) :: cs)
    | _, _ => none

/-- `Iterator::min_by_key(|&(_, count)| count)`: the first minimum. -/
def minByKey : List (Nat × Nat) → Option (Nat × Nat)
  | [] => none
  | x :: xs => some (xs.foldl (fun a b => if b.2 < a.2 then b else a) x)

/-- The read in `build_if_worth_it`: `vec![0u64; words]`, then a bit for every node of the
smallest label that has the others (`bitmap[id / 64]` panics past the end). -/
def readBitmap (g : G V) (p : Probe) (smallest words : Nat) (ns : List Nat) : Option Probe :=
  if (ns.filter fun n => p.labels.all fun l => l == smallest || nodeHasLabelId g n l).all
      (fun n => decide (n / 64 < words)) then
    some { p with bitmap := some (words, fun i =>
      decide (i ∈ ns.filter fun n => p.labels.all fun l => l == smallest || nodeHasLabelId g n l)) }
  else none

-- RUST graph/src/runtime/ops/label_probe.rs `LabelProbe::build_if_worth_it` [CONDITIONAL] LabelProbe.build: build_valid, build_total, build_labels (hypothesis Sync: labels_matices agree with node_labels_matrix and labelled ids < node_cap, kept by graph.rs's label writers, not proved here)
def build (g : G V) (p : Probe) : Option Probe :=
  match countsOf g p.labels with
  | none => none
  | some cs =>
    match minByKey cs with
    | none => some p
    | some (smallest, count) =>
      -- `rows = g.node_cap()`, `others = labels.len() - 1`
      if p.checks * checkCost < g.nodeCap + count * (nodeCost + (p.labels.length - 1) * checkCost)
      then some p
      else
        match labelNodeIds g smallest with
        | none => none
        | some ns => readBitmap g p smallest ((g.nodeCap + 63) / 64) ns

/-- `lookup`'s first statement: every `CHECKS_PER_LOOK` checks, look again at building the bitmap. -/
def lookupPre (g : G V) (p : Probe) : Option Probe :=
  if p.checks ≥ p.nextLook then build g { p with nextLook := p.checks + checksPerLook } else some p

-- RUST graph/src/runtime/ops/label_probe.rs `LabelProbe::lookup` [CONDITIONAL] LabelProbe.lookup: test_noBitmap (exact, unconditional), test_spec, test_total (hypothesis Sync, via build_if_worth_it)
def lookup (g : G V) (p : Probe) (n : Nat) : Option (Bool × Probe) :=
  match lookupPre g p with
  | none => none
  | some p1 =>
    let r := allCount g n p1.labels p1.checks
    some (r.1, { p1 with checks := r.2 })

-- RUST graph/src/runtime/ops/label_probe.rs `LabelProbe::test` [CONDITIONAL] LabelProbe.test: test_noBitmap (exact, unconditional), test_spec (= all(node_has_label_id) for a Valid probe), test_total, test_labels (hypothesis Sync, via build_if_worth_it)
def test (g : G V) (p : Probe) (n : Nat) : Option (Bool × Probe) :=
  if p.labels.isEmpty then some (true, p)
  else
    match p.bitmap with
    | some (w, f) => some (decide (n / 64 < w) && f n, p)
    | none => lookup g p n

/-! ## What the probe answers -/

/-- The check the code made before #4381: `labels.iter().all(|&l| g.node_has_label_id(n, l))`. -/
def hasAll (g : G V) (labels : List Nat) (n : Nat) : Bool := labels.all fun l => nodeHasLabelId g n l

/-- A bitmap, if any, answers `hasAll` for every node. -/
def Valid (g : G V) (p : Probe) : Prop :=
  ∀ w f, p.bitmap = some (w, f) → ∀ n, (decide (n / 64 < w) && f n) = hasAll g p.labels n

/-- The label matrices agree with the node-labels matrix and labelled ids are below `node_cap`. -/
def Sync (g : G V) (labels : List Nat) : Prop :=
  ∀ l ∈ labels, ∃ m, g.labelMs[l]? = some m ∧
    (∀ n, (∃ c, (n, c) ∈ m.ents) ↔ nodeHasLabelId g n l = true) ∧
    (∀ n, nodeHasLabelId g n l = true → n < g.nodeCap)

theorem allCount_fst (g : G V) (n : Nat) :
    ∀ (ls : List Nat) (c : Nat), (allCount g n ls c).1 = ls.all fun l => nodeHasLabelId g n l
  | [], _ => rfl
  | l :: ls, c => by
    unfold allCount
    by_cases h : nodeHasLabelId g n l = true
    · simp [h, allCount_fst g n ls]
    · simp [h]

theorem countsOf_mem (g : G V) :
    ∀ (ls : List Nat) (cs : List (Nat × Nat)), countsOf g ls = some cs → ∀ x ∈ cs, x.1 ∈ ls
  | [], cs, h, x, hx => by simp [countsOf] at h; subst h; simp at hx
  | l :: ls, cs, h, x, hx => by
    unfold countsOf at h
    cases h1 : labelNodeCountByIdx g l <;> cases h2 : countsOf g ls <;> simp [h1, h2] at h
    subst h
    rcases List.mem_cons.1 hx with rfl | hx
    · simp
    · exact List.mem_cons_of_mem _ (countsOf_mem g ls _ h2 x hx)

theorem countsOf_some (g : G V) :
    ∀ ls : List Nat, Sync g ls → ∃ cs, countsOf g ls = some cs
  | [], _ => ⟨[], rfl⟩
  | l :: ls, hs => by
    obtain ⟨m, hm, _⟩ := hs l (List.mem_cons_self)
    obtain ⟨cs, hcs⟩ := countsOf_some g ls (fun l' h => hs l' (List.mem_cons_of_mem _ h))
    exact ⟨(l, m.nvals) :: cs, by simp [countsOf, labelNodeCountByIdx, hm, hcs]⟩

theorem foldl_min_mem :
    ∀ (xs : List (Nat × Nat)) (a : Nat × Nat),
      xs.foldl (fun a b => if b.2 < a.2 then b else a) a = a ∨
        xs.foldl (fun a b => if b.2 < a.2 then b else a) a ∈ xs
  | [], _ => Or.inl rfl
  | x :: xs, a => by
    simp only [List.foldl_cons]
    split
    · rcases foldl_min_mem xs x with h | h
      · exact Or.inr (by rw [h]; exact List.mem_cons_self)
      · exact Or.inr (List.mem_cons_of_mem _ h)
    · rcases foldl_min_mem xs a with h | h
      · exact Or.inl h
      · exact Or.inr (List.mem_cons_of_mem _ h)

theorem minByKey_mem {cs : List (Nat × Nat)} {x : Nat × Nat} (h : minByKey cs = some x) : x ∈ cs := by
  cases cs with
  | nil => simp [minByKey] at h
  | cons y ys =>
    simp only [minByKey, Option.some.injEq] at h
    subst h
    rcases foldl_min_mem ys y with h | h
    · rw [h]; exact List.mem_cons_self
    · exact List.mem_cons_of_mem _ h

/-- The smallest label is one of the probe's labels. -/
theorem build_smallest_mem {g : G V} {ls : List Nat} {cs : List (Nat × Nat)} {s c : Nat}
    (hc : countsOf g ls = some cs) (hm : minByKey cs = some (s, c)) : s ∈ ls :=
  countsOf_mem g ls cs hc (s, c) (minByKey_mem hm)

/-- The bitmap `build` reads answers `hasAll` for every node. -/
theorem bitmap_correct {g : G V} {labels ns : List Nat} {s : Nat} {m : Mat}
    (hsync : Sync g labels) (hs : s ∈ labels) (hm : g.labelMs[s]? = some m)
    (hns : labelNodeIds g s = some ns) (n : Nat) :
    (decide (n / 64 < (g.nodeCap + 63) / 64) &&
      decide (n ∈ ns.filter fun n => labels.all fun l => l == s || nodeHasLabelId g n l)) =
      hasAll g labels n := by
  obtain ⟨m', hm', hiff, hcap⟩ := hsync s hs
  rw [hm] at hm'
  cases hm'
  have hmem := mem_labelNodeIds hm hns
  cases hall : hasAll g labels n
  · -- not every label: `n` is not in the filtered set
    apply Bool.eq_false_iff.2
    intro h
    simp only [Bool.and_eq_true, decide_eq_true_eq, List.mem_filter, List.all_eq_true,
      Bool.or_eq_true, beq_iff_eq] at h
    obtain ⟨_, hn, hl⟩ := h
    have hsn : nodeHasLabelId g n s = true := (hiff n).1 ((hmem n).1 hn)
    have : hasAll g labels n = true := by
      simp only [hasAll, List.all_eq_true]
      intro l hl'
      rcases hl l hl' with rfl | h
      · exact hsn
      · exact h
    rw [hall] at this; cases this
  · have hl : ∀ l ∈ labels, nodeHasLabelId g n l = true := by
      simpa [hasAll, List.all_eq_true] using hall
    have hsn := hl s hs
    have hlt := hcap n hsn
    have hn : n ∈ ns := (hmem n).2 ((hiff n).2 hsn)
    simp only [Bool.and_eq_true, decide_eq_true_eq, List.mem_filter, List.all_eq_true,
      Bool.or_eq_true, beq_iff_eq]
    exact ⟨by omega, hn, fun l h => Or.inr (hl l h)⟩

theorem build_labels {g : G V} {p p' : Probe} (h : build g p = some p') : p'.labels = p.labels := by
  unfold build at h
  split at h
  · cases h
  · split at h
    · cases h; rfl
    · split at h
      · cases h; rfl
      · split at h
        · cases h
        · unfold readBitmap at h
          split at h
          · cases h; rfl
          · cases h

theorem build_valid {g : G V} {p p' : Probe} (hsync : Sync g p.labels) (hv : Valid g p)
    (h : build g p = some p') : Valid g p' := by
  unfold build at h
  split at h
  · cases h
  · rename_i cs hcs
    split at h
    · cases h; exact hv
    · rename_i s c hmin
      split at h
      · cases h; exact hv
      · split at h
        · cases h
        · rename_i ns hns
          unfold readBitmap at h
          split at h
          · cases h
            intro w f hb n
            simp only [Option.some.injEq, Prod.mk.injEq] at hb
            obtain ⟨rfl, rfl⟩ := hb
            have hs := build_smallest_mem hcs hmin
            obtain ⟨m, hm, _⟩ := hsync s hs
            exact bitmap_correct hsync hs hm hns n
          · cases h

/-- With `Sync` the bitmap read never panics. -/
theorem build_total {g : G V} (p : Probe) (hsync : Sync g p.labels) : build g p ≠ none := by
  obtain ⟨cs, hcs⟩ := countsOf_some g p.labels hsync
  unfold build
  rw [hcs]
  simp only
  split
  · simp
  · rename_i s c hmin
    split
    · simp
    · have hs := build_smallest_mem hcs hmin
      obtain ⟨m, hm, hiff, hcap⟩ := hsync s hs
      have hns : labelNodeIds g s = some ((m.rowsFrom 0).map (·.1)) := by simp [labelNodeIds, hm]
      rw [hns]
      simp only
      unfold readBitmap
      split
      · simp
      · rename_i hnot
        exfalso
        apply hnot
        simp only [List.all_eq_true, List.mem_filter, decide_eq_true_eq, and_imp]
        intro n hn _
        have hn' := (mem_labelNodeIds hm hns n).1 hn
        have := hcap n ((hiff n).1 hn')
        omega

/-! ## `test` -/

theorem lookupPre_spec {g : G V} {p p1 : Probe} (h : lookupPre g p = some p1) :
    p1.labels = p.labels ∧ (Sync g p.labels → Valid g p → Valid g p1) := by
  unfold lookupPre at h
  by_cases hc : p.checks ≥ p.nextLook
  · simp only [hc, ite_true] at h
    exact ⟨build_labels (p := { p with nextLook := p.checks + checksPerLook }) h,
      fun hs hv => build_valid (p := { p with nextLook := p.checks + checksPerLook }) hs
        (fun w f hb => hv w f hb) h⟩
  · simp only [hc, ite_false, Option.some.injEq] at h
    subst h
    exact ⟨rfl, fun _ hv => hv⟩

theorem lookup_spec {g : G V} {p p' : Probe} {n : Nat} {b : Bool} (h : lookup g p n = some (b, p')) :
    ∃ p1, lookupPre g p = some p1 ∧ b = hasAll g p1.labels n ∧ p'.labels = p1.labels ∧
      p'.bitmap = p1.bitmap := by
  unfold lookup at h
  cases hq : lookupPre g p with
  | none => simp [hq] at h
  | some p1 =>
    simp only [hq, Option.some.injEq, Prod.mk.injEq] at h
    obtain ⟨rfl, rfl⟩ := h
    exact ⟨p1, rfl, by rw [allCount_fst]; rfl, rfl, rfl⟩

theorem test_cases {g : G V} {p p' : Probe} {n : Nat} {b : Bool} (h : test g p n = some (b, p')) :
    (p.labels = [] ∧ b = true ∧ p' = p) ∨
      (∃ w f, p.bitmap = some (w, f) ∧ b = (decide (n / 64 < w) && f n) ∧ p' = p) ∨
      (p.bitmap = none ∧ lookup g p n = some (b, p')) := by
  unfold test at h
  by_cases he : p.labels.isEmpty = true
  · simp only [he, ite_true, Option.some.injEq, Prod.mk.injEq] at h
    obtain ⟨rfl, rfl⟩ := h
    exact Or.inl ⟨List.isEmpty_iff.1 he, rfl, rfl⟩
  · simp only [he] at h
    cases hb : p.bitmap with
    | none => simp only [hb] at h; exact Or.inr (Or.inr ⟨rfl, h⟩)
    | some wf =>
      obtain ⟨w, f⟩ := wf
      simp only [hb] at h
      obtain ⟨rfl, rfl⟩ := h
      exact Or.inr (Or.inl ⟨w, f, rfl, rfl, rfl⟩)

theorem test_labels {g : G V} {p p' : Probe} {n : Nat} {b : Bool} (h : test g p n = some (b, p')) :
    p'.labels = p.labels := by
  rcases test_cases h with ⟨_, _, rfl⟩ | ⟨_, _, _, _, rfl⟩ | ⟨_, hl⟩
  · rfl
  · rfl
  · obtain ⟨p1, hp1, _, hl', _⟩ := lookup_spec hl
    exact hl'.trans (lookupPre_spec hp1).1

/-- **Without a bitmap the answer is exactly the pre-#4381 check**, whatever the graph. -/
theorem test_noBitmap {g : G V} {p p' : Probe} {n : Nat} {b : Bool} (hb : p.bitmap = none)
    (h : test g p n = some (b, p')) : b = hasAll g p.labels n := by
  rcases test_cases h with ⟨he, rfl, _⟩ | ⟨_, _, hb', _, _⟩ | ⟨_, hl⟩
  · simp [hasAll, he]
  · rw [hb] at hb'; cases hb'
  · obtain ⟨p1, hp1, rfl, _, _⟩ := lookup_spec hl
    rw [(lookupPre_spec hp1).1]

/-- **`test` answers `all(node_has_label_id)`** and leaves a valid probe. -/
theorem test_spec {g : G V} {p p' : Probe} {n : Nat} {b : Bool} (hsync : Sync g p.labels)
    (hv : Valid g p) (h : test g p n = some (b, p')) : b = hasAll g p.labels n ∧ Valid g p' := by
  rcases test_cases h with ⟨he, rfl, rfl⟩ | ⟨w, f, hb, rfl, rfl⟩ | ⟨_, hl⟩
  · exact ⟨by simp [hasAll, he], hv⟩
  · exact ⟨hv w f hb n, hv⟩
  · obtain ⟨p1, hp1, rfl, hlab, hbm⟩ := lookup_spec hl
    obtain ⟨hl1, hv1⟩ := lookupPre_spec hp1
    refine ⟨by rw [hl1], fun w f hb => ?_⟩
    rw [hlab]
    exact hv1 hsync hv w f (hbm ▸ hb)

/-- With `Sync` a `test` never panics. -/
theorem test_total {g : G V} (p : Probe) (n : Nat) (hsync : Sync g p.labels) : test g p n ≠ none := by
  unfold test
  by_cases he : p.labels.isEmpty = true
  · simp [he]
  · simp only [he]
    cases hb : p.bitmap with
    | some wf => simp
    | none =>
      simp only
      unfold lookup
      cases hq : lookupPre g p with
      | some p1 => simp
      | none =>
        exfalso
        unfold lookupPre at hq
        by_cases hc : p.checks ≥ p.nextLook
        · simp only [hc, ite_true] at hq
          exact build_total { p with nextLook := p.checks + checksPerLook } hsync hq
        · simp [hc] at hq

/-! ## `new` and `at_epoch` -/

theorem new_valid (g : G V) (labels : List Nat) (e : Nat) : Valid g (new labels e) := by
  intro w f h; cases h

theorem new_labels (labels : List Nat) (e : Nat) :
    (new labels e).labels = labels ∧ (new labels e).bitmap = none ∧ (new labels e).epoch = e :=
  ⟨rfl, rfl, rfl⟩

/-- In another epoch the bitmap is dropped and the counters restart. -/
theorem atEpoch_moved (p : Probe) (e : Nat) (h : p.epoch ≠ e) :
    atEpoch e p = { p with epoch := e, checks := 0, nextLook := checksPerLook, bitmap := none } := by
  simp [atEpoch, h]

/-- In the same epoch nothing changes. -/
theorem atEpoch_same (p : Probe) : atEpoch p.epoch p = p := by simp [atEpoch]

/-- A probe whose bitmap is valid for the graph of its own epoch is valid for epoch `e`'s graph
after `at_epoch e`. -/
theorem atEpoch_valid (g : G V) (p : Probe) (e : Nat) (h : p.epoch = e → Valid g p) :
    Valid g (atEpoch e p) ∧ (atEpoch e p).labels = p.labels ∧ (atEpoch e p).epoch = e := by
  by_cases he : p.epoch = e
  · subst he; rw [atEpoch_same]; exact ⟨h rfl, rfl, rfl⟩
  · rw [atEpoch_moved p e he]
    exact ⟨fun w f hb => (by cases hb), rfl, rfl⟩

end OpsTraverse.LabelProbe
