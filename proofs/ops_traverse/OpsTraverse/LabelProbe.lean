import OpsTraverse.Basic
/-
# `LabelProbe` (#4401): `runtime/ops/label_probe.rs`

| here | there |
| --- | --- |
| `G`                      | what the probe reads of the graph: `node_has_label_id`, `label_node_count_by_idx`, `label_node_ids`, `node_cap` |
| `Probe`                  | `LabelProbe` (`bitmap` = the words count and the ids whose bit is set) |
| `new`, `atEpoch`, `test`, `lookup`, `buildIfWorth` | `LabelProbe::{new, at_epoch, test, lookup, build_if_worth_it}` |

`Option` is a panic (`None`): `bitmap[(id / 64) as usize]` on an id past `node_cap`.

The graph is fixed while a probe answers: `CondTraverseOp` rebuilds or re-epochs its probes whenever
`Runtime::mutation_epoch` moved (proofs/runtime_core `QueryGraph.epoch_unchanged_no_mut`), which is
what `at_epoch` is for; a bitmap read before a change in the *same* epoch answers from before (the
Rust unit test shows it), so the correctness theorems take one graph `g` for the probe's life.

Bitmap answers need `Cons g`: `label_node_ids(l)` holds exactly the nodes `node_has_label_id` says
carry `l`, all below `node_cap`. proofs/graph_queries proves the first half from `LabCons` and the
diagonal shape of the label matrices (`GQ.mem_labelNodeIds_iff`, premise `LabDiag`), and `LabDim`
gives the second; neither invariant is proved preserved by every writer, so the rows that rely on it
are CONDITIONAL.
-/

namespace OpsTraverse.LabelProbe

def CHECKS_PER_LOOK : Nat := 1024
def CHECK_COST : Nat := 32
def NODE_COST : Nat := 4

/-- What the probe reads of the graph. -/
structure G where
  has : Nat → Nat → Bool
  count : Nat → Nat
  ids : Nat → List Nat
  cap : Nat

structure Probe where
  labels : List Nat
  checks : Nat
  nextLook : Nat
  bitmap : Option (Nat × List Nat)
  epoch : Nat

-- RUST graph/src/runtime/ops/label_probe.rs `LabelProbe::new` [PROVEN] LabelProbe.new: new_spec, bmOk_new
def new (labels : List Nat) (e : Nat) : Probe := ⟨labels, 0, CHECKS_PER_LOOK, none, e⟩

-- RUST graph/src/runtime/ops/label_probe.rs `LabelProbe::at_epoch` [PROVEN] LabelProbe.atEpoch: atEpoch_new_epoch (another epoch drops the bitmap and restarts the count), atEpoch_same, bmOk_atEpoch
def atEpoch (p : Probe) (e : Nat) : Probe :=
  if p.epoch ≠ e then { p with epoch := e, checks := 0, nextLook := CHECKS_PER_LOOK, bitmap := none }
  else p

/-- `min_by_key(count)`: the first label of least count. -/
def pickMin (g : G) : List Nat → Option (Nat × Nat)
  | [] => none
  | l :: ls =>
    some (ls.foldl (fun (b : Nat × Nat) l' => if g.count l' < b.2 then (l', g.count l') else b)
      (l, g.count l))

/-- The labels whose test a lookup evaluates: `all` stops at the first `false`. -/
def evalCount (f : Nat → Bool) : List Nat → Nat
  | [] => 0
  | l :: ls => if f l then 1 + evalCount f ls else 1

/-- The ids whose bit `build_if_worth_it` sets: the smallest label's nodes carrying the others. -/
def selOf (g : G) (labels : List Nat) (s : Nat) : List Nat :=
  (g.ids s).filter (fun n => labels.all (fun l => l == s || g.has n l))

-- RUST graph/src/runtime/ops/label_probe.rs `LabelProbe::build_if_worth_it` [CONDITIONAL] LabelProbe.buildIfWorth: buildIfWorth_bmOk (the bitmap answers exactly labels.all(node_has_label_id)), buildIfWorth_no_panic, buildIfWorth_labels; premise Cons (label_node_ids(l) = the nodes node_has_label_id gives for l, all below node_cap: GQ.mem_labelNodeIds_iff under LabCons + LabDiag, LabDim)
/-- `build_if_worth_it`. -/
def buildIfWorth (g : G) (p : Probe) : Option Probe :=
  match pickMin g p.labels with
  | none => some p
  | some (s, c) =>
    if p.checks * CHECK_COST < g.cap + c * (NODE_COST + (p.labels.length - 1) * CHECK_COST) then
      some p
    else
      if (selOf g p.labels s).all (fun n => decide (n / 64 < (g.cap + 63) / 64)) then
        some { p with bitmap := some ((g.cap + 63) / 64, selOf g p.labels s) }
      else none

-- RUST graph/src/runtime/ops/label_probe.rs `LabelProbe::lookup` [PROVEN] LabelProbe.lookup: lookup_answer (always labels.all(node_has_label_id)); keeps the bitmap invariant under Cons: lookup_bmOk
/-- `lookup`: maybe build the bitmap (every `CHECKS_PER_LOOK` checks), then answer by lookups. -/
def lookup (g : G) (p : Probe) (n : Nat) : Option (Bool × Probe) :=
  let p1? := if p.nextLook ≤ p.checks then
      buildIfWorth g { p with nextLook := p.checks + CHECKS_PER_LOOK }
    else some p
  p1?.map fun p1 =>
    (p1.labels.all (g.has n), { p1 with checks := p1.checks + evalCount (g.has n) p1.labels })

-- RUST graph/src/runtime/ops/label_probe.rs `LabelProbe::test` [CONDITIONAL] LabelProbe.test: test_correct (= labels.all(node_has_label_id), so the probe is the check process_pairs made before), test_no_panic, test_empty; premise Cons as for build_if_worth_it
/-- `test`. -/
def test (g : G) (p : Probe) (n : Nat) : Option (Bool × Probe) :=
  if p.labels.isEmpty then some (true, p)
  else match p.bitmap with
    | some (w, set) => some (decide (n / 64 < w) && decide (n ∈ set), p)
    | none => lookup g p n

/-- The graph's label reads agree. -/
def Cons (g : G) : Prop :=
  (∀ l n, n ∈ g.ids l ↔ g.has n l = true) ∧ (∀ l n, n ∈ g.ids l → n < g.cap)

/-- A built bitmap answers exactly the all-labels check. -/
def BmOk (g : G) (p : Probe) : Prop :=
  ∀ w set, p.bitmap = some (w, set) →
    ∀ n, (decide (n / 64 < w) && decide (n ∈ set)) = p.labels.all (g.has n)

theorem new_spec (labels : List Nat) (e : Nat) :
    (new labels e).labels = labels ∧ (new labels e).checks = 0 ∧
    (new labels e).nextLook = CHECKS_PER_LOOK ∧ (new labels e).bitmap = none ∧
    (new labels e).epoch = e := ⟨rfl, rfl, rfl, rfl, rfl⟩

theorem bmOk_new (g : G) (labels : List Nat) (e : Nat) : BmOk g (new labels e) := by
  intro w set h; simp [new] at h

theorem atEpoch_new_epoch (p : Probe) (e : Nat) (h : p.epoch ≠ e) :
    atEpoch p e = { p with epoch := e, checks := 0, nextLook := CHECKS_PER_LOOK, bitmap := none } := by
  simp [atEpoch, h]

theorem atEpoch_same (p : Probe) : atEpoch p p.epoch = p := by simp [atEpoch]

theorem bmOk_atEpoch (g : G) (p : Probe) (e : Nat) (h : BmOk g p) : BmOk g (atEpoch p e) := by
  unfold atEpoch; split
  · intro w set hb; simp at hb
  · exact h

theorem pickMin_fold_mem (g : G) :
    ∀ (ls : List Nat) (b : Nat × Nat),
      (ls.foldl (fun (b : Nat × Nat) l' => if g.count l' < b.2 then (l', g.count l') else b) b).1 = b.1 ∨
      (ls.foldl (fun (b : Nat × Nat) l' => if g.count l' < b.2 then (l', g.count l') else b) b).1 ∈ ls
  | [], b => Or.inl rfl
  | l :: ls, b => by
    simp only [List.foldl]
    split
    · rcases pickMin_fold_mem g ls (l, g.count l) with h | h
      · exact Or.inr (by rw [h]; exact List.mem_cons_self ..)
      · exact Or.inr (List.mem_cons_of_mem _ h)
    · rcases pickMin_fold_mem g ls b with h | h
      · exact Or.inl h
      · exact Or.inr (List.mem_cons_of_mem _ h)

theorem pickMin_mem (g : G) (ls : List Nat) (s c : Nat) (h : pickMin g ls = some (s, c)) : s ∈ ls := by
  cases ls with
  | nil => simp [pickMin] at h
  | cons l ls =>
    simp only [pickMin, Option.some.injEq] at h
    rcases pickMin_fold_mem g ls (l, g.count l) with h' | h'
    · rw [h] at h'; simp at h'; rw [h']; exact List.mem_cons_self ..
    · rw [h] at h'; exact List.mem_cons_of_mem _ h'

theorem buildIfWorth_labels (g : G) (p p' : Probe) (h : buildIfWorth g p = some p') :
    p'.labels = p.labels ∧ p'.epoch = p.epoch ∧ p'.checks = p.checks ∧ p'.nextLook = p.nextLook := by
  unfold buildIfWorth at h
  split at h
  · simp at h; subst h; exact ⟨rfl, rfl, rfl, rfl⟩
  · split at h
    · simp at h; subst h; exact ⟨rfl, rfl, rfl, rfl⟩
    · split at h
      · simp at h; subst h; exact ⟨rfl, rfl, rfl, rfl⟩
      · simp at h

/-- The bitmap's set: the smallest label's nodes that carry every other label. -/
theorem sel_correct (g : G) (hc : Cons g) (labels : List Nat) (s : Nat) (hs : s ∈ labels) (n : Nat) :
    (decide (n / 64 < (g.cap + 63) / 64) &&
      decide (n ∈ selOf g labels s)) =
      labels.all (g.has n) := by
  apply Bool.eq_iff_iff.2
  simp only [selOf, Bool.and_eq_true, decide_eq_true_eq, List.mem_filter, List.all_eq_true,
    Bool.or_eq_true, beq_iff_eq]
  constructor
  · rintro ⟨-, hn, hall⟩ l hl
    rcases hall l hl with rfl | h
    · exact (hc.1 l n).1 hn
    · exact h
  · intro hall
    have hn : n ∈ g.ids s := (hc.1 s n).2 (hall s hs)
    have hlt := hc.2 s n hn
    exact ⟨by omega, hn, fun l hl => Or.inr (hall l hl)⟩

/-- **PROVEN** (under `Cons`): a bitmap `build_if_worth_it` makes answers exactly the all-labels check. -/
theorem buildIfWorth_bmOk (g : G) (hc : Cons g) (p p' : Probe) (hp : BmOk g p)
    (h : buildIfWorth g p = some p') : BmOk g p' := by
  unfold buildIfWorth at h
  split at h
  · simp at h; subst h; exact hp
  · next s c hpm =>
    split at h
    · simp at h; subst h; exact hp
    · split at h
      · simp only [Option.some.injEq] at h; subst h
        intro w set hb n
        simp only [Option.some.injEq, Prod.mk.injEq] at hb
        obtain ⟨rfl, rfl⟩ := hb
        exact sel_correct g hc p.labels s (pickMin_mem g p.labels s c hpm) n
      · simp at h

/-- **PROVEN** (under `Cons`): building never indexes past the bitmap. -/
theorem buildIfWorth_no_panic (g : G) (hc : Cons g) (p : Probe) : (buildIfWorth g p).isSome := by
  unfold buildIfWorth
  split
  · rfl
  · next s c _ =>
    split
    · rfl
    · rw [if_pos]
      · rfl
      · simp only [selOf, List.all_eq_true, decide_eq_true_eq, List.mem_filter]
        intro n ⟨hn, _⟩
        have := hc.2 s n hn
        omega

/-- **PROVEN**: a lookup answers `labels.all(node_has_label_id)`, whatever the bitmap step did. -/
theorem lookup_answer (g : G) (p p' : Probe) (n : Nat) (b : Bool) (h : lookup g p n = some (b, p')) :
    b = p.labels.all (g.has n) ∧ p'.labels = p.labels := by
  unfold lookup at h
  split at h
  · cases hb : buildIfWorth g { p with nextLook := p.checks + CHECKS_PER_LOOK } with
    | none => rw [hb] at h; simp at h
    | some p1 =>
      rw [hb] at h
      have hl := (buildIfWorth_labels g _ p1 hb).1
      simp only [Option.map_some, Option.some.injEq, Prod.mk.injEq] at h
      obtain ⟨rfl, rfl⟩ := h
      exact ⟨by rw [hl], hl⟩
  · simp only [Option.map_some, Option.some.injEq, Prod.mk.injEq] at h
    obtain ⟨rfl, rfl⟩ := h
    exact ⟨rfl, rfl⟩

theorem lookup_bmOk (g : G) (hc : Cons g) (p p' : Probe) (n : Nat) (b : Bool) (hp : BmOk g p)
    (h : lookup g p n = some (b, p')) : BmOk g p' := by
  unfold lookup at h
  split at h
  · cases hb : buildIfWorth g { p with nextLook := p.checks + CHECKS_PER_LOOK } with
    | none => rw [hb] at h; simp at h
    | some p1 =>
      rw [hb] at h
      have h1 := buildIfWorth_bmOk g hc { p with nextLook := p.checks + CHECKS_PER_LOOK } p1
        (fun w set hb' => hp w set hb') hb
      simp only [Option.map_some, Option.some.injEq, Prod.mk.injEq] at h
      obtain ⟨-, rfl⟩ := h
      exact fun w set hb' => h1 w set hb'
  · simp only [Option.map_some, Option.some.injEq, Prod.mk.injEq] at h
    obtain ⟨-, rfl⟩ := h
    exact fun w set hb' => hp w set hb'

theorem test_empty (g : G) (p : Probe) (n : Nat) (h : p.labels = []) : test g p n = some (true, p) := by
  simp [test, h]

/-- **PROVEN** (under `Cons`, headline): from any probe `new` / `at_epoch` / `test` can reach, `test`
answers exactly `labels.all(node_has_label_id)` — the check `process_pairs` made per endpoint before
#4401 — and keeps that true of the probe it leaves. -/
theorem test_correct (g : G) (hc : Cons g) (p p' : Probe) (n : Nat) (b : Bool) (hp : BmOk g p)
    (h : test g p n = some (b, p')) : b = p.labels.all (g.has n) ∧ BmOk g p' ∧ p'.labels = p.labels := by
  unfold test at h
  split at h
  · next he =>
    simp only [Option.some.injEq, Prod.mk.injEq] at h
    obtain ⟨rfl, rfl⟩ := h
    have : p.labels = [] := List.isEmpty_iff.1 he
    exact ⟨by simp [this], hp, rfl⟩
  · split at h
    · next w set hb =>
      simp only [Option.some.injEq, Prod.mk.injEq] at h
      obtain ⟨rfl, rfl⟩ := h
      exact ⟨hp w set hb n, hp, rfl⟩
    · obtain ⟨h1, h2⟩ := lookup_answer g p p' n b h
      exact ⟨h1, lookup_bmOk g hc p p' n b hp h, h2⟩

theorem test_no_panic (g : G) (hc : Cons g) (p : Probe) (n : Nat) : (test g p n).isSome := by
  unfold test
  split
  · rfl
  · split
    · rfl
    · unfold lookup
      split
      · have := buildIfWorth_no_panic g hc { p with nextLook := p.checks + CHECKS_PER_LOOK }
        cases hb : buildIfWorth g { p with nextLook := p.checks + CHECKS_PER_LOOK } with
        | none => rw [hb] at this; simp at this
        | some _ => rfl
      · rfl

end OpsTraverse.LabelProbe
