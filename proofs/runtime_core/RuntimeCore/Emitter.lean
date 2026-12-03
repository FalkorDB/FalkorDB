/-
# `BatchedResultEmitter`: pack-and-gather of per-row expansions

| here | there |
| --- | --- |
| `RowIter`, `RowIter.next` | `RowIter::{One,Spread,Many}`, `Iterator for RowIter`, `ops/batched_result_emitter.rs` |
| `St`                      | `BatchedResultEmitter { batch, pending, cursor, pack_ceiling }`; `rows` = the batch's active rows from `cursor` on; `seeded` = `batch.is_some()` |
| `initCeiling`             | `with_binding` |
| `refill`                  | `refill_from_cursor` |
| `drain`                   | `drain_pending_entry` |
| `loop`, `emit`            | `emit_lazy` (loop + ceiling doubling) |
| `seed`, `reset`           | `seed`; `reset` |
| `emitRec`                 | `emit_lazy` with `record_parent_rows` (#3110): the batch plus `parent_rows` |
| `drive`                   | the operator's pull loop: `emit_lazy` until `None`, then pull the next child batch and `seed` (e.g. `ExpandIntoOp::next`, `ops/expand_into.rs`) |

Abstractions. Output batches are the list of `(parent_row, item)` pairs that
`finish_batch` gathers (`batch.gather(indices)` replicates parent row `indices[i]` for
item `i`); the typed-lane `GatherItem` impls are not modelled. The per-row closure `f` is
pure (its `Err` short-circuit is not modelled). `emit_lazy`'s `while` loop is given fuel
`2·|rows| + 2`, which `loop_progress` shows is always enough.

`emit_lazy` returns `None` early, without growing the ceiling, when no batch is
installed (`batch.is_none()`). Every reachable unseeded emitter has nothing queued
(`Wf`: `with_binding` and `reset` clear `pending`, and `rows` is the absent batch's
empty row list), so `emit` tests `unprimed` = no batch ∧ nothing queued, which equals
`batch.is_none()` on every `Wf` state (`unprimed_iff`, `wf_init`, `wf_emit`,
`wf_seed`, `wf_reset`).
-/
namespace RuntimeCore.Emitter

def BATCH_SIZE : Nat := 1024

inductive RowIter (β : Type) where
  | one (x : Option β)
  | spread (xs : List β)
  | many (xs : List β)

variable {β : Type}

def RowIter.toList : RowIter β → List β
  | .one x => x.toList
  | .spread xs => xs
  | .many xs => xs

/-- `Iterator for RowIter::next`. -/
def RowIter.next : RowIter β → Option β × RowIter β
  | .many [] => (none, .many [])
  | .many (x :: xs) => (some x, .many xs)
  | .spread [] => (none, .spread [])
  | .spread (x :: xs) => (some x, .spread xs)
  | .one x => (x, .one none)

theorem next_none {it it' : RowIter β} (h : it.next = (none, it')) : it.toList = [] := by
  cases it with
  | one x => cases x <;> simp_all [RowIter.next, RowIter.toList]
  | spread xs => cases xs <;> simp_all [RowIter.next, RowIter.toList]
  | many xs => cases xs <;> simp_all [RowIter.next, RowIter.toList]

theorem next_some {it it' : RowIter β} {x : β} (h : it.next = (some x, it')) :
    it.toList = x :: it'.toList := by
  cases it with
  | one y => cases y <;> simp_all [RowIter.next, RowIter.toList] <;> (obtain ⟨rfl, rfl⟩ := h; rfl)
  | spread xs => cases xs <;> simp_all [RowIter.next, RowIter.toList] <;> (obtain ⟨rfl, rfl⟩ := h; simp)
  | many xs => cases xs <;> simp_all [RowIter.next, RowIter.toList] <;> (obtain ⟨rfl, rfl⟩ := h; simp)

structure St (β : Type) where
  rows : List Nat
  pending : Option (Nat × RowIter β)
  ceiling : Nat
  seeded : Bool

/-- `with_binding`: `record_cap.map_or(BATCH_SIZE, |cap| cap.clamp(1, BATCH_SIZE))`.
The clamp form computes exactly what a guarded arm would
(proofs/columnar `Columnar/Emitter.lean`). -/
def initCeiling : Option Nat → Nat
  | some c => max 1 (min c BATCH_SIZE)
  | none => BATCH_SIZE

/-- `refill_from_cursor`. -/
def refill (f : Nat → Option (RowIter β)) : List Nat → Option (Nat × RowIter β) × List Nat
  | [] => (none, [])
  | r :: rs =>
    match f r with
    | none => refill f rs
    | some (.spread []) => refill f rs
    | some (.spread [x]) => (some (r, .one (some x)), rs)
    | some it => (some (r, it), rs)

/-- `drain_pending_entry`: `k = ceiling - count` slots left. `none` in the
second component is `self.pending = None` (the iterator was seen to be exhausted). -/
def drain (row : Nat) : Nat → RowIter β → List (Nat × β) × Option (RowIter β)
  | 0, it => ([], some it)
  | k + 1, it =>
    match it.next with
    | (none, _) => ([], none)
    | (some x, it') =>
      let r := drain row k it'
      ((row, x) :: r.1, r.2)

/-- The `while count < self.pack_ceiling` loop of `emit_lazy`. -/
def loop (f : Nat → Option (RowIter β)) (ceil : Nat) :
    Nat → Nat → List (Nat × β) → St β → List (Nat × β) × St β
  | 0, _, acc, s => (acc, s)
  | fuel + 1, count, acc, s =>
    if count < ceil then
      match s.pending with
      | none =>
        match refill f s.rows with
        | (none, rows') => (acc, { s with rows := rows' })
        | (some (r, it), rows') =>
          let d := drain r (ceil - count) it
          loop f ceil fuel (count + d.1.length) (acc ++ d.1)
            { s with rows := rows', pending := d.2.map (fun it => (r, it)) }
      | some (r, it) =>
        let d := drain r (ceil - count) it
        loop f ceil fuel (count + d.1.length) (acc ++ d.1)
          { s with pending := d.2.map (fun it => (r, it)) }
    else (acc, s)

/-- No batch installed (and so, on `Wf` states, nothing queued). -/
def unprimed (s : St β) : Bool := !s.seeded && s.rows.isEmpty && s.pending.isNone

/-- `emit_lazy`: `None` with the ceiling untouched when no batch is installed (the
operator's priming call); else pack, double the ceiling, `None` when nothing was packed. -/
def emit (f : Nat → Option (RowIter β)) (s : St β) : Option (List (Nat × β)) × St β :=
  if unprimed s then (none, s) else
  let r := loop f s.ceiling (2 * s.rows.length + 2) 0 [] s
  let s' := { r.2 with ceiling := min (s.ceiling * 2) BATCH_SIZE }
  (if r.1 = [] then none else some r.1, s')

/-- `seed` installs a new parent batch and resets the cursor; `pending` is
left alone (the Rust `debug_assert!`s it is empty — `emit_none_pending` shows the
remaining work there is empty whenever `seed` is called). -/
def seed (s : St β) (rows : List Nat) : St β := { s with rows := rows, seeded := true }

/-- `reset`. -/
def reset (s : St β) : St β := { s with rows := [], pending := none, seeded := false }

/-- A freshly constructed emitter (`with_binding`): no batch, nothing pending. -/
def init (cap : Option Nat) : St β := ⟨[], none, initCeiling cap, false⟩

/-- Reachable states: no batch installed ⇒ nothing queued. -/
def Wf (s : St β) : Prop := s.seeded = false → s.rows = [] ∧ s.pending = none

theorem unprimed_iff (s : St β) (h : Wf s) : unprimed s = true ↔ s.seeded = false := by
  unfold unprimed Wf at *
  cases hs : s.seeded <;> simp_all

/-! ### What is left to emit -/

def rowOut (f : Nat → Option (RowIter β)) (r : Nat) : List (Nat × β) :=
  (((f r).map RowIter.toList).getD []).map (fun x => (r, x))

def flatRows (f : Nat → Option (RowIter β)) (rows : List Nat) : List (Nat × β) :=
  rows.flatMap (rowOut f)

def pendOut : Option (Nat × RowIter β) → List (Nat × β)
  | none => []
  | some (r, it) => it.toList.map (fun x => (r, x))

theorem pendOut_none : pendOut (none : Option (Nat × RowIter β)) = [] := rfl

def remaining (f : Nat → Option (RowIter β)) (s : St β) : List (Nat × β) :=
  pendOut s.pending ++ flatRows f s.rows

theorem refill_none {f : Nat → Option (RowIter β)} :
    ∀ {rows rows'}, refill f rows = (none, rows') → rows' = [] ∧ flatRows f rows = []
  | [], _, h => by simp [refill] at h; simp [h, flatRows]
  | r :: rs, rows', h => by
    simp only [refill] at h
    split at h
    · next hf =>
      obtain ⟨h1, h2⟩ := refill_none h
      refine ⟨h1, ?_⟩
      simp only [flatRows, List.flatMap_cons] at h2 ⊢
      simp [rowOut, hf, h2]
    · next hf =>
      obtain ⟨h1, h2⟩ := refill_none h
      refine ⟨h1, ?_⟩
      simp only [flatRows, List.flatMap_cons] at h2 ⊢
      simp [rowOut, hf, h2, RowIter.toList]
    · simp at h
    · simp at h

theorem refill_some {f : Nat → Option (RowIter β)} :
    ∀ {rows rows' r it}, refill f rows = (some (r, it), rows') →
      flatRows f rows = pendOut (some (r, it)) ++ flatRows f rows' ∧ rows'.length < rows.length
  | [], _, _, _, h => by simp [refill] at h
  | r0 :: rs, rows', r, it, h => by
    simp only [refill] at h
    split at h
    · next hf =>
      obtain ⟨h1, h2⟩ := refill_some h
      refine ⟨?_, by simp; omega⟩
      simp only [flatRows, List.flatMap_cons] at h1 ⊢
      simp [rowOut, hf, h1]
    · next hf =>
      obtain ⟨h1, h2⟩ := refill_some h
      refine ⟨?_, by simp; omega⟩
      simp only [flatRows, List.flatMap_cons] at h1 ⊢
      simp [rowOut, hf, h1, RowIter.toList]
    · next x hf =>
      simp at h; obtain ⟨⟨rfl, rfl⟩, rfl⟩ := h
      refine ⟨?_, by simp⟩
      simp [flatRows, rowOut, hf, pendOut, RowIter.toList]
    · next _ it1 _ _ hfr =>
      simp at h; obtain ⟨⟨rfl, rfl⟩, rfl⟩ := h
      refine ⟨?_, by simp⟩
      simp [flatRows, rowOut, hfr, pendOut]

theorem drain_spec (row : Nat) :
    ∀ (k : Nat) (it : RowIter β),
      (drain row k it).1 ++ pendOut ((drain row k it).2.map (fun it => (row, it))) =
        it.toList.map (fun x => (row, x)) ∧ (drain row k it).1.length ≤ k
  | 0, it => by simp [drain, pendOut]
  | k + 1, it => by
    simp only [drain]
    split
    · next it' h => simp [pendOut, next_none h]
    · next x it' h =>
      obtain ⟨h1, h2⟩ := drain_spec row k it'
      refine ⟨?_, by simp; omega⟩
      simp only [List.cons_append, h1, next_some h, List.map_cons]

theorem drain_nonempty (row : Nat) (k : Nat) (it : RowIter β) (hk : 0 < k) (x : β) (xs : List β)
    (h : it.toList = x :: xs) : ∃ y ys, (drain row k it).1 = y :: ys := by
  obtain ⟨k, rfl⟩ : ∃ k', k = k' + 1 := ⟨k - 1, by omega⟩
  simp only [drain]
  split
  · next it' hn => rw [next_none hn] at h; simp at h
  · exact ⟨_, _, rfl⟩

theorem drain_empty (row : Nat) (k : Nat) (it : RowIter β) (hk : 0 < k) (h : it.toList = []) :
    drain row k it = ([], none) := by
  obtain ⟨k, rfl⟩ : ∃ k', k = k' + 1 := ⟨k - 1, by omega⟩
  simp only [drain]
  split
  · rfl
  · next x it' hs => rw [next_some hs] at h; simp at h

/-- **PROVEN** (loop invariant): whatever `emit_lazy`'s loop packs, followed by what is
left, is exactly what was left before — nothing lost, duplicated or reordered. -/
theorem loop_inv (f : Nat → Option (RowIter β)) (ceil : Nat) :
    ∀ (fuel count : Nat) (acc : List (Nat × β)) (s : St β),
      (loop f ceil fuel count acc s).1 ++ remaining f (loop f ceil fuel count acc s).2 =
        acc ++ remaining f s
  | 0, _, _, _ => rfl
  | fuel + 1, count, acc, s => by
    simp only [loop]
    split
    · split
      · next hp =>
        split
        · next rows' hr =>
          obtain ⟨rfl, h2⟩ := refill_none hr
          simp only [remaining, hp, h2, pendOut_none]; rfl
        · next r it rows' hr =>
          rw [loop_inv f ceil fuel]
          obtain ⟨h1, -⟩ := refill_some hr
          obtain ⟨d1, -⟩ := drain_spec r (ceil - count) it
          simp only [remaining, hp, pendOut_none, List.nil_append, h1, List.append_assoc]
          rw [← List.append_assoc (drain r (ceil - count) it).1, d1]
          rfl
      · next r it hp =>
        rw [loop_inv f ceil fuel]
        obtain ⟨d1, -⟩ := drain_spec r (ceil - count) it
        simp only [remaining, hp, List.append_assoc]
        rw [← List.append_assoc (drain r (ceil - count) it).1, d1]
        rfl
    · rfl

/-- **PROVEN** (batch bound): one `emit_lazy` never packs more than the ceiling. -/
theorem loop_len (f : Nat → Option (RowIter β)) (ceil : Nat) :
    ∀ (fuel count : Nat) (acc : List (Nat × β)) (s : St β), acc.length = count → count ≤ ceil →
      (loop f ceil fuel count acc s).1.length ≤ ceil
  | 0, _, _, _, h1, h2 => by simp [loop]; omega
  | fuel + 1, count, acc, s, h1, h2 => by
    simp only [loop]
    split
    · split
      · split
        · simp; omega
        · next r it rows' _ =>
          have := (drain_spec r (ceil - count) it).2
          exact loop_len f ceil fuel _ _ _ (by simp; omega) (by omega)
      · next r it _ =>
        have := (drain_spec r (ceil - count) it).2
        exact loop_len f ceil fuel _ _ _ (by simp; omega) (by omega)
    · simp; omega

theorem loop_prefix (f : Nat → Option (RowIter β)) (ceil : Nat) :
    ∀ (fuel count : Nat) (acc : List (Nat × β)) (s : St β),
      ∃ out, (loop f ceil fuel count acc s).1 = acc ++ out
  | 0, _, acc, _ => ⟨[], by simp [loop]⟩
  | fuel + 1, count, acc, s => by
    simp only [loop]
    split
    · split
      · split
        · exact ⟨[], by simp⟩
        · next r it rows' _ =>
          obtain ⟨o, ho⟩ := loop_prefix f ceil fuel (count + (drain r (ceil - count) it).1.length)
            (acc ++ (drain r (ceil - count) it).1)
            { s with rows := rows', pending := (drain r (ceil - count) it).2.map (fun it => (r, it)) }
          exact ⟨(drain r (ceil - count) it).1 ++ o, by rw [ho, List.append_assoc]⟩
      · next r it _ =>
        obtain ⟨o, ho⟩ := loop_prefix f ceil fuel (count + (drain r (ceil - count) it).1.length)
          (acc ++ (drain r (ceil - count) it).1)
          { s with pending := (drain r (ceil - count) it).2.map (fun it => (r, it)) }
        exact ⟨(drain r (ceil - count) it).1 ++ o, by rw [ho, List.append_assoc]⟩
    · exact ⟨[], by simp⟩

def fuelNeed (s : St β) : Nat := 2 * s.rows.length + (if s.pending.isSome then 2 else 1)

/-- **PROVEN** (progress): with work left and room in the batch, the loop packs at least
one item, given fuel `fuelNeed` (≤ the `2·|rows|+2` that `emit` supplies). -/
theorem loop_progress (f : Nat → Option (RowIter β)) (ceil : Nat) :
    ∀ (fuel count : Nat) (acc : List (Nat × β)) (s : St β),
      count < ceil → remaining f s ≠ [] → fuelNeed s ≤ fuel →
      ∃ y ys, (loop f ceil fuel count acc s).1 = acc ++ y :: ys
  | 0, _, _, s, _, _, hf => by simp [fuelNeed] at hf; split at hf <;> omega
  | fuel + 1, count, acc, s, hc, hrem, hf => by
    simp only [loop, hc, ite_true]
    split
    · next hp =>
      split
      · next rows' hr =>
        exfalso; apply hrem
        simp [remaining, hp, pendOut, (refill_none hr).2]
      · next r it rows' hr =>
        obtain ⟨h1, hlen⟩ := refill_some hr
        cases hit : it.toList with
        | cons x xs =>
          obtain ⟨y, ys, hy⟩ := drain_nonempty r (ceil - count) it (by omega) x xs hit
          obtain ⟨o, ho⟩ := loop_prefix f ceil fuel (count + (drain r (ceil - count) it).1.length)
            (acc ++ (drain r (ceil - count) it).1)
            { s with rows := rows', pending := (drain r (ceil - count) it).2.map (fun it => (r, it)) }
          exact ⟨y, ys ++ o, by rw [ho, hy]; simp⟩
        | nil =>
          have hd := drain_empty r (ceil - count) it (by omega) hit
          simp only [hd, List.length_nil, Nat.add_zero, List.append_nil, Option.map_none]
          apply loop_progress f ceil fuel count acc _ hc
          · intro h; apply hrem
            simp only [remaining, hp, pendOut, List.nil_append, h1, hit, List.map_nil]
            simpa [remaining, pendOut] using h
          · simp [fuelNeed, hp] at hf ⊢; omega
    · next r it hp =>
      cases hit : it.toList with
      | cons x xs =>
        obtain ⟨y, ys, hy⟩ := drain_nonempty r (ceil - count) it (by omega) x xs hit
        obtain ⟨o, ho⟩ := loop_prefix f ceil fuel (count + (drain r (ceil - count) it).1.length)
          (acc ++ (drain r (ceil - count) it).1)
          { s with pending := (drain r (ceil - count) it).2.map (fun it => (r, it)) }
        exact ⟨y, ys ++ o, by rw [ho, hy]; simp⟩
      | nil =>
        have hd := drain_empty r (ceil - count) it (by omega) hit
        simp only [hd, List.length_nil, Nat.add_zero, List.append_nil, Option.map_none]
        apply loop_progress f ceil fuel count acc _ hc
        · intro h; apply hrem
          simp only [remaining, hp, pendOut, hit, List.map_nil, List.nil_append]
          simpa [remaining, pendOut] using h
        · simp [fuelNeed, hp] at hf ⊢; omega

/-! ### One `emit_lazy` call -/

theorem emit_primed (f : Nat → Option (RowIter β)) (s : St β) (hu : ¬unprimed s = true) :
    emit f s =
      ((if (loop f s.ceiling (2 * s.rows.length + 2) 0 [] s).1 = [] then none
        else some (loop f s.ceiling (2 * s.rows.length + 2) 0 [] s).1),
       { (loop f s.ceiling (2 * s.rows.length + 2) 0 [] s).2 with
         ceiling := min (s.ceiling * 2) BATCH_SIZE }) := by
  unfold emit
  split
  · contradiction
  · rfl

theorem emit_inv (f : Nat → Option (RowIter β)) (s : St β) :
    ((emit f s).1.getD []) ++ remaining f (emit f s).2 = remaining f s := by
  by_cases hu : unprimed s = true
  · simp [emit, hu]
  have h := loop_inv f s.ceiling (2 * s.rows.length + 2) 0 [] s
  simp only [List.nil_append] at h
  rw [emit_primed f s hu]
  split
  · next he => rw [he] at h; simpa [remaining] using h
  · simpa [remaining] using h

theorem unprimed_remaining (f : Nat → Option (RowIter β)) (s : St β) (hu : unprimed s = true) :
    remaining f s = [] := by
  unfold unprimed at hu
  cases hp : s.pending <;> cases hr : s.rows <;> simp_all [remaining, pendOut, flatRows]

/-- **PROVEN**: `emit_lazy` returns `None` only when nothing is left to emit (given a
ceiling ≥ 1, which `with_binding` guarantees — `initCeiling_pos`). -/
theorem emit_none_remaining (f : Nat → Option (RowIter β)) (s : St β) (hc : 1 ≤ s.ceiling)
    (h : (emit f s).1 = none) : remaining f s = [] ∧ remaining f (emit f s).2 = [] := by
  have hinv := emit_inv f s
  simp only [h, Option.getD_none, List.nil_append] at hinv
  have hs : remaining f s = [] := by
    by_cases hu : unprimed s = true
    · exact unprimed_remaining f s hu
    apply Classical.byContradiction; intro hne
    obtain ⟨y, ys, hy⟩ := loop_progress f s.ceiling (2 * s.rows.length + 2) 0 [] s hc hne
      (by simp [fuelNeed]; split <;> omega)
    rw [emit_primed f s hu] at h
    simp only [hy] at h
    simp at h
  exact ⟨hs, by rw [hinv]; exact hs⟩

theorem emit_some_ne (f : Nat → Option (RowIter β)) (s : St β) (out : List (Nat × β))
    (h : (emit f s).1 = some out) : out ≠ [] := by
  by_cases hu : unprimed s = true
  · simp [emit, hu] at h
  rw [emit_primed f s hu] at h; split at h <;> simp_all

/-- **PROVEN**: every packed batch holds at most the current ceiling (≤ `BATCH_SIZE`). -/
theorem emit_len (f : Nat → Option (RowIter β)) (s : St β) (out : List (Nat × β))
    (h : (emit f s).1 = some out) : out.length ≤ s.ceiling := by
  by_cases hu : unprimed s = true
  · simp [emit, hu] at h
  rw [emit_primed f s hu] at h; split at h
  · simp at h
  · simp at h; subst h
    exact loop_len f s.ceiling _ 0 [] s rfl (Nat.zero_le _)

theorem initCeiling_pos (c : Option Nat) : 1 ≤ initCeiling c ∧ initCeiling c ≤ BATCH_SIZE := by
  cases c with
  | none => simp [initCeiling, BATCH_SIZE]
  | some c => simp only [initCeiling, BATCH_SIZE]; omega

/-- **PROVEN** (ceiling schedule): once a batch is installed, the ceiling doubles. -/
theorem emit_ceiling (f : Nat → Option (RowIter β)) (s : St β) (hs : s.seeded = true) :
    (emit f s).2.ceiling = min (s.ceiling * 2) BATCH_SIZE := by
  simp [emit, unprimed, hs]

/-- **PROVEN** (PR #4014): the priming `emit_lazy`, before any batch is installed,
returns `None` and leaves the state (so the ceiling) untouched. -/
theorem emit_unseeded (f : Nat → Option (RowIter β)) (s : St β) (hw : Wf s)
    (hs : s.seeded = false) : emit f s = (none, s) := by
  simp [emit, (unprimed_iff s hw).2 hs]

theorem ceiling_bounds (c : Nat) (h1 : 1 ≤ c) (h2 : c ≤ BATCH_SIZE) :
    1 ≤ min (c * 2) BATCH_SIZE ∧ min (c * 2) BATCH_SIZE ≤ BATCH_SIZE := by
  simp [BATCH_SIZE] at *; omega

theorem loop_seeded (f : Nat → Option (RowIter β)) (ceil : Nat) :
    ∀ (fuel count : Nat) (acc : List (Nat × β)) (s : St β),
      (loop f ceil fuel count acc s).2.seeded = s.seeded
  | 0, _, _, _ => rfl
  | fuel + 1, count, acc, s => by
    simp only [loop]
    split
    · split
      · split
        · rfl
        · rw [loop_seeded]
      · rw [loop_seeded]
    · rfl

/-- The ceiling stays in `[1, BATCH_SIZE]` across any `emit_lazy`. -/
theorem emit_ceiling_bounds (f : Nat → Option (RowIter β)) (s : St β)
    (h1 : 1 ≤ s.ceiling) (h2 : s.ceiling ≤ BATCH_SIZE) :
    1 ≤ (emit f s).2.ceiling ∧ (emit f s).2.ceiling ≤ BATCH_SIZE := by
  by_cases hu : unprimed s = true
  · simp [emit, hu]; exact ⟨h1, h2⟩
  · rw [emit_primed f s hu]; exact ceiling_bounds s.ceiling h1 h2

theorem wf_init (cap : Option Nat) : Wf (init cap : St β) := by simp [Wf, init]

theorem wf_seed (s : St β) (b : List Nat) : Wf (seed s b) := by simp [Wf, seed]

theorem wf_reset (s : St β) : Wf (reset s) := by simp [Wf, reset]

theorem wf_emit (f : Nat → Option (RowIter β)) (s : St β) (h : Wf s) : Wf (emit f s).2 := by
  by_cases hu : unprimed s = true
  · simp [emit, hu]; exact h
  · have hs : s.seeded = true := by
      cases hs : s.seeded
      · exact absurd ((unprimed_iff s h).2 hs) hu
      · rfl
    rw [emit_primed f s hu]
    simp only [Wf]
    intro h'
    simp [loop_seeded, hs] at h'

/-! ### The operator's pull loop over all child batches -/

/-- Pull loop: `emit_lazy` until `None`, then `seed` the next child batch. -/
def drive (f : Nat → Option (RowIter β)) : Nat → St β → List (List Nat) → List (List (Nat × β))
  | 0, _, _ => []
  | fuel + 1, s, bs =>
    match emit f s with
    | (some out, s') => out :: drive f fuel s' bs
    | (none, s') =>
      match bs with
      | [] => []
      | b :: bs' => drive f fuel (seed s' b) bs'

def flatAll (f : Nat → Option (RowIter β)) (bs : List (List Nat)) : List (Nat × β) :=
  bs.flatMap (flatRows f)

theorem remaining_seed (f : Nat → Option (RowIter β)) (s : St β) (b : List Nat)
    (h : remaining f s = []) : remaining f (seed s b) = flatRows f b := by
  simp only [remaining, List.append_eq_nil_iff] at h
  simp [remaining, seed, h.1]

/-- **PROVEN** (headline, emitter correctness): the batches an emitter-driven operator
yields, concatenated, are exactly the per-row expansions of every active input row, in
order — for any initial `record_cap`. So the pack ceiling is only a batch-size hint and
cannot change a query's rows (contrast `Budget.hard_cap_unsound_*`). -/
theorem drive_flatten (f : Nat → Option (RowIter β)) :
    ∀ (fuel : Nat) (s : St β) (bs : List (List Nat)),
      1 ≤ s.ceiling → s.ceiling ≤ BATCH_SIZE →
      (remaining f s).length + (flatAll f bs).length + bs.length + 1 ≤ fuel →
      (drive f fuel s bs).flatten = remaining f s ++ flatAll f bs
  | 0, _, _, _, _, h => by omega
  | fuel + 1, s, bs, h1, h2, hf => by
    have hinv := emit_inv f s
    obtain ⟨c1, c2⟩ := emit_ceiling_bounds f s h1 h2
    simp only [drive]
    split
    · next out s' he =>
      have hne := emit_some_ne f s out (by rw [he])
      rw [he] at hinv
      simp only [Option.getD_some] at hinv
      have hc1 : 1 ≤ s'.ceiling := by rw [he] at c1; exact c1
      have hc2 : s'.ceiling ≤ BATCH_SIZE := by rw [he] at c2; exact c2
      have hl : (remaining f s').length < (remaining f s).length := by
        rw [← hinv, List.length_append]
        have : out.length ≠ 0 := by simpa using hne
        omega
      rw [List.flatten_cons, drive_flatten f fuel s' bs (by omega) (by omega) (by omega), ← hinv,
        List.append_assoc]
    · next s' he =>
      have hn := emit_none_remaining f s h1 (by rw [he])
      rw [he] at hn
      have hc1 : 1 ≤ s'.ceiling := by rw [he] at c1; exact c1
      have hc2 : s'.ceiling ≤ BATCH_SIZE := by rw [he] at c2; exact c2
      split
      · simp [hn.1, flatAll]
      · next b bs' =>
        rw [drive_flatten f fuel (seed s' b) bs' (by simp [seed]; omega) (by simp [seed]; omega)]
        · rw [remaining_seed f s' b hn.2, hn.1]; simp [flatAll]
        · rw [remaining_seed f s' b hn.2]
          simp [flatAll, hn.1] at hf ⊢; omega

/-- Corollary for a freshly constructed emitter fed batches `bs`. -/
theorem fresh_drive (f : Nat → Option (RowIter β)) (cap : Option Nat) (bs : List (List Nat))
    (fuel : Nat) (hf : (flatAll f bs).length + bs.length + 1 ≤ fuel) :
    (drive f fuel (init cap) bs).flatten = flatAll f bs := by
  have := drive_flatten f fuel (init cap) bs (initCeiling_pos cap).1
    (initCeiling_pos cap).2 (by simp [remaining, pendOut, flatRows, init]; omega)
  simpa [remaining, pendOut, flatRows, init] using this

/-- **PROVEN** (PR #4014, `LIMIT` sizing): after the operator's priming `emit_lazy`, the
first real batch a fresh emitter packs holds at most `initCeiling cap` rows — the
`record_cap` hint, not twice it. -/
theorem primed_first_batch (f : Nat → Option (RowIter β)) (cap : Option Nat) (b : List Nat)
    (out : List (Nat × β)) (h : (emit f (seed (emit f (init cap)).2 b)).1 = some out) :
    out.length ≤ initCeiling cap := by
  rw [emit_unseeded f (init cap) (wf_init cap) rfl] at h
  exact emit_len f _ out h

/-- `reset` drops all queued work (`Apply` re-seeding cannot replay stale rows). -/
theorem reset_remaining (f : Nat → Option (RowIter β)) (s : St β) :
    remaining f (reset s) = [] := by simp [reset, remaining, pendOut, flatRows]

/-- The `zero_cap_clamps_to_one` / `cap_at_or_above_batch_size_is_ignored` unit tests as theorems. -/
theorem initCeiling_cases :
    initCeiling (some 0) = 1 ∧ initCeiling (some 10) = 10 ∧ initCeiling (some 1024) = 1024 ∧
    initCeiling (some 5000) = 1024 ∧ initCeiling none = 1024 := by decide

/-! ### `parent_rows` (#3110) -/

/-- `emit_lazy` with the `record_parent_rows` flag: the packed batch, the new state, and
`parent_rows` afterwards. `start_batch`/`drain_pending_entry` push the parent row of every packed
item into `indices` when `should_expand || record_parent_rows`; `finish_batch` still gathers on
`should_expand` alone, so the batch is the one `emit` gives; with the flag set `parent_rows`
becomes `indices` (empty when nothing was packed), else it keeps its previous value. The
unseeded early return (`batch.is_none()`, i.e. `unprimed` on `Wf` states) leaves `parent_rows`
untouched too. -/
def emitRec (f : Nat → Option (RowIter β)) (record : Bool) (prev : List Nat) (s : St β) :
    Option (List (Nat × β)) × St β × List Nat :=
  let r := emit f s
  (r.1, r.2, if record && !unprimed s then (r.1.getD []).map Prod.fst else prev)

/-- **PROVEN**: recording parent rows never changes what `emit_lazy` emits or its state. -/
theorem emitRec_emit (f : Nat → Option (RowIter β)) (record : Bool) (prev : List Nat) (s : St β) :
    (emitRec f record prev s).1 = (emit f s).1 ∧ (emitRec f record prev s).2.1 = (emit f s).2 :=
  ⟨rfl, rfl⟩

/-- **PROVEN**: with the flag set, whenever `emit_lazy` returns a batch, `parent_rows` is, row
for row, the parent row of each of its items (so it has the batch's length); on a seeded
emitter it is exactly that (empty when nothing was packed); the unseeded early return and a
cleared flag leave it untouched. -/
theorem emitRec_parents (f : Nat → Option (RowIter β)) (prev : List Nat) (s : St β) :
    (∀ out, (emit f s).1 = some out →
      (emitRec f true prev s).2.2 = out.map Prod.fst ∧
      (emitRec f true prev s).2.2.length = out.length) ∧
    (unprimed s = false → (emitRec f true prev s).2.2 = ((emit f s).1.getD []).map Prod.fst) ∧
    (unprimed s = true → (emitRec f true prev s).2.2 = prev) ∧
    (emitRec f false prev s).2.2 = prev := by
  refine ⟨fun out h => ?_, fun h => by simp [emitRec, h], fun h => by simp [emitRec, h],
    by simp [emitRec]⟩
  have hu : unprimed s = false := by
    cases hu : unprimed s
    · rfl
    · simp [emit, hu] at h
  simp [emitRec, hu, h]

/-- The parent rows of a seeded batch's expansion are runs: row `r` repeated once per result,
rows in order. -/
theorem flatRows_fst (f : Nat → Option (RowIter β)) :
    ∀ rows : List Nat, (flatRows f rows).map Prod.fst =
      rows.flatMap (fun r => List.replicate (rowOut f r).length r)
  | [] => by simp [flatRows]
  | r :: rows => by
    have ih := flatRows_fst f rows
    simp only [flatRows, List.flatMap_cons, List.map_append] at ih ⊢
    rw [ih]
    congr 1
    simp only [rowOut, List.map_map]
    generalize ((Option.map RowIter.toList (f r)).getD []) = l
    induction l <;> simp_all [List.replicate_succ]

/-- **PROVEN** (the lineage premise of proofs/ops_traverse `BidirDedup.dedup_exact`): the parent
rows of everything an emitter emits from a seeded batch are runs `(row, #results)` over the
batch's active rows, in order. -/
theorem parents_runs (f : Nat → Option (RowIter β)) (rows : List Nat) :
    (flatRows f rows).map Prod.fst =
        (rows.map fun r => (r, (rowOut f r).length)).flatMap (fun p => List.replicate p.2 p.1) ∧
      (rows.map fun r => (r, (rowOut f r).length)).map Prod.fst = rows := by
  refine ⟨?_, by induction rows <;> simp_all⟩
  rw [flatRows_fst]; simp [List.flatMap_map]

end RuntimeCore.Emitter
