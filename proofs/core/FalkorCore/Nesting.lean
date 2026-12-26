import FalkorCore.Value
/-!
# Bounded nesting where a query builds a value (`check_nesting`, value.rs, #4471)

| Lean | Rust (`graph/src/runtime/value.rs`) |
| --- | --- |
| `MAX_VALUE_NESTING` | `MAX_VALUE_NESTING` (4096) |
| `height` / `heightL` / `heightM` | the doc-comments' measure: `[]` and `{}` are one level, a path is one level, a scalar none |
| `Memo`, `Memo.insert` | `measured: FxHashMap<usize, usize>` (address ↦ height) |
| `addr` (a parameter) | `Arc::as_ptr(..).addr()` when `Arc::strong_count > 1`, else `None` |
| `heightWithin` / `step` | `height_within` |
| `tallest` / `tallestM` | `tallest` over a list's items / a map's values |
| `checkLoop`, `checkNestedChildren` | `check_nested_children` |
| `checkNesting` | `check_nesting` |
| `fits` | the specification every other project's model calls |

`AddrOk addr`: two values at one address have the same height. The values are borrowed for the
whole check (the doc-comment's argument), so an address names one live allocation; this is a
guarantee of Rust's borrow rules, not of other FalkorDB code.

* `heightWithin_spec` — `Ok(h)` is exactly the height and `h ≤ limit`; `Err` exactly when the
  height exceeds `limit`; the memo stays sound.
* **`checkNesting_eq_fits`** — `check_nesting(cs)` is `Ok` iff every child is at most
  `MAX - 1` deep, i.e. the container built around them is at most `MAX` deep
  (`fits_list_iff`), whatever the addresses and sharing.
-/
namespace FalkorCore.Nest

variable {F : Type}

def MAX_VALUE_NESTING : Nat := 4096

/-- `value_nesting_error()` (value.rs). -/
def valueNestingError : String := "Value nesting exceeds the maximum depth of 4096"

mutual
/-- Levels: a list or map is one more than its tallest child, a path is one, a scalar none. -/
def height : V F → Nat
  | .list l => heightL l + 1
  | .map m => heightM m + 1
  | .path _ => 1
  | _ => 0
def heightL : List (V F) → Nat
  | [] => 0
  | x :: xs => max (height x) (heightL xs)
def heightM : List (String × V F) → Nat
  | [] => 0
  | (_, x) :: xs => max (height x) (heightM xs)
end

/-- `matches!(child, Value::List(_) | Value::Map(_))`. -/
def isLM : V F → Bool
  | .list _ | .map _ => true
  | _ => false

/-- `matches!(child, Value::List(_) | Value::Map(_) | Value::Path(_))`. -/
def isLMP : V F → Bool
  | .list _ | .map _ | .path _ => true
  | _ => false

abbrev Memo := Nat → Option Nat

def Memo.insert (m : Memo) (a h : Nat) : Memo := fun x => if x = a then some h else m x

/-- `height_within`'s body once the children's walk is known: the `limit == 0` check, the memo
lookup, then `tallest_child + 1`, recorded under the address. -/
def step (address : Option Nat) (limit : Nat) (m : Memo)
    (body : Nat → Memo → Except String (Nat × Memo)) : Except String (Nat × Memo) :=
  if limit = 0 then .error valueNestingError else
  match address.bind m with
  | some h => if h ≤ limit then .ok (h, m) else .error valueNestingError
  | none =>
    match body (limit - 1) m with
    | .error e => .error e
    | .ok (t, m') =>
      .ok (t + 1, match address with
        | some a => m'.insert a (t + 1)
        | none => m')

mutual
-- RUST graph/src/runtime/value.rs `height_within` [PROVEN] Nest.heightWithin/step (memo by address, AddrOk): heightWithin_spec
/-- `height_within(container, limit, measured)` (value.rs). Only a shared list or map has an
address; a path (and, unreachably, a scalar) walks nothing (`_ => 0`). -/
def heightWithin (addr : V F → Option Nat) : V F → Nat → Memo → Except String (Nat × Memo)
  | .list items, limit, m => step (addr (.list items)) limit m (fun l m => tallest addr items l m 0)
  | .map kvs, limit, m => step (addr (.map kvs)) limit m (fun l m => tallestM addr kvs l m 0)
  | _, limit, m => step none limit m (fun _ m => .ok (0, m))
-- RUST graph/src/runtime/value.rs `tallest` [PROVEN] Nest.tallest/tallestM (list items / map values; `tallest = tallest.max(height)`): tallest_spec, tallestM_spec
/-- `tallest(children, limit, measured)` (value.rs) over a list's items; `acc` is the running
`tallest`. `stacker::maybe_grow` only moves the stack. -/
def tallest (addr : V F → Option Nat) : List (V F) → Nat → Memo → Nat → Except String (Nat × Memo)
  | [], _, m, acc => .ok (acc, m)
  | c :: cs, limit, m, acc =>
    if isLMP c then
      match heightWithin addr c limit m with
      | .error e => .error e
      | .ok (h, m') => tallest addr cs limit m' (max acc h)
    else tallest addr cs limit m acc
/-- `tallest(map.values(), ..)`. -/
def tallestM (addr : V F → Option Nat) : List (String × V F) → Nat → Memo → Nat →
    Except String (Nat × Memo)
  | [], _, m, acc => .ok (acc, m)
  | (_, c) :: cs, limit, m, acc =>
    if isLMP c then
      match heightWithin addr c limit m with
      | .error e => .error e
      | .ok (h, m') => tallestM addr cs limit m' (max acc h)
    else tallestM addr cs limit m acc
end

/-- `for child in once(first).chain(rest)`: a list or map child is measured against
`MAX_VALUE_NESTING - 1`, sharing one memo. -/
def checkLoop (addr : V F → Option Nat) : List (V F) → Memo → Except String Unit
  | [], _ => .ok ()
  | c :: cs, m =>
    if isLM c then
      match heightWithin addr c (MAX_VALUE_NESTING - 1) m with
      | .error e => .error e
      | .ok (_, m') => checkLoop addr cs m'
    else checkLoop addr cs m

-- RUST graph/src/runtime/value.rs `check_nested_children` [PROVEN] Nest.checkNestedChildren (= checkLoop from an empty memo): checkNesting_eq_fits
/-- `check_nested_children(first, rest)` (value.rs). -/
def checkNestedChildren (addr : V F → Option Nat) (first : V F) (rest : List (V F)) :
    Except String Unit :=
  checkLoop addr (first :: rest) (fun _ => none)

-- RUST graph/src/runtime/value.rs `check_nesting` [PROVEN] Nest.checkNesting (`find` the first list/map child = dropWhile, then check_nested_children on it and the rest): checkNesting_eq_fits, fits_list_iff, fits_map_iff, fits_nil, fits_scalar
/-- `check_nesting(children)` (value.rs). -/
def checkNesting (addr : V F → Option Nat) (cs : List (V F)) : Except String Unit :=
  match cs.dropWhile (fun c => !isLM c) with
  | [] => .ok ()
  | first :: rest => checkNestedChildren addr first rest

/-- What `check_nesting` decides: every child at most `MAX - 1` deep. The other projects' models
call this; `checkNesting_eq_fits` is the link to the Rust. -/
def fits (cs : List (V F)) : Except String Unit :=
  if cs.all (fun c => decide (height c ≤ MAX_VALUE_NESTING - 1)) then .ok ()
  else .error valueNestingError

/-! ## Proofs -/

/-- Two values at one address have one height (borrowed for the whole check). -/
def AddrOk (addr : V F → Option Nat) : Prop :=
  ∀ v w a, addr v = some a → addr w = some a → height v = height w

/-- The memo is sound: an entry is the height of whatever value has that address. -/
def Good (addr : V F → Option Nat) (m : Memo) : Prop :=
  ∀ a h, m a = some h → ∀ w, addr w = some a → height w = h

theorem good_empty (addr : V F → Option Nat) : Good addr (fun _ => none) := by
  intro a h hm; simp at hm

theorem good_insert {addr : V F → Option Nat} {m : Memo} (hA : AddrOk addr) (hm : Good addr m)
    (v : V F) (a : Nat) (hv : addr v = some a) : Good addr (m.insert a (height v)) := by
  intro b h hb w hw
  simp only [Memo.insert] at hb
  by_cases hab : b = a
  · subst hab; simp at hb; subst hb; exact hA w v b hw hv
  · simp [hab] at hb; exact hm b h hb w hw

/-- The spec of one measured container. -/
def Spec (addr : V F → Option Nat) (v : V F) (limit : Nat) :
    Except String (Nat × Memo) → Prop
  | .ok (h, m') => h = height v ∧ h ≤ limit ∧ Good addr m'
  | .error e => limit < height v ∧ e = valueNestingError

/-- `step` meets the spec when the body measures the children's height `hc`. -/
theorem step_spec {addr : V F → Option Nat} (hA : AddrOk addr) {m : Memo} (hm : Good addr m)
    (v : V F) (address : Option Nat) (haddr : ∀ a, address = some a → addr v = some a)
    (limit hc : Nat) (hv : height v = hc + 1)
    (body : Nat → Memo → Except String (Nat × Memo))
    (hb : match body (limit - 1) m with
      | .ok (t, m') => t = hc ∧ t ≤ limit - 1 ∧ Good addr m'
      | .error e => limit - 1 < hc ∧ e = valueNestingError) :
    Spec addr v limit (step address limit m body) := by
  unfold step
  split
  · exact ⟨by omega, rfl⟩
  · cases hlook : address.bind m with
    | some h =>
      obtain ⟨a, ha, hma⟩ : ∃ a, address = some a ∧ m a = some h := by
        cases haddr' : address with
        | none => simp [haddr'] at hlook
        | some a => exact ⟨a, rfl, by simpa [haddr'] using hlook⟩
      have hh : height v = h := hm a h hma v (haddr a ha)
      show Spec addr v limit (if h ≤ limit then .ok (h, m) else .error valueNestingError)
      split
      · exact ⟨hh.symm, by assumption, hm⟩
      · exact ⟨by omega, rfl⟩
    | none =>
      simp only
      revert hb
      cases body (limit - 1) m with
      | error e => intro hb; exact ⟨by omega, hb.2⟩
      | ok p =>
        obtain ⟨t, m'⟩ := p
        intro ⟨ht, htl, hm'⟩
        refine ⟨by omega, by omega, ?_⟩
        cases haddr' : address with
        | none => exact hm'
        | some a =>
          simp only
          rw [show t + 1 = height v by omega]
          exact good_insert hA hm' v a (haddr a haddr')

theorem height_isLMP_pos (v : V F) (h : isLMP v = true) : 1 ≤ height v := by
  cases v <;> simp_all [isLMP, height]

theorem height_not_isLMP (v : V F) (h : isLMP v = false) : height v = 0 := by
  cases v <;> simp_all [isLMP, height]

mutual
theorem heightWithin_spec {addr : V F → Option Nat} (hA : AddrOk addr) :
    ∀ (v : V F) (limit : Nat) (m : Memo), Good addr m → isLMP v = true →
      Spec addr v limit (heightWithin addr v limit m)
  | .list items, limit, m, hm, _ => by
    simp only [heightWithin]
    apply step_spec hA hm (.list items) _ (fun a h => h) limit (heightL items) (by simp [height])
    have := tallest_spec hA items (limit - 1) m 0 hm
    revert this
    cases tallest addr items (limit - 1) m 0 with
    | error e => intro h; exact h
    | ok p => obtain ⟨t, m'⟩ := p; intro ⟨h1, h2, h3⟩; simp at h1; exact ⟨h1, by omega, h3⟩
  | .map kvs, limit, m, hm, _ => by
    simp only [heightWithin]
    apply step_spec hA hm (.map kvs) _ (fun a h => h) limit (heightM kvs) (by simp [height])
    have := tallestM_spec hA kvs (limit - 1) m 0 hm
    revert this
    cases tallestM addr kvs (limit - 1) m 0 with
    | error e => intro h; exact h
    | ok p => obtain ⟨t, m'⟩ := p; intro ⟨h1, h2, h3⟩; simp at h1; exact ⟨h1, by omega, h3⟩
  | .path ps, limit, m, hm, _ => by
    simp only [heightWithin]
    apply step_spec hA hm (.path ps) none (fun a h => by cases h) limit 0 (by simp [height])
    simp [hm]
  | .null, _, _, _, h | .bool _, _, _, _, h | .int _, _, _, _, h | .float _, _, _, _, h
  | .str _, _, _, _, h | .node _, _, _, _, h | .rel _, _, _, _, h | .vec _, _, _, _, h
  | .point _ _, _, _, _, h | .datetime _, _, _, _, h | .date _, _, _, _, h | .time _, _, _, _, h
  | .duration _, _, _, _, h => by simp [isLMP] at h
theorem tallest_spec {addr : V F → Option Nat} (hA : AddrOk addr) :
    ∀ (cs : List (V F)) (limit : Nat) (m : Memo) (acc : Nat), Good addr m →
      match tallest addr cs limit m acc with
      | .ok (t, m') => t = max acc (heightL cs) ∧ heightL cs ≤ limit ∧ Good addr m'
      | .error e => limit < heightL cs ∧ e = valueNestingError
  | [], limit, m, acc, hm => by simp [tallest, heightL, hm]
  | c :: cs, limit, m, acc, hm => by
    simp only [tallest]
    by_cases hc : isLMP c = true
    · simp only [hc, ite_true]
      have h1 := heightWithin_spec hA c limit m hm hc
      revert h1
      cases heightWithin addr c limit m with
      | error e => intro ⟨h1, h2⟩; exact ⟨by simp only [heightL]; omega, h2⟩
      | ok p =>
        obtain ⟨h, m'⟩ := p
        intro ⟨h1, h2, h3⟩
        simp only
        have := tallest_spec hA cs limit m' (max acc h) h3
        revert this
        cases tallest addr cs limit m' (max acc h) with
        | error e => intro ⟨h4, h5⟩; exact ⟨by simp only [heightL]; omega, h5⟩
        | ok q =>
          obtain ⟨t, m''⟩ := q; intro ⟨h4, h5, h6⟩
          exact ⟨by simp only [heightL]; omega, by simp only [heightL]; omega, h6⟩
    · have h0 := height_not_isLMP c (by simpa using hc)
      simp only [hc, Bool.false_eq_true, ite_false]
      have := tallest_spec hA cs limit m acc hm
      revert this
      cases tallest addr cs limit m acc with
      | error e => intro ⟨h4, h5⟩; exact ⟨by simp only [heightL]; omega, h5⟩
      | ok q =>
        obtain ⟨t, m''⟩ := q; intro ⟨h4, h5, h6⟩
        exact ⟨by simp only [heightL]; omega, by simp only [heightL]; omega, h6⟩
theorem tallestM_spec {addr : V F → Option Nat} (hA : AddrOk addr) :
    ∀ (cs : List (String × V F)) (limit : Nat) (m : Memo) (acc : Nat), Good addr m →
      match tallestM addr cs limit m acc with
      | .ok (t, m') => t = max acc (heightM cs) ∧ heightM cs ≤ limit ∧ Good addr m'
      | .error e => limit < heightM cs ∧ e = valueNestingError
  | [], limit, m, acc, hm => by simp [tallestM, heightM, hm]
  | (k, c) :: cs, limit, m, acc, hm => by
    simp only [tallestM]
    by_cases hc : isLMP c = true
    · simp only [hc, ite_true]
      have h1 := heightWithin_spec hA c limit m hm hc
      revert h1
      cases heightWithin addr c limit m with
      | error e => intro ⟨h1, h2⟩; exact ⟨by simp only [heightM]; omega, h2⟩
      | ok p =>
        obtain ⟨h, m'⟩ := p
        intro ⟨h1, h2, h3⟩
        simp only
        have := tallestM_spec hA cs limit m' (max acc h) h3
        revert this
        cases tallestM addr cs limit m' (max acc h) with
        | error e => intro ⟨h4, h5⟩; exact ⟨by simp only [heightM]; omega, h5⟩
        | ok q =>
          obtain ⟨t, m''⟩ := q; intro ⟨h4, h5, h6⟩
          exact ⟨by simp only [heightM]; omega, by simp only [heightM]; omega, h6⟩
    · have h0 := height_not_isLMP c (by simpa using hc)
      simp only [hc, Bool.false_eq_true, ite_false]
      have := tallestM_spec hA cs limit m acc hm
      revert this
      cases tallestM addr cs limit m acc with
      | error e => intro ⟨h4, h5⟩; exact ⟨by simp only [heightM]; omega, h5⟩
      | ok q =>
        obtain ⟨t, m''⟩ := q; intro ⟨h4, h5, h6⟩
        exact ⟨by simp only [heightM]; omega, by simp only [heightM]; omega, h6⟩
end

/-- A child that is neither a list nor a map always fits: a path is one level. -/
theorem height_not_isLM (v : V F) (h : isLM v = false) : height v ≤ 1 := by
  cases v <;> simp_all [isLM, height]

theorem checkLoop_spec {addr : V F → Option Nat} (hA : AddrOk addr) :
    ∀ (cs : List (V F)) (m : Memo), Good addr m →
      checkLoop addr cs m = fits cs
  | [], m, _ => by simp [checkLoop, fits]
  | c :: cs, m, hm => by
    simp only [checkLoop]
    by_cases hc : isLM c = true
    · simp only [hc, ite_true]
      have hp : isLMP c = true := by cases c <;> simp_all [isLM, isLMP]
      have h1 := heightWithin_spec hA c (MAX_VALUE_NESTING - 1) m hm hp
      revert h1
      cases heightWithin addr c (MAX_VALUE_NESTING - 1) m with
      | error e =>
        intro ⟨h1, h2⟩
        subst h2
        simp only [fits, List.all_cons]
        have : decide (height c ≤ MAX_VALUE_NESTING - 1) = false := by simp; omega
        simp [this]
      | ok p =>
        obtain ⟨h, m'⟩ := p
        intro ⟨h1, h2, h3⟩
        simp only
        rw [checkLoop_spec hA cs m' h3]
        have : decide (height c ≤ MAX_VALUE_NESTING - 1) = true := by simp; omega
        simp [fits, List.all_cons, this]
    · have hc' : isLM c = false := by simpa using hc
      simp only [hc', Bool.false_eq_true, ite_false]
      rw [checkLoop_spec hA cs m hm]
      have := height_not_isLM c hc'
      have : decide (height c ≤ MAX_VALUE_NESTING - 1) = true :=
        decide_eq_true (by unfold MAX_VALUE_NESTING; omega)
      simp [fits, List.all_cons, this]

theorem fits_dropWhile (cs : List (V F)) :
    fits (cs.dropWhile (fun c => !isLM c)) = fits cs := by
  induction cs with
  | nil => rfl
  | cons c cs ih =>
    simp only [List.dropWhile]
    cases hc : isLM c with
    | true => simp
    | false =>
      simp only [Bool.not_false]
      rw [ih]
      have := height_not_isLM c hc
      have : decide (height c ≤ MAX_VALUE_NESTING - 1) = true :=
        decide_eq_true (by unfold MAX_VALUE_NESTING; omega)
      simp [fits, List.all_cons, this]

/-- **`check_nesting` = `fits`**: whatever the addresses and however the children share
lists and maps, the memoised walk decides exactly "every child at most `MAX - 1` deep". -/
theorem checkNesting_eq_fits {addr : V F → Option Nat} (hA : AddrOk addr) (cs : List (V F)) :
    checkNesting addr cs = fits cs := by
  unfold checkNesting
  rw [← fits_dropWhile cs]
  cases h : cs.dropWhile (fun c => !isLM c) with
  | nil => rfl
  | cons first rest =>
    simp only [checkNestedChildren]
    exact checkLoop_spec hA (first :: rest) _ (good_empty addr)

theorem fits_ok_iff (cs : List (V F)) :
    fits cs = .ok () ↔ ∀ c ∈ cs, height c ≤ MAX_VALUE_NESTING - 1 := by
  unfold fits
  by_cases h : cs.all (fun c => decide (height c ≤ MAX_VALUE_NESTING - 1)) = true
  · simp only [h, ite_true, true_iff]
    simpa using h
  · simp only [h, Bool.false_eq_true, ite_false, reduceCtorEq, false_iff]
    intro h'; apply h; simpa using h'

theorem fits_error (cs : List (V F)) (e : String) (h : fits cs = .error e) :
    e = valueNestingError := by
  unfold fits at h; split at h <;> simp_all

theorem heightL_le_iff (cs : List (V F)) (n : Nat) :
    heightL cs ≤ n ↔ ∀ c ∈ cs, height c ≤ n := by
  induction cs with
  | nil => simp [heightL]
  | cons c cs ih => rw [heightL, Nat.max_le, ih]; simp

theorem heightM_le_iff (kvs : List (String × V F)) (n : Nat) :
    heightM kvs ≤ n ↔ ∀ p ∈ kvs, height p.2 ≤ n := by
  induction kvs with
  | nil => simp [heightM]
  | cons p kvs ih => obtain ⟨k, v⟩ := p; rw [heightM, Nat.max_le, ih]; simp

/-- The list built from children that pass is at most `MAX` deep, and only then. -/
theorem fits_list_iff (cs : List (V F)) :
    fits cs = .ok () ↔ height (V.list cs) ≤ MAX_VALUE_NESTING := by
  rw [fits_ok_iff, height, ← heightL_le_iff]
  unfold MAX_VALUE_NESTING; omega

/-- The map built from values that pass is at most `MAX` deep, and only then. -/
theorem fits_map_iff (kvs : List (String × V F)) :
    fits (kvs.map Prod.snd) = .ok () ↔ height (V.map kvs) ≤ MAX_VALUE_NESTING := by
  rw [fits_ok_iff, height, show (heightM kvs + 1 ≤ MAX_VALUE_NESTING) ↔
    heightM kvs ≤ MAX_VALUE_NESTING - 1 by unfold MAX_VALUE_NESTING; omega, heightM_le_iff]
  simp only [List.mem_map]
  exact ⟨fun h p hp => h _ ⟨p, hp, rfl⟩, fun h c ⟨p, hp, hc⟩ => hc ▸ h p hp⟩

theorem fits_nil : fits ([] : List (V F)) = .ok () := rfl

/-- A container of scalars always fits. -/
theorem fits_scalar (cs : List (V F)) (h : ∀ c ∈ cs, isLMP c = false) : fits cs = .ok () := by
  rw [fits_ok_iff]
  intro c hc; rw [height_not_isLMP c (h c hc)]; decide

/-- `k` nested lists around `x`. -/
def nest (x : V F) : Nat → V F
  | 0 => x
  | k + 1 => .list [nest x k]

theorem height_nest (k : Nat) : height (nest (.null : V F) k) = k := by
  induction k with
  | zero => rfl
  | succ k ih => simp [nest, height, heightL, ih]

/-- The cap, pinned: wrapping `MAX - 1` levels fits, wrapping `MAX` does not. -/
theorem fits_nest (k : Nat) :
    fits [nest (.null : V F) k] = .ok () ↔ k ≤ MAX_VALUE_NESTING - 1 := by
  rw [fits_ok_iff]; simp [height_nest]

end FalkorCore.Nest
