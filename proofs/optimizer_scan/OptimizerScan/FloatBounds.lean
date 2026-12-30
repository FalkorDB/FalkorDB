import OptimizerScan.IdSeek
/-!
# `first_id_ge` / `last_id_le` (`runtime/runtime.rs`): the id bounds of a float operand

An id comparison `id(n) op v` with a float `v` compares `(id as f64)` with `v`. `evaluate_id_filter`
turns it into a range of ids with `first_id_ge(v)` (the least `i` with `(i as f64) >= v`) and
`last_id_le(v)` (the greatest `i` with `(i as f64) <= v`); `IdSeek.V.float c f` carries the pair.
Each has a fast path for `|v| < 2^53` (`v.ceil()` / `v.floor()`, exact there) and otherwise the
binary search `first_id_where` (`IdSeek.firstIdWhereRust`) over the monotone cast `i as f64`.

The core has no IEEE-754 model, so the `f64` facts the code relies on are the hypotheses of the
structure `Ieee` (the spec of `f64::ceil`, `f64::floor`, `i128 as f64` (round to nearest, monotone,
exact up to 2^53) and the `f64` order), not facts about other Rust code. `Ieee.int` shows they
are satisfiable.

* `firstIdGe_spec`: for a float `f` (NaN, infinities included), every id `i` in `i64`:
  `(i as f64) >= f ↔ first_id_ge(f) <= i`.
* `lastIdLe_spec`: for a non-NaN float `f`: `(i as f64) <= f ↔ i <= last_id_le(f)`
  (`evaluate_id_filter` only calls it for a non-NaN float).
-/
namespace OptimizerScan.FloatBounds

open OptimizerScan.IdSeek

/-- The `f64` facts `first_id_ge` / `last_id_le` rely on. `R` is the finite values; `ofInt i` is the
real number `i`, `cast i` is `i as f64`, `big f` is `f.abs() >= 2^53`. -/
structure Ieee where
  R : Type
  le : R → R → Bool
  ofInt : Int → R
  cast : Int → R
  big : R → Bool
  ceilI : R → Int
  floorI : R → Int
  le_total : ∀ a b, le a b = true ∨ le b a = true
  le_trans : ∀ a b c, le a b = true → le b c = true → le a c = true
  ofInt_le : ∀ i j, i ≤ j → le (ofInt i) (ofInt j) = true
  ofInt_lt : ∀ i j, i < j → le (ofInt j) (ofInt i) = false
  cast_mono : ∀ i j, i ≤ j → le (cast i) (cast j) = true
  cast_exact : ∀ i, -2 ^ 53 ≤ i → i ≤ 2 ^ 53 → cast i = ofInt i
  small_lo : ∀ f, big f = false → le f (ofInt (-2 ^ 53)) = false
  small_hi : ∀ f, big f = false → le (ofInt (2 ^ 53)) f = false
  ceil_spec : ∀ f i, le f (ofInt i) = true ↔ ceilI f ≤ i
  floor_spec : ∀ f i, le (ofInt i) f = true ↔ i ≤ floorI f

/-- The `f64` values `first_id_ge` / `last_id_le` take: finite, infinite or NaN. -/
inductive Fl (R : Type) | fin (r : R) | pinf | ninf | nan

variable (I : Ieee)

/-- `(x as f64) >= f` (any `x`, an `f64` that is finite). -/
def geF (x : I.R) : Fl I.R → Bool
  | .fin r => I.le r x
  | .pinf => false
  | .ninf => true
  | .nan => false

/-- `(x as f64) > f`. -/
def gtF (x : I.R) : Fl I.R → Bool
  | .fin r => !I.le x r
  | .pinf => false
  | .ninf => true
  | .nan => false

/-- `f.abs() < 2^53`: false for an infinity and for NaN. -/
def small : Fl I.R → Bool
  | .fin r => !I.big r
  | _ => false

-- RUST graph/src/runtime/runtime.rs `first_id_ge` [PROVEN] FloatBounds.firstIdGe: firstIdGe_spec ((i as f64) >= f ↔ first_id_ge(f) <= i for every f64 incl. NaN/inf, every i64 id); f64 facts are the hypothesis structure FloatBounds.Ieee (IEEE ceil/floor/cast spec, satisfiable: Ieee.int), not other Rust code. Its result is the c of IdSeek.V.float c f
/-- `first_id_ge` (`runtime.rs`): `f.ceil() as i128` below 2^53, else the search. -/
def firstIdGe : Fl I.R → Int
  | .fin r => if I.big r = false then I.ceilI r else firstIdWhereRust (fun x => geF I (I.cast x) (.fin r))
  | f => firstIdWhereRust (fun x => geF I (I.cast x) f)

-- RUST graph/src/runtime/runtime.rs `last_id_le` [PROVEN] FloatBounds.lastIdLe: lastIdLe_spec ((i as f64) <= f ↔ i <= last_id_le(f) for every non-NaN f64, every i64 id); f64 facts as FloatBounds.Ieee. Its result is the f of IdSeek.V.float c f
/-- `last_id_le` (`runtime.rs`): `f.floor() as i128` below 2^53, else the search for the first id
above `f`, minus one. -/
def lastIdLe : Fl I.R → Int
  | .fin r => if I.big r = false then I.floorI r else firstIdWhereRust (fun x => gtF I (I.cast x) (.fin r)) - 1
  | f => firstIdWhereRust (fun x => gtF I (I.cast x) f) - 1

theorem geF_mono (f : Fl I.R) (x y : Int) (h : x ≤ y) (hx : geF I (I.cast x) f = true) :
    geF I (I.cast y) f = true := by
  cases f with
  | fin r => exact I.le_trans _ _ _ hx (I.cast_mono x y h)
  | pinf => simp [geF] at hx
  | ninf => rfl
  | nan => simp [geF] at hx

theorem gtF_mono (f : Fl I.R) (x y : Int) (h : x ≤ y) (hx : gtF I (I.cast x) f = true) :
    gtF I (I.cast y) f = true := by
  cases f with
  | fin r =>
    simp only [gtF, Bool.not_eq_true'] at hx ⊢
    cases hy : I.le (I.cast y) r
    · rfl
    · rw [I.le_trans _ _ _ (I.cast_mono x y h) hy] at hx; exact absurd hx (by simp)
  | pinf => simp [gtF] at hx
  | ninf => rfl
  | nan => simp [gtF] at hx

/-- `(x as f64) <= f` (`f` not NaN). -/
def leF (x : I.R) : Fl I.R → Bool
  | .fin r => I.le x r
  | .pinf => true
  | .ninf => false
  | .nan => false

def Fl.isNan {R : Type} : Fl R → Bool
  | .nan => true
  | _ => false

theorem leF_eq_not_gtF (x : I.R) (f : Fl I.R) (hn : f.isNan = false) :
    leF I x f = !gtF I x f := by
  cases f <;> simp_all [leF, gtF, Fl.isNan]

/-- `r.ceil()` is the least id `i` with `(i as f64) >= r`, for `|r| < 2^53`. -/
theorem fast_ge (r : I.R) (hb : I.big r = false) (i : Int) :
    I.le r (I.cast i) = true ↔ I.ceilI r ≤ i := by
  by_cases hlo : i < -2 ^ 53
  · have hc : I.le (I.cast i) (I.cast (-2 ^ 53)) = true := I.cast_mono _ _ (by omega)
    rw [I.cast_exact (-2 ^ 53) (by omega) (by omega)] at hc
    constructor
    · intro hr
      have := I.le_trans _ _ _ hr hc
      rw [I.small_lo r hb] at this; exact absurd this (by simp)
    · intro hc2
      have h3 := (I.ceil_spec r i).mpr hc2
      have h4 : I.le (I.ofInt i) (I.ofInt (-2 ^ 53)) = true := I.ofInt_le _ _ (by omega)
      have := I.le_trans _ _ _ h3 h4
      rw [I.small_lo r hb] at this; exact absurd this (by simp)
  · by_cases hhi : 2 ^ 53 < i
    · have hc : I.le (I.cast (2 ^ 53)) (I.cast i) = true := I.cast_mono _ _ (by omega)
      rw [I.cast_exact (2 ^ 53) (by omega) (by omega)] at hc
      have hr : I.le r (I.ofInt (2 ^ 53)) = true := by
        rcases I.le_total r (I.ofInt (2 ^ 53)) with h | h
        · exact h
        · rw [I.small_hi r hb] at h; exact absurd h (by simp)
      have h1 := I.le_trans _ _ _ hr hc
      have h2 : I.ceilI r ≤ 2 ^ 53 := (I.ceil_spec r _).mp hr
      exact ⟨fun _ => by omega, fun _ => h1⟩
    · rw [I.cast_exact i (by omega) (by omega)]
      exact I.ceil_spec r i

/-- `r.floor()` is the greatest id `i` with `(i as f64) <= r`, for `|r| < 2^53`. -/
theorem fast_le (r : I.R) (hb : I.big r = false) (i : Int) :
    I.le (I.cast i) r = true ↔ i ≤ I.floorI r := by
  by_cases hlo : i < -2 ^ 53
  · have hr : I.le (I.ofInt (-2 ^ 53)) r = true := by
      rcases I.le_total (I.ofInt (-2 ^ 53)) r with h | h
      · exact h
      · rw [I.small_lo r hb] at h; exact absurd h (by simp)
    have hc : I.le (I.cast i) (I.cast (-2 ^ 53)) = true := I.cast_mono _ _ (by omega)
    rw [I.cast_exact (-2 ^ 53) (by omega) (by omega)] at hc
    have h1 := I.le_trans _ _ _ hc hr
    have h2 : I.le (I.ofInt i) r = true :=
      I.le_trans _ _ _ (I.ofInt_le _ _ (by omega)) hr
    exact ⟨fun _ => (I.floor_spec r i).mp h2, fun _ => h1⟩
  · by_cases hhi : 2 ^ 53 < i
    · have hc : I.le (I.cast (2 ^ 53)) (I.cast i) = true := I.cast_mono _ _ (by omega)
      rw [I.cast_exact (2 ^ 53) (by omega) (by omega)] at hc
      constructor
      · intro h
        have := I.le_trans _ _ _ hc h
        rw [I.small_hi r hb] at this; exact absurd this (by simp)
      · intro h
        have h2 := (I.floor_spec r i).mpr h
        have := I.le_trans _ _ _ (I.ofInt_le (2 ^ 53) i (by omega)) h2
        rw [I.small_hi r hb] at this; exact absurd this (by simp)
    · rw [I.cast_exact i (by omega) (by omega)]
      exact I.floor_spec r i

/-- **PROVEN** (`first_id_ge`): for every `f64` `f` (NaN and the infinities included) and every
`i64` id `i`, `(i as f64) >= f ↔ first_id_ge(f) <= i`. So the range `first_id_ge(f)..` is exactly
the ids whose cast is not below `f`. -/
theorem firstIdGe_spec (f : Fl I.R) (i : Int) (h1 : -2 ^ 63 ≤ i) (h2 : i < 2 ^ 63) :
    geF I (I.cast i) f = true ↔ firstIdGe I f ≤ i := by
  have slow : ∀ g : Fl I.R, geF I (I.cast i) g = true ↔
      firstIdWhereRust (fun x => geF I (I.cast x) g) ≤ i :=
    fun g => firstIdWhereRust_iff _ (geF_mono I g) i h1 h2
  cases f with
  | fin r =>
    by_cases hb : I.big r = false
    · simp only [firstIdGe, hb, ite_true, geF]
      exact fast_ge I r hb i
    · simp only [firstIdGe, hb]
      exact slow (.fin r)
  | pinf => exact slow .pinf
  | ninf => exact slow .ninf
  | nan => exact slow .nan

/-- **PROVEN** (`last_id_le`): for every non-NaN `f64` `f` and every `i64` id `i`,
`(i as f64) <= f ↔ i <= last_id_le(f)`. -/
theorem lastIdLe_spec (f : Fl I.R) (hn : f.isNan = false) (i : Int) (h1 : -2 ^ 63 ≤ i)
    (h2 : i < 2 ^ 63) : leF I (I.cast i) f = true ↔ i ≤ lastIdLe I f := by
  have slow : ∀ g : Fl I.R, g.isNan = false → (leF I (I.cast i) g = true ↔
      i ≤ firstIdWhereRust (fun x => gtF I (I.cast x) g) - 1) := by
    intro g hg
    have h := firstIdWhereRust_iff _ (gtF_mono I g) i h1 h2
    rw [leF_eq_not_gtF I _ g hg]
    constructor
    · intro hq
      by_cases hc : i ≤ (firstIdWhereRust fun x => gtF I (I.cast x) g) - 1
      · exact hc
      · have := h.mpr (by omega)
        rw [this] at hq
        exact absurd hq (by simp)
    · intro hle
      cases hq : gtF I (I.cast i) g
      · rfl
      · have := h.mp hq
        omega
  cases f with
  | fin r =>
    by_cases hb : I.big r = false
    · simp only [lastIdLe, hb, ite_true, leF]
      exact fast_le I r hb i
    · simp only [lastIdLe, hb, ite_false]
      exact slow (.fin r) rfl
  | pinf => exact slow .pinf rfl
  | ninf => exact slow .ninf rfl
  | nan => simp [Fl.isNan] at hn

/-- The hypotheses are satisfiable: the integers with the identity cast (every `f64` below 2^53
is an integer there). -/
def Ieee.int : Ieee where
  R := Int
  le a b := decide (a ≤ b)
  ofInt := id
  cast := id
  big f := decide (2 ^ 53 ≤ f ∨ f ≤ -2 ^ 53)
  ceilI := id
  floorI := id
  le_total a b := by simp; omega
  le_trans a b c := by simp; omega
  ofInt_le i j h := by simpa using h
  ofInt_lt i j h := by simp; omega
  cast_mono i j h := by simpa using h
  cast_exact _ _ _ := rfl
  small_lo f h := by simp at h ⊢; omega
  small_hi f h := by simp at h ⊢; omega
  ceil_spec _ _ := by simp
  floor_spec _ _ := by simp

end OptimizerScan.FloatBounds
