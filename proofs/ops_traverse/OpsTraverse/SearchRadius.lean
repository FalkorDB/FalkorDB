/-
`search_radius` (graph/src/index/mod.rs).

`radius_m.mul_add(1.0 + RADIUS_SLACK_REL, RADIUS_SLACK_M)`: one fused multiply-add, rounded once. It is
the radius an index searches for a `distance()` radius of `radius_m`; the slack makes it wide enough to
hold every point `distance()` accepts, and the retained filter removes what the slack lets in.

f64 is abstract (a value map `val` into the rationals and a round-to-nearest `rnd` with the two laws
IEEE rounding has: monotone, and the identity on representable values). The constant
`1.0 + RADIUS_SLACK_REL` is `c` (a float of value at least 1, true of the f64 nearest 1.000001) and
`RADIUS_SLACK_M = 5.0` is `slack`.

Proven: the search radius is never narrower than the radius asked for (`searchRadius_ge`), so no point
`distance()` accepts is lost to rounding, and is exactly the fused value (`searchRadius_val`).
Finite, non-negative radii; an overflowing result is `+inf`, which is wider still.
-/
namespace OpsTraverse.SearchRadius

/-- An abstract f64: values in `Rat`, round-to-nearest into the floats. -/
structure Fl (F : Type) where
  val : F → Rat
  rnd : Rat → F
  /-- Rounding is monotone. -/
  rnd_mono : ∀ x y, x ≤ y → val (rnd x) ≤ val (rnd y)
  /-- Rounding a representable value changes nothing. -/
  rnd_val : ∀ f, val (rnd (val f)) = val f

variable {F : Type}

/-- `f64::mul_add`: `a * b + c` computed exactly, rounded once. -/
def Fl.fma (m : Fl F) (a b c : F) : F := m.rnd (m.val a * m.val b + m.val c)

-- RUST graph/src/index/mod.rs `search_radius` [PROVEN] SearchRadius.searchRadius (fused multiply-add on an abstract float model), searchRadius_val, searchRadius_ge (the searched radius never undercuts the requested one)
/-- `search_radius`: `c = 1.0 + RADIUS_SLACK_REL`, `slack = RADIUS_SLACK_M`. -/
def searchRadius (m : Fl F) (c slack : F) (radius : F) : F := m.fma radius c slack

theorem searchRadius_val (m : Fl F) (c slack radius : F) :
    m.val (searchRadius m c slack radius) = m.val (m.rnd (m.val radius * m.val c + m.val slack)) := rfl

/-- **The index searches at least the asked radius**: with `1 ≤ c` and `0 ≤ slack`, a non-negative
radius never shrinks, so every point within `radius_m` is within the search radius. -/
theorem searchRadius_ge (m : Fl F) (c slack radius : F) (hc : 1 ≤ m.val c) (hs : 0 ≤ m.val slack)
    (hr : 0 ≤ m.val radius) : m.val radius ≤ m.val (searchRadius m c slack radius) := by
  have h1 : m.val radius ≤ m.val radius * m.val c + m.val slack := by
    have : m.val radius * 1 ≤ m.val radius * m.val c := Rat.mul_le_mul_of_nonneg_left hc hr
    rw [Rat.mul_one] at this
    have h2 : m.val radius * m.val c + 0 ≤ m.val radius * m.val c + m.val slack :=
      Rat.add_le_add_left.mpr hs
    rw [Rat.add_zero] at h2
    exact Rat.le_trans this h2
  have := m.rnd_mono _ _ h1
  rw [m.rnd_val] at this
  exact this

end OpsTraverse.SearchRadius
