import FalkorNativeIndex.KeySetOr
set_option linter.unusedSimpArgs false

/-!
# The Morton cover of `geo.rs` (#2527): `spread`, `morton`, cells, `cover`

`spread`/`morton` are modelled on `BitVec` exactly as the Rust writes them (five mask-and-shift steps); the
per-bit theorems characterise them, and `spreadN` (a `Nat` recursion) is the arithmetic form the cell
theorems use.

`cover` is proved a superset of the box (`cover_superset`) and, as its doc comment claims, to return
well-formed intervals sorted by start, pairwise disjoint with a gap (touching ranges merge) and at most
`MAX_RANGES` of them (`cover_spec`, `cover_unique`); `coverOf_spec` carries that to `cover_of`. The geodesy
of `bounding_rect` is still an oracle (`Edges`), so that the box contains the disk is assumed.
-/

namespace NI
namespace Geo

-- RUST graph/src/index/falkordb/geo.rs `spread` [PROVEN] Geo.spread (BitVec, the five mask-shift steps): spread_even, spread_odd, morton_toNat
/-- `spread` (`geo.rs`): the 32 bits of `x` into the even positions of a `u64`. -/
def spread (x : BitVec 32) : BitVec 64 :=
  let v := x.zeroExtend 64
  let v := (v ||| (v <<< 16)) &&& 0x0000_FFFF_0000_FFFF#64
  let v := (v ||| (v <<< 8)) &&& 0x00FF_00FF_00FF_00FF#64
  let v := (v ||| (v <<< 4)) &&& 0x0F0F_0F0F_0F0F_0F0F#64
  let v := (v ||| (v <<< 2)) &&& 0x3333_3333_3333_3333#64
  (v ||| (v <<< 1)) &&& 0x5555_5555_5555_5555#64

-- RUST graph/src/index/falkordb/geo.rs `morton` [PROVEN] Geo.morton: morton_toNat, testBit_mortonN (lat bit j at 2j, lon bit j at 2j+1), mortonN_split
/-- `morton` (`geo.rs`): latitude in the even bits, longitude in the odd. -/
def morton (lat lon : BitVec 32) : BitVec 64 := spread lat ||| (spread lon <<< 1)

theorem spread_even (x : BitVec 32) (j : Nat) (hj : j < 32) : (spread x).getLsbD (2*j) = x.getLsbD j := by
  have h : j = 0 ∨ j = 1 ∨ j = 2 ∨ j = 3 ∨ j = 4 ∨ j = 5 ∨ j = 6 ∨ j = 7 ∨ j = 8 ∨ j = 9 ∨ j = 10 ∨ j = 11 ∨ j = 12 ∨ j = 13 ∨ j = 14 ∨ j = 15 ∨ j = 16 ∨ j = 17 ∨ j = 18 ∨ j = 19 ∨ j = 20 ∨ j = 21 ∨ j = 22 ∨ j = 23 ∨ j = 24 ∨ j = 25 ∨ j = 26 ∨ j = 27 ∨ j = 28 ∨ j = 29 ∨ j = 30 ∨ j = 31 := by omega
  rcases h with rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl <;> simp [spread, BitVec.getLsbD_and, BitVec.getLsbD_or, BitVec.getLsbD_shiftLeft, BitVec.getLsbD_setWidth]

theorem spread_odd (x : BitVec 32) (j : Nat) (hj : j < 32) : (spread x).getLsbD (2*j+1) = false := by
  have h : j = 0 ∨ j = 1 ∨ j = 2 ∨ j = 3 ∨ j = 4 ∨ j = 5 ∨ j = 6 ∨ j = 7 ∨ j = 8 ∨ j = 9 ∨ j = 10 ∨ j = 11 ∨ j = 12 ∨ j = 13 ∨ j = 14 ∨ j = 15 ∨ j = 16 ∨ j = 17 ∨ j = 18 ∨ j = 19 ∨ j = 20 ∨ j = 21 ∨ j = 22 ∨ j = 23 ∨ j = 24 ∨ j = 25 ∨ j = 26 ∨ j = 27 ∨ j = 28 ∨ j = 29 ∨ j = 30 ∨ j = 31 := by omega
  rcases h with rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl <;> simp [spread, BitVec.getLsbD_and, BitVec.getLsbD_or, BitVec.getLsbD_shiftLeft, BitVec.getLsbD_setWidth]

/-! ### `Nat` form -/

/-- The Morton code on `Nat`: latitude bit `j` at position `2j`, longitude bit `j` at `2j+1`. -/
def mortonN (lat lon : Nat) : Nat :=
  if h : lat = 0 ∧ lon = 0 then 0
  else (lat % 2 + 2 * (lon % 2)) + 4 * mortonN (lat / 2) (lon / 2)
termination_by lat + lon
decreasing_by omega

theorem mortonN_zero : mortonN 0 0 = 0 := by unfold mortonN; simp

theorem mortonN_step (lat lon : Nat) (h : ¬ (lat = 0 ∧ lon = 0)) :
    mortonN lat lon = (lat % 2 + 2 * (lon % 2)) + 4 * mortonN (lat / 2) (lon / 2) := by
  rw [mortonN]; simp [h]

theorem bit_split (m a j : Nat) (ha : a < 4) :
    (a + 4 * m).testBit j = if j < 2 then a.testBit j else m.testBit (j - 2) := by
  have e : a + 4 * m = 2 ^ 2 * m + a := by omega
  rw [e, Nat.testBit_two_pow_mul_add _ (by omega : a < 2 ^ 2)]

/-- **Bit `2j` of the Morton code is latitude bit `j`; bit `2j+1` is longitude bit `j`.** -/
theorem testBit_mortonN (i lat lon : Nat) :
    (mortonN lat lon).testBit i = (if i % 2 = 0 then lat.testBit (i / 2) else lon.testBit (i / 2)) := by
  by_cases h : lat = 0 ∧ lon = 0
  · obtain ⟨rfl, rfl⟩ := h
    rw [mortonN_zero]; simp
  · rw [mortonN_step lat lon h, bit_split _ _ _ (by omega)]
    by_cases h2 : i < 2
    · simp only [h2, ite_true]
      have : i = 0 ∨ i = 1 := by omega
      rcases this with rfl | rfl
      · simp only [Nat.testBit_zero]; simp
      · simp only [Nat.testBit_add_one, Nat.testBit_zero]; simp; omega
    · simp only [h2, ite_false]
      rw [testBit_mortonN (i - 2) (lat / 2) (lon / 2)]
      simp only [Nat.testBit_div_two]
      have e1 : (i - 2) % 2 = i % 2 := by omega
      have e2 : (i - 2) / 2 + 1 = i / 2 := by omega
      rw [e1, e2]
termination_by i
decreasing_by omega

/-- **`morton` is the bit interleaving `mortonN`**: the Rust bit trick computes latitude bit `j` at `2j` and
    longitude bit `j` at `2j+1`, nothing else. -/
theorem morton_toNat (lat lon : BitVec 32) : (morton lat lon).toNat = mortonN lat.toNat lon.toNat := by
  apply Nat.eq_of_testBit_eq
  intro i
  rw [BitVec.testBit_toNat, testBit_mortonN, BitVec.testBit_toNat, BitVec.testBit_toNat]
  unfold morton
  rw [BitVec.getLsbD_or, BitVec.getLsbD_shiftLeft]
  by_cases hi : i < 64
  · obtain ⟨j, hj⟩ : ∃ j, i = 2 * j ∨ i = 2 * j + 1 := ⟨i / 2, by omega⟩
    rcases hj with rfl | rfl
    · have h32 : j < 32 := by omega
      have e1 : (2 * j) % 2 = 0 := by omega
      have e2 : (2 * j) / 2 = j := by omega
      rw [e1, e2, spread_even lat j h32]
      have : (2 * j - 1) = 2 * (j - 1) + 1 ∨ j = 0 := by omega
      rcases this with h | h
      · rw [h, spread_odd lon (j - 1) (by omega)]; simp
      · subst h; simp
    · have h32 : j < 32 := by omega
      have e1 : (2 * j + 1) % 2 ≠ 0 := by omega
      have e2 : (2 * j + 1) / 2 = j := by omega
      rw [if_neg e1, e2, spread_odd lat j h32]
      have e3 : 2 * j + 1 - 1 = 2 * j := by omega
      rw [e3, spread_even lon j h32]
      simp [hi]
  · have h1 : (spread lat).getLsbD i = false := BitVec.getLsbD_of_ge _ _ (by omega)
    rw [h1]
    have h2 : (decide (i < 64) && !decide (i < 1) && (spread lon).getLsbD (i - 1)) = false := by
      simp [hi]
    rw [h2]
    have hl : lat.toNat < 2 ^ (i / 2) := Nat.lt_of_lt_of_le lat.isLt (Nat.pow_le_pow_right (by omega) (by omega))
    have hn : lon.toNat < 2 ^ (i / 2) := Nat.lt_of_lt_of_le lon.isLt (Nat.pow_le_pow_right (by omega) (by omega))
    simp only [Bool.or_false]
    split
    · exact (Nat.testBit_lt_two_pow hl).symm
    · exact (Nat.testBit_lt_two_pow hn).symm

/-! ### Aligned blocks -/

/-- An aligned block's `|` with its span is its `+`: `(2^b·B) | (2^b − 1) = 2^b·B + (2^b − 1)`. -/
theorem or_span (b B : Nat) : (2 ^ b * B) ||| (2 ^ b - 1) = 2 ^ b * B + (2 ^ b - 1) := by
  apply Nat.eq_of_testBit_eq
  intro i
  have hs : 2 ^ b - 1 < 2 ^ b := Nat.sub_lt (Nat.two_pow_pos b) (by omega)
  rw [Nat.testBit_or, Nat.testBit_two_pow_mul_add _ hs, Nat.testBit_two_pow_mul, Nat.testBit_two_pow_sub_one]
  by_cases h : i < b
  · simp [h]
  · simp [h]; omega

theorem mortonN_lt (b : Nat) (a c : Nat) (ha : a < 2 ^ b) (hc : c < 2 ^ b) : mortonN a c < 4 ^ b := by
  have e : 4 ^ b = 2 ^ (2 * b) := by rw [Nat.pow_mul]
  rw [e]
  apply Nat.lt_pow_two_of_testBit
  intro i hi
  rw [testBit_mortonN]
  have h1 : a.testBit (i / 2) = false := Nat.testBit_lt_two_pow (Nat.lt_of_lt_of_le ha (Nat.pow_le_pow_right (by omega) (by omega)))
  have h2 : c.testBit (i / 2) = false := Nat.testBit_lt_two_pow (Nat.lt_of_lt_of_le hc (Nat.pow_le_pow_right (by omega) (by omega)))
  split <;> assumption

/-- **A Morton code splits at a block boundary**: the high parts of the coordinates give the high bits of
    the code, the low parts the low `2b`. -/
theorem mortonN_split (b B C a c : Nat) (ha : a < 2 ^ b) (hc : c < 2 ^ b) :
    mortonN (2 ^ b * B + a) (2 ^ b * C + c) = 4 ^ b * mortonN B C + mortonN a c := by
  have e : 4 ^ b = 2 ^ (2 * b) := by rw [Nat.pow_mul]
  have hm := mortonN_lt b a c ha hc
  apply Nat.eq_of_testBit_eq
  intro i
  rw [e] at hm ⊢
  rw [Nat.testBit_two_pow_mul_add _ hm, testBit_mortonN, testBit_mortonN]
  by_cases hi : i < 2 * b
  · have hh : i / 2 < b := by omega
    simp only [hi, ite_true, Nat.testBit_two_pow_mul_add _ ha, Nat.testBit_two_pow_mul_add _ hc, hh]
  · have hh : ¬ (i / 2 < b) := by omega
    have e2 : (i - 2 * b) / 2 = i / 2 - b := by omega
    have e3 : (i - 2 * b) % 2 = i % 2 := by omega
    simp only [hi, ite_false, Nat.testBit_two_pow_mul_add _ ha, Nat.testBit_two_pow_mul_add _ hc, hh, testBit_mortonN, e2, e3]

/-! ### Rectangles and cells -/

/-- `GridRect = Rect<u32>`: `x` is the encoded longitude, `y` the encoded latitude. -/
structure Rect where
  xlo : Nat
  ylo : Nat
  xhi : Nat
  yhi : Nat
deriving DecidableEq, Repr

-- RUST graph/src/index/falkordb/geo.rs `grid_rect` [PROVEN] Geo.gridRect: gridRect_has, gridRect_ordered, gridRect_of_le
/-- `grid_rect`: `Rect::new` takes two corners and orders each axis. -/
def gridRect (latLo latHi lonLo lonHi : Nat) : Rect :=
  ⟨min lonLo lonHi, min latLo latHi, max lonLo lonHi, max latLo latHi⟩

/-- `geo`'s inclusive `Intersects` for two rects. -/
def Rect.intersects (r s : Rect) : Bool :=
  decide (r.xlo ≤ s.xhi ∧ s.xlo ≤ r.xhi ∧ r.ylo ≤ s.yhi ∧ s.ylo ≤ r.yhi)

/-- `geo`'s inclusive `Contains` for two rects. -/
def Rect.contains (r s : Rect) : Bool :=
  decide (r.xlo ≤ s.xlo ∧ s.xhi ≤ r.xhi ∧ r.ylo ≤ s.ylo ∧ s.yhi ≤ r.yhi)

/-- The encoded point `(lat, lon)` lies in `r`. -/
def Rect.has (r : Rect) (lat lon : Nat) : Prop :=
  r.xlo ≤ lon ∧ lon ≤ r.xhi ∧ r.ylo ≤ lat ∧ lat ≤ r.yhi

/-- **`grid_rect` is the rectangle with these inclusive corners** (each axis ordered, as `Rect::new` does):
    a point is in it iff it lies between the two latitudes and between the two longitudes. -/
theorem gridRect_has (latLo latHi lonLo lonHi lat lon : Nat) :
    (gridRect latLo latHi lonLo lonHi).has lat lon ↔
      (min latLo latHi ≤ lat ∧ lat ≤ max latLo latHi) ∧ (min lonLo lonHi ≤ lon ∧ lon ≤ max lonLo lonHi) := by
  simp only [gridRect, Rect.has]; constructor <;> intro h <;> omega

theorem gridRect_ordered (a b c d : Nat) :
    (gridRect a b c d).xlo ≤ (gridRect a b c d).xhi ∧ (gridRect a b c d).ylo ≤ (gridRect a b c d).yhi := by
  simp only [gridRect]; omega

theorem gridRect_of_le (latLo latHi lonLo lonHi : Nat) (h1 : latLo ≤ latHi) (h2 : lonLo ≤ lonHi) :
    gridRect latLo latHi lonLo lonHi = ⟨lonLo, latLo, lonHi, latHi⟩ := by
  simp only [gridRect, Nat.min_def, Nat.max_def]; simp [h1, h2]

theorem intersects_iff (r s : Rect) :
    r.intersects s = true ↔ r.xlo ≤ s.xhi ∧ s.xlo ≤ r.xhi ∧ r.ylo ≤ s.yhi ∧ s.ylo ≤ r.yhi := by
  simp [Rect.intersects]

theorem contains_iff (r s : Rect) :
    r.contains s = true ↔ r.xlo ≤ s.xlo ∧ s.xhi ≤ r.xhi ∧ r.ylo ≤ s.ylo ∧ s.yhi ≤ r.yhi := by
  simp [Rect.contains]

/-- A quadtree cell: the corner of its `2^bits` square, in encoded coordinates. -/
structure Cell where
  latBase : Nat
  lonBase : Nat
  bits : Nat
deriving DecidableEq, Repr

/-- The cell's span: `u32::MAX` at `bits ≥ 32`, else `2^bits − 1`. -/
def Cell.span (c : Cell) : Nat := if c.bits ≥ 32 then 2 ^ 32 - 1 else (2 ^ c.bits) - 1

-- RUST graph/src/index/falkordb/geo.rs `cover::Cell::rect` [PROVEN] Geo.Cell.rect: Cell.rect_aligned, children_cover
/-- `Cell::rect`. -/
def Cell.rect (c : Cell) : Rect :=
  gridRect c.latBase (c.latBase ||| c.span) c.lonBase (c.lonBase ||| c.span)

-- RUST graph/src/index/falkordb/geo.rs `cover::Cell::interval` [PROVEN] Geo.Cell.interval: Cell.interval_aligned, interval_sound, interval_wf
/-- `Cell::interval`: the Morton interval from the corner's code to the corner with every low bit set. -/
def Cell.interval (c : Cell) : Nat × Nat :=
  let mn := mortonN c.latBase c.lonBase
  (mn, if c.bits ≥ 32 then 2 ^ 64 - 1 else mn ||| (2 ^ (2 * c.bits) - 1))

/-- A cell as `cover` builds it: at most `32` bits, corners on a `2^bits` boundary, the whole square inside the `u32` grid. -/
def Cell.Aligned (c : Cell) : Prop :=
  c.bits ≤ 32 ∧ c.latBase % 2 ^ c.bits = 0 ∧ c.lonBase % 2 ^ c.bits = 0 ∧ c.latBase + 2 ^ c.bits ≤ 2 ^ 32 ∧ c.lonBase + 2 ^ c.bits ≤ 2 ^ 32

theorem Cell.span_eq (c : Cell) (h : c.bits ≤ 32) : c.span = 2 ^ c.bits - 1 := by
  unfold Cell.span
  by_cases h32 : c.bits ≥ 32
  · have : c.bits = 32 := by omega
    simp [this]
  · simp [h32]

theorem aligned_base (b x : Nat) (h : x % 2 ^ b = 0) : x = 2 ^ b * (x / 2 ^ b) := by
  have := Nat.div_add_mod x (2 ^ b); omega

/-- **`Cell::rect` of an aligned cell is the square `[base, base + 2^bits − 1]` on both axes** (`|` span is
    `+` span on an aligned base). -/
theorem Cell.rect_aligned (c : Cell) (h : c.Aligned) :
    c.rect = ⟨c.lonBase, c.latBase, c.lonBase + (2 ^ c.bits - 1), c.latBase + (2 ^ c.bits - 1)⟩ := by
  obtain ⟨hb, ha, ho, -, -⟩ := h
  have e1 := aligned_base _ _ ha
  have e2 := aligned_base _ _ ho
  unfold Cell.rect
  rw [c.span_eq hb]
  have h1 := or_span c.bits (c.latBase / 2 ^ c.bits)
  have h2 := or_span c.bits (c.lonBase / 2 ^ c.bits)
  rw [← e1] at h1; rw [← e2] at h2
  rw [h1, h2, gridRect_of_le]
  · omega
  · omega

/-- **`Cell::interval` of an aligned cell is `[code(corner), code(corner) + 4^bits − 1]`.** -/
theorem Cell.interval_aligned (c : Cell) (h : c.Aligned) :
    c.interval = (mortonN c.latBase c.lonBase, mortonN c.latBase c.lonBase + (4 ^ c.bits - 1)) := by
  obtain ⟨hb, ha, ho, h1, h2⟩ := h
  have e1 := aligned_base _ _ ha
  have e2 := aligned_base _ _ ho
  have e4 : 4 ^ c.bits = 2 ^ (2 * c.bits) := by rw [Nat.pow_mul]
  unfold Cell.interval
  by_cases h32 : c.bits ≥ 32
  · have hb32 : c.bits = 32 := by omega
    have l0 : c.latBase = 0 := by rw [hb32] at ha h1; omega
    have o0 : c.lonBase = 0 := by rw [hb32] at ho h2; omega
    rw [l0, o0, mortonN_zero]
    simp [h32, hb32]
  · simp only [h32, ite_false]
    have : mortonN c.latBase c.lonBase = 4 ^ c.bits * mortonN (c.latBase / 2 ^ c.bits) (c.lonBase / 2 ^ c.bits) := by
      have := mortonN_split c.bits (c.latBase / 2 ^ c.bits) (c.lonBase / 2 ^ c.bits) 0 0 (Nat.two_pow_pos _) (Nat.two_pow_pos _)
      rw [← e1, ← e2] at this
      simpa [mortonN_zero] using this
    rw [e4] at this ⊢
    rw [this, or_span]

/-- **A cell's interval holds the code of every point of its rectangle** (the property `cover` needs: the
    Morton interval of a quadtree cell is contiguous and contains its points). -/
theorem Cell.interval_sound (c : Cell) (h : c.Aligned) (lat lon : Nat) (hp : c.rect.has lat lon) :
    c.interval.1 ≤ mortonN lat lon ∧ mortonN lat lon ≤ c.interval.2 := by
  have hr := c.rect_aligned h
  have hi := c.interval_aligned h
  obtain ⟨hb, ha, ho, -, -⟩ := h
  rw [hr] at hp
  rw [hi]
  simp only [Rect.has] at hp
  obtain ⟨h1, h2, h3, h4⟩ := hp
  have e1 := aligned_base _ _ ha
  have e2 := aligned_base _ _ ho
  have hp2 : 0 < 2 ^ c.bits := Nat.two_pow_pos _
  obtain ⟨a, rfl⟩ : ∃ a, lat = c.latBase + a := ⟨lat - c.latBase, by omega⟩
  obtain ⟨d, rfl⟩ : ∃ d, lon = c.lonBase + d := ⟨lon - c.lonBase, by omega⟩
  have ha' : a < 2 ^ c.bits := by omega
  have hd' : d < 2 ^ c.bits := by omega
  have key := mortonN_split c.bits (c.latBase / 2 ^ c.bits) (c.lonBase / 2 ^ c.bits) a d ha' hd'
  have key0 := mortonN_split c.bits (c.latBase / 2 ^ c.bits) (c.lonBase / 2 ^ c.bits) 0 0 hp2 hp2
  rw [← e1, ← e2] at key key0
  have hm := mortonN_lt c.bits a d ha' hd'
  simp only [Nat.add_zero, mortonN_zero] at key0
  simp only [key0, key]
  omega

/-! ### `cover` -/

/-- The cell's four children, in the Rust order `(0,0), (0,step), (step,0), (step,step)` (`dlat`, `dlon`). -/
def Cell.children (c : Cell) : List Cell :=
  let bits := c.bits - 1
  let step := 2 ^ bits
  [(0, 0), (0, step), (step, 0), (step, step)].map
    (fun d => ⟨c.latBase + d.1, c.lonBase + d.2, bits⟩)

/-- `MAX_RANGES`. -/
def MAX_RANGES : Nat := 64

/-- The breadth-first loop of `cover`: `cells` are the final cells, `queue` the FIFO. A cell is final when it
    is one grid point, wholly inside the box, or the budget is spent; else its children that overlap the
    box are queued. `fuel` only models termination (`coverGo_some`: `5^32 + 1` is enough). -/
def coverGo (q : Rect) : Nat → List Cell → List Cell → Option (List Cell)
  | 0, _, _ => none
  | _ + 1, cells, [] => some cells
  | f + 1, cells, c :: rest =>
    if c.bits == 0 || q.contains c.rect || decide (cells.length + rest.length + 4 > MAX_RANGES) then
      coverGo q f (cells ++ [c]) rest
    else
      coverGo q f cells (rest ++ c.children.filter (fun ch => ch.rect.intersects q))

/-- The coalescing pass: sort the intervals, merge those that touch (`lo <= last.1.saturating_add(1)`). It
    is `KeySet::or_all`'s merge loop (`orStep`). -/
def mergeIv (ws : List (Nat × Nat)) : List (Nat × Nat) := ((ws.mergeSort Tag.winLe).foldl Tag.orStep []).reverse

-- RUST graph/src/index/falkordb/geo.rs `cover` [PROVEN] Geo.cover/coverGo/mergeIv (BFS + budget + coalesce): cover_superset, cover_spec (well-formed, sorted, pairwise disjoint with a gap, at most MAX_RANGES), cover_unique (no code in two intervals), mergeIv_spec, coverGo_len, coverGo_some (fuel suffices), coverGo_inv, mergeIv_un
/-- `cover`: the Morton intervals of the cells covering `q`. -/
def cover (q : Rect) : List (Nat × Nat) :=
  if !(Cell.rect ⟨0, 0, 32⟩).intersects q then []
  else
    match coverGo q (5 ^ 32 + 1) [] [⟨0, 0, 32⟩] with
    | none => []
    | some cells => mergeIv (cells.map Cell.interval)

/-- The potential: a cell of `b` bits weighs `5^b`; four children weigh less than their parent. -/
def mu : List Cell → Nat
  | [] => 0
  | c :: cs => 5 ^ c.bits + mu cs

theorem mu_append (a b : List Cell) : mu (a ++ b) = mu a + mu b := by
  induction a with
  | nil => simp [mu]
  | cons c cs ih => simp [mu, ih]; omega

theorem mu_filter (l : List Cell) (f : Cell → Bool) : mu (l.filter f) ≤ mu l := by
  induction l with
  | nil => simp [mu]
  | cons c cs ih =>
    simp only [List.filter_cons]
    have hp : 0 < 5 ^ c.bits := Nat.pow_pos (by omega)
    split
    · simp only [mu]; omega
    · simp only [mu]; omega

theorem mu_children (c : Cell) (h : c.bits ≠ 0) : mu c.children < 5 ^ c.bits := by
  have e : 5 ^ c.bits = 5 * 5 ^ (c.bits - 1) := by
    obtain ⟨k, hk⟩ : ∃ k, c.bits = k + 1 := ⟨c.bits - 1, by omega⟩
    rw [hk]; simp [Nat.pow_succ]; omega
  have hp : 0 < 5 ^ (c.bits - 1) := Nat.pow_pos (by omega)
  simp only [Cell.children, mu, List.map]
  omega

/-- **The loop terminates within the fuel `cover` gives it**: `fuel > mu queue` is enough, so `coverGo` never
    answers `none` for `cover`'s start (`mu [root] = 5^32`). -/
theorem coverGo_some (q : Rect) : ∀ (f : Nat) (cells queue : List Cell), mu queue < f →
    ∃ r, coverGo q f cells queue = some r
  | 0, cells, queue, h => by omega
  | f + 1, cells, [], _ => ⟨cells, by simp [coverGo]⟩
  | f + 1, cells, c :: rest, h => by
    have hp : 0 < 5 ^ c.bits := Nat.pow_pos (by omega)
    simp only [mu] at h
    unfold coverGo
    split
    · exact coverGo_some q f _ _ (by omega)
    · rename_i hn
      have hb : c.bits ≠ 0 := by
        intro h0; apply hn; simp [h0]
      have := mu_children c hb
      have := mu_filter c.children (fun ch => ch.rect.intersects q)
      apply coverGo_some q f
      rw [mu_append]; omega

theorem Cell.children_aligned (lb ob k : Nat) (h : (Cell.mk lb ob (k + 1)).Aligned) :
    ∀ ch ∈ (Cell.mk lb ob (k + 1)).children, ch.Aligned := by
  simp only [Cell.Aligned] at h
  obtain ⟨hb, ha, ho, h1, h2⟩ := h
  have e : 2 ^ (k + 1) = 2 * 2 ^ k := by rw [Nat.pow_succ]; omega
  have hd : 2 ^ k ∣ 2 ^ (k + 1) := Nat.pow_dvd_pow 2 (by omega)
  have ha' : lb % 2 ^ k = 0 := Nat.mod_eq_zero_of_dvd (Nat.dvd_trans hd (Nat.dvd_of_mod_eq_zero ha))
  have ho' : ob % 2 ^ k = 0 := Nat.mod_eq_zero_of_dvd (Nat.dvd_trans hd (Nat.dvd_of_mod_eq_zero ho))
  have hl : (lb + 2 ^ k) % 2 ^ k = 0 := by rw [Nat.add_mod_right]; exact ha'
  have hr : (ob + 2 ^ k) % 2 ^ k = 0 := by rw [Nat.add_mod_right]; exact ho'
  intro ch hch
  simp only [Cell.children, List.map, List.mem_cons, List.not_mem_nil, or_false, Nat.add_zero, Nat.succ_sub_one] at hch
  rcases hch with rfl | rfl | rfl | rfl <;>
    simp only [Cell.Aligned, Nat.add_zero] <;>
    refine ⟨by omega, ?_, ?_, ?_, ?_⟩ <;> first | assumption | omega

theorem Cell.children_cover (lb ob k : Nat) (h : (Cell.mk lb ob (k + 1)).Aligned) (q : Rect) (lat lon : Nat)
    (hc : (Cell.mk lb ob (k + 1)).rect.has lat lon) (hq : q.has lat lon) :
    ∃ ch ∈ (Cell.mk lb ob (k + 1)).children.filter (fun ch => ch.rect.intersects q), ch.rect.has lat lon := by
  have hal := Cell.children_aligned lb ob k h
  have e : 2 ^ (k + 1) = 2 * 2 ^ k := by rw [Nat.pow_succ]; omega
  have hp : 0 < 2 ^ k := Nat.two_pow_pos k
  rw [Cell.rect_aligned _ h] at hc
  simp only [Rect.has] at hc
  obtain ⟨c1, c2, c3, c4⟩ := hc
  simp only [Rect.has] at hq
  obtain ⟨q1, q2, q3, q4⟩ := hq
  have key : ∀ ch ∈ (Cell.mk lb ob (k + 1)).children, ch.rect.has lat lon →
      ∃ ch ∈ (Cell.mk lb ob (k + 1)).children.filter (fun ch => ch.rect.intersects q), ch.rect.has lat lon := by
    intro ch hch hh
    refine ⟨ch, List.mem_filter.2 ⟨hch, ?_⟩, hh⟩
    have hr := ch.rect_aligned (hal ch hch)
    rw [hr] at hh ⊢
    simp only [Rect.has] at hh
    rw [intersects_iff]; simp only
    omega
  have hm : ∀ d ∈ [(0, 0), (0, 2 ^ k), (2 ^ k, 0), (2 ^ k, 2 ^ k)], (Cell.mk (lb + d.1) (ob + d.2) k) ∈ (Cell.mk lb ob (k + 1)).children := by
    intro d hd
    simp only [Cell.children, Nat.succ_sub_one]
    exact List.mem_map.2 ⟨d, hd, rfl⟩
  have hh : ∀ d ∈ [(0, 0), (0, 2 ^ k), (2 ^ k, 0), (2 ^ k, 2 ^ k)], (Cell.mk (lb + d.1) (ob + d.2) k).rect.has lat lon →
      ∃ ch ∈ (Cell.mk lb ob (k + 1)).children.filter (fun ch => ch.rect.intersects q), ch.rect.has lat lon :=
    fun d hd => key _ (hm d hd)
  have hal2 := fun d (hd : d ∈ [(0, 0), (0, 2 ^ k), (2 ^ k, 0), (2 ^ k, 2 ^ k)]) => hal _ (hm d hd)
  by_cases a1 : lat < lb + 2 ^ k <;> by_cases a2 : lon < ob + 2 ^ k
  · refine hh (0, 0) (by simp) ?_
    rw [Cell.rect_aligned _ (hal2 (0, 0) (by simp))]; simp only [Rect.has]; omega
  · refine hh (0, 2 ^ k) (by simp) ?_
    rw [Cell.rect_aligned _ (hal2 (0, 2 ^ k) (by simp))]; simp only [Rect.has]; omega
  · refine hh (2 ^ k, 0) (by simp) ?_
    rw [Cell.rect_aligned _ (hal2 (2 ^ k, 0) (by simp))]; simp only [Rect.has]; omega
  · refine hh (2 ^ k, 2 ^ k) (by simp) ?_
    rw [Cell.rect_aligned _ (hal2 (2 ^ k, 2 ^ k) (by simp))]; simp only [Rect.has]; omega

/-- The loop invariant: every cell is aligned, and every grid point of the box is in a cell. -/
def Inv (q : Rect) (l : List Cell) : Prop :=
  (∀ c ∈ l, c.Aligned) ∧
  ∀ lat lon, lat < 2 ^ 32 → lon < 2 ^ 32 → q.has lat lon → ∃ c ∈ l, c.rect.has lat lon

theorem coverGo_inv (q : Rect) : ∀ (f : Nat) (cells queue r : List Cell),
    coverGo q f cells queue = some r → Inv q (cells ++ queue) → Inv q r
  | 0, cells, queue, r, h, _ => by simp [coverGo] at h
  | f + 1, cells, [], r, h, hi => by
    simp [coverGo] at h; subst h; simpa using hi
  | f + 1, cells, c :: rest, r, h, hi => by
    unfold coverGo at h
    split at h
    · refine coverGo_inv q f _ _ r h ?_
      have e : cells ++ [c] ++ rest = cells ++ c :: rest := by simp
      rw [e]; exact hi
    · rename_i hn
      refine coverGo_inv q f _ _ r h ?_
      have hb : c.bits ≠ 0 := by intro h0; apply hn; simp [h0]
      obtain ⟨hal, hcov⟩ := hi
      have hcal : c.Aligned := hal c (by simp)
      obtain ⟨lb, ob, bits⟩ := c
      obtain ⟨k, rfl⟩ : ∃ k, bits = k + 1 := ⟨bits - 1, by simp at hb; omega⟩
      have hch := Cell.children_aligned lb ob k hcal
      refine ⟨?_, ?_⟩
      · intro x hx
        simp only [List.mem_append, List.mem_filter] at hx
        rcases hx with hx | hx | hx
        · exact hal x (by simp [hx])
        · exact hal x (by simp [hx])
        · exact hch x hx.1
      · intro lat lon hl ho hq
        obtain ⟨x, hx, hxr⟩ := hcov lat lon hl ho hq
        simp only [List.mem_append, List.mem_cons] at hx
        rcases hx with hx | rfl | hx
        · exact ⟨x, by simp [hx], hxr⟩
        · obtain ⟨ch, hch', hr⟩ := Cell.children_cover lb ob k hcal q lat lon hxr hq
          exact ⟨ch, by simp only [List.mem_append]; exact Or.inr (Or.inr hch'), hr⟩
        · exact ⟨x, by simp [hx], hxr⟩

theorem mergeIv_un (ws : List (Nat × Nat)) (hw : ∀ w ∈ ws, w.1 ≤ w.2 ∧ w.2 < W) (k : Nat) :
    Tag.Un (mergeIv ws) k = Tag.Un ws k := by
  unfold mergeIv
  have hs := Tag.winLe_sorted ws
  have hperm : ∀ w, w ∈ ws.mergeSort Tag.winLe ↔ w ∈ ws := fun w => List.mem_mergeSort
  have := Tag.orFold_spec (ws.mergeSort Tag.winLe) [] hs (fun w h => hw w ((hperm w).1 h)) (by simp) (by simp) k
  have hr : ∀ l : List (Nat × Nat), Tag.Un l.reverse k = Tag.Un l k := by intro l; simp [Tag.Un, List.any_reverse]
  rw [hr, this]
  have hu : Tag.Un (ws.mergeSort Tag.winLe) k = Tag.Un ws k := by
    cases h : Tag.Un ws k
    · simp only [Tag.Un, Bool.eq_false_iff, ne_eq, List.any_eq_true, not_exists, not_and] at h ⊢
      intro x hx; exact h x ((hperm x).1 hx)
    · simp only [Tag.Un, List.any_eq_true] at h ⊢
      obtain ⟨x, hx, hh⟩ := h; exact ⟨x, (hperm x).2 hx, hh⟩
  rw [hu]; simp [Tag.Un]

theorem Cell.interval_wf (c : Cell) (h : c.Aligned) : c.interval.1 ≤ c.interval.2 ∧ c.interval.2 < W := by
  rw [Cell.interval_aligned c h]
  simp only
  have h4 : 0 < 4 ^ c.bits := Nat.pow_pos (by omega)
  refine ⟨by omega, ?_⟩
  obtain ⟨hb, ha, ho, h1, h2⟩ := h
  have e1 := aligned_base _ _ ha
  have e2 := aligned_base _ _ ho
  have e4 : 4 ^ c.bits = 2 ^ (2 * c.bits) := by rw [Nat.pow_mul]
  have hm : mortonN c.latBase c.lonBase = 4 ^ c.bits * mortonN (c.latBase / 2 ^ c.bits) (c.lonBase / 2 ^ c.bits) := by
    have := mortonN_split c.bits (c.latBase / 2 ^ c.bits) (c.lonBase / 2 ^ c.bits) 0 0 (Nat.two_pow_pos _) (Nat.two_pow_pos _)
    rw [← e1, ← e2] at this
    simpa [mortonN_zero] using this
  have p32 : 2 ^ 32 = 2 ^ c.bits * 2 ^ (32 - c.bits) := by rw [← Nat.pow_add]; congr 1; omega
  have hB : c.latBase / 2 ^ c.bits < 2 ^ (32 - c.bits) := by
    apply Nat.lt_of_mul_lt_mul_left (a := 2 ^ c.bits)
    rw [← p32]; omega
  have hC : c.lonBase / 2 ^ c.bits < 2 ^ (32 - c.bits) := by
    apply Nat.lt_of_mul_lt_mul_left (a := 2 ^ c.bits)
    rw [← p32]; omega
  have hM := mortonN_lt (32 - c.bits) _ _ hB hC
  have e64 : 4 ^ c.bits * 4 ^ (32 - c.bits) = W := by
    rw [← Nat.pow_add]; have : c.bits + (32 - c.bits) = 32 := by omega
    rw [this]; decide
  rw [hm]
  have : 4 ^ c.bits * (mortonN (c.latBase / 2 ^ c.bits) (c.lonBase / 2 ^ c.bits) + 1) ≤ 4 ^ c.bits * 4 ^ (32 - c.bits) :=
    Nat.mul_le_mul_left _ hM
  rw [Nat.mul_add] at this
  omega

/-- **`cover` is a superset of the box** (the claim in its doc comment): the Morton code of every grid point
    of the rectangle `q` lies in one of the intervals `cover` returns. -/
theorem cover_superset (q : Rect) (lat lon : Nat) (hl : lat < 2 ^ 32) (ho : lon < 2 ^ 32) (hq : q.has lat lon) :
    ∃ w ∈ cover q, w.1 ≤ mortonN lat lon ∧ mortonN lat lon ≤ w.2 := by
  have root : (Cell.mk 0 0 32).Aligned := by simp [Cell.Aligned]
  have hroot : (Cell.rect ⟨0, 0, 32⟩).has lat lon := by
    rw [Cell.rect_aligned _ root]; simp only [Rect.has]; omega
  have hint : (Cell.rect ⟨0, 0, 32⟩).intersects q = true := by
    rw [intersects_iff]
    simp only [Rect.has] at hroot hq
    omega
  unfold cover
  simp only [hint, Bool.not_true, Bool.false_eq_true, ite_false]
  have hmu : mu [Cell.mk 0 0 32] < 5 ^ 32 + 1 := by simp [mu]
  obtain ⟨r, hr⟩ := coverGo_some q (5 ^ 32 + 1) [] [⟨0, 0, 32⟩] hmu
  rw [hr]
  simp only
  have hinv : Inv q ([] ++ [Cell.mk 0 0 32]) := by
    refine ⟨by simpa using root, fun lat lon hl ho hq => ⟨Cell.mk 0 0 32, by simp, ?_⟩⟩
    rw [Cell.rect_aligned _ root]; simp only [Rect.has]; omega
  obtain ⟨hal, hcov⟩ := coverGo_inv q _ _ _ r hr hinv
  obtain ⟨c, hc, hch⟩ := hcov lat lon hl ho hq
  have hs := Cell.interval_sound c (hal c hc) lat lon hch
  have hw : ∀ w ∈ r.map Cell.interval, w.1 ≤ w.2 ∧ w.2 < W := by
    intro w hw
    obtain ⟨c', hc', rfl⟩ := List.mem_map.1 hw
    exact Cell.interval_wf c' (hal c' hc')
  have := mergeIv_un _ hw (mortonN lat lon)
  have hex : Tag.Un (r.map Cell.interval) (mortonN lat lon) = true := by
    simp only [Tag.Un, List.any_eq_true, decide_eq_true_eq]
    exact ⟨c.interval, List.mem_map.2 ⟨c, hc, rfl⟩, hs⟩
  rw [← this] at hex
  simp only [Tag.Un, List.any_eq_true, decide_eq_true_eq] at hex
  exact hex

/-! ### What `cover`'s output is: sorted, disjoint, separated, well-formed, within the budget

`cover`'s doc says its intervals are *disjoint* (so the caller can chain them with no deduplication: "no doc
is yielded twice"), and `MAX_RANGES` is a ceiling on how many it produces. The code gets both from the
coalescing pass: whatever the cells, `sort_unstable` + the merge loop leave intervals sorted by start, each
`lo <= hi`, and each separated from the next by a gap (`prev.hi + 1 < next.lo`, since touching ones merge).
So disjointness does not depend on the BFS at all; the count is bounded by the BFS budget. -/

/-- The stack form of the merge's output (head = last interval): each interval lies strictly after the
    previous one's end plus one (a gap), for every earlier interval. -/
def Gap (a b : Nat × Nat) : Prop := b.2 + 1 < a.1

theorem orStep_gap (out : List (Nat × Nat)) (w : Nat × Nat) (hw : w.1 ≤ w.2 ∧ w.2 < W)
    (hout : ∀ e ∈ out, e.1 ≤ e.2 ∧ e.2 < W) (hp : out.Pairwise Gap) :
    (Tag.orStep out w).Pairwise Gap := by
  cases out with
  | nil => simp [Tag.orStep]
  | cons h rest =>
    rw [List.pairwise_cons] at hp
    by_cases hj : w.1 ≤ Tag.satAdd1 h.2
    · simp only [Tag.orStep, hj, ite_true]
      rw [List.pairwise_cons]
      exact ⟨fun e he => hp.1 e he, hp.2⟩
    · simp only [Tag.orStep, hj, ite_false]
      rw [List.pairwise_cons, List.pairwise_cons]
      have h2 := hout h List.mem_cons_self
      refine ⟨?_, hp⟩
      intro e he
      rcases List.mem_cons.1 he with rfl | he
      · simp only [Tag.satAdd1] at hj; unfold Gap; omega
      · have := hp.1 e he
        have := hout e (List.mem_cons_of_mem _ he)
        simp only [Tag.satAdd1] at hj; unfold Gap at *; omega

theorem orStep_len (out : List (Nat × Nat)) (w : Nat × Nat) : (Tag.orStep out w).length ≤ out.length + 1 := by
  cases out with
  | nil => simp [Tag.orStep]
  | cons h rest =>
    obtain ⟨plo, phi⟩ := h
    simp only [Tag.orStep]
    split <;> simp

theorem orFold_gap : ∀ (l out : List (Nat × Nat)), (∀ w ∈ l, w.1 ≤ w.2 ∧ w.2 < W) →
    (∀ e ∈ out, e.1 ≤ e.2 ∧ e.2 < W) → out.Pairwise Gap →
    (∀ e ∈ l.foldl Tag.orStep out, e.1 ≤ e.2 ∧ e.2 < W) ∧ (l.foldl Tag.orStep out).Pairwise Gap ∧
      (l.foldl Tag.orStep out).length ≤ out.length + l.length
  | [], out, _, ho, hp => ⟨by simpa using ho, by simpa using hp, by simp⟩
  | r :: rest, out, hw, ho, hp => by
    simp only [List.foldl_cons]
    have hr := hw r List.mem_cons_self
    obtain ⟨a, b, c⟩ := orFold_gap rest (Tag.orStep out r) (fun w h => hw w (List.mem_cons_of_mem _ h))
      (Tag.orStep_wf out r hr ho) (orStep_gap out r hr ho hp)
    refine ⟨a, b, ?_⟩
    have := orStep_len out r
    simp only [List.length_cons]; omega

/-- **The coalescing pass yields a gapped chain**: for any input intervals, `mergeIv` returns well-formed
    intervals, sorted by start, each ending at least two before the next begins (touching ones were merged),
    and no more of them than it was given. -/
theorem mergeIv_spec (ws : List (Nat × Nat)) (hw : ∀ w ∈ ws, w.1 ≤ w.2 ∧ w.2 < W) :
    (∀ e ∈ mergeIv ws, e.1 ≤ e.2 ∧ e.2 < W) ∧ (mergeIv ws).Pairwise (fun a b => a.2 + 1 < b.1) ∧
      (mergeIv ws).length ≤ ws.length := by
  have hperm : ∀ w, w ∈ ws.mergeSort Tag.winLe ↔ w ∈ ws := fun w => List.mem_mergeSort
  obtain ⟨a, b, c⟩ := orFold_gap (ws.mergeSort Tag.winLe) [] (fun w h => hw w ((hperm w).1 h)) (by simp) (by simp)
  unfold mergeIv
  refine ⟨?_, ?_, ?_⟩
  · intro e he; exact a e (List.mem_reverse.1 he)
  · rw [List.pairwise_reverse]; exact b
  · rw [List.length_reverse]; simpa [List.length_mergeSort] using c

/-- The BFS keeps `cells + queue` within `MAX_RANGES`: a cell is split only when its (at most four) children
    still fit, so the final cells number at most `MAX_RANGES`. -/
theorem coverGo_len (q : Rect) : ∀ (f : Nat) (cells queue r : List Cell),
    coverGo q f cells queue = some r → cells.length + queue.length ≤ MAX_RANGES → r.length ≤ MAX_RANGES
  | 0, cells, queue, r, h, _ => by simp [coverGo] at h
  | f + 1, cells, [], r, h, hl => by
    simp [coverGo] at h; subst h; simpa using hl
  | f + 1, cells, c :: rest, r, h, hl => by
    unfold coverGo at h
    split at h
    · rename_i hc
      refine coverGo_len q f _ _ r h ?_
      simp only [List.length_append, List.length_cons, List.length_nil] at hl ⊢; omega
    · rename_i hc
      refine coverGo_len q f _ _ r h ?_
      have h4 : (c.children.filter (fun ch => ch.rect.intersects q)).length ≤ 4 :=
        Nat.le_trans (List.length_filter_le _ _) (by simp [Cell.children])
      simp only [Bool.or_eq_true, decide_eq_true_eq, not_or, Nat.not_lt, Nat.not_le] at hc
      simp only [List.length_append, List.length_cons] at hl ⊢
      have := hc.2; simp only [MAX_RANGES] at *; omega

/-- **`cover`'s output, as its doc promises.** Every interval is well-formed (`lo <= hi`, inside the `u64`
    range), the intervals are sorted by start and pairwise **disjoint**, indeed separated by a gap (`prev.hi + 1 <
    next.lo`, because the coalescing pass merges touching ranges), and there are at most `MAX_RANGES` of
    them. -/
theorem cover_spec (q : Rect) :
    (∀ e ∈ cover q, e.1 ≤ e.2 ∧ e.2 < W) ∧ (cover q).Pairwise (fun a b => a.2 + 1 < b.1) ∧
      (cover q).length ≤ MAX_RANGES := by
  unfold cover
  by_cases hint : (Cell.rect ⟨0, 0, 32⟩).intersects q = true
  · simp only [hint, Bool.not_true, Bool.false_eq_true, ite_false]
    have hmu : mu [Cell.mk 0 0 32] < 5 ^ 32 + 1 := by simp [mu]
    obtain ⟨r, hr⟩ := coverGo_some q (5 ^ 32 + 1) [] [⟨0, 0, 32⟩] hmu
    rw [hr]
    simp only
    have root : (Cell.mk 0 0 32).Aligned := by simp [Cell.Aligned]
    have hinv : Inv q ([] ++ [Cell.mk 0 0 32]) := by
      refine ⟨by simpa using root, fun lat lon hl ho hq => ⟨Cell.mk 0 0 32, by simp, ?_⟩⟩
      rw [Cell.rect_aligned _ root]; simp only [Rect.has]; omega
    obtain ⟨hal, -⟩ := coverGo_inv q _ _ _ r hr hinv
    have hw : ∀ w ∈ r.map Cell.interval, w.1 ≤ w.2 ∧ w.2 < W := by
      intro w hw
      obtain ⟨c', hc', rfl⟩ := List.mem_map.1 hw
      exact Cell.interval_wf c' (hal c' hc')
    obtain ⟨a, b, c⟩ := mergeIv_spec _ hw
    have hlen := coverGo_len q _ _ _ r hr (by simp [MAX_RANGES])
    refine ⟨a, b, ?_⟩
    simp only [List.length_map] at c
    omega
  · have : (Cell.rect ⟨0, 0, 32⟩).intersects q = false := by simpa using hint
    simp [this, MAX_RANGES]

theorem gap_unique : ∀ (l : List (Nat × Nat)), (∀ e ∈ l, e.1 ≤ e.2 ∧ e.2 < W) →
    l.Pairwise (fun a b => a.2 + 1 < b.1) → ∀ (k : Nat) (a b : Nat × Nat), a ∈ l → b ∈ l →
    (a.1 ≤ k ∧ k ≤ a.2) → (b.1 ≤ k ∧ k ≤ b.2) → a = b
  | [], _, _, _, a, _, ha, _, _, _ => by simp at ha
  | x :: l, hwf, hp, k, a, b, ha, hb, hka, hkb => by
    rw [List.pairwise_cons] at hp
    have hx := hwf x List.mem_cons_self
    rcases List.mem_cons.1 ha with rfl | ha' <;> rcases List.mem_cons.1 hb with rfl | hb'
    · rfl
    · have := hp.1 b hb'; omega
    · have := hp.1 a ha'; omega
    · exact gap_unique l (fun e he => hwf e (List.mem_cons_of_mem _ he)) hp.2 k a b ha' hb' hka hkb

/-- **No Morton code is in two of `cover`'s intervals** (the doc's reason for disjointness: the caller chains
    the intervals without deduplicating, so no document is yielded twice). -/
theorem cover_unique (q : Rect) (k : Nat) (a b : Nat × Nat) (ha : a ∈ cover q) (hb : b ∈ cover q)
    (hka : a.1 ≤ k ∧ k ≤ a.2) (hkb : b.1 ≤ k ∧ k ≤ b.2) : a = b :=
  gap_unique (cover q) (cover_spec q).1 (cover_spec q).2.1 k a b ha hb hka hkb

/-! ### `quantise`, `bounding_rect`, `cover_of`: the float part

The `f64` arithmetic is abstract: `Ieee` lists the IEEE-754 facts the proofs use (each rounding step of
`quantise` is monotone, the final `as u32` saturates), `Ieee.nat` shows the structure is satisfiable, and the
geodesy (`destination`, `asin`, the pole tests) is the oracle `Geo.edges`: no theorem depends on which box it
draws, only on what `bounding_rect` does with it. -/

/-- The IEEE-754 facts about `f64` that `quantise` and the guards of `bounding_rect` rely on. -/
structure Ieee where
  F : Type
  le : F → F → Prop
  pos : F → Prop
  isNaN : F → Bool
  isFinite : F → Bool
  isNeg : F → Bool
  isPosInf : F → Bool
  zero : F
  one : F
  umax : F
  latLo : F
  lonLo : F
  latSpan : F
  lonSpan : F
  sub : F → F → F
  div : F → F → F
  mul : F → F → F
  clamp : F → F → F → F
  round : F → F
  toU32 : F → Nat
  latSpan_pos : pos latSpan
  lonSpan_pos : pos lonSpan
  sub_mono : ∀ v w lo, le v w → le (sub v lo) (sub w lo)
  div_mono : ∀ x y span, pos span → le x y → le (div x span) (div y span)
  clamp_mono : ∀ x y lo hi, le x y → le (clamp x lo hi) (clamp y lo hi)
  mul_mono : ∀ x y k, le x y → le (mul x k) (mul y k)
  round_mono : ∀ x y, le x y → le (round x) (round y)
  toU32_mono : ∀ x y, le x y → toU32 x ≤ toU32 y
  /-- `as u32` saturates (Rust float-to-int casts do), so the result is always a `u32`. -/
  toU32_lt : ∀ x, toU32 x < 2 ^ 32

-- RUST graph/src/index/falkordb/geo.rs `quantise` [PROVEN] Geo.quantise (abstract f64 via Ieee, satisfiable: Ieee.nat): quantise_mono, quantise_lt
/-- **`quantise`**: `((v - lo) / span).clamp(0.0, 1.0)`, scaled by `u32::MAX`, rounded, cast to `u32`. -/
def quantise (I : Ieee) (v lo span : I.F) : Nat :=
  I.toU32 (I.round (I.mul (I.clamp (I.div (I.sub v lo) span) I.zero I.one) I.umax))

/-- **A degree coordinate maps into the `u32` grid and never wraps** (the doc: saturating, not folding round
    to the far side of the planet). -/
theorem quantise_lt (I : Ieee) (v lo span : I.F) : quantise I v lo span < 2 ^ 32 := I.toU32_lt _

/-- **`quantise` is monotone** for a positive span: a larger coordinate never lands on a smaller cell. -/
theorem quantise_mono (I : Ieee) (v w lo span : I.F) (hs : I.pos span) (h : I.le v w) :
    quantise I v lo span ≤ quantise I w lo span :=
  I.toU32_mono _ _ (I.round_mono _ _ (I.mul_mono _ _ _ (I.clamp_mono _ _ _ _ (I.div_mono _ _ _ hs (I.sub_mono _ _ _ h)))))

/-- The structure is satisfiable: `Nat` with truncating subtraction, floor division and a saturating cast. -/
def Ieee.nat : Ieee where
  F := Nat
  le := (· ≤ ·)
  pos := (0 < ·)
  isNaN := fun _ => false
  isFinite := fun _ => true
  isNeg := fun _ => false
  isPosInf := fun _ => false
  zero := 0
  one := 1
  umax := 4294967295
  latLo := 0
  lonLo := 0
  latSpan := 180
  lonSpan := 360
  sub := fun a b => a - b
  div := fun a b => a / b
  mul := fun a b => a * b
  clamp := fun x lo hi => max lo (min x hi)
  round := fun x => x
  toU32 := fun x => min x (2 ^ 32 - 1)
  latSpan_pos := by decide
  lonSpan_pos := by decide
  sub_mono := fun v w lo h => by show v - lo ≤ w - lo; omega
  div_mono := fun x y span hs h => Nat.div_le_div_right h
  clamp_mono := fun x y lo hi h => by show max lo (min x hi) ≤ max lo (min y hi); omega
  mul_mono := fun x y k h => Nat.mul_le_mul_right k h
  round_mono := fun x y h => h
  toU32_mono := fun x y h => by show min x (2 ^ 32 - 1) ≤ min y (2 ^ 32 - 1); omega
  toU32_lt := fun x => by show min x (2 ^ 32 - 1) < 2 ^ 32; omega

/-- The grid-edge oracle of `bounding_rect`: `(lat_lo, lat_hi, lon_lo, lon_hi)` in degrees for a centre and
    a (search-adjusted) radius: the `destination`, `asin` and pole logic, which no theorem looks inside. -/
structure Edges (I : Ieee) where
  searchRadius : I.F → I.F
  edges : I.F → I.F → I.F → I.F × I.F × I.F × I.F

/-- `u32::saturating_sub(1)`. -/
def satSub1 (x : Nat) : Nat := x - 1
/-- `u32::saturating_add(1)`. -/
def satAdd1u (x : Nat) : Nat := min (x + 1) (2 ^ 32 - 1)

-- RUST graph/src/index/falkordb/geo.rs `bounding_rect` [PROVEN] Geo.boundingRect (geodesy = oracle Edges): boundingRect_none_iff, boundingRect_widen
/-- `bounding_rect`: `None` for an undefined disk (non-finite or negative radius, `NaN` centre), else the
    box of the disk's edges, each quantised and widened by one grid step. -/
def boundingRect (I : Ieee) (G : Edges I) (lat lon radius : I.F) : Option Rect :=
  if !I.isFinite radius || I.isNeg radius || I.isNaN lat || I.isNaN lon then none
  else
    let r := G.searchRadius radius
    let e := G.edges lat lon r
    some (gridRect
      (satSub1 (quantise I e.1 I.latLo I.latSpan)) (satAdd1u (quantise I e.2.1 I.latLo I.latSpan))
      (satSub1 (quantise I e.2.2.1 I.lonLo I.lonSpan)) (satAdd1u (quantise I e.2.2.2 I.lonLo I.lonSpan)))

/-- **`bounding_rect` is `None` exactly for an undefined disk.** -/
theorem boundingRect_none_iff (I : Ieee) (G : Edges I) (lat lon radius : I.F) :
    boundingRect I G lat lon radius = none ↔
      (I.isFinite radius = false ∨ I.isNeg radius = true ∨ I.isNaN lat = true ∨ I.isNaN lon = true) := by
  unfold boundingRect
  by_cases h : (!I.isFinite radius || I.isNeg radius || I.isNaN lat || I.isNaN lon) = true
  · rw [if_pos h]
    refine ⟨fun _ => ?_, fun _ => rfl⟩
    simpa [Bool.or_eq_true, or_assoc] using h
  · rw [if_neg h]
    simp only [Option.some_ne_none, false_iff]
    intro hc
    apply h
    rcases hc with a | a | a | a <;> simp [a]

/-- **The box is widened by one grid step on every side**: any grid point between the quantised edges is in the
    rectangle (a clipped edge point is kept: the doc's "widen by that one step"). -/
theorem boundingRect_widen (I : Ieee) (G : Edges I) (lat lon radius : I.F) (R : Rect)
    (h : boundingRect I G lat lon radius = some R) (la lo : Nat)
    (hla : quantise I (G.edges lat lon (G.searchRadius radius)).1 I.latLo I.latSpan ≤ la ∧
      la ≤ quantise I (G.edges lat lon (G.searchRadius radius)).2.1 I.latLo I.latSpan)
    (hlo : quantise I (G.edges lat lon (G.searchRadius radius)).2.2.1 I.lonLo I.lonSpan ≤ lo ∧
      lo ≤ quantise I (G.edges lat lon (G.searchRadius radius)).2.2.2 I.lonLo I.lonSpan)
    (hl32 : la < 2 ^ 32) (ho32 : lo < 2 ^ 32) : R.has la lo := by
  unfold boundingRect at h
  split at h
  · simp at h
  · simp only [Option.some.injEq] at h
    subst h
    rw [gridRect_has]
    simp only [satSub1, satAdd1u]
    omega

-- RUST graph/src/index/falkordb/geo.rs `cover_of` [PROVEN] Geo.coverOf (Ieee/Edges abstract floats): coverOf_inf, coverOf_none, coverOf_superset, coverOf_spec (output sorted, disjoint, well-formed, within MAX_RANGES)
/-- `cover_of`: `+inf` covers the whole grid (every finite distance is below it), else the cover of the
    bounding box, empty for an undefined disk. -/
def coverOf (I : Ieee) (G : Edges I) (lat lon radius : I.F) : List (Nat × Nat) :=
  if I.isPosInf radius && !I.isNaN lat && !I.isNaN lon then [(0, 2 ^ 64 - 1)]
  else (boundingRect I G lat lon radius).elim [] cover

/-- **An infinite radius covers every Morton code.** -/
theorem coverOf_inf (I : Ieee) (G : Edges I) (lat lon radius : I.F) (h1 : I.isPosInf radius = true)
    (h2 : I.isNaN lat = false) (h3 : I.isNaN lon = false) (k : Nat) (hk : k < 2 ^ 64) :
    ∃ w ∈ coverOf I G lat lon radius, w.1 ≤ k ∧ k ≤ w.2 := by
  unfold coverOf
  simp only [h1, h2, h3, Bool.not_false, Bool.and_self, ite_true]
  exact ⟨(0, 2 ^ 64 - 1), by simp, by simp, by simp only; omega⟩

/-- **An undefined disk covers nothing.** -/
theorem coverOf_none (I : Ieee) (G : Edges I) (lat lon radius : I.F)
    (hb : boundingRect I G lat lon radius = none) (h : ¬ (I.isPosInf radius = true ∧ I.isNaN lat = false ∧ I.isNaN lon = false)) :
    coverOf I G lat lon radius = [] := by
  unfold coverOf
  have : ¬ ((I.isPosInf radius && !I.isNaN lat && !I.isNaN lon) = true) := by
    intro hh; apply h; simpa [Bool.and_eq_true, and_assoc] using hh
  simp [this, hb]

/-- **`cover_of` is a superset of the box**: for a finite, defined disk, the Morton code of any grid point
    of its bounding rectangle is in the cover (so a point within the radius is read; the caller's filter
    rechecks the distance). -/
theorem coverOf_superset (I : Ieee) (G : Edges I) (lat lon radius : I.F) (R : Rect)
    (hb : boundingRect I G lat lon radius = some R) (hinf : ¬ (I.isPosInf radius = true ∧ I.isNaN lat = false ∧ I.isNaN lon = false))
    (la lo : Nat) (hl : la < 2 ^ 32) (ho : lo < 2 ^ 32) (hq : R.has la lo) :
    ∃ w ∈ coverOf I G lat lon radius, w.1 ≤ mortonN la lo ∧ mortonN la lo ≤ w.2 := by
  unfold coverOf
  have : ¬ ((I.isPosInf radius && !I.isNaN lat && !I.isNaN lon) = true) := by
    intro hh; apply hinf; simpa [Bool.and_eq_true, and_assoc] using hh
  simp only [this, hb]
  exact cover_superset R la lo hl ho hq

/-- **`cover_of` inherits `cover`'s output shape.** Whatever the radius (`+inf` gives the one whole-grid
    interval, an undefined disk none, else `cover` of the box): well-formed, sorted, pairwise disjoint and
    gapped, at most `MAX_RANGES` intervals. -/
theorem coverOf_spec (I : Ieee) (G : Edges I) (lat lon radius : I.F) :
    (∀ e ∈ coverOf I G lat lon radius, e.1 ≤ e.2 ∧ e.2 < W) ∧
      (coverOf I G lat lon radius).Pairwise (fun a b => a.2 + 1 < b.1) ∧
      (coverOf I G lat lon radius).length ≤ MAX_RANGES := by
  unfold coverOf
  split
  · refine ⟨?_, by simp, by simp [MAX_RANGES]⟩
    intro e he; simp at he; subst he; simp [W]
  · cases hb : boundingRect I G lat lon radius with
    | none => simp [MAX_RANGES]
    | some R => simpa using cover_spec R

end Geo
end NI
