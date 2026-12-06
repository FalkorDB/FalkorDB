import FalkorCowBTree.StrTreeReach
import FalkorCowBTree.StrLeafCursor

/-!
# Premise-free cursor and page-op theorems over reachable trees

The cursor theorems of `StrLeafCursor` take a `TWF` premise, and the page-op theorems of
`StrLeafPage` / `StrLeafMerge` take `Valid blob ts`. `Reach B t` (every tree the public API builds)
discharges them all: `reach_twf` gives `TWF`, `reach_valid` / `reach_fits` give a `Valid` page under
4 GiB for every leaf. So the only hypotheses left here are `4 ≤ B` and `Reach B t`.

* `reach_new_spec`, `reach_range_yields`, `reach_PageTree_range_yields`, `reach_PageTree_point_yields`,
  `reach_rs_yields_spec`: the cursor theorems with `TWF` replaced by `4 ≤ B → Reach B t`.
* `PageOpsOK b`: a leaf page is `Valid` of some tuple list, under 4 GiB, and every page op of
  `str_leaf.rs` / `page.rs` meets its spec on it (one field per COVERAGE row), with no `Valid` premise.
  `reach_pageOps`: every leaf page of a reachable tree is `PageOpsOK`.
  The pages the ops emit are again `Valid` (`StrLeafValid`'s `*_valid`), so the closure holds at page level.
-/

namespace StrTree
open StrLeaf

theorem reach_new_spec {B : Nat} (hB : 4 ≤ B) {t : PageTree} (h : Reach B t) (lo hi : Bound) :
    ∃ ts', Good (Cur.new t.h t.root lo hi) ts' ∧
      ts' = (toList t.h t.root).dropWhile (fun x => keyBeforeLo lo x.1) ∧
      (Cur.new t.h t.root lo hi).hi = hi ∧
      ((Cur.new t.h t.root lo hi).done = true → ts'.takeWhile (fun x => !keyPastHi hi x.1) = []) :=
  new_spec t.h t.root lo hi (reach_twf hB h)

theorem reach_range_yields {B : Nat} (hB : 4 ≤ B) {t : PageTree} (h : Reach B t) (lo hi : Bound) :
    (Cur.new t.h t.root lo hi).Yields
      (((toList t.h t.root).filter (fun x => loOK lo x.1 && hiOK hi x.1)).map Prod.snd) :=
  range_yields t.h t.root lo hi (reach_twf hB h)

theorem reach_PageTree_range_yields {B : Nat} (hB : 4 ≤ B) {t : PageTree} (h : Reach B t)
    (lo hi : Bound) :
    (t.range lo hi).Yields (((toList t.h t.root).filter (fun x => loOK lo x.1 && hiOK hi x.1)).map Prod.snd) :=
  t.range_yields lo hi (reach_twf hB h)

theorem reach_PageTree_point_yields {B : Nat} (hB : 4 ≤ B) {t : PageTree} (h : Reach B t)
    (key : Bytes) :
    (t.point key).Yields (((toList t.h t.root).filter (fun x => decide (x.1 = key))).map Prod.snd) :=
  t.point_yields key (reach_twf hB h)

theorem reach_rs_yields_spec {B : Nat} (hB : 4 ≤ B) {t : PageTree} (h : Reach B t)
    (ranges : List (Bound × Bound)) :
    (Rs.new t ranges).Yields (ranges.flatMap (fun p =>
      ((toList t.h t.root).filter (fun x => loOK p.1 x.1 && hiOK p.2 x.1)).map Prod.snd)) :=
  rs_yields_spec t (reach_twf hB h) ranges

/-! ## Page ops on a leaf page -/

/-- Every page op meets its spec on the leaf page `b` that reads as the tuples `ts`. No `Valid`
    premise: the page is the canonical encoding (`PageOpsOK`). One field per page-level Rust fn:
    `seek` = `StrRange::seek_restart`, `merge` = `merge`, `added` / `removed` = the two merge sinks,
    `insert` / `remove` = `insert` / `remove` on a page, `mergeBatch` / `removeBatch` = the batch ops. -/
structure PageOps (b : List Nat) (ts : List Tup) : Prop where
  /-- The blob is under 4 GiB (the page writer's `expect`; `seek_restart` needs the encoder output to fit). -/
  fits : b.length < 4294967296
  /-- `StrRange::seek_restart` on a cursor just entered into the page. -/
  seek : ∃ gs : List Group, GWF gs ∧ b = encodePage gs ∧ flat gs = ts ∧
    ∀ (before : Bytes → Bool) (_ : ∀ x y, lexLt x y = true → before y = true → before x = true) (c : Cur)
      (_ : c.page = some b) (_ : c.at_ = PT.new b),
      ∃ n, PRep (c.seekRestart before).at_ (flat (gs.drop n)) ∧
        (c.seekRestart before).page = c.page ∧ (c.seekRestart before).path = c.path ∧
        (c.seekRestart before).hi = c.hi ∧ (c.seekRestart before).done = c.done ∧
        (c.seekRestart before).at_.docsLeft = 0 ∧
        (∀ g ∈ gs.take n, before g.key = true) ∧ (∀ g ∈ gs.drop (n + 16), before g.key = false)
  /-- `merge` of a sorted batch into the page, for every sink satisfying the sink laws. -/
  merge : ∀ {S : Type} {O : Sink S} {rel opn rdy} (_ : SinkLawsK O rel opn rdy) (add : Bool)
    (batch : List Tup) (_ : SB batch) (s : S) (_ : rel s []),
    ∃ R, IsMerge add ts batch R ∧ rel (merge O add b batch s).2 R ∧
      ((merge O add b batch s).1 = true ↔ Changed add ts batch)
  added : ∀ batch : List Tup, SB batch →
    (added b batch = none ↔ ¬ Changed true ts batch) ∧
    ∀ ps, added b batch = some ps → ∃ R, IsMerge true ts batch R ∧ ps.flatMap entries = R ∧
      ∀ b' ∈ ps, ∃ t, GoodPg b' t
  removed : ∀ batch : List Tup, SB batch →
    (removed b batch = none ↔ ¬ Changed false ts batch) ∧
    ∀ p, removed b batch = some p → ∃ R, IsMerge false ts batch R ∧ Pg p R
  insert : ∀ (k : Bytes) (d : Nat),
    (insertP b k d = none ↔ (k, d) ∈ ts) ∧
    (∀ p, insertP b k d = some (.fit p) → ∃ R, IsMerge true ts [(k, d)] R ∧ entries p = R ∧ ∃ t, GoodPg p t) ∧
    (∀ left rights, insertP b k d = some (.split left rights) → ∃ R, IsMerge true ts [(k, d)] R ∧
      (left :: rights.map Prod.snd).flatMap entries = R ∧ (∀ b' ∈ left :: rights.map Prod.snd, ∃ t, GoodPg b' t) ∧
      ∀ r ∈ rights, r.1 = minT r.2)
  remove : ∀ (k : Bytes) (d : Nat),
    (removeP b k d = none ↔ (k, d) ∉ ts) ∧
    ∀ p u, removeP b k d = some (p, u) → ∃ R, IsMerge false ts [(k, d)] R ∧ Pg p R ∧ u = isUnderfull p
  mergeBatch : ∀ batch : List Tup, SB batch →
    ∃ R, IsMerge true ts batch R ∧ (mergeBatch b batch).flatMap entries = R
  removeBatch : ∀ batch : List Tup, SB batch →
    ∃ R, IsMerge false ts batch R ∧ Pg (removeBatch b batch) R

/-- The leaf page `b` is `Valid` of some `ts` and every page op meets its spec on it. -/
def PageOpsOK (b : List Nat) : Prop := ∃ ts, Valid b ts ∧ PageOps b ts

theorem pageOps_of_valid {b : List Nat} {ts : List Tup} (hv : Valid b ts) (hf : b.length < 4294967296) :
    PageOps b ts := by
  have hv' := hv
  obtain ⟨gs, hw, ht, hn, rfl, rfl⟩ := hv
  refine ⟨hf, ⟨gs, hw, rfl, rfl, ?_⟩, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
  · intro before hbm c hpage hat
    exact seekRestart_spec hw ht hn (Nat.lt_of_le_of_lt (out_le_blob gs) hf) before hbm c hpage hat
  · intro S O rel opn rdy hL add batch hsb s hs
    exact merge_spec hL add gs hw ht hn batch hsb s hs
  · intro batch hsb; exact added_spec hv' hsb
  · intro batch hsb; exact removed_spec hv' hsb
  · intro k d; exact StrLeaf.insert_spec hv' k d
  · intro k d; exact StrLeaf.remove_spec hv' k d
  · intro batch hsb; exact mergeBatch_spec hv' hsb
  · intro batch hsb; exact StrLeaf.removeBatch_spec hv' hsb

/-- Every leaf page of a `Fits` node is under 4 GiB. -/
theorem fits_leaves : ∀ (h : Nat) (n : SNode), Fits h n → ∀ b ∈ leaves h n, b.length < 4294967296
  | 0, .leaf b, hf, x, hx => by
    simp only [leaves, List.mem_singleton] at hx
    subst hx; exact hf
  | 0, .branch _ _, hf, _, _ => absurd hf (by simp [Fits])
  | h + 1, .leaf _, hf, _, _ => absurd hf (by simp [Fits])
  | h + 1, .branch seps cs, hf, x, hx => by
    simp only [leaves, List.mem_flatten, List.mem_map] at hx
    obtain ⟨_, ⟨c, hc, rfl⟩, hxc⟩ := hx
    exact fits_leaves h c (hf c hc) x hxc

/-- **Every leaf page of a reachable tree supports every page op** (`PageOpsOK`). -/
theorem reach_pageOps {B : Nat} (hB : 4 ≤ B) {t : PageTree} (h : Reach B t) :
    ∀ b ∈ leaves t.h t.root, PageOpsOK b := fun b hb => by
  obtain ⟨ts, hv⟩ := reach_valid hB h b hb
  exact ⟨ts, hv, pageOps_of_valid hv (fits_leaves t.h t.root (reach_fits h) b hb)⟩

end StrTree
