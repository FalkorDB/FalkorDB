import FalkorCowBTree.StrLeafValid
import FalkorCowBTree.StrLeafCursor

/-!
# The string tree's generic code (`node.rs`, `mod.rs`) over the real string pages

`PageTree<StrLeaf, BRANCH_MAX>` (`StrTree`) modelled line by line over `SNode` (`StrLeafCursor.lean`)
with the real page operations of `StrLeafPage.lean` (`insertP`, `removeP`, `mergeBatch`, `removeBatch`,
`combine`, `build`, `minT`, `isUnderfull`, `count`, `empty`).

## Abstractions

* **Heights are ghost parameters** (as in `Model.lean`): Rust recurses until it meets a `Node::Leaf`,
  the model threads the (uniform) height `h`.
* **`BRANCH_MAX` is a parameter `B`**; the const assert `4 ≤ B` is a hypothesis of the theorems.
* **Panics are `Option`**: `none` is an `assert!` (unsorted input). An `unreachable!` arm and an out of
  range index return a harmless default (`getD`), as the numeric model does.
* **Loops** with a termination argument the model cannot see (`pack_branches`, `build_root`,
  `merge_underfull`) carry explicit **fuel**; a theorem about them holds for every fuel (a loop that
  runs out of fuel returns the state it had, which is still well-formed), and `pack_branches` /
  `build_root` are given the fuel the loop needs. `strip_empty` terminates structurally.
* **The 4 GiB page bound** of `TWF` (`b.length < 2^32`) is a Rust `expect` in the page writer, not a
  page-layer lemma: a model state is a Rust state only if no write panicked, i.e. every page fits.
  `TWFn` is `TWF` without that clause, `Fits` is that clause (`TWF_iff`), and every theorem here
  preserves `TWFn`. `NE` (no empty leaf) is the extra shape `Node::min` needs (`nodeMin_head`); only an
  empty tree's root leaf is empty (`TInv`).

## What is proved here

* the model: `packBranches`, `buildRoot`, `combineWithSibling`, `rebalance`, `mergeUnderfull`,
  `stripEmpty`, `nodeMin`, `nodeCombine`, `applyBatch`, `insertOne`, `removeOne`, `nodeRemoveBatch`,
  `PageTree.{empty, fromSorted, insert, insertBatch, remove, removeBatch}`;
* the chain library (`ChainK`, `chainK_focus`/`window`/`append_iff`/`split`/`delete`, `qb_route`,
  `frags_chain`, `twfn_branch`, `qt_branch`, `TWF_iff`);
* `packBranches_spec`, `buildRoot_spec`, `insertOne_spec`, `PageTree.insert` (`insert_spec`, `insert_twf`),
  `fromSorted_spec`, `empty_spec`.
-/

namespace StrTree
open StrLeaf

/-! ## `Vec` primitives, as list edits -/

/-- `Vec::insert(i, x)` -/
def insAt {α} (l : List α) (i : Nat) (x : α) : List α := l.take i ++ x :: l.drop i
/-- `Vec::remove(i)` -/
def delAt {α} (l : List α) (i : Nat) : List α := l.take i ++ l.drop (i + 1)
/-- `v[i] = x` -/
def setAt {α} (l : List α) (i : Nat) (x : α) : List α := l.take i ++ x :: l.drop (i + 1)

/-- The loop `for (i, (sep, right)) in rights.into_iter().enumerate()` of `Node::insert_one`:
    `seps.insert(child_idx + i, sep); children.insert(child_idx + 1 + i, right)`. `p` is `child_idx + i`. -/
def insRights : List Tup → List SNode → Nat → List (Tup × SNode) → List Tup × List SNode
  | seps, cs, _, [] => (seps, cs)
  | seps, cs, p, (s, r) :: rs => insRights (insAt seps p s) (insAt cs (p + 1) r) (p + 1) rs

/-- Tuple `<` as a `Bool` (`batch[cursor] < *child_upper`). -/
def tupLtB (a b : Tup) : Bool := !tupLe b a

/-- Adjacent `w[0] <= w[1]` (`windows(2).all(..)`). -/
def adjLe : List Tup → Bool
  | a :: b :: t => tupLe a b && adjLe (b :: t)
  | _ => true

/-- Adjacent `w[0] < w[1]`. -/
def adjLt : List Tup → Bool
  | a :: b :: t => tupLtB a b && adjLt (b :: t)
  | _ => true

/-! ## Reading a node -/

/-- `Node::min` (`node.rs`): the minimum of the left spine's leaf (`Page::min`, `minT`). -/
def nodeMin : Nat → SNode → Tup
  | _, .leaf b => minT b
  | 0, .branch _ _ => default
  | h + 1, .branch _ cs => nodeMin h (cs.getD 0 default)

/-- `Branch::is_underfull`: `children.len() < BRANCH_MAX / 2`. -/
def brIsUnderfull (B : Nat) (cs : List SNode) : Bool := decide (cs.length < B / 2)

/-- `Node::is_underfull`. -/
def nodeIsUnderfull (B : Nat) : SNode → Bool
  | .leaf b => isUnderfull b
  | .branch _ cs => brIsUnderfull B cs

/-- `Node::fill`: a leaf's tuples, a branch's children. -/
def fill : SNode → Nat
  | .leaf b => count b
  | .branch _ cs => cs.length

/-- `Node::is_empty_node`: a leaf with `count() == 0`. -/
def isEmptyNode : SNode → Bool
  | .leaf b => decide (count b = 0)
  | .branch _ _ => false

/-! ## Bottom-up builders -/

/-- `pack_branches`: chunks of `BRANCH_MAX` children, except that a remainder of `BRANCH_MAX + 1` is split
    `BRANCH_MAX - 1` + `2`; each separator is `Node::min` of the right child. `h` is the children's
    height; `fuel` bounds the `while` (`packBranches` gives it `rest.length`, which suffices). -/
def packBranchesF (B h : Nat) : Nat → List SNode → List SNode
  | 0, _ => []
  | fuel + 1, rest =>
    if rest = [] then [] else
    let take := if rest.length = B + 1 then B - 1 else min rest.length B
    let chunk := rest.take take
    SNode.branch ((chunk.drop 1).map (nodeMin h)) chunk :: packBranchesF B h fuel (rest.drop take)

/-- **`pack_branches`** (`node.rs`). -/
def packBranches (B h : Nat) (rest : List SNode) : List SNode := packBranchesF B h rest.length rest

/-- The loop of **`build_root`**: pack until one fragment remains (`fuel` bounds the `while`; each round on
    `>= 2` fragments at least halves the list, so `fuel = length` suffices). Returns the root and its
    height; the empty list becomes an empty leaf. -/
def buildRootF (B : Nat) : Nat → Nat → List SNode → SNode × Nat
  | fuel + 1, h, frags@(_ :: _ :: _) => buildRootF B fuel (h + 1) (packBranches B h frags)
  | _, h, [n] => (n, h)
  | _, h, [] => (.leaf StrLeaf.empty, h)
  | 0, h, n :: _ => (n, h)

/-- **`build_root`** (`node.rs`) on fragments of height `h`. -/
def buildRoot (B h : Nat) (frags : List SNode) : SNode × Nat := buildRootF B frags.length h frags

/-! ## Repairing under-full children -/

/-- `Node::combine`: a leaf pair is the page's `combine`; a branch pair joins its children and
    separators (the parent separator `sep` becomes an internal one) and, when more than `BRANCH_MAX`
    children, splits at `len / 2` promoting the separator at the cut. (`unreachable!` for mixed kinds.) -/
def nodeCombine (B : Nat) : SNode → Tup → SNode → PCombined SNode Tup
  | .leaf a, _, .leaf b => (StrLeaf.combine a b).map SNode.leaf
  | .branch s1 c1, sep, .branch s2 c2 =>
    let cs := c1 ++ c2
    let ss := s1 ++ sep :: s2
    if cs.length ≤ B then .one (.branch ss cs)
    else
      let mid := cs.length / 2
      let ls := ss.take mid
      .two (.branch ls.dropLast (cs.take mid)) (ls.getLast?.getD default)
        (.branch (ss.drop mid) (cs.drop mid))
  | a, _, _ => .one a

/-- `combine_with_sibling`: pair child `ci` with its right neighbour (its left one when it is the last),
    combine, and return the new `(seps, children)` and the index to examine next. -/
def combineWithSibling (B : Nat) (seps : List Tup) (cs : List SNode) (ci : Nat) :
    List Tup × List SNode × Nat :=
  let li := if ci + 1 < cs.length then ci else ci - 1
  let ri := if ci + 1 < cs.length then ci + 1 else ci
  match nodeCombine B (cs.getD li default) (seps.getD li default) (cs.getD ri default) with
  | .one m => (delAt seps li, delAt (setAt cs li m) ri, li)
  | .two l s r => (setAt seps li s, setAt (setAt cs li l) ri r, ri)

/-- `Branch::rebalance`: one `combine_with_sibling` step on child `ci`, unless there is no sibling. -/
def rebalance (B : Nat) (seps : List Tup) (cs : List SNode) (ci : Nat) : List Tup × List SNode :=
  if cs.length < 2 then (seps, cs)
  else
    let r := combineWithSibling B seps cs ci
    (r.1, r.2.1)

/-- `for child in &mut children[left..left + produced] { child.merge_underfull_below() }`. -/
def mapRange (f : SNode → SNode) (cs : List SNode) (left n : Nat) : List SNode :=
  cs.take left ++ ((cs.drop left).take n).map f ++ cs.drop (left + n)

/-- The `while` loop of `merge_underfull`, for the repair `f` of the children (`merge_underfull_below` at
    their height); `fuel` bounds the iterations. -/
def muLoop (B : Nat) (f : SNode → SNode) : Nat → List Tup → List SNode → Nat → List Tup × List SNode
  | 0, seps, cs, _ => (seps, cs)
  | fuel + 1, seps, cs, i =>
    if 1 < cs.length ∧ i < cs.length then
      if nodeIsUnderfull B (cs.getD i default) = true then
        let len := cs.length
        let left := if i + 1 < len then i else i - 1
        let before := (fill (cs.getD left default), fill (cs.getD (left + 1) default))
        let r := combineWithSibling B seps cs i
        let produced := if r.2.1.length < len then 1 else 2
        let cs' := mapRange f r.2.1 left produced
        let unchanged :=
          produced == 2 && before == (fill (cs'.getD left default), fill (cs'.getD (left + 1) default))
        let i' :=
          match unchanged, i == left with
          | false, _ => left
          | true, true => left + 1
          | true, false => left + 2
        muLoop B f fuel r.1 cs' i'
      else muLoop B f fuel seps cs (i + 1)
    else (seps, cs)

/-- **`Node::merge_underfull_below`** at node height `h`: re-run `merge_underfull` over a branch's
    children when one is under-full; a leaf is untouched. -/
def mergeUnderfullBelow (B fuel : Nat) : Nat → SNode → SNode
  | h + 1, .branch seps cs =>
    if cs.any (nodeIsUnderfull B) then
      let r := muLoop B (mergeUnderfullBelow B fuel h) fuel seps cs 0
      .branch r.1 r.2
    else .branch seps cs
  | _, n => n

/-- **`merge_underfull`** on children of height `h`: returns the new `(seps, children)`. -/
def mergeUnderfull (B fuel h : Nat) (seps : List Tup) (cs : List SNode) : List Tup × List SNode :=
  muLoop B (mergeUnderfullBelow B fuel h) fuel seps cs 0

/-- **`strip_empty`**: drop every empty child, and with it the near separator (`seps[i]`, or the trailing
    one for the last child). -/
def stripEmpty (seps : List Tup) (cs : List SNode) (i : Nat) : List Tup × List SNode :=
  if hi : i < cs.length then
    if isEmptyNode (cs.getD i default) then
      stripEmpty (if seps.isEmpty then seps else delAt seps (min i (seps.length - 1))) (delAt cs i) i
    else stripEmpty seps cs (i + 1)
  else (seps, cs)
termination_by cs.length - i
decreasing_by
  · simp only [delAt, List.length_append, List.length_take, List.length_drop]; omega
  · omega

/-! ## The routing sweep of `apply_batch` and `remove_batch` -/

/-- The sweep: the **last** child takes the rest of the batch outright; every other child takes the
    prefix of the remaining batch strictly below its separator `seps[child_idx]`. -/
def route : List Tup → List SNode → List Tup → List (SNode × List Tup)
  | _, [], _ => []
  | _, [ch], rest => [(ch, rest)]
  | seps, ch :: c2 :: cs, rest =>
    let upper := seps.head?.getD default
    let sl := rest.takeWhile (fun e => tupLtB e upper)
    (ch, sl) :: route seps.tail (c2 :: cs) (rest.drop sl.length)

/-! ## `Node` operations -/

/-- `Node::apply_batch` on a node of height `h`: the fragments replacing it. -/
def applyBatch (B : Nat) : Nat → SNode → List Tup → List SNode
  | _, .leaf b, batch => (mergeBatch b batch).map SNode.leaf
  | 0, n@(.branch _ _), _ => [n]
  | h + 1, .branch seps cs, batch =>
    packBranches B h ((route seps cs batch).flatMap
      (fun p => if p.2 = [] then [p.1] else applyBatch B h p.1 p.2))

/-- `Node::insert_one`: the replacement node, whether the tuple was newly inserted, and the split (the
    right siblings, each with the separator promoted before it). -/
def insertOne (B : Nat) : Nat → SNode → Bytes → Nat → SNode × Bool × Option (List (Tup × SNode))
  | _, .leaf b, k, d =>
    match insertP b k d with
    | none => (.leaf b, false, none)
    | some (.fit new) => (.leaf new, true, none)
    | some (.split left rights) => (.leaf left, true, some (rights.map (fun r => (r.1, SNode.leaf r.2))))
  | 0, n@(.branch _ _), _, _ => (n, false, none)
  | h + 1, .branch seps cs, k, d =>
    let i := childIndex seps k d
    match insertOne B h (cs.getD i default) k d with
    | (c', ins, none) => (.branch seps (setAt cs i c'), ins, none)
    | (c', ins, some rs) =>
      let r := insRights seps (setAt cs i c') i rs
      if r.2.length ≤ B then (.branch r.1 r.2, ins, none)
      else
        let mid := r.2.length / 2
        let ls := r.1.take mid
        (.branch ls.dropLast (r.2.take mid), ins,
          some [(ls.getLast?.getD default, .branch (r.1.drop mid) (r.2.drop mid))])

/-- `Node::remove_one`: `none` if absent, else the new node and whether it is under-full. -/
def removeOne (B : Nat) : Nat → SNode → Bytes → Nat → Option (SNode × Bool)
  | _, .leaf b, k, d =>
    match removeP b k d with
    | none => none
    | some (p, u) => some (.leaf p, u)
  | 0, .branch _ _, _, _ => none
  | h + 1, .branch seps cs, k, d =>
    let i := childIndex seps k d
    match removeOne B h (cs.getD i default) k d with
    | none => none
    | some (c', u) =>
      let cs1 := setAt cs i c'
      let r := if u then rebalance B seps cs1 i else (seps, cs1)
      some (.branch r.1 r.2, brIsUnderfull B r.2)

/-- `Node::remove_batch` (`fuel` bounds the `merge_underfull` loops). -/
def nodeRemoveBatch (B fuel : Nat) : Nat → SNode → List Tup → SNode
  | _, .leaf b, batch => .leaf (StrLeaf.removeBatch b batch)
  | 0, n@(.branch _ _), _ => n
  | h + 1, .branch seps cs, batch =>
    let kids := (route seps cs batch).map
      (fun p => if p.2 = [] then p.1 else nodeRemoveBatch B fuel h p.1 p.2)
    let st := stripEmpty seps kids 0
    if st.2 = [] then .leaf StrLeaf.empty
    else
      let mu := mergeUnderfull B fuel h st.1 st.2
      .branch mu.1 mu.2

/-- The root-collapse loop of `PageTree::remove` / `remove_batch`: a branch root with one child loses a level. -/
def collapse : Nat → SNode → SNode × Nat
  | h + 1, .branch _ [ch] => collapse h ch
  | h, n => (n, h)

/-- A drained root is a leaf; its ghost height is 0 (Rust tracks no height). -/
def leafAt0 : SNode × Nat → SNode × Nat
  | (.leaf b, _) => (.leaf b, 0)
  | p => p

end StrTree

/-! ## `PageTree` -/

namespace StrLeaf.PageTree
open StrTree

/-- `PageTree::default` / `new`: the empty leaf. -/
def empty : PageTree := ⟨0, .leaf StrLeaf.empty⟩

/-- `PageTree::from_sorted`: `none` is the `assert!` (input not sorted and unique). -/
def fromSorted (B : Nat) (pairs : List Tup) : Option PageTree :=
  if adjLt pairs = false then none
  else if pairs = [] then some empty
  else
    let r := buildRoot B 0 ((build pairs).map SNode.leaf)
    some ⟨r.2, r.1⟩

/-- `PageTree::insert`: whether the tuple was newly inserted, and the new tree. A root split stacks the
    old root and its right siblings under a fresh root, or `build_root` over them when more than
    `BRANCH_MAX`. -/
def insert (B : Nat) (t : PageTree) (k : Bytes) (d : Nat) : Bool × PageTree :=
  match insertOne B t.h t.root k d with
  | (n, ins, none) => (ins, ⟨t.h, n⟩)
  | (n, ins, some rs) =>
    let children := n :: rs.map Prod.snd
    if children.length ≤ B then (ins, ⟨t.h + 1, .branch (rs.map Prod.fst) children⟩)
    else
      let r := buildRoot B t.h children
      (ins, ⟨r.2, r.1⟩)

/-- `PageTree::insert_batch`: `none` is the `assert!` (batch not sorted). -/
def insertBatch (B : Nat) (t : PageTree) (adds : List Tup) : Option PageTree :=
  if adds = [] then some t
  else if adjLe adds = false then none
  else
    let r := buildRoot B t.h (applyBatch B t.h t.root adds)
    some ⟨r.2, r.1⟩

/-- `PageTree::remove`: whether a tuple was removed, and the new tree. -/
def remove (B : Nat) (t : PageTree) (k : Bytes) (d : Nat) : Bool × PageTree :=
  match removeOne B t.h t.root k d with
  | none => (false, t)
  | some (n, _) =>
    let r := collapse t.h n
    (true, ⟨r.2, r.1⟩)

/-- `PageTree::remove_batch`: `none` is the `assert!` (batch not sorted). -/
def removeBatch (B fuel : Nat) (t : PageTree) (rms : List Tup) : Option PageTree :=
  if rms = [] then some t
  else if adjLe rms = false then none
  else
    let r := leafAt0 (collapse t.h (nodeRemoveBatch B fuel t.h t.root rms))
    some ⟨r.2, r.1⟩

end StrLeaf.PageTree

/-! # The chain library

A branch's `(seps, children)` is **well-formed** when the children sit in the slots the separators cut:
child `i` holds tuples `>= seps[i-1]` and `< seps[i]`. `ChainK Q lo hi seps cs` states it with explicit
bounds, for any child predicate `Q lo hi n` ("`n` is good and its tuples lie in `[lo, hi)`"): the first
child's lower bound is `lo`, the last child's upper bound is `hi`, the separators strictly increase and
stay inside `(lo, hi)`. The surgeries the tree code performs on a child list are one-hole contexts:
`chainK_focus` (a child), `chainK_window` (two adjacent children), `chainK_append_iff` (concatenation
with a middle separator), `chainK_split` (cut at a midpoint, promoting the separator), and
`qb_route` (the child a tuple routes into).
-/

namespace StrTree
open StrLeaf

/-- `t >= lo` (no lower bound when `lo = none`). -/
def LoOk (lo : Option Tup) (t : Tup) : Prop := ∀ l, lo = some l → ¬ TupLt t l
/-- `t < hi` (no upper bound when `hi = none`). -/
def HiOk (hi : Option Tup) (t : Tup) : Prop := ∀ u, hi = some u → TupLt t u
/-- `lo < s` strictly (a separator must clear the lower bound). -/
def LtB (lo : Option Tup) (s : Tup) : Prop := ∀ l, lo = some l → TupLt l s
/-- `t ∈ [lo, hi)`. -/
def InB (lo hi : Option Tup) (t : Tup) : Prop := LoOk lo t ∧ HiOk hi t

/-- The lower bound `lo'` is no stricter than `lo`. -/
def LoW (lo lo' : Option Tup) : Prop := (∀ t, LoOk lo t → LoOk lo' t) ∧ (∀ s, LtB lo s → LtB lo' s)
/-- The upper bound `hi'` is no stricter than `hi`. -/
def HiW (hi hi' : Option Tup) : Prop := ∀ t, HiOk hi t → HiOk hi' t

theorem LoW_refl (lo : Option Tup) : LoW lo lo := ⟨fun _ h => h, fun _ h => h⟩
theorem HiW_refl (hi : Option Tup) : HiW hi hi := fun _ h => h
theorem LoW_none (lo : Option Tup) : LoW lo none :=
  ⟨fun _ _ l hl => by simp at hl, fun _ _ l hl => by simp at hl⟩
theorem HiW_none (hi : Option Tup) : HiW hi none := fun _ _ u hu => by simp at hu

theorem LoOk_none (t : Tup) : LoOk none t := fun _ h => by simp at h
theorem HiOk_none (t : Tup) : HiOk none t := fun _ h => by simp at h
theorem LtB_none (s : Tup) : LtB none s := fun _ h => by simp at h
theorem LoOk_some {s t : Tup} : LoOk (some s) t ↔ ¬ TupLt t s := by simp [LoOk]
theorem HiOk_some {s t : Tup} : HiOk (some s) t ↔ TupLt t s := by simp [HiOk]
theorem LtB_some {s t : Tup} : LtB (some s) t ↔ TupLt s t := by simp [LtB]

theorem InB_mono {lo hi lo' hi' : Option Tup} (hl : LoW lo lo') (hh : HiW hi hi') {t : Tup}
    (h : InB lo hi t) : InB lo' hi' t := ⟨hl.1 t h.1, hh t h.2⟩

/-- The chain of a branch with bounds: see the section header. -/
def ChainK (Q : Option Tup → Option Tup → SNode → Prop) :
    Option Tup → Option Tup → List Tup → List SNode → Prop
  | lo, hi, [], [n] => Q lo hi n
  | lo, hi, s :: ss, n :: ns => LtB lo s ∧ HiOk hi s ∧ Q lo (some s) n ∧ ChainK Q (some s) hi ss ns
  | _, _, _, _ => False

section
variable {Q : Option Tup → Option Tup → SNode → Prop}

theorem chainK_len : ∀ {lo hi : Option Tup} {seps : List Tup} {cs : List SNode},
    ChainK Q lo hi seps cs → cs.length = seps.length + 1
  | _, _, [], [_], _ => rfl
  | _, _, [], [], h => by simp [ChainK] at h
  | _, _, [], _ :: _ :: _, h => by simp [ChainK] at h
  | _, _, _ :: _, [], h => by simp [ChainK] at h
  | _, _, _ :: _, _ :: _, h => by
    have := chainK_len h.2.2.2
    simp [this]

theorem chainK_single {lo hi : Option Tup} {n : SNode} : ChainK Q lo hi [] [n] ↔ Q lo hi n := Iff.rfl

theorem chainK_cons {lo hi : Option Tup} {s : Tup} {ss : List Tup} {n : SNode} {ns : List SNode} :
    ChainK Q lo hi (s :: ss) (n :: ns) ↔ LtB lo s ∧ HiOk hi s ∧ Q lo (some s) n ∧ ChainK Q (some s) hi ss ns :=
  Iff.rfl

/-- Every child is good for some bounds. -/
theorem chainK_mem {P : SNode → Prop} (hQ : ∀ a b n, Q a b n → P n) :
    ∀ {lo hi : Option Tup} {seps : List Tup} {cs : List SNode}, ChainK Q lo hi seps cs → ∀ c ∈ cs, P c
  | _, _, [], [n], h, c, hc => by simp at hc; subst hc; exact hQ _ _ _ h
  | _, _, [], [], h, _, _ => by simp [ChainK] at h
  | _, _, [], _ :: _ :: _, h, _, _ => by simp [ChainK] at h
  | _, _, _ :: _, [], h, _, _ => by simp [ChainK] at h
  | _, _, _ :: _, _ :: _, h, c, hc => by
    rcases List.mem_cons.1 hc with rfl | hc
    · exact hQ _ _ _ h.2.2.1
    · exact chainK_mem hQ h.2.2.2 c hc

/-- The separators lie strictly inside the bounds. -/
theorem chainK_seps : ∀ {lo hi : Option Tup} {seps : List Tup} {cs : List SNode},
    ChainK Q lo hi seps cs → ∀ s ∈ seps, LtB lo s ∧ HiOk hi s
  | _, _, [], [_], _, s, hs => by simp at hs
  | _, _, [], [], h, _, _ => by simp [ChainK] at h
  | _, _, [], _ :: _ :: _, h, _, _ => by simp [ChainK] at h
  | _, _, _ :: _, [], h, _, _ => by simp [ChainK] at h
  | lo, hi, s :: ss, _ :: _, h, s', hs' => by
    rcases List.mem_cons.1 hs' with rfl | hs'
    · exact ⟨h.1, h.2.1⟩
    · obtain ⟨h1, h2⟩ := chainK_seps h.2.2.2 s' hs'
      refine ⟨fun l hl => ?_, h2⟩
      exact TupLt_trans (h.1 l hl) (LtB_some.1 h1)

/-- The separators strictly increase. -/
theorem chainK_ss : ∀ {lo hi : Option Tup} {seps : List Tup} {cs : List SNode},
    ChainK Q lo hi seps cs → SS seps
  | _, _, [], [_], _ => List.Pairwise.nil
  | _, _, [], [], h => by simp [ChainK] at h
  | _, _, [], _ :: _ :: _, h => by simp [ChainK] at h
  | _, _, _ :: _, [], h => by simp [ChainK] at h
  | _, _, s :: ss, _ :: _, h => by
    refine List.Pairwise.cons (fun s' hs' => ?_) (chainK_ss h.2.2.2)
    exact LtB_some.1 ((chainK_seps h.2.2.2 s' hs').1)

/-- Widen the bounds: the children's goodness is monotone in the bounds. -/
theorem chainK_widen {Q' : Option Tup → Option Tup → SNode → Prop}
    (hQ : ∀ a b a' b' n, LoW a a' → HiW b b' → Q a b n → Q' a' b' n) :
    ∀ {lo hi lo' hi' : Option Tup} {seps : List Tup} {cs : List SNode},
      LoW lo lo' → HiW hi hi' → ChainK Q lo hi seps cs → ChainK Q' lo' hi' seps cs
  | _, _, _, _, [], [_], hl, hh, h => hQ _ _ _ _ _ hl hh h
  | _, _, _, _, [], [], _, _, h => by simp [ChainK] at h
  | _, _, _, _, [], _ :: _ :: _, _, _, h => by simp [ChainK] at h
  | _, _, _, _, _ :: _, [], _, _, h => by simp [ChainK] at h
  | _, _, _, _, s :: _, _ :: _, hl, hh, h =>
    ⟨hl.2 s h.1, hh s h.2.1, hQ _ _ _ _ _ hl (HiW_refl _) h.2.2.1,
      chainK_widen hQ (LoW_refl _) hh h.2.2.2⟩

/-- **Concatenation**: two chains meeting at `m` (the parent separator of `Node::combine`) make one
    chain with `m` as an internal separator; and conversely a chain cuts at any of its separators. -/
theorem chainK_append_iff : ∀ {lo hi : Option Tup} {m : Tup} {s1 s2 : List Tup} {c1 c2 : List SNode},
    c1.length = s1.length + 1 →
    (ChainK Q lo hi (s1 ++ m :: s2) (c1 ++ c2) ↔
      ChainK Q lo (some m) s1 c1 ∧ ChainK Q (some m) hi s2 c2 ∧ LtB lo m ∧ HiOk hi m)
  | _, _, _, [], _, [], _, h => by simp at h
  | _, _, _, [], _, _ :: _ :: _, _, h => by simp at h
  | lo, hi, m, [], s2, [n], c2, _ => by
    simp only [List.nil_append, List.singleton_append, ChainK]
    constructor
    · rintro ⟨a, b, c, d⟩; exact ⟨c, d, a, b⟩
    · rintro ⟨c, d, a, b⟩; exact ⟨a, b, c, d⟩
  | _, _, _, _ :: _, _, [], _, h => by simp at h
  | lo, hi, m, s :: ss, s2, n :: ns, c2, hlen => by
    have hlen' : ns.length = ss.length + 1 := by simpa using hlen
    simp only [List.cons_append, ChainK]
    rw [chainK_append_iff hlen']
    constructor
    · rintro ⟨a, b, c, d, e, f, g⟩
      have hsm : TupLt s m := LtB_some.1 f
      exact ⟨⟨a, HiOk_some.2 hsm, c, d⟩, e, fun l hl => TupLt_trans (a l hl) hsm, g⟩
    · rintro ⟨⟨a, b, c, d⟩, e, f, g⟩
      have hsm : TupLt s m := HiOk_some.1 b
      exact ⟨a, fun u hu => TupLt_trans hsm (g u hu), c, d, e, LtB_some.2 hsm, g⟩


/-- **One-hole context** at child `i`: the child sits in some bounds `[a, b)`, and any chain over those
    bounds can replace it (a single child replaces it; a chain `c' :: rights` is a split). -/
theorem chainK_focus : ∀ {lo hi : Option Tup} {seps : List Tup} {cs : List SNode} (i : Nat),
    ChainK Q lo hi seps cs → i < cs.length →
    ∃ a b, Q a b (cs.getD i default) ∧
      ∀ ts ms, ChainK Q a b ts ms →
        ChainK Q lo hi (seps.take i ++ ts ++ seps.drop i) (cs.take i ++ ms ++ cs.drop (i + 1))
  | lo, hi, [], [n], 0, h, _ => ⟨lo, hi, h, fun ts ms hm => by simpa using hm⟩
  | _, _, [], [_], _ + 1, _, hi' => by simp at hi'
  | _, _, [], [], _, h, _ => by simp [ChainK] at h
  | _, _, [], _ :: _ :: _, _, h, _ => by simp [ChainK] at h
  | _, _, _ :: _, [], _, h, _ => by simp [ChainK] at h
  | lo, hi, s :: ss, n :: ns, 0, h, _ => by
    obtain ⟨h1, h2, h3, h4⟩ := h
    refine ⟨lo, some s, by simpa using h3, fun ts ms hm => ?_⟩
    simp only [List.take_zero, List.nil_append, List.drop_zero, List.drop_succ_cons]
    exact (chainK_append_iff (chainK_len hm)).2 ⟨hm, h4, h1, h2⟩
  | lo, hi, s :: ss, n :: ns, i + 1, h, hi' => by
    obtain ⟨h1, h2, h3, h4⟩ := h
    obtain ⟨a, b, hp, hctx⟩ := chainK_focus i h4 (by simpa using hi')
    refine ⟨a, b, by simpa using hp, fun ts ms hm => ?_⟩
    simp only [List.take_succ_cons, List.drop_succ_cons, List.cons_append]
    exact ⟨h1, h2, h3, hctx ts ms hm⟩

/-- **Two adjacent children** `li, li + 1` (`combine_with_sibling`): they sit in `[m1, sep)` and
    `[sep, m2)`, and any chain over `[m1, m2)` can replace the pair together with the separator between. -/
theorem chainK_window : ∀ {lo hi : Option Tup} {seps : List Tup} {cs : List SNode} (li : Nat),
    ChainK Q lo hi seps cs → li + 1 < cs.length →
    ∃ m1 m2, Q m1 (some (seps.getD li default)) (cs.getD li default) ∧
      Q (some (seps.getD li default)) m2 (cs.getD (li + 1) default) ∧
      LtB m1 (seps.getD li default) ∧ HiOk m2 (seps.getD li default) ∧
      ∀ ts ms, ChainK Q m1 m2 ts ms →
        ChainK Q lo hi (seps.take li ++ ts ++ seps.drop (li + 1)) (cs.take li ++ ms ++ cs.drop (li + 2))
  | _, _, [], [_], _, _, hl => by simp at hl
  | _, _, [], [], _, h, _ => by simp [ChainK] at h
  | _, _, [], _ :: _ :: _, _, h, _ => by simp [ChainK] at h
  | _, _, _ :: _, [], _, h, _ => by simp [ChainK] at h
  | lo, hi, [s], n0 :: n1 :: C, 0, h, _ => by
    obtain ⟨h1, h2, h3, h4⟩ := h
    match C, h4 with
    | [], h4 =>
      refine ⟨lo, hi, h3, h4, h1, h2, fun ts ms hm => ?_⟩
      simpa using hm
    | _ :: _, h4 => simp [ChainK] at h4
  | lo, hi, [s], [_], _, _, hl => by simp at hl
  | lo, hi, s :: s1 :: S, n0 :: n1 :: C, 0, h, _ => by
    obtain ⟨h1, h2, h3, h4⟩ := h
    match C, h4 with
    | [], h4 => simp [ChainK] at h4
    | n2 :: C, h4 =>
      obtain ⟨g1, g2, g3, g4⟩ := h4
      refine ⟨lo, some s1, by simpa using h3, by simpa using g3, by simpa using h1,
        by simpa using HiOk_some.2 (LtB_some.1 g1), fun ts ms hm => ?_⟩
      simp only [List.take_zero, List.nil_append, List.drop_succ_cons, List.drop_zero]
      exact (chainK_append_iff (chainK_len hm)).2 ⟨hm, g4,
        fun l hl => TupLt_trans (h1 l hl) (LtB_some.1 g1), g2⟩
  | lo, hi, [s], n0 :: n1 :: C, li + 1, h, hl => by
    obtain ⟨h1, h2, h3, h4⟩ := h
    match C, h4 with
    | [], h4 => exact absurd hl (by simp)
    | _ :: _, h4 => simp [ChainK] at h4
  | lo, hi, s :: s1 :: S, n :: ns, li + 1, h, hl => by
    obtain ⟨h1, h2, h3, h4⟩ := h
    obtain ⟨m1, m2, a1, a2, a3, a4, hctx⟩ := chainK_window li h4 (by simpa using hl)
    refine ⟨m1, m2, by simpa using a1, by simpa using a2, by simpa using a3, by simpa using a4, fun ts ms hm => ?_⟩
    simp only [List.take_succ_cons, List.drop_succ_cons, List.cons_append]
    exact ⟨h1, h2, h3, hctx ts ms hm⟩

/-- **Cut at a midpoint** (the split of `Node::insert_one` and `Node::combine`): the left `mid`
    children keep the separators before the cut, the separator at the cut is promoted, the right children
    keep those after it. The promoted separator is inside the chain's bounds. -/
theorem chainK_split {lo hi : Option Tup} {seps : List Tup} {cs : List SNode}
    (h : ChainK Q lo hi seps cs) (mid : Nat) (h0 : 0 < mid) (hm : mid < cs.length) :
    ChainK Q lo (some ((seps.take mid).getLast?.getD default)) (seps.take mid).dropLast (cs.take mid) ∧
    ChainK Q (some ((seps.take mid).getLast?.getD default)) hi (seps.drop mid) (cs.drop mid) ∧
    LtB lo ((seps.take mid).getLast?.getD default) ∧ HiOk hi ((seps.take mid).getLast?.getD default) := by
  have hl := chainK_len h
  obtain ⟨n, rfl⟩ : ∃ n, mid = n + 1 := ⟨mid - 1, by omega⟩
  have hn : n < seps.length := by omega
  have hdrop : seps.drop n = seps[n] :: seps.drop (n + 1) := List.drop_eq_getElem_cons hn
  have e1 : (seps.take (n + 1)).dropLast = seps.take n := by
    rw [List.dropLast_take (by omega)]; rfl
  have e2 : (seps.take (n + 1)).getLast?.getD default = seps[n] := by
    rw [List.getLast?_take]; simp [List.getElem?_eq_getElem hn]
  have hseps : seps = seps.take n ++ seps[n] :: seps.drop (n + 1) := by
    conv => lhs; rw [← List.take_append_drop n seps, hdrop]
  have hcs : cs = cs.take (n + 1) ++ cs.drop (n + 1) := (List.take_append_drop _ _).symm
  rw [e1, e2]
  have hlen : (cs.take (n + 1)).length = (seps.take n).length + 1 := by simp; omega
  rw [hseps, hcs] at h
  have := (chainK_append_iff hlen).1 h
  exact this

/-! ### Chains of `QB`: tuples, ordering, routing -/

/-- "`n` is `P` and its tuples (`tl n`) lie in `[lo, hi)`". -/
def QB (P : SNode → Prop) (tl : SNode → List Tup) (lo hi : Option Tup) (n : SNode) : Prop :=
  P n ∧ ∀ t ∈ tl n, InB lo hi t

end

theorem chainK_iff_chainOf {P : SNode → Prop} {tl : SNode → List Tup} :
    ∀ {lo hi : Option Tup} {seps : List Tup} {cs : List SNode},
    ChainK (QB P tl) lo hi seps cs ↔
      SS seps ∧ ChainOf P tl seps cs ∧ (∀ s ∈ seps, LtB lo s ∧ HiOk hi s) ∧
        ∀ t ∈ (cs.map tl).flatten, InB lo hi t
  | lo, hi, [], [n] => by
    simp [ChainK, QB, ChainOf, SS]
  | _, _, [], [] => by simp [ChainK, ChainOf]
  | _, _, [], _ :: _ :: _ => by simp [ChainK, ChainOf]
  | _, _, _ :: _, [] => by simp [ChainK, ChainOf]
  | lo, hi, s :: ss, n :: ns => by
    rw [chainK_cons, chainK_iff_chainOf (lo := some s)]
    constructor
    · rintro ⟨a, b, ⟨c1, c2⟩, d1, d2, d3, d4⟩
      refine ⟨List.Pairwise.cons (fun s' hs' => LtB_some.1 (d3 s' hs').1) d1,
        ⟨c1, fun t ht => HiOk_some.1 (c2 t ht).2, fun t ht => LoOk_some.1 (d4 t ht).1, d2⟩, ?_, ?_⟩
      · intro s' hs'
        rcases List.mem_cons.1 hs' with rfl | hs'
        · exact ⟨a, b⟩
        · exact ⟨fun l hl => TupLt_trans (a l hl) (LtB_some.1 (d3 s' hs').1), (d3 s' hs').2⟩
      · intro t ht
        simp only [List.map_cons, List.flatten_cons, List.mem_append] at ht
        rcases ht with ht | ht
        · exact ⟨(c2 t ht).1, fun u hu => TupLt_trans (HiOk_some.1 (c2 t ht).2) (b u hu)⟩
        · exact ⟨fun l hl hlt => LoOk_some.1 (d4 t ht).1 (TupLt_trans hlt (a l hl)), (d4 t ht).2⟩
    · rintro ⟨hss, ⟨c1, c2, c3, c4⟩, hs, ht⟩
      obtain ⟨hs1, hs2⟩ := List.pairwise_cons.1 hss
      refine ⟨(hs s (List.mem_cons_self)).1, (hs s (List.mem_cons_self)).2, ⟨c1, fun t htl => ⟨?_, HiOk_some.2 (c2 t htl)⟩⟩,
        hs2, c4, fun s' hs' => ⟨LtB_some.2 (hs1 s' hs'), (hs s' (List.mem_cons_of_mem _ hs')).2⟩, fun t htl => ?_⟩
      · have := ht t (by simp [htl]); exact this.1
      · have := ht t (by simp [htl]); exact ⟨LoOk_some.2 (c3 t htl), this.2⟩


theorem childIndex_nil (k : Bytes) (d : Nat) : childIndex [] k d = 0 := rfl

theorem childIndex_cons (s : Tup) (ss : List Tup) (k : Bytes) (d : Nat) :
    childIndex (s :: ss) k d = if tupLe s (k, d) = true then childIndex ss k d + 1 else 0 := by
  unfold childIndex
  rw [List.takeWhile_cons]
  split <;> simp_all

/-- **Routing**: the tuple `(k, d)` goes into child `childIndex seps k d` (the number of separators
    `<=` it, `Branch::child_index`); that child's bounds `[a, b)` contain it, every tuple of an earlier
    child is below it and of a later child above it, and the child can be replaced by any chain over
    `[a, b)`. -/
theorem qb_route {P : SNode → Prop} {tl : SNode → List Tup} (k : Bytes) (d : Nat) :
    ∀ {lo hi : Option Tup} {seps : List Tup} {cs : List SNode},
    ChainK (QB P tl) lo hi seps cs → InB lo hi (k, d) →
    childIndex seps k d < cs.length ∧
    ∃ a b, QB P tl a b (cs.getD (childIndex seps k d) default) ∧ InB a b (k, d) ∧
      (∀ ts ms, ChainK (QB P tl) a b ts ms →
        ChainK (QB P tl) lo hi (seps.take (childIndex seps k d) ++ ts ++ seps.drop (childIndex seps k d))
          (cs.take (childIndex seps k d) ++ ms ++ cs.drop (childIndex seps k d + 1))) ∧
      (∀ t ∈ ((cs.take (childIndex seps k d)).map tl).flatten, TupLt t (k, d)) ∧
      (∀ t ∈ ((cs.drop (childIndex seps k d + 1)).map tl).flatten, TupLt (k, d) t)
  | lo, hi, [], [n], h, hx => by
    simp only [childIndex_nil]
    exact ⟨by simp, lo, hi, h, hx, fun ts ms hm => by simpa using hm, by simp, by simp⟩
  | _, _, [], [], h, _ => by simp [ChainK] at h
  | _, _, [], _ :: _ :: _, h, _ => by simp [ChainK] at h
  | _, _, _ :: _, [], h, _ => by simp [ChainK] at h
  | lo, hi, s :: ss, n :: ns, h, hx => by
    obtain ⟨h1, h2, h3, h4⟩ := h
    rw [childIndex_cons]
    by_cases hs : tupLe s (k, d) = true
    · simp only [hs, if_true]
      obtain ⟨hlt, a, b, hq, hin, hctx, hout1, hout2⟩ :=
        qb_route k d h4 ⟨LoOk_some.2 ((tupLe_iff _ _).1 hs), hx.2⟩
      refine ⟨by simpa using hlt, a, b, by simpa using hq, hin, fun ts ms hm => ?_, fun t ht => ?_, fun t ht => ?_⟩
      · simp only [List.take_succ_cons, List.drop_succ_cons, List.cons_append]
        exact ⟨h1, h2, h3, hctx ts ms hm⟩
      · simp only [List.take_succ_cons, List.map_cons, List.flatten_cons, List.mem_append] at ht
        rcases ht with ht | ht
        · exact TupLt_of_lt_le (HiOk_some.1 (h3.2 t ht).2) hs
        · exact hout1 t ht
      · exact hout2 t (by simpa using ht)
    · have hs' : ¬ tupLe s (k, d) = true := hs
      simp only [hs', if_false]
      have hxs : TupLt (k, d) s := Classical.byContradiction fun hc => hs' ((tupLe_iff s (k, d)).2 hc)
      refine ⟨by simp, lo, some s, by simpa using h3, ⟨hx.1, HiOk_some.2 hxs⟩, fun ts ms hm => ?_, by simp, fun t ht => ?_⟩
      · simp only [List.take_zero, List.nil_append, List.drop_zero, List.drop_succ_cons]
        exact (chainK_append_iff (chainK_len hm)).2 ⟨hm, h4, h1, h2⟩
      · have := ((chainK_iff_chainOf.1 h4).2.2.2 t (by simpa using ht)).1
        exact TupLt_of_lt_notLt hxs (LoOk_some.1 this)

/-! ### The well-formed tree, without the 4 GiB clause -/

/-- `TWF` (`StrLeafCursor.lean`) without the page-size clause: the leaves are canonical pages with docs
    below `2^64`, and the separators of every branch route. -/
def TWFn : Nat → SNode → Prop
  | 0, .leaf b => (∃ ts, Valid b ts) ∧ (∀ t ∈ entries b, t.2 < W64)
  | 0, .branch _ _ => False
  | _ + 1, .leaf _ => False
  | h + 1, .branch seps cs => SS seps ∧ ChainOf (TWFn h) (toList h) seps cs

/-- The page-size clause of `TWF`: every leaf's blob is under 4 GiB (a Rust `expect` in the page writer,
    so a state that exists is one where it held). -/
def Fits : Nat → SNode → Prop
  | 0, .leaf b => b.length < 4294967296
  | 0, .branch _ _ => False
  | _ + 1, .leaf _ => False
  | h + 1, .branch _ cs => ∀ c ∈ cs, Fits h c

/-- No leaf is empty (so `Node::min` is the first tuple); only an empty tree's root leaf is. -/
def NE : Nat → SNode → Prop
  | 0, .leaf b => entries b ≠ []
  | 0, .branch _ _ => False
  | _ + 1, .leaf _ => False
  | h + 1, .branch _ cs => cs ≠ [] ∧ ∀ c ∈ cs, NE h c

/-- "`n` is `TWFn` of height `h` and its tuples lie in `[lo, hi)`". -/
def QT (h : Nat) : Option Tup → Option Tup → SNode → Prop := QB (TWFn h) (toList h)

theorem chainOf_congr {P P' : SNode → Prop} {tl : SNode → List Tup} (hP : ∀ c, P c ↔ P' c) :
    ∀ {seps : List Tup} {cs : List SNode}, ChainOf P tl seps cs ↔ ChainOf P' tl seps cs
  | [], [_] => by simp [ChainOf, hP]
  | [], [] => by simp [ChainOf]
  | [], _ :: _ :: _ => by simp [ChainOf]
  | _ :: _, [] => by simp [ChainOf]
  | _ :: _, _ :: _ => by
    simp only [ChainOf, hP]
    rw [chainOf_congr hP]

theorem chainOf_and {P Q : SNode → Prop} {tl : SNode → List Tup} :
    ∀ {seps : List Tup} {cs : List SNode},
    ChainOf (fun c => P c ∧ Q c) tl seps cs ↔ ChainOf P tl seps cs ∧ ∀ c ∈ cs, Q c
  | [], [c] => by simp [ChainOf]
  | [], [] => by simp [ChainOf]
  | [], _ :: _ :: _ => by simp [ChainOf]
  | _ :: _, [] => by simp [ChainOf]
  | _ :: _, c :: cs => by
    simp only [ChainOf]
    rw [chainOf_and]
    constructor
    · rintro ⟨⟨a, b⟩, c1, c2, d1, d2⟩
      exact ⟨⟨a, c1, c2, d1⟩, by simpa [b] using d2⟩
    · rintro ⟨⟨a, c1, c2, d1⟩, d2⟩
      exact ⟨⟨a, d2 c (by simp)⟩, c1, c2, d1, fun x hx => d2 x (by simp [hx])⟩

/-- **`TWF` is `TWFn` and every page fits.** -/
theorem TWF_iff : ∀ (h : Nat) (n : SNode), TWF h n ↔ TWFn h n ∧ Fits h n
  | 0, .leaf b => by
    simp only [TWF, TWFn, Fits]
    exact and_assoc.symm
  | 0, .branch _ _ => by simp [TWF, TWFn, Fits]
  | _ + 1, .leaf _ => by simp [TWF, TWFn, Fits]
  | h + 1, .branch seps cs => by
    simp only [TWF, TWFn, Fits]
    have := chainOf_congr (P := TWF h) (P' := fun c => TWFn h c ∧ Fits h c) (tl := toList h) (seps := seps) (cs := cs)
      (fun c => TWF_iff h c)
    rw [this, chainOf_and]
    exact and_assoc.symm

theorem TWFn_props : ∀ (h : Nat) (n : SNode), TWFn h n → SS (toList h n) ∧ ∀ t ∈ toList h n, t.2 < W64
  | 0, .leaf b, hw => by
    obtain ⟨⟨ts, hv⟩, hd⟩ := hw
    exact ⟨by simpa [toList, hv.entries] using hv.ss, by simpa [toList] using hd⟩
  | 0, .branch _ _, hw => by simp [TWFn] at hw
  | _ + 1, .leaf _, hw => by simp [TWFn] at hw
  | h + 1, .branch seps cs, hw => by
    obtain ⟨_, hc⟩ := hw
    refine ⟨chain_sorted (fun c hc => (TWFn_props h c hc).1) hc, ?_⟩
    simpa [toList] using chain_dom (fun c hc => (TWFn_props h c hc).2) hc

/-- A `TWFn` branch is a `ChainK` over the whole line. -/
theorem twfn_branch {h : Nat} {seps : List Tup} {cs : List SNode} :
    TWFn (h + 1) (.branch seps cs) ↔ ChainK (QT h) none none seps cs := by
  unfold QT
  rw [chainK_iff_chainOf]
  simp only [TWFn]
  constructor
  · rintro ⟨a, b⟩
    exact ⟨a, b, fun s _ => ⟨LtB_none s, HiOk_none s⟩, fun t _ => ⟨LoOk_none t, HiOk_none t⟩⟩
  · rintro ⟨a, b, _, _⟩
    exact ⟨a, b⟩

/-- A chain of good children in `[lo, hi)` is a good branch in `[lo, hi)`. -/
theorem qt_branch {h : Nat} {lo hi : Option Tup} {seps : List Tup} {cs : List SNode}
    (hc : ChainK (QT h) lo hi seps cs) : QT (h + 1) lo hi (.branch seps cs) := by
  have hc' := chainK_widen (Q := QT h) (Q' := QT h)
    (fun a b a' b' n hl hh hq => ⟨hq.1, fun t ht => InB_mono hl hh (hq.2 t ht)⟩)
    (LoW_none lo) (HiW_none hi) hc
  refine ⟨twfn_branch.2 hc', fun t ht => ?_⟩
  have := (chainK_iff_chainOf.1 hc).2.2.2
  simp only [toList] at ht
  exact this t ht

theorem qt_leaf {lo hi : Option Tup} {b : List Nat} :
    QT 0 lo hi (.leaf b) ↔ TWFn 0 (.leaf b) ∧ ∀ t ∈ entries b, InB lo hi t := by
  simp [QT, QB, toList]

theorem QT_mono {h : Nat} {a b a' b' : Option Tup} {n : SNode} (hl : LoW a a') (hh : HiW b b')
    (hq : QT h a b n) : QT h a' b' n := ⟨hq.1, fun t ht => InB_mono hl hh (hq.2 t ht)⟩

theorem NE_toList_ne : ∀ (h : Nat) (n : SNode), NE h n → toList h n ≠ []
  | 0, .leaf b, hn => by
    have hn' : entries b ≠ [] := hn
    simpa [toList] using hn'
  | 0, .branch _ _, hn => by simp [NE] at hn
  | _ + 1, .leaf _, hn => by simp [NE] at hn
  | h + 1, .branch seps cs, hn => by
    obtain ⟨hne, hc⟩ := hn
    obtain ⟨c0, rest, rfl⟩ := List.exists_cons_of_ne_nil hne
    have := NE_toList_ne h c0 (hc c0 (by simp))
    obtain ⟨t, ts, ht⟩ := List.exists_cons_of_ne_nil this
    simp [toList, ht]

/-- **`Node::min` is the first tuple** of a well-formed node with no empty leaf. -/
theorem nodeMin_head : ∀ (h : Nat) (n : SNode), TWFn h n → NE h n →
    ∃ t ts, toList h n = t :: ts ∧ nodeMin h n = t
  | 0, .leaf b, hw, hn => by
    obtain ⟨⟨ts, hv⟩, _⟩ := hw
    have he : entries b = ts := hv.entries
    have hne : entries b ≠ [] := hn
    rw [he] at hne
    obtain ⟨t, ts', rfl⟩ := List.exists_cons_of_ne_nil hne
    refine ⟨t, ts', by simp [toList, he], ?_⟩
    simp only [nodeMin]
    exact min_valid hv.pg
  | 0, .branch _ _, hw, _ => by simp [TWFn] at hw
  | _ + 1, .leaf _, hw, _ => by simp [TWFn] at hw
  | h + 1, .branch seps cs, hw, hn => by
    obtain ⟨hne, hc⟩ := hn
    obtain ⟨c0, rest, rfl⟩ := List.exists_cons_of_ne_nil hne
    have hw0 : TWFn h c0 := chain_mem hw.2 c0 (by simp)
    obtain ⟨t, ts, ht, hm⟩ := nodeMin_head h c0 hw0 (hc c0 (by simp))
    refine ⟨t, ts ++ (rest.map (toList h)).flatten, by simp [toList, ht], ?_⟩
    simpa [nodeMin] using hm


theorem TupLt_asymm' {a b : Tup} (h : TupLt a b) : ¬ TupLt b a := fun h' => TupLt_irrefl _ (TupLt_trans h h')

/-- **Sorted fragments are a chain**: a list of good nodes with no empty leaf, whose concatenated
    tuples are strictly sorted and lie in `[lo, hi)`, with `Node::min` of each non-first node as its
    separator, is a chain over `[lo, hi)`. This is `pack_branches`'s separator choice, and equally the
    right pages of a page split (whose separator is the page's `min`). -/
theorem frags_chain (h : Nat) : ∀ (ns : List SNode) (lo hi : Option Tup), ns ≠ [] →
    (∀ n ∈ ns, TWFn h n ∧ NE h n) → SS (ns.map (toList h)).flatten →
    (∀ t ∈ (ns.map (toList h)).flatten, InB lo hi t) →
    ChainK (QT h) lo hi (ns.tail.map (nodeMin h)) ns
  | [], _, _, hne, _, _, _ => absurd rfl hne
  | [n], lo, hi, _, hn, _, hin =>
    ⟨(hn n (by simp)).1, fun t ht => hin t (by simpa using ht)⟩
  | n :: m :: rest, lo, hi, _, hn, hss, hin => by
    obtain ⟨t1, ts1, hm1, hm2⟩ := nodeMin_head h m (hn m (by simp)).1 (hn m (by simp)).2
    obtain ⟨t0, ts0, hn0⟩ := List.exists_cons_of_ne_nil (NE_toList_ne h n (hn n (by simp)).2)
    have hfl : ((n :: m :: rest).map (toList h)).flatten =
        toList h n ++ ((t1 :: ts1) ++ (rest.map (toList h)).flatten) := by
      simp [hm1]
    rw [hfl] at hss hin
    obtain ⟨hs1, hs2, hs3⟩ := List.pairwise_append.1 hss
    have hs2' := List.pairwise_cons.1 hs2
    have hcross : ∀ a ∈ toList h n, TupLt a t1 := fun a ha => hs3 a ha t1 (by simp)
    have hin1 : InB lo hi t1 := hin t1 (by simp)
    have hin0 : InB lo hi t0 := hin t0 (by simp [hn0])
    have hLt : LtB lo t1 := fun l hl =>
      TupLt_of_le_lt ((tupLe_iff l t0).2 (hin0.1 l hl)) (hcross t0 (by simp [hn0]))
    have hlist : ((m :: rest).map (toList h)).flatten = (t1 :: ts1) ++ (rest.map (toList h)).flatten := by
      simp [hm1]
    show LtB lo (nodeMin h m) ∧ HiOk hi (nodeMin h m) ∧ QT h lo (some (nodeMin h m)) n ∧
      ChainK (QT h) (some (nodeMin h m)) hi (((m :: rest).tail).map (nodeMin h)) (m :: rest)
    rw [hm2]
    refine ⟨hLt, hin1.2, ⟨(hn n (by simp)).1, fun t ht => ⟨(hin t (by simp [ht])).1, HiOk_some.2 (hcross t ht)⟩⟩, ?_⟩
    refine frags_chain h (m :: rest) (some t1) hi (by simp) (fun x hx => hn x (List.mem_cons_of_mem _ hx))
      (by rw [hlist]; exact hs2) (fun t ht => ?_)
    rw [hlist] at ht
    refine ⟨LoOk_some.2 ?_, (hin t (by simp [ht] at ht ⊢; exact Or.inr ht)).2⟩
    rcases List.mem_append.1 ht with ht | ht
    · rcases List.mem_cons.1 ht with rfl | ht
      · exact TupLt_irrefl _
      · exact TupLt_asymm' (hs2'.1 t (List.mem_append.2 (Or.inl ht)))
    · exact TupLt_asymm' (hs2'.1 t (List.mem_append.2 (Or.inr ht)))


theorem flatten_map_append {α : Type} (f : SNode → List α) (a b : List SNode) :
    ((a ++ b).map f).flatten = (a.map f).flatten ++ (b.map f).flatten := by simp

/-- **`pack_branches`** (for any fuel at least the number of fragments): good fragments with no empty
    leaf and strictly sorted concatenated tuples become good branches one level up with no empty leaf,
    holding the same tuples in the same order; two or more fragments at least halve in number. -/
theorem packBranchesF_spec (B : Nat) (hB : 3 ≤ B) (h : Nat) :
    ∀ (fuel : Nat) (rest : List SNode), rest.length ≤ fuel →
    (∀ n ∈ rest, TWFn h n ∧ NE h n) → SS (rest.map (toList h)).flatten →
    (∀ m ∈ packBranchesF B h fuel rest, TWFn (h + 1) m ∧ NE (h + 1) m) ∧
    ((packBranchesF B h fuel rest).map (toList (h + 1))).flatten = (rest.map (toList h)).flatten ∧
    (rest = [] ↔ packBranchesF B h fuel rest = []) ∧
    (2 ≤ rest.length → 2 * (packBranchesF B h fuel rest).length ≤ rest.length)
  | 0, rest, hl, _, _ => by
    have : rest = [] := List.eq_nil_of_length_eq_zero (by omega)
    subst this
    simp [packBranchesF]
  | fuel + 1, rest, hl, hn, hss => by
    by_cases hr : rest = []
    · subst hr; simp [packBranchesF]
    · have hlen : 0 < rest.length := List.length_pos_iff.2 hr
      have hrew : packBranchesF B h (fuel + 1) rest =
          SNode.branch (((rest.take (if rest.length = B + 1 then B - 1 else min rest.length B)).drop 1).map (nodeMin h))
            (rest.take (if rest.length = B + 1 then B - 1 else min rest.length B)) ::
            packBranchesF B h fuel (rest.drop (if rest.length = B + 1 then B - 1 else min rest.length B)) := by
        simp only [packBranchesF, hr, if_false]
      rw [hrew]
      generalize htake : (if rest.length = B + 1 then B - 1 else min rest.length B) = take
      have hT1 : rest.length = B + 1 → take = B - 1 := fun hc => by rw [if_pos hc] at htake; omega
      have hT2 : rest.length ≠ B + 1 → take = min rest.length B := fun hc => by rw [if_neg hc] at htake; omega
      have hd : (rest.drop take).length = rest.length - take := by simp
      have htk1 : 1 ≤ take := by
        by_cases hc : rest.length = B + 1
        · have := hT1 hc; omega
        · have := hT2 hc; omega
      have htk2 : 2 ≤ take ∨ rest.length < 2 := by
        by_cases hc : rest.length = B + 1
        · have := hT1 hc; omega
        · have := hT2 hc; omega
      have htkle : take ≤ rest.length := by
        by_cases hc : rest.length = B + 1
        · have := hT1 hc; omega
        · have := hT2 hc; omega
      have hrem : (rest.drop take).length = 0 ∨ 2 ≤ (rest.drop take).length := by
        by_cases hc : rest.length = B + 1
        · have := hT1 hc; omega
        · have := hT2 hc; omega
      have hdrop : (rest.drop take).length ≤ fuel := by omega
      have hfl : (rest.map (toList h)).flatten =
          ((rest.take take).map (toList h)).flatten ++ ((rest.drop take).map (toList h)).flatten := by
        rw [← List.flatten_append, ← List.map_append, List.take_append_drop]
      rw [hfl] at hss
      obtain ⟨hss1, hss2, _⟩ := List.pairwise_append.1 hss
      have hn1 : ∀ n ∈ rest.take take, TWFn h n ∧ NE h n := fun n hn' => hn n (List.mem_of_mem_take hn')
      have hn2 : ∀ n ∈ rest.drop take, TWFn h n ∧ NE h n := fun n hn' => hn n (List.mem_of_mem_drop hn')
      obtain ⟨ih1, ih2, ih3, ih4⟩ := packBranchesF_spec B hB h fuel (rest.drop take) hdrop hn2 hss2
      have hne : rest.take take ≠ [] := by
        intro he
        have h1 : (rest.take take).length = take := List.length_take_of_le htkle
        rw [he] at h1
        simp only [List.length_nil] at h1
        omega
      have hch := frags_chain h (rest.take take) none none hne hn1 hss1 (fun t _ => ⟨LoOk_none t, HiOk_none t⟩)
      have hbr : TWFn (h + 1) (.branch (((rest.take take).drop 1).map (nodeMin h)) (rest.take take)) := by
        apply twfn_branch.2
        simpa [List.drop_one] using hch
      refine ⟨?_, ?_, ?_, ?_⟩
      · intro m hm
        rcases List.mem_cons.1 hm with rfl | hm
        · exact ⟨hbr, hne, fun c hc => (hn1 c hc).2⟩
        · exact ih1 m hm
      · simp only [List.map_cons, List.flatten_cons, toList]
        rw [ih2, hfl]
      · simp
        exact hr
      · intro h2
        simp only [List.length_cons]
        rcases hrem with h0 | h0
        · have h00 : rest.drop take = [] := List.eq_nil_of_length_eq_zero h0
          have : (packBranchesF B h fuel (rest.drop take)).length = 0 :=
            List.length_eq_zero_iff.2 (ih3.1 h00)
          omega
        · have := ih4 h0
          omega

theorem packBranches_spec (B : Nat) (hB : 3 ≤ B) (h : Nat) (rest : List SNode)
    (hn : ∀ n ∈ rest, TWFn h n ∧ NE h n) (hss : SS (rest.map (toList h)).flatten) :
    (∀ m ∈ packBranches B h rest, TWFn (h + 1) m ∧ NE (h + 1) m) ∧
    ((packBranches B h rest).map (toList (h + 1))).flatten = (rest.map (toList h)).flatten ∧
    (rest = [] ↔ packBranches B h rest = []) ∧
    (2 ≤ rest.length → 2 * (packBranches B h rest).length ≤ rest.length) :=
  packBranchesF_spec B hB h rest.length rest (Nat.le_refl _) hn hss

theorem buildRoot_nil (B h : Nat) : buildRoot B h [] = (.leaf StrLeaf.empty, h) := rfl
theorem buildRoot_single (B h : Nat) (n : SNode) : buildRoot B h [n] = (n, h) := rfl

/-- **`build_root`** (for any fuel at least the number of fragments). -/
theorem buildRootF_spec (B : Nat) (hB : 3 ≤ B) :
    ∀ (fuel h : Nat) (frags : List SNode), frags.length ≤ fuel → frags ≠ [] →
    (∀ n ∈ frags, TWFn h n ∧ NE h n) → SS (frags.map (toList h)).flatten →
    TWFn (buildRootF B fuel h frags).2 (buildRootF B fuel h frags).1 ∧
    NE (buildRootF B fuel h frags).2 (buildRootF B fuel h frags).1 ∧
    toList (buildRootF B fuel h frags).2 (buildRootF B fuel h frags).1 = (frags.map (toList h)).flatten ∧
    h ≤ (buildRootF B fuel h frags).2
  | _, h, [], _, hne, _, _ => absurd rfl hne
  | _, h, [n], _, _, hn, _ => by
    simp only [buildRootF]
    exact ⟨(hn n (by simp)).1, (hn n (by simp)).2, by simp, (Nat.le_refl _)⟩
  | 0, h, n :: m :: rest, hl, _, _, _ => by simp at hl
  | fuel + 1, h, n :: m :: rest, hl, _, hn, hss => by
    obtain ⟨p1, p2, p3, p4⟩ := packBranches_spec B hB h (n :: m :: rest) hn hss
    have hne : packBranches B h (n :: m :: rest) ≠ [] := fun he => by
      have := p3.2 he; simp at this
    have hlen : (packBranches B h (n :: m :: rest)).length ≤ fuel := by
      have := p4 (by simp)
      simp only [List.length_cons] at this hl
      omega
    have := buildRootF_spec B hB fuel (h + 1) (packBranches B h (n :: m :: rest)) hlen hne p1 (by rw [p2]; exact hss)
    simp only [buildRootF]
    obtain ⟨a, b, c, d⟩ := this
    exact ⟨a, b, by rw [c, p2], by omega⟩

/-- **`build_root`**: a non-empty list of good fragments with no empty leaf and strictly sorted
    concatenated tuples becomes one good node, no empty leaf, with the same tuples in order, at a height
    at least the fragments'. -/
theorem buildRoot_spec (B : Nat) (hB : 3 ≤ B) (h : Nat) (frags : List SNode) (hne : frags ≠ [])
    (hn : ∀ n ∈ frags, TWFn h n ∧ NE h n) (hss : SS (frags.map (toList h)).flatten) :
    TWFn (buildRoot B h frags).2 (buildRoot B h frags).1 ∧ NE (buildRoot B h frags).2 (buildRoot B h frags).1 ∧
    toList (buildRoot B h frags).2 (buildRoot B h frags).1 = (frags.map (toList h)).flatten ∧
    h ≤ (buildRoot B h frags).2 :=
  buildRootF_spec B hB frags.length h frags (Nat.le_refl _) hne hn hss


/-! ## Insert: `Node::insert_one` -/

theorem insAt_take_drop {α} (l : List α) (i : Nat) (x : α) (h : i ≤ l.length) :
    (insAt l i x).take (i + 1) = l.take i ++ [x] ∧ (insAt l i x).drop (i + 1) = l.drop i := by
  have hl : (l.take i).length = i := by simp; omega
  unfold insAt
  constructor
  · rw [List.take_append, hl]; simp [List.take_of_length_le (show (l.take i).length ≤ i + 1 by omega)]
  · rw [List.drop_append]; simp [hl]

theorem insRights_eq : ∀ (rs : List (Tup × SNode)) (seps : List Tup) (cs : List SNode) (i : Nat),
    i ≤ seps.length → i + 1 ≤ cs.length →
    insRights seps cs i rs =
      (seps.take i ++ rs.map Prod.fst ++ seps.drop i, cs.take (i + 1) ++ rs.map Prod.snd ++ cs.drop (i + 1))
  | [], seps, cs, i, _, _ => by simp [insRights]
  | (s, r) :: rs, seps, cs, i, h1, h2 => by
    have l1 : (insAt seps i s).length = seps.length + 1 := by simp [insAt]; omega
    have l2 : (insAt cs (i + 1) r).length = cs.length + 1 := by simp [insAt]; omega
    rw [insRights, insRights_eq rs _ _ (i + 1) (by omega) (by omega)]
    obtain ⟨a1, a2⟩ := insAt_take_drop seps i s h1
    obtain ⟨b1, b2⟩ := insAt_take_drop cs (i + 1) r h2
    rw [a1, a2, b1, b2]
    simp [List.take_succ_cons]

theorem setAt_take_drop {α} (l : List α) (i : Nat) (x : α) (h : i < l.length) :
    (setAt l i x).take (i + 1) = l.take i ++ [x] ∧ (setAt l i x).drop (i + 1) = l.drop (i + 1) ∧
    (setAt l i x).length = l.length := by
  have hl : (l.take i).length = i := by simp; omega
  unfold setAt
  refine ⟨?_, ?_, ?_⟩
  · rw [List.take_append, hl]; simp [List.take_of_length_le (show (l.take i).length ≤ i + 1 by omega)]
  · rw [List.drop_append]; simp [hl]
  · simp; omega

theorem mem_splice {α : Type} (f : SNode → List α) (l1 ms l2 : List SNode) (t : α) :
    t ∈ ((l1 ++ ms ++ l2).map f).flatten ↔
      t ∈ (l1.map f).flatten ∨ t ∈ (ms.map f).flatten ∨ t ∈ (l2.map f).flatten := by
  simp [or_assoc]

theorem getD_eq_get {α} [Inhabited α] (l : List α) (i : Nat) (hi : i < l.length) : l.getD i default = l[i] := by
  simp [List.getD_eq_getElem?_getD, List.getElem?_eq_getElem hi]

theorem getD_mem {α} [Inhabited α] (l : List α) (i : Nat) (hi : i < l.length) : l.getD i default ∈ l := by
  rw [getD_eq_get l i hi]; exact List.getElem_mem hi

theorem cs_splice (cs : List SNode) (i : Nat) (hi : i < cs.length) :
    cs.take i ++ [cs.getD i default] ++ cs.drop (i + 1) = cs := by
  rw [getD_eq_get cs i hi]
  have := List.take_append_drop i cs
  rw [List.drop_eq_getElem_cons hi] at this
  simpa using this

/-- `Node::insert_one`'s outcome. -/
def InsPost (h : Nat) (lo hi : Option Tup) (n : SNode) (x : Tup) :
    SNode × Bool × Option (List (Tup × SNode)) → Prop
  | (n', ins, none) => QT h lo hi n' ∧ NE h n' ∧ (∀ t, t ∈ toList h n' ↔ t ∈ toList h n ∨ t = x) ∧
      (ins = true ↔ x ∉ toList h n)
  | (n', ins, some rs) => ChainK (QT h) lo hi (rs.map Prod.fst) (n' :: rs.map Prod.snd) ∧
      (∀ m ∈ n' :: rs.map Prod.snd, NE h m) ∧
      (∀ t, t ∈ ((n' :: rs.map Prod.snd).map (toList h)).flatten ↔ t ∈ toList h n ∨ t = x) ∧
      ins = true ∧ x ∉ toList h n

theorem insertP_split_ne {b : List Nat} {k : Bytes} {d : Nat} {l : List Nat} {rs : List (Tup × List Nat)}
    (h : insertP b k d = some (.split l rs)) : rs ≠ [] := by
  unfold insertP at h
  split at h
  · simp at h
  · simp at h
  · rename_i left rest _
    simp only at h
    by_cases hr : rest.map (fun p => (minT p, p)) = []
    · simp [hr] at h
    · simp only [hr, ↓reduceIte, Option.some.injEq, PageInsert.split.injEq] at h
      obtain ⟨_, rfl⟩ := h
      exact hr


theorem toList_leaf (h : Nat) (b : List Nat) : toList h (.leaf b) = entries b := by cases h <;> rfl

theorem flatMap_entries_eq (ps : List (List Nat)) :
    (ps.map (fun b => toList 0 (SNode.leaf b))).flatten = ps.flatMap entries := by
  simp [toList_leaf, List.flatMap_def]

/-- The leaf case of `Node::insert_one`. -/
theorem insertOne_leaf (B : Nat) (b : List Nat) (lo hi : Option Tup) (k : Bytes) (d : Nat)
    (hq : QT 0 lo hi (.leaf b)) (hd : d < W64) (hx : InB lo hi (k, d)) :
    InsPost 0 lo hi (.leaf b) (k, d) (insertOne B 0 (.leaf b) k d) := by
  obtain ⟨hq1, hq2⟩ := hq
  obtain ⟨⟨ts, hv⟩, hdocs⟩ := hq1
  have he : entries b = ts := hv.entries
  have hq2' : ∀ t ∈ ts, InB lo hi t := fun t ht => hq2 t (by simp [toList_leaf, he, ht])
  have hdocs' : ∀ t ∈ ts, t.2 < W64 := fun t ht => hdocs t (by simp [he, ht])
  obtain ⟨hnone, hfit, hsplit⟩ := insert_valid hv k d
  simp only [insertOne]
  cases hp : insertP b k d with
  | none =>
    have hmem : (k, d) ∈ ts := hnone.1 hp
    simp only [InsPost]
    refine ⟨⟨⟨⟨ts, hv⟩, hdocs⟩, hq2⟩, ?_, ?_, ?_⟩
    · show entries b ≠ []
      rw [he]; exact List.ne_nil_of_mem hmem
    · intro t; simp only [toList_leaf, he]
      constructor
      · exact Or.inl
      · rintro (h | rfl)
        · exact h
        · exact hmem
    · simp [toList_leaf, he, hmem]
  | some r =>
    have hnin : (k, d) ∉ ts := fun hmem => by have := hnone.2 hmem; rw [hp] at this; simp at this
    cases r with
    | fit p =>
      obtain ⟨R, ⟨hRss, hRm⟩, hpR, t, hgv, hne, _⟩ := hfit p hp
      have hm : ∀ u, u ∈ R ↔ u ∈ ts ∨ u = (k, d) := fun u => by simpa using hRm u
      have ht : t = R := by rw [← hgv.entries, hpR]
      subst ht
      have hpe : entries p = t := hgv.entries
      simp only [InsPost]
      refine ⟨?_, ?_, ?_, ?_⟩
      · refine qt_leaf.2 ⟨⟨⟨t, hgv⟩, fun u hu => ?_⟩, fun u hu => ?_⟩
        · rw [hpe, hm] at hu
          rcases hu with hu | rfl
          · exact hdocs' u hu
          · exact hd
        · rw [hpe, hm] at hu
          rcases hu with hu | rfl
          · exact hq2' u hu
          · exact hx
      · show entries p ≠ []
        rw [hpe]; exact hne
      · intro u; simp only [toList_leaf, he, hpe, hm]
      · simp [toList_leaf, he, hnin]
    | split left rights =>
      obtain ⟨R, ⟨hRss, hRm⟩, hpR, hgood, hmin⟩ := hsplit left rights hp
      have hm : ∀ u, u ∈ R ↔ u ∈ ts ∨ u = (k, d) := fun u => by simpa using hRm u
      have hR : ∀ u ∈ R, u.2 < W64 ∧ InB lo hi u := fun u hu => by
        rcases (hm u).1 hu with hu | rfl
        · exact ⟨hdocs' u hu, hq2' u hu⟩
        · exact ⟨hd, hx⟩
      simp only [InsPost]
      have hmapsnd : (rights.map (fun r => (r.1, SNode.leaf r.2))).map Prod.snd =
          rights.map (fun r => SNode.leaf r.2) := by simp [List.map_map, Function.comp_def]
      have hmapfst : (rights.map (fun r => (r.1, SNode.leaf r.2))).map Prod.fst = rights.map Prod.fst := by
        simp [List.map_map, Function.comp_def]
      rw [hmapsnd, hmapfst]
      have hent : ∀ b' ∈ left :: rights.map Prod.snd, ∀ u ∈ entries b', u ∈ R := fun b' hb' u hu =>
        hpR ▸ List.mem_flatMap.2 ⟨b', hb', hu⟩
      have pg : ∀ b', b' ∈ left :: rights.map Prod.snd → TWFn 0 (.leaf b') ∧ NE 0 (.leaf b') := by
        intro b' hb'
        obtain ⟨t, hgv, hne, _⟩ := hgood b' hb'
        have hpe : entries b' = t := hgv.entries
        refine ⟨⟨⟨t, hgv⟩, fun u hu => (hR u (hent b' hb' u hu)).1⟩, ?_⟩
        show entries b' ≠ []
        rw [hpe]; exact hne
      have hns : SNode.leaf left :: rights.map (fun r => SNode.leaf r.2) =
          (left :: rights.map Prod.snd).map SNode.leaf := by simp [List.map_map, Function.comp_def]
      have hfl : ((SNode.leaf left :: rights.map (fun r => SNode.leaf r.2)).map (toList 0)).flatten = R := by
        rw [hns, List.map_map]
        have := flatMap_entries_eq (left :: rights.map Prod.snd)
        simp only [Function.comp_def]
        rw [this, hpR]
      have hgd : ∀ n ∈ SNode.leaf left :: rights.map (fun r => SNode.leaf r.2), TWFn 0 n ∧ NE 0 n := by
        intro n hn
        rw [hns] at hn
        obtain ⟨b', hb', rfl⟩ := List.mem_map.1 hn
        exact pg b' hb'
      have hch := frags_chain 0 (SNode.leaf left :: rights.map (fun r => SNode.leaf r.2)) lo hi (by simp) hgd
        (by rw [hfl]; exact hRss) (by rw [hfl]; exact fun u hu => (hR u hu).2)
      have hsep : (SNode.leaf left :: rights.map (fun r => SNode.leaf r.2)).tail.map (nodeMin 0) =
          rights.map Prod.fst := by
        simp only [List.tail_cons, List.map_map]
        apply List.map_congr_left
        intro r hr
        simp [nodeMin, hmin r hr]
      rw [hsep] at hch
      refine ⟨hch, fun m hm => (hgd m hm).2, fun u => ?_, trivial, by simp [toList_leaf, he, hnin]⟩
      · rw [hfl, hm]; simp [toList_leaf, he]

theorem toList_branch (h : Nat) (seps : List Tup) (cs : List SNode) :
    toList (h + 1) (.branch seps cs) = (cs.map (toList h)).flatten := rfl

/-- **`Node::insert_one` preserves well-formedness**, and says what it hands up. -/
theorem insertOne_spec (B : Nat) (hB : 4 ≤ B) : ∀ (h : Nat) (n : SNode) (lo hi : Option Tup) (k : Bytes) (d : Nat),
    QT h lo hi n → (h = 0 ∨ NE h n) → d < W64 → InB lo hi (k, d) →
    InsPost h lo hi n (k, d) (insertOne B h n k d)
  | 0, .leaf b, lo, hi, k, d, hq, _, hd, hx => insertOne_leaf B b lo hi k d hq hd hx
  | 0, .branch _ _, _, _, _, _, hq, _, _, _ => absurd hq.1 (by simp [TWFn])
  | h + 1, .leaf _, _, _, _, _, hq, _, _, _ => absurd hq.1 (by simp [TWFn])
  | h + 1, .branch seps cs, lo, hi, k, d, hq, hne, hd, hx => by
    have hne' : NE (h + 1) (.branch seps cs) := hne.resolve_left (by omega)
    obtain ⟨hcs_ne, hcs_NE⟩ := hne'
    have hC : ChainK (QT h) none none seps cs := twfn_branch.1 hq.1
    obtain ⟨hilt, a, b, hqc, hinb, hctx, hout1, hout2⟩ :=
      qb_route (P := TWFn h) (tl := toList h) k d hC ⟨LoOk_none _, HiOk_none _⟩
    obtain ⟨i, hi_def⟩ : ∃ i, i = childIndex seps k d := ⟨_, rfl⟩
    rw [← hi_def] at hilt hqc hctx hout1 hout2
    have hcmem : cs.getD i default ∈ cs := getD_mem cs i hilt
    have IH := insertOne_spec B hB h (cs.getD i default) a b k d hqc (Or.inr (hcs_NE _ hcmem)) hd hinb
    have hold : ∀ t, t ∈ toList (h + 1) (.branch seps cs) ↔ t ∈ ((cs.take i).map (toList h)).flatten ∨
        t ∈ toList h (cs.getD i default) ∨ t ∈ ((cs.drop (i + 1)).map (toList h)).flatten := by
      intro t
      have := mem_splice (toList h) (cs.take i) [cs.getD i default] (cs.drop (i + 1)) t
      rw [cs_splice cs i hilt] at this
      simpa [toList_branch] using this
    have hxA : (k, d) ∉ ((cs.take i).map (toList h)).flatten := fun hm => TupLt_irrefl _ (hout1 _ hm)
    have hxD : (k, d) ∉ ((cs.drop (i + 1)).map (toList h)).flatten := fun hm => TupLt_irrefl _ (hout2 _ hm)
    have hxN : (k, d) ∈ toList (h + 1) (.branch seps cs) ↔ (k, d) ∈ toList h (cs.getD i default) := by
      rw [hold]
      constructor
      · rintro (hm | hm | hm)
        · exact absurd hm hxA
        · exact hm
        · exact absurd hm hxD
      · exact fun hm => Or.inr (Or.inl hm)
    have hNEtake : ∀ m ∈ cs.take i, NE h m := fun m hm => hcs_NE m (List.mem_of_mem_take hm)
    have hNEdrop : ∀ m ∈ cs.drop (i + 1), NE h m := fun m hm => hcs_NE m (List.mem_of_mem_drop hm)
    have hlenS : seps.length + 1 = cs.length := (chainK_len hC).symm
    rcases hres : insertOne B h (cs.getD i default) k d with ⟨c', ins, sp⟩
    rw [hres] at IH
    rw [insertOne]
    simp only [← hi_def, hres]
    cases sp with
    | none =>
      obtain ⟨hq', hne', hmem, hins⟩ := IH
      have hC' := hctx [] [c'] hq'
      have hsetAt : setAt cs i c' = cs.take i ++ [c'] ++ cs.drop (i + 1) := by simp [setAt]
      have hseps : seps.take i ++ [] ++ seps.drop i = seps := by simp
      rw [hseps, ← hsetAt] at hC'
      have hmemN : ∀ t, t ∈ toList (h + 1) (.branch seps (setAt cs i c')) ↔
          t ∈ ((cs.take i).map (toList h)).flatten ∨ t ∈ toList h c' ∨
            t ∈ ((cs.drop (i + 1)).map (toList h)).flatten := by
        intro t
        have := mem_splice (toList h) (cs.take i) [c'] (cs.drop (i + 1)) t
        rw [← hsetAt] at this
        simpa [toList_branch] using this
      simp only [InsPost]
      refine ⟨⟨twfn_branch.2 hC', fun t ht => ?_⟩, ⟨?_, ?_⟩, fun t => ?_, ?_⟩
      · rw [hmemN] at ht
        rcases ht with ht | ht | ht
        · exact hq.2 t ((hold t).2 (Or.inl ht))
        · rcases (hmem t).1 ht with ht | rfl
          · exact hq.2 t ((hold t).2 (Or.inr (Or.inl ht)))
          · exact hx
        · exact hq.2 t ((hold t).2 (Or.inr (Or.inr ht)))
      · rw [hsetAt]; simp
      · intro m hm
        rw [hsetAt] at hm
        simp only [List.mem_append, List.mem_singleton] at hm
        rcases hm with (hm | rfl) | hm
        · exact hNEtake m hm
        · exact hne'
        · exact hNEdrop m hm
      · rw [hmemN, hold]
        constructor
        · rintro (ht | ht | ht)
          · exact Or.inl (Or.inl ht)
          · rcases (hmem t).1 ht with ht | rfl
            · exact Or.inl (Or.inr (Or.inl ht))
            · exact Or.inr rfl
          · exact Or.inl (Or.inr (Or.inr ht))
        · rintro ((ht | ht | ht) | ht)
          · exact Or.inl ht
          · exact Or.inr (Or.inl ((hmem t).2 (Or.inl ht)))
          · exact Or.inr (Or.inr ht)
          · rw [ht]; exact Or.inr (Or.inl ((hmem _).2 (Or.inr rfl)))
      · rw [hxN]; exact hins
    | some rs =>
      obtain ⟨hch, hnes, hmem, hins, hnot⟩ := IH
      have hC' := hctx (rs.map Prod.fst) (c' :: rs.map Prod.snd) hch
      obtain ⟨st1, st2, st3⟩ := setAt_take_drop cs i c' hilt
      have hr := insRights_eq rs seps (setAt cs i c') i (by omega) (by omega)
      rw [st1, st2] at hr
      obtain ⟨r1, hr1⟩ : ∃ r1, r1 = seps.take i ++ rs.map Prod.fst ++ seps.drop i := ⟨_, rfl⟩
      obtain ⟨r2, hr2⟩ : ∃ r2, r2 = cs.take i ++ (c' :: rs.map Prod.snd) ++ cs.drop (i + 1) := ⟨_, rfl⟩
      rw [← hr1, ← hr2] at hC'
      have hr' : insRights seps (setAt cs i c') i rs = (r1, r2) := by
        rw [hr, hr1, hr2]; simp
      simp only [hr']
      have hNEr2 : ∀ m ∈ r2, NE h m := by
        intro m hm
        rw [hr2] at hm
        simp only [List.mem_append, List.mem_cons] at hm
        rcases hm with (hm | rfl | hm) | hm
        · exact hNEtake m hm
        · exact hnes _ (by simp)
        · exact hnes _ (by simp [hm])
        · exact hNEdrop m hm
      have hr2mem : ∀ t, t ∈ (r2.map (toList h)).flatten ↔ t ∈ ((cs.take i).map (toList h)).flatten ∨
          t ∈ ((c' :: rs.map Prod.snd).map (toList h)).flatten ∨ t ∈ ((cs.drop (i + 1)).map (toList h)).flatten := by
        intro t; rw [hr2]; exact mem_splice (toList h) _ _ _ t
      have hallmem : ∀ t, t ∈ (r2.map (toList h)).flatten ↔ t ∈ toList (h + 1) (.branch seps cs) ∨ t = (k, d) := by
        intro t
        rw [hr2mem, hold]
        constructor
        · rintro (ht | ht | ht)
          · exact Or.inl (Or.inl ht)
          · rcases (hmem t).1 ht with ht | ht
            · exact Or.inl (Or.inr (Or.inl ht))
            · exact Or.inr ht
          · exact Or.inl (Or.inr (Or.inr ht))
        · rintro ((ht | ht | ht) | ht)
          · exact Or.inl ht
          · exact Or.inr (Or.inl ((hmem t).2 (Or.inl ht)))
          · exact Or.inr (Or.inr ht)
          · rw [ht]; exact Or.inr (Or.inl ((hmem _).2 (Or.inr rfl)))
      have hallin : ∀ t ∈ (r2.map (toList h)).flatten, InB lo hi t := by
        intro t ht
        rcases (hallmem t).1 ht with ht | ht
        · exact hq.2 t ht
        · rw [ht]; exact hx
      have xnotin : (k, d) ∉ toList (h + 1) (.branch seps cs) := fun hm => hnot (hxN.1 hm)
      have hinsN : ins = true ↔ (k, d) ∉ toList (h + 1) (.branch seps cs) := ⟨fun _ => xnotin, fun _ => hins⟩
      have hlen2 : r2.length = r1.length + 1 := chainK_len hC'
      by_cases hle : r2.length ≤ B
      · simp only [hle, if_true, InsPost]
        refine ⟨⟨twfn_branch.2 hC', fun t ht => hallin t ht⟩, ⟨?_, ?_⟩, fun t => ?_, hinsN⟩
        · intro he; rw [he] at hlen2; simp at hlen2
        · exact hNEr2
        · exact hallmem t
      · have hgt : B < r2.length := by omega
        simp only [hle, if_false, InsPost]
        obtain ⟨L, R, hLt, hHi⟩ := chainK_split hC' (r2.length / 2) (by omega) (by omega)
        obtain ⟨p, hp⟩ : ∃ p, p = (r1.take (r2.length / 2)).getLast?.getD default := ⟨_, rfl⟩
        rw [← hp] at L R hLt hHi ⊢
        have tkd : ∀ t, t ∈ (r2.map (toList h)).flatten ↔
            t ∈ (((r2.take (r2.length / 2))).map (toList h)).flatten ∨
              t ∈ (((r2.drop (r2.length / 2))).map (toList h)).flatten := by
          intro t
          have := mem_splice (toList h) (r2.take (r2.length / 2)) [] (r2.drop (r2.length / 2)) t
          rw [List.append_nil, List.take_append_drop] at this
          simpa using this
        have hQ : ∀ {a b a' b' : Option Tup} {n : SNode}, LoW a a' → HiW b b' → QT h a b n → QT h a' b' n :=
          fun hl hh hq => QT_mono hl hh hq
        have hqL : QT (h + 1) lo (some p) (.branch (r1.take (r2.length / 2)).dropLast (r2.take (r2.length / 2))) := by
          refine ⟨twfn_branch.2 (chainK_widen (Q := QT h) (Q' := QT h) (fun a b a' b' n hl hh hq => QT_mono hl hh hq) (LoW_refl none)
            (HiW_none _) L), fun t ht => ⟨(hallin t ((tkd t).2 (Or.inl ht))).1, ?_⟩⟩
          exact ((chainK_iff_chainOf.1 L).2.2.2 t ht).2
        have hqR : QT (h + 1) (some p) hi (.branch (r1.drop (r2.length / 2)) (r2.drop (r2.length / 2))) := by
          refine ⟨twfn_branch.2 (chainK_widen (Q := QT h) (Q' := QT h) (fun a b a' b' n hl hh hq => QT_mono hl hh hq) (LoW_none _)
            (HiW_refl none) R), fun t ht => ⟨?_, (hallin t ((tkd t).2 (Or.inr ht))).2⟩⟩
          exact ((chainK_iff_chainOf.1 R).2.2.2 t ht).1
        have hNEL : NE (h + 1) (.branch (r1.take (r2.length / 2)).dropLast (r2.take (r2.length / 2))) := by
          refine ⟨?_, fun m hm => hNEr2 m (List.mem_of_mem_take hm)⟩
          intro he
          have hl : (r2.take (r2.length / 2)).length = r2.length / 2 := List.length_take_of_le (by omega)
          rw [he] at hl; simp only [List.length_nil] at hl; omega
        have hNER : NE (h + 1) (.branch (r1.drop (r2.length / 2)) (r2.drop (r2.length / 2))) := by
          refine ⟨?_, fun m hm => hNEr2 m (List.mem_of_mem_drop hm)⟩
          intro he
          have hl : (r2.drop (r2.length / 2)).length = r2.length - r2.length / 2 := by simp
          rw [he] at hl; simp only [List.length_nil] at hl; omega
        obtain ⟨t0, ht0⟩ := List.exists_mem_of_ne_nil _ (NE_toList_ne (h + 1) _ hNEL)
        obtain ⟨t1, ht1⟩ := List.exists_mem_of_ne_nil _ (NE_toList_ne (h + 1) _ hNER)
        have h0 := hqL.2 t0 ht0
        have h1 := hqR.2 t1 ht1
        refine ⟨⟨fun l hl => ?_, fun u hu => ?_, hqL, hqR⟩, ?_, fun t => ?_, hins, xnotin⟩
        · exact TupLt_of_le_lt ((tupLe_iff l t0).2 (h0.1 l hl)) (HiOk_some.1 h0.2)
        · exact TupLt_of_le_lt ((tupLe_iff p t1).2 (LoOk_some.1 h1.1)) (h1.2 u hu)
        · intro m hm
          simp only [List.map_cons, List.map_nil, List.mem_cons, List.mem_singleton, List.not_mem_nil, or_false] at hm
          rcases hm with rfl | rfl
          · exact hNEL
          · exact hNER
        · simp only [List.map_cons, List.map_nil, List.flatten_cons, List.flatten_nil, List.append_nil,
            List.mem_append, toList_branch]
          constructor
          · intro h; rcases h with h | h
            · exact (hallmem t).1 ((tkd t).2 (Or.inl h))
            · exact (hallmem t).1 ((tkd t).2 (Or.inr h))
          · intro h; rcases (tkd t).1 ((hallmem t).2 h) with h | h
            · exact Or.inl h
            · exact Or.inr h


/-! ## Sortedness checks, the invariant, `from_sorted`, `insert` -/

theorem tupLtB_iff (a b : Tup) : tupLtB a b = true ↔ TupLt a b := by
  unfold tupLtB
  rw [Bool.not_eq_true']
  constructor
  · intro h
    exact Classical.byContradiction fun hc => by
      have := (tupLe_iff b a).2 hc
      rw [this] at h; simp at h
  · intro h
    cases hb : tupLe b a with
    | false => rfl
    | true => exact absurd h ((tupLe_iff b a).1 hb)

theorem adjLt_iff : ∀ l : List Tup, adjLt l = true ↔ SS l
  | [] => by simp [adjLt, SS]
  | [a] => by simp [adjLt, SS]
  | a :: b :: t => by
    have ih := adjLt_iff (b :: t)
    simp only [adjLt, Bool.and_eq_true, tupLtB_iff, ih, SS]
    constructor
    · rintro ⟨hab, hl⟩
      refine List.Pairwise.cons (fun x hx => ?_) hl
      rcases List.mem_cons.1 hx with rfl | hx
      · exact hab
      · exact TupLt_trans hab ((List.pairwise_cons.1 hl).1 x hx)
    · intro h
      have := List.pairwise_cons.1 h
      exact ⟨this.1 b (by simp), this.2⟩

theorem TupLe_iff (a b : Tup) : TupLe a b ↔ tupLe a b = true := by
  rw [tupLe_iff]
  unfold TupLe
  constructor
  · rintro (rfl | h)
    · exact TupLt_irrefl _
    · exact TupLt_asymm' h
  · intro h
    by_cases he : a = b
    · exact Or.inl he
    · rcases TupLt_total he with h' | h'
      · exact Or.inr h'
      · exact absurd h' h

theorem TupLe_trans {a b c : Tup} (h1 : TupLe a b) (h2 : TupLe b c) : TupLe a c := by
  rcases h1 with rfl | h1
  · exact h2
  · rcases h2 with rfl | h2
    · exact Or.inr h1
    · exact Or.inr (TupLt_trans h1 h2)

theorem adjLe_iff : ∀ l : List Tup, adjLe l = true ↔ SB l
  | [] => by simp [adjLe, SB]
  | [a] => by simp [adjLe, SB]
  | a :: b :: t => by
    have ih := adjLe_iff (b :: t)
    simp only [adjLe, Bool.and_eq_true, ← TupLe_iff, ih, SB]
    constructor
    · rintro ⟨hab, hl⟩
      refine List.Pairwise.cons (fun x hx => ?_) hl
      rcases List.mem_cons.1 hx with rfl | hx
      · exact hab
      · exact TupLe_trans hab ((List.pairwise_cons.1 hl).1 x hx)
    · intro h
      have := List.pairwise_cons.1 h
      exact ⟨this.1 b (by simp), this.2⟩


/-! ## The tree-level invariant -/

/-- A string tree is **well-formed**: `TWFn` (everything but the page-size clause) and, unless it is a
    single root leaf (which may be empty), no leaf is empty. -/
def TInv (t : PageTree) : Prop := TWFn t.h t.root ∧ (t.h = 0 ∨ NE t.h t.root)

/-- `TInv` with the page-size clause: `TWF` of `StrLeafCursor.lean` and no empty leaf. -/
def TInvF (t : PageTree) : Prop := TWF t.h t.root ∧ (t.h = 0 ∨ NE t.h t.root)

theorem TInvF_iff (t : PageTree) : TInvF t ↔ TInv t ∧ Fits t.h t.root := by
  unfold TInvF TInv
  rw [TWF_iff]
  constructor
  · rintro ⟨⟨a, b⟩, c⟩; exact ⟨⟨a, c⟩, b⟩
  · rintro ⟨⟨a, c⟩, b⟩; exact ⟨⟨a, b⟩, c⟩

theorem TInv_qt {t : PageTree} (ht : TInv t) : QT t.h none none t.root :=
  ⟨ht.1, fun _ _ => ⟨LoOk_none _, HiOk_none _⟩⟩

theorem empty_inv : TInv PageTree.empty :=
  ⟨⟨⟨[], by simpa [StrLeaf.empty_eq] using empty_valid⟩, by simp [StrLeaf.empty_eq, entries_nil]⟩, Or.inl rfl⟩

/-- The empty tree is `TWF` (and fits). -/
theorem empty_twf : TWF PageTree.empty.h PageTree.empty.root ∧ Fits PageTree.empty.h PageTree.empty.root := by
  have h0 : TWF 0 (.leaf StrLeaf.empty) := by
    rw [StrLeaf.empty_eq]; exact TWF_empty_leaf
  exact ⟨h0, ((TWF_iff _ _).1 h0).2⟩

/-- **`PageTree::default` / `new`**: the empty tree is well-formed and holds nothing. -/
theorem empty_spec : TInv PageTree.empty ∧ toList PageTree.empty.h PageTree.empty.root = [] :=
  ⟨empty_inv, by simp [PageTree.empty, toList_leaf, StrLeaf.empty_eq, entries_nil]⟩

/-! ## `PageTree::from_sorted` -/

theorem fromSorted_spec (B : Nat) (hB : 4 ≤ B) (pairs : List Tup) (hss : SS pairs)
    (hd : ∀ t ∈ pairs, t.2 < W64) :
    ∃ t, PageTree.fromSorted B pairs = some t ∧ TInv t ∧ toList t.h t.root = pairs := by
  unfold PageTree.fromSorted
  have hadj : adjLt pairs = true := (adjLt_iff pairs).2 hss
  simp only [hadj, Bool.false_eq_true, ite_false]
  by_cases hp : pairs = []
  · subst hp
    simp only [ite_true]
    exact ⟨_, rfl, empty_inv, empty_spec.2⟩
  · simp only [hp, ite_false]
    obtain ⟨hfl, hgood⟩ := build_valid hss
    have hne : (build pairs).map SNode.leaf ≠ [] := by
      intro he
      have : build pairs = [] := List.map_eq_nil_iff.1 he
      rw [this] at hfl; simp at hfl; exact hp hfl
    have hn : ∀ n ∈ (build pairs).map SNode.leaf, TWFn 0 n ∧ NE 0 n := by
      intro n hn
      obtain ⟨b', hb', rfl⟩ := List.mem_map.1 hn
      obtain ⟨t, hgv, hne', _⟩ := hgood b' hb'
      have hpe : entries b' = t := hgv.entries
      have hsub : ∀ u ∈ entries b', u ∈ pairs := fun u hu => hfl ▸ List.mem_flatMap.2 ⟨b', hb', hu⟩
      refine ⟨⟨⟨t, hgv⟩, fun u hu => hd u (hsub u hu)⟩, ?_⟩
      show entries b' ≠ []
      rw [hpe]; exact hne'
    have hfl' : (((build pairs).map SNode.leaf).map (toList 0)).flatten = pairs := by
      rw [List.map_map]
      have := flatMap_entries_eq (build pairs)
      simp only [Function.comp_def]
      rw [this, hfl]
    obtain ⟨a, b, c, _⟩ := buildRoot_spec B (by omega) 0 _ hne hn (by rw [hfl']; exact hss)
    refine ⟨_, rfl, ⟨a, Or.inr b⟩, ?_⟩
    rw [c, hfl']

/-! ## `PageTree::insert` -/

theorem insert_spec (B : Nat) (hB : 4 ≤ B) (t : PageTree) (k : Bytes) (d : Nat) (hd : d < W64) (ht : TInv t) :
    TInv (t.insert B k d).2 ∧ ((t.insert B k d).1 = true ↔ (k, d) ∉ toList t.h t.root) ∧
    ∀ x, x ∈ toList (t.insert B k d).2.h (t.insert B k d).2.root ↔ x ∈ toList t.h t.root ∨ x = (k, d) := by
  have hspec := insertOne_spec B hB t.h t.root none none k d (TInv_qt ht) ht.2 hd ⟨LoOk_none _, HiOk_none _⟩
  unfold PageTree.insert
  rcases hres : insertOne B t.h t.root k d with ⟨n', ins, sp⟩
  rw [hres] at hspec
  cases sp with
  | none =>
    obtain ⟨hq', hne', hmem, hins⟩ := hspec
    exact ⟨⟨hq'.1, Or.inr hne'⟩, hins, hmem⟩
  | some rs =>
    obtain ⟨hch, hnes, hmem, hins, hnot⟩ := hspec
    have hgood : ∀ n ∈ n' :: rs.map Prod.snd, TWFn t.h n ∧ NE t.h n := fun n hn =>
      ⟨chainK_mem (P := TWFn t.h) (fun a b n hq => hq.1) hch n hn, hnes n hn⟩
    simp only
    by_cases hle : (n' :: rs.map Prod.snd).length ≤ B
    · simp only [hle, ite_true]
      have hch' := chainK_widen (Q := QT t.h) (Q' := QT t.h) (fun a b a' b' n hl hh hq => QT_mono hl hh hq)
        (LoW_none _) (HiW_none _) hch
      refine ⟨⟨twfn_branch.2 hch', Or.inr ⟨by simp, hnes⟩⟩, ⟨fun _ => hnot, fun _ => hins⟩, fun x => ?_⟩
      show x ∈ (((n' :: rs.map Prod.snd)).map (toList t.h)).flatten ↔ _
      exact hmem x
    · simp only [hle, ite_false]
      have hss : SS (((n' :: rs.map Prod.snd)).map (toList t.h)).flatten :=
        chain_sorted (fun c hc => (TWFn_props t.h c hc).1) ((chainK_iff_chainOf.1 hch).2.1)
      obtain ⟨a, b, c, _⟩ := buildRoot_spec B (by omega) t.h _ (by simp) hgood hss
      refine ⟨⟨a, Or.inr b⟩, ⟨fun _ => hnot, fun _ => hins⟩, fun x => ?_⟩
      show x ∈ toList (buildRoot B t.h (n' :: rs.map Prod.snd)).2 (buildRoot B t.h (n' :: rs.map Prod.snd)).1 ↔ _
      rw [c]; exact hmem x



/-! ## Routing sweeps, deletion of a child -/

theorem route_map_fst : ∀ (seps : List Tup) (cs : List SNode) (batch : List Tup), cs ≠ [] →
    (route seps cs batch).map Prod.fst = cs
  | _, [], _, h => absurd rfl h
  | _, [_], _, _ => by simp [route]
  | seps, ch :: c2 :: cs, batch, _ => by
    simp only [route, List.map_cons]
    rw [route_map_fst _ (c2 :: cs) _ (by simp)]

theorem route_flatten : ∀ (seps : List Tup) (cs : List SNode) (batch : List Tup), cs ≠ [] →
    ((route seps cs batch).map Prod.snd).flatten = batch
  | _, [], _, h => absurd rfl h
  | _, [_], _, _ => by simp [route]
  | seps, ch :: c2 :: cs, batch, _ => by
    simp only [route, List.map_cons, List.flatten_cons]
    rw [route_flatten _ (c2 :: cs) _ (by simp)]
    have e : batch.drop (batch.takeWhile (fun e => tupLtB e (seps.head?.getD default))).length =
        batch.dropWhile (fun e => tupLtB e (seps.head?.getD default)) := by
      have := List.takeWhile_append_dropWhile (p := fun e => tupLtB e (seps.head?.getD default)) (l := batch)
      have h2 : ((batch.takeWhile (fun e => tupLtB e (seps.head?.getD default))) ++
          (batch.dropWhile (fun e => tupLtB e (seps.head?.getD default)))).drop
            (batch.takeWhile (fun e => tupLtB e (seps.head?.getD default))).length =
          batch.dropWhile (fun e => tupLtB e (seps.head?.getD default)) := List.drop_left' rfl
      rwa [this] at h2
    rw [e]
    exact List.takeWhile_append_dropWhile

theorem LoW_of_lt {m : Option Tup} {x : Tup} (h : LtB m x) : LoW (some x) m := by
  refine ⟨fun t ht l hl hlt => ?_, fun s' hs' l hl => ?_⟩
  · exact LoOk_some.1 ht (TupLt_trans hlt (h l hl))
  · exact TupLt_trans (h l hl) (LtB_some.1 hs')

theorem HiW_of_lt {m : Option Tup} {x : Tup} (h : HiOk m x) : HiW (some x) m := fun t ht u hu =>
  TupLt_trans (HiOk_some.1 ht) (h u hu)

/-- **Deleting a child with its near separator** (`strip_empty`): the separator `seps[min i (len - 1)]`
    goes with child `i`; the neighbour's slot widens over the gap. -/
theorem chainK_delete {Q : Option Tup → Option Tup → SNode → Prop}
    (hmono : ∀ a b a' b' n, LoW a a' → HiW b b' → Q a b n → Q a' b' n)
    {lo hi : Option Tup} {seps : List Tup} {cs : List SNode} (hc : ChainK Q lo hi seps cs)
    (i : Nat) (hi2 : 2 ≤ cs.length) (hi' : i < cs.length) :
    ChainK Q lo hi (delAt seps (min i (seps.length - 1))) (delAt cs i) := by
  have hl := chainK_len hc
  by_cases hlast : i + 1 < cs.length
  · obtain ⟨m1, m2, q1, q2, l1, h2, hctx⟩ := chainK_window i hc hlast
    have := hctx [] [cs.getD (i + 1) default] (hmono _ _ _ _ _ (LoW_of_lt l1) (HiW_refl _) q2)
    have hmin : min i (seps.length - 1) = i := by omega
    rw [hmin]
    have hdrop : cs.drop (i + 1) = cs.getD (i + 1) default :: cs.drop (i + 2) := by
      rw [getD_eq_get cs (i + 1) hlast]; exact List.drop_eq_getElem_cons hlast
    unfold delAt
    rw [hdrop]
    simpa using this
  · have hi1 : i = cs.length - 1 := by omega
    obtain ⟨m1, m2, q1, q2, l1, h2, hctx⟩ := chainK_window (i - 1) hc (by omega)
    have := hctx [] [cs.getD (i - 1) default] (hmono _ _ _ _ _ (LoW_refl _) (HiW_of_lt h2) q1)
    have hmin : min i (seps.length - 1) = i - 1 := by omega
    rw [hmin]
    have hdrop : cs.drop (i - 1 + 2) = [] := List.drop_eq_nil_of_le (by omega)
    have hdrop' : cs.drop (i + 1) = [] := List.drop_eq_nil_of_le (by omega)
    have htake : cs.take i = cs.take (i - 1) ++ [cs.getD (i - 1) default] := by
      rw [getD_eq_get cs (i - 1) (by omega)]
      conv => lhs; rw [show i = (i - 1) + 1 by omega]
      rw [List.take_succ, List.getElem?_eq_getElem (by omega)]; simp
    unfold delAt
    rw [hdrop', htake]
    rw [hdrop] at this
    simpa [Nat.sub_add_cancel (show 1 ≤ i by omega)] using this


/-- `chainK_delete` for the string tree's chains. -/
theorem chainK_delete_QT {h : Nat} {lo hi : Option Tup} {seps : List Tup} {cs : List SNode}
    (hc : ChainK (QT h) lo hi seps cs) (i : Nat) (hi2 : 2 ≤ cs.length) (hi' : i < cs.length) :
    ChainK (QT h) lo hi (delAt seps (min i (seps.length - 1))) (delAt cs i) :=
  chainK_delete (Q := QT h) (fun a b a' b' n hl hh hq => QT_mono hl hh hq) hc i hi2 hi'

/-- Dropping a child that holds no tuples leaves the tuples as they were. -/
theorem delAt_flatten (f : SNode → List Tup) (cs : List SNode) (i : Nat) (hi : i < cs.length)
    (he : f (cs.getD i default) = []) : ((delAt cs i).map f).flatten = (cs.map f).flatten := by
  have h1 := cs_splice cs i hi
  have h2 : (cs.map f).flatten = ((cs.take i ++ [cs.getD i default] ++ cs.drop (i + 1)).map f).flatten := by
    rw [h1]
  rw [h2]
  simp only [delAt, List.map_append, List.flatten_append, List.map_cons, List.map_nil, List.flatten_cons,
    List.flatten_nil, he, List.nil_append, List.append_nil]

/-! ## The `TWF` statements (with the page-size clause) -/

/-- **`PageTree::insert` preserves `TWF`** (and the no-empty-leaf shape): if the page writer did not panic,
    i.e. every page of the result fits 4 GiB. -/
theorem insert_twf (B : Nat) (hB : 4 ≤ B) (t : PageTree) (k : Bytes) (d : Nat) (hd : d < W64) (ht : TInv t)
    (hfit : Fits (t.insert B k d).2.h (t.insert B k d).2.root) : TInvF (t.insert B k d).2 :=
  (TInvF_iff _).2 ⟨(insert_spec B hB t k d hd ht).1, hfit⟩

theorem fromSorted_twf (B : Nat) (hB : 4 ≤ B) (pairs : List Tup) (hss : SS pairs)
    (hd : ∀ t ∈ pairs, t.2 < W64) :
    ∃ t, PageTree.fromSorted B pairs = some t ∧ TInv t ∧ (Fits t.h t.root → TInvF t) := by
  obtain ⟨t, h1, h2, _⟩ := fromSorted_spec B hB pairs hss hd
  exact ⟨t, h1, h2, fun hf => (TInvF_iff t).2 ⟨h2, hf⟩⟩


end StrTree
