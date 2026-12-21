import FalkorCowBTree.StrTreeModel

/-!
# The shared string-tree invariant

`TInvL` is what every write preserves: `TInv` (`TWFn`, no empty leaf except a root leaf) plus
`LeafOK`, every leaf page holds at most `LEAF_MAX` tuples (the page ops' `GoodV` clauses need it of
their inputs). Each write is proved to preserve it in its own file; `StrTreeReach.lean` assembles them.
-/

namespace StrTree
open StrLeaf

/-- Every leaf page of a height-`h` node holds at most `LEAF_MAX` tuples. -/
def LeafOK : Nat → SNode → Prop
  | 0, .leaf b => (entries b).length ≤ LEAF_MAX
  | 0, .branch _ _ => False
  | _ + 1, .leaf _ => False
  | h + 1, .branch _ cs => ∀ c ∈ cs, LeafOK h c

/-- The invariant every write preserves. -/
def TInvL (t : PageTree) : Prop := TInv t ∧ LeafOK t.h t.root

end StrTree
