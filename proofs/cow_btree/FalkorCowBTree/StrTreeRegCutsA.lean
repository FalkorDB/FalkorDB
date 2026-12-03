import FalkorCowBTree.StrTreeRegData

/-!
# Cuts 1..6 of the 42 tuples of the stuck page `bugQ` (see `StrTreeReg`)

In each cut one half encodes to more than `LEAF_BYTES = 4096` bytes, so `trySplit` fails.
-/

namespace StrTree
open StrLeaf

theorem bug_cut_1 : trySplit bugGQ 42 1 = none := by
  unfold bugGQ bugGroups; decide +kernel

theorem bug_cut_2 : trySplit bugGQ 42 2 = none := by
  unfold bugGQ bugGroups; decide +kernel

theorem bug_cut_3 : trySplit bugGQ 42 3 = none := by
  unfold bugGQ bugGroups; decide +kernel

theorem bug_cut_4 : trySplit bugGQ 42 4 = none := by
  unfold bugGQ bugGroups; decide +kernel

theorem bug_cut_5 : trySplit bugGQ 42 5 = none := by
  unfold bugGQ bugGroups; decide +kernel

theorem bug_cut_6 : trySplit bugGQ 42 6 = none := by
  unfold bugGQ bugGroups; decide +kernel

end StrTree
