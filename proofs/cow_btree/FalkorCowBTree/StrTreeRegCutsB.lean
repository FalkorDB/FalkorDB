import FalkorCowBTree.StrTreeRegData

/-!
# Cuts 7..14 of the 42 tuples of the stuck page `bugQ` (see `StrTreeReg`)

In each cut one half encodes to more than `LEAF_BYTES = 4096` bytes, so `trySplit` fails.
-/

namespace StrTree
open StrLeaf

theorem bug_cut_7 : trySplit bugGQ 42 7 = none := by
  unfold bugGQ bugGroups; decide +kernel

theorem bug_cut_8 : trySplit bugGQ 42 8 = none := by
  unfold bugGQ bugGroups; decide +kernel

theorem bug_cut_9 : trySplit bugGQ 42 9 = none := by
  unfold bugGQ bugGroups; decide +kernel

theorem bug_cut_10 : trySplit bugGQ 42 10 = none := by
  unfold bugGQ bugGroups; decide +kernel

theorem bug_cut_11 : trySplit bugGQ 42 11 = none := by
  unfold bugGQ bugGroups; decide +kernel

theorem bug_cut_12 : trySplit bugGQ 42 12 = none := by
  unfold bugGQ bugGroups; decide +kernel

theorem bug_cut_13 : trySplit bugGQ 42 13 = none := by
  unfold bugGQ bugGroups; decide +kernel

theorem bug_cut_14 : trySplit bugGQ 42 14 = none := by
  unfold bugGQ bugGroups; decide +kernel

end StrTree
