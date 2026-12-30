/-!
# The rules that choose links: coverage rows

The rows of `graph/src/index/falkordb/vector/linker.rs`: the robust prune and the repair rule. There
is no model. Both choose by f32 distances, and #4315's claim holds whatever links they choose. Each
row names the test that checks it.
-/

-- RUST graph/src/index/falkordb/vector/linker.rs `tie_break` [NOT COVERED] a hash of two ids; tested by a_list_keeps_one_copy_and_owners_differ_in_which and a_repair_spreads_its_links_over_copies
-- RUST graph/src/index/falkordb/vector/linker.rs `Linker::new` [NOT COVERED] Linker::with_buffers with empty buffers
-- RUST graph/src/index/falkordb/vector/linker.rs `Linker::with_buffers` [NOT COVERED] the metric the links use; tested by ip_links_are_euclidean, and the buffers by an_insert_allocates_only_for_what_is_kept
-- RUST graph/src/index/falkordb/vector/linker.rs `Linker::pruned_links` [NOT COVERED] R = 2M; tested by a_prune_makes_a_pass_at_1_then_one_at_alpha
-- RUST graph/src/index/falkordb/vector/linker.rs `Linker::vector` [NOT COVERED] a read of the attribute store; tested by a_repair_links_each_side_to_its_3_closest_on_the_other
-- RUST graph/src/index/falkordb/vector/linker.rs `Linker::expanded` [NOT COVERED] `VectorSearchGraph::expanded` by the linker's metric, at L_build; tested by ip_links_are_euclidean (rounds.rs) and the_lists_are_the_same_in_every_version
-- RUST graph/src/index/falkordb/vector/linker.rs `Linker::candidates` [NOT COVERED] the kernels' f32 distances; tested by a_repair_links_each_side_to_its_3_closest_on_the_other
-- RUST graph/src/index/falkordb/vector/linker.rs `Linker::add_candidates` [NOT COVERED] Linker::candidates, added to a list; tested by a_merge_keeps_the_links_an_id_has_in_p
-- RUST graph/src/index/falkordb/vector/linker.rs `Linker::prune` [NOT COVERED] a choice by f32 distances; tested by a_prune_makes_a_pass_at_1_then_one_at_alpha, the_second_pass_compares_only_with_its_own_links, a_prune_looks_at_the_closest_750 and a_list_keeps_one_copy_and_owners_differ_in_which
-- RUST graph/src/index/falkordb/vector/linker.rs `Linker::repair_links` [NOT COVERED] a choice by f32 distances; tested by a_repair_links_each_side_to_its_3_closest_on_the_other and a_repair_spreads_its_links_over_copies
-- RUST graph/src/index/falkordb/vector/linker.rs `Linker::closest` [NOT COVERED] a choice by f32 distances, one side of Linker::repair_links for one id; tested by a_repair_links_each_side_to_its_3_closest_on_the_other and, through the delete step, chunks_and_threads_change_nothing
