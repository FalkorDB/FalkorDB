/-!
# The rules that choose links: coverage rows

The rows of `graph/src/index/falkordb/vector/linker.rs`: the robust prune and the repair rule. There
is no model. Both choose by f32 distances, and #4315's claim holds whatever links they choose. Each
row names the test that checks it.
-/

-- RUST graph/src/index/falkordb/vector/linker.rs `tie_break` [NOT COVERED] a hash of two ids; tested by a_list_keeps_one_copy_and_owners_differ_in_which
-- RUST graph/src/index/falkordb/vector/linker.rs `Linker::new` [NOT COVERED] the metric the links use; tested by ip_links_are_euclidean
-- RUST graph/src/index/falkordb/vector/linker.rs `Linker::pruned_links` [NOT COVERED] R = 2M; tested by a_prune_makes_a_pass_at_1_then_one_at_alpha
-- RUST graph/src/index/falkordb/vector/linker.rs `Linker::vector` [NOT COVERED] a read of the attribute store; every test reads through it
-- RUST graph/src/index/falkordb/vector/linker.rs `Linker::candidates` [NOT COVERED] the kernels' f32 distances; tested by a_repair_links_each_side_to_its_3_closest_on_the_other
-- RUST graph/src/index/falkordb/vector/linker.rs `Linker::prune` [NOT COVERED] a choice by f32 distances; tested by a_prune_makes_a_pass_at_1_then_one_at_alpha and a_list_keeps_one_copy_and_owners_differ_in_which
-- RUST graph/src/index/falkordb/vector/linker.rs `Linker::repair_links` [NOT COVERED] a choice by f32 distances; tested by a_repair_links_each_side_to_its_3_closest_on_the_other
