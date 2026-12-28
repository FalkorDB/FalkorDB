/-
# optimizer_rewrites

The optimizer passes (`graph/src/planner/optimizer/*.rs`): push-down of filters, reduce passes,
hash-join and fusion rewrites, constant evaluation and the reference oracle.
See README.md for the theorems, open bugs and gaps; the `-- RUST` comments for the per-fn map.
-/
import FalkorOptimizer.Basic
import FalkorOptimizer.ConstEval
import FalkorOptimizer.References
import FalkorOptimizer.References2
import FalkorOptimizer.Passes
import FalkorOptimizer.Helpers
import FalkorOptimizer.Sequence
import FalkorOptimizer.CallBoundary
import FalkorOptimizer.AndOf
import FalkorOptimizer.Implied
import FalkorOptimizer.PushPlan
import FalkorOptimizer.IndexSeek
import FalkorOptimizer.SeekSyntax
import FalkorOptimizer.SeekRows
import FalkorOptimizer.SeekRewrite
import FalkorOptimizer.Pinned

/-! ## Rust functions covered without a declaration of their own -/

-- RUST graph/src/graph/graphblas/block_scaling_bench.rs `per_op` [NOT COVERED] TEST-ONLY: benchmark harness (block_scaling_bench.rs), not production code
-- RUST graph/src/graph/graphblas/block_scaling_bench.rs `spread` [NOT COVERED] TEST-ONLY: benchmark harness (block_scaling_bench.rs), not production code
-- RUST graph/src/graph/graphblas/block_scaling_bench.rs `block_scaling_zero_cost` [NOT COVERED] TEST-ONLY: benchmark harness (block_scaling_bench.rs), not production code
-- RUST graph/src/graph/graphblas/block_scaling_bench.rs `block_scaling_crossover` [NOT COVERED] TEST-ONLY: benchmark harness (block_scaling_bench.rs), not production code
-- RUST graph/src/graph/graphblas/block_scaling_bench.rs `block_scaling_index_width` [NOT COVERED] TEST-ONLY: benchmark harness (block_scaling_bench.rs), not production code
-- RUST graph/src/graph/graphblas/block_scaling_bench.rs `block_scaling_top_row_probe` [NOT COVERED] TEST-ONLY: benchmark harness (block_scaling_bench.rs), not production code
-- RUST graph/src/graph/graphblas/degree_bench.rs `per_op` [NOT COVERED] TEST-ONLY: benchmark harness (degree_bench.rs), not production code
-- RUST graph/src/graph/graphblas/degree_bench.rs `built` [NOT COVERED] TEST-ONLY: benchmark harness (degree_bench.rs), not production code
-- RUST graph/src/graph/graphblas/degree_bench.rs `degree_decomposition` [NOT COVERED] TEST-ONLY: benchmark harness (degree_bench.rs), not production code
-- RUST graph/src/graph/graphblas/fold_cost_bench.rs `scatter` [NOT COVERED] TEST-ONLY: benchmark harness (fold_cost_bench.rs), not production code
-- RUST graph/src/graph/graphblas/fold_cost_bench.rs `assembled` [NOT COVERED] TEST-ONLY: benchmark harness (fold_cost_bench.rs), not production code
-- RUST graph/src/graph/graphblas/fold_cost_bench.rs `pending` [NOT COVERED] TEST-ONLY: benchmark harness (fold_cost_bench.rs), not production code
-- RUST graph/src/graph/graphblas/fold_cost_bench.rs `time_us` [NOT COVERED] TEST-ONLY: benchmark harness (fold_cost_bench.rs), not production code
-- RUST graph/src/graph/graphblas/fold_cost_bench.rs `fold_cost_dup_vs_nvals` [NOT COVERED] TEST-ONLY: benchmark harness (fold_cost_bench.rs), not production code
-- RUST graph/src/graph/graphblas/fold_cost_bench.rs `fold_cost_fold_vs_base` [NOT COVERED] TEST-ONLY: benchmark harness (fold_cost_bench.rs), not production code
-- RUST graph/src/graph/graphblas/fold_cost_bench.rs `fold_cost_empty_matrix_floor` [NOT COVERED] TEST-ONLY: benchmark harness (fold_cost_bench.rs), not production code
-- RUST graph/src/graph/graphblas/fold_cost_bench.rs `fold_cost_write_cycle` [NOT COVERED] TEST-ONLY: benchmark harness (fold_cost_bench.rs), not production code
-- RUST graph/src/graph/graphblas/fold_cost_bench.rs `assembled_u64` [NOT COVERED] TEST-ONLY: benchmark harness (fold_cost_bench.rs), not production code
-- RUST graph/src/graph/graphblas/fold_cost_bench.rs `rebuild` [NOT COVERED] TEST-ONLY: benchmark harness (fold_cost_bench.rs), not production code
-- RUST graph/src/graph/graphblas/fold_cost_bench.rs `grow_cost_rebuild_vs_resize` [NOT COVERED] TEST-ONLY: benchmark harness (fold_cost_bench.rs), not production code
-- RUST graph/src/graph/graphblas/fold_cost_bench.rs `grow_cost_post_grow_usage` [NOT COVERED] TEST-ONLY: benchmark harness (fold_cost_bench.rs), not production code
-- RUST graph/src/graph/graphblas/fold_cost_bench.rs `grow_resize_burble_path` [NOT COVERED] TEST-ONLY: benchmark harness (fold_cost_bench.rs), not production code
-- RUST graph/src/graph/graphblas/me_delta_bench.rs `per_op` [NOT COVERED] TEST-ONLY: benchmark harness (me_delta_bench.rs), not production code
-- RUST graph/src/graph/graphblas/me_delta_bench.rs `committed_multi` [NOT COVERED] TEST-ONLY: benchmark harness (me_delta_bench.rs), not production code
-- RUST graph/src/graph/graphblas/me_delta_bench.rs `me_delta_step` [NOT COVERED] TEST-ONLY: benchmark harness (me_delta_bench.rs), not production code
-- RUST graph/src/graph/graphblas/me_delta_bench.rs `me_delta_attach_vs_seek` [NOT COVERED] TEST-ONLY: benchmark harness (me_delta_bench.rs), not production code
-- RUST graph/src/planner/optimizer/reduce_bound_edge.rs `tests::optimized_plan` [NOT COVERED] TEST-ONLY: #[cfg(test)] mod tests (plan-shape unit test)
-- RUST graph/src/planner/optimizer/reduce_bound_edge.rs `tests::bound_edges` [NOT COVERED] TEST-ONLY: #[cfg(test)] mod tests (plan-shape unit test)
-- RUST graph/src/planner/optimizer/reduce_bound_edge.rs `tests::unread_edge_is_not_bound` [NOT COVERED] TEST-ONLY: #[cfg(test)] mod tests (plan-shape unit test)
-- RUST graph/src/planner/optimizer/reduce_bound_edge.rs `tests::named_but_unread_edge_is_not_bound` [NOT COVERED] TEST-ONLY: #[cfg(test)] mod tests (plan-shape unit test)
-- RUST graph/src/planner/optimizer/reduce_bound_edge.rs `tests::returned_edge_is_bound` [NOT COVERED] TEST-ONLY: #[cfg(test)] mod tests (plan-shape unit test)
-- RUST graph/src/planner/optimizer/reduce_bound_edge.rs `tests::filtered_edge_is_bound` [NOT COVERED] TEST-ONLY: #[cfg(test)] mod tests (plan-shape unit test)
-- RUST graph/src/planner/optimizer/reduce_bound_edge.rs `tests::deleted_edge_is_bound` [NOT COVERED] TEST-ONLY: #[cfg(test)] mod tests (plan-shape unit test)
-- RUST graph/src/planner/optimizer/reduce_bound_edge.rs `tests::anonymous_edge_in_a_named_path_is_bound` [NOT COVERED] TEST-ONLY: #[cfg(test)] mod tests (plan-shape unit test)
-- RUST graph/src/planner/optimizer/reduce_bound_edge.rs `tests::edge_read_after_a_with_barrier_is_bound` [NOT COVERED] TEST-ONLY: #[cfg(test)] mod tests (plan-shape unit test)
-- RUST graph/src/planner/optimizer/reduce_bound_edge.rs `tests::optional_traverse_keeps_the_distinction` [NOT COVERED] TEST-ONLY: #[cfg(test)] mod tests (plan-shape unit test)
-- RUST graph/src/planner/optimizer/reduce_var_len_path.rs `tests::optimized_varlen_plan` [NOT COVERED] TEST-ONLY: #[cfg(test)] mod tests (plan-shape unit test)
-- RUST graph/src/planner/optimizer/reduce_var_len_path.rs `tests::emit_paths` [NOT COVERED] TEST-ONLY: #[cfg(test)] mod tests (plan-shape unit test)
-- RUST graph/src/planner/optimizer/reduce_var_len_path.rs `tests::has_value_hash_join` [NOT COVERED] TEST-ONLY: #[cfg(test)] mod tests (plan-shape unit test)
-- RUST graph/src/planner/optimizer/reduce_var_len_path.rs `tests::absorbed_edge_filter_lets_unused_path_be_skipped` [NOT COVERED] TEST-ONLY: #[cfg(test)] mod tests (plan-shape unit test)
-- RUST graph/src/planner/optimizer/reduce_var_len_path.rs `tests::consumed_path_is_kept_despite_absorption` [NOT COVERED] TEST-ONLY: #[cfg(test)] mod tests (plan-shape unit test)
-- RUST graph/src/planner/optimizer/reduce_var_len_path.rs `tests::path_consumed_through_value_hash_join_is_kept` [NOT COVERED] TEST-ONLY: #[cfg(test)] mod tests (plan-shape unit test)
