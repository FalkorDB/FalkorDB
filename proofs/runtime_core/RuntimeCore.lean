/-
# runtime_core: `graph/src/runtime/runtime.rs`, `runtime/ops/mod.rs`, `runtime/ops/batched_result_emitter.rs`

Models the runtime's graph access, record-cap budget, batched emitter, `run_batch`, entity accessors and result-set cap.
See README.md for the theorems, open bugs (B1-B3) and gaps; the `-- RUST` comments for the per-fn map.
-/
import RuntimeCore.Budget
import RuntimeCore.Emitter
import RuntimeCore.Query
import RuntimeCore.RunBatch
import RuntimeCore.Accessors
import RuntimeCore.Misc
import RuntimeCore.RelAccessors
import RuntimeCore.Plan
import RuntimeCore.Cell
import RuntimeCore.Reuse
import RuntimeCore.QueryGraph
import RuntimeCore.Discharge
import RuntimeCore.QueryHolds
import RuntimeCore.Pinned

/-! ## Rust functions covered without a declaration of their own -/

-- RUST graph/src/runtime/ops/batched_result_emitter.rs `RowIter::one` [PROVEN] Emitter.RowIter.one; reused: proofs/columnar Gather.RowIter.one: rowIter_spec
-- RUST graph/src/runtime/ops/batched_result_emitter.rs `RowIter::spread` [PROVEN] Emitter.RowIter.spread; reused: proofs/columnar Gather.RowIter.spread: rowIter_spec
-- RUST graph/src/runtime/ops/batched_result_emitter.rs `RowIter::buffered` [PROVEN] Emitter.RowIter.buffered: next_none, next_some, drain_buffered (fast path), drain_spec; reused: proofs/columnar Gather.RowIter.buffered: rowIter_spec
-- RUST graph/src/runtime/ops/batched_result_emitter.rs `RowIter::many` [PROVEN] Emitter.RowIter.many; reused: proofs/columnar Gather.RowIter.many: rowIter_spec
-- RUST graph/src/runtime/ops/batched_result_emitter.rs `BatchedResultEmitter::finish_batch` [PROVEN] output = packed (row,item) pairs; gather not modelled; reused: proofs/columnar Emitter batch_rows_active (gather never panics), finishLen_eq
