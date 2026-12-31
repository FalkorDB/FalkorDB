/-!
# The writer's wait (#4327)

A model of `wait_duration` in `graph/src/index/falkordb/vector/write_wait.rs`: how long a write waits, by
the level it brings an index to. #4030 makes no Lean claim about it. What is
proved here is the arithmetic of its Constraint 4: no wait up to S (`wait_zero`), from there one that
never falls as the level rises (`wait_mono`) and is not nothing (`wait_pos`), at most the longest
(`wait_le`), and that from the cap on (`wait_longest`).

Not modelled: the level, a sum over the graphs a version has, and the sleep. The Rust
tests check the level, and the flow tests the sleep.
-/

namespace VectorIndex.WriteWait

-- RUST graph/src/index/falkordb/vector/write_wait.rs `threshold` [PROVEN] WriteWait.threshold: threshold_lt_cap, so the Rust's subtraction in wait_duration cannot wrap and its divisor is not 0; tested by a_wait_grows_from_s_to_the_cap
/-- S: the highest level at which no write waits, 5% of main or 32,768. -/
def threshold (main : Nat) : Nat := max (main / 20) 32768

/-- The least level at which a write waits the longest, 10% of main or 65,536. -/
def cap (main : Nat) : Nat := max (main / 10) 65536

theorem threshold_lt_cap (main : Nat) : threshold main < cap main := by
  unfold threshold cap
  omega

-- RUST graph/src/index/falkordb/vector/write_wait.rs `wait_duration` [PROVEN] WriteWait.waitDuration: wait_zero, wait_mono, wait_pos, wait_le, wait_longest; in Nat, the times in nanoseconds: the Rust's u64 product would wrap only for a main of more than 10^12 entries; tested by a_wait_grows_from_s_to_the_cap
/-- How long a write waits that brings an index to `level`, if the longest wait is `longest`. -/
def waitDuration (level main longest : Nat) : Nat :=
  longest * min (level - threshold main) (cap main - threshold main) / (cap main - threshold main)

/-- No wait at S or below. -/
theorem wait_zero {level main : Nat} (longest : Nat) (h : level ≤ threshold main) :
    waitDuration level main longest = 0 := by
  simp [waitDuration, Nat.sub_eq_zero_of_le h]

/-- A higher level never waits less. -/
theorem wait_mono {level higher : Nat} (main longest : Nat) (h : level ≤ higher) :
    waitDuration level main longest ≤ waitDuration higher main longest :=
  Nat.div_le_div_right (Nat.mul_le_mul_left _ (by omega))

/-- Above S there is a wait, unless main is so large that one entry's share is less than a nanosecond:
    for the 250 ms of the engine, above 5,000,000,000 vectors. -/
theorem wait_pos {level main longest : Nat} (h : threshold main < level)
    (hr : cap main - threshold main ≤ longest) : 0 < waitDuration level main longest :=
  have hc := threshold_lt_cap main
  Nat.div_pos (Nat.le_trans hr (Nat.le_mul_of_pos_right _ (by omega))) (by omega)

/-- No wait is longer than the longest. -/
theorem wait_le (level main longest : Nat) : waitDuration level main longest ≤ longest := by
  refine Nat.div_le_of_le_mul ?_
  rw [Nat.mul_comm]
  exact Nat.mul_le_mul_right _ (Nat.min_le_right _ _)

/-- From the cap on, a write waits the longest. -/
theorem wait_longest {level main : Nat} (longest : Nat) (h : cap main ≤ level) :
    waitDuration level main longest = longest := by
  have hc := threshold_lt_cap main
  rw [waitDuration, Nat.min_eq_right (by omega)]
  exact Nat.mul_div_cancel _ (by omega)

/-! ## Not covered

Each row names the test that checks it.
-/

-- RUST graph/src/index/falkordb/vector/write_wait.rs `FalkorDbIndex::take_write_wait` [NOT COVERED] the longest `waitDuration` of the indexes the write added to, once in a write; tested by only_a_write_that_adds_entries_to_a_built_index_waits, a_wait_goes_by_the_backlog_and_the_writes_own_entries and a_write_waits_once
-- RUST graph/src/index/falkordb/online_build.rs `wait_for_merges` [NOT COVERED] a sleep of `FalkorDbIndex::take_write_wait`, unless the thread holds the host's lock; tested by tests/flow/test_concurrent_query.py's test_05_which_writes_wait_for_the_vector_index
-- RUST graph/src/index/falkordb/online_build.rs `BuildHost::holds_publish_lock` [NOT COVERED] the declaration; Redis's is below
-- RUST src/graph_core.rs `<RedisBuildHost as BuildHost>::holds_publish_lock` [NOT COVERED] `holds_gil`; tested by tests/flow/test_concurrent_query.py's test_05_which_writes_wait_for_the_vector_index
end VectorIndex.WriteWait
