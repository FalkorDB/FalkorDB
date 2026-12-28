/-!
# Running a step's tasks on the build pool: coverage rows

The row of `fan_out` in `graph/src/index/falkordb/online_build.rs`, which runs a vector step's
tasks on the builder's pool. There is no model: `fan_out` schedules tasks on threads, which the
Lean models leave out. Its test checks it.
-/

-- RUST graph/src/index/falkordb/online_build.rs `fan_out` [NOT COVERED] tasks on the pool's threads, outside the models; tested by the_last_task_runs_what_comes_next
