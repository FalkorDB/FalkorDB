/-!
# Running a step's tasks on the build pool: coverage rows

The rows of `fan_out` in `graph/src/index/falkordb/online_build.rs`, which runs a vector step's
tasks on the caller's thread and the builder's pool, and of what it uses. There is no model:
`fan_out` schedules tasks on threads, which the Lean models leave out. Its tests check it.
-/

-- RUST graph/src/index/falkordb/online_build.rs `fan_out` [NOT COVERED] tasks on the caller's thread and the pool's, outside the models; tested by a_fan_out_ends_on_any_pool, a_fan_out_waits_for_the_tasks_at_work, a_fan_out_gives_its_state_back_every_time and a_fan_out_that_loses_a_task_gives_nothing
-- RUST graph/src/index/falkordb/online_build.rs `FanOut::do_next` [NOT COVERED] one task of `fan_out`'s, on the thread that calls it; tested as `fan_out`
-- RUST graph/src/index/falkordb/online_build.rs `Workers::none` [NOT COVERED] a pool that drops its tasks, so the caller's thread does them all; tested by a_fan_out_ends_on_any_pool
-- RUST graph/src/index/falkordb/online_build.rs `Workers::on` [NOT COVERED] a pool, for work that stays wanted; tested by the_lists_do_not_depend_on_the_threads
