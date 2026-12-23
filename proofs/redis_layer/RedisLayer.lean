import RedisLayer.Allocator
import RedisLayer.Args
import RedisLayer.QueryArgsSpec
import RedisLayer.Config
import RedisLayer.LoadArgs
import RedisLayer.Compact
import RedisLayer.RoQuery
import RedisLayer.Bulk
import RedisLayer.RoundTrip
import RedisLayer.StreamReader
import RedisLayer.SerialProof
import RedisLayer.SerialCLayout
import RedisLayer.RespVerbose
import RedisLayer.TelemetryLoop
import RedisLayer.TelemetryFreed
import RedisLayer.ModuleInit
import RedisLayer.ConfigRewrite
import RedisLayer.QuerySession
import RedisLayer.GraphCore
import RedisLayer.Commands2
import RedisLayer.SlowLog
import RedisLayer.MultiDb
import RedisLayer.KeyName
import RedisLayer.ErrorText
import RedisLayer.RelLookup
import RedisLayer.EnvBuild
import RedisLayer.Banner
import RedisLayer.DoubleFormat
import RedisLayer.Pinned

/-
# redis_layer

The Redis-facing layer (`src/`, excluding `redis_type.rs`): argument parsing, `GRAPH.CONFIG`,
reply encoding, the RO_QUERY guard, `GRAPH.BULK`, serializers, telemetry, query sessions and
the smaller command handlers, checked against C on live servers.
See README.md for the theorems, open bugs and gaps; the `-- RUST` comments for the per-fn map.
-/
#print axioms RedisLayer.Serial.decField_encFieldC
#print axioms RedisLayer.Serial.decField_encField
#print axioms RedisLayer.Serial.encPh_c_on_iff

/-! ## Rust functions covered without a declaration of their own -/

-- RUST src/serializers/buffered_io.rs `PipeReader::close` [AXIOMATISED] drops the OwnedFd (close(2)); no logic
-- RUST graph/src/runtime/double_format.rs `format_g_snprintf` [AXIOMATISED] libc snprintf %.*g: Compact.Env.fmt (abstract)
-- RUST graph/src/runtime/double_format.rs `format_g_fast` [NOT COVERED] ryu shortest round-trip digits re-laid out as %.*g (precision <= 15, normal or zero), else None; equality with snprintf rests on f64/ryu rounding facts outside the abstract float model (Compact.Env.fmt); checked against libc by the matches_libc_* tests. Its exponent parser is proven (DoubleFormat.parseExp)
-- RUST graph/src/runtime/double_format.rs `format_g_into` [NOT COVERED] format_g_fast, else format_g_snprintf: = Compact.Env.fmt (%.*g) only through format_g_fast's ryu/f64 equivalence (NOT COVERED above)
-- RUST src/graph_core.rs `ffi::block_client` [AXIOMATISED] one RedisModule_* call (Redis module API contract)
-- RUST src/graph_core.rs `ffi::unblock_client` [AXIOMATISED] one RedisModule_* call (Redis module API contract)
-- RUST src/graph_core.rs `ffi::get_thread_safe_context` [AXIOMATISED] one RedisModule_* call (Redis module API contract)
-- RUST src/graph_core.rs `ffi::free_thread_safe_context` [AXIOMATISED] one RedisModule_* call (Redis module API contract)
-- RUST src/graph_core.rs `ffi::reply_error` [AXIOMATISED] one RedisModule_* call (Redis module API contract)
-- RUST src/graph_core.rs `ffi::signal_modified_key` [AXIOMATISED] one RedisModule_* call (Redis module API contract)
-- RUST src/graph_core.rs `ffi::yield_ctx` [AXIOMATISED] one RedisModule_* call (Redis module API contract)
-- RUST src/graph_core.rs `ffi::measure_time_start` [AXIOMATISED] one RedisModule_* call (Redis module API contract)
-- RUST src/graph_core.rs `ffi::measure_time_end` [AXIOMATISED] one RedisModule_* call (Redis module API contract)
-- RUST src/graph_core.rs `ffi::hold_string` [AXIOMATISED] one RedisModule_* call (Redis module API contract)
-- RUST src/graph_core.rs `ffi::free_string` [AXIOMATISED] one RedisModule_* call (Redis module API contract)
-- RUST src/graph_core.rs `ffi::trim_string_allocation` [AXIOMATISED] one RedisModule_* call (Redis module API contract)
-- RUST src/graph_core.rs `ffi::replicate_argv` [AXIOMATISED] one RedisModule_* call (Redis module API contract)
-- RUST src/graph_core.rs `BlockedClient::new` [AXIOMATISED] RM_BlockClient/UnblockClient + BlockedClientMeasureTime* (Redis API)
-- RUST src/graph_core.rs `<BlockedClient as Drop>::drop` [AXIOMATISED] RM_BlockClient/UnblockClient + BlockedClientMeasureTime* (Redis API)
-- RUST src/query_session.rs `lock_gil` [AXIOMATISED] RM_ThreadSafeContextLock/Unlock + FreeThreadSafeContext (Redis API); QuerySession.Ev.gilLock/gilUnlock
-- RUST src/query_session.rs `release_gil` [AXIOMATISED] RM_ThreadSafeContextLock/Unlock + FreeThreadSafeContext (Redis API); QuerySession.Ev.gilLock/gilUnlock
-- RUST src/banner/mod.rs `drained` [AXIOMATISED] libc ioctl(TIOCOUTQ) polling against the clock (OS terminal I/O)
-- RUST src/banner/mod.rs `reopen_nonblocking` [AXIOMATISED] libc ttyname_r and open(O_NONBLOCK|O_NOCTTY) (OS I/O)
-- RUST src/telemetry.rs `create_detached_string` [AXIOMATISED] RM_CreateString/RM_FreeString (Redis API)
-- RUST src/telemetry.rs `free_detached_string` [AXIOMATISED] RM_CreateString/RM_FreeString (Redis API)
-- RUST src/telemetry.rs `unix_now_secs` [AXIOMATISED] SystemTime::now (OS clock)
-- RUST src/slow_log.rs `unix_now` [AXIOMATISED] SystemTime::now (OS clock)
-- RUST src/commands/bulk_insert.rs `HeldArgs::hold` [AXIOMATISED] RM_HoldString + RM_TrimStringAllocation
-- RUST src/commands/bulk_insert.rs `<HeldArgs as Drop>::drop` [AXIOMATISED] RM_FreeString under hold_gil
-- RUST src/serializers/buffered_io.rs `<BufferedReader as Reader>::remaining` [NOT COVERED] (#3643): the slice reader's bytes left (None for an RDB stream), used only by check_count_fits and (#4120) capacity_to_reserve/vec_for_entries to refuse a count early (value_math Rem.bytes, countFits, arrGuard_sound, vecForEntries_none_iff: never one the input holds); the model's readers have no length query and such a payload fails its element reads anyway
-- RUST src/query_session.rs `WriterGate::wait_until_open` [AXIOMATISED] parking_lot Condvar wait loop; QuerySession.Ev.gateWait
-- RUST src/banner/mod.rs `print` [AXIOMATISED] stdout isatty, std::env::var and terminal I/O; composes style, render and write_bounded (proven)
-- RUST src/graph_core.rs `selected_db` [AXIOMATISED] single FFI call RedisModule_GetSelectedDb (the db argument of GraphCore.register)
-- RUST src/graph_core.rs `select_db` [AXIOMATISED] single FFI call RedisModule_SelectDb == OK, selection unchanged on refusal (selOk of Commands.announceTarget, ok of Telemetry.inDb; GraphPersist RedisType.selectDb)
