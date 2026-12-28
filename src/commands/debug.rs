//! `GRAPH.DEBUG` command handler.
//!
//! ## Syntax
//! ```text
//! GRAPH.DEBUG AUX START|END
//! GRAPH.DEBUG MVCC_STATS [RESET]
//! GRAPH.DEBUG INDEX_BUILD <batch> <delay_ms>
//! GRAPH.DEBUG COVERAGE_DUMP
//! ```
//!
//! - `AUX`: the RDB aux-field phases, as C's.
//! - `MVCC_STATS`: how MVCC writes and native index builds went since start or the last
//!   `RESET` (`graph::mvcc_stats`), as a flat `[name, count, ...]` array. `RESET` sets them to
//!   zero and replies `OK`. For concurrency tests: they check that a run reached what it is
//!   about, and an operator can see which MVCC paths writes and builds take.
//! - `INDEX_BUILD`: every native index build batch reads `batch` entities, then holds what it
//!   read `delay_ms` before it publishes, as a large batch's read would; `0 0` goes back to the
//!   builder's own sizing ([`online_build::set_test_sizing`]). For concurrency tests: a
//!   test-sized graph otherwise builds in one batch. It only slows builds; every size builds the
//!   same index. `batch` is at most [`online_build::MAX_TEST_BATCH`], the builder's own largest
//!   batch, and `delay_ms` at most [`MAX_BUILD_DELAY_MS`], so a stray call slows builds but
//!   cannot stall them or hold more in memory than a build does.
//!
//! - `COVERAGE_DUMP`: writes this process's code coverage counters to its profile file
//!   (`LLVM_PROFILE_FILE`) and sets them to zero. Only a build with the `coverage-dump` feature
//!   and `-C instrument-coverage` has it. The flow tests call it before and after each test, so
//!   one server records what each test ran (tests/infra/per_test_coverage.py).
//!
//! `MVCC_STATS`, `INDEX_BUILD` and `COVERAGE_DUMP` are this instance's own state, so none is
//! replicated.

use crate::redis_type::{create_virtual_keys, delete_stale_virtual_keys, finalize_pending_graphs};
use crate::serializers::DECODE_STATE;
use graph::index::falkordb::online_build;
use graph::mvcc_stats;
use valkey_module::{Context, NextArg, ValkeyError, ValkeyResult, ValkeyString, ValkeyValue};

pub fn graph_debug(
    ctx: &Context,
    args: Vec<ValkeyString>,
) -> ValkeyResult {
    if args.len() < 2 {
        return Err(ValkeyError::WrongArity);
    }
    let mut args_iter = args.into_iter().skip(1);
    let subcmd = args_iter.next_str()?;

    match subcmd.to_ascii_uppercase().as_str() {
        "AUX" => debug_aux(ctx, args_iter),
        "MVCC_STATS" => debug_mvcc_stats(args_iter),
        "INDEX_BUILD" => debug_index_build(args_iter),
        "COVERAGE_DUMP" => debug_coverage_dump(args_iter),
        _ => Err(ValkeyError::String(format!(
            "Unknown DEBUG subcommand: {subcmd}"
        ))),
    }
}

fn debug_aux(
    ctx: &Context,
    mut args: impl Iterator<Item = ValkeyString>,
) -> ValkeyResult {
    let action = args.next_str()?;
    let result = match action.to_ascii_uppercase().as_str() {
        "START" => {
            DECODE_STATE.lock().clear();
            unsafe { create_virtual_keys(ctx.ctx) };
            Ok(ValkeyValue::Integer(1))
        }
        "END" => {
            finalize_pending_graphs();
            unsafe { delete_stale_virtual_keys(ctx.ctx) };
            Ok(ValkeyValue::Integer(0))
        }
        _ => Err(ValkeyError::String(format!("Unknown AUX action: {action}"))),
    };
    ctx.replicate_verbatim();
    result
}

fn debug_mvcc_stats(mut args: impl Iterator<Item = ValkeyString>) -> ValkeyResult {
    match args.next() {
        None => Ok(ValkeyValue::Array(
            mvcc_stats::snapshot()
                .into_iter()
                .flat_map(|(name, count)| {
                    [
                        ValkeyValue::SimpleStringStatic(name),
                        ValkeyValue::Integer(i64::try_from(count).unwrap_or(i64::MAX)),
                    ]
                })
                .collect(),
        )),
        Some(arg)
            if arg.to_string_lossy().eq_ignore_ascii_case("RESET") && args.next().is_none() =>
        {
            mvcc_stats::reset();
            Ok(ValkeyValue::SimpleStringStatic("OK"))
        }
        Some(_) => Err(ValkeyError::Str("Usage: GRAPH.DEBUG MVCC_STATS [RESET]")),
    }
}

/// The longest `GRAPH.DEBUG INDEX_BUILD` lets a batch hold its read.
const MAX_BUILD_DELAY_MS: u64 = 1000;

fn debug_index_build(mut args: impl Iterator<Item = ValkeyString>) -> ValkeyResult {
    const USAGE: &str = "Usage: GRAPH.DEBUG INDEX_BUILD <batch> <delay_ms>";
    let (Ok(batch), Ok(delay_ms), None) = (args.next_u64(), args.next_u64(), args.next()) else {
        return Err(ValkeyError::Str(USAGE));
    };
    let batch = match usize::try_from(batch) {
        Ok(batch) if batch <= online_build::MAX_TEST_BATCH => batch,
        _ => {
            return Err(ValkeyError::String(format!(
                "INDEX_BUILD batch is at most {}",
                online_build::MAX_TEST_BATCH
            )));
        }
    };
    if delay_ms > MAX_BUILD_DELAY_MS {
        return Err(ValkeyError::String(format!(
            "INDEX_BUILD delay_ms is at most {MAX_BUILD_DELAY_MS}"
        )));
    }
    online_build::set_test_sizing(batch, delay_ms);
    Ok(ValkeyValue::SimpleStringStatic("OK"))
}

#[cfg(feature = "coverage-dump")]
fn debug_coverage_dump(mut args: impl Iterator<Item = ValkeyString>) -> ValkeyResult {
    // The LLVM profile runtime that `-C instrument-coverage` links in.
    unsafe extern "C" {
        fn __llvm_profile_write_file() -> std::ffi::c_int;
        fn __llvm_profile_reset_counters();
    }
    if args.next().is_some() {
        return Err(ValkeyError::Str("Usage: GRAPH.DEBUG COVERAGE_DUMP"));
    }
    // SAFETY: both take no arguments and only touch the runtime's own counters and file.
    if unsafe { __llvm_profile_write_file() } != 0 {
        return Err(ValkeyError::Str(
            "COVERAGE_DUMP: the profile file could not be written",
        ));
    }
    unsafe { __llvm_profile_reset_counters() };
    Ok(ValkeyValue::SimpleStringStatic("OK"))
}

#[cfg(not(feature = "coverage-dump"))]
fn debug_coverage_dump(_args: impl Iterator<Item = ValkeyString>) -> ValkeyResult {
    Err(ValkeyError::Str(
        "COVERAGE_DUMP needs a build with the coverage-dump feature",
    ))
}
