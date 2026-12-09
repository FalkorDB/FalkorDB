//! `GRAPH.DEBUG` command handler.
//!
//! ## Syntax
//! ```text
//! GRAPH.DEBUG AUX START|END
//! GRAPH.DEBUG MVCC_STATS [RESET]
//! GRAPH.DEBUG INDEX_BUILD <batch> <delay_ms>
//! ```
//!
//! - `AUX`: the RDB aux-field phases, as C's.
//! - `MVCC_STATS`: how MVCC writes and native index builds went since start or the last
//!   `RESET` (`graph::mvcc_stats`), as a flat `[name, count, ...]` array. `RESET` sets them to
//!   zero and replies `OK`. For concurrency tests: they check that a run reached what it is
//!   about. Only in a build with the `test_hooks` feature; without it the subcommand is unknown.
//! - `INDEX_BUILD`: every native index build batch reads `batch` entities, then holds what it
//!   read `delay_ms` before it publishes, as a large batch's read would; `0 0` goes back to the
//!   builder's own sizing (`online_build::set_test_sizing`). For concurrency tests: a
//!   test-sized graph otherwise builds in one batch. It only slows builds; every size builds the
//!   same index. `batch` is at most `online_build::MAX_TEST_BATCH`, the builder's own largest
//!   batch, and `delay_ms` at most `MAX_BUILD_DELAY_MS`, so a stray call slows builds but cannot
//!   stall them or hold more in memory than a build does. Only in a build with the `test_hooks`
//!   feature, as `MVCC_STATS`: a shipped build has neither subcommand.
//!
//! `MVCC_STATS` and `INDEX_BUILD` are this instance's own state, so neither is replicated.

use crate::redis_type::{create_virtual_keys, delete_stale_virtual_keys, finalize_pending_graphs};
use crate::serializers::DECODE_STATE;
#[cfg(feature = "test_hooks")]
use graph::index::falkordb::online_build;
#[cfg(feature = "test_hooks")]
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

    match subcmd.to_uppercase().as_str() {
        "AUX" => debug_aux(ctx, args_iter),
        #[cfg(feature = "test_hooks")]
        "MVCC_STATS" => debug_mvcc_stats(args_iter),
        #[cfg(feature = "test_hooks")]
        "INDEX_BUILD" => debug_index_build(args_iter),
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
    let result = match action.to_uppercase().as_str() {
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

#[cfg(feature = "test_hooks")]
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
#[cfg(feature = "test_hooks")]
const MAX_BUILD_DELAY_MS: u64 = 1000;

#[cfg(feature = "test_hooks")]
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
