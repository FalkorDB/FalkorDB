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
//!   `RESET` ([`mvcc_stats`]), as a flat `[name, count, ...]` array. `RESET` sets them to zero
//!   and replies `OK`. For concurrency tests: they check that a run reached what it is about.
//! - `INDEX_BUILD`: every native index build batch reads `batch` entities, then holds what it
//!   read `delay_ms` before it publishes, as a large batch's read would; `0 0` goes back to the
//!   builder's own sizing ([`online_build::set_test_sizing`]). For concurrency tests: a
//!   test-sized graph otherwise builds in one batch. It only slows builds; every size builds the
//!   same index. `delay_ms` is at most [`MAX_BUILD_DELAY_MS`], so a stray call slows builds
//!   but cannot stall them; like `GRAPH.CONFIG SET`, it is an operator's command, which ACLs
//!   can deny other users.
//!
//! `MVCC_STATS` and `INDEX_BUILD` are this instance's own state, so neither is replicated.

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

    match subcmd.to_uppercase().as_str() {
        "AUX" => debug_aux(ctx, args_iter),
        "MVCC_STATS" => debug_mvcc_stats(args_iter),
        "INDEX_BUILD" => debug_index_build(args_iter),
        "VBATCH" => {
            let mut a = args_iter;
            if let Some(v) = a.next() {
                let m: u8 = v.to_string_lossy().parse().unwrap_or(0);
                graph::index::falkordb::vector::BATCH_MODE
                    .store(m, std::sync::atomic::Ordering::Relaxed);
            }
            Ok(ValkeyValue::Integer(i64::from(
                graph::index::falkordb::vector::batch_mode(),
            )))
        }
        "VDEAD" => {
            let mut a = args_iter;
            if let Some(v) = a.next() {
                let m: u8 = v.to_string_lossy().parse().unwrap_or(1);
                graph::index::falkordb::vector::DEAD_MODE
                    .store(m, std::sync::atomic::Ordering::Relaxed);
            }
            Ok(ValkeyValue::Integer(i64::from(
                graph::index::falkordb::vector::dead_mode(),
            )))
        }
        // SPIKE R1: `GRAPH.DEBUG VMERGE [THREADS|K|TOMB n]` sets the merge's thread count, the
        // frozen-graph trigger K or the tombstone trigger (per mille of main) at run time; with
        // no argument, returns the three values in effect. A merge starts at the next commit.
        "VMERGE" => {
            use graph::index::falkordb::vector::w4;
            let mut a = args_iter;
            if let (Some(what), Some(v)) = (a.next(), a.next()) {
                let n: u64 = v.to_string_lossy().parse().unwrap_or(u64::MAX);
                let slot = match what.to_string_lossy().to_uppercase().as_str() {
                    "THREADS" => &w4::THREADS_SET,
                    "K" => &w4::K_SET,
                    "TOMB" => &w4::TOMB_SET,
                    _ => return Err(ValkeyError::Str("VMERGE THREADS|K|TOMB n")),
                };
                slot.store(n, std::sync::atomic::Ordering::Relaxed);
            }
            Ok(ValkeyValue::Array(vec![
                ValkeyValue::Integer(w4::threads() as i64),
                ValkeyValue::Integer(w4::k() as i64),
                ValkeyValue::Integer(i64::try_from(w4::tomb_permille()).unwrap_or(i64::MAX)),
            ]))
        }
        // SPIKE C1: `GRAPH.DEBUG VBUILD [SYNC|BATCHED|DELAY n]`: the old synchronous build, the
        // batched build on 1 thread, a sleep before the build publishes; returns the three.
        "VBUILD" => {
            use graph::index::falkordb::vector::c1;
            let mut a = args_iter;
            if let (Some(what), Some(v)) = (a.next(), a.next()) {
                let n: u64 = v.to_string_lossy().parse().unwrap_or(0);
                let slot = match what.to_string_lossy().to_uppercase().as_str() {
                    "SYNC" => &c1::SYNC_SET,
                    "BATCHED" => &c1::BATCHED_SET,
                    "DELAY" => &c1::DELAY_SET,
                    _ => return Err(ValkeyError::Str("VBUILD SYNC|BATCHED|DELAY n")),
                };
                slot.store(n, std::sync::atomic::Ordering::Relaxed);
            }
            Ok(ValkeyValue::Array(vec![
                ValkeyValue::Integer(i64::from(c1::sync())),
                ValkeyValue::Integer(i64::from(c1::batched())),
                ValkeyValue::Integer(i64::try_from(c1::DELAY_SET.load(std::sync::atomic::Ordering::Relaxed)).unwrap_or(0)),
            ]))
        }
        // SPIKE P1: `GRAPH.DEBUG VP1 [EARLY|STAMPS n]` sets the early-prefetch depth or the stamp
        // prefetch at run time; returns the two values in effect.
        "VP1" => {
            use graph::index::falkordb::vector::p1;
            let mut a = args_iter;
            if let (Some(what), Some(v)) = (a.next(), a.next()) {
                let n: u8 = v.to_string_lossy().parse().unwrap_or(0).min(254);
                let slot = match what.to_string_lossy().to_uppercase().as_str() {
                    "EARLY" => &p1::EARLY,
                    "STAMPS" => &p1::STAMPS,
                    _ => return Err(ValkeyError::Str("VP1 EARLY|STAMPS n")),
                };
                slot.store(n, std::sync::atomic::Ordering::Relaxed);
            }
            Ok(ValkeyValue::Array(vec![
                ValkeyValue::Integer(i64::from(p1::early())),
                ValkeyValue::Integer(i64::from(p1::stamps())),
            ]))
        }
        // SPIKE G2 CONTROL (never ours): `GRAPH.DEBUG VFLAT [n]` sets the diagnostic flat copy's
        // mode (0 off, 1 flat only, 2 store chain + flat data); returns the mode and whether the
        // copy is built.
        "VFLAT" => {
            use graph::index::falkordb::vector::g2;
            let mut a = args_iter;
            if let Some(v) = a.next() {
                let n: u8 = v.to_string_lossy().parse().unwrap_or(0).min(2);
                g2::MODE.store(n, std::sync::atomic::Ordering::Relaxed);
            }
            Ok(ValkeyValue::Array(vec![
                ValkeyValue::Integer(i64::from(g2::mode())),
                ValkeyValue::Integer(i64::from(g2::built())),
            ]))
        }
        "VMERGELOG" => Ok(ValkeyValue::Array(
            graph::index::falkordb::vector::w4::LOG
                .lock()
                .unwrap()
                .iter()
                .flat_map(|&(a, b, c)| [a, b, c])
                .map(|x| ValkeyValue::Integer(i64::try_from(x).unwrap_or(i64::MAX)))
                .collect(),
        )),
        // SPIKE MW: one JSON row per merge; `CLEAR` empties the log.
        "VMWLOG" => {
            let mut log = graph::index::falkordb::vector::mw::LOG.lock().unwrap();
            let mut a = args_iter;
            if a.next().is_some() {
                log.clear();
                return Ok(ValkeyValue::SimpleStringStatic("OK"));
            }
            Ok(ValkeyValue::Array(
                log.iter().map(|s| ValkeyValue::BulkString(s.clone())).collect(),
            ))
        }
        // SPIKE MF: one JSON row per fold step and per writer wait; `CLEAR` empties the log.
        "VFOLDLOG" => {
            let mut log = graph::index::falkordb::vector::fc::LOG.lock().unwrap();
            let mut a = args_iter;
            if let Some(v) = a.next() {
                // SPIKE MF: `VFOLDLOG FREEZE`: the next write's apply freezes a non-empty W
                // whatever its size (the driver's end of a phase); anything else clears the log.
                if v.to_string_lossy().eq_ignore_ascii_case("FREEZE") {
                    graph::index::falkordb::vector::fc::FORCE
                        .store(true, std::sync::atomic::Ordering::SeqCst);
                    return Ok(ValkeyValue::SimpleStringStatic("OK"));
                }
                // SPIKE WC: `VFOLDLOG DRAIN [OFF]`: merges take the first graph whatever its
                // size (the driver's end of ingest, to reach one graph).
                if v.to_string_lossy().eq_ignore_ascii_case("DRAIN") {
                    let on = !a.next().is_some_and(|x| x.to_string_lossy().eq_ignore_ascii_case("OFF"));
                    graph::index::falkordb::vector::wc::DRAIN
                        .store(on, std::sync::atomic::Ordering::SeqCst);
                    return Ok(ValkeyValue::SimpleStringStatic("OK"));
                }
                log.clear();
                return Ok(ValkeyValue::SimpleStringStatic("OK"));
            }
            Ok(ValkeyValue::Array(
                log.iter().map(|s| ValkeyValue::BulkString(s.clone())).collect(),
            ))
        }
        "VBUG" => {
            let mut a = args_iter;
            if let Some(v) = a.next() {
                let m: u8 = v.to_string_lossy().parse().unwrap_or(0);
                graph::index::falkordb::vector::w4::BUG
                    .store(m, std::sync::atomic::Ordering::Relaxed);
            }
            Ok(ValkeyValue::Integer(i64::from(
                graph::index::falkordb::vector::w4::bug(),
            )))
        }
        // SPIKE PL10: `GRAPH.DEBUG VIDS <graph>`: per native vector index of the graph's published
        // version, [index, frozen graphs, W live, main's live ids: count, sum, sum of squares,
        // mixed xor], to compare a replica's index with its master's after the drain.
        // SPIKE BP: `GRAPH.DEBUG VBP <graph>`: per native vector index of the graph's published
        // version, [key, entries not in main, the vector cap, frozen graphs, main live, W live].
        "VBP" => {
            use crate::graph_core::ThreadedGraph;
            use crate::redis_type::GRAPH_TYPE;
            use parking_lot::RwLock;
            use std::sync::Arc;
            let mut a = args_iter;
            let Some(name) = a.next() else {
                return Err(ValkeyError::Str("VBP <graph>"));
            };
            let key = ctx.open_key(&name);
            let Ok(Some(g)) = key.get_value::<Arc<RwLock<ThreadedGraph>>>(&GRAPH_TYPE) else {
                return Ok(ValkeyValue::Null);
            };
            let rows = g.read().graph.vector_bp_state();
            let int = |x: u64| ValkeyValue::Integer(i64::try_from(x).unwrap_or(i64::MAX));
            Ok(ValkeyValue::Array(
                rows.into_iter()
                    .map(|(k, v)| {
                        let mut out = vec![ValkeyValue::BulkString(k)];
                        out.extend(v.into_iter().map(int));
                        ValkeyValue::Array(out)
                    })
                    .collect(),
            ))
        }
        // SPIKE VE1: `GRAPH.DEBUG VE1 <graph>`: per vector store of the published version's node
        // attributes, [attribute, live, uppers, directories, leaves, requested bytes, class bytes].
        "VE1" => {
            use crate::graph_core::ThreadedGraph;
            use crate::redis_type::GRAPH_TYPE;
            use parking_lot::RwLock;
            use std::sync::Arc;
            let mut a = args_iter;
            let Some(name) = a.next() else {
                return Err(ValkeyError::Str("VE1 <graph>"));
            };
            let key = ctx.open_key(&name);
            let Ok(Some(g)) = key.get_value::<Arc<RwLock<ThreadedGraph>>>(&GRAPH_TYPE) else {
                return Ok(ValkeyValue::Null);
            };
            let rows = g.read().graph.vector_ve1_state();
            let int = |x: u64| ValkeyValue::Integer(i64::try_from(x).unwrap_or(i64::MAX));
            Ok(ValkeyValue::Array(
                rows.into_iter()
                    .map(|r| ValkeyValue::Array(r.into_iter().map(int).collect()))
                    .collect(),
            ))
        }
        "VIDS" => {
            use crate::graph_core::ThreadedGraph;
            use crate::redis_type::GRAPH_TYPE;
            use parking_lot::RwLock;
            use std::sync::Arc;
            let mut a = args_iter;
            let Some(name) = a.next() else {
                return Err(ValkeyError::Str("VIDS <graph>"));
            };
            let key = ctx.open_key(&name);
            let Ok(Some(g)) = key.get_value::<Arc<RwLock<ThreadedGraph>>>(&GRAPH_TYPE) else {
                return Ok(ValkeyValue::Null);
            };
            let rows = g.read().graph.vector_id_fingerprints();
            let int = |x: u64| ValkeyValue::Integer(x as i64);
            Ok(ValkeyValue::Array(
                rows.into_iter()
                    .map(|(k, frozen, w, (n, sum, sq, x))| {
                        ValkeyValue::Array(vec![
                            ValkeyValue::BulkString(k),
                            int(frozen),
                            int(w),
                            int(n),
                            int(sum),
                            int(sq),
                            int(x),
                        ])
                    })
                    .collect(),
            ))
        }
        "VSTATS" => {
            let mut a = args_iter;
            if a.next().is_some() {
                graph::index::falkordb::vector::w1::reset();
                graph::index::falkordb::vector::w4::reset();
                graph::index::falkordb::vector::p1::reset();
                graph::index::falkordb::vector::u1::reset();
                return Ok(ValkeyValue::SimpleStringStatic("OK"));
            }
            Ok(ValkeyValue::Array(
                graph::index::falkordb::vector::w1::snapshot()
                    .into_iter()
                    .chain(graph::index::falkordb::vector::w4::snapshot())
                    .chain(graph::index::falkordb::vector::c1::snapshot())
                    .chain(graph::index::falkordb::vector::w5::snapshot())
                    .chain(graph::index::falkordb::vector::p1::snapshot())
                    .chain(graph::index::falkordb::vector::u1::snapshot())
                    .chain(graph::index::falkordb::vector::mw::snapshot())
                    .chain(graph::index::falkordb::vector::fc::snapshot())
                    .chain(graph::index::falkordb::vector::pl::snapshot())
                    .chain(graph::index::falkordb::vector::pl9::snapshot())
                    .chain(graph::index::falkordb::vector::pl11::snapshot())
                    .chain(graph::index::falkordb::vector::bp::snapshot())
                    .flat_map(|(n, c)| {
                        [
                            ValkeyValue::SimpleStringStatic(n),
                            ValkeyValue::Integer(i64::try_from(c).unwrap_or(i64::MAX)),
                        ]
                    })
                    .collect(),
            ))
        }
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
    const USAGE: &str = "Usage: GRAPH.DEBUG INDEX_BUILD <batch> <delay_ms>, delay_ms at most 1000";
    let (Ok(batch), Ok(delay_ms), None) = (args.next_u64(), args.next_u64(), args.next()) else {
        return Err(ValkeyError::Str(USAGE));
    };
    if delay_ms > MAX_BUILD_DELAY_MS {
        return Err(ValkeyError::Str(USAGE));
    }
    let Ok(batch) = usize::try_from(batch) else {
        return Err(ValkeyError::Str(USAGE));
    };
    online_build::set_test_sizing(batch, delay_ms);
    Ok(ValkeyValue::SimpleStringStatic("OK"))
}
