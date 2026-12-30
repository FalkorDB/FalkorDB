//! `GRAPH.RECORD` command handler.
//!
//! Runs a query in recording mode and returns operator-level execution trace
//! data for debugging and testing.
//!
//! ## What is returned
//! ```text
//! [
//!   recorded operator outputs,
//!   plan structure + variable names
//! ]
//! ```
//!
//! Recording mode executes the normal planning/runtime path but captures
//! intermediate environments per operator index to help diagnose planning or
//! runtime mismatches.
//!
//! Like `GRAPH.QUERY`, execution happens on the thread pool with the client
//! blocked; the main thread only resolves (or creates) the graph key.

use crate::dispatch::{finishes_index_builds, must_run_inline};
use crate::graph_core::{abandon_write, finish_write};
use crate::query_session::QuerySession;
use crate::{
    config::{CONFIGURATION_CACHE_SIZE, CONFIGURATION_IMPORT_FOLDER},
    graph_core::{
        BlockedClient, ThreadedGraph, c_graph_key, c_graph_name, ffi, register_graph, up_to_nul,
    },
    graph_registry::KeyName,
    redis_type::{GRAPH_TYPE, wrong_type_compat},
    reply::reply_verbose_value,
};
use graph::{
    graph::graph::Plan,
    planner::IR,
    runtime::runtime::{GetVariables, QueryGraph, Runtime},
    thread_id::is_main_thread,
    threadpool::spawn,
};
use orx_tree::{Bfs, Collection, NodeRef};
use parking_lot::RwLock;
use std::{collections::HashSet, os::raw::c_char, sync::Arc};
use valkey_module::{Context, NextArg, ValkeyError, ValkeyResult, ValkeyString, ValkeyValue, raw};

#[inline]
fn record_mut(
    ctx: &Context,
    graph: &Arc<RwLock<ThreadedGraph>>,
    key_name: &KeyName,
    query: &str,
) -> ValkeyResult {
    // A recorded query may be a write, and it is a *real* write: run it under a real
    // session (per-graph lock, escalation at the first `Commit`, mutations into a
    // private MVCC version), then commit and replicate exactly like `GRAPH.QUERY`.
    // RECORD adds the operator trace to a normal write; it does not turn it into a dry
    // run, so effects land and reach replicas.
    //
    // Plain `begin`, for both callers. The background path needs escalation
    // re-authorized, since it commits long after Redis admitted the command. The inline
    // caller (MULTI / replication stream, on the main thread) reaches the same check but
    // returns early from it, because the main thread holds the GIL implicitly and there
    // is no window to re-check.
    //
    // A concurrent writer (`QuerySession::allow_concurrent_write`) only on the main thread.
    // One is refused at its publish when another writer published first, and must then run
    // again, as `execute_query_write` does; RECORD runs once, with its trace. On the main
    // thread nothing else can publish before it does, so it is never refused, and it need not
    // wait for the reads running on the graph. In the background it keeps the write lock from
    // its first `Commit` and finds a stale version there instead.
    let session = QuerySession::begin(graph);
    let Plan {
        plan, parameters, ..
    } = session
        .with_graph(|tg| tg.graph.read().get_plan(query))
        .map_err(ValkeyError::String)?;
    let is_write = plan.iter().any(|n| {
        matches!(
            n,
            IR::Commit | IR::CreateIndex { .. } | IR::DropIndex { .. }
        )
    });
    // Index DDL changes the indexes every version shares, so it always takes the lock.
    if is_write
        && is_main_thread()
        && !plan
            .iter()
            .any(|n| matches!(n, IR::CreateIndex { .. } | IR::DropIndex { .. }))
    {
        session.allow_concurrent_write();
    }
    // Writes build a private version instead of mutating the published one in
    // place (checked against the published graph when the query escalates);
    // reads run on the committed snapshot.
    let g: QueryGraph = if is_write {
        session.write_version().into()
    } else {
        session.with_graph(|tg| tg.graph.read()).into()
    };
    let runtime = Runtime::new(
        g,
        parameters,
        plan.clone(),
        true,
        (*CONFIGURATION_IMPORT_FOLDER.lock(ctx)).clone(),
        -1,
        false,
        None,
        0,
        None,
        &session,
    );
    runtime.finish_index_builds.set(finishes_index_builds(ctx));
    let outcome = runtime.query();
    if is_write {
        // Deliberately the same two paths `GRAPH.QUERY` takes: RECORD adds an
        // operator trace to a real write, it does not change how one is published
        // or how a failed one is undone.
        match &outcome {
            Err(_) => abandon_write(&session, &runtime),
            Ok(result) => {
                // Refused because no key holds the graph any more: undone like a
                // failed write. Every operator succeeded, so the trace alone would
                // read as a committed write; end it with `GRAPH.QUERY`'s error on
                // the root, as when the same refusal comes at escalation (the
                // write is then an `Err` outcome whose error the root records).
                if let Err(abort) = finish_write(&session, ctx, key_name, &runtime, &result.stats) {
                    abandon_write(&session, &runtime);
                    if let Some(root) = plan.root().indices::<Bfs>().next() {
                        runtime
                            .record
                            .borrow_mut()
                            .push((root, Err(abort.to_string())));
                    }
                }
            }
        }
    }
    let ids = plan.root().indices::<Bfs>().collect::<Vec<_>>();
    raw::reply_with_array(ctx.ctx, 2);
    raw::reply_with_array(ctx.ctx, runtime.record.borrow().len() as _);
    for (idx, res) in runtime.record.borrow().iter() {
        raw::reply_with_array(ctx.ctx, 3);
        raw::reply_with_long_long(ctx.ctx, ids.iter().position(|id| *id == *idx).unwrap() as _);
        match res {
            Err(err) => {
                raw::reply_with_long_long(ctx.ctx, 0);
                raw::reply_with_string_buffer(ctx.ctx, err.as_ptr().cast::<c_char>(), err.len());
            }
            Ok(row) => {
                raw::reply_with_long_long(ctx.ctx, 1);
                let vars = plan.node(*idx).get_variables();
                raw::reply_with_array(ctx.ctx, vars.len() as _);
                for name in &vars {
                    if row.is_bound_by_id(name.id) {
                        match row.get_by_id(name.id) {
                            None => {
                                raw::reply_with_null(ctx.ctx);
                            }
                            Some(value) => {
                                reply_verbose_value(ctx, &runtime, value);
                            }
                        }
                    } else {
                        raw::reply_with_null(ctx.ctx);
                    }
                }
            }
        }
    }
    drop(runtime);

    raw::reply_with_array(ctx.ctx, ids.len() as _);
    for idx in plan.root().indices::<Bfs>() {
        raw::reply_with_array(ctx.ctx, 4);
        raw::reply_with_long_long(ctx.ctx, ids.iter().position(|id| *id == idx).unwrap() as _);
        match plan.node(idx).parent() {
            Some(parent_idx) => {
                raw::reply_with_long_long(
                    ctx.ctx,
                    ids.iter().position(|id| *id == parent_idx.idx()).unwrap() as _,
                );
            }
            None => {
                raw::reply_with_null(ctx.ctx);
            }
        }
        let node = plan.node(idx).data().to_string();
        raw::reply_with_string_buffer(ctx.ctx, node.as_ptr().cast::<c_char>(), node.len());
        let vars = plan.node(idx).get_variables();
        raw::reply_with_array(ctx.ctx, vars.len() as _);
        // The display form keeps unnamed variables distinct (`as_str` is `?`
        // for all of them); a user may still backquote an unnamed entity's
        // display name, so a repeated label gets the variable's id appended
        // and a recording's bindings never share a key.
        let mut labels = HashSet::new();
        for var in vars {
            let mut label = var.to_string();
            if !labels.insert(label.clone()) {
                label = format!("{label}#{}", var.id);
                labels.insert(label.clone());
            }
            raw::reply_with_string_buffer(ctx.ctx, label.as_ptr().cast::<c_char>(), label.len());
        }
    }
    Ok(ValkeyValue::NoReply)
}

pub fn graph_record(
    ctx: &Context,
    args: Vec<ValkeyString>,
) -> ValkeyResult {
    let mut args = args.into_iter().skip(1);
    let key_str = args.next_arg()?;
    // C ends the query at its first NUL byte; see `up_to_nul`.
    let query = up_to_nul(args.next_str()?);

    let key = ctx.open_key_writable(&key_str)?;

    // `key_name` is the key the graph lives at, not C's name for it — see `graph_query`.
    // An existing graph is at the key the command named; one created here lands at the
    // key C rebuilds from the name.
    let (graph, key_name): (Arc<RwLock<ThreadedGraph>>, KeyName) = if let Some(graph) = key
        .get_value::<Arc<RwLock<ThreadedGraph>>>(&GRAPH_TYPE)
        .map_err(wrong_type_compat)?
    {
        (graph.clone(), KeyName::new(key_str.as_slice()))
    } else {
        let name = c_graph_name(&key_str);
        let graph = Arc::new(RwLock::new(ThreadedGraph::new(
            *CONFIGURATION_CACHE_SIZE.lock(ctx) as usize,
            &name,
        )));
        // Stored under C's key, as GRAPH.QUERY does — see `c_graph_key`.
        let created_at = c_graph_key(ctx, &key_str);
        let create_key = ctx.open_key_writable(&created_at)?;
        create_key
            .set_value(&GRAPH_TYPE, graph.clone())
            .map_err(wrong_type_compat)?;
        let key_name = KeyName::new(created_at.as_slice());
        register_graph(ctx, key_name.clone(), graph.clone());
        (graph, key_name)
    };

    // Contexts that cannot block run inline — same rules as GRAPH.QUERY, see
    // `must_run_inline`.
    if must_run_inline(ctx) {
        return record_mut(ctx, &graph, &key_name, query);
    }

    // Run on the thread pool like GRAPH.QUERY. Executing on the main thread
    // deadlocks the server: the handler holds the GIL while waiting for the
    // ThreadedGraph read lock, while a committing write query holds the
    // write lock and waits for the GIL.
    let bc = unsafe { BlockedClient::new(ctx.ctx) };
    let query: Arc<str> = Arc::from(query);
    spawn(
        move || {
            let ctx = unsafe { ffi::get_thread_safe_context(bc.inner) };
            let ctx = Context::new(ctx);
            if let Err(err) = record_mut(&ctx, &graph, &key_name, &query) {
                let cerr = ffi::sanitise_error(err.to_string());
                unsafe { ffi::reply_error(ctx.ctx, cerr.as_ptr()) };
            }
            drop(bc);
            unsafe { ffi::free_thread_safe_context(ctx.ctx) };
        },
        None,
    );

    ValkeyResult::Ok(ValkeyValue::NoReply)
}
