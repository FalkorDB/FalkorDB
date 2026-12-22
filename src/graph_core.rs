//! Core graph execution and concurrency primitives.
//!
//! This module owns the execution model used by Redis command handlers.
//!
//! ## Concurrency model
//! ```text
//! Client query
//!    |
//!    v
//! query_mut -> threadpool worker
//!    |
//!    +--> execute_query() detects write IR?
//!            |
//!            +-- no --> run on MVCC read snapshot (parallel reads)
//!            |
//!            +-- yes -> enqueue blocked client + query
//!                        |
//!                        v
//!                  process_write_queued_query()
//!                        |
//!                        +--> single writer loop
//!                              +--> execute_query_write()
//!                              +--> commit() on success / drop the fork on error
//! ```
//!
//! The key design goal is predictable write ordering with high read throughput.
//! Reads are lock-light and concurrent; writes are serialized through an explicit
//! queue guarded by `write_loop`. On a graph with no Fulltext or Vector index a queued
//! write also runs beside the reads, and takes the GIL only to publish its version
//! (see `crate::query_session`). Every query runs under a
//! [`crate::query_session::QuerySession`], which owns its locks and documents the
//! reader→writer protocol.

use crate::{
    config::{
        CONFIGURATION_IMPORT_FOLDER, MAX_QUEUED_QUERIES, QUERY_MEM_CAPACITY, RESULTSET_SIZE,
        TIMEOUT, TIMEOUT_DEFAULT, TIMEOUT_MAX,
    },
    reply::{ReplyFormat, reply_query},
    slow_log::SlowLog,
    telemetry,
};
use crossfire::{
    MTx, Rx,
    mpsc::{List, unbounded_blocking},
};
use graph::index::falkordb::online_build::BuildHost;
use graph::mvcc_stats::{self, Event};
use graph::{
    effects::payload::take_effects_buffer,
    effects::{EffectsBuffer, ReplicationSink},
    graph::{
        graph::Plan,
        mvcc_graph::{CommitError, MvccGraph},
    },
    planner::IR,
    runtime::runtime::{QueryStatistics, Runtime},
    thread_id::is_main_thread,
    threadpool::{QueueSlot, spawn},
};
use orx_tree::{Collection, Dfs, DynTree, NodeRef};
use parking_lot::RwLock;
use std::{
    convert::Infallible,
    os::raw::{c_char, c_void},
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    },
    time::{Duration, Instant},
};
use valkey_module::logging::{ValkeyLogLevel, log_warning};
use valkey_module::{
    Context, ContextFlags, ValkeyError, ValkeyResult, ValkeyString, ValkeyValue, raw,
};

use crate::allocator::{
    current_thread_usage, disable_tracking, enable_tracking, net_thread_usage, reset_counter,
};
use crate::dispatch::{logs_telemetry, must_run_inline};
use crate::divergence_guard;
use crate::graph_registry::{DbKey, GraphRegistry, KeyName};
use crate::query_session::{QuerySession, WriteAbort, WriterGate};
use crate::query_session::{hold_gil, holds_gil};
use crate::redis_type::key_holds_graph;

/// The prefix of `s` before its first NUL byte, or all of `s` if it holds none.
///
/// This is the whole of C's NUL handling, in one place. C reads both the graph name and
/// the query text out of a `RedisModuleString` with the length discarded
/// (`RM_StringPtrLen(x, NULL)`) and treats what it gets as a C string from there on, so
/// a NUL simply ends the value: the query `RETURN 1\0<anything>` runs as `RETURN 1`, and
/// a graph addressed as `a\0b` is named `a`. Truncating the same way is what keeps the
/// two engines answering alike, and it is also what keeps a NUL out of the `CString`
/// conversions that used to abort the process (#2490).
#[must_use]
pub fn up_to_nul(s: &str) -> &str {
    s.find('\0').map_or(s, |end| &s[..end])
}

/// [`up_to_nul`] of a key's bytes, which need not be text.
#[must_use]
pub fn bytes_up_to_nul(bytes: &[u8]) -> &[u8] {
    let end = bytes.iter().position(|b| *b == 0).unwrap_or(bytes.len());
    &bytes[..end]
}

/// The graph name the C engine would see for `key`: [`up_to_nul`] of its bytes.
///
/// C `rm_strdup`s this name into the `GraphContext`, and everything downstream sees only
/// it — the registry, the `telemetry{%s}` stream name, and every reply that names a
/// graph or a schema.
///
/// Note that this is the *name*, not the key the command addressed: C looks a graph up
/// by the full key bytes and only rebuilds a key from the name when it creates one.
/// See [`c_graph_key`].
#[must_use]
pub fn c_graph_name(key: &ValkeyString) -> String {
    up_to_nul(&key.to_string_lossy()).to_owned()
}

/// The Redis key C stores a *newly created* graph under: [`c_graph_name`], rebuilt into
/// a key name. Identical to `key` unless it holds a NUL.
///
/// This is `GraphContext_SetKey`, which opens
/// `RM_CreateString(gc->graph_name, strlen(gc->graph_name))` rather than the key the
/// command named. C is genuinely asymmetric here — it looks a graph up by the full key
/// bytes but stores a new one under the truncated name — so a graph asked for as
/// `a\0b` lands at key `a`, is not found by a later lookup of `a\0b`, and is replaced
/// by whatever the next create under that name produces. Reproduced deliberately: the
/// point of this path is that both engines answer the same thing.
#[must_use]
pub fn c_graph_key(
    ctx: &Context,
    key: &ValkeyString,
) -> ValkeyString {
    // Built from the bytes, not from `c_graph_name`: a Redis key name is binary and
    // need not be UTF-8 (`test_binary_key_name_scan_skip` keeps a graph under
    // `\xc3\x28...`), so rebuilding it through a lossy `String` would replace those
    // bytes and store the graph under a key nobody can address. Truncation is the only
    // difference this is allowed to make.
    ValkeyString::create_from_slice(ctx.get_raw(), bytes_up_to_nul(key.as_slice()))
}

/// The identity of a graph: the address of its shared state, which no other live
/// graph can have.
#[must_use]
pub fn graph_id(arc: &Arc<RwLock<ThreadedGraph>>) -> usize {
    arc.data_ptr() as usize
}

/// Global registry of every graph in the keyspace, by the key it is at.
///
/// Used by the pthread_atfork prepare handler to sync all GraphBLAS matrices
/// before fork, preventing deadlocks in the BGSAVE child process, as the writer
/// guard ([`graph_is_registered`]), and as the module's index of where each graph
/// lives (the RDB virtual-key builder, telemetry, constraint promotion).
///
/// Keyed by database and exact key bytes, as the keyspace is: a name alone only
/// identifies a key within one database, so two graphs at the same name in different
/// databases displaced each other when the name was the key (#2782). Kept current by
/// the `RENAME`, `MOVE` and `SWAPDB` notifications, by `graph_free`, and by the
/// `FlushDB` event ([`unregister_flushed_graphs`]).
///
/// It can still list a graph whose key is gone in one case: Redis deletes the keys of
/// a hash slot that migrated away in the background, and frees their values when that
/// gets to them, with no event before. So whatever must not act on such a graph asks
/// the keyspace too, with [`key_holds_graph`].
pub static GRAPH_REGISTRY: std::sync::LazyLock<
    parking_lot::Mutex<GraphRegistry<Arc<RwLock<ThreadedGraph>>>>,
> = std::sync::LazyLock::new(|| parking_lot::Mutex::new(GraphRegistry::default()));

/// The logical database `ctx` has selected.
#[must_use]
pub fn selected_db(ctx: &Context) -> i32 {
    unsafe { raw::RedisModule_GetSelectedDb.unwrap()(ctx.ctx) }
}

/// Select database `db` on `ctx`; whether the server accepted it. On a refusal `ctx`
/// stays on the database it was on.
///
/// The selection outlives the call, which matters only on the context of a command:
/// its client is the user's, and [`RestoreDb`] puts that back. Every other context has
/// a client of its own that the server resets or frees with it, or, for a keyspace
/// callback on Valkey, puts back itself (valkey-io/valkey#4024).
///
/// # Safety
/// `ctx` must be a live module context, and the GIL must be held.
#[must_use]
pub unsafe fn select_db(
    ctx: *mut raw::RedisModuleCtx,
    db: i32,
) -> bool {
    unsafe { raw::RedisModule_SelectDb.unwrap()(ctx, db) == raw::REDISMODULE_OK as i32 }
}

/// Switches a context back to the database it had selected when this was made, when
/// dropped: on every return path of the scope that holds it. (Not on a panic: the
/// module's panic hook exits the process, so no unwinding reaches the guard.)
///
/// For code a command can reach, see [`select_db`].
pub struct RestoreDb {
    ctx: *mut raw::RedisModuleCtx,
    db: i32,
}

impl RestoreDb {
    /// # Safety
    /// `ctx` must be a live module context for as long as the guard is.
    pub unsafe fn of(ctx: *mut raw::RedisModuleCtx) -> Self {
        Self {
            ctx,
            db: unsafe { raw::RedisModule_GetSelectedDb.unwrap()(ctx) },
        }
    }
}

impl Drop for RestoreDb {
    fn drop(&mut self) {
        // The database was selected before, so it exists.
        let _ = unsafe { select_db(self.ctx, self.db) };
    }
}

/// Record that `arc` now lives at key `name` of the database `ctx` has selected.
pub fn register_graph(
    ctx: &Context,
    name: KeyName,
    arc: Arc<RwLock<ThreadedGraph>>,
) {
    register_graph_at(selected_db(ctx), name, arc);
}

/// Record that `arc` now lives at key `name` of database `db`.
///
/// A graph already registered is moved. One registered at that key before is no longer
/// in the keyspace: the server has replaced it there, or is about to.
pub fn register_graph_at(
    db: i32,
    name: KeyName,
    arc: Arc<RwLock<ThreadedGraph>>,
) {
    let id = graph_id(&arc);
    let displaced = GRAPH_REGISTRY.lock().insert((db, name), id, arc);
    drop_elsewhere(displaced);
}

/// Drop graph handles on a thread of their own. Any of them can be the last one on its
/// graph, and freeing a large graph and its indexes is slow.
fn drop_elsewhere(graphs: impl IntoIterator<Item = Arc<RwLock<ThreadedGraph>>>) {
    let last: Vec<_> = graphs
        .into_iter()
        .filter(|graph| Arc::strong_count(graph) == 1)
        .collect();
    if !last.is_empty() {
        std::thread::spawn(move || drop(last));
    }
}

/// A flush of database `db` (every one, for `None`) has started: its graphs have left
/// the keyspace.
///
/// Not left to `graph_free`, which an asynchronous flush (`FLUSHALL ASYNC`, and a plain
/// `FLUSHALL` on Valkey and Redis 8) calls on the lazy-free thread, when that gets to
/// it. Until then the registry listed graphs no key held, beside the ones created at
/// the same keys since.
///
/// Their telemetry streams are not queued for deletion: each is flushed with its graph,
/// and a flush is how `DEBUG RELOAD` and a replica's full sync make room for the
/// dataset they load next, whose keys have the same names.
pub fn unregister_flushed_graphs(db: Option<i32>) {
    let flushed = GRAPH_REGISTRY.lock().flush(db);
    drop_elsewhere(flushed);
}

/// True if `arc` is still the graph registered under some Redis key.
///
/// A query that has just escalated to writer mode checks this before mutating, and
/// **aborts** if it fails — mirroring C's `QueryCtx_AcquireWriteLock`, which re-opens
/// the key under WRITE and raises a runtime exception when the key is empty, is not a
/// graph, or holds a *different* value than the one the query started on (our
/// identity lookup is that third check).
///
/// Aborting rather than committing-and-discarding is required, not just tidy: the
/// write would still be replicated, and a replica's `GRAPH.EFFECT` handler *creates* a
/// graph when the key is missing, so it would resurrect a key the primary no longer
/// has — a diverged replica.
///
/// One check is enough. The exposed window is exactly [release read lock → take GIL],
/// because every path that removes a key (`GRAPH.DELETE`, `FLUSHALL`, overwrite,
/// expiry) runs inline on the main thread, which cannot execute a command callback
/// while this query holds the GIL.
pub fn graph_is_registered(arc: &Arc<RwLock<ThreadedGraph>>) -> bool {
    GRAPH_REGISTRY.lock().key_of(graph_id(arc)).is_some()
}

/// The key a write on `graph` is published under, or why it must not be
/// published.
///
/// A queued write is admitted on the main thread under the key the client named,
/// and commits later, from a worker. By then that key may no longer hold the graph,
/// and [`graph_is_registered`] cannot tell where it went, nor that the server deleted
/// it in the background (see [`GRAPH_REGISTRY`]). So this asks the keyspace, under the
/// GIL the write holds until it has committed and replicated:
///
/// * the admitted key still holds the graph: that key;
/// * the graph was renamed: the key it lives at now. Replicated under the admitted
///   key instead, the write went to a key the replica no longer had, and
///   `GRAPH.EFFECT` created a graph there: the master kept `b` with the write, the
///   replica kept `a` with it and `b` without. C follows the rename;
/// * no key holds it: [`WriteAbort::GraphUnregistered`]. Committed anyway, the write
///   was answered OK into a graph no key held, and its payload resurrected the key
///   on the replica. C refuses it ("Encountered an empty key").
///
/// `GRAPH.BULK` asks the same question of a batch it built on a worker, and of a
/// failed `BEGIN` batch before taking its graph back out of the keyspace.
pub fn key_of_write(
    ctx: &Context,
    graph: &Arc<RwLock<ThreadedGraph>>,
    admitted: &KeyName,
) -> Result<KeyName, WriteAbort> {
    // An inline command runs in one main-thread turn, so nothing can have moved its
    // key — and a graph it is creating is stored at its key only after it returns.
    if is_main_thread() || key_holds_graph(ctx, admitted.as_bytes(), graph) {
        return Ok(admitted.clone());
    }
    // Only a key of the database `ctx` is in counts: the write is replicated into it,
    // so a graph that a `MOVE` or `SWAPDB` took to another database is not where this
    // write can be published, whatever its key there is called.
    match registered_location(graph) {
        Some((db, name))
            if db == selected_db(ctx) && key_holds_graph(ctx, name.as_bytes(), graph) =>
        {
            Ok(name)
        }
        _ => Err(WriteAbort::GraphUnregistered),
    }
}

/// The database and key `arc` is registered at, if it is registered.
pub fn registered_location(arc: &Arc<RwLock<ThreadedGraph>>) -> Option<DbKey> {
    GRAPH_REGISTRY.lock().key_of(graph_id(arc)).cloned()
}

/// Whether a registered graph of database `db` has the telemetry stream a graph at key
/// `name` has.
///
/// A stream is named after the graph's key up to its first NUL, so `g` and `g\0tail`
/// (which a `RENAME` can make) share `telemetry{g}`. A stream cannot be told to belong
/// to the graph that moved rather than to the one that stayed, so cleanup leaves it.
pub fn name_is_shared(
    db: i32,
    name: &KeyName,
) -> bool {
    let stem = bytes_up_to_nul(name.as_bytes());
    GRAPH_REGISTRY
        .lock()
        .iter()
        .any(|((d, n), _)| *d == db && bytes_up_to_nul(n.as_bytes()) == stem)
}

/// Move the registry entry of the graph identified by `id` to key `name` of `db`,
/// returning where it was. `None` for a graph that is not registered.
pub fn relocate_graph(
    id: usize,
    db: i32,
    name: KeyName,
) -> Option<DbKey> {
    let moved = GRAPH_REGISTRY.lock().relocate(id, (db, name));
    let (old, displaced) = moved?;
    drop_elsewhere(displaced);
    Some(old)
}

/// `SWAPDB a b`: every graph in `a` is now in `b`, and the other way round.
pub fn swap_graph_dbs(
    a: i32,
    b: i32,
) {
    GRAPH_REGISTRY.lock().swap_dbs(a, b);
}

pub struct WriteMessage {
    pub bc: BlockedClient,
    pub query: Arc<str>,
    pub format: ReplyFormat,
    pub cached: bool,
    pub key_name: KeyName,
    pub timeout: Option<i64>,
    pub received_at: i64,
    pub enqueue_instant: Instant,
    pub waiting_id: u64,
    /// The query's admission slot, released when the drainer dequeues it — so
    /// writes waiting here count against `MAX_QUEUED_QUERIES` exactly like jobs
    /// waiting in the pool queue. Dropped with the message on every other path
    /// (a failed send, a graph freed with writes still queued).
    pub slot: Option<QueueSlot>,
    /// True if this is a GRAPH.PROFILE write: execute with profiling enabled and
    /// reply with the profile tree instead of the result set. Otherwise handled
    /// exactly like a GRAPH.QUERY write — same locking, commit and effects
    /// replication, so a profiled write does not diverge from replicas.
    pub profile: bool,
}

/// What `commit_and_replicate` needs to publish a finished write.
struct WriteQueryOk {
    effects_buffer: Option<EffectsBuffer>,
    /// The write changed data: an entity, a property, a label on an entity, or
    /// an index, as the graph stands once it is done. One that did not, but
    /// registered names or created entities it deleted again, is not published
    /// (see `commit_and_replicate`).
    modified: bool,
}

impl WriteQueryOk {
    /// Everything a finished write hands to `commit_and_replicate`, derived in
    /// one place from the runtime that produced it.
    ///
    /// Both executors — `GRAPH.QUERY` and `GRAPH.RECORD`, which is a real write
    /// and replicates like one — used to assemble this by hand, which meant two
    /// copies of the "did this change anything" predicate.
    fn new(
        runtime: &Runtime,
        stats: &QueryStatistics,
    ) -> Self {
        Self {
            effects_buffer: take_effects_buffer(runtime),
            // `net_effects` as well as the counters: a query can replicate an
            // effect without moving any of them — index DDL does.
            //
            // Net of what the write undid itself (#2946). Not `effects_count`,
            // which also counts the entities a segment created and deleted
            // again; not `labels_removed`, which also counts a label add a
            // REMOVE cancelled; and not `labels_added`, which counts labels new
            // to the schema, registered by naming them even where no entity
            // gets one (`OPTIONAL MATCH (n:Nope) SET n:L`). A label that did
            // reach or leave an entity is in `net_effects`.
            modified: stats.nodes_created > 0
                || stats.nodes_deleted > 0
                || stats.relationships_created > 0
                || stats.relationships_deleted > 0
                || stats.properties_set > 0
                || stats.properties_removed > 0
                || stats.indexes_created > 0
                || stats.indexes_dropped > 0
                || runtime.net_effects.get() > 0,
        }
    }
}

/// Result from a read-path `execute_query` call, surfacing timing metadata
/// needed for telemetry.
pub struct ReadQueryResult {
    pub is_write: bool,
    pub cached: bool,
    pub execution_time_ms: f64,
    pub params_offset: usize,
    pub timed_out: bool,
}

/// Outcome of the GRAPH.PROFILE read/detect phase (`execute_profile`).
pub enum ProfileDetect {
    /// Read query — it was profiled and the reply was already sent on this path.
    ReadReplied,
    /// Write query — must run through the write queue like GRAPH.QUERY. The
    /// reply is the profile tree, emitted by `execute_query_write` in profile
    /// mode.
    Write,
}

/// Safe wrappers over Redis module FFI function pointers.
///
/// Redis guarantees these pointers are non-null after `RedisModule_Init` succeeds.
/// Centralising the `.expect()` here documents that invariant in one place and
/// keeps call sites free of `unwrap()` noise.
pub mod ffi {
    use std::ffi::{CStr, CString};
    use std::os::raw::c_char;
    use std::ptr::null_mut;
    use valkey_module::raw;

    const MSG: &str = "Redis module FFI pointer not initialised (call RedisModule_Init first)";

    /// Wrap a user error string into a `CString`, replacing any NUL bytes so
    /// malformed strings never crash the module. NUL is extremely unlikely in
    /// practice but must be handled because `CString::new` rejects it.
    pub fn sanitise_error(err: impl Into<Vec<u8>>) -> CString {
        let mut bytes = err.into();
        for b in &mut bytes {
            if *b == 0 {
                *b = b' ';
            }
        }
        // Safety: we just stripped all interior NULs.
        CString::new(bytes).expect("interior NULs were sanitised above")
    }

    /// Block the calling client; returns the opaque blocked-client handle.
    ///
    /// # Safety
    /// `ctx` must be a valid Redis module context for the active command.
    pub unsafe fn block_client(
        ctx: *mut raw::RedisModuleCtx
    ) -> *mut raw::RedisModuleBlockedClient {
        let f = unsafe { raw::RedisModule_BlockClient }.expect(MSG);
        unsafe { f(ctx, None, None, None, 0) }
    }

    /// Unblock a client previously returned from [`block_client`].
    ///
    /// # Safety
    /// `bc` must be a valid pointer returned by `RedisModule_BlockClient`.
    pub unsafe fn unblock_client(bc: *mut raw::RedisModuleBlockedClient) {
        let f = unsafe { raw::RedisModule_UnblockClient }.expect(MSG);
        unsafe { f(bc, null_mut()) };
    }

    /// Obtain a thread-safe context bound to `bc`.
    ///
    /// # Safety
    /// `bc` must be a valid blocked-client handle.
    pub unsafe fn get_thread_safe_context(
        bc: *mut raw::RedisModuleBlockedClient
    ) -> *mut raw::RedisModuleCtx {
        let f = unsafe { raw::RedisModule_GetThreadSafeContext }.expect(MSG);
        unsafe { f(bc) }
    }

    /// Free a thread-safe context obtained from [`get_thread_safe_context`].
    ///
    /// # Safety
    /// `ctx` must be a valid thread-safe context.
    pub unsafe fn free_thread_safe_context(ctx: *mut raw::RedisModuleCtx) {
        let f = unsafe { raw::RedisModule_FreeThreadSafeContext }.expect(MSG);
        unsafe { f(ctx) };
    }

    /// Reply to the client with a NUL-terminated error string.
    ///
    /// # Safety
    /// `ctx` must be a valid reply context; `err` must outlive the call.
    pub unsafe fn reply_error(
        ctx: *mut raw::RedisModuleCtx,
        err: *const c_char,
    ) {
        raw::reply_with_error(ctx, err);
    }

    // NOTE: the GIL itself (`RedisModule_ThreadSafeContextLock` / `…Unlock`) is
    // deliberately *not* wrapped here. It is private to `crate::query_session`, whose
    // `QuerySession` and `hold_gil` are the only ways to take it, so the ordering rule
    // (global → per-graph → indexer, issue #726) cannot be bypassed.

    /// Mark `key_name` as modified so `WATCH` clients are notified. Must be
    /// called with the GIL held (see [`lock_thread_safe_ctx`]).
    ///
    /// # Safety
    /// `ctx` must be a valid Redis module context with the GIL held.
    pub unsafe fn signal_modified_key(
        ctx: *mut raw::RedisModuleCtx,
        key_name: &[u8],
    ) {
        let create = unsafe { raw::RedisModule_CreateString }.expect(MSG);
        let signal = unsafe { raw::RedisModule_SignalModifiedKey }.expect(MSG);
        let free = unsafe { raw::RedisModule_FreeString }.expect(MSG);
        unsafe {
            let rstr = create(ctx, key_name.as_ptr().cast(), key_name.len());
            signal(ctx, rstr);
            free(ctx, rstr);
        }
    }

    /// Yield execution back to Redis so it can serve other clients (e.g. PING)
    /// during long-running commands.
    ///
    /// `flags`: `REDISMODULE_YIELD_FLAG_NONE` (1) or `REDISMODULE_YIELD_FLAG_CLIENTS` (2).
    /// `busy_reply`: optional busy reply string (null pointer for default).
    ///
    /// # Safety
    /// `ctx` must be a valid Redis module context for the active command.
    pub unsafe fn yield_ctx(
        ctx: *mut raw::RedisModuleCtx,
        flags: i32,
    ) {
        let f = unsafe { raw::RedisModule_Yield }.expect(MSG);
        unsafe { f(ctx, flags, null_mut::<c_char>()) };
    }

    /// `REDISMODULE_YIELD_FLAG_CLIENTS` — allow Redis to process client
    /// commands (including PING) while we yield.
    pub const YIELD_FLAG_CLIENTS: i32 = 1 << 1;

    /// Start measuring the time a blocked client is waiting. This enables
    /// Redis to record the command in its own slowlog and latency reporting.
    ///
    /// # Safety
    /// `bc` must be a valid blocked-client handle.
    pub unsafe fn measure_time_start(bc: *mut raw::RedisModuleBlockedClient) {
        if let Some(f) = unsafe { raw::RedisModule_BlockedClientMeasureTimeStart } {
            unsafe { f(bc) };
        }
    }

    /// Stop measuring the time for a blocked client.
    ///
    /// # Safety
    /// `bc` must be a valid blocked-client handle.
    pub unsafe fn measure_time_end(bc: *mut raw::RedisModuleBlockedClient) {
        if let Some(f) = unsafe { raw::RedisModule_BlockedClientMeasureTimeEnd } {
            unsafe { f(bc) };
        }
    }

    /// Take an owned reference on `s`, independent of any command context.
    ///
    /// A NULL context is deliberate: `RM_HoldString` only registers the string in a
    /// context's auto-memory when one is passed, and such a string is freed when that
    /// command's context is destroyed — i.e. out from under a worker thread still
    /// holding it. With NULL the caller owns the reference and must
    /// [`free_string`] it.
    ///
    /// # Safety
    /// `s` must be a valid `RedisModuleString`, and the GIL must be held (the main
    /// thread holds it implicitly inside a command).
    pub unsafe fn hold_string(s: *mut raw::RedisModuleString) -> *mut raw::RedisModuleString {
        let f = unsafe { raw::RedisModule_HoldString }.expect(MSG);
        unsafe { f(null_mut(), s) }
    }

    /// Release a reference taken by [`hold_string`].
    ///
    /// # Safety
    /// `s` must have come from [`hold_string`] and not been freed already. The GIL
    /// must be held: these strings originate from client command arguments, and
    /// Redis requires the GIL for any access to those.
    pub unsafe fn free_string(s: *mut raw::RedisModuleString) {
        let f = unsafe { raw::RedisModule_FreeString }.expect(MSG);
        unsafe { f(null_mut(), s) };
    }

    /// Trim a held string's spare allocation.
    ///
    /// Mandatory, not an optimisation, for any string a background thread will
    /// reference: Redis may auto-trim retained strings when the command returns, and
    /// its own docs call that auto-trim "not thread safe … could result with data
    /// corruption" if a worker touches the string concurrently. Trimming up front
    /// leaves nothing for the auto-trim to do.
    ///
    /// # Safety
    /// `s` must be a valid string held by the caller, with the GIL held.
    pub unsafe fn trim_string_allocation(s: *mut raw::RedisModuleString) {
        let f = unsafe { raw::RedisModule_TrimStringAllocation }.expect(MSG);
        unsafe { f(s) };
    }

    /// Replicate `cmd` with a pre-built argument vector.
    ///
    /// Unlike `Context::replicate`, this does *not* build new strings from byte
    /// slices — `argv` is propagated by reference (Redis increments each refcount),
    /// so a large payload is not duplicated. `RM_Replicate`'s `"v"` format takes the
    /// vector and its length.
    ///
    /// # Safety
    /// `ctx` must be a valid module context and every entry of `argv` a valid string.
    /// The GIL must be held: propagation is flushed when it is released.
    pub unsafe fn replicate_argv(
        ctx: *mut raw::RedisModuleCtx,
        cmd: &CStr,
        argv: &[*mut raw::RedisModuleString],
    ) {
        const FMT: &[u8] = b"v\0";
        let f = unsafe { raw::RedisModule_Replicate }.expect(MSG);
        unsafe {
            f(
                ctx,
                cmd.as_ptr(),
                FMT.as_ptr().cast::<c_char>(),
                argv.as_ptr(),
                argv.len(),
            )
        };
    }
}

/// Sticky flag: replication may have a consumer. Set on any replica attach,
/// role change or fork, never cleared — a disconnected replica can resume from
/// the backlog.
///
/// **Starts `true`.** While it is false a write skips building its effects
/// payload, and a write with no payload is one the replica never hears about.
/// That was survivable when the fallback was replaying the query text; with
/// query replay gone, nothing recovers it.
///
/// Starting `false` lost writes in the ordinary case, not a rare one.
/// `ReplicaChange` fires from Redis's `replicaPutOnline` — *after* the snapshot
/// is delivered — so every write between the sync's fork and the replica coming
/// online built no payload. Setting the flag earlier does not help: writes run
/// on the thread pool and read it at query start, so one already in flight is
/// past the check.
///
/// Skipping is an optimisation that needs positive proof nothing consumes
/// replication. There is none, so it does not skip.
pub static REPLICATION_CONSUMERS: AtomicBool = AtomicBool::new(true);

pub struct ThreadedGraph {
    pub graph: Arc<MvccGraph>,
    /// An unlimited channel, bounded by admission: every message carries the
    /// [`QueueSlot`] its query took before dispatch, so the `MAX_QUEUED_QUERIES`
    /// check covers it. Senders are pool workers holding this graph's read lock
    /// and the drainer must take the write lock to run each message, so a send
    /// that could wait on a full channel would deadlock.
    pub sender: MTx<List<Box<WriteMessage>>>,
    pub receiver: Rx<List<Box<WriteMessage>>>,
    pub write_loop: AtomicBool,
    pub slow_log: SlowLog,
    /// Where readers wait while a writer is kept from the write lock. Inside the
    /// lock because there is nowhere else to put it — see [`WriterGate`].
    pub writer_gate: Arc<WriterGate>,
}

unsafe impl Send for ThreadedGraph {}
unsafe impl Sync for ThreadedGraph {}

impl ThreadedGraph {
    pub fn new(
        cache_size: usize,
        name: &str,
    ) -> Self {
        let (sender, receiver) = unbounded_blocking();
        Self {
            graph: MvccGraph::new(16384, 16384, cache_size, name),
            sender,
            receiver,
            write_loop: AtomicBool::new(false),
            slow_log: SlowLog::new(),
            writer_gate: Arc::default(),
        }
    }

    /// Create a `ThreadedGraph` from an existing `MvccGraph`.
    /// Used by the RDB load path.
    pub fn from_mvcc(graph: Arc<MvccGraph>) -> Self {
        let (sender, receiver) = unbounded_blocking();
        Self {
            graph,
            sender,
            receiver,
            write_loop: AtomicBool::new(false),
            slow_log: SlowLog::new(),
            writer_gate: Arc::default(),
        }
    }
}

/// Execute a read query, or detect that it is a write.
///
/// Takes `session` rather than a `&ThreadedGraph`: the session owns the per-graph
/// lock and may swap its read guard for a write guard mid-query, so a long-lived
/// borrow would be invalidated. See `crate::query_session`.
#[allow(clippy::too_many_arguments)]
pub fn execute_query(
    session: &QuerySession,
    ctx: &Context,
    query: &str,
    format: ReplyFormat,
    write: bool,
    cmd: &str,
    per_query_timeout: Option<i64>,
    admission: &mut Option<QueueSlot>,
) -> Result<ReadQueryResult, String> {
    let wall_start = Instant::now();
    let Plan {
        plan,
        cached,
        parameters,
        params_offset,
        ..
    } = session.with_graph(|tg| tg.graph.read().get_plan(query))?;
    // Single pass over the plan: index DDL (CREATE/DROP INDEX) and a Commit
    // node both mean this is a write. Writes escalate to writer mode lazily
    // during execution (see `crate::query_session`), so no further plan
    // classification is needed here.
    let is_write = plan.iter().any(|n| {
        matches!(
            n,
            IR::Commit | IR::CreateIndex { .. } | IR::DropIndex { .. }
        )
    });
    let g = if is_write {
        if !write {
            return Err(String::from(
                "graph.RO_QUERY is to be executed only on read-only queries",
            ));
        }
        return Ok(ReadQueryResult {
            is_write: true,
            cached,
            execution_time_ms: 0.0,
            params_offset,
            timed_out: false,
        });
    } else {
        // A read executes right here, so it is no longer queued. A write keeps
        // its slot until the write drainer dequeues it.
        admission.take();
        session.with_graph(|tg| tg.graph.read())
    };
    let timeout_ms = compute_effective_timeout(per_query_timeout, is_write)?;
    let runtime = Runtime::new(
        g,
        parameters,
        plan,
        false,
        (*CONFIGURATION_IMPORT_FOLDER.lock(ctx)).clone(),
        RESULTSET_SIZE.load(Ordering::Relaxed),
        false,
        timeout_ms,
        QUERY_MEM_CAPACITY.load(Ordering::Relaxed),
        Some(net_thread_usage),
        session,
    );
    let mut result = runtime.query()?;
    result.stats.cached = cached;
    reply_query(ctx, &runtime, &result, format);
    let latency = wall_start.elapsed().as_secs_f64() * 1000.0;
    let execution_time_ms = result.stats.execution_time;
    session.with_graph(|tg| tg.slow_log.add(cmd, query, params_offset, latency));
    Ok(ReadQueryResult {
        is_write: false,
        cached,
        execution_time_ms,
        params_offset,
        timed_out: false,
    })
}

/// GRAPH.PROFILE read/detect phase.
///
/// For a read query it runs with profiling and replies here; for a write it
/// returns [`ProfileDetect::Write`] so the caller routes it through the write
/// queue (exactly like GRAPH.QUERY), where `execute_query_write` executes and
/// replies it in profile mode.
pub fn execute_profile(
    session: &QuerySession,
    ctx: &Context,
    query: &str,
    per_query_timeout: Option<i64>,
    admission: &mut Option<QueueSlot>,
) -> Result<ProfileDetect, String> {
    let Plan {
        plan, parameters, ..
    } = session.with_graph(|tg| tg.graph.read().get_plan(query))?;
    // Detect writes (mirrors `execute_query`). A write is NOT executed here — it
    // must go through the serialized write queue to get the locking protocol and
    // effects replication.
    let is_write = plan.iter().any(|n| {
        matches!(
            n,
            IR::Commit | IR::CreateIndex { .. } | IR::DropIndex { .. }
        )
    });
    if is_write {
        return Ok(ProfileDetect::Write);
    }
    // Executing now — see `execute_query`.
    admission.take();
    let g = session.with_graph(|tg| tg.graph.read());
    let timeout_ms = compute_effective_timeout(per_query_timeout, false)?;
    let runtime = Runtime::new(
        g,
        parameters,
        plan.clone(),
        false,
        String::new(),
        -1,
        true,
        timeout_ms,
        QUERY_MEM_CAPACITY.load(Ordering::Relaxed),
        Some(net_thread_usage),
        session,
    );
    let _ = runtime.query()?;
    reply_profile(ctx, &runtime, &plan);
    Ok(ProfileDetect::ReadReplied)
}

/// Execute a write query end-to-end: run it, commit, replicate, reply.
///
/// Takes the session **by value** so the writer window can be closed as early as
/// possible. The GIL is held from the query's first mutation through commit and
/// replication, and dropped *before* the result set is serialized — a large reply
/// would otherwise stall every other client for the whole serialization (the reply is
/// built from the query's own MVCC version, so it needs no lock).
///
/// The session swaps its read guard for a write guard when the query escalates, so a
/// long-lived `&ThreadedGraph` would be invalidated mid-query; every access here is a
/// short-lived `session.with_graph` borrow instead.
///
/// Returns `(params_offset, execution_time_ms)` for telemetry. The execution time spans
/// every attempt and the wait for the write lock, as the caller's wall clock does.
///
/// A write that started as a reader and lost its version to a writer that
/// committed while it was matching ([`QuerySession::is_stale`]) has mutated and
/// replied nothing, so it is run again from the start on a fresh session.
///
/// Retrying is bounded. Every retry loses to the next writer that commits during
/// its matching window, so under a steady stream of writes it could run forever
/// while C finishes in one pass. After [`MAX_STALE_RETRIES`] stale runs, or at once
/// after a stale run that took [`SLOW_STALE_RUN`] or longer, the write runs again
/// as a writer, holding the write lock from the start like C does, which no one
/// can make stale. All attempts share one clock and one timeout,
/// resolved on the first attempt, so `TIMEOUT` and the slow log count from the
/// first attempt, and a config change during a retry cannot move the deadline.
#[allow(clippy::too_many_arguments)]
pub fn execute_query_write(
    session: QuerySession,
    ctx: &Context,
    key_name: &KeyName,
    query: &str,
    format: ReplyFormat,
    first_cached: bool,
    per_query_timeout: Option<i64>,
    profile: bool,
) -> Result<(usize, f64), String> {
    let graph = session.graph_arc();
    let facts = session.facts();
    let started = Instant::now();
    let mut timeout = WriteTimeout::Unresolved;
    let mut stale_runs = 0;
    let mut session = session;
    loop {
        let attempt_start = Instant::now();
        let r = try_query_write(
            session,
            ctx,
            key_name,
            query,
            format,
            first_cached,
            per_query_timeout,
            &mut timeout,
            profile,
            started,
        );
        let wasted = attempt_start.elapsed();
        match r {
            Err(WriteAttempt::Stale) => {
                session = if rerun_as_writer(&mut stale_runs, wasted) {
                    QuerySession::begin_writer_checked(&graph, facts).map_err(|e| e.to_string())?
                } else {
                    QuerySession::begin_with(&graph, facts)
                };
            }
            Err(WriteAttempt::Failed(err)) => return Err(err),
            Ok((params_offset, exec_ms)) => {
                // The caller's wall clock spans every attempt and the wait for the lock, so
                // the execution time reported with it does too: only the reply is left to
                // `wall - exec`, as for a write that ran once.
                let before_last = attempt_start.duration_since(started).as_secs_f64() * 1000.0;
                return Ok((params_offset, before_last + exec_ms));
            }
        }
    }
}

/// Count a stale run of a write that runs again: one that began as a reader, or as a
/// concurrent writer, and found another writer had published first. `true` when the
/// next run should be a writer from the start, holding the write lock for the whole
/// write: after [`MAX_STALE_RETRIES`] stale runs, or one that took [`SLOW_STALE_RUN`],
/// so a steady stream of other writers cannot starve it.
pub fn rerun_as_writer(
    stale_runs: &mut u32,
    wasted: Duration,
) -> bool {
    *stale_runs += 1;
    mvcc_stats::record(Event::StaleRerun);
    let as_writer = *stale_runs >= MAX_STALE_RETRIES || wasted >= SLOW_STALE_RUN;
    if as_writer {
        mvcc_stats::record(Event::StaleRerunAsWriter);
    }
    as_writer
}

/// Stale runs a write that began as a reader may lose before it runs as a writer
/// for the whole query.
pub const MAX_STALE_RETRIES: u32 = 3;

/// A stale run that took this long is not retried as a reader at all. Rerunning it
/// as a reader risks losing the same race again for as long as it took here,
/// while waiting for the write lock costs about one more run. Cheap matches keep
/// retrying (up to [`MAX_STALE_RETRIES`]), since a retry there is cheaper than
/// queueing for the lock.
pub const SLOW_STALE_RUN: Duration = Duration::from_millis(10);

/// Why one run of [`try_query_write`] did not succeed.
enum WriteAttempt {
    /// Another writer committed while this one matched; run it again.
    Stale,
    Failed(String),
}

impl From<String> for WriteAttempt {
    fn from(err: String) -> Self {
        Self::Failed(err)
    }
}

/// The timeout of one write, resolved by its first run and kept for the retries.
enum WriteTimeout {
    /// No run has resolved it yet.
    Unresolved,
    /// Resolved: the write has no timeout.
    Unlimited,
    /// Resolved: the whole write, retries included, has this many milliseconds.
    Total(u64),
}

/// One run of [`execute_query_write`]. `timeout` is the write's resolved timeout,
/// set by the first run and kept for the retries.
#[allow(
    clippy::too_many_arguments,
    clippy::needless_pass_by_value,
    reason = "the session is consumed: dropping it releases the locks"
)]
fn try_query_write(
    session: QuerySession,
    ctx: &Context,
    key_name: &KeyName,
    query: &str,
    format: ReplyFormat,
    first_cached: bool,
    per_query_timeout: Option<i64>,
    timeout: &mut WriteTimeout,
    profile: bool,
    wall_start: Instant,
) -> Result<(usize, f64), WriteAttempt> {
    let Plan {
        plan,
        parameters,
        params_offset,
        ..
    } = session.with_graph(|tg| tg.graph.read().get_plan(query))?;
    let cached = first_cached;
    debug_assert!(plan.iter().any(|n| matches!(
        n,
        IR::Commit | IR::CreateIndex { .. } | IR::DropIndex { .. }
    )));
    // A write that creates or drops no index changes nothing but its own version until it
    // publishes, unless the graph has a Fulltext or Vector index, which the session checks
    // when the write escalates. On the main thread too (MULTI, Lua, AOF replay): it holds the
    // GIL for the whole command, so nothing else publishes before it does and its version is
    // never stale, and its publish takes no lock it could wait on, so the event loop no longer
    // waits for the reads running on the graph. Not on another thread that holds the GIL:
    // one that does could not let it go to run beside the readers.
    if (is_main_thread() || !holds_gil())
        && !plan
            .iter()
            .any(|n| matches!(n, IR::CreateIndex { .. } | IR::DropIndex { .. }))
    {
        session.allow_concurrent_write();
    }

    // The budget is for the whole write, so a retry gets what the earlier runs left.
    if matches!(timeout, WriteTimeout::Unresolved) {
        *timeout = compute_effective_timeout(per_query_timeout, true)?
            .map_or(WriteTimeout::Unlimited, WriteTimeout::Total);
    }
    let timeout_ms = match *timeout {
        WriteTimeout::Total(total) => {
            let spent = u64::try_from(wall_start.elapsed().as_millis()).unwrap_or(u64::MAX);
            if spent >= total {
                return Err(WriteAttempt::Failed("Query timed out".to_string()));
            }
            Some(total - spent)
        }
        WriteTimeout::Unlimited | WriteTimeout::Unresolved => None,
    };

    // The private COW version to build into. Forking takes nothing, so an
    // inline writer is never refused because we are still matching; if one
    // commits meanwhile, the session finds this version stale on escalation.
    let runtime = Runtime::new(
        session.write_version(),
        parameters,
        plan,
        false,
        (*CONFIGURATION_IMPORT_FOLDER.lock(ctx)).clone(),
        RESULTSET_SIZE.load(Ordering::Relaxed),
        profile,
        timeout_ms,
        QUERY_MEM_CAPACITY.load(Ordering::Relaxed),
        Some(net_thread_usage),
        &session,
    );
    runtime.build_effects.set(
        REPLICATION_CONSUMERS.load(Ordering::Relaxed)
            || ctx.get_flags().contains(ContextFlags::AOF),
    );
    let mut result = match runtime.query() {
        Ok(r) => r,
        Err(err) => {
            // Resync the index against committed state before discarding the
            // private version: documents published by earlier `Commit`s are deleted
            // (entity never existed) or rewritten from committed values. Writer
            // mode, so no reader observes the interim state.
            abandon_write(&session, &runtime);
            if session.is_stale() {
                return Err(WriteAttempt::Stale);
            }
            return Err(err.into());
        }
    };

    result.stats.cached = cached;
    let execution_time_ms = result.stats.execution_time;

    // Commit → signal WATCH → replicate, the last work that needs the GIL.
    let graph = session.graph_arc();
    if let Err(abort) = finish_write(&session, ctx, key_name, &runtime, &mut result.stats) {
        abandon_write(&session, &runtime);
        // A concurrent writer's version is checked only as it is published: another
        // writer published first, so it runs again, as a stale fork does; or a Fulltext
        // or Vector index appeared, so it runs again, taking the write lock this time.
        if matches!(abort, WriteAbort::Stale | WriteAbort::NeedsWriteLock) {
            return Err(WriteAttempt::Stale);
        }
        return Err(WriteAttempt::Failed(abort.to_string()));
    }
    session.release_locks();

    // Writer window is closed. Serializing the reply reads this query's own MVCC
    // version through the runtime, so it needs no lock — and holding the GIL across it
    // would stall the server for as long as the result set takes to write.
    if profile {
        // GRAPH.PROFILE: reply with the annotated plan tree (per-operator records +
        // timing collected because the runtime ran profile=true), not the result set.
        // Everything else — effects, commit, replication — is identical to a
        // GRAPH.QUERY write.
        reply_profile(ctx, &runtime, &runtime.plan);
    } else {
        reply_query(ctx, &runtime, &result, format);
    }

    let latency = wall_start.elapsed().as_secs_f64() * 1000.0;
    let cmd_name = if profile {
        "GRAPH.PROFILE"
    } else {
        "GRAPH.QUERY"
    };
    graph
        .read()
        .slow_log
        .add(cmd_name, query, params_offset, latency);
    Ok((params_offset, execution_time_ms))
}

/// Reply with profile output: DFS walk of the plan tree, each line annotated
/// with `Records produced: N, Execution time: T.TTTTTT ms`. Every operator is
/// listed, as `GRAPH.EXPLAIN` lists every plan node.
fn reply_profile(
    ctx: &Context,
    runtime: &Runtime,
    plan: &DynTree<IR>,
) {
    let ops: Vec<_> = plan.root().indices::<Dfs>().collect();
    let profile_data = runtime.profile_data.borrow();
    raw::reply_with_array(ctx.ctx, ops.len() as _);
    for idx in ops {
        let node = plan.node(idx);
        let depth = node.depth();
        let (records, time) = profile_data
            .get(&idx)
            .copied()
            .unwrap_or((0, std::time::Duration::ZERO));
        let time_ms = time.as_secs_f64() * 1000.0;
        let line = format!(
            "{}{} | Records produced: {records}, Execution time: {time_ms:.6} ms",
            "    ".repeat(depth),
            node.data()
        );
        raw::reply_with_string_buffer(ctx.ctx, line.as_ptr().cast::<c_char>(), line.len());
    }
}

pub struct BlockedClient {
    pub inner: *mut raw::RedisModuleBlockedClient,
}

unsafe impl Send for BlockedClient {}
unsafe impl Sync for BlockedClient {}

impl BlockedClient {
    /// Block the calling client and start measuring time for Redis slowlog.
    ///
    /// # Safety
    /// `ctx` must be a valid Redis module context for the active command.
    pub unsafe fn new(ctx: *mut raw::RedisModuleCtx) -> Self {
        let inner = unsafe { ffi::block_client(ctx) };
        unsafe { ffi::measure_time_start(inner) };
        Self { inner }
    }
}

impl Drop for BlockedClient {
    fn drop(&mut self) {
        unsafe {
            ffi::measure_time_end(self.inner);
            ffi::unblock_client(self.inner);
        }
    }
}

/// Compute the effective timeout in milliseconds for a query.
///
/// Rules:
/// - Per-query timeout cannot exceed TIMEOUT_MAX (if set).
/// - Once TIMEOUT_DEFAULT or TIMEOUT_MAX is set, every timeout — the per-query one
///   included — applies to reads and writes alike; a write that runs out of time
///   is rolled back. Under the deprecated TIMEOUT alone, only reads time out.
///   This is C's `timeout_rw` (`_read_flags`, `cmd_dispatcher.c`).
/// - Falls back to TIMEOUT_DEFAULT, then TIMEOUT_MAX, then deprecated TIMEOUT.
/// - Returns None for unlimited.
fn compute_effective_timeout(
    per_query_timeout: Option<i64>,
    is_write: bool,
) -> Result<Option<u64>, String> {
    let timeout_max = TIMEOUT_MAX.load(Ordering::Relaxed);
    let timeout_default = TIMEOUT_DEFAULT.load(Ordering::Relaxed);
    let timeout_legacy = TIMEOUT.load(Ordering::Relaxed);

    // C's `timeout_rw`: the new-style configs make timeouts apply to writes too.
    let timeout_rw = timeout_max > 0 || timeout_default > 0;

    // Per-query timeout: enforce TIMEOUT_MAX limit
    if let Some(pq) = per_query_timeout {
        if timeout_max > 0 && pq > timeout_max {
            return Err("The query TIMEOUT parameter value cannot exceed the TIMEOUT_MAX configuration parameter value".to_string());
        }
        if pq > 0 && (!is_write || timeout_rw) {
            return Ok(Some(pq as u64));
        }
    }

    // Global config fallback
    if timeout_default > 0 {
        return Ok(Some(timeout_default as u64));
    }
    if timeout_max > 0 {
        return Ok(Some(timeout_max as u64));
    }
    if timeout_legacy > 0 {
        // Legacy TIMEOUT: only apply to read queries
        if !is_write {
            return Ok(Some(timeout_legacy as u64));
        }
    }
    Ok(None)
}

/// Replies `[error, current_version]` for a client-supplied version that does
/// not match the graph's current schema version.
pub fn reply_invalid_graph_version(
    ctx: &Context,
    current_version: i64,
) {
    const ERR: &std::ffi::CStr = c"ERR invalid graph version";
    raw::reply_with_array(ctx.ctx, 2);
    raw::reply_with_error(ctx.ctx, ERR.as_ptr());
    raw::reply_with_long_long(ctx.ctx, current_version);
}

/// Admit one query for dispatch, or reply "Max pending queries exceeded" (C's
/// wording) and return `None` when `MAX_QUEUED_QUERIES` queries are already
/// queued — in the thread pool or in any graph's write queue. Runs on the Redis
/// main thread and never waits: rejecting is how a full queue is reported.
fn admit(ctx: &Context) -> Option<QueueSlot> {
    let slot = QueueSlot::try_acquire(MAX_QUEUED_QUERIES.load(Ordering::Relaxed));
    if slot.is_none() {
        let cerr = ffi::sanitise_error("Max pending queries exceeded");
        raw::reply_with_error(ctx.ctx, cerr.as_ptr());
    }
    slot
}

#[inline]
#[allow(clippy::too_many_arguments)]
pub fn query_mut(
    ctx: &Context,
    graph: &Arc<RwLock<ThreadedGraph>>,
    query: &str,
    format: ReplyFormat,
    write: bool,
    track_mem: bool,
    key_name: KeyName,
    per_query_timeout: Option<i64>,
    version_check: Option<u64>,
) -> ValkeyResult {
    // Reject a stale client-supplied schema version before doing any work.
    if let Some(provided_version) = version_check {
        let current_schema_version = graph.read().graph.read().schema_version;
        if provided_version != current_schema_version {
            reply_invalid_graph_version(ctx, current_schema_version as i64);
            return Ok(ValkeyValue::NoReply);
        }
    }

    // Contexts that cannot block run inline on this thread — see `must_run_inline` for
    // why each flag is in the set. Two of them are load-bearing here: a replica has to
    // apply the query before the handler returns, or Redis advances the replication
    // offset while the write is still queued and the master's WAIT reports the replica
    // in-sync when it is not; and an AOF-replay client must never be blocked, which
    // used to crash the server on restart (#2421).
    if must_run_inline(ctx) {
        return query_sync(
            ctx,
            graph,
            query,
            format,
            write,
            &key_name,
            per_query_timeout,
        );
    }

    let Some(slot) = admit(ctx) else {
        return Ok(ValkeyValue::NoReply);
    };

    let bc = unsafe { BlockedClient::new(ctx.ctx) };
    let graph = graph.clone();
    let query: Arc<str> = Arc::from(query);
    let received_at = telemetry::unix_now_secs();
    // Monotonic clock captured at dispatch time so the worker can attribute the
    // thread-pool queueing delay (receipt → worker start) to "Wait duration".
    let dispatch_instant = Instant::now();
    // The query is *waiting* from now until a worker picks it up: that queueing
    // delay is exactly what `GRAPH.INFO WaitingQueries` reports, and in C it is
    // read straight off the thread pool's task queue. Our jobs are opaque
    // closures, so the registry stands in for that queue — register here, on the
    // dispatching thread, and promote to "running" inside the worker.
    // Guarded, not a bare id: `spawn` drops the job when the pool is shutting
    // down, and a worker can panic before promoting. Either would leave the
    // query in `GRAPH.INFO WaitingQueries` forever, so the entry's lifetime is
    // tied to the closure that owns it.
    let mut pool_waiting = telemetry::WaitingEntry::register(received_at, key_name.text(), &query);
    spawn(
        move || {
            let mut slot = Some(slot);
            let mem_capacity = QUERY_MEM_CAPACITY.load(Ordering::Relaxed);
            let enforce_mem = track_mem || mem_capacity > 0;
            if enforce_mem {
                reset_counter();
                enable_tracking();
            }
            // Sync query timeout to UDF JS runtime
            graph::udf::js_context::JS_TIMEOUT_MS
                .store(TIMEOUT_DEFAULT.load(Ordering::Relaxed), Ordering::Relaxed);

            let g = graph.clone();
            let binding = graph.clone();
            // Every query runs under a session: a read never escalates, a write
            // escalates at its first `Commit`.
            let session = QuerySession::begin(&binding);
            let bc = bc;
            let ctx = unsafe { ffi::get_thread_safe_context(bc.inner) };
            let ctx = Context::new(ctx);

            let cmd = if write {
                "GRAPH.QUERY"
            } else {
                "GRAPH.RO_QUERY"
            };

            // Leaves the waiting list and joins the running list in one step. The
            // fallback cannot normally happen (only this worker consumes the id);
            // it keeps the running report correct rather than silently empty.
            let running_id = pool_waiting.promote().unwrap_or_else(|| {
                telemetry::register_running(received_at, key_name.text(), &query, false)
            });
            let wall_start = Instant::now();
            // Time spent waiting in the thread pool before this worker started.
            let wait_ms = wall_start.duration_since(dispatch_instant).as_secs_f64() * 1000.0;
            let res = execute_query(
                &session,
                &ctx,
                &query,
                format,
                write,
                cmd,
                per_query_timeout,
                &mut slot,
            );
            // Released on every path out of the read phase except a write, which
            // carries it into the write queue below.
            let slot = slot.filter(|_| matches!(res, Ok(ref r) if r.is_write));
            let wall_ms = wall_start.elapsed().as_secs_f64() * 1000.0;
            telemetry::unregister_running(running_id);

            // Log memory tracking BEFORE freeing the context.
            if enforce_mem {
                if track_mem {
                    let (allocated, deallocated) = current_thread_usage();
                    ctx.log(
                        ValkeyLogLevel::Notice,
                        &format!(
                            "Allocated: {allocated} bytes, Deallocated: {deallocated} bytes, Net: {}",
                            allocated as isize - deallocated as isize
                        ),
                    );
                }
                disable_tracking();
            }

            match res {
                Ok(read_result) => {
                    if read_result.is_write {
                        let waiting_id =
                            telemetry::register_waiting(received_at, key_name.text(), &query);
                        let msg = Box::new(WriteMessage {
                            bc,
                            query,
                            format,
                            cached: read_result.cached,
                            key_name,
                            timeout: per_query_timeout,
                            received_at,
                            enqueue_instant: Instant::now(),
                            waiting_id,
                            slot,
                            profile: false,
                        });
                        let send = session.with_graph(|tg| tg.sender.send(msg));
                        if let Err(send_err) = send {
                            let msg = send_err.0;
                            telemetry::unregister_waiting(msg.waiting_id);
                            let cerr = ffi::sanitise_error(
                                "ERR graph write queue unavailable".to_string(),
                            );
                            unsafe { ffi::reply_error(ctx.ctx, cerr.as_ptr()) };
                            drop(msg.bc);
                            unsafe { ffi::free_thread_safe_context(ctx.ctx) };
                            return;
                        }
                        // Drop our reader session BEFORE the write loop: it takes its
                        // own, and escalating would block forever behind this read
                        // lock.
                        drop(session);
                        // BlockedClient now lives in the queued WriteMessage; this
                        // worker's thread-safe context is no longer needed.
                        unsafe { ffi::free_thread_safe_context(ctx.ctx) };
                        process_write_queued_query(&g);
                    } else {
                        // Read query completed — write telemetry
                        let query_text = &query[read_result.params_offset..];
                        let params_text = &query[..read_result.params_offset];
                        let exec_ms = read_result.execution_time_ms;
                        let report_ms = (wall_ms - exec_ms).max(0.0);

                        let entry = telemetry::TelemetryEntry {
                            received_at,
                            query: telemetry::truncate(query_text.trim_start()),
                            params: telemetry::truncate(params_text.trim()),

                            wait_duration_ms: wait_ms,
                            execution_duration_ms: exec_ms,
                            report_duration_ms: report_ms,
                            utilized_cache: read_result.cached,
                            is_write: false,
                            timed_out: read_result.timed_out,
                        };
                        telemetry::enqueue_entry(&key_name, &graph, entry);
                        drop(bc);
                        unsafe { ffi::free_thread_safe_context(ctx.ctx) };
                    }
                }
                Err(err) => {
                    let cerr = ffi::sanitise_error(err);
                    unsafe { ffi::reply_error(ctx.ctx, cerr.as_ptr()) };
                    drop(bc);
                    unsafe { ffi::free_thread_safe_context(ctx.ctx) };
                }
            }
        },
        None,
    );
    Ok(ValkeyValue::NoReply)
}

/// Execute a query synchronously on the calling thread.
/// Used when inside MULTI/EXEC where blocking is not allowed.
fn query_sync(
    ctx: &Context,
    graph: &Arc<RwLock<ThreadedGraph>>,
    query: &str,
    format: ReplyFormat,
    write: bool,
    key_name: &KeyName,
    per_query_timeout: Option<i64>,
) -> ValkeyResult {
    // First pass: parse + detect if write, execute reads inline.
    // Sync query timeout to UDF JS runtime
    graph::udf::js_context::JS_TIMEOUT_MS
        .store(TIMEOUT_DEFAULT.load(Ordering::Relaxed), Ordering::Relaxed);

    let mem_capacity = QUERY_MEM_CAPACITY.load(Ordering::Relaxed);
    if mem_capacity > 0 {
        reset_counter();
        enable_tracking();
    }

    let received_at = telemetry::unix_now_secs();
    // This is the only path a replicated or replayed command takes, so it is the only
    // one that has to ask whether the query is this node's to log.
    let log_query = logs_telemetry(ctx);
    let cmd = if write {
        "GRAPH.QUERY"
    } else {
        "GRAPH.RO_QUERY"
    };
    let wall_start = Instant::now();
    // Telemetry stores the query as an `Arc<str>`; build it once and share it
    // across the running-registry registrations on this (rare) sync path.
    let query_arc: Arc<str> = Arc::from(query);
    let running_id = telemetry::register_running(received_at, key_name.text(), &query_arc, false);
    let res = {
        let session = QuerySession::begin(graph);
        execute_query(
            &session,
            ctx,
            query,
            format,
            write,
            cmd,
            per_query_timeout,
            &mut None,
        )
    };
    let wall_ms = wall_start.elapsed().as_secs_f64() * 1000.0;
    telemetry::unregister_running(running_id);
    match res {
        Ok(read_result) => {
            if read_result.is_write {
                // Write path. Begun as a reader, as a queued write is: on a graph with
                // no Fulltext or Vector index it runs beside the readers and publishes
                // without the write lock, so the main thread — and with it the whole
                // server — does not wait for the reads running on the graph.
                let write_start = Instant::now();
                let running_id2 =
                    telemetry::register_running(received_at, key_name.text(), &query_arc, false);
                let res = execute_query_write(
                    QuerySession::begin(graph),
                    ctx,
                    key_name,
                    query,
                    format,
                    read_result.cached,
                    per_query_timeout,
                    false,
                );
                let write_wall_ms = write_start.elapsed().as_secs_f64() * 1000.0;
                telemetry::unregister_running(running_id2);
                match res {
                    Ok((params_offset, exec_ms)) => {
                        // Write telemetry
                        let query_text = &query[params_offset..];
                        let params_text = &query[..params_offset];
                        let report_ms = (write_wall_ms - exec_ms).max(0.0);

                        let entry = telemetry::TelemetryEntry {
                            received_at,
                            query: telemetry::truncate(query_text.trim_start()),
                            params: telemetry::truncate(params_text.trim()),

                            wait_duration_ms: 0.0,
                            execution_duration_ms: exec_ms,
                            report_duration_ms: report_ms,
                            utilized_cache: read_result.cached,
                            is_write: true,
                            timed_out: false,
                        };
                        if log_query {
                            telemetry::enqueue_entry(key_name, graph, entry);
                        }
                    }
                    Err(err) => {
                        // execute_query_write already discarded the private
                        // version on failure; just surface the error. Dropping
                        // the session releases the write lock.
                        //
                        // Unless it was the master's write: the master only
                        // replicates a query that already succeeded there, so
                        // this failing means the two have diverged.
                        divergence_guard::on_failure(
                            ctx,
                            key_name.text(),
                            "GRAPH.QUERY",
                            &err,
                            None,
                        );
                        return Err(ValkeyError::String(err));
                    }
                }
            } else {
                // Read completed — write telemetry
                let query_text = &query[read_result.params_offset..];
                let params_text = &query[..read_result.params_offset];
                let exec_ms = read_result.execution_time_ms;
                let report_ms = (wall_ms - exec_ms).max(0.0);
                let entry = telemetry::TelemetryEntry {
                    received_at,
                    query: telemetry::truncate(query_text.trim_start()),
                    params: telemetry::truncate(params_text.trim()),

                    wait_duration_ms: 0.0,
                    execution_duration_ms: exec_ms,
                    report_duration_ms: report_ms,
                    utilized_cache: read_result.cached,
                    is_write: false,
                    timed_out: read_result.timed_out,
                };
                if log_query {
                    telemetry::enqueue_entry(key_name, graph, entry);
                }
            }
        }
        Err(err) => {
            return Err(ValkeyError::String(err));
        }
    }
    Ok(ValkeyValue::NoReply)
}

#[inline]
pub fn profile_mut(
    ctx: &Context,
    graph: &Arc<RwLock<ThreadedGraph>>,
    query: &str,
    key_name: &KeyName,
    per_query_timeout: Option<i64>,
) -> ValkeyResult {
    // Contexts that cannot block run inline (see `query_mut` for the rationale, and
    // `must_run_inline` for the flag set).
    if must_run_inline(ctx) {
        return profile_sync(ctx, graph, query, key_name, per_query_timeout);
    }

    let Some(slot) = admit(ctx) else {
        return Ok(ValkeyValue::NoReply);
    };

    let bc = unsafe { BlockedClient::new(ctx.ctx) };
    let graph = graph.clone();
    let query: Arc<str> = Arc::from(query);
    let key_name = key_name.clone();
    let received_at = telemetry::unix_now_secs();
    spawn(
        move || {
            let mem_capacity = QUERY_MEM_CAPACITY.load(Ordering::Relaxed);
            if mem_capacity > 0 {
                reset_counter();
                enable_tracking();
            }
            let g = graph.clone();
            let binding = graph.clone();
            let session = QuerySession::begin(&binding);
            let bc = bc;
            let ctx = unsafe { ffi::get_thread_safe_context(bc.inner) };
            let ctx = Context::new(ctx);

            let mut slot = Some(slot);
            let res = execute_profile(&session, &ctx, &query, per_query_timeout, &mut slot);
            let slot = slot.filter(|_| matches!(res, Ok(ProfileDetect::Write)));

            // Read-phase memory tracking ends here; a write is tracked
            // separately inside process_write_queued_query.
            if mem_capacity > 0 {
                disable_tracking();
            }

            match res {
                // Read query — already profiled and replied on this path.
                Ok(ProfileDetect::ReadReplied) => {
                    drop(bc);
                    unsafe { ffi::free_thread_safe_context(ctx.ctx) };
                }
                // Write query — enqueue exactly like GRAPH.QUERY so it runs through
                // the write loop; `execute_query_write` in profile mode replies with
                // the profile tree instead of the result set.
                Ok(ProfileDetect::Write) => {
                    let waiting_id =
                        telemetry::register_waiting(received_at, key_name.text(), &query);
                    let msg = Box::new(WriteMessage {
                        bc,
                        query,
                        format: ReplyFormat::default(),
                        cached: false,
                        key_name,
                        timeout: per_query_timeout,
                        received_at,
                        enqueue_instant: Instant::now(),
                        waiting_id,
                        slot,
                        profile: true,
                    });
                    let send = session.with_graph(|tg| tg.sender.send(msg));
                    if let Err(send_err) = send {
                        let msg = send_err.0;
                        telemetry::unregister_waiting(msg.waiting_id);
                        let cerr =
                            ffi::sanitise_error("ERR graph write queue unavailable".to_string());
                        unsafe { ffi::reply_error(ctx.ctx, cerr.as_ptr()) };
                        drop(msg.bc);
                        unsafe { ffi::free_thread_safe_context(ctx.ctx) };
                        return;
                    }
                    // Release the reader session before the write loop — see
                    // `query_mut`.
                    drop(session);
                    // BlockedClient now lives in the queued WriteMessage.
                    unsafe { ffi::free_thread_safe_context(ctx.ctx) };
                    process_write_queued_query(&g);
                }
                Err(err) => {
                    let cerr = ffi::sanitise_error(err);
                    unsafe { ffi::reply_error(ctx.ctx, cerr.as_ptr()) };
                    drop(bc);
                    unsafe { ffi::free_thread_safe_context(ctx.ctx) };
                }
            }
        },
        None,
    );
    Ok(ValkeyValue::NoReply)
}

fn profile_sync(
    ctx: &Context,
    graph: &Arc<RwLock<ThreadedGraph>>,
    query: &str,
    key_name: &KeyName,
    per_query_timeout: Option<i64>,
) -> ValkeyResult {
    let mem_capacity = QUERY_MEM_CAPACITY.load(Ordering::Relaxed);
    if mem_capacity > 0 {
        reset_counter();
        enable_tracking();
    }
    let res = {
        let session = QuerySession::begin(graph);
        execute_profile(&session, ctx, query, per_query_timeout, &mut None)
    };
    match res {
        // Read query — already profiled and replied.
        Ok(ProfileDetect::ReadReplied) => {}
        // Write query, on the main thread. Begun as a reader, as query_sync's write
        // branch is, which this mirrors, so a profiled write reaches replicas.
        Ok(ProfileDetect::Write) => {
            let res = execute_query_write(
                QuerySession::begin(graph),
                ctx,
                key_name,
                query,
                ReplyFormat::default(),
                false,
                per_query_timeout,
                true,
            );
            match res {
                Ok(_) => {}
                Err(err) => {
                    // execute_query_write already discarded the private
                    // version on failure; just surface the error.
                    if mem_capacity > 0 {
                        disable_tracking();
                    }
                    return Err(ValkeyError::String(err));
                }
            }
        }
        Err(err) => {
            if mem_capacity > 0 {
                disable_tracking();
            }
            // See `query_sync`: a replayed command failing is divergence.
            divergence_guard::on_failure(ctx, key_name.text(), "GRAPH.PROFILE", &err, None);
            return Err(ValkeyError::String(err));
        }
    }
    if mem_capacity > 0 {
        disable_tracking();
    }
    Ok(ValkeyValue::NoReply)
}

/// Publish a write that succeeded: commit the version, signal WATCH, replicate.
///
/// The whole tail of a successful write, shared by `GRAPH.QUERY` and
/// `GRAPH.RECORD` — RECORD adds an operator trace to a real write and must
/// publish it identically. Both carried a copy of this, and of
/// [`abandon_write`] below, which is how the effects decision came to be made
/// in two places.
///
/// Refused when no key holds the graph any more ([`key_of_write`]): nothing was
/// published, and the caller undoes the write as it would a failed one
/// ([`abandon_write`]).
pub fn finish_write(
    session: &QuerySession,
    ctx: &Context,
    key_name: &KeyName,
    runtime: &Runtime<'_>,
    stats: &mut QueryStatistics,
) -> Result<(), WriteAbort> {
    let wq = WriteQueryOk::new(runtime, stats);
    let graph = session.graph_arc();
    // A concurrent writer holds no GIL and no write lock: it takes the GIL here, for the
    // publish alone, and its version is checked under it.
    let discarded = if session.is_concurrent_writer() {
        session.publish_concurrent(|tg| {
            let key_name = key_of_write(ctx, &graph, key_name)?;
            commit_and_replicate(tg, ctx, &key_name, runtime, wq, true)
        })?
    } else {
        // `with_graph_mut` skips the closure for a session still in reader mode:
        // it never escalated, so the plan's `Commit` never ran and nothing was
        // mutated — `LIMIT 0` short-circuits above `Commit`, for instance. There is
        // nothing to publish or replicate, and the private version goes with the
        // runtime.
        session
            .with_graph_mut(|tg| {
                // Writer mode: the GIL has been held since the write was authorized,
                // so what the keyspace says now is what it said then, and stays so
                // until the commit and its payload are out.
                let key_name = key_of_write(ctx, &graph, key_name)?;
                commit_and_replicate(tg, ctx, &key_name, runtime, wq, false)
            })
            .unwrap_or(Ok(false))?
    };
    // The names it registered were not published, so no label was added.
    if discarded {
        stats.labels_added = 0;
    }
    Ok(())
}

/// Discard a write that failed, leaving the published state as it was.
///
/// Documents published by earlier `Commit`s are deleted (the entity never
/// existed) or rewritten from committed values before the private version goes,
/// and this runs in writer mode, so no reader observes the interim state.
///
/// A session whose version was never found current (still matching, or its
/// fork went stale) published no document, so there is nothing to resync. The
/// version itself goes with the runtime; there is nothing else to release.
pub fn abandon_write(
    session: &QuerySession,
    runtime: &Runtime,
) {
    if session.version_is_current() {
        let committed = session.with_graph(|tg| tg.graph.read());
        runtime.resync_published_indexes(&committed);
    }
}

/// Commit a successfully-executed write and replicate it. `true` when it was
/// discarded instead, having left the data as it found it but registered names
/// or undone entities it created (see below).
///
/// Runs under the GIL — with the per-graph write lock too, unless `concurrent` — so
/// the `commit` Arc-swap is fork-safe (#452) and commit+replicate are atomic against
/// inline main-thread writers. The last work a write does under the GIL; its caller
/// releases the locks immediately afterwards and only then serializes the reply.
///
/// A `concurrent` write built its version beside the readers and every other
/// publisher, so it is checked here: refused as [`WriteAbort::Stale`] when another
/// writer published since it forked, or when a Fulltext or Vector index appeared
/// (whose documents it did not write), and otherwise brought onto the index builder's
/// batches published meanwhile.
fn commit_and_replicate(
    g: &ThreadedGraph,
    ctx: &Context,
    key_name: &KeyName,
    runtime: &Runtime,
    wq: WriteQueryOk,
    concurrent: bool,
) -> Result<bool, WriteAbort> {
    // Index document changes were already applied by each `CommitOp` while this
    // query held the write lock (so a later operator in the same query could see
    // them); nothing left to publish but the matrix version. A concurrent writer
    // has none: it became one only because it had no document to publish.
    //
    // `commit` checks the version before publishing it.
    // - A locked writer's cannot be refused here. Not stale: the session forked
    //   under the write lock, or found its fork current on escalation, and has
    //   held the lock since. Not invalid: every write query ends its last segment
    //   through `Pending::end_segment`, which verifies the batch and rolls it over,
    //   so the batch reaching this point is empty and passes trivially. A query
    //   with no `Commit` operator at all — index DDL — creates no ids and passes
    //   for the same reason. There is also nothing this could do about a refusal:
    //   the query has already succeeded and its reply is about to be serialized.
    // - A concurrent writer (`concurrent`) holds no write lock, so another writer
    //   may have published since it forked: `commit_concurrent` refuses the version
    //   (`WriteAbort::Stale`), and the query runs again, its reply not sent yet. A
    //   Fulltext or Vector index that appeared meanwhile was refused before this, by
    //   `publish_concurrent` (`WriteAbort::NeedsWriteLock`), and runs it again too.
    //
    // A write that leaves the data as it found it is not published, nor
    // replicated, whatever it did on the way: it registered names (naming a
    // label, type or attribute registers it even where no entity gets it,
    // `OPTIONAL MATCH (n:Nope) SET n:L`), or created entities and deleted them
    // again (`CREATE (a:A {p:1}) DELETE a`, which also registers `A` and `p` and
    // takes an id). Publishing it would grow the primary's dictionaries, or tell
    // the replica about a node that never was, for no change of data (#2946).
    // The query reads the committed version instead, so its reply reports that
    // version and its schema; the fork goes with the runtime, its names and ids
    // with it, and having changed nothing it published no index document. Names
    // are only ever added, so on a fork of the committed version a different hash
    // means this write added some; anything it undid is in `effects_count`. A
    // stale fork (a concurrent writer's) is left to `commit_concurrent` to refuse,
    // and a write that did nothing at all is published as before.
    if !wq.modified {
        let committed = g.graph.read();
        let left_traces = {
            let fork = runtime.graph();
            !g.graph.is_stale(&fork)
                && (runtime.effects_count.get() > 0
                    || fork.schema_hash() != committed.schema_hash())
        };
        if left_traces {
            let Ok(()) = runtime.publish(|_fork| Ok::<_, Infallible>(committed));
            return Ok(true);
        }
    }
    let published = runtime.publish(|fork| {
        if concurrent {
            g.graph.commit_concurrent(fork)
        } else {
            g.graph.commit(fork)
        }
    });
    match published {
        Ok(()) => {}
        Err(CommitError::Stale) if concurrent => return Err(WriteAbort::Stale),
        Err(e) => unreachable!("a write query's version is current and verified by now: {e}"),
    }
    // Signal the key as modified so WATCH gets triggered.
    unsafe { ffi::signal_modified_key(ctx.ctx, key_name.as_bytes()) };

    if !wq.modified {
        return Ok(false);
    }
    // A write that changed something and produced no payload is data the
    // replica will never see, and since query replay was removed there is
    // nothing to recover it. Loud rather than silent: this is how the
    // first-full-sync window went unnoticed.
    let Some(buf) = wq.effects_buffer else {
        log_warning(format!(
            "graph '{key_name}' was modified but produced no effects payload; \
             the change will not reach replicas or the AOF"
        ));
        return Ok(false);
    };
    // Sent while the GIL is held. Handed over whole, unread and untouched: this
    // is the last moment a payload can go out — every commit has run and the
    // index DDL is in — and that timing is the only thing this module knows
    // about it. What the bytes are, and what still has to happen to them, is
    // the format's.
    buf.replicate(&CtxSink(ctx), key_name.as_bytes());
    Ok(false)
}

// ---- The native index builder's host ----
//
// The build itself (when batches run, on which threads, and how they commit) is the graph crate's
// (`graph::index::falkordb::online_build`), and so is how a build reaches its graph. This is only
// what the builder needs of Redis: the lock a batch publishes under, and the log. Module init
// starts the builder with it.

/// The Redis server, as the native index builder needs it: one for every graph.
pub struct RedisBuildHost;

impl BuildHost for RedisBuildHost {
    /// The GIL, which every writer holds to commit.
    fn publish(
        &self,
        f: &mut dyn FnMut(),
    ) {
        let _gil = hold_gil();
        f();
    }

    /// Into the server's log, as a warning, from whichever thread the builder runs on.
    fn warn(
        &self,
        message: &str,
    ) {
        log_warning(message);
    }
}

pub fn process_write_queued_query(graph: &Arc<RwLock<ThreadedGraph>>) {
    if graph
        .read()
        .write_loop
        .compare_exchange(false, true, Ordering::Acquire, Ordering::Acquire)
        .is_err()
    {
        return;
    }
    loop {
        // Dequeue under a read lock — the channel and `write_loop` are
        // self-synchronized, and holding only L1-read here lets reads and
        // BGSAVE interleave between messages.
        let msg = {
            let g = graph.read();
            if let Ok(msg) = g.receiver.try_recv() {
                msg
            } else {
                g.write_loop.store(false, Ordering::Release);
                if g.receiver.is_empty() {
                    return;
                }
                if g.write_loop
                    .compare_exchange(false, true, Ordering::Acquire, Ordering::Acquire)
                    .is_err()
                {
                    return;
                }
                // A producer raced an enqueue after we saw empty; keep draining.
                continue;
            }
        };
        let WriteMessage {
            bc,
            query,
            format,
            cached,
            key_name,
            timeout: per_query_timeout,
            received_at,
            enqueue_instant,
            waiting_id,
            slot,
            profile,
        } = *msg;
        // Dequeued: no longer counts as queued.
        drop(slot);
        let running_id = telemetry::transition_waiting_to_running(waiting_id);
        let write_start = Instant::now();
        let wait_ms = write_start.duration_since(enqueue_instant).as_secs_f64() * 1000.0;
        let ctx = unsafe { ffi::get_thread_safe_context(bc.inner) };
        let ctx = Context::new(ctx);
        let mem_capacity = QUERY_MEM_CAPACITY.load(Ordering::Relaxed);
        if mem_capacity > 0 {
            reset_counter();
            enable_tracking();
        }

        // Start as a reader and let the query escalate on its first mutation —
        // `crate::query_session` documents the protocol and why the order matters
        // (#726). Two consequences here: the writer window covers everything from
        // the first mutation through commit+replicate, so `Commit` publishes index
        // documents inline (visible to later operators in *this* query, readers
        // excluded) and `commit`'s Arc-swap still happens under the GIL (#452); and
        // index DDL needs no special path, since creating a spec is just a mutation.
        //
        // The session lives only for this block, so its locks are released — the read
        // lock, or the GIL + write lock if the query escalated — on every path out,
        // including the error returns, and before the reply below.
        //
        // Plain `begin`: a client sent this write to this instance, so escalation
        // re-authorizes it against the pause state and role that are live *then* — both
        // can have changed since it was admitted and queued. Replicated commands never
        // reach here; they run inline (see `query_mut`).
        let res = execute_query_write(
            QuerySession::begin(graph),
            &ctx,
            &key_name,
            &query,
            format,
            cached,
            per_query_timeout,
            profile,
        );

        if mem_capacity > 0 {
            disable_tracking();
        }
        let write_wall_ms = write_start.elapsed().as_secs_f64() * 1000.0;
        if let Some(rid) = running_id {
            telemetry::unregister_running(rid);
        }
        match res {
            Ok((params_offset, exec_ms)) => {
                unsafe { ffi::free_thread_safe_context(ctx.ctx) };
                let query_text = &query[params_offset..];
                let params_text = &query[..params_offset];
                let report_ms = (write_wall_ms - exec_ms).max(0.0);
                let entry = telemetry::TelemetryEntry {
                    received_at,
                    query: telemetry::truncate(query_text.trim_start()),
                    params: telemetry::truncate(params_text.trim()),

                    wait_duration_ms: wait_ms,
                    execution_duration_ms: exec_ms,
                    report_duration_ms: report_ms,
                    utilized_cache: cached,
                    is_write: true,
                    timed_out: false,
                };
                telemetry::enqueue_entry(&key_name, graph, entry);
                drop(bc);
            }
            Err(err) => {
                let cerr = ffi::sanitise_error(err);
                // reply_error on a blocked-client ThreadSafeContext writes into
                // the client's reply buffer; the buffer is synchronized by the
                // blocked-client machinery, so the module GIL is not required.
                unsafe {
                    ffi::reply_error(ctx.ctx, cerr.as_ptr());
                    ffi::free_thread_safe_context(ctx.ctx);
                };
                drop(bc);
            }
        }
    }
}

/// How an effects payload reaches a replica: the Redis command it travels as.
///
/// Here rather than in `effects` because it is a fact about the host, not about
/// the wire format — the same reason the sink takes a key and a payload instead
/// of a command and an argv.
const EFFECT_COMMAND: &str = "GRAPH.EFFECT";

/// `RM_Replicate`, as the [`ReplicationSink`] the format sends through.
///
/// A newtype because both the trait and `Context` are foreign to this crate, so
/// the impl needs a local type to hang on. The only impl there is, and the only
/// thing in the process that knows a payload reaches a replica by being
/// replicated under a key — which is what the host owns and the format does not.
///
/// `pub(crate)` because the constraint command sends payloads of its own, from
/// outside any query. They are still payloads, so they still go out through the
/// format.
pub struct CtxSink<'a>(pub(crate) &'a Context);

impl ReplicationSink for CtxSink<'_> {
    fn replicate(
        &self,
        key: &[u8],
        payload: &[u8],
    ) {
        // The command name lives here and nowhere else. `effects` does not know
        // it is inside Redis, so naming the command is this crate's job — it is
        // the same fact as `RM_Replicate` itself.
        self.0.replicate(EFFECT_COMMAND, &[key, payload]);
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn graph_free(value: *mut c_void) {
    unsafe {
        // `value` is the Box pointer Redis received from `Box::into_raw`; it
        // points to the heap slot holding the Arc, NOT to the RwLock inside
        // ArcInner. Compare against the boxed Arc's `data_ptr()` so the
        // registry entry whose clone shares this inner allocation is removed.
        let boxed = Box::from_raw(value.cast::<Arc<RwLock<ThreadedGraph>>>());
        let removed = GRAPH_REGISTRY.lock().remove(graph_id(&boxed));
        // The graph has just left the registry, and the registry is what the
        // persistence strip walks: its telemetry stream is queued for deletion
        // now, in the same callback, or a save could persist a stream nothing
        // will strip again. Queued, not deleted: the server is part-way through
        // removing this graph's key.
        // Unless another graph of its database still has that stream: the stream is
        // then the survivor's. A graph already unregistered, by a flush or by the one
        // that replaced it at its key, leaves no stream of its own.
        if let Some(((db, name), _)) = &removed
            && !name_is_shared(*db, name)
        {
            telemetry::queue_streams_of_freed_graph(vec![(*db, name.clone())]);
        }
        // Drop off the main Redis thread, without the GIL: `SpecHandle::drop`
        // calls `RediSearch_DropIndex` without it (#726), so that call must not
        // touch the GIL's state. RediSearch hands the GC timer stop to the main
        // thread and leaves the shared "N/A" error key's refcount alone (#3483).
        std::thread::spawn(move || {
            drop(boxed);
            drop(removed);
        });
    }
}
