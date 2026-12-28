//! Redis native type declaration for graph storage and UDF persistence.
//!
//! Registers `GRAPH_TYPE` -- a Redis module type named `"graphdata"` --
//! and `GRAPHMETA_TYPE` -- a Redis module type named `"graphmeta"` --
//! along with RDB and lifecycle callbacks that Redis invokes automatically.
//!
//! `GRAPHMETA_TYPE` is the type of a virtual key -- a key holding one slice
//! of a graph saved across several RDB keys -- in both engines. It has to be:
//! C FalkorDB frees a `"graphdata"` key by dropping its graph from the list
//! `GRAPH.LIST` reads, so a virtual key saved as `"graphdata"` and deleted
//! once the load ends would take its graph out of that list (#3160).
//!
//! ## Callbacks
//!
//! ```text
//! Redis event               Callback             Purpose
//! -------------------------+--------------------+------------------------------
//! Key deleted/expired      | graph_free()       | Drop Arc<RwLock<ThreadedGraph>>
//! RDB save (before RDB)    | graph_aux_save()   | Serialize UDF libraries
//! RDB load (aux payload)   | graph_aux_load()   | Deserialize + register UDFs
//! RDB save (per-key)       | graph_rdb_save()   | Encode graph to RDB stream
//! RDB load (per-key)       | graph_rdb_load()   | Decode graph from RDB stream
//! ```
//!
//! ## UDF persistence
//!
//! User-defined function (UDF) libraries are persisted through the auxiliary
//! RDB callbacks (`graph_aux_save` / `graph_aux_load`), which run once per
//! RDB cycle rather than per key. On load, existing UDFs are flushed and
//! replaced with the snapshot's contents, then each function is re-registered
//! with the runtime function table.
//!
//! ## Value lifecycle
//! ```text
//! set_value(GRAPH_TYPE, Arc<RwLock<ThreadedGraph>>)
//!              |
//!              +--> key survives Redis operations
//!              |
//!              +--> on key delete/overwrite/expire:
//!                        Redis invokes `free` callback -> graph_free()
//! ```

use crate::config::{CONFIGURATION_CACHE_SIZE, CONFIGURATION_VKEY_MAX_ENTITY_COUNT};
use crate::graph_core::{
    GRAPH_REGISTRY, RestoreDb, ThreadedGraph, graph_free, register_graph_at, select_db,
};
use crate::graph_registry::{DbKey, KeyName};
use crate::serializers;
use crate::serializers::decoder::LoadedKey;
use crate::serializers::encoder::build_multi_key_payloads;
use crate::serializers::{DECODE_STATE, KeySlice, VKEY_STATE};
use crate::telemetry;
use graph::graph::mvcc_graph::MvccGraph;
use graph::runtime::functions::{GraphFn, register_udf};
use graph::udf::get_udf_repo;
use parking_lot::RwLock;
use std::ffi::{CStr, CString};
use std::sync::Arc;
use std::{os::raw::c_void, ptr::null_mut};
use valkey_module::key::KeyFlags;
use valkey_module::logging::{log_notice, log_warning};
use valkey_module::raw::{
    self, RedisModuleCtx, RedisModuleIO, load_string_buffer, load_unsigned, save_string,
    save_unsigned,
};
use valkey_module::{
    Context, REDISMODULE_TYPE_METHOD_VERSION, RedisModuleEvent, RedisModuleTypeMethods,
    ValkeyError, ValkeyString, native_types::ValkeyType,
};

/// The configured `CACHE_SIZE`, for a graph an RDB callback is building.
///
/// Load callbacks run on the main thread, so the module's GIL-guarded config can
/// be read through the context Redis attaches to the IO handle.
unsafe fn io_cache_size(rdb: *mut RedisModuleIO) -> usize {
    let ctx = unsafe { raw::RedisModule_GetContextFromIO.unwrap()(rdb) };
    let context = Context::new(ctx);
    *CONFIGURATION_CACHE_SIZE.lock(&context) as usize
}

/// The logical database the key an RDB callback was invoked for is in.
unsafe fn io_db(rdb: *mut RedisModuleIO) -> i32 {
    unsafe { raw::RedisModule_GetDbIdFromIO.unwrap()(rdb) }
}

/// Run `f` with `ctx` switched to database `db`, then switch back. `None` when
/// `db` does not exist.
unsafe fn in_db<R>(
    ctx: *mut RedisModuleCtx,
    db: i32,
    f: impl FnOnce() -> R,
) -> Option<R> {
    unsafe {
        let _restore = RestoreDb::of(ctx);
        select_db(ctx, db).then(f)
    }
}

/// Run `f` once per non-empty logical database, with `ctx` switched to it.
unsafe fn for_each_db(
    ctx: *mut RedisModuleCtx,
    mut f: impl FnMut(),
) {
    unsafe {
        let _restore = RestoreDb::of(ctx);
        let mut db = 0;
        while select_db(ctx, db) {
            if raw::RedisModule_DbSize.unwrap()(ctx) > 0 {
                f();
            }
            db += 1;
        }
    }
}

// ---------------------------------------------------------------------------
// graphdata rdb_load / rdb_save
// ---------------------------------------------------------------------------

/// The Redis key name an RDB callback was invoked for.
unsafe fn io_key_name(rdb: *mut RedisModuleIO) -> KeyName {
    unsafe {
        let rm_key_name = raw::RedisModule_GetKeyNameFromIO.unwrap()(rdb);
        if rm_key_name.is_null() {
            return KeyName::new(b"");
        }
        let mut len: usize = 0;
        let ptr = raw::RedisModule_StringPtrLen.unwrap()(rm_key_name, &raw mut len);
        KeyName::new(std::slice::from_raw_parts(ptr.cast(), len))
    }
}

#[unsafe(no_mangle)]
unsafe extern "C" fn graph_rdb_load(
    rdb: *mut RedisModuleIO,
    encver: i32,
) -> *mut c_void {
    // Get the key name for looking up finalized graphs.
    let key_name = unsafe { io_key_name(rdb) };
    let db = unsafe { io_db(rdb) };

    match serializers::decoder::rdb_load_graph(rdb, db, encver, &key_name, unsafe {
        io_cache_size(rdb)
    }) {
        Ok(LoadedKey::Graph(graph)) => {
            // Single-key load (key_count == 1) -- graph is fully loaded.
            let mvcc = MvccGraph::from_graph(*graph);
            let graph_arc = mvcc.read();
            graph_arc.set_indexer_graph(graph_arc.clone());
            let tg = ThreadedGraph::from_mvcc(mvcc);
            let arc = Arc::new(RwLock::new(tg));
            register_graph_at(db, key_name, arc.clone());
            let boxed: Box<Arc<RwLock<ThreadedGraph>>> = Box::new(arc);
            Box::into_raw(boxed).cast()
        }
        Ok(LoadedKey::Partial { is_virtual }) => {
            // Multi-key load (key_count > 1) -- data stored in DECODE_STATE.
            // Check if all keys have already been loaded (inline finalization),
            // in which case we can return the real graph directly.
            {
                let mut decode_state = DECODE_STATE.lock();
                let graph_key: DbKey = (db, key_name.clone());
                if let Some(graph) = decode_state.finalized.remove(&graph_key) {
                    let mvcc = MvccGraph::from_graph(graph);
                    let graph_arc = mvcc.read();
                    graph_arc.set_indexer_graph(graph_arc.clone());
                    drop(graph_arc);
                    // If a placeholder Arc was already registered for this
                    // key (main key loaded in middle of stream), mutate it
                    // in place rather than re-registering a fresh Arc --
                    // that would displace the placeholder and leak any
                    // WriteMessages already routed through it.
                    let arc = if let Some(ph) = decode_state.placeholders.remove(&graph_key) {
                        ph.write().graph = mvcc;
                        ph
                    } else {
                        let tg = ThreadedGraph::from_mvcc(mvcc);
                        let arc = Arc::new(RwLock::new(tg));
                        register_graph_at(db, key_name.clone(), arc.clone());
                        arc
                    };
                    let boxed: Box<Arc<RwLock<ThreadedGraph>>> = Box::new(arc);
                    return Box::into_raw(boxed).cast();
                }
            }

            // Graph not yet finalized - more keys still need to load.
            // Return a placeholder that will be replaced later.
            let tg = ThreadedGraph::new(unsafe { io_cache_size(rdb) }, "__placeholder__");
            let arc = Arc::new(RwLock::new(tg));

            // Store an Arc clone keyed by graph name for later finalization.
            {
                let mut decode_state = DECODE_STATE.lock();
                decode_state
                    .placeholders
                    .insert((db, key_name.clone()), arc.clone());
            }

            // Only the graph's own key names a graph. A virtual key holds a
            // slice of one, under a name the module invented, and is deleted
            // as soon as the load ends -- registering it would put a second
            // entry for the same graph in the index every other subsystem
            // treats as the list of live graphs, and would make the pre-save
            // sweep offer it up as a graph to encode.
            if !is_virtual {
                register_graph_at(db, key_name, arc.clone());
            }

            // Hand ownership of a Box<Arc<...>> to Redis.
            let boxed: Box<Arc<RwLock<ThreadedGraph>>> = Box::new(arc);
            Box::into_raw(boxed).cast()
        }
        Err(e) => {
            log_rejected_key(rdb, &key_name, &e);
            null_mut()
        }
    }
}

/// Log why a load callback refused the value of `key_name`, in C's words.
///
/// To the *Redis* log, not stderr: Redis answers a failed module load with
/// "Check for modules log above for additional clues", and a daemonized server
/// with --logfile discards stderr entirely, so an `eprintln!` left every
/// rejected RDB unattributable. A value that ended early gets no line: Redis
/// reports the short read itself, as it does for C.
fn log_rejected_key(
    rdb: *mut RedisModuleIO,
    key_name: &KeyName,
    reason: &str,
) {
    if !raw::is_io_error(rdb) {
        log_warning(format!(
            "Failed loading graph key '{}': {}",
            log_text(key_name.text()),
            log_text(reason)
        ));
    }
}

/// `text` as it may go into a module log line. `RedisModule_Log` takes the
/// whole message as its printf format, and as a C string: a `%` in a key or
/// label name would run as a directive (a crash, or a write through `%n`), and a
/// NUL panics the logger, so `%` is doubled and control characters are written
/// as escapes (which also keeps a line break from starting a record of its own).
fn log_text(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    for c in text.chars() {
        match c {
            '%' => out.push_str("%%"),
            c if c.is_control() => out.extend(c.escape_debug()),
            c => out.push(c),
        }
    }
    out
}

#[unsafe(no_mangle)]
unsafe extern "C" fn graph_rdb_save(
    rdb: *mut RedisModuleIO,
    value: *mut c_void,
) {
    unsafe {
        let key_name = io_key_name(rdb);

        let graph_arc = &*(value.cast::<Arc<RwLock<ThreadedGraph>>>());
        // The graph's own key of a multi-key save carries key 0's slice.
        if save_key_slice(rdb, io_db(rdb), &key_name) {
            return;
        }

        // Direct encoding: use data_ptr() to bypass parking_lot RwLock which
        // deadlocks in the BGSAVE fork child when the write loop holds the write lock.
        let tg: &ThreadedGraph = &*graph_arc.data_ptr();
        let graph = tg.graph.read();
        serializers::encoder::rdb_save_graph(rdb, &graph, &key_name);
    }
}

/// Encode the slice of a multi-key graph `create_virtual_keys` assigned to
/// key `key_name` of database `db` -- the graph's own key or one of its virtual
/// keys. Returns `false` when this save assigned that key no slice.
unsafe fn save_key_slice(
    rdb: *mut RedisModuleIO,
    db: i32,
    key_name: &KeyName,
) -> bool {
    unsafe {
        let vkey_state = VKEY_STATE.lock();
        // Checked before building the lookup key: a BGSAVE child never has
        // virtual keys, and should allocate as little as it can.
        if vkey_state.vkey_map.is_empty() {
            return false;
        }
        let Some(slice) = vkey_state.vkey_map.get(&(db, key_name.clone())) else {
            return false;
        };
        let graph_key: DbKey = (db, slice.graph_name.clone());
        let key_count = 1 + vkey_state
            .graph_vkeys
            .get(&graph_key)
            .map_or(0, std::vec::Vec::len) as u64;
        let registry = GRAPH_REGISTRY.lock();
        let Some(graph) = registry.at(&graph_key) else {
            return false;
        };
        let tg: &ThreadedGraph = &*graph.data_ptr();
        let graph = tg.graph.read();
        serializers::encoder::rdb_save_graph_key(
            rdb,
            &graph,
            &slice.graph_name,
            &slice.payloads,
            key_count,
        );
        true
    }
}

// ---------------------------------------------------------------------------
// aux_save / aux_load
// ---------------------------------------------------------------------------

/// Write a NUL-terminated string, matching C's
/// `RedisModule_SaveStringBuffer(io, s, strlen(s) + 1)`.
///
/// `save_string` writes exactly `s.len()` bytes. C reads these buffers back as C
/// strings, so one arriving without its terminator leaves C reading whatever
/// follows it in the RDB: a library saved here as `XLib` loaded there as
/// `XLibte`, and none of its functions could be found afterwards. The listing
/// still showed a library, so it failed quietly.
fn save_string_nul(
    rdb: *mut RedisModuleIO,
    s: &str,
) {
    let mut buf = String::with_capacity(s.len() + 1);
    buf.push_str(s);
    buf.push('\0');
    save_string(rdb, &buf);
}

/// Drop the trailing NUL that both engines now write.
///
/// Without this a name read back from C is `"XLib\0"`, which registers nothing
/// findable and makes `deserialize` fail — and a failed aux load is not a
/// degraded load, it aborts the whole RDB: Redis reported
/// `Short read or OOM loading DB. Unrecoverable error, aborting now.` and the
/// server refused to start. One NUL is stripped rather than all trailing ones, so
/// a name that legitimately ends in NUL bytes is not silently altered further.
fn strip_trailing_nul(buf: &[u8]) -> String {
    let end = buf.strip_suffix(b"\0").unwrap_or(buf);
    String::from_utf8_lossy(end).to_string()
}

#[unsafe(no_mangle)]
unsafe extern "C" fn graph_aux_save(
    rdb: *mut RedisModuleIO,
    when: i32,
) {
    if when == raw::Aux::Before as i32 {
        // BEFORE_RDB: Save UDF libraries. C's `AUXSave` writes exactly this —
        // count, then a NUL-terminated (name, script) per library.
        let repo = get_udf_repo();
        let libs = repo.serialize();
        save_unsigned(rdb, libs.len() as u64);
        for (name, code) in &libs {
            save_string_nul(rdb, name);
            save_string_nul(rdb, code);
        }
    } else {
        // AFTER_RDB: Write placeholder so aux_load(AFTER_RDB) has something to read.
        save_unsigned(rdb, 0);
    }
}

#[unsafe(no_mangle)]
unsafe extern "C" fn graph_aux_load(
    rdb: *mut RedisModuleIO,
    _encver: i32,
    when: i32,
) -> i32 {
    if when == raw::Aux::Before as i32 {
        // BEFORE_RDB: no key of the file has been read yet. Load UDFs.
        DECODE_STATE.lock().begin_file();
        let Ok(count) = load_unsigned(rdb) else {
            return 1;
        };

        let repo = get_udf_repo();
        // The count is read from the file: it bounds the loop, which stops at
        // the first missing library, and sizes nothing.
        let mut libs = Vec::new();
        for _ in 0..count {
            let name = match load_string_buffer(rdb) {
                Ok(buf) => strip_trailing_nul(buf.as_ref()),
                Err(_) => return 1,
            };
            let code = match load_string_buffer(rdb) {
                Ok(buf) => strip_trailing_nul(buf.as_ref()),
                Err(_) => return 1,
            };
            libs.push((name, code));
        }

        repo.deserialize(&libs).map_or(1, |loaded_libs| {
            graph::runtime::functions::flush_udfs();
            for lib in &loaded_libs {
                for qname in &lib.function_names {
                    let graph_fn = Arc::new(GraphFn::new_udf(qname));
                    register_udf(qname, graph_fn);
                }
            }
            0
        })
    } else {
        // AFTER_RDB: Read placeholder, finalize pending multi-key graphs. A
        // file that ends here fails the load, as it does in C.
        if load_unsigned(rdb).is_err() {
            return 1;
        }
        finish_loading_graphs()
    }
}

/// The end of the keyspace in an RDB file, for an `aux_load` callback: installs
/// the multi-key graphs, and fails the load (1) when one of them lacks a key.
/// Its own key would otherwise hold an empty graph.
///
/// Slices without an own key waiting for them are dropped. C deletes virtual
/// keys in database 0 only, so the ones it loaded from a file of this module
/// can stay, and be saved again: next to a graph that is whole without them, or
/// after the graph was deleted.
fn finish_loading_graphs() -> i32 {
    finalize_pending_graphs();
    let mut decode_state = DECODE_STATE.lock();
    let mut is_missing_keys = false;
    for (graph_key, pg) in std::mem::take(&mut decode_state.pending) {
        let (db, graph_name) = &graph_key;
        let graph_name = log_text(graph_name.text());
        if decode_state.placeholders.contains_key(&graph_key) {
            is_missing_keys = true;
            log_warning(format!(
                "Failed loading graph key '{graph_name}': {} of its {} keys are missing (database {db})",
                pg.keys_remaining, pg.header.key_count,
            ));
        } else {
            log_notice(format!(
                "Ignored virtual keys of graph '{graph_name}' that no graph key needs (database {db})"
            ));
        }
    }
    decode_state.placeholders.clear();
    decode_state.loading_file = false;
    i32::from(is_missing_keys)
}

// ---------------------------------------------------------------------------
// Persistence event handler -- creates/deletes virtual keys
// ---------------------------------------------------------------------------

/// pthread_atfork prepare handler: materialize all pending GraphBLAS operations
/// before fork so the child process doesn't encounter held internal locks.
///
/// Only runs on the main thread (BGSAVE path). For non-main-thread forks
/// (RediSearch's ForkGC), we return immediately — mirroring the C port's
/// `_ForkPrepare`, which also opts out of graph-side synchronization for
/// ForkGC forks. ForkGC forks while holding the GIL (RediSearch
/// `fork_gc.c`), and its child only walks RediSearch's own data, so the graphs
/// need no preparation there.
///
/// On the main thread, BGSAVE is invoked from the Redis command loop which
/// already holds the GIL. Writers cannot be mid-mutation against the graph
/// at the moment BGSAVE forks because every writer must briefly take the
/// GIL during its commit phase, and the main thread holds it now.
///
/// # Safety
/// Called by libc before fork. Accesses graphs via data_ptr() (bypassing RwLock).
pub unsafe extern "C" fn pre_fork_prepare() {
    if !graph::thread_id::is_main_thread() {
        return;
    }
    let registry = GRAPH_REGISTRY.lock();
    for (_, graph) in registry.iter() {
        let tg: &ThreadedGraph = unsafe { &*graph.data_ptr() };
        let graph = tg.graph.read();
        graph.wait_all();
    }
}

/// Called by Redis persistence events. Before a save it creates the virtual keys
/// and strips the telemetry streams; after the save completes or fails it deletes
/// the virtual keys.
///
/// The strip runs at every kind of start, which is C's `_IsEventPersistenceStart`:
/// in the fork child of a BGSAVE, a diskless sync or an AOF rewrite it deletes the
/// child's copy only, so the live server keeps its telemetry; in a synchronous
/// `SAVE` or `DEBUG RELOAD` there is no copy, and the node's telemetry goes — which
/// is acceptable for a stream that is trimmed, best-effort and local.
///
/// # Safety
/// Called by Redis internals with a valid module context.
pub unsafe extern "C" fn on_persistence(
    ctx: *mut RedisModuleCtx,
    _eid: RedisModuleEvent,
    subevent: u64,
    _data: *mut c_void,
) {
    unsafe {
        match subevent {
            raw::REDISMODULE_SUBEVENT_PERSISTENCE_SYNC_RDB_START => {
                create_virtual_keys(ctx);
                strip_telemetry_streams(ctx);
            }
            raw::REDISMODULE_SUBEVENT_PERSISTENCE_RDB_START
            | raw::REDISMODULE_SUBEVENT_PERSISTENCE_AOF_START
            | raw::REDISMODULE_SUBEVENT_PERSISTENCE_SYNC_AOF_START => {
                // No virtual keys here: a graph saved without them is written whole
                // under its own key (`graph_rdb_save`). The first two run in a fork
                // child, where the registry lock the strip takes is the one
                // `on_fork_child` has already taken and released.
                strip_telemetry_streams(ctx);
            }
            raw::REDISMODULE_SUBEVENT_PERSISTENCE_ENDED
            | raw::REDISMODULE_SUBEVENT_PERSISTENCE_FAILED => {
                delete_virtual_keys(ctx);
            }
            #[allow(clippy::match_same_arms)]
            _ => {}
        }
    }
}

/// Delete the telemetry stream of every registered graph, so that none reaches the
/// snapshot about to be written. See [`telemetry::strip_stream`] for why.
///
/// The graphs come from `GRAPH_REGISTRY`, as in [`create_virtual_keys`]. A graph
/// that has left the registry is not there to be found, so `graph_free` queues its
/// stream and this pass deletes what is queued as well.
unsafe fn strip_telemetry_streams(ctx: *mut RedisModuleCtx) {
    telemetry::delete_streams_of_freed_graphs(ctx);
    // Names copied out and the lock released before any key is touched: deleting a
    // key calls back into the module (keyspace events), and nothing done under the
    // registry lock should be able to come back for it.
    let names: Vec<DbKey> = GRAPH_REGISTRY
        .lock()
        .iter()
        .map(|(key, _)| key.clone())
        .collect();
    for (db, name) in &names {
        telemetry::strip_stream_in_db(ctx, *db, name);
    }
}

// ---------------------------------------------------------------------------
// Virtual key management helpers
// ---------------------------------------------------------------------------

/// Create this save's virtual keys, one set per graph that needs more than a
/// single RDB key.
///
/// The graphs come from `GRAPH_REGISTRY`, the module's own index of what it
/// holds -- C's `_CreateKeySpaceMetaKeys` walks `Globals_ScanGraphs` for the
/// same reason. This used to `SCAN TYPE graphdata` instead and then had to
/// decide, key by key, which of the results were real graphs and which were
/// the module's own bookkeeping; it decided by the graph's *name*, and since
/// the name is whatever key the client chose, `GRAPH.QUERY __placeholder_x`
/// produced a graph the very next `SAVE` deleted (#2773). Asking the registry
/// removes the question: bookkeeping keys are never registered as graphs.
///
/// A graph's virtual keys are created in the graph's own database, next to its
/// key, so that loading them back folds them into the right graph even when
/// another database holds a graph of the same name (#2782). C creates them in
/// whatever database the event context selects, which is only right while every
/// graph is in database 0.
pub unsafe fn create_virtual_keys(ctx: *mut RedisModuleCtx) {
    unsafe {
        // Delete stale graphmeta keys (virtual keys left by an earlier load or save).
        delete_stale_graphmeta_keys(ctx);

        let graphs: Vec<(DbKey, Arc<RwLock<ThreadedGraph>>)> = GRAPH_REGISTRY
            .lock()
            .iter()
            .map(|(key, graph)| (key.clone(), graph.clone()))
            .collect();

        let mut vkey_state = VKEY_STATE.lock();
        vkey_state.clear();

        let context = Context::new(ctx);
        let vkey_max = *CONFIGURATION_VKEY_MAX_ENTITY_COUNT.lock(&context);

        for (key, graph) in &graphs {
            let _ = in_db(ctx, key.0, || {
                create_graph_virtual_keys(ctx, &mut vkey_state, vkey_max, key, graph);
            });
        }
    }
}

/// [`create_virtual_keys`] for one graph, with `ctx` already in the graph's database.
unsafe fn create_graph_virtual_keys(
    ctx: *mut RedisModuleCtx,
    vkey_state: &mut serializers::VirtualKeyState,
    vkey_max: i64,
    graph_key: &DbKey,
    graph_ref: &Arc<RwLock<ThreadedGraph>>,
) {
    let (db, graph_name) = graph_key;
    unsafe {
        // A key the server deleted in the background is not saved, though the
        // registry still lists its graph (see `GRAPH_REGISTRY`): virtual keys
        // alone would load as slices of a graph that never completes.
        if !key_holds_graph(&Context::new(ctx), graph_name.as_bytes(), graph_ref) {
            return;
        }

        // SAFETY: In the BGSAVE fork child, this process is single-threaded.
        // Threads that held the parking_lot RwLock at fork time are gone,
        // so lock acquisition would deadlock. We bypass the lock entirely
        // via data_ptr(). This is safe because no concurrent access exists
        // in the single-threaded fork child.
        // For synchronous SAVE (main thread), query threads only access
        // the graph through MvccGraph's committed version (Arc clone),
        // so reading ThreadedGraph fields here is also safe.
        let tg: &ThreadedGraph = &*graph_ref.data_ptr();
        let graph = tg.graph.read();

        let multi_payloads = build_multi_key_payloads(&graph, vkey_max as u64);
        let key_count = multi_payloads.len();

        if key_count <= 1 {
            // Single-key graph: no virtual keys needed.
            // graph_rdb_save will encode directly.
            return;
        }

        let virtual_key_count = key_count - 1;
        let mut vkey_names = Vec::with_capacity(virtual_key_count);

        // Store key 0's payloads under the graph name.
        vkey_state.vkey_map.insert(
            graph_key.clone(),
            KeySlice {
                graph_name: graph_name.clone(),
                payloads: multi_payloads[0].clone(),
            },
        );

        // Create virtual keys for keys 1..N.
        for payloads in multi_payloads.iter().skip(1) {
            let uuid = uuid_v4();
            let name = graph_name.as_bytes();
            let vkey_name = if name.contains(&b'{') {
                [name, b"_", uuid.as_bytes()].concat()
            } else {
                [b"{", name, b"}", name, b"_", uuid.as_bytes()].concat()
            };
            let vkey_name = KeyName::new(&vkey_name);

            vkey_state.vkey_map.insert(
                (*db, vkey_name.clone()),
                KeySlice {
                    graph_name: graph_name.clone(),
                    payloads: payloads.clone(),
                },
            );

            // Create the Redis key.
            let rm_str = raw::RedisModule_CreateString.unwrap()(
                ctx,
                vkey_name.as_bytes().as_ptr().cast(),
                vkey_name.as_bytes().len(),
            );
            let key = raw::RedisModule_OpenKey.unwrap()(ctx, rm_str, raw::KeyMode::WRITE.bits());
            // Must pass a non-null value; Redis skips keys with null values during RDB save.
            // The slice is encoded from `vkey_map` by `graphmeta_rdb_save`, so the
            // value is only the dummy `graphmeta_free` expects. Typed `graphmeta`,
            // as C types its own virtual keys -- see the module docs (#3160).
            let value = Box::into_raw(Box::new(0u8)).cast();
            raw::RedisModule_ModuleTypeSetValue.unwrap()(
                key,
                *GRAPHMETA_TYPE.raw_type.borrow(),
                value,
            );
            raw::RedisModule_CloseKey.unwrap()(key);
            raw::RedisModule_FreeString.unwrap()(ctx, rm_str);

            vkey_names.push(vkey_name);
        }

        vkey_state.graph_vkeys.insert(graph_key.clone(), vkey_names);

        log_notice(format!(
            "Created {virtual_key_count} virtual keys for graph {graph_name}"
        ));
    }
}

/// Drop the virtual keys this save created, once the save has ended.
///
/// By name, from `VKEY_STATE` -- the same list `create_virtual_keys` built.
/// This is C's `_ClearKeySpaceMetaKeys(ctx, /*decode=*/false)` over
/// `GraphEncodeContext`'s meta keys.
pub unsafe fn delete_virtual_keys(ctx: *mut RedisModuleCtx) {
    unsafe {
        let mut vkey_state = VKEY_STATE.lock();

        for ((db, graph_name), vkey_names) in &vkey_state.graph_vkeys {
            let count = vkey_names.len();
            let _ = in_db(ctx, *db, || {
                for vkey_name in vkey_names {
                    delete_key(ctx, vkey_name);
                }
            });
            log_notice(format!(
                "Deleted {count} virtual keys for graph {graph_name}"
            ));
        }

        vkey_state.clear();
    }
}

/// Delete one Redis key by name.
unsafe fn delete_key(
    ctx: *mut RedisModuleCtx,
    key_name: &KeyName,
) {
    unsafe {
        let key_name = key_name.as_bytes();
        let rm_str =
            raw::RedisModule_CreateString.unwrap()(ctx, key_name.as_ptr().cast(), key_name.len());
        let key = raw::RedisModule_OpenKey.unwrap()(ctx, rm_str, raw::KeyMode::WRITE.bits());
        raw::RedisModule_DeleteKey.unwrap()(key);
        raw::RedisModule_CloseKey.unwrap()(key);
        raw::RedisModule_FreeString.unwrap()(ctx, rm_str);
    }
}

/// Whether the Redis key `key_name` currently holds exactly `graph`.
///
/// Compares the stored value's inner allocation rather than any name, so a key that
/// is gone, or that another graph has taken, is rejected, and so is a key of another
/// type, or holding another module's value.
///
/// This asks the server's keyspace, not the registry
/// [`graph_is_registered`](crate::graph_core::graph_is_registered) asks. The two can
/// disagree: see [`GRAPH_REGISTRY`]. The GIL must be held. Opened `NOTOUCH`, so the
/// check does not update the key's LRU/LFU.
pub fn key_holds_graph(
    ctx: &Context,
    key_name: &[u8],
    graph: &Arc<RwLock<ThreadedGraph>>,
) -> bool {
    // NULL context, so Redis does not tie the string to an auto-memory pool that
    // outlives the call.
    let rm_str = ValkeyString::create_from_slice(null_mut(), key_name);
    let key = ctx.open_key_with_flags(&rm_str, KeyFlags::NOTOUCH);
    matches!(
        key.get_value::<Arc<RwLock<ThreadedGraph>>>(&GRAPH_TYPE),
        Ok(Some(held)) if held.data_ptr() == graph.data_ptr()
    )
}

/// Delete every graphmeta key, in every database -- virtual keys some earlier
/// load or save left behind.
unsafe fn delete_stale_graphmeta_keys(ctx: *mut RedisModuleCtx) {
    unsafe {
        for_each_db(ctx, || {
            let mut keys_to_delete = Vec::new();
            scan_keys_by_type(
                ctx,
                c"SCAN",
                c"TYPE",
                c"graphmeta",
                c"ccc",
                &mut keys_to_delete,
            );

            for key_name in &keys_to_delete {
                delete_key(ctx, key_name);
            }
        });
    }
}

/// Drop the virtual keys an RDB load brought in, once the load has ended.
///
/// A multi-key graph arrives as several keys; the load folds them all into one
/// graph, stored at the key the graph names, and the rest have nothing left to
/// hold. `DECODE_STATE.meta_keys` is the list of exactly those keys, built as
/// they were decoded -- C's `_ClearKeySpaceMetaKeys(ctx, /*decode=*/true)`
/// working from `GraphDecodeContext`'s meta-key list. Nothing is inferred from
/// a key's name or contents: the module deletes the keys it knows it made.
///
/// Graphmeta-typed keys are also swept by type, which catches virtual keys
/// of a graph whose slices never all arrived.
pub unsafe fn delete_stale_virtual_keys(ctx: *mut RedisModuleCtx) {
    unsafe {
        delete_stale_graphmeta_keys(ctx);

        let meta_keys = std::mem::take(&mut DECODE_STATE.lock().meta_keys);
        for (db, key_name) in &meta_keys {
            let _ = in_db(ctx, *db, || delete_key(ctx, key_name));
        }
        if !meta_keys.is_empty() {
            log_notice(format!(
                "Deleted {} virtual keys left by the RDB load",
                meta_keys.len()
            ));
        }
    }
}

unsafe fn scan_keys_by_type(
    ctx: *mut RedisModuleCtx,
    scan_cmd: &CStr,
    type_arg: &CStr,
    type_name: &CStr,
    fmt: &CStr,
    out: &mut Vec<KeyName>,
) {
    unsafe {
        let mut cursor_val = c"0".to_owned();

        loop {
            let reply = raw::RedisModule_Call.unwrap()(
                ctx,
                scan_cmd.as_ptr(),
                fmt.as_ptr(),
                cursor_val.as_ptr(),
                type_arg.as_ptr(),
                type_name.as_ptr(),
            );
            if reply.is_null() {
                break;
            }

            let reply_type = raw::call_reply_type(reply);
            if reply_type != raw::ReplyType::Array {
                raw::free_call_reply(reply);
                break;
            }

            let len = raw::call_reply_length(reply);
            if len < 2 {
                raw::free_call_reply(reply);
                break;
            }

            let cursor_reply = raw::call_reply_array_element(reply, 0);
            let mut cursor_len: usize = 0;
            let cursor_ptr =
                raw::RedisModule_CallReplyStringPtr.unwrap()(cursor_reply, &raw mut cursor_len);
            let new_cursor = std::str::from_utf8_unchecked(std::slice::from_raw_parts(
                cursor_ptr.cast(),
                cursor_len,
            ));
            let done = new_cursor == "0";

            let arr_reply = raw::call_reply_array_element(reply, 1);
            let arr_len = raw::call_reply_length(arr_reply);

            for i in 0..arr_len {
                let elem = raw::call_reply_array_element(arr_reply, i);
                let mut name_len: usize = 0;
                let kptr = raw::RedisModule_CallReplyStringPtr.unwrap()(elem, &raw mut name_len);
                out.push(KeyName::new(std::slice::from_raw_parts(
                    kptr.cast::<u8>(),
                    name_len,
                )));
            }

            cursor_val = CString::new(new_cursor).unwrap();
            raw::free_call_reply(reply);

            if done {
                break;
            }
        }
    }
}

/// Finalize any pending multi-key graph loads from DECODE_STATE.
///
/// This handles two scenarios:
/// 1. Graphs already finalized inline (stored in decode_state.finalized)
/// 2. Graphs with keys_remaining == 0 that haven't been finalized yet
///
/// In both cases, the placeholder ThreadedGraph's inner MvccGraph is replaced
/// using the raw pointer stored during graph_rdb_load.
pub fn finalize_pending_graphs() {
    let mut decode_state = DECODE_STATE.lock();

    // First, handle graphs that were already finalized inline during rdb_load_graph.
    let finalized_names: Vec<DbKey> = decode_state.finalized.keys().cloned().collect();
    for graph_name in &finalized_names {
        if let Some(graph) = decode_state.finalized.remove(graph_name) {
            let placeholder = decode_state.placeholders.remove(graph_name);
            install_graph(graph_name.1.text(), graph, placeholder);
        }
    }

    // Then, handle graphs with keys_remaining == 0 (finalized via the old path).
    let pending_names: Vec<DbKey> = decode_state
        .pending
        .iter()
        .filter(|(_, pg)| pg.keys_remaining == 0)
        .map(|(name, _)| name.clone())
        .collect();

    for graph_name in &pending_names {
        let pg = decode_state.pending.remove(graph_name).unwrap();
        let placeholder = decode_state.placeholders.remove(graph_name);

        match serializers::decoder::finalize_pending_graph(pg) {
            Ok(graph) => install_graph(graph_name.1.text(), graph, placeholder),
            Err(e) => log_warning(format!(
                "FalkorDB: failed to finalize graph '{}' in database {}: {}",
                log_text(graph_name.1.text()),
                graph_name.0,
                log_text(&e)
            )),
        }
    }

    // Only clear if all pending graphs have been finalized.
    if decode_state.pending.is_empty() && decode_state.finalized.is_empty() {
        decode_state.placeholders.clear();
    }
}

/// Install a finalized Graph into the placeholder ThreadedGraph.
fn install_graph(
    graph_name: &str,
    graph: graph::graph::graph::Graph,
    placeholder: Option<Arc<RwLock<ThreadedGraph>>>,
) {
    let mvcc = MvccGraph::from_graph(graph);
    let graph_arc = mvcc.read();
    graph_arc.set_indexer_graph(graph_arc.clone());
    drop(graph_arc);

    if let Some(ph) = placeholder {
        let mut placeholder_tg = ph.write();
        // Replace ONLY the inner MvccGraph. Preserving the existing sender,
        // receiver, write_loop, and slow_log keeps any WriteMessages that
        // were already enqueued against the placeholder reachable by the
        // write loop — otherwise blocked clients in `waiting` state would
        // never be replied to.
        placeholder_tg.graph = mvcc;
    } else {
        log_warning(format!(
            "FalkorDB: WARNING - no placeholder pointer for graph '{}', graph data will be lost",
            log_text(graph_name)
        ));
    }
}

/// Generate a simple UUID v4 string.
fn uuid_v4() -> String {
    use std::sync::atomic::{AtomicU64, Ordering};
    use std::time::{SystemTime, UNIX_EPOCH};
    static COUNTER: AtomicU64 = AtomicU64::new(0);
    let t = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_nanos();
    let seq = COUNTER.fetch_add(1, Ordering::Relaxed);
    let [f1, f2, f3, f4, f5] = uuid_fields(t as u64, seq);
    format!("{f1:08x}-{f2:04x}-4{f3:03x}-{f4:04x}-{f5:012x}")
}

/// The five printed fields of the name [`uuid_v4`] gives for clock reading `t`
/// and call number `seq`.
///
/// The clock and the counter go in separate fields rather than being mixed:
/// `t ^ seq` gave two calls the same name whenever the clock moved by exactly
/// the bits the counter did (`4 ^ 2 == 5 ^ 3`), and the second virtual key then
/// replaced the first one's slice of the graph. The last 48 bits are `seq` times
/// an odd constant, a bijection modulo 2^48, so names differ for every call in
/// a process whatever the clock does; the clock keeps them apart across restarts.
const fn uuid_fields(
    t: u64,
    seq: u64,
) -> [u64; 5] {
    let a = t;
    let b = seq
        .wrapping_mul(6_364_136_223_846_793_005)
        .wrapping_add(1_442_695_040_888_963_407);
    [
        a >> 32,
        (a >> 16) & 0xFFFF,
        a & 0xFFF,
        0x8000 | (b & 0x3FFF),
        b & 0xFFFF_FFFF_FFFF,
    ]
}

/// Names must stay distinct, checked at compile time because this crate's unit
/// tests cannot run outside Redis: its global allocator is Redis's.
///
/// Consecutive calls can share a clock reading, so the invariant the fix relies
/// on is the counter's: the last field must be a bijection of `seq` modulo 2^48.
/// It is checked by recovering `seq` from that field (`f5 - add` times the
/// multiplier's inverse) at several clock readings, including counters past
/// 2^47; an even multiplier, a narrower mask or mixing the clock back in all
/// break the round trip.
const _: () = {
    const fn same_fields(
        a: [u64; 5],
        b: [u64; 5],
    ) -> bool {
        let mut i = 0;
        let mut same = true;
        while i < 5 {
            same &= a[i] == b[i];
            i += 1;
        }
        same
    }
    const MASK: u64 = 0xFFFF_FFFF_FFFF;
    // The counter field is `seq * MUL + ADD` (mod 2^48): MUL and ADD read back
    // from `uuid_fields` itself, so the check follows the code.
    let add = uuid_fields(0, 0)[4];
    let mul = uuid_fields(0, 1)[4].wrapping_sub(add) & MASK;
    // Inverse of `mul` modulo 2^64 by Newton's iteration; only exists if odd.
    let mut inv = mul;
    let mut k = 0;
    while k < 6 {
        inv = inv.wrapping_mul(2u64.wrapping_sub(mul.wrapping_mul(inv)));
        k += 1;
    }
    let clocks = [0u64, 4, 5, 1_700_000_000_000_000_000, u64::MAX];
    let seqs = [0u64, 1, 2, 3, 1 << 20, (1 << 47) + 1, MASK];
    let mut c = 0;
    while c < clocks.len() {
        let mut s = 0;
        while s < seqs.len() {
            let f5 = uuid_fields(clocks[c], seqs[s])[4];
            assert!(
                f5.wrapping_sub(add).wrapping_mul(inv) & MASK == seqs[s],
                "the counter field is not a bijection of seq modulo 2^48"
            );
            s += 1;
        }
        c += 1;
    }
    let t = 1_700_000_000_000_000_000u64;
    assert!(
        !same_fields(uuid_fields(t, 0), uuid_fields(t, 1))
            && !same_fields(uuid_fields(t, 1), uuid_fields(t, 2)),
        "virtual key names collide for consecutive seq at one clock reading"
    );
    // The reported regression pair still differs.
    assert!(
        !same_fields(uuid_fields(4, 2), uuid_fields(5, 3)),
        "virtual key names collide for (t=4, seq=2) and (t=5, seq=3)"
    );
};

/// Error `valkey-module` returns when a key holds a different module type.
const WRONG_TYPE_VALKEY: &str = "Existing key has wrong Valkey type";
/// The wording clients have always seen for that error, kept stable across the
/// switch from `redis-module` to `valkey-module`.
const WRONG_TYPE_COMPAT: &str = "Existing key has wrong Redis type";

/// `map_err` adapter for `get_value(&GRAPH_TYPE)` and `set_value(&GRAPH_TYPE, ..)`,
/// which both check the key's type: keeps the client-visible wrong-type error
/// identical to the one `redis-module` produced.
pub fn wrong_type_compat(err: ValkeyError) -> ValkeyError {
    match err {
        ValkeyError::Str(msg) if msg == WRONG_TYPE_VALKEY => ValkeyError::Str(WRONG_TYPE_COMPAT),
        other => other,
    }
}

// ---------------------------------------------------------------------------
// Type statics
// ---------------------------------------------------------------------------

pub static GRAPH_TYPE: ValkeyType = ValkeyType::new(
    "graphdata",
    serializers::ENCODING_VERSION,
    RedisModuleTypeMethods {
        version: REDISMODULE_TYPE_METHOD_VERSION as u64,
        rdb_load: Some(graph_rdb_load),
        rdb_save: Some(graph_rdb_save),
        aof_rewrite: None,
        free: Some(graph_free),

        mem_usage: None,
        digest: None,

        aux_load: Some(graph_aux_load),
        aux_save: None,
        aux_save2: Some(graph_aux_save),
        aux_save_triggers: 3, // REDISMODULE_AUX_BEFORE_RDB | REDISMODULE_AUX_AFTER_RDB

        free_effort: None,
        unlink: None,
        copy: None,
        defrag: None,

        copy2: None,
        free_effort2: None,
        mem_usage2: None,
        unlink2: None,
    },
);

// ---------------------------------------------------------------------------
// graphmeta -- virtual keys, in the type both engines give them.
//
// C FalkorDB registers "graphmeta" too, and loads a key of this type as a
// slice of the graph its header names. We register aux_load so Rust can
// consume the graphmeta AUX data older C versions emit, but omit aux_save:
// Rust's AUX data travels with "graphdata".
// ---------------------------------------------------------------------------

/// Load a graphmeta virtual key, written by either engine.
#[unsafe(no_mangle)]
unsafe extern "C" fn graphmeta_rdb_load(
    rdb: *mut RedisModuleIO,
    encver: i32,
) -> *mut c_void {
    let key_name = unsafe { io_key_name(rdb) };
    let db = unsafe { io_db(rdb) };
    match serializers::decoder::rdb_load_graph(rdb, db, encver, &key_name, unsafe {
        io_cache_size(rdb)
    }) {
        Ok(_) => {
            // Return a non-null dummy value. Redis needs non-null for successful load.
            Box::into_raw(Box::new(0u8)).cast()
        }
        Err(e) => {
            log_rejected_key(rdb, &key_name, &e);
            null_mut()
        }
    }
}

/// Save callback for graphmeta keys: encode the slice `create_virtual_keys`
/// assigned this virtual key.
///
/// A graphmeta key this save did not create -- one left over from a load,
/// which `delete_stale_virtual_keys` should have removed -- writes nothing.
#[unsafe(no_mangle)]
unsafe extern "C" fn graphmeta_rdb_save(
    rdb: *mut RedisModuleIO,
    _value: *mut c_void,
) {
    unsafe {
        let key_name = io_key_name(rdb);
        save_key_slice(rdb, io_db(rdb), &key_name);
    }
}

/// Free callback for graphmeta keys. These hold a dummy u8 value.
#[unsafe(no_mangle)]
unsafe extern "C" fn graphmeta_free(value: *mut c_void) {
    if !value.is_null() {
        unsafe {
            drop(Box::from_raw(value.cast::<u8>()));
        }
    }
}

/// Consume C FalkorDB's graphmeta AUX data during RDB load.
#[unsafe(no_mangle)]
unsafe extern "C" fn graphmeta_aux_load(
    rdb: *mut RedisModuleIO,
    _encver: i32,
    when: i32,
) -> i32 {
    if load_unsigned(rdb).is_err() {
        return 1;
    }
    if when == raw::Aux::After as i32 {
        return finish_loading_graphs();
    }
    0
}

pub static GRAPHMETA_TYPE: ValkeyType = ValkeyType::new(
    "graphmeta",
    serializers::ENCODING_VERSION,
    RedisModuleTypeMethods {
        version: REDISMODULE_TYPE_METHOD_VERSION as u64,
        rdb_load: Some(graphmeta_rdb_load),
        rdb_save: Some(graphmeta_rdb_save),
        aof_rewrite: None,
        free: Some(graphmeta_free),

        mem_usage: None,
        digest: None,

        // aux_load only — consume C's graphmeta AUX data but never emit it.
        aux_load: Some(graphmeta_aux_load),
        aux_save: None,
        aux_save2: None,
        aux_save_triggers: 3,

        free_effort: None,
        unlink: None,
        copy: None,
        defrag: None,

        copy2: None,
        free_effort2: None,
        mem_usage2: None,
        unlink2: None,
    },
);

#[cfg(test)]
mod tests {
    use super::log_text;

    #[test]
    fn log_text_escapes_what_the_logger_would_read_as_format_or_c_string() {
        assert_eq!(log_text("g"), "g");
        assert_eq!(log_text("g%s%n"), "g%%s%%n");
        assert_eq!(log_text("g\0x\ny"), "g\\0x\\ny");
        assert_eq!(log_text("label 'é'"), "label 'é'");
    }
}
