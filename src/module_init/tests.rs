use super::{on_fork_child, register_fork_handlers};
use crate::graph_core::{
    GRAPH_REGISTRY, GRAPH_REGISTRY_FORK_LOCK, ThreadedGraph, graph_free, register_graph,
};
use graph::graph::{graph::Graph, graphblas::matrix::init, mvcc_graph::MvccGraph};
use graph::index::index_docs::IndexDocs;
use graph::thread_id::{process_is_child, set_main_thread};
use parking_lot::RwLock;
use std::iter::once;
use std::process::Command;
use std::sync::atomic::{AtomicBool, AtomicU8, Ordering};
use std::sync::{Arc, TryLockError};
use std::thread;
use std::time::{Duration, Instant};

static PROBE: AtomicU8 = AtomicU8::new(0);

#[repr(u8)]
pub enum ForkLockPoint {
    FreeRegistryRequest = 1,
    PrepareGateRequest = 2,
    FreeRegistryDone = 3,
}

static RENDEZVOUS: AtomicBool = AtomicBool::new(false);
static EVENT: AtomicU8 = AtomicU8::new(0);
static ACK: AtomicU8 = AtomicU8::new(0);
static START_FORK: AtomicBool = AtomicBool::new(false);

pub fn observe_fork_lock(point: ForkLockPoint) {
    if RENDEZVOUS.load(Ordering::Acquire) {
        let point = point as u8;
        EVENT.store(point, Ordering::Release);
        wait_for(&ACK, point);
    }
}

fn wait_for(
    slot: &AtomicU8,
    value: u8,
) {
    while slot.load(Ordering::Acquire) != value {
        thread::yield_now();
    }
}

fn fail(
    message: &[u8],
    code: i32,
) -> ! {
    // A controller panic could strand the forking thread in a callback.
    unsafe {
        libc::write(libc::STDERR_FILENO, message.as_ptr().cast(), message.len());
        libc::_exit(code)
    }
}

fn gate_is_held() -> bool {
    matches!(
        GRAPH_REGISTRY_FORK_LOCK.try_lock(),
        Err(TryLockError::WouldBlock)
    )
}

fn observe_prepared_locks() {
    let acquired = GRAPH_REGISTRY.try_lock().is_some();
    let gate_held = gate_is_held();
    PROBE.store(
        if acquired {
            2
        } else if gate_held {
            3
        } else {
            4
        },
        Ordering::Release,
    );
}

fn free_before_prepare(kept: &Arc<RwLock<ThreadedGraph>>) {
    EVENT.store(0, Ordering::Release);
    ACK.store(0, Ordering::Release);
    PROBE.store(0, Ordering::Release);
    START_FORK.store(false, Ordering::Release);
    RENDEZVOUS.store(true, Ordering::Release);
    // Keep another Arc alive across removal and fork, so this schedule does
    // not depend on the detached drop thread finishing graph destruction.
    let freed = new_graph("freed");
    let ptr = Box::into_raw(Box::new(freed.clone())) as usize;
    let free = thread::spawn(move || unsafe { graph_free(ptr as *mut _) });
    let controller = thread::spawn(move || {
        wait_for(&EVENT, ForkLockPoint::FreeRegistryRequest as u8);
        if !gate_is_held() {
            fail(b"free must own fork lock before registry\n", 5);
        }
        if GRAPH_REGISTRY.try_lock().is_none() {
            fail(b"free acquired registry before its request\n", 6);
        }
        START_FORK.store(true, Ordering::Release);
        wait_for(&EVENT, ForkLockPoint::PrepareGateRequest as u8);
        if GRAPH_REGISTRY.try_lock().is_none() {
            fail(b"prepare acquired registry before fork lock\n", 7);
        }
        // Prepare stays paused before its gate acquisition. Only the actual
        // free callback can own either lock at the next observation.
        ACK.store(ForkLockPoint::FreeRegistryRequest as u8, Ordering::Release);
        wait_for(&EVENT, ForkLockPoint::FreeRegistryDone as u8);
        if GRAPH_REGISTRY.try_lock().is_some() {
            fail(b"free lost registry before final use\n", 8);
        }
        if !gate_is_held() {
            fail(b"free released fork lock before final registry use\n", 9);
        }
        ACK.store(ForkLockPoint::FreeRegistryDone as u8, Ordering::Release);
        if free.join().is_err() {
            fail(b"free callback did not return normally\n", 10);
        }
        if GRAPH_REGISTRY.try_lock().is_none() || GRAPH_REGISTRY_FORK_LOCK.try_lock().is_err() {
            fail(b"free callback did not release fork locks\n", 11);
        }
        ACK.store(ForkLockPoint::PrepareGateRequest as u8, Ordering::Release);
        wait_for(&PROBE, 1);
        observe_prepared_locks();
    });
    while !START_FORK.load(Ordering::Acquire) {
        thread::yield_now();
    }
    let pid = unsafe { libc::fork() };
    if pid == 0 {
        let ok = GRAPH_REGISTRY_FORK_LOCK.try_lock().is_ok()
            && GRAPH_REGISTRY.try_lock().is_some_and(|registry| {
                registry.len() == 1
                    && Arc::ptr_eq(&registry["kept"], kept)
                    && kept.read().graph.read().label_node_count("L") == 1
            });
        unsafe { libc::_exit(i32::from(!ok || !process_is_child())) };
    }
    wait_child(pid, None);
    controller.join().unwrap();
    assert_eq!(freed.read().graph.read().label_node_count("L"), 1);
    RENDEZVOUS.store(false, Ordering::Release);
    assert!(GRAPH_REGISTRY_FORK_LOCK.try_lock().is_ok());
    let registry = GRAPH_REGISTRY.try_lock().unwrap();
    assert_eq!(registry.len(), 1);
    assert!(Arc::ptr_eq(&registry["kept"], kept));
    assert!(kept.read().graph.read().is_synced());
}

// Registered before the module's callbacks: prepare handlers run in reverse
// order, so this observes the interval after the real prepare and before fork.
unsafe extern "C" fn check_prepared_registry() {
    PROBE.store(1, Ordering::Release);
    loop {
        match PROBE.load(Ordering::Acquire) {
            2 => fail(b"registry became available between prepare and fork\n", 2),
            3 => return,
            4 => fail(b"fork lock became available between prepare and fork\n", 4),
            _ => thread::yield_now(),
        }
    }
}

fn new_graph(name: &str) -> Arc<RwLock<ThreadedGraph>> {
    let mut graph = Graph::new(16, 16, 1, 0, name);
    graph.get_label_id_mut("L");
    graph.create_nodes(&once(0).collect()).unwrap();
    graph.set_node_labels_product(&[0], &[0], &mut IndexDocs::default(), true);
    assert!(!graph.is_synced());
    let graph = Arc::new(RwLock::new(ThreadedGraph::from_mvcc(
        MvccGraph::from_graph(graph),
    )));
    register_graph(name.to_string(), graph.clone());
    graph
}

fn wait_child(
    pid: libc::pid_t,
    signal: Option<i32>,
) {
    assert!(pid > 0, "fork failed");
    let mut status = 0;
    let deadline = Instant::now() + Duration::from_secs(10);
    loop {
        let result = unsafe { libc::waitpid(pid, &raw mut status, libc::WNOHANG) };
        if result == pid {
            break;
        }
        assert_eq!(result, 0, "waitpid failed");
        if Instant::now() >= deadline {
            unsafe {
                libc::kill(pid, libc::SIGKILL);
                libc::waitpid(pid, &raw mut status, 0);
            }
            panic!("child did not complete");
        }
        thread::sleep(Duration::from_millis(1));
    }
    if let Some(signal) = signal {
        assert!(libc::WIFSIGNALED(status));
        assert_eq!(libc::WTERMSIG(status), signal);
    } else {
        assert!(libc::WIFEXITED(status), "child status: {status}");
        assert_eq!(libc::WEXITSTATUS(status), 0);
    }
}

fn main_thread_forks() {
    unsafe {
        assert_eq!(
            libc::pthread_atfork(Some(check_prepared_registry), None, None),
            0
        );
        assert_eq!(register_fork_handlers(), 0);
    }
    for populated in [false, true] {
        let kept = populated.then(|| new_graph("kept"));
        if let Some(kept) = &kept {
            // Cover a callback already in flight, before the prepare-first
            // cases can admit an incorrectly ungated registry contender.
            for _ in 0..2 {
                free_before_prepare(kept);
            }
        }
        for _ in 0..2 {
            let freed = populated.then(|| new_graph("freed"));
            let ptr = freed.map(|graph| Box::into_raw(Box::new(graph)) as usize);
            PROBE.store(0, Ordering::Release);
            let worker = thread::spawn(move || {
                while PROBE.load(Ordering::Acquire) != 1 {
                    thread::yield_now();
                }
                observe_prepared_locks();
                if let Some(ptr) = ptr {
                    // The same GIL-free callback used by asynchronous FLUSHALL.
                    unsafe { graph_free(ptr as *mut _) };
                }
            });
            let pid = unsafe { libc::fork() };
            if pid == 0 {
                // on_fork_child has already taken the first registry lock. Check
                // it was released too, and that the child kept its own snapshot.
                let ok = GRAPH_REGISTRY_FORK_LOCK.try_lock().is_ok()
                    && GRAPH_REGISTRY.try_lock().is_some_and(|registry| {
                        registry.len() == (if populated { 2 } else { 0 })
                            && registry
                                .values()
                                .all(|graph| graph.read().graph.read().label_node_count("L") == 1)
                    });
                unsafe { libc::_exit(i32::from(!ok || !process_is_child())) };
            }
            wait_child(pid, None);
            if !populated {
                // There is no free callback to contend with this parent check.
                assert!(GRAPH_REGISTRY_FORK_LOCK.try_lock().is_ok());
            }
            worker.join().unwrap();
            assert!(GRAPH_REGISTRY_FORK_LOCK.try_lock().is_ok());
            assert!(!process_is_child());
            let registry = GRAPH_REGISTRY.try_lock().unwrap();
            assert_eq!(registry.len(), usize::from(populated));
            if let Some(kept) = &kept {
                assert!(Arc::ptr_eq(&registry["kept"], kept));
                assert!(kept.read().graph.read().is_synced());
            }
        }
    }
}

#[test]
fn fork_registry_handoff() {
    // atfork handlers and GraphBLAS initialization are process-global. Keep
    // these real-fork tests separate from the rest of the native test runner.
    let Ok(mode) = std::env::var("FALKORDB_FORK_TEST") else {
        for mode in ["main", "forkgc", "unsynced"] {
            let status = Command::new(std::env::current_exe().unwrap())
                .args([
                    "--exact",
                    "module_init::tests::fork_registry_handoff",
                    "--nocapture",
                ])
                .env("FALKORDB_FORK_TEST", mode)
                .status()
                .unwrap();
            assert_ne!(
                status.code(),
                Some(2),
                "registry became available between prepare and fork"
            );
            assert_ne!(
                status.code(),
                Some(4),
                "fork lock became available between prepare and fork"
            );
            assert!(status.success(), "{mode}: {status}");
        }
        return;
    };
    // A broken handoff must fail rather than hang the test runner. An alarm
    // termination is a test failure, never interpreted as evidence of deadlock.
    unsafe {
        libc::alarm(30);
        libc::setrlimit(
            libc::RLIMIT_CORE,
            &libc::rlimit {
                rlim_cur: 0,
                rlim_max: 0,
            },
        );
    }
    set_main_thread();
    init(
        Some(libc::malloc),
        Some(libc::calloc),
        Some(libc::realloc),
        Some(libc::free),
    )
    .unwrap();
    match mode.as_str() {
        "main" => main_thread_forks(),
        "forkgc" => {
            unsafe { assert_eq!(register_fork_handlers(), 0) };
            // A non-main fork must not walk the registry, even if it is locked.
            let registry = GRAPH_REGISTRY.try_lock().unwrap();
            thread::spawn(|| {
                let pid = unsafe { libc::fork() };
                if pid == 0 {
                    unsafe { libc::_exit(i32::from(!process_is_child())) };
                }
                wait_child(pid, None);
            })
            .join()
            .unwrap();
            drop(registry);
        }
        "unsynced" => {
            let _graph = new_graph("pending");
            let pid = unsafe { libc::fork() };
            if pid == 0 {
                // Exercise the child's existing refusal of unprepared matrices.
                unsafe {
                    on_fork_child();
                    libc::_exit(1);
                }
            }
            wait_child(pid, Some(libc::SIGABRT));
        }
        _ => unreachable!(),
    }
}
