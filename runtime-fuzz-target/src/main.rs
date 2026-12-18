// Dependency version duplicates are from transitive dependencies.
#![allow(clippy::multiple_crate_versions)]

use std::sync::Once;

use fuzz_support::{QUERY_MEM_CAPACITY, init_index_support};
use graph::{
    graph::{
        graph::{Graph, Plan},
        graphblas::{GrB_Mode, GrB_init},
        mvcc_graph::MvccGraph,
    },
    runtime::{functions::init_functions, runtime::Runtime},
};

#[macro_use]
extern crate afl;

/// `WriteEscalation` for the fuzzer: there is no host and no locks, so becoming a
/// writer always succeeds. Returning `Err` instead would reject every mutating query
/// and starve the corpus of the write paths this target exists to exercise.
struct AlwaysWritable;

impl graph::locks::WriteEscalation for AlwaysWritable {
    fn upgrade_to_write(
        &self,
        _fork: &mut Graph,
        _shared: bool,
    ) -> Result<(), String> {
        Ok(())
    }
}

fn main() {
    unsafe {
        GrB_init(GrB_Mode::GrB_NONBLOCKING as _);
    }
    init_functions().expect("Failed to init functions");
    // AFL forks its children from inside `fuzz!`, and a fork keeps only the calling thread, so the
    // index worker pool has to start in the child, once, not here before the fork.
    let index_support = Once::new();
    fuzz!(|data: &[u8]| {
        index_support.call_once(init_index_support);
        if let Ok(query) = std::str::from_utf8(data) {
            let g = MvccGraph::new(1024, 1024, 25, "fuzz_test");
            let Ok(Plan {
                plan, parameters, ..
            }) = g.read().get_plan(query)
            else {
                return;
            };
            let runtime = Runtime::new(
                g.fork(),
                parameters,
                plan,
                false,
                String::new(),
                -1,
                false,
                None,
                QUERY_MEM_CAPACITY,
                Some(|| 0),
                &AlwaysWritable,
            );
            let _ = runtime.query();
        }
    });
}
