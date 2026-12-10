//! SPIKE P5 (throwaway, never merged): the segment draft's store, taken from spike P4
//! (P1's head, freeze, off-lock seal and
//! maintenance commit, P4's size-tiered policy), with only the hybrid map configuration ("H"),
//! plus a minimal query path over head and segments (`query.rs`) and the harness that drives
//! this store and the tree-backed `TextIndex` side by side (`p5.rs`).

#![allow(
    clippy::all,
    clippy::pedantic,
    clippy::nursery,
    clippy::cargo,
    reason = "spike code, never merged"
)]

pub mod backends;
pub mod maintenance;
pub mod buffered;
pub mod query;
pub mod reader;
pub mod segment;
#[cfg(test)]
mod counting;
#[cfg(test)]
mod p5;

use std::collections::BTreeMap;
use std::sync::Arc;

use arcstr::ArcStr;
use roaring::RoaringBitmap;

pub use backends::{Backend, DocsOps, FwdOps, PostOps, TermsOps};

pub type Term = ArcStr;

/// One document after analysis: its distinct terms, sorted, each with its frequency and
/// positions.
#[derive(Debug, Default, Clone, PartialEq)]
pub struct Doc {
    pub terms: Vec<DocTerm>,
    pub max_freq: u32,
    pub tokens: u32,
}

#[derive(Debug, Clone, PartialEq)]
pub struct DocTerm {
    pub term: Term,
    pub freq: u32,
    pub positions: Box<[u32]>,
}

/// Delete set of one segment: copy-on-write per 2^16-id container.
#[derive(Clone, Default)]
pub struct DeleteSet {
    containers: Arc<BTreeMap<u64, Arc<RoaringBitmap>>>,
    len: u64,
}

impl DeleteSet {
    pub fn insert(
        &mut self,
        id: u64,
    ) {
        let map = Arc::make_mut(&mut self.containers);
        let c = map.entry(id >> 16).or_default();
        if Arc::make_mut(c).insert((id & 0xffff) as u32) {
            self.len += 1;
        }
    }

    pub fn contains(
        &self,
        id: u64,
    ) -> bool {
        self.containers
            .get(&(id >> 16))
            .is_some_and(|c| c.contains((id & 0xffff) as u32))
    }

    pub fn len(&self) -> u64 {
        self.len
    }

    /// The ids this set holds and `earlier` does not, where `earlier` is a past state of this
    /// same set (delete sets only grow). Containers still shared with `earlier` are skipped
    /// by pointer, so the cost follows what changed.
    pub fn added_since(
        &self,
        earlier: &Self,
    ) -> Vec<u64> {
        let mut added = Vec::new();
        if Arc::ptr_eq(&self.containers, &earlier.containers) {
            return added;
        }
        for (&high, container) in self.containers.iter() {
            match earlier.containers.get(&high) {
                Some(old) if Arc::ptr_eq(old, container) => {}
                Some(old) => {
                    added.extend((&**container - &**old).iter().map(|low| (high << 16) | u64::from(low)));
                }
                None => added.extend(container.iter().map(|low| (high << 16) | u64::from(low))),
            }
        }
        added
    }

    /// Whether every id of `earlier` is in this set.
    pub fn is_superset_of(
        &self,
        earlier: &Self,
    ) -> bool {
        earlier.containers.iter().all(|(high, old)| {
            self.containers
                .get(high)
                .is_some_and(|container| Arc::ptr_eq(old, container) || old.is_subset(container))
        })
    }

    pub fn heap_bytes(&self) -> usize {
        self.containers
            .values()
            .map(|c| c.serialized_size() + 48)
            .sum::<usize>()
            + self.containers.len() * 32
    }
}

