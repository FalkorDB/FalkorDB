//! "Does this node have all of these labels?", asked many times over.
//!
//! One answer is a point lookup in the node-labels matrix: a search in each of
//! its three delta layers, through GraphBLAS. A traverse asks it of the endpoint
//! of every edge it produces, so on a scan over many edges these lookups cost
//! more than the edges do, and they ask about the same few nodes repeatedly.
//!
//! [`LabelProbe`] answers by lookup until those have cost about what reading the
//! whole label would, and only then reads the label once into a bitmap, which
//! answers the rest. A traverse that stops early never builds it, and one that
//! does pays at most about twice the better of the two choices.

use crate::graph::graph::{Graph, LabelId, NodeId};

/// Label checks between two looks at whether the bitmap has become worth building.
/// Asking how large a label is costs a few GraphBLAS calls, so a short traverse
/// should not ask at all.
const CHECKS_PER_LOOK: u64 = 1024;

/// What checking a node for one label costs, with a matrix row stepped over as
/// the unit. A check is a search in up to three matrices.
const CHECK_COST: u64 = 32;
/// What it costs to read one node of the label, in the same unit.
const NODE_COST: u64 = 4;

pub(super) struct LabelProbe {
    labels: Vec<LabelId>,
    /// Labels looked up since the graph last changed. A node is not looked up
    /// in the labels after the first it does not have.
    checks: u64,
    /// The `checks` at which to look again at whether to build the bitmap.
    next_look: u64,
    /// Bit `i` is set when node `i` has every label. Nodes past the end have not.
    bitmap: Option<Vec<u64>>,
    /// The [`Runtime::mutation_epoch`](crate::runtime::runtime::Runtime::mutation_epoch)
    /// the bitmap was read in.
    epoch: u64,
}

impl LabelProbe {
    pub(super) const fn new(
        labels: Vec<LabelId>,
        epoch: u64,
    ) -> Self {
        Self {
            labels,
            checks: 0,
            next_look: CHECKS_PER_LOOK,
            bitmap: None,
            epoch,
        }
    }

    /// Say which epoch the graph is in before a run of [`Self::test`]s. A bitmap
    /// read in another one may be out of date, so it is dropped.
    pub(super) fn at_epoch(
        &mut self,
        epoch: u64,
    ) {
        if self.epoch != epoch {
            self.epoch = epoch;
            self.checks = 0;
            self.next_look = CHECKS_PER_LOOK;
            self.bitmap = None;
        }
    }

    /// Whether `node` has every label.
    #[inline]
    pub(super) fn test(
        &mut self,
        g: &Graph,
        node: NodeId,
    ) -> bool {
        if self.labels.is_empty() {
            return true;
        }
        if let Some(bitmap) = &self.bitmap {
            let id = u64::from(node);
            return bitmap
                .get((id / 64) as usize)
                .is_some_and(|word| word >> (id % 64) & 1 == 1);
        }
        self.lookup(g, node)
    }

    #[inline(never)]
    fn lookup(
        &mut self,
        g: &Graph,
        node: NodeId,
    ) -> bool {
        if self.checks >= self.next_look {
            self.next_look = self.checks + CHECKS_PER_LOOK;
            self.build_if_worth_it(g);
        }
        let checks = &mut self.checks;
        self.labels.iter().all(|&l| {
            *checks += 1;
            g.node_has_label_id(node, l)
        })
    }

    /// Read the smallest label into the bitmap once the checks done cost as much
    /// as that would. The read passes a matrix row for every node the graph has
    /// room for, so a small label in a huge graph is not a cheap one. It also
    /// checks each node of the label for all the other labels.
    fn build_if_worth_it(
        &mut self,
        g: &Graph,
    ) {
        let Some((smallest, count)) = self
            .labels
            .iter()
            .map(|&l| (l, g.label_node_count_by_idx(l.0)))
            .min_by_key(|&(_, count)| count)
        else {
            return;
        };
        let rows = g.node_cap();
        let others = self.labels.len() as u64 - 1;
        if self.checks * CHECK_COST < rows + count * (NODE_COST + others * CHECK_COST) {
            return;
        }
        let mut bitmap = vec![0u64; rows.div_ceil(64) as usize];
        for node in g.label_node_ids(smallest) {
            if self
                .labels
                .iter()
                .all(|&l| l == smallest || g.node_has_label_id(node, l))
            {
                let id = u64::from(node);
                bitmap[(id / 64) as usize] |= 1 << (id % 64);
            }
        }
        self.bitmap = Some(bitmap);
    }
}

#[cfg(test)]
mod tests {
    use roaring::RoaringTreemap;

    use super::{CHECKS_PER_LOOK, LabelProbe};
    use crate::{
        graph::{graph::Graph, graphblas::test_init::ensure_init},
        index::index_docs::IndexDocs,
    };

    #[test]
    fn a_bitmap_read_before_a_label_went_is_dropped_in_the_next_epoch() {
        ensure_init();
        let mut g = Graph::new(64, 64, 0, 0, "label_probe");
        let ids = g
            .node_id_space()
            .reserve(64, &RoaringTreemap::new())
            .expect("reserved");
        g.create_nodes(&ids.iter().copied().collect())
            .expect("created");
        let label = g.get_label_id_mut("L");
        let column = u64::try_from(label.0).expect("a small label id");
        let nodes: Vec<u64> = (0..64).collect();
        let mut docs = IndexDocs::default();
        g.set_nodes_labels_bulk(&nodes, &[column; 64], &mut docs, true);

        let mut probe = LabelProbe::new(vec![label], 0);
        for i in 0..=CHECKS_PER_LOOK {
            assert!(probe.test(&g, (i % 64).into()));
        }
        assert!(probe.bitmap.is_some(), "the checks paid for the bitmap");

        g.remove_nodes_labels(&[7], &[column], &mut docs);
        assert!(!g.node_has_label_id(7.into(), label));
        // Still in the epoch it was read in, the bitmap answers from before.
        assert!(probe.test(&g, 7.into()));

        probe.at_epoch(1);
        assert!(probe.bitmap.is_none());
        assert!(!probe.test(&g, 7.into()));
        assert!(probe.test(&g, 8.into()));
    }
}
