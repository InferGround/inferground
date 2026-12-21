//! Conservative capacities for legacy masked and explicit normal transport.
use super::{EXPANDED, HIDDEN, INTERMEDIATE, LOCAL_EXPERTS, MAX_INPUT, MAX_M, TOP_K};

/// Expert-aligned rows of the normal-capacity workspace: every row of 1,024 rows on each of
/// the eight ranks routed to this rank's 32 experts.
pub(super) const NORMAL_GROUPED: usize = (8 * 1024 * TOP_K + LOCAL_EXPERTS * 127).div_ceil(128) * 128;

#[derive(Clone, Copy)]
pub(super) struct Geometry {
    pub input: usize,
    pub received: usize,
    pub grouped: usize,
    pub work: usize,
    pub output: usize,
    pub normal_only: bool,
}
impl Geometry {
    pub fn legacy() -> Self {
        Self {
            input: MAX_INPUT,
            received: 8 * MAX_INPUT,
            grouped: EXPANDED,
            work: LOCAL_EXPERTS * MAX_M,
            output: EXPANDED,
            normal_only: false,
        }
    }
    /// The capacity owner with `input` rows per rank and step: 1,024, or more with the
    /// 4,096-row capacity build. The expert-aligned workspace stays at the worst case of
    /// 1,024 rows (69,632): the real routing of 4,096 rows needs at most about 51,000 of them
    /// (measured on the official benchmark), the expanded decode layout is built for it, and
    /// the prefill library refuses a round above it.
    pub fn capacity_normal(input: usize) -> Self {
        let received = 8 * input;
        let grouped = NORMAL_GROUPED;
        // The combine source holds every expanded row: the decode path combines
        // DeepEP's expanded layout, which spans `grouped` rows, not just `received`.
        Self {
            input,
            received,
            grouped,
            work: grouped,
            output: grouped,
            normal_only: true,
        }
    }
    pub fn scratch_bytes(self) -> [usize; 11] {
        [
            self.input * HIDDEN,
            (HIDDEN / 512) * self.input.div_ceil(4) * 4 * 4,
            self.work * HIDDEN,
            self.work * (HIDDEN / 512) * 4,
            LOCAL_EXPERTS * 4,
            4,
            self.work * 2 * INTERMEDIATE * 2,
            self.work * INTERMEDIATE,
            self.work * (INTERMEDIATE / 512) * 4,
            self.work * HIDDEN * 2,
            self.output * HIDDEN * 2,
        ]
    }
}

/// Slots 2, 6 and 10 of [`Geometry::scratch_bytes`] in one allocation: slot 2 at 0, slot 6 at the next
/// 4 KiB boundary after it, slot 10 (the combine source) at 0 over both. Its writer, the layer's
/// gather or weighted sum, runs after the last read of slots 2 and 6. Its reader, the combine, is
/// waited for on the compute stream, by its own stream wait or `r10_ep_combine_wait`, and the round
/// retires in that stream's order, so the next write of slot 2 or 6 follows it. The allocation's
/// bytes, and each slot's offset in it (`None`: a slot of its own).
pub(super) fn shared_combine_layout(sizes: &[usize; 11]) -> (usize, [Option<usize>; 11]) {
    let six = sizes[2].next_multiple_of(4096);
    let mut offsets = [None; 11];
    offsets[2] = Some(0);
    offsets[6] = Some(six);
    offsets[10] = Some(0);
    ((six + sizes[6]).max(sizes[10]), offsets)
}

#[cfg(test)]
mod tests {
    use super::*;
    /// The combine source lies over slots 2 and 6 alone, which do not overlap each other, and frees
    /// its whole size at the served geometry.
    #[test]
    fn the_combine_source_shares_the_allocation_of_slots_2_and_6() {
        let sizes = Geometry::capacity_normal(4096).scratch_bytes();
        assert_eq!((sizes[2], sizes[6], sizes[10]), (427_819_008, 570_425_344, 855_638_016));
        let (union, offsets) = shared_combine_layout(&sizes);
        assert_eq!((offsets[2], offsets[6], offsets[10]), (Some(0), Some(427_819_008), Some(0)));
        assert_eq!(offsets.iter().flatten().count(), 3);
        assert_eq!(union, sizes[2] + sizes[6]);
        for (slot, offset) in offsets.iter().enumerate() {
            assert!(offset.is_none_or(|offset| offset + sizes[slot] <= union && offset % 4096 == 0));
        }
        let mut uneven = sizes;
        uneven[2] += 1;
        assert_eq!(shared_combine_layout(&uneven).1[6], Some(427_819_008 + 4096));
        uneven[10] = 2 * union;
        assert_eq!(shared_combine_layout(&uneven).0, 2 * union);
    }
    #[test]
    fn legacy_ledger_is_preserved_and_normal_group_bounds_cover_real_route_counts() {
        let old = Geometry::legacy();
        assert_eq!(
            (old.input, old.received, old.grouped, old.work, old.output),
            (128, 1024, 12288, 32768, 12288)
        );
        assert_eq!(old.scratch_bytes()[2], 32 * 1024 * 6144);
        assert_eq!(old.scratch_bytes()[10], 12288 * 6144 * 2);
        let large = Geometry::capacity_normal(4096);
        assert_eq!(
            (large.input, large.received, large.grouped, large.work, large.output),
            (4096, 32768, 69632, 69632, 69632)
        );
        let wide = Geometry::capacity_normal(1024);
        assert_eq!(
            (wide.input, wide.received, wide.grouped),
            (1024, 8192, 69632)
        );
        assert_eq!(wide.output, wide.grouped);
        assert_eq!(wide.scratch_bytes()[10], 69632 * 6144 * 2);
        for seed in 0..37usize {
            let mut counts = [0usize; 32];
            for source in 0..wide.received {
                for route in 0..8 {
                    counts[(source * (seed + 1) + route) % 32] += 1;
                }
            }
            let aligned: usize = counts.iter().map(|&n| n.div_ceil(128) * 128).sum();
            assert!(aligned <= wide.grouped);
            assert!(wide.scratch_bytes()[6] >= aligned * 4096 * 2);
            assert!(wide.scratch_bytes()[10] >= wide.received * 6144 * 2);
        }
    }
}
