//! Conservative capacities for legacy masked and explicit normal transport.
use super::{EXPANDED, HIDDEN, INTERMEDIATE, LOCAL_EXPERTS, MAX_INPUT, MAX_M, TOP_K};

/// Expert-aligned rows of the normal-capacity workspace: every row of 1,024 rows on each of
/// the eight ranks routed to this rank's 32 experts.
pub(crate) const NORMAL_GROUPED: usize = (8 * 1024 * TOP_K + LOCAL_EXPERTS * 127).div_ceil(128) * 128;

#[derive(Clone, Copy)]
pub(crate) struct Geometry {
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
    /// 1,024 rows on every rank (69,632): the expanded decode layout is built for it, and the
    /// scheduler keeps every step within 8 x 1,024 rows on all ranks by default
    /// (`serve_scheduler::MACHINE_STEP_ROWS`), so no routing fills more of it. A round above it
    /// takes the prefill library's overflow allocation: a launch of more machine step rows (DFly2's
    /// 17,920) holds the largest such block in its startup bound (`serve_scheduler::overflow_rows`);
    /// a measured performance run routed up to 80,384 rows of 4,096 per rank.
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

/// Slots 2, 6 and 10 of [`Geometry::scratch_bytes`] in one allocation when the combine source is
/// shared: slot 2 at 0, slot 6 at the next 4 KiB boundary after it, slot 10 at 0 over both (its
/// writer, the layer's gather or weighted sum, runs after the last read of slots 2 and 6; its
/// reader, the combine, is waited for on the compute stream, by the combine's own stream wait or
/// `r10_ep_combine_wait`, and the round retires in that stream's order, `r5_ep_retire_ordered`, so
/// the next write of slot 2 or 6 follows it). The allocation's bytes, and each slot's offset in it
/// (`None`: a slot of its own).
pub(crate) fn shared_combine_layout(sizes: &[usize; 11]) -> (usize, [Option<usize>; 11]) {
    let six = sizes[2].next_multiple_of(4096);
    let mut offsets = [None; 11];
    offsets[2] = Some(0);
    offsets[6] = Some(six);
    offsets[10] = Some(0);
    ((six + sizes[6]).max(sizes[10]), offsets)
}

/// What sharing the combine source saves: slot 10 of its own, less what the shared allocation
/// adds beyond slots 2 and 6.
#[cfg(test)]
pub(crate) fn shared_combine_saving(sizes: &[usize; 11]) -> usize {
    let (union, _) = shared_combine_layout(sizes);
    sizes[2] + sizes[6] + sizes[10] - union
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn legacy_ledger_is_preserved_and_normal_group_bounds_cover_real_route_counts() {
        let old = Geometry::legacy();
        assert_eq!(
            (old.input, old.received, old.grouped, old.work, old.output),
            (128, 1024, 3072, 65536, 3072)
        );
        assert_eq!(old.scratch_bytes()[2], 64 * 1024 * 1536);
        assert_eq!(old.scratch_bytes()[10], 3072 * 1536 * 2);
        let large = Geometry::capacity_normal(4096);
        assert_eq!(
            (large.input, large.received, large.grouped, large.work, large.output),
            (4096, 32768, 139264, 139264, 139264)
        );
        let wide = Geometry::capacity_normal(1024);
        assert_eq!(
            (wide.input, wide.received, wide.grouped),
            (1024, 8192, 139264)
        );
        assert_eq!(wide.output, wide.grouped);
        assert_eq!(wide.scratch_bytes()[10], 139264 * 1536 * 2);
        for seed in 0..37usize {
            let mut counts = [0usize; 64];
            for source in 0..wide.received {
                for route in 0..16 {
                    counts[(source * (seed + 1) + route) % 64] += 1;
                }
            }
            let aligned: usize = counts.iter().map(|&n| n.div_ceil(128) * 128).sum();
            assert!(aligned <= wide.grouped);
            assert!(wide.scratch_bytes()[6] >= aligned * 3072 * 2);
            assert!(wide.scratch_bytes()[10] >= wide.received * 1536 * 2);
        }
    }
}
