//! Conservative capacities for legacy masked and explicit normal transport.
use super::{EXPANDED, HIDDEN, INTERMEDIATE, LOCAL_EXPERTS, MAX_INPUT, MAX_M, TOP_K};

/// Expert-aligned rows of the normal-capacity workspace: every row of 1,024 rows on each of
/// the eight ranks routed to this rank's 36 experts (70,144 rows).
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
    /// 1,024 rows (70,144): the real routing of 4,096 rows needs at most about 51,000 of them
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

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn legacy_ledger_is_preserved_and_normal_group_bounds_cover_real_route_counts() {
        let old = Geometry::legacy();
        assert_eq!(
            (old.input, old.received, old.grouped, old.work, old.output),
            (128, 1024, 12800, 36 * 1024, 12800)
        );
        assert_eq!(old.scratch_bytes()[2], 36 * 1024 * 4096);
        assert_eq!(old.scratch_bytes()[10], 12800 * 4096 * 2);
        let large = Geometry::capacity_normal(4096);
        assert_eq!(
            (large.input, large.received, large.grouped, large.work, large.output),
            (4096, 32768, 70144, 70144, 70144)
        );
        let wide = Geometry::capacity_normal(1024);
        assert_eq!(
            (wide.input, wide.received, wide.grouped),
            (1024, 8192, 70144)
        );
        assert_eq!(wide.output, wide.grouped);
        assert_eq!(wide.scratch_bytes()[10], 70144 * 4096 * 2);
        for seed in 0..37usize {
            let mut counts = [0usize; 36];
            for source in 0..wide.received {
                for route in 0..8 {
                    counts[(source * (seed + 1) + route) % 36] += 1;
                }
            }
            let aligned: usize = counts.iter().map(|&n| n.div_ceil(128) * 128).sum();
            assert!(aligned <= wide.grouped);
            assert!(wide.scratch_bytes()[6] >= aligned * 4096 * 2);
            assert!(wide.scratch_bytes()[10] >= wide.received * 4096 * 2);
        }
    }
}
