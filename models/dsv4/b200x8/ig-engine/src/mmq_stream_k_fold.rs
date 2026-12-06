//! Device-free model of the MMQ stream-K reduction order (WP1a, round 4).
//!
//! Why this file exists: the round-4 WP1 choice moves the split-K reduction into
//! the GEMM launch - the tile's last split sums that tile's partials itself
//! instead of a second kernel doing it (CUTLASS 4.8 SM100 stream-K,
//! `requires_separate_reduction() == false`). The numerics claim is exact
//! equality with the two-launch path, so the accumulation order has to be
//! preserved to the bit. Two things can break that, and neither needs a GPU to
//! check:
//!
//!   1. WHICH partials a reducer consumes and in what order. The fixup kernel
//!      re-derives them from (blockIdx, gridDim); the fold reuses the range the
//!      GEMM body already had (`kbc0`, `kbc0_stop`). This module models both
//!      derivations from the same integer arithmetic and asserts they agree -
//!      that is exactly the "did the fold save the right numbers" bug class;
//!   2. the floating-point order itself: the fixup kernel computes
//!      `sum = ((0 + p[hi]) + p[hi-1]) + ...` and then `dst += sum`, so a fold
//!      that summed in arrival order would differ. `fold_from_arrival` below
//!      orders its inputs first, and the tests show the arrival-ordered and
//!      ascending variants do NOT reproduce the two-launch bytes.
//!
//! The authoritative check is the on-device memcmp of the WP1 gate
//! (`IG_MMQ_STREAM_K_SELFTEST=1`, ig_mmq.cu): it compares the real kernels'
//! bytes. This model covers the arithmetic that decides that comparison, runs
//! under `cargo test` with no CUDA toolchain, and carries the negative cases
//! that show the comparison can fail at all.
//!
//! Float caveat: the kernels are built with `--use_fast_math` (so `-ftz=true`),
//! which only changes results for denormal intermediates; the model keeps its
//! values in the normal range, and the device comparison is between two GPU
//! runs that both use the same arithmetic mode.

/// The stream-K grid of one GEMM launch, in the units the kernel works in.
///
/// `blocks_per_tile` is `blocks_per_ne00.z` = `ncols_x / qk` (one output tile's
/// worth of K blocks, qk = 32 for q8_0); `blocks_per_iter` is
/// `ITER_K / qk` = 8 for q8_0, the granularity the range alignment snaps to.
#[derive(Clone, Copy, Debug)]
pub struct Shape {
    pub grid: i64,
    pub ntiles: i64,
    pub blocks_per_tile: i64,
    pub blocks_per_iter: i64,
}

/// One CUDA block of the stream-K grid, as the GEMM body walks it.
#[derive(Clone, Debug)]
pub struct BlockView {
    pub bidx: i64,
    /// Aligned range start (`kbc0` in mul_mat_q) in continuous k-block space.
    pub kbc0: i64,
    /// Aligned range end; the kernel's `kbc_stop` never changes.
    pub kbc0_stop: i64,
    /// Tiles this block assigned to dst itself (the `while` loop in mul_mat_q).
    pub assigned: Vec<i64>,
    /// Tile whose tail this block published as a partial (`tmp_fixup[bidx]`).
    pub published: Option<i64>,
    /// True when the block left the loop at or past its range end, i.e. it
    /// took mul_mat_q's `kbc >= kbc_stop` exit.
    pub ran_past: bool,
}

impl Shape {
    pub fn n_kbc(&self) -> i64 {
        self.ntiles * self.blocks_per_tile
    }

    /// mul_mat_q's range: `int64_t(bidx)*N/gridDim.x`, aligned down to
    /// `blocks_per_iter` inside its tile. Mirrored exactly, including the
    /// truncating 64-bit division.
    pub fn kbc_of(&self, bidx: i64) -> (i64, i64) {
        let n = self.n_kbc();
        let mut start = (bidx * n) / self.grid;
        let mut stop = ((bidx + 1) * n) / self.grid;
        start -= (start % self.blocks_per_tile) % self.blocks_per_iter;
        stop -= (stop % self.blocks_per_tile) % self.blocks_per_iter;
        (start, stop)
    }

    /// One block's walk, mirroring mul_mat_q's loop structure: whole tiles go
    /// to dst inside the `while`, and a leftover tail is published as a partial.
    pub fn block(&self, bidx: i64) -> BlockView {
        let bpt = self.blocks_per_tile;
        let (kbc0, kbc0_stop) = self.kbc_of(bidx);
        let mut kbc = kbc0;
        let mut kb0_start = kbc % bpt;
        let remaining = kbc0_stop - kbc;
        let mut kb0_stop = if remaining < 0 {
            bpt
        } else {
            (kb0_start + remaining).min(bpt)
        };
        let mut assigned = Vec::new();
        while kbc < kbc0_stop && kb0_stop == bpt {
            assigned.push(kbc / bpt);
            kbc += bpt;
            kbc -= kbc % bpt;
            kb0_start = 0;
            let left = kbc0_stop - kbc;
            kb0_stop = if left < 0 { bpt } else { (kb0_start + left).min(bpt) };
        }
        let ran_past = kbc >= kbc0_stop;
        BlockView {
            bidx,
            kbc0,
            kbc0_stop,
            assigned,
            published: if ran_past { None } else { Some(kbc / bpt) },
            ran_past,
        }
    }

    pub fn blocks(&self) -> Vec<BlockView> {
        (0..self.grid).map(|b| self.block(b)).collect()
    }

    /// The predecessor walk, seeded with an explicit range: this is the data
    /// flow of `stream_k_for_each_partial` in mmq.cuh. Mirrors the loop's
    /// alignment recomputation for every predecessor it visits.
    pub fn walk_from(&self, bidx0: i64, kbc0: i64) -> Vec<i64> {
        let bpt = self.blocks_per_tile;
        let mut out = Vec::new();
        let mut bidx = bidx0 - 1;
        let mut kbc_stop = kbc0;
        while bidx >= 0 {
            let (kbc, _) = self.kbc_of(bidx);
            if kbc == kbc_stop {
                // No data in this block: keep walking back.
                bidx -= 1;
                kbc_stop = kbc;
                continue;
            }
            out.push(bidx);
            if kbc % bpt == 0 || kbc / bpt < kbc0 / bpt {
                break;
            }
            bidx -= 1;
            kbc_stop = kbc;
        }
        out
    }

    /// The two-launch path's reducer view: `mul_mat_q_stream_k_fixup` re-derives
    /// the range from (blockIdx, gridDim) and applies its three early-outs.
    /// `None` means "this block does no fixup".
    pub fn fixup_walk(&self, bidx0: i64) -> Option<Vec<i64>> {
        let bpt = self.blocks_per_tile;
        let (kbc0, kbc0_stop) = self.kbc_of(bidx0);
        if kbc0 == kbc0_stop {
            return None; // did_not_have_any_data
        }
        if kbc0 % bpt == 0 {
            return None; // wrote_beginning_of_tile
        }
        if kbc0 / bpt == kbc0_stop / bpt && kbc0_stop % bpt != 0 {
            return None; // did_not_write_last
        }
        Some(self.walk_from(bidx0, kbc0))
    }

    /// The fold's reducer view: mul_mat_q keeps the range it already walked to,
    /// so the predicate is `stream_k_is_reducer` - a property of the RANGE
    /// (started mid-tile and reached that tile's end), not of the exit it took.
    /// A block whose range stops mid-tile publishes a partial and still owns
    /// the reduction of the tile it started in, so both roles can land on one
    /// block. Same walk, same order.
    pub fn fold_walk(&self, b: &BlockView) -> Option<Vec<i64>> {
        let bpt = self.blocks_per_tile;
        if b.kbc0 == b.kbc0_stop || b.kbc0 % bpt == 0 {
            return None;
        }
        let tile_end = (b.kbc0 / bpt + 1) * bpt;
        if b.kbc0_stop < tile_end {
            return None;
        }
        Some(self.walk_from(b.bidx, b.kbc0))
    }
}

/// f32 accumulator + `dst += sum`, i.e. the two-launch path's bytes for one tile.
/// `rest` is what the completing block assigned to dst, `partials_desc` are that
/// tile's partials in the order the walk hands them over (descending bidx).
pub fn two_launch_bytes(rest: f32, partials_desc: &[f32]) -> u32 {
    let mut sum = 0.0f32;
    for p in partials_desc {
        sum += *p;
    }
    (rest + sum).to_bits()
}

/// The fold as it must be implemented: it learns the tile's pieces in whatever
/// order they arrive, then reduces them in descending-bidx order. Equal to
/// `two_launch_bytes` for ANY arrival order - this is the property the in-kernel
/// reducer has to have.
pub fn fold_from_arrival(rest: f32, arrived: &[(i64, f32)]) -> u32 {
    let mut ordered: Vec<(i64, f32)> = arrived.to_vec();
    ordered.sort_by_key(|a| std::cmp::Reverse(a.0));
    two_launch_bytes(rest, &ordered.iter().map(|p| p.1).collect::<Vec<_>>())
}

/// Negative case 1: sum in ascending bidx order (the order shuffled).
pub fn ascending_bytes(rest: f32, partials_desc: &[f32]) -> u32 {
    let mut sum = 0.0f32;
    for p in partials_desc.iter().rev() {
        sum += *p;
    }
    (rest + sum).to_bits()
}

/// Negative case 2: sum in the order the partials happened to become visible.
pub fn arrival_order_bytes(rest: f32, arrived: &[(i64, f32)]) -> u32 {
    let mut sum = 0.0f32;
    for p in arrived {
        sum += p.1;
    }
    (rest + sum).to_bits()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Decode class: q8_0 MMQ with in_dim 4096, out_dim 4096, 8 tokens, B200's
    /// 148 SMs. tiles = (4096/128) * (8/8) = 32, blocks_per_tile = 4096/32 = 128,
    /// blocks_per_iter = 256/32 = 8.
    fn decode_shape() -> Shape {
        Shape { grid: 148, ntiles: 32, blocks_per_tile: 128, blocks_per_iter: 8 }
    }

    /// A prefill class shape: 1024 tokens pick the wide J, so tiles = 32 * 8 = 256.
    fn prefill_shape() -> Shape {
        Shape { grid: 148, ntiles: 256, blocks_per_tile: 128, blocks_per_iter: 8 }
    }

    fn shape_sweep() -> Vec<Shape> {
        let mut out = vec![decode_shape(), prefill_shape()];
        for ntiles in [1i64, 2, 3, 7, 31, 32, 147, 148, 149, 256, 591, 1024] {
            for grid in [148i64, ntiles] {
                for bpt in [64i64, 128, 256] {
                    for bpi in [8i64, 16] {
                        if bpt % bpi == 0 {
                            out.push(Shape { grid, ntiles, blocks_per_tile: bpt, blocks_per_iter: bpi });
                        }
                    }
                }
            }
        }
        out
    }

    fn values(n: usize, seed: u32) -> Vec<f32> {
        let mut s = seed;
        (0..n)
            .map(|_| {
                s = s.wrapping_mul(1664525).wrapping_add(1013904223);
                // normal range on purpose: --use_fast_math flushes denormals
                let v = ((s >> 8) % 20001) as f32 - 10000.0;
                v / 10000.0
            })
            .collect()
    }

    /// The k-block ranges partition the whole space: no gap, no overlap.
    #[test]
    fn ranges_partition_the_k_space() {
        for sh in shape_sweep() {
            let n = sh.n_kbc();
            let mut covered = vec![0i32; n as usize];
            for b in sh.blocks() {
                for k in b.kbc0..b.kbc0_stop {
                    assert!(k >= 0 && k < n, "{:?} bidx {} covers {}", sh, b.bidx, k);
                    covered[k as usize] += 1;
                }
            }
            assert!(covered.iter().all(|c| *c == 1), "{:?} does not partition", sh);
        }
    }

    /// Every tile is either assigned whole by one block, or completed by exactly
    /// one reducer; and every published partial is consumed exactly once by the
    /// reducer of its own tile. This is the "the fold neither loses nor
    /// duplicates a partial" check.
    #[test]
    fn every_partial_is_consumed_exactly_once() {
        for sh in shape_sweep() {
            let blocks = sh.blocks();
            let mut reducers: Vec<(i64, Vec<i64>)> = Vec::new();
            for b in &blocks {
                if let Some(w) = sh.fold_walk(b) {
                    reducers.push((b.bidx, w));
                }
            }
            let mut consumed = vec![0i32; sh.grid as usize];
            for (_, w) in &reducers {
                for p in w {
                    assert!(*p >= 0 && *p < sh.grid, "{:?} walk has bogus bidx {}", sh, p);
                    consumed[*p as usize] += 1;
                }
            }
            for b in &blocks {
                let published = b.published.is_some();
                let c = consumed[b.bidx as usize];
                assert_eq!(
                    c,
                    i32::from(published),
                    "{:?} bidx {} published={} consumed={}",
                    sh,
                    b.bidx,
                    published,
                    c
                );
            }
            // Each tile has exactly one owner: a block that assigned it whole,
            // or the reducer that completed it.
            let mut owners = vec![0i32; sh.ntiles as usize];
            for b in &blocks {
                for t in &b.assigned {
                    owners[*t as usize] += 1;
                }
            }
            for (bidx, _) in &reducers {
                let b = &blocks[*bidx as usize];
                let first = b.kbc0 / sh.blocks_per_tile;
                assert!(b.assigned.contains(&first), "{:?} reducer {} missed tile {}", sh, bidx, first);
            }
            assert!(owners.iter().all(|o| *o == 1), "{:?} tile ownership is not unique", sh);
        }
    }

    /// The fixup kernel's derivation and the fold's derivation must agree block
    /// by block. This is the check that the fold saved the right range bounds and
    /// used the right predicate.
    #[test]
    fn fixup_and_fold_derivations_agree() {
        for sh in shape_sweep() {
            for b in sh.blocks() {
                assert_eq!(
                    sh.fixup_walk(b.bidx),
                    sh.fold_walk(&b),
                    "{:?} bidx {} diverges",
                    sh,
                    b.bidx
                );
            }
        }
    }

    /// The fold's bytes equal the two-launch path's for any arrival order.
    #[test]
    fn fold_matches_two_launch_bytes_for_any_arrival_order() {
        let sh = decode_shape();
        let blocks = sh.blocks();
        let mut checked = 0usize;
        for b in &blocks {
            let Some(walk) = sh.fold_walk(b) else { continue };
            let tile = b.kbc0 / sh.blocks_per_tile;
            let rest_v = values(1, 7 + tile as u32)[0];
            let part_v = values(walk.len(), 11 + b.bidx as u32);
            let desc: Vec<f32> = part_v.clone();
            let expect = two_launch_bytes(rest_v, &desc);
            let arrived_desc: Vec<(i64, f32)> =
                walk.iter().copied().zip(part_v.iter().copied()).collect();
            assert_eq!(fold_from_arrival(rest_v, &arrived_desc), expect);
            let mut rev = arrived_desc.clone();
            rev.reverse();
            assert_eq!(fold_from_arrival(rest_v, &rev), expect);
            let mut rot = arrived_desc.clone();
            rot.rotate_left(arrived_desc.len() / 2);
            assert_eq!(fold_from_arrival(rest_v, &rot), expect);
            checked += 1;
        }
        assert!(checked > 0, "no reducer in the decode shape");
    }

    /// Deterministic hand-built case: fp32 addition is not associative, so the
    /// order carries the bytes. ((0 + 1) + 2^-24) + 2^-24 rounds back to 1.0,
    /// while summing the small terms first gives 1 + 2^-23. This is the
    /// discriminating power the gate's memcmp relies on, with no random data.
    #[test]
    fn order_changes_bytes_on_a_constructed_case() {
        let tiny = 2f32.powi(-24);
        let desc = [1.0f32, tiny, tiny];
        let want = two_launch_bytes(0.0, &desc);
        assert_eq!(want, 1.0f32.to_bits());
        assert_ne!(ascending_bytes(0.0, &desc), want);
        // the big term arriving LAST is what an arrival-order fold gets wrong
        let arrived = [(0i64, tiny), (1, tiny), (2i64, 1.0f32)];
        assert_ne!(arrival_order_bytes(0.0, &arrived), want);
        // ... while ordering by descending bidx reproduces the bytes
        assert_eq!(fold_from_arrival(0.0, &arrived), want);
    }

    /// Negative 1: ascending order must differ, on real tiles of the decode
    /// decomposition. This is what makes the gate's memcmp non-vacuous.
    #[test]
    fn negative_ascending_order_differs() {
        let sh = decode_shape();
        let mut multi = 0usize;
        let mut differing = 0usize;
        for b in sh.blocks() {
            let Some(walk) = sh.fold_walk(&b) else { continue };
            if walk.len() < 2 {
                continue; // a one-partial tile cannot discriminate
            }
            multi += 1;
            let tile = b.kbc0 / sh.blocks_per_tile;
            let rest_v = values(1, 3 + tile as u32)[0];
            let part_v = values(walk.len(), 5 + b.bidx as u32);
            let want = two_launch_bytes(rest_v, &part_v);
            if ascending_bytes(rest_v, &part_v) != want {
                differing += 1;
            }
        }
        assert!(multi > 0, "the decode shape has no multi-partial tile: the gate could not fail");
        assert!(differing > 0, "ascending order changed nothing");
        eprintln!("negative ascending: {} of {} multi-partial tiles differ", differing, multi);
    }

    /// Negative 2: summing in arrival order must differ too.
    #[test]
    fn negative_arrival_order_differs() {
        let sh = decode_shape();
        let mut differing = 0usize;
        for b in sh.blocks() {
            let Some(walk) = sh.fold_walk(&b) else { continue };
            if walk.len() < 2 {
                continue;
            }
            let tile = b.kbc0 / sh.blocks_per_tile;
            let rest_v = values(1, 3 + tile as u32)[0];
            let part_v = values(walk.len(), 5 + b.bidx as u32);
            let want = two_launch_bytes(rest_v, &part_v);
            let mut arrived: Vec<(i64, f32)> =
                walk.iter().copied().zip(part_v.iter().copied()).collect();
            arrived.reverse(); // arrives in ascending bidx order
            if arrival_order_bytes(rest_v, &arrived) != want {
                differing += 1;
            }
        }
        assert!(differing > 0, "arrival-order reduction did not change any tile");
        eprintln!("negative arrival order: {} tiles differ", differing);
    }

    /// Regression: one block can own the reduction of its FIRST tile and still
    /// publish a partial for its LAST tile. The first cut of the fold only
    /// reduced on the "ran past the end of the range" exit and silently dropped
    /// every mid-tile exit, which loses that tile's head partials; this model
    /// is what caught it, and this test keeps it caught.
    #[test]
    fn one_block_can_reduce_and_publish() {
        let sh = decode_shape();
        let mut both = 0usize;
        let mut reduce_on_midtile_exit = 0usize;
        for b in sh.blocks() {
            if sh.fold_walk(&b).is_some() {
                if !b.ran_past {
                    reduce_on_midtile_exit += 1;
                }
                if b.published.is_some() {
                    both += 1;
                    assert!(!b.ran_past, "the both-roles case is the mid-tile exit");
                }
            }
        }
        assert!(both > 0, "expected a block that both reduces and publishes");
        assert!(reduce_on_midtile_exit > 0, "expected reductions on the mid-tile exit");
        eprintln!(
            "blocks that reduce and publish: {} of {} (mid-tile-exit reducers: {})",
            both, sh.grid, reduce_on_midtile_exit
        );
    }

    /// A grid equal to the tile count never splits a tile, so `stream_k_active`
    /// is false and no handshake buffer is needed at all (launch_mul_mat_q).
    #[test]
    fn whole_tile_grid_has_no_reduction() {
        let sh = Shape { grid: 32, ntiles: 32, blocks_per_tile: 128, blocks_per_iter: 8 };
        for b in sh.blocks() {
            assert!(sh.fixup_walk(b.bidx).is_none());
            assert!(sh.fold_walk(&b).is_none());
            assert!(b.published.is_none());
        }
        assert_eq!(sh.ntiles % sh.grid, 0);
    }

    /// Prefill-class shape: each block covers more than one tile, so a split
    /// tile has exactly one published partial - a one-partial reduction, where
    /// EVERY order gives the same bytes. That is why the negative case above
    /// (and the device self-test) has to use a shape with fewer tiles than
    /// blocks, and why this test pins the vacuity instead of hiding it.
    #[test]
    fn prefill_shape_has_no_multi_partial_tile() {
        let sh = prefill_shape();
        let mut single = 0usize;
        let mut multi = 0usize;
        for b in sh.blocks() {
            if let Some(w) = sh.fold_walk(&b) {
                if w.len() < 2 {
                    single += 1;
                } else {
                    multi += 1;
                }
            }
        }
        eprintln!("prefill: {} single-partial tiles, {} multi", single, multi);
        assert!(single > 0, "prefill shape should still split some tile");
        assert_eq!(multi, 0, "prefill-class tiles should never have two partials");
    }

    /// The decode shape is the opposite: tiles outnumber blocks, so most tiles
    /// are split over several blocks and the order matters.
    #[test]
    fn decode_shape_has_multi_partial_tiles() {
        let sh = decode_shape();
        let mut lens = std::collections::BTreeMap::new();
        for b in sh.blocks() {
            if let Some(w) = sh.fold_walk(&b) {
                *lens.entry(w.len()).or_insert(0usize) += 1;
            }
        }
        eprintln!("decode reducer walk lengths: {:?}", lens);
        assert!(lens.keys().any(|k| *k >= 2), "decode tiles must have several partials");
    }
}
