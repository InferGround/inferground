//! P6.2 step 4a sub-step 4a-i: the pure `(temporal chunk x spatial tile)` ITEM
//! planner for VAE tile parallelism.
//!
//! Authoritative design: the step 4a tile-parallel contract (reviewed and frozen). It fixes
//! the parallel axis as the
//! `(chunk, tile)` grid of [`crate::vae::vit3d::video_vae_decode_tiled`], whose
//! items are fully independent -- attention does not cross a seam, so each item
//! is a standalone [`crate::vae::vit3d::video_vae_decode`] -- and the contract
//! then makes the D1 criterion (8 ranks vs 1 rank, `to_bits` equal) a
//! pure BOOKING consequence rather than a numerical one.
//!
//! This module is the booking, and nothing else:
//!
//! * [`latent_window`] is the ONE extraction of the window arithmetic that used
//!   to live inline in `video_vae_decode_tiled_spatial` (`vae/vit3d.rs`). The
//!   host now calls it, so the host and the per-item device worker (4a-ii)
//!   cannot drift. The arithmetic is verbatim: take the tile plan's start and
//!   length in CANVAS pixels, divide each by `vae_ratio`, cast to `usize`. Only
//!   the host's `place_off_by_one` mutation keeps its own decrement outside the
//!   helper, because that option is a deliberate departure from the baseline and
//!   not part of the shared geometry.
//! * [`plan_items`] enumerates the full grid by REUSING
//!   [`TemporalChunkCfg::plan`] and [`crate::vae::tiling::split_tiles`]; it never
//!   re-derives the geometry.
//! * [`items_for_rank`] is the partition: round-robin, so every canonical index
//!   belongs to exactly one rank. `world > item_count` is legal and yields empty
//!   ranks rather than a panic.
//! * [`gather_canonical`] is the pure slot placement that reconstructs the
//!   single-rank order from per-rank `(canonical index, payload)` lists. It
//!   refuses a duplicate or a missing index by name.
//!
//! NOT here (4a-ii): any device execution, any transport, any blend. The
//! cross-item blend (`blend_along_w` / `blend_along_h`) stays the host's serial
//! tail per the contract.

use crate::vae::tiling::{split_tiles, TilePlan};
use crate::vae::vit3d::{TemporalChunkCfg, TemporalChunkPlan, TileGeometry};

/// A half-open window `[start, start + len)` in LATENT units on one axis.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LatentWindow {
    /// First latent element of the window.
    pub start: usize,
    /// Number of latent elements covered.
    pub len: usize,
}

impl LatentWindow {
    /// End index (exclusive).
    pub fn end(&self) -> usize {
        self.start + self.len
    }
}

/// The host's tile-window arithmetic, extracted VERBATIM from
/// `video_vae_decode_tiled_spatial` (`vae/vit3d.rs`): a [`TilePlan`] carries
/// canvas pixels at `ratio` canvas pixels per latent unit, so the latent window
/// is a plain integer division of the plan's start and length.
///
/// `index` must be a valid tile index; indexing past the plan panics exactly as
/// the host's inline loop did.
pub fn latent_window(plan: &TilePlan, index: usize, ratio: i64) -> LatentWindow {
    LatentWindow {
        start: (plan.starts[index] / ratio) as usize,
        len: (plan.lengths[index] / ratio) as usize,
    }
}

/// One independent `(chunk, tile)` decode item.
///
/// `t` is in latent frames on the temporal axis the grid reports (see
/// [`ItemGrid::temporal_axis`]); `h` and `w` are latent rows/columns on the
/// unpadded spatial plane.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TileItem {
    /// Temporal chunk index.
    pub chunk: usize,
    /// Index into the H tile plan.
    pub tile_h: usize,
    /// Index into the W tile plan.
    pub tile_w: usize,
    /// Latent-frame window.
    pub t: LatentWindow,
    /// Latent-row window.
    pub h: LatentWindow,
    /// Latent-column window.
    pub w: LatentWindow,
}

impl TileItem {
    /// The canonical total order's key: temporal chunk OUTER, H tile MIDDLE, W
    /// tile INNER. That is exactly the host's loop nesting --
    /// `video_vae_decode_tiled`'s chunk loop around
    /// `video_vae_decode_tiled_spatial`'s H-outer/W-inner tile loops -- so
    /// reconstructing items in this key order reproduces the sequence a single
    /// rank produces.
    pub fn canonical_key(&self) -> (usize, usize, usize) {
        (self.chunk, self.tile_h, self.tile_w)
    }
}

/// The enumerated `(chunk, tile)` grid of one `video_vae_decode_tiled` call.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ItemGrid {
    /// Latent temporal extent the grid was planned for.
    pub latent_t: usize,
    /// Latent spatial height.
    pub latent_h: usize,
    /// Latent spatial width.
    pub latent_w: usize,
    /// The tile geometry the two spatial plans were built under.
    pub geometry: TileGeometry,
    /// The temporal plan the chunk dimension was read from.
    pub temporal: TemporalChunkPlan,
    /// The temporal axis the item `t` windows live on: `latent_t + pad_tokens`
    /// when `video_vae_decode_tiled` chunks, and `latent_t` otherwise -- when the
    /// temporal plan has no chunk the host skips BOTH the repeat-pad and the
    /// chunk loop and decodes the whole latent in one shot.
    pub temporal_axis: usize,
    /// The items, in canonical order (see [`TileItem::canonical_key`]).
    pub items: Vec<TileItem>,
}

impl ItemGrid {
    /// Number of items in the grid.
    pub fn item_count(&self) -> usize {
        self.items.len()
    }

    /// The canonical keys in enumeration order; strictly increasing.
    pub fn canonical_keys(&self) -> Vec<(usize, usize, usize)> {
        self.items.iter().map(TileItem::canonical_key).collect()
    }

    /// [`items_for_rank`] on this grid's item count.
    pub fn items_for_rank(&self, world: usize, rank: usize) -> Result<Vec<usize>, String> {
        items_for_rank(self.items.len(), world, rank)
    }

    /// [`rank_of`] for one canonical index.
    pub fn rank_of(&self, index: usize, world: usize) -> Result<usize, String> {
        rank_of(index, world)
    }
}

/// Validate the geometry the window extraction divides by. The shipped and gate
/// geometries are whole-`vae_ratio` units; a geometry that is not would make
/// [`latent_window`]'s integer division silently truncate, so the planner
/// refuses it up front.
fn validate_geometry(geometry: &TileGeometry) -> Result<(), String> {
    if geometry.vae_ratio <= 0 || geometry.tile_size <= 0 || geometry.tile_overlap_min < 0 {
        return Err(format!(
            "item plan: geometry needs positive tile_size/vae_ratio and non-negative \
             tile_overlap_min (tile_size={} tile_overlap_min={} vae_ratio={})",
            geometry.tile_size, geometry.tile_overlap_min, geometry.vae_ratio
        ));
    }
    if geometry.tile_size % geometry.vae_ratio != 0
        || geometry.tile_overlap_min % geometry.vae_ratio != 0
    {
        return Err(format!(
            "item plan: tile_size and tile_overlap_min must be whole vae_ratio units, else the \
             latent window arithmetic would silently truncate (tile_size={} tile_overlap_min={} \
             vae_ratio={})",
            geometry.tile_size, geometry.tile_overlap_min, geometry.vae_ratio
        ));
    }
    Ok(())
}

/// The tiling invariant every axis' windows must satisfy: start at 0, never a
/// gap, never past `axis_len`, and reach exactly `axis_len`.
///
/// The exact reach is not a coincidence: the spatial plans' input here is always
/// `latent * vae_ratio`, so the sub-`vae_ratio` overshoot the upstream plan can
/// leave (`tiling.rs`, the dropped sub-unit remainder) is necessarily a whole
/// number of ratio units and therefore zero. The temporal windows come from
/// `TemporalChunkPlan::starts`/`lengths` on the padded plane, whose last window
/// reaches the padded extent exactly.
pub fn axis_windows_cover(windows: &[LatentWindow], axis_len: usize) -> Result<(), String> {
    if windows.is_empty() {
        return Err(format!("no windows for an axis of length {axis_len}"));
    }
    if windows[0].start != 0 {
        return Err(format!("first window starts at {} not 0", windows[0].start));
    }
    let mut reach = 0usize;
    for (i, window) in windows.iter().enumerate() {
        if window.len == 0 {
            return Err(format!("window {i} is empty at start {}", window.start));
        }
        if window.start > reach {
            return Err(format!(
                "window {i} starts at {} but the previous reach is {reach} (gap)",
                window.start
            ));
        }
        reach = reach.max(window.end());
        if reach > axis_len {
            return Err(format!(
                "window {i} reaches {reach} past the axis length {axis_len}"
            ));
        }
    }
    if reach != axis_len {
        return Err(format!(
            "windows reach {reach} but the axis length is {axis_len}"
        ));
    }
    Ok(())
}

/// Enumerate the full `(chunk, tile)` grid under the SHIPPED temporal
/// configuration ([`TemporalChunkCfg::default`], the one
/// `video_vae_decode_tiled` uses).
pub fn plan_items(
    latent_t: usize,
    latent_h: usize,
    latent_w: usize,
    geometry: TileGeometry,
) -> Result<ItemGrid, String> {
    plan_items_with(
        latent_t,
        latent_h,
        latent_w,
        &TemporalChunkCfg::default(),
        geometry,
    )
}

/// Enumerate the full `(chunk, tile)` grid under an explicit temporal
/// configuration.
///
/// Reuses [`TemporalChunkCfg::plan`] for the temporal windows and
/// [`split_tiles`] for both spatial axes; the only new geometry here is that the
/// canvas lengths are `latent * vae_ratio`, exactly as
/// `video_vae_decode_tiled_spatial` calls [`split_tiles`].
pub fn plan_items_with(
    latent_t: usize,
    latent_h: usize,
    latent_w: usize,
    cfg: &TemporalChunkCfg,
    geometry: TileGeometry,
) -> Result<ItemGrid, String> {
    validate_geometry(&geometry)?;
    if latent_h == 0 || latent_w == 0 {
        return Err(format!(
            "item plan: latent spatial extents must be positive (latent_h={latent_h} \
             latent_w={latent_w})"
        ));
    }
    if latent_t == 0 {
        return Err(
            "item plan: latent_t must be positive (a zero-frame latent has no decode item)"
                .to_string(),
        );
    }
    let ratio = geometry.vae_ratio;
    let plan_h = split_tiles(
        latent_h as i64 * ratio,
        geometry.tile_size,
        geometry.tile_overlap_min,
        ratio,
    )?;
    let plan_w = split_tiles(
        latent_w as i64 * ratio,
        geometry.tile_size,
        geometry.tile_overlap_min,
        ratio,
    )?;
    let temporal = cfg.plan(latent_t as i64)?;

    let h_windows: Vec<LatentWindow> = (0..plan_h.tile_count())
        .map(|i| latent_window(&plan_h, i, ratio))
        .collect();
    let w_windows: Vec<LatentWindow> = (0..plan_w.tile_count())
        .map(|j| latent_window(&plan_w, j, ratio))
        .collect();
    axis_windows_cover(&h_windows, latent_h).map_err(|e| format!("item plan: H axis: {e}"))?;
    axis_windows_cover(&w_windows, latent_w).map_err(|e| format!("item plan: W axis: {e}"))?;

    // The host slices the temporal plane as `[starts[i], starts[i] + lengths[i])`
    // (`video_vae_decode_tiled`), and `TemporalChunkPlan::lengths` already holds
    // that count on the PADDED plane. With no chunk the host pads nothing and
    // decodes the whole latent in one shot, so the single window is the axis.
    let (temporal_axis, chunks): (usize, Vec<LatentWindow>) = if temporal.num_chunks >= 1 {
        (
            latent_t + temporal.pad_tokens as usize,
            (0..temporal.num_chunks as usize)
                .map(|i| LatentWindow {
                    start: temporal.starts[i] as usize,
                    len: temporal.lengths[i] as usize,
                })
                .collect(),
        )
    } else {
        (
            latent_t,
            vec![LatentWindow {
                start: 0,
                len: latent_t,
            }],
        )
    };
    axis_windows_cover(&chunks, temporal_axis).map_err(|e| format!("item plan: T axis: {e}"))?;

    let mut items = Vec::with_capacity(chunks.len() * h_windows.len() * w_windows.len());
    for (chunk, &t) in chunks.iter().enumerate() {
        for (tile_h, &h) in h_windows.iter().enumerate() {
            for (tile_w, &w) in w_windows.iter().enumerate() {
                items.push(TileItem {
                    chunk,
                    tile_h,
                    tile_w,
                    t,
                    h,
                    w,
                });
            }
        }
    }

    Ok(ItemGrid {
        latent_t,
        latent_h,
        latent_w,
        geometry,
        temporal,
        temporal_axis,
        items,
    })
}

/// The owner of one canonical item index.
///
/// The scheme is ROUND-ROBIN: `rank = index % world`. Why:
///
/// * the items share no state and need no halo, so there
///   is no locality to preserve and no reason to hand a rank neighbours;
/// * every item in one grid has the same tile extent (the temporal windows
///   differ only in the last chunk), so the per-rank count is the balance that
///   matters, and round-robin holds `max - min <= 1` at every `world`;
/// * at the contract's own configurations this is the mapping its M1 mutation
///   deforms ("the linear `(chunk, tile)` index mod 8 with the wrong step"), so
///   the scheme and its mutation stay the same shape.
///
/// `world = 0` is refused by name rather than panicking.
pub fn rank_of(index: usize, world: usize) -> Result<usize, String> {
    if world == 0 {
        return Err("item assignment: world must be positive".to_string());
    }
    Ok(index % world)
}

/// The canonical indices rank `rank` owns, in increasing (canonical) order.
///
/// This is a PARTITION for every `world >= 1`: the disjoint union of the results
/// over `rank in 0..world` is exactly `0..count`.
///
/// `world > count` is LEGAL: the ranks at and above `count` simply get an empty
/// list (the contract's rung+GATE configuration is 18 items over 8 ranks, but a
/// caller may as well run 32 ranks over those 18). `rank >= world` and
/// `world = 0` are refused by name.
pub fn items_for_rank(count: usize, world: usize, rank: usize) -> Result<Vec<usize>, String> {
    if world == 0 {
        return Err("item assignment: world must be positive".to_string());
    }
    if rank >= world {
        return Err(format!(
            "item assignment: rank {rank} is outside a world of {world}"
        ));
    }
    Ok((rank..count).step_by(world).collect())
}

/// Place per-rank results back into the canonical order.
///
/// `per_rank[r]` is rank `r`'s `(canonical index, payload)` list in whatever
/// order that rank finished; `count` is the grid's item count. The result is the
/// payload sequence a single rank would have produced, i.e. canonical index
/// `0..count` in order.
///
/// This is the D1 booking: item independence means the only way the 8-rank and
/// 1-rank sequences can differ is a duplicate or a dropped item, and both are
/// refused here by canonical index rather than silently blended in.
pub fn gather_canonical<T>(count: usize, per_rank: Vec<Vec<(usize, T)>>) -> Result<Vec<T>, String> {
    let mut slots: Vec<Option<T>> = (0..count).map(|_| None).collect();
    for (rank, entries) in per_rank.into_iter().enumerate() {
        for (index, payload) in entries {
            if index >= count {
                return Err(format!(
                    "gather: rank {rank} returned canonical index {index}, outside 0..{count}"
                ));
            }
            if slots[index].is_some() {
                return Err(format!(
                    "gather: canonical index {index} was returned twice (again by rank {rank})"
                ));
            }
            slots[index] = Some(payload);
        }
    }
    let mut missing = Vec::new();
    for (index, slot) in slots.iter().enumerate() {
        if slot.is_none() {
            missing.push(index);
        }
    }
    if !missing.is_empty() {
        return Err(format!(
            "gather: {} canonical slot(s) never returned, first is {}",
            missing.len(),
            missing[0]
        ));
    }
    Ok(slots
        .into_iter()
        .map(|slot| slot.expect("filled"))
        .collect())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The contract's product canvas: 480 x 864 px -> 30 x 54 latent, latent_t 37,
    /// under the SHIPPED 256/64 geometry.
    fn product_grid() -> ItemGrid {
        plan_items(37, 30, 54, TileGeometry::SHIPPED).expect("product grid")
    }

    /// The contract's rung canvas: 128 x 128 px -> 8 x 8 latent, latent_t 12,
    /// under the GATE 64/16 geometry.
    fn rung_gate_grid() -> ItemGrid {
        plan_items(12, 8, 8, TileGeometry::GATE).expect("rung+GATE grid")
    }

    /// `(total assignments, indices handed out more than once, indices never
    /// handed out)` over per-rank index lists. The partition property is
    /// `total == count && duplicated.is_empty() && missing.is_empty()`.
    fn assignment_census(count: usize, per_rank: &[Vec<usize>]) -> (usize, Vec<usize>, Vec<usize>) {
        let mut owners = vec![0usize; count];
        let mut total = 0usize;
        for list in per_rank {
            for &index in list {
                assert!(index < count, "index {index} out of range {count}");
                owners[index] += 1;
                total += 1;
            }
        }
        let duplicated = (0..count).filter(|&i| owners[i] > 1).collect();
        let missing = (0..count).filter(|&i| owners[i] == 0).collect();
        (total, duplicated, missing)
    }

    /// A deterministic function of the ITEM'S IDENTITY (canonical key plus
    /// window), the stand-in for the device bytes. Small integers are exact in
    /// `f32`, so the `to_bits` comparison below is unambiguous.
    fn toy_payload(item: &TileItem) -> Vec<f32> {
        vec![
            item.chunk as f32,
            item.tile_h as f32,
            item.tile_w as f32,
            item.t.start as f32,
            item.t.len as f32,
            item.h.start as f32,
            item.h.len as f32,
            item.w.start as f32,
            item.w.len as f32,
        ]
    }

    /// The contract's geometry facts, pinned from the planner itself.
    #[test]
    fn product_and_rung_grids_match_the_contract_counts() {
        let product = product_grid();
        assert_eq!(product.temporal.num_chunks, 7);
        assert_eq!(product.temporal.pad_tokens, 0);
        assert_eq!(product.temporal_axis, 37);
        assert_eq!(product.item_count(), 3 * 5 * 7, "3 x 5 tiles x 7 chunks");
        assert_eq!(product.item_count(), 105);

        let rung = rung_gate_grid();
        assert_eq!(rung.temporal.num_chunks, 2);
        assert_eq!(rung.item_count(), 3 * 3 * 2, "3 x 3 tiles x 2 chunks");
        assert_eq!(rung.item_count(), 18);
    }

    /// The contract's load-balance numbers, from the planner's windows.
    #[test]
    fn per_rank_counts_are_balanced_and_world_above_items_is_legal() {
        let product = product_grid();
        let counts: Vec<usize> = (0..8)
            .map(|rank| product.items_for_rank(8, rank).unwrap().len())
            .collect();
        assert_eq!(counts, vec![14, 13, 13, 13, 13, 13, 13, 13]);
        assert_eq!(counts.iter().sum::<usize>(), 105);
        assert_eq!(
            *counts.iter().max().unwrap() - *counts.iter().min().unwrap(),
            1
        );

        let rung = rung_gate_grid();
        let counts: Vec<usize> = (0..8)
            .map(|rank| rung.items_for_rank(8, rank).unwrap().len())
            .collect();
        assert_eq!(counts, vec![3, 3, 2, 2, 2, 2, 2, 2]);
        assert_eq!(
            *counts.iter().max().unwrap() * 2,
            *counts.iter().min().unwrap() * 3
        );

        // 32 ranks over the 18 rung items: ranks 0..18 get exactly one item,
        // ranks 18..32 get none, and nothing panics on the empty ranks.
        let per_rank: Vec<Vec<usize>> = (0..32)
            .map(|rank| rung.items_for_rank(32, rank).unwrap())
            .collect();
        for (rank, list) in per_rank.iter().enumerate().take(18) {
            assert_eq!(*list, vec![rank]);
        }
        for (rank, list) in per_rank.iter().enumerate().skip(18) {
            assert!(list.is_empty(), "rank {rank} must be an empty rank");
        }
        let (total, duplicated, missing) = assignment_census(rung.item_count(), &per_rank);
        assert_eq!(total, 18);
        assert!(duplicated.is_empty() && missing.is_empty());
    }

    /// The partition property at many `(count, world)` pairs, including
    /// `world > count`, `world == 1` and an empty grid.
    #[test]
    fn assignment_is_a_partition_at_every_world() {
        for count in [0usize, 1, 18, 105] {
            for world in [1usize, 2, 3, 7, 8, 16, 32, 105, 106, 200] {
                let per_rank: Vec<Vec<usize>> = (0..world)
                    .map(|rank| items_for_rank(count, world, rank).unwrap())
                    .collect();
                let (total, duplicated, missing) = assignment_census(count, &per_rank);
                assert_eq!(total, count, "count={count} world={world}");
                assert!(
                    duplicated.is_empty() && missing.is_empty(),
                    "count={count} world={world}: duplicated={duplicated:?} missing={missing:?}"
                );
                let counts: Vec<usize> = per_rank.iter().map(Vec::len).collect();
                let max = counts.iter().copied().max().unwrap_or(0);
                let min = counts.iter().copied().min().unwrap_or(0);
                assert!(max - min <= 1, "count={count} world={world}: {counts:?}");
            }
        }
    }

    /// M1, RED half: the wrong stride. A block mapping that uses the FLOOR
    /// `count / world` as its stride drops the tail whenever the division is not
    /// exact, so the same census that is clean above goes red. This is the exact
    /// shape of the contract's "linear index mod 8 with the wrong step".
    #[test]
    fn wrong_stride_mapping_breaks_the_partition() {
        let count = 18usize;
        let world = 8usize;
        let stride = count / world; // 2: the floor block, not round-robin's 8.
        assert_eq!(stride, 2);
        let mut dropper: Vec<Vec<usize>> = vec![Vec::new(); world];
        for (rank, list) in dropper.iter_mut().enumerate() {
            *list = (rank * stride..(rank + 1) * stride).collect();
        }
        let (total_wrong, dup_wrong, missing_wrong) = assignment_census(count, &dropper);
        // RED: 16 of 18 items assigned; 16 and 17 fall off the end.
        assert_eq!(total_wrong, 16);
        assert!(dup_wrong.is_empty());
        assert_eq!(missing_wrong, vec![16, 17]);
        println!(
            "RED  wrong block stride {stride}: total={total_wrong} (want {count}), \
             missing={missing_wrong:?}"
        );
        // The same census on the real round-robin mapping is green.
        let correct: Vec<Vec<usize>> = (0..world)
            .map(|rank| items_for_rank(count, world, rank).unwrap())
            .collect();
        let (total, dup, missing) = assignment_census(count, &correct);
        println!("GREEN round-robin: total={total}, duplicated={dup:?}, missing={missing:?}");
        assert_eq!((total, dup, missing), (18, vec![], vec![]));
    }

    /// M2: an item handed to two ranks while another is handed to none. The
    /// partition census and [`gather_canonical`] must both name it.
    #[test]
    fn duplicate_assignment_is_detected() {
        let count = 4usize;
        // Rank 0 and rank 1 both think they own item 2; item 3 is owned by nobody.
        let per_rank: Vec<Vec<usize>> = vec![vec![0, 1], vec![2], vec![2]];
        let (total, duplicated, missing) = assignment_census(count, &per_rank);
        assert_eq!(total, 4);
        assert_eq!(duplicated, vec![2]);
        assert_eq!(missing, vec![3]);
        println!(
            "RED  duplicate assignment: total={total} (count {count}), duplicated={duplicated:?}, \
             missing={missing:?}"
        );

        let gathered = gather_canonical(
            count,
            vec![vec![(0, 'a'), (1, 'b')], vec![(2, 'c')], vec![(2, 'd')]],
        );
        let err = gathered.expect_err("a duplicate index must be refused");
        assert!(
            err.contains("canonical index 2 was returned twice"),
            "unexpected error: {err}"
        );
        println!("RED  gather_canonical: {err}");
        // Dropping item 3 is also refused, even with no duplicate.
        let missing_only = gather_canonical(
            count,
            vec![vec![(0, 'a'), (1, 'b')], vec![(2, 'c')], vec![]],
        );
        let err = missing_only.expect_err("a missing index must be refused");
        assert!(err.contains("1 canonical slot(s) never returned"), "{err}");
        println!("RED  gather_canonical: {err}");

        // GREEN: the real per-rank split gathers without touching a slot twice.
        let grid = rung_gate_grid();
        let single: Vec<Vec<f32>> = grid.items.iter().map(toy_payload).collect();
        let per_rank: Vec<Vec<(usize, Vec<f32>)>> = (0..8)
            .map(|rank| {
                grid.items_for_rank(8, rank)
                    .unwrap()
                    .into_iter()
                    .map(|index| (index, toy_payload(&grid.items[index])))
                    .collect()
            })
            .collect();
        let gathered = gather_canonical(grid.item_count(), per_rank).unwrap();
        assert_eq!(gathered.len(), single.len());
        println!(
            "GREEN gather_canonical: {} slots, no duplicate, none missing",
            gathered.len()
        );
    }

    /// The canonical order is a bijection: the keys are strictly increasing and
    /// the item count is exactly the product of the three window counts.
    #[test]
    fn canonical_order_is_a_bijection() {
        for grid in [
            product_grid(),
            rung_gate_grid(),
            plan_items(10, 30, 54, TileGeometry::SHIPPED).unwrap(),
            plan_items(2, 20, 20, TileGeometry::SHIPPED).unwrap(),
        ] {
            let keys = grid.canonical_keys();
            assert_eq!(keys.len(), grid.item_count());
            for pair in keys.windows(2) {
                assert!(
                    pair[0] < pair[1],
                    "canonical keys must be strictly increasing: {:?}",
                    pair
                );
            }
            let mut sorted = keys.clone();
            sorted.sort_unstable();
            sorted.dedup();
            assert_eq!(sorted.len(), grid.item_count(), "keys must be unique");
            // The key values must be exactly the full product, not a subset.
            let chunks: std::collections::BTreeSet<usize> =
                grid.items.iter().map(|item| item.chunk).collect();
            let hs: std::collections::BTreeSet<usize> =
                grid.items.iter().map(|item| item.tile_h).collect();
            let ws: std::collections::BTreeSet<usize> =
                grid.items.iter().map(|item| item.tile_w).collect();
            assert_eq!(
                grid.item_count(),
                chunks.len() * hs.len() * ws.len(),
                "the grid must be the full product"
            );
        }
    }

    /// The windows tile each axis exactly and stay in bounds, for both contract
    /// geometries and an odd latent shape.
    #[test]
    fn windows_tile_each_axis_exactly_and_stay_in_bounds() {
        let grids = [
            product_grid(),
            rung_gate_grid(),
            plan_items(10, 30, 54, TileGeometry::SHIPPED).unwrap(),
            plan_items(1, 5, 3, TileGeometry::GATE).unwrap(),
            plan_items(3, 1, 1, TileGeometry::SHIPPED).unwrap(),
        ];
        for grid in grids {
            let h: Vec<LatentWindow> = unique_axis(&grid, |item| item.h);
            let w: Vec<LatentWindow> = unique_axis(&grid, |item| item.w);
            let t: Vec<LatentWindow> = unique_axis(&grid, |item| item.t);
            for (name, windows, axis) in [
                ("H", h, grid.latent_h),
                ("W", w, grid.latent_w),
                ("T", t, grid.temporal_axis),
            ] {
                axis_windows_cover(&windows, axis).unwrap_or_else(|e| panic!("{} axis: {e}", name));
                let mut covered = vec![false; axis];
                for window in &windows {
                    assert!(
                        window.end() <= axis,
                        "{name} window {window:?} out of bounds"
                    );
                    covered[window.start..window.end()].fill(true);
                }
                assert!(
                    covered.iter().all(|&c| c),
                    "{name} axis has an uncovered unit"
                );
            }
        }
    }

    /// The distinct windows of one item axis, in item order.
    fn unique_axis(grid: &ItemGrid, pick: impl Fn(&TileItem) -> LatentWindow) -> Vec<LatentWindow> {
        let mut out: Vec<LatentWindow> = Vec::new();
        for item in &grid.items {
            let window = pick(item);
            if !out.contains(&window) {
                out.push(window);
            }
        }
        out
    }

    /// M3, RED half: the wrong overlap width. If the seam overlap is used where
    /// the tile LENGTH belongs, the windows stop tiling the axis; the same
    /// checker that accepts the real plan rejects it.
    #[test]
    fn wrong_overlap_width_is_caught() {
        // The rung+GATE H axis: canvas 128 px, tile 64, overlap 32 -> latent 8,
        // windows [0,4) and [4,8) (canonical) with a 2-latent seam.
        let plan = split_tiles(8 * 16, 64, 16, 16).unwrap();
        assert_eq!(plan.starts, vec![0, 32, 64]);
        assert_eq!(plan.lengths, vec![64, 64, 64]);
        assert_eq!(plan.overlaps, vec![32, 32]);
        let correct: Vec<LatentWindow> = (0..plan.tile_count())
            .map(|i| latent_window(&plan, i, 16))
            .collect();
        assert_eq!(
            correct,
            vec![
                LatentWindow { start: 0, len: 4 },
                LatentWindow { start: 2, len: 4 },
                LatentWindow { start: 4, len: 4 },
            ]
        );
        axis_windows_cover(&correct, 8).expect("the real plan tiles the axis");
        println!("GREEN H axis windows {correct:?} cover latent 8");

        // RED: use each seam's overlap as the window length (the "overlaps and
        // starts do not match" mutation).
        let wrong: Vec<LatentWindow> = (0..plan.tile_count())
            .map(|i| LatentWindow {
                start: (plan.starts[i] / 16) as usize,
                len: if i < plan.overlaps.len() {
                    (plan.overlaps[i] / 16) as usize
                } else {
                    (plan.overlaps[plan.overlaps.len() - 1] / 16) as usize
                },
            })
            .collect();
        assert_eq!(
            wrong,
            vec![
                LatentWindow { start: 0, len: 2 },
                LatentWindow { start: 2, len: 2 },
                LatentWindow { start: 4, len: 2 },
            ]
        );
        let err = axis_windows_cover(&wrong, 8).expect_err("the overlap-as-length plan must fail");
        assert!(
            err.contains("windows reach 6 but the axis length is 8"),
            "{err}"
        );
        println!("RED  H axis windows {wrong:?}: {err}");

        // A gap on the W axis of the same rung geometry is caught too: the GATE
        // W plan for 8 latent is the same 3-tile plan, so a one-unit-short
        // window leaves unit 7 uncovered.
        let gapped = vec![
            LatentWindow { start: 0, len: 3 },
            LatentWindow { start: 3, len: 3 },
        ];
        let err = axis_windows_cover(&gapped, 8).expect_err("a gap must fail");
        println!("RED  gapped windows {gapped:?}: {err}");
    }

    /// The full D1 booking: distribute the toy payload by rank, gather it back
    /// through [`gather_canonical`], and require the result to be bit-identical
    /// (per-`f32` `to_bits`) to the single-rank sequence.
    #[test]
    fn gather_reconstructs_single_rank_order_bit_for_bit() {
        for grid in [product_grid(), rung_gate_grid()] {
            let single: Vec<Vec<f32>> = grid.items.iter().map(toy_payload).collect();
            for world in [1usize, 2, 3, 8, 13, 64] {
                let per_rank: Vec<Vec<(usize, Vec<f32>)>> = (0..world)
                    .map(|rank| {
                        grid.items_for_rank(world, rank)
                            .unwrap()
                            .into_iter()
                            .map(|index| (index, toy_payload(&grid.items[index])))
                            .collect()
                    })
                    .collect();
                let gathered = gather_canonical(grid.item_count(), per_rank).unwrap();
                assert_eq!(gathered.len(), single.len());
                for (slot, expected) in gathered.iter().zip(single.iter()) {
                    assert_eq!(slot.len(), expected.len());
                    for (got, want) in slot.iter().zip(expected.iter()) {
                        assert_eq!(
                            got.to_bits(),
                            want.to_bits(),
                            "item bytes differ: got {got} ({:#010x}) want {want} ({:#010x})",
                            got.to_bits(),
                            want.to_bits()
                        );
                    }
                }
            }
            // The gather is the identity when the item order is canonical.
            println!(
                "GREEN gather: {} items x 6 worlds, per-f32 to_bits identical to single-rank",
                grid.item_count()
            );
        }
    }

    /// Degenerate geometry and out-of-range ranks are named refusals, never a
    /// panic or a silent truncation.
    #[test]
    fn degenerate_geometry_is_refused_by_name() {
        let bad_ratio = TileGeometry {
            tile_size: 64,
            tile_overlap_min: 16,
            vae_ratio: 0,
        };
        assert!(plan_items(12, 8, 8, bad_ratio)
            .unwrap_err()
            .contains("positive tile_size/vae_ratio"));

        let unaligned = TileGeometry {
            tile_size: 60,
            tile_overlap_min: 16,
            vae_ratio: 16,
        };
        assert!(plan_items(12, 8, 8, unaligned)
            .unwrap_err()
            .contains("whole vae_ratio units"));

        assert!(plan_items(12, 0, 8, TileGeometry::GATE)
            .unwrap_err()
            .contains("latent spatial extents must be positive"));
        assert!(plan_items(0, 8, 8, TileGeometry::GATE)
            .unwrap_err()
            .contains("latent_t must be positive"));
        assert!(items_for_rank(18, 0, 0)
            .unwrap_err()
            .contains("world must be positive"));
        assert!(items_for_rank(18, 8, 8)
            .unwrap_err()
            .contains("rank 8 is outside a world of 8"));
        assert!(rank_of(0, 0).is_err());
        assert_eq!(rank_of(105, 8).unwrap(), 1);
    }
}
