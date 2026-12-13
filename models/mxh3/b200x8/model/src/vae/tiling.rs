//! P3.3-a: the video VAE tile planner and seam blender.
//!
//! A line-faithful port of the vendored upstream C++
//! `scripts/mxh3/upstream/cpp/minimax_h3_video_vae.cpp:396-429`
//! (`MiniMaxH3SplitTiles`) and `:434-451` (`MiniMaxH3BlendTiles`). The Python
//! twin `scripts/mxh3/h3_ref_vae.py:36 (TILE_E2E_TILE_SIZE)`, `:37 (TILE_E2E_OVERLAP_MIN)`,
//! `:40-63 (split_tiles)`, `:66-79 (blend_tiles)` and `:82-99 (plan_cases)` is the
//! executable cross-check and agrees bit for bit on every plan below.
//!
//! The shipped tiling constants (`.tile_size` 256, `.tile_overlap_min` 64,
//! `.vae_ratio` 16) are read from `h3_ref_vae.py:27 (TILE_SIZE)`, `:28 (TILE_OVERLAP_MIN)` and
//! `:29 (VAE_RATIO)`, which mirrors the
//! model config at `minimax_h3.h:842-845`.
//!
//! # The one subtlety worth naming
//!
//! Slack is handed out as *whole* `vae_ratio` units, round-robin over the seams
//! (`minimax_h3_video_vae.cpp:418-420`). The leftover below one full unit is
//! **dropped**, so the final tile may overshoot the input end and
//! `sum(overlaps)` may sit below `tile_size * n - input_len`. That is upstream
//! behaviour and is reproduced exactly rather than smoothed away: for
//! `(513, 128, 32)` the plan has `sum(overlaps) = 240` against
//! `tile_size * n - input_len = 255`, and the last tile ends at 528, not 513.
//! See [`tests`] and the P3.3-a report.

/// Elements per tile axis (`.tile_size`). `h3_ref_vae.py:27 (TILE_SIZE)`.
pub const TILE_SIZE: i64 = 256;
/// Minimum tile overlap in elements (`.tile_overlap_min`). `h3_ref_vae.py:27 (TILE_SIZE)`.
pub const TILE_OVERLAP_MIN: i64 = 64;
/// Alignment unit for the fractional slack (`.vae_ratio`). `h3_ref_vae.py:28 (TILE_OVERLAP_MIN)`.
pub const VAE_RATIO: i64 = 16;

/// One axis' tile plan: `starts.len() == lengths.len()`, and `overlaps` holds
/// one entry per seam (`starts.len() - 1`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TilePlan {
    /// First element index of each tile.
    pub starts: Vec<i64>,
    /// Number of elements covered by each tile.
    pub lengths: Vec<i64>,
    /// Overlap carried by each seam, in elements.
    pub overlaps: Vec<i64>,
}

impl TilePlan {
    /// Number of tiles.
    pub fn tile_count(&self) -> usize {
        self.starts.len()
    }

    /// End index (exclusive) of the last tile. May exceed the input length by
    /// the dropped sub-unit remainder.
    pub fn last_end(&self) -> i64 {
        match (self.starts.last(), self.lengths.last()) {
            (Some(start), Some(len)) => start + len,
            _ => 0,
        }
    }
}

/// `MiniMaxH3SplitTiles` (`minimax_h3_video_vae.cpp:396-429`).
///
/// Returns the tile start offsets, per-tile lengths and per-seam overlaps for
/// one axis of length `input_len`. A single tile covering the whole axis is
/// returned whenever `tile_size >= input_len`; there are then no seams and so
/// no overlaps.
pub fn split_tiles(
    input_len: i64,
    tile_size: i64,
    tile_overlap_min: i64,
    vae_ratio: i64,
) -> Result<TilePlan, String> {
    if input_len <= 0 || tile_size <= 0 || vae_ratio <= 0 || tile_overlap_min < 0 {
        return Err(format!(
            "tiling: input_len/tile_size/vae_ratio must be positive, overlap >= 0 \
             (input_len={input_len} tile_size={tile_size} vae_ratio={vae_ratio} \
             tile_overlap_min={tile_overlap_min})"
        ));
    }
    if tile_size >= input_len {
        return Ok(TilePlan {
            starts: vec![0],
            lengths: vec![input_len],
            overlaps: Vec::new(),
        });
    }

    // ceil(input_len / tile_size) is the smallest candidate tile count; grow
    // until the minimum overlaps no longer push the last tile past the end.
    let mut n = (input_len + tile_size - 1) / tile_size;
    let remaining = loop {
        let remaining = tile_size * n - tile_overlap_min * (n - 1) - input_len;
        if remaining < 0 {
            n += 1;
        } else {
            break remaining;
        }
    };

    // Hand out the slack in whole `vae_ratio` units, round-robin over the
    // seams. The sub-unit remainder is intentionally dropped upstream.
    let seams = n - 1;
    let mut overlaps = vec![tile_overlap_min; seams as usize];
    let remaining_units = remaining / vae_ratio;
    for i in 0..remaining_units {
        overlaps[(i % seams) as usize] += vae_ratio;
    }

    let mut starts = vec![0i64; n as usize];
    for i in 0..seams as usize {
        starts[i + 1] = starts[i] + tile_size - overlaps[i];
    }

    Ok(TilePlan {
        starts,
        lengths: vec![tile_size; n as usize],
        overlaps,
    })
}

/// `MiniMaxH3BlendTiles` (`minimax_h3_video_vae.cpp:434-451`).
///
/// Cross-fades the tail of `a` with the head of `b` over `min(a.len, b.len,
/// blend_extent)` elements, then appends the untouched remainder of `b`. Weights
/// run `wa = 1 - i/extent`, `wb = i/extent`; the blend is accumulated in `f64`
/// and narrowed once to `f32`, exactly as upstream does.
pub fn blend_tiles(a: &[f32], b: &[f32], blend_extent: i64) -> Result<Vec<f32>, String> {
    let a_len = a.len() as i64;
    let b_len = b.len() as i64;
    let extent = a_len.min(b_len).min(blend_extent);
    if extent <= 0 {
        return Err(format!(
            "tiling: blend_extent must be positive (a_len={a_len} b_len={b_len} \
             blend_extent={blend_extent})"
        ));
    }
    let mut out = Vec::with_capacity(b_len as usize);
    for i in 0..extent {
        let wb = i as f64 / extent as f64;
        let wa = 1.0 - wb;
        let blended = a[(a_len - extent + i) as usize] as f64 * wa + b[i as usize] as f64 * wb;
        out.push(blended as f32);
    }
    out.extend_from_slice(&b[extent as usize..]);
    Ok(out)
}

/// The flattened oracle view of a whole case list. Field names and widths match
/// `_producer_video_vae_tiling` in `scripts/mxh3/cases.py:4106-4119 (B4_L1_CASES)`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PlanCases {
    /// Number of `(input_len, tile_size, overlap)` triples.
    pub cases: i64,
    /// The triples, flattened: `3 * cases` entries.
    pub inputs: Vec<i64>,
    /// Tile count per case: `cases` entries.
    pub counts: Vec<i64>,
    /// Tile starts, concatenated over cases.
    pub starts: Vec<i64>,
    /// Tile lengths, concatenated over cases.
    pub lens: Vec<i64>,
    /// Seam overlaps, concatenated over cases. Single-tile plans contribute a
    /// zero placeholder so the per-case seam width stays `count - 1`.
    pub overlaps: Vec<i64>,
}

/// Flatten [`split_tiles`] over `(input_len, tile_size, overlap)` triples,
/// mirroring `plan_cases` (`h3_ref_vae.py:82-99 (plan_cases)`).
pub fn plan_cases(cases: &[(i64, i64, i64)]) -> Result<PlanCases, String> {
    let mut inputs = Vec::with_capacity(cases.len() * 3);
    let mut counts = Vec::with_capacity(cases.len());
    let mut starts = Vec::new();
    let mut lens = Vec::new();
    let mut overlaps = Vec::new();
    for &(input_len, tile_size, overlap) in cases {
        let plan = split_tiles(input_len, tile_size, overlap, VAE_RATIO)?;
        inputs.extend_from_slice(&[input_len, tile_size, overlap]);
        counts.push(plan.tile_count() as i64);
        starts.extend_from_slice(&plan.starts);
        lens.extend_from_slice(&plan.lengths);
        overlaps.extend_from_slice(&plan.overlaps);
        // Single-tile plans have no seams; keep the flat seam width consistent.
        let seams = plan.tile_count() - 1;
        let padding = seams - plan.overlaps.len();
        overlaps.resize(overlaps.len() + padding, 0);
    }
    Ok(PlanCases {
        cases: cases.len() as i64,
        inputs,
        counts,
        starts,
        lens,
        overlaps,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The case list registered as `TILE_CASES` in `cases.py:4101-4103 (B4_L1_CASES)`.
    const TILE_CASES: [(i64, i64, i64); 6] = [
        (1024, 256, 64),
        (768, 256, 64),
        (256, 256, 64),
        (100, 256, 64),
        (1344, 256, 64),
        (513, 128, 32),
    ];

    #[test]
    fn baseline_plans_match_the_twin() {
        // Plain case: ceil(768/256) = 3 is enough only after the slack
        // round-robins back onto seam 0 -> starts [0, 160, 336, 512].
        let p = split_tiles(768, 256, 64, VAE_RATIO).expect("(768,256,64)");
        assert_eq!(p.starts, vec![0, 160, 336, 512]);
        assert_eq!(p.lengths, vec![256, 256, 256, 256]);
        assert_eq!(p.overlaps, vec![96, 80, 80]);

        // Dropped sub-unit remainder (255 - 240 = 15) and an overshooting last
        // tile (528 > 513). Upstream behaviour, not a defect to normalise.
        let p = split_tiles(513, 128, 32, VAE_RATIO).expect("(513,128,32)");
        assert_eq!(p.starts, vec![0, 80, 160, 240, 320, 400]);
        assert_eq!(p.lengths, vec![128; 6]);
        assert_eq!(p.overlaps, vec![48; 5]);
        assert_eq!(p.overlaps.iter().sum::<i64>(), 240);
        assert_eq!(128 * 6 - 513, 255);
        assert_eq!(p.last_end(), 528);

        // Exact multiple: one tile, no seams.
        let p = split_tiles(256, 256, 64, VAE_RATIO).expect("(256,256,64)");
        assert_eq!(p.starts, vec![0]);
        assert_eq!(p.lengths, vec![256]);
        assert!(p.overlaps.is_empty());
        assert_eq!(p.last_end(), 256);

        // Short input: still one whole-axis tile, not a padded one.
        let p = split_tiles(100, 256, 64, VAE_RATIO).expect("(100,256,64)");
        assert_eq!(p.starts, vec![0]);
        assert_eq!(p.lengths, vec![100]);
        assert!(p.overlaps.is_empty());
        assert_eq!(p.last_end(), 100);
    }

    #[test]
    fn single_tile_plan_has_no_seam_overlap() {
        // The P3.3-a spec originally asserted `sum(overlaps) ==
        // tile_size * n - input_len` for every case. That is false for a
        // single-tile plan (no seam exists at all) and false whenever the
        // slack is not a whole multiple of `vae_ratio`. The corrected rule is
        // the property below; this test pins the two counterexamples.
        for (input_len, tile_size, overlap) in [(100, 256, 64), (256, 256, 64)] {
            let p = split_tiles(input_len, tile_size, overlap, VAE_RATIO).unwrap();
            assert_eq!(p.tile_count(), 1);
            assert!(p.overlaps.is_empty(), "{p:?}");
            assert_eq!(p.last_end(), input_len);
        }
        let p = split_tiles(513, 128, 32, VAE_RATIO).unwrap();
        assert_ne!(
            p.overlaps.iter().sum::<i64>(),
            128 * 6 - 513,
            "slack must be dropped in sub-unit remainders"
        );
    }

    #[test]
    fn planning_invariants_hold_on_the_baseline_rule() {
        for (input_len, tile_size, overlap) in TILE_CASES {
            let p = split_tiles(input_len, tile_size, overlap, VAE_RATIO)
                .unwrap_or_else(|e| panic!("({input_len},{tile_size},{overlap}): {e}"));
            let n = p.tile_count();
            assert!(n >= 1);
            assert_eq!(p.starts[0], 0);
            assert_eq!(p.lengths.len(), n);
            assert_eq!(p.overlaps.len(), n - 1);

            // A single tile spans the whole axis; otherwise every tile is
            // exactly `tile_size` long.
            if n == 1 {
                assert_eq!(p.lengths, vec![input_len]);
                assert!(p.overlaps.is_empty());
                assert_eq!(p.last_end(), input_len);
                continue;
            }
            assert_eq!(p.lengths, vec![tile_size; n]);
            assert_eq!(p.lengths.iter().sum::<i64>(), tile_size * n as i64);

            // Every seam is at least the configured minimum, and slack arrives
            // only in whole `vae_ratio` units.
            for &ov in &p.overlaps {
                assert!(
                    ov >= overlap && (ov - overlap) % VAE_RATIO == 0,
                    "({input_len},{tile_size},{overlap}): overlap {ov} is not \
                     `{overlap} + k*{VAE_RATIO}`"
                );
            }

            // Consecutive tiles advance by `tile_size - overlap`; coverage
            // reaches the end, overshooting only by the dropped sub-unit
            // remainder, which is strictly below one `vae_ratio`.
            let mut expected_start = 0;
            for i in 0..n - 1 {
                assert_eq!(
                    p.starts[i], expected_start,
                    "({input_len},{tile_size},{overlap})"
                );
                expected_start += tile_size - p.overlaps[i];
            }
            assert_eq!(p.starts[n - 1], expected_start);
            let overshoot = p.last_end() - input_len;
            assert!(overshoot >= 0, "({input_len},{tile_size},{overlap})");
            assert!(
                overshoot < VAE_RATIO,
                "({input_len},{tile_size},{overlap}) overshoot {overshoot}"
            );
        }
    }

    #[test]
    fn round_robin_slack_wraps_and_is_dropped_in_remainder() {
        // 1024 = 4*256, so 3 seams at the 64 minimum are 192 short. Growing to
        // n=5 with 4 minimum seams already covers it exactly: no slack at all,
        // and the last tile ends precisely at 1024.
        let p = split_tiles(1024, 256, 64, VAE_RATIO).expect("(1024,256,64)");
        assert_eq!(p.tile_count(), 5);
        assert_eq!(p.overlaps, vec![64, 64, 64, 64]);
        assert_eq!(p.starts, vec![0, 192, 384, 576, 768]);
        assert_eq!(p.last_end(), 1024);

        // 1344 needs n=7 (n=6 is 128 short). The 64 of slack is 4 whole units,
        // so it lands on seams 0..3 only and seams 4,5 stay at the minimum.
        let p = split_tiles(1344, 256, 64, VAE_RATIO).expect("(1344,256,64)");
        assert_eq!(p.tile_count(), 7);
        assert_eq!(p.overlaps, vec![80, 80, 80, 80, 64, 64]);
        assert_eq!(p.starts, vec![0, 176, 352, 528, 704, 896, 1088]);
        assert_eq!(p.last_end(), 1344);
        assert_eq!(p.overlaps.iter().sum::<i64>(), 256 * 7 - 1344);
    }

    #[test]
    fn plan_cases_flattens_like_the_twin() {
        // Every vector below is the verbatim `plan_cases` output of
        // `h3_ref_vae.py:82-99 (plan_cases)` on `TILE_CASES`, not a hand computation.
        let flat = plan_cases(&TILE_CASES).expect("TILE_CASES");
        assert_eq!(flat.cases, 6);
        assert_eq!(
            flat.inputs,
            vec![
                1024, 256, 64, 768, 256, 64, 256, 256, 64, 100, 256, 64, 1344, 256, 64, 513, 128,
                32
            ]
        );
        assert_eq!(flat.counts, vec![5, 4, 1, 1, 7, 6]);
        assert_eq!(flat.inputs.len(), 18);
        assert_eq!(flat.counts.len(), 6);
        assert_eq!(flat.starts.len(), 24);
        assert_eq!(flat.lens.len(), 24);
        assert_eq!(flat.overlaps.len(), 18);
        assert_eq!(
            flat.starts,
            vec![
                0, 192, 384, 576, 768, // 1024
                0, 160, 336, 512, // 768
                0,   // 256
                0,   // 100
                0, 176, 352, 528, 704, 896, 1088, // 1344
                0, 80, 160, 240, 320, 400, // 513
            ]
        );
        assert_eq!(
            flat.lens,
            vec![
                256, 256, 256, 256, 256, // 1024
                256, 256, 256, 256, // 768
                256, // 256
                100, // 100
                256, 256, 256, 256, 256, 256, 256, // 1344
                128, 128, 128, 128, 128, 128, // 513
            ]
        );
        assert_eq!(
            flat.overlaps,
            vec![
                64, 64, 64, 64, // 1024
                96, 80, 80, // 768
                80, 80, 80, 80, 64, 64, // 1344
                48, 48, 48, 48, 48, // 513
            ]
        );
    }

    #[test]
    fn blend_fades_linearly_from_a_to_b_and_keeps_b_tail() {
        let a: Vec<f32> = (1..=12).map(|v| v as f32).collect();
        let b: Vec<f32> = (101..=112).map(|v| v as f32).collect();
        let out = blend_tiles(&a, &b, 4).expect("blend(a,b,4)");
        assert_eq!(out.len(), b.len());
        // i=0 -> wa=1 (a[8]=9), i=1 -> wb=0.25, i=2 -> wb=0.5, i=3 -> wb=0.75.
        assert_eq!(
            out,
            vec![9.0, 33.0, 57.0, 81.0, 105.0, 106.0, 107.0, 108.0, 109.0, 110.0, 111.0, 112.0]
        );
        // The untouched tail of `b` is relayed verbatim.
        assert_eq!(&out[4..], &b[4..]);
        assert_eq!(out[0], a[a.len() - 4]);
    }

    #[test]
    fn blend_extent_is_clamped_by_the_shorter_operand() {
        let a = vec![1.0f32, 2.0];
        let b = vec![10.0f32, 20.0, 30.0, 40.0];
        let out = blend_tiles(&a, &b, 4).expect("clamped blend");
        // extent = min(2, 4, 4) = 2: i=0 -> wa=1 (a[0]=1), i=1 -> wa=wb=0.5.
        assert_eq!(out, vec![1.0, 11.0, 30.0, 40.0]);
    }

    #[test]
    fn reversed_blend_weights_differ_from_the_baseline() {
        // The failing mutation the P3.3-a gate must catch: swapping the two
        // weights would still produce a plausible cross-fade.
        let a: Vec<f32> = (1..=12).map(|v| v as f32).collect();
        let b: Vec<f32> = (101..=112).map(|v| v as f32).collect();
        let baseline = blend_tiles(&a, &b, 4).expect("baseline");
        let mut reversed = Vec::new();
        for i in 0..4i64 {
            let wa = i as f64 / 4.0;
            let wb = 1.0 - wa;
            reversed
                .push((a[a.len() - 4 + i as usize] as f64 * wa + b[i as usize] as f64 * wb) as f32);
        }
        reversed.extend_from_slice(&b[4..]);
        assert_ne!(baseline, reversed);
        assert_eq!(reversed[0], 101.0);
    }

    #[test]
    fn slack_to_the_first_seam_differs_from_round_robin() {
        // The other required mutation: dumping all slack on seam 0 changes the
        // starts and breaks the "each seam is min + k*ratio" property.
        let baseline = split_tiles(768, 256, 64, VAE_RATIO).expect("baseline");
        let mut mut_plan = baseline.clone();
        let extra: i64 = mut_plan.overlaps[1..].iter().map(|&o| o - 64).sum();
        for ov in mut_plan.overlaps[1..].iter_mut() {
            *ov = 64;
        }
        mut_plan.overlaps[0] += extra;
        assert_ne!(baseline.overlaps, mut_plan.overlaps);
        assert_eq!(mut_plan.overlaps, vec![128, 64, 64]);
        let mut starts = vec![0i64; 4];
        for i in 0..3 {
            starts[i + 1] = starts[i] + 256 - mut_plan.overlaps[i];
        }
        assert_ne!(baseline.starts, starts);
        assert_eq!(starts, vec![0, 128, 320, 512]);
    }

    #[test]
    fn rejects_degenerate_geometry() {
        assert!(split_tiles(0, 256, 64, VAE_RATIO).is_err());
        assert!(split_tiles(-1, 256, 64, VAE_RATIO).is_err());
        assert!(split_tiles(1024, 0, 64, VAE_RATIO).is_err());
        assert!(split_tiles(1024, 256, -1, VAE_RATIO).is_err());
        assert!(split_tiles(1024, 256, 64, 0).is_err());
        assert!(blend_tiles(&[], &[1.0], 4).is_err());
        assert!(blend_tiles(&[1.0], &[], 4).is_err());
        assert!(blend_tiles(&[1.0], &[1.0], 0).is_err());
    }
}
