//! R3 G2a: the Qwen3-VL multimodal RoPE position ids, host side, as SGLang 0.5.23 computes them before the
//! text encoder runs (`MiniMaxH3Qwen3VLEncoder.encode_ids` -> `Qwen3VLForConditionalGeneration.get_rope_index`,
//! runtime/models/encoders/qwen3vl.py:721-860; one sequence, attention mask all ones).
//!   - text runs get `arange(len) + st` on all three axes;
//!   - an image / video block of grid (t, h, w) gets (t_index, h_index, w_index) over the merged grid
//!     (h / merge, w / merge), offset by the preceding text length + st;
//!   - st for the next run = max of everything so far + 1;
//!   - videos are split into t blocks of grid (1, h, w) first (timestamps separate the frames).
//! Blocks are matched in token order: at each step the earlier of the next image token and the next video token
//! (from the current position) picks which grid list is consumed, as the Python does with `list.index`.
//! English-only code.

/// Qwen3-VL token ids and the vision merge size (text_encoder/config.json).
#[derive(Clone, Copy, Debug)]
pub struct MropeConfig {
    pub image_token: i64,
    pub video_token: i64,
    pub vision_start_token: i64,
    pub spatial_merge: i64,
}

/// MiniMax-H3's text encoder (FL2VA/text_encoder/config.json).
pub const H3_MROPE: MropeConfig = MropeConfig {
    image_token: 151655,
    video_token: 151656,
    vision_start_token: 151652,
    spatial_merge: 2,
};

/// Position ids `[3][len]` (t, h, w) for `ids`, or `None` when neither grid list is given (the caller then uses
/// the plain 1-D positions, as SGLang passes no position_ids). Errors mirror the Python failing on bad input
/// (a grid list too short, a block running past the ids).
pub fn rope_index(
    cfg: &MropeConfig,
    ids: &[i64],
    image_grid: Option<&[[i64; 3]]>,
    video_grid: Option<&[[i64; 3]]>,
) -> Result<Option<[Vec<i64>; 3]>, String> {
    if image_grid.is_none() && video_grid.is_none() {
        return Ok(None);
    }
    let images: Vec<[i64; 3]> = image_grid.map(|g| g.to_vec()).unwrap_or_default();
    let mut videos: Vec<[i64; 3]> = Vec::new();
    for g in video_grid.unwrap_or(&[]) {
        for _ in 0..g[0].max(0) {
            videos.push([1, g[1], g[2]]);
        }
    }
    let n = ids.len();
    // vision_start positions; the token after each one says image or video
    let mut image_nums = 0usize;
    let mut video_nums = 0usize;
    for i in 0..n {
        if ids[i] == cfg.vision_start_token {
            // Python indexes input_ids[vision_start_indices + 1]; a trailing start token raises IndexError
            let next = *ids.get(i + 1).ok_or("vision_start at the last position")?;
            if next == cfg.image_token {
                image_nums += 1;
            } else if next == cfg.video_token {
                video_nums += 1;
            }
        }
    }
    let has_image = ids.contains(&cfg.image_token);
    let has_video = ids.contains(&cfg.video_token);
    let find = |tok: i64, from: usize| -> Result<usize, String> {
        ids.iter().skip(from).position(|&x| x == tok).map(|p| p + from)
            .ok_or_else(|| format!("token {tok} not found from {from}"))
    };
    let mut pos: [Vec<i64>; 3] = [Vec::with_capacity(n), Vec::with_capacity(n), Vec::with_capacity(n)];
    let mut max_so_far: Option<i64> = None;
    let mut st = 0usize;
    let (mut remain_images, mut remain_videos) = (image_nums, video_nums);
    let (mut ii, mut vi) = (0usize, 0usize);
    for _ in 0..(image_nums + video_nums) {
        let ed_image = if has_image && remain_images > 0 { find(cfg.image_token, st)? } else { n + 1 };
        let ed_video = if has_video && remain_videos > 0 { find(cfg.video_token, st)? } else { n + 1 };
        let (g, ed) = if ed_image < ed_video {
            let g = *images.get(ii).ok_or("image_grid_thw too short")?;
            ii += 1;
            remain_images -= 1;
            (g, ed_image)
        } else {
            let g = *videos.get(vi).ok_or("video_grid_thw too short")?;
            vi += 1;
            remain_videos -= 1;
            (g, ed_video)
        };
        let (gt, gh, gw) = (g[0], g[1].div_euclid(cfg.spatial_merge), g[2].div_euclid(cfg.spatial_merge));
        let text_len = ed as i64 - st as i64;
        let st_idx = max_so_far.map(|m| m + 1).unwrap_or(0);
        for j in 0..text_len.max(0) {
            for a in 0..3 {
                pos[a].push(j + st_idx);
            }
        }
        if text_len > 0 {
            max_so_far = Some(st_idx + text_len - 1);
        }
        let base = text_len + st_idx;
        let mut m = max_so_far;
        for t in 0..gt {
            for h in 0..gh {
                for w in 0..gw {
                    pos[0].push(t + base);
                    pos[1].push(h + base);
                    pos[2].push(w + base);
                    let mx = (t + base).max(h + base).max(w + base);
                    m = Some(m.map_or(mx, |v| v.max(mx)));
                }
            }
        }
        max_so_far = m;
        st = ed + (gt * gh * gw) as usize;
    }
    if st < n {
        let st_idx = max_so_far.map(|m| m + 1).unwrap_or(0);
        for j in 0..(n - st) as i64 {
            for a in 0..3 {
                pos[a].push(j + st_idx);
            }
        }
    }
    if pos[0].len() != n {
        // torch.cat(...).reshape(3, -1) assigned into position_ids[..., mask] fails on a length mismatch
        return Err(format!("position count {} != sequence length {n}", pos[0].len()));
    }
    Ok(Some(pos))
}

/// Qwen3-VL text rotary: mrope_section [24, 20, 20], interleaved (text_encoder/config.json rope_scaling).
pub const MROPE_SECTION: [usize; 3] = [24, 20, 20];
/// Half the rotary dimension (head_dim 128): the cos / sin lanes per token.
pub const ROPE_HALF: usize = 64;

/// The axis (0 = t, 1 = h, 2 = w) whose position feeds rotary lane `j` (0..64), as SGLang's
/// `apply_interleaved_rope` picks it (srt/layers/rotary_embedding/mrope.py): start from t, then lanes
/// 1, 4, .. < 3 * section[1] take h and lanes 2, 5, .. < 3 * section[2] take w.
pub fn lane_axis(j: usize) -> usize {
    if j % 3 == 1 && j < 3 * MROPE_SECTION[1] {
        1
    } else if j % 3 == 2 && j < 3 * MROPE_SECTION[2] {
        2
    } else {
        0
    }
}

/// Per-token cos / sin rows for 3-D positions, gathered from a 1-D table: `table` is `[n, 128]` f32 (row r =
/// cat(cos(r * inv_freq), sin(r * inv_freq)), the device `aten::mrope_table` output copied to the host), the
/// result `[L, 128]` with row i lane j = table[pos[axis(j)][i]][j] and lane 64 + j likewise, which is
/// `cos_sin_cache[positions]` followed by `apply_interleaved_rope` on cos and on sin (forward_native). Values
/// are copied, never recomputed, so the rows are the device table's bits.
pub fn gather_rows(table: &[f32], pos: &[Vec<i64>; 3]) -> Result<Vec<f32>, String> {
    let w = 2 * ROPE_HALF;
    if table.len() % w != 0 {
        return Err(format!("mrope table length {} is not a multiple of {w}", table.len()));
    }
    let n = table.len() / w;
    let len = pos[0].len();
    if pos[1].len() != len || pos[2].len() != len {
        return Err("mrope positions: axes of different lengths".into());
    }
    let mut out = vec![0f32; len * w];
    for i in 0..len {
        for j in 0..ROPE_HALF {
            let p = pos[lane_axis(j)][i];
            if p < 0 || p as usize >= n {
                return Err(format!("mrope position {p} outside the table (0..{n})"));
            }
            let src = p as usize * w;
            out[i * w + j] = table[src + j];
            out[i * w + ROPE_HALF + j] = table[src + ROPE_HALF + j];
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn text_only_with_grids_is_arange() {
        let ids = vec![1, 2, 3, 4];
        let p = rope_index(&H3_MROPE, &ids, Some(&[]), None).unwrap().unwrap();
        for a in 0..3 {
            assert_eq!(p[a], vec![0, 1, 2, 3]);
        }
        assert!(rope_index(&H3_MROPE, &ids, None, None).unwrap().is_none());
    }

    #[test]
    fn lanes_follow_the_interleave() {
        let h: Vec<usize> = (0..ROPE_HALF).filter(|&j| lane_axis(j) == 1).collect();
        let w: Vec<usize> = (0..ROPE_HALF).filter(|&j| lane_axis(j) == 2).collect();
        assert_eq!(h, (0..20).map(|k| 1 + 3 * k).collect::<Vec<_>>());
        assert_eq!(w, (0..20).map(|k| 2 + 3 * k).collect::<Vec<_>>());
        assert_eq!((0..ROPE_HALF).filter(|&j| lane_axis(j) == 0).count(), 24);
    }

    #[test]
    fn gather_equal_positions_is_the_table_row() {
        let table: Vec<f32> = (0..5 * 128).map(|v| v as f32 * 0.5).collect();
        let p = vec![0i64, 3, 4];
        let rows = gather_rows(&table, &[p.clone(), p.clone(), p]).unwrap();
        assert_eq!(&rows[128..256], &table[3 * 128..4 * 128]);
        assert!(gather_rows(&table, &[vec![5], vec![0], vec![0]]).is_err());
    }

    #[test]
    fn one_image_block() {
        let c = H3_MROPE;
        // "a", <vs>, 4 image pads (grid 1 x 4 x 4 -> merged 2 x 2), <ve>, "b"
        let mut ids = vec![7, c.vision_start_token];
        ids.extend([c.image_token; 4]);
        ids.extend([151653, 9]);
        let p = rope_index(&c, &ids, Some(&[[1, 4, 4]]), None).unwrap().unwrap();
        assert_eq!(p[0], vec![0, 1, 2, 2, 2, 2, 4, 5]);
        assert_eq!(p[1], vec![0, 1, 2, 2, 3, 3, 4, 5]);
        assert_eq!(p[2], vec![0, 1, 2, 3, 2, 3, 4, 5]);
    }
}
