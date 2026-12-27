//! Hy4f's multimodal RoPE (mRoPE) positions, computed on the host.
//!
//! Every token has three position components `[t, h, w]`. A text token has its sequence index
//! on all three, so its rotation is the 1-D rotation the engine applies today. The pads of an
//! image differ: the pad in merged row `r` and column `c` (the newline column included) has
//! `t = s`, `h = s + r`, `w = s + c`, where `s` is the position after the image's start token.
//! The image then advances the position by `max(rows, cols)` while it occupies `rows * cols`
//! KV slots, so every later token's rope position is its sequence index plus a request-wide
//! `delta <= 0`.
//!
//! Ported from vLLM 5790aa81:
//! - the prompt positions: `vllm/models/hy_v4/nvidia/vl_model.py:247-338`
//!   (`get_mrope_input_positions`), images only: the first release takes no video, and the
//!   checkpoint's `vision_config.cat_extra_token` is 0, so the extra-token branch is absent;
//! - the positions after the prompt: `vllm/model_executor/layers/rotary_embedding/mrope.py:574-586`
//!   (`get_next_input_positions`, sequence index plus delta on all three axes);
//! - the frequency split: the same file's `apply_interleaved_rope`, `:235-245`;
//! - the per-token table row: `vllm/models/hy_v4/nvidia/mrope.py:24-46` (`set_token_rope`), the
//!   same gather SGLang's `MRotaryEmbedding.get_cos_sin_with_position` does
//!   (`srt/layers/rotary_embedding/mrope.py:145-161` at 74c6c8ee).
//!
//! How the positions reach the kernels. Every RoPE consumer of the served path takes the rope
//! position as an array of its own, separate from the KV location array, and reads the F32
//! `[position, cos32 | sin32]` table at `table + position * 64`: the FP8 Q/K preparation
//! (FlashInfer `RopeQuantize`, `native/capacity/fp8_main.cu:56-69`), the indexer K store and the
//! indexer Q quantizer (SGLang templates, `native/capacity/packed_dsa_k.cu:41-46`,
//! `packed_dsa_q.cu:95-100`). A row whose three components are equal therefore needs only its
//! scalar position in that array ([`step_positions`]); a row whose components differ needs a
//! table row of its own, gathered per frequency pair from the same table ([`gather_row`],
//! [`step_table`]). A text request never builds [`MropePositions`]: its rows keep
//! `[position; 3]`, and the bytes staged for them are the bytes staged before this module.

use crate::hy4f_contract::{MAX_POSITIONS, MROPE_SECTION, ROPE_DIM};
use crate::{Error, Result};

/// Token ids of the checkpoint (`config.json:21-24` of Hy4f-FP8 d063b585).
pub const IMAGE_START: u32 = 120_118;
pub const IMAGE_END: u32 = 120_119;
pub const IMAGE_PAD: u32 = 120_120;
/// The video markers (`config.json:455-456`): an image inside a video span is refused, as vLLM
/// refuses it when the request carries no video grid (`vl_model.py:268-283`).
pub const VIDEO_START: u32 = 120_122;
pub const VIDEO_END: u32 = 120_123;
/// `vision_config.spatial_merge_size` (`config.json:488`).
pub const SPATIAL_MERGE: u32 = 2;
/// Frequency pairs of the rotation (`ROPE_DIM / 2`), each with one cos and one sin column.
pub const PAIRS: usize = ROPE_DIM as usize / 2;
/// Columns of one table row: `[cos32 | sin32]`.
pub const COLUMNS: usize = ROPE_DIM as usize;

fn error(message: impl std::fmt::Display) -> Error {
    Error::new(format!("mrope: {message}"))
}

/// The position component (0 = t, 1 = h, 2 = w) frequency pair `pair` rotates by: the
/// interleaved layout `[T H W T H W ... T T]` of `apply_interleaved_rope` (vLLM
/// `rotary_embedding/mrope.py:240-245`): `h` when `pair % 3 == 1` and `pair < 3 * section[1]`,
/// `w` when `pair % 3 == 2` and `pair < 3 * section[2]`, otherwise `t`. For `[12, 10, 10]` that is
/// `t` at pairs 0, 3, ..., 27, 30, 31 (twelve), `h` at 1, 4, ..., 28, `w` at 2, 5, ..., 29.
pub fn axis(pair: usize) -> usize {
    let [_, h, w] = MROPE_SECTION;
    if pair % 3 == 2 && pair < 3 * w as usize {
        2
    } else if pair % 3 == 1 && pair < 3 * h as usize {
        1
    } else {
        0
    }
}

/// One image's merged token grid: `rows * cols` pads between its start and end tokens.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ImageGrid {
    pub rows: u32,
    /// Columns including the newline column.
    pub cols: u32,
}

impl ImageGrid {
    /// From the processor's patch grid `image_grid_thw = [t, h, w]` (`[1, H/16, W/16]`), as vLLM's
    /// `vision_token_grid` derives it (`transformers_utils/processors/hy_v4.py:386-401`): an image
    /// has `t == 1`, `h` and `w` divisible by the merge size 2, `rows = h / 2` and
    /// `cols = w / 2 + 1` (`use_image_newline_token`, true by vLLM's config default,
    /// `transformers_utils/configs/hy_v4.py:201`).
    pub fn from_patch_grid(t: u32, h: u32, w: u32) -> Result<Self> {
        if t == 0 || h == 0 || w == 0 {
            return Err(error("vision grid dimensions must be positive"));
        }
        if t != 1 {
            return Err(error("an image must have exactly one temporal grid entry"));
        }
        if !h.is_multiple_of(SPATIAL_MERGE) || !w.is_multiple_of(SPATIAL_MERGE) {
            return Err(error("vision grid must be divisible by its spatial merge factor"));
        }
        Ok(Self { rows: h / SPATIAL_MERGE, cols: w / SPATIAL_MERGE + 1 })
    }

    fn pads(self) -> u32 {
        self.rows * self.cols
    }

    /// The position advance of the image: `max(rows, cols)` (`vl_model.py:322`).
    fn advance(self) -> u32 {
        self.rows.max(self.cols)
    }
}

/// One image of a prompt: its pads start at sequence index `begin`, and `base` is their `t`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Span {
    begin: u32,
    grid: ImageGrid,
    base: u32,
}

/// The rope positions of one request with images: the prompt's, in closed form (one [`Span`]
/// per image), and the delta for every token after it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MropePositions {
    len: u32,
    spans: Vec<Span>,
    delta: i64,
}

impl MropePositions {
    /// The positions of `tokens` with one grid per image, in prompt order: the port of
    /// `get_mrope_input_positions` (`vl_model.py:247-338`), refusing what it refuses.
    ///
    /// Without images the positions are the sequence indices and the delta is 0
    /// (`vl_model.py:254-255`), whatever marker tokens the prompt contains.
    pub fn prompt(tokens: &[u32], images: &[ImageGrid]) -> Result<Self> {
        let len = u32::try_from(tokens.len()).map_err(|_| error("prompt length overflows u32"))?;
        if len > MAX_POSITIONS {
            return Err(error("prompt exceeds the model context"));
        }
        if tokens.is_empty() || images.is_empty() {
            return Ok(Self { len, spans: Vec::new(), delta: 0 });
        }
        if images.iter().any(|g| g.rows == 0 || g.cols == 0) {
            return Err(error("an image grid has no rows or no columns"));
        }
        let index = |i: usize| i as u32;
        let starts: Vec<u32> =
            tokens.iter().enumerate().filter(|(_, &t)| t == IMAGE_START).map(|(i, _)| index(i)).collect();
        let ends: Vec<u32> =
            tokens.iter().enumerate().filter(|(_, &t)| t == IMAGE_END).map(|(i, _)| index(i)).collect();
        if starts.len() != ends.len() {
            return Err(error("image start and end tokens must be paired"));
        }
        // `start_pos` is the first sequence index not yet positioned, `start_index` the
        // position the next text token gets (vl_model.py:266).
        let (mut start_pos, mut start_index) = (0_u32, 0_u32);
        let mut scan = 0_u32;
        let mut inside_video = false;
        let mut spans = Vec::with_capacity(images.len());
        for (mm_index, &marker) in starts.iter().enumerate() {
            // vl_model.py:271-276: the video markers before this image's start token.
            while scan < marker {
                match tokens[scan as usize] {
                    VIDEO_START => inside_video = true,
                    VIDEO_END => inside_video = false,
                    _ => {}
                }
                scan += 1;
            }
            if inside_video {
                return Err(error("video placeholders do not match the video grids"));
            }
            let grid = *images
                .get(mm_index)
                .ok_or_else(|| error("image placeholders do not match the image grids"))?;
            // vl_model.py:298-304: the text up to and including the start token.
            let pos = marker + 1;
            if start_pos < pos {
                start_index += pos - start_pos;
            }
            let begin = pos;
            let end = begin
                .checked_add(grid.pads())
                .ok_or_else(|| error("image pads overflow the prompt"))?;
            // vl_model.py:309-316: exactly rows * cols pads, then this image's end token.
            if end != ends[mm_index] || tokens[begin as usize..end as usize].iter().any(|&t| t != IMAGE_PAD) {
                return Err(error("image placeholders do not match the image boundaries and grid"));
            }
            spans.push(Span { begin, grid, base: start_index });
            start_index = start_index
                .checked_add(grid.advance())
                .ok_or_else(|| error("image position overflows"))?;
            start_pos = end;
        }
        if spans.len() != images.len() {
            return Err(error("unused image grids after position construction"));
        }
        // vl_model.py:330-338: the text after the last image, then the delta.
        let last = u64::from(start_index) + u64::from(len - start_pos) - 1;
        let image_max = spans
            .iter()
            .map(|s| u64::from(s.base) + u64::from(s.grid.advance()) - 1)
            .max()
            .unwrap_or(0);
        let max = last.max(image_max);
        let delta = i64::try_from(max).map_err(error)? + 1 - i64::from(len);
        Ok(Self { len, spans, delta })
    }

    /// Prompt tokens these positions cover.
    pub fn len(&self) -> u32 {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// `max(position) + 1 - prompt length` (`vl_model.py:338`), 0 without images.
    pub fn delta(&self) -> i64 {
        self.delta
    }

    /// `[t, h, w]` of sequence index `index`: a prompt token's from the port, a later token's
    /// `index + delta` on all three axes (`rotary_embedding/mrope.py:574-586`).
    pub fn at(&self, index: u32) -> Result<[u32; 3]> {
        let position = if index < self.len {
            let mut shift = 0_i64;
            for span in &self.spans {
                let pads = span.grid.pads();
                if index < span.begin {
                    break;
                }
                if index < span.begin + pads {
                    let k = index - span.begin;
                    return Ok([span.base, span.base + k / span.grid.cols, span.base + k % span.grid.cols]);
                }
                shift += i64::from(pads) - i64::from(span.grid.advance());
            }
            i64::from(index) - shift
        } else {
            i64::from(index) + self.delta
        };
        let position = u32::try_from(position)
            .ok()
            .filter(|&p| p < MAX_POSITIONS)
            .ok_or_else(|| error("rope position is outside the model context"))?;
        Ok([position; 3])
    }
}

/// Column `j` of the table row of a token at `position`: column `j` of the full table's row at
/// the position component of pair `j % 32` (`set_token_rope`, vLLM `nvidia/mrope.py:32-44`:
/// `cache[positions].gather(0, sel.repeat(2))`). `base(p)` is the full table's row `p`
/// (`[cos32 | sin32]`). With three equal components the row is `base(p)` bit for bit.
pub fn gather_row<'t>(position: [u32; 3], base: impl Fn(u32) -> Option<&'t [f32]>) -> Result<[f32; COLUMNS]> {
    let rows = position.map(|p| base(p).filter(|row| row.len() == COLUMNS));
    let mut out = [0.0_f32; COLUMNS];
    for (j, value) in out.iter_mut().enumerate() {
        let row = rows[axis(j % PAIRS)].ok_or_else(|| error("rope table row is missing or short"))?;
        *value = row[j];
    }
    Ok(out)
}

/// The rope position array of one step's rows (little-endian `i64`, the kernels' `positions`):
/// each row's scalar position. Refused when a row's components differ, which needs the step's
/// own table ([`step_table`]) instead of the full one.
pub fn step_positions(rows: impl IntoIterator<Item = [u32; 3]>) -> Result<Vec<u8>> {
    let mut bytes = Vec::new();
    for [t, h, w] in rows {
        if t != h || t != w {
            return Err(error(
                "a row with distinct t/h/w positions needs the per-step RoPE table, which this runtime does not stage",
            ));
        }
        bytes.extend_from_slice(&i64::from(t).to_le_bytes());
    }
    Ok(bytes)
}

/// The per-step table and its position array for a step whose rows include an image pad: row
/// `i` of the table is [`gather_row`] of row `i`, and row `i`'s position is `i` (vLLM
/// `nvidia/mrope.py:45-46`: `arange(num_tokens)` into the per-token rows). A row with three equal
/// components gets the full table's row unchanged, so the kernels read the same values for it
/// as from the full table.
pub fn step_table<'t>(
    rows: &[[u32; 3]],
    base: impl Fn(u32) -> Option<&'t [f32]>,
) -> Result<(Vec<u8>, Vec<f32>)> {
    let mut positions = Vec::with_capacity(rows.len() * 8);
    let mut table = Vec::with_capacity(rows.len() * COLUMNS);
    for (i, &row) in rows.iter().enumerate() {
        positions.extend_from_slice(&(i as i64).to_le_bytes());
        table.extend_from_slice(&gather_row(row, &base)?);
    }
    Ok((positions, table))
}

#[cfg(test)]
mod tests {
    use super::*;

    const TEXT: u32 = 1000;

    /// A literal transcription of vLLM's `get_mrope_input_positions`
    /// (`vllm/models/hy_v4/nvidia/vl_model.py:247-338`, 5790aa81) for images, with its torch
    /// operations spelled out: `positions = arange(len).repeat(3, 1)` (`:252`), the text up to and
    /// including each start token (`:298-304`), `positions[0, begin:end] = start_index`,
    /// `positions[1, ...] = arange(rows).repeat_interleave(cols) + start_index`,
    /// `positions[2, ...] = arange(cols).repeat(rows) + start_index` (`:317-321`),
    /// `start_index += max(rows, cols)` (`:322`), `start_pos = pos + count` (`:330`), the tail
    /// (`:332-335`) and `delta = max + 1 - len` (`:338`). Returns `None` where vLLM raises.
    fn vllm_reference(tokens: &[u32], grids: &[(u32, u32)]) -> Option<(Vec<[u32; 3]>, i64)> {
        let n = tokens.len();
        let mut positions: Vec<[i64; 3]> = (0..n as i64).map(|i| [i; 3]).collect();
        if tokens.is_empty() || grids.is_empty() {
            return Some((positions.iter().map(|p| p.map(|v| v as u32)).collect(), 0));
        }
        let starts: Vec<usize> = (0..n).filter(|&i| tokens[i] == IMAGE_START).collect();
        let ends: Vec<usize> = (0..n).filter(|&i| tokens[i] == IMAGE_END).collect();
        if starts.len() != ends.len() {
            return None;
        }
        let (mut start_pos, mut start_index, mut mm_index, mut scan) = (0usize, 0i64, 0usize, 0usize);
        let mut image_index: i64 = -1;
        let mut inside_video = false;
        while mm_index < starts.len() {
            let marker = starts[mm_index];
            while scan < marker {
                if tokens[scan] == VIDEO_START {
                    inside_video = true;
                } else if tokens[scan] == VIDEO_END {
                    inside_video = false;
                }
                scan += 1;
            }
            if inside_video {
                return None;
            }
            image_index += 1;
            if image_index as usize >= grids.len() {
                return None;
            }
            let (rows, cols) = grids[image_index as usize];
            let frames = 1usize;
            if mm_index + frames > starts.len() || mm_index + frames > ends.len() {
                return None;
            }
            let pos = marker + 1;
            if start_pos < pos {
                for (k, i) in (start_pos..pos).enumerate() {
                    positions[i] = [k as i64 + start_index; 3];
                }
                start_index += (pos - start_pos) as i64;
            }
            let count = (rows * cols) as usize;
            let begin = starts[mm_index] + 1;
            let end = begin + count;
            if end != ends[mm_index] || !tokens[begin..end.min(n)].iter().all(|&t| t == IMAGE_PAD) {
                return None;
            }
            let repeat_interleave: Vec<i64> =
                (0..rows as i64).flat_map(|r| std::iter::repeat_n(r, cols as usize)).collect();
            let repeat: Vec<i64> = (0..rows).flat_map(|_| 0..cols as i64).collect();
            for k in 0..count {
                positions[begin + k][0] = start_index;
                positions[begin + k][1] = repeat_interleave[k] + start_index;
                positions[begin + k][2] = repeat[k] + start_index;
            }
            start_index += i64::from(rows.max(cols));
            start_pos = pos + count;
            mm_index += frames;
        }
        if start_pos < n {
            for (k, i) in (start_pos..n).enumerate() {
                positions[i] = [k as i64 + start_index; 3];
            }
        }
        if image_index + 1 != grids.len() as i64 {
            return None;
        }
        let max = positions.iter().flat_map(|p| p.iter().copied()).max().unwrap();
        Some((positions.iter().map(|p| p.map(|v| v as u32)).collect(), max + 1 - n as i64))
    }

    /// Text runs and images (`(rows, cols)` merged grids) to prompt tokens.
    enum Part {
        Text(u32),
        Image(u32, u32),
    }
    fn layout(parts: &[Part]) -> (Vec<u32>, Vec<ImageGrid>) {
        let (mut tokens, mut grids) = (Vec::new(), Vec::new());
        for part in parts {
            match *part {
                Part::Text(n) => tokens.extend((0..n).map(|i| TEXT + i)),
                Part::Image(rows, cols) => {
                    tokens.push(IMAGE_START);
                    tokens.extend(std::iter::repeat_n(IMAGE_PAD, (rows * cols) as usize));
                    tokens.push(IMAGE_END);
                    grids.push(ImageGrid { rows, cols });
                }
            }
        }
        (tokens, grids)
    }
    fn all(m: &MropePositions) -> Vec<[u32; 3]> {
        (0..m.len()).map(|i| m.at(i).unwrap()).collect()
    }
    fn axes(p: &[[u32; 3]]) -> [Vec<u32>; 3] {
        std::array::from_fn(|a| p.iter().map(|r| r[a]).collect())
    }
    fn pairs(grids: &[ImageGrid]) -> Vec<(u32, u32)> {
        grids.iter().map(|g| (g.rows, g.cols)).collect()
    }

    /// Goldens from vLLM 5790aa81's own `get_mrope_input_positions` on CPU (the real method with a
    /// stand-in `self` carrying the checkpoint's token ids and `vision_config`), for synthetic
    /// layouts: text token ids are 1000 + i, images are start + rows*cols pads + end.
    #[test]
    fn positions_equal_vllm_goldens() {
        use Part::{Image, Text};
        type Golden = (&'static [Part], i64, [&'static [u32]; 3]);
        let cases: [Golden; 5] = [
            (&[Text(7)], 0, [&[0, 1, 2, 3, 4, 5, 6], &[0, 1, 2, 3, 4, 5, 6], &[0, 1, 2, 3, 4, 5, 6]]),
            (
                &[Text(3), Image(2, 3), Text(2)],
                -3,
                [
                    &[0, 1, 2, 3, 4, 4, 4, 4, 4, 4, 7, 8, 9],
                    &[0, 1, 2, 3, 4, 4, 4, 5, 5, 5, 7, 8, 9],
                    &[0, 1, 2, 3, 4, 5, 6, 4, 5, 6, 7, 8, 9],
                ],
            ),
            (
                &[Text(1), Image(3, 2), Text(2), Image(1, 4)],
                -3,
                [
                    &[0, 1, 2, 2, 2, 2, 2, 2, 5, 6, 7, 8, 9, 9, 9, 9, 13],
                    &[0, 1, 2, 2, 3, 3, 4, 4, 5, 6, 7, 8, 9, 9, 9, 9, 13],
                    &[0, 1, 2, 3, 2, 3, 2, 3, 5, 6, 7, 8, 9, 10, 11, 12, 13],
                ],
            ),
            (
                &[Image(2, 2), Text(1)],
                -2,
                [&[0, 1, 1, 1, 1, 3, 4], &[0, 1, 1, 2, 2, 3, 4], &[0, 1, 2, 1, 2, 3, 4]],
            ),
            (
                &[Text(2), Image(5, 2), Text(1)],
                -5,
                [
                    &[0, 1, 2, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 8, 9],
                    &[0, 1, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 9],
                    &[0, 1, 2, 3, 4, 3, 4, 3, 4, 3, 4, 3, 4, 8, 9],
                ],
            ),
        ];
        for (parts, delta, want) in cases {
            let (tokens, grids) = layout(parts);
            let m = MropePositions::prompt(&tokens, &grids).unwrap();
            assert_eq!(m.delta(), delta);
            let got = axes(&all(&m));
            for a in 0..3 {
                assert_eq!(got[a], want[a], "axis {a}");
            }
        }
        // 1024x1024 (patch grid 64x64: 32 rows, 33 columns with the newline) after five text
        // tokens and before three: vLLM's delta -1023 and sampled rows.
        let (tokens, grids) = layout(&[Text(5), Image(32, 33), Text(3)]);
        assert_eq!(grids[0], ImageGrid::from_patch_grid(1, 64, 64).unwrap());
        let m = MropePositions::prompt(&tokens, &grids).unwrap();
        assert_eq!(m.delta(), -1023);
        for (i, want) in [(0, [0, 0, 0]), (5, [5, 5, 5]), (6, [6, 6, 6]), (7, [6, 6, 7]), (38, [6, 6, 38]),
            (1061, [6, 37, 38]), (1065, [42, 42, 42])]
        {
            assert_eq!(m.at(i).unwrap(), want, "index {i}");
        }
    }

    /// The closed form equals the transcription of vLLM on many generated layouts (one to three
    /// images, wide, tall and square grids, text runs of zero to five tokens between them).
    #[test]
    fn positions_equal_the_vllm_transcription() {
        let mut seed = 0x9e37_79b9_7f4a_7c15_u64;
        let mut next = |n: u32| {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            (seed % u64::from(n)) as u32
        };
        for _ in 0..500 {
            let mut parts = vec![Part::Text(next(6))];
            for _ in 0..1 + next(3) {
                parts.push(Part::Image(1 + next(9), 1 + next(9)));
                parts.push(Part::Text(next(6)));
            }
            let (tokens, grids) = layout(&parts);
            let m = MropePositions::prompt(&tokens, &grids).unwrap();
            let (want, delta) = vllm_reference(&tokens, &pairs(&grids)).unwrap();
            assert_eq!(all(&m), want);
            assert_eq!(m.delta(), delta);
            // Every position after the prompt is its index plus the delta on all three axes.
            for index in m.len()..m.len() + 4 {
                let p = (i64::from(index) + delta) as u32;
                assert_eq!(m.at(index).unwrap(), [p; 3]);
            }
        }
    }

    /// The largest image of the first release: 2048x2048 (patch grid 128x128), 4,160 pads.
    #[test]
    fn the_largest_image_matches_the_transcription() {
        let grid = ImageGrid::from_patch_grid(1, 128, 128).unwrap();
        assert_eq!(grid, ImageGrid { rows: 64, cols: 65 });
        let (tokens, grids) = layout(&[Part::Text(20), Part::Image(64, 65), Part::Text(30)]);
        let m = MropePositions::prompt(&tokens, &grids).unwrap();
        let (want, delta) = vllm_reference(&tokens, &pairs(&grids)).unwrap();
        assert_eq!((all(&m), m.delta()), (want, delta));
        assert_eq!(delta, -(64 * 65 - 65));
    }

    /// Without images (or without tokens) the positions are the sequence indices on all three
    /// axes and the delta is 0, also for a prompt that contains marker tokens.
    #[test]
    fn text_positions_are_the_sequence_indices() {
        for tokens in [vec![], vec![5, 6, 7], vec![IMAGE_START, IMAGE_PAD, IMAGE_END, 9]] {
            let m = MropePositions::prompt(&tokens, &[]).unwrap();
            assert_eq!(m.delta(), 0);
            for i in 0..tokens.len() as u32 + 3 {
                assert_eq!(m.at(i).unwrap(), [i; 3]);
            }
        }
    }

    /// The decode delta: a token at sequence index `n >= len` is at `n + delta` on all three axes,
    /// `delta = max + 1 - len`; for one image it is `max(rows, cols) - rows * cols`.
    #[test]
    fn the_decode_delta_follows_the_prompt() {
        let (tokens, grids) = layout(&[Part::Text(4), Part::Image(3, 5), Part::Text(2)]);
        let m = MropePositions::prompt(&tokens, &grids).unwrap();
        assert_eq!(m.delta(), 5 - 15);
        let last = m.at(m.len() - 1).unwrap()[0];
        assert_eq!(i64::from(last), i64::from(m.len()) - 1 + m.delta());
        assert_eq!(m.at(m.len()).unwrap(), [last + 1; 3]);
        assert_eq!(m.at(m.len() + 100).unwrap(), [last + 101; 3]);
        // The rope position never exceeds the KV position: delta <= 0.
        assert!(m.delta() <= 0);
        assert!(m.at(MAX_POSITIONS).is_ok());
        assert!(MropePositions::prompt(&[], &[]).unwrap().at(MAX_POSITIONS).is_err());
    }

    /// vLLM's refusals (`vl_model.py:264-265, 280-283, 309-316, 336-337`) are refusals here.
    #[test]
    fn malformed_layouts_are_refused_like_vllm() {
        let (tokens, grids) = layout(&[Part::Text(2), Part::Image(2, 3), Part::Text(1)]);
        let refused = |tokens: &[u32], grids: &[ImageGrid]| {
            assert!(vllm_reference(tokens, &pairs(grids)).is_none());
            assert!(MropePositions::prompt(tokens, grids).is_err());
        };
        // Fewer pads than the grid, more pads, a missing end token, an extra grid, a missing grid.
        let mut short = tokens.clone();
        short.remove(4);
        refused(&short, &grids);
        let mut long = tokens.clone();
        long.insert(4, IMAGE_PAD);
        refused(&long, &grids);
        let unpaired: Vec<u32> = tokens.iter().copied().filter(|&t| t != IMAGE_END).collect();
        refused(&unpaired, &grids);
        refused(&tokens, &[grids[0], grids[0]]);
        let (two, _) = layout(&[Part::Image(2, 3), Part::Image(1, 1)]);
        refused(&two, &grids);
        // A grid of another pad count.
        refused(&tokens, &[ImageGrid { rows: 2, cols: 2 }]);
        // An image inside a video span.
        let mut video = vec![VIDEO_START];
        video.extend(&tokens);
        refused(&video, &grids);
        // Grids that are not images.
        assert!(ImageGrid::from_patch_grid(2, 4, 4).is_err());
        assert!(ImageGrid::from_patch_grid(1, 3, 4).is_err());
        assert!(ImageGrid::from_patch_grid(1, 0, 4).is_err());
    }

    /// The frequency split equals vLLM's `apply_interleaved_rope(arange(3), [12, 10, 10])`, read on
    /// CPU from vLLM 5790aa81.
    #[test]
    fn the_axis_of_each_pair_is_the_interleaved_split() {
        let vllm = [0, 1, 2, 0, 1, 2, 0, 1, 2, 0, 1, 2, 0, 1, 2, 0, 1, 2, 0, 1, 2, 0, 1, 2, 0, 1, 2, 0, 1, 2, 0, 0];
        assert_eq!((0..PAIRS).map(axis).collect::<Vec<_>>(), vllm);
        let count = |a| (0..PAIRS).filter(|&p| axis(p) == a).count() as u32;
        assert_eq!([count(0), count(1), count(2)], MROPE_SECTION);
    }

    /// The gathered rows equal vLLM's `set_token_rope` rows on a synthetic cache
    /// `cache[p][j] = 64 p + j` for the `[Text(3), Image(2, 3), Text(2)]` prompt (read on CPU from
    /// vLLM 5790aa81: rows 3, 4 and 5 shown); text rows are the full table's rows bit for bit.
    #[test]
    fn gathered_rows_equal_vllm_token_rows() {
        let table: Vec<f32> = (0..64 * COLUMNS).map(|v| v as f32).collect();
        let base = |p: u32| table.get(p as usize * COLUMNS..(p as usize + 1) * COLUMNS);
        let (tokens, grids) = layout(&[Part::Text(3), Part::Image(2, 3), Part::Text(2)]);
        let m = MropePositions::prompt(&tokens, &grids).unwrap();
        let rows: Vec<[u32; 3]> = all(&m);
        let (positions, gathered) = step_table(&rows, base).unwrap();
        let row = |i: usize| -> Vec<u32> { gathered[i * COLUMNS..(i + 1) * COLUMNS].iter().map(|&v| v as u32).collect() };
        assert_eq!(row(3), (192..256).collect::<Vec<_>>());
        assert_eq!(row(4), (256..320).collect::<Vec<_>>());
        let vllm_row5: Vec<u32> = (0..COLUMNS as u32)
            .map(|j| if axis(j as usize % PAIRS) == 2 { 320 + j } else { 256 + j })
            .collect();
        assert_eq!(row(5), vllm_row5);
        assert_eq!(&row(5)[..9], &[256, 257, 322, 259, 260, 325, 262, 263, 328]);
        assert_eq!(&row(5)[30..36], &[286, 287, 288, 289, 354, 291]);
        // Every row, against the definition, and the positions are arange.
        for (i, r) in rows.iter().enumerate() {
            for j in 0..COLUMNS {
                assert_eq!(gathered[i * COLUMNS + j], base(r[axis(j % PAIRS)]).unwrap()[j]);
            }
            assert_eq!(i64::from_le_bytes(positions[i * 8..i * 8 + 8].try_into().unwrap()), i as i64);
        }
        // A row with equal components is the full table's row, bit for bit (NaN payloads too).
        let odd: Vec<f32> = (0..2 * COLUMNS as u32).map(|v| f32::from_bits(0x7fc0_0001 + v)).collect();
        let odd_base = |p: u32| odd.get(p as usize * COLUMNS..(p as usize + 1) * COLUMNS);
        let same = gather_row([1, 1, 1], odd_base).unwrap();
        assert!(same.iter().zip(&odd[COLUMNS..]).all(|(a, b)| a.to_bits() == b.to_bits()));
        assert!(gather_row([1, 2, 1], base).is_ok());
        assert!(gather_row([1, 64, 1], base).is_err(), "a missing row is refused");
    }

    /// Scalar rows stage their position as little-endian i64, the bytes the runtimes staged from
    /// the sequence position before mRoPE; a row with distinct components is refused.
    #[test]
    fn scalar_steps_stage_the_sequence_bytes() {
        let positions = [0_u32, 7, 128, 1_048_575];
        let bytes = step_positions(positions.iter().map(|&p| [p; 3])).unwrap();
        let before: Vec<u8> = positions.iter().flat_map(|&p| i64::from(p).to_le_bytes()).collect();
        assert_eq!(bytes, before);
        assert!(step_positions([[3, 3, 3], [4, 4, 5]]).is_err());
        assert!(step_positions([[4, 5, 4]]).is_err());
        assert!(step_positions(std::iter::empty()).unwrap().is_empty());
    }
}
