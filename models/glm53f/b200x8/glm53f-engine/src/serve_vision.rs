//! Multimodal image wire contract, layout validation, and chunked embedding replacement
//! for GLM-5.3-Flash (`Glm5NextVisionModel`).
//!
//! Supports 1..=[`MAX_IMAGES_PER_REQUEST`] images per prompt. Each image occupies
//! `[begin..end)` in the prompt where:
//! - `prompt[begin] == IMAGE_START` (`154830`)
//! - `prompt[begin + 1 .. end - 1]` are `(height / 28) * (width / 28)` copies of
//!   `IMAGE_PAD` (`154854`) (no newline column)
//! - `prompt[end - 1] == IMAGE_END` (`154831`).

use base64::Engine as _;
use serde_json::{json, Value};

use crate::{Error, Result};

/// Maximum images per prompt (supports multi-image benchmarks such as MMMU).
pub const MAX_IMAGES_PER_REQUEST: usize = 8;
/// Spatial patch side (`14`).
pub const PATCH_SIDE: u32 = 14;
/// Spatial merge size (`2`).
pub const MERGE_SIZE: u32 = 2;
/// Aligned canvas stride: `14 * 2 = 28`.
pub const IMAGE_FACTOR: u32 = PATCH_SIDE * MERGE_SIZE;
/// Maximum merged image tokens per image (`max_image_tokens = 8000`).
pub const MAX_IMAGE_TOKENS: u32 = 8000;
/// Maximum raw patches per image (`8000 * 4 = 32000`).
pub const MAX_IMAGE_PATCHES: u32 = MAX_IMAGE_TOKENS * MERGE_SIZE * MERGE_SIZE;
/// `<|begin_of_image|>`
pub const IMAGE_START: u32 = 154830;
/// `<|end_of_image|>`
pub const IMAGE_END: u32 = 154831;
/// `<|image|>`
pub const IMAGE_PAD: u32 = 154854;
/// Text hidden size (`4096`).
pub const VISION_ROW_ELEMS: usize = crate::flash_contract::HIDDEN;
/// Bytes per BF16 vision embedding row (`8192`).
pub const VISION_ROW_BYTES: usize = 2 * VISION_ROW_ELEMS;
/// Maximum IPC line size when carrying base64-encoded RGB image frames. A longer line stops the worker,
/// so it holds the largest request the front end admits: MAX_IMAGES_PER_REQUEST images of
/// MAX_IMAGE_PATCHES patches in base64, and at least 32 MiB for the prompt and the rest.
pub const MAX_FRAME_BYTES: u64 = 256 << 20;
const _: () = assert!(
    (MAX_IMAGES_PER_REQUEST as u64 * MAX_IMAGE_PATCHES as u64 * (PATCH_SIDE * PATCH_SIDE * 3) as u64).div_ceil(3) * 4
        + (32 << 20)
        <= MAX_FRAME_BYTES
);

fn error(message: impl std::fmt::Display) -> Error {
    Error::new(format!("serve-vision: {message}"))
}

/// Validated geometry and prompt token span of one image.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ImageLayout {
    pub height: u32,
    pub width: u32,
    /// Prompt index of `<|begin_of_image|>`.
    pub begin: u32,
    /// One past prompt index of `<|end_of_image|>`.
    pub end: u32,
}

impl ImageLayout {
    pub fn rows(&self) -> u32 {
        self.height / IMAGE_FACTOR
    }
    pub fn cols(&self) -> u32 {
        self.width / IMAGE_FACTOR
    }
    pub fn pads(&self) -> u32 {
        self.rows() * self.cols()
    }
    pub fn pads_begin(&self) -> u32 {
        self.begin + 1
    }
    pub fn pads_end(&self) -> u32 {
        self.pads_begin() + self.pads()
    }
    pub fn patch_grid(&self) -> (u32, u32) {
        (self.height / PATCH_SIDE, self.width / PATCH_SIDE)
    }
    pub fn patches(&self) -> u32 {
        let (gh, gw) = self.patch_grid();
        gh * gw
    }
    pub fn rgb_bytes(&self) -> usize {
        self.height as usize * self.width as usize * 3
    }
}

/// One validated image payload carried from front-end to rank worker.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ImagePayload {
    pub layout: ImageLayout,
    pub hash: String,
    pub rgb: Vec<u8>,
}

/// Validate a single image layout against `prompt`.
pub fn check_image_layout(
    prompt: &[u32],
    height: u32,
    width: u32,
    begin: u32,
    end: u32,
) -> std::result::Result<ImageLayout, String> {
    if height == 0
        || width == 0
        || !height.is_multiple_of(IMAGE_FACTOR)
        || !width.is_multiple_of(IMAGE_FACTOR)
    {
        return Err(format!(
            "image size {width}x{height} is not a positive multiple of {IMAGE_FACTOR} on both sides"
        ));
    }
    let layout = ImageLayout { height, width, begin, end };
    let patches = u64::from(height / PATCH_SIDE) * u64::from(width / PATCH_SIDE);
    if patches > u64::from(MAX_IMAGE_PATCHES) {
        return Err(format!("image of {patches} patches exceeds the limit of {MAX_IMAGE_PATCHES}"));
    }
    let len = prompt.len() as u64;
    if begin >= end || u64::from(end) > len {
        return Err("the image token range does not lie in the prompt".into());
    }
    let pads = u64::from(layout.pads());
    let framed = prompt[begin as usize] == IMAGE_START
        && prompt[end as usize - 1] == IMAGE_END
        && u64::from(end - begin) == pads + 2
        && prompt[begin as usize + 1..end as usize - 1]
            .iter()
            .all(|&t| t == IMAGE_PAD);
    if !framed {
        return Err(format!(
            "the image token range is not the image start token, {pads} pads and the image end token"
        ));
    }
    Ok(layout)
}

/// Validate a sequence of images against `prompt`: ascending disjoint ranges and no stray
/// image tokens outside those ranges.
pub fn check_image_layouts(
    prompt: &[u32],
    specs: &[(u32, u32, u32, u32)],
) -> std::result::Result<Vec<ImageLayout>, String> {
    if specs.len() > MAX_IMAGES_PER_REQUEST {
        return Err(format!("at most {MAX_IMAGES_PER_REQUEST} images per prompt"));
    }
    let mut layouts = Vec::with_capacity(specs.len());
    let mut prev_end = 0u32;
    for &(h, w, begin, end) in specs {
        if begin < prev_end {
            return Err("image token ranges must be ascending and disjoint".into());
        }
        let layout = check_image_layout(prompt, h, w, begin, end)?;
        if prompt[prev_end as usize..begin as usize]
            .iter()
            .any(|&t| t == IMAGE_START || t == IMAGE_END || t == IMAGE_PAD)
        {
            return Err("the prompt has image tokens outside image token ranges".into());
        }
        prev_end = end;
        layouts.push(layout);
    }
    if prompt[prev_end as usize..]
        .iter()
        .any(|&t| t == IMAGE_START || t == IMAGE_END || t == IMAGE_PAD)
    {
        return Err("the prompt has image tokens outside image token ranges".into());
    }
    Ok(layouts)
}

/// Serialize one image into the submit frame JSON object.
pub fn image_frame(layout: &ImageLayout, hash: &str, rgb: &[u8]) -> Value {
    json!({
        "height": layout.height,
        "width": layout.width,
        "begin": layout.begin,
        "end": layout.end,
        "hash": hash,
        "rgb": base64::engine::general_purpose::STANDARD.encode(rgb),
    })
}

/// Serialize all images of a request into a JSON array for the submit frame's `"images"` field.
pub fn image_frames(images: &[ImagePayload]) -> Value {
    Value::Array(
        images
            .iter()
            .map(|img| image_frame(&img.layout, &img.hash, &img.rgb))
            .collect(),
    )
}

/// Parse `"images"` array (or single `"image"` object) from a worker submit frame.
pub fn parse_image_frames(v: &Value, prompt: &[u32]) -> Result<Vec<ImagePayload>> {
    let items: Vec<&Value> = if let Some(arr) = v.as_array() {
        arr.iter().collect()
    } else if v.is_object() {
        vec![v]
    } else {
        return Err(error("submit images must be an array or object"));
    };
    if items.is_empty() || items.len() > MAX_IMAGES_PER_REQUEST {
        return Err(error(format!(
            "submit image count {} outside 1..={MAX_IMAGES_PER_REQUEST}",
            items.len()
        )));
    }
    let mut specs = Vec::with_capacity(items.len());
    let mut hashes = Vec::with_capacity(items.len());
    let mut rgbs = Vec::with_capacity(items.len());
    for item in items {
        let m = item
            .as_object()
            .ok_or_else(|| error("each image frame entry must be an object"))?;
        let u32_field = |k: &str| -> Result<u32> {
            m.get(k)
                .and_then(Value::as_u64)
                .and_then(|x| u32::try_from(x).ok())
                .ok_or_else(|| error(format!("image frame missing u32 `{k}`")))
        };
        let height = u32_field("height")?;
        let width = u32_field("width")?;
        let begin = u32_field("begin")?;
        let end = u32_field("end")?;
        let hash = m
            .get("hash")
            .and_then(Value::as_str)
            .ok_or_else(|| error("image frame missing string `hash`"))?
            .to_owned();
        let rgb_b64 = m
            .get("rgb")
            .and_then(Value::as_str)
            .ok_or_else(|| error("image frame missing base64 `rgb`"))?;
        let rgb = base64::engine::general_purpose::STANDARD
            .decode(rgb_b64)
            .map_err(|e| error(format!("invalid image rgb base64: {e}")))?;
        specs.push((height, width, begin, end));
        hashes.push(hash);
        rgbs.push(rgb);
    }
    let layouts = check_image_layouts(prompt, &specs).map_err(error)?;
    let mut out = Vec::with_capacity(layouts.len());
    for ((layout, hash), rgb) in layouts.into_iter().zip(hashes).zip(rgbs) {
        if rgb.len() != layout.rgb_bytes() {
            return Err(error(format!(
                "image rgb byte length {} != expected {}",
                rgb.len(),
                layout.rgb_bytes()
            )));
        }
        out.push(ImagePayload { layout, hash, rgb });
    }
    Ok(out)
}

/// One contiguous vision embedding replacement span inside a step's `[rows, 4096]` BF16 embedding buffer.
#[derive(Clone, Copy, Debug)]
pub struct VisionEmbedPiece {
    /// First local step row to overwrite.
    pub dst_row: usize,
    /// First vision row inside the encoded image's `[pads, 4096]` BF16 buffer.
    pub src_row: usize,
    /// Number of contiguous rows to copy.
    pub rows: usize,
    /// Device pointer of the encoded `[pads, 4096]` BF16 buffer (alive for the whole step).
    pub src_ptr: *const std::ffi::c_void,
}

/// Compute contiguous embedding replacement pieces for one sequence's chunk `[seq_pos_start..seq_pos_start + seq_len)`
/// placed at local step rows `[step_row_start..step_row_start + seq_len)`.
pub fn collect_embed_pieces(
    step_row_start: usize,
    seq_pos_start: u32,
    seq_len: usize,
    encoded: &[(ImageLayout, *const std::ffi::c_void)],
    out: &mut Vec<VisionEmbedPiece>,
) {
    let chunk_end = seq_pos_start.saturating_add(seq_len as u32);
    for &(layout, ptr) in encoded {
        let p_beg = layout.pads_begin();
        let p_end = layout.pads_end();
        let ov_beg = seq_pos_start.max(p_beg);
        let ov_end = chunk_end.min(p_end);
        if ov_beg < ov_end {
            out.push(VisionEmbedPiece {
                dst_row: step_row_start + (ov_beg - seq_pos_start) as usize,
                src_row: (ov_beg - p_beg) as usize,
                rows: (ov_end - ov_beg) as usize,
                src_ptr: ptr,
            });
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn check_layouts_and_embed_pieces_across_chunks() {
        // Two images: 56x56 (4 pads) and 28x56 (2 pads).
        let mut prompt = vec![1, IMAGE_START];
        prompt.extend(std::iter::repeat_n(IMAGE_PAD, 4));
        prompt.push(IMAGE_END);
        prompt.push(2);
        prompt.push(IMAGE_START);
        prompt.extend(std::iter::repeat_n(IMAGE_PAD, 2));
        prompt.push(IMAGE_END);
        prompt.push(3);

        let layouts = check_image_layouts(&prompt, &[(56, 56, 1, 7), (28, 56, 8, 12)]).unwrap();
        assert_eq!(layouts[0].pads(), 4);
        assert_eq!(layouts[1].pads(), 2);

        let fake = [
            (layouts[0], 0x1000usize as *const std::ffi::c_void),
            (layouts[1], 0x2000usize as *const std::ffi::c_void),
        ];
        // Chunk [0..5): overlaps image 0 pads [2..6) at [2..5) -> 3 rows.
        let mut pieces = Vec::new();
        collect_embed_pieces(10, 0, 5, &fake, &mut pieces);
        assert_eq!(pieces.len(), 1);
        assert_eq!((pieces[0].dst_row, pieces[0].src_row, pieces[0].rows), (12, 0, 3));

        // Chunk [5..13): overlaps image 0 pad [5..6) (1 row) and image 1 pads [9..11) (2 rows).
        pieces.clear();
        collect_embed_pieces(0, 5, 8, &fake, &mut pieces);
        assert_eq!(pieces.len(), 2);
        assert_eq!((pieces[0].dst_row, pieces[0].src_row, pieces[0].rows), (0, 3, 1));
        assert_eq!((pieces[1].dst_row, pieces[1].src_row, pieces[1].rows), (4, 0, 2));
    }
}
