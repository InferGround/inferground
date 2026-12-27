// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
//
// Copied from vLLM, rust/src/chat/src/multimodal/models/hy_v4_vl/processor.rs at commit
// 5790aa815a18388ddc57dac2d579f956eb86976e (https://github.com/vllm-project/vllm), Apache-2.0.
// Record: scripts/hy4f/COPIED-FROM.json (kind "derived", upstream vllm).
//
// What changed against the upstream file (the image lane only; every kept body is the
// upstream one unless named here):
// - left out: the video processor (`HyV4VLVideoProcessor`, `adaptive_resize`, the frame
//   timestamps), the video-only knobs of `HyV4VisionParams`, and the `VisionPreProcessor`
//   trait impls of llm-multimodal (this crate drives the steps itself, `crate::preprocess`);
// - `TransformError` is this module's own one-variant error (upstream: llm-multimodal's);
// - `apply_preprocessor_config` reads [`ImageProcessorConfig`], the fields of the
//   checkpoint's `processor_config.json` `image_processor` section the upstream function
//   reads through llm-multimodal's `PreProcessorConfig` (same precedence: the flat
//   `min_pixels` / `max_pixels` over `size.shortest_edge` / `size.longest_edge`);
// - `append_patchified` takes the image as `(width, height, bytes)` and is generic over the
//   table's element type, so the worker writes BF16 bits through the same loop;
// - the upstream tests of these functions are kept (the video ones left out), adapted to
//   the signatures above.

//! HY4F-VL image preprocessing knobs and steps, ported from vLLM's Rust frontend (which in
//! turn mirrors `transformers_utils/processors/hy_v4.py`): `smart_resize` to a
//! `patch_size * merge_size` multiple within the pixel budget, the patch layout
//! (`patchify`: row-major `(h, w)` patches, channel-first inside a patch) and the token
//! count of one image grid.

use crate::pixel_norm::PixelNorm;

const DEFAULT_PATCH_SIZE: usize = 16;
const DEFAULT_MERGE_SIZE: usize = 2;
const DEFAULT_TEMPORAL_PATCH_SIZE: usize = 1;
const DEFAULT_SPATIAL_PATCH_SIZE: usize = 1;
/// Reference image processor `size = {"shortest_edge": 512 * 512, ...}`.
const DEFAULT_IMAGE_MIN_PIXELS: usize = 512 * 512;
/// Reference image processor `size = {..., "longest_edge": 2048 * 2048}`.
const DEFAULT_IMAGE_MAX_PIXELS: usize = 2048 * 2048;

/// OpenAI CLIP mean (llm-multimodal `PreProcessorConfig::CLIP_MEAN`), the reference
/// image processor's class default.
pub(crate) const CLIP_MEAN: [f64; 3] = [0.48145466, 0.4578275, 0.40821073];
/// OpenAI CLIP std (llm-multimodal `PreProcessorConfig::CLIP_STD`).
pub(crate) const CLIP_STD: [f64; 3] = [0.26862954, 0.26130258, 0.27577711];

/// Why a step refused its input (upstream: llm-multimodal's `TransformError`, of which only
/// the shape variant is used here).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TransformError {
    ShapeError(String),
}

impl std::fmt::Display for TransformError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::ShapeError(message) => f.write_str(message),
        }
    }
}

/// The `image_processor` fields of `processor_config.json` that
/// [`HyV4VisionParams::apply_preprocessor_config`] reads (absent: `None`).
#[derive(Debug, Clone, Default, PartialEq)]
pub struct ImageProcessorConfig {
    pub patch_size: Option<usize>,
    pub merge_size: Option<usize>,
    pub temporal_patch_size: Option<usize>,
    pub spatial_patch_size: Option<usize>,
    pub min_pixels: Option<usize>,
    pub max_pixels: Option<usize>,
    pub size_shortest_edge: Option<usize>,
    pub size_longest_edge: Option<usize>,
    pub image_mean: Option<[f64; 3]>,
    pub image_std: Option<[f64; 3]>,
    pub rescale_factor: Option<f64>,
}

/// Vision preprocessing knobs, resolved from the checkpoint's preprocessor config at
/// construction (the image lane's fields of the upstream struct).
///
/// `use_image_newline_token` (+1 learned newline column) and `cat_extra_token` belong to
/// the model's `vision_config` in the reference (`vision_token_grid`); the reference
/// defaults apply when `vision_config` is absent.
#[derive(Debug, Clone, PartialEq)]
pub struct HyV4VisionParams {
    pub patch_size: usize,
    pub merge_size: usize,
    pub temporal_patch_size: usize,
    pub spatial_patch_size: usize,
    pub min_pixels: usize,
    pub max_pixels: usize,
    pub use_image_newline_token: bool,
    pub cat_extra_token: usize,
    pub image_mean: [f64; 3],
    pub image_std: [f64; 3],
    pub rescale_factor: f64,
}

impl HyV4VisionParams {
    /// Defaults of the reference `HYV4VLImageProcessor`.
    pub fn image() -> Self {
        Self {
            patch_size: DEFAULT_PATCH_SIZE,
            merge_size: DEFAULT_MERGE_SIZE,
            temporal_patch_size: DEFAULT_TEMPORAL_PATCH_SIZE,
            spatial_patch_size: DEFAULT_SPATIAL_PATCH_SIZE,
            min_pixels: DEFAULT_IMAGE_MIN_PIXELS,
            max_pixels: DEFAULT_IMAGE_MAX_PIXELS,
            use_image_newline_token: true,
            cat_extra_token: 0,
            image_mean: CLIP_MEAN,
            image_std: CLIP_STD,
            rescale_factor: 1.0 / 255.0,
        }
    }

    pub fn apply_preprocessor_config(&self, config: &ImageProcessorConfig) -> Self {
        let mut params = self.clone();
        if let Some(value) = config.patch_size {
            params.patch_size = value;
        }
        if let Some(value) = config.merge_size {
            params.merge_size = value;
        }
        if let Some(value) = config.temporal_patch_size {
            params.temporal_patch_size = value;
        }
        if let Some(value) = config.spatial_patch_size {
            params.spatial_patch_size = value;
        }
        // The reference reads the pixel budgets from its `size` dict
        // (`shortest_edge`/`longest_edge`); the flat `min_pixels`/`max_pixels`
        // kwargs override them (`_standardize_kwargs`).
        if let Some(value) = config.min_pixels.or(config.size_shortest_edge) {
            params.min_pixels = value;
        }
        if let Some(value) = config.max_pixels.or(config.size_longest_edge) {
            params.max_pixels = value;
        }
        if let Some(value) = config.image_mean {
            params.image_mean = value;
        }
        if let Some(value) = config.image_std {
            params.image_std = value;
        }
        if let Some(value) = config.rescale_factor {
            params.rescale_factor = value;
        }
        params
    }
}

/// The per-channel map from a pixel byte to its normalized f32, with rescale
/// and normalize fused by scaling the mean and std into byte units — the
/// arithmetic of llm-multimodal's `pixel_norm` (`pub(super)` there, so
/// rebuilt here from the same public pieces) and of the reference processors'
/// `rescale_and_normalize`, so a byte maps to the same `f32` everywhere.
pub fn pixel_norm(params: &HyV4VisionParams) -> PixelNorm {
    let into_bytes = (1.0 / params.rescale_factor) as f32;
    PixelNorm {
        scale: 1.0,
        offset: std::array::from_fn(|channel| params.image_mean[channel] as f32 * into_bytes),
        divisor: std::array::from_fn(|channel| params.image_std[channel] as f32 * into_bytes),
        channel_block: params.patch_size * params.patch_size,
    }
}

/// Mirrors `smart_resize` in `transformers_utils/processors/hy_v4.py`: round
/// both dimensions to a `factor` multiple (Python `round`, half to even),
/// then clamp the area into the `min_pixels`..`max_pixels` budget, rejecting
/// an aspect ratio over 200 and a result that still overflows `max_pixels`.
/// Returns `(height, width)`, the reference's order.
pub fn smart_resize(
    height: u32,
    width: u32,
    factor: usize,
    min_pixels: usize,
    max_pixels: usize,
) -> Result<(u32, u32), TransformError> {
    if height == 0 || width == 0 || factor == 0 || min_pixels == 0 || max_pixels < min_pixels {
        return Err(TransformError::ShapeError(
            "image dimensions and pixel limits must be positive and ordered".to_string(),
        ));
    }
    if height.max(width) as f64 / height.min(width) as f64 > 200.0 {
        return Err(TransformError::ShapeError(format!(
            "image aspect ratio must not exceed 200, got {width}x{height}"
        )));
    }
    let factor = factor as u64;
    let mut h = crate::torch_resample::round_half_to_even(height as f64 / factor as f64) as u64 * factor;
    let mut w = crate::torch_resample::round_half_to_even(width as f64 / factor as f64) as u64 * factor;
    if h * w > max_pixels as u64 {
        let scale = (height as f64 * width as f64 / max_pixels as f64).sqrt();
        h = ((height as f64 / scale / factor as f64).floor() as u64 * factor).max(factor);
        w = ((width as f64 / scale / factor as f64).floor() as u64 * factor).max(factor);
    } else if h * w < min_pixels as u64 {
        let scale = (min_pixels as f64 / (height as f64 * width as f64)).sqrt();
        h = (height as f64 * scale / factor as f64).ceil() as u64 * factor;
        w = (width as f64 * scale / factor as f64).ceil() as u64 * factor;
    }
    h = h.max(factor);
    w = w.max(factor);
    if h * w > max_pixels as u64 {
        return Err(TransformError::ShapeError(
            "image aspect ratio and patch rounding exceed max_pixels".to_string(),
        ));
    }
    Ok((h as u32, w as u32))
}

/// Mirrors `patchify` in `transformers_utils/processors/hy_v4.py`: patches in
/// row-major (h, w) order, channel-first within each `patch_size` square —
/// row `ph * (w/p) + pw` holds `frame[c][ph*p + y][pw*p + x]` at
/// `c*p*p + y*p + x`. Bytes map to normalized values through `table` (see the
/// module docs: the frontend normalizes, the engine's norm is an identity).
pub fn append_patchified<T: Copy>(
    (w, h, raw): (usize, usize, &[u8]),
    patch_size: usize,
    table: &[[T; 256]; 3],
    out: &mut Vec<T>,
) {
    debug_assert!(
        h % patch_size == 0 && w % patch_size == 0,
        "hy_v4_vl patchify requires {patch_size}-aligned dimensions, got {w}x{h}"
    );
    out.reserve((h / patch_size) * (w / patch_size) * 3 * patch_size * patch_size);
    for py in 0..h / patch_size {
        for px in 0..w / patch_size {
            for (c, table) in table.iter().enumerate() {
                for y in 0..patch_size {
                    let row = (py * patch_size + y) * w + px * patch_size;
                    for x in 0..patch_size {
                        out.push(table[raw[(row + x) * 3 + c] as usize]);
                    }
                }
            }
        }
    }
}

/// Mirrors `vision_token_grid` + `vision_token_count` in
/// `transformers_utils/processors/hy_v4.py`: `frames = ceil(t /
/// temporal_patch_size)` for video (1 for an image), `rows = grid_h / merge`,
/// `cols = grid_w / merge + use_image_newline_token`, and
/// `frames * (rows * cols + 2 * bool(cat_extra_token))` tokens — the
/// structural start/end and timestamp tokens are not counted. Video merges
/// `spatial_merge_size * spatial_patch_size`.
pub fn vision_token_count(
    params: &HyV4VisionParams,
    t: usize,
    grid_h: usize,
    grid_w: usize,
    is_video: bool,
) -> Result<usize, TransformError> {
    if t == 0 || grid_h == 0 || grid_w == 0 {
        return Err(TransformError::ShapeError(
            "vision grid dimensions must be positive".to_string(),
        ));
    }
    let mut merge = params.merge_size;
    let frames = if is_video {
        merge *= params.spatial_patch_size;
        if t == 1 && params.spatial_patch_size != 1 {
            return Err(TransformError::ShapeError(
                "single-frame spatial video compression is unsupported".to_string(),
            ));
        }
        t.div_ceil(params.temporal_patch_size)
    } else {
        1
    };
    if !grid_h.is_multiple_of(merge) || !grid_w.is_multiple_of(merge) {
        return Err(TransformError::ShapeError(format!(
            "vision grid {grid_h}x{grid_w} must be divisible by its spatial merge factor {merge}"
        )));
    }
    let rows = grid_h / merge;
    let cols = grid_w / merge + usize::from(params.use_image_newline_token);
    // The reference adds `2 * int(bool(cat_extra_token))`: two structural
    // tokens whenever the extra token is configured, regardless of its count.
    Ok(frames * (rows * cols + 2 * usize::from(params.cat_extra_token > 0)))
}

/// Upstream `HyV4VLImageProcessor::calculate_num_tokens`: the feature-token count of a
/// `width` x `height` source.
pub fn calculate_num_tokens(params: &HyV4VisionParams, width: u32, height: u32) -> Result<usize, TransformError> {
    let factor = params.patch_size * params.merge_size;
    let (h, w) = smart_resize(height, width, factor, params.min_pixels, params.max_pixels)?;
    vision_token_count(
        params,
        1,
        h as usize / params.patch_size,
        w as usize / params.patch_size,
        false,
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn smart_resize_rounds_to_factor_and_keeps_in_budget_sizes() {
        // Already a 32-multiple inside the budget: unchanged.
        assert_eq!(
            smart_resize(512, 512, 32, 512 * 512, 2048 * 2048).unwrap(),
            (512, 512)
        );
        // round(31.25) = 31, round(15.625) = 16.
        assert_eq!(
            smart_resize(1000, 500, 32, 512 * 512, 2048 * 2048).unwrap(),
            (992, 512)
        );
        // Python round() is half-to-even: round(2.5) = 2, round(1.5) = 2.
        assert_eq!(
            smart_resize(80, 48, 32, 4096, 2048 * 2048).unwrap(),
            (64, 64)
        );
    }

    #[test]
    fn smart_resize_clamps_to_min_and_max_pixel_budgets() {
        // 80x48 rounds to 64x64 (4096 px), below min_pixels: scaled up by
        // sqrt(262144/3840) and ceiled to 32-multiples.
        assert_eq!(
            smart_resize(80, 48, 32, 512 * 512, 2048 * 2048).unwrap(),
            (672, 416)
        );
        // 4096x2048 exceeds max_pixels: scaled down by sqrt(2) and floored to
        // 32-multiples.
        assert_eq!(
            smart_resize(4096, 2048, 32, 512 * 512, 2048 * 2048).unwrap(),
            (2880, 1440)
        );
        // Aspect 200 exactly is accepted; the 1px side rounds to 0 and the
        // min-pixels upscale rebuilds both sides.
        assert_eq!(
            smart_resize(200, 1, 32, 512 * 512, 2048 * 2048).unwrap(),
            (7264, 64)
        );
    }

    #[test]
    fn smart_resize_rejects_extreme_aspect_and_bad_inputs() {
        assert!(smart_resize(1, 201, 32, 512 * 512, 2048 * 2048).is_err());
        assert!(smart_resize(201, 1, 32, 512 * 512, 2048 * 2048).is_err());
        assert!(smart_resize(0, 512, 32, 512 * 512, 2048 * 2048).is_err());
        assert!(smart_resize(512, 512, 32, 2048 * 2048, 512 * 512).is_err());
    }

    #[test]
    fn calculate_num_tokens_matches_the_documented_formula() {
        let params = HyV4VisionParams::image();
        // 512x512 -> rows 512/32 = 16, cols 512/32 + 1 = 17 -> 272.
        assert_eq!(calculate_num_tokens(&params, 512, 512).unwrap(), 272);
        // smart_resize(500, 1000) -> (512, 992): 16 * (31 + 1) = 512.
        assert_eq!(calculate_num_tokens(&params, 1000, 500).unwrap(), 512);
        // smart_resize(2048, 4096) -> (1440, 2880): 45 * (90 + 1) = 4095.
        assert_eq!(calculate_num_tokens(&params, 4096, 2048).unwrap(), 4095);
        // Extreme aspect is refused, not silently clamped to a count.
        assert!(calculate_num_tokens(&params, 201, 1).is_err());
    }

    #[test]
    fn calculate_num_tokens_honors_newline_and_cat_extra_knobs() {
        let params = HyV4VisionParams {
            use_image_newline_token: false,
            ..HyV4VisionParams::image()
        };
        assert_eq!(calculate_num_tokens(&params, 512, 512).unwrap(), 256);

        // The reference adds 2 * bool(cat_extra_token) structural tokens.
        let params = HyV4VisionParams {
            cat_extra_token: 1,
            ..HyV4VisionParams::image()
        };
        assert_eq!(calculate_num_tokens(&params, 512, 512).unwrap(), 274);
    }

    /// The normalized value a patch byte carries: the processor's fused
    /// rescale (1/255) + CLIP normalize in byte units.
    fn normalized(byte: u8, channel: usize) -> f32 {
        let mean = CLIP_MEAN[channel] as f32;
        let std = CLIP_STD[channel] as f32;
        (f32::from(byte) - mean * 255.0) / (std * 255.0)
    }

    #[test]
    fn preprocess_normalizes_with_the_configured_mean_and_std() {
        let config = ImageProcessorConfig {
            image_mean: Some([0.5, 0.5, 0.5]),
            image_std: Some([0.25, 0.25, 0.25]),
            ..Default::default()
        };
        let params = HyV4VisionParams::image().apply_preprocessor_config(&config);
        let table = pixel_norm(&params).table_f32();
        let solid: Vec<u8> = [120u8, 30, 200].repeat(32 * 32);
        let mut flat = Vec::new();
        append_patchified((32, 32, &solid), params.patch_size, &table, &mut flat);
        // Fused in byte units: (120 - 0.5 * 255) / (0.25 * 255).
        let expected = (120.0_f32 - 0.5 * 255.0) / (0.25 * 255.0);
        let row = &flat[..768];
        assert!(row[..256].iter().all(|&v| v == expected));
        assert!(row[256..512].iter().all(|&v| v == (30.0_f32 - 0.5 * 255.0) / (0.25 * 255.0)));
    }

    #[test]
    fn preprocess_image_lays_patches_out_row_major_channel_first() {
        // One white pixel at (x=17, y=33) on black: patch (py=2, px=1) of the
        // 32x32 grid, local (y=1, x=1).
        let mut img = vec![0u8; 512 * 512 * 3];
        let at = (33 * 512 + 17) * 3;
        img[at..at + 3].copy_from_slice(&[255, 255, 255]);
        let params = HyV4VisionParams::image();
        let table = pixel_norm(&params).table_f32();
        let mut flat = Vec::new();
        append_patchified((512, 512, &img), params.patch_size, &table, &mut flat);

        assert_eq!(flat.len(), 1024 * 768);
        let white = [normalized(255, 0), normalized(255, 1), normalized(255, 2)];
        let black = [normalized(0, 0), normalized(0, 1), normalized(0, 2)];
        let row = (2 * 32 + 1) * 768;
        assert_eq!(flat[row + 17], white[0]); // R at c=0, y=1, x=1
        assert_eq!(flat[row + 256 + 17], white[1]); // G
        assert_eq!(flat[row + 512 + 17], white[2]); // B
        assert_eq!(flat.iter().filter(|&&v| white.contains(&v)).count(), 3);
        assert!(flat.iter().all(|&v| black.contains(&v) || white.contains(&v)));
    }

    #[test]
    fn image_config_overrides_pixel_budgets() {
        let config = ImageProcessorConfig {
            min_pixels: Some(4096),
            max_pixels: Some(131072),
            ..Default::default()
        };
        let params = HyV4VisionParams::image().apply_preprocessor_config(&config);
        // 512x512 exceeds 131072: scale sqrt(2) -> floor(11.31)*32 = 352.
        assert_eq!(calculate_num_tokens(&params, 512, 512).unwrap(), 11 * 12);
        // The flat keys win over the `size` dict.
        let config = ImageProcessorConfig {
            max_pixels: Some(131072),
            size_longest_edge: Some(2048 * 2048),
            ..Default::default()
        };
        assert_eq!(HyV4VisionParams::image().apply_preprocessor_config(&config).max_pixels, 131072);
    }
}
