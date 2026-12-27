//! GLM-5.3-Flash (`Glm5NextImageProcessor`) host image preprocessing path.
//!
//! Matches `transformers`'s `Glm5NextImageProcessorPil` line-for-line:
//! 1. At most [`MAX_IMAGES_PER_PROMPT`] images per prompt, else [`MmReject::TooMany`].
//! 2. Each image corresponds to `<|begin_of_image|><|image|><|end_of_image|>`
//!    (`154830`, `154854`, `154831`).
//! 3. Decode PNG/JPEG/WebP to RGB (`inferground-image`, <= 64M source pixels).
//! 4. `smart_resize` (`patch_size = 14`, `temporal_patch_size = 2`, `merge_size = 2`,
//!    `factor = 28`, `min_image_tokens = 16`, `max_image_tokens = 8000`) computes
//!    aligned `(target_h, target_w)` and content `(content_h, content_w)`, applies
//!    antialiased bicubic resize to `(content_h, content_w)`, and zero-pads right/bottom
//!    to `(target_h, target_w)`.
//! 5. Expands each `<|image|>` placeholder into `(target_h / 28) * (target_w / 28)`
//!    `<|image|>` tokens (no newline token) and returns one `MmInput` per image
//!    (`shape = [target_h, target_w, 3]`, `dtype = U8`).

pub mod checkpoint;
pub mod limit;
mod pixel_norm;
mod png_decode;
mod torch_resample;
pub mod vllm_processor;

pub use checkpoint::Glm53fVisionParams;
pub use inferground_backend::{ImageBytes, ImagePreprocessor, MmReject, MM_REJECT_MESSAGE_MAX};
pub use pixel_norm::{f32_to_bf16_bits, PixelNorm};
pub use torch_resample::{resize_bicubic_torch_aa_rgb, resize_bicubic_torch_aa_rgb_streamed};

use std::path::Path;
use std::sync::{Arc, Mutex, PoisonError};

use anyhow::{ensure, Context, Result};
use inferground_backend::{MmDtype, MmInput, ModelProfile, VisionSpec, WeightsInfo};
use inferground_image::ImageError as DecodeError;
use serde_json::{json, Value};
use sha2::{Digest, Sha256};

use crate::limit::FifoSemaphore;

/// `<|begin_of_image|>`
pub const IMAGE_START_TOKEN_ID: u32 = 154830;
/// `<|end_of_image|>`
pub const IMAGE_END_TOKEN_ID: u32 = 154831;
/// `<|image|>`
pub const IMAGE_TOKEN_ID: u32 = 154854;
/// `profile.vision.processor` of GLM-5.3-Flash.
pub const PROCESSOR: &str = "Glm5NextImageProcessor";
/// Maximum images per prompt (supports multi-image benchmarks such as MMMU).
pub const MAX_IMAGES_PER_PROMPT: u32 = 8;
/// Decoded source pixel cap.
pub const MAX_SOURCE_PIXELS: u64 = 64 << 20;
/// Vision tower spatial patch side.
pub const PATCH_SIZE: usize = 14;
/// Vision tower temporal patch size.
pub const TEMPORAL_PATCH_SIZE: usize = 2;
/// Spatial merge factor (2x2 patches per LLM token).
pub const MERGE_SIZE: usize = 2;
/// Aligned canvas stride: `PATCH_SIZE * MERGE_SIZE = 28`.
pub const FACTOR: usize = PATCH_SIZE * MERGE_SIZE;
/// Minimum merged image tokens (`min_image_tokens`).
pub const MIN_IMAGE_TOKENS: usize = 16;
/// Maximum merged image tokens (`max_image_tokens`).
pub const MAX_IMAGE_TOKENS: usize = 8000;
/// OpenAI CLIP channel mean.
pub const OPENAI_CLIP_MEAN: [f64; 3] = [0.48145466, 0.4578275, 0.40821073];
/// OpenAI CLIP channel std.
pub const OPENAI_CLIP_STD: [f64; 3] = [0.26862954, 0.26130258, 0.27577711];
/// Maximum frame bytes kept in the buffer pool.
pub const MAX_POOLED_FRAME_BYTES: usize = 32 << 20;
/// Maximum pooled frame buffers.
pub const POOL_BUFFERS: usize = 32;

/// GLM-5.3-Flash's `profile.vision` declaration.
pub fn vision_spec() -> VisionSpec {
    VisionSpec {
        processor: PROCESSOR.into(),
        image_token_id: IMAGE_TOKEN_ID,
        params: json!({
            "max_images_per_prompt": MAX_IMAGES_PER_PROMPT,
            "image_start_token_id": IMAGE_START_TOKEN_ID,
            "image_end_token_id": IMAGE_END_TOKEN_ID,
        }),
    }
}

/// Exact `Glm5NextImageProcessorPil` `smart_resize` + content resize geometry.
/// Returns `(target_h, target_w, content_h, content_w)` where `target_h` and `target_w`
/// are positive multiples of `factor` (`28`).
pub fn smart_resize_geometry(
    height: u32,
    width: u32,
    params: &Glm53fVisionParams,
) -> Result<(u32, u32, u32, u32), ImageError> {
    if height == 0 || width == 0 {
        return Err(ImageError::Resize("image dimensions must be positive".into()));
    }
    let factor = (params.patch_size * params.merge_size) as u64;
    let temporal_factor = params.temporal_patch_size as u64;
    let pixels_per_token = temporal_factor * factor * factor;
    let min_pixels = params.min_image_tokens as u64 * pixels_per_token;
    let max_pixels = params.max_image_tokens as u64 * pixels_per_token;
    let h = u64::from(height);
    let w = u64::from(width);

    let align = |v: u64| v.div_ceil(factor) * factor;
    let aligned_frames = temporal_factor; // single image uses num_frames = temporal_factor = 2

    let mut aligned_h = align(h);
    let mut aligned_w = align(w);
    let mut budget = aligned_frames * aligned_h * aligned_w;

    if budget < min_pixels {
        let scale = (min_pixels as f64 / (aligned_frames as f64 * h as f64 * w as f64)).sqrt();
        aligned_h = align(((h as f64 * scale).ceil() as u64).max(1));
        aligned_w = align(((w as f64 * scale).ceil() as u64).max(1));
        budget = aligned_frames * aligned_h * aligned_w;
    }

    if budget > max_pixels {
        let minimum_pixels = aligned_frames * factor * factor;
        if max_pixels < minimum_pixels {
            return Err(ImageError::Resize(format!(
                "max_pixels={max_pixels} is too small for one aligned patch"
            )));
        }
        let (mut low, mut high) = (1u64, h);
        let (mut best_h, mut best_w) = (factor, factor);
        while low <= high {
            let content_h = (low + high) / 2;
            let content_w = ((w as f64 * content_h as f64 / h as f64).floor() as u64).max(1);
            let cand_h = align(content_h);
            let cand_w = align(content_w);
            if aligned_frames * cand_h * cand_w <= max_pixels {
                best_h = cand_h;
                best_w = cand_w;
                low = content_h + 1;
            } else {
                high = content_h.saturating_sub(1);
                if content_h == 0 {
                    break;
                }
            }
        }
        aligned_h = best_h;
        aligned_w = best_w;
    }

    let mut scale = (aligned_h as f64 / h as f64).min(aligned_w as f64 / w as f64);
    if temporal_factor * h * w >= min_pixels {
        scale = scale.min(1.0);
    }
    let content_h = ((h as f64 * scale).floor() as u64).clamp(1, aligned_h);
    let content_w = ((w as f64 * scale).floor() as u64).clamp(1, aligned_w);
    Ok((aligned_h as u32, aligned_w as u32, content_h as u32, content_w as u32))
}

/// Zero-pad an RGB HWC image of `(src_w, src_h)` to `(dst_w, dst_h)` at bottom and right.
fn pad_rgb_bottom_right(src: &[u8], src_w: u32, src_h: u32, dst_w: u32, dst_h: u32) -> Vec<u8> {
    if src_w == dst_w && src_h == dst_h {
        return src.to_vec();
    }
    let mut out = vec![0u8; dst_h as usize * dst_w as usize * 3];
    let src_row = src_w as usize * 3;
    let dst_row = dst_w as usize * 3;
    for y in 0..src_h as usize {
        out[y * dst_row..y * dst_row + src_row].copy_from_slice(&src[y * src_row..(y + 1) * src_row]);
    }
    out
}

/// One image after decode, bicubic resize, and zero-padding: `height` x `width` RGB HWC,
/// both sides multiples of [`FACTOR`] (28).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ResizedImage {
    pub height: u32,
    pub width: u32,
    pub data: Vec<u8>,
    /// `(width, height)` of the decoded source.
    pub orig_size: [u32; 2],
}

impl ResizedImage {
    /// `[1, H / 14, W / 14]`.
    pub fn grid_thw(&self) -> [u32; 3] {
        [1, self.height / PATCH_SIZE as u32, self.width / PATCH_SIZE as u32]
    }

    /// Merged rows: `H / 28`.
    pub fn rows(&self) -> usize {
        self.height as usize / FACTOR
    }

    /// Merged columns: `W / 28` (no newline column).
    pub fn cols(&self) -> usize {
        self.width as usize / FACTOR
    }

    /// Total merged image tokens: `(H / 28) * (W / 28)`.
    pub fn num_tokens(&self) -> usize {
        self.rows() * self.cols()
    }

    /// `MmInput.hash`: hex sha256 of `H (u32 LE) || W (u32 LE) || data`.
    pub fn hash(&self) -> String {
        let mut h = Sha256::new();
        h.update(self.height.to_le_bytes());
        h.update(self.width.to_le_bytes());
        h.update(&self.data);
        h.finalize().iter().map(|b| format!("{b:02x}")).collect()
    }
}

/// Why one image was refused.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ImageError {
    Unsupported(&'static str),
    Corrupt,
    TooLarge { width: u32, height: u32 },
    Resize(String),
}

impl ImageError {
    pub fn message(&self) -> String {
        match self {
            Self::Unsupported(what) => format!("unsupported image format ({what})"),
            Self::Corrupt => "unsupported or corrupt image".into(),
            Self::TooLarge { width, height } => {
                format!("{width}x{height} exceeds the limit of {MAX_SOURCE_PIXELS} pixels")
            }
            Self::Resize(what) => what.clone(),
        }
    }

    pub fn reject(&self, index: usize) -> MmReject {
        MmReject::BadImage { index, message: self.message() }
    }
}

/// Decode one PNG, JPEG, or WebP image to RGB.
pub fn decode(bytes: &[u8]) -> Result<inferground_image::RgbImage, ImageError> {
    inferground_image::decode(bytes, MAX_SOURCE_PIXELS).map_err(|e| match e {
        DecodeError::UnsupportedFormat => ImageError::Unsupported("PNG, JPEG or WebP are accepted"),
        DecodeError::DecoderPending(what) => ImageError::Unsupported(what),
        DecodeError::TooLarge { width, height, .. } => ImageError::TooLarge { width, height },
        DecodeError::Corrupt(_) | DecodeError::EmptyTarget => ImageError::Corrupt,
    })
}

/// Decode, `smart_resize`, bicubic resize, and zero-pad one image.
pub fn preprocess(params: &Glm53fVisionParams, bytes: &[u8]) -> Result<ResizedImage, ImageError> {
    let source = decode(bytes)?;
    resize(params, &source)
}

/// Resize and zero-pad a decoded RGB image according to `Glm5NextImageProcessorPil`.
pub fn resize(
    params: &Glm53fVisionParams,
    source: &inferground_image::RgbImage,
) -> Result<ResizedImage, ImageError> {
    let (width, height) = (source.width, source.height);
    let (target_h, target_w, content_h, content_w) = smart_resize_geometry(height, width, params)?;
    let resized = if (content_w, content_h) == (width, height) {
        source.data.clone()
    } else {
        torch_resample::resize_bicubic_torch_aa_rgb(&source.data, width, height, content_w, content_h)
            .map_err(ImageError::Resize)?
    };
    let data = pad_rgb_bottom_right(&resized, content_w, content_h, target_w, target_h);
    Ok(ResizedImage { height: target_h, width: target_w, data, orig_size: [width, height] })
}

/// Pooled RGB decode buffer reuse for high-concurrency front-end image handling.
pub struct BufferPool {
    free: Mutex<Vec<Vec<u8>>>,
    keep: usize,
}

impl BufferPool {
    pub fn new(keep: usize) -> Self {
        Self { free: Mutex::new(Vec::new()), keep }
    }

    fn take(&self) -> Vec<u8> {
        self.free.lock().unwrap_or_else(PoisonError::into_inner).pop().unwrap_or_default()
    }

    fn give(&self, mut buf: Vec<u8>) {
        if buf.capacity() == 0 || buf.capacity() > MAX_POOLED_FRAME_BYTES {
            return;
        }
        buf.clear();
        let mut free = self.free.lock().unwrap_or_else(PoisonError::into_inner);
        if free.len() < self.keep {
            free.push(buf);
        }
    }

    pub fn cap(&self) -> usize {
        self.keep
    }

    pub fn kept(&self) -> (usize, usize) {
        let free = self.free.lock().unwrap_or_else(PoisonError::into_inner);
        (free.len(), free.iter().map(Vec::capacity).sum())
    }
}

/// Pooled decode + resize + zero-pad matching [`preprocess`].
pub fn preprocess_pooled(
    params: &Glm53fVisionParams,
    bytes: &[u8],
    pool: &BufferPool,
) -> Result<ResizedImage, ImageError> {
    if bytes.starts_with(&[0x89, b'P', b'N', b'G']) {
        let (mut rgb, mut scratch) = (pool.take(), pool.take());
        let decoded = png_decode::decode_png_into(bytes, MAX_SOURCE_PIXELS, &mut rgb, &mut scratch);
        pool.give(scratch);
        let result = decoded.and_then(|(width, height)| {
            let (target_h, target_w, content_h, content_w) =
                smart_resize_geometry(height, width, params)?;
            let data = if (content_w, content_h) == (width, height) {
                pad_rgb_bottom_right(&rgb, content_w, content_h, target_w, target_h)
            } else {
                let r = torch_resample::resize_bicubic_torch_aa_rgb_streamed(
                    &rgb, width, height, content_w, content_h,
                )
                .map_err(ImageError::Resize)?;
                pad_rgb_bottom_right(&r, content_w, content_h, target_w, target_h)
            };
            Ok(ResizedImage { height: target_h, width: target_w, data, orig_size: [width, height] })
        });
        pool.give(rgb);
        return result;
    }
    let source = decode(bytes)?;
    let (width, height) = (source.width, source.height);
    let (target_h, target_w, content_h, content_w) = smart_resize_geometry(height, width, params)?;
    let data = if (content_w, content_h) == (width, height) {
        if (target_w, target_h) == (width, height) {
            source.data
        } else {
            pad_rgb_bottom_right(&source.data, content_w, content_h, target_w, target_h)
        }
    } else {
        let r = torch_resample::resize_bicubic_torch_aa_rgb_streamed(
            &source.data, width, height, content_w, content_h,
        )
        .map_err(ImageError::Resize)?;
        pad_rgb_bottom_right(&r, content_w, content_h, target_w, target_h)
    };
    Ok(ResizedImage { height: target_h, width: target_w, data, orig_size: [width, height] })
}

fn placeholders(input_ids: &[u32], images: usize) -> Result<Vec<usize>, MmReject> {
    let pads: Vec<usize> = input_ids
        .iter()
        .enumerate()
        .filter(|(_, &t)| t == IMAGE_TOKEN_ID)
        .map(|(i, _)| i)
        .collect();
    if pads.len() != images {
        return Err(MmReject::Mismatch(format!(
            "the prompt has {} image placeholders for {images} images",
            pads.len()
        )));
    }
    for (k, &p) in pads.iter().enumerate() {
        let framed = p > 0
            && input_ids[p - 1] == IMAGE_START_TOKEN_ID
            && input_ids.get(p + 1) == Some(&IMAGE_END_TOKEN_ID);
        if !framed {
            return Err(MmReject::Mismatch(format!(
                "image placeholder {} is not between the image start and end tokens",
                k + 1
            )));
        }
    }
    Ok(pads)
}

/// Expand each `<|image|>` placeholder into `(H/28) * (W/28)` `<|image|>` tokens.
pub fn expand(
    _params: &Glm53fVisionParams,
    input_ids: Vec<u32>,
    images: Vec<ResizedImage>,
) -> Result<(Vec<u32>, Vec<MmInput>), MmReject> {
    let pads = placeholders(&input_ids, images.len())?;
    let counts: Vec<usize> = images.iter().map(ResizedImage::num_tokens).collect();
    let mut out = Vec::with_capacity(input_ids.len() + counts.iter().sum::<usize>());
    let mut mm = Vec::with_capacity(images.len());
    let mut rest = input_ids.as_slice();
    let mut consumed = 0;
    for ((pad, image), n) in pads.into_iter().zip(images).zip(counts) {
        out.extend_from_slice(&rest[..pad - consumed]);
        let start = out.len() - 1;
        out.extend(std::iter::repeat_n(IMAGE_TOKEN_ID, n));
        rest = &input_ids[pad + 1..];
        consumed = pad + 1;
        let hash = image.hash();
        mm.push(MmInput {
            shape: vec![image.height, image.width, 3],
            dtype: MmDtype::U8,
            data: Arc::new(image.data),
            token_range: start as u32..(out.len() + 1) as u32,
            orig_size: image.orig_size,
            hash,
        });
    }
    out.extend_from_slice(rest);
    Ok((out, mm))
}

/// Reference host-side patchifier matching `Glm5NextImageProcessorPil::patchify`:
/// block-major over 2x2 merge blocks, `[grid_h * grid_w, 3 * 2 * 14 * 14]` F32.
pub fn patches_f32(
    params: &Glm53fVisionParams,
    height: u32,
    width: u32,
    rgb: &[u8],
) -> Result<Vec<f32>, String> {
    let p = params.patch_size;
    let m = params.merge_size;
    let tp = params.temporal_patch_size;
    let factor = p * m;
    let (h, w) = (height as usize, width as usize);
    if h == 0 || w == 0 || h % factor != 0 || w % factor != 0 || rgb.len() != h * w * 3 {
        return Err(format!(
            "{width}x{height} RGB of {} bytes is not a {factor}-aligned image",
            rgb.len()
        ));
    }
    let norm = PixelNorm {
        scale: params.rescale_factor as f32,
        offset: [params.image_mean[0] as f32, params.image_mean[1] as f32, params.image_mean[2] as f32],
        divisor: [params.image_std[0] as f32, params.image_std[1] as f32, params.image_std[2] as f32],
        channel_block: tp * p * p,
    };
    let table = norm.table_f32();
    let bh_n = h / factor;
    let bw_n = w / factor;
    let patch_dim = 3 * tp * p * p;
    let mut out = Vec::with_capacity(bh_n * bw_n * m * m * patch_dim);
    for bh in 0..bh_n {
        for bw in 0..bw_n {
            for sh in 0..m {
                for sw in 0..m {
                    let y0 = (bh * m + sh) * p;
                    let x0 = (bw * m + sw) * p;
                    for c in 0..3 {
                        for _t in 0..tp {
                            for py in 0..p {
                                let row_off = ((y0 + py) * w + x0) * 3;
                                for px in 0..p {
                                    let b = rgb[row_off + px * 3 + c] as usize;
                                    out.push(table[c][b]);
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    Ok(out)
}

/// BF16 version of [`patches_f32`].
pub fn patches_bf16(
    params: &Glm53fVisionParams,
    height: u32,
    width: u32,
    rgb: &[u8],
) -> Result<Vec<u16>, String> {
    Ok(patches_f32(params, height, width, rgb)?
        .into_iter()
        .map(f32_to_bf16_bits)
        .collect())
}

/// GLM-5.3-Flash image hook for `inferground-backend`.
pub struct Glm53fImagePreprocessor {
    params: Glm53fVisionParams,
    max_images: u32,
    resizing: FifoSemaphore,
    buffers: BufferPool,
}

impl Glm53fImagePreprocessor {
    pub fn from_weights(profile: &ModelProfile, weights: &WeightsInfo) -> Result<Self> {
        Self::from_dir(profile.vision.as_ref(), &weights.path, &weights.config)
    }

    pub fn from_dir(vision: Option<&VisionSpec>, dir: &Path, config: &Value) -> Result<Self> {
        let max_images = check_vision_spec(vision)?;
        let params = checkpoint::vision_params(dir, config)?;
        checkpoint::check_vit_tensors(dir)?;
        Ok(Self {
            params,
            max_images,
            resizing: FifoSemaphore::new(FifoSemaphore::default_limit()),
            buffers: BufferPool::new(POOL_BUFFERS),
        })
    }

    pub fn with_limit(self, limit: usize) -> Self {
        Self { resizing: FifoSemaphore::new(limit), ..self }
    }

    pub fn buffers(&self) -> &BufferPool {
        &self.buffers
    }

    pub fn params(&self) -> &Glm53fVisionParams {
        &self.params
    }

    pub fn limit(&self) -> &FifoSemaphore {
        &self.resizing
    }

    pub fn preprocess(&self, bytes: &[u8]) -> Result<ResizedImage, ImageError> {
        let _permit = self.resizing.acquire();
        preprocess_pooled(&self.params, bytes, &self.buffers)
    }

    pub fn expand_resized(
        &self,
        input_ids: Vec<u32>,
        images: Vec<ResizedImage>,
    ) -> Result<(Vec<u32>, Vec<MmInput>), MmReject> {
        expand(&self.params, input_ids, images)
    }
}

fn check_vision_spec(vision: Option<&VisionSpec>) -> Result<u32> {
    let v = vision.context("the glm53f profile has no vision section (profile.vision is None)")?;
    let want = vision_spec();
    ensure!(
        v.processor == want.processor,
        "profile.vision.processor is {:?}, glm53f's is {:?}",
        v.processor,
        want.processor
    );
    ensure!(
        v.image_token_id == IMAGE_TOKEN_ID,
        "profile.vision.image_token_id is {}, config.json image_token_id is {IMAGE_TOKEN_ID}",
        v.image_token_id
    );
    for (k, id) in [
        ("image_start_token_id", IMAGE_START_TOKEN_ID),
        ("image_end_token_id", IMAGE_END_TOKEN_ID),
    ] {
        let got = v
            .params
            .get(k)
            .with_context(|| format!("profile.vision.params.{k} missing"))?;
        ensure!(
            got.as_u64() == Some(u64::from(id)),
            "profile.vision.params.{k} is {got}, config.json {k} is {id}"
        );
    }
    let max = v
        .params
        .get("max_images_per_prompt")
        .context("profile.vision.params.max_images_per_prompt missing")?
        .as_u64()
        .filter(|&m| m >= 1 && m <= u64::from(MAX_IMAGES_PER_PROMPT))
        .with_context(|| {
            format!("profile.vision.params.max_images_per_prompt must be 1..={MAX_IMAGES_PER_PROMPT}")
        })?;
    Ok(max as u32)
}

impl ImagePreprocessor for Glm53fImagePreprocessor {
    fn expand(
        &self,
        input_ids: Vec<u32>,
        images: Vec<ImageBytes>,
    ) -> Result<(Vec<u32>, Vec<MmInput>), MmReject> {
        if images.len() > self.max_images as usize {
            return Err(MmReject::TooMany { modality: "image".into(), max: self.max_images });
        }
        placeholders(&input_ids, images.len())?;
        let mut resized = Vec::with_capacity(images.len());
        for (index, image) in images.iter().enumerate() {
            let r = self.preprocess(&image.bytes).map_err(|e| e.reject(index))?;
            resized.push(r);
        }
        expand(&self.params, input_ids, resized)
    }
}

pub fn hook(
    profile: &ModelProfile,
    weights: &WeightsInfo,
) -> Option<Result<Arc<dyn ImagePreprocessor>>> {
    Some(
        Glm53fImagePreprocessor::from_weights(profile, weights)
            .map(|p| Arc::new(p) as Arc<dyn ImagePreprocessor>),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn smart_resize_matches_glm5_next_reference() {
        let p = Glm53fVisionParams::default();
        // 448x448: exact multiple of 28, 256 tokens in [16, 8000].
        assert_eq!(smart_resize_geometry(448, 448, &p).unwrap(), (448, 448, 448, 448));
        // 100x70: small (< 16 tokens = 12544 pixels), upscaled to >= 16 tokens aligned to 28.
        let (th, tw, ch, cw) = smart_resize_geometry(100, 70, &p).unwrap();
        assert_eq!(th % 28, 0);
        assert_eq!(tw % 28, 0);
        assert!((th / 28) * (tw / 28) >= 16);
        assert!(ch <= th && cw <= tw);
        // 300x200: 60000 >= 12544, aligned up to 308x224, content stays 300x200 (zero-padded!).
        assert_eq!(smart_resize_geometry(300, 200, &p).unwrap(), (308, 224, 300, 200));
        // Huge 4000x3000: downscaled to <= 8000 tokens.
        let (th, tw, ch, cw) = smart_resize_geometry(4000, 3000, &p).unwrap();
        assert_eq!(th % 28, 0);
        assert_eq!(tw % 28, 0);
        assert!((th / 28) * (tw / 28) <= 8000);
        assert!(ch <= th && cw <= tw);
    }

    #[test]
    fn expand_produces_exact_merged_token_count_without_newline() {
        let p = Glm53fVisionParams::default();
        let img = ResizedImage {
            height: 56,
            width: 84,
            data: vec![0u8; 56 * 84 * 3],
            orig_size: [84, 56],
        };
        let ids = vec![10, IMAGE_START_TOKEN_ID, IMAGE_TOKEN_ID, IMAGE_END_TOKEN_ID, 20];
        let (out, mm) = expand(&p, ids, vec![img]).unwrap();
        // (56/28) * (84/28) = 2 * 3 = 6 image tokens.
        assert_eq!(out.len(), 1 + 1 + 6 + 1 + 1);
        assert_eq!(mm.len(), 1);
        assert_eq!(mm[0].token_range, 1..9);
        assert_eq!(mm[0].shape, vec![56, 84, 3]);
    }

    #[test]
    fn a_full_pool_frees_the_extra_buffer() {
        let pool = BufferPool::new(2);
        for n in [4096usize, 8192, 16384] {
            pool.give(Vec::with_capacity(n));
        }
        assert_eq!(pool.kept().0, 2);
    }
}
