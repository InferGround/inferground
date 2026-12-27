//! The Hy4f image path on the host (P6): what the backend's image hook does in the front process,
//! and the normalization and patching the worker does before the vision tower.
//!
//! Hook side ([`Hy4fImagePreprocessor`], the backend's `ImagePreprocessor`):
//! 1. at most [`MAX_IMAGES_PER_PROMPT`] images, else [`MmReject::TooMany`];
//! 2. the prompt carries, per image and in order, the image start token, one pad
//!    ([`IMAGE_TOKEN_ID`]) and the image end token, as the chat template renders it; any
//!    other count or framing is [`MmReject::Mismatch`] (a pad without an image and an image
//!    without a pad alike);
//! 3. per image ([`preprocess`]): decode with `inferground-image` (PNG, JPEG, WebP; at most
//!    [`MAX_SOURCE_PIXELS`] source pixels), then `smart_resize` (aspect ratio at most 200,
//!    sides multiples of 32, area within the checkpoint's pixel budget) and the torchvision
//!    antialiased bicubic resize on `uint8`, giving [`ResizedImage`] (RGB, HWC);
//! 4. [`expand`]: the one pad becomes `rows * cols` pads, `rows = H / 32`,
//!    `cols = W / 32 + 1` (the newline column is a pad too; the newline token 120121 never
//!    enters the prompt), and each image becomes one `MmInput`:
//!    - `shape = [H, W, 3]`, `dtype = U8`, `data` the resized bytes, row-major HWC;
//!    - `token_range = s..e`: `ids[s]` is the start token, `ids[e - 1]` the end token, the
//!      `rows * cols` pads between;
//!    - `orig_size = [width, height]` of the decoded source;
//!    - `hash` = hex sha256 of `H (u32 LE) ‖ W (u32 LE) ‖ data`.
//!
//! Worker side: [`patches_bf16`] normalizes (`(b * rescale - mean) / std` in `f32`, fused as
//! the reference does) and patches the `MmInput` bytes into `[H/16 * W/16, 768]` BF16 rows,
//! patches in row-major order, channel-first inside a patch.
//!
//! Where the resize runs: in the hook, so `MmInput` carries at most
//! 2048 x 2048 x 3 bytes (12 MiB) over the IPC instead of a decoded source of up to
//! 192 MiB. [`preprocess`] and [`expand`] are plain functions, so a worker-side resize
//! would only move the call.
//!
//! The steps follow vLLM 5790aa81's Rust frontend (`hy_v4_vl/processor.rs`, copied into
//! [`vllm_processor`]) and the llm-multimodal revision it pins (the resize, copied into
//! `torch_resample`; the normalization table, into `pixel_norm`); the bytes are checked
//! against vLLM's Python `HYV4VLProcessor` on the CPU (tests/golden.rs, tests/data/).
//!
//! The front's resident memory: the front runs the hook on tokio's blocking pool, one thread
//! per waiting request, and glibc keeps freed frame-sized blocks (12-16 MiB, below its 32 MiB
//! dynamic mmap ceiling) resident in the malloc arena of the thread that allocated them. So
//! the hook ([`Hy4fImagePreprocessor`]) makes fewer frame-sized allocations
//! ([`preprocess_pooled`]): a PNG decodes into a reused buffer ([`BufferPool`]), the resize
//! keeps no intermediate frame (`resize_bicubic_torch_aa_rgb_streamed`), and a decoded
//! source already at its target size becomes the result without a copy. The bytes are those
//! of [`preprocess`] (tests/memory.rs), which keeps the reference's two passes.

pub mod checkpoint;
pub mod limit;
mod pixel_norm;
mod png_decode;
mod torch_resample;
pub mod vllm_processor;

// The image hook types are inferground-backend's; re-exported so the users of this crate
// name them through it.
pub use inferground_backend::{ImageBytes, ImagePreprocessor, MmReject, MM_REJECT_MESSAGE_MAX};

pub use pixel_norm::{f32_to_bf16_bits, PixelNorm};
pub use torch_resample::{resize_bicubic_torch_aa_rgb, resize_bicubic_torch_aa_rgb_streamed};
pub use vllm_processor::HyV4VisionParams;

use std::path::Path;
use std::sync::{Arc, Mutex, PoisonError};

use anyhow::{ensure, Context, Result};
use inferground_backend::{MmDtype, MmInput, ModelProfile, VisionSpec, WeightsInfo};
use inferground_image::ImageError as DecodeError;
use serde_json::{json, Value};
use sha2::{Digest, Sha256};

use crate::limit::FifoSemaphore;

/// The image start token (the template's `image_start_token`).
pub const IMAGE_START_TOKEN_ID: u32 = 120118;
/// The image end token.
pub const IMAGE_END_TOKEN_ID: u32 = 120119;
/// The image pad: the one the template renders per image, and every embedding position of
/// the expanded span (the newline column included).
pub const IMAGE_TOKEN_ID: u32 = 120120;
/// The image newline token of the checkpoint config; never in a prompt (the newline column
/// is a pad whose embedding is the vision tower's learned newline vector).
pub const IMAGE_NEWLINE_TOKEN_ID: u32 = 120121;
/// `profile.vision.processor` of hy4f.
pub const PROCESSOR: &str = "HYV4VLImageProcessor";
/// Images per prompt (the official recipe's `--limit-mm-per-prompt '{"image":1}'`).
pub const MAX_IMAGES_PER_PROMPT: u32 = 1;
/// Decoded sources larger than this are refused (the shared front's limit).
pub const MAX_SOURCE_PIXELS: u64 = 64 << 20;
/// The largest long-to-short side ratio `smart_resize` accepts.
pub const MAX_ASPECT_RATIO: f64 = 200.0;
/// Vision tower patch side.
pub const PATCH_SIZE: usize = 16;
/// Spatial merge of the vision tower's merger (2 x 2 patches per token).
pub const MERGE_SIZE: usize = 2;
/// `smart_resize`'s factor: the resized sides are multiples of it.
pub const FACTOR: usize = PATCH_SIZE * MERGE_SIZE;
/// Frames larger than this are not kept for reuse: glibc serves them from mmap and returns
/// them when freed (its dynamic mmap threshold stops at 32 MiB on 64-bit hosts).
pub const MAX_POOLED_FRAME_BYTES: usize = 32 << 20;
/// Frame buffers the hook keeps for reuse ([`BufferPool`]): a fixed number, whatever the
/// limit on images resized at once; a buffer handed back when the pool is full is freed.
pub const POOL_BUFFERS: usize = 32;

/// hy4f's `profile.vision`: the template renders start + one pad + end per image, and the
/// hook expands the pad. `params` are hy4f's own (with a hook, the front does not read
/// them, except the optional early `max_images_per_prompt` check).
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

/// One image after decode and resize: `height` x `width` RGB, row-major HWC, both sides
/// multiples of [`FACTOR`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ResizedImage {
    pub height: u32,
    pub width: u32,
    pub data: Vec<u8>,
    /// `(width, height)` of the decoded source.
    pub orig_size: [u32; 2],
}

impl ResizedImage {
    /// The reference's `image_grid_thw` row: `[1, H / 16, W / 16]`.
    pub fn grid_thw(&self) -> [u32; 3] {
        [1, self.height / PATCH_SIZE as u32, self.width / PATCH_SIZE as u32]
    }

    /// Merged rows: `H / 32`.
    pub fn rows(&self) -> usize {
        self.height as usize / FACTOR
    }

    /// Merged columns with the newline column: `W / 32 + 1`.
    pub fn cols(&self) -> usize {
        self.width as usize / FACTOR + 1
    }

    /// `MmInput.hash`: hex sha256 of `H (u32 LE) ‖ W (u32 LE) ‖ data`.
    pub fn hash(&self) -> String {
        let mut h = Sha256::new();
        h.update(self.height.to_le_bytes());
        h.update(self.width.to_le_bytes());
        h.update(&self.data);
        h.finalize().iter().map(|b| format!("{b:02x}")).collect()
    }
}

/// Why one image was refused. [`ImageError::message`] is the client's text after the
/// front's `image {index + 1}: ` (the backend's `MmReject::BadImage` display): short, with no
/// path, file name or image bytes.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ImageError {
    /// Not PNG, JPEG or WebP, or a variant this build does not decode.
    Unsupported(&'static str),
    /// The decoder refused the bytes.
    Corrupt,
    /// The decoded source has more than [`MAX_SOURCE_PIXELS`] pixels.
    TooLarge { width: u32, height: u32 },
    /// Long side over short side above [`MAX_ASPECT_RATIO`].
    AspectRatio,
    /// Any other refusal of `smart_resize` or the resize.
    Resize(String),
}

impl ImageError {
    /// The message (`MmReject::BadImage.message`).
    pub fn message(&self) -> String {
        match self {
            Self::Unsupported(what) => format!("unsupported image format ({what})"),
            Self::Corrupt => "unsupported or corrupt image".into(),
            Self::TooLarge { width, height } => {
                format!("{width}x{height} exceeds the limit of {MAX_SOURCE_PIXELS} pixels")
            }
            Self::AspectRatio => "aspect ratio must not exceed 200".into(),
            Self::Resize(what) => what.clone(),
        }
    }

    /// The refusal of image `index` (0-based, in request order).
    pub fn reject(&self, index: usize) -> MmReject {
        MmReject::BadImage { index, message: self.message() }
    }
}

/// Decode one image to RGB with `inferground-image` (Pillow's `convert("RGB")`: alpha dropped,
/// grayscale and palettes expanded), at most [`MAX_SOURCE_PIXELS`] pixels.
pub fn decode(bytes: &[u8]) -> Result<inferground_image::RgbImage, ImageError> {
    inferground_image::decode(bytes, MAX_SOURCE_PIXELS).map_err(|e| match e {
        DecodeError::UnsupportedFormat => ImageError::Unsupported("PNG, JPEG or WebP are accepted"),
        DecodeError::DecoderPending(what) => ImageError::Unsupported(what),
        DecodeError::TooLarge { width, height, .. } => ImageError::TooLarge { width, height },
        DecodeError::Corrupt(_) | DecodeError::EmptyTarget => ImageError::Corrupt,
    })
}

/// Decode one image and resize it as the reference does (see the crate docs, step 3).
pub fn preprocess(params: &HyV4VisionParams, bytes: &[u8]) -> Result<ResizedImage, ImageError> {
    let source = decode(bytes)?;
    resize(params, &source)
}

/// The `smart_resize` and resize of a decoded source (upstream `HyV4VLImageProcessor::
/// preprocess`, vLLM `hy_v4_vl/processor.rs:434-449`, minus the patching).
pub fn resize(params: &HyV4VisionParams, source: &inferground_image::RgbImage) -> Result<ResizedImage, ImageError> {
    let (width, height) = (source.width, source.height);
    let (h, w) = target_size(params, width, height)?;
    let data = torch_resample::resize_bicubic_torch_aa_rgb(&source.data, width, height, w, h).map_err(ImageError::Resize)?;
    Ok(ResizedImage { height: h, width: w, data, orig_size: [width, height] })
}

/// `(height, width)` after the aspect-ratio check and `smart_resize`.
fn target_size(params: &HyV4VisionParams, width: u32, height: u32) -> Result<(u32, u32), ImageError> {
    if f64::from(height.max(width)) / f64::from(height.min(width).max(1)) > MAX_ASPECT_RATIO {
        return Err(ImageError::AspectRatio);
    }
    let factor = params.patch_size * params.merge_size;
    vllm_processor::smart_resize(height, width, factor, params.min_pixels, params.max_pixels)
        .map_err(|e| ImageError::Resize(e.to_string()))
}

/// Frame-sized buffers the hook reuses (see the crate docs): at most `keep` of them, each at
/// most [`MAX_POOLED_FRAME_BYTES`]; any other buffer is freed as usual.
pub struct BufferPool {
    free: Mutex<Vec<Vec<u8>>>,
    keep: usize,
}

impl BufferPool {
    /// A pool that keeps at most `keep` buffers.
    pub fn new(keep: usize) -> Self {
        Self { free: Mutex::new(Vec::new()), keep }
    }

    fn take(&self) -> Vec<u8> {
        self.free.lock().unwrap_or_else(PoisonError::into_inner).pop().unwrap_or_default()
    }

    /// Keep `buf` for the next `take`, or free it: empty, larger than
    /// [`MAX_POOLED_FRAME_BYTES`], or the pool already holds `keep` buffers.
    fn give(&self, mut buf: Vec<u8>) {
        if buf.capacity() == 0 || buf.capacity() > MAX_POOLED_FRAME_BYTES {
            return;
        }
        buf.clear();
        let mut free = self.free.lock().unwrap_or_else(PoisonError::into_inner);
        if free.len() < self.keep {
            free.push(buf);
        }
        // Otherwise `buf` is freed when this returns, after the lock.
    }

    /// The most buffers the pool keeps.
    pub fn cap(&self) -> usize {
        self.keep
    }

    /// `(buffers kept, their bytes)` right now.
    pub fn kept(&self) -> (usize, usize) {
        let free = self.free.lock().unwrap_or_else(PoisonError::into_inner);
        (free.len(), free.iter().map(Vec::capacity).sum())
    }
}

/// [`preprocess`] with fewer frame-sized allocations and the same bytes: a PNG decodes into
/// buffers of `pool` (one frame for an RGB PNG instead of two); a source already at its target
/// size becomes the result without a copy; the resize keeps no intermediate frame.
pub fn preprocess_pooled(params: &HyV4VisionParams, bytes: &[u8], pool: &BufferPool) -> Result<ResizedImage, ImageError> {
    if bytes.starts_with(&[0x89, b'P', b'N', b'G']) {
        let (mut rgb, mut scratch) = (pool.take(), pool.take());
        let decoded = png_decode::decode_png_into(bytes, MAX_SOURCE_PIXELS, &mut rgb, &mut scratch);
        pool.give(scratch);
        let result = decoded.and_then(|(width, height)| {
            let (h, w) = target_size(params, width, height)?;
            // `rgb` goes back to the pool, so an unchanged size is one copy here.
            let data = if (w, h) == (width, height) {
                rgb.clone()
            } else {
                torch_resample::resize_bicubic_torch_aa_rgb_streamed(&rgb, width, height, w, h)
                    .map_err(ImageError::Resize)?
            };
            Ok(ResizedImage { height: h, width: w, data, orig_size: [width, height] })
        });
        pool.give(rgb);
        return result;
    }
    let source = decode(bytes)?;
    let (width, height) = (source.width, source.height);
    let (h, w) = target_size(params, width, height)?;
    let data = if (w, h) == (width, height) {
        source.data
    } else {
        torch_resample::resize_bicubic_torch_aa_rgb_streamed(&source.data, width, height, w, h)
            .map_err(ImageError::Resize)?
    };
    Ok(ResizedImage { height: h, width: w, data, orig_size: [width, height] })
}

/// The pad of each image in `input_ids`, checked: as many pads as images, each between the
/// start and the end token.
fn placeholders(input_ids: &[u32], images: usize) -> Result<Vec<usize>, MmReject> {
    let pads: Vec<usize> = input_ids.iter().enumerate().filter(|(_, &t)| t == IMAGE_TOKEN_ID).map(|(i, _)| i).collect();
    if pads.len() != images {
        return Err(MmReject::Mismatch(format!(
            "the prompt has {} image placeholders for {images} images",
            pads.len()
        )));
    }
    for (k, &p) in pads.iter().enumerate() {
        let framed = p > 0 && input_ids[p - 1] == IMAGE_START_TOKEN_ID && input_ids.get(p + 1) == Some(&IMAGE_END_TOKEN_ID);
        if !framed {
            return Err(MmReject::Mismatch(format!(
                "image placeholder {} is not between the image start and end tokens",
                k + 1
            )));
        }
    }
    Ok(pads)
}

/// Expand the one pad of each image into its `rows * cols` pads and build its `MmInput`
/// (see the crate docs, step 4). `images[i]` belongs to the i-th pad.
pub fn expand(params: &HyV4VisionParams, input_ids: Vec<u32>, images: Vec<ResizedImage>) -> Result<(Vec<u32>, Vec<MmInput>), MmReject> {
    let pads = placeholders(&input_ids, images.len())?;
    let mut counts = Vec::with_capacity(images.len());
    for (i, image) in images.iter().enumerate() {
        let [_, gh, gw] = image.grid_thw();
        let n = vllm_processor::vision_token_count(params, 1, gh as usize, gw as usize, false)
            .map_err(|e| ImageError::Resize(e.to_string()).reject(i))?;
        counts.push(n);
    }
    let mut out = Vec::with_capacity(input_ids.len() + counts.iter().sum::<usize>());
    let mut mm = Vec::with_capacity(images.len());
    let mut rest = input_ids.as_slice();
    let mut consumed = 0;
    for ((pad, image), n) in pads.into_iter().zip(images).zip(counts) {
        // Everything up to and with the start token, then the pads; the end token opens the
        // next copy.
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

/// Worker side: the `height` x `width` RGB bytes of an `MmInput` normalized and patched
/// into `[height/16 * width/16, 3 * 16 * 16]` BF16 rows (the bits, little-endian when
/// written out), the reference's `pixel_values` cast to BF16.
pub fn patches_bf16(params: &HyV4VisionParams, height: u32, width: u32, rgb: &[u8]) -> Result<Vec<u16>, String> {
    let p = params.patch_size;
    let (h, w) = (height as usize, width as usize);
    if h == 0 || w == 0 || h % p != 0 || w % p != 0 || rgb.len() != h * w * 3 {
        return Err(format!("{width}x{height} RGB of {} bytes is not a {p}-aligned image", rgb.len()));
    }
    let table = vllm_processor::pixel_norm(params).table_bf16();
    let mut out = Vec::with_capacity(h * w * 3);
    vllm_processor::append_patchified((w, h, rgb), p, &table, &mut out);
    Ok(out)
}

/// The f32 rows of [`patches_bf16`] before the cast (the reference's `pixel_values`).
pub fn patches_f32(params: &HyV4VisionParams, height: u32, width: u32, rgb: &[u8]) -> Result<Vec<f32>, String> {
    let p = params.patch_size;
    let (h, w) = (height as usize, width as usize);
    if h == 0 || w == 0 || h % p != 0 || w % p != 0 || rgb.len() != h * w * 3 {
        return Err(format!("{width}x{height} RGB of {} bytes is not a {p}-aligned image", rgb.len()));
    }
    let table = vllm_processor::pixel_norm(params).table_f32();
    let mut out = Vec::with_capacity(h * w * 3);
    vllm_processor::append_patchified((w, h, rgb), p, &table, &mut out);
    Ok(out)
}

/// hy4f's image hook: the checked vision parameters, the limit on images resized at once
/// and the buffers they reuse (see the crate docs).
pub struct Hy4fImagePreprocessor {
    params: HyV4VisionParams,
    max_images: u32,
    resizing: FifoSemaphore,
    /// At most [`POOL_BUFFERS`]: per image being resized, a PNG's RGB frame and, for other
    /// PNG layouts, its decoded frame.
    buffers: BufferPool,
}

impl Hy4fImagePreprocessor {
    /// The hook for `profile` and the weights directory: every check of [`checkpoint`] and
    /// of `profile.vision`, the default limit ([`FifoSemaphore::default_limit`]; the server
    /// sets its own with [`Self::with_limit`]) and a pool of [`POOL_BUFFERS`] buffers.
    pub fn from_weights(profile: &ModelProfile, weights: &WeightsInfo) -> Result<Self> {
        Self::from_dir(profile.vision.as_ref(), &weights.path, &weights.config)
    }

    /// [`Self::from_weights`] from its parts.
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

    /// The same hook with at most `limit` images resized at once (the pool keeps its
    /// [`POOL_BUFFERS`]). Call it before the first image.
    pub fn with_limit(self, limit: usize) -> Self {
        Self { resizing: FifoSemaphore::new(limit), ..self }
    }

    /// The reused buffers.
    pub fn buffers(&self) -> &BufferPool {
        &self.buffers
    }

    /// The checked parameters.
    pub fn params(&self) -> &HyV4VisionParams {
        &self.params
    }

    /// The limit on images resized at once.
    pub fn limit(&self) -> &FifoSemaphore {
        &self.resizing
    }

    /// [`preprocess_pooled`] with the hook's buffers, under the limit.
    pub fn preprocess(&self, bytes: &[u8]) -> Result<ResizedImage, ImageError> {
        let _permit = self.resizing.acquire();
        preprocess_pooled(&self.params, bytes, &self.buffers)
    }

    /// [`expand`] with these parameters.
    pub fn expand_resized(&self, input_ids: Vec<u32>, images: Vec<ResizedImage>) -> Result<(Vec<u32>, Vec<MmInput>), MmReject> {
        expand(&self.params, input_ids, images)
    }
}

/// `profile.vision` must be [`vision_spec`]'s (the template, the hook and the profile agree
/// on the ids); returns its image limit.
fn check_vision_spec(vision: Option<&VisionSpec>) -> Result<u32> {
    let v = vision.context("the hy4f profile has no vision section (profile.vision is None)")?;
    let want = vision_spec();
    ensure!(v.processor == want.processor, "profile.vision.processor is {:?}, hy4f's is {:?}", v.processor, want.processor);
    ensure!(
        v.image_token_id == IMAGE_TOKEN_ID,
        "profile.vision.image_token_id is {}, config.json image_token_id is {IMAGE_TOKEN_ID}",
        v.image_token_id
    );
    for (k, id) in [("image_start_token_id", IMAGE_START_TOKEN_ID), ("image_end_token_id", IMAGE_END_TOKEN_ID)] {
        let got = v.params.get(k).with_context(|| format!("profile.vision.params.{k} missing"))?;
        ensure!(got.as_u64() == Some(u64::from(id)), "profile.vision.params.{k} is {got}, config.json {k} is {id}");
    }
    let max = v
        .params
        .get("max_images_per_prompt")
        .context("profile.vision.params.max_images_per_prompt missing")?
        .as_u64()
        .filter(|&m| m >= 1 && m <= u64::from(MAX_IMAGES_PER_PROMPT))
        .with_context(|| format!("profile.vision.params.max_images_per_prompt must be 1..={MAX_IMAGES_PER_PROMPT}"))?;
    Ok(max as u32)
}

impl ImagePreprocessor for Hy4fImagePreprocessor {
    fn expand(&self, input_ids: Vec<u32>, images: Vec<ImageBytes>) -> Result<(Vec<u32>, Vec<MmInput>), MmReject> {
        if images.len() > self.max_images as usize {
            return Err(MmReject::TooMany { modality: "image".into(), max: self.max_images });
        }
        // The placeholders first: a mismatch costs no decode.
        placeholders(&input_ids, images.len())?;
        let mut resized = Vec::with_capacity(images.len());
        for (index, image) in images.iter().enumerate() {
            let r = self.preprocess(&image.bytes).map_err(|e| e.reject(index))?;
            resized.push(r);
        }
        expand(&self.params, input_ids, resized)
    }
}

/// An image hook with the default limit: always `Some`; a check that fails is `Some(Err(..))`.
/// hy4f's server builds its own with its fixed limit (hy4f-serve's `image_preprocessor`).
pub fn hook(profile: &ModelProfile, weights: &WeightsInfo) -> Option<Result<Arc<dyn ImagePreprocessor>>> {
    Some(Hy4fImagePreprocessor::from_weights(profile, weights).map(|p| Arc::new(p) as Arc<dyn ImagePreprocessor>))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A full pool frees what it is handed back: the extra buffer never enters it, and taking
    /// from the emptied pool gives a new, empty buffer.
    #[test]
    fn a_full_pool_frees_the_extra_buffer() {
        let pool = BufferPool::new(2);
        assert_eq!(pool.cap(), 2);
        let sizes = [4096usize, 8192, 16384];
        for n in sizes {
            pool.give(Vec::with_capacity(n));
        }
        let (kept, bytes) = pool.kept();
        assert_eq!(kept, 2);
        assert!((4096 + 8192..16384 + 8192).contains(&bytes), "{bytes}");
        let taken: Vec<usize> = (0..3).map(|_| pool.take().capacity()).collect();
        assert!(taken[0] >= 4096 && taken[1] >= 4096, "{taken:?}");
        assert!(!taken[..2].iter().any(|&c| c >= 16384), "the third buffer entered the pool: {taken:?}");
        assert_eq!(taken[2], 0);
        assert_eq!(pool.kept(), (0, 0));
        // Empty and oversized buffers are not kept either.
        pool.give(Vec::new());
        pool.give(Vec::with_capacity(MAX_POOLED_FRAME_BYTES + 1));
        assert_eq!(pool.kept(), (0, 0));
    }

    /// The pool's size is its own constant: the limit does not change it.
    #[test]
    fn the_pool_cap_does_not_follow_the_limit() {
        assert_eq!(POOL_BUFFERS, 32);
        let pool = BufferPool::new(POOL_BUFFERS);
        for _ in 0..POOL_BUFFERS + 5 {
            pool.give(Vec::with_capacity(64));
        }
        assert_eq!(pool.kept().0, POOL_BUFFERS);
    }
}
