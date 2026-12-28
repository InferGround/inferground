//! Image input: the built-in pipeline (V4.1F; any model whose profile has
//! `vision` and no image preprocessor of its own), and the helpers the path
//! through a model's [`inferground_backend::ImagePreprocessor`] shares.
//!
//! The frontend side of the vision path ends at the resized RGB uint8 HWC
//! bytes (V4.1F vision contract, DeepInfer `image_processor.py`): fetch ->
//! decode -> any-resolution layout (`inferground-image::geometry`) -> Pillow
//! 11.3.0 `ImageOps.contain` resize (up or down; a plain copy only when the
//! contained size equals the source) -> expand the prompt's image placeholder into the
//! image span -> one [`MmInput`] per image. Padding, normalization and
//! patching run on the device.

use std::sync::Arc;

use inferground_backend::{ImageBytes, MmDtype, MmInput, MmReject, ModelProfile, MM_REJECT_MESSAGE_MAX};
use inferground_image::geometry::{compute_image_layout, GeometryParams};
use inferground_image::RgbImage;
use sha2::{Digest, Sha256};

/// Decoded images larger than this are rejected (Pillow's decompression-bomb
/// limit is 89 M pixels; 64 M keeps one request's host memory bounded).
pub const MAX_SOURCE_PIXELS: u64 = 64 << 20;

/// Encoded bytes accepted per image.
pub const MAX_ENCODED_BYTES: usize = 32 << 20;

/// Resized bytes accepted per request, all images together: 41 images of 1344x1344, the largest
/// V4.1F takes. With their base64 (4/3) they leave 32 MiB of a 320 MiB message to a worker for the
/// rest of the request; a prompt of 1 Mi token ids takes at most 8 MiB of that.
pub const MAX_REQUEST_IMAGE_BYTES: usize = 216 << 20;
const _: () = assert!(MAX_REQUEST_IMAGE_BYTES >= 40 * 1344 * 1344 * 3);
const _: () = assert!(MAX_REQUEST_IMAGE_BYTES / 3 * 4 + (32 << 20) <= 320 << 20);

/// Vision preprocessing of the served model.
pub struct VisionPipeline {
    params: GeometryParams,
    /// The single image token the chat format renders per image.
    placeholder_id: u32,
    /// First id of an expanded span (DeepInfer `mm_image_token`).
    first_id: u32,
    /// Remaining ids of an expanded span (DeepInfer `mm_image_pad_token`).
    pad_id: u32,
}

impl VisionPipeline {
    /// Build from the profile. `params` carries the geometry constants
    /// (`patch_size`, `downsample_ratio`, `max_image_tokens`, `min_pixels`,
    /// optional `max_wh_ratio`) and optionally `expanded_first_token_id` /
    /// `expanded_pad_token_id`; those default to `vocab + 2` / `vocab + 1`,
    /// the out-of-vocabulary ids DeepInfer expands to.
    pub fn from_profile(profile: &ModelProfile, vocab: u32) -> Option<Result<Self, String>> {
        let v = profile.vision.as_ref()?;
        let id = |k: &str, d: u32| v.params.get(k).and_then(|x| x.as_u64()).map(|x| x as u32).unwrap_or(d);
        Some(GeometryParams::from_json(&v.params).map(|params| Self {
            params,
            placeholder_id: v.image_token_id,
            first_id: id("expanded_first_token_id", vocab + 2),
            pad_id: id("expanded_pad_token_id", vocab + 1),
        }))
    }

    /// Placeholder token id (for the chat formatter).
    pub fn placeholder_id(&self) -> u32 {
        self.placeholder_id
    }

    /// Expand every placeholder of `input_ids` with the image at the same
    /// position of `urls`. Blocking (decode and resize): call it off the
    /// async runtime.
    pub fn process(&self, input_ids: &[u32], urls: &[String]) -> Result<(Vec<u32>, Vec<MmInput>), String> {
        self.process_within(input_ids, urls, MAX_REQUEST_IMAGE_BYTES)
    }

    /// [`Self::process`] with at most `limit` resized bytes over all images.
    fn process_within(&self, input_ids: &[u32], urls: &[String], limit: usize) -> Result<(Vec<u32>, Vec<MmInput>), String> {
        let n_placeholders = input_ids.iter().filter(|&&t| t == self.placeholder_id).count();
        if n_placeholders != urls.len() {
            return Err(format!("the prompt has {n_placeholders} image placeholders for {} images", urls.len()));
        }
        let mut out = Vec::with_capacity(input_ids.len());
        let mut mm = Vec::with_capacity(urls.len());
        let mut next = 0;
        let mut total = 0;
        for &t in input_ids {
            if t != self.placeholder_id {
                out.push(t);
                continue;
            }
            let url = &urls[next];
            next += 1;
            let bytes = fetch(url)?;
            let img = inferground_image::decode(&bytes, MAX_SOURCE_PIXELS).map_err(|e| format!("image {next}: {e}"))?;
            let (input, span) = self.prepare(img)?;
            total += input.data.len();
            if total > limit {
                return Err(format!("the images of one request may take at most {} MiB after resizing", limit >> 20));
            }
            let start = out.len() as u32;
            out.push(self.first_id);
            out.extend(std::iter::repeat_n(self.pad_id, span - 1));
            mm.push(MmInput { token_range: start..out.len() as u32, ..input });
            debug_assert_eq!(out.len() as u32 - start, span as u32);
        }
        Ok((out, mm))
    }

    /// Layout and resize of one decoded image; returns the input (without
    /// its token range) and the expanded span length.
    fn prepare(&self, img: RgbImage) -> Result<(MmInput, usize), String> {
        let (w, h) = (img.width, img.height);
        let layout = compute_image_layout(w as usize, h as usize, &self.params);
        let (tw, th) = layout.resize_target();
        // Pillow 11.3.0 `ImageOps.contain` resizes both up and down to the
        // largest aspect-preserving size inside the target and only copies
        // when that size equals the source; `prepare` implements exactly that
        // (measured by v41f-serve-prep). The delivered size can be a few
        // pixels short of the target in one dimension; the device pads it.
        let resized = inferground_image::prepare(&img, (tw as u32, th as u32), false).map_err(|e| e.to_string())?;
        let hash = {
            let mut s = String::with_capacity(64);
            for b in Sha256::digest(&resized.data) {
                use std::fmt::Write as _;
                let _ = write!(s, "{b:02x}");
            }
            s
        };
        let input = MmInput {
            shape: vec![resized.height, resized.width, 3],
            dtype: MmDtype::U8,
            data: Arc::new(resized.data),
            token_range: 0..0,
            orig_size: [w, h],
            hash,
        };
        Ok((input, layout.num_tokens))
    }
}

/// Bytes of an image URL. Data URLs (`data:image/...;base64,...`) are
/// supported; remote URLs are refused rather than fetched by the server.
pub fn fetch(url: &str) -> Result<Vec<u8>, String> {
    use base64::Engine as _;
    let Some(rest) = url.strip_prefix("data:") else {
        return Err("only data URLs (data:image/...;base64,...) are accepted for images".into());
    };
    let (meta, payload) = rest.split_once(',').ok_or("malformed data URL")?;
    if !meta.ends_with(";base64") {
        return Err("data URLs must be base64-encoded".into());
    }
    if payload.len() > MAX_ENCODED_BYTES / 3 * 4 + 4 {
        return Err(format!("image larger than {} MiB", MAX_ENCODED_BYTES >> 20));
    }
    base64::engine::general_purpose::STANDARD
        .decode(payload.trim())
        .map_err(|e| format!("invalid base64 in data URL: {e}"))
}

/// An image URL as an [`ImageBytes`] for a model's own preprocessor: the
/// same data-URL rules and size limit as [`fetch`], plus the media type the
/// URL names.
pub fn fetch_image(url: &str) -> Result<ImageBytes, String> {
    let bytes = fetch(url)?;
    let media_type = url
        .strip_prefix("data:")
        .and_then(|rest| rest.split([';', ',']).next())
        .filter(|t| !t.is_empty())
        .map(str::to_owned);
    Ok(ImageBytes { bytes, media_type })
}

/// A preprocessor's refusal as sent to the client: control characters
/// dropped, at most [`MM_REJECT_MESSAGE_MAX`] bytes (cut on a character
/// boundary).
pub fn client_message(reject: &MmReject) -> String {
    let mut out = String::new();
    for c in reject.to_string().chars().filter(|c| !c.is_control()) {
        if out.len() + c.len_utf8() > MM_REJECT_MESSAGE_MAX {
            break;
        }
        out.push(c);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use inferground_backend::{ConfigTable, VisionSpec};

    const PNG: &[u8] = include_bytes!("../../../inferground-image/tests/fixtures/rgba8.png");

    fn profile() -> ModelProfile {
        ModelProfile {
            served_name: "m".into(),
            tokenizer: Default::default(),
            eos_token_ids: vec![],
            default_sampling: Default::default(),
            tool_parser: None,
            reasoning_parser: None,
            vision: Some(VisionSpec {
                processor: "any-resolution".into(),
                image_token_id: 7,
                params: serde_json::json!({"patch_size": 14, "downsample_ratio": 3, "max_image_tokens": 1024, "min_pixels": 295936}),
            }),
            max_model_len: 1 << 16,
            sched_defaults: ConfigTable::new(),
            default_max_queued_requests: 1,
            default_kv_host_cache_bytes: 0,
        }
    }

    fn data_url(bytes: &[u8]) -> String {
        use base64::Engine as _;
        format!("data:image/png;base64,{}", base64::engine::general_purpose::STANDARD.encode(bytes))
    }

    #[test]
    fn expands_placeholders_and_builds_inputs() {
        let v = VisionPipeline::from_profile(&profile(), 1000).unwrap().unwrap();
        let ids = [1, 7, 2, 7, 3];
        let (out, mm) = v.process(&ids, &[data_url(PNG), data_url(PNG)]).unwrap();
        assert_eq!(mm.len(), 2);
        // 53x37 is raised to the min_pixels target and Pillow 11.3.0 contain
        // enlarges it to the largest aspect-preserving size inside it.
        let layout = compute_image_layout(53, 37, &v.params);
        let (cw, ch) = layout.contained_size(53, 37);
        assert!(cw > 53 && ch > 37, "contain upscales on the pin: {cw}x{ch}");
        assert_eq!(mm[0].shape, vec![ch as u32, cw as u32, 3]);
        assert_eq!(mm[0].orig_size, [53, 37]);
        assert_eq!(mm[0].data.len(), cw * ch * 3);
        let span = layout.num_tokens as u32;
        assert_eq!(mm[0].token_range, 1..1 + span);
        assert_eq!(mm[1].token_range, 2 + span..2 + 2 * span);
        assert_eq!(out.len(), 3 + 2 * span as usize);
        assert_eq!((out[0], out[1], out[2], out[span as usize]), (1, 1002, 1001, 1001));
        assert_eq!(out[1 + span as usize], 2);
        assert_eq!(*out.last().unwrap(), 3);
        assert_eq!(mm[0].hash, mm[1].hash);
        assert_eq!(mm[0].hash.len(), 64);
    }

    /// The number of images is not limited, their resized bytes together are.
    #[test]
    fn the_images_of_a_request_are_bounded_together() {
        let v = VisionPipeline::from_profile(&profile(), 1000).unwrap().unwrap();
        let one = v.process(&[7], &[data_url(PNG)]).unwrap().1[0].data.len();
        let request = |n: usize| v.process_within(&vec![7; n], &vec![data_url(PNG); n], 3 * one);
        assert_eq!(request(3).unwrap().1.len(), 3);
        assert!(request(4).unwrap_err().contains("after resizing"));
    }

    #[test]
    fn rejects_mismatch_and_non_data_urls() {
        let v = VisionPipeline::from_profile(&profile(), 1000).unwrap().unwrap();
        assert!(v.process(&[7, 7], &[data_url(PNG)]).unwrap_err().contains("2 image placeholders"));
        assert!(v.process(&[7], &["https://example.com/a.png".into()]).unwrap_err().contains("only data URLs"));
        assert!(fetch("data:image/png,abc").unwrap_err().contains("base64"));
        assert!(v.process(&[7], &[data_url(b"not an image")]).is_err());
    }
}
