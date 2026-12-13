//! G2b: the host side of one fl2va request (output), in SGLang 0.5.23's stage order, from the admitted request
//! and its key-frame bytes to everything the device stages need. Each part is a gated function of its own;
//! this module only composes them:
//!   key frames   sgl_image::prepare_fl2va_keyframes (decode + EXIF, first stretched, others cover-cropped; C-b)
//!   Qwen inputs  sgl_image::qwen_pixel_values (pixel_values fp32 [S, 1536], image_grid_thw; C-b), bf16 on upload
//!   presentation `minimax_h3_multi_image_presentation`: per key frame "<Picture i>: " (text, tag 1) +
//!                vision_start + N x image_pad + vision_end (tag 0), then the prompt (tag 1)
//!   MRoPE        sgl_mrope::rope_index (3-D positions [3][L]; A3)
//!   cache key    sgl_serve::cache_key_fl2va (ids, mask, positions, bf16 pixels, grid)
//!   VAE input    sgl_vae_enc::preprocess per key frame (the prepared canvases; A2)
//!   layout       sgl_prep::packed_sequence_cond + the presentation's text tags, local layout (C-b)
//!   noise        target rows sgl_noise::initial_rows(seed) (t2va's); the cond rows come after the VAE encode:
//!                [`Fl2vaHost::set_cond_rows`] mixes them with sgl_noise::imgvid_cond_noise_aug_rows(seed) (C-b)
//!   timesteps    sgl_loop::plan_steps_cond with the request's imgvid noise aug (default 0.999)
//! The entries use the names of `sgl_prep::prepare` (the loop's `set_request` reads them), plus
//! `prep.imgvid_cond` (the noise aug, f64) and `lay.img_out_pos` = img_pos[cond_rows..] (the target rows).
//! English-only code.

use std::collections::BTreeMap;

use crate::sgl_image as si;
use crate::sgl_prep::{Geometry, KeyframeCond, Packed, Prepared, Request};

/// `<|vision_start|>`, `<|vision_end|>`, `<|image_pad|>` of the Qwen3-VL tokenizer.
pub const VISION_START_ID: u32 = 151652;
pub const VISION_END_ID: u32 = 151653;
pub const IMAGE_PAD_ID: u32 = 151655;
/// `MINIMAX_H3_IMGVID_COND_TIMESTEP`: the noise aug when the request gives none.
pub const DEFAULT_IMGVID_NOISE_AUG: f64 = 0.999;

/// `minimax_h3_multi_image_presentation(tokenizer, prompt, image_token_counts)` -> (ids, text_token_tags).
/// `label_ids(i)` tokenizes "<Picture i>: " (add_special_tokens=False).
pub fn multi_image_presentation(label_ids: &dyn Fn(usize) -> Result<Vec<u32>, String>, prompt_ids: &[u32],
                                image_token_counts: &[usize]) -> Result<(Vec<u32>, Vec<i64>), String> {
    if image_token_counts.is_empty() {
        return Err("image_token_counts must be non-empty".into());
    }
    if prompt_ids.is_empty() {
        return Err("prompt must be non-empty".into());
    }
    let (mut ids, mut tags) = (Vec::new(), Vec::new());
    for (k, &count) in image_token_counts.iter().enumerate() {
        if count == 0 {
            return Err("image_token_count must be positive".into());
        }
        let label = label_ids(k + 1)?;
        tags.extend(std::iter::repeat_n(1i64, label.len()));
        ids.extend(label);
        ids.push(VISION_START_ID);
        ids.extend(std::iter::repeat_n(IMAGE_PAD_ID, count));
        ids.push(VISION_END_ID);
        tags.extend(std::iter::repeat_n(0i64, count + 2));
    }
    ids.extend_from_slice(prompt_ids);
    tags.extend(std::iter::repeat_n(1i64, prompt_ids.len()));
    Ok((ids, tags))
}

/// What the request's key frames are: semantic frame indices in request order ([0], [-1] or [0, -1]).
pub struct KeyframeSet<'a> {
    pub frame_indices: &'a [i64],
    /// the bytes of each key frame, in the same order (as `sgl_front::reload_keyframes` returns them)
    pub files: &'a [Vec<u8>],
}

/// The host part of one fl2va output on one rank.
pub struct Fl2vaHost {
    /// the request preparation in `sgl_prep::prepare`'s entry names (target initial rows only until
    /// [`Fl2vaHost::set_cond_rows`] puts the cond rows in front)
    pub prep: Prepared,
    pub packed: Packed,
    /// presentation ids (the encoder input) and their AdaLN text tags
    pub ids: Vec<u32>,
    pub tags: Vec<i64>,
    /// MRoPE positions [3][L]
    pub positions: [Vec<i64>; 3],
    /// pixel_values fp32 [S, 1536] (the processor's output), as the encoder sees them (bf16 bits), and the grid
    pub pixel_f32: Vec<f32>,
    pub pixel_bf16: Vec<u16>,
    pub grid: Vec<[i64; 3]>,
    pub vision: crate::sgl_vision::Geom,
    /// the prepared canvases as RGB (VAE encoder input after sgl_vae_enc::preprocess)
    pub canvases: Vec<si::RgbImage>,
    /// per key frame (latent_t = 1, latent_h, latent_w) in packed order
    pub cond_shapes: Vec<(usize, usize, usize)>,
    pub noise_aug: f64,
    pub seed: u64,
    /// target video rows [nv, 96] (the request seed's noise); `prep` holds [cond | target] after set_cond_rows
    target_rows: Vec<f32>,
}

fn le_i64(v: &[i64]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}

fn le_f32(v: &[f32]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}

/// Everything before the encoders for output `req` (seed = that output's seed) of an fl2va job on `g`.
#[allow(clippy::too_many_arguments)]
pub fn prepare_host(req: &Request, g: &Geometry, kf: &KeyframeSet, noise_aug: Option<f64>,
                    tok: &inferground_hf_tokenizer::HfTokenizer, libs: &si::Libs, world: usize, rank: usize)
                    -> Result<Fl2vaHost, String> {
    if kf.files.len() != kf.frame_indices.len() || kf.files.is_empty() {
        return Err(format!("{} key frame files for {} conditions", kf.files.len(), kf.frame_indices.len()));
    }
    let (w, h) = (g.width as usize, g.height as usize);
    // key frames -> canvases (the same images feed Qwen and the VAE encoder)
    let files: Vec<&[u8]> = kf.files.iter().map(|f| f.as_slice()).collect();
    let canvases = si::prepare_fl2va_keyframes(&files, w, h, libs).map_err(|e| format!("key frames: {e:?}"))?;
    let refs: Vec<&si::RgbImage> = canvases.iter().collect();
    let qv = si::qwen_pixel_values(&refs).map_err(|e| format!("Qwen image processor: {e:?}"))?;
    let counts: Vec<usize> = qv.image_grid_thw.iter().map(|g| (g[0] * g[1] * g[2]) as usize / 4).collect();
    // presentation
    let prompt_ids = crate::sgl_prep::tokenize(tok, &req.prompt)?;
    let label = |i: usize| tok.encode(&format!("<Picture {i}>: "), false).map_err(|e| e.to_string());
    let (ids, tags) = multi_image_presentation(&label, &prompt_ids, &counts)?;
    let ids64: Vec<i64> = ids.iter().map(|&v| v as i64).collect();
    let positions = crate::sgl_mrope::rope_index(&crate::sgl_mrope::H3_MROPE, &ids64, Some(&qv.image_grid_thw), None)?
        .ok_or("rope_index returned no positions for an image request")?;
    let grid_us: Vec<[usize; 3]> = qv.image_grid_thw.iter().map(|g| [g[0] as usize, g[1] as usize, g[2] as usize]).collect();
    let vision = crate::sgl_vision::Geom::new(&grid_us)?;
    let pixel_bf16 = crate::sgl_vision::pixels_bf16(&qv.pixel_values);
    // packed layout with the key-frame cond rows
    let (lt, lh, lw, at) =
        (g.video_latent_t as usize, g.latent_h as usize, g.latent_w as usize, g.audio_latent_t as usize);
    let cond = KeyframeCond { indices: kf.frame_indices, frame_count: g.frame_count as usize };
    let mut p = crate::sgl_prep::packed_sequence_cond(ids.len(), lt, lh, lw, at, Some(cond))?;
    p.set_text_tags(&tags)?;
    let l = crate::sgl_prep::local_layout(&p, world, rank)?;
    let (target, audio) = crate::sgl_noise::initial_rows(req.seed, lt, lh, lw, at);
    let aug = noise_aug.unwrap_or(DEFAULT_IMGVID_NOISE_AUG);
    let mut e = BTreeMap::new();
    e.insert("lay.tags".into(), le_i64(&l.block_tags));
    e.insert("lay.img_pos".into(), le_i64(&p.img_pos));
    e.insert("lay.audio_pos".into(), le_i64(&p.audio_pos));
    e.insert("lay.text_pos".into(), le_i64(&p.text_pos));
    e.insert("lay.img_out_pos".into(), le_i64(&p.img_pos[p.cond_rows..])); // img_pos[update_mask]
    e.insert("lay.img_global".into(), le_i64(&l.img_global));
    e.insert("lay.img_row".into(), le_i64(&l.img_row));
    e.insert("lay.audio_global".into(), le_i64(&l.audio_global));
    e.insert("lay.audio_row".into(), le_i64(&l.audio_row));
    e.insert("lay.cu".into(), p.cu.iter().flat_map(|x| x.to_le_bytes()).collect());
    e.insert("lay.positions".into(), le_i64(&(0..l.rows as i64).collect::<Vec<_>>()));
    e.insert("lat.initial.audio".into(), le_f32(&audio));
    e.insert("prep.img_position_ids".into(), le_f32(&p.position_ids));
    e.insert("prep.update_mask".into(), p.update_mask().iter().map(|&b| b as u8).collect());
    e.insert("prep.imgvid_cond".into(), aug.to_le_bytes().to_vec());
    let tl = ids.len() as i32;
    e.insert("prep.refiner_cu".into(), [0i32, tl, tl].iter().flat_map(|x| x.to_le_bytes()).collect());
    let prep = Prepared {
        geometry: *g,
        token_ids: ids.clone(),
        sigmas_video: crate::sgl_request::time_shift_sigmas(req.steps, req.flow_shift),
        sigmas_audio: crate::sgl_request::time_shift_sigmas(req.steps, req.audio_flow_shift),
        entries: e,
    };
    let cond_shapes = vec![(1usize, lh, lw); kf.files.len()];
    Ok(Fl2vaHost {
        prep, packed: p, ids, tags, positions, pixel_bf16, pixel_f32: qv.pixel_values, grid: qv.image_grid_thw, vision, canvases, cond_shapes,
        noise_aug: aug, seed: req.seed, target_rows: target,
    })
}

impl Fl2vaHost {
    /// The conditioning-cache key of this request's encoder call on `cuda:<device>`.
    pub fn cache_key(&self, device: usize) -> Result<String, String> {
        let px: Vec<u8> = self.pixel_bf16.iter().flat_map(|v| v.to_le_bytes()).collect();
        let inputs = crate::sgl_serve::Fl2vaKeyInputs {
            pixel_bf16: &px,
            patches: self.vision.patches,
            grid_thw: &self.grid,
            positions: &self.positions,
        };
        crate::sgl_serve::cache_key_fl2va(&self.ids, &inputs, device)
    }

    /// Rows of the cond segment (all key frames).
    pub fn cond_rows(&self) -> usize {
        self.packed.cond_rows
    }

    /// The VAE encoder input of key frame `k` (f32 [3, H, W]).
    pub fn vae_input(&self, k: usize) -> Result<Vec<f32>, String> {
        let c = self.canvases.get(k).ok_or(format!("no key frame {k}"))?;
        crate::sgl_vae_enc::preprocess(&c.data, c.width, c.height)
    }

    /// After the VAE encode: `clean` = the key frames' cond rows [cond_rows, 96] fp32 in packed order
    /// (`minimax_h3_encode_keyframe_cond_rows`, concatenated). Applies the noise aug and writes the initial
    /// image rows [cond | target] (`_expand_initial_rows`: cond rows where update_mask is False).
    pub fn set_cond_rows(&mut self, clean: &[f32]) -> Result<Vec<f32>, String> {
        if clean.len() != self.packed.cond_rows * 96 {
            return Err(format!("cond rows: {} values, want {} x 96", clean.len(), self.packed.cond_rows));
        }
        let lt = self.prep.geometry.video_latent_t as usize;
        let aug = crate::sgl_noise::imgvid_cond_noise_aug_rows(clean, &self.cond_shapes, lt, self.seed, self.noise_aug)?;
        let mut rows = aug.clone();
        rows.extend_from_slice(&self.target_rows);
        self.prep.entries.insert("lat.initial.video".into(), le_f32(&rows));
        Ok(aug)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn presentation_layout() {
        let label = |i: usize| Ok(vec![21604, 3826, 220, 15 + i as u32, 26818, 220]);
        let (ids, tags) = multi_image_presentation(&label, &[100, 101], &[3, 2]).unwrap();
        assert_eq!(ids, vec![21604, 3826, 220, 16, 26818, 220, VISION_START_ID, IMAGE_PAD_ID, IMAGE_PAD_ID, IMAGE_PAD_ID,
                             VISION_END_ID, 21604, 3826, 220, 17, 26818, 220, VISION_START_ID, IMAGE_PAD_ID, IMAGE_PAD_ID,
                             VISION_END_ID, 100, 101]);
        assert_eq!(tags, [vec![1i64; 6], vec![0; 5], vec![1; 6], vec![0; 4], vec![1; 2]].concat());
        assert_eq!(ids.len() - 2, 2 * crate::sgl_encoder::FL2VA_TAG_ROWS + 5);
        assert!(multi_image_presentation(&label, &[1], &[]).is_err());
        assert!(multi_image_presentation(&label, &[1], &[0]).is_err());
        assert!(multi_image_presentation(&label, &[], &[1]).is_err());
    }
}
