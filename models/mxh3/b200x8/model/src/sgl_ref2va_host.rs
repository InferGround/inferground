//! R3 G8a-3: the host side of one ref2va request (output), in SGLang 0.5.23's stage order, from what rank 0 hands
//! every rank to everything the device stages need. Each part is a gated function of its own (C-b unless noted);
//! this module only composes them:
//!   key frames   sgl_image::prepare_fl2va_keyframes (`minimax_h3_prepared_keyframes`, shared with fl2va); guide
//!                latents only, Qwen never sees them (text_encoding.py:376-390)
//!   images       sgl_ref2va::prepare_reference_image at the admitted shape (reference_encoding.py:891-960)
//!   videos       sgl_ref2va::decode_reference_video_frames: one ffmpeg pass to the admitted shape, at most the
//!                target's frame count (reference_encoding.py:802-889)
//!   audio        sgl_ref2va::load_reference_waveform_32k (ffmpeg + Resample) for every audio-bearing condition;
//!                a plain video without a soundtrack is a zero-length audio entry (audio_encoding.py:175-200)
//!   Qwen inputs  sgl_image::qwen_pixel_values (all reference images, one call), per video the strided sample
//!                (sgl_ref2va::qwen_video_sample) through sgl_image::qwen_video_pixel_values (text_encoding.py:480-545)
//!   presentation sgl_ref2va::ref2va_presentation (labels in request order; a video's Audio label first when it
//!                carries a soundtrack)
//!   MRoPE        sgl_mrope::rope_index with the image and video grids (A3)
//!   layout       sgl_prep::packed_sequence_ref2va + the presentation's text tags (`_build_packed_layout`)
//!   noise        target rows sgl_noise::initial_rows(seed); after the encoders, [`Ref2vaHost::set_cond_rows`]
//!                (key frames, then the reference images / videos in request order) and
//!                [`Ref2vaHost::set_audio_rows`] apply `_apply_condition_noise_aug` and write the initial rows
//!                ([cond | target] video, [reference | target] audio: both masks are prefixes)
//!   timesteps    sgl_loop::plan_steps_ref2va with the imgvid / audio-reference noise aug (default 0.999 / 1.0)
//! The latent lengths of the reference blocks are known on the host: a reference video of n decoded frames keeps
//! the first 17k + 5 (k = (n - 5) // 17 >= 1, `get_suitable_video_length`) and encodes to 5k + 2 latents
//! (`encode_temporal`: k + 1 clips of 17, the last padded with its final frame, 3 tokens dropped); a waveform of n
//! samples at 32 kHz encodes to ceil(n / 800) latents (`DacAudioVAE.preprocess`).
//! English-only code.

use std::borrow::Cow;
use std::collections::BTreeMap;

use crate::sgl_image as si;
use crate::sgl_prep::{Geometry, KeyframeCond, Packed, Prepared, RefBlock, Request};
use crate::sgl_ref2va::{AudioChain, PresCond};
use crate::sgl_audio_share::SharedAudios;
use crate::sgl_video_share::{Mapped, SharedVideos};

/// The frames the VAE encodes: owned bytes (this process decoded the video) or the first `len` bytes of the shared
/// memfd mapping (G8b P1a: read in place, no per-rank copy; SGLang's video encoder reads the shared RGB array).
pub enum FrameBytes {
    Owned(Vec<u8>),
    Shared(std::sync::Arc<Mapped>, usize),
}

impl Default for FrameBytes {
    fn default() -> Self {
        FrameBytes::Owned(Vec::new())
    }
}

impl std::ops::Deref for FrameBytes {
    type Target = [u8];
    fn deref(&self) -> &[u8] {
        match self {
            FrameBytes::Owned(v) => v,
            FrameBytes::Shared(m, len) => &m.bytes()[..*len],
        }
    }
}

impl FrameBytes {
    /// The bytes as an owned vector (a copy for the shared form).
    pub fn into_vec(self) -> Vec<u8> {
        match self {
            FrameBytes::Owned(v) => v,
            FrameBytes::Shared(m, len) => m.bytes()[..len].to_vec(),
        }
    }
}

/// `MINIMAX_H3_IMGVID_COND_TIMESTEP` / `MINIMAX_H3_AUDIO_REF_COND_TIMESTEP` (denoise_loop.py:31-32): the noise
/// aug when the request gives none.
pub const DEFAULT_IMGVID_NOISE_AUG: f64 = 0.999;
pub const DEFAULT_AUDIO_NOISE_AUG: f64 = 1.0;
/// The video VAE's temporal grouping (Ref2VA video_vae/config.json: clip 17, token drop 3; vae_ratio_t 4).
pub const VAE_CLIP: usize = 17;
pub const VAE_TOKENS_PER_CLIP: usize = 5;
pub const VAE_TOKEN_DROP: usize = 3;
/// frame_overlap = token_overlap * ratio_t - frame_pre_padding = 2 * 4 - 3
pub const VAE_FRAME_OVERLAP: usize = 5;
/// The video VAE's spatial ratio times the DiT patch: latent_h = height // 16 (visual_encoding.py:352-353).
pub const LATENT_DIV: i64 = 16;
/// Audio VAE hop at 32 kHz.
pub const AUDIO_HOP: usize = 800;

/// `get_suitable_video_length` (trim, chunk granularity): the frames the VAE keeps of `n` decoded ones.
/// SGLang raises when fewer than 22 frames are available.
pub fn video_used_frames(n: usize) -> Result<usize, String> {
    let k = n.saturating_sub(VAE_FRAME_OVERLAP) / VAE_CLIP;
    let target = k.max(1) * VAE_CLIP + VAE_FRAME_OVERLAP;
    if target > n {
        return Err(format!("Cannot trim {n} frames to valid length {target}: not enough frames (granularity=chunk)"));
    }
    Ok(target)
}

/// The latent length of a reference video of `n` decoded frames (5k + 2).
pub fn video_latent_t(n: usize) -> Result<usize, String> {
    let used = video_used_frames(n)?;
    let clips = used.div_ceil(VAE_CLIP);
    Ok(clips * VAE_TOKENS_PER_CLIP - VAE_TOKEN_DROP)
}

/// The latent length of a 32 kHz waveform of `n` samples per channel.
pub fn audio_latent_t(n: usize) -> usize {
    n.div_ceil(AUDIO_HOP)
}

fn hex(b: &[u8]) -> String {
    const D: &[u8; 16] = b"0123456789abcdef";
    let mut s = String::with_capacity(b.len() * 2);
    for &x in b {
        s.push(D[(x >> 4) as usize] as char);
        s.push(D[(x & 15) as usize] as char);
    }
    s
}

fn unhex(s: &str) -> Result<Vec<u8>, String> {
    let v = |c: u8| -> Result<u8, String> {
        match c {
            b'0'..=b'9' => Ok(c - b'0'),
            b'a'..=b'f' => Ok(c - b'a' + 10),
            _ => Err("bad hex in the ref2va run".into()),
        }
    };
    let b = s.as_bytes();
    if b.len() % 2 != 0 {
        return Err("odd hex length in the ref2va run".into());
    }
    b.chunks_exact(2).map(|c| Ok(v(c[0])? << 4 | v(c[1])?)).collect()
}

/// One condition as rank 0 hands it to every rank (the pre-queue's facts, nothing re-probed).
#[derive(Clone, Debug, PartialEq)]
pub struct RunCond {
    pub index: usize,
    /// image.target_canvas | image.reference_preserve | audio | video.reference_preserve |
    /// video_audio.reference_preserve
    pub chain: String,
    /// key frames: the semantic frame index (0 or -1)
    pub frame_index: Option<i64>,
    pub start_time_seconds: f64,
    /// the admitted (width, height) of an image / video (0, 0 for audio)
    pub width: i64,
    pub height: i64,
    /// the probe's has_audio (media) and audio sample rate (pure audio)
    pub has_audio: bool,
    pub sample_rate: Option<u32>,
    /// image bytes as the job reads them, or the localized media path
    pub bytes: Option<Vec<u8>>,
    pub path: Option<String>,
}

/// What rank 0 hands every rank for one ref2va output.
#[derive(Clone, Debug, PartialEq)]
pub struct Ref2vaRun {
    pub canvas: (i64, i64),
    pub frame_count: i64,
    pub conds: Vec<RunCond>,
}

impl Ref2vaRun {
    /// From the pre-queue result (rank 0, at POST).
    pub fn from_pre(pre: &crate::sgl_front::ref2va::Ref2vaPre) -> Result<Ref2vaRun, String> {
        use crate::sgl_front::ref2va::Probed;
        let mut conds = Vec::with_capacity(pre.conditions.len());
        for ((c, p), shape) in pre.conditions.iter().zip(&pre.probed).zip(&pre.shapes) {
            let (w, h) = shape.unwrap_or((0, 0));
            let (bytes, path, has_audio, sample_rate) = match p {
                Probed::Image { bytes, .. } => (Some(bytes.clone()), None, false, None),
                Probed::Media { path, facts, .. } => {
                    (None, Some(path.to_string_lossy().into_owned()), facts.has_audio,
                     facts.audio_sample_rate.map(|r| r as u32))
                }
            };
            conds.push(RunCond {
                index: c.condition_index, chain: c.material_chain().to_string(), frame_index: c.frame_index,
                start_time_seconds: c.start_time_seconds, width: w, height: h, has_audio, sample_rate, bytes, path,
            });
        }
        Ok(Ref2vaRun { canvas: pre.canvas, frame_count: pre.frame_count, conds })
    }

    pub fn to_value(&self) -> serde_json::Value {
        serde_json::json!({
            "canvas": [self.canvas.0, self.canvas.1],
            "frame_count": self.frame_count,
            "conds": self.conds.iter().map(|c| serde_json::json!({
                "index": c.index, "chain": c.chain, "frame_index": c.frame_index,
                // the exact f64 bits (no decimal round trip)
                "start_bits": c.start_time_seconds.to_bits(),
                "width": c.width, "height": c.height, "has_audio": c.has_audio, "sample_rate": c.sample_rate,
                "bytes": c.bytes.as_ref().map(|b| hex(b)), "path": c.path,
            })).collect::<Vec<_>>(),
        })
    }

    pub fn from_value(v: &serde_json::Value) -> Result<Ref2vaRun, String> {
        let i = |x: &serde_json::Value, k: &str| x[k].as_i64().ok_or(format!("ref2va run: bad {k}"));
        let canvas = (v["canvas"][0].as_i64().ok_or("ref2va run: bad canvas")?,
                      v["canvas"][1].as_i64().ok_or("ref2va run: bad canvas")?);
        let mut conds = Vec::new();
        for c in v["conds"].as_array().ok_or("ref2va run: no conds")? {
            conds.push(RunCond {
                index: i(c, "index")? as usize,
                chain: c["chain"].as_str().ok_or("ref2va run: bad chain")?.to_string(),
                frame_index: c["frame_index"].as_i64(),
                start_time_seconds: f64::from_bits(c["start_bits"].as_u64().ok_or("ref2va run: bad start")?),
                width: i(c, "width")?,
                height: i(c, "height")?,
                has_audio: c["has_audio"].as_bool().ok_or("ref2va run: bad has_audio")?,
                sample_rate: c["sample_rate"].as_u64().map(|r| r as u32),
                bytes: c["bytes"].as_str().map(unhex).transpose()?,
                path: c["path"].as_str().map(str::to_string),
            });
        }
        Ok(Ref2vaRun { canvas, frame_count: i(v, "frame_count")?, conds })
    }
}

/// One decoded reference video: the frames the VAE encodes (the first `used` of the decoded ones, RGB24
/// [used, h, w, 3]) and its block.
pub struct RefVideo {
    pub index: usize,
    pub width: usize,
    pub height: usize,
    pub decoded: usize,
    pub frames: FrameBytes,
    pub used: usize,
    pub latent_t: usize,
}

/// One audio-bearing condition (pure audio or a video soundtrack): the 32 kHz waveform [2, n] channel major
/// (empty for a silent plain video, T = 0).
pub struct RefAudio {
    pub index: usize,
    pub wave: Vec<f32>,
    pub n: usize,
    pub t: usize,
}

/// The host part of one ref2va output on one rank.
pub struct Ref2vaHost {
    /// the request preparation in `sgl_prep::prepare`'s entry names (target rows only until
    /// [`Ref2vaHost::set_cond_rows`] / [`Ref2vaHost::set_audio_rows`])
    pub prep: Prepared,
    pub packed: Packed,
    pub refs: Vec<RefBlock>,
    /// presentation ids (the encoder input) and their AdaLN text tags
    pub ids: Vec<u32>,
    pub tags: Vec<i64>,
    /// MRoPE positions [3][L]
    pub positions: [Vec<i64>; 3],
    /// Qwen inputs: images (one call) and videos (one call), as the processor returns them and as bf16 bits
    pub image_px: Vec<f32>,
    pub image_px_bf16: Vec<u16>,
    pub image_grid: Vec<[i64; 3]>,
    pub image_geom: Option<crate::sgl_vision::Geom>,
    pub video_px: Vec<f32>,
    pub video_px_bf16: Vec<u16>,
    pub video_grid: Vec<[i64; 3]>,
    pub video_geom: Option<crate::sgl_vision::Geom>,
    /// visual-condition encoder inputs in packed order: key-frame canvases, then reference images / videos in
    /// request order
    pub keyframes: Vec<si::RgbImage>,
    pub ref_images: Vec<(usize, si::RgbImage)>,
    pub ref_videos: Vec<RefVideo>,
    /// audio-bearing conditions in request order
    pub ref_audios: Vec<RefAudio>,
    /// (latent_t, latent_h, latent_w) per visual condition in packed order (`_imgvid_condition_shapes`)
    pub cond_shapes: Vec<(usize, usize, usize)>,
    /// latent T per audio-bearing condition with T > 0 (`_condition_audio_lengths`)
    pub audio_ts: Vec<usize>,
    pub imgvid_noise_aug: f64,
    pub audio_noise_aug: f64,
    pub seed: u64,
    target_video: Vec<f32>,
    target_audio: Vec<f32>,
    /// the noise-augmented condition rows once set
    cond_set: bool,
    audio_set: bool,
}

/// G8b P1 diagnosis: `IG_MXH3_PREP_TRACE=1` prints `PREP_TRACE <phase> ms=<wall ms>` to stderr for each phase of
/// `prepare_host` (off by default; outputs unchanged).
/// `PREP_TRACE <phase> ms=` lines on stderr when IG_MXH3_PREP_TRACE=1 (diagnosis only; outputs unchanged).
pub struct Trace(Option<std::time::Instant>);

impl Trace {
    pub fn new() -> Self {
        Trace(std::env::var_os("IG_MXH3_PREP_TRACE").filter(|v| v == "1").map(|_| std::time::Instant::now()))
    }

    pub fn mark(&mut self, phase: &str) {
        if let Some(t) = self.0.as_mut() {
            eprintln!("PREP_TRACE {phase} ms={:.1}", t.elapsed().as_secs_f64() * 1e3);
            *t = std::time::Instant::now();
        }
    }
}

impl Default for Trace {
    fn default() -> Self {
        Trace::new()
    }
}

fn le_i64(v: &[i64]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}

fn le_f32(v: &[f32]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}

/// Where the materials come from: the ffmpeg program and the Pillow libraries (key frames and images).
pub struct Tools<'a> {
    pub ffmpeg: &'a str,
    pub libs: &'a si::Libs,
}

/// The media decode of one condition list (no tokenizer, no layout), in request order: key frames (semantic
/// index, bytes), reference images at their admitted shape, reference videos (each with its full decode: the
/// Qwen sample reads frames past the VAE trim) and the audio-bearing conditions.
/// `shared` (the server, G8b): the reference videos rank 0 decoded once into memfds and every rank mapped
/// (`sgl_video_share`); a video condition missing from it is an error. None: this process runs ffmpeg itself.
/// `audios` (the server, G8b): every audio-bearing condition's sample count from rank 0 (`sgl_audio_share`), with
/// the waveform on rank 0 only; a condition missing from it is an error. None: this process decodes the audio.
#[allow(clippy::type_complexity)]
fn decode_materials<'s>(run: &Ref2vaRun, tools: &Tools, shared: Option<&'s SharedVideos>,
                        audios: Option<&SharedAudios>)
                        -> Result<(Vec<(i64, Vec<u8>)>, Vec<(usize, si::RgbImage)>,
                                   Vec<(RefVideo, Cow<'s, [u8]>, Option<std::sync::Arc<Mapped>>)>, Vec<RefAudio>),
                                  String> {
    let fc = run.frame_count;
    let fps = crate::sgl_prep::FPS;
    let max_dur = crate::sgl_ref2va::reference_audio_max_duration(fc, fps);
    let target_frames = crate::sgl_ref2va::reference_video_target_frames(fc as f64 / fps as f64, fps);
    let (mut kf, mut imgs, mut vids, mut auds) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
    let mut tr = Trace::new();
    for c in &run.conds {
        let label = format!("conditions[{}]", c.index);
        let path = || c.path.as_deref().ok_or(format!("{label}: no material path"));
        match c.chain.as_str() {
            "image.target_canvas" => {
                let fi = c.frame_index.ok_or(format!("{label}: key frame without frame_index"))?;
                kf.push((fi, c.bytes.clone().ok_or(format!("{label}: no image bytes"))?));
            }
            "image.reference_preserve" => {
                let b = c.bytes.as_ref().ok_or(format!("{label}: no image bytes"))?;
                imgs.push((c.index, crate::sgl_ref2va::prepare_reference_image(b, tools.libs, c.width, c.height)?));
            }
            "audio" => {
                let (wave, n) = condition_audio(c, tools, max_dur, audios)?;
                auds.push(RefAudio { index: c.index, t: audio_latent_t(n), wave, n });
            }
            chain @ ("video.reference_preserve" | "video_audio.reference_preserve") => {
                let (frames, n, map) = match shared {
                    None => {
                        let (f, n) = crate::sgl_ref2va::decode_reference_video_frames(
                            tools.ffmpeg, path()?, c.width, c.height, target_frames, fps as f64, c.start_time_seconds)?;
                        (Cow::Owned(f), n, None)
                    }
                    Some(sv) => {
                        let b = sv.get(c.index).ok_or(format!("{label}: no shared decode of this reference video"))?;
                        (Cow::Borrowed(b), crate::sgl_ref2va::reference_video_frame_count(b.len(), c.width, c.height,
                                                                                         path()?)?,
                         sv.get_shared(c.index))
                    }
                };
                let used = video_used_frames(n)?;
                let latent_t = video_latent_t(n)?;
                // `video_audio` is a promise of a soundtrack (fail-closed in the audio stage); a plain video
                // contributes audio only when its probe found a stream (a zero-length entry otherwise)
                if chain == "video_audio.reference_preserve" || c.has_audio {
                    let (wave, an) = condition_audio(c, tools, max_dur, audios)?;
                    auds.push(RefAudio { index: c.index, t: audio_latent_t(an), wave, n: an });
                } else {
                    auds.push(RefAudio { index: c.index, wave: Vec::new(), n: 0, t: 0 });
                }
                vids.push((RefVideo { index: c.index, width: c.width as usize, height: c.height as usize, decoded: n,
                                      frames: FrameBytes::default(), used, latent_t }, frames, map));
            }
            other => return Err(format!("ref2va does not support chain {other:?}")),
        }
        tr.mark(&format!("decode.{}.{}", c.index, c.chain));
    }
    Ok((kf, imgs, vids, auds))
}

/// The audio chain of a condition that carries a waveform (a pure audio, or a video whose soundtrack the request
/// uses: `video_audio` always, a plain video when its probe found a stream); None for the rest.
fn audio_chain(c: &RunCond) -> Option<AudioChain> {
    match c.chain.as_str() {
        "audio" => Some(AudioChain::Audio),
        "video_audio.reference_preserve" => Some(AudioChain::VideoSoundtrack),
        "video.reference_preserve" if c.has_audio => Some(AudioChain::VideoSoundtrack),
        _ => None,
    }
}

/// This process's own decode of condition `c`'s waveform (32 kHz, [2, n] channel major) and n.
fn decode_condition_audio(c: &RunCond, tools: &Tools, max_dur: f64) -> Result<(Vec<f32>, usize), String> {
    let chain = audio_chain(c).ok_or(format!("conditions[{}]: no audio to decode", c.index))?;
    let path = c.path.as_deref().ok_or(format!("conditions[{}]: no material path", c.index))?;
    let rate = if chain == AudioChain::Audio { c.sample_rate } else { None };
    crate::sgl_ref2va::load_reference_waveform_32k(tools.ffmpeg, path, chain, Some(max_dur), c.start_time_seconds, rate)
}

/// Condition `c`'s waveform and n: rank 0's shared decode when `audios` is given (an empty waveform on the other
/// ranks), this process's own decode otherwise.
fn condition_audio(c: &RunCond, tools: &Tools, max_dur: f64, audios: Option<&SharedAudios>)
                   -> Result<(Vec<f32>, usize), String> {
    match audios {
        None => decode_condition_audio(c, tools, max_dur),
        Some(sa) => {
            let a = sa.get(c.index).ok_or(format!("conditions[{}]: no shared decode of this reference audio", c.index))?;
            Ok((a.wave.clone().unwrap_or_default(), a.n))
        }
    }
}

/// Rank 0 (G8b): decode every audio-bearing condition of `run` once (`sgl_audio_share`), waveforms kept.
pub fn decode_audios_shared(run: &Ref2vaRun, tools: &Tools) -> Result<SharedAudios, String> {
    let max_dur = crate::sgl_ref2va::reference_audio_max_duration(run.frame_count, crate::sgl_prep::FPS);
    let mut sa = SharedAudios::default();
    for c in run.conds.iter().filter(|c| audio_chain(c).is_some()) {
        let (wave, n) = decode_condition_audio(c, tools, max_dur)?;
        sa.insert(c.index, n, Some(wave));
    }
    Ok(sa)
}

/// The bytes of decoded frame `i` of a video as an RgbImage.
fn frame_image(v: &RefVideo, all: &[u8], i: usize) -> si::RgbImage {
    let fb = v.width * v.height * 3;
    si::RgbImage { width: v.width, height: v.height, data: all[i * fb..(i + 1) * fb].to_vec() }
}

/// Everything before the encoders for output `req` (seed = that output's seed) of a ref2va job; this process
/// decodes the reference videos itself (the gates and CPU tools).
#[allow(clippy::too_many_arguments)]
pub fn prepare_host(req: &Request, run: &Ref2vaRun, imgvid_noise_aug: Option<f64>, audio_noise_aug: Option<f64>,
                    tok: &inferground_hf_tokenizer::HfTokenizer, tools: &Tools, world: usize, rank: usize)
                    -> Result<Ref2vaHost, String> {
    prepare_host_shared(req, run, imgvid_noise_aug, audio_noise_aug, tok, tools, world, rank, None, None)
}

/// The reference videos of `run` in condition order: (index, the ffmpeg argv without its
/// output target), as `decode_materials` decodes them.
pub fn video_decode_argvs(run: &Ref2vaRun) -> Result<Vec<(usize, Vec<String>)>, String> {
    let fps = crate::sgl_prep::FPS;
    let target_frames = crate::sgl_ref2va::reference_video_target_frames(run.frame_count as f64 / fps as f64, fps);
    let mut out = Vec::new();
    for c in &run.conds {
        if matches!(c.chain.as_str(), "video.reference_preserve" | "video_audio.reference_preserve") {
            let path = c.path.as_deref().ok_or(format!("conditions[{}]: no material path", c.index))?;
            out.push((c.index, crate::sgl_ref2va::video_ffmpeg_argv(path, c.width, c.height, target_frames, fps as f64,
                                                                    c.start_time_seconds)?));
        }
    }
    Ok(out)
}

/// Rank 0 (G8b): decode every reference video of `run` once into its own memfd (`sgl_video_share`).
pub fn decode_videos_shared(run: &Ref2vaRun, tools: &Tools)
                            -> Result<Vec<(usize, crate::sgl_video_share::SharedDecode)>, String> {
    video_decode_argvs(run)?.into_iter()
        .map(|(i, argv)| crate::sgl_video_share::decode_to_memfd(tools.ffmpeg, &argv).map(|d| (i, d)))
        .collect()
}

/// [`prepare_host`] with the reference videos taken from `shared` and the reference audio from `audios` when
/// given (the server).
#[allow(clippy::too_many_arguments)]
pub fn prepare_host_shared(req: &Request, run: &Ref2vaRun, imgvid_noise_aug: Option<f64>, audio_noise_aug: Option<f64>,
                           tok: &inferground_hf_tokenizer::HfTokenizer, tools: &Tools, world: usize, rank: usize,
                           shared: Option<&SharedVideos>, audios: Option<&SharedAudios>) -> Result<Ref2vaHost, String> {
    let g: Geometry = crate::sgl_prep::geometry_from_frames(run.canvas.0, run.canvas.1, run.frame_count);
    // decode (each video keeps its full decode until the Qwen sample is taken)
    let mut tr = Trace::new();
    let (kf, ref_images, mut ref_videos, ref_audios) = decode_materials(run, tools, shared, audios)?;
    tr.mark("decode");
    // key frames -> canvases
    let keyframes = if kf.is_empty() {
        Vec::new()
    } else {
        let files: Vec<&[u8]> = kf.iter().map(|(_, b)| b.as_slice()).collect();
        si::prepare_fl2va_keyframes(&files, g.width as usize, g.height as usize, tools.libs)
            .map_err(|e| format!("key frames: {e:?}"))?
    };
    let kf_indices: Vec<i64> = kf.iter().map(|(i, _)| *i).collect();
    tr.mark("keyframes");
    // Qwen: images in one call
    let (image_px, image_grid) = if ref_images.is_empty() {
        (Vec::new(), Vec::new())
    } else {
        let refs: Vec<&si::RgbImage> = ref_images.iter().map(|(_, im)| im).collect();
        let qv = si::qwen_pixel_values(&refs).map_err(|e| format!("Qwen image processor: {e:?}"))?;
        (qv.pixel_values, qv.image_grid_thw)
    };
    let merge = (si::QWEN_MERGE * si::QWEN_MERGE) as i64;
    let image_tokens: Vec<usize> = image_grid.iter().map(|g| (g[0] * g[1] * g[2] / merge) as usize).collect();
    tr.mark("qwen.images");
    // Qwen: per video, the strided sample of the decoded frames (before the VAE trim)
    let (mut video_px, mut video_grid, mut video_blocks) = (Vec::new(), Vec::new(), Vec::new());
    for (v, full, map) in ref_videos.iter_mut() {
        let (idx, ts) = crate::sgl_ref2va::qwen_video_sample(v.decoded)?;
        let sampled: Vec<si::RgbImage> = idx.iter().map(|&i| frame_image(v, full, i)).collect();
        let (px, grid) = si::qwen_video_pixel_values(&sampled).map_err(|e| format!("Qwen video processor: {e:?}"))?;
        // G8b P1a diagnosis: the sampling + processor part apart from the VAE-input copy below
        tr.mark(&format!("qwen.vpx.{}", v.index));
        if grid[0] as usize != ts.len() {
            return Err(format!("video block count mismatch: processor {} vs timestamps {} for video {}", grid[0],
                               ts.len(), video_grid.len()));
        }
        let per = (grid[1] * grid[2] / merge) as usize;
        video_blocks.push(ts.into_iter().map(|t| (per, t)).collect::<Vec<_>>());
        // G8b P1a: the first video takes the processor's vector as is (a 95 MB extend into an empty vector cost
        // 0.08 s); later videos append
        if video_px.is_empty() {
            video_px = px;
        } else {
            video_px.extend(px);
        }
        video_grid.push(grid);
        // the VAE input: the first `used` frames
        let fb = v.width * v.height * 3;
        // (G8b P1a: the shared mapping is read in place; an own decode keeps its vector, trimmed; no copy either way)
        let keep = v.used * fb;
        if full.len() < keep {
            return Err(format!("video {}: {} decoded bytes, the VAE needs {keep}", v.index, full.len()));
        }
        v.frames = match (map.take(), std::mem::replace(full, Cow::Borrowed(&[]))) {
            (Some(m), _) => FrameBytes::Shared(m, keep),
            (None, Cow::Owned(mut f)) => {
                f.truncate(keep);
                FrameBytes::Owned(f)
            }
            (None, Cow::Borrowed(b)) => FrameBytes::Owned(b[..keep].to_vec()),
        };
        tr.mark(&format!("qwen.video.{}", v.index));
    }
    let ref_videos: Vec<RefVideo> = ref_videos.into_iter().map(|(v, _, _)| v).collect();
    // presentation conditions and reference blocks in request order
    let (mut pres, mut refs, mut cond_shapes) = (Vec::new(), Vec::new(), Vec::new());
    cond_shapes.extend(std::iter::repeat_n((1usize, g.latent_h as usize, g.latent_w as usize), keyframes.len()));
    let (mut ii, mut vi) = (0usize, 0usize);
    let audio_of = |index: usize| ref_audios.iter().find(|a| a.index == index);
    for c in &run.conds {
        match c.chain.as_str() {
            "image.target_canvas" => {}
            "image.reference_preserve" => {
                pres.push(PresCond::Image { tokens: image_tokens[ii] });
                let (w, h) = (c.width, c.height);
                let (lh, lw) = ((h / LATENT_DIV) as usize, (w / LATENT_DIV) as usize);
                refs.push(RefBlock::Image { latent_h: lh, latent_w: lw });
                cond_shapes.push((1, lh, lw));
                ii += 1;
            }
            "audio" => {
                pres.push(PresCond::Audio);
                refs.push(RefBlock::Audio { ref_audio_t: audio_of(c.index).ok_or("audio entry missing")?.t });
            }
            chain => {
                let a = audio_of(c.index).ok_or("video audio entry missing")?;
                if chain == "video_audio.reference_preserve" || c.has_audio {
                    pres.push(PresCond::Audio);
                }
                pres.push(PresCond::Video { blocks: video_blocks[vi].clone() });
                let v = &ref_videos[vi];
                let (lh, lw) = ((c.height / LATENT_DIV) as usize, (c.width / LATENT_DIV) as usize);
                refs.push(RefBlock::Video { ref_audio_t: a.t, latent_t: v.latent_t, latent_h: lh, latent_w: lw });
                cond_shapes.push((v.latent_t, lh, lw));
                vi += 1;
            }
        }
    }
    let audio_ts: Vec<usize> = refs.iter().filter_map(|b| match *b {
        RefBlock::Audio { ref_audio_t } | RefBlock::Video { ref_audio_t, .. } if ref_audio_t > 0 => Some(ref_audio_t),
        _ => None,
    }).collect();
    // presentation, positions
    let prompt_ids = crate::sgl_prep::tokenize(tok, &req.prompt)?;
    let text_ids = |s: &str| tok.encode(s, false).map_err(|e| e.to_string());
    let (ids, tags) = crate::sgl_ref2va::ref2va_presentation(&text_ids, &prompt_ids, &pres)?;
    let ids64: Vec<i64> = ids.iter().map(|&v| v as i64).collect();
    let positions = crate::sgl_mrope::rope_index(&crate::sgl_mrope::H3_MROPE, &ids64,
                                                 (!image_grid.is_empty()).then_some(image_grid.as_slice()),
                                                 (!video_grid.is_empty()).then_some(video_grid.as_slice()))?
        .ok_or("rope_index returned no positions for a ref2va request")?;
    let geom = |grid: &[[i64; 3]]| -> Result<Option<crate::sgl_vision::Geom>, String> {
        if grid.is_empty() {
            return Ok(None);
        }
        let us: Vec<[usize; 3]> = grid.iter().map(|g| [g[0] as usize, g[1] as usize, g[2] as usize]).collect();
        crate::sgl_vision::Geom::new(&us).map(Some)
    };
    let (image_geom, video_geom) = (geom(&image_grid)?, geom(&video_grid)?);
    tr.mark("presentation.mrope");
    // layout
    let (lt, lh, lw, at) =
        (g.video_latent_t as usize, g.latent_h as usize, g.latent_w as usize, g.audio_latent_t as usize);
    let kcond = (!kf_indices.is_empty()).then_some(KeyframeCond { indices: &kf_indices, frame_count: g.frame_count as usize });
    let mut p = crate::sgl_prep::packed_sequence_ref2va(ids.len(), lt, lh, lw, at, &refs, kcond)?;
    p.set_text_tags(&tags)?;
    let want_cond: usize = cond_shapes.iter().map(|&(t, h, w)| t * (h / 2) * (w / 2)).sum();
    if p.cond_rows != want_cond {
        return Err(format!("ref2va layout: {} cond rows, the condition shapes give {want_cond}", p.cond_rows));
    }
    if p.audio_cond_rows != 2 * audio_ts.iter().sum::<usize>() {
        return Err(format!("ref2va layout: {} reference audio rows for T {:?}", p.audio_cond_rows, audio_ts));
    }
    let l = crate::sgl_prep::local_layout(&p, world, rank)?;
    tr.mark("layout");
    let (target_video, target_audio) = crate::sgl_noise::initial_rows(req.seed, lt, lh, lw, at);
    tr.mark("noise");
    let iaug = imgvid_noise_aug.unwrap_or(DEFAULT_IMGVID_NOISE_AUG);
    let aaug = audio_noise_aug.unwrap_or(DEFAULT_AUDIO_NOISE_AUG);
    let mut e = BTreeMap::new();
    e.insert("lay.tags".into(), le_i64(&l.block_tags));
    e.insert("lay.img_pos".into(), le_i64(&p.img_pos));
    e.insert("lay.audio_pos".into(), le_i64(&p.audio_pos));
    e.insert("lay.text_pos".into(), le_i64(&p.text_pos));
    e.insert("lay.img_out_pos".into(), le_i64(&p.img_pos[p.cond_rows..])); // img_pos[update_mask]
    e.insert("lay.audio_out_pos".into(), le_i64(&p.audio_pos[p.audio_cond_rows..])); // audio_pos[audio_update_mask]
    e.insert("lay.img_global".into(), le_i64(&l.img_global));
    e.insert("lay.img_row".into(), le_i64(&l.img_row));
    e.insert("lay.audio_global".into(), le_i64(&l.audio_global));
    e.insert("lay.audio_row".into(), le_i64(&l.audio_row));
    e.insert("lay.cu".into(), p.cu.iter().flat_map(|x| x.to_le_bytes()).collect());
    e.insert("lay.positions".into(), le_i64(&(0..l.rows as i64).collect::<Vec<_>>()));
    e.insert("prep.img_position_ids".into(), le_f32(&p.position_ids));
    e.insert("prep.update_mask".into(), p.update_mask().iter().map(|&b| b as u8).collect());
    e.insert("prep.audio_update_mask".into(), p.audio_update_mask().iter().map(|&b| b as u8).collect());
    e.insert("prep.imgvid_cond".into(), iaug.to_le_bytes().to_vec());
    e.insert("prep.audio_ref_cond".into(), aaug.to_le_bytes().to_vec());
    e.insert("prep.task".into(), b"ref2va".to_vec());
    let tl = ids.len() as i32;
    e.insert("prep.refiner_cu".into(), [0i32, tl, tl].iter().flat_map(|x| x.to_le_bytes()).collect());
    let prep = Prepared {
        geometry: g,
        token_ids: ids.clone(),
        sigmas_video: crate::sgl_request::time_shift_sigmas(req.steps, req.flow_shift),
        sigmas_audio: crate::sgl_request::time_shift_sigmas(req.steps, req.audio_flow_shift),
        entries: e,
    };
    let mut h = Ref2vaHost {
        prep, packed: p, refs, ids, tags, positions,
        image_px_bf16: crate::sgl_vision::pixels_bf16(&image_px), image_px, image_grid, image_geom,
        video_px_bf16: crate::sgl_vision::pixels_bf16(&video_px), video_px, video_grid, video_geom,
        keyframes, ref_images, ref_videos, ref_audios, cond_shapes, audio_ts,
        imgvid_noise_aug: iaug, audio_noise_aug: aaug, seed: req.seed, target_video, target_audio,
        cond_set: false, audio_set: false,
    };
    // no condition of a kind: the initial rows are the target rows alone
    if h.packed.cond_rows == 0 {
        h.set_cond_rows(&[])?;
    }
    if h.packed.audio_cond_rows == 0 {
        h.set_audio_rows(&[])?;
    }
    tr.mark("assemble.bf16");
    Ok(h)
}

/// Chunk size of [`sha256_chunked_hex`] (fixed: the digest does not depend on the thread count).
pub const KEY_CHUNK: usize = 4 << 20;

/// SHA-256 over the concatenated SHA-256 digests of `bytes`' consecutive `KEY_CHUNK`-byte chunks (the last may be
/// shorter; none for empty input), followed by the total length as 8 little-endian bytes. The chunks are hashed on
/// up to 16 threads; the result depends only on `bytes`.
pub fn sha256_chunked_hex(bytes: &[u8]) -> String {
    use crate::sha256::{sha256_hex, Sha256};
    let n = bytes.len().div_ceil(KEY_CHUNK);
    let mut digests = vec![[0u8; 32]; n];
    let threads = crate::sgl_par::width();
    let per = n.div_ceil(threads.max(1)).max(1);
    std::thread::scope(|sc| {
        for (t, ds) in digests.chunks_mut(per).enumerate() {
            sc.spawn(move || {
                for (j, d) in ds.iter_mut().enumerate() {
                    let i = t * per + j;
                    let mut h = Sha256::new();
                    h.update(&bytes[i * KEY_CHUNK..((i + 1) * KEY_CHUNK).min(bytes.len())]);
                    *d = h.finalize();
                }
            });
        }
    });
    let mut all: Vec<u8> = digests.concat();
    all.extend_from_slice(&(bytes.len() as u64).to_le_bytes());
    sha256_hex(&all)
}

/// The in-memory bytes of `v`: on a little-endian target they are `v`'s little-endian bytes.
fn u16_le_bytes(v: &[u16]) -> &[u8] {
    #[cfg(not(target_endian = "little"))]
    compile_error!("u16_le_bytes reads the in-memory bytes as little-endian");
    // SAFETY: u16 has no padding and any byte pattern is a valid u8; the length covers exactly v's bytes
    unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, std::mem::size_of_val(v)) }
}

impl Ref2vaHost {
    /// The conditioning-cache key of this request's encoder call on `cuda:<device>`: the encoder inputs
    /// (ids, positions, image and video pixel values and grids) as SGLang's input digest sees them.
    pub fn cache_key(&self, device: usize) -> String {
        use crate::sha256::sha256_hex;
        // G8b P1a (R5): the bf16 pixels (tens of MB) are hashed in place (their little-endian bytes) as fixed 4 MiB
        // chunks on several threads, then the chunk digests once (`sha256_chunked_hex`; the crate's SHA-256 is scalar,
        // 0.21 s for 62 MB on one core). Key format v2: the value differs from v1, the cache is in-process only.
        let b16 = u16_le_bytes;
        let g = |v: &[[i64; 3]]| -> Vec<u8> { v.iter().flatten().flat_map(|x| x.to_le_bytes()).collect() };
        let ids: Vec<u8> = self.ids.iter().flat_map(|&v| (v as i64).to_le_bytes()).collect();
        let pos: Vec<u8> = self.positions.iter().flatten().flat_map(|v| v.to_le_bytes()).collect();
        let text = format!("ig-mxh3-conditioning-key-v2-ref2va\ndevice=cuda:{device}\nids={}\npositions={}\n\
                            image_px={}\nimage_grid={}\nvideo_px={}\nvideo_grid={}\n",
                           sha256_hex(&ids), sha256_hex(&pos), sha256_chunked_hex(b16(&self.image_px_bf16)),
                           sha256_hex(&g(&self.image_grid)), sha256_chunked_hex(b16(&self.video_px_bf16)),
                           sha256_hex(&g(&self.video_grid)));
        sha256_hex(text.as_bytes())
    }

    /// Rows of the visual-condition segment (key frames + reference images / videos).
    pub fn cond_rows(&self) -> usize {
        self.packed.cond_rows
    }

    /// G8b gate: a digest of everything this host part holds except the waveform samples (an audio-bearing
    /// condition contributes its index, n and T). A rank that took rank 0's audio lengths (`sgl_audio_share`) must
    /// give the digest of its own full decode.
    pub fn digest_without_waves(&self) -> String {
        use crate::sha256::sha256_hex;
        let f32b = |v: &[f32]| v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>();
        let u16b = |v: &[u16]| v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>();
        let mut parts: Vec<String> = Vec::new();
        for (k, v) in &self.prep.entries {
            parts.push(format!("{k}={}", sha256_hex(v)));
        }
        let p = &self.prep;
        parts.push(format!("geometry={:?} tokens={:?} sv={:?} sa={:?}", p.geometry, p.token_ids, p.sigmas_video,
                           p.sigmas_audio));
        parts.push(format!("refs={:?} ids={:?} tags={:?} pos={:?}", self.refs, self.ids, self.tags, self.positions));
        parts.push(format!("ipx={} ipxb={} igrid={:?} igeom={:?}", sha256_hex(&f32b(&self.image_px)),
                           sha256_hex(&u16b(&self.image_px_bf16)), self.image_grid, self.image_geom));
        parts.push(format!("vpx={} vpxb={} vgrid={:?} vgeom={:?}", sha256_hex(&f32b(&self.video_px)),
                           sha256_hex(&u16b(&self.video_px_bf16)), self.video_grid, self.video_geom));
        for k in &self.keyframes {
            parts.push(format!("kf {}x{} {}", k.width, k.height, sha256_hex(&k.data)));
        }
        for (i, im) in &self.ref_images {
            parts.push(format!("img {i} {}x{} {}", im.width, im.height, sha256_hex(&im.data)));
        }
        for v in &self.ref_videos {
            parts.push(format!("vid {} {}x{} decoded {} used {} latent_t {} {}", v.index, v.width, v.height, v.decoded,
                               v.used, v.latent_t, sha256_hex(&v.frames)));
        }
        for a in &self.ref_audios {
            parts.push(format!("aud {} n {} t {}", a.index, a.n, a.t));
        }
        parts.push(format!("cond_shapes={:?} audio_ts={:?} augs={} {} seed={} cond_set={} audio_set={}", self.cond_shapes,
                           self.audio_ts, self.imgvid_noise_aug, self.audio_noise_aug, self.seed, self.cond_set,
                           self.audio_set));
        parts.push(format!("target_video={} target_audio={}", sha256_hex(&f32b(&self.target_video)),
                           sha256_hex(&f32b(&self.target_audio))));
        sha256_hex(parts.join("\n").as_bytes())
    }

    /// Rows of the reference audio segment.
    pub fn audio_cond_rows(&self) -> usize {
        self.packed.audio_cond_rows
    }

    /// After the VAE encoders: `clean` = the visual-condition rows [cond_rows, 96] fp32 in packed order (key
    /// frames, then reference images / videos in request order). Applies the imgvid noise aug (one condition
    /// entry per key frame / image / video) and writes the initial video rows [cond | target].
    pub fn set_cond_rows(&mut self, clean: &[f32]) -> Result<Vec<f32>, String> {
        if clean.len() != self.packed.cond_rows * 96 {
            return Err(format!("cond rows: {} values, want {} x 96", clean.len(), self.packed.cond_rows));
        }
        let aug = if clean.is_empty() {
            Vec::new()
        } else {
            let lt = self.prep.geometry.video_latent_t as usize;
            crate::sgl_noise::imgvid_cond_noise_aug_rows(clean, &self.cond_shapes, lt, self.seed, self.imgvid_noise_aug)?
        };
        let mut rows = aug.clone();
        rows.extend_from_slice(&self.target_video);
        self.prep.entries.insert("lat.initial.video".into(), le_f32(&rows));
        self.cond_set = true;
        Ok(aug)
    }

    /// After the audio encoder: `clean` = the reference audio rows [audio_cond_rows, 32] fp32, the audio-bearing
    /// conditions with T > 0 concatenated in request order (each [2T, 32], channel major). Applies the audio
    /// noise aug and writes the initial audio rows [reference | target].
    pub fn set_audio_rows(&mut self, clean: &[f32]) -> Result<Vec<f32>, String> {
        if clean.len() != self.packed.audio_cond_rows * 32 {
            return Err(format!("reference audio rows: {} values, want {} x 32", clean.len(), self.packed.audio_cond_rows));
        }
        let aug = if clean.is_empty() {
            Vec::new()
        } else {
            crate::sgl_noise::audio_cond_noise_aug_rows(clean, &self.audio_ts, self.seed, self.audio_noise_aug)?
        };
        let mut rows = aug.clone();
        rows.extend_from_slice(&self.target_audio);
        self.prep.entries.insert("lat.initial.audio".into(), le_f32(&rows));
        self.audio_set = true;
        Ok(aug)
    }

    /// Every step's timestep plan (`prepare_timestep_plan`): a condition group joins the candidates only when the
    /// layout has rows of it (`_expand_step_timesteps` skips empty position sets).
    pub fn plan_steps(&self) -> Vec<crate::sgl_loop::StepPlan> {
        let sv: Vec<f64> = self.prep.sigmas_video.iter().map(|&v| v as f64).collect();
        let sa: Vec<f64> = self.prep.sigmas_audio.iter().map(|&v| v as f64).collect();
        crate::sgl_loop::plan_steps_ref2va(&sv, &sa, (self.packed.cond_rows > 0).then_some(self.imgvid_noise_aug),
                                           (self.packed.audio_cond_rows > 0).then_some(self.audio_noise_aug))
    }

    /// Both condition kinds set: the request is ready for the loop.
    pub fn ready(&self) -> bool {
        self.cond_set && self.audio_set
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn video_lengths_follow_the_vae() {
        // fewer than 22 frames: SGLang raises
        assert!(video_used_frames(21).unwrap_err().contains("not enough frames"));
        assert_eq!((video_used_frames(22).unwrap(), video_latent_t(22).unwrap()), (22, 7));
        assert_eq!((video_used_frames(38).unwrap(), video_latent_t(38).unwrap()), (22, 7));
        assert_eq!((video_used_frames(39).unwrap(), video_latent_t(39).unwrap()), (39, 12));
        // 107 frames -> 32 latents (reference_encoding.py's docstring)
        assert_eq!(video_latent_t(107).unwrap(), 32);
        // the target's own frame counts (17n + 5) keep every frame and give the target's latent length
        for n in [22usize, 107, 362] {
            let g = crate::sgl_prep::geometry_from_frames(1280, 720, n as i64);
            assert_eq!(video_used_frames(n).unwrap(), n);
            assert_eq!(video_latent_t(n).unwrap() as i64, g.video_latent_t);
        }
    }

    #[test]
    fn audio_length_is_the_hop_count() {
        assert_eq!(audio_latent_t(1), 1);
        assert_eq!(audio_latent_t(800), 1);
        assert_eq!(audio_latent_t(801), 2);
        assert_eq!(audio_latent_t(32000 * 6), 240);
    }

    #[test]
    fn run_round_trips() {
        let r = Ref2vaRun {
            canvas: (1280, 720), frame_count: 158,
            conds: vec![
                RunCond { index: 0, chain: "image.reference_preserve".into(), frame_index: None, start_time_seconds: 0.0,
                          width: 640, height: 352, has_audio: false, sample_rate: None, bytes: Some(vec![0, 1, 254, 255]),
                          path: None },
                RunCond { index: 1, chain: "video_audio.reference_preserve".into(), frame_index: None,
                          start_time_seconds: 0.1 + 0.2, width: 1024, height: 576, has_audio: true,
                          sample_rate: Some(44100), bytes: None, path: Some("/w/m1.mp4".into()) },
                RunCond { index: 2, chain: "image.target_canvas".into(), frame_index: Some(-1), start_time_seconds: 0.0,
                          width: 1280, height: 720, has_audio: false, sample_rate: None, bytes: Some(vec![7]), path: None },
            ],
        };
        let v = serde_json::to_string(&r.to_value()).unwrap();
        assert_eq!(Ref2vaRun::from_value(&serde_json::from_str(&v).unwrap()).unwrap(), r);
    }

    /// R5: the chunked key digest is the serial construction (chunk digests, then the length), for empty input,
    /// less than a chunk, exactly whole chunks and whole chunks plus a remainder; and the in-place bf16 bytes are
    /// the element-wise little-endian copy.
    #[test]
    fn chunked_key_digest_is_the_serial_construction() {
        use crate::sha256::{sha256_hex, Sha256};
        for n in [0usize, 1, 1000, KEY_CHUNK, 2 * KEY_CHUNK, 5 * KEY_CHUNK + 12345] {
            let bytes: Vec<u8> = (0..n).map(|i| (i.wrapping_mul(2654435761) >> 13) as u8).collect();
            let mut all = Vec::new();
            for c in bytes.chunks(KEY_CHUNK) {
                let mut h = Sha256::new();
                h.update(c);
                all.extend_from_slice(&h.finalize());
            }
            all.extend_from_slice(&(n as u64).to_le_bytes());
            assert_eq!(sha256_chunked_hex(&bytes), sha256_hex(&all), "n {n}");
        }
        let v: Vec<u16> = (0..70000u32).map(|i| (i * 40503) as u16).collect();
        let copy: Vec<u8> = v.iter().flat_map(|x| x.to_le_bytes()).collect();
        assert_eq!(u16_le_bytes(&v), &copy[..]);
    }
}
