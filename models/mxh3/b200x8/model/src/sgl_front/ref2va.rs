//! R3 G8a C-a: SGLang 0.5.23's ref2va pre-queue (minimax_h3/prequeue.py:241-341 `minimax_h3_prepare_for_queue`)
//! on a parsed draft:
//! 1. probe every condition in request order (images: Pillow facts as fl2va; audio / video: ffprobe, `media`);
//! 2. `_validate_reference_start_times`;
//! 3. `_resolve_deferred_temporal_shape` (duration from the one audio-bearing reference);
//! 4. per-material shapes: key frames take the canvas, reference videos `minimax_h3_resolve_spatial_shape` of their
//!    display geometry at base 768, reference images `minimax_h3_resolve_reference_image_shape` in the request's
//!    `reference_resize_mode`.
//! The canvas is the target's (ref2va's `auto` is the 16:9 policy default; references never bind it).
//! English-only code.

use std::path::Path;

use super::media::{localize_media, MediaMaterial};
use super::{fmt_g, localize, parse_aspect_ratio, resolve_spatial, validate_image, FrontDoor, PostError, Ref2vaTools,
            Source};
use crate::sgl_image as si;
use crate::sgl_ref2va::{resolve_reference_image_shape, ResizeMode};
use crate::sgl_serve::{RefCondition, VideoDraft};

/// One probed ref2va condition.
#[derive(Clone, Debug)]
pub enum Probed {
    Image { source: Source, bytes: Vec<u8>, facts: si::ProbeFacts },
    Media { source: Source, path: std::path::PathBuf, facts: crate::sgl_media::MediaFacts },
}

impl Probed {
    fn display(&self) -> Option<(f64, f64)> {
        match self {
            Probed::Image { facts, .. } => Some((facts.display_width as f64, facts.display_height as f64)),
            Probed::Media { facts, .. } => facts.display,
        }
    }
}

/// The ref2va pre-queue result.
#[derive(Clone, Debug)]
pub struct Ref2vaPre {
    pub canvas: (i64, i64),
    /// "explicit_target" | "policy_default"
    pub geometry_source: &'static str,
    /// the resolved (aligned) duration and frame count
    pub duration_seconds: f64,
    pub frame_count: i64,
    pub conditions: Vec<RefCondition>,
    pub probed: Vec<Probed>,
    /// per condition: the resolved (width, height) of a key frame / reference image / reference video; None for
    /// pure audio
    pub shapes: Vec<Option<(i64, i64)>>,
}

/// `_validate_reference_start_times`.
fn validate_start_times(conds: &[RefCondition], probed: &[Probed]) -> Result<(), String> {
    for (c, p) in conds.iter().zip(probed) {
        let st = c.start_time_seconds;
        if st == 0.0 {
            continue;
        }
        let i = c.condition_index;
        let f = match p {
            Probed::Media { facts, .. } => Some(facts),
            Probed::Image { .. } => None,
        };
        let vd = f.and_then(|f| f.video_duration_seconds).ok_or_else(|| {
            format!("conditions[{i}].start_time_seconds requires a video with a positive probed duration")
        })?;
        if st >= vd {
            return Err(format!("conditions[{i}].start_time_seconds must be less than the video duration {}, got {}",
                               fmt_g(vd), fmt_g(st)));
        }
        let f = f.unwrap();
        if f.has_audio {
            let ad = f.audio_duration_seconds.ok_or_else(|| format!("conditions[{i}] has no usable audio duration"))?;
            if st >= ad {
                return Err(format!("conditions[{i}].start_time_seconds must be less than the soundtrack duration {}, \
                                    got {}", fmt_g(ad), fmt_g(st)));
            }
        }
    }
    Ok(())
}

/// `_resolve_deferred_temporal_shape` -> (aligned duration, frame count).
fn deferred_duration(conds: &[RefCondition], probed: &[Probed]) -> Result<(f64, i64), String> {
    let sources: Vec<(&RefCondition, &crate::sgl_media::MediaFacts)> = conds
        .iter()
        .zip(probed)
        .filter_map(|(c, p)| match p {
            Probed::Media { facts, .. } if facts.has_audio && c.ty != "image" => Some((c, facts)),
            _ => None,
        })
        .collect();
    if sources.len() != 1 {
        return Err(format!("audio-derived target duration requires exactly one probed condition with an audio stream, \
                            got {}", sources.len()));
    }
    let (c, f) = sources[0];
    let d = f.audio_duration_seconds.ok_or("audio reference has no positive probed duration")? - c.start_time_seconds;
    if d <= 0.0 {
        return Err("audio reference has no positive probed duration".into());
    }
    if !(crate::sgl_prep::MIN_DURATION_S..=crate::sgl_prep::MAX_DURATION_S).contains(&d) {
        return Err(format!("audio reference duration must be in [4, 15] seconds, got {}", fmt_g(d)));
    }
    let fc = crate::sgl_ref2va::align_frame_count((d * crate::sgl_prep::FPS as f64).round_ties_even() as i64);
    Ok((fc as f64 / crate::sgl_prep::FPS as f64, fc))
}

/// The ref2va pre-queue for `draft` (task ref2va). Material copies go to `workdir` (request-owned).
pub fn prequeue_ref2va(draft: &VideoDraft, fd: &FrontDoor, tools: &Ref2vaTools, workdir: &Path)
                       -> Result<Ref2vaPre, PostError> {
    // the canvas (resolved with the plan, before the pre-queue)
    let (aspect, geometry_source) = if draft.aspect_ratio == "auto" {
        ("16:9".to_string(), "policy_default")
    } else {
        (draft.aspect_ratio.clone(), "explicit_target")
    };
    let (aw, ah) = parse_aspect_ratio(&aspect).map_err(PostError::bad)?;
    let canvas = resolve_spatial(draft.short_edge, aw, ah).map_err(PostError::bad)?;
    // 1. probe in request order; a URI is localized and probed once per request (per condition type)
    let conds = &draft.ref_conditions;
    let mut probed: Vec<Probed> = Vec::with_capacity(conds.len());
    for c in conds {
        let i = c.condition_index;
        let prior = conds.iter().zip(&probed).find(|(o, _)| o.uri == c.uri && o.ty == c.ty).map(|(_, p)| p.clone());
        let p = match prior {
            Some(p) => p,
            None if c.ty == "image" => {
                let (bytes, source) = localize(fd, i, &c.uri)?;
                let facts = validate_image(fd, i, &bytes)?;
                Probed::Image { source, bytes, facts }
            }
            None => {
                let MediaMaterial { source, path, facts } = localize_media(fd, i, &c.uri, &c.ty, workdir, &tools.ffprobe)?;
                Probed::Media { source, path, facts }
            }
        };
        probed.push(p);
    }
    // 2-3
    validate_start_times(conds, &probed).map_err(PostError::bad)?;
    let (duration_seconds, frame_count) = if draft.duration_deferred {
        deferred_duration(conds, &probed).map_err(PostError::bad)?
    } else {
        (draft.frame_count as f64 / crate::sgl_prep::FPS as f64, draft.frame_count)
    };
    // 4
    let mode = ResizeMode::parse(&draft.reference_resize_mode).map_err(PostError::bad)?;
    let mut shapes = Vec::with_capacity(conds.len());
    for (c, p) in conds.iter().zip(&probed) {
        let label = format!("conditions[{}]", c.condition_index);
        let display = || -> Result<(f64, f64), PostError> {
            p.display().filter(|&(w, h)| w > 0.0 && h > 0.0)
                .ok_or_else(|| PostError::bad(format!("{label} has no usable display geometry")))
        };
        shapes.push(match c.material_chain() {
            "image.target_canvas" => Some(canvas),
            "video.reference_preserve" | "video_audio.reference_preserve" => {
                let (w, h) = display()?;
                Some(resolve_spatial(crate::sgl_prep::BASE_SHORT_EDGE, w, h).map_err(PostError::bad)?)
            }
            "image.reference_preserve" => {
                let (w, h) = display()?;
                Some(resolve_reference_image_shape(w, h, canvas.0 as f64, canvas.1 as f64, mode)
                    .map_err(PostError::bad)?)
            }
            _ => None,
        });
    }
    Ok(Ref2vaPre { canvas, geometry_source, duration_seconds, frame_count, conditions: conds.clone(), probed, shapes })
}

/// Qwen tokens of one reference image at its resolved shape (`image_grid_thw.prod() // merge**2`).
pub fn image_tokens(w: i64, h: i64) -> Result<usize, String> {
    let (hh, ww) = si::qwen_smart_resize(h as usize, w as usize).map_err(|e| e.reason)?;
    Ok((hh / si::QWEN_PATCH) * (ww / si::QWEN_PATCH) / (si::QWEN_MERGE * si::QWEN_MERGE))
}

/// The Qwen blocks of a reference video decoded to `n` frames at (w, h): per temporal block (tokens, timestamp).
/// Err where the HF video processor raises (fewer than 2 sampled frames: smart_resize's temporal factor).
pub fn video_blocks(n: usize, w: i64, h: i64) -> Result<Vec<(usize, f64)>, String> {
    let (idx, ts) = crate::sgl_ref2va::qwen_video_sample(n)?;
    let (hh, ww) = si::qwen_video_smart_resize(idx.len(), h as usize, w as usize).map_err(|e| e.reason)?;
    let per = (hh / si::QWEN_PATCH) * (ww / si::QWEN_PATCH) / (si::QWEN_MERGE * si::QWEN_MERGE);
    Ok(ts.into_iter().map(|t| (per, t)).collect())
}

/// Decoded frames of a reference video, upper bound from its probe: the decoder keeps at most `target` frames
/// of the CFR `fps=24` stream from `start` on; the stream is at most max(container, video stream, frames / fps)
/// seconds long, and the fps filter yields at most ceil(remaining * 24) + 1 frames (+1 more as margin).
pub fn decoded_frames_upper(facts: &crate::sgl_media::MediaFacts, start: f64, target: usize) -> usize {
    let mut d = facts.duration_seconds;
    if let Some(v) = facts.video_duration_seconds {
        d = d.max(v);
    }
    if let (Some(n), Some(f)) = (facts.frame_count, facts.fps) {
        if f > 0.0 {
            d = d.max(n as f64 / f);
        }
    }
    let rem = d - start.max(0.0);
    if !rem.is_finite() {
        return target;
    }
    // (1e-6 keeps an exact product such as 124/24 * 24 from rounding up to the next frame)
    let n = (rem.max(0.0) * crate::sgl_prep::FPS as f64 - 1e-6).ceil().max(0.0) as usize + 2;
    n.clamp(1, target.max(1))
}

/// Audio latents of a reference soundtrack / audio, upper bound from its probe: the audio stage reads at most
/// `max_t` latents (the target's duration), and the stream from `start` on is at most max(container, audio
/// stream) seconds: ceil(remaining * 40) latents of 800 samples at 32 kHz, +2 for the resampler tail and a
/// partial hop.
pub fn audio_latents_upper(facts: &crate::sgl_media::MediaFacts, start: f64, max_t: usize) -> usize {
    let mut d = facts.duration_seconds;
    if let Some(a) = facts.audio_duration_seconds {
        d = d.max(a);
    }
    let rem = d - start.max(0.0);
    if !rem.is_finite() {
        return max_t;
    }
    ((rem.max(0.0) * 40.0 - 1e-6).ceil().max(0.0) as usize + 2).min(max_t)
}

/// Upper bounds of the packed rows of an admitted ref2va request, for the reservation check (the decoded frame
/// count of a reference video and the audio latent length of a reference soundtrack are only known after
/// decoding; the bound takes every frame count up to `decoded_frames_upper` and `audio_latents_upper`).
/// `text_len` tokenizes with add_special_tokens=False.
pub fn rows_upper(pre: &Ref2vaPre, prompt_len: usize, text_len: &dyn Fn(&str) -> Result<usize, String>)
                  -> Result<crate::sgl_reserve::Rows, String> {
    let g = crate::sgl_prep::geometry_from_frames(pre.canvas.0, pre.canvas.1, pre.frame_count);
    let frame = (g.latent_h / 2 * (g.latent_w / 2)) as usize;
    // audio stage: -t frame_count / fps, 32 kHz, one latent per 800 samples (+1 for a partial hop)
    let max_audio_t = (pre.frame_count as usize * 32000 / 24).div_ceil(800) + 1;
    let target_frames = crate::sgl_ref2va::reference_video_target_frames(
        pre.frame_count as f64 / crate::sgl_prep::FPS as f64, crate::sgl_prep::FPS).max(1) as usize;
    let (mut text, mut cond, mut audio) = (prompt_len, 0usize, 2 * g.audio_latent_t as usize);
    let (mut ni, mut na, mut nv) = (0usize, 0usize, 0usize);
    for ((c, p), shape) in pre.conditions.iter().zip(&pre.probed).zip(&pre.shapes) {
        let has_audio = matches!(p, Probed::Media { facts, .. } if facts.has_audio);
        let facts = match p {
            Probed::Media { facts, .. } => Some(facts),
            Probed::Image { .. } => None,
        };
        let start = c.start_time_seconds;
        let audio_t = facts.map(|f| audio_latents_upper(f, start, max_audio_t)).unwrap_or(max_audio_t);
        let frames = facts.map(|f| decoded_frames_upper(f, start, target_frames)).unwrap_or(target_frames);
        match c.material_chain() {
            "image.target_canvas" => cond += frame,
            "image.reference_preserve" => {
                let (w, h) = shape.unwrap();
                ni += 1;
                text += text_len(&format!("<Picture {ni}>: "))? + image_tokens(w, h)? + 2;
                cond += (h / 32 * (w / 32)) as usize;
            }
            "audio" => {
                na += 1;
                text += text_len(&format!("<Audio {na}>: "))?;
                audio += 2 * audio_t;
            }
            chain => {
                let (w, h) = shape.unwrap();
                if chain == "video_audio.reference_preserve" || has_audio {
                    na += 1;
                    text += text_len(&format!("<Audio {na}>: "))?;
                    audio += 2 * audio_t;
                }
                nv += 1;
                text += text_len(&format!("<Video {nv}>: "))?;
                let (mut worst, mut vt) = (0usize, 0usize);
                for n in 1..=frames {
                    if let Ok(blocks) = video_blocks(n, w, h) {
                        let mut t = 0;
                        for (k, ts) in blocks {
                            t += text_len(&crate::sgl_ref2va::timestamp_text(ts))? + k + 2;
                        }
                        worst = worst.max(t);
                    }
                    if let Ok(l) = crate::sgl_ref2va_host::video_latent_t(n) {
                        vt = vt.max(l);
                    }
                }
                text += worst;
                cond += vt * (h / 32 * (w / 32)) as usize;
            }
        }
    }
    Ok(crate::sgl_reserve::Rows { text, cond, audio, video: g.video_latent_t as usize * frame })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sgl_media::MediaFacts;

    fn cond(i: usize, ty: &str, st: f64) -> RefCondition {
        RefCondition { condition_index: i, ty: ty.into(), role: "reference".into(), uri: format!("/m{i}"),
                       frame_index: None, resolved_frame_index: None, start_time_seconds: st }
    }

    fn media(has_audio: bool, vd: Option<f64>, ad: Option<f64>) -> Probed {
        Probed::Media {
            source: Source::Local("/x".into()),
            path: "/x".into(),
            facts: MediaFacts { duration_seconds: 9.0, has_audio, display: vd.map(|_| (1280.0, 720.0)), fps: None,
                                frame_count: None, video_duration_seconds: vd, audio_sample_rate: ad.map(|_| 44100),
                                audio_channels: ad.map(|_| 2), audio_duration_seconds: ad },
        }
    }

    #[test]
    fn start_times_follow_sglang() {
        let c = [cond(0, "video_audio", 2.0)];
        assert!(validate_start_times(&c, &[media(true, Some(6.0), Some(5.5))]).is_ok());
        assert_eq!(validate_start_times(&c, &[media(true, Some(2.0), Some(5.5))]).unwrap_err(),
                   "conditions[0].start_time_seconds must be less than the video duration 2, got 2");
        assert_eq!(validate_start_times(&c, &[media(true, Some(6.0), Some(1.5))]).unwrap_err(),
                   "conditions[0].start_time_seconds must be less than the soundtrack duration 1.5, got 2");
    }

    #[test]
    fn duration_from_the_one_audio_reference() {
        let c = [cond(0, "image", 0.0), cond(1, "audio", 0.0)];
        let img = Probed::Image { source: Source::Fetched, bytes: vec![],
                                  facts: si::ProbeFacts { coded_width: 8, coded_height: 8, display_width: 8, display_height: 8,
                                                          image_format: "PNG", exif_transposed: false } };
        let (d, fc) = deferred_duration(&c, &[img.clone(), media(true, None, Some(6.0))]).unwrap();
        assert_eq!((fc, d), (158, 158.0 / 24.0));
        assert!(deferred_duration(&c, &[img.clone(), media(true, None, Some(3.9))]).unwrap_err().contains("got 3.9"));
        let c2 = [cond(0, "video", 0.0), cond(1, "audio", 0.0)];
        assert!(deferred_duration(&c2, &[media(true, Some(6.0), Some(6.0)), media(true, None, Some(6.0))])
            .unwrap_err().ends_with("got 2"));
    }

    #[test]
    fn decode_bounds_follow_the_probe() {
        let f = |d: f64, vd: Option<f64>, ad: Option<f64>| MediaFacts {
            duration_seconds: d, has_audio: ad.is_some(), display: Some((576.0, 1856.0)), fps: Some(24.0),
            frame_count: Some((d * 24.0).round() as i64), video_duration_seconds: vd, audio_sample_rate: Some(48000),
            audio_channels: Some(2), audio_duration_seconds: ad };
        // a 124-frame clip under a 362-frame target: 124 + 2, not 362
        let clip = f(124.0 / 24.0, Some(124.0 / 24.0), Some(5.2));
        assert_eq!(decoded_frames_upper(&clip, 0.0, 362), 126);
        assert_eq!(decoded_frames_upper(&clip, 1.5, 362), 90);
        // the target caps it; a start past the end leaves the 1-frame floor (the worker then fails the decode)
        assert_eq!(decoded_frames_upper(&clip, 0.0, 97), 97);
        assert_eq!(decoded_frames_upper(&clip, 9.0, 362), 2);
        // the longest of container / stream / frames-over-fps counts
        let long = MediaFacts { video_duration_seconds: Some(6.0), ..clip.clone() };
        assert_eq!(decoded_frames_upper(&long, 0.0, 362), 146);
        // audio: ceil(remaining * 40) + 2, capped by the target's latents
        assert_eq!(audio_latents_upper(&clip, 0.0, 604), 210);
        assert_eq!(audio_latents_upper(&clip, 0.0, 150), 150);
        assert_eq!(audio_latents_upper(&clip, 5.0, 604), 10);
        // no finite duration: the target bounds
        let bad = MediaFacts { duration_seconds: f64::NAN, video_duration_seconds: None, frame_count: None,
                               audio_duration_seconds: None, ..clip };
        assert_eq!(decoded_frames_upper(&bad, 0.0, 362), 362);
        assert_eq!(audio_latents_upper(&bad, 0.0, 604), 604);
    }
}
