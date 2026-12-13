//! R3 G8a: the ref2va host pieces that do not touch a device, as SGLang 0.5.23 computes them
//! (sglang/multimodal_gen/runtime/pipelines_core/stages/model_specific_stages/minimax_h3/, "MH" below):
//! - reference image shape (MH/reference_encoding.py:125-225 `minimax_h3_resolve_reference_image_shape`);
//! - Qwen frame sampling of a reference video (MH/reference_encoding.py:738-769);
//! - reference-video target frame count (MH/reference_encoding.py:781-799) and audio duration bound
//!   (MH/stages/audio_encoding.py:146-151);
//! - the two ffmpeg command lines (MH/reference_encoding.py:254-330 audio, 415-485 video);
//! - the ref2va Qwen presentation (MH/presentation.py:215-302, labels from MH/stages/text_encoding.py:431-475).
//! English-only code.

use crate::sgl_fl2va::{IMAGE_PAD_ID, VISION_END_ID, VISION_START_ID};
use crate::sgl_front::fmt_g_prec;

pub const REFERENCE_IMAGE_SHORT_EDGE: f64 = 2048.0;
pub const REFERENCE_IMAGE_MULTIPLE: i64 = 32;
/// `<|video_pad|>` in the Qwen tokenizer
pub const VIDEO_PAD_ID: u32 = 151656;
pub const QWEN_VIDEO_SAMPLE_FPS: f64 = 2.0;
pub const QWEN_TEMPORAL_PATCH: usize = 2;
pub const SUPPORTED_FPS: i64 = 24;

/// `reference_resize_mode`
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ResizeMode {
    Match,
    Max,
    Diffusers,
}

impl ResizeMode {
    /// `str(mode).strip().lower()` checked against MINIMAX_H3_REFERENCE_RESIZE_MODES.
    pub fn parse(s: &str) -> Result<Self, String> {
        let m = crate::sgl_serve::py_strip(s).to_lowercase();
        match m.as_str() {
            "match" => Ok(Self::Match),
            "max" => Ok(Self::Max),
            "diffusers" => Ok(Self::Diffusers),
            _ => Err(format!("reference_resize_mode must be one of ['diffusers', 'match', 'max'], got {}",
                             crate::sgl_serve::py_repr(&serde_json::Value::String(m)))),
        }
    }
}

/// `_nearest_multiple(value, multiple)`: max(multiple, int(round(value / multiple)) * multiple).
fn nearest_multiple(v: f64, m: i64) -> i64 {
    m.max((v / m as f64).round_ties_even() as i64 * m)
}

/// The finite / positive / 1:4..4:1 checks of `minimax_h3_resolve_reference_image_shape`.
fn check_reference_image_dims(width: f64, height: f64, canvas_width: f64, canvas_height: f64) -> Result<(), String> {
    if !width.is_finite() || !height.is_finite() || width <= 0.0 || height <= 0.0 {
        return Err("reference image width and height must be positive finite numbers".into());
    }
    if !canvas_width.is_finite() || !canvas_height.is_finite() || canvas_width <= 0.0 || canvas_height <= 0.0 {
        return Err("target canvas width and height must be positive finite numbers".into());
    }
    if width > 4.0 * height || height > 4.0 * width {
        return Err(format!("reference image ratio must be within the inclusive range 1:4 to 4:1, got {}x{}",
                           crate::sgl_front::fmt_g(width), crate::sgl_front::fmt_g(height)));
    }
    Ok(())
}

/// `minimax_h3_resolve_reference_image_shape(width, height, canvas_width, canvas_height, mode)` -> (w, h).
pub fn resolve_reference_image_shape(width: f64, height: f64, canvas_width: f64, canvas_height: f64,
                                     mode: ResizeMode) -> Result<(i64, i64), String> {
    check_reference_image_dims(width, height, canvas_width, canvas_height)?;
    let short_edge = width.min(height);
    let scale = match mode {
        ResizeMode::Match => 1f64.min(((canvas_width * canvas_height) / (width * height)).sqrt()),
        ResizeMode::Max => 1f64.min(REFERENCE_IMAGE_SHORT_EDGE / short_edge),
        ResizeMode::Diffusers => REFERENCE_IMAGE_SHORT_EDGE / short_edge,
    };
    Ok((nearest_multiple(width * scale, REFERENCE_IMAGE_MULTIPLE),
        nearest_multiple(height * scale, REFERENCE_IMAGE_MULTIPLE)))
}

/// The same with the raw `mode` argument, checked after the dimensions as the Python function does (the front
/// door has already validated the mode when the sampling params were built).
pub fn resolve_reference_image_shape_raw(width: f64, height: f64, canvas_width: f64, canvas_height: f64,
                                         mode: &str) -> Result<(i64, i64), String> {
    check_reference_image_dims(width, height, canvas_width, canvas_height)?;
    resolve_reference_image_shape(width, height, canvas_width, canvas_height, ResizeMode::parse(mode)?)
}

/// `minimax_h3_sample_reference_video_frames`: the decoded-frame indices Qwen sees (stride 24 / 2 = 12) and the
/// per-temporal-block timestamps (the frame list padded to the temporal patch with its last entry; each block's
/// timestamp is the mean of its first and last sampled-frame time).
pub fn qwen_video_sample(n_frames: usize) -> Result<(Vec<usize>, Vec<f64>), String> {
    if n_frames == 0 {
        return Err("Qwen reference-video sampling requires non-empty [T,H,W,C] frames".into());
    }
    let stride = (SUPPORTED_FPS as f64 / QWEN_VIDEO_SAMPLE_FPS) as usize;
    let idx: Vec<usize> = (0..n_frames).step_by(stride).collect();
    let mut ts: Vec<f64> = (0..idx.len()).map(|i| i as f64 / QWEN_VIDEO_SAMPLE_FPS).collect();
    let pad = (QWEN_TEMPORAL_PATCH - ts.len() % QWEN_TEMPORAL_PATCH) % QWEN_TEMPORAL_PATCH;
    let last = *ts.last().unwrap();
    ts.extend(std::iter::repeat_n(last, pad));
    let blocks = ts.chunks(QWEN_TEMPORAL_PATCH).map(|c| (c[0] + c[QWEN_TEMPORAL_PATCH - 1]) / 2.0).collect();
    Ok((idx, blocks))
}

/// `f"<{t:.1f} seconds>"` (Python rounds the exact binary value half to even, as Rust's formatter does).
pub fn timestamp_text(t: f64) -> String {
    format!("<{t:.1} seconds>")
}

/// `minimax_h3_align_frame_count`: snap up to the 17n + 5 boundary (1 for a non-positive count).
pub fn align_frame_count(c: i64) -> i64 {
    if c <= 0 { 1 } else { c + (5 - c).rem_euclid(17) }
}

/// `_reference_video_target_frame_count` from a resolved duration: align(int(round(duration * fps))).
pub fn reference_video_target_frames(duration_seconds: f64, fps: i64) -> i64 {
    align_frame_count((duration_seconds * fps as f64).round_ties_even() as i64)
}

/// The reference-audio duration bound of the audio stage: frame_count / fps.
pub fn reference_audio_max_duration(frame_count: i64, fps: i64) -> f64 {
    frame_count as f64 / fps as f64
}

/// Which material chain a reference audio comes from.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AudioChain {
    /// a pure audio reference: source rate kept
    Audio,
    /// the soundtrack of a video / video_audio reference: 44.1 kHz
    VideoSoundtrack,
}

/// `_load_waveform`'s ffmpeg argv (ffmpeg writes interleaved stereo f32le to stdout). argv[0] is the program as
/// SGLang names it; the caller runs the pinned /usr/bin/ffmpeg.
pub fn audio_ffmpeg_argv(path: &str, chain: AudioChain, max_duration_seconds: Option<f64>, start_time_seconds: f64)
                         -> Result<Vec<String>, String> {
    if let Some(d) = max_duration_seconds {
        if !d.is_finite() || d <= 0.0 {
            return Err("reference audio duration bound must be positive".into());
        }
    }
    if !start_time_seconds.is_finite() || start_time_seconds < 0.0 {
        return Err("reference audio start time must be non-negative".into());
    }
    let mut c: Vec<String> = ["ffmpeg", "-v", "error"].map(String::from).to_vec();
    if start_time_seconds > 0.0 {
        c.extend(["-ss".into(), fmt_g_prec(start_time_seconds, 9)]);
    }
    c.extend(["-i", path, "-map", "0:a:0", "-vn", "-ac", "2"].map(String::from));
    if chain == AudioChain::VideoSoundtrack {
        c.extend(["-ar".into(), "44100".into()]);
    }
    if let Some(d) = max_duration_seconds {
        c.extend(["-t".into(), fmt_g_prec(d, 9)]);
    }
    c.extend(["-f", "f32le", "pipe:1"].map(String::from));
    Ok(c)
}

/// `minimax_h3_decode_reference_video_frames`' ffmpeg argv without the output (SGLang appends `pipe:<fd>`):
/// display rotation, CFR at `fps`, direct Lanczos scale, square pixels, at most `target_frame_count` RGB24
/// frames.
pub fn video_ffmpeg_argv(path: &str, target_width: i64, target_height: i64, target_frame_count: i64, fps: f64,
                         start_time_seconds: f64) -> Result<Vec<String>, String> {
    if target_frame_count <= 0 {
        return Err("target_frame_count must be positive".into());
    }
    if target_width <= 0 || target_height <= 0 {
        return Err("target reference-video dimensions must be positive".into());
    }
    if !fps.is_finite() || fps <= 0.0 {
        return Err("reference-video fps must be positive".into());
    }
    if !start_time_seconds.is_finite() || start_time_seconds < 0.0 {
        return Err("reference-video start time must be non-negative".into());
    }
    let filters = format!("fps={},scale={target_width}:{target_height}:flags=lanczos,setsar=1",
                          crate::sgl_front::fmt_g(fps));
    let mut c: Vec<String> = ["ffmpeg", "-v", "error"].map(String::from).to_vec();
    if start_time_seconds > 0.0 {
        c.extend(["-ss".into(), fmt_g_prec(start_time_seconds, 9)]);
    }
    c.extend(["-i".into(), path.into(), "-map".into(), "0:v:0".into(), "-an".into(), "-vf".into(), filters,
              "-frames:v".into(), target_frame_count.to_string(), "-f".into(), "rawvideo".into(),
              "-pix_fmt".into(), "rgb24".into()]);
    Ok(c)
}

/// One ref2va condition in request order, for the Qwen presentation.
#[derive(Clone, Debug, PartialEq)]
pub enum PresCond {
    /// an image reference with its Qwen token count (grid t*h*w / merge^2)
    Image { tokens: usize },
    /// a pure audio reference, or the soundtrack of a video reference (label only)
    Audio,
    /// a video reference: per temporal block (token count, timestamp)
    Video { blocks: Vec<(usize, f64)> },
}

/// `minimax_h3_ref2va_video_presentation` (and `minimax_h3_ref2va_presentation`, its video-free case) ->
/// (ids, text_token_tags). Ordinals count per type from 1: `<Picture i>: ` + image block, `<Audio j>: `,
/// `<Video k>: ` + per block `<{t:.1f} seconds>` + video block; then the prompt. `text_ids` tokenizes with
/// add_special_tokens=False.
pub fn ref2va_presentation(text_ids: &dyn Fn(&str) -> Result<Vec<u32>, String>, prompt_ids: &[u32],
                           conds: &[PresCond]) -> Result<(Vec<u32>, Vec<i64>), String> {
    if prompt_ids.is_empty() {
        return Err("prompt must be non-empty".into());
    }
    let (mut ids, mut tags) = (Vec::new(), Vec::new());
    let text = |ids: &mut Vec<u32>, tags: &mut Vec<i64>, s: &str| -> Result<(), String> {
        let t = text_ids(s)?;
        tags.extend(std::iter::repeat_n(1i64, t.len()));
        ids.extend(t);
        Ok(())
    };
    let vision = |ids: &mut Vec<u32>, tags: &mut Vec<i64>, pad: u32, n: usize| {
        ids.push(VISION_START_ID);
        ids.extend(std::iter::repeat_n(pad, n));
        ids.push(VISION_END_ID);
        tags.extend(std::iter::repeat_n(0i64, n + 2));
    };
    let (mut ni, mut na, mut nv) = (0usize, 0usize, 0usize);
    for c in conds {
        match c {
            PresCond::Image { tokens } => {
                ni += 1;
                if *tokens == 0 {
                    return Err("image_token_count required for an image reference".into());
                }
                text(&mut ids, &mut tags, &format!("<Picture {ni}>: "))?;
                vision(&mut ids, &mut tags, IMAGE_PAD_ID, *tokens);
            }
            PresCond::Audio => {
                na += 1;
                text(&mut ids, &mut tags, &format!("<Audio {na}>: "))?;
            }
            PresCond::Video { blocks } => {
                nv += 1;
                if blocks.is_empty() {
                    return Err("video reference requires block token counts and timestamps".into());
                }
                text(&mut ids, &mut tags, &format!("<Video {nv}>: "))?;
                for &(n, t) in blocks {
                    if n == 0 {
                        return Err("video block token count must be positive".into());
                    }
                    text(&mut ids, &mut tags, &timestamp_text(t))?;
                    vision(&mut ids, &mut tags, VIDEO_PAD_ID, n);
                }
            }
        }
    }
    ids.extend_from_slice(prompt_ids);
    tags.extend(std::iter::repeat_n(1i64, prompt_ids.len()));
    Ok((ids, tags))
}

/// The ffmpeg the release was validated with (Ubuntu 24.04's package); the default of [`media_ffmpeg`].
pub const FFMPEG: &str = "/usr/bin/ffmpeg";

/// The launcher passes the configured reference-media decoder (`media.media_ffmpeg`) and probe (`media.ffprobe`)
/// to every rank in these variables.
pub const ENV_MEDIA_FFMPEG: &str = "IG_MXH3_MEDIA_FFMPEG";
pub const ENV_FFPROBE: &str = "IG_MXH3_FFPROBE";

/// The ffmpeg that decodes ref2va reference videos and audio: [`ENV_MEDIA_FFMPEG`], else [`FFMPEG`].
pub fn media_ffmpeg() -> &'static str {
    static P: std::sync::OnceLock<String> = std::sync::OnceLock::new();
    P.get_or_init(|| tool_from(std::env::var(ENV_MEDIA_FFMPEG).ok(), FFMPEG))
}

fn tool_from(v: Option<String>, default: &str) -> String {
    v.filter(|s| !s.is_empty()).unwrap_or_else(|| default.to_string())
}

/// A command for the media tool `program` with LD_LIBRARY_PATH / LD_PRELOAD removed, so whichever ffmpeg / ffprobe
/// is configured loads its own libraries, not the server's CUDA runtime directories.
pub fn media_command(program: &str) -> std::process::Command {
    let mut c = std::process::Command::new(program);
    c.env_remove("LD_LIBRARY_PATH").env_remove("LD_PRELOAD");
    c
}

/// The text of the start-up warning when the media tools are not the pinned ones.
pub const TEXT_MEDIA_TOOLS_UNPINNED: &str =
    "reference video / audio decoding is not guaranteed byte-identical to SGLang";

/// The pinned media tools: Ubuntu's ffmpeg 6.1.1-3ubuntu5 programs and the
/// libav* / libsw* / libpostproc shared libraries they load (sha256 of the resolved files). Both programs run
/// with LD_LIBRARY_PATH / LD_PRELOAD removed, so the loader resolves exactly these.
pub const MEDIA_TOOL_PINS: &[(&str, &str)] = &[
    ("/usr/bin/ffmpeg", "ed16af623947494a72e284b6eb8ff225f2da22b38b5d5069c2fd4b4ba3384e41"),
    ("/usr/bin/ffprobe", "272f6ebc634a63d9c8b4ca68e964119d980f25154e5aa2c35e5487da48e9a58f"),
    ("/lib/x86_64-linux-gnu/libavcodec.so.60", "8231c9aecba7d02c132de0e16195ccb3e8002a235a5f364b3635df09e7f513e0"),
    ("/lib/x86_64-linux-gnu/libavdevice.so.60", "d4df19849bf3805bf76d0563366e7cbcb28bc2674a3bfa3e2465e8994f53fc6d"),
    ("/lib/x86_64-linux-gnu/libavfilter.so.9", "863ec5f6b0d32cbc64a10048e987a2bba79e3852abc73dfcb9a435158fc75f24"),
    ("/lib/x86_64-linux-gnu/libavformat.so.60", "5f0970c52b7723037a7f6357cc1931879513449f742240fff7c37ceb7175ac9f"),
    ("/lib/x86_64-linux-gnu/libavutil.so.58", "11b0836441b899e1b2183fc10eda5a5f637c03547fdfe5b97774e2cbd5aeb72c"),
    ("/lib/x86_64-linux-gnu/libpostproc.so.57", "f282fc8370aad3d9246de333c0e6c356834cf16077a7fed3437da75ab29a99ed"),
    ("/lib/x86_64-linux-gnu/libswresample.so.4", "d6ca325614995109ee64b2b2e7dc2d2e5a6a67daba26fed101f0a44b65abc1b1"),
    ("/lib/x86_64-linux-gnu/libswscale.so.7", "a2122c6342e9457a9b7faab2d3f7018f3634fdac4d0b25b8ea974eae0277d78c"),
];

/// Server-start comparison with [`MEDIA_TOOL_PINS`]: one line per file that differs or cannot be read, empty when
/// all match. `ffmpeg` / `ffprobe` are the programs the server runs; they stand in for the pinned programs'
/// entries (the shared libraries are compared at their pinned paths). A mismatch is not an error: the server
/// starts and logs [`media_tools_warning`].
pub fn media_tool_mismatches(ffmpeg: &str, ffprobe: &str) -> Vec<String> {
    let mut out = Vec::new();
    for (pinned, want) in MEDIA_TOOL_PINS {
        let path = match *pinned {
            p if p == FFMPEG => ffmpeg,
            p if p == crate::sgl_front::media::FFPROBE => ffprobe,
            p => p,
        };
        match std::fs::read(path) {
            Ok(b) => {
                let got = crate::sha256::sha256_hex(&b);
                if got != *want {
                    out.push(format!("{path}: sha256 {got}, validated {want}"));
                }
            }
            Err(e) => out.push(format!("{path}: {e}")),
        }
    }
    out
}

/// The WARN line for [`media_tool_mismatches`], None when there is none.
pub fn media_tools_warning(mismatches: &[String]) -> Option<String> {
    if mismatches.is_empty() {
        return None;
    }
    Some(format!("WARN media tools differ from the validated Ubuntu ffmpeg 6.1.1-3ubuntu5 ({}): {TEXT_MEDIA_TOOLS_UNPINNED}",
                 mismatches.join("; ")))
}

/// Run one ffmpeg argv (argv[0] replaced by `program`) and return its stdout; a non-zero exit is an error
/// carrying the tail of stderr (SGLang's `subprocess.run(check=True)` raises at job time).
pub fn run_ffmpeg(program: &str, argv: &[String]) -> Result<Vec<u8>, String> {
    let out = media_command(program).args(&argv[1..]).output().map_err(|e| format!("{program}: {e}"))?;
    if !out.status.success() {
        let err = String::from_utf8_lossy(&out.stderr);
        let tail: String = err.chars().rev().take(400).collect::<Vec<_>>().into_iter().rev().collect();
        return Err(format!("ffmpeg exited with {}: {tail}", out.status));
    }
    Ok(out.stdout)
}

/// `minimax_h3_decode_reference_video_frames`: one ffmpeg pass to `[T, H, W, 3]` RGB24 (T <= target frames).
/// Returns (frames, T).
pub fn decode_reference_video_frames(program: &str, path: &str, target_width: i64, target_height: i64,
                                     target_frame_count: i64, fps: f64, start_time_seconds: f64)
                                     -> Result<(Vec<u8>, usize), String> {
    let mut argv = video_ffmpeg_argv(path, target_width, target_height, target_frame_count, fps, start_time_seconds)?;
    argv.push("pipe:1".into());
    let payload = run_ffmpeg(program, &argv)?;
    let n = reference_video_frame_count(payload.len(), target_width, target_height, path)?;
    Ok((payload, n))
}

/// The frame count of an RGB24 reference-video payload of `len` bytes (the checks of
/// [`decode_reference_video_frames`], shared with the memfd decode of `sgl_video_share`).
pub fn reference_video_frame_count(len: usize, target_width: i64, target_height: i64, path: &str)
                                   -> Result<usize, String> {
    let frame_bytes = (target_width * target_height * 3) as usize;
    if len == 0 {
        return Err(format!("reference video has no frames: {path}"));
    }
    if len % frame_bytes != 0 {
        return Err(format!("ffmpeg returned a partial reference-video frame: {len} bytes for {target_width}x{target_height} RGB24"));
    }
    Ok(len / frame_bytes)
}

/// `_load_waveform` + the 32 kHz resample of `minimax_h3_encode_reference_audio_rows`: channel-major [2, n]
/// float32 at 32 kHz, and n. `source_sample_rate` is the probed rate (pure audio chain only).
pub fn load_reference_waveform_32k(program: &str, path: &str, chain: AudioChain, max_duration_seconds: Option<f64>,
                                   start_time_seconds: f64, source_sample_rate: Option<u32>)
                                   -> Result<(Vec<f32>, usize), String> {
    let rate = match chain {
        AudioChain::Audio => match source_sample_rate {
            Some(r) if r > 0 => r,
            _ => return Err("reference audio sample rate must be positive".into()),
        },
        AudioChain::VideoSoundtrack => 44100,
    };
    let argv = audio_ffmpeg_argv(path, chain, max_duration_seconds, start_time_seconds)?;
    let payload = run_ffmpeg(program, &argv)?;
    if payload.len() % 8 != 0 {
        return Err(format!("ffmpeg returned a partial reference-audio sample frame: {} bytes", payload.len()));
    }
    let n = payload.len() / 8;
    if n == 0 {
        return Err(format!("reference audio is empty: {path}"));
    }
    let mut wave = vec![0f32; 2 * n];
    for (i, fr) in payload.chunks_exact(8).enumerate() {
        wave[i] = f32::from_le_bytes(fr[..4].try_into().unwrap());
        wave[n + i] = f32::from_le_bytes(fr[4..].try_into().unwrap());
    }
    crate::sgl_resample::resample_to_32k(&wave, 2, rate)
}

/// `minimax_h3_prepared_reference_image` for one image: `exif_transpose(open(bytes)).convert("RGB")`, then
/// `minimax_h3_resize_reference_image` (Lanczos to the admitted 32-aligned shape unless it already matches).
pub fn prepare_reference_image(data: &[u8], libs: &crate::sgl_image::Libs, target_width: i64, target_height: i64)
                               -> Result<crate::sgl_image::RgbImage, String> {
    if target_width <= 0 || target_height <= 0 {
        return Err("reference image target dimensions must be positive".into());
    }
    if target_width % REFERENCE_IMAGE_MULTIPLE != 0 || target_height % REFERENCE_IMAGE_MULTIPLE != 0 {
        return Err(format!("reference image target dimensions must be aligned to {REFERENCE_IMAGE_MULTIPLE}"));
    }
    let img = crate::sgl_image::load_display_rgb(data, libs).map_err(|e| e.to_string())?.image;
    Ok(crate::sgl_image::resize_lanczos(&img, target_width as usize, target_height as usize))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn media_tools_follow_the_configuration() {
        assert_eq!(tool_from(None, FFMPEG), FFMPEG);
        assert_eq!(tool_from(Some(String::new()), FFMPEG), FFMPEG);
        assert_eq!(tool_from(Some("/opt/ff/bin/ffmpeg".into()), FFMPEG), "/opt/ff/bin/ffmpeg");
        // whatever ffmpeg is configured (another one on PATH too) runs without the server's library path
        let c = media_command("/opt/ff/bin/ffmpeg");
        let removed: Vec<_> = c.get_envs().filter(|(_, v)| v.is_none()).map(|(k, _)| k.to_owned()).collect();
        assert!(removed.iter().any(|k| k == "LD_LIBRARY_PATH"));
        assert!(removed.iter().any(|k| k == "LD_PRELOAD"));
    }

    #[test]
    fn unpinned_media_tools_warn_and_do_not_fail() {
        let d = std::env::temp_dir().join(format!("mxh3-media-pins-{}", std::process::id()));
        std::fs::create_dir_all(&d).unwrap();
        let ff = d.join("ffmpeg");
        std::fs::write(&ff, b"not the validated ffmpeg").unwrap();
        let ff = ff.to_string_lossy().to_string();
        let gone = d.join("ffprobe").to_string_lossy().to_string();
        let m = media_tool_mismatches(&ff, &gone);
        assert!(m.iter().any(|l| l.starts_with(&format!("{ff}: sha256 "))), "{m:?}");
        assert!(m.iter().any(|l| l.starts_with(&gone)), "{m:?}");
        let w = media_tools_warning(&m).unwrap();
        assert!(w.starts_with("WARN media tools"));
        assert!(w.contains(TEXT_MEDIA_TOOLS_UNPINNED));
        assert_eq!(media_tools_warning(&[]), None);
        let _ = std::fs::remove_dir_all(&d);
    }

    #[test]
    fn reference_image_shapes() {
        let d = ResizeMode::Diffusers;
        assert_eq!(resolve_reference_image_shape(1024.0, 768.0, 1344.0, 768.0, d).unwrap(), (2720, 2048));
        assert_eq!(resolve_reference_image_shape(4000.0, 3000.0, 1344.0, 768.0, ResizeMode::Max).unwrap(), (2720, 2048));
        assert_eq!(resolve_reference_image_shape(500.0, 400.0, 1344.0, 768.0, ResizeMode::Max).unwrap(), (512, 384));
        assert_eq!(resolve_reference_image_shape(10.0, 10.0, 1344.0, 768.0, ResizeMode::Match).unwrap(), (32, 32));
        assert!(resolve_reference_image_shape(401.0, 100.0, 1344.0, 768.0, d).is_err());
        assert!(ResizeMode::parse(" MATCH ").is_ok() && ResizeMode::parse("fit").is_err());
        assert!(ResizeMode::parse("\u{1f}max\u{1c}").is_ok());
        assert_eq!(ResizeMode::parse(" Fit\t").unwrap_err(),
                   "reference_resize_mode must be one of ['diffusers', 'match', 'max'], got 'fit'");
        assert!(resolve_reference_image_shape_raw(401.0, 100.0, 1.0, 1.0, "fit").unwrap_err().contains("ratio"));
    }

    #[test]
    fn qwen_sampling_and_timestamps() {
        let (idx, ts) = qwen_video_sample(97).unwrap();
        assert_eq!(idx, vec![0, 12, 24, 36, 48, 60, 72, 84, 96]);
        assert_eq!(ts, vec![0.25, 1.25, 2.25, 3.25, 4.0]);
        let s: Vec<String> = ts.iter().map(|&t| timestamp_text(t)).collect();
        assert_eq!(s, ["<0.2 seconds>", "<1.2 seconds>", "<2.2 seconds>", "<3.2 seconds>", "<4.0 seconds>"]);
        assert_eq!(timestamp_text(0.75), "<0.8 seconds>");
    }

    #[test]
    fn frame_counts_and_argv() {
        assert_eq!(align_frame_count(96), 107);
        assert_eq!(reference_video_target_frames(4.0, 24), 107);
        let a = audio_ffmpeg_argv("/x.mp4", AudioChain::VideoSoundtrack, Some(107.0 / 24.0), 1.5).unwrap();
        assert_eq!(a.join(" "), "ffmpeg -v error -ss 1.5 -i /x.mp4 -map 0:a:0 -vn -ac 2 -ar 44100 -t 4.45833333 -f f32le pipe:1");
        let v = video_ffmpeg_argv("/x.mp4", 1344, 768, 107, 24.0, 0.0).unwrap();
        assert_eq!(v.join(" "), "ffmpeg -v error -i /x.mp4 -map 0:v:0 -an -vf fps=24,scale=1344:768:flags=lanczos,setsar=1 \
                                 -frames:v 107 -f rawvideo -pix_fmt rgb24");
    }
}
