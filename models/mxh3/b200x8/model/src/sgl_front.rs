//! The POST /v1/videos front door (R3 G2b item 1, gate C-a): SGLang 0.5.23's synchronous request checks for
//! t2va and fl2va, in SGLang's order, with its status codes and texts, then what mxh3 does not serve.
//!
//! Order (SGLang `video_api.create_video` -> `MiniMaxH3SamplingParams` -> `minimax_h3_prepare_for_queue`
//! -> `expand_request_outputs`):
//! 1. [`sgl_serve::parse_video_draft`]: transport, sampling-parameter and canonical-request checks (400).
//!    mxh3 adds ref2va's reference counts there (the model card's limits: 9 images, 3 videos, 3 audio clips,
//!    12 files in all), before any work directory, media read or queue.
//! 2. fl2va pre-queue (`prequeue.py`, `material_io.py`, `resolved_plan.py`):
//!    - an explicit `target.aspect_ratio` is parsed (any integer W:H in 1:4..4:1) before any material;
//!    - each key frame in request order is localized and validated: local path / `file://`, `http(s)://`
//!      ([`http`]), `data:` / `base64://`, `tar+offset://` / `tar+b64header://` ([`tar`]); other schemes and missing files are HTTP 500 with the body
//!      `Internal Server Error`, like every non-ValueError in SGLang; the bytes then go through Pillow's
//!      open + `exif_transpose` ([`crate::sgl_image::probe`]) and the JPEG / PNG / WEBP format rule;
//!    - `auto` takes the first key frame's display (EXIF-transposed) size, else the last key frame's.
//! 3. The seed-list length (`expand_request_outputs`).
//! 4. mxh3 only (400, frozen texts): quality, short_edge >= 240, output_compression ([`VideoDraft::finish`]);
//!    canvases under 65,536 pixels (the Qwen processor's resize is not ported); canvas / frame-count /
//!    audio-length evidence ([`sgl_serve::shape_has_evidence`]); prompts of 1..=512 tokens; optionally the
//!    reservation ([`crate::sgl_reserve`]).
//!
//! Two switches (defaults = SGLang's behaviour):
//! - `IG_MXH3_REMOTE_MEDIA=0` refuses http(s) material URIs ([`TEXT_REMOTE_OFF`]);
//! - `IG_MXH3_LOCAL_MEDIA_ROOT=<dir>` restricts local paths and `file://` URIs to that directory (after
//!   resolving symlinks) ([`TEXT_LOCAL_ROOT`]).
//!   The same switch applies to the tar file behind `tar+offset://` / `tar+b64header://` URIs
//!   ([`TEXT_TAR_ROOT`]); those URIs are otherwise read as SGLang reads them ([`tar`]).
//!
//! SGLang re-opens a local key frame when the job runs (`canvas.minimax_h3_prepared_keyframes`); a file that
//! vanished or changed then fails the job. [`reload_keyframes`] is that job-time step for the pipeline, and
//! [`job_failure_message`] the job record's error text.
//! English-only code.

pub mod http;
mod tar;
pub mod media;
pub mod ref2va;

use std::path::PathBuf;
use std::time::Duration;

use crate::sgl_image::{self as si, ErrorKind};
use crate::sgl_prep::Geometry;
use crate::sgl_reserve::Task;
use crate::sgl_serve::{parse_video_draft, py_repr, shape_has_evidence_for, Keyframe, VideoDraft, VideoJob};

/// The longest prompt served (tokens of the prompt alone; fl2va adds the key-frame rows on top).
pub const MAX_PROMPT_TOKENS: usize = 512;
/// `IG_MXH3_REMOTE_MEDIA`: "0" refuses http(s) material URIs; "1" or unset fetches them like SGLang.
pub const ENV_REMOTE_MEDIA: &str = "IG_MXH3_REMOTE_MEDIA";
/// `IG_MXH3_LOCAL_MEDIA_ROOT`: when set, local paths and file:// URIs must resolve inside this directory.
pub const ENV_LOCAL_MEDIA_ROOT: &str = "IG_MXH3_LOCAL_MEDIA_ROOT";
/// `IG_MXH3_REF2VA_WORKDIR` (G8a gates): when set, the front door admits ref2va and copies fetched materials under
/// this directory.
pub const ENV_REF2VA_WORKDIR: &str = "IG_MXH3_REF2VA_WORKDIR";
/// `material_io.minimax_h3_localize_material_uri(timeout_s=120.0)`.
pub const HTTP_TIMEOUT: Duration = Duration::from_secs(120);

/// mxh3-only texts (frozen; `{i}` is the condition index).
/// ref2va on a server that does not load Ref2VA (G2's text).
pub const TEXT_REF2VA_OFF: &str = "task 'ref2va' is not served by mxh3 (t2va only)";
/// A pure audio reference whose source rate has no recorded resample kernel (`sgl_resample`).
pub const TEXT_RESAMPLE_RATE: &str = "conditions[{i}]: reference audio at {sr} Hz is not served by mxh3 (served source \
                                      rates: 8000, 11025, 12000, 16000, 22050, 24000, 32000, 44100, 48000, 64000, 88200, \
                                      96000, 176400, 192000 Hz)";
pub const TEXT_REMOTE_OFF: &str = "conditions[{i}].uri: http(s) material URIs are disabled on this server (IG_MXH3_REMOTE_MEDIA=0)";
pub const TEXT_LOCAL_ROOT: &str =
    "conditions[{i}].uri: local material paths must be inside the server's media directory (IG_MXH3_LOCAL_MEDIA_ROOT)";
pub const TEXT_TAR_ROOT: &str =
    "conditions[{i}].uri: tar material files must be inside the server's media directory (IG_MXH3_LOCAL_MEDIA_ROOT)";
pub const TEXT_NOT_PORTED: &str = "conditions[{i}]: the image needs a Pillow step mxh3 does not reproduce ({reason})";
pub const TEXT_TINY_CANVAS: &str = "canvas {w}x{h} is not served by mxh3: canvases under 65536 pixels need the Qwen \
                                    image processor's resize, which mxh3 does not reproduce";
pub const TEXT_PROMPT_LEN: &str = "prompts of 1..={max} tokens are served, got {n}";
pub const TEXT_JOB_CHANGED: &str = "conditions[{i}]: the key frame changed after the request was accepted and no longer decodes";

/// SGLang's texts for the image checks (`_validate_localized_media`).
pub const TEXT_IMAGE_INVALID: &str = "MiniMax H3 image material is invalid";
pub const TEXT_IMAGE_FORMAT: &str = "MiniMax H3 image material uses an unsupported format";

/// A rejected POST: 400 with `{"detail": ...}` (FastAPI HTTPException), or 500 with the plain body
/// `Internal Server Error` (Starlette's ServerErrorMiddleware) for every exception SGLang does not map.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PostError {
    pub status: u16,
    /// The 400 text; for a 500, what happened (logged by the server, never sent).
    pub detail: String,
}

impl PostError {
    pub fn bad(detail: impl Into<String>) -> PostError {
        PostError { status: 400, detail: detail.into() }
    }

    pub fn internal(why: impl Into<String>) -> PostError {
        PostError { status: 500, detail: why.into() }
    }

    pub fn content_type(&self) -> &'static str {
        if self.status == 400 { "application/json" } else { "text/plain; charset=utf-8" }
    }

    pub fn body(&self) -> Vec<u8> {
        if self.status == 400 {
            serde_json::to_vec(&serde_json::json!({ "detail": self.detail })).unwrap()
        } else {
            b"Internal Server Error".to_vec()
        }
    }
}

/// The front door's configuration (built once at server start).
pub struct FrontDoor {
    /// The Pillow wheel's native libraries (`IG_MXH3_PILLOW_LIBS`); None: every key frame is a 500.
    pub libs: Option<si::Libs>,
    pub remote_media: bool,
    /// Canonical directory, when local paths are restricted.
    pub local_media_root: Option<PathBuf>,
    pub http_timeout: Duration,
    /// The resident reservation and world size; None skips the capacity check.
    pub reservation: Option<(crate::sgl_reserve::Reservation, usize)>,
    /// G8b (combined server): ref2va's reservation (its R state); None: ref2va checks `reservation`.
    pub reservation_ref2va: Option<crate::sgl_reserve::Reservation>,
    /// ref2va (G8a): the pinned media tools and the request work directory root; None refuses ref2va.
    pub ref2va: Option<Ref2vaTools>,
}

/// What the ref2va pre-queue needs from the server.
#[derive(Clone, Debug)]
pub struct Ref2vaTools {
    /// [`media::ffprobe`]: the configured probe
    pub ffprobe: String,
    /// per-request material copies go to a fresh directory under here
    pub workdir_root: PathBuf,
}

impl FrontDoor {
    pub fn from_env() -> Result<FrontDoor, String> {
        Self::from_vars(|k| std::env::var(k).ok())
    }

    /// From `IG_MXH3_PILLOW_LIBS`, [`ENV_REMOTE_MEDIA`] and [`ENV_LOCAL_MEDIA_ROOT`] as `get` returns them.
    pub fn from_vars(get: impl Fn(&str) -> Option<String>) -> Result<FrontDoor, String> {
        let remote_media = match get(ENV_REMOTE_MEDIA).as_deref() {
            None | Some("1") => true,
            Some("0") => false,
            Some(x) => return Err(format!("{ENV_REMOTE_MEDIA} must be 0 or 1, got {x:?}")),
        };
        let local_media_root = match get(ENV_LOCAL_MEDIA_ROOT).filter(|s| !s.is_empty()) {
            None => None,
            Some(d) => {
                let c = std::fs::canonicalize(&d).map_err(|e| format!("{ENV_LOCAL_MEDIA_ROOT}={d}: {e}"))?;
                if !c.is_dir() {
                    return Err(format!("{ENV_LOCAL_MEDIA_ROOT}={d} is not a directory"));
                }
                Some(c)
            }
        };
        // G8a gates: ref2va admission with copies under this directory (the serving process sets it itself)
        let ref2va = match get(ENV_REF2VA_WORKDIR).filter(|s| !s.is_empty()) {
            None => None,
            Some(d) => {
                let c = std::fs::canonicalize(&d).map_err(|e| format!("{ENV_REF2VA_WORKDIR}={d}: {e}"))?;
                let ffprobe = media::ffprobe();
                let m = crate::sgl_ref2va::media_tool_mismatches(crate::sgl_ref2va::media_ffmpeg(), &ffprobe);
                if let Some(w) = crate::sgl_ref2va::media_tools_warning(&m) {
                    eprintln!("{w}");
                }
                Some(Ref2vaTools { ffprobe, workdir_root: c })
            }
        };
        Ok(FrontDoor {
            libs: get("IG_MXH3_PILLOW_LIBS").map(si::Libs::new),
            remote_media,
            local_media_root,
            http_timeout: HTTP_TIMEOUT,
            reservation: None,
            reservation_ref2va: None,
            ref2va,
        })
    }
}

/// Where a key frame's bytes came from.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Source {
    /// A local path (or file:// URI), as SGLang opens it; re-opened when the job runs.
    Local(PathBuf),
    /// http(s) / data / base64 / tar member: SGLang keeps its copy for the job; so do we (the bytes).
    Fetched,
}

/// One validated key frame.
#[derive(Clone, Debug)]
pub struct Material {
    pub keyframe: Keyframe,
    pub source: Source,
    pub bytes: Vec<u8>,
    pub facts: si::ProbeFacts,
}

/// An accepted POST: the job, its resolved shape and everything later stages need.
#[derive(Clone, Debug)]
pub struct Admitted {
    pub job: VideoJob,
    pub geometry: Geometry,
    /// `explicit_target` | `policy_default` (t2va auto) | `first_keyframe` | `last_keyframe`.
    pub geometry_source: &'static str,
    /// The prompt's token ids (`tokenizer(prompt, add_special_tokens=False)`).
    pub prompt_ids: Vec<u32>,
    /// fl2va key frames in request order (empty for t2va and ref2va).
    pub materials: Vec<Material>,
    /// ref2va: the pre-queue result (conditions, probes, per-material shapes).
    pub ref2va: Option<ref2va::Ref2vaPre>,
    /// ref2va: the packed-row upper bounds (information: the worker checks the exact rows).
    pub ref2va_rows: Option<crate::sgl_reserve::Rows>,
}

impl Admitted {
    /// Image tokens of one key frame on this canvas (Qwen patch 16, merge 2; the canvas is 32-aligned).
    pub fn image_tokens(&self) -> usize {
        (self.geometry.width / 32 * (self.geometry.height / 32)) as usize
    }

    /// Row counts of the packed sequence: text = prompt + per key frame (image tokens + the 8 tag rows), cond =
    /// one latent frame per key frame, audio, video.
    pub fn rows(&self) -> crate::sgl_reserve::Rows {
        if let Some(r) = self.ref2va_rows {
            return r;
        }
        let g = &self.geometry;
        let frame = (g.latent_h / 2 * (g.latent_w / 2)) as usize;
        let n = self.materials.len();
        crate::sgl_reserve::Rows {
            text: self.prompt_ids.len() + n * (self.image_tokens() + crate::sgl_encoder::FL2VA_TAG_ROWS),
            cond: n * frame,
            audio: 2 * g.audio_latent_t as usize,
            video: g.video_latent_t as usize * frame,
        }
    }
}

// ---------------------------------------------------------------------------------------------
// Python helpers.

/// Python `str.isspace` for one character.
fn py_space(c: char) -> bool {
    c.is_whitespace() || ('\x1c'..='\x1f').contains(&c)
}

/// Python `format(x, "g")`.
pub fn fmt_g(x: f64) -> String {
    fmt_g_prec(x, 6)
}

/// Python `format(x, ".<prec>g")` (prec >= 1).
pub fn fmt_g_prec(x: f64, prec: usize) -> String {
    if x == 0.0 {
        return if x.is_sign_negative() { "-0".into() } else { "0".into() };
    }
    if x.is_nan() {
        return "nan".into();
    }
    if x.is_infinite() {
        return if x > 0.0 { "inf".into() } else { "-inf".into() };
    }
    let p = prec.max(1) as i32;
    let e = format!("{x:.*e}", (p - 1) as usize);
    let (m, exp) = e.split_once('e').unwrap();
    let exp: i32 = exp.parse().unwrap();
    let strip = |s: &str| -> String {
        if s.contains('.') { s.trim_end_matches('0').trim_end_matches('.').to_string() } else { s.to_string() }
    };
    if !(-4..p).contains(&exp) {
        format!("{}e{}{:02}", strip(m), if exp < 0 { '-' } else { '+' }, exp.abs())
    } else {
        strip(&format!("{:.*}", (p - 1 - exp) as usize, x))
    }
}

/// Python `int(s)` (base 10, ASCII digits): None where Python raises ValueError. Returns (negative, digits).
fn py_int_digits(s: &str) -> Option<(bool, String)> {
    let t = s.trim_matches(py_space);
    let (neg, d) = match t.chars().next() {
        Some('+') => (false, &t[1..]),
        Some('-') => (true, &t[1..]),
        _ => (false, t),
    };
    if d.is_empty() || d.starts_with('_') || d.ends_with('_') || d.contains("__") {
        return None;
    }
    let digits: String = d.chars().filter(|&c| c != '_').collect();
    if !digits.bytes().all(|b| b.is_ascii_digit()) || digits.len() > 4300 {
        return None;
    }
    let digits = digits.trim_start_matches('0');
    Some((neg, if digits.is_empty() { "0".into() } else { digits.to_string() }))
}

/// `str(pathlib.PurePosixPath(p))`.
fn pathlib_str(p: &str) -> String {
    let root = if p.starts_with("//") && !p.starts_with("///") {
        "//"
    } else if p.starts_with('/') {
        "/"
    } else {
        ""
    };
    let parts: Vec<&str> = p.split('/').filter(|s| !s.is_empty() && *s != ".").collect();
    let s = format!("{root}{}", parts.join("/"));
    if s.is_empty() { ".".into() } else { s }
}

/// `Path(p).expanduser()`; Err when Python raises RuntimeError (an unknown `~user`).
fn expanduser(p: &str) -> Result<String, String> {
    let first = p.split('/').next().unwrap_or("");
    if !first.starts_with('~') {
        return Ok(p.to_string());
    }
    let home = if first == "~" {
        std::env::var("HOME").ok()
    } else {
        let user = &first[1..];
        std::fs::read_to_string("/etc/passwd").ok().and_then(|t| {
            t.lines().find_map(|l| {
                let f: Vec<&str> = l.split(':').collect();
                (f.len() >= 6 && f[0] == user).then(|| f[5].to_string())
            })
        })
    };
    match home {
        Some(h) => Ok(format!("{}{}", h.trim_end_matches('/'), &p[first.len()..])),
        None => Err("Could not determine home directory.".into()),
    }
}

/// `urllib.parse.urlsplit` (Python 3.12): scheme, netloc, path (query and fragment dropped).
struct Split {
    scheme: String,
    netloc: String,
    path: String,
}

fn urlsplit(uri: &str) -> Result<Split, String> {
    let mut url: String = uri.trim_start_matches(|c: char| c <= ' ').chars().filter(|c| !matches!(c, '\t' | '\r' | '\n')).collect();
    let mut scheme = String::new();
    if let Some(i) = url.find(':') {
        let head = &url[..i];
        if i > 0 && head.as_bytes()[0].is_ascii_alphabetic()
            && head.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'+' || b == b'-' || b == b'.')
        {
            scheme = head.to_ascii_lowercase();
            url = url[i + 1..].to_string();
        }
    }
    let mut netloc = String::new();
    if let Some(r) = url.strip_prefix("//") {
        let end = r.find(['/', '?', '#']).unwrap_or(r.len());
        netloc = r[..end].to_string();
        url = r[end..].to_string();
        if netloc.contains('[') != netloc.contains(']') {
            return Err("Invalid IPv6 URL".into());
        }
        if netloc.contains('[') {
            let hp = netloc.rsplit_once('@').map(|x| x.1).unwrap_or(&netloc);
            if let Some((before, bracketed)) = hp.split_once('[') {
                if !before.is_empty() {
                    return Err("Invalid IPv6 URL".into());
                }
                let (host, port) = bracketed.split_once(']').unwrap_or((bracketed, ""));
                if !port.is_empty() && !port.starts_with(':') {
                    return Err("Invalid IPv6 URL".into());
                }
                if let Some(v) = host.strip_prefix('v') {
                    let ok = v.split_once('.').is_some_and(|(h, rest)| {
                        !h.is_empty() && h.bytes().all(|b| b.is_ascii_hexdigit()) && !rest.is_empty()
                    });
                    if !ok {
                        return Err("IPvFuture address is invalid".into());
                    }
                } else {
                    match host.parse::<std::net::IpAddr>() {
                        Ok(std::net::IpAddr::V6(_)) => {}
                        Ok(std::net::IpAddr::V4(_)) => return Err("An IPv4 address cannot be in brackets".into()),
                        Err(_) => {
                            return Err(format!("{} does not appear to be an IPv4 or IPv6 address",
                                               py_repr(&serde_json::Value::String(host.to_string()))))
                        }
                    }
                }
            }
        }
    }
    let path = url.split('#').next().unwrap_or("").split('?').next().unwrap_or("").to_string();
    Ok(Split { scheme, netloc, path })
}

// ---------------------------------------------------------------------------------------------
// data: / base64:// material URIs (`_base64_uri_payload_start`, `_write_plain_base64`,
// `_write_escaped_base64`, `_stream_base64_material`).

const B64_HEADER_MAX: usize = 4 * 1024;

fn b64_val(c: u8) -> Option<u8> {
    match c {
        b'A'..=b'Z' => Some(c - b'A'),
        b'a'..=b'z' => Some(c - b'a' + 26),
        b'0'..=b'9' => Some(c - b'0' + 52),
        b'+' | b'-' => Some(62),
        b'/' | b'_' => Some(63),
        _ => None,
    }
}

/// `base64.b64decode(s, altchars=b"-_", validate=True)`, i.e. CPython 3.12's
/// `binascii.a2b_base64(strict_mode=True)` after mapping `-_` to `+/`: None where it raises.
fn b64decode_strict(s: &[u8]) -> Option<Vec<u8>> {
    if s.first() == Some(&b'=') {
        return None; // "Leading padding not allowed"
    }
    let mut out = Vec::with_capacity(s.len() / 4 * 3);
    let (mut quad_pos, mut pads, mut padding_started, mut left) = (0u8, 0u8, false, 0u32);
    for (i, &c) in s.iter().enumerate() {
        if c == b'=' {
            padding_started = true;
            if quad_pos >= 2 {
                pads += 1;
                if quad_pos + pads >= 4 {
                    // a complete pad sequence ends the input; anything after it is "Excess data after padding"
                    return (i + 1 == s.len()).then_some(out);
                }
            }
            continue;
        }
        let v = b64_val(c)? as u32; // "Only base64 data is allowed"
        if padding_started {
            return None; // "Discontinuous padding not allowed"
        }
        pads = 0;
        match quad_pos {
            0 => {
                left = v;
                quad_pos = 1;
            }
            1 => {
                out.push(((left << 2) | (v >> 4)) as u8);
                left = v & 0x0f;
                quad_pos = 2;
            }
            2 => {
                out.push(((left << 4) | (v >> 2)) as u8);
                left = v & 0x03;
                quad_pos = 3;
            }
            _ => {
                out.push(((left << 6) | v) as u8);
                quad_pos = 0;
            }
        }
    }
    // a dangling quantum: "cannot be 1 more than a multiple of 4" / "Incorrect padding"
    (quad_pos == 0).then_some(out)
}

fn base64_material(uri: &str) -> Result<Vec<u8>, String> {
    let start = if let Some(rest) = uri.strip_prefix("data:") {
        let sep = rest.find(',').ok_or("data URI must contain a comma separator")? + 5;
        if sep > B64_HEADER_MAX {
            return Err("data URI header is too large".into());
        }
        if !uri[..sep].contains(";base64") {
            return Err("data URI must use ;base64 encoding".into());
        }
        sep + 1
    } else if uri.starts_with("base64://") {
        let s = "base64://".len();
        match uri[s..].find(',') {
            Some(i) => {
                if i > B64_HEADER_MAX {
                    return Err("base64 URI header is too large".into());
                }
                s + i + 1
            }
            None => s,
        }
    } else {
        return Err("not a base64 material URI".into());
    };
    let payload = &uri[start..];
    let plain = {
        let body = payload.trim_end_matches('=');
        payload.len() - body.len() <= 2
            && body.bytes().all(|b| b.is_ascii_alphanumeric() || b"+/_-".contains(&b))
    };
    let check_size = |n: usize, pad: usize| -> Result<(), String> {
        if n == 0 {
            return Err("material URI base64 payload is empty".into());
        }
        if n % 4 == 1 || (pad > 0 && n % 4 != 0) {
            return Err("material URI has an invalid base64 payload length".into());
        }
        Ok(())
    };
    let (encoded, pad): (Vec<u8>, usize) = if plain {
        let pad = if payload.ends_with("==") { 2 } else { payload.ends_with('=') as usize };
        check_size(payload.len(), pad)?;
        (payload.as_bytes().to_vec(), pad)
    } else {
        let chars: Vec<char> = payload.chars().collect();
        let mut enc = Vec::new();
        let (mut pad, mut saw) = (0usize, false);
        let mut i = 0;
        while i < chars.len() {
            let mut c = chars[i];
            if c == '%' {
                if i + 2 >= chars.len() {
                    return Err("material URI has an invalid percent escape".into());
                }
                let h: String = chars[i + 1..i + 3].iter().collect();
                let v = py_int_hex2(&h).ok_or("material URI has an invalid percent escape")?;
                if v < 0 {
                    return Err("chr() arg not in range(0x110000)".into());
                }
                c = char::from_u32(v as u32).unwrap();
                i += 3;
            } else {
                i += 1;
            }
            if py_space(c) {
                continue;
            }
            if !c.is_ascii() {
                return Err("material URI base64 payload must be ASCII".into());
            }
            let b = c as u8;
            if b != b'=' && b64_val(b).is_none() {
                return Err(format!("material URI has an invalid base64 character {}",
                                   py_repr(&serde_json::Value::String(c.to_string()))));
            }
            if b == b'=' {
                saw = true;
                pad += 1;
                if pad > 2 {
                    return Err("material URI has invalid base64 padding".into());
                }
            } else if saw {
                return Err("material URI has data after base64 padding".into());
            }
            enc.push(b);
        }
        check_size(enc.len(), pad)?;
        (enc, pad)
    };
    let n = encoded.len();
    let mut padded = encoded;
    while padded.len() % 4 != 0 {
        padded.push(b'=');
    }
    let out = b64decode_strict(&padded).ok_or("material URI has an invalid base64 payload")?;
    let expect = (n * 3) / 4 - pad;
    if expect == 0 {
        return Err("material URI decoded payload is empty".into());
    }
    if out.len() != expect {
        return Err(format!("MiniMax H3 base64 decoded size {} != expected {expect}", out.len()));
    }
    Ok(out)
}

/// Python `int(two_chars, 16)`: hex digits with optional surrounding whitespace / sign.
fn py_int_hex2(s: &str) -> Option<i64> {
    let t = s.trim_matches(py_space);
    let (neg, d) = match t.chars().next() {
        Some('+') => (false, &t[1..]),
        Some('-') => (true, &t[1..]),
        _ => (false, t),
    };
    if d.is_empty() || !d.bytes().all(|b| b.is_ascii_hexdigit()) {
        return None;
    }
    let v = i64::from_str_radix(d, 16).ok()?;
    Some(if neg { -v } else { v })
}

// ---------------------------------------------------------------------------------------------
// Material localization (`minimax_h3_localize_material_uri`) and validation (`_validate_localized_media`).

fn with_i(t: &str, i: usize) -> String {
    t.replace("{i}", &i.to_string())
}

/// True when `IG_MXH3_LOCAL_MEDIA_ROOT` is set and `p` (symlinks resolved; lexically for a missing path)
/// lies outside it.
fn outside_root(fd: &FrontDoor, p: &std::path::Path) -> bool {
    let Some(root) = &fd.local_media_root else { return false };
    let abs = if p.is_absolute() { p.to_path_buf() } else { std::env::current_dir().unwrap_or_default().join(p) };
    let resolved = std::fs::canonicalize(&abs).unwrap_or_else(|_| {
        let mut out = PathBuf::new();
        for c in abs.components() {
            match c {
                std::path::Component::ParentDir => {
                    out.pop();
                }
                std::path::Component::CurDir => {}
                c => out.push(c),
            }
        }
        out
    });
    !resolved.starts_with(root)
}

/// `_checked_material_file` with SGLang's label, plus the local-root switch before it.
fn checked_local(fd: &FrontDoor, i: usize, path: &str) -> Result<PathBuf, PostError> {
    let shown = pathlib_str(path);
    let p = PathBuf::from(&shown);
    if outside_root(fd, &p) {
        return Err(PostError::bad(with_i(TEXT_LOCAL_ROOT, i)));
    }
    let meta = std::fs::metadata(&p).ok().filter(|m| m.is_file());
    match meta {
        None => Err(PostError::internal(format!("MiniMax H3 material source does not exist or is not a file: {shown}"))),
        Some(m) if m.len() == 0 => Err(PostError::bad(format!("MiniMax H3 material source is empty: {shown}"))),
        Some(_) => Ok(p),
    }
}

/// The bytes of condition `i`'s URI and where they came from (SGLang's dispatch order and errors).
fn localize(fd: &FrontDoor, i: usize, uri: &str) -> Result<(Vec<u8>, Source), PostError> {
    let special = ["data", "base64", "tar+offset", "tar+b64header"].into_iter().find(|s| uri.starts_with(&format!("{s}:")));
    let (scheme, split) = match special {
        Some(s) => (s.to_string(), None),
        None => {
            let sp = urlsplit(uri).map_err(PostError::bad)?;
            (sp.scheme.clone(), Some(sp))
        }
    };
    let read_local = |p: PathBuf| -> Result<(Vec<u8>, Source), PostError> {
        // an unreadable file fails inside Pillow's open, i.e. SGLang's "invalid"
        let b = std::fs::read(&p).map_err(|_| PostError::bad(TEXT_IMAGE_INVALID))?;
        Ok((b, Source::Local(p)))
    };
    match scheme.as_str() {
        "file" => {
            let sp = split.unwrap();
            if !sp.netloc.is_empty() && sp.netloc != "localhost" {
                return Err(PostError::bad(format!("file URI host must be local, got {}",
                                                  py_repr(&serde_json::Value::String(sp.netloc)))));
            }
            read_local(checked_local(fd, i, &http::unquote(&sp.path))?)
        }
        "" => {
            let p = expanduser(uri).map_err(PostError::internal)?;
            read_local(checked_local(fd, i, &p)?)
        }
        "s3" => Err(PostError::internal("MiniMax H3 s3:// material URIs require a configured artifact resolver")),
        "http" | "https" => {
            if !fd.remote_media {
                return Err(PostError::bad(with_i(TEXT_REMOTE_OFF, i)));
            }
            match http::urlopen(uri, fd.http_timeout) {
                Ok(b) if b.is_empty() => Err(PostError::bad(format!("HTTP material body is empty: {uri}"))),
                Ok(b) => Ok((b, Source::Fetched)),
                Err(http::FetchError::Value(m)) => Err(PostError::bad(m)),
                Err(http::FetchError::Server(m)) => Err(PostError::internal(m)),
            }
        }
        "data" | "base64" => base64_material(uri).map(|b| (b, Source::Fetched)).map_err(PostError::bad),
        "tar+offset" | "tar+b64header" => tar::read_tar_member(fd, i, uri).map(|b| (b, Source::Fetched)),
        s => Err(PostError::internal(format!("MiniMax H3 material localization does not support URI scheme {}",
                                             py_repr(&serde_json::Value::String(s.into()))))),
    }
}

/// Leading bytes of the image formats Pillow 11.3 opens besides JPEG / PNG / WEBP (their plugins'
/// `_accept`), for SGLang's "unsupported format" text. Best effort: Pillow may still fail to load such a
/// file (then SGLang says "invalid"), and formats without a signature (TGA, ...) are not recognized.
fn other_pillow_format(b: &[u8]) -> bool {
    let p = |s: &[u8]| b.starts_with(s);
    let be16 = |o: usize| b.get(o..o + 2).map(|x| u16::from_be_bytes([x[0], x[1]]));
    let le16 = |o: usize| b.get(o..o + 2).map(|x| u16::from_le_bytes([x[0], x[1]]));
    let be32 = |o: usize| b.get(o..o + 4).map(|x| u32::from_be_bytes([x[0], x[1], x[2], x[3]]));
    p(b"GIF87a") || p(b"GIF89a") || p(b"BM")
        || [&b"MM\x00\x2a"[..], b"II\x2a\x00", b"MM\x2a\x00", b"II\x00\x2a", b"MM\x00\x2b", b"II\x2b\x00"].iter().any(|s| p(s))
        || p(b"\x00\x00\x01\x00") || p(b"\x00\x00\x02\x00") || p(b"icns") || p(b"8BPS") || p(b"qoif") || p(b"DDS ")
        || (b.len() >= 2 && b[0] == b'P' && b"0123456fy".contains(&b[1]))
        || p(b"\xff\x4f\xff\x51") || p(b"\x00\x00\x00\x0cjP  \x0d\x0a\x87\x0a")
        || (b.get(4..8) == Some(b"ftyp") && b.get(8..12).is_some_and(|m| [&b"avif"[..], b"avis", b"mif1", b"msf1"].contains(&m)))
        || be16(0) == Some(474) || be32(0) == Some(0x59a6_6a95)
        || (b.len() >= 2 && b[0] == 10 && [0, 2, 3, 5].contains(&b[1]))
        || matches!(le16(4), Some(0xaf11 | 0xaf12))
        || p(b"/* XPM */") || p(b"%!PS") || be32(0) == Some(0xc6d3_d0c5) || p(b"SIMPLE") || p(b"DanM") || p(b"LinS")
        || p(b"BLP1") || p(b"BLP2") || p(b"FTEX")
}

/// `_validate_localized_media(path, "image")` on the bytes: Pillow open + exif_transpose (any failure:
/// "invalid"), then the format rule ("unsupported format").
fn validate_image(fd: &FrontDoor, i: usize, bytes: &[u8]) -> Result<si::ProbeFacts, PostError> {
    let libs = fd.libs.as_ref().ok_or_else(|| PostError::internal("IG_MXH3_PILLOW_LIBS is not set"))?;
    match si::probe(bytes, libs) {
        Ok(f) => Ok(f),
        Err(e) => match e.kind {
            ErrorKind::Invalid => Err(PostError::bad(TEXT_IMAGE_INVALID)),
            ErrorKind::Unsupported if e.reason == "MPO" || other_pillow_format(bytes) => Err(PostError::bad(TEXT_IMAGE_FORMAT)),
            ErrorKind::Unsupported => Err(PostError::bad(TEXT_IMAGE_INVALID)),
            ErrorKind::NotPorted => Err(PostError::bad(with_i(TEXT_NOT_PORTED, i).replace("{reason}", &e.reason))),
            ErrorKind::Library => Err(PostError::internal(format!("image libraries: {}", e.reason))),
        },
    }
}

// ---------------------------------------------------------------------------------------------
// Geometry (`resolved_plan._parse_aspect_ratio`, `minimax_h3_resolve_spatial_shape`).

/// `_parse_aspect_ratio` -> the components as Python floats.
fn parse_aspect_ratio(value: &str) -> Result<(f64, f64), String> {
    let r = py_repr(&serde_json::Value::String(value.into()));
    let parts: Vec<&str> = value.split(':').collect();
    if parts.len() != 2 {
        return Err(format!("target.aspect_ratio must be 'W:H' or 'auto', got {r}"));
    }
    let (w, h) = match (py_int_digits(parts[0]), py_int_digits(parts[1])) {
        (Some(w), Some(h)) => (w, h),
        _ => return Err(format!("target.aspect_ratio must be integer 'W:H', got {r}")),
    };
    if w.0 || h.0 || w.1 == "0" || h.1 == "0" {
        return Err(format!("target.aspect_ratio components must be positive, got {r}"));
    }
    Ok((w.1.parse::<f64>().unwrap(), h.1.parse::<f64>().unwrap()))
}

/// `minimax_h3_resolve_spatial_shape(width, height, base_short_edge)` -> (width, height).
fn resolve_spatial(base: i64, w: f64, h: f64) -> Result<(i64, i64), String> {
    let ratio = w / h;
    if !(crate::sgl_prep::MIN_ASPECT_RATIO..=crate::sgl_prep::MAX_ASPECT_RATIO).contains(&ratio) {
        return Err(format!("adapt_shape_v1 ratio must be within the inclusive range 1:4 to 4:1, got {}:{}",
                           fmt_g(w), fmt_g(h)));
    }
    let (mut nw, mut nh) = if ratio >= 1.0 { (base as f64 * ratio, base as f64) } else { (base as f64, base as f64 / ratio) };
    let area = nw * nh;
    if area > crate::sgl_prep::MAX_PIXELS as f64 {
        let s = (crate::sgl_prep::MAX_PIXELS as f64 / area).sqrt();
        nw *= s;
        nh *= s;
    }
    let m = crate::sgl_prep::CANVAS_MULTIPLE;
    let near = |v: f64| m.max((v / m as f64).round_ties_even() as i64 * m);
    Ok((near(nw), near(nh)))
}

/// The resolved shape on canvas (w, h): SGLang's temporal resolution with that canvas.
fn geometry_on(draft: &VideoDraft, w: i64, h: i64) -> Result<Geometry, PostError> {
    canvas_geometry(draft.short_edge, draft.duration_seconds, w, h).map_err(PostError::bad)
}

/// The fl2va shape on a resolved canvas `w` x `h` (the duration's frame / latent counts, the canvas's latent
/// grid). The server's ranks rebuild the admitted geometry from the job and the canvas rank 0 resolved.
pub fn canvas_geometry(short_edge: i64, duration_seconds: f64, w: i64, h: i64) -> Result<Geometry, String> {
    let g = crate::sgl_prep::resolve_t2va(short_edge, "1:1", duration_seconds)?;
    let v = crate::sgl_prep::VAE_SCALE;
    Ok(Geometry { width: w, height: h, latent_h: h / v, latent_w: w / v, ..g })
}

/// fl2va pre-queue: explicit ratio, materials in order, then `auto` from the key frames.
fn prequeue_fl2va(draft: &VideoDraft, fd: &FrontDoor) -> Result<(Geometry, &'static str, Vec<Material>), PostError> {
    let explicit = if draft.aspect_ratio == "auto" {
        None
    } else {
        let (w, h) = parse_aspect_ratio(&draft.aspect_ratio).map_err(PostError::bad)?;
        Some(resolve_spatial(draft.short_edge, w, h).map_err(PostError::bad)?)
    };
    let mut materials: Vec<Material> = Vec::with_capacity(draft.keyframes.len());
    for kf in &draft.keyframes {
        let i = kf.condition_index;
        let (bytes, source, facts) = match materials.iter().find(|m| m.keyframe.uri == kf.uri) {
            // SGLang caches a URI's localization and probe within the request
            Some(m) if m.source == Source::Fetched => (m.bytes.clone(), Source::Fetched, m.facts.clone()),
            Some(m) => {
                let (b, s) = localize(fd, i, &kf.uri)?;
                (b, s, m.facts.clone())
            }
            None => {
                let (b, s) = localize(fd, i, &kf.uri)?;
                let f = validate_image(fd, i, &b)?;
                (b, s, f)
            }
        };
        materials.push(Material { keyframe: kf.clone(), source, bytes, facts });
    }
    let (w, h, src) = match explicit {
        Some((w, h)) => (w, h, "explicit_target"),
        None => {
            let m = materials
                .iter()
                .min_by_key(|m| (m.keyframe.frame_index == -1, m.keyframe.frame_index, m.keyframe.condition_index))
                .ok_or_else(|| PostError::bad("fl2va requires one or two keyframe materials, got 0"))?;
            let (dw, dh) = (m.facts.display_width as f64, m.facts.display_height as f64);
            let (w, h) = resolve_spatial(draft.short_edge, dw, dh).map_err(PostError::bad)?;
            (w, h, if m.keyframe.frame_index == 0 { "first_keyframe" } else { "last_keyframe" })
        }
    };
    Ok((geometry_on(draft, w, h)?, src, materials))
}

/// POST /v1/videos: the job SGLang would queue, or SGLang's (then mxh3's) rejection. The server's POST
/// handler calls this; `tok` is the served tokenizer (`<model>/tokenizer`).
pub fn admit_video_post(body: &[u8], fd: &FrontDoor, tok: &inferground_hf_tokenizer::HfTokenizer)
                        -> Result<Admitted, PostError> {
    let draft = parse_video_draft(body).map_err(PostError::bad)?;
    if draft.task == Task::Ref2va {
        // G8a serves ref2va only on a server that loads Ref2VA (`FrontDoor::ref2va`); the text is G2's
        let tools = fd.ref2va.as_ref().ok_or_else(|| PostError::bad(TEXT_REF2VA_OFF))?;
        let workdir = request_workdir(&tools.workdir_root)?;
        let res = admit_ref2va(draft, fd, tools, &workdir, tok);
        if res.is_err() {
            let _ = std::fs::remove_dir_all(&workdir);
        }
        return res;
    }
    let pre = match draft.task {
        Task::Fl2va => Some(prequeue_fl2va(&draft, fd)?),
        _ => None,
    };
    let job = draft.clone().finish().map_err(PostError::bad)?;
    let (geometry, geometry_source, materials) = match pre {
        Some(p) => p,
        None => {
            let src = if draft.aspect_ratio == "auto" { "policy_default" } else { "explicit_target" };
            let g = crate::sgl_prep::resolve_t2va(job.req.short_edge, &job.req.aspect_ratio, job.req.duration_seconds)
                .map_err(PostError::bad)?;
            (g, src, Vec::new())
        }
    };
    if job.task == Task::Fl2va && ((geometry.width * geometry.height) as u64) < si::QWEN_MIN_PIXELS {
        return Err(PostError::bad(TEXT_TINY_CANVAS.replace("{w}", &geometry.width.to_string())
                                                  .replace("{h}", &geometry.height.to_string())));
    }
    shape_has_evidence_for(job.task, &geometry, materials.len()).map_err(PostError::bad)?;
    let prompt_ids = crate::sgl_prep::tokenize(tok, &job.req.prompt).map_err(PostError::bad)?;
    if prompt_ids.is_empty() || prompt_ids.len() > MAX_PROMPT_TOKENS {
        return Err(PostError::bad(TEXT_PROMPT_LEN.replace("{max}", &MAX_PROMPT_TOKENS.to_string())
                                                 .replace("{n}", &prompt_ids.len().to_string())));
    }
    let adm = Admitted { job, geometry, geometry_source, prompt_ids, materials, ref2va: None, ref2va_rows: None };
    if let Some((res, world)) = &fd.reservation {
        let d = crate::sgl_reserve::demand(adm.job.task, &adm.rows(), *world).map_err(PostError::bad)?;
        res.check(&d).map_err(PostError::bad)?;
    }
    Ok(adm)
}

/// A fresh request-owned directory under `root` (SGLang's `tempfile.mkdtemp(prefix="minimax_h3_material_")`).
fn request_workdir(root: &std::path::Path) -> Result<PathBuf, PostError> {
    use std::sync::atomic::{AtomicU64, Ordering};
    static N: AtomicU64 = AtomicU64::new(0);
    for _ in 0..16 {
        let k = N.fetch_add(1, Ordering::Relaxed);
        let p = root.join(format!("minimax_h3_material_{}_{k}", std::process::id()));
        match std::fs::create_dir(&p) {
            Ok(()) => return Ok(p),
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => continue,
            Err(e) => return Err(PostError::internal(format!("{}: {e}", p.display()))),
        }
    }
    Err(PostError::internal("no free material work directory"))
}

/// The ref2va part of [`admit_video_post`]: SGLang's pre-queue, the output expansion, then mxh3's limits.
fn admit_ref2va(draft: VideoDraft, fd: &FrontDoor, tools: &Ref2vaTools, workdir: &std::path::Path,
                tok: &inferground_hf_tokenizer::HfTokenizer) -> Result<Admitted, PostError> {
    let pre = ref2va::prequeue_ref2va(&draft, fd, tools, workdir)?;
    let mut d = draft;
    d.duration_seconds = pre.duration_seconds;
    d.frame_count = pre.frame_count;
    let job = d.finish().map_err(PostError::bad)?;
    let geometry = crate::sgl_prep::geometry_from_frames(pre.canvas.0, pre.canvas.1, pre.frame_count);
    // mxh3's limits: a pure audio reference needs a recorded resample kernel for its source rate
    for (c, p) in pre.conditions.iter().zip(&pre.probed) {
        if let (ref2va::Probed::Media { facts, .. }, "audio") = (p, c.ty.as_str()) {
            let sr = facts.audio_sample_rate.unwrap_or(0);
            if !(sr > 0 && sr <= u32::MAX as i64 && crate::sgl_resample::rate_supported(sr as u32)) {
                return Err(PostError::bad(with_i(TEXT_RESAMPLE_RATE, c.condition_index).replace("{sr}", &sr.to_string())));
            }
        }
    }
    let prompt_ids = crate::sgl_prep::tokenize(tok, &job.req.prompt).map_err(PostError::bad)?;
    if prompt_ids.is_empty() || prompt_ids.len() > MAX_PROMPT_TOKENS {
        return Err(PostError::bad(TEXT_PROMPT_LEN.replace("{max}", &MAX_PROMPT_TOKENS.to_string())
                                                 .replace("{n}", &prompt_ids.len().to_string())));
    }
    let text_len = |t: &str| crate::sgl_prep::tokenize(tok, t).map(|v| v.len());
    let rows = ref2va::rows_upper(&pre, prompt_ids.len(), &text_len).map_err(PostError::bad)?;
    // The rows are an upper bound (decoded frame counts are only known after decoding): a request SGLang accepts
    // must not be refused here on a bound, so only the encode workspace is checked at the door; the packed rows
    // are checked exactly by the worker after decoding (s4b_serve: "ref2va request of N text rows (seq S) exceeds
    // the server's capacity"; a documented difference).
    if let Some((res, world)) = &fd.reservation {
        let res = fd.reservation_ref2va.as_ref().unwrap_or(res);
        let dm = crate::sgl_reserve::demand(job.task, &rows, *world).map_err(PostError::bad)?;
        res.check(&crate::sgl_reserve::Demand { rows_per_rank: 0, ..dm }).map_err(PostError::bad)?;
    }
    // H0b's release ranges (refiner L, DiT used, vision conv S) join here once H0b has run
    let geometry_source = pre.geometry_source;
    Ok(Admitted { job, geometry, geometry_source, prompt_ids, materials: Vec::new(), ref2va: Some(pre),
                  ref2va_rows: Some(rows) })
}

// ---------------------------------------------------------------------------------------------
// Job time.

/// The job record's `error.message` for a request that fails in the worker:
/// `Model generation failed. Error from scheduler: Error executing {error_context}: {err}`, where
/// error_context is `request <id>` (`grouped request <id>` for a grouped dispatch).
pub fn job_failure_message(error_context: &str, err: &str) -> String {
    format!("Model generation failed. Error from scheduler: Error executing {error_context}: {err}")
}

/// What `minimax_h3_prepared_keyframes` reads when the job runs: local key frames are re-checked and re-read
/// (`_checked_material_file`; SGLang's texts for a vanished or emptied file), fetched ones are the bytes kept
/// from the POST (SGLang keeps the downloaded file). A local file whose new content no longer decodes fails
/// with [`TEXT_JOB_CHANGED`] (SGLang raises Pillow's own exception there). Err is the `err` of
/// [`job_failure_message`].
pub fn reload_keyframes(materials: &[Material], libs: &si::Libs) -> Result<Vec<Vec<u8>>, String> {
    let mut out = Vec::with_capacity(materials.len());
    for m in materials {
        match &m.source {
            Source::Fetched => out.push(m.bytes.clone()),
            Source::Local(p) => {
                let shown = p.display().to_string();
                let meta = std::fs::metadata(p).ok().filter(|x| x.is_file());
                match meta {
                    None => return Err(format!("MiniMax H3 material source does not exist or is not a file: {shown}")),
                    Some(x) if x.len() == 0 => return Err(format!("MiniMax H3 material source is empty: {shown}")),
                    Some(_) => {}
                }
                let b = std::fs::read(p).map_err(|_| with_i(TEXT_JOB_CHANGED, m.keyframe.condition_index))?;
                if b != m.bytes && si::load_display_rgb(&b, libs).is_err() {
                    return Err(with_i(TEXT_JOB_CHANGED, m.keyframe.condition_index));
                }
                out.push(b);
            }
        }
    }
    Ok(out)
}

/// R4 E2: an fl2va job's key-frame files (the bytes [`reload_keyframes`] returned) in one memfd that rank 0 holds
/// for the job. The control `run` line names it ([`KeyframeMemfd::value`]: `/proc/<pid>/fd/<fd>` and the file
/// sizes) and every rank reads the bytes from it ([`read_keyframe_memfd`]) instead of a hex copy inside the line
/// (about 0.1 s of hex encoding, JSON and socket writes per 4 MB key frame at the job's start, with the GPUs idle).
/// The same user's processes open it as the shared reference-video decode does (`sgl_video_share`).
pub struct KeyframeMemfd {
    fd: std::os::fd::OwnedFd,
    sizes: Vec<usize>,
}

impl KeyframeMemfd {
    pub fn new(files: &[Vec<u8>]) -> Result<KeyframeMemfd, String> {
        use std::io::Write;
        use std::os::fd::FromRawFd;
        // SAFETY: memfd_create with a NUL-terminated name; the result is checked.
        let raw = unsafe { libc::memfd_create(c"mxh3-fl2va-keyframes".as_ptr(), libc::MFD_CLOEXEC) };
        if raw < 0 {
            return Err(format!("memfd_create for the key frames: {}", std::io::Error::last_os_error()));
        }
        // SAFETY: `raw` is a fresh descriptor this function owns.
        let fd = unsafe { std::os::fd::OwnedFd::from_raw_fd(raw) };
        let mut f = std::fs::File::from(fd.try_clone().map_err(|e| format!("key frame memfd: {e}"))?);
        for b in files {
            f.write_all(b).map_err(|e| format!("key frame memfd write: {e}"))?;
        }
        Ok(KeyframeMemfd { fd, sizes: files.iter().map(|b| b.len()).collect() })
    }

    /// The run line's `keyframes_memfd` value.
    pub fn value(&self) -> serde_json::Value {
        use std::os::fd::AsRawFd;
        serde_json::json!({
            "path": format!("/proc/{}/fd/{}", std::process::id(), self.fd.as_raw_fd()),
            "sizes": self.sizes,
        })
    }
}

/// The key-frame files a run line's `keyframes_memfd` value names, in request order.
pub fn read_keyframe_memfd(v: &serde_json::Value) -> Result<Vec<Vec<u8>>, String> {
    let path = v["path"].as_str().ok_or("key frame memfd without a path")?;
    let sizes = v["sizes"].as_array().ok_or("key frame memfd without sizes")?.iter()
        .map(|s| s.as_u64().map(|x| x as usize).ok_or("bad key frame size"))
        .collect::<Result<Vec<usize>, _>>()?;
    let all = std::fs::read(path).map_err(|e| format!("key frame memfd {path}: {e}"))?;
    if sizes.is_empty() || all.len() != sizes.iter().sum::<usize>() {
        return Err(format!("key frame memfd {path}: {} bytes for sizes {sizes:?}", all.len()));
    }
    let mut out = Vec::with_capacity(sizes.len());
    let mut off = 0;
    for n in sizes {
        out.push(all[off..off + n].to_vec());
        off += n;
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn keyframe_memfd_round_trip() {
        let files = vec![b"\x89PNG first".to_vec(), vec![7u8; 100_000], b"third".to_vec()];
        let m = KeyframeMemfd::new(&files).unwrap();
        let v = m.value();
        assert!(v["path"].as_str().unwrap().starts_with(&format!("/proc/{}/fd/", std::process::id())));
        assert_eq!(read_keyframe_memfd(&v).unwrap(), files);
        // read twice (every rank opens its own description at offset 0)
        assert_eq!(read_keyframe_memfd(&v).unwrap(), files);
        // sizes that do not add up, and a closed memfd, are errors
        let mut bad = v.clone();
        bad["sizes"] = serde_json::json!([1, 2]);
        assert!(read_keyframe_memfd(&bad).unwrap_err().contains("bytes for sizes"));
        drop(m);
        assert!(read_keyframe_memfd(&v).is_err());
    }

    #[test]
    fn python_formatting() {
        for (x, s) in [(2100.0, "2100"), (500.0, "500"), (5.0, "5"), (1234567.0, "1.23457e+06"), (0.0001, "0.0001"),
                       (0.00001, "1e-05"), (999999.0, "999999"), (9999995.0, "1e+07"), (1.5, "1.5"), (1e20, "1e+20")] {
            assert_eq!(fmt_g(x), s, "{x}");
        }
        assert_eq!(pathlib_str("/a//b/./c/"), "/a/b/c");
        assert_eq!(pathlib_str("//a/b"), "//a/b");
        assert_eq!(pathlib_str("///a"), "/a");
        assert_eq!(pathlib_str("a/../b"), "a/../b");
        assert_eq!(pathlib_str(""), ".");
        assert_eq!(py_int_digits(" +0016 "), Some((false, "16".into())));
        assert_eq!(py_int_digits("1_6"), Some((false, "16".into())));
        assert_eq!(py_int_digits("1__6"), None);
        assert_eq!(py_int_digits("-3"), Some((true, "3".into())));
        assert_eq!(py_int_digits("x"), None);
    }

    #[test]
    fn aspect_and_spatial() {
        assert_eq!(parse_aspect_ratio("wide").unwrap_err(), "target.aspect_ratio must be 'W:H' or 'auto', got 'wide'");
        assert_eq!(parse_aspect_ratio("a:b").unwrap_err(), "target.aspect_ratio must be integer 'W:H', got 'a:b'");
        assert_eq!(parse_aspect_ratio("0:1").unwrap_err(), "target.aspect_ratio components must be positive, got '0:1'");
        assert_eq!(parse_aspect_ratio(" 16 : +9").unwrap(), (16.0, 9.0));
        assert_eq!(resolve_spatial(768, 5.0, 1.0).unwrap_err(),
                   "adapt_shape_v1 ratio must be within the inclusive range 1:4 to 4:1, got 5:1");
        assert_eq!(resolve_spatial(768, 2100.0, 500.0).unwrap_err(),
                   "adapt_shape_v1 ratio must be within the inclusive range 1:4 to 4:1, got 2100:500");
        // FACTS.md 1.6: 16:9 -> 1344x768, 7:4 -> 1344x768, 1080x1920 -> 768x1344, 800x1200 -> 768x1152, 1:1 -> 768x768
        assert_eq!(resolve_spatial(768, 16.0, 9.0).unwrap(), (1344, 768));
        assert_eq!(resolve_spatial(768, 7.0, 4.0).unwrap(), (1344, 768));
        assert_eq!(resolve_spatial(768, 1080.0, 1920.0).unwrap(), (768, 1344));
        assert_eq!(resolve_spatial(768, 800.0, 1200.0).unwrap(), (768, 1152));
        assert_eq!(resolve_spatial(768, 1000.0, 1000.0).unwrap(), (768, 768));
        assert_eq!(resolve_spatial(240, 1.0, 1.0).unwrap(), (256, 256));
        assert_eq!(resolve_spatial(224, 1.0, 1.0).unwrap(), (224, 224));
    }

    #[test]
    fn uri_parsing() {
        let s = urlsplit("FILE://localhost/a%20b.png?x#y").unwrap();
        assert_eq!((s.scheme.as_str(), s.netloc.as_str(), s.path.as_str()), ("file", "localhost", "/a%20b.png"));
        assert_eq!(urlsplit("/abs/x.png").unwrap().scheme, "");
        assert_eq!(urlsplit("C:/x.png").unwrap().scheme, "c");
        assert_eq!(urlsplit("http://[::1/x.png").err().unwrap(), "Invalid IPv6 URL");
        assert_eq!(urlsplit("http://[1.2.3.4]/x").err().unwrap(), "An IPv4 address cannot be in brackets");
        assert_eq!(urlsplit("http://[zz]/x").err().unwrap(), "'zz' does not appear to be an IPv4 or IPv6 address");
        assert!(urlsplit("http://[::1]:80/x").is_ok());
    }

    #[test]
    fn a2b_base64_strict_like_cpython() {
        // binascii.a2b_base64(strict_mode=True), CPython 3.12.3
        let ok: &[(&str, &[u8])] = &[("QUI=", b"AB"), ("QUJD====", b"ABC"), ("QUJD=", b"ABC"), ("QQ==", b"A"),
                                     ("QUJD", b"ABC"), ("", b""), ("QU-_", b"AO\xbf"), ("QU+/", b"AO\xbf"), ("QR==", b"A")];
        for (s, want) in ok {
            assert_eq!(b64decode_strict(s.as_bytes()).as_deref(), Some(*want), "{s:?}");
        }
        for s in ["QUI=====", "QUI==", "QUI=A", "QQ===", "QQ====", "QQ==A", "QQ=A", "QUJD==QQ", "QUJDQUI=====", "Q===",
                  "QUJDQ===", "QQ==QQ==", "=", "==", "QU", "QQ==\n", "=QUJ", "QU=J", "QUJD\n", "QUJDR"] {
            assert_eq!(b64decode_strict(s.as_bytes()), None, "{s:?}");
        }
    }

    #[test]
    fn base64_uris() {
        assert_eq!(base64_material("data:image/png;base64,QUJD").unwrap(), b"ABC");
        assert_eq!(base64_material("base64://image/png,QUI").unwrap(), b"AB");
        assert_eq!(base64_material("base64://QUI=").unwrap(), b"AB");
        assert_eq!(base64_material("data:image/png;base64,QU%4AD").unwrap(), b"ABC");
        assert_eq!(base64_material("data:image/png,abcd").unwrap_err(), "data URI must use ;base64 encoding");
        assert_eq!(base64_material("data:image/png").unwrap_err(), "data URI must contain a comma separator");
        assert_eq!(base64_material("data:image/png;base64,@@@@").unwrap_err(),
                   "material URI has an invalid base64 character '@'");
        assert_eq!(base64_material("data:image/png;base64,QU%-1D").unwrap_err(), "chr() arg not in range(0x110000)");
        assert_eq!(base64_material("data:image/png;base64,").unwrap_err(), "material URI base64 payload is empty");
        assert_eq!(base64_material("data:image/png;base64,QUJDR").unwrap_err(),
                   "material URI has an invalid base64 payload length");
        assert_eq!(base64_material("data:;base64,QU J\nD").unwrap(), b"ABC");
        assert_eq!(base64_material("data:;base64,QQ=%3DA").unwrap_err(), "material URI has data after base64 padding");
        assert_eq!(base64_material("DATA:x;base64,QUJD").unwrap_err(), "not a base64 material URI");
    }

    #[test]
    fn local_files_and_switches() {
        let dir = std::env::temp_dir().join(format!("mxh3-front-{}", std::process::id()));
        std::fs::create_dir_all(dir.join("in")).unwrap();
        std::fs::write(dir.join("in/a.bin"), b"x").unwrap();
        std::fs::write(dir.join("in/empty.bin"), b"").unwrap();
        std::fs::write(dir.join("out.bin"), b"x").unwrap();
        let fd = |root: Option<&std::path::Path>, remote: bool| FrontDoor {
            libs: None,
            remote_media: remote,
            local_media_root: root.map(|r| std::fs::canonicalize(r).unwrap()),
            http_timeout: Duration::from_secs(5),
            reservation: None,
            reservation_ref2va: None,
            ref2va: None,
        };
        let open = fd(None, true);
        let p = |n: &str| dir.join(n).display().to_string();
        assert!(localize(&open, 0, &p("in/a.bin")).is_ok());
        assert!(localize(&open, 0, &format!("file://{}", p("in/a.bin"))).is_ok());
        assert_eq!(localize(&open, 0, &p("nope")).unwrap_err().status, 500);
        assert_eq!(localize(&open, 0, &p("in")).unwrap_err().status, 500);
        assert_eq!(localize(&open, 0, &format!("{}//./empty.bin", p("in"))).unwrap_err(),
                   PostError::bad(format!("MiniMax H3 material source is empty: {}", p("in/empty.bin"))));
        assert_eq!(localize(&open, 1, "file://otherhost/x").unwrap_err(),
                   PostError::bad("file URI host must be local, got 'otherhost'"));
        assert_eq!(localize(&open, 0, "s3://b/x").unwrap_err().status, 500);
        assert_eq!(localize(&open, 0, "ftp://h/x").unwrap_err().status, 500);
        assert_eq!(localize(&open, 2, "tar+offset:///x.tar:e30").unwrap_err(),
                   PostError::bad("unsupported tar material header schema: None"));
        let jail = fd(Some(&dir.join("in")), false);
        assert!(localize(&jail, 0, &p("in/a.bin")).is_ok());
        assert_eq!(localize(&jail, 1, &p("out.bin")).unwrap_err(), PostError::bad(TEXT_LOCAL_ROOT.replace("{i}", "1")));
        assert_eq!(localize(&jail, 1, &p("in/../out.bin")).unwrap_err(), PostError::bad(TEXT_LOCAL_ROOT.replace("{i}", "1")));
        assert_eq!(localize(&jail, 0, &p("in/missing.bin")).unwrap_err().status, 500);
        assert_eq!(localize(&jail, 3, "http://127.0.0.1:9/x.png").unwrap_err(),
                   PostError::bad(TEXT_REMOTE_OFF.replace("{i}", "3")));
        assert_eq!(localize(&open, 0, "http://127.0.0.1:9/\u{e9}.png").unwrap_err(),
                   PostError::bad("'ascii' codec can't encode character '\\xe9' in position 5: ordinal not in range(128)"));
        assert!(FrontDoor::from_vars(|k| (k == ENV_REMOTE_MEDIA).then(|| "2".to_string())).is_err());
        let f = FrontDoor::from_vars(|k| match k {
            ENV_REMOTE_MEDIA => Some("0".into()),
            ENV_LOCAL_MEDIA_ROOT => Some(p("in")),
            _ => None,
        }).unwrap();
        assert!(!f.remote_media && f.local_media_root.is_some() && f.libs.is_none());
        std::fs::remove_dir_all(&dir).unwrap();
    }

    fn crc32(d: &[u8]) -> u32 {
        let mut c = 0xffff_ffffu32;
        for &b in d {
            c ^= b as u32;
            for _ in 0..8 {
                c = if c & 1 != 0 { 0xedb8_8320 ^ (c >> 1) } else { c >> 1 };
            }
        }
        !c
    }

    /// A w x h RGB PNG (zlib stored blocks).
    fn png(w: u32, h: u32) -> Vec<u8> {
        let mut raw = Vec::new();
        for y in 0..h {
            raw.push(0u8);
            for x in 0..w {
                raw.extend([(x * 7) as u8, (y * 5) as u8, ((x + y) * 3) as u8]);
            }
        }
        let mut z = vec![0x78u8, 0x01];
        let chunks: Vec<&[u8]> = raw.chunks(65535).collect();
        for (k, c) in chunks.iter().enumerate() {
            z.push((k + 1 == chunks.len()) as u8);
            z.extend((c.len() as u16).to_le_bytes());
            z.extend((!(c.len() as u16)).to_le_bytes());
            z.extend(*c);
        }
        let (mut a, mut b) = (1u32, 0u32);
        for &x in &raw {
            a = (a + x as u32) % 65521;
            b = (b + a) % 65521;
        }
        z.extend(((b << 16) | a).to_be_bytes());
        let mut out = b"\x89PNG\r\n\x1a\n".to_vec();
        let mut chunk = |t: &[u8], d: &[u8]| {
            out.extend((d.len() as u32).to_be_bytes());
            let mut td = t.to_vec();
            td.extend(d);
            out.extend(&td);
            out.extend(crc32(&td).to_be_bytes());
        };
        let mut ihdr = w.to_be_bytes().to_vec();
        ihdr.extend(h.to_be_bytes());
        ihdr.extend([8, 2, 0, 0, 0]);
        chunk(b"IHDR", &ihdr);
        chunk(b"IDAT", &z);
        chunk(b"IEND", b"");
        out
    }

    #[test]
    fn fl2va_prequeue_order_and_auto() {
        let dir = std::env::temp_dir().join(format!("mxh3-front-pq-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let put = |n: &str, b: &[u8]| {
            std::fs::write(dir.join(n), b).unwrap();
            dir.join(n).display().to_string()
        };
        let wide = put("wide.png", &png(64, 36));
        let tall = put("tall.png", &png(36, 64));
        let flat = put("flat.png", &png(84, 20));
        let text = put("text.txt", b"not an image at all");
        let gif = put("x.gif", b"GIF89a\x01\x00\x01\x00\x00\x00\x00;");
        let empty = put("empty.png", b"");
        let missing = dir.join("missing.png").display().to_string();
        let fd = FrontDoor { libs: Some(si::Libs::new("/nonexistent")), remote_media: true, local_media_root: None,
                             http_timeout: Duration::from_secs(5), reservation: None, reservation_ref2va: None,
                             ref2va: None };
        let run = |aspect: &str, kfs: &[(&str, i64)]| {
            let conds: Vec<serde_json::Value> = kfs.iter().map(|(u, fi)| serde_json::json!(
                {"type": "image", "uri": u, "role": "keyframe", "frame_index": fi})).collect();
            let b = serde_json::json!({"task": "fl2va", "prompt": "p", "conditions": conds,
                                       "target": {"short_edge": 768, "aspect_ratio": aspect, "duration_seconds": 5}});
            let d = parse_video_draft(&serde_json::to_vec(&b).unwrap()).unwrap();
            prequeue_fl2va(&d, &fd).map(|(g, src, m)| (g.width, g.height, src, m.len()))
        };
        assert_eq!(run("7:4", &[(&tall, 0)]).unwrap(), (1344, 768, "explicit_target", 1));
        assert_eq!(run("auto", &[(&wide, 0)]).unwrap(), (1344, 768, "first_keyframe", 1));
        assert_eq!(run("auto", &[(&tall, -1)]).unwrap(), (768, 1344, "last_keyframe", 1));
        assert_eq!(run("auto", &[(&tall, 0), (&wide, -1)]).unwrap(), (768, 1344, "first_keyframe", 2));
        assert_eq!(run("auto", &[(&wide, 0), (&wide, -1)]).unwrap().3, 2);
        // an explicit ratio is checked before any material; auto after all of them
        assert_eq!(run("wide", &[(&missing, 0)]).unwrap_err(),
                   PostError::bad("target.aspect_ratio must be 'W:H' or 'auto', got 'wide'"));
        assert_eq!(run("5:1", &[(&missing, 0)]).unwrap_err(),
                   PostError::bad("adapt_shape_v1 ratio must be within the inclusive range 1:4 to 4:1, got 5:1"));
        assert_eq!(run("auto", &[(&missing, 0)]).unwrap_err().status, 500);
        assert_eq!(run("auto", &[(&flat, 0)]).unwrap_err(),
                   PostError::bad("adapt_shape_v1 ratio must be within the inclusive range 1:4 to 4:1, got 84:20"));
        assert_eq!(run("auto", &[(&wide, 0), (&text, -1)]).unwrap_err(), PostError::bad(TEXT_IMAGE_INVALID));
        assert_eq!(run("16:9", &[(&gif, 0)]).unwrap_err(), PostError::bad(TEXT_IMAGE_FORMAT));
        assert_eq!(run("16:9", &[(&empty, 0)]).unwrap_err(),
                   PostError::bad(format!("MiniMax H3 material source is empty: {empty}")));
        // job time: a vanished local key frame fails the job with SGLang's text
        let b = serde_json::json!({"task": "fl2va", "prompt": "p",
            "conditions": [{"type": "image", "uri": wide, "role": "keyframe", "frame_index": 0}],
            "target": {"short_edge": 768, "aspect_ratio": "auto", "duration_seconds": 5}});
        let d = parse_video_draft(&serde_json::to_vec(&b).unwrap()).unwrap();
        let (_, _, mats) = prequeue_fl2va(&d, &fd).unwrap();
        let libs = si::Libs::new("/nonexistent");
        assert_eq!(reload_keyframes(&mats, &libs).unwrap()[0], mats[0].bytes);
        std::fs::write(&wide, b"garbage").unwrap();
        assert_eq!(reload_keyframes(&mats, &libs).unwrap_err(), TEXT_JOB_CHANGED.replace("{i}", "0"));
        std::fs::remove_file(&wide).unwrap();
        assert_eq!(reload_keyframes(&mats, &libs).unwrap_err(),
                   format!("MiniMax H3 material source does not exist or is not a file: {wide}"));
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn other_formats() {
        assert!(other_pillow_format(b"GIF89a\x01\x00"));
        assert!(other_pillow_format(b"BM\x00\x00"));
        assert!(other_pillow_format(b"II\x2a\x00...."));
        assert!(!other_pillow_format(b"abcdef 0123"));
        let e = PostError::internal("x");
        assert_eq!((e.body(), e.content_type()), (b"Internal Server Error".to_vec(), "text/plain; charset=utf-8"));
        assert_eq!(PostError::bad("m").body(), br#"{"detail":"m"}"#.to_vec());
        assert_eq!(job_failure_message("request abc", "boom"),
                   "Model generation failed. Error from scheduler: Error executing request abc: boom");
    }
}
