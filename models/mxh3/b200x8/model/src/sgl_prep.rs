//! R1 S4a: the host-side preparation of one MiniMax-H3 t2va request, bit for bit as SGLang 0.5.23
//! does it before denoise step 0 (Ulysses `world` ranks, one process per rank):
//!   geometry   resolved_plan.py `_resolve_shape` / `minimax_h3_resolve_spatial_shape` (Python float64)
//!   tokens     presentation.py `minimax_h3_text_only_ids`: tokenizer(prompt, add_special_tokens=False)
//!   packed     packed_sequence.py `minimax_h3_packed_sequence` (text | audio | video | pad, fp64 grid)
//!   local      denoise_loop.py `_build_local_embedding_layout` and the branch's block tags
//!   noise      sgl_noise.rs (torch CPU randn replica)
//!   sigmas     sgl_request.rs (`minimax_h3_time_shift_sigmas`)
//! The outputs carry the refpack index names (`lay.*`, `lat.initial.*`, `prep.*`) so the gate and the
//! loop can take them in place of the refpack entries.
//! Scope: t2va with an explicit `W:H` aspect ratio (no conditions, no keyframes, no `auto`).
//! English-only code.

use std::collections::BTreeMap;

pub const FPS: i64 = 24;
pub const BASE_SHORT_EDGE: i64 = 768;
pub const MAX_PIXELS: i64 = BASE_SHORT_EDGE * 1344;
pub const CANVAS_MULTIPLE: i64 = 32;
pub const MIN_ASPECT_RATIO: f64 = 1.0 / 4.0;
pub const MAX_ASPECT_RATIO: f64 = 4.0;
pub const MIN_DURATION_S: f64 = 4.0;
pub const MAX_DURATION_S: f64 = 15.0;
pub const VAE_SCALE: i64 = 16; // latent_h = height // 16
pub const AUDIO_CHANNELS: usize = 2;
pub const SEQ_ALIGN: usize = 64; // MINIMAX_H3_PACKED_SEQUENCE_ALIGNMENT
const INTERP: f64 = 32.0;
const FRAME_PER_TOKEN: [f64; 5] = [1.0, 4.0, 4.0, 4.0, 4.0];
const FRAME_RESCALE: f64 = 5.0 / 3.0;

/// Python `round()` on a float (ties to even), then `int()`.
fn py_round(x: f64) -> i64 {
    x.round_ties_even() as i64
}

/// The resolved request shape (`resolved_v2`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Geometry {
    pub width: i64,
    pub height: i64,
    pub frame_count: i64,
    pub duration_seconds: f64,
    pub video_latent_t: i64,
    pub audio_latent_t: i64,
    pub latent_h: i64,
    pub latent_w: i64,
}

fn align_frame_count(c: i64) -> i64 {
    if c <= 0 {
        return 1;
    }
    c + (5 - c).rem_euclid(17)
}

fn video_latent_t(frames: i64) -> i64 {
    if frames <= 5 { 2 } else { ((frames - 5).div_euclid(17)) * 5 + 2 }
}

fn nearest_multiple(v: f64, m: i64) -> i64 {
    m.max(py_round(v / m as f64) * m)
}

/// The resolved shape of a canvas and an aligned frame count (ref2va's audio-derived duration: `duration_seconds =
/// frame_count / fps`, the latents from the frame count and that duration).
pub fn geometry_from_frames(width: i64, height: i64, frame_count: i64) -> Geometry {
    let dur = frame_count as f64 / FPS as f64;
    Geometry {
        width,
        height,
        frame_count,
        duration_seconds: dur,
        video_latent_t: video_latent_t(frame_count),
        audio_latent_t: py_round(dur * 40.0),
        latent_h: height / VAE_SCALE,
        latent_w: width / VAE_SCALE,
    }
}

/// `target = {short_edge, aspect_ratio, duration_seconds}` -> the resolved shape.
pub fn resolve_t2va(short_edge: i64, aspect_ratio: &str, duration_seconds: f64) -> Result<Geometry, String> {
    if short_edge <= 0 {
        return Err(format!("target.short_edge must be a positive integer, got {short_edge}"));
    }
    if !duration_seconds.is_finite() || duration_seconds <= 0.0 {
        return Err("target.duration_seconds must be positive".into());
    }
    if !(MIN_DURATION_S..=MAX_DURATION_S).contains(&duration_seconds) {
        return Err(format!("target.duration_seconds must be in [{MIN_DURATION_S}, {MAX_DURATION_S}], got {duration_seconds}"));
    }
    let parts: Vec<&str> = aspect_ratio.split(':').collect();
    if parts.len() != 2 {
        return Err(format!("target.aspect_ratio must be 'W:H', got {aspect_ratio:?} (auto is out of scope)"));
    }
    let (aw, ah): (i64, i64) = match (parts[0].parse(), parts[1].parse()) {
        (Ok(w), Ok(h)) => (w, h),
        _ => return Err(format!("target.aspect_ratio must be integer 'W:H', got {aspect_ratio:?}")),
    };
    if aw <= 0 || ah <= 0 {
        return Err(format!("target.aspect_ratio components must be positive, got {aspect_ratio:?}"));
    }
    let frame_count = align_frame_count(py_round(duration_seconds * FPS as f64));
    let dur = frame_count as f64 / FPS as f64;
    let ratio = aw as f64 / ah as f64;
    if !(MIN_ASPECT_RATIO..=MAX_ASPECT_RATIO).contains(&ratio) {
        return Err(format!("aspect ratio must be within 1:4 to 4:1, got {aspect_ratio}"));
    }
    let (mut nw, mut nh) = if ratio >= 1.0 {
        (short_edge as f64 * ratio, short_edge as f64)
    } else {
        (short_edge as f64, short_edge as f64 / ratio)
    };
    let area = nw * nh;
    if area > MAX_PIXELS as f64 {
        let scale = (MAX_PIXELS as f64 / area).sqrt();
        nw *= scale;
        nh *= scale;
    }
    let (width, height) = (nearest_multiple(nw, CANVAS_MULTIPLE), nearest_multiple(nh, CANVAS_MULTIPLE));
    Ok(Geometry {
        width,
        height,
        frame_count,
        duration_seconds: dur,
        video_latent_t: video_latent_t(frame_count),
        audio_latent_t: py_round(dur * 40.0),
        latent_h: height / VAE_SCALE,
        latent_w: width / VAE_SCALE,
    })
}

/// R3 G1: every canvas (width, height) the server accepts, sorted: t2va's 6 aspect ratios x short_edge from
/// `short_edge_min` up. Above the area cap the canvas no longer depends on short_edge (both sides are scaled
/// to sqrt(MAX_PIXELS * r) x sqrt(MAX_PIXELS / r)); SHORT_EDGE_STABLE is where every ratio has reached that
/// (K0: SGLang's resolver, checked up to short_edge 20000, scripts/mxh3/r3/g1_k0_enumerate.py).
pub const SHORT_EDGE_STABLE: i64 = 1008;

pub fn accepted_canvases(ratios: &[&str], short_edge_min: i64) -> Result<Vec<(i64, i64)>, String> {
    let mut out = std::collections::BTreeSet::new();
    for ar in ratios {
        for se in short_edge_min..=SHORT_EDGE_STABLE {
            let g = resolve_t2va(se, ar, MIN_DURATION_S)?;
            out.insert((g.width, g.height));
        }
    }
    Ok(out.into_iter().collect())
}

/// The frame counts the accepted durations [4, 15] s resolve to (17n + 5: 107 ... 362).
pub fn accepted_frame_counts() -> Vec<i64> {
    let (lo, hi) = (py_round(MIN_DURATION_S * FPS as f64), py_round(MAX_DURATION_S * FPS as f64));
    let mut v: Vec<i64> = (lo..=hi).map(align_frame_count).collect();
    v.dedup();
    v
}

/// (video latent frames, audio latent length) of a frame count, as `resolve_t2va` derives them.
pub fn temporal_latents(frame_count: i64) -> (i64, i64) {
    (video_latent_t(frame_count), py_round(frame_count as f64 / FPS as f64 * 40.0))
}

/// The structural fields of the packed sequence (rank independent).
pub struct Packed {
    pub text_len: usize,
    pub audio_t: usize,
    /// fl2va key-frame cond rows (n_kf x frame rows) between text and audio; 0 for t2va; ref2va: key-frame rows
    /// plus the reference image / video rows (the img_pos rows that do not update)
    pub cond_rows: usize,
    /// ref2va: the reference audio rows (the leading audio_pos rows that do not update); 0 for t2va / fl2va
    pub audio_cond_rows: usize,
    pub nv: usize,
    pub na: usize,
    pub used: usize,
    pub seq: usize,
    pub img_pos: Vec<i64>,
    pub audio_pos: Vec<i64>,
    pub text_pos: Vec<i64>,
    /// -1 pad, 0 visual, 1 text, 2 audio (text rows carry 1; fl2va overrides them with the presentation's
    /// text_token_tags upstream: [`Packed::set_text_tags`])
    pub token_tags: Vec<i64>,
    pub cu: [i32; 3],
    /// img_position_ids as the model receives it: fp64 grid -> float32 (round to nearest even), [seq, 3]
    pub position_ids: Vec<f32>,
}

/// numpy.linspace(left, right, num, endpoint=False): y_i = i * ((right - left) / num) + left.
fn linspace_open(left: f64, right: f64, num: usize) -> Vec<f64> {
    let step = (right - left) / num as f64;
    (0..num).map(|i| i as f64 * step + left).collect()
}

fn axis_from_sqrt_area(dim: usize, patch: usize, sqrt_area: f64) -> Vec<f64> {
    let ratio = dim as f64 / sqrt_area;
    let left = (1.0 - ratio) * 1.0 / 2.0;
    let right = left + ratio * 1.0;
    linspace_open(left, right, dim / patch).into_iter().map(|v| v * INTERP).collect()
}

/// The packed sequence length of `used` live rows (aligned up to SEQ_ALIGN, as packed_sequence does).
pub fn packed_seq_len(used: usize) -> usize {
    used.div_ceil(SEQ_ALIGN) * SEQ_ALIGN
}

/// The fl2va key frames of one request: semantic indices (one of [0], [-1], [0, -1]) and the frame count.
#[derive(Clone, Copy, Debug)]
pub struct KeyframeCond<'a> {
    pub indices: &'a [i64],
    pub frame_count: usize,
}

pub const FL2VA_KEYFRAME_SIGNATURES: [&[i64]; 3] = [&[0], &[-1], &[0, -1]];

/// numpy's float64 `sum` (pairwise_sum: sequential below 8 elements, 8 accumulators up to 128, halves above).
pub fn np_pairwise_sum(a: &[f64]) -> f64 {
    let n = a.len();
    if n < 8 {
        let mut res = 0.0f64; // numpy starts at -0.0 then adds; identical for these finite sums
        for &v in a {
            res += v;
        }
        return res;
    }
    if n <= 128 {
        let mut r = [0f64; 8];
        r.copy_from_slice(&a[..8]);
        let mut i = 8;
        while i < n - n % 8 {
            for j in 0..8 {
                r[j] += a[i + j];
            }
            i += 8;
        }
        let mut res = ((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7]));
        while i < n {
            res += a[i];
            i += 1;
        }
        return res;
    }
    let mut n2 = n / 2;
    n2 -= n2 % 8;
    np_pairwise_sum(&a[..n2]) + np_pairwise_sum(&a[n2..])
}

/// `_temporal_position_span(latent_t)`: numpy pairwise sum of the fp64 spans.
pub fn temporal_position_span(latent_t: usize) -> f64 {
    let spans: Vec<f64> = (0..latent_t).map(|k| 1.0 * FRAME_RESCALE * FRAME_PER_TOKEN[k % 5]).collect();
    np_pairwise_sum(&spans)
}

pub fn packed_sequence(text_len: usize, latent_t: usize, latent_h: usize, latent_w: usize, audio_t: usize) -> Packed {
    packed_sequence_cond(text_len, latent_t, latent_h, latent_w, audio_t, None).expect("t2va layout has no failure")
}

/// `minimax_h3_packed_sequence` with `include_keyframe_cond = cond.is_some()` (fl2va) or without (t2va).
pub fn packed_sequence_cond(text_len: usize, latent_t: usize, latent_h: usize, latent_w: usize, audio_t: usize,
                            cond: Option<KeyframeCond>) -> Result<Packed, String> {
    let (ph, pw) = (latent_h / 2, latent_w / 2);
    let frame_rows = ph * pw;
    // _keyframe_cond_frame_indices + _resolve_keyframe_frame_indices
    let mut resolved: Vec<usize> = Vec::new();
    if let Some(c) = cond {
        if !FL2VA_KEYFRAME_SIGNATURES.contains(&c.indices) {
            return Err(format!("strict fl2va packed layout requires keyframe_frame_indices in ((0,), (-1,), (0, -1)), \
                                got {:?}", c.indices));
        }
        if c.frame_count == 0 {
            return Err("frame_count must be positive".into());
        }
        for (block, &semantic) in c.indices.iter().enumerate() {
            let r = if semantic == -1 { c.frame_count - 1 } else { semantic as usize };
            if r >= c.frame_count {
                return Err(format!("keyframe frame index {semantic} must be -1 or in [0, {})", c.frame_count));
            }
            if let Some(prev) = resolved.iter().position(|&x| x == r) {
                return Err(format!("keyframe frame index at block {block} resolves to {r}, already bound by block {prev}"));
            }
            resolved.push(r);
        }
    }
    let cond_rows = resolved.len() * frame_rows;
    let nv = latent_t * frame_rows;
    let na = audio_t * AUDIO_CHANNELS;
    let used = text_len + cond_rows + na + nv;
    let seq = packed_seq_len(used);
    let cond0 = text_len;
    let audio0 = cond0 + cond_rows;
    let video0 = audio0 + na;
    let img_pos: Vec<i64> = (cond0..cond0 + cond_rows).chain(video0..video0 + nv).map(|v| v as i64).collect();
    let audio_pos: Vec<i64> = (audio0..audio0 + na).map(|v| v as i64).collect();
    let text_pos: Vec<i64> = (0..text_len).map(|v| v as i64).collect();
    let mut g = vec![0f64; seq * 3];
    for i in 0..text_len {
        g[i * 3] = i as f64;
    }
    // _video_t_grid: origin + cat([0], cumsum(spans[:-1])) with a sequential fp64 cumsum
    let mut t_grid = Vec::with_capacity(latent_t);
    let mut acc = 0f64;
    for k in 0..latent_t {
        t_grid.push(text_len as f64 + acc);
        acc += FRAME_RESCALE * FRAME_PER_TOKEN[k % 5];
    }
    let sqrt_area = ((latent_h * latent_w) as f64).sqrt();
    let h_grid = axis_from_sqrt_area(latent_h, 2, sqrt_area);
    let w_grid = axis_from_sqrt_area(latent_w, 2, sqrt_area);
    for (t, &tv) in t_grid.iter().enumerate() {
        for (hi, &hv) in h_grid.iter().enumerate() {
            for (wi, &wv) in w_grid.iter().enumerate() {
                let r = video0 + t * frame_rows + hi * pw + wi;
                g[r * 3] = tv;
                g[r * 3 + 1] = hv;
                g[r * 3 + 2] = wv;
            }
        }
    }
    let frame_count = cond.map(|c| c.frame_count).unwrap_or(0);
    for (block, &pixel) in resolved.iter().enumerate() {
        let cond_t = if pixel == 0 {
            text_len as f64
        } else if pixel == frame_count - 1 {
            text_len as f64 + temporal_position_span(latent_t) - FRAME_RESCALE
        } else {
            return Err(format!("fl2va packed layout only supports first/last keyframe anchors, got resolved frame \
                                index {pixel}"));
        };
        for (hi, &hv) in h_grid.iter().enumerate() {
            for (wi, &wv) in w_grid.iter().enumerate() {
                let r = cond0 + block * frame_rows + hi * pw + wi;
                g[r * 3] = cond_t;
                g[r * 3 + 1] = hv;
                g[r * 3 + 2] = wv;
            }
        }
    }
    for c in 0..AUDIO_CHANNELS {
        for a in 0..audio_t {
            let r = audio0 + c * audio_t + a;
            g[r * 3] = text_len as f64 + a as f64;
            g[r * 3 + 2] = if c == 0 { w_grid[0] } else { w_grid[w_grid.len() - 1] };
        }
    }
    let mut token_tags = vec![-1i64; seq];
    token_tags[..text_len].fill(1);
    token_tags[audio0..audio0 + na].fill(2);
    token_tags[cond0..cond0 + cond_rows].fill(0);
    token_tags[video0..video0 + nv].fill(0);
    Ok(Packed {
        text_len,
        audio_t,
        cond_rows,
        audio_cond_rows: 0,
        nv,
        na,
        used,
        seq,
        img_pos,
        audio_pos,
        text_pos,
        token_tags,
        cu: [0, used as i32, seq as i32],
        position_ids: g.iter().map(|&v| v as f32).collect(),
    })
}

/// CPython 3.12 `sum()` of floats from the int start 0 (`builtin_sum_impl`): the first item is added exactly,
/// the rest with Neumaier compensation, and the compensation is added once at the end when it is non-zero and
/// finite. (Not a sequential sum: SGLang's `_video_t_span` comment says "sequential", the interpreter does this.)
pub fn py_float_sum(xs: impl IntoIterator<Item = f64>) -> f64 {
    let mut it = xs.into_iter();
    let Some(mut f) = it.next() else { return 0.0 };
    f += 0.0; // 0 + x
    let mut c = 0f64;
    for x in it {
        let t = f + x;
        if f.abs() >= x.abs() {
            c += (f - t) + x;
        } else {
            c += (x - t) + f;
        }
        f = t;
    }
    if c != 0.0 && c.is_finite() {
        f += c;
    }
    f
}

/// `_video_t_span(n)` (ref2va reference-video temporal span) under CPython 3.12's `sum`.
pub fn video_t_span(n: usize) -> f64 {
    py_float_sum((0..n).map(|k| FRAME_RESCALE * FRAME_PER_TOKEN[k % 5]))
}

/// `_video_t_grid(n, origin)`: origin + cat([0], cumsum(spans[:-1])), sequential fp64 cumsum.
fn video_t_grid(n: usize, origin: f64) -> Vec<f64> {
    let mut out = Vec::with_capacity(n);
    let mut acc = 0f64;
    for k in 0..n {
        out.push(origin + acc);
        acc += FRAME_RESCALE * FRAME_PER_TOKEN[k % 5];
    }
    out
}

/// One ref2va reference block, in request / plan order (`ref_blocks` of
/// `minimax_h3_packed_sequence_ref2va_blocks`; "video" and "video_audio" pack the same way).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RefBlock {
    Image { latent_h: usize, latent_w: usize },
    Audio { ref_audio_t: usize },
    Video { ref_audio_t: usize, latent_t: usize, latent_h: usize, latent_w: usize },
}

/// `minimax_h3_packed_sequence_ref2va_blocks` (SGLang 0.5.23 packed_sequence.py:294) with the default
/// `include_video_pos = False` (dense attention; `stream_layout` / `video_pos` only feed the sparse backends):
/// [text | key frames | refs in order (a video block: its audio rows, then its video rows) | target audio
/// (2 x audio_t, channel major) | target video | pad to 64].
pub fn packed_sequence_ref2va(text_len: usize, latent_t: usize, latent_h: usize, latent_w: usize, audio_t: usize,
                              refs: &[RefBlock], keyframes: Option<KeyframeCond>) -> Result<Packed, String> {
    packed_sequence_ref2va_grid(text_len, latent_t, latent_h, latent_w, audio_t, refs, keyframes).map(|(p, _)| p)
}

/// [`packed_sequence_ref2va`] plus the float64 img_position_ids grid ([seq, 3]) before the float32 cast.
pub fn packed_sequence_ref2va_grid(text_len: usize, latent_t: usize, latent_h: usize, latent_w: usize, audio_t: usize,
                                   refs: &[RefBlock], keyframes: Option<KeyframeCond>)
                                   -> Result<(Packed, Vec<f64>), String> {
    let ch = AUDIO_CHANNELS;
    let mut ref_visual_rows = 0usize;
    let mut ref_audio_rows = 0usize;
    for (i, b) in refs.iter().enumerate() {
        match *b {
            RefBlock::Image { latent_h: rh, latent_w: rw } => {
                if rh == 0 || rw == 0 {
                    return Err(format!("ref_blocks[{i}].latent_h / latent_w must be positive"));
                }
                ref_visual_rows += (rh / 2) * (rw / 2);
            }
            RefBlock::Audio { ref_audio_t } => ref_audio_rows += ref_audio_t * ch,
            RefBlock::Video { ref_audio_t, latent_t: vt, latent_h: vh, latent_w: vw } => {
                if vt == 0 || vh == 0 || vw == 0 {
                    return Err(format!("ref_blocks[{i}].latent_t / latent_h / latent_w must be positive"));
                }
                ref_audio_rows += ref_audio_t * ch;
                ref_visual_rows += vt * (vh / 2) * (vw / 2);
            }
        }
    }
    let (ph, pw) = (latent_h / 2, latent_w / 2);
    let frame_rows = ph * pw;
    // keyframes: any keyframe_frame_indices are validated against the fl2va signatures, then resolved
    let mut resolved: Vec<usize> = Vec::new();
    if let Some(c) = keyframes {
        if !FL2VA_KEYFRAME_SIGNATURES.contains(&c.indices) {
            return Err(format!("strict fl2va packed layout requires keyframe_frame_indices in ((0,), (-1,), (0, -1)), \
                                got {:?}", c.indices));
        }
        if c.frame_count == 0 {
            return Err("frame_count must be positive".into());
        }
        for (block, &semantic) in c.indices.iter().enumerate() {
            let r = if semantic == -1 { c.frame_count - 1 } else { semantic as usize };
            if r >= c.frame_count {
                return Err(format!("keyframe frame index {semantic} must be -1 or in [0, {})", c.frame_count));
            }
            if let Some(prev) = resolved.iter().position(|&x| x == r) {
                return Err(format!("keyframe frame index at block {block} resolves to {r}, already bound by block {prev}"));
            }
            resolved.push(r);
        }
    }
    let keyframe_rows = resolved.len() * frame_rows;
    let nv = latent_t * frame_rows;
    let na = audio_t * ch;
    let used = text_len + keyframe_rows + ref_visual_rows + ref_audio_rows + na + nv;
    let seq = packed_seq_len(used);
    let kf0 = text_len;
    let mut g = vec![0f64; seq * 3];
    for i in 0..text_len {
        g[i * 3] = i as f64;
    }
    let target_area = ((latent_h * latent_w) as f64).sqrt();
    let h_grid = axis_from_sqrt_area(latent_h, 2, target_area);
    let w_grid = axis_from_sqrt_area(latent_w, 2, target_area);
    let mut img_pos: Vec<i64> = (kf0..kf0 + keyframe_rows).map(|v| v as i64).collect();
    let mut audio_pos: Vec<i64> = Vec::with_capacity(ref_audio_rows + na);
    let set = |g: &mut Vec<f64>, r: usize, t: f64, h: f64, w: f64| {
        g[r * 3] = t;
        g[r * 3 + 1] = h;
        g[r * 3 + 2] = w;
    };
    // audio rows of length t at row0, channel major; time t_cursor + a, w pinned to the grid extremes
    let audio_rows = |g: &mut Vec<f64>, row0: usize, t: usize, origin: f64, w_lo: f64, w_hi: f64| {
        for c in 0..ch {
            for a in 0..t {
                let r = row0 + c * t + a;
                g[r * 3] = origin + a as f64;
                g[r * 3 + 1] = 0.0;
                g[r * 3 + 2] = if c == 0 { w_lo } else { w_hi };
            }
        }
    };
    let mut cursor = kf0 + keyframe_rows;
    let mut t_cursor = text_len as f64;
    for b in refs {
        match *b {
            RefBlock::Image { latent_h: rh, latent_w: rw } => {
                let area = ((rh * rw) as f64).sqrt();
                let (hg, wg) = (axis_from_sqrt_area(rh, 2, area), axis_from_sqrt_area(rw, 2, area));
                let rows = (rh / 2) * (rw / 2);
                for (hi, &hv) in hg.iter().enumerate() {
                    for (wi, &wv) in wg.iter().enumerate() {
                        set(&mut g, cursor + hi * wg.len() + wi, t_cursor, hv, wv);
                    }
                }
                img_pos.extend((cursor..cursor + rows).map(|v| v as i64));
                cursor += rows;
                t_cursor += 1.0;
            }
            RefBlock::Audio { ref_audio_t: rt } => {
                if rt > 0 {
                    audio_rows(&mut g, cursor, rt, t_cursor, w_grid[0], w_grid[w_grid.len() - 1]);
                }
                audio_pos.extend((cursor..cursor + rt * ch).map(|v| v as i64));
                cursor += rt * ch;
                t_cursor += rt as f64;
            }
            RefBlock::Video { ref_audio_t: rt, latent_t: vt, latent_h: vh, latent_w: vw } => {
                let area = ((vh * vw) as f64).sqrt();
                let (hg, wg) = (axis_from_sqrt_area(vh, 2, area), axis_from_sqrt_area(vw, 2, area));
                if rt > 0 {
                    audio_rows(&mut g, cursor, rt, t_cursor, wg[0], wg[wg.len() - 1]);
                }
                audio_pos.extend((cursor..cursor + rt * ch).map(|v| v as i64));
                cursor += rt * ch;
                let fr = (vh / 2) * (vw / 2);
                for (t, &tv) in video_t_grid(vt, t_cursor).iter().enumerate() {
                    for (hi, &hv) in hg.iter().enumerate() {
                        for (wi, &wv) in wg.iter().enumerate() {
                            set(&mut g, cursor + t * fr + hi * wg.len() + wi, tv, hv, wv);
                        }
                    }
                }
                img_pos.extend((cursor..cursor + vt * fr).map(|v| v as i64));
                cursor += vt * fr;
                t_cursor += (rt as f64).max(video_t_span(vt));
            }
        }
    }
    let audio0 = cursor;
    let video0 = audio0 + na;
    audio_rows(&mut g, audio0, audio_t, t_cursor, w_grid[0], w_grid[w_grid.len() - 1]);
    audio_pos.extend((audio0..audio0 + na).map(|v| v as i64));
    for (t, &tv) in video_t_grid(latent_t, t_cursor).iter().enumerate() {
        for (hi, &hv) in h_grid.iter().enumerate() {
            for (wi, &wv) in w_grid.iter().enumerate() {
                set(&mut g, video0 + t * frame_rows + hi * pw + wi, tv, hv, wv);
            }
        }
    }
    img_pos.extend((video0..video0 + nv).map(|v| v as i64));
    let frame_count = keyframes.map(|c| c.frame_count).unwrap_or(0);
    for (block, &pixel) in resolved.iter().enumerate() {
        let cond_t = if pixel == 0 {
            t_cursor
        } else if pixel == frame_count - 1 {
            t_cursor + temporal_position_span(latent_t) - FRAME_RESCALE
        } else {
            return Err(format!("hybrid ref2va layout only supports first/last keyframe anchors, got resolved frame \
                                index {pixel}"));
        };
        for (hi, &hv) in h_grid.iter().enumerate() {
            for (wi, &wv) in w_grid.iter().enumerate() {
                set(&mut g, kf0 + block * frame_rows + hi * pw + wi, cond_t, hv, wv);
            }
        }
    }
    let mut token_tags = vec![-1i64; seq];
    token_tags[..text_len].fill(1);
    for &p in &audio_pos {
        token_tags[p as usize] = 2;
    }
    for &p in &img_pos {
        token_tags[p as usize] = 0;
    }
    let position_ids = g.iter().map(|&v| v as f32).collect();
    Ok((Packed {
        text_len,
        audio_t,
        cond_rows: keyframe_rows + ref_visual_rows,
        audio_cond_rows: ref_audio_rows,
        nv,
        na,
        used,
        seq,
        img_pos,
        audio_pos,
        text_pos: (0..text_len).map(|v| v as i64).collect(),
        token_tags,
        cu: [0, used as i32, seq as i32],
        position_ids,
    }, g))
}

impl Packed {
    /// The fl2va text-segment override: token_tags[:text_len] = the presentation's text_token_tags
    /// (0 on the vision placeholder tokens, 1 on text).
    pub fn set_text_tags(&mut self, tags: &[i64]) -> Result<(), String> {
        if tags.len() != self.text_len {
            return Err(format!("text_token_tags has {} entries, text_len is {}", tags.len(), self.text_len));
        }
        self.token_tags[..self.text_len].copy_from_slice(tags);
        Ok(())
    }

    /// update_mask over img_pos: the cond rows stay, the target rows update.
    pub fn update_mask(&self) -> Vec<bool> {
        (0..self.img_pos.len()).map(|i| i >= self.cond_rows).collect()
    }

    /// audio_update_mask over audio_pos: the reference audio rows stay, the target rows update.
    pub fn audio_update_mask(&self) -> Vec<bool> {
        (0..self.audio_pos.len()).map(|i| i >= self.audio_cond_rows).collect()
    }
}

/// One rank's local embedding layout and block tags.
pub struct Local {
    pub rows: usize,
    pub row_start: usize,
    pub text_source: (usize, usize),
    pub img_global: Vec<i64>,
    pub img_row: Vec<i64>,
    pub audio_global: Vec<i64>,
    pub audio_row: Vec<i64>,
    /// token_tags[row_start .. row_start + rows].clamp(min=0)
    pub block_tags: Vec<i64>,
}

pub fn local_layout(p: &Packed, world: usize, rank: usize) -> Result<Local, String> {
    if p.seq % world != 0 {
        return Err(format!("packed seq_len {} not divisible by the sequence-parallel world size {world}", p.seq));
    }
    let rows = p.seq / world;
    let (lo, hi) = ((rank * rows) as i64, ((rank + 1) * rows) as i64);
    let local = |pos: &[i64]| -> Vec<i64> { pos.iter().copied().filter(|&v| v >= lo && v < hi).collect() };
    let img_global = local(&p.img_pos);
    let audio_global = local(&p.audio_pos);
    Ok(Local {
        rows,
        row_start: lo as usize,
        text_source: ((lo as usize).min(p.text_len), (hi as usize).min(p.text_len)),
        img_row: img_global.iter().map(|v| v - lo).collect(),
        audio_row: audio_global.iter().map(|v| v - lo).collect(),
        img_global,
        audio_global,
        block_tags: p.token_tags[lo as usize..hi as usize].iter().map(|&t| t.max(0)).collect(),
    })
}

/// Everything one rank needs from the request before the loop, keyed by the refpack index names.
pub struct Prepared {
    pub geometry: Geometry,
    pub token_ids: Vec<u32>,
    pub sigmas_video: Vec<f32>,
    pub sigmas_audio: Vec<f32>,
    pub entries: BTreeMap<String, Vec<u8>>,
}

fn le_i64(v: &[i64]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}

fn le_f32(v: &[f32]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}

/// The request fields that shape the computation (the rest of the HTTP body is transport).
#[derive(Debug, Clone)]
pub struct Request {
    pub prompt: String,
    pub short_edge: i64,
    pub aspect_ratio: String,
    pub duration_seconds: f64,
    pub steps: usize,
    pub flow_shift: f64,
    pub audio_flow_shift: f64,
    pub seed: u64,
}

/// Rank-local preparation, given the prompt's token ids (tokenization is the caller's, see `tokenize`).
pub fn prepare(req: &Request, token_ids: Vec<u32>, world: usize, rank: usize) -> Result<Prepared, String> {
    if token_ids.is_empty() {
        return Err("prompt tokenizes to zero tokens".into());
    }
    let geo = resolve_t2va(req.short_edge, &req.aspect_ratio, req.duration_seconds)?;
    let (lt, lh, lw, at) =
        (geo.video_latent_t as usize, geo.latent_h as usize, geo.latent_w as usize, geo.audio_latent_t as usize);
    let p = packed_sequence(token_ids.len(), lt, lh, lw, at);
    let l = local_layout(&p, world, rank)?;
    let (video, audio) = crate::sgl_noise::initial_rows(req.seed, lt, lh, lw, at);
    let mut e = BTreeMap::new();
    e.insert("lay.tags".into(), le_i64(&l.block_tags));
    e.insert("lay.img_pos".into(), le_i64(&p.img_pos));
    e.insert("lay.audio_pos".into(), le_i64(&p.audio_pos));
    e.insert("lay.text_pos".into(), le_i64(&p.text_pos));
    e.insert("lay.img_out_pos".into(), le_i64(&p.img_pos)); // img_pos[update_mask], every row a target
    e.insert("lay.img_global".into(), le_i64(&l.img_global));
    e.insert("lay.img_row".into(), le_i64(&l.img_row));
    e.insert("lay.audio_global".into(), le_i64(&l.audio_global));
    e.insert("lay.audio_row".into(), le_i64(&l.audio_row));
    e.insert("lay.cu".into(), p.cu.iter().flat_map(|x| x.to_le_bytes()).collect());
    e.insert("lay.positions".into(), le_i64(&(0..l.rows as i64).collect::<Vec<_>>()));
    e.insert("lat.initial.video".into(), le_f32(&video));
    e.insert("lat.initial.audio".into(), le_f32(&audio));
    e.insert("prep.img_position_ids".into(), le_f32(&p.position_ids));
    e.insert("prep.update_mask".into(), vec![1u8; p.nv]);
    let tl = token_ids.len() as i32;
    e.insert("prep.refiner_cu".into(), [0i32, tl, tl].iter().flat_map(|x| x.to_le_bytes()).collect());
    Ok(Prepared {
        geometry: geo,
        token_ids,
        sigmas_video: crate::sgl_request::time_shift_sigmas(req.steps, req.flow_shift),
        sigmas_audio: crate::sgl_request::time_shift_sigmas(req.steps, req.audio_flow_shift),
        entries: e,
    })
}

/// The checkpoint tokenizer as SGLang loads it (`AutoTokenizer.from_pretrained(<model>/tokenizer)`).
///
/// transformers adds every special token that `tokenizer_config.json` names (`additional_special_tokens`, then
/// none of the single-token fields here) but `tokenizer.json` does not carry, as a new special added token
/// (`AddedToken(content, special=True, normalized=False, lstrip=False, rstrip=False, single_word=False)`) with the
/// next free id, in list order. The MiniMax-H3 checkpoint names seven such tokens (`<d>`, `</d>`, `<|cutoff|>`,
/// `<|lyrics_start|>`, `<|lyrics_end|>`, `<|caption_start|>`, `<|caption_end|>`, ids 151669..151675); the README
/// prompts use `<d>...</d>` around spoken lines, and without them the shared loader (which reads `tokenizer.json`
/// only) spells them as plain text (G8a E1: case_F / case_B two tokens longer than SGLang). This adds them to the
/// json's `added_tokens` before the shared loader parses it, so `encode` splits on them exactly like transformers.
/// A missing `bos` / `eos` / `pad` / `unk` token is refused (transformers' order for those is not reproduced).
pub fn load_tokenizer(dir: &std::path::Path) -> Result<inferground_hf_tokenizer::HfTokenizer, String> {
    let read = |name: &str| std::fs::read_to_string(dir.join(name)).map_err(|e| format!("{}: {e}", dir.join(name).display()));
    let json = read("tokenizer.json")?;
    let config = read("tokenizer_config.json")?;
    let json = add_config_special_tokens(&json, &config)?;
    let tok = inferground_hf_tokenizer::HfTokenizer::from_json(&json, Some(&config)).map_err(|e| e.to_string())?;
    check_added_ids(&tok, &json)?;
    Ok(tok)
}

/// The `tokenizers` crate numbers added tokens after the model vocabulary in order rather than taking the json's
/// ids; transformers' ids are the json's. They agree only for a dense vocabulary with contiguous added ids (the
/// MiniMax-H3 checkpoint), so every added token's id is checked against the json.
fn check_added_ids(tok: &inferground_hf_tokenizer::HfTokenizer, json: &str) -> Result<(), String> {
    let tj: serde_json::Value = serde_json::from_str(json).map_err(|e| e.to_string())?;
    for a in tj["added_tokens"].as_array().ok_or("tokenizer.json: added_tokens is not an array")? {
        let (c, id) = (a["content"].as_str().unwrap_or(""), a["id"].as_u64());
        if tok.token_to_id(c).map(u64::from) != id {
            return Err(format!("tokenizer: added token {c:?} got id {:?}, tokenizer.json says {id:?}", tok.token_to_id(c)));
        }
    }
    Ok(())
}

/// `tokenizer.json` text with the config's missing special tokens appended to `added_tokens` (see `load_tokenizer`).
pub fn add_config_special_tokens(tokenizer_json: &str, tokenizer_config: &str) -> Result<String, String> {
    use serde_json::{json, Value};
    let mut tj: Value = serde_json::from_str(tokenizer_json).map_err(|e| format!("tokenizer.json: {e}"))?;
    let cfg: Value = serde_json::from_str(tokenizer_config).map_err(|e| format!("tokenizer_config.json: {e}"))?;
    let content = |v: &Value| -> Option<String> {
        match v {
            Value::String(s) => Some(s.clone()),
            Value::Object(o) => o.get("content").and_then(|c| c.as_str()).map(str::to_string),
            _ => None,
        }
    };
    let mut known: std::collections::HashSet<String> = tj["model"]["vocab"].as_object()
        .ok_or("tokenizer.json: model.vocab is not an object")?.keys().cloned().collect();
    let mut next: u64 = tj["model"]["vocab"].as_object().unwrap().values().filter_map(|v| v.as_u64()).max().map_or(0, |m| m + 1);
    let added = tj["added_tokens"].as_array_mut().ok_or("tokenizer.json: added_tokens is not an array")?;
    for a in added.iter() {
        known.insert(a["content"].as_str().ok_or("tokenizer.json: added token without content")?.to_string());
        next = next.max(a["id"].as_u64().ok_or("tokenizer.json: added token without id")? + 1);
    }
    for key in ["bos_token", "eos_token", "pad_token", "unk_token"] {
        if let Some(t) = cfg.get(key).and_then(|v| content(v)) {
            if !known.contains(&t) {
                return Err(format!("tokenizer_config.json: {key} {t:?} is not in tokenizer.json (unsupported)"));
            }
        }
    }
    if let Some(list) = cfg.get("additional_special_tokens").and_then(|v| v.as_array()) {
        for v in list {
            let t = content(v).ok_or("tokenizer_config.json: additional_special_tokens entry without content")?;
            if known.insert(t.clone()) {
                added.push(json!({"id": next, "content": t, "single_word": false, "lstrip": false, "rstrip": false,
                                  "normalized": false, "special": true}));
                next += 1;
            }
        }
    }
    serde_json::to_string(&tj).map_err(|e| e.to_string())
}

/// `minimax_h3_text_only_ids`: tokenizer(prompt, add_special_tokens=False)["input_ids"]; an empty
/// prompt is an error.
pub fn tokenize(tok: &inferground_hf_tokenizer::HfTokenizer, prompt: &str) -> Result<Vec<u32>, String> {
    if prompt.is_empty() {
        return Err("prompt must be non-empty".into());
    }
    tok.encode(prompt, false).map_err(|e| e.to_string())
}

#[cfg(test)]
mod tests {
    use super::*;

    const TOK_JSON: &str = r#"{"version":"1.0","truncation":null,"padding":null,
        "added_tokens":[{"id":6,"content":"<|im_end|>","single_word":false,"lstrip":false,"rstrip":false,"normalized":false,"special":true}],
        "normalizer":null,"pre_tokenizer":{"type":"Whitespace"},"post_processor":null,"decoder":null,
        "model":{"type":"WordLevel","vocab":{"a":0,"b":1,"<":2,"d":3,">":4,"[UNK]":5},"unk_token":"[UNK]"}}"#;

    /// SGLang's AutoTokenizer on the MiniMax-H3 checkpoint (transformers 5.19.0): the checkpoint config's special
    /// fields, tokenizer.json's added tokens, the ids it appended, and two prompts' ids (`testdata/h3_tokenizer_ref.json`).
    const H3_REF: &str = include_str!("testdata/h3_tokenizer_ref.json");

    #[test]
    fn checkpoint_config_appends_the_seven_tokens_at_151669() {
        let r: serde_json::Value = serde_json::from_str(H3_REF).unwrap();
        // tokenizer.json with the checkpoint's own added tokens and a dense vocabulary of its size (a word-level model
        // stands in for BPE)
        let n = r["vocab_max_id"].as_u64().unwrap();
        let vocab: serde_json::Map<String, serde_json::Value> = (0..=n).map(|i| (format!("t{i}"), i.into())).collect();
        let tj = serde_json::json!({"version": "1.0", "truncation": null, "padding": null,
            "added_tokens": r["added_tokens"], "normalizer": null, "pre_tokenizer": {"type": "Whitespace"},
            "post_processor": null, "decoder": null,
            "model": {"type": "WordLevel", "vocab": vocab, "unk_token": "t0"}});
        let cfg = r["config"].to_string();
        let json = add_config_special_tokens(&tj.to_string(), &cfg).unwrap();
        let tok = inferground_hf_tokenizer::HfTokenizer::from_json(&json, Some(&cfg)).unwrap();
        check_added_ids(&tok, &json).unwrap();
        let want = ["<d>", "</d>", "<|cutoff|>", "<|lyrics_start|>", "<|lyrics_end|>", "<|caption_start|>", "<|caption_end|>"];
        for (k, t) in want.iter().enumerate() {
            assert_eq!(tok.token_to_id(t), Some(151669 + k as u32), "{t}");
            assert_eq!(r["appended"][*t].as_u64(), Some(151669 + k as u64), "AutoTokenizer's id for {t}");
        }
        assert_eq!(r["appended"].as_object().unwrap().len(), want.len());
        assert_eq!(tok.vocab_size(), 151676);
    }

    /// The real checkpoint tokenizer against AutoTokenizer's ids. Runs where the checkpoint is
    /// (`IG_MXH3_TOKENIZER_DIR`, the checkpoint's `Ref2VA/tokenizer`; skipped when unset) and refuses a different
    /// checkpoint.
    #[test]
    fn checkpoint_tokenizer_matches_autotokenizer_on_dialogue_prompts() {
        let Ok(dir) = std::env::var("IG_MXH3_TOKENIZER_DIR") else {
            eprintln!("IG_MXH3_TOKENIZER_DIR unset: only the fixture test ran");
            return;
        };
        let dir = std::path::Path::new(&dir);
        if !dir.join("tokenizer.json").exists() {
            eprintln!("checkpoint tokenizer not at {}: only the fixture test ran", dir.display());
            return;
        }
        let r: serde_json::Value = serde_json::from_str(H3_REF).unwrap();
        for (f, k) in [("tokenizer.json", "tokenizer_json_sha256"), ("tokenizer_config.json", "tokenizer_config_sha256")] {
            let got = crate::sha256::sha256_hex(&std::fs::read(dir.join(f)).unwrap());
            assert_eq!(got, r["source"][k].as_str().unwrap(), "{f} is not the checkpoint the reference came from");
        }
        let tok = load_tokenizer(dir).unwrap();
        let shared = inferground_hf_tokenizer::HfTokenizer::from_dir(dir).unwrap();
        for c in r["cases"].as_array().unwrap() {
            let p = c["prompt"].as_str().unwrap();
            let want: Vec<u32> = c["ids"].as_array().unwrap().iter().map(|v| v.as_u64().unwrap() as u32).collect();
            assert_eq!(tokenize(&tok, p).unwrap(), want, "{p}");
            assert_ne!(tokenize(&shared, p).unwrap(), want, "the shared loader alone should differ on {p}");
        }
    }

    #[test]
    fn config_special_tokens_are_added_like_transformers() {
        // eos is in the json; <|im_end|> again, "a" (in the vocab) and a repeat are skipped; the rest get the next
        // free ids (one past the largest of vocab and added ids) in list order
        let cfg = r#"{"eos_token":"<|im_end|>","pad_token":null,
            "additional_special_tokens":["<|im_end|>","<d>","a",{"content":"</d>","special":true},"<d>","<|cutoff|>"]}"#;
        let j = add_config_special_tokens(TOK_JSON, cfg).unwrap();
        let tok = inferground_hf_tokenizer::HfTokenizer::from_json(&j, Some(cfg)).unwrap();
        assert_eq!(tok.token_to_id("<d>"), Some(7));
        assert_eq!(tok.token_to_id("</d>"), Some(8));
        assert_eq!(tok.token_to_id("<|cutoff|>"), Some(9));
        assert_eq!(tok.vocab_size(), 10);
        assert_eq!(tok.encode("a <d>b</d> a", false).unwrap(), vec![0, 7, 1, 8, 0]);
        check_added_ids(&tok, &j).unwrap();
        // a gap in the vocabulary: the crate's numbering departs from the json's, and the check refuses it
        let sparse = TOK_JSON.replace(r#""[UNK]":5"#, r#""[UNK]":60"#);
        let js = add_config_special_tokens(&sparse, cfg).unwrap();
        let ts = inferground_hf_tokenizer::HfTokenizer::from_json(&js, Some(cfg)).unwrap();
        assert!(check_added_ids(&ts, &js).is_err());
        // without the config tokens the shared loader spells <d> as plain text (the G8a E1 case_F difference)
        let plain = inferground_hf_tokenizer::HfTokenizer::from_json(TOK_JSON, Some(cfg)).unwrap();
        assert_ne!(plain.encode("a <d>b</d> a", false).unwrap(), vec![0, 7, 1, 8, 0]);
        // nothing to add: the json is unchanged in meaning
        let j0 = add_config_special_tokens(TOK_JSON, r#"{"eos_token":"<|im_end|>"}"#).unwrap();
        let t0 = inferground_hf_tokenizer::HfTokenizer::from_json(&j0, None).unwrap();
        assert_eq!(t0.vocab_size(), 7);
        // a single-token field missing from the json is refused
        assert!(add_config_special_tokens(TOK_JSON, r#"{"eos_token":"<eos>"}"#).unwrap_err().contains("unsupported"));
    }

    #[test]
    fn fl2va_cond_layout_h0a_request_2() {
        // H0a request 2 (SGLang dump): 768x1344, key frames [0, -1], 124 frames, text 2,040 -> seq 41,792.
        let mut p = packed_sequence_cond(2040, 37, 84, 48, 207, Some(KeyframeCond { indices: &[0, -1], frame_count: 124 }))
            .unwrap();
        assert_eq!((p.seq, p.used, p.cond_rows), (41792, 41766, 2 * 1008));
        assert_eq!((p.img_pos[0], p.audio_pos[0]), (2040, 4056));
        assert_eq!(p.img_pos.len(), 2016 + 37 * 1008);
        assert_eq!(p.update_mask().iter().filter(|&&m| !m).count(), 2016);
        // first-frame cond rows sit at t = text_len; the last-frame block at text_len + pairwise span - 5/3
        assert_eq!(p.position_ids[2040 * 3], 2040.0);
        let last_t = (2040.0 + temporal_position_span(37) - 5.0 / 3.0) as f32;
        assert_eq!(p.position_ids[(2040 + 1008) * 3], last_t);
        assert!(p.set_text_tags(&vec![0; 2039]).is_err());
        p.set_text_tags(&vec![0; 2040]).unwrap();
        assert_eq!(p.token_tags[..2041].iter().filter(|&&t| t == 0).count(), 2041);
    }

    #[test]
    fn pairwise_span_departs_from_sequential_at_16() {
        let seq = |n: usize| (0..n).fold(0f64, |a, k| a + FRAME_RESCALE * FRAME_PER_TOKEN[k % 5]);
        assert!((1..16).all(|n| temporal_position_span(n) == seq(n)));
        assert_ne!(temporal_position_span(16), seq(16));
    }

    #[test]
    fn fl2va_signatures_and_anchors_are_checked() {
        let kc = |k: &'static [i64], f| Some(KeyframeCond { indices: k, frame_count: f });
        assert!(packed_sequence_cond(9, 37, 48, 84, 207, kc(&[-1, 0], 124)).is_err());
        assert!(packed_sequence_cond(9, 37, 48, 84, 207, kc(&[0, -1], 1)).err().unwrap().contains("already bound"));
        assert!(packed_sequence_cond(9, 37, 48, 84, 207, kc(&[0], 0)).is_err());
        assert!(packed_sequence_cond(9, 1, 48, 84, 2, kc(&[-1], 1)).is_ok());
        assert_eq!(packed_sequence(9, 37, 48, 84, 207).cond_rows, 0);
    }

    #[test]
    fn standard_geometry() {
        let g = resolve_t2va(768, "16:9", 5.0).unwrap();
        assert_eq!((g.width, g.height, g.frame_count), (1344, 768, 124));
        assert_eq!((g.video_latent_t, g.audio_latent_t, g.latent_h, g.latent_w), (37, 207, 48, 84));
        assert_eq!(g.duration_seconds, 124.0 / 24.0);
        assert!(resolve_t2va(768, "auto", 5.0).is_err());
        assert!(resolve_t2va(768, "16:9", 3.0).is_err());
    }

    #[test]
    fn standard_packed_layout() {
        let p = packed_sequence(2, 37, 48, 84, 207);
        assert_eq!((p.nv, p.na, p.used, p.seq), (37296, 414, 37712, 37760));
        assert_eq!(p.cu, [0, 37712, 37760]);
        assert_eq!((p.img_pos[0], p.audio_pos[0], *p.audio_pos.last().unwrap()), (416, 2, 415));
        let count = |t: i64| p.token_tags.iter().filter(|&&v| v == t).count();
        assert_eq!((count(-1), count(0), count(1), count(2)), (48, 37296, 2, 414));
        // values quoted from the SGLang run on CPU (survey item 4): video t of frame 1, h/w extremes
        let row = |r: usize| (p.position_ids[r * 3], p.position_ids[r * 3 + 1], p.position_ids[r * 3 + 2]);
        assert_eq!(row(416 + 1008).0, 3.666666666666667f64 as f32);
        assert_eq!(row(416), (2.0, 3.9051368637047297f64 as f32, -5.166010488516722f64 as f32));
        assert_eq!(row(2 + 207).2, 36.15810522715877f64 as f32);
        let l7 = local_layout(&p, 8, 7).unwrap();
        assert_eq!((l7.img_global.len(), l7.img_global[0], l7.img_row[0], l7.audio_global.len()), (4672, 33040, 0, 0));
        assert_eq!(l7.text_source, (2, 2));
        let l0 = local_layout(&p, 8, 0).unwrap();
        assert_eq!((l0.img_global.len(), l0.audio_global.len(), &l0.block_tags[..3]), (4304, 414, &[1i64, 1, 2][..]));
    }

    /// R3 varlen CPU experiment: mxh3's packed layout equals SGLang's for every prompt length 1..512, byte for
    /// byte (position ids as float32, tags, positions, cu_seqlens), and every rank's local layout builds.
    /// Needs the dump of scripts/mxh3/r3/sgl_packed_dump.py in IG_MXH3_PACK_DUMP; skipped without it.
    #[test]
    fn varlen_packed_layout_matches_sglang_dump() {
        let Ok(dir) = std::env::var("IG_MXH3_PACK_DUMP") else { return };
        let rd = |b: &[u8], o: &mut usize| {
            let v = i64::from_le_bytes(b[*o..*o + 8].try_into().unwrap());
            *o += 8;
            v
        };
        let mut rows_seen = std::collections::BTreeSet::new();
        for t in 1..=512usize {
            let b = std::fs::read(format!("{dir}/t{t}.bin")).unwrap();
            let mut o = 0;
            let (seq, used, seq2) = (rd(&b, &mut o) as usize, rd(&b, &mut o), rd(&b, &mut o));
            let p = packed_sequence(t, 37, 48, 84, 207);
            assert_eq!((p.seq, p.cu[1] as i64, p.cu[2] as i64), (seq, used, seq2), "t {t}");
            let g: Vec<u8> = p.position_ids.iter().flat_map(|x| x.to_le_bytes()).collect();
            assert_eq!(&b[o..o + seq * 12], &g[..], "t {t} position ids");
            o += seq * 12;
            let tags: Vec<u8> = p.token_tags.iter().flat_map(|x| x.to_le_bytes()).collect();
            assert_eq!(&b[o..o + seq * 8], &tags[..], "t {t} tags");
            o += seq * 8;
            for (k, v) in [("img", &p.img_pos), ("audio", &p.audio_pos), ("text", &p.text_pos)] {
                let n = rd(&b, &mut o) as usize;
                let want: Vec<u8> = v.iter().flat_map(|x| x.to_le_bytes()).collect();
                assert_eq!(&b[o..o + n * 8], &want[..], "t {t} {k}");
                o += n * 8;
            }
            assert_eq!(o, b.len());
            for r in 0..8 {
                local_layout(&p, 8, r).unwrap();
            }
            rows_seen.insert(seq / 8);
        }
        println!("PACK_DUMP 512 lengths identical; rows per rank {rows_seen:?}");
    }
}
