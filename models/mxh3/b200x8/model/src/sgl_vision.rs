//! R3 G2a A1: the MiniMax-H3 fl2va vision tower (Qwen3-VL vision transformer, TP 8), op for op as SGLang 0.5.23
//! runs it on each rank (multimodal_gen/runtime/models/encoders/qwen3vl_vision.py):
//!   x  = conv3d(pixel_values.view(S, 3, 2, 16, 16)) + bias      cuDNN (SGLang's engine), then add_ (bf16)
//!   pe = sum_c pos_embed[idx_c] * w_c   (fp32, on the host)     bilinear interpolation of the 48x48 table
//!   x  = x + pe.to(bf16)
//!   cos, sin = rotary[(row, col)]       device table (N5), rows gathered on the host
//!   27 blocks:
//!     h = norm1(x)                       nn.LayerNorm(1152, 1e-6) (N1)
//!     qkv = h @ Wqkv_r^T + b             column parallel, 432 = q 144 | k 144 | v 144 per rank (cuBLASLt bias)
//!     q, k = rotary(q), rotary(k)        fp32 inside, one final bf16 rounding (N4), contiguous [S, 2, 72]
//!     a = sdpa(q, k, v)                  cuDNN, non-causal, scale 72^-0.5: one (B, L) call when the cu_seqlens
//!                                        segments are equal, else one B = 1 call per segment (sdpa.py:186-216)
//!     o = a @ Wproj_r^T (+ b on rank 0)  row parallel, then the NCCL all-reduce (bf16 sum)
//!     x = x + o
//!     h = norm2(x); m = fc2(gelu_tanh(fc1(h)))   fc1 column parallel 538, fc2 row parallel + all-reduce
//!     x = x + m
//!     after blocks 8, 16, 24: deepstack merger (postshuffle norm on [M, 4608], fc1 576 / GELU erf / fc2 + AR)
//!   pooler = merger(x)                   norm on [S, 1152] then view [M, 4608], fc1 / GELU erf / fc2 + AR
//! Host parts (positions, interpolation, cu_seqlens, rotary rows) are plain functions, tested on the CPU.
//! English-only code.

pub const DEPTH: usize = 27;
pub const HIDDEN: usize = 1152;
pub const HEADS: usize = 16;
pub const HEAD_DIM: usize = 72;
pub const FFN: usize = 4304;
pub const PATCH_IN: usize = 1536; // 3 * 2 * 16 * 16
pub const MERGE: usize = 2;
pub const MERGED: usize = HIDDEN * MERGE * MERGE; // 4608
pub const OUT: usize = 5120;
pub const GRID_SIDE: usize = 48; // sqrt(num_position_embeddings 2304)
pub const DEEPSTACK: [usize; 3] = [8, 16, 24];
pub const ROPE_DIM: usize = HEAD_DIM / 2; // 36 (Qwen3VLVisionRotaryEmbedding(head_dim // 2))
pub const ROPE_BASE: f32 = 10000.0;
pub const EPS: f32 = 1e-6;
pub const TP: usize = 8;
pub const HEADS_LOCAL: usize = HEADS / TP; // 2
pub const ATT_LOCAL: usize = HEADS_LOCAL * HEAD_DIM; // 144
pub const QKV_LOCAL: usize = 3 * ATT_LOCAL; // 432
pub const FFN_LOCAL: usize = FFN / TP; // 538
pub const MERGED_LOCAL: usize = MERGED / TP; // 576
/// The most patches one fl2va key frame has over the accepted canvases (1,044 tokens x 4), and the most
/// patches of one fl2va visual() call (two key frames of one canvas).
pub const FL2VA_MAX_KF_PATCHES: usize = 4176;
pub const FL2VA_MAX_PATCHES: usize = 2 * FL2VA_MAX_KF_PATCHES;
/// The patch-embed conv workspace the resident server gives the vision tower (s4b_serve). Every ledger plan for
/// up to FL2VA_MAX_PATCHES patches needs less (FAKE-SKIP-CHECKS A28; h3-cudnn-conv.cpp refuses a larger plan).
pub const VISION_CONV_WS_BYTES: usize = 512 << 20;
/// R3 G8a: the most patches of one ref2va visual() call (SEGMENTS-LEDGER cs S_max; the front door refuses more).
pub const REF2VA_MAX_PATCHES: usize = 590_080;
/// The patch-embed conv workspace of a ref2va tower. H0b-1a measured the cs plans' workspace (peak minus output)
/// over every S of 4..=590,080: at most 4,306,501,632 B (S = 528,384), 77,857,280 B at S = 8,352 (the G2 table
/// says 77,856,784). 4,160 MiB = 4,362,076,160 B covers it; h3-cudnn-conv.cpp refuses a plan that needs more.
pub const REF2VA_CONV_WS_BYTES: usize = 4160 << 20;
/// G8b N2: the one SDPA workspace a tower holds (every graph runs on it; h3-sgl-sdpa.cpp refuses a plan needing
/// more). The fl2va ledger's largest is about 10.06 MB; the ref2va ledger records no sizes yet: C1's query
/// segment reads every recorded (B, L)'s and checks them against this bound.
pub const VISION_SDPA_WS_BYTES: usize = 32 << 20;

/// Why a visual() call of `sn` patches with `px_len` pixel values cannot run on a tower of capacity `cap`, if
/// it cannot. `Vision::run` checks this before any kernel: every per-call buffer is sized by `cap`, so it also
/// stands for the kernels' own "buffers too small" checks, which the fake device skips (FAKE-SKIP-CHECKS B02).
pub fn run_input_error(sn: usize, cap: usize, px_len: usize) -> Option<String> {
    if sn == 0 || sn > cap || px_len != sn * PATCH_IN {
        return Some(format!("vision: {sn} patches ({px_len} pixel values), capacity {cap}"));
    }
    None
}

const VISION_PLANS: &str = include_str!("sgl_vision_plans.txt");

/// G2b: the vision vendor plans with evidence (`sgl_vision_plans.txt`, from SGLang's own cuDNN logs via
/// `scripts/mxh3/r3/g2_vision_plans.py`): patch-embed conv3d plan per patch count S (engine, knobs; mxh3
/// replays it) and the SDPA shapes (B, L) whose plan is recorded (mxh3 builds the same graph; the A1 gate
/// compares the plan name). Parsed once per process.
pub struct VisionPlans {
    pub conv: std::collections::BTreeMap<usize, (i64, String, u64)>,
    pub sdpa: std::collections::BTreeMap<(usize, usize), (String, u64)>,
}

pub fn vision_plans() -> Result<&'static VisionPlans, String> {
    static P: std::sync::OnceLock<Result<VisionPlans, String>> = std::sync::OnceLock::new();
    P.get_or_init(|| {
        let mut p = VisionPlans { conv: Default::default(), sdpa: Default::default() };
        for l in VISION_PLANS.lines().filter(|l| !l.starts_with('#') && !l.is_empty()) {
            let f: Vec<&str> = l.split(' ').collect();
            let num = |s: &str| s.parse::<u64>().map_err(|e| format!("vision plans: {l:?}: {e}"));
            match f.as_slice() {
                ["conv", s, e, k, w] => {
                    p.conv.insert(num(s)? as usize, (num(e)? as i64, k.to_string(), num(w)?));
                }
                ["sdpa", bl, n, w] => {
                    let (b, ll) = bl.split_once('x').ok_or(format!("vision plans: {l:?}"))?;
                    p.sdpa.insert((num(b)? as usize, num(ll)? as usize), (n.to_string(), num(w)?));
                }
                _ => return Err(format!("vision plans: bad line {l:?}")),
            }
        }
        Ok(p)
    }).as_ref().map_err(|e| e.clone())
}

/// Why a visual() call of `b` key frames of `l` patches each has no recorded vendor plan, if it has none.
pub fn vision_plan_missing(b: usize, l: usize) -> Result<Option<String>, String> {
    let p = vision_plans()?;
    if !p.conv.contains_key(&(b * l)) {
        return Ok(Some(format!("vision patch-embed conv for {} patches has no recorded cuDNN plan", b * l)));
    }
    if !p.sdpa.contains_key(&(b, l)) {
        return Ok(Some(format!("vision attention for {b} x {l} patches has no recorded cuDNN plan")));
    }
    Ok(None)
}

const REF2VA_PLANS: &str = include_str!("sgl_vision_plans_ref2va.txt");

/// R3 G8a: the ref2va vision plans (`sgl_vision_plans_ref2va.txt`, `scripts/mxh3/r3/g8a_vision_plans.py`): the
/// patch-embed conv3d plan per S segment (SEGMENTS-LEDGER cs; mxh3 replays it) and the cuDNN SDPA plan name for
/// every (B, L) a ref2va visual() call can make (H0b-1a class vs, exhaustive; mxh3 builds the same graph and
/// the cuDNN heuristic picks the plan; the A1 gate compares the name). Parsed once per process.
pub struct Ref2vaPlans {
    /// (lo, hi, engine, knobs): S in [lo, hi]
    pub conv: Vec<(usize, usize, i64, String)>,
    pub sdpa: std::collections::BTreeMap<(usize, usize), &'static str>,
}

pub fn ref2va_plans() -> Result<&'static Ref2vaPlans, String> {
    static P: std::sync::OnceLock<Result<Ref2vaPlans, String>> = std::sync::OnceLock::new();
    P.get_or_init(|| {
        let mut p = Ref2vaPlans { conv: Vec::new(), sdpa: Default::default() };
        let mut names: Vec<&'static str> = Vec::new();
        for l in REF2VA_PLANS.lines().filter(|l| !l.starts_with('#') && !l.is_empty()) {
            let f: Vec<&'static str> = l.split(' ').collect();
            let num = |s: &str| s.parse::<usize>().map_err(|e| format!("ref2va vision plans: {l:?}: {e}"));
            match f.as_slice() {
                ["cs", lo, hi, e, k] => p.conv.push((num(lo)?, num(hi)?, num(e)? as i64, k.to_string())),
                ["plan", i, n] if num(i)? == names.len() => names.push(n),
                ["vs", b, ll, i] => {
                    let n = *names.get(num(i)?).ok_or(format!("ref2va vision plans: {l:?}: no plan {i}"))?;
                    p.sdpa.insert((num(b)?, num(ll)?), n);
                }
                _ => return Err(format!("ref2va vision plans: bad line {l:?}")),
            }
        }
        Ok(p)
    }).as_ref().map_err(|e| e.clone())
}

/// The ledger's patch-embed conv plan (engine, knobs) for a ref2va visual() call of `s` patches.
pub fn ref2va_conv_plan(s: usize) -> Result<Option<(i64, &'static str)>, String> {
    let p = ref2va_plans()?;
    Ok((s % 4 == 0).then(|| p.conv.iter().find(|c| c.0 <= s && s <= c.1)).flatten().map(|c| (c.2, c.3.as_str())))
}

/// The rotary table rows: the largest grid side (h or w) in patches. fl2va canvases reach 116; ref2va reference
/// images reach 512 (2048 short edge, ratio up to 1:4, so 8192 / 16). SGLang builds the table per call with
/// max(h, w) rows; each element is cos / sin of row * inv_freq on its own (`vision_rope_table_kernel`), so a
/// longer table holds the same values in its first rows.
pub const ROPE_ROWS: usize = 512;

/// Why a ref2va visual() call of geometry `g` has no recorded vendor plan, if it has none: the conv segment of
/// S and every SDPA call of [`Geom::sdpa_calls`] must be in the table.
pub fn ref2va_plan_missing(g: &Geom) -> Result<Option<String>, String> {
    if g.patches > REF2VA_MAX_PATCHES {
        return Ok(Some(format!("vision call of {} patches (at most {REF2VA_MAX_PATCHES})", g.patches)));
    }
    if let Some(side) = g.grid.iter().map(|&[_, h, w]| h.max(w)).max().filter(|&m| m > ROPE_ROWS) {
        return Ok(Some(format!("vision grid side {side} beyond the rotary table ({ROPE_ROWS} rows)")));
    }
    if ref2va_conv_plan(g.patches)?.is_none() {
        return Ok(Some(format!("vision patch-embed conv for {} patches has no recorded cuDNN plan", g.patches)));
    }
    let p = ref2va_plans()?;
    for (_, b, l) in g.sdpa_calls() {
        if !p.sdpa.contains_key(&(b, l)) {
            return Ok(Some(format!("vision attention for {b} x {l} patches has no recorded cuDNN plan")));
        }
    }
    Ok(None)
}

/// A cuDNN plan name as (engine, sorted knobs): the frontend's get_plan_name orders the knobs by id, logs may not.
pub fn plan_key(name: &str) -> (String, Vec<String>) {
    let mut parts = name.split('_');
    let engine = parts.next().unwrap_or_default().to_string();
    let mut knobs: Vec<String> = parts.map(str::to_string).collect();
    knobs.sort();
    (engine, knobs)
}

/// SGLang's weight name under the checkpoint's vision prefix.
pub fn weight_name(short: &str) -> String {
    format!("model.visual.{short}")
}

/// f32 -> bf16 bits, round to nearest even (c10::BFloat16; values here are finite).
pub fn bf16_rne(x: f32) -> u16 {
    let b = x.to_bits();
    if x.is_nan() {
        return 0x7fc0;
    }
    ((b + 0x7fff + ((b >> 16) & 1)) >> 16) as u16
}

pub fn bf16_f32(b: u16) -> f32 {
    f32::from_bits((b as u32) << 16)
}

/// One visual() call's geometry: images as (t, h, w) patch grids, in order.
#[derive(Clone, Debug)]
pub struct Geom {
    pub grid: Vec<[usize; 3]>,
    /// total patches S
    pub patches: usize,
    /// merged tokens M = S / 4
    pub tokens: usize,
    /// _vision_cu_seqlens: [0, h*w, 2*h*w, ...] (one segment per image frame)
    pub cu_seqlens: Vec<i32>,
}

impl Geom {
    pub fn new(grid: &[[usize; 3]]) -> Result<Geom, String> {
        if grid.is_empty() {
            return Err("vision: no images".into());
        }
        let mut cu = vec![0i32];
        for &[t, h, w] in grid {
            if t == 0 || h == 0 || w == 0 || h % MERGE != 0 || w % MERGE != 0 {
                return Err(format!("vision: grid {:?} must be positive with h, w divisible by {MERGE}", [t, h, w]));
            }
            for _ in 0..t {
                cu.push(cu.last().unwrap() + (h * w) as i32);
            }
        }
        let patches = *cu.last().unwrap() as usize;
        Ok(Geom { grid: grid.to_vec(), patches, tokens: patches / (MERGE * MERGE), cu_seqlens: cu })
    }

    /// The (B, L) of the single attention call SGLang makes when every segment has the same length
    /// (forward_varlen); None when the segments differ (not an fl2va shape).
    pub fn uniform_segments(&self) -> Option<(usize, usize)> {
        let l = (self.cu_seqlens[1] - self.cu_seqlens[0]) as usize;
        let all = self.cu_seqlens.windows(2).all(|w| (w[1] - w[0]) as usize == l);
        all.then_some((self.cu_seqlens.len() - 1, l))
    }

    /// The SDPA calls SGLang's forward_varlen makes for this geometry, in order, as (first patch row, B, L):
    /// one (B, L) call when every segment has the same length, else one B = 1 call per segment over the rows
    /// [start, stop) (sdpa.py:186-216; the segments are never empty: t, h, w > 0).
    pub fn sdpa_calls(&self) -> Vec<(usize, usize, usize)> {
        match self.uniform_segments() {
            Some((b, l)) => vec![(0, b, l)],
            None => self.cu_seqlens.windows(2).map(|w| (w[0] as usize, 1, (w[1] - w[0]) as usize)).collect(),
        }
    }
}

/// The merge order of one (h, w) frame: patch k of the merged layout is patch merge_order[k] of the
/// row-major frame ((hb, hi, wb, wi) -> (hb, wb, hi, wi)).
fn merge_order(h: usize, w: usize) -> Vec<usize> {
    let mut v = Vec::with_capacity(h * w);
    for hb in 0..h / MERGE {
        for wb in 0..w / MERGE {
            for hi in 0..MERGE {
                for wi in 0..MERGE {
                    v.push((hb * MERGE + hi) * w + wb * MERGE + wi);
                }
            }
        }
    }
    v
}

/// _vision_position_ids: (row, col) per patch in merge order, frames repeated.
pub fn position_ids(g: &Geom) -> Vec<[usize; 2]> {
    let mut out = Vec::with_capacity(g.patches);
    for &[t, h, w] in &g.grid {
        let frame: Vec<[usize; 2]> = merge_order(h, w).into_iter().map(|k| [k / w, k % w]).collect();
        for _ in 0..t {
            out.extend_from_slice(&frame);
        }
    }
    out
}

/// ATen's CUDA float linspace(start, end, steps): first half fmaf(ind, step, start), second half
/// fmaf(-(steps - ind - 1), step, end) (FFMA in libtorch's sm_100 SASS; INVENTORY A4).
pub fn linspace_f32(start: f32, end: f32, steps: usize) -> Vec<f32> {
    match steps {
        0 => vec![],
        1 => vec![start],
        _ => {
            let step = (end - start) / (steps - 1) as f32;
            let half = steps / 2;
            (0..steps)
                .map(|i| {
                    if i < half {
                        (i as f32).mul_add(step, start)
                    } else {
                        (-((steps - i - 1) as f32)).mul_add(step, end)
                    }
                })
                .collect()
        }
    }
}

/// The corner groups of `(pos_embed(indices) * weights[:, :, None]).sum(0)` on the device for one visual() call
/// of `patches` patches. The fp32 product is [4, S, 1152]; its TensorIterator (coalesced to [S*1152, 4], strides
/// in bytes: output [4, 0], input [4, 4*S*1152]) runs in one kernel only if `can_use_32bit_indexing()`; else
/// `with_32bit_indexing()` halves `get_dim_to_split()` (the corner dim while it has 2+ entries: its extent
/// (len-1)*4*S*1152 beats the patch dim's) and reduces the halves in order, the later ones accumulating into the
/// output (`split()`: first half first, `accumulate_ |= is_dim_reduced`). Inside one group the kernel adds the
/// corners in order from 0. Result: S <= 116,508 -> [0..4]; S <= 233,016 -> [0..2], [2..4]; else singletons.
/// (V1 gate: three, S = 147,456, sums (a+b)+(c+d); reports/mxh3/r3/g8a/V1-RESULT.md.)
pub fn pos_embed_corner_groups(patches: usize) -> Vec<std::ops::Range<usize>> {
    const MAX: i128 = i32::MAX as i128;
    let n = (patches * HIDDEN) as i128;
    let fits = |len: i128| n * len <= MAX && 1 + (n - 1) * 4 <= MAX && 1 + (n - 1) * 4 + (len - 1) * 4 * n <= MAX;
    fn go(start: usize, len: usize, fits: &dyn Fn(i128) -> bool, out: &mut Vec<std::ops::Range<usize>>) {
        if len == 1 || fits(len as i128) {
            out.push(start..start + len);
        } else {
            let first = len / 2;
            go(start, first, fits, out);
            go(start + first, len - first, fits, out);
        }
    }
    let mut out = Vec::new();
    go(0, 4, &fits, &mut out);
    out
}

/// One output value: each group summed in order from 0, the first group written, later groups added to it.
fn sum_corners(v: &[f32; 4], groups: &[std::ops::Range<usize>]) -> f32 {
    let mut acc = 0.0f32;
    for (i, gr) in groups.iter().enumerate() {
        let mut s = 0.0f32;
        for j in gr.clone() {
            s += v[j];
        }
        acc = if i == 0 { s } else { acc + s };
    }
    acc
}

/// _interpolate_position_embeddings with fp32_position_interpolation, then .to(bf16):
/// `table` = pos_embed.weight [2304, 1152] bf16 bits. Returns [S, 1152] bf16 bits in patch order.
/// The corner sum order follows the device split for this call's S (`pos_embed_corner_groups`).
pub fn interpolate_pos_embed(table: &[u16], g: &Geom) -> Result<Vec<u16>, String> {
    let groups = pos_embed_corner_groups(g.patches);
    if table.len() != GRID_SIDE * GRID_SIDE * HIDDEN {
        return Err(format!("pos_embed table has {} values", table.len()));
    }
    let n = GRID_SIDE;
    let last = (n - 1) as i32;
    let mut out = Vec::with_capacity(g.patches * HIDDEN);
    for &[t, h, w] in &g.grid {
        let hp = linspace_f32(0.0, (n - 1) as f32, h);
        let wp = linspace_f32(0.0, (n - 1) as f32, w);
        let hf: Vec<i32> = hp.iter().map(|&v| v as i32).collect(); // .int(): truncation
        let wf: Vec<i32> = wp.iter().map(|&v| v as i32).collect();
        let hc: Vec<i32> = hf.iter().map(|&v| (v + 1).min(last)).collect();
        let wc: Vec<i32> = wf.iter().map(|&v| (v + 1).min(last)).collect();
        let hfr: Vec<f32> = hp.iter().zip(&hf).map(|(&p, &f)| p - f as f32).collect();
        let wfr: Vec<f32> = wp.iter().zip(&wf).map(|(&p, &f)| p - f as f32).collect();
        let mut frame = Vec::with_capacity(h * w * HIDDEN);
        for k in merge_order(h, w) {
            let (y, x) = (k / w, k % w);
            let (bh, bhc) = (hf[y] * n as i32, hc[y] * n as i32);
            let idx = [bh + wf[x], bh + wc[x], bhc + wf[x], bhc + wc[x]];
            let (oh, ow) = (1.0f32 - hfr[y], 1.0f32 - wfr[x]);
            let wt = [oh * ow, oh * wfr[x], hfr[y] * ow, hfr[y] * wfr[x]];
            for c in 0..HIDDEN {
                let v: [f32; 4] = std::array::from_fn(|j| bf16_f32(table[idx[j] as usize * HIDDEN + c]) * wt[j]);
                frame.push(bf16_rne(sum_corners(&v, &groups)));
            }
        }
        for _ in 0..t {
            out.extend_from_slice(&frame);
        }
    }
    Ok(out)
}

/// The per-patch rotary rows: `table` = the device table [rows, 36] f32 = cat(cos(freqs), sin(freqs)) with
/// 18 frequencies (N5), copied to the host. Row p of cos is [cos(row) 18 | cos(col) 18] twice (rotary
/// [position_ids].flatten(1), cat((r, r), -1), .cos()); same for sin. cos is a pure function of the angle,
/// so gathering cos values equals taking cos of the gathered angles.
pub fn rotary_rows(table: &[f32], pos: &[[usize; 2]]) -> Result<(Vec<f32>, Vec<f32>), String> {
    let nf = ROPE_DIM / 2; // 18
    let rows = table.len() / ROPE_DIM;
    let (mut cos, mut sin) = (Vec::with_capacity(pos.len() * HEAD_DIM), Vec::with_capacity(pos.len() * HEAD_DIM));
    for &[r, c] in pos {
        if r >= rows || c >= rows {
            return Err(format!("rotary table has {rows} rows, position {:?}", [r, c]));
        }
        for out_sin in [false, true] {
            let half: Vec<f32> = [r, c]
                .iter()
                .flat_map(|&p| table[p * ROPE_DIM + out_sin as usize * nf..p * ROPE_DIM + out_sin as usize * nf + nf].to_vec())
                .collect();
            let dst = if out_sin { &mut sin } else { &mut cos };
            dst.extend_from_slice(&half);
            dst.extend_from_slice(&half);
        }
    }
    Ok((cos, sin))
}

/// fp32 pixel_values -> bf16 bits (the blocking H2D copy converts on the host, RNE).
/// G8b P1a: element-wise, split over threads (`sgl_par`), bitwise the serial loop.
pub fn pixels_bf16(px: &[f32]) -> Vec<u16> {
    crate::sgl_par::map(px, |&v| bf16_rne(v))
}

#[cfg(all(feature = "sgl-gate", feature = "nccl-a2a"))]
pub mod device {
    use super::*;
    use crate::sgl_r1::device::{off, ptr, upload};
    use crate::sgl_r1::Checkpoint;
    use mxh3_kernels::a2a::Exchange;
    use mxh3_kernels::ops::{DeviceBuf, Ops};
    use mxh3_kernels::sgl::{aten, dec, DevPtr, Sgl};

    pub use crate::sgl_refiner::device::Tap;

    /// The cuDNN plan SGLang's patch-embed conv ran for a patch count (engine id + knobs, from the ledger).
    #[derive(Clone, Debug)]
    pub struct ConvPlan {
        pub engine: i64,
        pub knobs: String,
    }

    struct BlockW {
        norm1_w: DeviceBuf,
        norm1_b: DeviceBuf,
        qkv_w: DeviceBuf,
        qkv_b: DeviceBuf,
        proj_w: DeviceBuf,
        proj_b: Option<DeviceBuf>,
        norm2_w: DeviceBuf,
        norm2_b: DeviceBuf,
        fc1_w: DeviceBuf,
        fc1_b: DeviceBuf,
        fc2_w: DeviceBuf,
        fc2_b: Option<DeviceBuf>,
    }

    struct MergerW {
        norm_w: DeviceBuf,
        norm_b: DeviceBuf,
        fc1_w: DeviceBuf,
        fc1_b: DeviceBuf,
        fc2_w: DeviceBuf,
        fc2_b: Option<DeviceBuf>,
        /// postshuffle: LayerNorm over [M, 4608] (deepstack); else over [S, 1152] then view (main merger)
        postshuffle: bool,
    }

    /// One rank's vision tower for visual() calls of up to `cap` patches.
    pub struct Vision {
        rank: usize,
        cap: usize,
        /// rows of `pooler` / `ds` (merged tokens): cap / 4 for fl2va; ref2va holds the image call's rows and the
        /// video call's rows after them (`run_at`), up to the encoder's row capacity
        out_rows: usize,
        /// pos_embed.weight on the host (bf16 bits) for the interpolation
        pos_table: Vec<u16>,
        /// the N5 rotary table on the host, [rope_rows, 36] f32
        rope_host: Vec<f32>,
        patch_w: DeviceBuf,
        patch_b: DeviceBuf,
        blocks: Vec<BlockW>,
        merger: MergerW,
        deepstack: Vec<MergerW>,
        conv_ws: DeviceBuf,
        conv_ws_bytes: usize,
        /// G8b N2: the SDPA workspace every attention call of this tower runs on
        sdpa_ws: DeviceBuf,
        px: DeviceBuf,
        pe: DeviceBuf,
        cos: DeviceBuf,
        sin: DeviceBuf,
        x: DeviceBuf,
        h: DeviceBuf,
        qkv: DeviceBuf,
        q: DeviceBuf,
        k: DeviceBuf,
        attn: DeviceBuf,
        proj: DeviceBuf,
        fc1: DeviceBuf,
        act: DeviceBuf,
        mln: DeviceBuf,
        m1: DeviceBuf,
        m1a: DeviceBuf,
        /// outputs: pooler [M, 5120] and the three deepstack features [M, 5120]
        pub pooler: DeviceBuf,
        pub ds: Vec<DeviceBuf>,
    }


    impl Vision {
        pub fn load(ops: &Ops, ck: &Checkpoint, rank: usize, cap: usize, conv_ws_bytes: usize) -> Result<Vision, String> {
            Self::load_with_outputs(ops, ck, rank, cap, cap / 4, conv_ws_bytes)
        }

        /// As [`Vision::load`], with `out_rows` merged-token rows of `pooler` / `ds` (R3 G8a ref2va: the image
        /// and video calls of one prompt write side by side, see [`Vision::run_at`]).
        pub fn load_with_outputs(ops: &Ops, ck: &Checkpoint, rank: usize, cap: usize, out_rows: usize,
                                 conv_ws_bytes: usize) -> Result<Vision, String> {
            if rank >= TP || cap == 0 || cap % 4 != 0 || out_rows == 0 {
                return Err(format!("vision: rank {rank} cap {cap} out_rows {out_rows}"));
            }
            let s = ops.stream_ptr();
            let buf = std::cell::RefCell::new(Vec::new());
            let whole = |short: &str, numel: usize| -> Result<DeviceBuf, String> {
                let mut b = buf.borrow_mut();
                ck.tensor_into(&weight_name(short), "BF16", numel, &mut b)?;
                upload(ops, &b)
            };
            let rows = |short: &str, shape: [usize; 2], row0: usize, local: usize| -> Result<DeviceBuf, String> {
                let mut b = buf.borrow_mut();
                let name = weight_name(short);
                ck.shard_of(&name, "BF16", &shape)?.read_rows_into(&name, row0, local, &mut b)?;
                upload(ops, &b)
            };
            let cols = |short: &str, shape: [usize; 2], local: usize| -> Result<DeviceBuf, String> {
                let mut b = buf.borrow_mut();
                let name = weight_name(short);
                ck.shard_of(&name, "BF16", &shape)?.read_cols_into(&name, rank * local, local, &mut b)?;
                upload(ops, &b)
            };
            // 1-D slices (biases): read the whole vector on the host, upload the slice
            let slice = |short: &str, numel: usize, at: usize, len: usize| -> Result<Vec<u8>, String> {
                let mut b = Vec::new();
                ck.tensor_into(&weight_name(short), "BF16", numel, &mut b)?;
                Ok(b[at * 2..(at + len) * 2].to_vec())
            };
            let r0 = rank == 0;
            let mut blocks = Vec::with_capacity(DEPTH);
            for l in 0..DEPTH {
                let n = |sh: &str| format!("blocks.{l}.{sh}");
                // fused qkv [3456, 1152]: local = q rows 144r.., k rows 1152+144r.., v rows 2304+144r..
                let mut qkv = Vec::new();
                let mut qkv_bias = Vec::new();
                for part in 0..3 {
                    let row0 = part * HIDDEN + rank * ATT_LOCAL;
                    let mut b = Vec::new();
                    let name = weight_name(&n("attn.qkv.weight"));
                    ck.shard_of(&name, "BF16", &[3 * HIDDEN, HIDDEN])?.read_rows_into(&name, row0, ATT_LOCAL, &mut b)?;
                    qkv.extend_from_slice(&b);
                    qkv_bias.extend(slice(&n("attn.qkv.bias"), 3 * HIDDEN, row0, ATT_LOCAL)?);
                }
                blocks.push(BlockW {
                    norm1_w: whole(&n("norm1.weight"), HIDDEN)?,
                    norm1_b: whole(&n("norm1.bias"), HIDDEN)?,
                    qkv_w: upload(ops, &qkv)?,
                    qkv_b: upload(ops, &qkv_bias)?,
                    proj_w: cols(&n("attn.proj.weight"), [HIDDEN, HIDDEN], ATT_LOCAL)?,
                    proj_b: if r0 { Some(whole(&n("attn.proj.bias"), HIDDEN)?) } else { None },
                    norm2_w: whole(&n("norm2.weight"), HIDDEN)?,
                    norm2_b: whole(&n("norm2.bias"), HIDDEN)?,
                    fc1_w: rows(&n("mlp.linear_fc1.weight"), [FFN, HIDDEN], rank * FFN_LOCAL, FFN_LOCAL)?,
                    fc1_b: upload(ops, &slice(&n("mlp.linear_fc1.bias"), FFN, rank * FFN_LOCAL, FFN_LOCAL)?)?,
                    fc2_w: cols(&n("mlp.linear_fc2.weight"), [HIDDEN, FFN], FFN_LOCAL)?,
                    fc2_b: if r0 { Some(whole(&n("mlp.linear_fc2.bias"), HIDDEN)?) } else { None },
                });
            }
            let merger_w = |prefix: &str, postshuffle: bool| -> Result<MergerW, String> {
                let nw = if postshuffle { MERGED } else { HIDDEN };
                let n = |sh: &str| format!("{prefix}.{sh}");
                Ok(MergerW {
                    norm_w: whole(&n("norm.weight"), nw)?,
                    norm_b: whole(&n("norm.bias"), nw)?,
                    fc1_w: rows(&n("linear_fc1.weight"), [MERGED, MERGED], rank * MERGED_LOCAL, MERGED_LOCAL)?,
                    fc1_b: upload(ops, &slice(&n("linear_fc1.bias"), MERGED, rank * MERGED_LOCAL, MERGED_LOCAL)?)?,
                    fc2_w: cols(&n("linear_fc2.weight"), [OUT, MERGED], MERGED_LOCAL)?,
                    fc2_b: if r0 { Some(whole(&n("linear_fc2.bias"), OUT)?) } else { None },
                    postshuffle,
                })
            };
            let merger = merger_w("merger", false)?;
            let deepstack = (0..3).map(|i| merger_w(&format!("deepstack_merger_list.{i}"), true)).collect::<Result<_, _>>()?;
            let mut pt = Vec::new();
            ck.tensor_into(&weight_name("pos_embed.weight"), "BF16", GRID_SIDE * GRID_SIDE * HIDDEN, &mut pt)?;
            let pos_table: Vec<u16> = pt.chunks_exact(2).map(|b| u16::from_le_bytes([b[0], b[1]])).collect();
            // N5: the rotary cos | sin table on the device, copied to the host once
            let table = ops.alloc(ROPE_ROWS * ROPE_DIM * 4)?;
            aten::vision_rope_table(s as DevPtr, ptr(&table), ROPE_ROWS as i32, ROPE_DIM as i32, ROPE_BASE)?;
            ops.sync()?;
            let mut raw = vec![0u8; ROPE_ROWS * ROPE_DIM * 4];
            ops.download(&mut raw, &table)?;
            let rope_host = raw.chunks_exact(4).map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect();
            let m = cap / 4;
            let v = Vision {
                rank,
                cap,
                out_rows,
                pos_table,
                rope_host,
                patch_w: whole("patch_embed.proj.weight", HIDDEN * PATCH_IN)?,
                patch_b: whole("patch_embed.proj.bias", HIDDEN)?,
                blocks,
                merger,
                deepstack,
                conv_ws: ops.alloc_scratch(conv_ws_bytes.max(256))?,
                conv_ws_bytes,
                sdpa_ws: ops.alloc_scratch(VISION_SDPA_WS_BYTES)?,
                px: ops.alloc_scratch(cap * PATCH_IN * 2)?,
                pe: ops.alloc_scratch(cap * HIDDEN * 2)?,
                cos: ops.alloc_scratch(cap * HEAD_DIM * 4)?,
                sin: ops.alloc_scratch(cap * HEAD_DIM * 4)?,
                x: ops.alloc_scratch(cap * HIDDEN * 2)?,
                h: ops.alloc_scratch(cap * HIDDEN * 2)?,
                qkv: ops.alloc_scratch(cap * QKV_LOCAL * 2)?,
                q: ops.alloc_scratch(cap * ATT_LOCAL * 2)?,
                k: ops.alloc_scratch(cap * ATT_LOCAL * 2)?,
                attn: ops.alloc_scratch(cap * ATT_LOCAL * 2)?,
                proj: ops.alloc_scratch(cap * HIDDEN * 2)?,
                fc1: ops.alloc_scratch(cap * FFN_LOCAL * 2)?,
                act: ops.alloc_scratch(cap * FFN_LOCAL * 2)?,
                mln: ops.alloc_scratch(cap * HIDDEN * 2)?,
                m1: ops.alloc_scratch(m * MERGED_LOCAL * 2)?,
                m1a: ops.alloc_scratch(m * MERGED_LOCAL * 2)?,
                pooler: ops.alloc_scratch(out_rows * OUT * 2)?,
                ds: (0..3).map(|_| ops.alloc_scratch(out_rows * OUT * 2)).collect::<Result<_, _>>()?,
            };
            ops.sync()?;
            Ok(v)
        }

        pub fn rank(&self) -> usize {
            self.rank
        }
        pub fn capacity(&self) -> usize {
            self.cap
        }
        pub fn out_rows(&self) -> usize {
            self.out_rows
        }
        pub fn rope_host(&self) -> &[f32] {
            &self.rope_host
        }
        pub fn pos_table(&self) -> &[u16] {
            &self.pos_table
        }

        /// One visual() call: `px` = pixel_values bf16 bits [S, 1536] (row-major), `g` its grids, `conv` the
        /// ledger plan for S. Every rank of the TP group calls it with the same inputs (the all-reduces pair
        /// up). Outputs land in `self.pooler` and `self.ds` from row 0. Returns the SDPA plan names seen, per
        /// block, per call of [`Geom::sdpa_calls`] (block-major).
        /// Taps follow SGLang's module paths: `patch_embed`, `pos_add`, `b<N>.<op>`, `ds<i>`, `merger`.
        pub fn run(&self, ops: &Ops, sgl: &Sgl, ex: &Exchange, px: &[u16], g: &Geom, conv: &ConvPlan,
                   tap: Option<Tap>) -> Result<Vec<String>, String> {
            self.run_at(ops, sgl, ex, px, g, conv, 0, tap)
        }

        /// As [`Vision::run`], writing the merger and deepstack rows from merged-token row `out_row` (ref2va:
        /// the image call at 0, the video call after the image rows). The attention runs as SGLang's
        /// forward_varlen does: one (B, L) cuDNN SDPA when the segments are equal, else one B = 1 call per
        /// segment on row-offset views of q / k / v, written into the attention output at the same rows (SGLang:
        /// `output[start:stop].copy_(segment[0])` of a contiguous `empty_like(query)`; the cuDNN output layout
        /// follows q's, so the per-segment result has the same strides as the rows it is copied into).
        #[allow(clippy::too_many_arguments)]
        pub fn run_at(&self, ops: &Ops, sgl: &Sgl, ex: &Exchange, px: &[u16], g: &Geom, conv: &ConvPlan,
                      out_row: usize, mut tap: Option<Tap>) -> Result<Vec<String>, String> {
            let sn = g.patches;
            if let Some(e) = run_input_error(sn, self.cap, px.len()) {
                return Err(e);
            }
            let mt = g.tokens;
            if out_row + mt > self.out_rows {
                return Err(format!("vision: output rows {out_row}..{} beyond {}", out_row + mt, self.out_rows));
            }
            let calls = g.sdpa_calls();
            let out_at = out_row * OUT * 2;
            let s = ops.stream_ptr();
            let sp = s as DevPtr;
            let (si, hs) = (sn as i64, HIDDEN as i64);
            let mut t = |name: &str, buf: &DeviceBuf, at: usize, rows: usize, row_bytes: usize| -> Result<(), String> {
                match tap.as_mut() {
                    Some(f) => f(name, buf, at, rows * row_bytes, rows, row_bytes),
                    None => Ok(()),
                }
            };
            // host inputs: pixels, interpolated position embedding, rotary rows
            let bytes: Vec<u8> = px.iter().flat_map(|v| v.to_le_bytes()).collect();
            ops.upload(&self.px.view(0, bytes.len())?, &bytes)?;
            let pe = interpolate_pos_embed(&self.pos_table, g)?;
            let bytes: Vec<u8> = pe.iter().flat_map(|v| v.to_le_bytes()).collect();
            ops.upload(&self.pe.view(0, bytes.len())?, &bytes)?;
            let (cos, sin) = rotary_rows(&self.rope_host, &position_ids(g))?;
            for (dst, v) in [(&self.cos, &cos), (&self.sin, &sin)] {
                let bytes: Vec<u8> = v.iter().flat_map(|x| x.to_le_bytes()).collect();
                ops.upload(&dst.view(0, bytes.len())?, &bytes)?;
            }
            // patch embed: cuDNN conv3d (bf16) then the bias add_
            let xd = [si, 3, 2, 16, 16];
            let xs = [PATCH_IN as i64, 512, 256, 16, 1];
            let wd = [hs, 3, 2, 16, 16];
            let yd = [si, hs, 1, 1, 1];
            let ys = [hs, 1, 1, 1, 1];
            let c = dec::Conv {
                op: 0,
                dtype: dec::CONV_BF16,
                x: (&xd, &xs),
                w: (&wd, &xs),
                y: (&yd, &ys),
                pad: &[0, 0, 0],
                stride: &[2, 16, 16],
                dilation: &[1, 1, 1],
                engine: conv.engine,
                knobs: &conv.knobs,
            };
            dec::conv(sp, &c, ptr(&self.px), ptr(&self.patch_w), ptr(&self.x), ptr(&self.conv_ws),
                      self.conv_ws_bytes as i64)?;
            ops.add_row_broadcast_bf16(&self.x, &self.x, &self.patch_b, si, hs)?;
            t("patch_embed", &self.x, 0, sn, HIDDEN * 2)?;
            aten::add_bf16(sp, ptr(&self.x), ptr(&self.x), ptr(&self.pe), si * hs)?;
            t("pos_add", &self.x, 0, sn, HIDDEN * 2)?;
            let scale = (HEAD_DIM as f64).powf(-0.5) as f32;
            let (al, ql, fl) = (ATT_LOCAL as i64, QKV_LOCAL as i64, FFN_LOCAL as i64);
            let hd = HEAD_DIM as i64;
            let mut plans = Vec::with_capacity(DEPTH * calls.len());
            let mut ds_i = 0;
            for (n, w) in self.blocks.iter().enumerate() {
                aten::layer_norm_bf16(sp, ptr(&self.h), ptr(&self.x), ptr(&w.norm1_w), ptr(&w.norm1_b), si, hs, EPS)?;
                t(&format!("b{n}.norm1"), &self.h, 0, sn, HIDDEN * 2)?;
                sgl.linear_bias(sp, ptr(&self.qkv), ptr(&self.h), ptr(&w.qkv_w), ptr(&w.qkv_b), si, ql, hs, hs)?;
                t(&format!("b{n}.qkv"), &self.qkv, 0, sn, QKV_LOCAL * 2)?;
                aten::vision_rotary_bf16(sp, ptr(&self.q), ptr(&self.qkv), ql, ptr(&self.cos), ptr(&self.sin), si,
                                         HEADS_LOCAL as i32, HEAD_DIM as i32)?;
                aten::vision_rotary_bf16(sp, ptr(&self.k), off(&self.qkv, ATT_LOCAL * 2), ql, ptr(&self.cos),
                                         ptr(&self.sin), si, HEADS_LOCAL as i32, HEAD_DIM as i32)?;
                t(&format!("b{n}.rot_q"), &self.q, 0, sn, ATT_LOCAL * 2)?;
                t(&format!("b{n}.rot_k"), &self.k, 0, sn, ATT_LOCAL * 2)?;
                for (j, &(r0, b, l)) in calls.iter().enumerate() {
                    let (bi, li) = (b as i64, l as i64);
                    let qk_stride = [li * al, hd, al, 1];
                    let v_stride = [li * ql, hd, ql, 1];
                    let plan = sgl.sdpa_bf16_vw(sp, off(&self.q, r0 * ATT_LOCAL * 2), off(&self.k, r0 * ATT_LOCAL * 2),
                                                off(&self.qkv, (r0 * QKV_LOCAL + 2 * ATT_LOCAL) * 2),
                                                off(&self.attn, r0 * ATT_LOCAL * 2), [bi, HEADS_LOCAL as i64, li, hd],
                                                qk_stride, v_stride, qk_stride, scale, ptr(&self.sdpa_ws),
                                                VISION_SDPA_WS_BYTES)?;
                    plans.push(plan);
                    if calls.len() > 1 {
                        // R3 G8a V1: after each per-segment call (rows of the segments written so far), so a call
                        // that changes an earlier segment's rows shows apart from its own segment
                        t(&format!("b{n}.attn_s{j}"), &self.attn, 0, sn, ATT_LOCAL * 2)?;
                    }
                }
                t(&format!("b{n}.attn"), &self.attn, 0, sn, ATT_LOCAL * 2)?;
                match &w.proj_b {
                    Some(bias) => sgl.linear_bias(sp, ptr(&self.proj), ptr(&self.attn), ptr(&w.proj_w), ptr(bias), si,
                                                  hs, al, al)?,
                    None => sgl.linear(sp, ptr(&self.proj), ptr(&self.attn), ptr(&w.proj_w), si, hs, al, al)?,
                }
                t(&format!("b{n}.proj_partial"), &self.proj, 0, sn, HIDDEN * 2)?;
                ex.all_reduce_sum_bf16_async(ptr(&self.proj), ptr(&self.proj), sn * HIDDEN, s)?;
                t(&format!("b{n}.proj"), &self.proj, 0, sn, HIDDEN * 2)?;
                aten::add_bf16(sp, ptr(&self.x), ptr(&self.x), ptr(&self.proj), si * hs)?;
                aten::layer_norm_bf16(sp, ptr(&self.h), ptr(&self.x), ptr(&w.norm2_w), ptr(&w.norm2_b), si, hs, EPS)?;
                t(&format!("b{n}.norm2"), &self.h, 0, sn, HIDDEN * 2)?;
                sgl.linear_bias(sp, ptr(&self.fc1), ptr(&self.h), ptr(&w.fc1_w), ptr(&w.fc1_b), si, fl, hs, hs)?;
                t(&format!("b{n}.fc1"), &self.fc1, 0, sn, FFN_LOCAL * 2)?;
                aten::gelu_tanh_bf16(sp, ptr(&self.act), ptr(&self.fc1), si * fl)?;
                t(&format!("b{n}.act"), &self.act, 0, sn, FFN_LOCAL * 2)?;
                match &w.fc2_b {
                    Some(bias) => sgl.linear_bias(sp, ptr(&self.proj), ptr(&self.act), ptr(&w.fc2_w), ptr(bias), si,
                                                  hs, fl, fl)?,
                    None => sgl.linear(sp, ptr(&self.proj), ptr(&self.act), ptr(&w.fc2_w), si, hs, fl, fl)?,
                }
                t(&format!("b{n}.fc2_partial"), &self.proj, 0, sn, HIDDEN * 2)?;
                ex.all_reduce_sum_bf16_async(ptr(&self.proj), ptr(&self.proj), sn * HIDDEN, s)?;
                t(&format!("b{n}.mlp"), &self.proj, 0, sn, HIDDEN * 2)?;
                aten::add_bf16(sp, ptr(&self.x), ptr(&self.x), ptr(&self.proj), si * hs)?;
                t(&format!("b{n}.out"), &self.x, 0, sn, HIDDEN * 2)?;
                if DEEPSTACK.contains(&n) {
                    self.merge(ops, sgl, ex, &self.deepstack[ds_i], mt, &self.ds[ds_i], out_at, &format!("ds{ds_i}"),
                               &mut t)?;
                    t(&format!("ds{ds_i}"), &self.ds[ds_i], out_at, mt, OUT * 2)?;
                    ds_i += 1;
                }
            }
            self.merge(ops, sgl, ex, &self.merger, mt, &self.pooler, out_at, "merger", &mut t)?;
            t("merger", &self.pooler, out_at, mt, OUT * 2)?;
            Ok(plans)
        }

        /// Qwen3VLMoeVisionPatchMerger on self.x ([S, 1152] = [M, 4608] by view) into `out` [M, 5120] from
        /// byte offset `at`. Taps (R3 G8a V1, SGLang's module order): `<name>.ln` (norm), `<name>.fc1`
        /// (linear_fc1), `<name>.act` (act_fn, linear_fc2's input), `<name>.partial` (linear_fc2 before the
        /// all-reduce); the reduced output is the caller's `ds<i>` / `merger` tap.
        #[allow(clippy::too_many_arguments)]
        fn merge(&self, ops: &Ops, sgl: &Sgl, ex: &Exchange, w: &MergerW, mt: usize, out: &DeviceBuf, at: usize,
                 name: &str, t: &mut dyn FnMut(&str, &DeviceBuf, usize, usize, usize) -> Result<(), String>)
                 -> Result<(), String> {
            let s = ops.stream_ptr();
            let sp = s as DevPtr;
            let (mi, mg, ml, o) = (mt as i64, MERGED as i64, MERGED_LOCAL as i64, OUT as i64);
            if w.postshuffle {
                aten::layer_norm_bf16(sp, ptr(&self.mln), ptr(&self.x), ptr(&w.norm_w), ptr(&w.norm_b), mi, mg, EPS)?;
            } else {
                aten::layer_norm_bf16(sp, ptr(&self.mln), ptr(&self.x), ptr(&w.norm_w), ptr(&w.norm_b), mi * 4,
                                      HIDDEN as i64, EPS)?;
            }
            t(&format!("{name}.ln"), &self.mln, 0, mt, MERGED * 2)?;
            sgl.linear_bias(sp, ptr(&self.m1), ptr(&self.mln), ptr(&w.fc1_w), ptr(&w.fc1_b), mi, ml, mg, mg)?;
            t(&format!("{name}.fc1"), &self.m1, 0, mt, MERGED_LOCAL * 2)?;
            aten::gelu_erf_bf16(sp, ptr(&self.m1a), ptr(&self.m1), mi * ml)?;
            t(&format!("{name}.act"), &self.m1a, 0, mt, MERGED_LOCAL * 2)?;
            let o_ptr = off(out, at);
            match &w.fc2_b {
                Some(bias) => sgl.linear_bias(sp, o_ptr, ptr(&self.m1a), ptr(&w.fc2_w), ptr(bias), mi, o, ml, ml)?,
                None => sgl.linear(sp, o_ptr, ptr(&self.m1a), ptr(&w.fc2_w), mi, o, ml, ml)?,
            }
            t(&format!("{name}.partial"), out, at, mt, OUT * 2)?;
            ex.all_reduce_sum_bf16_async(o_ptr, o_ptr, mt * OUT, s)?;
            Ok(())
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// FAKE-SKIP-CHECKS A28: every ledger conv plan for up to FL2VA_MAX_PATCHES patches fits the workspace the
    /// server gives (the largest is 77,856,784 B; plans above 512 MiB start at S >= 64,448).
    #[test]
    fn vision_conv_plans_fit_the_served_workspace() {
        let p = vision_plans().unwrap();
        let served: Vec<_> = p.conv.range(..=FL2VA_MAX_PATCHES).collect();
        assert!(!served.is_empty());
        let (s, (_, _, ws)) = served.iter().max_by_key(|(_, (_, _, w))| *w).unwrap();
        assert!(*ws as usize <= VISION_CONV_WS_BYTES, "S={s}: workspace {ws} > {VISION_CONV_WS_BYTES}");
        assert_eq!(*ws, 77_856_784, "S={s}");
    }

    /// G8b N2: every fl2va ledger SDPA plan fits the tower's one workspace.
    #[test]
    fn vision_sdpa_plans_fit_the_shared_workspace() {
        let p = vision_plans().unwrap();
        assert!(!p.sdpa.is_empty());
        let ((b, l), (_, ws)) = p.sdpa.iter().max_by_key(|(_, (_, w))| *w).unwrap();
        assert!(*ws as usize <= VISION_SDPA_WS_BYTES, "(B, L) = ({b}, {l}): workspace {ws} > {VISION_SDPA_WS_BYTES}");
        assert!(*ws > 0 && *ws < 16 << 20, "({b}, {l}): {ws}");
    }

    /// R3 G8a: SGLang's forward_varlen split (sdpa.py:186-216): one batched call for equal segments, one B = 1
    /// call per segment otherwise (rows start at the segment's cu_seqlens entry).
    #[test]
    fn sdpa_calls_follow_forward_varlen() {
        let g = Geom::new(&[[1, 512, 128]; 9]).unwrap();
        assert_eq!(g.sdpa_calls(), vec![(0, 9, 65536)]);
        let v = Geom::new(&[[6, 116, 36], [6, 116, 36], [5, 116, 36]]).unwrap();
        assert_eq!(v.sdpa_calls(), vec![(0, 17, 4176)]);
        let u = Geom::new(&[[1, 64, 64], [1, 32, 32], [2, 16, 16]]).unwrap();
        assert_eq!(u.uniform_segments(), None);
        assert_eq!(u.sdpa_calls(), vec![(0, 1, 4096), (4096, 1, 1024), (5120, 1, 256), (5376, 1, 256)]);
        assert_eq!(u.patches, 5632);
    }

    /// R3 G8a: the ref2va table: 3 conv segments (SEGMENTS-LEDGER cs), 37,970 SDPA shapes of 5 plans (H0b-1a vs),
    /// every L >= 256 so every S >= 256 lies in conv segment 3 (segments 1 and 2, S 4-80, carry knobs the glue
    /// does not take, REDUCTION_MODE / SPLIT_K_BUF, and no ref2va call reaches them); segment 3 is the G2
    /// table's plan for every S it lists.
    #[test]
    fn ref2va_plans_table() {
        let p = ref2va_plans().unwrap();
        assert_eq!(p.conv.len(), 3);
        assert_eq!(p.sdpa.len(), 37_970);
        let names: std::collections::BTreeSet<_> = p.sdpa.values().collect();
        assert_eq!(names.len(), 5);
        assert!(p.sdpa.keys().all(|&(b, l)| l >= 256 && (1..=17).contains(&b)));
        assert_eq!(ref2va_conv_plan(8).unwrap().map(|c| c.0), Some(23));
        assert_eq!(ref2va_conv_plan(82).unwrap(), None);
        assert_eq!(ref2va_conv_plan(81).unwrap(), None);
        assert_eq!(ref2va_conv_plan(REF2VA_MAX_PATCHES + 4).unwrap(), None);
        let seg3 = ref2va_conv_plan(256).unwrap().unwrap();
        assert_eq!(seg3, ref2va_conv_plan(REF2VA_MAX_PATCHES).unwrap().unwrap());
        let g2 = vision_plans().unwrap();
        for (s, (e, k, _)) in &g2.conv {
            assert_eq!(ref2va_conv_plan(*s).unwrap(), Some((*e, k.as_str())), "S={s}");
        }
        for ((b, l), (n, _)) in &g2.sdpa {
            assert_eq!(p.sdpa.get(&(*b, *l)).map(|x| plan_key(x)), Some(plan_key(n)), "{b}x{l}");
        }
    }

    /// R3 G8a: admission of a ref2va visual() call: the H0a-2 request 2 image and video calls are covered; a
    /// call above S_max, or with an unrecorded segment length, is not.
    #[test]
    fn ref2va_plan_missing_cases() {
        assert_eq!(ref2va_plan_missing(&Geom::new(&[[1, 512, 128]; 9]).unwrap()).unwrap(), None);
        let v = Geom::new(&[[6, 116, 36], [6, 116, 36], [5, 116, 36]]).unwrap();
        assert_eq!(ref2va_plan_missing(&v).unwrap(), None);
        assert!(ref2va_plan_missing(&Geom::new(&[[1, 4, 4]]).unwrap()).unwrap().unwrap().contains("1 x 16"));
        let big = Geom::new(&[[1, 512, 128]; 10]).unwrap();
        assert!(ref2va_plan_missing(&big).unwrap().unwrap().contains("at most 590080"));
        // the H0a-1 request 1 image (w = 228 patches) and the longest reference image side fit the rotary table
        assert_eq!(ref2va_plan_missing(&Geom::new(&[[1, 128, 228]]).unwrap()).unwrap(), None);
        let wide = Geom::new(&[[1, 128, 514]]).unwrap();
        assert!(ref2va_plan_missing(&wide).unwrap().unwrap().contains("rotary table"));
    }

    /// R3 G8a: the ref2va conv workspace covers H0b-1a's largest measured plan workspace.
    #[test]
    fn ref2va_conv_workspace_covers_the_measured_plans() {
        assert!(REF2VA_CONV_WS_BYTES >= 4_306_501_632);
        assert_eq!(REF2VA_CONV_WS_BYTES, 4_362_076_160);
    }

    /// FAKE-SKIP-CHECKS B02: the input guard of `Vision::run` (the fake device skips the kernels' buffer checks).
    #[test]
    fn vision_run_input_guard() {
        let cap = FL2VA_MAX_PATCHES;
        assert_eq!(run_input_error(cap, cap, cap * PATCH_IN), None);
        assert_eq!(run_input_error(4, cap, 4 * PATCH_IN), None);
        assert!(run_input_error(0, cap, 0).is_some());
        assert!(run_input_error(cap + 4, cap, (cap + 4) * PATCH_IN).is_some());
        assert!(run_input_error(8, cap, 8 * PATCH_IN - 1).is_some());
        assert!(run_input_error(8, cap, 9 * PATCH_IN).is_some());
    }

    #[test]
    fn geometry_of_two_key_frames() {
        let g = Geom::new(&[[1, 48, 84], [1, 48, 84]]).unwrap();
        assert_eq!((g.patches, g.tokens, g.cu_seqlens.clone()), (8064, 2016, vec![0, 4032, 8064]));
        assert_eq!(g.uniform_segments(), Some((2, 4032)));
        assert!(Geom::new(&[[1, 47, 84]]).is_err());
        let p = position_ids(&Geom::new(&[[1, 4, 6]]).unwrap());
        // merge order: block (0,0) -> (0,0) (0,1) (1,0) (1,1), then block (0,1) -> (0,2) (0,3) (1,2) (1,3)
        assert_eq!(&p[..8], &[[0, 0], [0, 1], [1, 0], [1, 1], [0, 2], [0, 3], [1, 2], [1, 3]]);
    }

    #[test]
    fn linspace_second_half_is_fused() {
        // INVENTORY A4: width 84, index 58 differs between fused and unfused second-half evaluation
        let v = linspace_f32(0.0, 47.0, 84);
        let step = 47.0f32 / 83.0;
        let k = (84 - 58 - 1) as f32;
        let unfused = 47.0f32 - step * k;
        let fused = (-k).mul_add(step, 47.0);
        assert_ne!(unfused, fused);
        assert_eq!(v[58], fused);
        assert_eq!((v[0], v[83]), (0.0, 47.0));
        assert_eq!(linspace_f32(0.0, 47.0, 48), (0..48).map(|i| i as f32).collect::<Vec<_>>());
    }

    #[test]
    fn interpolation_at_the_native_grid_is_the_table() {
        // a 48x48 grid samples every table row exactly once with weight 1
        let table: Vec<u16> = (0..GRID_SIDE * GRID_SIDE * HIDDEN).map(|i| bf16_rne((i % 977) as f32 * 0.01)).collect();
        let g = Geom::new(&[[1, 48, 48]]).unwrap();
        let pe = interpolate_pos_embed(&table, &g).unwrap();
        let pos = position_ids(&g);
        for (p, &[r, c]) in pos.iter().enumerate().step_by(97) {
            let row = r * GRID_SIDE + c;
            assert_eq!(&pe[p * HIDDEN..p * HIDDEN + 8], &table[row * HIDDEN..row * HIDDEN + 8]);
        }
    }

    #[test]
    fn pos_embed_corner_groups_follow_the_32bit_split() {
        // max input byte offset 16*S*1152 - 3 <= i32::MAX up to S = 116,508; 8*S*1152 - 3 up to S = 233,016
        assert_eq!(pos_embed_corner_groups(320), vec![0..4]);
        assert_eq!(pos_embed_corner_groups(115_968), vec![0..4]); // V1 R2 c0: IDENTICAL with the in-order sum
        assert_eq!(pos_embed_corner_groups(116_508), vec![0..4]);
        assert_eq!(pos_embed_corner_groups(116_509), vec![0..2, 2..4]);
        assert_eq!(pos_embed_corner_groups(147_456), vec![0..2, 2..4]); // V1 three
        assert_eq!(pos_embed_corner_groups(233_016), vec![0..2, 2..4]);
        assert_eq!(pos_embed_corner_groups(233_017), vec![0..1, 1..2, 2..3, 3..4]);
    }

    #[test]
    fn corner_sum_order_matters() {
        // (a+b)+(c+d) != ((a+b)+c)+d in fp32 for these values
        let h = f32::EPSILON / 2.0;
        let v = [1.0f32, 0.0, h, h];
        assert_eq!(sum_corners(&v, &[0..4]), 1.0);
        assert_eq!(sum_corners(&v, &[0..2, 2..4]), 1.0 + f32::EPSILON);
        assert_eq!(sum_corners(&v, &[0..1, 1..2, 2..3, 3..4]), 1.0);
    }

    #[test]
    fn rotary_rows_layout() {
        let table: Vec<f32> = (0..4 * ROPE_DIM).map(|i| i as f32).collect();
        let (cos, sin) = rotary_rows(&table, &[[1, 3]]).unwrap();
        assert_eq!(cos.len(), 72);
        assert_eq!(cos[0], 36.0); // row 1 cos[0]
        assert_eq!(cos[18], 108.0); // col 3 cos[0]
        assert_eq!(&cos[..36], &cos[36..]);
        assert_eq!(sin[0], 54.0); // row 1 sin[0] = 36 + 18
        assert!(rotary_rows(&table, &[[4, 0]]).is_err());
    }

    #[test]
    fn bf16_rounding() {
        assert_eq!(bf16_rne(1.0), 0x3f80);
        assert_eq!(bf16_rne(f32::from_bits(0x3f80_8000)), 0x3f80); // tie -> even
        assert_eq!(bf16_rne(f32::from_bits(0x3f81_8000)), 0x3f82);
        assert_eq!(bf16_f32(0x3f80), 1.0);
    }
}
