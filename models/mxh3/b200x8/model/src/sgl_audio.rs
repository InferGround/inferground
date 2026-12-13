//! R1 S3b-2: the MiniMax-H3 audio-VAE decode (`DacAudioVAE.decode` = dec_in_proj + BigVGAN at 32 kHz) on
//! the S3b-1 gated device ops, chained as SGLang 0.5.23 runs it (float32, no autocast):
//!   dec_in_proj      cuDNN conv1d k1 + ATen bias add
//!   conv_pre         weight-normed conv1d k7 + bias
//!   7 levels         ups[i] (weight-normed ConvTranspose1d + bias), then xs = rb0(x); xs += rb1(x);
//!                    xs += rb2(x); xs.div_(3) (ATen: mul by float(1.0 / 3.0))
//!     AMPBlock1      3 x (a1 -> convs1[d] (dilation 1/3/5) -> a2 -> convs2[d]; x = xt.add_(x))
//!     Activation1d   replicate pad (5, 5) -> depthwise conv_transpose (cuDNN, k12, s2) -> mul_(2) ->
//!                    [15:-15] view -> NNC snakebeta (exp(alpha), exp(beta)) -> replicate pad (5, 6) ->
//!                    ATen depthwise conv1d (k12, s2)
//!   activation_post  Activation1d; conv_post (weight-normed, no bias); clamp_(-1, 1)
//! Every cuDNN call replays the engine + knobs SGLang's run used for that layer (`sgl_audio_plans.txt`,
//! cut from the cuDNN ledger by scripts/mxh3/s3/audio_conv_plans.py); the decoder checks each plan's
//! recorded geometry against the layer before using it. Weight norms, filter expansion and exp(alpha /
//! beta) depend only on the weights and are computed once at load (same ATen kernels, same results).
//! English-only code.

use std::collections::BTreeMap;
use std::path::Path;

use crate::safetensors::{StDtype, StFile};
use mxh3_kernels::ops::{DeviceBuf, Ops};
use mxh3_kernels::sgl::{dec, DevPtr};

pub const BATCH: i64 = 2;
pub const LATENT_CH: i64 = 32;
pub const IN_CH: i64 = 2048;
pub const INIT_CH: i64 = 1024;
pub const RATES: [i64; 7] = [5, 5, 2, 2, 2, 2, 2];
pub const UP_KERNELS: [i64; 7] = [9, 9, 4, 4, 4, 4, 4];
pub const RES_KERNELS: [i64; 3] = [3, 7, 11];
pub const RES_DILATIONS: [i64; 3] = [1, 3, 5];
/// Samples per latent frame (product of RATES).
pub const HOP: i64 = 800;
const FILTER: i64 = 12;
const WS_BYTES: usize = 2 << 30;

const PLANS: &str = include_str!("sgl_audio_plans.txt");
/// The longest audio latent the server accepts (15 s: round(362 / 24 * 40)); buffers are sized for it so one
/// decoder serves every length (R3 G1).
pub const MAX_LATENT_LEN: i64 = 603;

/// Buffer element needs of a decode of `latent_len` latents: plain [B, C, L] tensors and the four
/// Activation1d scratch tensors (the same walk as `load`).
fn needs(latent_len: i64) -> (i64, [i64; 4]) {
    let mut need = BATCH * IN_CH * latent_len;
    let mut act_need = [0i64; 4];
    let mut track = |c: i64, l: i64, need: &mut i64| {
        *need = (*need).max(BATCH * c * l);
        let lout = (l + 9) * 2 + FILTER;
        for (slot, n) in act_need.iter_mut().zip([l + 10, lout, 2 * l, 2 * l + 11]) {
            *slot = (*slot).max(BATCH * c * n);
        }
    };
    let (mut ch, mut len) = (INIT_CH, latent_len);
    for (&u, &k) in RATES.iter().zip(UP_KERNELS.iter()) {
        len = (len - 1) * u - 2 * ((k - u) / 2) + k;
        ch /= 2;
        track(ch, len, &mut need);
    }
    (need, act_need)
}

#[derive(Debug, Clone, PartialEq)]
pub struct Plan {
    pub engine: i64,
    pub knobs: String,
    pub geometry: BTreeMap<String, i64>,
}

/// The plan table: layer name -> the recorded plans (engine, knobs, geometry fields), one per audio latent
/// length the ledger covers (R3 G1: every length the server accepts).
pub fn plans() -> Result<BTreeMap<String, Vec<Plan>>, String> {
    let mut out: BTreeMap<String, Vec<Plan>> = BTreeMap::new();
    for line in PLANS.lines().filter(|l| !l.trim().is_empty() && !l.starts_with('#')) {
        let mut it = line.split(' ');
        let name = it.next().unwrap().to_string();
        let (mut engine, mut knobs, mut geometry) = (None, None, BTreeMap::new());
        for f in it {
            let (k, v) = f.split_once('=').ok_or(format!("plan {name}: bad field {f}"))?;
            match k {
                "eng" => engine = Some(v.parse::<i64>().map_err(|e| format!("plan {name} eng: {e}"))?),
                "knobs" => knobs = Some(if v == "-" { String::new() } else { v.to_string() }),
                _ => {
                    geometry.insert(k.to_string(), v.parse::<i64>().map_err(|e| format!("plan {name} {k}: {e}"))?);
                }
            }
        }
        let plan = Plan {
            engine: engine.ok_or(format!("plan {name}: no eng"))?,
            knobs: knobs.ok_or(format!("plan {name}: no knobs"))?,
            geometry,
        };
        let v = out.entry(name.clone()).or_default();
        if v.iter().any(|q| q.geometry == plan.geometry) {
            return Err(format!("plan {name} listed twice for {:?}", plan.geometry));
        }
        v.push(plan);
    }
    Ok(out)
}

/// The audio latent lengths the plan table covers for every layer (the lengths `set_length` accepts).
pub fn covered_lengths() -> Result<Vec<i64>, String> {
    static COVERED: std::sync::OnceLock<Result<Vec<i64>, String>> = std::sync::OnceLock::new();
    COVERED.get_or_init(covered_lengths_uncached).clone()
}

fn covered_lengths_uncached() -> Result<Vec<i64>, String> {
    let t = plans()?;
    let lens = |name: &str| -> Vec<i64> {
        let mut v: Vec<i64> = t.get(name).map(|ps| ps.iter().filter_map(|p| p.geometry.get("len").copied()).collect())
            .unwrap_or_default();
        v.sort();
        v
    };
    Ok(lens("conv.dec_in_proj"))
}

fn plan_for(plans: &BTreeMap<String, Vec<Plan>>, name: &str, geometry: &[(&str, i64)]) -> Result<Plan, String> {
    let all = plans.get(name).ok_or(format!("no cuDNN plan recorded for {name}"))?;
    let len = geometry.iter().find(|(k, _)| *k == "len").map(|(_, v)| *v);
    let p = all.iter().find(|p| p.geometry.get("len").copied() == len)
        .ok_or(format!("no cuDNN plan recorded for {name} at len={len:?}"))?;
    for (k, v) in geometry {
        if p.geometry.get(*k) != Some(v) {
            return Err(format!("plan {name}: recorded {k}={:?}, layer has {v}", p.geometry.get(*k)));
        }
    }
    Ok(p.clone())
}

struct Conv1 {
    name: String,
    w: DeviceBuf,
    b: Option<DeviceBuf>,
    cin: i64,
    cout: i64,
    k: i64,
    dil: i64,
    pad: i64,
    stride: i64,
    transposed: bool,
    len: i64,
    plan: Plan,
}

impl Conv1 {
    fn out_len(&self) -> i64 {
        if self.transposed {
            (self.len - 1) * self.stride - 2 * self.pad + self.k
        } else {
            self.len + 2 * self.pad - self.dil * (self.k - 1)
        }
    }
}

struct Act {
    name: String,
    c: i64,
    len: i64,
    up_w: DeviceBuf,
    lp_w: DeviceBuf,
    alpha: DeviceBuf,
    beta: DeviceBuf,
    plan: Plan,
}

struct AmpBlock {
    convs1: Vec<Conv1>,
    convs2: Vec<Conv1>,
    acts: Vec<Act>,
}

pub struct AudioDecoder<'a> {
    ops: &'a Ops,
    latent_len: i64,
    in_proj: Conv1,
    pre: Conv1,
    ups: Vec<Conv1>,
    blocks: Vec<AmpBlock>,
    post_act: Act,
    post: Conv1,
    ws: DeviceBuf,
    buf: [DeviceBuf; 5],
    act_buf: [DeviceBuf; 4],
    plans: BTreeMap<String, Vec<Plan>>,
}

fn p(b: &DeviceBuf) -> DevPtr {
    b.as_ptr() as DevPtr
}

struct Loader<'a> {
    ops: &'a Ops,
    st: StFile,
    bytes: Vec<u8>,
    plans: BTreeMap<String, Vec<Plan>>,
}

impl Loader<'_> {
    fn host(&self, name: &str) -> Result<(&[u8], Vec<usize>), String> {
        let t = self.st.tensor(name).ok_or(format!("audio VAE has no {name}"))?;
        if t.dtype != StDtype::F32 {
            return Err(format!("{name}: dtype {} (the audio decode is float32)", t.dtype.name()));
        }
        Ok((&self.bytes[self.st.data_start + t.begin..self.st.data_start + t.end], t.shape.clone()))
    }

    fn up(&self, bytes: &[u8]) -> Result<DeviceBuf, String> {
        let b = self.ops.alloc(bytes.len())?;
        self.ops.upload(&b, bytes)?;
        Ok(b)
    }

    /// weight_norm(dim 0) of `<prefix>.weight_v` / `.weight_g` on the device (ATen kernel).
    fn normed(&self, prefix: &str) -> Result<(DeviceBuf, Vec<usize>), String> {
        let (v, shape) = self.host(&format!("{prefix}.weight_v"))?;
        let (g, gshape) = self.host(&format!("{prefix}.weight_g"))?;
        if gshape[0] != shape[0] || gshape.iter().skip(1).any(|&d| d != 1) {
            return Err(format!("{prefix}: weight_g {gshape:?} does not match weight_v {shape:?}"));
        }
        let (vb, gb) = (self.up(v)?, self.up(g)?);
        let w = self.ops.alloc(v.len())?;
        let rows = shape[0] as i64;
        let row = shape[1..].iter().product::<usize>() as i64;
        dec::weight_norm(self.ops.stream_ptr() as DevPtr, p(&w), p(&vb), p(&gb), rows, row)?;
        self.ops.sync()?; // v / g buffers are freed on return
        Ok((w, shape))
    }

    #[allow(clippy::too_many_arguments)]
    fn conv(&self, key: &str, prefix: &str, normed: bool, bias: bool, k: i64, dil: i64, stride: i64, transposed: bool,
            len: i64) -> Result<Conv1, String> {
        let (w, shape) = if normed {
            self.normed(prefix)?
        } else {
            let (bytes, shape) = self.host(&format!("{prefix}.weight"))?;
            (self.up(bytes)?, shape)
        };
        if shape.len() != 3 || shape[2] as i64 != k {
            return Err(format!("{prefix}: weight {shape:?}, expected kernel {k}"));
        }
        let (cin, cout) = if transposed { (shape[0] as i64, shape[1] as i64) } else { (shape[1] as i64, shape[0] as i64) };
        let b = if bias { Some(self.up(self.host(&format!("{prefix}.bias"))?.0)?) } else { None };
        let pad = if transposed { (k - stride) / 2 } else { (k * dil - dil) / 2 };
        let mut geo = vec![("cin", cin), ("cout", cout), ("k", k), ("pad", pad), ("len", len)];
        geo.push(if transposed { ("stride", stride) } else { ("dil", dil) });
        let plan = plan_for(&self.plans, key, &geo)?;
        Ok(Conv1 { name: key.to_string(), w, b, cin, cout, k, dil, pad, stride, transposed, len, plan })
    }

    fn act(&self, key: &str, prefix: &str, c: i64, len: i64) -> Result<Act, String> {
        let s = self.ops.stream_ptr() as DevPtr;
        let expand = |name: &str| -> Result<DeviceBuf, String> {
            let (f, shape) = self.host(name)?;
            if shape != [1, 1, FILTER as usize] {
                return Err(format!("{name}: filter {shape:?}"));
            }
            self.up(&f.repeat(c as usize)) // filter.expand(C, -1, -1) as the conv reads it
        };
        let up_w = expand(&format!("{prefix}.upsample.filter"))?;
        let lp_w = expand(&format!("{prefix}.downsample.lowpass.filter"))?;
        let exp = |name: &str| -> Result<DeviceBuf, String> {
            let (x, shape) = self.host(name)?;
            if shape != [c as usize] {
                return Err(format!("{name}: {shape:?}, expected [{c}]"));
            }
            let xb = self.up(x)?;
            let y = self.ops.alloc(x.len())?;
            dec::exp(s, p(&y), p(&xb), c)?;
            self.ops.sync()?;
            Ok(y)
        };
        let alpha = exp(&format!("{prefix}.act.alpha"))?;
        let beta = exp(&format!("{prefix}.act.beta"))?;
        let plan = plan_for(&self.plans, key, &[("c", c), ("len", len)])?;
        Ok(Act { name: key.to_string(), c, len, up_w, lp_w, alpha, beta, plan })
    }
}

impl<'a> AudioDecoder<'a> {
    /// Loads the decoder of the audio VAE safetensors for latents [2, 32, `latent_len`] (the cuDNN plans
    /// are per shape: a length the ledger did not record fails here).
    pub fn load(ops: &'a Ops, weights: &Path, latent_len: i64) -> Result<Self, String> {
        let bytes = std::fs::read(weights).map_err(|e| format!("{}: {e}", weights.display()))?;
        let st = StFile::parse(&bytes)?;
        let ld = Loader { ops, st, bytes, plans: plans()? };
        let mut len = latent_len;
        let in_proj = ld.conv("conv.dec_in_proj", "dec_in_proj", false, true, 1, 1, 1, false, len)?;
        let pre = ld.conv("conv.conv_pre", "decoder.conv_pre", true, true, 7, 1, 1, false, len)?;
        let (mut ups, mut blocks) = (Vec::new(), Vec::new());
        // per-buffer element needs: plain [B, C, L] tensors, and the four Activation1d scratch tensors
        let mut need = BATCH * IN_CH * len;
        let mut act_need = [0i64; 4];
        let mut track = |c: i64, l: i64, need: &mut i64| {
            *need = (*need).max(BATCH * c * l);
            let lout = (l + 9) * 2 + FILTER;
            for (slot, n) in act_need.iter_mut().zip([l + 10, lout, 2 * l, 2 * l + 11]) {
                *slot = (*slot).max(BATCH * c * n);
            }
        };
        let mut ch = INIT_CH;
        for (i, (&u, &k)) in RATES.iter().zip(UP_KERNELS.iter()).enumerate() {
            let up = ld.conv(&format!("convt.ups{i}"), &format!("decoder.ups.{i}.0"), true, true, k, 1, u, true, len)?;
            len = up.out_len();
            ch = up.cout;
            ups.push(up);
            for (j, (&rk, &_d)) in RES_KERNELS.iter().zip(RES_DILATIONS.iter()).enumerate() {
                let r = i * RES_KERNELS.len() + j;
                let base = format!("decoder.resblocks.{r}");
                let mut b = AmpBlock { convs1: Vec::new(), convs2: Vec::new(), acts: Vec::new() };
                for (d, &dil) in RES_DILATIONS.iter().enumerate() {
                    b.convs1.push(ld.conv(&format!("conv.{base}.convs1.{d}"), &format!("{base}.convs1.{d}"), true, true,
                                          rk, dil, 1, false, len)?);
                    b.convs2.push(ld.conv(&format!("conv.{base}.convs2.{d}"), &format!("{base}.convs2.{d}"), true, true,
                                          rk, 1, 1, false, len)?);
                }
                for a in 0..2 * RES_DILATIONS.len() {
                    b.acts.push(ld.act(&format!("up.{base}.activations.{a}"), &format!("{base}.activations.{a}"), ch, len)?);
                }
                blocks.push(b);
            }
            track(ch, len, &mut need);
        }
        let post_act = ld.act("up.decoder.activation_post", "decoder.activation_post", ch, len)?;
        let post = ld.conv("conv.conv_post", "decoder.conv_post", true, false, 7, 1, 1, false, len)?;
        if len != latent_len * HOP || post.cout != 1 {
            return Err(format!("decoder ends at {len} samples x {} channels", post.cout));
        }
        // sized for the longest accepted latent too, so set_length never reallocates
        let (need_max, act_max) = needs(MAX_LATENT_LEN.max(latent_len));
        let need = need.max(need_max);
        let act_need = [0, 1, 2, 3].map(|i| act_need[i].max(act_max[i]));
        let a = |n: i64| ops.alloc((n * 4) as usize);
        let buf = [a(need)?, a(need)?, a(need)?, a(need)?, a(need)?];
        let act_buf = [a(act_need[0])?, a(act_need[1])?, a(act_need[2])?, a(act_need[3])?];
        let ws = ops.alloc(WS_BYTES)?;
        let plans = ld.plans;
        Ok(AudioDecoder { ops, latent_len, in_proj, pre, ups, blocks, post_act, post, ws, buf, act_buf, plans })
    }

    pub fn latent_len(&self) -> i64 {
        self.latent_len
    }

    /// Re-targets every layer at latents [2, 32, `latent_len`]: each layer's length and the cuDNN plan SGLang
    /// executed at that length (R3 G1). A length the plan table does not cover fails, leaving the decoder at
    /// its previous length.
    pub fn set_length(&mut self, latent_len: i64) -> Result<(), String> {
        if latent_len == self.latent_len {
            return Ok(());
        }
        if latent_len < 1 || latent_len > MAX_LATENT_LEN {
            return Err(format!("audio latent length {latent_len} outside 1..={MAX_LATENT_LEN}"));
        }
        let t = &self.plans;
        let conv_plan = |c: &Conv1, len: i64| -> Result<Plan, String> {
            let mut geo = vec![("cin", c.cin), ("cout", c.cout), ("k", c.k), ("pad", c.pad), ("len", len)];
            geo.push(if c.transposed { ("stride", c.stride) } else { ("dil", c.dil) });
            plan_for(t, &c.name, &geo)
        };
        // resolve every plan first, then commit (no half-switched decoder on failure)
        let mut len = latent_len;
        let mut conv_new: Vec<(i64, Plan)> = Vec::new();
        let mut act_new: Vec<(i64, Plan)> = Vec::new();
        conv_new.push((len, conv_plan(&self.in_proj, len)?));
        conv_new.push((len, conv_plan(&self.pre, len)?));
        let k = RES_KERNELS.len();
        for (i, up) in self.ups.iter().enumerate() {
            conv_new.push((len, conv_plan(up, len)?));
            len = if up.transposed { (len - 1) * up.stride - 2 * up.pad + up.k } else { len };
            for b in &self.blocks[i * k..(i + 1) * k] {
                for c in b.convs1.iter().chain(b.convs2.iter()) {
                    conv_new.push((len, conv_plan(c, len)?));
                }
                for a in &b.acts {
                    act_new.push((len, plan_for(t, &a.name, &[("c", a.c), ("len", len)])?));
                }
            }
        }
        act_new.push((len, plan_for(t, &self.post_act.name, &[("c", self.post_act.c), ("len", len)])?));
        conv_new.push((len, conv_plan(&self.post, len)?));
        if len != latent_len * HOP {
            return Err(format!("decoder ends at {len} samples for {latent_len} latents"));
        }
        let mut ci = conv_new.into_iter();
        let mut ai = act_new.into_iter();
        let mut set_c = |c: &mut Conv1| {
            let (l, p) = ci.next().unwrap();
            c.len = l;
            c.plan = p;
        };
        set_c(&mut self.in_proj);
        set_c(&mut self.pre);
        for (i, up) in self.ups.iter_mut().enumerate() {
            set_c(up);
            for b in &mut self.blocks[i * k..(i + 1) * k] {
                for c in b.convs1.iter_mut().chain(b.convs2.iter_mut()) {
                    set_c(c);
                }
                for a in &mut b.acts {
                    let (l, p) = ai.next().unwrap();
                    a.len = l;
                    a.plan = p;
                }
            }
        }
        let (l, p) = ai.next().unwrap();
        self.post_act.len = l;
        self.post_act.plan = p;
        set_c(&mut self.post);
        self.latent_len = latent_len;
        Ok(())
    }

    fn st(&self) -> DevPtr {
        self.ops.stream_ptr() as DevPtr
    }

    /// Every eng-1 (FFT_TILING / multi-stream family) convolution, for the replay self-check.
    pub fn eng1_layers(&self) -> Vec<String> {
        let mut all: Vec<&Conv1> = vec![&self.in_proj, &self.pre];
        all.extend(self.ups.iter());
        for b in &self.blocks {
            all.extend(b.convs1.iter().chain(b.convs2.iter()));
        }
        all.push(&self.post);
        all.iter().filter(|c| c.plan.engine == 1).map(|c| c.name.clone()).collect()
    }

    /// cuDNN call + bias of one layer: `x` [B, cin, len] -> `y` [B, cout, out_len] (both contiguous).
    fn conv(&self, c: &Conv1, x: DevPtr, y: DevPtr) -> Result<(), String> {
        let lout = c.out_len();
        let (xd, wd, yd, op) = if c.transposed {
            ([BATCH, c.cout, 1, lout], [c.cin, c.cout, 1, c.k], [BATCH, c.cin, 1, c.len], 1)
        } else {
            ([BATCH, c.cin, 1, c.len], [c.cout, c.cin, 1, c.k], [BATCH, c.cout, 1, lout], 0)
        };
        let contig = |d: &[i64; 4]| [d[1] * d[2] * d[3], d[2] * d[3], d[3], 1];
        let (xs, ws_, ys) = (contig(&xd), contig(&wd), contig(&yd));
        let conv = dec::Conv {
            op,
            dtype: 0,
            x: (&xd, &xs),
            w: (&wd, &ws_),
            y: (&yd, &ys),
            pad: &[0, c.pad],
            stride: &[1, c.stride],
            dilation: &[1, c.dil],
            engine: c.plan.engine,
            knobs: &c.plan.knobs,
        };
        // forward: x = input, y = output; backward-data (transposed): x = dx = output, y = dy = input
        let (xp, yp) = if c.transposed { (y, x) } else { (x, y) };
        dec::conv(self.st(), &conv, xp, p(&c.w), yp, p(&self.ws), WS_BYTES as i64).map_err(|e| format!("{}: {e}", c.name))?;
        if let Some(b) = &c.b {
            dec::add_channel(self.st(), y, y, p(b), BATCH * c.cout * lout, c.cout, lout)?;
        }
        Ok(())
    }

    /// Activation1d: `x` [B, C, L] -> `out` [B, C, L] (contiguous, may not alias `x`).
    fn act(&self, a: &Act, x: DevPtr, out: DevPtr) -> Result<(), String> {
        let s = self.st();
        let (c, l) = (a.c, a.len);
        let [padded, full, snake, padded2] = &self.act_buf;
        dec::replication_pad1d(s, p(padded), x, BATCH * c, l, l, 5, 5)?;
        let lp = l + 10;
        let lout = (lp - 1) * 2 + FILTER;
        let (xd, wd, yd) = ([BATCH, c, 1, lout], [c, 1, 1, FILTER], [BATCH, c, 1, lp]);
        let contig = |d: &[i64; 4]| [d[1] * d[2] * d[3], d[2] * d[3], d[3], 1];
        let (xs, ws_, ys) = (contig(&xd), contig(&wd), contig(&yd));
        let conv = dec::Conv {
            op: 1,
            dtype: 0,
            x: (&xd, &xs),
            w: (&wd, &ws_),
            y: (&yd, &ys),
            pad: &[0, 0],
            stride: &[1, 2],
            dilation: &[1, 1],
            engine: a.plan.engine,
            knobs: &a.plan.knobs,
        };
        dec::conv(s, &conv, p(full), p(&a.up_w), p(padded), p(&self.ws), WS_BYTES as i64)
            .map_err(|e| format!("{}: {e}", a.name))?;
        dec::mul_scalar(s, p(full), p(full), BATCH * c * lout, 2.0)?;
        let view = unsafe { (full.as_ptr() as *mut f32).add(15) as DevPtr }; // x[..., 15:-15]
        dec::snakebeta(s, view, p(&a.alpha), p(&a.beta), p(snake), BATCH, c, 2 * l, lout)?;
        dec::replication_pad1d(s, p(padded2), p(snake), BATCH * c, 2 * l, 2 * l, 5, 6)?;
        dec::depthwise_conv1d(s, out, p(padded2), p(&a.lp_w), BATCH, c, 2 * l + 11, FILTER, 2)
    }

    /// AMPBlock1 on `x` (left untouched) into `cur`; `t1`, `t2` scratch.
    fn amp(&self, b: &AmpBlock, x: DevPtr, cur: DevPtr, t1: DevPtr, t2: DevPtr) -> Result<(), String> {
        let s = self.st();
        for d in 0..b.convs1.len() {
            let input = if d == 0 { x } else { cur };
            self.act(&b.acts[2 * d], input, t1)?;
            self.conv(&b.convs1[d], t1, t2)?;
            self.act(&b.acts[2 * d + 1], t2, t1)?;
            self.conv(&b.convs2[d], t1, t2)?;
            let n = BATCH * b.convs2[d].cout * b.convs2[d].len;
            dec::add(s, cur, t2, input, n)?; // x = xt.add_(x)
        }
        Ok(())
    }

    /// `z` [2, 32, latent_len] f32 contiguous -> `out` [2, 1, latent_len * 800] f32 (the clamped waveform).
    pub fn decode(&self, z: DevPtr, out: DevPtr) -> Result<(), String> {
        let s = self.st();
        let [x, xs, cur, t1, t2] = &self.buf;
        self.conv(&self.in_proj, z, p(t1))?;
        self.conv(&self.pre, p(t1), p(x))?;
        let k = RES_KERNELS.len();
        for (i, up) in self.ups.iter().enumerate() {
            self.conv(up, p(x), p(t1))?;
            // x <- ups(x): keep the upsampled tensor in `x` for the three blocks
            let n = BATCH * up.cout * up.out_len();
            dec::permute_copy_f32(s, p(x), p(t1), &[n], &[1])?;
            self.amp(&self.blocks[i * k], p(x), p(xs), p(t1), p(t2))?;
            for j in 1..k {
                self.amp(&self.blocks[i * k + j], p(x), p(cur), p(t1), p(t2))?;
                dec::add(s, p(xs), p(xs), p(cur), n)?; // xs += rb_j(x)
            }
            // xs.div_(3): ATen multiplies by the CPU scalar's reciprocal static_cast<float>(1.0 / 3.0)
            dec::mul_scalar(s, p(x), p(xs), n, (1.0f64 / k as f64) as f32)?;
        }
        self.act(&self.post_act, p(x), p(t1))?;
        self.conv(&self.post, p(t1), out)?;
        dec::clamp(s, out, BATCH * self.latent_len * HOP, -1.0, 1.0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn plan_table_covers_every_layer() {
        let t = plans().unwrap();
        assert_eq!(t.len(), 263);
        let at207 = |name: &str| t[name].iter().find(|p| p.geometry["len"] == 207).unwrap().clone();
        assert_eq!(at207("conv.dec_in_proj").engine, 28);
        assert_eq!(at207("conv.dec_in_proj").knobs, "TILE_SIZE=2,USE_TEX=0");
        // every layer has a plan at every covered length
        let lens = covered_lengths().unwrap();
        assert!(lens.contains(&207));
        assert!(t.values().all(|v| v.len() == lens.len()), "a layer misses a covered length");
        let convs = t.keys().filter(|k| k.starts_with("conv.")).count();
        let ups = t.keys().filter(|k| k.starts_with("up.")).count();
        let convt = t.keys().filter(|k| k.starts_with("convt.")).count();
        assert_eq!((convs, convt, ups), (129, 7, 127));
    }

    #[test]
    fn plans_match_the_architecture() {
        for l0 in covered_lengths().unwrap() {
            plans_match_the_architecture_at(l0);
        }
    }

    fn plans_match_the_architecture_at(l0: i64) {
        let t = plans().unwrap();
        let mut len = l0;
        let chk = |name: &str, geo: &[(&str, i64)]| plan_for(&t, name, geo).unwrap_or_else(|e| panic!("{e}"));
        chk("conv.dec_in_proj", &[("cin", 32), ("cout", 2048), ("k", 1), ("pad", 0), ("len", len), ("dil", 1)]);
        chk("conv.conv_pre", &[("cin", 2048), ("cout", 1024), ("k", 7), ("pad", 3), ("len", len), ("dil", 1)]);
        let mut ch = INIT_CH;
        let mut seen = 2;
        for i in 0..RATES.len() {
            let (u, k) = (RATES[i], UP_KERNELS[i]);
            let pad = (k - u) / 2;
            chk(&format!("convt.ups{i}"), &[("cin", ch), ("cout", ch / 2), ("k", k), ("pad", pad), ("len", len), ("stride", u)]);
            len = (len - 1) * u - 2 * pad + k;
            ch /= 2;
            seen += 1;
            for (j, &rk) in RES_KERNELS.iter().enumerate() {
                let base = format!("decoder.resblocks.{}", i * 3 + j);
                for (d, &dil) in RES_DILATIONS.iter().enumerate() {
                    chk(&format!("conv.{base}.convs1.{d}"),
                        &[("cin", ch), ("cout", ch), ("k", rk), ("pad", (rk * dil - dil) / 2), ("len", len), ("dil", dil)]);
                    chk(&format!("conv.{base}.convs2.{d}"),
                        &[("cin", ch), ("cout", ch), ("k", rk), ("pad", (rk - 1) / 2), ("len", len), ("dil", 1)]);
                }
                for a in 0..6 {
                    chk(&format!("up.{base}.activations.{a}"), &[("c", ch), ("len", len)]);
                }
                seen += 12;
            }
        }
        chk("up.decoder.activation_post", &[("c", ch), ("len", len)]);
        chk("conv.conv_post", &[("cin", ch), ("cout", 1), ("k", 7), ("pad", 3), ("len", len), ("dil", 1)]);
        assert_eq!(seen + 2, t.len());
        assert_eq!(len, l0 * HOP);
    }

    #[test]
    fn plan_table_covers_every_accepted_duration() {
        // R3 G1 / K0: the 16 frame counts 17n + 5 in [107, 362] (4..15 s at 24 fps) -> round(F / 24 * 40)
        let want: Vec<i64> = (6..=21).map(|n| 17 * n + 5).map(|f| (f as f64 / 24.0 * 40.0).round() as i64).collect();
        assert_eq!(covered_lengths().unwrap(), want);
        assert_eq!(*want.last().unwrap(), MAX_LATENT_LEN);
    }

    #[test]
    fn buffers_for_the_longest_latent_cover_every_length() {
        let (n_max, a_max) = needs(MAX_LATENT_LEN);
        for l in 1..=MAX_LATENT_LEN {
            let (n, a) = needs(l);
            assert!(n <= n_max && (0..4).all(|i| a[i] <= a_max[i]), "len {l}");
        }
    }

    #[test]
    fn hop_is_the_product_of_the_rates() {
        assert_eq!(RATES.iter().product::<i64>(), HOP);
    }
}
