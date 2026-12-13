//! R3 G8a A2: the MiniMax-H3 reference-audio encode (SGLang 0.5.23 `minimax_h3_encode_reference_audio_rows`,
//! reference_encoding.py:340-405: `preprocess` -> `encoder` -> `pre_block` -> `mean_proj`, then the host
//! normalisation) bit for bit, float32 under `_AudioVAEDeterminismContext` (cuDNN off, TF32 off, math SDPA only).
//! The device ops are torch 2.14.1's own:
//!   conv1d     ATen's cuDNN-off fallbacks (ConvolutionMM2d / slow_conv_dilated2d): output = bias (broadcast copy),
//!              then per batch element im2col (skipped for k 1 / stride 1 / pad 0) and
//!              cublasSgemm('n', 'n', Lout, Cout, Cin * K, 1, columns, Lout, weight, Cin * K, 1, out_b, Lout)
//!   Snake      x + (alpha + 1e-9).reciprocal() * sin(alpha * x).pow(2): one ATen kernel per op; the reciprocal
//!              depends only on alpha and is computed once at load with the same kernels
//!   pre_block  AttnProjection(2048 -> 32, 8 heads): layer norms, cuBLASLt addmm linears, math SDPA (q, k^T
//!              times sqrt(scale) = 0.25, bmm, causal 0 / -inf mask add, _safe_softmax, bmm; the T = 1 attn @ v is
//!              torch's Triton outer-product kernel), mean over heads, adaptive_avg_pool1d(256 -> 32), proj,
//!              residual, GeGLU MLP (gelu tanh), residual
//!   mean_proj  conv1d k1 on the [2, 32, T] transpose
//!   rows       host: [2, T, 32], (x - mean) / std in float32 (the CPU sub_ / div_ SGLang runs), [2T, 32]
//! Weight norms run once at load (ATen weight_norm kernel; SGLang recomputes the same values every call).
//! Every module-level output can be tapped (and overwritten, for the gate's layer-by-layer mode) in the order
//! SGLang's forward hooks fire. English-only code.

use std::path::Path;

pub const BATCH: i64 = 2;
pub const SAMPLE_RATE: i64 = 32_000;
/// Samples per latent frame (product of STRIDES).
pub const HOP: i64 = 800;
pub const D_MODEL: i64 = 64;
pub const STRIDES: [i64; 5] = [2, 4, 4, 5, 5];
pub const DILATIONS: [i64; 3] = [1, 3, 9];
pub const ENC_CH: i64 = 2048;
pub const LATENT: i64 = 32;
pub const HEADS: i64 = 8;
pub const HEAD_DIM: i64 = 256;
pub const MLP_HIDDEN: i64 = 64;
pub const LN_EPS: f32 = 1e-5;
/// The longest reference audio the server encodes, in latent frames (H0b coverage: T = 1..=604).
pub const MAX_T: i64 = 604;
/// Largest per-batch im2col buffer of the encoder, per latent frame (64 ch x k7 x 800 samples).
const COLS_PER_T: i64 = 64 * 7 * 800;
/// Largest [2, C, L] activation of the encoder, per latent frame.
const ACT_PER_T: i64 = BATCH * 64 * 800;

/// torch's cublasAdjustLdLevel3 (CUDABlas.cpp): the leading dimensions torch passes for degenerate shapes.
pub fn adjust_ld(transa: bool, transb: bool, m: i64, n: i64, k: i64, ld: (i64, i64, i64)) -> (i64, i64, i64) {
    let (mut lda, mut ldb, mut ldc) = ld;
    if n <= 1 {
        ldc = m.max(1);
    }
    if transa {
        if m <= 1 {
            lda = k.max(1);
        }
    } else if k <= 1 {
        lda = m.max(1);
    }
    if transb {
        if k <= 1 {
            ldb = n.max(1);
        }
    } else if n <= 1 {
        ldb = k.max(1);
    }
    (lda, ldb, ldc)
}

/// `DacAudioVAE.preprocess`: right zero pad of the [2, n] waveform to a multiple of HOP. Returns the padded
/// waveform and T.
pub fn preprocess(wave: &[f32], n: usize) -> Result<(Vec<f32>, i64), String> {
    if wave.len() != BATCH as usize * n || n == 0 {
        return Err(format!("audio encode: {} samples for a [2, {n}] waveform", wave.len()));
    }
    let t = (n as i64 + HOP - 1) / HOP;
    if t > MAX_T {
        return Err(format!("audio encode: {t} latent frames, the encoder takes at most {MAX_T}"));
    }
    let padded = (t * HOP) as usize;
    let mut out = vec![0f32; BATCH as usize * padded];
    for b in 0..BATCH as usize {
        out[b * padded..b * padded + n].copy_from_slice(&wave[b * n..(b + 1) * n]);
    }
    Ok((out, t))
}

/// latents_mean / latents_std of the audio VAE config as torch.tensor builds them (float32).
pub fn latent_stats(config_json: &Path) -> Result<(Vec<f32>, Vec<f32>), String> {
    let raw = std::fs::read_to_string(config_json).map_err(|e| format!("{}: {e}", config_json.display()))?;
    let field = |key: &str| -> Result<Vec<f32>, String> {
        let at = raw.find(&format!("\"{key}\"")).ok_or(format!("{}: no {key}", config_json.display()))?;
        let open = at + raw[at..].find('[').ok_or(format!("{key}: no list"))?;
        let close = open + raw[open..].find(']').ok_or(format!("{key}: unterminated list"))?;
        raw[open + 1..close].split(',').map(|v| v.trim().parse::<f64>().map(|x| x as f32)
            .map_err(|e| format!("{key}: {e}"))).collect()
    };
    let (m, s) = (field("latents_mean")?, field("latents_std")?);
    if m.len() != LATENT as usize || s.len() != LATENT as usize {
        return Err(format!("latent stats: {} / {} values, want {LATENT}", m.len(), s.len()));
    }
    Ok((m, s))
}

/// The host tail: mean_proj output [2, 32, T] -> transpose to [2, T, 32] -> (x - mean) / std (float32) -> rows
/// [2T, 32] (row-major).
pub fn rows(latent: &[f32], t: usize, mean: &[f32], std: &[f32]) -> Result<Vec<f32>, String> {
    let c = LATENT as usize;
    if latent.len() != BATCH as usize * c * t || mean.len() != c || std.len() != c {
        return Err(format!("audio rows: latent {} for T = {t}", latent.len()));
    }
    let mut out = vec![0f32; latent.len()];
    for b in 0..BATCH as usize {
        for ch in 0..c {
            for i in 0..t {
                out[(b * t + i) * c + ch] = (latent[(b * c + ch) * t + i] - mean[ch]) / std[ch];
            }
        }
    }
    Ok(out)
}

/// The H0b probe's checksum of a float32 tensor: the int32 view summed as int64, and the sum weighted by
/// (index % 1000003 + 1).
pub fn checksum(x: &[f32]) -> [i64; 2] {
    let (mut s, mut w) = (0i64, 0i64);
    for (i, v) in x.iter().enumerate() {
        let b = v.to_bits() as i32 as i64;
        s = s.wrapping_add(b);
        w = w.wrapping_add(b.wrapping_mul((i as i64) % 1_000_003 + 1));
    }
    [s, w]
}

/// One module-level output in SGLang's hook order: torch module name, logical sizes and the element strides of
/// the device buffer holding it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TapSpec {
    pub name: String,
    pub sizes: Vec<i64>,
    pub strides: Vec<i64>,
}

fn dense(sizes: &[i64]) -> Vec<i64> {
    let mut st = vec![1i64; sizes.len()];
    for i in (0..sizes.len().saturating_sub(1)).rev() {
        st[i] = st[i + 1] * sizes[i + 1];
    }
    st
}

/// The tap sequence of an encode of T latent frames (shared by the device encoder and the rehearsal checks).
pub fn tap_plan(t: i64) -> Vec<TapSpec> {
    let mut v = Vec::new();
    let mut push = |name: String, sizes: Vec<i64>| {
        let strides = dense(&sizes);
        v.push(TapSpec { name, sizes, strides });
    };
    let (mut c, mut l) = (D_MODEL, HOP * t);
    push("encoder.block.0".into(), vec![BATCH, c, l]);
    for (i, &s) in STRIDES.iter().enumerate() {
        let blk = format!("encoder.block.{}", i + 1);
        for r in 0..DILATIONS.len() {
            for j in 0..4 {
                push(format!("{blk}.block.{r}.block.{j}"), vec![BATCH, c, l]);
            }
            push(format!("{blk}.block.{r}"), vec![BATCH, c, l]);
        }
        push(format!("{blk}.block.3"), vec![BATCH, c, l]);
        c *= 2;
        l /= s;
        push(format!("{blk}.block.4"), vec![BATCH, c, l]);
    }
    push("encoder.block.6".into(), vec![BATCH, c, l]);
    push("encoder.block.7".into(), vec![BATCH, ENC_CH, t]);
    push("pre_block.norm3".into(), vec![BATCH, t, ENC_CH]);
    push("pre_block.proj".into(), vec![BATCH, t, LATENT]);
    push("pre_block.norm1".into(), vec![BATCH, t, ENC_CH]);
    v.push(TapSpec { name: "pre_block.attn.attn".into(), sizes: vec![BATCH, t, HEADS, HEAD_DIM],
                     strides: vec![HEADS * t * HEAD_DIM, HEAD_DIM, t * HEAD_DIM, 1] });
    let mut push = |name: &str, sizes: Vec<i64>| {
        let strides = dense(&sizes);
        v.push(TapSpec { name: name.into(), sizes, strides });
    };
    push("pre_block.attn.proj", vec![BATCH, t, LATENT]);
    push("pre_block.norm2", vec![BATCH, t, LATENT]);
    push("pre_block.mlp.norm", vec![BATCH, t, LATENT]);
    push("pre_block.mlp.w0", vec![BATCH, t, MLP_HIDDEN]);
    push("pre_block.mlp.act", vec![BATCH, t, MLP_HIDDEN]);
    push("pre_block.mlp.w1", vec![BATCH, t, MLP_HIDDEN]);
    push("pre_block.mlp.w2", vec![BATCH, t, LATENT]);
    push("pre_block", vec![BATCH, t, LATENT]);
    push("mean_proj", vec![BATCH, LATENT, t]);
    v
}

/// Every weight the encode reads: (safetensors name, shape).
pub fn weight_names() -> Vec<(String, Vec<usize>)> {
    let mut v: Vec<(String, Vec<usize>)> = Vec::new();
    let mut wn = |p: &str, cout: i64, cin: i64, k: i64| {
        v.push((format!("{p}.weight_v"), vec![cout as usize, cin as usize, k as usize]));
        v.push((format!("{p}.weight_g"), vec![cout as usize, 1, 1]));
        v.push((format!("{p}.bias"), vec![cout as usize]));
    };
    wn("encoder.block.0", D_MODEL, 1, 7);
    let mut c = D_MODEL;
    let mut alphas = Vec::new();
    for (i, &s) in STRIDES.iter().enumerate() {
        let blk = format!("encoder.block.{}", i + 1);
        for r in 0..DILATIONS.len() {
            alphas.push((format!("{blk}.block.{r}.block.0.alpha"), c));
            wn(&format!("{blk}.block.{r}.block.1"), c, c, 7);
            alphas.push((format!("{blk}.block.{r}.block.2.alpha"), c));
            wn(&format!("{blk}.block.{r}.block.3"), c, c, 1);
        }
        alphas.push((format!("{blk}.block.3.alpha"), c));
        wn(&format!("{blk}.block.4"), 2 * c, c, 2 * s);
        c *= 2;
    }
    alphas.push(("encoder.block.6.alpha".into(), c));
    wn("encoder.block.7", ENC_CH, c, 3);
    for (n, ch) in alphas {
        v.push((n, vec![1, ch as usize, 1]));
    }
    let e = ENC_CH as usize;
    let l = LATENT as usize;
    let h = MLP_HIDDEN as usize;
    for (n, s) in [("pre_block.norm1.weight", vec![e]), ("pre_block.norm1.bias", vec![e]),
                   ("pre_block.norm3.weight", vec![e]), ("pre_block.norm3.bias", vec![e]),
                   ("pre_block.proj.weight", vec![l, e]), ("pre_block.proj.bias", vec![l]),
                   ("pre_block.attn.qkv.weight", vec![3 * e, e]), ("pre_block.attn.q_bias", vec![e]),
                   ("pre_block.attn.zero_k_bias", vec![e]), ("pre_block.attn.v_bias", vec![e]),
                   ("pre_block.attn.proj.weight", vec![l, l]), ("pre_block.attn.proj.bias", vec![l]),
                   ("pre_block.norm2.weight", vec![l]), ("pre_block.norm2.bias", vec![l]),
                   ("pre_block.mlp.norm.weight", vec![l]), ("pre_block.mlp.norm.bias", vec![l]),
                   ("pre_block.mlp.w0.weight", vec![h, l]), ("pre_block.mlp.w0.bias", vec![h]),
                   ("pre_block.mlp.w1.weight", vec![h, l]), ("pre_block.mlp.w1.bias", vec![h]),
                   ("pre_block.mlp.w2.weight", vec![l, h]), ("pre_block.mlp.w2.bias", vec![l]),
                   ("mean_proj.weight", vec![l, l, 1]), ("mean_proj.bias", vec![l])] {
        v.push((n.to_string(), s));
    }
    v
}

/// Checks every weight name, dtype (float32) and shape of the audio VAE safetensors (CPU; the rehearsal).
pub fn check_weights(weights: &Path) -> Vec<String> {
    let bytes = match std::fs::read(weights) {
        Ok(b) => b,
        Err(e) => return vec![format!("{}: {e}", weights.display())],
    };
    let st = match crate::safetensors::StFile::parse(&bytes) {
        Ok(s) => s,
        Err(e) => return vec![e],
    };
    let mut bad = Vec::new();
    for (name, shape) in weight_names() {
        match st.tensor(&name) {
            None => bad.push(format!("audio VAE has no {name}")),
            Some(t) if t.dtype != crate::safetensors::StDtype::F32 || t.shape != shape => {
                bad.push(format!("{name}: {} {:?}, want f32 {shape:?}", t.dtype.name(), t.shape))
            }
            _ => {}
        }
    }
    bad
}

#[cfg(feature = "sgl-gate")]
pub mod device {
    use super::*;
    use crate::safetensors::{StDtype, StFile};
    use mxh3_kernels::ops::{DeviceBuf, Ops};
    use mxh3_kernels::sgl::{aenc, dec, DevPtr, Sgl};

    fn p(b: &DeviceBuf) -> DevPtr {
        b.as_ptr() as DevPtr
    }

    fn at(b: &DeviceBuf, elems: i64) -> DevPtr {
        unsafe { (b.as_ptr() as *mut f32).add(elems as usize) as DevPtr }
    }

    /// A tapped output: its spec and the device pointer of element [0, ..].
    pub struct Tap<'s> {
        pub spec: &'s TapSpec,
        pub ptr: DevPtr,
    }

    impl Tap<'_> {
        /// Elements spanned in the buffer (max offset + 1).
        pub fn span(&self) -> usize {
            1 + self.spec.sizes.iter().zip(&self.spec.strides).map(|(s, st)| (s - 1) * st).sum::<i64>() as usize
        }
    }

    pub type TapFn<'f> = &'f mut dyn FnMut(&Tap) -> Result<(), String>;

    struct Conv {
        w: DeviceBuf,
        b: DeviceBuf,
        cin: i64,
        cout: i64,
        k: i64,
        dil: i64,
        pad: i64,
        stride: i64,
    }

    impl Conv {
        fn out_len(&self, lin: i64) -> i64 {
            (lin + 2 * self.pad - self.dil * (self.k - 1) - 1) / self.stride + 1
        }
        fn needs_cols(&self) -> bool {
            self.k != 1 || self.stride != 1 || self.pad != 0 || self.dil != 1
        }
    }

    struct Snake {
        alpha: DeviceBuf,
        recip: DeviceBuf,
        c: i64,
    }

    struct Ru {
        s0: Snake,
        c1: Conv,
        s2: Snake,
        c3: Conv,
    }

    struct Block {
        rus: Vec<Ru>,
        snake: Snake,
        down: Conv,
    }

    struct Lin {
        w: DeviceBuf,
        b: DeviceBuf,
        n: i64,
        k: i64,
    }

    struct Ln {
        w: DeviceBuf,
        b: DeviceBuf,
        n: i64,
    }

    struct Loader<'a, 'b> {
        ops: &'a Ops,
        st: StFile,
        bytes: &'b [u8],
    }

    impl Loader<'_, '_> {
        fn host(&self, name: &str, shape: &[usize]) -> Result<&[u8], String> {
            let t = self.st.tensor(name).ok_or(format!("audio VAE has no {name}"))?;
            if t.dtype != StDtype::F32 || t.shape != shape {
                return Err(format!("{name}: {} {:?}, want f32 {shape:?}", t.dtype.name(), t.shape));
            }
            Ok(&self.bytes[self.st.data_start + t.begin..self.st.data_start + t.end])
        }
        fn up(&self, bytes: &[u8]) -> Result<DeviceBuf, String> {
            let b = self.ops.alloc(bytes.len())?;
            self.ops.upload(&b, bytes)?;
            Ok(b)
        }
        fn s(&self) -> DevPtr {
            self.ops.stream_ptr() as DevPtr
        }
        #[allow(clippy::too_many_arguments)]
        fn conv(&self, prefix: &str, cin: i64, cout: i64, k: i64, dil: i64, pad: i64, stride: i64)
                -> Result<Conv, String> {
            let shape = [cout as usize, cin as usize, k as usize];
            let v = self.up(self.host(&format!("{prefix}.weight_v"), &shape)?)?;
            let g = self.up(self.host(&format!("{prefix}.weight_g"), &[cout as usize, 1, 1])?)?;
            let w = self.ops.alloc((cout * cin * k * 4) as usize)?;
            dec::weight_norm(self.s(), p(&w), p(&v), p(&g), cout, cin * k)?;
            self.ops.sync()?; // v / g are freed on return
            let b = self.up(self.host(&format!("{prefix}.bias"), &[cout as usize])?)?;
            Ok(Conv { w, b, cin, cout, k, dil, pad, stride })
        }
        fn snake(&self, prefix: &str, c: i64) -> Result<Snake, String> {
            let alpha = self.up(self.host(&format!("{prefix}.alpha"), &[1, c as usize, 1])?)?;
            let tmp = self.ops.alloc((c * 4) as usize)?;
            let recip = self.ops.alloc((c * 4) as usize)?;
            // (alpha + 1e-9).reciprocal(): the Python float is a double scalar, cast to the float opmath
            aenc::add_scalar(self.s(), p(&tmp), p(&alpha), c, 1e-9f64 as f32)?;
            aenc::reciprocal(self.s(), p(&recip), p(&tmp), c)?;
            self.ops.sync()?;
            Ok(Snake { alpha, recip, c })
        }
        fn lin(&self, prefix: &str, n: i64, k: i64) -> Result<Lin, String> {
            let w = self.up(self.host(&format!("{prefix}.weight"), &[n as usize, k as usize])?)?;
            let b = self.up(self.host(&format!("{prefix}.bias"), &[n as usize])?)?;
            Ok(Lin { w, b, n, k })
        }
        fn ln(&self, prefix: &str, n: i64) -> Result<Ln, String> {
            let w = self.up(self.host(&format!("{prefix}.weight"), &[n as usize])?)?;
            let b = self.up(self.host(&format!("{prefix}.bias"), &[n as usize])?)?;
            Ok(Ln { w, b, n })
        }
    }

    pub struct AudioEncoder<'a> {
        ops: &'a Ops,
        sgl: &'a Sgl,
        max_t: i64,
        conv0: Conv,
        blocks: Vec<Block>,
        snake6: Snake,
        conv7: Conv,
        norm1: Ln,
        norm3: Ln,
        proj: Lin,
        qkv: Lin,
        attn_proj: Lin,
        norm2: Ln,
        mlp_norm: Ln,
        w0: Lin,
        w1: Lin,
        w2: Lin,
        mean_proj: Conv,
        wave: DeviceBuf,
        act: [DeviceBuf; 3],
        cols: DeviceBuf,
        xc: DeviceBuf,
        hln: DeviceBuf,
        qkvo: DeviceBuf,
        q: DeviceBuf,
        k: DeviceBuf,
        v: DeviceBuf,
        scores: DeviceBuf,
        probs: DeviceBuf,
        o: DeviceBuf,
        mh: DeviceBuf,
        pool: DeviceBuf,
        small: [DeviceBuf; 7],
        g0: DeviceBuf,
        g1: DeviceBuf,
        zc: DeviceBuf,
        lat: DeviceBuf,
        mask: DeviceBuf,
        t: i64,
    }

    impl<'a> AudioEncoder<'a> {
        /// Loads the encode path of the audio VAE safetensors, buffers sized for up to `max_t` latent frames.
        pub fn load(ops: &'a Ops, sgl: &'a Sgl, weights: &Path, max_t: i64) -> Result<Self, String> {
            let bytes = std::fs::read(weights).map_err(|e| format!("{}: {e}", weights.display()))?;
            Self::load_bytes(ops, sgl, &bytes, max_t)
        }

        /// [`AudioEncoder::load`] from the safetensors file's bytes in memory (G8b: a combined server loads the
        /// encoder on each switch to its R state and drops it on the way back, from a host copy read once).
        pub fn load_bytes(ops: &'a Ops, sgl: &'a Sgl, bytes: &[u8], max_t: i64) -> Result<Self, String> {
            if !(1..=MAX_T).contains(&max_t) {
                return Err(format!("audio encoder: max_t {max_t} outside 1..={MAX_T}"));
            }
            let st = StFile::parse(bytes)?;
            let ld = Loader { ops, st, bytes };
            let conv0 = ld.conv("encoder.block.0", 1, D_MODEL, 7, 1, 3, 1)?;
            let mut blocks = Vec::new();
            let mut c = D_MODEL;
            for (i, &s) in STRIDES.iter().enumerate() {
                let blk = format!("encoder.block.{}", i + 1);
                let mut rus = Vec::new();
                for (r, &d) in DILATIONS.iter().enumerate() {
                    let base = format!("{blk}.block.{r}.block");
                    rus.push(Ru { s0: ld.snake(&format!("{base}.0"), c)?,
                                  c1: ld.conv(&format!("{base}.1"), c, c, 7, d, 3 * d, 1)?,
                                  s2: ld.snake(&format!("{base}.2"), c)?,
                                  c3: ld.conv(&format!("{base}.3"), c, c, 1, 1, 0, 1)? });
                }
                let snake = ld.snake(&format!("{blk}.block.3"), c)?;
                let down = ld.conv(&format!("{blk}.block.4"), c, 2 * c, 2 * s, 1, (s + 1) / 2, s)?;
                blocks.push(Block { rus, snake, down });
                c *= 2;
            }
            let snake6 = ld.snake("encoder.block.6", c)?;
            let conv7 = ld.conv("encoder.block.7", c, ENC_CH, 3, 1, 1, 1)?;
            let e = ENC_CH;
            let norm1 = ld.ln("pre_block.norm1", e)?;
            let norm3 = ld.ln("pre_block.norm3", e)?;
            let proj = ld.lin("pre_block.proj", LATENT, e)?;
            let qkv_w = ld.up(ld.host("pre_block.attn.qkv.weight", &[3 * e as usize, e as usize])?)?;
            // torch.cat((q_bias, zero_k_bias, v_bias)): a plain copy
            let mut cat = Vec::with_capacity(3 * e as usize * 4);
            for n in ["pre_block.attn.q_bias", "pre_block.attn.zero_k_bias", "pre_block.attn.v_bias"] {
                cat.extend_from_slice(ld.host(n, &[e as usize])?);
            }
            let qkv = Lin { w: qkv_w, b: ld.up(&cat)?, n: 3 * e, k: e };
            let attn_proj = ld.lin("pre_block.attn.proj", LATENT, LATENT)?;
            let norm2 = ld.ln("pre_block.norm2", LATENT)?;
            let mlp_norm = ld.ln("pre_block.mlp.norm", LATENT)?;
            let w0 = ld.lin("pre_block.mlp.w0", MLP_HIDDEN, LATENT)?;
            let w1 = ld.lin("pre_block.mlp.w1", MLP_HIDDEN, LATENT)?;
            let w2 = ld.lin("pre_block.mlp.w2", LATENT, MLP_HIDDEN)?;
            // mean_proj is a plain nn.Conv1d (no weight norm)
            let mean_proj = Conv { w: ld.up(ld.host("mean_proj.weight", &[LATENT as usize, LATENT as usize, 1])?)?,
                                   b: ld.up(ld.host("mean_proj.bias", &[LATENT as usize])?)?, cin: LATENT,
                                   cout: LATENT, k: 1, dil: 1, pad: 0, stride: 1 };
            let a = |n: i64| ops.alloc((n * 4) as usize);
            let t = max_t;
            let rows = BATCH * t;
            let enc = Self {
                ops, sgl, max_t, conv0, blocks, snake6, conv7, norm1, norm3, proj, qkv, attn_proj, norm2, mlp_norm,
                w0, w1, w2, mean_proj,
                wave: a(BATCH * HOP * t)?,
                act: [a(ACT_PER_T * t)?, a(ACT_PER_T * t)?, a(ACT_PER_T * t)?],
                cols: a(COLS_PER_T * t)?,
                xc: a(rows * e)?,
                hln: a(rows * e)?,
                qkvo: a(rows * 3 * e)?,
                q: a(rows * e)?,
                k: a(rows * e)?,
                v: a(rows * e)?,
                scores: a(BATCH * HEADS * t * t)?,
                probs: a(BATCH * HEADS * t * t)?,
                o: a(rows * e)?,
                mh: a(rows * HEAD_DIM)?,
                pool: a(rows * LATENT)?,
                small: [a(rows * LATENT)?, a(rows * LATENT)?, a(rows * LATENT)?, a(rows * LATENT)?,
                        a(rows * LATENT)?, a(rows * LATENT)?, a(rows * LATENT)?],
                g0: a(rows * MLP_HIDDEN)?,
                g1: a(rows * MLP_HIDDEN)?,
                zc: a(rows * LATENT)?,
                lat: a(rows * LATENT)?,
                mask: a(t * t)?,
                t: 0,
            };
            ops.sync()?;
            Ok(enc)
        }

        pub fn max_t(&self) -> i64 {
            self.max_t
        }

        fn s(&self) -> DevPtr {
            self.ops.stream_ptr() as DevPtr
        }

        /// The conv fallback: out = bias, then per batch element (im2col +) Sgemm with beta 1.
        fn conv(&self, c: &Conv, x: DevPtr, y: DevPtr, lin: i64) -> Result<i64, String> {
            let s = self.s();
            let lout = c.out_len(lin);
            aenc::bias_fill(s, y, p(&c.b), BATCH, c.cout, lout)?;
            let kk = c.cin * c.k;
            let (lda, ldb, ldc) = adjust_ld(false, false, lout, c.cout, kk, (lout, kk, lout));
            for b in 0..BATCH {
                let xb = unsafe { (x as *mut f32).add((b * c.cin * lin) as usize) as DevPtr };
                let yb = unsafe { (y as *mut f32).add((b * c.cout * lout) as usize) as DevPtr };
                let a = if c.needs_cols() {
                    aenc::im2col(s, p(&self.cols), xb, c.cin, lin, lout, c.k, c.pad, c.stride, c.dil)?;
                    p(&self.cols)
                } else {
                    xb
                };
                self.sgl.sgemm_f32(s, (false, false), [lout, c.cout, kk], 1.0, a, lda, p(&c.w), ldb, 1.0, yb, ldc)?;
            }
            Ok(lout)
        }

        /// out = x + recip * sin(alpha * x)^2, one kernel per ATen op (out may not alias x).
        fn snake(&self, sn: &Snake, x: DevPtr, out: DevPtr, len: i64) -> Result<(), String> {
            let s = self.s();
            let n = BATCH * sn.c * len;
            dec::mul_channel(s, out, x, p(&sn.alpha), n, sn.c, len)?;
            aenc::sin(s, out, out, n)?;
            aenc::square(s, out, out, n)?;
            dec::mul_channel(s, out, out, p(&sn.recip), n, sn.c, len)?;
            dec::add(s, out, x, out, n)
        }

        fn ln(&self, l: &Ln, x: DevPtr, y: DevPtr, rows: i64) -> Result<(), String> {
            dec::layer_norm(self.s(), y, x, p(&l.w), p(&l.b), rows, l.n, LN_EPS)
        }

        fn lin(&self, l: &Lin, x: DevPtr, y: DevPtr, rows: i64) -> Result<(), String> {
            self.sgl.linear_bias_f32(self.s(), y, x, p(&l.w), p(&l.b), rows, l.n, l.k, l.k)
        }

        /// Encodes the padded waveform [2, 800 T] (`preprocess` output); the mean_proj output [2, 32, T] stays on
        /// the device (`latent`). `tap` sees every module output in hook order and may overwrite it in place.
        pub fn encode(&mut self, wave: &[f32], t: i64, mut tap: Option<TapFn>) -> Result<(), String> {
            if !(1..=self.max_t).contains(&t) || wave.len() != (BATCH * HOP * t) as usize {
                return Err(format!("audio encode: {} samples for T = {t} (max {})", wave.len(), self.max_t));
            }
            let bytes: Vec<u8> = wave.iter().flat_map(|v| v.to_le_bytes()).collect();
            self.ops.upload(&self.wave.view(0, bytes.len())?, &bytes)?;
            // causal mask of torch's math SDPA: 0 where j <= i, -inf above the diagonal
            let mut mask = vec![0u8; (t * t * 4) as usize];
            for i in 0..t {
                for j in i + 1..t {
                    mask[((i * t + j) * 4) as usize..((i * t + j) * 4 + 4) as usize]
                        .copy_from_slice(&f32::NEG_INFINITY.to_le_bytes());
                }
            }
            self.ops.upload(&self.mask.view(0, mask.len())?, &mask)?;
            self.t = t;
            let plan = tap_plan(t);
            let mut idx = 0usize;
            let mut emit = |ptr: DevPtr, tap: &mut Option<TapFn>| -> Result<(), String> {
                let spec = plan.get(idx).ok_or("audio encode: more taps than the plan")?;
                idx += 1;
                if let Some(f) = tap.as_mut() {
                    f(&Tap { spec, ptr })?;
                }
                Ok(())
            };
            let s = self.s();
            let [a0, a1, a2] = [p(&self.act[0]), p(&self.act[1]), p(&self.act[2])];
            // x lives in `cur`; the other two buffers are scratch
            let mut len = HOP * t;
            let mut cur = 0usize;
            let bufs = [a0, a1, a2];
            len = self.conv(&self.conv0, p(&self.wave), bufs[cur], len)?;
            emit(bufs[cur], &mut tap)?;
            for blk in &self.blocks {
                let (x, u, w) = (bufs[cur], bufs[(cur + 1) % 3], bufs[(cur + 2) % 3]);
                for ru in &blk.rus {
                    self.snake(&ru.s0, x, u, len)?;
                    emit(u, &mut tap)?;
                    self.conv(&ru.c1, u, w, len)?;
                    emit(w, &mut tap)?;
                    self.snake(&ru.s2, w, u, len)?;
                    emit(u, &mut tap)?;
                    self.conv(&ru.c3, u, w, len)?;
                    emit(w, &mut tap)?;
                    dec::add(s, x, x, w, BATCH * ru.c3.cout * len)?; // x + y
                    emit(x, &mut tap)?;
                }
                self.snake(&blk.snake, x, u, len)?;
                emit(u, &mut tap)?;
                len = self.conv(&blk.down, u, w, len)?;
                emit(w, &mut tap)?;
                cur = (cur + 2) % 3;
            }
            let (x, u, w) = (bufs[cur], bufs[(cur + 1) % 3], bufs[(cur + 2) % 3]);
            self.snake(&self.snake6, x, u, len)?;
            emit(u, &mut tap)?;
            let l7 = self.conv(&self.conv7, u, w, len)?;
            if l7 != t {
                return Err(format!("audio encoder ends at {l7} frames for T = {t}"));
            }
            emit(w, &mut tap)?;
            let enc_out = w;
            // ---- pre_block on x = encoder output transposed to [2, T, 2048] (made contiguous by layer_norm)
            let e = ENC_CH;
            let rows = BATCH * t;
            dec::permute_copy_f32(s, p(&self.xc), enc_out, &[BATCH, t, e], &[e * t, 1, t])?;
            let [sp, sa, sx1, sh2, shm, sy, sout] = [p(&self.small[0]), p(&self.small[1]), p(&self.small[2]),
                                                     p(&self.small[3]), p(&self.small[4]), p(&self.small[5]),
                                                     p(&self.small[6])];
            self.ln(&self.norm3, p(&self.xc), p(&self.hln), rows)?;
            emit(p(&self.hln), &mut tap)?;
            self.lin(&self.proj, p(&self.hln), sp, rows)?;
            emit(sp, &mut tap)?;
            self.ln(&self.norm1, p(&self.xc), p(&self.hln), rows)?;
            emit(p(&self.hln), &mut tap)?;
            self.lin(&self.qkv, p(&self.hln), p(&self.qkvo), rows)?;
            self.attention(t)?;
            emit(p(&self.o), &mut tap)?;
            // mean over the heads of [2, T, 8, 256] (the transposed bmm output), adaptive pool 256 -> 32
            aenc::mean_heads(s, p(&self.mh), p(&self.o), BATCH, t, HEADS, HEAD_DIM, HEADS * t * HEAD_DIM, HEAD_DIM,
                             t * HEAD_DIM)?;
            aenc::adaptive_avg_pool1d(s, p(&self.pool), p(&self.mh), rows, HEAD_DIM, LATENT)?;
            self.lin(&self.attn_proj, p(&self.pool), sa, rows)?;
            emit(sa, &mut tap)?;
            dec::add(s, sx1, sp, sa, rows * LATENT)?; // proj(norm3(x)).add_(attn(norm1(x)))
            self.ln(&self.norm2, sx1, sh2, rows)?;
            emit(sh2, &mut tap)?;
            self.ln(&self.mlp_norm, sh2, shm, rows)?;
            emit(shm, &mut tap)?;
            self.lin(&self.w0, shm, p(&self.g0), rows)?;
            emit(p(&self.g0), &mut tap)?;
            aenc::gelu_tanh(s, p(&self.g0), p(&self.g0), rows * MLP_HIDDEN)?;
            emit(p(&self.g0), &mut tap)?;
            self.lin(&self.w1, shm, p(&self.g1), rows)?;
            emit(p(&self.g1), &mut tap)?;
            aenc::mul(s, p(&self.g0), p(&self.g0), p(&self.g1), rows * MLP_HIDDEN)?; // act(w0(x)).mul_(w1(x))
            self.lin(&self.w2, p(&self.g0), sy, rows)?;
            emit(sy, &mut tap)?;
            dec::add(s, sout, sy, sx1, rows * LATENT)?; // mlp(norm2(x)).add_(x)
            emit(sout, &mut tap)?;
            // ---- mean_proj on the [2, 32, T] transpose (made contiguous by the conv)
            dec::permute_copy_f32(s, p(&self.zc), sout, &[BATCH, LATENT, t], &[t * LATENT, 1, LATENT])?;
            self.conv(&self.mean_proj, p(&self.zc), p(&self.lat), t)?;
            emit(p(&self.lat), &mut tap)?;
            if idx != plan.len() {
                return Err(format!("audio encode: {idx} taps, plan has {}", plan.len()));
            }
            Ok(())
        }

        /// torch's math SDPA (causal, scale 256^-0.5) on the qkv linear output [2, T, 3, 8, 256]; result in `o`
        /// as [16, T, 256] (batch b * 8 + h).
        fn attention(&self, t: i64) -> Result<(), String> {
            let s = self.s();
            let e = ENC_CH;
            let bh = BATCH * HEADS;
            let n = bh * t * HEAD_DIM;
            let qkv_rows = 3 * e;
            // q * sqrt(scale) -> [16, T, 256]; k^T * sqrt(scale) -> [16, 256, T]; v -> [16, T, 256]
            dec::permute_copy_f32(s, p(&self.q), p(&self.qkvo), &[BATCH, HEADS, t, HEAD_DIM],
                                  &[qkv_rows * t, HEAD_DIM, qkv_rows, 1])?;
            dec::mul_scalar(s, p(&self.q), p(&self.q), n, 0.25)?;
            dec::permute_copy_f32(s, p(&self.k), at(&self.qkvo, e), &[BATCH, HEADS, HEAD_DIM, t],
                                  &[qkv_rows * t, HEAD_DIM, 1, qkv_rows])?;
            dec::mul_scalar(s, p(&self.k), p(&self.k), n, 0.25)?;
            // scores [16, T, T] = q @ k^T (column-major: C^T = K^T Q^T)
            if t > 1 {
                self.sgl.sgemm_strided_batched(s, (false, false), [t, t, HEAD_DIM, bh], p(&self.k),
                                               (t, HEAD_DIM * t), p(&self.q), (HEAD_DIM, HEAD_DIM * t),
                                               p(&self.scores), (t, t * t))?;
            } else {
                // T = 1: torch's bmm picks ('t', 'n') on the [16, 1, 256] x [16, 256, 1] views
                let (lda, ldb, ldc) = adjust_ld(true, false, 1, 1, HEAD_DIM, (HEAD_DIM, e, 1));
                self.sgl.sgemm_strided_batched(s, (true, false), [1, 1, HEAD_DIM, bh], p(&self.q),
                                               (lda, HEAD_DIM), p(&self.k), (ldb, HEAD_DIM), p(&self.scores),
                                               (ldc, 1))?;
            }
            aenc::add_mask(s, p(&self.scores), p(&self.mask), bh, t, t)?;
            aenc::safe_softmax(s, p(&self.probs), p(&self.scores), bh * t, t)?;
            dec::permute_copy_f32(s, p(&self.v), at(&self.qkvo, 2 * e), &[BATCH, HEADS, t, HEAD_DIM],
                                  &[qkv_rows * t, HEAD_DIM, qkv_rows, 1])?;
            // o [16, T, 256] = probs @ v
            if t > 1 {
                self.sgl.sgemm_strided_batched(s, (false, false), [HEAD_DIM, t, t, bh], p(&self.v),
                                               (HEAD_DIM, HEAD_DIM * t), p(&self.probs), (t, t * t), p(&self.o),
                                               (HEAD_DIM, HEAD_DIM * t))?;
            } else {
                aenc::bmm_outer(s, p(&self.probs), p(&self.v), p(&self.o), bh, 1, HEAD_DIM, 1, HEAD_DIM, HEAD_DIM,
                                HEAD_DIM)?;
            }
            Ok(())
        }

        /// The mean_proj output [2, 32, T] of the last encode.
        pub fn latent(&self) -> Result<Vec<f32>, String> {
            let n = (BATCH * LATENT * self.t) as usize;
            let mut b = vec![0u8; n * 4];
            self.ops.download(&mut b, &self.lat.view(0, n * 4)?)?;
            Ok(b.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect())
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn adjust_ld_matches_torch() {
        // T = 1 scores bmm: ('t', 'n', 1, 1, 256) with ldb 2048 -> 256, ldc -> 1
        assert_eq!(adjust_ld(true, false, 1, 1, 256, (256, 2048, 1)), (256, 256, 1));
        // the conv GEMM at the last encoder layer for T = 1 is not degenerate in k
        assert_eq!(adjust_ld(false, false, 1, 2048, 6144, (1, 6144, 1)), (1, 6144, 1));
        assert_eq!(adjust_ld(false, false, 5, 1, 1, (9, 9, 9)), (5, 1, 5));
    }

    #[test]
    fn tap_plan_shape() {
        let p = tap_plan(3);
        // conv0 + 5 blocks x (3 RU x 5 + snake + down) + snake + conv + 13 pre_block / mean_proj taps
        assert_eq!(p.len(), 1 + 5 * 17 + 2 + 13);
        assert_eq!(p[0].sizes, vec![2, 64, 2400]);
        let enc = p.iter().find(|s| s.name == "encoder.block.7").unwrap();
        assert_eq!(enc.sizes, vec![2, 2048, 3]);
        let down5 = p.iter().find(|s| s.name == "encoder.block.5.block.4").unwrap();
        assert_eq!(down5.sizes, vec![2, 2048, 3]);
        let attn = p.iter().find(|s| s.name == "pre_block.attn.attn").unwrap();
        assert_eq!(attn.strides, vec![8 * 3 * 256, 256, 3 * 256, 1]);
        assert_eq!(p.last().unwrap().sizes, vec![2, 32, 3]);
    }

    #[test]
    fn host_tail() {
        let (w, t) = preprocess(&[1.0; 2 * 801], 801).unwrap();
        assert_eq!(t, 2);
        assert_eq!(w.len(), 2 * 1600);
        assert_eq!((w[800], w[801], w[1599], w[1600], w[2400]), (1.0, 0.0, 0.0, 1.0, 1.0));
        assert!(preprocess(&[0.0; 2 * 800 * 605], 800 * 605).is_err());
        let lat: Vec<f32> = (0..2 * 32 * 2).map(|i| i as f32).collect();
        let r = rows(&lat, 2, &[1.0; 32], &[2.0; 32]).unwrap();
        // row (b=0, i=1), channel 3 = latent[0, 3, 1] = 7
        assert_eq!(r[32 + 3], (7.0 - 1.0) / 2.0);
        assert_eq!(checksum(&[1.0, -2.0]), [0x3f80_0000 + (0xc000_0000u32 as i32 as i64),
                                            0x3f80_0000 + 2 * (0xc000_0000u32 as i32 as i64)]);
    }

    #[test]
    fn weight_list_covers_the_encoder() {
        let w = weight_names();
        assert_eq!(w.iter().filter(|(n, _)| n.ends_with(".weight_v")).count(), 37);
        assert_eq!(w.iter().filter(|(n, _)| n.ends_with(".alpha")).count(), 36);
        assert!(w.iter().any(|(n, s)| n == "encoder.block.5.block.4.weight_v" && s == &vec![2048, 1024, 10]));
    }
}
