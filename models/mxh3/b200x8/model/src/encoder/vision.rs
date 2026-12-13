//! Qwen3-VL VISION BLOCK (slice P4.2-c5a): the repeated unit of the ViT.
//!
//! Ported from the vendored upstream `scripts/mxh3/upstream/cpp/minimax_h3_encoder.cpp`
//! (boundaries measured with grep, not copied from a brief):
//!
//! * `LayerNormRows` `:263-281` -- fp64 mean/var, f32 store, affine;
//! * `GeluTanh` `:284-288` -- `nn.GELU(approximate="tanh")` in fp64;
//! * `LinearBias` `:291-307` -- `x @ W^T + b`, fp64 accumulation, f32 store;
//! * `MiniMaxH3VisionBlockForward` `:311-420` -- LayerNorm -> qkv -> per-head
//!   rotary -> NON-CAUSAL attention segmented by `cu_seqlens` -> projection +
//!   residual -> LayerNorm -> fc1 -> tanh-GELU -> fc2 + residual.
//!
//! Python host twin `scripts/mxh3/h3_ref_encoder.py`: `layer_norm_last_dim`
//! `:27-36`, `gelu_tanh` `:38-43`, `linear_bias` `:45-51`, `vision_rope` `:53-74`,
//! `vision_block` `:77-139`, `vision_rope_tables` `:142-151`, reduced config
//! `VISION_BLOCK` `:24`.
//!
//! # Where the two references differ (measured, and it matters for provenance)
//!
//! The rotary rotation is done in **f32 by the twin** and in **f64 by the C++**
//! (`:355-357` promote `lo`/`hi` to double before the f32 store, and the twin's
//! `vision_rope` does not). This port follows the **twin**, because the twin is
//! the oracle's candidate producer and the case's float class is `f32_block`
//! (`atol = 1e-5`), where either choice passes; the choice is recorded rather
//! than hidden. Everything else (LayerNorm, GELU, GEMM accumulation, softmax)
//! is fp64 in both references and is ported as such.
//!
//! # What this module is NOT
//!
//! The vision-tower surround (Conv3d patch embed, bilinearly interpolated position
//! embeddings, 2D rotary table construction, the block stack and the patch
//! mergers) is slice P4.2-c5b and is deliberately absent here.

use crate::h3rand::{h3_rand_f32, make_param_f32};

/// Reduced vision-block geometry (`h3_ref_encoder.py:24 (VISION_BLOCK)`).
///
/// MODEL SPEC, not a fixture knob: `cases.py` reads the same table from the twin,
/// and the case's scalar keys (`kH3EncVisDim`, `kH3EncVisHeads`, ...) cross-check
/// this table against the golden.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct VisionBlockConfig {
    pub dim: i64,
    pub heads: i64,
    pub intermediate: i64,
    pub seq: i64,
    /// The LM/vision LayerNorm epsilon, not 1e-5 (twin `:23-24`).
    pub eps: f64,
}

/// `dim 16 / heads 2 / intermediate 32 / seq 6 / eps 1e-6` (twin `:24`).
pub const VISION_BLOCK: VisionBlockConfig = VisionBlockConfig {
    dim: 16,
    heads: 2,
    intermediate: 32,
    seq: 6,
    eps: 1e-6,
};

/// The packed-image segment boundaries the case pins (`cases.VISION_CU_SEQLENS`):
/// two images of 4 and 2 tokens, so attention never crosses the boundary.
pub const VISION_CU_SEQLENS: [i64; 3] = [0, 4, 6];

impl VisionBlockConfig {
    pub fn head_dim(&self) -> i64 {
        assert!(
            self.dim > 0 && self.heads > 0 && self.dim % self.heads == 0,
            "minimax_h3 vision: hidden_size must divide by num_heads"
        );
        self.dim / self.heads
    }
}

/// Deliberately-wrong block switches. `Default` is the reference behaviour.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct BlockOptions {
    /// Attend to `j <= i` inside the segment instead of the whole segment
    /// (`minimax_h3_encoder.cpp:363-402` is non-causal).
    pub causal: bool,
    /// Ignore `cu_seqlens` and attend across the whole packed sequence.
    pub single_segment: bool,
    /// Rotate with the opposite sign convention (a rotation the other way).
    pub rope_swapped_sign: bool,
    /// Use exact-erf GELU instead of the tanh approximation (`:414`).
    /// Registered non-discriminating: measured max_abs 8.6e-06 on this case,
    /// i.e. 86% of the `f32_block` gate (a judgement-power boundary, not a gate
    /// to loosen).
    pub erf_gelu: bool,
    /// Drop the attention-branch residual (`:406`).
    pub skip_attn_residual: bool,
    /// Drop the MLP-branch residual (`:418`).
    pub skip_mlp_residual: bool,
    /// Accumulate the LayerNorm mean/variance in f32 (`:267-272` is fp64).
    /// Registered non-discriminating: measured max_abs 1.2e-07.
    pub layernorm_f32: bool,
    /// Read q/k/v as the INNER split (per head) instead of the outer one
    /// (`:335-344`).
    pub qkv_inner_split: bool,
    /// Do the rotary arithmetic in f64 before the f32 store, like the C++
    /// (`:355-357`) instead of like the twin. Registered non-discriminating.
    pub rope_f64: bool,
    /// Skip the softmax max-subtraction. Mathematically identical; registered
    /// non-discriminating.
    pub softmax_no_max_sub: bool,
}

impl BlockOptions {
    /// True for the switches this geometry/tolerance provably cannot distinguish.
    ///
    /// Measured on the pinned case (`reports/mxh3/p4.2-c5a-vision-block/logs/`):
    /// `erf_gelu` 8.6e-06, `layernorm_f32` 1.2e-07, `rope_f64` 6.0e-08,
    /// `softmax_no_max_sub` byte-identical. The discriminating switches are 3.6e-03
    /// to 1.2e-01, i.e. 360x the gate or more.
    pub fn is_nondisc(&self) -> bool {
        self.rope_f64 || self.softmax_no_max_sub || self.erf_gelu || self.layernorm_f32
    }
}

/// A named tensor bag keyed exactly as the C++ suite keys it (`vb.<suffix>`).
pub struct VisionWeightBag {
    names: Vec<String>,
    shapes: Vec<Vec<i64>>,
    data: Vec<Vec<f32>>,
}

impl VisionWeightBag {
    fn new() -> VisionWeightBag {
        VisionWeightBag {
            names: Vec::new(),
            shapes: Vec::new(),
            data: Vec::new(),
        }
    }

    fn push(&mut self, name: &str, shape: Vec<i64>, data: Vec<f32>) {
        let elements: i64 = shape.iter().product();
        assert!(
            elements == data.len() as i64,
            "minimax_h3 vision: {name} declares {shape:?} ({elements}) but carries {}",
            data.len()
        );
        self.names.push(name.to_string());
        self.shapes.push(shape);
        self.data.push(data);
    }

    pub fn get(&self, name: &str) -> &[f32] {
        match self.names.iter().position(|entry| entry == name) {
            Some(index) => &self.data[index],
            None => panic!("minimax_h3 vision: no weight named {name}"),
        }
    }

    pub fn shape(&self, name: &str) -> &[i64] {
        match self.names.iter().position(|entry| entry == name) {
            Some(index) => &self.shapes[index],
            None => panic!("minimax_h3 vision: no weight named {name}"),
        }
    }

    pub fn keys(&self) -> &[String] {
        &self.names
    }

    pub fn len(&self) -> usize {
        self.names.len()
    }

    pub fn is_empty(&self) -> bool {
        self.names.is_empty()
    }
}

/// Draw one tensor exactly like the oracle: stream `"encoder.vision." + suffix`,
/// `(h3_rand(stream, count) * scale + offset)` stored as f32.
///
/// Mirrors `cases.py:_vision_block_weights` (per-suffix scale/offset table);
/// `make_param_f32` is the lane's shared helper for that recipe.
fn draw(suffix: &str, count: i64, scale: f64, offset: f64) -> Vec<f32> {
    make_param_f32(
        &format!("encoder.vision.{suffix}"),
        count as usize,
        scale,
        offset,
    )
}

/// Build the block's weights from the shared H3Rand streams, so NO weight byte is
/// checked in. Norm weights are drawn centred on 1 and biases on 0
/// (`cases.py:_vision_block_weights`).
pub fn build_weights(config: &VisionBlockConfig) -> VisionWeightBag {
    let dim = config.dim;
    let inter = config.intermediate;
    let mut bag = VisionWeightBag::new();
    let specs: [(&str, i64, f64, f64, Vec<i64>); 12] = [
        ("norm1.weight", dim, 0.1, 1.0, vec![dim]),
        ("norm1.bias", dim, 0.05, 0.0, vec![dim]),
        ("norm2.weight", dim, 0.1, 1.0, vec![dim]),
        ("norm2.bias", dim, 0.05, 0.0, vec![dim]),
        (
            "attn.qkv.weight",
            3 * dim * dim,
            0.1,
            0.0,
            vec![3 * dim, dim],
        ),
        ("attn.qkv.bias", 3 * dim, 0.05, 0.0, vec![3 * dim]),
        ("attn.proj.weight", dim * dim, 0.1, 0.0, vec![dim, dim]),
        ("attn.proj.bias", dim, 0.05, 0.0, vec![dim]),
        (
            "mlp.linear_fc1.weight",
            inter * dim,
            0.1,
            0.0,
            vec![inter, dim],
        ),
        ("mlp.linear_fc1.bias", inter, 0.05, 0.0, vec![inter]),
        (
            "mlp.linear_fc2.weight",
            dim * inter,
            0.1,
            0.0,
            vec![dim, inter],
        ),
        ("mlp.linear_fc2.bias", dim, 0.05, 0.0, vec![dim]),
    ];
    for (suffix, count, scale, offset, shape) in specs {
        let values = draw(suffix, count, scale, offset);
        bag.push(&format!("vb.{suffix}"), shape, values);
    }
    bag
}

/// The block's input: `[seq, dim]` from the stream `encoder.vision.input`
/// (`cases.py:_vision_block_input`).
pub fn build_input(config: &VisionBlockConfig) -> Vec<f32> {
    let values = h3_rand_f32("encoder.vision.input", (config.seq * config.dim) as usize);
    assert_eq!(values.len() as i64, config.seq * config.dim);
    values
}

/// Rebuild the `[seq, head_dim]` cos/sin tables the block consumes.
///
/// The oracle draws the angles from `encoder.vision.cos` / `encoder.vision.sin`
/// and takes `cos()`/`sin()` of them (`h3_ref_encoder.py:142-151 (vision_rope_tables)`). The case
/// classes cos/sin as `f32` (not `exact`) precisely because an independent
/// rebuild may differ by ulps, so this function is the port of that recipe and the
/// checker asserts the relationship instead of bit equality.
pub fn vision_rope_tables(seq: i64, head_dim: i64) -> (Vec<f32>, Vec<f32>) {
    let count = (seq * head_dim) as usize;
    let cos = h3_rand_f32("encoder.vision.cos", count)
        .into_iter()
        .map(f32::cos)
        .collect();
    let sin = h3_rand_f32("encoder.vision.sin", count)
        .into_iter()
        .map(f32::sin)
        .collect();
    (cos, sin)
}

/// `nn.LayerNorm` over the last dim (`minimax_h3_encoder.cpp:263-281`;
/// twin `:27-36`): fp64 mean/variance, affine, f32 store.
pub fn layer_norm_last_dim(
    x: &[f32],
    rows: i64,
    width: i64,
    weight: &[f32],
    bias: Option<&[f32]>,
    eps: f64,
    f32_accumulate: bool,
) -> Vec<f32> {
    assert_eq!(
        x.len() as i64,
        rows * width,
        "minimax_h3 vision: layer norm rows x width"
    );
    assert_eq!(
        weight.len() as i64,
        width,
        "minimax_h3 vision: layer norm weight width"
    );
    let mut out = vec![0f32; x.len()];
    for r in 0..rows {
        let src = &x[(r * width) as usize..((r + 1) * width) as usize];
        let dst = &mut out[(r * width) as usize..((r + 1) * width) as usize];
        if f32_accumulate {
            let mut mean = 0f32;
            for value in src {
                mean += *value;
            }
            mean /= width as f32;
            let mut var = 0f32;
            for value in src {
                var += (*value - mean) * (*value - mean);
            }
            var /= width as f32;
            let inv = 1.0f32 / (var + eps as f32).sqrt();
            for i in 0..width as usize {
                let mut value = (src[i] - mean) * inv * weight[i];
                if let Some(b) = bias {
                    value += b[i];
                }
                dst[i] = value;
            }
        } else {
            let mut mean = 0f64;
            for value in src {
                mean += *value as f64;
            }
            mean /= width as f64;
            let mut var = 0f64;
            for value in src {
                let centred = *value as f64 - mean;
                var += centred * centred;
            }
            var /= width as f64;
            let inv = 1.0 / (var + eps).sqrt();
            for i in 0..width as usize {
                let mut value = (src[i] as f64 - mean) * inv * weight[i] as f64;
                if let Some(b) = bias {
                    value += b[i] as f64;
                }
                dst[i] = value as f32;
            }
        }
    }
    out
}

/// `y = x @ W^T + b` with `W` shaped `[out_features, in_features]`
/// (`minimax_h3_encoder.cpp:291-307`; twin `:45-51`).
pub fn linear_bias(
    x: &[f32],
    rows: i64,
    in_features: i64,
    weight: &[f32],
    bias: Option<&[f32]>,
    out_features: i64,
) -> Vec<f32> {
    assert_eq!(
        x.len() as i64,
        rows * in_features,
        "minimax_h3 vision: linear input"
    );
    assert_eq!(
        weight.len() as i64,
        out_features * in_features,
        "minimax_h3 vision: linear weight shape"
    );
    let mut out = vec![0f32; (rows * out_features) as usize];
    for r in 0..rows {
        for o in 0..out_features {
            let mut acc = match bias {
                Some(b) => b[o as usize] as f64,
                None => 0.0,
            };
            let w = &weight[(o * in_features) as usize..((o + 1) * in_features) as usize];
            let row = &x[(r * in_features) as usize..((r + 1) * in_features) as usize];
            for i in 0..in_features as usize {
                acc += row[i] as f64 * w[i] as f64;
            }
            out[(r * out_features + o) as usize] = acc as f32;
        }
    }
    out
}

/// `nn.GELU(approximate="tanh")` (`minimax_h3_encoder.cpp:284-288`; twin `:38-43`).
pub fn gelu_tanh(x: f32) -> f32 {
    let xd = x as f64;
    let inner = 0.7978845608028654 * (xd + 0.044715 * xd * xd * xd);
    (0.5 * xd * (1.0 + inner.tanh())) as f32
}

/// Exact-erf GELU, used ONLY by the `erf-gelu` mutation arm so the case can be
/// shown to distinguish it from the tanh approximation.
///
/// `erf` is the Abramowitz & Stegun 7.1.26 approximation (|error| < 1.5e-7),
/// which is far more than enough to move the block output past the case gate.
fn erf_approx(x: f64) -> f64 {
    let sign = if x < 0.0 { -1.0 } else { 1.0 };
    let x = x.abs();
    let t = 1.0 / (1.0 + 0.3275911 * x);
    let poly = t
        * (0.254829592
            + t * (-0.284496736 + t * (1.421413741 + t * (-1.453152027 + t * 1.061405429))));
    sign * (1.0 - poly * (-x * x).exp())
}

fn gelu_erf(x: f32) -> f32 {
    let xd = x as f64;
    (0.5 * xd * (1.0 + erf_approx(xd / std::f64::consts::SQRT_2))) as f32
}

/// Rotary shared across heads, applied to the `(i, i + head_dim/2)` pairs
/// (`minimax_h3_encoder.cpp:346-361`; twin `:53-74`).
///
/// `values` is `[seq, dim]` in `(token, head, head_dim)` order and `cos`/`sin` are
/// `[seq, head_dim]`.
pub fn vision_rope(
    values: &mut [f32],
    head_dim: i64,
    cos: &[f32],
    sin: &[f32],
    swapped_sign: bool,
    f64_math: bool,
) {
    // `seq` and `heads` are derived from the tables and the buffer rather than
    // passed separately: the tables are per token (`[seq, head_dim]`) and the
    // buffer is `[seq, heads, head_dim]`, so an inconsistent call is a mismatch
    // here instead of a silently wrong stride.
    assert!(
        head_dim > 0 && cos.len().is_multiple_of(head_dim as usize),
        "minimax_h3 vision: rope cos is not [seq, head_dim]"
    );
    assert_eq!(
        sin.len(),
        cos.len(),
        "minimax_h3 vision: rope sin/cos length"
    );
    let seq = cos.len() as i64 / head_dim;
    assert!(
        seq > 0 && values.len().is_multiple_of((seq * head_dim) as usize),
        "minimax_h3 vision: rope values are not [seq, heads, head_dim]"
    );
    let heads = values.len() as i64 / (seq * head_dim);
    let half = head_dim / 2;
    for s in 0..seq {
        let c = &cos[(s * head_dim) as usize..((s + 1) * head_dim) as usize];
        let sn = &sin[(s * head_dim) as usize..((s + 1) * head_dim) as usize];
        for head in 0..heads {
            let base = ((s * heads + head) * head_dim) as usize;
            for i in 0..half as usize {
                let lo = values[base + i];
                let hi = values[base + i + half as usize];
                if f64_math {
                    let (lo_d, hi_d) = (lo as f64, hi as f64);
                    values[base + i] = if swapped_sign {
                        (lo_d * c[i] as f64 + hi_d * sn[i] as f64) as f32
                    } else {
                        (lo_d * c[i] as f64 - hi_d * sn[i] as f64) as f32
                    };
                    values[base + i + half as usize] = if swapped_sign {
                        (hi_d * c[i + half as usize] as f64 - lo_d * sn[i + half as usize] as f64)
                            as f32
                    } else {
                        (hi_d * c[i + half as usize] as f64 + lo_d * sn[i + half as usize] as f64)
                            as f32
                    };
                } else if swapped_sign {
                    values[base + i] = lo * c[i] + hi * sn[i];
                    values[base + i + half as usize] =
                        hi * c[i + half as usize] - lo * sn[i + half as usize];
                } else {
                    values[base + i] = lo * c[i] - hi * sn[i];
                    values[base + i + half as usize] =
                        hi * c[i + half as usize] + lo * sn[i + half as usize];
                }
            }
        }
    }
}

/// Copy the q/k/v slices out of the fused qkv projection.
///
/// Reference (`minimax_h3_encoder.cpp:335-344`; twin `:99-107`): the fused row is
/// `[q_all | k_all | v_all]`, i.e. a `reshape(seq, 3, heads, head_dim)` and then
/// the OUTER split. The `inner_split` arm reads it as `(head, qkv, head_dim)`
/// instead, which is a different tensor.
fn split_qkv(
    qkv: &[f32],
    seq: i64,
    dim: i64,
    heads: i64,
    head_dim: i64,
    inner_split: bool,
) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
    let mut q = vec![0f32; (seq * dim) as usize];
    let mut k = vec![0f32; (seq * dim) as usize];
    let mut v = vec![0f32; (seq * dim) as usize];
    for s in 0..seq {
        let row = &qkv[(s * 3 * dim) as usize..((s + 1) * 3 * dim) as usize];
        if inner_split {
            for head in 0..heads {
                for d in 0..head_dim {
                    let tail = (head * 3 * head_dim + d) as usize;
                    let index = ((s * dim) + head * head_dim + d) as usize;
                    q[index] = row[tail];
                    k[index] = row[tail + head_dim as usize];
                    v[index] = row[tail + 2 * head_dim as usize];
                }
            }
        } else {
            for i in 0..dim as usize {
                let index = (s * dim) as usize + i;
                q[index] = row[i];
                k[index] = row[i + dim as usize];
                v[index] = row[i + 2 * dim as usize];
            }
        }
    }
    (q, k, v)
}

/// Non-causal attention segmented by `cu_seqlens`
/// (`minimax_h3_encoder.cpp:363-402`; twin `:109-125`).
///
/// `q`, `k`, `v` are `[seq, heads, head_dim]`; the output is the same layout.
fn segmented_attention(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    heads: i64,
    head_dim: i64,
    cu_seqlens: &[i64],
    options: &BlockOptions,
) -> Vec<f32> {
    assert!(
        heads > 0 && head_dim > 0 && q.len().is_multiple_of((heads * head_dim) as usize),
        "minimax_h3 vision: attention states are not [seq, heads, head_dim]"
    );
    let seq = q.len() as i64 / (heads * head_dim);
    assert_eq!(k.len(), q.len(), "minimax_h3 vision: attention k/q length");
    assert_eq!(v.len(), q.len(), "minimax_h3 vision: attention v/q length");
    let mut attn = vec![0f32; (seq * heads * head_dim) as usize];
    let scale = 1.0 / (head_dim as f64).sqrt();
    let segments: Vec<(i64, i64)> = if options.single_segment {
        vec![(0, seq)]
    } else {
        cu_seqlens.windows(2).map(|w| (w[0], w[1])).collect()
    };
    for (begin, end) in segments {
        assert!(
            begin >= 0 && end <= seq && end >= begin,
            "minimax_h3 vision: cu_seqlens must be monotonic within [0, seq]"
        );
        let len = end - begin;
        if len <= 0 {
            continue;
        }
        for head in 0..heads {
            for i in begin..end {
                let mut scores = vec![0f64; len as usize];
                let mut masked = vec![false; len as usize];
                let mut max_score = f64::NEG_INFINITY;
                for j in begin..end {
                    if options.causal && j > i {
                        masked[(j - begin) as usize] = true;
                        continue;
                    }
                    let mut dot = 0f64;
                    for d in 0..head_dim {
                        let qi = q[((i * heads + head) * head_dim + d) as usize] as f64;
                        let kj = k[((j * heads + head) * head_dim + d) as usize] as f64;
                        dot += qi * kj;
                    }
                    let score = dot * scale;
                    scores[(j - begin) as usize] = score;
                    if score > max_score {
                        max_score = score;
                    }
                }
                let mut denom = 0f64;
                for (j, value) in scores.iter_mut().enumerate() {
                    if masked[j] {
                        continue;
                    }
                    let shifted = if options.softmax_no_max_sub {
                        *value
                    } else {
                        *value - max_score
                    };
                    *value = shifted.exp();
                    denom += *value;
                }
                assert!(denom > 0.0, "minimax_h3 vision: empty softmax row");
                for d in 0..head_dim {
                    let mut acc = 0f64;
                    for j in 0..len as usize {
                        if masked[j] {
                            continue;
                        }
                        acc += scores[j]
                            * v[(((begin + j as i64) * heads + head) * head_dim + d) as usize]
                                as f64;
                    }
                    attn[((i * heads + head) * head_dim + d) as usize] = (acc / denom) as f32;
                }
            }
        }
    }
    attn
}

/// The Qwen3-VL vision block (`minimax_h3_encoder.cpp:311-420`; twin `:77-139`).
///
/// `hidden` is `[seq, dim]`; `cos`/`sin` are `[seq, head_dim]` shared across heads;
/// attention is NON-CAUSAL and never crosses a `cu_seqlens` boundary.
pub fn vision_block(
    hidden: &[f32],
    config: &VisionBlockConfig,
    weights: &VisionWeightBag,
    cos: &[f32],
    sin: &[f32],
    cu_seqlens: &[i64],
    options: &BlockOptions,
) -> Vec<f32> {
    let seq = config.seq;
    let dim = config.dim;
    let heads = config.heads;
    let head_dim = config.head_dim();
    assert_eq!(
        hidden.len() as i64,
        seq * dim,
        "minimax_h3 vision: hidden size"
    );
    assert_eq!(
        cos.len() as i64,
        seq * head_dim,
        "minimax_h3 vision: cos size"
    );
    assert_eq!(
        sin.len() as i64,
        seq * head_dim,
        "minimax_h3 vision: sin size"
    );

    let mut h = hidden.to_vec();

    // --- attention ---
    let normed = layer_norm_last_dim(
        &h,
        seq,
        dim,
        weights.get("vb.norm1.weight"),
        Some(weights.get("vb.norm1.bias")),
        config.eps,
        options.layernorm_f32,
    );
    let qkv = linear_bias(
        &normed,
        seq,
        dim,
        weights.get("vb.attn.qkv.weight"),
        Some(weights.get("vb.attn.qkv.bias")),
        3 * dim,
    );
    let (mut q, mut k, v) = split_qkv(&qkv, seq, dim, heads, head_dim, options.qkv_inner_split);
    vision_rope(
        &mut q,
        head_dim,
        cos,
        sin,
        options.rope_swapped_sign,
        options.rope_f64,
    );
    vision_rope(
        &mut k,
        head_dim,
        cos,
        sin,
        options.rope_swapped_sign,
        options.rope_f64,
    );

    let attn = segmented_attention(&q, &k, &v, heads, head_dim, cu_seqlens, options);
    let projected = linear_bias(
        &attn,
        seq,
        dim,
        weights.get("vb.attn.proj.weight"),
        Some(weights.get("vb.attn.proj.bias")),
        dim,
    );
    if !options.skip_attn_residual {
        for i in 0..h.len() {
            h[i] += projected[i];
        }
    }

    // --- MLP with tanh-approximate GELU ---
    let normed = layer_norm_last_dim(
        &h,
        seq,
        dim,
        weights.get("vb.norm2.weight"),
        Some(weights.get("vb.norm2.bias")),
        config.eps,
        options.layernorm_f32,
    );
    let mut mid = linear_bias(
        &normed,
        seq,
        dim,
        weights.get("vb.mlp.linear_fc1.weight"),
        Some(weights.get("vb.mlp.linear_fc1.bias")),
        config.intermediate,
    );
    for value in mid.iter_mut() {
        *value = if options.erf_gelu {
            gelu_erf(*value)
        } else {
            gelu_tanh(*value)
        };
    }
    let down = linear_bias(
        &mid,
        seq,
        config.intermediate,
        weights.get("vb.mlp.linear_fc2.weight"),
        Some(weights.get("vb.mlp.linear_fc2.bias")),
        dim,
    );
    if !options.skip_mlp_residual {
        for i in 0..h.len() {
            h[i] += down[i];
        }
    }
    h
}

#[cfg(test)]
mod tests {
    use super::*;

    fn config() -> VisionBlockConfig {
        VISION_BLOCK
    }

    fn cos_sin(config: &VisionBlockConfig) -> (Vec<f32>, Vec<f32>) {
        let head_dim = config.head_dim();
        vision_rope_tables(config.seq, head_dim)
    }

    /// A bag with every tensor present and zeroed, except the two LayerNorm
    /// weights which are 1 (`LayerNormRows` would otherwise scale by 0).
    fn zeroed_bag(config: &VisionBlockConfig) -> VisionWeightBag {
        let mut bag = build_weights(config);
        for (index, name) in bag.names.clone().iter().enumerate() {
            if name.ends_with("norm1.weight") || name.ends_with("norm2.weight") {
                bag.data[index] = vec![1.0f32; bag.data[index].len()];
                continue;
            }
            bag.data[index] = vec![0.0f32; bag.data[index].len()];
        }
        bag
    }

    #[test]
    fn weight_bag_declares_the_twelve_tensors_with_the_twin_shapes() {
        let config = config();
        let bag = build_weights(&config);
        assert_eq!(bag.len(), 12);
        let expected: [(&str, Vec<i64>); 12] = [
            ("vb.norm1.weight", vec![16]),
            ("vb.norm1.bias", vec![16]),
            ("vb.norm2.weight", vec![16]),
            ("vb.norm2.bias", vec![16]),
            ("vb.attn.qkv.weight", vec![48, 16]),
            ("vb.attn.qkv.bias", vec![48]),
            ("vb.attn.proj.weight", vec![16, 16]),
            ("vb.attn.proj.bias", vec![16]),
            ("vb.mlp.linear_fc1.weight", vec![32, 16]),
            ("vb.mlp.linear_fc1.bias", vec![32]),
            ("vb.mlp.linear_fc2.weight", vec![16, 32]),
            ("vb.mlp.linear_fc2.bias", vec![16]),
        ];
        for (name, shape) in expected {
            assert_eq!(bag.shape(name), shape.as_slice(), "{name}");
        }
        // Norm weights are drawn around 1, everything else around 0.
        let norm = bag.get("vb.norm1.weight");
        assert!(norm.iter().all(|v| (v - 1.0).abs() < 0.1), "{norm:?}");
        let proj = bag.get("vb.attn.proj.bias");
        assert!(proj.iter().all(|v| v.abs() < 0.05), "{proj:?}");
    }

    #[test]
    fn layer_norm_matches_the_fp64_formula_with_affine() {
        // One row of width 4: mean 2, population variance 1.25.
        let x = [1.0f32, 1.0, 3.0, 3.0];
        let weight = [1.0f32, 2.0, 1.0, 2.0];
        let bias = [0.5f32, -0.5, 0.5, -0.5];
        let out = layer_norm_last_dim(&x, 1, 4, &weight, Some(&bias), 0.0, false);
        // mean 2, population variance (1 + 1 + 1 + 1) / 4 = 1.
        let inv = 1.0 / (1.0f64).sqrt();
        for i in 0..4 {
            let want = (x[i] as f64 - 2.0) * inv * weight[i] as f64 + bias[i] as f64;
            assert!(
                (out[i] as f64 - want).abs() < 1e-6,
                "element {i}: {} vs {want}",
                out[i]
            );
        }
        // The f32-accumulation arm is a real rewrite of the same formula, not a
        // no-op: it lands in the same neighbourhood but not bit-for-bit.
        let f32_out = layer_norm_last_dim(&x, 1, 4, &weight, Some(&bias), 0.0, true);
        assert_eq!(f32_out.len(), 4);
        for i in 0..4 {
            assert!((f32_out[i] - out[i]).abs() < 1e-4, "element {i}");
        }
    }

    #[test]
    fn gelu_tanh_is_the_approximation_and_differs_from_exact_erf() {
        // Measured separation of the two formulas (max ~4.4e-4 around |x| = 2.5 and
        // |x| = 3); these five all exceed 1e-4.
        for x in [-3.0f32, -1.25, 1.0, 1.5, 2.5] {
            let approx = gelu_tanh(x);
            let exact = gelu_erf(x);
            assert!(
                (approx - exact).abs() > 1e-4,
                "x = {x}: tanh {approx} vs erf {exact} are too close to distinguish"
            );
        }
        // And the approximation is the documented one at 0 (both are 0) and
        // approaches x for large x.
        assert_eq!(gelu_tanh(0.0), 0.0);
        assert!((gelu_tanh(6.0) - 6.0).abs() < 1e-3);
        assert!((gelu_tanh(-6.0)).abs() < 1e-3);
    }

    #[test]
    fn vision_rope_pairs_i_with_i_plus_half_and_respects_the_signs() {
        // cos = 1, sin = 0 is the identity.
        let (seq, heads, head_dim) = (2i64, 2i64, 4i64);
        let mut values: Vec<f32> = (0..(seq * heads * head_dim)).map(|i| i as f32).collect();
        let original = values.clone();
        let cos = vec![1.0f32; (seq * head_dim) as usize];
        let sin = vec![0.0f32; (seq * head_dim) as usize];
        vision_rope(&mut values, head_dim, &cos, &sin, false, false);
        assert_eq!(values, original);

        // A 90-degree rotation with cos = 0, sin = 1 swaps (i, i+half) with signs:
        // lo' = -hi, hi' = +lo.
        let cos = vec![0.0f32; (seq * head_dim) as usize];
        let sin = vec![1.0f32; (seq * head_dim) as usize];
        let mut values = original.clone();
        vision_rope(&mut values, head_dim, &cos, &sin, false, false);
        for head in 0..heads {
            let base = head * head_dim;
            assert_eq!(values[base as usize], -original[(base + 2) as usize]);
            assert_eq!(values[(base + 1) as usize], -original[(base + 3) as usize]);
            assert_eq!(values[(base + 2) as usize], original[base as usize]);
            assert_eq!(values[(base + 3) as usize], original[(base + 1) as usize]);
        }
        // The swapped-sign arm is a different rotation (not the identity here).
        let mut swapped = original.clone();
        vision_rope(&mut swapped, head_dim, &cos, &sin, true, false);
        assert_ne!(swapped, values);
    }

    #[test]
    fn attention_is_segmented_by_cu_seqlens() {
        let config = config();
        let weights = build_weights(&config);
        let (cos, sin) = cos_sin(&config);
        let input = build_input(&config);
        let base = vision_block(
            &input,
            &config,
            &weights,
            &cos,
            &sin,
            &VISION_CU_SEQLENS,
            &BlockOptions::default(),
        );

        // Perturb ONLY the second segment's input rows and require the first
        // segment's output rows to be unchanged, row for row. The perturbation is
        // deliberately NOT uniform across the row: LayerNorm subtracts the row mean,
        // so a constant shift would be invisible by construction.
        let mut perturbed = input.clone();
        for row in 4..6 {
            for d in 0..config.dim {
                let delta = if d % 2 == 0 { 0.5 } else { -0.25 };
                perturbed[(row * config.dim + d) as usize] += delta;
            }
        }
        let moved = vision_block(
            &perturbed,
            &config,
            &weights,
            &cos,
            &sin,
            &VISION_CU_SEQLENS,
            &BlockOptions::default(),
        );
        for row in 0..4 {
            for d in 0..config.dim {
                let index = (row * config.dim + d) as usize;
                assert_eq!(
                    base[index], moved[index],
                    "segment 1 was contaminated at row {row} dim {d}"
                );
            }
        }
        // ... while the perturbed segment itself must have moved.
        assert_ne!(&base[64..], &moved[64..]);

        // The single-segment arm crosses the boundary and therefore moves segment 1.
        let options = BlockOptions {
            single_segment: true,
            ..BlockOptions::default()
        };
        let crossed = vision_block(
            &perturbed,
            &config,
            &weights,
            &cos,
            &sin,
            &VISION_CU_SEQLENS,
            &options,
        );
        assert_ne!(
            &base[..64],
            &crossed[..64],
            "the single-segment arm must cross the boundary"
        );
    }

    #[test]
    fn attention_is_non_causal_and_the_causal_arm_changes_early_tokens() {
        let config = config();
        let weights = build_weights(&config);
        let (cos, sin) = cos_sin(&config);
        let input = build_input(&config);
        let base = vision_block(
            &input,
            &config,
            &weights,
            &cos,
            &sin,
            &VISION_CU_SEQLENS,
            &BlockOptions::default(),
        );

        // A later token influences an earlier one in the same segment: perturb row 3
        // (last row of segment 1) and require row 0 to move. Non-uniform again, so
        // the change is not cancelled by the LayerNorm's mean subtraction.
        let mut perturbed = input.clone();
        for d in 0..config.dim {
            let delta = if d % 2 == 0 { 0.75 } else { -0.5 };
            perturbed[(3 * config.dim + d) as usize] += delta;
        }
        let moved = vision_block(
            &perturbed,
            &config,
            &weights,
            &cos,
            &sin,
            &VISION_CU_SEQLENS,
            &BlockOptions::default(),
        );
        assert_ne!(&base[..config.dim as usize], &moved[..config.dim as usize]);

        // The causal arm does NOT let row 3 reach row 0.
        let options = BlockOptions {
            causal: true,
            ..BlockOptions::default()
        };
        let causal_base = vision_block(
            &input,
            &config,
            &weights,
            &cos,
            &sin,
            &VISION_CU_SEQLENS,
            &options,
        );
        let causal_moved = vision_block(
            &perturbed,
            &config,
            &weights,
            &cos,
            &sin,
            &VISION_CU_SEQLENS,
            &options,
        );
        assert_eq!(
            &causal_base[..config.dim as usize],
            &causal_moved[..config.dim as usize]
        );
    }

    #[test]
    fn zeroed_projections_leave_the_residual_stream_untouched() {
        // With every non-norm tensor zeroed, both branches contribute exactly 0,
        // so the block output must equal the input. A missing residual would make
        // the branch output (0) leak through instead.
        let config = config();
        let bag = zeroed_bag(&config);
        let (cos, sin) = cos_sin(&config);
        let input = build_input(&config);
        let out = vision_block(
            &input,
            &config,
            &bag,
            &cos,
            &sin,
            &VISION_CU_SEQLENS,
            &BlockOptions::default(),
        );
        for (index, (a, b)) in input.iter().zip(&out).enumerate() {
            assert!((a - b).abs() < 1e-6, "element {index}: {a} vs {b}");
        }
        // NOTE (honest): a zeroed bag cannot expose a DROPPED residual, because a
        // dropped `+ 0` is a no-op by construction. The observability of the two
        // residual-drop arms is asserted with the real bag in
        // `block_options_are_constructive_and_the_nondisc_set_is_explicit`; what
        // this test pins is that with both branches zeroed the block is exactly the
        // identity, i.e. both residuals are really added to the input.
    }

    #[test]
    fn the_outer_qkv_split_is_load_bearing() {
        let config = config();
        let bag = build_weights(&config);
        let (cos, sin) = cos_sin(&config);
        let input = build_input(&config);
        let reference = vision_block(
            &input,
            &config,
            &bag,
            &cos,
            &sin,
            &VISION_CU_SEQLENS,
            &BlockOptions::default(),
        );
        let inner = vision_block(
            &input,
            &config,
            &bag,
            &cos,
            &sin,
            &VISION_CU_SEQLENS,
            &BlockOptions {
                qkv_inner_split: true,
                ..BlockOptions::default()
            },
        );
        assert_ne!(reference, inner);
        // The reference split reads q from the first `dim` columns of the fused row.
        let fused = linear_bias(
            &vec![0.0f32; (config.seq * config.dim) as usize],
            config.seq,
            config.dim,
            bag.get("vb.attn.qkv.weight"),
            Some(bag.get("vb.attn.qkv.bias")),
            3 * config.dim,
        );
        let (q, _, _) = split_qkv(
            &fused,
            config.seq,
            config.dim,
            config.heads,
            config.head_dim(),
            false,
        );
        let bias = bag.get("vb.attn.qkv.bias");
        for i in 0..config.dim as usize {
            assert_eq!(
                q[i], bias[i],
                "q column {i} must read the first dim rows of the bias"
            );
        }
    }

    #[test]
    fn block_options_are_constructive_and_the_nondisc_set_is_explicit() {
        let config = config();
        let bag = build_weights(&config);
        let (cos, sin) = cos_sin(&config);
        let input = build_input(&config);
        let reference = vision_block(
            &input,
            &config,
            &bag,
            &cos,
            &sin,
            &VISION_CU_SEQLENS,
            &BlockOptions::default(),
        );

        // Every discriminating switch moves the output.
        let discriminating = [
            BlockOptions {
                causal: true,
                ..BlockOptions::default()
            },
            BlockOptions {
                single_segment: true,
                ..BlockOptions::default()
            },
            BlockOptions {
                rope_swapped_sign: true,
                ..BlockOptions::default()
            },
            BlockOptions {
                skip_attn_residual: true,
                ..BlockOptions::default()
            },
            BlockOptions {
                skip_mlp_residual: true,
                ..BlockOptions::default()
            },
            BlockOptions {
                qkv_inner_split: true,
                ..BlockOptions::default()
            },
        ];
        for options in discriminating {
            let out = vision_block(
                &input,
                &config,
                &bag,
                &cos,
                &sin,
                &VISION_CU_SEQLENS,
                &options,
            );
            assert_ne!(reference, out, "switch {options:?} changed nothing");
            assert!(
                !options.is_nondisc(),
                "switch {options:?} must not be registered nondisc"
            );
        }

        // The registered non-discriminating rewrites stay inside the case gate
        // (`f32_block`: atol 1e-5). The authoritative PASS evidence is the driver's
        // `nondisc-*.log`; this pins the bound the registration relies on.
        for options in [
            BlockOptions {
                rope_f64: true,
                ..BlockOptions::default()
            },
            BlockOptions {
                softmax_no_max_sub: true,
                ..BlockOptions::default()
            },
            BlockOptions {
                erf_gelu: true,
                ..BlockOptions::default()
            },
            BlockOptions {
                layernorm_f32: true,
                ..BlockOptions::default()
            },
        ] {
            assert!(options.is_nondisc());
            let out = vision_block(
                &input,
                &config,
                &bag,
                &cos,
                &sin,
                &VISION_CU_SEQLENS,
                &options,
            );
            let worst = reference
                .iter()
                .zip(&out)
                .map(|(a, b)| (a - b).abs())
                .fold(0f32, f32::max);
            assert!(
                worst <= 1e-5,
                "nondisc arm {options:?} left the gate: {worst}"
            );
        }
    }
}
