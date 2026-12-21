//! Layer 0 of MiMo-V2.6-Flash (embedding, full attention, dense TP-1 MLP) as the host sequence of
//! competitor kernels, with the P3 dump sites taken where the contract places them.
//!
//! The order is SGLang 0.5.23's `MiMoV2DecoderLayer.forward` for layer 0 at attention TP 1 and dense
//! FFN TP 1 (`--moe-dense-tp-size 1`): no gather, no combine, every op on the rank's own rows.
//!
//! | step | SGLang | device kernel (competitor artifact) |
//! |---|---|---|
//! | embedding | `VocabParallelEmbedding` (full vocab per rank), `F.embedding` | row gather (copies only) |
//! | input norm | `RMSNorm` (plain, no residual on layer 0) | FlashInfer 0.7.2 CuTe DSL `rmsnorm`, H 4096 |
//! | qkv | `Fp8LinearMethod`, DeepGEMM path | SGLang JIT `per_token_group_quant` + DeepGEMM `fp8_gemm_nt` N 13568 K 4096 |
//! | rope, v scale, kv | partial NeoX RoPE on 64 of 192 dims (theta 1e7 for full attention); `v * 0.707`; KV store | SGLang JIT `rotary_embedding`; ATen elementwise; SGLang JIT `kvcache` store |
//! | attention | FA4, causal, page 128, no sink and no window on full-attention layers | SGLang-vendored FA4 forward (`cute_aot` objects) |
//! | o_proj | `UnquantizedLinearMethod`: TGV for M <= 16, else `F.linear` | CuTe DSL TGV (tactic 18) / cuBLAS |
//! | post norm | `fused_add_rmsnorm(x, residual)` | FlashInfer 0.7.2 CuTe DSL `fused_add_rmsnorm` |
//! | gate_up | dense TP 1, N 32768 K 4096 | `per_token_group_quant` + DeepGEMM |
//! | act | `SiluAndMul` | SGLang JIT `silu_and_mul` (fast math) |
//! | down | N 4096 K 16384 | `per_token_group_quant` + DeepGEMM |
//!
//! Dump sites (written by `super::dump`): `attn_in.0.x` the embedding; `ffn_in.0.x` the o_proj
//! output and `ffn_in.0.residual` the embedding, both before the fused add + RMSNorm runs; `mlp0.in` its
//! output; `mlp0.out` the down GEMM output; `attn_in.1.x` = `mlp0.out` and `attn_in.1.residual` the
//! stream after the fused add.

use super::checkpoint::Checkpoint;
use super::load::{load_dense_down, load_dense_gate_up, load_qkv, QkvLayout, Ue8m0Linear};
use super::num::{bf16_to_f32, f32_to_bf16};
use crate::Result;

/// Hidden size.
pub const HIDDEN: usize = 4096;
/// Vocabulary (embedding and lm_head rows; untied, full on every rank).
pub const VOCAB: usize = 152_576;
/// Query heads (every layer).
pub const Q_HEADS: usize = 64;
/// q/k head dim and v head dim.
pub const QK_DIM: usize = 192;
pub const V_DIM: usize = 128;
/// Rotary dims: `int(192 * 0.334)` = 64, NeoX pairs (i, i + 32).
pub const ROPE_DIM: usize = 64;
/// Dense FFN width (layer 0 and the MTP layers).
pub const DENSE_INTER: usize = 16_384;
/// `layernorm_epsilon`.
pub const RMS_EPS: f32 = 1e-6;
/// `attention_value_scale`, applied to v before the KV write.
pub const V_SCALE: f32 = 0.707;
/// Full-attention layers (`hybrid_layer_pattern` 0); all others are sliding-window.
pub const FULL_ATTENTION_LAYERS: [usize; 9] = [0, 5, 11, 17, 23, 29, 35, 41, 47];
/// The sliding window as SGLang runs it: FA4 window (128, 0) sees 129 keys. The default of the serve option
/// `swa_keys` ([`check_swa_keys`]).
pub const SWA_KEYS: usize = 129;

/// The sliding-window key counts a server accepts: [`SWA_KEYS`] (the competitor's reading, the default) or one
/// less, 128 (the checkpoint's `sliding_window`, as the reference implementation's mask reads it).
pub fn check_swa_keys(keys: usize) -> std::result::Result<usize, String> {
    if keys == SWA_KEYS || keys == SWA_KEYS - 1 {
        Ok(keys)
    } else {
        Err(format!("swa_keys must be {} or {}, not {keys}", SWA_KEYS, SWA_KEYS - 1))
    }
}

/// The attention geometry of one layer.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AttnShape {
    pub layer: usize,
    pub kv_heads: usize,
    pub rope_theta: f32,
    /// Keys a query sees (window + itself) on sliding-window layers, the default [`SWA_KEYS`]; `None` for full
    /// attention. The kernels read the window a server runs from its `Layer0Config::swa_keys`.
    pub window_keys: Option<usize>,
    /// Learnable sink bias (bf16 [64]) on sliding-window layers only.
    pub sink: bool,
}

impl AttnShape {
    pub fn of_layer(layer: usize) -> AttnShape {
        if FULL_ATTENTION_LAYERS.contains(&layer) {
            AttnShape { layer, kv_heads: 4, rope_theta: 1e7, window_keys: None, sink: false }
        } else {
            AttnShape { layer, kv_heads: 8, rope_theta: 1e4, window_keys: Some(SWA_KEYS), sink: true }
        }
    }

    pub fn qkv_rows(&self) -> usize {
        Q_HEADS * QK_DIM + self.kv_heads * (QK_DIM + V_DIM)
    }

    pub fn qkv_layout(&self) -> QkvLayout {
        if self.window_keys.is_some() {
            QkvLayout::SWA
        } else {
            QkvLayout::GA
        }
    }
}

/// Layer-0 weights after the load transforms (host copies; the device backend uploads them).
pub struct Layer0Weights {
    pub input_ln: Vec<u16>,
    pub post_ln: Vec<u16>,
    pub qkv: Ue8m0Linear,
    /// bf16 `[4096, 8192]`, unquantized.
    pub o_proj: Vec<u16>,
    pub gate_up: Ue8m0Linear,
    pub down: Ue8m0Linear,
}

impl Layer0Weights {
    pub fn load(ck: &Checkpoint) -> Result<Self> {
        let shape = AttnShape::of_layer(0);
        let p = "model.layers.0";
        let qkv = load_qkv(&ck.fp8(&format!("{p}.self_attn.qkv_proj"), shape.qkv_rows(), HIDDEN)?, shape.qkv_layout());
        let gate = ck.fp8(&format!("{p}.mlp.gate_proj"), DENSE_INTER, HIDDEN)?;
        let up = ck.fp8(&format!("{p}.mlp.up_proj"), DENSE_INTER, HIDDEN)?;
        let gate_up = load_dense_gate_up(&gate, &up);
        drop((gate, up));
        let down = load_dense_down(&ck.fp8(&format!("{p}.mlp.down_proj"), HIDDEN, DENSE_INTER)?);
        Ok(Self {
            input_ln: ck.bf16(&format!("{p}.input_layernorm.weight"), &[HIDDEN as u64])?,
            post_ln: ck.bf16(&format!("{p}.post_attention_layernorm.weight"), &[HIDDEN as u64])?,
            qkv,
            o_proj: ck.bf16(&format!("{p}.self_attn.o_proj.weight"), &[HIDDEN as u64, (Q_HEADS * V_DIM) as u64])?,
            gate_up,
            down,
        })
    }
}

/// The linears of layer 0, as the ops name them.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Linear {
    Qkv,
    OProj,
    GateUp,
    Down,
}

/// The RMSNorm weights of layer 0.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Norm {
    /// `input_layernorm`.
    Input,
    /// `post_attention_layernorm`.
    Post,
}

/// The device operations of layer 0. One implementation launches the competitor's kernels; the fake
/// one runs on the host for the structural rehearsal. Backends hold the layer's weights.
pub trait Layer0Ops {
    /// An activation `[rows, cols]` bf16, where the backend keeps it.
    type Act;
    /// Embedding rows of the token ids.
    fn embed(&mut self, ids: &[i64]) -> Result<Self::Act>;
    /// Plain RMSNorm (new tensor).
    fn rmsnorm(&mut self, x: &Self::Act, which: Norm) -> Result<Self::Act>;
    /// In place: `residual = bf16(x + residual)`, `x = rmsnorm(residual)`.
    fn fused_add_rmsnorm(&mut self, x: &mut Self::Act, residual: &mut Self::Act, which: Norm) -> Result<()>;
    /// FP8 linear: per-token-group activation quant, then the DeepGEMM block-FP8 GEMM.
    fn fp8_linear(&mut self, x: &Self::Act, which: Linear) -> Result<Self::Act>;
    /// Split qkv, RoPE on q and k, v scale, KV write, attention; returns `[rows, 64 * 128]`.
    fn attention(&mut self, qkv: &Self::Act, positions: &[i64], shape: &AttnShape) -> Result<Self::Act>;
    /// Unquantized bf16 linear (o_proj).
    fn bf16_linear(&mut self, x: &Self::Act, which: Linear) -> Result<Self::Act>;
    /// `silu(gate) * up` over `[rows, 2 * I]` -> `[rows, I]`.
    fn silu_and_mul(&mut self, x: &Self::Act) -> Result<Self::Act>;
    /// A copy (the dump takes inputs of in-place kernels before they run).
    fn copy(&mut self, x: &Self::Act) -> Result<Self::Act>;
    /// Host copy of an activation: (bf16 bits, rows, cols).
    fn to_host(&mut self, x: &Self::Act) -> Result<(Vec<u16>, usize, usize)>;
}

/// One dumped site of the layer-0 forward: (site, slot, bf16 bits, rows, cols).
pub type Site = (&'static str, &'static str, Vec<u16>, usize, usize);

/// Run layer 0 on `ids` at `positions` and hand every dump site to `sink` in forward order. Returns layer 0's
/// output and the residual stream (layer 1's `attn_in.1.{x,residual}`).
pub fn forward_layer0<B: Layer0Ops>(
    b: &mut B,
    ids: &[i64],
    positions: &[i64],
    sink: &mut dyn FnMut(Site) -> Result<()>,
) -> Result<(B::Act, B::Act)> {
    assert_eq!(ids.len(), positions.len(), "one position per token");
    let shape = AttnShape::of_layer(0);
    let mut host = |b: &mut B, site: &'static str, slot: &'static str, x: &B::Act| -> Result<()> {
        let (v, r, c) = b.to_host(x)?;
        sink((site, slot, v, r, c))
    };
    let emb = b.embed(ids)?;
    host(b, "attn_in.0", "x", &emb)?;
    let normed = b.rmsnorm(&emb, Norm::Input)?;
    let qkv = b.fp8_linear(&normed, Linear::Qkv)?;
    let attn = b.attention(&qkv, positions, &shape)?;
    let mut x = b.bf16_linear(&attn, Linear::OProj)?;
    let mut residual = b.copy(&emb)?;
    host(b, "ffn_in.0", "x", &x)?;
    host(b, "ffn_in.0", "residual", &residual)?;
    b.fused_add_rmsnorm(&mut x, &mut residual, Norm::Post)?;
    host(b, "mlp0", "in", &x)?;
    let gu = b.fp8_linear(&x, Linear::GateUp)?;
    let act = b.silu_and_mul(&gu)?;
    let out = b.fp8_linear(&act, Linear::Down)?;
    host(b, "mlp0", "out", &out)?;
    host(b, "attn_in.1", "x", &out)?;
    host(b, "attn_in.1", "residual", &residual)?;
    Ok((out, residual))
}

/// The device kernels layer 0 needs, with the competitor artifact each one launches. A device backend
/// must bind every row before an S1 run; [`device_binding_gaps`] lists the rows not yet bound.
pub const DEVICE_PLAN: [(&str, &str); 11] = [
    ("embed", "row gather: the checkpoint rows uploaded unchanged (no kernel)"),
    ("rmsnorm", "FlashInfer 0.7.2 CuTe DSL rmsnorm H 4096 (CPU-built export object, TVM-FFI)"),
    ("fused_add_rmsnorm", "FlashInfer 0.7.2 CuTe DSL fused_add_rmsnorm H 4096 (CPU-built export object, TVM-FFI)"),
    ("act_quant", "SGLang 0.5.23 JIT per_token_group_quant (competitor .so, TVM-FFI)"),
    ("fp8_gemm", "DeepGEMM fp8_fp4_gemm_nt through the DeepGEMM TVM-FFI runtime and its AOT cache (kernel.cu equal to the competitor's)"),
    ("rope", "SGLang 0.5.23 JIT rotary_embedding (competitor .so, TVM-FFI), the competitor's own bf16 cos/sin table"),
    ("v_scale", "mimo26f_v_scale: the line's own one-line kernel, ATen's bf16 * 0.707 (bitwise check against ATen on the card)"),
    ("kv_store", "SGLang 0.5.23 JIT store_cache 1536/1024 (competitor .so, TVM-FFI)"),
    ("attention", "SGLang-vendored FA4 forward + combine, GA keys (competitor cute_aot objects, TVM-FFI)"),
    ("o_proj", "cuBLAS of the reference torch install, torch's call replicated (cublasGemmEx or cublasLtMatmul); M <= 16 the CuTe DSL TGV export, tactic 18 (S3 kit)"),
    ("silu_and_mul", "SGLang 0.5.23 JIT run_activation silu, fast math (competitor .so, TVM-FFI)"),
];

/// Ops of [`DEVICE_PLAN`] the device backend of this build does not bind (the `device` module binds all
/// eleven; o_proj at M <= 16 runs the TGV kernel of an S3 kit).
pub fn device_binding_gaps() -> Vec<&'static str> {
    Vec::new()
}

/// Host stand-in of the layer-0 ops, for the structural rehearsal of the S1 driver (MOCK).
///
/// Exact where the competitor's result is a pure data movement or a single rounding: the embedding
/// gather (bit-equal to SGLang's `F.embedding`), the residual add of the fused add + RMSNorm
/// (`bf16(x + residual)`, the dump contract's relation), and the copies. Everything else is a cheap
/// deterministic stand-in with the right shape, not the competitor's arithmetic, so a comparison
/// against the oracle fails from `ffn_in.0.x` on.
pub struct HostStandIn<'a> {
    ck: &'a Checkpoint,
    w: &'a Layer0Weights,
}

impl<'a> HostStandIn<'a> {
    pub fn new(ck: &'a Checkpoint, w: &'a Layer0Weights) -> Self {
        Self { ck, w }
    }

    fn norm(&self, which: Norm) -> &'a [u16] {
        match which {
            Norm::Input => &self.w.input_ln,
            Norm::Post => &self.w.post_ln,
        }
    }
}

/// A host activation.
pub struct HostAct {
    pub rows: usize,
    pub cols: usize,
    pub data: Vec<u16>,
}

pub(crate) fn host_rmsnorm(x: &[u16], cols: usize, weight: &[u16]) -> Vec<u16> {
    let mut out = Vec::with_capacity(x.len());
    for row in x.chunks_exact(cols) {
        let ss: f32 = row.iter().map(|&v| bf16_to_f32(v) * bf16_to_f32(v)).sum();
        let inv = 1.0 / (ss / cols as f32 + RMS_EPS).sqrt();
        out.extend(row.iter().zip(weight).map(|(&v, &g)| f32_to_bf16(bf16_to_f32(v) * inv * bf16_to_f32(g))));
    }
    out
}

/// `[rows, k]` -> `[rows, n]` stand-in: output column c takes input column c mod k.
fn stand_in_linear(x: &HostAct, n: usize) -> HostAct {
    let mut data = Vec::with_capacity(x.rows * n);
    for row in x.data.chunks_exact(x.cols) {
        data.extend((0..n).map(|c| row[c % x.cols]));
    }
    HostAct { rows: x.rows, cols: n, data }
}

impl Layer0Ops for HostStandIn<'_> {
    type Act = HostAct;

    fn embed(&mut self, ids: &[i64]) -> Result<HostAct> {
        let mut data = Vec::with_capacity(ids.len() * HIDDEN);
        for &id in ids {
            if id < 0 || id as usize >= VOCAB {
                return Err(crate::Error::new(format!("layer0: token id {id} outside the vocabulary")));
            }
            let row = self.ck.rows("model.embed_tokens.weight", id as u64, 1)?;
            data.extend(row.chunks_exact(2).map(|c| u16::from_le_bytes([c[0], c[1]])));
        }
        Ok(HostAct { rows: ids.len(), cols: HIDDEN, data })
    }

    fn rmsnorm(&mut self, x: &HostAct, which: Norm) -> Result<HostAct> {
        Ok(HostAct { rows: x.rows, cols: x.cols, data: host_rmsnorm(&x.data, x.cols, self.norm(which)) })
    }

    fn fused_add_rmsnorm(&mut self, x: &mut HostAct, residual: &mut HostAct, which: Norm) -> Result<()> {
        for (r, &v) in residual.data.iter_mut().zip(&x.data) {
            *r = f32_to_bf16(bf16_to_f32(v) + bf16_to_f32(*r));
        }
        x.data = host_rmsnorm(&residual.data, residual.cols, self.norm(which));
        Ok(())
    }

    fn fp8_linear(&mut self, x: &HostAct, which: Linear) -> Result<HostAct> {
        let n = match which {
            Linear::Qkv => AttnShape::of_layer(0).qkv_rows(),
            Linear::GateUp => 2 * DENSE_INTER,
            Linear::Down => HIDDEN,
            Linear::OProj => return Err(crate::Error::new("layer0: o_proj is not an FP8 linear")),
        };
        Ok(stand_in_linear(x, n))
    }

    fn attention(&mut self, qkv: &HostAct, positions: &[i64], _shape: &AttnShape) -> Result<HostAct> {
        if positions.len() != qkv.rows {
            return Err(crate::Error::new("layer0: positions and rows differ"));
        }
        Ok(stand_in_linear(qkv, Q_HEADS * V_DIM))
    }

    fn bf16_linear(&mut self, x: &HostAct, which: Linear) -> Result<HostAct> {
        if which != Linear::OProj {
            return Err(crate::Error::new("layer0: only o_proj is a bf16 linear"));
        }
        Ok(stand_in_linear(x, HIDDEN))
    }

    fn silu_and_mul(&mut self, x: &HostAct) -> Result<HostAct> {
        let half = x.cols / 2;
        let mut data = Vec::with_capacity(x.rows * half);
        for row in x.data.chunks_exact(x.cols) {
            data.extend((0..half).map(|c| {
                let g = bf16_to_f32(row[c]);
                f32_to_bf16(g / (1.0 + (-g).exp()) * bf16_to_f32(row[half + c]))
            }));
        }
        Ok(HostAct { rows: x.rows, cols: half, data })
    }

    fn copy(&mut self, x: &HostAct) -> Result<HostAct> {
        Ok(HostAct { rows: x.rows, cols: x.cols, data: x.data.clone() })
    }

    fn to_host(&mut self, x: &HostAct) -> Result<(Vec<u16>, usize, usize)> {
        Ok((x.data.clone(), x.rows, x.cols))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn attention_geometry_per_layer() {
        let ga = AttnShape::of_layer(0);
        assert_eq!(ga.qkv_rows(), 13_568);
        assert_eq!(ga.qkv_layout().rows(), 13_568);
        let swa = AttnShape::of_layer(1);
        assert_eq!(swa.qkv_rows(), 14_848);
        assert_eq!(swa.qkv_layout().rows(), 14_848);
        assert_eq!(swa.window_keys, Some(129));
        assert!(swa.sink && !ga.sink);
        assert_eq!((0..48).filter(|&l| AttnShape::of_layer(l).window_keys.is_none()).count(), 9);
        assert_eq!(ROPE_DIM, (192.0f64 * 0.334) as usize);
    }

    #[test]
    fn every_plan_row_is_bound_in_this_build() {
        assert!(device_binding_gaps().is_empty());
        assert_eq!(DEVICE_PLAN.len(), 11);
    }
}
