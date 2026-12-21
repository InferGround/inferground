//! Layer 0 over a [`Device`]: the competitor's kernels in SGLang 0.5.23's order, with SGLang's tensor
//! views.
//!
//! Each `*_args` function builds the TVM-FFI argument list of one competitor call exactly as SGLang's
//! Python wrapper hands it to the module (the source line of each wrapper is named there); the backend
//! allocates the buffers, fills the frames and launches. Nothing here computes model math on the host.

use super::fa4::{plan_full_attention, softmax_scale, Fa4Plan};
use super::ffi::{Arg, Dt, Frame, TensorArg};
use super::{BlasGemm, BlasOut, BlasPath, BlasReport, DevPtr, Device, Entry, Mxfp8Variant};
use super::ffi::Any;
use crate::mimo::checkpoint::{Checkpoint, MappedTensor};
use crate::mimo::layer0::{
    AttnShape, Layer0Ops, Layer0Weights, Linear, Norm, DENSE_INTER, HIDDEN, Q_HEADS, QK_DIM, ROPE_DIM, VOCAB,
    V_DIM,
};
use crate::mimo::load::Ue8m0Linear;
use crate::{Error, Result};

/// Slots per KV page.
pub const PAGE: usize = 128;
/// Pages of the competitor's full-attention pool in the dense TP-1 reference run (489,600 tokens plus the
/// padding page); the FA4 split count depends on it.
pub const REFERENCE_POOL_PAGES: usize = (489_600 + PAGE) / PAGE;
/// The RMSNorm epsilon exactly as SGLang hands it to FlashInfer: the Python float of config.json's
/// `layernorm_epsilon` (1e-06 as a double). The kernels take it as Float32, so `1e-6f32 as f64` would round
/// to the same float, but the argument is the competitor's own value.
pub const RMS_EPS_ARG: f64 = 1e-6;
/// torch's default cuBLAS workspace on this card (32 MiB), the size the o_proj replica hands cuBLAS.
pub const DEFAULT_BLAS_WORKSPACE: usize = 32 << 20;

fn err(m: impl Into<String>) -> Error {
    Error::new(format!("layer0 device: {}", m.into()))
}

fn bf16_2d(ptr: DevPtr, rows: usize, cols: usize) -> TensorArg {
    TensorArg::contiguous(ptr, Dt::Bf16, &[rows as i64, cols as i64])
}

/// The packed UE8M0 activation scales SGLang allocates for `[m, k]`: int32 `[m, k / 512]` with strides
/// `(1, align(m, 4))` (`create_per_token_group_quant_fp8_output_scale`, column major, TMA aligned). The
/// buffer holds `k / 512 * align(m, 4)` words; rows `m..align(m, 4)` are never written.
pub fn act_scale_view(ptr: DevPtr, m: usize, k: usize) -> TensorArg {
    let pitch = m.div_ceil(4) * 4;
    TensorArg::strided(ptr, Dt::I32, &[m as i64, (k / 512) as i64], &[1, pitch as i64])
}

pub fn act_scale_bytes(m: usize, k: usize) -> usize {
    m.div_ceil(4) * 4 * (k / 512) * 4
}

/// `rmsnorm(x, w, y, M, eps)` (FlashInfer `rmsnorm.py`, the TVM-FFI export of the compact H 4096 kernel).
pub fn rmsnorm_args(x: &TensorArg, w: DevPtr, y: &TensorArg, eps: f64) -> Vec<Arg> {
    let h = x.shape[1];
    vec![
        Arg::Tensor(x.clone()),
        Arg::Tensor(TensorArg::contiguous(w, Dt::Bf16, &[h])),
        Arg::Tensor(y.clone()),
        Arg::Int(x.shape[0]),
        Arg::Float(eps),
    ]
}

/// `fused_add_rmsnorm(x, residual, w, M, eps)`: `residual += x`, `x = rmsnorm(residual)`, both in place.
pub fn fused_add_rmsnorm_args(x: &TensorArg, residual: &TensorArg, w: DevPtr, eps: f64) -> Vec<Arg> {
    let h = x.shape[1];
    vec![
        Arg::Tensor(x.clone()),
        Arg::Tensor(residual.clone()),
        Arg::Tensor(TensorArg::contiguous(w, Dt::Bf16, &[h])),
        Arg::Int(x.shape[0]),
        Arg::Float(eps),
    ]
}

/// `module.per_token_group_quant(input, output_q, output_s)` (`per_token_group_quant.py`, the plain branch).
pub fn act_quant_args(input: &TensorArg, q: DevPtr, s: DevPtr) -> Vec<Arg> {
    let (m, k) = (input.shape[0] as usize, input.shape[1] as usize);
    vec![
        Arg::Tensor(input.clone()),
        Arg::Tensor(TensorArg::contiguous(q, Dt::E4m3, &[m as i64, k as i64])),
        Arg::Tensor(act_scale_view(s, m, k)),
    ]
}

/// DeepGEMM `fp8_fp4_gemm_nt(a, sfa, b, sfb, d, c, recipe, recipe_a, recipe_b, compiled_dims,
/// disable_ue8m0_cast, ...)` with the TVM-FFI runtime's 12 arguments; `b` is the weight `[n, k]` and `sfb`
/// its packed scales `[n, k / 512]` with strides `(1, n)`.
#[allow(clippy::too_many_arguments)]
pub fn fp8_gemm_args(a: DevPtr, sa: DevPtr, b: DevPtr, sb: DevPtr, d: DevPtr, m: usize, n: usize, k: usize) -> Vec<Arg> {
    let (mi, ni, ki, w) = (m as i64, n as i64, k as i64, (k / 512) as i64);
    vec![
        Arg::Tensor(TensorArg::contiguous(a, Dt::E4m3, &[mi, ki])),
        Arg::Tensor(act_scale_view(sa, m, k)),
        Arg::Tensor(TensorArg::contiguous(b, Dt::E4m3, &[ni, ki])),
        Arg::Tensor(TensorArg::strided(sb, Dt::I32, &[ni, w], &[1, ni])),
        Arg::Tensor(TensorArg::contiguous(d, Dt::Bf16, &[mi, ni])),
        Arg::None,
        Arg::None,
        Arg::None,
        Arg::None,
        Arg::Str(c""),
        Arg::Bool(false),
        Arg::None,
    ]
}

/// `module.rotary_embedding(positions, query, key, head_size, cos_sin_cache, is_neox)` on the q and k
/// column views of the qkv output (`rope.py`, through `RotaryEmbedding.forward_cuda`'s fallback for head
/// size 192), in place.
pub fn rope_args(positions: DevPtr, qkv: DevPtr, rows: usize, kv_heads: usize, cos_sin: DevPtr, table_rows: usize) -> Vec<Arg> {
    let pitch = (Q_HEADS * QK_DIM + kv_heads * (QK_DIM + V_DIM)) as i64;
    let k_off = (Q_HEADS * QK_DIM * 2) as u64;
    vec![
        Arg::Tensor(TensorArg::contiguous(positions, Dt::I64, &[rows as i64])),
        Arg::Tensor(TensorArg::strided(qkv, Dt::Bf16, &[rows as i64, (Q_HEADS * QK_DIM) as i64], &[pitch, 1])),
        Arg::Tensor(TensorArg::strided(qkv + k_off, Dt::Bf16, &[rows as i64, (kv_heads * QK_DIM) as i64], &[pitch, 1])),
        Arg::Int(QK_DIM as i64),
        Arg::Tensor(TensorArg::contiguous(cos_sin, Dt::Bf16, &[table_rows as i64, ROPE_DIM as i64])),
        Arg::Bool(true),
    ]
}

/// The `value_scale` the competitor passes to its fused verify kernel: the config's `attention_value_scale` as a
/// Python float.
pub const VALUE_SCALE_ARG: f64 = 0.707;

/// `module.run(qkv, query, key_cache, value_cache, cos_sin, positions, locations, value_scale)`
/// (`kernels/ops/attention/rope.py` `bf16_rope_scale_store`, through `RotaryEmbedding.try_bf16_rope_store`):
/// the packed qkv `[rows, pitch]`, the contiguous query `[rows, 64 * 192]` it writes, the layer's caches
/// `[slots, kv_heads, 192]` and `[slots, kv_heads, 128]`, the bf16 cos/sin table `[table_rows, 64]`, the rows'
/// positions and cache locations (int64).
#[allow(clippy::too_many_arguments)]
pub fn rope_scale_store_args(
    qkv: DevPtr,
    rows: usize,
    kv_heads: usize,
    query: DevPtr,
    k_cache: DevPtr,
    v_cache: DevPtr,
    slots: usize,
    cos_sin: DevPtr,
    table_rows: usize,
    positions: DevPtr,
    locations: DevPtr,
) -> Vec<Arg> {
    let pitch = (Q_HEADS * QK_DIM + kv_heads * (QK_DIM + V_DIM)) as i64;
    let (n, h) = (rows as i64, kv_heads as i64);
    vec![
        Arg::Tensor(TensorArg::strided(qkv, Dt::Bf16, &[n, pitch], &[pitch, 1])),
        Arg::Tensor(TensorArg::contiguous(query, Dt::Bf16, &[n, (Q_HEADS * QK_DIM) as i64])),
        Arg::Tensor(TensorArg::contiguous(k_cache, Dt::Bf16, &[slots as i64, h, QK_DIM as i64])),
        Arg::Tensor(TensorArg::contiguous(v_cache, Dt::Bf16, &[slots as i64, h, V_DIM as i64])),
        Arg::Tensor(TensorArg::contiguous(cos_sin, Dt::Bf16, &[table_rows as i64, ROPE_DIM as i64])),
        Arg::Tensor(TensorArg::contiguous(positions, Dt::I64, &[n])),
        Arg::Tensor(TensorArg::contiguous(locations, Dt::I64, &[n])),
        Arg::Float(VALUE_SCALE_ARG),
    ]
}

/// `module.store_cache(k, v, k_cache, v_cache, indices, size_limit, reserved_skip_index)` (`kvcache.py`):
/// `k` the key column view of qkv, `v` the scaled value rows, the caches `[slots, H * D]`, skip slot 0.
#[allow(clippy::too_many_arguments)]
pub fn kv_store_args(
    qkv: DevPtr,
    rows: usize,
    kv_heads: usize,
    v: DevPtr,
    k_cache: DevPtr,
    v_cache: DevPtr,
    slots: usize,
    indices: DevPtr,
) -> Vec<Arg> {
    let pitch = (Q_HEADS * QK_DIM + kv_heads * (QK_DIM + V_DIM)) as i64;
    let k_off = (Q_HEADS * QK_DIM * 2) as u64;
    let (kw, vw) = ((kv_heads * QK_DIM) as i64, (kv_heads * V_DIM) as i64);
    vec![
        Arg::Tensor(TensorArg::strided(qkv + k_off, Dt::Bf16, &[rows as i64, kw], &[pitch, 1])),
        Arg::Tensor(TensorArg::contiguous(v, Dt::Bf16, &[rows as i64, vw])),
        Arg::Tensor(TensorArg::contiguous(k_cache, Dt::Bf16, &[slots as i64, kw])),
        Arg::Tensor(TensorArg::contiguous(v_cache, Dt::Bf16, &[slots as i64, vw])),
        Arg::Tensor(TensorArg::contiguous(indices, Dt::I64, &[rows as i64])),
        Arg::Int(slots as i64),
        Arg::Int(0),
    ]
}

/// The KV layout of one extend forward of one request (a whole prompt, or one chunk of it after the chunks
/// before it): position `p` sits in slot `128 + p` of the layer's pool (page 0 holds the reserved slot 0), so
/// the request's page-table row is `1..=ceil(seq_len / 128)` and the call's `seqused_k` (`cache_seqlens`) is
/// the request's whole length so far, `prefix + rows` (`flashattention_backend.py`: `cache_seqlens_int32 =
/// seq_lens`, `page_table = req_to_token[:, :max_seq_len_k]`, `cu_seqlens_q` from the extend lengths). The
/// positions must be consecutive. Returns (the rows' slots, `seqused_k`, pages of the table row).
pub fn extend_kv(positions: &[i64]) -> Result<(Vec<i64>, i32, usize)> {
    let first = *positions.first().ok_or_else(|| err("an extend forward without rows"))?;
    if first < 0 || positions.iter().enumerate().any(|(i, &p)| p != first + i as i64) {
        return Err(err("the positions of an extend forward are not consecutive from the cached prefix"));
    }
    let seq = first as usize + positions.len();
    let slots = positions.iter().map(|&p| PAGE as i64 + p).collect();
    Ok((slots, seq as i32, seq.div_ceil(PAGE)))
}

/// The paged attention call's device tensors: `batch` requests, the rows of one forward over their cached
/// prefixes (`cu_seqlens_q [batch + 1]`, `seqused_k [batch]`, `page_table [batch, page_table_width]`).
#[derive(Clone, Copy, Debug)]
pub struct Fa4Call {
    pub batch: usize,
    pub q: DevPtr,
    pub k_cache: DevPtr,
    pub v_cache: DevPtr,
    pub pool_pages: usize,
    pub kv_heads: usize,
    pub rows: usize,
    pub cu_seqlens_q: DevPtr,
    pub seqused_k: DevPtr,
    pub page_table: DevPtr,
    pub page_table_width: usize,
    /// bf16 `[rows, 64, 128]` (no split) or fp32 `[splits, rows, 64, 128]`.
    pub out: DevPtr,
    /// fp32 `[64, rows]` (no split) or `[splits, 64, rows]`.
    pub lse: DevPtr,
    pub splits: usize,
    /// `(window_size_left, window_size_right)` of a sliding-window call (`(128, 0)`); None on full attention.
    pub window: Option<(i64, i64)>,
    /// The learnable sink, bf16 `[64]`; None on full attention.
    pub sink: Option<DevPtr>,
}

/// FA4 forward, the 21 positional arguments of the cute_aot export (`interface.py` `call_args` for SM100):
/// `mQ, mK, mV, mO, mLSE, softmax_scale, mCuSeqlensQ, mCuSeqlensK, mSeqUsedQ, mSeqUsedK, mPageTable,
/// window_size_left, window_size_right, learnable_sink, descale_tensors, blocksparse_tensors, aux_data,
/// mBias, mSFQ, mSFK, mSFV`.
pub fn fa4_fwd_args(c: &Fa4Call) -> Vec<Arg> {
    let (t, h, hk) = (c.rows as i64, Q_HEADS as i64, c.kv_heads as i64);
    let (dqk, dv, pages, page) = (QK_DIM as i64, V_DIM as i64, c.pool_pages as i64, PAGE as i64);
    let (out, lse) = if c.splits > 1 {
        let s = c.splits as i64;
        (TensorArg::contiguous(c.out, Dt::F32, &[s, t, h, dv]), TensorArg::contiguous(c.lse, Dt::F32, &[s, h, t]))
    } else {
        (TensorArg::contiguous(c.out, Dt::Bf16, &[t, h, dv]), TensorArg::contiguous(c.lse, Dt::F32, &[h, t]))
    };
    vec![
        Arg::Tensor(TensorArg::contiguous(c.q, Dt::Bf16, &[t, h, dqk])),
        Arg::Tensor(TensorArg::contiguous(c.k_cache, Dt::Bf16, &[pages, page, hk, dqk])),
        Arg::Tensor(TensorArg::contiguous(c.v_cache, Dt::Bf16, &[pages, page, hk, dv])),
        Arg::Tensor(out),
        Arg::Tensor(lse),
        Arg::Float(softmax_scale()),
        Arg::Tensor(TensorArg::contiguous(c.cu_seqlens_q, Dt::I32, &[c.batch as i64 + 1])),
        Arg::None,
        Arg::None,
        Arg::Tensor(TensorArg::contiguous(c.seqused_k, Dt::I32, &[c.batch as i64])),
        Arg::Tensor(TensorArg::contiguous(c.page_table, Dt::I32, &[c.batch as i64, c.page_table_width as i64])),
        c.window.map_or(Arg::None, |w| Arg::Int(w.0)),
        c.window.map_or(Arg::None, |w| Arg::Int(w.1)),
        c.sink.map_or(Arg::None, |p| Arg::Tensor(TensorArg::contiguous(p, Dt::Bf16, &[h]))),
        Arg::None,
        Arg::None,
        Arg::NonePair,
        Arg::None,
        Arg::None,
        Arg::None,
        Arg::None,
    ]
}

/// FA4 combine (`_flash_attn_fwd_combine(out_partial, lse_partial.transpose(-1, -2), out,
/// lse.transpose(-1, -2), cu_seqlens_q, seqused=None)`): 9 arguments, the last four None.
pub fn fa4_combine_args(c: &Fa4Call, out: DevPtr, lse: DevPtr) -> Vec<Arg> {
    let (s, t, h, dv) = (c.splits as i64, c.rows as i64, Q_HEADS as i64, V_DIM as i64);
    vec![
        Arg::Tensor(TensorArg::contiguous(c.out, Dt::F32, &[s, t, h, dv])),
        Arg::Tensor(TensorArg::strided(c.lse, Dt::F32, &[s, t, h], &[h * t, 1, t])),
        Arg::Tensor(TensorArg::contiguous(out, Dt::Bf16, &[t, h, dv])),
        Arg::Tensor(TensorArg::strided(lse, Dt::F32, &[t, h], &[1, t])),
        Arg::Tensor(TensorArg::contiguous(c.cu_seqlens_q, Dt::I32, &[c.batch as i64 + 1])),
        Arg::None,
        Arg::None,
        Arg::None,
        Arg::None,
    ]
}

/// FlashInfer's CuTe DSL `mxfp8_quantize(x, is_sf_swizzled_layout=False)` for H 4096 (the compiled linear
/// kernel's TVM-FFI call): `input` bf16 `[m, 4096]`, `out` uint8 `[m, 4096]`, `scales` uint8 `[m * 128]`,
/// `total_sf_blocks = m * 128`, `num_blocks = min(ceil(total / SF_BLOCKS_PER_TB), 148 * 4)`.
pub fn mxfp8_args(input: &TensorArg, out: DevPtr, scales: DevPtr) -> (Mxfp8Variant, Vec<Arg>) {
    let (m, k) = (input.shape[0] as usize, input.shape[1] as usize);
    let total = m * (k / 32);
    let v = Mxfp8Variant::for_rows(m);
    let blocks = total.div_ceil(v.sf_blocks_per_tb()).min(148 * 4);
    (
        v,
        vec![
            Arg::Tensor(input.clone()),
            Arg::Tensor(TensorArg::contiguous(out, Dt::U8, &[m as i64, k as i64])),
            Arg::Tensor(TensorArg::contiguous(scales, Dt::U8, &[total as i64])),
            Arg::Int(total as i64),
            Arg::Int(blocks as i64),
        ],
    )
}

/// Local experts per EP rank, routed experts, top-k, the MoE intermediate size.
pub const LOCAL_EXPERTS: usize = 32;
pub const ROUTED_EXPERTS: usize = 256;
pub const TOP_K: usize = 8;
pub const MOE_INTER: usize = 2048;

/// The device tensors of one fused MoE call (one EP rank, all gathered rows).
#[derive(Clone, Copy, Debug)]
pub struct MoeCall {
    pub m: usize,
    /// int32 / fp32 `[m, 8]`, the router's output.
    pub ids: DevPtr,
    pub weights: DevPtr,
    /// MXFP8 activations: e4m3 `[m, 4096]` and the linear scale bytes viewed e4m3 `[m, 128]`.
    pub hidden: DevPtr,
    pub hidden_scale: DevPtr,
    /// uint8 `[32, 4096, 2048]`, e4m3 `[32, 4096, 128]`, uint8 `[32, 4096, 1024]`, e4m3 `[32, 4096, 64]`.
    pub w13: DevPtr,
    pub w13_scale: DevPtr,
    pub w2: DevPtr,
    pub w2_scale: DevPtr,
    /// The three fp32 `[32]` ones buffers (`output1_scale_scalar`, `output1_scale_gate_scalar`,
    /// `output2_scale_scalar`).
    pub ones: [DevPtr; 3],
    pub local_offset: usize,
    /// bf16 `[m, 4096]`.
    pub output: DevPtr,
    /// `[tile_n, config]` of the autotune cache for this row count.
    pub tactic: [i64; 2],
}

/// FlashInfer's `RoutingInputMode.UnpackedPrecomputed` (`tllm_enums.py`; the third member of the launcher's
/// `enum class RoutingInputMode`): separate int32 expert ids and fp32 / bf16 weights, both inputs. The
/// launcher's comments call it "Mode 3", but its value is 2. Any other value falls through the launcher's
/// switch: the ids are then read as packed `(score, idx)` pairs and the weights at the default bf16 dtype.
pub const ROUTING_UNPACKED_PRECOMPUTED: i64 = 2;
/// SGLang's `RoutingMethodType.TopK` and FlashInfer's `ActivationType.Swiglu`.
pub const ROUTING_METHOD_TOPK: i64 = 5;
pub const ACTIVATION_SWIGLU: i64 = 3;

/// `trtllm_fp4_block_scale_moe`'s 43 arguments as `trtllm_fp4_block_scale_routed_moe` passes them for
/// SGLang's MXFP4 method with a standard top-k output: routing input mode unpacked precomputed (2: int32 ids
/// and fp32 weights), TopK routing (5), one group, scaling 1.0, finalize on, PDL (m <= 8192), SwiGLU (3),
/// norm_topk_prob true, the tactic as `Array<int64_t>`, two empty `Array<Tensor>`.
pub fn fused_moe_args(c: &MoeCall) -> Vec<Arg> {
    let (m, h, le) = (c.m as i64, HIDDEN as i64, LOCAL_EXPERTS as i64);
    let i2 = (2 * MOE_INTER) as i64;
    let t = |p, dt, shape: &[i64]| Arg::Tensor(TensorArg::contiguous(p, dt, shape));
    vec![
        Arg::Int(ROUTING_UNPACKED_PRECOMPUTED),
        Arg::None,
        t(c.ids, Dt::I32, &[m, TOP_K as i64]),
        t(c.weights, Dt::F32, &[m, TOP_K as i64]),
        Arg::None,
        t(c.hidden, Dt::E4m3, &[m, h]),
        t(c.hidden_scale, Dt::E4m3, &[m, h / 32]),
        t(c.w13, Dt::U8, &[le, i2, h / 2]),
        t(c.w13_scale, Dt::E4m3, &[le, i2, h / 32]),
        Arg::None,
        Arg::None,
        Arg::None,
        Arg::None,
        Arg::None,
        t(c.w2, Dt::U8, &[le, h, MOE_INTER as i64 / 2]),
        t(c.w2_scale, Dt::E4m3, &[le, h, MOE_INTER as i64 / 32]),
        Arg::None,
        t(c.ones[0], Dt::F32, &[le]),
        t(c.ones[1], Dt::F32, &[le]),
        t(c.ones[2], Dt::F32, &[le]),
        Arg::None,
        Arg::Int(ROUTED_EXPERTS as i64),
        Arg::Int(TOP_K as i64),
        Arg::Int(0),
        Arg::Int(1),
        Arg::Int(1),
        Arg::Int(MOE_INTER as i64),
        Arg::Int(c.local_offset as i64),
        Arg::Int(le),
        Arg::Float(1.0),
        Arg::Int(ROUTING_METHOD_TOPK),
        Arg::Bool(true),
        Arg::Bool(c.m <= 8192),
        Arg::Int(ACTIVATION_SWIGLU),
        t(c.output, Dt::Bf16, &[m, h]),
        Arg::IntArray(c.tactic.to_vec()),
        Arg::Bool(true),
        Arg::None,
        Arg::EmptyArray,
        Arg::EmptyArray,
        Arg::Bool(false),
        Arg::None,
        Arg::None,
    ]
}

/// The torch name of a tensor dtype (as the competitor's sources spell it).
pub fn torch_dtype(d: Dt) -> &'static str {
    match d {
        Dt::Bf16 => "bfloat16",
        Dt::F32 => "float32",
        Dt::I32 => "int32",
        Dt::I64 => "int64",
        Dt::E4m3 => "float8_e4m3fn",
        Dt::U8 => "uint8",
    }
}

/// One JSON entry per argument of a call: its kind and, for scalars, its value; for tensors, the dtype and
/// shape. The `moe-call` self-test prints the fused MoE call this way so a host script can hold it against
/// the competitor's own sources (enum values, the launcher's signature, SGLang's call).
pub fn describe_args(args: &[Arg]) -> Vec<serde_json::Value> {
    use serde_json::json;
    args.iter()
        .map(|a| match a {
            Arg::None => json!({"kind": "none"}),
            Arg::Tensor(t) | Arg::OwnedTensor(t) => json!({"kind": "tensor", "dtype": torch_dtype(t.dtype), "shape": t.shape}),
            Arg::Int(v) => json!({"kind": "int", "value": v}),
            Arg::Float(v) => json!({"kind": "float", "value": v}),
            Arg::Bool(v) => json!({"kind": "bool", "value": v}),
            Arg::Str(v) => json!({"kind": "str", "value": v.to_string_lossy()}),
            Arg::NonePair => json!({"kind": "none_pair"}),
            Arg::IntArray(v) => json!({"kind": "int_array", "value": v}),
            Arg::EmptyArray => json!({"kind": "empty_array"}),
            Arg::Prebuilt(_) => json!({"kind": "object"}),
        })
        .collect()
}

/// [`describe_args`] with the strides of every tensor and whether the callee takes it as an owned
/// `ffi::Tensor`: the form of the engine's call log (`p3-s3-checks.py call-args` holds it against the
/// competitor's sources).
pub fn describe_call(args: &[Arg]) -> Vec<serde_json::Value> {
    use serde_json::json;
    args.iter()
        .zip(describe_args(args))
        .map(|(a, mut d)| {
            if let Arg::Tensor(t) | Arg::OwnedTensor(t) = a {
                d["strides"] = json!(t.strides);
                d["owned"] = json!(matches!(a, Arg::OwnedTensor(_)));
            }
            d
        })
        .collect()
}

/// The custom all-reduce `module.all_reduce(comm, input, algo, None, use_multicast)` as
/// `CustomAllReduceV2.custom_all_reduce` passes it in eager mode and under capture alike: `graph_params` None,
/// `use_multicast` true only for `2shot_pull` (the multicast range of the world-8 config); `input` is a bf16
/// tensor the callee takes as an owned `ffi::Tensor`. None when the competitor would not run the custom
/// all-reduce at this size.
pub fn all_reduce_args(comm: Any, input: &TensorArg) -> Option<Vec<Arg>> {
    let bytes = input.shape.iter().product::<i64>() as usize * 2;
    let (algo, mc) = match custom_all_reduce_algo(bytes)? {
        "1shot_push" => (c"1shot_push", false),
        "2shot_push" => (c"2shot_push", false),
        _ => (c"2shot_pull", true),
    };
    Some(vec![Arg::Prebuilt(comm), Arg::OwnedTensor(input.clone()), Arg::Str(algo), Arg::None, Arg::Bool(mc)])
}

/// Bytes of one push slot of the world-8 communicator: `max(1shot_push threshold, two_shot_push_slot_bytes(8 MiB,
/// 8))` = 2 MiB (`_init_workspace`; the competitor's log: symmetric memory 48.01 MB).
pub const AR_PUSH_SLOT_BYTES: usize = 2 << 20;
/// Bytes of the pull workspace: the config's pull ceiling (128 MiB) clipped to the default `max_size`
/// (`SGLANG_CUSTOM_ALL_REDUCE_V2_MAX_SIZE_KB`, 16 MiB).
pub const AR_PULL_BYTES: usize = 16 << 20;
/// The pull plane's semaphores (`num_pull_blocks` 96 for world 8 on SM100), 128 bytes each.
pub const AR_PULL_BLOCKS: usize = 96;
pub const AR_SEMAPHORE_BYTES: usize = 128;
/// `num_mc_blocks` of world 8 (`set_pull_multicast_blocks`).
pub const AR_MC_BLOCKS: usize = 32;
/// The push plane's counter blocks (`num_push_blocks` = the SM count).
pub const AR_PUSH_BLOCKS: usize = 148;

/// The communicator the device builds for `world` ranks, described without addresses (the planes' views and
/// the multicast offsets), for the call log the host check holds against `_init_workspace`.
pub fn communicator_desc(world: usize) -> serde_json::Value {
    let (pull, sem, total) = ar_layout(world);
    serde_json::json!({
        "call": "communicator_layout",
        "symmetric_bytes": total,
        "zeroed": true,
        "push_plane": {"rank_arg": "rank", "world": world, "workspaces": {"count": world, "dtype": "uint8", "shape": [2 * world, AR_PUSH_SLOT_BYTES], "offset": 0},
                        "counter": {"dtype": "uint8", "shape": [AR_PUSH_BLOCKS, 4]}, "mc_workspace_offset": 0},
        "pull_plane": {"rank_arg": "rank", "world": world, "workspaces": {"count": world, "dtype": "uint8", "shape": [AR_PULL_BYTES], "offset": pull},
                        "semaphores": {"count": world, "dtype": "uint8", "shape": [AR_PULL_BLOCKS, AR_SEMAPHORE_BYTES], "offset": sem},
                        "mc_workspace_offset": pull, "mc_semaphore_offset": sem},
        "pull_multicast_blocks": AR_MC_BLOCKS,
    })
}

/// The byte offsets of the one symmetric allocation per rank, `[2 * world push slots | pull buffer | pull
/// semaphores]`: (pull offset, semaphore offset, total bytes).
pub fn ar_layout(world: usize) -> (usize, usize, usize) {
    let push = 2 * world * AR_PUSH_SLOT_BYTES;
    let sem = push + AR_PULL_BYTES;
    (push, sem, sem + AR_SEMAPHORE_BYTES * AR_PULL_BLOCKS)
}

/// The algorithm `CustomAllReduceV2._pick_config` picks on SM100 for world 8, in eager mode (every gather of a
/// prefill) and under capture (the decode gathers of 8 rows, 64 KiB): `1shot_push` up to 256 KiB,
/// `2shot_push` up to 8 MiB, then `2shot_pull` with multicast (the eager multicast range, clipped to the
/// 16 MiB pull workspace: up to 2048 rows); above that the competitor leaves the custom all-reduce (None).
/// The graph heuristic's multicast range starts at 8 MiB too, so both modes agree at every size.
pub fn custom_all_reduce_algo(nbytes: usize) -> Option<&'static str> {
    if nbytes <= 256 << 10 {
        Some("1shot_push")
    } else if nbytes <= 8 << 20 {
        Some("2shot_push")
    } else if nbytes <= AR_PULL_BYTES {
        Some("2shot_pull")
    } else {
        None
    }
}

/// `module.run_activation(input_2d, out_2d, "silu")` (`activation.py`).
pub fn silu_and_mul_args(input: &TensorArg, out: DevPtr) -> Vec<Arg> {
    let (m, w) = (input.shape[0], input.shape[1] / 2);
    vec![Arg::Tensor(input.clone()), Arg::Tensor(TensorArg::contiguous(out, Dt::Bf16, &[m, w])), Arg::Str(c"silu")]
}

/// A device activation `[rows, cols]` bf16, row-major contiguous.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DeviceAct {
    pub ptr: DevPtr,
    pub rows: usize,
    pub cols: usize,
}

impl DeviceAct {
    pub(super) fn view(&self) -> TensorArg {
        bf16_2d(self.ptr, self.rows, self.cols)
    }
}

/// One launch of the layer-0 path, for the run report.
#[derive(Clone, Debug, PartialEq)]
pub struct Launch {
    pub op: &'static str,
    pub detail: String,
}

/// Run settings of the device backend.
#[derive(Clone, Debug)]
pub struct Layer0Config {
    pub pool_pages: usize,
    /// Keys a sliding-window query reads, itself included ([`crate::mimo::layer0::check_swa_keys`]).
    pub swa_keys: usize,
    pub oproj: BlasPath,
    pub workspace_bytes: usize,
    /// The CUDA device ordinal the tensors are labelled with.
    pub device_id: i32,
    /// bf16 `[rows, 64]` cos / sin table of the full-attention RoPE (theta 1e7), as the competitor's
    /// `RotaryEmbedding` holds it after its first cast to the query dtype.
    pub rope_table: Vec<u16>,
}

impl Layer0Config {
    /// FA4's `(window_size_left, window_size_right)` of the sliding-window layers: the keys before the query.
    pub fn swa_window(&self) -> (i64, i64) {
        (self.swa_keys as i64 - 1, 0)
    }
}

/// The embedding table's name in the checkpoint: bf16 `[VOCAB, HIDDEN]`.
const EMBEDDING: &str = "model.embed_tokens.weight";

/// An FP8 linear on the device: e4m3 `[n, k]` and the packed UE8M0 scales.
#[derive(Clone, Copy, Debug)]
pub(super) struct DeviceLinear {
    pub(super) weight: DevPtr,
    pub(super) scales: DevPtr,
    pub(super) n: usize,
    pub(super) k: usize,
}

/// The layer-0 ops over a device.
pub struct DeviceLayer0<'a, D: Device> {
    pub dev: D,
    pub cfg: Layer0Config,
    ck: &'a Checkpoint,
    /// The embedding table, mapped ([`DeviceLayer0::map_embedding`]); without it every row is read from its file.
    embedding: Option<MappedTensor>,
    pub(super) input_ln: DevPtr,
    pub(super) post_ln: DevPtr,
    pub(super) qkv: DeviceLinear,
    pub(super) gate_up: DeviceLinear,
    pub(super) down: DeviceLinear,
    pub(super) o_proj: DevPtr,
    pub(super) rope: DevPtr,
    pub(super) rope_rows: usize,
    /// The full-attention KV pool the layer-0 path writes and reads (layer 0's; an S2 forward points it at
    /// the pool of the full-attention layer it runs).
    pub(super) k_cache: DevPtr,
    pub(super) v_cache: DevPtr,
    pub launches: Vec<Launch>,
    pub blas: Vec<BlasReport>,
    /// When set, the dump sites are not downloaded (an end-to-end run that only samples): the site sink
    /// gets empty data.
    pub sites_off: bool,
}

pub(super) fn upload_bf16<D: Device>(dev: &mut D, v: &[u16]) -> Result<DevPtr> {
    let bytes: Vec<u8> = v.iter().flat_map(|x| x.to_le_bytes()).collect();
    let p = dev.alloc(bytes.len())?;
    dev.upload(p, &bytes)?;
    Ok(p)
}

/// A large weight no stand-in reads (GEMM operands): [`Device::alloc_weight`] memory.
pub(super) fn upload_weight<D: Device>(dev: &mut D, bytes: &[u8]) -> Result<DevPtr> {
    let p = dev.alloc_weight(bytes.len())?;
    dev.upload(p, bytes)?;
    Ok(p)
}

pub(super) fn upload_linear<D: Device>(dev: &mut D, l: &Ue8m0Linear) -> Result<DeviceLinear> {
    let weight = upload_weight(dev, &l.weight)?;
    let scales = upload_weight(dev, &l.storage_bytes())?;
    Ok(DeviceLinear { weight, scales, n: l.n, k: l.k })
}

impl<'a, D: Device> DeviceLayer0<'a, D> {
    /// Uploads the layer-0 weights and the RoPE table and allocates the full-attention KV pool.
    pub fn new(mut dev: D, ck: &'a Checkpoint, w: &Layer0Weights, cfg: Layer0Config) -> Result<Self> {
        if cfg.rope_table.is_empty() || !cfg.rope_table.len().is_multiple_of(ROPE_DIM) {
            return Err(err("the RoPE table must be [rows, 64] bf16"));
        }
        if cfg.pool_pages < 2 {
            return Err(err("the KV pool needs the reserved page and at least one more"));
        }
        let input_ln = upload_bf16(&mut dev, &w.input_ln)?;
        let post_ln = upload_bf16(&mut dev, &w.post_ln)?;
        let qkv = upload_linear(&mut dev, &w.qkv)?;
        let gate_up = upload_linear(&mut dev, &w.gate_up)?;
        let down = upload_linear(&mut dev, &w.down)?;
        let o_proj = upload_weight(&mut dev, &crate::mimo::dump::bf16_bytes(&w.o_proj))?;
        let rope = upload_bf16(&mut dev, &cfg.rope_table)?;
        let rope_rows = cfg.rope_table.len() / ROPE_DIM;
        let kv_heads = AttnShape::of_layer(0).kv_heads;
        let slots = cfg.pool_pages * PAGE;
        let k_cache = dev.alloc(slots * kv_heads * QK_DIM * 2)?;
        let v_cache = dev.alloc(slots * kv_heads * V_DIM * 2)?;
        Ok(Self {
            dev,
            cfg,
            ck,
            embedding: None,
            input_ln,
            post_ln,
            qkv,
            gate_up,
            down,
            o_proj,
            rope,
            rope_rows,
            k_cache,
            v_cache,
            launches: Vec::new(),
            blas: Vec::new(),
            sites_off: false,
        })
    }

    pub(super) fn act(&mut self, rows: usize, cols: usize) -> Result<DeviceAct> {
        Ok(DeviceAct { ptr: self.dev.alloc(rows * cols * 2)?, rows, cols })
    }

    pub(super) fn call(&mut self, op: &'static str, entry: Entry, args: Vec<Arg>) -> Result<()> {
        self.launches.push(Launch { op, detail: entry.role() });
        let mut frame = Frame::new(args);
        self.dev.call(entry, &mut frame).map_err(|e| err(format!("{op} ({}): {e}", entry.role())))
    }

    pub(super) fn upload_i32(&mut self, v: &[i32]) -> Result<DevPtr> {
        let bytes: Vec<u8> = v.iter().flat_map(|x| x.to_le_bytes()).collect();
        let p = self.dev.alloc(bytes.len())?;
        self.dev.upload(p, &bytes)?;
        Ok(p)
    }

    pub(super) fn upload_i64(&mut self, v: &[i64]) -> Result<DevPtr> {
        let bytes: Vec<u8> = v.iter().flat_map(|x| x.to_le_bytes()).collect();
        let p = self.dev.alloc(bytes.len())?;
        self.dev.upload(p, &bytes)?;
        Ok(p)
    }

    /// In place: `residual = bf16(x + residual)`, `x = rmsnorm(residual)` with the RMSNorm weight `w`.
    pub(super) fn fused_add_rmsnorm_on(&mut self, x: &DeviceAct, residual: &DeviceAct, w: DevPtr) -> Result<()> {
        if (x.rows, x.cols) != (residual.rows, residual.cols) {
            return Err(err("fused add + RMSNorm operands differ in shape"));
        }
        self.call("fused_add_rmsnorm", Entry::FusedAddRmsNorm, fused_add_rmsnorm_args(&x.view(), &residual.view(), w, RMS_EPS_ARG))
    }

    /// The FP8 linear `l` on `x`: per-token-group activation quant, then the DeepGEMM GEMM.
    pub(super) fn fp8_linear_on(&mut self, x: &DeviceAct, l: DeviceLinear) -> Result<DeviceAct> {
        if x.cols != l.k {
            return Err(err(format!("fp8 linear: input has {} columns, the weight {}", x.cols, l.k)));
        }
        let m = x.rows;
        let q = self.dev.alloc(m * l.k)?;
        let s = self.dev.alloc(act_scale_bytes(m, l.k))?;
        self.call("act_quant", Entry::ActQuant, act_quant_args(&x.view(), q, s))?;
        let d = self.act(m, l.n)?;
        self.call("fp8_gemm", Entry::Fp8Gemm, fp8_gemm_args(q, s, l.weight, l.scales, d.ptr, m, l.n, l.k))?;
        Ok(d)
    }

    /// One bf16 GEMM through cuBLAS as torch issues `F.linear(x, W)` / `mm(x, W.t(), out_dtype)`: `x`
    /// `[rows, k]` bf16 (row pitch `k`), `W` `[n, k]`, the output `[rows, n]` in `out` (new memory).
    pub(super) fn blas_linear(&mut self, op: &'static str, x: DevPtr, rows: usize, k: usize, w: DevPtr, n: usize, path: BlasPath, out: BlasOut) -> Result<DevPtr> {
        let c = self.dev.alloc(rows * n * out.bytes())?;
        let g = BlasGemm {
            path,
            m: n as i32,
            n: rows as i32,
            k: k as i32,
            a: w,
            lda: k as i32,
            b: x,
            ldb: k as i32,
            c,
            ldc: n as i32,
            workspace_bytes: self.cfg.workspace_bytes,
            out,
        };
        self.launches.push(Launch { op, detail: format!("cublas {} m {rows}", path.name()) });
        let r = self.dev.gemm_bf16(&g)?;
        self.blas.push(r);
        Ok(c)
    }

    /// o_proj with the weight `w` (`[4096, 8192]` bf16) through `path`.
    pub(super) fn oproj_on(&mut self, x: &DeviceAct, w: DevPtr, path: BlasPath) -> Result<DeviceAct> {
        if x.cols != Q_HEADS * V_DIM {
            return Err(err("o_proj input must be [rows, 8192]"));
        }
        if x.rows <= 16 {
            // SGLang routes M 1..=16 of this shape (N 4096, K 8192) to the CuTe DSL TGV GEMM, tactic 18
            // (`use_cutedsl_bf16_gemm`, `_MUSE_SPARK_TGV_M_RANGES`, `_pick_tactic`), into a new tensor.
            let c = self.act(x.rows, HIDDEN)?;
            self.launches.push(Launch { op: "o_proj", detail: format!("tgv tactic 18 m {}", x.rows) });
            self.dev.tgv_oproj(x.ptr, w, c.ptr, x.rows)?;
            return Ok(c);
        }
        let c = self.blas_linear("o_proj", x.ptr, x.rows, x.cols, w, HIDDEN, path, BlasOut::Bf16)?;
        Ok(DeviceAct { ptr: c, rows: x.rows, cols: HIDDEN })
    }

    /// The checkpoint the embedding rows are read from.
    pub(super) fn checkpoint(&self) -> &'a Checkpoint {
        self.ck
    }

    /// Maps the embedding table: its rows then come from the page cache, with no file opened per row.
    pub fn map_embedding(&mut self) -> Result<()> {
        let m = self.ck.map(EMBEDDING)?;
        if m.bytes().len() != VOCAB * HIDDEN * 2 {
            return Err(err(format!("{EMBEDDING} has {} bytes, not {VOCAB} rows of {HIDDEN} bf16 values", m.bytes().len())));
        }
        self.embedding = Some(m);
        Ok(())
    }

    /// The embedding table on the device, bf16 `[VOCAB, 4096]` with the checkpoint's rows unchanged (the draft
    /// heads' graph embeds device ids, as the competitor's draft model does with its own copy of the table).
    pub fn embedding_table(&mut self) -> Result<DevPtr> {
        const CHUNK_BYTES: usize = 64 << 20;
        let m = self.ck.map(EMBEDDING)?;
        let bytes = m.bytes();
        if bytes.len() != VOCAB * HIDDEN * 2 {
            return Err(err(format!("{EMBEDDING} has {} bytes, not {VOCAB} rows of {HIDDEN} bf16 values", bytes.len())));
        }
        let table = self.dev.alloc(bytes.len())?;
        for (i, c) in bytes.chunks(CHUNK_BYTES).enumerate() {
            self.dev.upload(table + (i * CHUNK_BYTES) as u64, c)?;
        }
        Ok(table)
    }

    /// Appends the embedding row of token `id` (below [`VOCAB`]) to `out`.
    pub(super) fn embedding_row(&self, id: i64, out: &mut Vec<u8>) -> Result<()> {
        match &self.embedding {
            Some(m) => {
                let at = id as usize * HIDDEN * 2;
                out.extend_from_slice(&m.bytes()[at..at + HIDDEN * 2]);
            }
            None => out.extend_from_slice(&self.ck.rows(EMBEDDING, id as u64, 1)?),
        }
        Ok(())
    }

    /// The FA4 plan this backend uses for a single request of `rows` tokens.
    pub fn attention_plan(&self, rows: usize) -> Fa4Plan {
        plan_full_attention(1, rows as i64, self.cfg.pool_pages as i64)
    }
}

impl<D: Device> Layer0Ops for DeviceLayer0<'_, D> {
    type Act = DeviceAct;

    /// `F.embedding` is a row gather: the rows are read from the checkpoint and uploaded unchanged.
    fn embed(&mut self, ids: &[i64]) -> Result<DeviceAct> {
        let mut bytes = Vec::with_capacity(ids.len() * HIDDEN * 2);
        for &id in ids {
            if id < 0 || id as usize >= VOCAB {
                return Err(err(format!("token id {id} outside the vocabulary")));
            }
            self.embedding_row(id, &mut bytes)?;
        }
        let a = self.act(ids.len(), HIDDEN)?;
        self.dev.upload(a.ptr, &bytes)?;
        self.launches.push(Launch { op: "embed", detail: format!("{} rows uploaded", ids.len()) });
        Ok(a)
    }

    fn rmsnorm(&mut self, x: &DeviceAct, which: Norm) -> Result<DeviceAct> {
        let w = match which {
            Norm::Input => self.input_ln,
            Norm::Post => self.post_ln,
        };
        let y = self.act(x.rows, x.cols)?;
        self.call("rmsnorm", Entry::RmsNorm, rmsnorm_args(&x.view(), w, &y.view(), RMS_EPS_ARG))?;
        Ok(y)
    }

    fn fused_add_rmsnorm(&mut self, x: &mut DeviceAct, residual: &mut DeviceAct, which: Norm) -> Result<()> {
        let w = match which {
            Norm::Input => self.input_ln,
            Norm::Post => self.post_ln,
        };
        self.fused_add_rmsnorm_on(x, residual, w)
    }

    fn fp8_linear(&mut self, x: &DeviceAct, which: Linear) -> Result<DeviceAct> {
        let l = match which {
            Linear::Qkv => self.qkv,
            Linear::GateUp => self.gate_up,
            Linear::Down => self.down,
            Linear::OProj => return Err(err("o_proj is not an FP8 linear")),
        };
        self.fp8_linear_on(x, l)
    }

    fn attention(&mut self, qkv: &DeviceAct, positions: &[i64], shape: &AttnShape) -> Result<DeviceAct> {
        if shape.window_keys.is_some() || shape.sink {
            return Err(err("only the full-attention layers are bound"));
        }
        let t = qkv.rows;
        if positions.len() != t || qkv.cols != shape.qkv_rows() {
            return Err(err("qkv rows, columns and positions disagree"));
        }
        if positions.iter().any(|&p| p < 0 || p as usize >= self.rope_rows) {
            return Err(err(format!("a position is outside the RoPE table's {} rows", self.rope_rows)));
        }
        let kv_heads = shape.kv_heads;
        let pitch = shape.qkv_rows();
        // RoPE on the q and k column views of qkv, in place.
        let pos = self.upload_i64(positions)?;
        self.call("rope", Entry::Rope, rope_args(pos, qkv.ptr, t, kv_heads, self.rope, self.rope_rows))?;
        // v = v * 0.707 (a new contiguous tensor, as ATen's mul returns).
        let v_off = ((Q_HEADS * QK_DIM + kv_heads * QK_DIM) * 2) as u64;
        let v = self.act(t, kv_heads * V_DIM)?;
        self.launches.push(Launch { op: "v_scale", detail: "mimo26f_v_scale".into() });
        self.dev.v_scale(qkv.ptr + v_off, pitch, v.ptr, t, kv_heads * V_DIM)?;
        // KV write: pages 1.. (page 0 holds the reserved slot 0), slot 128 + position.
        let (slots, seq, pages) = extend_kv(positions)?;
        if pages + 1 > self.cfg.pool_pages {
            return Err(err("the request does not fit the KV pool"));
        }
        let idx = self.upload_i64(&slots)?;
        let pool_slots = self.cfg.pool_pages * PAGE;
        self.call("kv_store", Entry::KvStore, kv_store_args(qkv.ptr, t, kv_heads, v.ptr, self.k_cache, self.v_cache, pool_slots, idx))?;
        // q.contiguous().
        let q = self.act(t, Q_HEADS * QK_DIM)?;
        self.dev.copy_2d(q.ptr, Q_HEADS * QK_DIM * 2, qkv.ptr, pitch * 2, Q_HEADS * QK_DIM * 2, t)?;
        self.launches.push(Launch { op: "q_contiguous", detail: "copy".into() });
        // FA4 (+ combine when the plan splits).
        let plan = self.attention_plan(t);
        let cu = self.upload_i32(&[0, t as i32])?;
        let seqused = self.upload_i32(&[seq])?;
        let table: Vec<i32> = (1..=pages as i32).collect();
        let page_table = self.upload_i32(&table)?;
        let out = self.act(t, Q_HEADS * V_DIM)?;
        let lse = self.dev.alloc(Q_HEADS * t * 4)?;
        let splits = plan.splits as usize;
        let call = if splits > 1 {
            Fa4Call {
                batch: 1,
                q: q.ptr,
                k_cache: self.k_cache,
                v_cache: self.v_cache,
                pool_pages: self.cfg.pool_pages,
                kv_heads,
                rows: t,
                cu_seqlens_q: cu,
                seqused_k: seqused,
                page_table,
                page_table_width: pages,
                out: self.dev.alloc(splits * t * Q_HEADS * V_DIM * 4)?,
                lse: self.dev.alloc(splits * Q_HEADS * t * 4)?,
                splits,
                window: None,
                sink: None,
            }
        } else {
            Fa4Call {
                batch: 1,
                q: q.ptr,
                k_cache: self.k_cache,
                v_cache: self.v_cache,
                pool_pages: self.cfg.pool_pages,
                kv_heads,
                rows: t,
                cu_seqlens_q: cu,
                seqused_k: seqused,
                page_table,
                page_table_width: pages,
                out: out.ptr,
                lse,
                splits: 1,
                window: None,
                sink: None,
            }
        };
        self.call("attention", Entry::Fa4Fwd(plan.fwd), fa4_fwd_args(&call))?;
        if let Some(c) = plan.combine {
            self.call("attention_combine", Entry::Fa4Combine(c), fa4_combine_args(&call, out.ptr, lse))?;
        }
        Ok(out)
    }

    fn bf16_linear(&mut self, x: &DeviceAct, which: Linear) -> Result<DeviceAct> {
        if which != Linear::OProj {
            return Err(err("only o_proj is a bf16 linear"));
        }
        let (w, path) = (self.o_proj, self.cfg.oproj);
        self.oproj_on(x, w, path)
    }

    fn silu_and_mul(&mut self, x: &DeviceAct) -> Result<DeviceAct> {
        if x.cols != 2 * DENSE_INTER {
            return Err(err("silu_and_mul input must be [rows, 32768]"));
        }
        let out = self.act(x.rows, DENSE_INTER)?;
        self.call("silu_and_mul", Entry::SiluAndMul, silu_and_mul_args(&x.view(), out.ptr))?;
        Ok(out)
    }

    fn copy(&mut self, x: &DeviceAct) -> Result<DeviceAct> {
        let y = self.act(x.rows, x.cols)?;
        self.dev.copy_2d(y.ptr, x.cols * 2, x.ptr, x.cols * 2, x.cols * 2, x.rows)?;
        Ok(y)
    }

    fn to_host(&mut self, x: &DeviceAct) -> Result<(Vec<u16>, usize, usize)> {
        if self.sites_off {
            return Ok((Vec::new(), x.rows, x.cols));
        }
        let mut bytes = vec![0u8; x.rows * x.cols * 2];
        self.dev.download(x.ptr, &mut bytes)?;
        Ok((bytes.chunks_exact(2).map(|c| u16::from_le_bytes([c[0], c[1]])).collect(), x.rows, x.cols))
    }
}

/// The host RoPE table (f32 math, then bf16): a stand-in for rehearsals only. A GPU run reads the
/// competitor's own table, made by its `RotaryEmbedding` on the card.
pub fn host_rope_table(rows: usize, theta: f64) -> Vec<u16> {
    let half = ROPE_DIM / 2;
    let inv: Vec<f32> = (0..half).map(|i| (1.0 / theta.powf((2 * i) as f64 / ROPE_DIM as f64)) as f32).collect();
    let mut out = Vec::with_capacity(rows * ROPE_DIM);
    for p in 0..rows {
        let f: Vec<f32> = inv.iter().map(|&w| p as f32 * w).collect();
        out.extend(f.iter().map(|x| crate::mimo::num::f32_to_bf16(x.cos())));
        out.extend(f.iter().map(|x| crate::mimo::num::f32_to_bf16(x.sin())));
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mimo::device::ffi::{decode, Seen};

    fn tensor(s: &Seen) -> &crate::mimo::device::ffi::SeenTensor {
        match s {
            Seen::Tensor(t) => t,
            other => panic!("not a tensor: {other:?}"),
        }
    }

    #[test]
    fn act_scales_are_mn_major_and_tma_aligned() {
        let v = act_scale_view(0x100, 67, 4096);
        assert_eq!((v.shape.clone(), v.strides.clone()), (vec![67, 8], vec![1, 68]));
        assert_eq!(act_scale_bytes(67, 4096), 68 * 8 * 4);
        assert_eq!(act_scale_view(0, 750, 16_384).strides, vec![1, 752]);
    }

    #[test]
    fn gemm_frame_is_dense_c_abi() {
        let mut f = Frame::new(fp8_gemm_args(0x1000, 0x2000, 0x3000, 0x4000, 0x5000, 67, 13_568, 4096));
        let seen = unsafe { decode(f.marshal(0, None)) };
        assert_eq!(seen.len(), 12);
        assert_eq!(tensor(&seen[1]).strides, vec![1, 68]);
        assert_eq!(tensor(&seen[3]).shape, vec![13_568, 8]);
        assert_eq!(tensor(&seen[3]).strides, vec![1, 13_568]);
        assert_eq!(seen[9], Seen::Str(String::new()));
        assert_eq!(seen[10], Seen::Bool(false));
        assert!(matches!(seen[5..9], [Seen::None, Seen::None, Seen::None, Seen::None]) && seen[11] == Seen::None);
    }

    #[test]
    fn mxfp8_and_moe_frames_follow_the_competitor_calls() {
        let x = TensorArg::contiguous(0x1000, Dt::Bf16, &[389, 4096]);
        let (v, args) = mxfp8_args(&x, 0x2000, 0x3000);
        assert_eq!(v, Mxfp8Variant::T4);
        assert_eq!(args[3..], [Arg::Int(389 * 128), Arg::Int((389 * 128 + 127) / 128)]);
        let (v, args) = mxfp8_args(&TensorArg::contiguous(0x1000, Dt::Bf16, &[750, 4096]), 0x2000, 0x3000);
        assert_eq!((v, args[4].clone()), (Mxfp8Variant::T2, Arg::Int(375)));
        let (_, args) = mxfp8_args(&TensorArg::contiguous(0x1000, Dt::Bf16, &[16_384, 4096]), 0x2000, 0x3000);
        assert_eq!(args[4], Arg::Int(592));
        let c = MoeCall {
            m: 67,
            ids: 0x100,
            weights: 0x200,
            hidden: 0x300,
            hidden_scale: 0x400,
            w13: 0x500,
            w13_scale: 0x600,
            w2: 0x700,
            w2_scale: 0x800,
            ones: [0x900, 0xa00, 0xb00],
            local_offset: 96,
            output: 0xc00,
            tactic: [32, 575],
        };
        let a = fused_moe_args(&c);
        assert_eq!(a.len(), 43);
        // Routing input mode 2 (UnpackedPrecomputed), not the "Mode 3" of the launcher's comments.
        assert_eq!((a[0].clone(), a[27].clone(), a[30].clone(), a[33].clone()), (Arg::Int(2), Arg::Int(96), Arg::Int(5), Arg::Int(3)));
        assert_eq!(a[35], Arg::IntArray(vec![32, 575]));
        assert!(matches!((&a[38], &a[39]), (Arg::EmptyArray, Arg::EmptyArray)));
        match &a[8] {
            Arg::Tensor(t) => assert_eq!((t.shape.clone(), t.dtype), (vec![32, 4096, 128], Dt::E4m3)),
            other => panic!("{other:?}"),
        }
    }

    #[test]
    fn rope_and_kv_views_point_into_qkv() {
        let qkv = 0x10_0000u64;
        let args = rope_args(0x100, qkv, 67, 4, 0x200, 32_768);
        let mut f = Frame::new(args);
        let seen = unsafe { decode(f.marshal(0, None)) };
        assert_eq!(tensor(&seen[1]).strides, vec![13_568, 1]);
        assert_eq!(tensor(&seen[1]).shape, vec![67, 12_288]);
        assert_eq!(tensor(&seen[2]).ptr, qkv + 12_288 * 2);
        assert_eq!(tensor(&seen[2]).shape, vec![67, 768]);
        assert_eq!(seen[3], Seen::Int(192));
        assert_eq!(seen[5], Seen::Bool(true));
        let mut f = Frame::new(kv_store_args(qkv, 67, 4, 0x300, 0x400, 0x500, 489_728, 0x600));
        let seen = unsafe { decode(f.marshal(0, None)) };
        assert_eq!(tensor(&seen[0]).ptr, qkv + 12_288 * 2);
        assert_eq!(tensor(&seen[2]).shape, vec![489_728, 768]);
        assert_eq!(tensor(&seen[3]).shape, vec![489_728, 512]);
        assert_eq!(seen[5..], [Seen::Int(489_728), Seen::Int(0)]);
    }

    #[test]
    fn fa4_frames_follow_the_export_signature() {
        let c = Fa4Call {
            batch: 1,
            q: 0x1000,
            k_cache: 0x2000,
            v_cache: 0x3000,
            pool_pages: REFERENCE_POOL_PAGES,
            kv_heads: 4,
            rows: 67,
            cu_seqlens_q: 0x4000,
            seqused_k: 0x5000,
            page_table: 0x6000,
            page_table_width: 1,
            out: 0x7000,
            lse: 0x8000,
            splits: 7,
            window: None,
            sink: None,
        };
        let pair = crate::mimo::device::ffi::Any { type_index: 70, pad: 0, value: 1 };
        let mut f = Frame::new(fa4_fwd_args(&c));
        let seen = unsafe { decode(f.marshal(0, Some(pair))) };
        assert_eq!(seen.len(), 21);
        assert_eq!(tensor(&seen[1]).shape, vec![3826, 128, 4, 192]);
        assert_eq!(tensor(&seen[3]).shape, vec![7, 67, 64, 128]);
        assert_eq!(tensor(&seen[3]).dtype, Some(Dt::F32));
        assert_eq!(tensor(&seen[4]).shape, vec![7, 64, 67]);
        assert_eq!(seen[5], Seen::Float(192f64.powf(-0.5)));
        assert_eq!(seen[16], Seen::Object(70));
        assert!(matches!(seen[11..14], [Seen::None, Seen::None, Seen::None]));
        let swa = Fa4Call { kv_heads: 8, splits: 1, window: Some((128, 0)), sink: Some(0xb000), ..c };
        let mut f = Frame::new(fa4_fwd_args(&swa));
        let seen = unsafe { decode(f.marshal(0, Some(pair))) };
        assert_eq!(seen[11..13], [Seen::Int(128), Seen::Int(0)]);
        assert_eq!((tensor(&seen[13]).shape.clone(), tensor(&seen[13]).dtype), (vec![64], Some(Dt::Bf16)));
        assert_eq!(tensor(&seen[1]).shape, vec![3826, 128, 8, 192]);
        assert_eq!(tensor(&seen[3]).dtype, Some(Dt::Bf16));
        let mut f = Frame::new(fa4_combine_args(&c, 0x9000, 0xa000));
        let seen = unsafe { decode(f.marshal(0, None)) };
        assert_eq!(seen.len(), 9);
        assert_eq!(tensor(&seen[1]).strides, vec![64 * 67, 1, 67]);
        assert_eq!(tensor(&seen[3]).strides, vec![1, 67]);
    }
}
