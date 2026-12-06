//! w4c_fused2 - safe Rust wrappers for the second "fused" batch.
//!
//! One file per porting task: the FFI declarations, the wrappers and their
//! tests live here, so groups never edit the same source. The module needs one
//! line in `src/lib.rs` (`mod w4c_fused2;`) before its tests run.
//!
//! Upstream modules (DeepInfer `deepinfer/model_executor/layers/tilelang_ops/cuda`):
//!   - `fused_transform.py::fused_norm_rope_hadamard_cast_store_kvcache_tl(...)`
//!     -> [`fused_transform`]
//!   - `random_sampling.py::random_sampling_tl(vocab_size, is_nextn_predict)`
//!     -> [`random_sampling`]
//!
//! ABI contract: `csrc/d41f_abi_w4c_fused.h` (read it first). Three conventions
//! shape this module:
//!
//!   - every factory argument is a runtime scalar, validated here against the
//!     slice lengths and again in the shim against the descriptors before the
//!     first write;
//!   - the fused transform's cache layout is pinned in the header: the caller
//!     passes separate value/scale views and their element strides, and the
//!     shim checks the derived byte relation instead of guessing a layout;
//!   - fp4/e2m1 is rejected everywhere (nibble packing cannot be expressed with
//!     element-unit strides), and `random_sampling` consumes pre-drawn u64 RNG
//!     words because TileLang's device generator is not part of this tree.
//!
//! Every wrapper checks its slice lengths and strides before it builds a
//! descriptor, so a rejected call never reaches the shim with a short buffer.

#![allow(dead_code)]

#[cfg(not(ds41f_shim_stub))]
use core::ffi::c_void;

#[cfg(not(ds41f_shim_stub))]
use ds41f_sys::abi::{dtype, Tensor};

/// `d41f_fused_transform_args::cast_fmt` values.
pub const CAST_FMT_NONE: i32 = 0;
pub const CAST_FMT_E4M3: i32 = 1;
pub const CAST_FMT_E2M1: i32 = 2;

/// `d41f_fused_transform_args::sf_format` values.
pub const SF_FORMAT_NONE: i32 = 0;
pub const SF_FORMAT_UE8M0: i32 = 1;
pub const SF_FORMAT_E4M3: i32 = 2;
pub const SF_FORMAT_FP32: i32 = 3;

/// `d41f_fused_transform_args::bf16_stage` values.
pub const BF16_STAGE_NORM: i32 = 0;
pub const BF16_STAGE_TRANSFORM: i32 = 1;
pub const BF16_STAGE_CAST_BACK: i32 = 2;

/// Physical element size of one scale factor.
pub fn sf_element_size(sf_format: i32) -> usize {
    match sf_format {
        SF_FORMAT_FP32 => 4,
        _ => 1,
    }
}

/// `positions` of `fused_transform.py`, as the two dtypes upstream accepts.
pub enum Positions<'a> {
    I32(&'a [i32]),
    I64(&'a [i64]),
}

/// RoPE factory arguments plus the cos/sin cache views.
pub struct RopeInputs<'a> {
    pub positions: Positions<'a>,
    /// `cos_sin_cache[:, :half]` and `cos_sin_cache[:, half:]` as flat f32
    /// slices, `cos_sin_stride` f32 elements per row.
    pub cos: &'a [f32],
    pub sin: &'a [f32],
    pub cos_sin_stride: usize,
    pub rotary_dim: usize,
    pub rope_offset: usize,
    pub is_neox: bool,
    pub conjugate: bool,
}

/// Per-channel cast factory arguments (`fused_transform.py::CastArgs`).
#[derive(Clone, Copy)]
pub struct CastInputs {
    pub fmt: i32,
    pub num_per_channels: usize,
    pub round_sf: bool,
    pub sf_format: i32,
}

/// `cache_common.py::KVCacheFormat` fields the kernel reads.
#[derive(Clone, Copy)]
pub struct CacheLayout {
    pub quantized_dtype: i32,
    pub quantized_elements: usize,
    pub elements_per_sf: usize,
    pub bf16_elements: usize,
    pub do_cast: bool,
    pub sf_format: i32,
    pub token_interleaved: bool,
}

/// A paged KV cache as two element views of (possibly) the same storage, plus
/// the slot table. `*_block_stride` / `*_token_stride` are in elements of the
/// respective dtype (a scale factor for `sf`, a value for `quant`), exactly the
/// strides the upstream `T.StridedTensor` arguments bind.
pub struct CacheOutput<'a> {
    pub layout: CacheLayout,
    pub num_blocks: usize,
    pub block_size: usize,
    pub quant: &'a mut [u8],
    pub quant_block_stride: usize,
    pub quant_token_stride: usize,
    pub sf: &'a mut [u8],
    pub sf_block_stride: usize,
    pub sf_token_stride: usize,
    pub slot_mapping: &'a [i32],
}

/// Inputs of [`fused_transform`]; every `Option` mirrors an upstream optional
/// pipeline stage.
pub struct FusedTransformInputs<'a> {
    pub num_heads: usize,
    pub head_dim: usize,
    /// `[n, num_heads, head_dim]` bf16 values as raw bits.
    pub x: &'a [u16],
    pub x_stride_n: usize,
    pub x_stride_h: usize,
    /// `(weight, norm_eps)`, weight is `[head_dim]` bf16 bits.
    pub norm: Option<(&'a [u16], f32)>,
    pub rope: Option<RopeInputs<'a>>,
    pub hadamard_scale: Option<f32>,
    pub cast: Option<CastInputs>,
    pub bf16_stage: i32,
    pub small_batch: bool,
    pub cache: Option<CacheOutput<'a>>,
}

/// Output views of [`fused_transform`]. `out_sf` is the byte view of the scale
/// tensor (u8 for ue8m0, e4m3 bytes for e4m3, little-endian f32 for fp32).
pub struct FusedTransformOutputs<'a> {
    pub out_bf16: Option<&'a mut [u16]>,
    pub out_quant: Option<&'a mut [u8]>,
    pub out_sf: Option<&'a mut [u8]>,
}

/// Inputs of [`random_sampling`].
pub struct RandomSamplingInputs<'a> {
    /// `[num_tokens, vocab_size]` f32, `probs_stride` elements per row.
    pub probs: &'a [f32],
    pub probs_stride: usize,
    pub vocab_size: usize,
    /// `[num_tokens]` u64 seeds (used by the CUDA takeover's `T.rng_init`).
    pub seq_seeds: &'a [u64],
    /// `[num_tokens]` i32 positions, each >= 0.
    pub sample_positions: &'a [i32],
    /// Pre-drawn u64 words, consumed in kernel order (see the header RNG note).
    pub rng_uniforms: &'a [u64],
    pub is_nextn_predict: bool,
}

#[cfg(not(ds41f_shim_stub))]
mod ffi {
    use core::ffi::c_void;

    use ds41f_sys::abi::Tensor;

    extern "C" {
        #[link_name = "d41f_fused_transform"]
        pub fn d41f_fused_transform_impl(
            args: *const FusedTransformArgs,
            stream: *mut c_void,
        ) -> i32;

        #[link_name = "d41f_random_sampling"]
        pub fn d41f_random_sampling_impl(
            args: *const RandomSamplingArgs,
            stream: *mut c_void,
        ) -> i32;

        // The host oracles; see the note in src/w4c_fused.rs.
        #[link_name = "d41f_fused_transform_ref"]
        pub fn d41f_fused_transform_ref(
            args: *const FusedTransformArgs,
            stream: *mut c_void,
        ) -> i32;

        #[link_name = "d41f_random_sampling_ref"]
        pub fn d41f_random_sampling_ref(
            args: *const RandomSamplingArgs,
            stream: *mut c_void,
        ) -> i32;

        // nvcc-compiled probes: the CUDA build flag, the bound-variant count and
        // the variant the last call on this thread selected.
        pub fn d41f_cuda_ops_active() -> u32;
        pub fn d41f_cuda_w4c_fused2_variant_count() -> i32;
        pub fn d41f_cuda_w4c_fused2_last_variant() -> *const core::ffi::c_char;
    }

    // Test builds call the oracle directly; see src/w4c_fused.rs.
    #[cfg(test)]
    pub use d41f_fused_transform_ref as d41f_fused_transform;
    #[cfg(not(test))]
    pub use d41f_fused_transform_impl as d41f_fused_transform;
    #[cfg(test)]
    pub use d41f_random_sampling_ref as d41f_random_sampling;
    #[cfg(not(test))]
    pub use d41f_random_sampling_impl as d41f_random_sampling;

    /// `d41f_fused_transform_args` from `csrc/d41f_abi_w4c_fused.h`, field for field.
    #[repr(C)]
    pub struct FusedTransformArgs {
        pub x: *const Tensor,
        pub weight: *const Tensor,
        pub positions: *const Tensor,
        pub cos: *const Tensor,
        pub sin: *const Tensor,
        pub out_bf16: *mut Tensor,
        pub out_quant: *mut Tensor,
        pub out_sf: *mut Tensor,
        pub cache_quant: *mut Tensor,
        pub cache_sf: *mut Tensor,
        pub slot_mapping: *const Tensor,
        pub num_heads: i32,
        pub head_dim: i32,
        pub do_norm: i32,
        pub norm_eps: f32,
        pub do_rope: i32,
        pub rotary_dim: i32,
        pub rope_offset: i32,
        pub is_neox: i32,
        pub conjugate: i32,
        pub do_hadamard: i32,
        pub hadamard_scale: f32,
        pub cast_fmt: i32,
        pub num_per_channels: i32,
        pub round_sf: i32,
        pub sf_format: i32,
        pub return_bf16: i32,
        pub bf16_stage: i32,
        pub return_quant: i32,
        pub cache_quantized_dtype: i32,
        pub cache_quantized_elements: i32,
        pub cache_elements_per_sf: i32,
        pub cache_bf16_elements: i32,
        pub cache_do_cast: i32,
        pub cache_sf_format: i32,
        pub cache_token_interleaved: i32,
        pub block_size: i32,
        pub small_batch: i32,
    }

    /// `d41f_random_sampling_args` from `csrc/d41f_abi_w4c_fused.h`.
    #[repr(C)]
    pub struct RandomSamplingArgs {
        pub probs: *const Tensor,
        pub seq_seeds: *const Tensor,
        pub sample_positions: *const Tensor,
        pub out: *mut Tensor,
        pub rng_uniforms: *const Tensor,
        pub vocab_size: i32,
        pub is_nextn_predict: i32,
        pub rng_draws: i64,
    }
}

#[cfg(not(ds41f_shim_stub))]
fn bytes_of_u16(values: &[u16]) -> &[u8] {
    // SAFETY: u16 and u8 have no padding/niches; the slice is live for the call.
    unsafe {
        core::slice::from_raw_parts(values.as_ptr().cast::<u8>(), values.len() * 2)
    }
}

#[cfg(not(ds41f_shim_stub))]
fn bytes_of_i64(values: &[i64]) -> &[u8] {
    // SAFETY: as above.
    unsafe {
        core::slice::from_raw_parts(values.as_ptr().cast::<u8>(), values.len() * 8)
    }
}

#[cfg(not(ds41f_shim_stub))]
fn tensor_1d(data: *mut c_void, len: usize, element: i32) -> Tensor {
    Tensor {
        data,
        shape: [len as i64, 0, 0, 0],
        stride: [1, 0, 0, 0],
        ndim: 1,
        dtype: element,
    }
}

/// `fused_transform.py::fused_norm_rope_hadamard_cast_store_kvcache_tl(...)`.
///
/// One fused pipeline: optional RMSNorm -> optional RoPE -> optional Hadamard
/// -> optional e4m3/e2m1 cast with ue8m0/e4m3/fp32 scale factors -> optional
/// quantized KV-cache store. See the ABI header for the exact per-element
/// arithmetic, the norm reduction order and the cache-layout contract. A
/// rejected call writes nothing. The packed e2m1 form is served by the
/// `V41_FP4_FORMAT` tuple: 16-value groups with an e4m3 scale, producing the
/// 288-byte `[256 packed | 32 e4m3]` main-cache record, and it is available for
/// the plain cast+cache-store shape (the compressor's norm+rope is the
/// `d41f_kv_norm_rope` pipeline that publishes the row).
///
/// The returned `Result` is `Err` for a caller-side length/stride mismatch or
/// for whatever the shim rejects; in both cases no output byte is touched.
pub fn fused_transform(
    inputs: FusedTransformInputs<'_>,
    outputs: FusedTransformOutputs<'_>,
) -> Result<(), String> {
    let num_heads = inputs.num_heads;
    let head_dim = inputs.head_dim;
    if num_heads == 0 || head_dim == 0 {
        return Err("num_heads and head_dim must be positive".to_string());
    }
    if head_dim > i32::MAX as usize || num_heads > i32::MAX as usize {
        return Err("num_heads/head_dim must fit in i32".to_string());
    }
    let do_cast = inputs.cast.is_some();
    let is_e2m1 = inputs.cast.map_or(false, |cast| cast.fmt == CAST_FMT_E2M1);
    if is_e2m1 {
        let cast = inputs.cast.expect("checked");
        if cast.num_per_channels != 16
            || cast.round_sf
            || cast.sf_format != SF_FORMAT_E4M3
            || head_dim != 512
        {
            return Err("fused_transform: fp4 e2m1 needs num_per_channels 16, round_sf false, "
                .to_string()
                + "sf_format e4m3 and head_dim 512 (V41_FP4_FORMAT)");
        }
    }
    if inputs.bf16_stage == BF16_STAGE_CAST_BACK && !do_cast {
        return Err("bf16_stage cast_back requires do_cast".to_string());
    }
    if !do_cast && (outputs.out_quant.is_some() || outputs.out_sf.is_some()) {
        return Err("out_quant/out_sf require a cast".to_string());
    }
    if do_cast && (outputs.out_quant.is_some() != outputs.out_sf.is_some()) {
        return Err("out_quant and out_sf must be provided together (return_quant)".to_string());
    }
    // n and the x coverage.
    if num_heads > 1 && inputs.x_stride_h < head_dim {
        return Err("x_stride_h is smaller than head_dim".to_string());
    }
    if inputs.x_stride_n < num_heads * inputs.x_stride_h {
        return Err("x_stride_n does not cover num_heads rows".to_string());
    }
    let head_bytes = num_heads
        .checked_mul(inputs.x_stride_h)
        .and_then(|inner| inner.checked_sub(inputs.x_stride_h))
        .and_then(|inner| inner.checked_add(head_dim))
        .ok_or_else(|| "x stride product overflows".to_string())?;
    if inputs.x.len() < head_bytes {
        return Err("x is shorter than num_heads x head_dim with its strides".to_string());
    }
    let rest = inputs.x.len() - head_bytes;
    if rest % inputs.x_stride_n != 0 {
        return Err("x length does not end on a token-stride boundary".to_string());
    }
    let n = 1 + rest / inputs.x_stride_n;
    if n > i32::MAX as usize {
        return Err("n must fit in i32".to_string());
    }
    if inputs.norm.is_some() && inputs.norm.expect("checked").0.len() < head_dim {
        return Err("norm weight must hold head_dim values".to_string());
    }
    if let Some(rope) = &inputs.rope {
        let half = rope.rotary_dim / 2;
        if rope.rotary_dim == 0 || rope.rotary_dim % 2 != 0 || rope.rotary_dim > head_dim {
            return Err("rotary_dim must be even and in (0, head_dim]".to_string());
        }
        if rope.rope_offset + rope.rotary_dim != head_dim {
            return Err("rope_offset + rotary_dim must equal head_dim".to_string());
        }
        if rope.cos_sin_stride < half {
            return Err("cos_sin_stride is smaller than rotary_dim/2".to_string());
        }
        if rope.cos.len() != rope.sin.len()
            || rope.cos.len() < half
            || (rope.cos.len() - half) % rope.cos_sin_stride != 0
        {
            return Err("cos/sin must hold whole rows of rotary_dim/2 f32 values".to_string());
        }
        let seqlen_ro = 1 + (rope.cos.len() - half) / rope.cos_sin_stride;
        let positions_len = match &rope.positions {
            Positions::I32(values) => values.len(),
            Positions::I64(values) => values.len(),
        };
        if positions_len != n {
            return Err(format!("positions must hold n = {n} entries"));
        }
        for token in 0..n {
            let position = match &rope.positions {
                Positions::I32(values) => values[token] as i64,
                Positions::I64(values) => values[token],
            };
            if position < 0 || position as usize >= seqlen_ro {
                return Err(format!(
                    "position {position} of token {token} is outside [0, {seqlen_ro})"
                ));
            }
        }
    }
    let groups = match &inputs.cast {
        Some(cast) => {
            if cast.num_per_channels == 0 || head_dim % cast.num_per_channels != 0 {
                return Err("num_per_channels must divide head_dim".to_string());
            }
            if cast.sf_format == SF_FORMAT_UE8M0 && !cast.round_sf {
                return Err("sf_format ue8m0 requires round_sf".to_string());
            }
            if cast.sf_format == SF_FORMAT_E4M3 && cast.round_sf {
                return Err("sf_format e4m3 requires round_sf == false".to_string());
            }
            head_dim / cast.num_per_channels
        }
        None => 1,
    };
    let sf_elem = match &inputs.cast {
        Some(cast) => sf_element_size(cast.sf_format),
        None => 1,
    };
    let quant_bytes = if is_e2m1 { head_dim / 2 } else { head_dim };
    if let Some(out_bf16) = &outputs.out_bf16 {
        if out_bf16.len() != n * num_heads * head_dim {
            return Err(format!(
                "out_bf16 must hold n*num_heads*head_dim = {} values",
                n * num_heads * head_dim
            ));
        }
    }
    if let Some(out_quant) = &outputs.out_quant {
        if out_quant.len() != n * num_heads * quant_bytes {
            return Err("out_quant must hold n*num_heads*ceil(head_dim/2) e4m3 bytes".to_string());
        }
    }
    if let Some(out_sf) = &outputs.out_sf {
        let len = n * num_heads * groups * sf_elem;
        if out_sf.len() < len {
            return Err(format!("out_sf must hold {len} bytes"));
        }
    }
    if let Some(cache) = &inputs.cache {
        let layout = cache.layout;
        if layout.quantized_dtype == CAST_FMT_NONE {
            return Err("cache presence requires a cache_layout".to_string());
        }
        if layout.quantized_elements != head_dim {
            return Err("cache quantized_elements must equal head_dim".to_string());
        }
        if (layout.quantized_dtype == CAST_FMT_E2M1) != is_e2m1 {
            return Err("cache value dtype must equal the cast fmt".to_string());
        }
        if layout.quantized_dtype == CAST_FMT_E2M1 {
            if cache.quant_token_stride != 288 || cache.sf_token_stride != 288 {
                return Err("the fp4 main-cache record is 288 B ([256 | 32]); both cache "
                    .to_string()
                    + "views must use that token stride");
            }
            if cache.quant_block_stride != cache.sf_block_stride {
                return Err("the fp4 cache views must share one block byte stride".to_string());
            }
        }
        if cache.block_size == 0 || cache.num_blocks == 0 || cache.slot_mapping.len() != n {
            return Err("cache block_size/num_blocks/slot_mapping are inconsistent".to_string());
        }
        let need = cache
            .num_blocks
            .saturating_sub(1)
            .saturating_mul(cache.quant_block_stride)
            .saturating_add(
                cache
                    .block_size
                    .saturating_sub(1)
                    .saturating_mul(cache.quant_token_stride),
            )
            .saturating_add(quant_bytes);
        if cache.quant.len() < need {
            return Err(format!(
                "cache quant view holds {} bytes, needs at least {need}",
                cache.quant.len()
            ));
        }
        let num_scales = layout.quantized_elements.div_ceil(layout.elements_per_sf.max(1));
        let sf_need = cache
            .num_blocks
            .saturating_sub(1)
            .saturating_mul(cache.sf_block_stride)
            .saturating_add(
                cache
                    .block_size
                    .saturating_sub(1)
                    .saturating_mul(cache.sf_token_stride),
            )
            .saturating_add(num_scales)
            .saturating_mul(sf_elem);
        if cache.sf.len() < sf_need {
            return Err(format!(
                "cache sf view holds {} bytes, needs at least {sf_need}",
                cache.sf.len()
            ));
        }
    }

    #[cfg(not(ds41f_shim_stub))]
    {
        let t_x = Tensor {
            data: inputs.x.as_ptr() as *mut c_void,
            shape: [n as i64, num_heads as i64, head_dim as i64, 0],
            stride: [
                inputs.x_stride_n as i64,
                inputs.x_stride_h as i64,
                1,
                0,
            ],
            ndim: 3,
            dtype: dtype::BF16,
        };
        let weight_bits = inputs.norm.map(|(weight, _)| weight);
        let t_weight = weight_bits.map(|weight| tensor_1d(
            weight.as_ptr() as *mut c_void,
            head_dim,
            dtype::BF16,
        ));
        let (t_positions, cos_slice, sin_slice, cos_len, cos_stride) = match &inputs.rope {
            Some(rope) => {
                let t = match &rope.positions {
                    Positions::I32(values) => Tensor {
                        data: values.as_ptr() as *mut c_void,
                        shape: [values.len() as i64, 0, 0, 0],
                        stride: [1, 0, 0, 0],
                        ndim: 1,
                        dtype: dtype::I32,
                    },
                    Positions::I64(values) => {
                        let bytes = bytes_of_i64(values);
                        Tensor {
                            data: bytes.as_ptr() as *mut c_void,
                            shape: [bytes.len() as i64, 0, 0, 0],
                            stride: [1, 0, 0, 0],
                            ndim: 1,
                            dtype: dtype::U8,
                        }
                    }
                };
                let half = rope.rotary_dim / 2;
                let seqlen_ro = 1 + (rope.cos.len() - half) / rope.cos_sin_stride;
                (Some(t), rope.cos, rope.sin, seqlen_ro, rope.cos_sin_stride)
            }
            None => (None, &[][..], &[][..], 0, 0),
        };
        let (t_cos, t_sin) = match &inputs.rope {
            Some(_) => {
                let half = inputs.rope.as_ref().expect("checked").rotary_dim / 2;
                let make = |data: &[f32]| Tensor {
                    data: data.as_ptr() as *mut c_void,
                    shape: [cos_len as i64, half as i64, 0, 0],
                    stride: [cos_stride as i64, 1, 0, 0],
                    ndim: 2,
                    dtype: dtype::F32,
                };
                (Some(make(cos_slice)), Some(make(sin_slice)))
            }
            None => (None, None),
        };
        let cast = inputs.cast;
        let sf_format = cast.map_or(SF_FORMAT_NONE, |cast| cast.sf_format);
        let sf_dtype = match sf_format {
            SF_FORMAT_UE8M0 => dtype::U8,
            SF_FORMAT_E4M3 => dtype::FP8_E4M3,
            SF_FORMAT_FP32 => dtype::F32,
            _ => dtype::U8,
        };
        let mut t_out_bf16 = outputs.out_bf16.as_ref().map(|buffer| Tensor {
            data: buffer.as_ptr() as *mut c_void,
            shape: [n as i64, num_heads as i64, head_dim as i64, 0],
            stride: [
                (num_heads * head_dim) as i64,
                head_dim as i64,
                1,
                0,
            ],
            ndim: 3,
            dtype: dtype::BF16,
        });
        let mut t_out_quant = outputs.out_quant.as_ref().map(|buffer| Tensor {
            data: buffer.as_ptr() as *mut c_void,
            shape: [n as i64, num_heads as i64, quant_bytes as i64, 0],
            stride: [
                (num_heads * quant_bytes) as i64,
                quant_bytes as i64,
                1,
                0,
            ],
            ndim: 3,
            dtype: if is_e2m1 { dtype::U8 } else { dtype::FP8_E4M3 },
        });
        let mut t_out_sf = outputs.out_sf.as_ref().map(|buffer| Tensor {
            data: buffer.as_ptr() as *mut c_void,
            shape: [n as i64, num_heads as i64, groups as i64, 0],
            stride: [
                (num_heads * groups) as i64,
                groups as i64,
                1,
                0,
            ],
            ndim: 3,
            dtype: sf_dtype,
        });
        let cache_parts = inputs.cache.as_ref().map(|cache| {
            let layout = cache.layout;
            let num_scales = layout.quantized_elements.div_ceil(layout.elements_per_sf.max(1));
            let t_quant = Tensor {
                data: cache.quant.as_ptr() as *mut c_void,
                shape: [
                    cache.num_blocks as i64,
                    cache.block_size as i64,
                    quant_bytes as i64,
                    0,
                ],
                stride: [
                    cache.quant_block_stride as i64,
                    cache.quant_token_stride as i64,
                    1,
                    0,
                ],
                ndim: 3,
                dtype: if is_e2m1 { dtype::U8 } else { dtype::FP8_E4M3 },
            };
            let t_sf = Tensor {
                data: cache.sf.as_ptr() as *mut c_void,
                shape: [
                    cache.num_blocks as i64,
                    cache.block_size as i64,
                    num_scales as i64,
                    0,
                ],
                stride: [
                    cache.sf_block_stride as i64,
                    cache.sf_token_stride as i64,
                    1,
                    0,
                ],
                ndim: 3,
                dtype: sf_dtype,
            };
            let t_slots = tensor_1d(
                cache.slot_mapping.as_ptr() as *mut c_void,
                cache.slot_mapping.len(),
                dtype::I32,
            );
            (t_quant, t_sf, t_slots, layout)
        });
        let norm_eps = inputs.norm.map_or(0.0, |(_, eps)| eps);
        let (t_quant, t_sf, t_slots, layout) = match cache_parts {
            Some((quant, sf, slots, layout)) => (Some(quant), Some(sf), Some(slots), layout),
            None => (
                None,
                None,
                None,
                CacheLayout {
                    quantized_dtype: CAST_FMT_NONE,
                    quantized_elements: 0,
                    elements_per_sf: 0,
                    bf16_elements: 0,
                    do_cast: false,
                    sf_format: SF_FORMAT_NONE,
                    token_interleaved: false,
                },
            ),
        };
        let mut t_cache_quant = t_quant;
        let mut t_cache_sf = t_sf;
        let t_slots_ref = t_slots.as_ref();
        let args = ffi::FusedTransformArgs {
            x: &t_x,
            weight: t_weight
                .as_ref()
                .map_or(core::ptr::null(), |tensor| tensor as *const Tensor),
            positions: t_positions
                .as_ref()
                .map_or(core::ptr::null(), |tensor| tensor as *const Tensor),
            cos: t_cos
                .as_ref()
                .map_or(core::ptr::null(), |tensor| tensor as *const Tensor),
            sin: t_sin
                .as_ref()
                .map_or(core::ptr::null(), |tensor| tensor as *const Tensor),
            out_bf16: t_out_bf16
                .as_mut()
                .map_or(core::ptr::null_mut(), |tensor| tensor as *mut Tensor),
            out_quant: t_out_quant
                .as_mut()
                .map_or(core::ptr::null_mut(), |tensor| tensor as *mut Tensor),
            out_sf: t_out_sf
                .as_mut()
                .map_or(core::ptr::null_mut(), |tensor| tensor as *mut Tensor),
            cache_quant: t_cache_quant
                .as_mut()
                .map_or(core::ptr::null_mut(), |tensor| tensor as *mut Tensor),
            cache_sf: t_cache_sf
                .as_mut()
                .map_or(core::ptr::null_mut(), |tensor| tensor as *mut Tensor),
            slot_mapping: t_slots_ref
                .map_or(core::ptr::null(), |tensor| tensor as *const Tensor),
            num_heads: num_heads as i32,
            head_dim: head_dim as i32,
            do_norm: i32::from(inputs.norm.is_some()),
            norm_eps,
            do_rope: i32::from(inputs.rope.is_some()),
            rotary_dim: inputs
                .rope
                .as_ref()
                .map_or(0, |rope| rope.rotary_dim as i32),
            rope_offset: inputs
                .rope
                .as_ref()
                .map_or(0, |rope| rope.rope_offset as i32),
            is_neox: i32::from(inputs.rope.as_ref().map_or(false, |rope| rope.is_neox)),
            conjugate: i32::from(inputs.rope.as_ref().map_or(false, |rope| rope.conjugate)),
            do_hadamard: i32::from(inputs.hadamard_scale.is_some()),
            hadamard_scale: inputs.hadamard_scale.unwrap_or(1.0),
            cast_fmt: cast.map_or(CAST_FMT_NONE, |cast| cast.fmt),
            num_per_channels: cast.map_or(0, |cast| cast.num_per_channels as i32),
            round_sf: i32::from(cast.map_or(false, |cast| cast.round_sf)),
            sf_format,
            return_bf16: i32::from(outputs.out_bf16.is_some()),
            bf16_stage: inputs.bf16_stage,
            return_quant: i32::from(outputs.out_quant.is_some()),
            cache_quantized_dtype: layout.quantized_dtype,
            cache_quantized_elements: layout.quantized_elements as i32,
            cache_elements_per_sf: layout.elements_per_sf as i32,
            cache_bf16_elements: layout.bf16_elements as i32,
            cache_do_cast: i32::from(layout.do_cast),
            cache_sf_format: layout.sf_format,
            cache_token_interleaved: i32::from(layout.token_interleaved),
            block_size: inputs.cache.as_ref().map_or(1, |cache| cache.block_size as i32),
            small_batch: i32::from(inputs.small_batch),
        };
        // SAFETY: every descriptor borrows a live buffer for the whole call; the
        // shim writes only the output descriptors declared above.
        let code = unsafe { ffi::d41f_fused_transform(&args, crate::stream::entry_or_refuse("d41f_fused_transform")) };
        crate::status_result(code).map_err(|message| format!("fused_transform: {message}"))
    }
    #[cfg(ds41f_shim_stub)]
    {
        let _ = (inputs, outputs, n, groups, sf_elem, do_cast);
        Err("shim not built".to_string())
    }
}

/// `random_sampling.py::random_sampling_tl(vocab_size, is_nextn_predict)`.
///
/// Weighted sampling without replacement of a row's fixed-point CDF: the row is
/// folded into `bd` lane masses, one 32-bit uniform picks the lane (with the
/// upstream accept/reject redraw loop), and a second pass picks the column
/// inside that lane. `probs[row, col]` must be finite, >= 0, and a row's total
/// mass must be <= 1 (the documented precondition). A row with zero mass, or a
/// row whose mass does not fit the u32 CDF, is rejected.
///
/// The RNG is TileLang's; the entry consumes `rng_uniforms` in kernel order, one
/// u64 word per redraw of the accept/reject loop (draw j uses the low 32 bits of
/// word j). An exhausted stream rejects the call, and nothing is written.
pub fn random_sampling(
    inputs: RandomSamplingInputs<'_>,
    out: &mut [i32],
) -> Result<(), String> {
    let vocab_size = inputs.vocab_size;
    if vocab_size == 0 || vocab_size > i32::MAX as usize {
        return Err("vocab_size must be positive and fit in i32".to_string());
    }
    if inputs.probs_stride < vocab_size || !inputs.probs_stride.is_multiple_of(8) {
        return Err(format!(
            "probs_stride {} must be a multiple of 8 and at least vocab_size {vocab_size}",
            inputs.probs_stride
        ));
    }
    if inputs.probs.is_empty() || !inputs.probs.len().is_multiple_of(inputs.probs_stride) {
        return Err("probs must hold a whole number of rows".to_string());
    }
    let num_tokens = inputs.probs.len() / inputs.probs_stride;
    if inputs.seq_seeds.len() != num_tokens
        || inputs.sample_positions.len() != num_tokens
        || out.len() != num_tokens
    {
        return Err(format!(
            "seq_seeds, sample_positions and out must hold num_tokens = {num_tokens} entries"
        ));
    }
    if inputs.rng_uniforms.len() > i64::MAX as usize {
        return Err("rng_uniforms is too long for i64".to_string());
    }
    for (row, &position) in inputs.sample_positions.iter().enumerate() {
        if position < 0 {
            return Err(format!("sample_positions[{row}] is negative"));
        }
    }
    for (row, chunk) in inputs
        .probs
        .chunks_exact(inputs.probs_stride)
        .take(num_tokens)
        .enumerate()
    {
        for (col, &probability) in chunk.iter().take(vocab_size).enumerate() {
            if !(probability >= 0.0) || !probability.is_finite() || probability > 1.0 {
                return Err(format!(
                    "probs[{row}, {col}] is {probability}, must be finite and in [0, 1]"
                ));
            }
        }
    }
    #[cfg(not(ds41f_shim_stub))]
    {
        let t_probs = Tensor {
            data: inputs.probs.as_ptr() as *mut c_void,
            shape: [num_tokens as i64, vocab_size as i64, 0, 0],
            stride: [inputs.probs_stride as i64, 1, 0, 0],
            ndim: 2,
            dtype: dtype::F32,
        };
        let seed_bytes = unsafe {
            core::slice::from_raw_parts(inputs.seq_seeds.as_ptr().cast::<u8>(),
                                        inputs.seq_seeds.len() * 8)
        };
        let t_seeds = tensor_1d(seed_bytes.as_ptr() as *mut c_void, seed_bytes.len(), dtype::U8);
        let t_positions = tensor_1d(
            inputs.sample_positions.as_ptr() as *mut c_void,
            num_tokens,
            dtype::I32,
        );
        let mut t_out = tensor_1d(out.as_mut_ptr() as *mut c_void, num_tokens, dtype::I32);
        let rng_bytes = unsafe {
            core::slice::from_raw_parts(inputs.rng_uniforms.as_ptr().cast::<u8>(),
                                        inputs.rng_uniforms.len() * 8)
        };
        let t_rng = tensor_1d(rng_bytes.as_ptr() as *mut c_void, rng_bytes.len(), dtype::U8);
        let args = ffi::RandomSamplingArgs {
            probs: &t_probs,
            seq_seeds: &t_seeds,
            sample_positions: &t_positions,
            out: &mut t_out,
            rng_uniforms: &t_rng,
            vocab_size: vocab_size as i32,
            is_nextn_predict: i32::from(inputs.is_nextn_predict),
            rng_draws: inputs.rng_uniforms.len() as i64,
        };
        // SAFETY: every descriptor borrows a live buffer for the whole call; the
        // shim writes only `out`.
        let code = unsafe { ffi::d41f_random_sampling(&args, crate::stream::entry_or_refuse("d41f_random_sampling")) };
        crate::status_result(code).map_err(|message| format!("random_sampling: {message}"))
    }
    #[cfg(ds41f_shim_stub)]
    {
        let _ = (inputs, out, num_tokens);
        Err("shim not built".to_string())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Sentinel byte used for "must stay untouched" assertions.
    const GUARD: u8 = 0xAA;

    fn bf16_bits(value: f32) -> u16 {
        let mut bits = value.to_bits();
        let lsb = (bits >> 16) & 1;
        bits += 0x7FFF + lsb;
        (bits >> 16) as u16
    }

    fn bf16_value(bits: u16) -> f32 {
        f32::from_bits((bits as u32) << 16)
    }

    /// Independent e4m3 encoder: brute-force nearest over the 128 finite
    /// positive codes (ties to even mantissa), saturating at 448.
    fn e4m3_bits(value: f32) -> u8 {
        let sign = if value.is_sign_negative() { 0x80u8 } else { 0 };
        let magnitude = value.abs();
        if magnitude.is_nan() {
            return sign | 0x7F;
        }
        if magnitude == 0.0 {
            return sign;
        }
        if magnitude >= 448.0 {
            return sign | 0x7E;
        }
        let decode = |code: u8| -> f32 {
            let exponent = (code >> 3) & 0xF;
            let mantissa = code & 0x7;
            let v = if exponent == 0 {
                (mantissa as f32) * (2.0f32).powi(-9)
            } else {
                (1.0 + mantissa as f32 / 8.0) * (2.0f32).powi(exponent as i32 - 7)
            };
            v
        };
        let mut best = 0u8;
        let mut best_distance = f32::INFINITY;
        for code in 0u8..0x7F {
            let candidate = decode(code);
            let distance = (candidate - magnitude).abs();
            if distance < best_distance
                || (distance == best_distance
                    && (code & 1) == 0
                    && (best & 1) == 1)
            {
                best = code;
                best_distance = distance;
            }
        }
        sign | best
    }

    fn e4m3_value(code: u8) -> f32 {
        let exponent = (code >> 3) & 0xF;
        let mantissa = code & 0x7;
        let magnitude = if exponent == 0 {
            (mantissa as f32) * (2.0f32).powi(-9)
        } else {
            (1.0 + mantissa as f32 / 8.0) * (2.0f32).powi(exponent as i32 - 7)
        };
        if code & 0x80 != 0 {
            -magnitude
        } else {
            magnitude
        }
    }

    fn ue8m0_exp(scale: f32) -> i32 {
        // ceil(log2(scale)) for a positive normal f32, computed from the bits.
        let bits = scale.to_bits();
        let exponent = (((bits - 1) >> 23) + 1 - 127) as i32;
        -exponent
    }

    fn make_x(values: &[f32], num_heads: usize, head_dim: usize) -> Vec<u16> {
        assert_eq!(values.len(), num_heads * head_dim);
        values.iter().map(|&v| bf16_bits(v)).collect()
    }

    // ------------------------------------------------------ fused_transform ---

    #[test]
    fn fused_transform_pipeline_matches_the_documented_arithmetic_on_every_element() {
        // head_dim 512 + cache (the only layout that allows a cast cache),
        // norm + neox rope with one nontrivial pair + e4m3/ue8m0 cast.
        const HEAD_DIM: usize = 512;
        const N: usize = 2;
        let mut x = vec![0u16; N * HEAD_DIM];
        for col in 0..HEAD_DIM {
            x[col] = bf16_bits(if col % 2 == 0 { 1.0 } else { -1.0 });
            x[HEAD_DIM + col] = bf16_bits(if col % 2 == 0 { 0.5 } else { -0.5 });
        }
        // weight: 0.5 at column 3, 1 elsewhere; eps 0 keeps rstd exact (1 and 2).
        let mut weight = vec![bf16_bits(1.0); HEAD_DIM];
        weight[3] = bf16_bits(0.5);
        // cos = 1, sin = 0 except pair j = 0 (cos = sin = 0.5); one row per
        // sequence position would suffice, two keep it token-indexed.
        let half = HEAD_DIM / 2;
        let mut cos = vec![1.0f32; 2 * half];
        let mut sin = vec![0.0f32; 2 * half];
        for position in 0..2 {
            cos[position * half] = 0.5;
            sin[position * half] = 0.5;
        }
        let positions = [0i32, 1];

        let mut out_bf16 = vec![0u16; N * HEAD_DIM];
        let mut out_quant = vec![0u8; N * HEAD_DIM];
        let mut out_sf = vec![0u8; N * 16];
        let num_blocks = 3;
        const BLOCK_SIZE: usize = 2;
        const BYTES_PER_TOKEN: usize = HEAD_DIM + 16;
        const BLOCK_STRIDE: usize = BLOCK_SIZE * BYTES_PER_TOKEN;
        let mut cache_quant = vec![GUARD; num_blocks * BLOCK_STRIDE];
        let mut cache_sf = vec![GUARD; num_blocks * BLOCK_STRIDE];
        let layout = CacheLayout {
            quantized_dtype: CAST_FMT_E4M3,
            quantized_elements: HEAD_DIM,
            elements_per_sf: 32,
            bf16_elements: 0,
            do_cast: true,
            sf_format: SF_FORMAT_UE8M0,
            token_interleaved: true,
        };
        let result = fused_transform(
            FusedTransformInputs {
                num_heads: 1,
                head_dim: HEAD_DIM,
                x: &x,
                x_stride_n: HEAD_DIM,
                x_stride_h: HEAD_DIM,
                norm: Some((&weight, 0.0)),
                rope: Some(RopeInputs {
                    positions: Positions::I32(&positions),
                    cos: &cos,
                    sin: &sin,
                    cos_sin_stride: half,
                    rotary_dim: HEAD_DIM,
                    rope_offset: 0,
                    is_neox: true,
                    conjugate: false,
                }),
                hadamard_scale: None,
                cast: Some(CastInputs {
                    fmt: CAST_FMT_E4M3,
                    num_per_channels: 32,
                    round_sf: true,
                    sf_format: SF_FORMAT_UE8M0,
                }),
                bf16_stage: BF16_STAGE_CAST_BACK,
                small_batch: true,
                cache: Some(CacheOutput {
                    layout,
                    num_blocks,
                    block_size: BLOCK_SIZE,
                    quant: &mut cache_quant,
                    quant_block_stride: BLOCK_STRIDE,
                    quant_token_stride: BYTES_PER_TOKEN,
                    sf: &mut cache_sf,
                    sf_block_stride: BLOCK_STRIDE,
                    sf_token_stride: BYTES_PER_TOKEN,
                    slot_mapping: &[3, -1],
                }),
            },
            FusedTransformOutputs {
                out_bf16: Some(&mut out_bf16),
                out_quant: Some(&mut out_quant),
                out_sf: Some(&mut out_sf),
            },
        );
        result.expect("fused pipeline");

        // Every group has amax 1.0 -> exponent -8, sf byte 119, multiplier 256.
        assert!(out_sf.iter().all(|&byte| byte == 119), "out_sf = {out_sf:?}");
        for row in 0..N {
            for col in 0..HEAD_DIM {
                // Post-norm values: row 0: +/-1 with column 3 = -0.5; row 1:
                // +/-1 with column 3 = 0.5 (rstd 2 * 0.5 * weight 0.5).
                let mut value = if col % 2 == 0 { 1.0f32 } else { -1.0 };
                if col == 3 {
                    // weight 0.5 makes both rows -0.5 there (row 1: rstd 2).
                    value = -0.5;
                }
                // Rope: only pair (0, 256) has cos = sin = 0.5.
                if col == 0 || col == 256 {
                    value = if col == 0 { 0.0 } else { 1.0 };
                }
                let expected_quant = e4m3_bits(value * 256.0);
                assert_eq!(
                    out_quant[row * HEAD_DIM + col],
                    expected_quant,
                    "row {row} col {col} quant"
                );
                assert_eq!(
                    out_bf16[row * HEAD_DIM + col],
                    bf16_bits(e4m3_value(expected_quant) * (2.0f32).powi(-8)),
                    "row {row} col {col} cast_back"
                );
            }
        }
        // Slot 3 = block 1, token offset 1; row 1's -1 slot writes nothing.
        let base = BLOCK_STRIDE + BYTES_PER_TOKEN; // block 1, offset 1
        for col in 0..HEAD_DIM {
            assert_eq!(
                cache_quant[base + col], out_quant[col],
                "cache value col {col}"
            );
            if col >= 16 {
                assert_eq!(cache_sf[base + col], GUARD, "cache sf col {col} untouched");
            }
        }
        for group in 0..16 {
            assert_eq!(cache_sf[base + group], 119, "cache sf group {group}");
        }
        // Untouched: the whole rest of both views, including the skipped row.
        for index in 0..cache_quant.len() {
            let written = index >= base && index < base + HEAD_DIM;
            if !written {
                assert_eq!(cache_quant[index], GUARD, "cache value byte {index}");
            }
        }
        for index in 0..cache_sf.len() {
            let written = index >= base && index < base + 16;
            if !written {
                assert_eq!(cache_sf[index], GUARD, "cache sf byte {index}");
            }
        }
    }

    #[test]
    fn fused_transform_hadamard_is_the_natural_order_wht_with_one_scale() {
        const HEAD_DIM: usize = 128;
        let mut x = vec![0u16; 2 * HEAD_DIM];
        // Head 0: unit impulse at column 0 -> every WHT output is +scale.
        x[0] = bf16_bits(1.0);
        // Head 1: constant 0.25 -> DC-only output 32 * scale.
        for col in 0..HEAD_DIM {
            x[HEAD_DIM + col] = bf16_bits(0.25);
        }
        for scale in [1.0f32, 0.5] {
            let mut out = vec![0u16; 2 * HEAD_DIM];
            fused_transform(
                FusedTransformInputs {
                    num_heads: 2,
                    head_dim: HEAD_DIM,
                    x: &x,
                    x_stride_n: 2 * HEAD_DIM,
                    x_stride_h: HEAD_DIM,
                    norm: None,
                    rope: None,
                    hadamard_scale: Some(scale),
                    cast: None,
                    bf16_stage: BF16_STAGE_TRANSFORM,
                    small_batch: false,
                    cache: None,
                },
                FusedTransformOutputs {
                    out_bf16: Some(&mut out),
                    out_quant: None,
                    out_sf: None,
                },
            )
            .expect("hadamard");
            for col in 0..HEAD_DIM {
                assert_eq!(
                    out[col],
                    bf16_bits(scale),
                    "impulse row, col {col} (scale {scale})"
                );
                let expected = if col == 0 { 32.0 * scale } else { 0.0 };
                assert_eq!(
                    out[HEAD_DIM + col],
                    bf16_bits(expected),
                    "constant row, col {col} (scale {scale})"
                );
            }
        }
    }

    #[test]
    fn fused_transform_rope_interleaved_pair_order_and_conjugate_sign() {
        const HEAD_DIM: usize = 128;
        let mut x = vec![bf16_bits(0.5); HEAD_DIM];
        let values = [1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0];
        for (offset, value) in values.iter().enumerate() {
            x[120 + offset] = bf16_bits(*value);
        }
        let cos = [1.0f32, 0.5, 0.0, 0.5];
        let sin = [0.0f32, 0.5, 1.0, 0.5];
        // Interleaved pairs inside the rotary window [120, 128).
        let plain = [
            (1.0f32, 2.0f32),
            (-0.5, 3.5),
            (-6.0, 5.0),
            (-0.5, 7.5),
        ];
        let conjugated = [(1.0f32, 2.0f32), (3.5, 0.5), (6.0, -5.0), (7.5, 0.5)];
        for (conjugate, expected) in [(false, plain), (true, conjugated)] {
            let mut out = vec![0u16; HEAD_DIM];
            fused_transform(
                FusedTransformInputs {
                    num_heads: 1,
                    head_dim: HEAD_DIM,
                    x: &x,
                    x_stride_n: HEAD_DIM,
                    x_stride_h: HEAD_DIM,
                    norm: None,
                    rope: Some(RopeInputs {
                        positions: Positions::I32(&[0]),
                        cos: &cos,
                        sin: &sin,
                        cos_sin_stride: 4,
                        rotary_dim: 8,
                        rope_offset: 120,
                        is_neox: false,
                        conjugate,
                    }),
                    hadamard_scale: None,
                    cast: None,
                    bf16_stage: BF16_STAGE_TRANSFORM,
                    small_batch: false,
                    cache: None,
                },
                FusedTransformOutputs {
                    out_bf16: Some(&mut out),
                    out_quant: None,
                    out_sf: None,
                },
            )
            .expect("rope");
            for col in 0..120 {
                assert_eq!(out[col], bf16_bits(0.5), "non-rotary col {col}");
            }
            for (pair, (y0, y1)) in expected.iter().enumerate() {
                assert_eq!(out[120 + 2 * pair], bf16_bits(*y0), "conj {conjugate} pair {pair} x0");
                assert_eq!(
                    out[120 + 2 * pair + 1],
                    bf16_bits(*y1),
                    "conj {conjugate} pair {pair} x1"
                );
            }
        }
    }

    #[test]
    fn fused_transform_norm_reduction_order_and_epsilon_inside_the_rsqrt() {
        // 8 norm lanes for head_dim 128. The xor tree's addition order is part
        // of the contract; the expected value is computed with the same tree.
        const HEAD_DIM: usize = 128;
        let lanes = HEAD_DIM / 16;
        let mut x = vec![0u16; HEAD_DIM];
        let mut squares = vec![0f32; lanes];
        for col in 0..HEAD_DIM {
            // Powers of two with alternating signs are exact in bf16 and give a
            // non-associative sum when mixed with the small terms.
            let value = if col % 16 < 8 {
                let exponent = 1 + ((col / 16) % 4) as i32;
                if col % 2 == 0 {
                    (2.0f32).powi(exponent)
                } else {
                    -(2.0f32).powi(exponent)
                }
            } else {
                0.001
            };
            x[col] = bf16_bits(value);
        }
        for lane in 0..lanes {
            let mut even = 0.0f32;
            let mut odd = 0.0f32;
            for k in 0..16 {
                let v = bf16_value(x[lane * 16 + k]);
                let square = v * v;
                if k % 2 == 0 {
                    even += square;
                } else {
                    odd += square;
                }
            }
            squares[lane] = even + odd;
        }
        let mut tree = squares.clone();
        let mut mask = lanes / 2;
        while mask >= 1 {
            let mut next = vec![0f32; lanes];
            for lane in 0..lanes {
                next[lane] = tree[lane] + tree[lane ^ mask];
            }
            tree = next;
            mask >>= 1;
        }
        let weight = vec![bf16_bits(1.0); HEAD_DIM];
        let eps = 0.25f32;
        let mut out = vec![0u16; HEAD_DIM];
        fused_transform(
            FusedTransformInputs {
                num_heads: 1,
                head_dim: HEAD_DIM,
                x: &x,
                x_stride_n: HEAD_DIM,
                x_stride_h: HEAD_DIM,
                norm: Some((&weight, eps)),
                rope: None,
                hadamard_scale: None,
                cast: None,
                bf16_stage: BF16_STAGE_NORM,
                small_batch: false,
                cache: None,
            },
            FusedTransformOutputs {
                out_bf16: Some(&mut out),
                out_quant: None,
                out_sf: None,
            },
        )
        .expect("norm");
        for col in 0..HEAD_DIM {
            let lane = col / 16;
            let mean_square = tree[lane] / HEAD_DIM as f32;
            let rstd = 1.0f32 / (mean_square + eps).sqrt();
            let expected = bf16_bits(bf16_value(x[col]) * rstd);
            assert_eq!(out[col], expected, "col {col} (lane {lane})");
        }
        // Epsilon inside the rsqrt arg is not the same function as adding it to
        // the rstd: assert at least one element would differ.
        let mut differs = false;
        for col in 0..HEAD_DIM {
            let lane = col / 16;
            let mean_square = tree[lane] / HEAD_DIM as f32;
            let rstd_after = 1.0f32 / mean_square.sqrt() + eps;
            if bf16_bits(bf16_value(x[col]) * rstd_after) != out[col] {
                differs = true;
            }
        }
        assert!(differs, "the epsilon placement must be observable");
    }

    #[test]
    fn fused_transform_scale_formats_pin_the_exponent_sign_and_the_value_grid() {
        const HEAD_DIM: usize = 512;
        // Group 0 amax 1.0, group 1 amax 0.5, group 2 all zeros (margin path),
        // the remaining groups amax 0.5. Values are exact on the e4m3 grid.
        let mut x = vec![0u16; HEAD_DIM];
        for col in 0..HEAD_DIM {
            let value = match col / 32 {
                0 => 1.0,
                2 => 0.0,
                _ => 0.5,
            };
            x[col] = bf16_bits(value);
        }
        // ue8m0: group 0 exponent -8 (byte 119), group 1/others exponent -9
        // (byte 118), group 2 margin 1e-4 -> ceil(log2(1e-4/448)) = -22 (byte 105).
        let groups = HEAD_DIM / 32;
        let mut sf = vec![0u8; groups];
        let mut quant = vec![0u8; HEAD_DIM];
        fused_transform(
            FusedTransformInputs {
                num_heads: 1,
                head_dim: HEAD_DIM,
                x: &x,
                x_stride_n: HEAD_DIM,
                x_stride_h: HEAD_DIM,
                norm: None,
                rope: None,
                hadamard_scale: None,
                cast: Some(CastInputs {
                    fmt: CAST_FMT_E4M3,
                    num_per_channels: 32,
                    round_sf: true,
                    sf_format: SF_FORMAT_UE8M0,
                }),
                bf16_stage: BF16_STAGE_TRANSFORM,
                small_batch: false,
                cache: None,
            },
            FusedTransformOutputs {
                out_bf16: None,
                out_quant: Some(&mut quant),
                out_sf: Some(&mut sf),
            },
        )
        .expect("ue8m0 cast");
        assert_eq!(sf[0], 119);
        assert_eq!(sf[1], 118);
        assert_eq!(sf[2], 105);
        assert_eq!(quant[0], e4m3_bits(256.0));
        assert_eq!(quant[32], e4m3_bits(256.0));
        assert_eq!(quant[64], 0);
        // e4m3 scale path: amax 28 -> sf 0.0625 (0x1C), multiplier 16.
        let mut x2 = vec![bf16_bits(0.0); HEAD_DIM];
        for col in 0..HEAD_DIM {
            x2[col] = bf16_bits(if col == 0 { 28.0 } else { 14.0 });
        }
        let mut sf2 = vec![0u8; groups];
        let mut quant2 = vec![0u8; HEAD_DIM];
        fused_transform(
            FusedTransformInputs {
                num_heads: 1,
                head_dim: HEAD_DIM,
                x: &x2,
                x_stride_n: HEAD_DIM,
                x_stride_h: HEAD_DIM,
                norm: None,
                rope: None,
                hadamard_scale: None,
                cast: Some(CastInputs {
                    fmt: CAST_FMT_E4M3,
                    num_per_channels: 32,
                    round_sf: false,
                    sf_format: SF_FORMAT_E4M3,
                }),
                bf16_stage: BF16_STAGE_TRANSFORM,
                small_batch: false,
                cache: None,
            },
            FusedTransformOutputs {
                out_bf16: None,
                out_quant: Some(&mut quant2),
                out_sf: Some(&mut sf2),
            },
        )
        .expect("e4m3 cast");
        assert_eq!(sf2[0], 0x18);
        assert_eq!(quant2[0], e4m3_bits(448.0));
        assert_eq!(quant2[1], e4m3_bits(224.0));
        // fp32 scale path: same amax 28 -> sf 0.0625, multiplier 16.
        let mut sf3 = vec![0u8; groups * 4];
        fused_transform(
            FusedTransformInputs {
                num_heads: 1,
                head_dim: HEAD_DIM,
                x: &x2,
                x_stride_n: HEAD_DIM,
                x_stride_h: HEAD_DIM,
                norm: None,
                rope: None,
                hadamard_scale: None,
                cast: Some(CastInputs {
                    fmt: CAST_FMT_E4M3,
                    num_per_channels: 32,
                    round_sf: false,
                    sf_format: SF_FORMAT_FP32,
                }),
                bf16_stage: BF16_STAGE_TRANSFORM,
                small_batch: false,
                cache: None,
            },
            FusedTransformOutputs {
                out_bf16: None,
                out_quant: Some(&mut quant2),
                out_sf: Some(&mut sf3),
            },
        )
        .expect("fp32 cast");
        assert_eq!(&sf3[0..4], &0.0625f32.to_le_bytes());
    }

    #[test]
    fn fused_transform_rejects_fp4_and_writes_nothing() {
        let x = make_x(&[1.0; 128], 1, 128);
        let mut out = vec![0u16; 128];
        let error = fused_transform(
            FusedTransformInputs {
                num_heads: 1,
                head_dim: 128,
                x: &x,
                x_stride_n: 128,
                x_stride_h: 128,
                norm: None,
                rope: None,
                hadamard_scale: None,
                cast: Some(CastInputs {
                    fmt: CAST_FMT_E2M1,
                    num_per_channels: 16,
                    round_sf: false,
                    sf_format: SF_FORMAT_E4M3,
                }),
                bf16_stage: BF16_STAGE_TRANSFORM,
                small_batch: false,
                cache: None,
            },
            FusedTransformOutputs {
                out_bf16: Some(&mut out),
                out_quant: None,
                out_sf: None,
            },
        )
        .unwrap_err();
        assert!(error.contains("e2m1"), "{error}");
        assert!(out.iter().all(|&v| v == 0));
    }

    #[test]
    fn fused_transform_fp4_store_writes_the_288_byte_record() {
        // The FP4 cache's write side: V41_FP4_FORMAT is 256 packed e2m1 bytes followed by
        // 32 e4m3 scales, one per 16 values, as one 288-byte token record.
        // Values are the eight e2m1 magnitudes in order (amax 6 -> sf 1.0), so
        // both the nibble order and all eight codes are pinned:
        //   pair (0, 0.5) -> 0x10, (1, 1.5) -> 0x32, (2, 3) -> 0x54, (4, 6) -> 0x76
        let mut values = Vec::with_capacity(512);
        let magnitudes = [0.0f32, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0];
        while values.len() < 512 {
            values.extend_from_slice(&magnitudes);
        }
        let x = make_x(&values, 1, 512);
        let mut record = vec![GUARD; 288 + 16];
        {
            let (quant, sf) = record.split_at_mut(256);
            fused_transform(
                FusedTransformInputs {
                    num_heads: 1,
                    head_dim: 512,
                    x: &x,
                    x_stride_n: 512,
                    x_stride_h: 512,
                    norm: None,
                    rope: None,
                    hadamard_scale: None,
                    cast: Some(CastInputs {
                        fmt: CAST_FMT_E2M1,
                        num_per_channels: 16,
                        round_sf: false,
                        sf_format: SF_FORMAT_E4M3,
                    }),
                    bf16_stage: BF16_STAGE_TRANSFORM,
                    small_batch: false,
                    cache: Some(CacheOutput {
                        layout: CacheLayout {
                            quantized_dtype: CAST_FMT_E2M1,
                            quantized_elements: 512,
                            elements_per_sf: 16,
                            bf16_elements: 0,
                            do_cast: true,
                            sf_format: SF_FORMAT_E4M3,
                            token_interleaved: true,
                        },
                        num_blocks: 1,
                        block_size: 1,
                        quant,
                        quant_block_stride: 288,
                        quant_token_stride: 288,
                        sf,
                        sf_block_stride: 288,
                        sf_token_stride: 288,
                        slot_mapping: &[0],
                    }),
                },
                FusedTransformOutputs { out_bf16: None, out_quant: None, out_sf: None },
            )
            .expect("fp4 store");
        }
        assert_eq!(&record[0..4], &[0x10, 0x32, 0x54, 0x76]);
        let pattern = [0x10u8, 0x32, 0x54, 0x76];
        for (pair, byte) in record[0..256].iter().enumerate() {
            assert_eq!(*byte, pattern[pair % 4], "packed byte {pair}");
        }
        // amax 6 -> sf = 6/6 = 1.0 -> e4m3 0x38 (unbiased exponent 0).
        for byte in &record[256..288] {
            assert_eq!(*byte, 0x38, "every 16-value group has amax 6");
        }
        assert!(record[288..].iter().all(|&v| v == GUARD), "nothing past the record");
    }

    #[test]
    fn fused_transform_rejects_an_fp4_cache_layout_that_does_not_match_the_cast() {
        // The FP4 write path exists only as the V41_FP4 tuple: a cache layout must
        // be the cast's own format. An e4m3 cast next to an e2m1 cache is the
        // half-support the old rejection existed to prevent, and it still writes
        // nothing.
        let x = make_x(&[1.0; 512], 1, 512);
        let mut quant = vec![GUARD; 4 * 512];
        let mut sf = vec![GUARD; 4 * 32];
        let error = fused_transform(
            FusedTransformInputs {
                num_heads: 1,
                head_dim: 512,
                x: &x,
                x_stride_n: 512,
                x_stride_h: 512,
                norm: None,
                rope: None,
                hadamard_scale: None,
                cast: Some(CastInputs {
                    fmt: CAST_FMT_E4M3,
                    num_per_channels: 32,
                    round_sf: true,
                    sf_format: SF_FORMAT_UE8M0,
                }),
                bf16_stage: BF16_STAGE_TRANSFORM,
                small_batch: false,
                cache: Some(CacheOutput {
                    layout: CacheLayout {
                        quantized_dtype: CAST_FMT_E2M1,
                        quantized_elements: 512,
                        elements_per_sf: 32,
                        bf16_elements: 0,
                        do_cast: true,
                        sf_format: SF_FORMAT_UE8M0,
                        token_interleaved: true,
                    },
                    num_blocks: 4,
                    block_size: 1,
                    quant: &mut quant,
                    quant_block_stride: 512,
                    quant_token_stride: 512,
                    sf: &mut sf,
                    sf_block_stride: 32,
                    sf_token_stride: 32,
                    slot_mapping: &[0],
                }),
            },
            FusedTransformOutputs {
                out_bf16: None,
                out_quant: None,
                out_sf: None,
            },
        )
        .unwrap_err();
        assert!(error.contains("must equal the cast fmt"), "{error}");
        assert!(quant.iter().all(|&v| v == GUARD));
        assert!(sf.iter().all(|&v| v == GUARD));
    }

    #[test]
    fn fused_transform_rejects_factory_and_cache_mismatches_before_writing() {
        let x = make_x(&[1.0; 128], 1, 128);
        let weight = vec![bf16_bits(1.0); 128];
        let cos = vec![1.0f32; 8];
        let sin = vec![0.0f32; 8];
        // rope_offset + rotary_dim != head_dim
        let mut out = vec![0u16; 128];
        let error = fused_transform(
            FusedTransformInputs {
                num_heads: 1,
                head_dim: 128,
                x: &x,
                x_stride_n: 128,
                x_stride_h: 128,
                norm: Some((&weight, 1e-6)),
                rope: Some(RopeInputs {
                    positions: Positions::I32(&[0]),
                    cos: &cos,
                    sin: &sin,
                    cos_sin_stride: 8,
                    rotary_dim: 8,
                    rope_offset: 0,
                    is_neox: true,
                    conjugate: false,
                }),
                hadamard_scale: None,
                cast: None,
                bf16_stage: BF16_STAGE_TRANSFORM,
                small_batch: false,
                cache: None,
            },
            FusedTransformOutputs {
                out_bf16: Some(&mut out),
                out_quant: None,
                out_sf: None,
            },
        )
        .unwrap_err();
        assert!(error.contains("rope_offset"), "{error}");
        assert!(out.iter().all(|&v| v == 0));

        // hadamard with head_dim 512
        let x512 = make_x(&[1.0; 512], 1, 512);
        let mut out512 = vec![0u16; 512];
        let error = fused_transform(
            FusedTransformInputs {
                num_heads: 1,
                head_dim: 512,
                x: &x512,
                x_stride_n: 512,
                x_stride_h: 512,
                norm: None,
                rope: None,
                hadamard_scale: Some(1.0),
                cast: None,
                bf16_stage: BF16_STAGE_TRANSFORM,
                small_batch: false,
                cache: None,
            },
            FusedTransformOutputs {
                out_bf16: Some(&mut out512),
                out_quant: None,
                out_sf: None,
            },
        )
        .unwrap_err();
        assert!(error.contains("head_dim 128"), "{error}");
        assert!(out512.iter().all(|&v| v == 0));

        // ue8m0 without round_sf
        let mut quant = vec![GUARD; 128];
        let mut sf = vec![GUARD; 4];
        let error = fused_transform(
            FusedTransformInputs {
                num_heads: 1,
                head_dim: 128,
                x: &x,
                x_stride_n: 128,
                x_stride_h: 128,
                norm: None,
                rope: None,
                hadamard_scale: None,
                cast: Some(CastInputs {
                    fmt: CAST_FMT_E4M3,
                    num_per_channels: 32,
                    round_sf: false,
                    sf_format: SF_FORMAT_UE8M0,
                }),
                bf16_stage: BF16_STAGE_TRANSFORM,
                small_batch: false,
                cache: None,
            },
            FusedTransformOutputs {
                out_bf16: None,
                out_quant: Some(&mut quant),
                out_sf: Some(&mut sf),
            },
        )
        .unwrap_err();
        assert!(error.contains("round_sf"), "{error}");
        assert!(quant.iter().all(|&v| v == GUARD));
        assert!(sf.iter().all(|&v| v == GUARD));

        // cache elements_per_sf != num_per_channels
        let mut cache_quant = vec![GUARD; 4 * 512];
        let mut cache_sf = vec![GUARD; 4 * 16];
        let error = fused_transform(
            FusedTransformInputs {
                num_heads: 1,
                head_dim: 512,
                x: &x512,
                x_stride_n: 512,
                x_stride_h: 512,
                norm: None,
                rope: None,
                hadamard_scale: None,
                cast: Some(CastInputs {
                    fmt: CAST_FMT_E4M3,
                    num_per_channels: 32,
                    round_sf: true,
                    sf_format: SF_FORMAT_UE8M0,
                }),
                bf16_stage: BF16_STAGE_TRANSFORM,
                small_batch: false,
                cache: Some(CacheOutput {
                    layout: CacheLayout {
                        quantized_dtype: CAST_FMT_E4M3,
                        quantized_elements: 512,
                        elements_per_sf: 64,
                        bf16_elements: 0,
                        do_cast: true,
                        sf_format: SF_FORMAT_UE8M0,
                        token_interleaved: true,
                    },
                    num_blocks: 4,
                    block_size: 1,
                    quant: &mut cache_quant,
                    quant_block_stride: 512,
                    quant_token_stride: 512,
                    sf: &mut cache_sf,
                    sf_block_stride: 16,
                    sf_token_stride: 16,
                    slot_mapping: &[0],
                }),
            },
            FusedTransformOutputs {
                out_bf16: None,
                out_quant: None,
                out_sf: None,
            },
        )
        .unwrap_err();
        assert!(error.contains("elements_per_sf"), "{error}");
        assert!(cache_quant.iter().all(|&v| v == GUARD));
        assert!(cache_sf.iter().all(|&v| v == GUARD));

        // A value block stride that disagrees with the scale block byte stride.
        let mut big_sf = vec![GUARD; 4 * 512];
        let error = fused_transform(
            FusedTransformInputs {
                num_heads: 1,
                head_dim: 512,
                x: &x512,
                x_stride_n: 512,
                x_stride_h: 512,
                norm: None,
                rope: None,
                hadamard_scale: None,
                cast: Some(CastInputs {
                    fmt: CAST_FMT_E4M3,
                    num_per_channels: 32,
                    round_sf: true,
                    sf_format: SF_FORMAT_UE8M0,
                }),
                bf16_stage: BF16_STAGE_TRANSFORM,
                small_batch: false,
                cache: Some(CacheOutput {
                    layout: CacheLayout {
                        quantized_dtype: CAST_FMT_E4M3,
                        quantized_elements: 512,
                        elements_per_sf: 32,
                        bf16_elements: 0,
                        do_cast: true,
                        sf_format: SF_FORMAT_UE8M0,
                        token_interleaved: true,
                    },
                    num_blocks: 4,
                    block_size: 1,
                    quant: &mut cache_quant,
                    quant_block_stride: 509,
                    quant_token_stride: 512,
                    sf: &mut big_sf,
                    sf_block_stride: 512,
                    sf_token_stride: 512,
                    slot_mapping: &[0],
                }),
            },
            FusedTransformOutputs {
                out_bf16: None,
                out_quant: None,
                out_sf: None,
            },
        )
        .unwrap_err();
        assert!(error.contains("block stride"), "{error}");
        assert!(cache_quant.iter().all(|&v| v == GUARD));
        assert!(big_sf.iter().all(|&v| v == GUARD));
    }

    // ------------------------------------------------------ random_sampling ---

    #[test]
    fn random_sampling_resolves_the_lane_then_the_column_on_every_row() {
        // vocab 8193 -> bd 2048, five fine slots per lane. Row 0 puts 0.5 on
        // columns 0 and 2048: two slots of lane 0, so the fine pass must return
        // column 2048 for a draw in [0.5, 1) of the row mass, not the lane.
        const VOCAB: usize = 8193;
        const STRIDE: usize = 8200;
        let mut probs = vec![0f32; 2 * STRIDE];
        probs[0] = 0.5;
        probs[2048] = 0.5;
        // Row 1: weight only on column 17 (lane 17, first slot).
        probs[STRIDE + 17] = 1.0;
        // Word 0: low32 = 0xC0000000 >= limit (total = 2^31 -> limit = 2^31),
        // so the row redraws. Word 1: 0x60000000 = 0.75 * 2^31.
        let uniforms = [0xC000_0000u64, 0x6000_0000u64];
        let mut out = [-7i32; 2];
        let error = random_sampling(
            RandomSamplingInputs {
                probs: &probs,
                probs_stride: STRIDE,
                vocab_size: VOCAB,
                seq_seeds: &[1, 2],
                sample_positions: &[0, 0],
                rng_uniforms: &uniforms,
                is_nextn_predict: false,
            },
            &mut out,
        )
        .unwrap_err();
        assert!(error.contains("exhausted"), "{error}");
        assert_eq!(out, [-7, -7], "a rejected call writes nothing");
        let uniforms = [0xC000_0000u64, 0x6000_0000u64, 0x0000_0000u64];
        random_sampling(
            RandomSamplingInputs {
                probs: &probs,
                probs_stride: STRIDE,
                vocab_size: VOCAB,
                seq_seeds: &[1, 2],
                sample_positions: &[0, 0],
                rng_uniforms: &uniforms,
                is_nextn_predict: false,
            },
            &mut out,
        )
        .expect("three draws");
        // Row 0: r = 0.75 * 2^31; lane 0 holds all mass; r2 = r; fine slots are
        // [2^30, 2^30, 0, ...] -> column 2048.
        assert_eq!(out[0], 2048);
        // Row 1 draw 0 is 0 <= limit, so it consumes word 2 (0) and r = 0:
        // lane 17, r2 = 0, its only slot is 2^31 -> column 17.
        assert_eq!(out[1], 17);
    }

    #[test]
    fn random_sampling_ignores_the_row_padding_beyond_vocab() {
        // vocab 12 -> bd 16; columns 12..15 of the row are padding garbage and
        // must never enter the CDF.
        const VOCAB: usize = 12;
        const STRIDE: usize = 24;
        let mut probs = vec![f32::MAX; STRIDE];
        for col in 0..VOCAB {
            probs[col] = 0.0;
        }
        probs[3] = 0.5;
        probs[VOCAB] = 1.0; // padding
        probs[VOCAB + 1] = 1.0;
        probs[VOCAB + 2] = 1.0;
        probs[VOCAB + 3] = 1.0;
        let mut out = [0i32; 1];
        random_sampling(
            RandomSamplingInputs {
                probs: &probs,
                probs_stride: STRIDE,
                vocab_size: VOCAB,
                seq_seeds: &[7],
                sample_positions: &[3],
                rng_uniforms: &[0x1000_0000],
                is_nextn_predict: true,
            },
            &mut out,
        )
        .expect("sampling");
        // total = 0.5 * 2^31 = 2^30; limit = 3 * 2^30; word 0 = 2^28 is
        // accepted, r = 2^28, lane 3 holds it, column 3.
        assert_eq!(out[0], 3);
    }

    #[test]
    fn random_sampling_rejects_degenerate_rows_and_an_exhausted_stream() {
        const VOCAB: usize = 16;
        const STRIDE: usize = 16;
        let mut probs = vec![0f32; STRIDE];
        let mut out = [12345i32; 1];
        let error = random_sampling(
            RandomSamplingInputs {
                probs: &probs,
                probs_stride: STRIDE,
                vocab_size: VOCAB,
                seq_seeds: &[0],
                sample_positions: &[0],
                rng_uniforms: &[0u64; 4],
                is_nextn_predict: false,
            },
            &mut out,
        )
        .unwrap_err();
        assert!(error.contains("zero total mass"), "{error}");
        assert_eq!(out[0], 12345);

        // Mass of 1.5 > 1.
        probs[0] = 0.75;
        probs[1] = 0.75;
        let error = random_sampling(
            RandomSamplingInputs {
                probs: &probs,
                probs_stride: STRIDE,
                vocab_size: VOCAB,
                seq_seeds: &[0],
                sample_positions: &[0],
                rng_uniforms: &[0u64; 4],
                is_nextn_predict: false,
            },
            &mut out,
        )
        .unwrap_err();
        assert!(error.contains("exceeds 2^31"), "{error}");
        assert_eq!(out[0], 12345);

        // A negative probability is rejected by the wrapper itself.
        probs[0] = -0.25;
        probs[1] = 0.0;
        let error = random_sampling(
            RandomSamplingInputs {
                probs: &probs,
                probs_stride: STRIDE,
                vocab_size: VOCAB,
                seq_seeds: &[0],
                sample_positions: &[0],
                rng_uniforms: &[0u64; 4],
                is_nextn_predict: false,
            },
            &mut out,
        )
        .unwrap_err();
        assert!(error.contains("must be finite"), "{error}");
        assert_eq!(out[0], 12345);

        // Valid row, but no draw is accepted before the stream runs out.
        probs[0] = 1.0;
        probs[1] = 0.0;
        let error = random_sampling(
            RandomSamplingInputs {
                probs: &probs,
                probs_stride: STRIDE,
                vocab_size: VOCAB,
                seq_seeds: &[0],
                sample_positions: &[0],
                rng_uniforms: &[0xFFFF_FFFFu64; 2],
                is_nextn_predict: false,
            },
            &mut out,
        )
        .unwrap_err();
        assert!(error.contains("exhausted"), "{error}");
        assert_eq!(out[0], 12345);

        // A stride that is not a multiple of 8 never reaches the shim.
        let error = random_sampling(
            RandomSamplingInputs {
                probs: &probs,
                probs_stride: 20,
                vocab_size: VOCAB,
                seq_seeds: &[0],
                sample_positions: &[0],
                rng_uniforms: &[0u64; 4],
                is_nextn_predict: false,
            },
            &mut out,
        )
        .unwrap_err();
        assert!(error.contains("multiple of 8"), "{error}");
        assert_eq!(out[0], 12345);
    }
}

/// Launch geometry of the second fused batch, re-derived from the export.
///
/// Same contract as `src/w4c_fused.rs::geometry`: the table in
/// `csrc/d41f_w4c_fused2_launch_table.h` is the single source the launcher reads,
/// and this gate reverse-solves the same (threads, smem) pair from every variant's
/// `host.c` launch stack. It needs no GPU, so it runs in the sandbox.
#[cfg(test)]
mod geometry {
    use std::collections::BTreeMap;

    struct Launch {
        id: String,
        threads: i64,
        smem: i64,
        grid_dims: i64,
        kernel: usize,
        host: String,
    }

    fn table() -> Vec<Launch> {
        let text = include_str!("../csrc/d41f_w4c_fused2_launch_table.h");
        let mut rows = Vec::new();
        for line in text.lines() {
            let line = line.trim();
            let Some(rest) = line.strip_prefix("D41F_W4C_FUSED2_LAUNCH(") else {
                continue;
            };
            let body = rest.strip_suffix(')').expect("row ends with )");
            let fields: Vec<&str> = body.split(',').map(str::trim).collect();
            assert_eq!(fields.len(), 6, "row needs 6 fields: {body}");
            rows.push(Launch {
                id: fields[0].to_string(),
                threads: fields[1].parse().expect("threads"),
                smem: fields[2].parse().expect("smem"),
                grid_dims: fields[3].parse().expect("grid dims"),
                kernel: fields[4].parse().expect("kernel index"),
                host: fields[5].trim_matches('"').to_string(),
            });
        }
        assert!(!rows.is_empty(), "no rows parsed from the launch table");
        rows
    }

    struct HostStack {
        slots: i64,
        literals: BTreeMap<i64, i64>,
    }

    fn host_stack(path: &std::path::Path, kernel: usize) -> HostStack {
        let text = std::fs::read_to_string(path)
            .unwrap_or_else(|error| panic!("read {}: {error}", path.display()));
        let mut segments: Vec<(&str, &str)> = Vec::new();
        let mut cursor = 0usize;
        while let Some(offset) = text[cursor..].find("_packed == NULL)") {
            let marker = cursor + offset;
            let symbol_start = text[..marker].rfind("if (").expect("if ( prefix") + 4;
            let symbol = &text[symbol_start..marker];
            if !symbol.starts_with("__tvm_set_device") {
                segments.push((symbol, &text[cursor..marker]));
            }
            cursor = marker + "_packed == NULL)".len();
        }
        assert!(
            kernel < segments.len(),
            "{}: only {} launch segments, wanted #{}",
            path.display(),
            segments.len(),
            kernel
        );
        let (symbol, segment) = segments[kernel];

        let mut slots = 0i64;
        let mut literals = BTreeMap::new();
        let mut rest = segment;
        while let Some(offset) = rest.find(")[") {
            let after = &rest[offset + 2..];
            let close = after.find(']').expect("slot index");
            let index: i64 = after[..close].parse().expect("slot index digits");
            let tail = &after[close..];
            if let Some(value_at) = tail.find(".v_int64) = ") {
                if value_at < 40 {
                    let rhs = &tail[value_at + ".v_int64) = ".len()..];
                    let rhs_end = rhs.find(';').expect("statement end");
                    let rhs = &rhs[..rhs_end];
                    let digits: String = rhs
                        .trim_start_matches('(')
                        .trim_start_matches('(')
                        .trim_start_matches("int64_t)")
                        .chars()
                        .take_while(|c| c.is_ascii_digit() || *c == '-')
                        .collect();
                    if let Ok(value) = digits.parse::<i64>() {
                        literals.insert(index, value);
                    }
                }
            }
            if index + 1 > slots {
                slots = index + 1;
            }
            rest = &after[close..];
        }
        assert!(slots > 0, "{}: no stack slots parsed ({symbol})", path.display());
        HostStack { slots, literals }
    }

    fn param_count(variant_dir: &std::path::Path, kernel: usize) -> i64 {
        let path = variant_dir.join("manifest.json");
        let text = std::fs::read_to_string(&path)
            .unwrap_or_else(|error| panic!("read {}: {error}", path.display()));
        let mut starts: Vec<usize> = Vec::new();
        let mut cursor = 0usize;
        while let Some(offset) = text[cursor..].find("\"params_cu_order\"") {
            starts.push(cursor + offset);
            cursor += offset + "\"params_cu_order\"".len();
        }
        assert!(
            kernel < starts.len(),
            "{}: only {} params_cu_order blocks",
            path.display(),
            starts.len()
        );
        let begin = starts[kernel];
        let end = starts.get(kernel + 1).copied().unwrap_or(text.len());
        let block = &text[begin..end];
        let decls = block.matches("\"decl\"").count() as i64;
        assert!(decls > 0, "{}: kernel #{} has no params", path.display(), kernel);
        decls
    }

    #[test]
    fn launcher_geometry_matches_the_exported_host_stack() {
        let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../vendor/TileLang/kernels");
        let rows = table();
        assert_eq!(rows.len(), 5, "the table must cover 5 kernels");
        for row in &rows {
            let host_path = root.join(&row.host);
            let variant_dir = host_path.parent().expect("host.c has a parent").to_path_buf();
            let n_params = param_count(&variant_dir, row.kernel);
            let stack = host_stack(&host_path, row.kernel);

            let base = n_params + row.grid_dims + 3;
            let (smem, rule) = if stack.slots == base + 1 {
                (0i64, "no smem slot")
            } else if stack.slots == base + 2 {
                let value = stack.literals.get(&base).copied().unwrap_or_else(|| {
                    panic!(
                        "{}: smem slot {} is not a literal in {} (kernel #{})",
                        row.id,
                        base,
                        row.host,
                        row.kernel
                    )
                });
                (value, "smem slot present")
            } else {
                panic!(
                    "{}: {} stack slots do not fit the documented layout (n_params {} + {} grid \
                     dims => {} or {})",
                    row.id,
                    stack.slots,
                    n_params,
                    row.grid_dims,
                    base + 1,
                    base + 2
                )
            };
            let threads = stack
                .literals
                .get(&(n_params + row.grid_dims))
                .copied()
                .unwrap_or_else(|| {
                    panic!(
                        "{}: block.x slot {} is not a literal in {} (kernel #{})",
                        row.id,
                        n_params + row.grid_dims,
                        row.host,
                        row.kernel
                    )
                });
            assert_eq!(
                (row.threads, row.smem),
                (threads, smem),
                "{}: launcher table says (threads {}, smem {}) but host.c reverse-solves to \
                 (threads {threads}, smem {smem}) [{rule}, n_params {n_params}, {} slots, \
                 kernel #{}]",
                row.id,
                row.threads,
                row.smem,
                stack.slots,
                row.kernel
            );
        }
    }
}

/// Parity of the two second-batch fused entries against their host oracles.
///
/// `#[ignore]`d: needs a B200 and `DS41F_WITH_CUDA_OPS=1`.
///
///   - `random_sampling`: the fixture is one-hot per row (`probs[hot] = 1.0`), so
///     the fixed-point CDF interval of the hot column covers the whole draw range
///     and `out[row]` is the same column whatever RNG produced the draw. The
///     device draws through curand, the oracle through `rng_uniforms`; the
///     byte-exact comparison is still valid because the result cannot depend on
///     the draw.
///   - `fused_transform`: every `x` is 128.0, so the row mean square is exactly
///     16384, `mean_square + norm_eps` rounds back to 16384 in f32, `rsqrtf` and
///     `1/sqrtf` both return 2^-7 exactly, and the norm output is exactly the
///     weight. The rope uses dyadic cos/sin, so every fma is exact; the cast and
///     the cache store are integer/rounding arithmetic the oracle mirrors. All
///     three variants can therefore be compared byte for byte.
#[cfg(all(test, ds41f_cuda_ops))]
mod cuda_parity {
    use super::ffi;
    use core::ffi::c_void;
    use ds41f_sys::abi::{dtype, status, Tensor};

    extern "C" {
        fn cudaMalloc(ptr: *mut *mut c_void, size: usize) -> i32;
        fn cudaMemcpy(dst: *mut c_void, src: *const c_void, count: usize, kind: i32) -> i32;
        fn cudaFree(ptr: *mut c_void) -> i32;
    }
    const H2D: i32 = 1;
    const D2H: i32 = 2;
    const VOCAB: usize = 4096;
    const N: usize = 2;
    /// bf16 bits of 128.0: the norm fixture's only value.
    const X: u16 = 0x4300;

    struct Arena {
        base: *mut u8,
        used: usize,
        bytes: usize,
    }

    impl Arena {
        fn new(bytes: usize) -> Arena {
            let mut ptr: *mut c_void = core::ptr::null_mut();
            let rc = unsafe { cudaMalloc(&mut ptr, bytes) };
            assert_eq!(rc, 0, "cudaMalloc({bytes})");
            Arena { base: ptr.cast::<u8>(), used: 0, bytes }
        }

        /// Reserves room for `values` and copies it in. An empty slice reserves a
        /// single byte and copies nothing: `Vec::<T>::new().as_ptr()` is the
        /// dangling alignment pointer (`0x4` for `f32`), so a copy of even one byte
        /// from it faults on the host. The norm-only `fused_transform` variant has
        /// no rope window, which is exactly such an empty `cos`/`sin`.
        fn push<T: Copy>(&mut self, values: &[T]) -> *mut c_void {
            let bytes = core::mem::size_of_val(values);
            let len = bytes.max(1);
            let offset = self.used.div_ceil(256) * 256;
            assert!(offset + len <= self.bytes, "arena overflow");
            let ptr = unsafe { self.base.add(offset) };
            if bytes > 0 {
                let rc = unsafe { cudaMemcpy(ptr.cast(), values.as_ptr().cast(), bytes, H2D) };
                assert_eq!(rc, 0, "cudaMemcpy H2D");
            }
            self.used = offset + len;
            ptr.cast()
        }

        fn get<T: Copy>(&self, ptr: *mut c_void, out: &mut [T]) {
            let len = core::mem::size_of_val(out);
            let rc = unsafe { cudaMemcpy(out.as_mut_ptr().cast(), ptr, len, D2H) };
            assert_eq!(rc, 0, "cudaMemcpy D2H");
        }
    }

    impl Drop for Arena {
        fn drop(&mut self) {
            unsafe {
                cudaFree(self.base.cast());
            }
        }
    }

    fn t1(ptr: *mut c_void, len: i64, code: i32) -> Tensor {
        Tensor { data: ptr, shape: [len, 0, 0, 0], stride: [1, 0, 0, 0], ndim: 1, dtype: code }
    }

    fn t2(ptr: *mut c_void, rows: i64, cols: i64, row_stride: i64, code: i32) -> Tensor {
        Tensor {
            data: ptr,
            shape: [rows, cols, 0, 0],
            stride: [row_stride, 1, 0, 0],
            ndim: 2,
            dtype: code,
        }
    }

    fn t3(ptr: *mut c_void, d0: i64, d1: i64, d2: i64, code: i32) -> Tensor {
        Tensor {
            data: ptr,
            shape: [d0, d1, d2, 0],
            stride: [d1 * d2, d2, 1, 0],
            ndim: 3,
            dtype: code,
        }
    }

    fn image<T: Copy>(values: &[T]) -> Vec<u8> {
        let bytes = core::mem::size_of_val(values);
        let mut out = vec![0u8; bytes];
        unsafe {
            core::ptr::copy_nonoverlapping(values.as_ptr().cast::<u8>(), out.as_mut_ptr(), bytes);
        }
        out
    }

    fn assert_same_bytes(role: &str, got: &[u8], want: &[u8]) {
        assert_eq!(got.len(), want.len(), "{role}: length differs");
        if got != want {
            let index = got.iter().zip(want).position(|(a, b)| a != b).unwrap();
            panic!(
                "{role}: first difference at byte {index}: device {:#04x} vs oracle {:#04x}",
                got[index], want[index]
            );
        }
    }

    fn assert_cuda_path() {
        assert_eq!(unsafe { ffi::d41f_cuda_ops_active() }, 1, "not a CUDA build");
        assert_eq!(
            unsafe { ffi::d41f_cuda_w4c_fused2_variant_count() },
            5,
            "launcher variant count"
        );
    }

    fn assert_variant(expected: &str) {
        let ptr = unsafe { ffi::d41f_cuda_w4c_fused2_last_variant() };
        assert!(!ptr.is_null(), "no variant recorded");
        let got = unsafe { core::ffi::CStr::from_ptr(ptr) }.to_str().expect("variant name is utf8");
        assert_eq!(got, expected, "dispatch selected the wrong variant");
    }

    #[test]
    #[ignore = "needs a B200 and DS41F_WITH_CUDA_OPS=1"]
    fn cuda_parity_random_sampling() {
        assert_cuda_path();
        let num_tokens = 3usize;
        let hot = [5usize, 4095, 1234];
        let mut probs = vec![0.0f32; num_tokens * VOCAB];
        for row in 0..num_tokens {
            probs[row * VOCAB + hot[row]] = 1.0;
        }
        let seeds = [7u64, 11, 13];
        let positions = [0i32, 1, 2];
        let uniforms = [0u64; 4];
        for nextn in [0i32, 1] {
            let mut a = Arena::new(num_tokens * VOCAB * 4 + (1 << 16));
            let p_probs = a.push(&probs);
            let p_seeds = a.push(&seeds);
            let p_positions = a.push(&positions);
            let p_out = a.push(&vec![0i32; num_tokens]);
            let p_uniforms = a.push(&uniforms);
            let mut t_probs =
                t2(p_probs, num_tokens as i64, VOCAB as i64, VOCAB as i64, dtype::F32);
            let t_seeds = t1(p_seeds, (num_tokens * 8) as i64, dtype::U8);
            let t_positions = t1(p_positions, num_tokens as i64, dtype::I32);
            let mut t_out = t1(p_out, num_tokens as i64, dtype::I32);
            let t_uniforms = t1(p_uniforms, 32, dtype::U8);
            let args = ffi::RandomSamplingArgs {
                probs: &t_probs,
                seq_seeds: &t_seeds,
                sample_positions: &t_positions,
                out: &mut t_out,
                rng_uniforms: &t_uniforms,
                vocab_size: VOCAB as i32,
                is_nextn_predict: nextn,
                rng_draws: 4,
            };
            let code = unsafe { ffi::d41f_random_sampling_impl(&args, crate::stream::entry_or_refuse("d41f_random_sampling_impl")) };
            assert_eq!(code, status::OK, "nextn {nextn}: {}", crate::last_error());
            assert_variant(if nextn != 0 {
                "random_sampling_tl/v4096_nextn1"
            } else {
                "random_sampling_tl/v4096_nextn0"
            });
            let mut device = vec![0i32; num_tokens];
            a.get(p_out, &mut device);

            let mut oracle = vec![0i32; num_tokens];
            let mut h_probs = t2(probs.as_ptr() as *mut c_void, num_tokens as i64, VOCAB as i64,
                                 VOCAB as i64, dtype::F32);
            let h_seeds = t1(seeds.as_ptr() as *mut c_void, (num_tokens * 8) as i64, dtype::U8);
            let h_positions = t1(positions.as_ptr() as *mut c_void, num_tokens as i64, dtype::I32);
            let mut h_out = t1(oracle.as_mut_ptr().cast(), num_tokens as i64, dtype::I32);
            let h_uniforms = t1(uniforms.as_ptr() as *mut c_void, 32, dtype::U8);
            let h_args = ffi::RandomSamplingArgs {
                probs: &h_probs,
                seq_seeds: &h_seeds,
                sample_positions: &h_positions,
                out: &mut h_out,
                rng_uniforms: &h_uniforms,
                vocab_size: VOCAB as i32,
                is_nextn_predict: nextn,
                rng_draws: 4,
            };
            let code = unsafe { ffi::d41f_random_sampling_ref(&h_args, crate::stream::entry_or_refuse("d41f_random_sampling_ref")) };
            assert_eq!(code, status::OK, "ref: {}", crate::last_error());
            assert_same_bytes("out", &image(&device), &image(&oracle));
            for row in 0..num_tokens {
                assert_eq!(device[row], hot[row] as i32, "row {row}");
            }
            let _ = &mut h_probs;
        }
    }

    #[test]
    #[ignore = "needs a B200 and DS41F_WITH_CUDA_OPS=1"]
    fn cuda_parity_fused_transform() {
        assert_cuda_path();
        let names = [
            "fused_norm_rope_hadamard_cast_store_kvcache_tl/e4m3_ue8m0_neox_rot128",
            "fused_norm_rope_hadamard_cast_store_kvcache_tl/e4m3_ue8m0_norm_rope_store",
            "fused_norm_rope_hadamard_cast_store_kvcache_tl/norm_only_bf16_nocache",
        ];
        for index in 0..3usize {
            let (head_dim, do_rope, norm_eps, rotary_dim, rope_offset, is_neox, positions_i64,
                 return_bf16, bf16_stage, return_quant) = super::transform_tuple(index);
            let head_dim = head_dim as usize;
            let x: Vec<u16> = vec![X; N * head_dim];
            let weight: Vec<u16> = (0..head_dim)
                .map(|col| {
                    let value = ((col % 5) as f32 + 1.0) * 0.25;
                    half(value)
                })
                .collect();
            let half_dim = (rotary_dim / 2) as usize;
            let cos: Vec<f32> = (0..N * half_dim).map(|_| 0.5).collect();
            let sin: Vec<f32> = (0..N * half_dim).map(|_| 0.25).collect();
            let positions_i32 = [0i32, 1];
            let positions_i64_values = [0i64, 1];
            let slot_mapping = [3i32, 100];
            let block_stride = 64 * head_dim;
            let num_scales = head_dim / 32;
            let cache_quant_len = 2 * block_stride;
            let cache_sf_len = 2 * block_stride;

            let mut a = Arena::new(4 << 20);
            let p_x = a.push(&x);
            let p_weight = a.push(&weight);
            let p_positions32 = a.push(&positions_i32);
            let p_positions64 = a.push(&positions_i64_values);
            let p_cos = a.push(&cos);
            let p_sin = a.push(&sin);
            let p_out_bf16 = a.push(&vec![0u16; N * head_dim]);
            let p_out_quant = a.push(&vec![0u8; N * head_dim]);
            let p_out_sf = a.push(&vec![0u8; N * num_scales]);
            let p_cache_quant = a.push(&vec![0u8; cache_quant_len]);
            let p_cache_sf = a.push(&vec![0u8; cache_sf_len]);
            let p_slots = a.push(&slot_mapping);

            let make_args = |logits_off: isize| -> ffi::FusedTransformArgs {
                let _ = logits_off;
                ffi::FusedTransformArgs {
                    x: core::ptr::null(),
                    weight: core::ptr::null(),
                    positions: core::ptr::null(),
                    cos: core::ptr::null(),
                    sin: core::ptr::null(),
                    out_bf16: core::ptr::null_mut(),
                    out_quant: core::ptr::null_mut(),
                    out_sf: core::ptr::null_mut(),
                    cache_quant: core::ptr::null_mut(),
                    cache_sf: core::ptr::null_mut(),
                    slot_mapping: core::ptr::null(),
                    num_heads: 1,
                    head_dim: head_dim as i32,
                    do_norm: 1,
                    norm_eps,
                    do_rope,
                    rotary_dim,
                    rope_offset,
                    is_neox,
                    conjugate: 0,
                    do_hadamard: 0,
                    hadamard_scale: 1.0,
                    cast_fmt: if return_quant + return_bf16 > 0 && index < 2 { 1 } else { 0 },
                    num_per_channels: if index < 2 { 32 } else { 0 },
                    round_sf: if index < 2 { 1 } else { 0 },
                    sf_format: if index < 2 { 1 } else { 0 },
                    return_bf16,
                    bf16_stage,
                    return_quant,
                    cache_quantized_dtype: if index < 2 { 1 } else { 0 },
                    cache_quantized_elements: if index < 2 { 512 } else { 0 },
                    cache_elements_per_sf: if index < 2 { 32 } else { 0 },
                    cache_bf16_elements: 0,
                    cache_do_cast: if index < 2 { 1 } else { 0 },
                    cache_sf_format: if index < 2 { 1 } else { 0 },
                    cache_token_interleaved: if index < 2 { 1 } else { 0 },
                    block_size: if index < 2 { 64 } else { 0 },
                    small_batch: if index == 2 { 1 } else { 0 },
                }
            };

            // Device side.
            let mut t_x = t3(p_x, N as i64, 1, head_dim as i64, dtype::BF16);
            let t_weight = t1(p_weight, head_dim as i64, dtype::BF16);
            let t_positions32 = t1(p_positions32, N as i64, dtype::I32);
            let t_positions64 = t1(p_positions64, (N * 8) as i64, dtype::U8);
            let t_cos = t2(p_cos, N as i64, half_dim as i64, half_dim as i64, dtype::F32);
            let t_sin = t2(p_sin, N as i64, half_dim as i64, half_dim as i64, dtype::F32);
            let mut t_out_bf16 = t3(p_out_bf16, N as i64, 1, head_dim as i64, dtype::BF16);
            let mut t_out_quant = t3(p_out_quant, N as i64, 1, head_dim as i64, dtype::FP8_E4M3);
            let mut t_out_sf = t3(p_out_sf, N as i64, 1, num_scales as i64, dtype::U8);
            let mut t_cache_quant =
                t3(p_cache_quant, 2, 64, head_dim as i64, dtype::FP8_E4M3);
            let mut t_cache_sf = Tensor {
                data: p_cache_sf,
                shape: [2, 64, num_scales as i64, 0],
                stride: [block_stride as i64, num_scales as i64, 1, 0],
                ndim: 3,
                dtype: dtype::U8,
            };
            let t_slots = t1(p_slots, N as i64, dtype::I32);
            let mut args = make_args(0);
            args.x = &t_x;
            args.weight = &t_weight;
            args.positions = if do_rope != 0 {
                if positions_i64 != 0 { &t_positions64 } else { &t_positions32 }
            } else {
                core::ptr::null()
            };
            args.cos = if do_rope != 0 { &t_cos } else { core::ptr::null() };
            args.sin = if do_rope != 0 { &t_sin } else { core::ptr::null() };
            args.out_bf16 = if return_bf16 != 0 { &mut t_out_bf16 } else { core::ptr::null_mut() };
            args.out_quant = if return_quant != 0 { &mut t_out_quant } else { core::ptr::null_mut() };
            args.out_sf = if return_quant != 0 { &mut t_out_sf } else { core::ptr::null_mut() };
            if index < 2 {
                args.cache_quant = &mut t_cache_quant;
                args.cache_sf = &mut t_cache_sf;
                args.slot_mapping = &t_slots;
            }
            // Progress markers reach the sanitizer log through `--nocapture`, so a
            // crash inside one variant names the phase it died in.
            eprintln!("W4C_FUSED2 transform[{index}] {}: launch", names[index]);
            let code = unsafe { ffi::d41f_fused_transform_impl(&args, crate::stream::entry_or_refuse("d41f_fused_transform_impl")) };
            assert_eq!(code, status::OK, "{}: {}", names[index], crate::last_error());
            assert_variant(names[index]);

            let mut device_out_bf16 = vec![0u16; N * head_dim];
            let mut device_out_quant = vec![0u8; N * head_dim];
            let mut device_out_sf = vec![0u8; N * num_scales];
            let mut device_cache_quant = vec![0u8; cache_quant_len];
            let mut device_cache_sf = vec![0u8; cache_sf_len];
            eprintln!("W4C_FUSED2 transform[{index}] {}: device copies", names[index]);
            a.get(p_out_bf16, &mut device_out_bf16);
            a.get(p_out_quant, &mut device_out_quant);
            a.get(p_out_sf, &mut device_out_sf);
            a.get(p_cache_quant, &mut device_cache_quant);
            a.get(p_cache_sf, &mut device_cache_sf);

            // Oracle side, same fixtures on the host.
            let mut oracle_out_bf16 = vec![0u16; N * head_dim];
            let mut oracle_out_quant = vec![0u8; N * head_dim];
            let mut oracle_out_sf = vec![0u8; N * num_scales];
            let mut oracle_cache_quant = vec![0u8; cache_quant_len];
            let mut oracle_cache_sf = vec![0u8; cache_sf_len];
            let mut h_x = t3(x.as_ptr() as *mut c_void, N as i64, 1, head_dim as i64, dtype::BF16);
            let h_weight = t1(weight.as_ptr() as *mut c_void, head_dim as i64, dtype::BF16);
            let h_positions32 = t1(positions_i32.as_ptr() as *mut c_void, N as i64, dtype::I32);
            let h_positions64 = t1(positions_i64_values.as_ptr() as *mut c_void, (N * 8) as i64,
                                   dtype::U8);
            let h_cos = t2(cos.as_ptr() as *mut c_void, N as i64, half_dim as i64,
                           half_dim as i64, dtype::F32);
            let h_sin = t2(sin.as_ptr() as *mut c_void, N as i64, half_dim as i64,
                           half_dim as i64, dtype::F32);
            let mut h_out_bf16 = t3(oracle_out_bf16.as_mut_ptr().cast(), N as i64, 1,
                                    head_dim as i64, dtype::BF16);
            let mut h_out_quant = t3(oracle_out_quant.as_mut_ptr().cast(), N as i64, 1,
                                     head_dim as i64, dtype::FP8_E4M3);
            let mut h_out_sf = t3(oracle_out_sf.as_mut_ptr().cast(), N as i64, 1,
                                  num_scales as i64, dtype::U8);
            let mut h_cache_quant = t3(oracle_cache_quant.as_mut_ptr().cast(), 2, 64,
                                       head_dim as i64, dtype::FP8_E4M3);
            let mut h_cache_sf = Tensor {
                data: oracle_cache_sf.as_mut_ptr().cast(),
                shape: [2, 64, num_scales as i64, 0],
                stride: [block_stride as i64, num_scales as i64, 1, 0],
                ndim: 3,
                dtype: dtype::U8,
            };
            let h_slots = t1(slot_mapping.as_ptr() as *mut c_void, N as i64, dtype::I32);
            let mut h_args = make_args(0);
            h_args.x = &h_x;
            h_args.weight = &h_weight;
            h_args.positions = if do_rope != 0 {
                if positions_i64 != 0 { &h_positions64 } else { &h_positions32 }
            } else {
                core::ptr::null()
            };
            h_args.cos = if do_rope != 0 { &h_cos } else { core::ptr::null() };
            h_args.sin = if do_rope != 0 { &h_sin } else { core::ptr::null() };
            h_args.out_bf16 = if return_bf16 != 0 { &mut h_out_bf16 } else {
                core::ptr::null_mut()
            };
            h_args.out_quant = if return_quant != 0 { &mut h_out_quant } else {
                core::ptr::null_mut()
            };
            h_args.out_sf = if return_quant != 0 { &mut h_out_sf } else {
                core::ptr::null_mut()
            };
            if index < 2 {
                h_args.cache_quant = &mut h_cache_quant;
                h_args.cache_sf = &mut h_cache_sf;
                h_args.slot_mapping = &h_slots;
            }
            eprintln!("W4C_FUSED2 transform[{index}] {}: copies+oracle", names[index]);
            let code = unsafe { ffi::d41f_fused_transform_ref(&h_args, crate::stream::entry_or_refuse("d41f_fused_transform_ref")) };
            assert_eq!(code, status::OK, "ref {}: {}", names[index], crate::last_error());

            if return_bf16 != 0 {
                assert_same_bytes("out_bf16", &image(&device_out_bf16), &image(&oracle_out_bf16));
            }
            if return_quant != 0 {
                assert_same_bytes("out_quant", &image(&device_out_quant),
                                  &image(&oracle_out_quant));
                assert_same_bytes("out_sf", &image(&device_out_sf), &image(&oracle_out_sf));
            }
            if index < 2 {
                assert_same_bytes("cache_quant", &image(&device_cache_quant),
                                  &image(&oracle_cache_quant));
                assert_same_bytes("cache_sf", &image(&device_cache_sf),
                                  &image(&oracle_cache_sf));
            }
            let _ = (&mut h_x, &mut t_x, &t_weight);
        }
    }

    /// bf16 bits of a dyadic f32 value (round to nearest even, like the device).
    fn half(value: f32) -> u16 {
        let bits = value.to_bits();
        let rounding = 0x7fff + ((bits >> 16) & 1);
        ((bits.wrapping_add(rounding)) >> 16) as u16
    }
}

/// The three compiled `fused_transform` tuples, field for field. Shared by the
/// CUDA parity module and its sandbox fixture check so the two cannot drift.
/// (head_dim, do_rope, norm_eps, rotary_dim, rope_offset, is_neox, positions_i64,
///  return_bf16, bf16_stage, return_quant)
#[cfg(test)]
fn transform_tuple(index: usize) -> (i32, i32, f32, i32, i32, i32, i32, i32, i32, i32) {
    match index {
        0 => (512, 1, 1e-5, 128, 384, 1, 1, 0, BF16_STAGE_TRANSFORM, 1),
        1 => (512, 1, 1e-6, 64, 448, 0, 0, 1, BF16_STAGE_CAST_BACK, 0),
        _ => (128, 0, 1e-6, 0, 0, 0, 0, 1, BF16_STAGE_NORM, 0),
    }
}

/// Fixture validity for the CUDA parity module, checkable without a GPU.
///
/// `_ref` validates *values* the launcher cannot read (the cache layout
/// contract, the position range, the seed bookkeeping). A parity fixture that
/// `_ref` rejects never reaches a device comparison, so the exact same fixture is
/// asserted here against the oracle in the sandbox; a failure prints the oracle's
/// rejection verbatim. Keep these two in lockstep with `cuda_parity`.
#[cfg(test)]
mod fixture_check {
    use core::ffi::c_void;

    use ds41f_sys::abi::{dtype, status, Tensor};

    use super::ffi;

    fn t1(ptr: *mut c_void, len: i64, code: i32) -> Tensor {
        Tensor { data: ptr, shape: [len, 0, 0, 0], stride: [1, 0, 0, 0], ndim: 1, dtype: code }
    }

    fn t2(ptr: *mut c_void, rows: i64, cols: i64, row_stride: i64, code: i32) -> Tensor {
        Tensor {
            data: ptr,
            shape: [rows, cols, 0, 0],
            stride: [row_stride, 1, 0, 0],
            ndim: 2,
            dtype: code,
        }
    }

    fn t3(ptr: *mut c_void, d0: i64, d1: i64, d2: i64, code: i32) -> Tensor {
        Tensor {
            data: ptr,
            shape: [d0, d1, d2, 0],
            stride: [d1 * d2, d2, 1, 0],
            ndim: 3,
            dtype: code,
        }
    }

    /// bf16 bits of a dyadic f32 value.
    fn half(value: f32) -> u16 {
        let bits = value.to_bits();
        let rounding = 0x7fff + ((bits >> 16) & 1);
        ((bits.wrapping_add(rounding)) >> 16) as u16
    }

    /// The fixture of `cuda_parity::cuda_parity_fused_transform`, on host memory.
    #[test]
    fn fused_transform_parity_fixture_is_accepted_by_the_oracle() {
        const N: usize = 2;
        let names = [
            "e4m3_ue8m0_neox_rot128",
            "e4m3_ue8m0_norm_rope_store",
            "norm_only_bf16_nocache",
        ];
        for index in 0..3usize {
            let (head_dim, do_rope, norm_eps, rotary_dim, rope_offset, is_neox, positions_i64,
                 return_bf16, bf16_stage, return_quant) = super::transform_tuple(index);
            let head_dim = head_dim as usize;
            let x: Vec<u16> = vec![0x4300u16; N * head_dim];
            let weight: Vec<u16> = (0..head_dim)
                .map(|col| half(((col % 5) as f32 + 1.0) * 0.25))
                .collect();
            let half_dim = (rotary_dim / 2) as usize;
            let cos: Vec<f32> = vec![0.5; N * half_dim];
            let sin: Vec<f32> = vec![0.25; N * half_dim];
            let positions_i32 = [0i32, 1];
            let positions_i64_values = [0i64, 1];
            let slot_mapping = [3i32, 100];
            let block_stride = 64 * head_dim;
            let num_scales = head_dim / 32;
            let mut out_bf16 = vec![0u16; N * head_dim];
            let mut out_quant = vec![0u8; N * head_dim];
            let mut out_sf = vec![0u8; N * num_scales];
            let mut cache_quant = vec![0u8; 2 * block_stride];
            let mut cache_sf = vec![0u8; 2 * block_stride];

            let h_x = t3(x.as_ptr() as *mut c_void, N as i64, 1, head_dim as i64, dtype::BF16);
            let h_weight = t1(weight.as_ptr() as *mut c_void, head_dim as i64, dtype::BF16);
            let h_positions32 = t1(positions_i32.as_ptr() as *mut c_void, N as i64, dtype::I32);
            let h_positions64 = t1(positions_i64_values.as_ptr() as *mut c_void, (N * 8) as i64,
                                   dtype::U8);
            let h_cos = t2(cos.as_ptr() as *mut c_void, N as i64, half_dim as i64,
                           half_dim as i64, dtype::F32);
            let h_sin = t2(sin.as_ptr() as *mut c_void, N as i64, half_dim as i64,
                           half_dim as i64, dtype::F32);
            let mut h_out_bf16 =
                t3(out_bf16.as_mut_ptr().cast(), N as i64, 1, head_dim as i64, dtype::BF16);
            let mut h_out_quant =
                t3(out_quant.as_mut_ptr().cast(), N as i64, 1, head_dim as i64, dtype::FP8_E4M3);
            let mut h_out_sf =
                t3(out_sf.as_mut_ptr().cast(), N as i64, 1, num_scales as i64, dtype::U8);
            let mut h_cache_quant = t3(cache_quant.as_mut_ptr().cast(), 2, 64, head_dim as i64,
                                       dtype::FP8_E4M3);
            let mut h_cache_sf = Tensor {
                data: cache_sf.as_mut_ptr().cast(),
                shape: [2, 64, num_scales as i64, 0],
                stride: [block_stride as i64, num_scales as i64, 1, 0],
                ndim: 3,
                dtype: dtype::U8,
            };
            let h_slots = t1(slot_mapping.as_ptr() as *mut c_void, N as i64, dtype::I32);

            let mut args = ffi::FusedTransformArgs {
                x: &h_x,
                weight: &h_weight,
                positions: if do_rope != 0 {
                    if positions_i64 != 0 { &h_positions64 } else { &h_positions32 }
                } else {
                    core::ptr::null()
                },
                cos: if do_rope != 0 { &h_cos } else { core::ptr::null() },
                sin: if do_rope != 0 { &h_sin } else { core::ptr::null() },
                out_bf16: if return_bf16 != 0 { &mut h_out_bf16 } else {
                    core::ptr::null_mut()
                },
                out_quant: if return_quant != 0 { &mut h_out_quant } else {
                    core::ptr::null_mut()
                },
                out_sf: if return_quant != 0 { &mut h_out_sf } else { core::ptr::null_mut() },
                cache_quant: core::ptr::null_mut(),
                cache_sf: core::ptr::null_mut(),
                slot_mapping: core::ptr::null(),
                num_heads: 1,
                head_dim: head_dim as i32,
                do_norm: 1,
                norm_eps,
                do_rope,
                rotary_dim,
                rope_offset,
                is_neox,
                conjugate: 0,
                do_hadamard: 0,
                hadamard_scale: 1.0,
                cast_fmt: if index < 2 { 1 } else { 0 },
                num_per_channels: if index < 2 { 32 } else { 0 },
                round_sf: if index < 2 { 1 } else { 0 },
                sf_format: if index < 2 { 1 } else { 0 },
                return_bf16,
                bf16_stage,
                return_quant,
                cache_quantized_dtype: if index < 2 { 1 } else { 0 },
                cache_quantized_elements: if index < 2 { 512 } else { 0 },
                cache_elements_per_sf: if index < 2 { 32 } else { 0 },
                cache_bf16_elements: 0,
                cache_do_cast: if index < 2 { 1 } else { 0 },
                cache_sf_format: if index < 2 { 1 } else { 0 },
                cache_token_interleaved: if index < 2 { 1 } else { 0 },
                block_size: if index < 2 { 64 } else { 0 },
                small_batch: if index == 2 { 1 } else { 0 },
            };
            if index < 2 {
                args.cache_quant = &mut h_cache_quant;
                args.cache_sf = &mut h_cache_sf;
                args.slot_mapping = &h_slots;
            }
            let code = unsafe { ffi::d41f_fused_transform_ref(&args, core::ptr::null_mut()) };
            assert_eq!(code, status::OK, "oracle rejects the {} fixture: {}", names[index],
                       crate::last_error());
        }
    }

    /// The fixture of `cuda_parity::cuda_parity_random_sampling`, on host memory.
    #[test]
    fn random_sampling_parity_fixture_is_accepted_by_the_oracle() {
        let num_tokens = 3usize;
        let hot = [5usize, 4095, 1234];
        let mut probs = vec![0.0f32; num_tokens * 4096];
        for row in 0..num_tokens {
            probs[row * 4096 + hot[row]] = 1.0;
        }
        let seeds = [7u64, 11, 13];
        let positions = [0i32, 1, 2];
        let uniforms = [0u64; 4];
        let mut out = vec![0i32; num_tokens];
        let mut h_probs =
            t2(probs.as_mut_ptr().cast(), num_tokens as i64, 4096, 4096, dtype::F32);
        let h_seeds = t1(seeds.as_ptr() as *mut c_void, (num_tokens * 8) as i64, dtype::U8);
        let h_positions = t1(positions.as_ptr() as *mut c_void, num_tokens as i64, dtype::I32);
        let mut h_out = t1(out.as_mut_ptr().cast(), num_tokens as i64, dtype::I32);
        let h_uniforms = t1(uniforms.as_ptr() as *mut c_void, 32, dtype::U8);
        let args = ffi::RandomSamplingArgs {
            probs: &h_probs,
            seq_seeds: &h_seeds,
            sample_positions: &h_positions,
            out: &mut h_out,
            rng_uniforms: &h_uniforms,
            vocab_size: 4096,
            is_nextn_predict: 0,
            rng_draws: 4,
        };
        let code = unsafe { ffi::d41f_random_sampling_ref(&args, core::ptr::null_mut()) };
        assert_eq!(code, status::OK, "oracle rejects the fixture: {}", crate::last_error());
        for row in 0..num_tokens {
            assert_eq!(out[row], hot[row] as i32,
                       "the one-hot fixture must select its hot column, row {row}");
        }
        let _ = &mut h_probs;
    }
}

