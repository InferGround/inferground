//! SGLang 0.5.23 device kernels of the MiniMax-H3 DiT block, reused unchanged (R1 stage S1).
//!
//! The six SGLang-authored kernels are embedded as the cubins SGLang's runtime builds on the B200
//! (`vendor/sglang-0.5.23/`, byte-identical; see its `PROVENANCE.md`) and launched by
//! `cuda/h3-sgl-glue.cpp` with SGLang's own launch decisions. The two GEMM forms call cuBLAS /
//! cuBLASLt exactly the way torch does inside SGLang's process. Rust only orchestrates: every entry
//! takes raw device pointers and element strides, the way the SGLang launchers take tensors.
//!
//! `sgl-kernels` is opt-in: with the feature off, or on a host where `build.rs` selected
//! declarations-only, [`Sgl::open`] reports why it cannot run instead of failing to link.

/// The reason a build cannot run the SGLang kernels.
pub const NO_BACKEND_REASON: &str = "mxh3 sgl kernels: this build has no CUDA backend (the \
     `sgl-kernels` feature is off, or build.rs selected declarations-only because IG_NO_CUDA is set / \
     nvcc is unreachable)";

/// Vendored kernel images in the order `mxh3_sgl_open` expects them.
pub const IMAGES: [(&str, &[u8]); 8] = [
    (
        "triton/_rmsnorm_indexed_scale_shift_kernel.cubin",
        include_bytes!(concat!(env!("OUT_DIR"), "/prebuilt/ig-kernels/vendor/sglang-0.5.23/triton/_rmsnorm_indexed_scale_shift_kernel.cubin")),
    ),
    (
        "triton/_indexed_gate_bf16_kernel.cubin",
        include_bytes!(concat!(env!("OUT_DIR"), "/prebuilt/ig-kernels/vendor/sglang-0.5.23/triton/_indexed_gate_bf16_kernel.cubin")),
    ),
    (
        "triton/_pack_qkv_destination_major_kernel.cubin",
        include_bytes!(concat!(env!("OUT_DIR"), "/prebuilt/ig-kernels/vendor/sglang-0.5.23/triton/_pack_qkv_destination_major_kernel.cubin")),
    ),
    (
        "jit/sgl_kernel_jit_qknorm_rope_128_96_true_true_bf16_t_bf16_t_true_false_true.sm_100a.cubin",
        include_bytes!(concat!(env!("OUT_DIR"), "/prebuilt/ig-kernels/vendor/sglang-0.5.23/jit/sgl_kernel_jit_qknorm_rope_128_96_true_true_bf16_t_bf16_t_true_false_true.sm_100a.cubin")),
    ),
    (
        "jit/sgl_kernel_jit_diffusion_usp_relayout_bf16_t.sm_100a.cubin",
        include_bytes!(concat!(env!("OUT_DIR"), "/prebuilt/ig-kernels/vendor/sglang-0.5.23/jit/sgl_kernel_jit_diffusion_usp_relayout_bf16_t.sm_100a.cubin")),
    ),
    (
        "jit/sgl_kernel_jit_rounded_activation_bf16_t_true.sm_100a.cubin",
        include_bytes!(concat!(env!("OUT_DIR"), "/prebuilt/ig-kernels/vendor/sglang-0.5.23/jit/sgl_kernel_jit_rounded_activation_bf16_t_true.sm_100a.cubin")),
    ),
    (
        "triton/_indexed_scale_shift_bf16_kernel.cubin",
        include_bytes!(concat!(env!("OUT_DIR"), "/prebuilt/ig-kernels/vendor/sglang-0.5.23/triton/_indexed_scale_shift_bf16_kernel.cubin")),
    ),
    (
        "jit/sgl_kernel_jit_qknorm_128_true_bf16_t_true.sm_100a.cubin",
        include_bytes!(concat!(env!("OUT_DIR"), "/prebuilt/ig-kernels/vendor/sglang-0.5.23/jit/sgl_kernel_jit_qknorm_128_true_bf16_t_true.sm_100a.cubin")),
    ),
];

/// The symbol `mxh3_sgl_open` looks up in each image (must match `kSymbols` in the glue).
pub const SYMBOLS: [&str; 8] = [
    "_rmsnorm_indexed_scale_shift_kernel",
    "_indexed_gate_bf16_kernel",
    "_pack_qkv_destination_major_kernel",
    "_ZN6sglang27fused_qknorm_rope_half_warpILl96ELb1ELb1E13__nv_bfloat16S1_Lb1ELb0ElLb0EEEvNSt11conditionalILb0ENS_22QKNormRopePackKVParamsENS2_IXT7_ENS_26QKNormRopeOutOfPlaceParamsENS_16QKNormRopeParamsEE4typeEE4typeE",
    "_ZN6sglang12usp_relayout39_GLOBAL__N__9413cb47_7_cuda_cu_1bdb14be26usp_merge_heads_vec_kernelI13__nv_bfloat16Li8EEEvPT_PKS4_llllll",
    "_ZN6sglang18act_and_mul_kernelI13__nv_bfloat16LNS_14ActivationKindE0ELb1ELb0ELb1ELb1ELb0ELb0EEEvNS_16ActivationParamsE",
    "_indexed_scale_shift_bf16_kernel",
    "_ZN6sglang22fused_qknorm_half_warpILb1E13__nv_bfloat16EEvNS_12QKNormParamsE",
];

/// A device pointer as the glue takes it.
pub type DevPtr = *mut std::ffi::c_void;

/// Declares the glue ABI once: the real `extern "C"` block when the glue is compiled, otherwise
/// stand-ins that can never run (without a backend `Sgl::open` refuses, so no `Sgl` exists to call them).
macro_rules! glue_abi {
    ($( fn $name:ident( $( $arg:ident : $ty:ty ),* ) -> $ret:ty ; )*) => {
        #[cfg(all(feature = "sgl-kernels", not(ig_no_cuda)))]
        mod backend {
            #[allow(unused_imports)]
            use super::DevPtr;
            #[allow(unused_imports)]
            use std::ffi::{c_char, c_int, c_void};
            extern "C" { $( pub fn $name( $( $arg : $ty ),* ) -> $ret; )* }
        }
        #[cfg(not(all(feature = "sgl-kernels", not(ig_no_cuda))))]
        #[allow(dead_code, unused_variables, clippy::too_many_arguments)]
        mod backend {
            #[allow(unused_imports)]
            use super::DevPtr;
            #[allow(unused_imports)]
            use std::ffi::{c_char, c_int, c_void};
            $( pub unsafe fn $name( $( $arg : $ty ),* ) -> $ret { unreachable!("{}", super::NO_BACKEND_REASON) } )*
        }
    };
}

glue_abi! {
    fn mxh3_sgl_open(device: c_int, images: *const *const c_void, n: c_int, out: *mut *mut c_void, info: *mut c_char, len: c_int) -> c_int;
    fn mxh3_sgl_close(ctx: *mut c_void) -> ();
    fn mxh3_sgl_launch_info(ctx: *mut c_void, sm: *mut c_int, qk: *mut c_int) -> c_int;
    fn mxh3_sgl_rmsnorm_indexed_scale_shift(ctx: *mut c_void, stream: *mut c_void, y: DevPtr, x: DevPtr, w: DevPtr, scale: DevPtr, shift: DevPtr, idx: DevPtr, rows: i64, dim: i64, mod_row_stride: i64, info: *mut c_char, len: c_int) -> c_int;
    fn mxh3_sgl_indexed_gate_bf16(ctx: *mut c_void, stream: *mut c_void, out: DevPtr, x: DevPtr, gate: DevPtr, other: DevPtr, idx: DevPtr, rows: i64, hidden: i64, s_out: i64, s_x: i64, s_gate: i64, s_other: i64, info: *mut c_char, len: c_int) -> c_int;
    fn mxh3_sgl_indexed_scale_shift_bf16(ctx: *mut c_void, stream: *mut c_void, out: DevPtr, x: DevPtr, shift: DevPtr, scale: DevPtr, idx: DevPtr, rows: i64, hidden: i64, s_x: i64, s_shift: i64, s_scale: i64, info: *mut c_char, len: c_int) -> c_int;
    fn mxh3_sgl_pack_qkv(ctx: *mut c_void, stream: *mut c_void, out: DevPtr, q: DevPtr, k: DevPtr, v: DevPtr, rows: i64, heads: i64, head_size: i64, world: i64, sqr: i64, sqh: i64, skr: i64, skh: i64, svr: i64, svh: i64, info: *mut c_char, len: c_int) -> c_int;
    fn mxh3_sgl_qknorm_rope(ctx: *mut c_void, stream: *mut c_void, q: DevPtr, k: DevPtr, qw: DevPtr, kw: DevPtr, cos_sin: DevPtr, positions: DevPtr, tokens: i64, qo_heads: i64, kv_heads: i64, q_stride: i64, k_stride: i64, head_stride: i64, eps: f32, info: *mut c_char, len: c_int) -> c_int;
    fn mxh3_sgl_qknorm(ctx: *mut c_void, stream: *mut c_void, q: DevPtr, k: DevPtr, qw: DevPtr, kw: DevPtr, tokens: i64, qo_heads: i64, kv_heads: i64, q_stride: i64, k_stride: i64, eps: f32, info: *mut c_char, len: c_int) -> c_int;
    fn mxh3_sgl_usp_merge_heads(ctx: *mut c_void, stream: *mut c_void, out: DevPtr, x: DevPtr, world: i64, seq: i64, batch: i64, local_heads: i64, head_dim: i64, info: *mut c_char, len: c_int) -> c_int;
    fn mxh3_sgl_silu_and_mul_inplace(ctx: *mut c_void, stream: *mut c_void, x: DevPtr, tokens: i64, hidden: i64, info: *mut c_char, len: c_int) -> c_int;
    fn mxh3_sgl_linear(ctx: *mut c_void, stream: *mut c_void, out: DevPtr, x: DevPtr, w: DevPtr, m: i64, n: i64, k: i64, ldx: i64, info: *mut c_char, len: c_int) -> c_int;
    fn mxh3_sgl_sdpa_bf16(stream: *mut c_void, q: DevPtr, k: DevPtr, v: DevPtr, o: DevPtr, b: i64, h: i64, s: i64, d: i64, qkv_stride: *const i64, o_stride: *const i64, scale: f32, plan: *mut c_char, plan_len: c_int, info: *mut c_char, len: c_int) -> c_int;
    fn mxh3_sgl_sdpa_f16(stream: *mut c_void, q: DevPtr, k: DevPtr, v: DevPtr, o: DevPtr, b: i64, h: i64, s: i64, d: i64, qkv_stride: *const i64, o_stride: *const i64, scale: f32, plan: *mut c_char, plan_len: c_int, info: *mut c_char, len: c_int) -> c_int;
    fn mxh3_sgl_linear_bias_f32(ctx: *mut c_void, stream: *mut c_void, out: DevPtr, x: DevPtr, w: DevPtr, bias: DevPtr, m: i64, n: i64, k: i64, ldx: i64, info: *mut c_char, len: c_int) -> c_int;
    fn mxh3_sgl_linear_bias_cfg(ctx: *mut c_void, stream: *mut c_void, dtype: c_int, out: DevPtr, x: DevPtr, w: DevPtr, bias: DevPtr, m: i64, n: i64, k: i64, ldx: i64, cfg: *mut i64, info: *mut c_char, len: c_int) -> c_int;
    fn mxh3_sgl_sgemm_f32(ctx: *mut c_void, stream: *mut c_void, trans_a: c_int, trans_b: c_int, m: i64, n: i64, k: i64, alpha: f32, a: DevPtr, lda: i64, b: DevPtr, ldb: i64, beta: f32, c: DevPtr, ldc: i64, info: *mut c_char, len: c_int) -> c_int;
    fn mxh3_sgl_sgemm_strided_batched(ctx: *mut c_void, stream: *mut c_void, trans_a: c_int, trans_b: c_int, m: i64, n: i64, k: i64, a: DevPtr, lda: i64, stride_a: i64, b: DevPtr, ldb: i64, stride_b: i64, c: DevPtr, ldc: i64, stride_c: i64, batch: i64, info: *mut c_char, len: c_int) -> c_int;
    fn mxh3_sgl_linear_bias(ctx: *mut c_void, stream: *mut c_void, out: DevPtr, x: DevPtr, w: DevPtr, bias: DevPtr, m: i64, n: i64, k: i64, ldx: i64, info: *mut c_char, len: c_int) -> c_int;
    fn mxh3_aten_rms_norm_bf16(stream: *mut c_void, y: DevPtr, x: DevPtr, gamma: DevPtr, rows: i64, n: i64, eps: f32, info: *mut c_char, len: c_int) -> c_int;
    fn mxh3_aten_cast_bf16_f32(stream: *mut c_void, dst: DevPtr, src: DevPtr, n: i64, info: *mut c_char, len: c_int) -> c_int;
    fn mxh3_aten_cast_f32_bf16(stream: *mut c_void, dst: DevPtr, src: DevPtr, n: i64, info: *mut c_char, len: c_int) -> c_int;
    fn mxh3_aten_silu_f32(stream: *mut c_void, dst: DevPtr, src: DevPtr, n: i64, to_bf16: c_int, info: *mut c_char, len: c_int) -> c_int;
    fn mxh3_aten_time_freqs(stream: *mut c_void, freqs: DevPtr, half: c_int, neg_log_base: f32, inv_half: f32, info: *mut c_char, len: c_int) -> c_int;
    fn mxh3_aten_time_sincos(stream: *mut c_void, out: DevPtr, t: DevPtr, freqs: DevPtr, m: c_int, half: c_int, info: *mut c_char, len: c_int) -> c_int;
    fn mxh3_aten_add_bf16(stream: *mut c_void, out: DevPtr, a: DevPtr, b: DevPtr, n: i64, info: *mut c_char, len: c_int) -> c_int;
    fn mxh3_mx_open(device: c_int, images: *const *const c_void, n: c_int, lt_ws: i64, out: *mut *mut c_void, info: *mut c_char, len: c_int) -> c_int;
    fn mxh3_mx_close(ctx: *mut c_void) -> ();
    fn mxh3_mx_quant(ctx: *mut c_void, stream: *mut c_void, x: DevPtr, q: DevPtr, s: DevPtr, rows: i64, k: i64, stride_x: i64, info: *mut c_char, len: c_int) -> c_int;
    fn mxh3_mx_scale_shift(ctx: *mut c_void, stream: *mut c_void, x: DevPtr, q: DevPtr, s: DevPtr, shift: DevPtr, scale: DevPtr, idx: DevPtr, rows: i64, hidden: i64, s_x: i64, s_shift: i64, s_scale: i64, s_idx: i64, keep_bf16: c_int, info: *mut c_char, len: c_int) -> c_int;
    fn mxh3_mx_silu_mul(ctx: *mut c_void, stream: *mut c_void, x: DevPtr, q: DevPtr, s: DevPtr, rows: i64, n: i64, stride_row: i64, info: *mut c_char, len: c_int) -> c_int;
    fn mxh3_mx_gemm(ctx: *mut c_void, stream: *mut c_void, out: DevPtr, x: DevPtr, x_scale: DevPtr, w: DevPtr, w_scale: DevPtr, bias: DevPtr, m: i64, n: i64, k: i64, cfg: *mut i64, info: *mut c_char, len: c_int) -> c_int;
    fn mxh3_fa8_open(device: c_int, images: *const *const c_void, n: c_int, out: *mut *mut c_void, info: *mut c_char, len: c_int) -> c_int;
    fn mxh3_fa8_close(ctx: *mut c_void) -> ();
    fn mxh3_fa8_quant(ctx: *mut c_void, stream: *mut c_void, x: DevPtr, y: DevPtr, scale: DevPtr, n: i64, info: *mut c_char, len: c_int) -> c_int;
    fn mxh3_fa8_gather(stream: *mut c_void, src: DevPtr, src_pitch: i64, dst: DevPtr, width: i64, rows: i64, info: *mut c_char, len: c_int) -> c_int;
    fn mxh3_sgl_sdpa_fp8(stream: *mut c_void, q: DevPtr, k: DevPtr, v: DevPtr, o: DevPtr, b: i64, h: i64, s: i64, d: i64, qkv_stride: *const i64, o_stride: *const i64, scale: f32, scales: *const DevPtr, plan: *mut c_char, plan_len: c_int, info: *mut c_char, len: c_int) -> c_int;
    fn mxh3_aten_rope_table(stream: *mut c_void, out: DevPtr, pos: DevPtr, inv_freq: DevPtr, rows: c_int, nf: c_int, info: *mut c_char, len: c_int) -> c_int;
    fn mxh3_aten_euler_f32(stream: *mut c_void, state: DevPtr, v: DevPtr, n: i64, sigma_t: f32, one_minus_ratio: f32, ratio: f32, update: c_int, info: *mut c_char, len: c_int) -> c_int;
    fn mxh3_aten_copy_rows(stream: *mut c_void, elem_bytes: c_int, dst: DevPtr, dst_stride: i64, dst_idx: DevPtr, src: DevPtr, src_stride: i64, src_idx: DevPtr, rows: i64, width: i64, info: *mut c_char, len: c_int) -> c_int;
    fn mxh3_aten_zero(stream: *mut c_void, dst: DevPtr, bytes: i64, info: *mut c_char, len: c_int) -> c_int;
    fn mxh3_cudnn_conv(stream: *mut c_void, op: c_int, dtype: c_int, nd: c_int, xdim: *const i64, xstride: *const i64, wdim: *const i64, wstride: *const i64, ydim: *const i64, ystride: *const i64, pad: *const i64, conv_stride: *const i64, dilation: *const i64, alignment: i64, engine: i64, knobs: *const c_char, x: DevPtr, w: DevPtr, y: DevPtr, workspace: DevPtr, ws_bytes: i64, ws_needed: *mut i64, plan: *mut c_char, plan_len: c_int, info: *mut c_char, len: c_int) -> c_int;
    fn mxh3_nnc_snakebeta(image: *const c_void, stream: *mut c_void, x: DevPtr, alpha: DevPtr, beta: DevPtr, out: DevPtr, batch: i64, channels: i64, len_: i64, x_stride: i64, info: *mut c_char, len: c_int) -> c_int;
    fn mxh3_dec_weight_norm_f32(stream: *mut c_void, w: DevPtr, v: DevPtr, g: DevPtr, rows: i64, row_size: i64, info: *mut c_char, len: c_int) -> c_int;
    fn mxh3_dec_replication_pad1d_f32(stream: *mut c_void, out: DevPtr, input: DevPtr, planes: i64, in_len: i64, in_stride: i64, pad_l: c_int, pad_r: c_int, info: *mut c_char, len: c_int) -> c_int;
    fn mxh3_dec_depthwise_conv1d_f32(stream: *mut c_void, out: DevPtr, input: DevPtr, w: DevPtr, batch: i64, channels: i64, in_w: i64, k: i64, stride: i64, info: *mut c_char, len: c_int) -> c_int;
    fn mxh3_dec_add_channel_f32(stream: *mut c_void, y: DevPtr, x: DevPtr, b: DevPtr, total: i64, channels: i64, len_: i64, info: *mut c_char, len: c_int) -> c_int;
    fn mxh3_dec_add_channel_f16(stream: *mut c_void, y: DevPtr, x: DevPtr, b: DevPtr, total: i64, channels: i64, len_: i64, info: *mut c_char, len: c_int) -> c_int;
    fn mxh3_dec_mul_scalar_f32(stream: *mut c_void, y: DevPtr, x: DevPtr, n: i64, s: f32, info: *mut c_char, len: c_int) -> c_int;
    fn mxh3_dec_add_f32(stream: *mut c_void, y: DevPtr, a: DevPtr, b: DevPtr, n: i64, info: *mut c_char, len: c_int) -> c_int;
    fn mxh3_dec_clamp_f32(stream: *mut c_void, x: DevPtr, n: i64, lo: f32, hi: f32, info: *mut c_char, len: c_int) -> c_int;
    fn mxh3_dec_exp_f32(stream: *mut c_void, y: DevPtr, x: DevPtr, n: i64, info: *mut c_char, len: c_int) -> c_int;
    fn mxh3_dec_cast_f32_f16(stream: *mut c_void, y: DevPtr, x: DevPtr, n: i64, info: *mut c_char, len: c_int) -> c_int;
    fn mxh3_dec_cast_f16_f32(stream: *mut c_void, y: DevPtr, x: DevPtr, n: i64, info: *mut c_char, len: c_int) -> c_int;
    fn mxh3_vae_open(device: c_int, images: *const *const c_void, symbols: *const *const c_char, n: c_int, out: *mut *mut c_void, info: *mut c_char, len: c_int) -> c_int;
    fn mxh3_vae_close(ctx: *mut c_void) -> ();
    fn mxh3_vae_rmsnorm(ctx: *mut c_void, stream: *mut c_void, out: DevPtr, x: DevPtr, w: DevPtr, rows: i64, eps: f32, info: *mut c_char, len: c_int) -> c_int;
    fn mxh3_vae_scale_add_rmsnorm(ctx: *mut c_void, stream: *mut c_void, res_in: DevPtr, update: DevPtr, res_out: DevPtr, out: DevPtr, scale: DevPtr, w: DevPtr, rows: i64, eps: f32, info: *mut c_char, len: c_int) -> c_int;
    fn mxh3_vae_scaled_residual_add(ctx: *mut c_void, stream: *mut c_void, out: DevPtr, residual: DevPtr, x: DevPtr, scale: DevPtr, numel: i64, info: *mut c_char, len: c_int) -> c_int;
    fn mxh3_vae_qknorm_rope(ctx: *mut c_void, stream: *mut c_void, q: DevPtr, k: DevPtr, qw: DevPtr, kw: DevPtr, cos_sin: DevPtr, positions: DevPtr, tokens: i64, qo_heads: i64, kv_heads: i64, q_stride: i64, k_stride: i64, head_stride: i64, eps: f32, info: *mut c_char, len: c_int) -> c_int;
    fn mxh3_vae_silu_and_mul(ctx: *mut c_void, stream: *mut c_void, out: DevPtr, x: DevPtr, tokens: i64, hidden: i64, info: *mut c_char, len: c_int) -> c_int;
    fn mxh3_dec_cos_sin_f16(stream: *mut c_void, out: DevPtr, angles: DevPtr, rows: i64, half: i64, info: *mut c_char, len: c_int) -> c_int;
    fn mxh3_dec_permute_copy_f32(stream: *mut c_void, dst: DevPtr, src: DevPtr, ndim: c_int, sizes: *const i64, strides: *const i64, info: *mut c_char, len: c_int) -> c_int;
    fn mxh3_dec_mul_channel_f32(stream: *mut c_void, y: DevPtr, x: DevPtr, k: DevPtr, total: i64, channels: i64, len: i64, info: *mut c_char, len_info: c_int) -> c_int;
    fn mxh3_dec_frames_u8(stream: *mut c_void, out: DevPtr, x: DevPtr, t: i64, h: i64, w: i64, cs: i64, ts: i64, hs: i64, info: *mut c_char, len: c_int) -> c_int;
    fn mxh3_dec_tile_assemble_f32(stream: *mut c_void, out: DevPtr, tiles: DevPtr, rows: c_int, cols: c_int, tile_h: c_int, tile_w: c_int, y0: *const c_int, x0: *const c_int, yov: *const c_int, xov: *const c_int, slot: *const i64, planes: i64, info: *mut c_char, len: c_int) -> c_int;
    fn mxh3_vae_temporal_blend_write(ctx: *mut c_void, stream: *mut c_void, part: DevPtr, part_sizes: *const i64, part_strides: *const i64, overlap: DevPtr, overlap_sizes: *const i64, overlap_strides: *const i64, out: DevPtr, out_sizes: *const i64, out_strides: *const i64, start: i64, count: i64, extent: i64, info: *mut c_char, len: c_int) -> c_int;
    fn mxh3_vae_denorm_clamp(ctx: *mut c_void, stream: *mut c_void, value: DevPtr, sizes: *const i64, strides: *const i64, out: DevPtr, mean: *const f64, std_dev: *const f64, info: *mut c_char, len: c_int) -> c_int;
    fn mxh3_dec_layer_norm_f32(stream: *mut c_void, y: DevPtr, x: DevPtr, gamma: DevPtr, beta: DevPtr, rows: i64, n: i64, eps: f32, info: *mut c_char, len: c_int) -> c_int;
    fn mxh3_rt_set_device(device: c_int, info: *mut c_char, len: c_int) -> c_int;
    fn mxh3_rt_host_alloc(out: *mut *mut c_void, bytes: i64, info: *mut c_char, len: c_int) -> c_int;
    fn mxh3_rt_host_free(p: *mut c_void) -> ();
    fn mxh3_rt_host_register(p: *mut c_void, bytes: i64, info: *mut c_char, len: c_int) -> c_int;
    fn mxh3_rt_host_unregister(p: *mut c_void) -> ();
    fn mxh3_rt_stream_create(out: *mut *mut c_void, info: *mut c_char, len: c_int) -> c_int;
    fn mxh3_rt_stream_destroy(s: *mut c_void) -> ();
    fn mxh3_rt_event_record(stream: *mut c_void, out: *mut *mut c_void, info: *mut c_char, len: c_int) -> c_int;
    fn mxh3_rt_event_destroy(e: *mut c_void) -> ();
    fn mxh3_rt_event_create(out: *mut *mut c_void, info: *mut c_char, len: c_int) -> c_int;
    fn mxh3_rt_event_record_on(e: *mut c_void, stream: *mut c_void, info: *mut c_char, len: c_int) -> c_int;
    fn mxh3_rt_event_create_timed(out: *mut *mut c_void, info: *mut c_char, len: c_int) -> c_int;
    fn mxh3_rt_event_elapsed(start: *mut c_void, end: *mut c_void, ms: *mut f32, info: *mut c_char, len: c_int) -> c_int;
    fn mxh3_rt_event_query(e: *mut c_void) -> c_int;
    fn mxh3_rt_event_sync(e: *mut c_void, info: *mut c_char, len: c_int) -> c_int;
    fn mxh3_rt_stream_wait_event(stream: *mut c_void, event: *mut c_void, info: *mut c_char, len: c_int) -> c_int;
    fn mxh3_rt_copy_d2h_async(stream: *mut c_void, dst: *mut c_void, src: *const c_void, bytes: i64, info: *mut c_char, len: c_int) -> c_int;
    fn mxh3_rt_stream_sync(stream: *mut c_void, info: *mut c_char, len: c_int) -> c_int;
    fn mxh3_aten_mean_lastdim_config(rows: i64, n: i64, bw: *mut c_int, bh: *mut c_int) -> c_int;
    fn mxh3_aten_rmsnorm_native_bf16(stream: *mut c_void, y: DevPtr, x: DevPtr, w: DevPtr, rows: i64, n: i64, eps: f32, info: *mut c_char, len: c_int) -> c_int;
    fn mxh3_aten_mrope_table(stream: *mut c_void, out: DevPtr, rows: c_int, base: f32, info: *mut c_char, len: c_int) -> c_int;
    fn mxh3_aten_mrope_neox_bf16(stream: *mut c_void, x: DevPtr, table: DevPtr, tokens: c_int, heads: c_int, stride: i64, info: *mut c_char, len: c_int) -> c_int;
    fn mxh3_aten_silu_mul_bf16(stream: *mut c_void, out: DevPtr, gate: DevPtr, up: DevPtr, rows: i64, width: i64, s_out: i64, s_gate: i64, s_up: i64, info: *mut c_char, len: c_int) -> c_int;
    fn mxh3_aten_embedding_bf16(stream: *mut c_void, out: DevPtr, table: DevPtr, ids: DevPtr, rows: i64, width: i64, info: *mut c_char, len: c_int) -> c_int;
    fn mxh3_fa4_open(image: *const c_void, bytes: i64, label: *const c_char, out: *mut *mut c_void, info: *mut c_char, len: c_int) -> c_int;
    fn mxh3_fa4_close(handle: *mut c_void) -> ();
    fn mxh3_fa4_fwd(handle: *mut c_void, device: c_int, stream: *mut c_void, q: DevPtr, k: DevPtr, v: DevPtr, o: DevPtr, batch: i64, seq: i64, hq: i64, hkv: i64, d: i64, scale: f64, info: *mut c_char, len: c_int) -> c_int;
    fn mxh3_fa4_fwd_strided(handle: *mut c_void, device: c_int, stream: *mut c_void, q: DevPtr, k: DevPtr, v: DevPtr, o: DevPtr, batch: i64, seq: i64, h: i64, d: i64, qkv_st: *const i64, o_st: *const i64, scale: f64, info: *mut c_char, len: c_int) -> c_int;
    fn mxh3_aten_layer_norm_bf16(stream: *mut c_void, y: DevPtr, x: DevPtr, gamma: DevPtr, beta: DevPtr, rows: i64, n: i64, eps: f32, info: *mut c_char, len: c_int) -> c_int;
    fn mxh3_aten_gelu_tanh_bf16(stream: *mut c_void, out: DevPtr, x: DevPtr, n: i64, info: *mut c_char, len: c_int) -> c_int;
    fn mxh3_aten_gelu_erf_bf16(stream: *mut c_void, out: DevPtr, x: DevPtr, n: i64, info: *mut c_char, len: c_int) -> c_int;
    fn mxh3_aten_vision_rotary_bf16(stream: *mut c_void, out: DevPtr, x: DevPtr, x_row_stride: i64, cos: DevPtr, sin: DevPtr, tokens: i64, heads: c_int, d: c_int, info: *mut c_char, len: c_int) -> c_int;
    fn mxh3_aten_vision_rope_table(stream: *mut c_void, out: DevPtr, rows: c_int, dim: c_int, base: f32, info: *mut c_char, len: c_int) -> c_int;
    fn mxh3_sgl_sdpa_bf16_v(stream: *mut c_void, q: DevPtr, k: DevPtr, v: DevPtr, o: DevPtr, b: i64, h: i64, s: i64, d: i64, qk_stride: *const i64, v_stride: *const i64, o_stride: *const i64, scale: f32, plan: *mut c_char, plan_len: c_int, info: *mut c_char, len: c_int) -> c_int;
    fn mxh3_sgl_sdpa_bf16_vw(stream: *mut c_void, q: DevPtr, k: DevPtr, v: DevPtr, o: DevPtr, b: i64, h: i64, s: i64, d: i64, qk_stride: *const i64, v_stride: *const i64, o_stride: *const i64, scale: f32, ws: DevPtr, ws_bytes: i64, plan: *mut c_char, plan_len: c_int, info: *mut c_char, len: c_int) -> c_int;
    fn mxh3_sgl_sdpa_bf16_v_plan(b: i64, h: i64, s: i64, d: i64, qk_stride: *const i64, v_stride: *const i64, o_stride: *const i64, workspace: *mut i64, plan: *mut c_char, plan_len: c_int, info: *mut c_char, len: c_int) -> c_int;
    fn mxh3_sgl_sdpa_own_ws(count: *mut i64, bytes: *mut i64) -> c_int;
    fn mxh3_aten_group_norm_f32(stream: *mut c_void, y: DevPtr, x: DevPtr, gamma: DevPtr, beta: DevPtr, n: i64, c: i64, hxw: i64, groups: i64, eps: f32, scratch: DevPtr, info: *mut c_char, len: c_int) -> c_int;
    fn mxh3_triton_bmm_outer_f32(image: *const c_void, stream: *mut c_void, a: DevPtr, b: DevPtr, out: DevPtr, batch: i64, m: i64, n: i64, stride_ab: i64, stride_bb: i64, stride_ob: i64, stride_om: i64, info: *mut c_char, len: c_int) -> c_int;
    fn mxh3_aenc_im2col_f32(stream: *mut c_void, col: DevPtr, im: DevPtr, channels: i64, width: i64, width_col: i64, kw: i64, pad_w: i64, stride_w: i64, dil_w: i64, info: *mut c_char, len: c_int) -> c_int;
    fn mxh3_aenc_bias_fill_f32(stream: *mut c_void, out: DevPtr, bias: DevPtr, batch: i64, channels: i64, len_: i64, info: *mut c_char, len: c_int) -> c_int;
    fn mxh3_aenc_add_scalar_f32(stream: *mut c_void, y: DevPtr, x: DevPtr, n: i64, other: f32, info: *mut c_char, len: c_int) -> c_int;
    fn mxh3_aenc_reciprocal_f32(stream: *mut c_void, y: DevPtr, x: DevPtr, n: i64, info: *mut c_char, len: c_int) -> c_int;
    fn mxh3_aenc_sin_f32(stream: *mut c_void, y: DevPtr, x: DevPtr, n: i64, info: *mut c_char, len: c_int) -> c_int;
    fn mxh3_aenc_square_f32(stream: *mut c_void, y: DevPtr, x: DevPtr, n: i64, info: *mut c_char, len: c_int) -> c_int;
    fn mxh3_aenc_mul_f32(stream: *mut c_void, y: DevPtr, a: DevPtr, b: DevPtr, n: i64, info: *mut c_char, len: c_int) -> c_int;
    fn mxh3_aenc_gelu_tanh_f32(stream: *mut c_void, y: DevPtr, x: DevPtr, n: i64, info: *mut c_char, len: c_int) -> c_int;
    fn mxh3_aenc_add_mask_f32(stream: *mut c_void, attn: DevPtr, mask: DevPtr, batch: i64, rows: i64, cols: i64, info: *mut c_char, len: c_int) -> c_int;
    fn mxh3_aenc_safe_softmax_f32(stream: *mut c_void, out: DevPtr, inp: DevPtr, rows: i64, cols: i64, info: *mut c_char, len: c_int) -> c_int;
    fn mxh3_aenc_mean_heads_f32(stream: *mut c_void, out: DevPtr, inp: DevPtr, batch: i64, seq: i64, heads: i64, dim: i64, s_b: i64, s_n: i64, s_h: i64, info: *mut c_char, len: c_int) -> c_int;
    fn mxh3_aenc_adaptive_avg_pool1d_f32(stream: *mut c_void, out: DevPtr, inp: DevPtr, planes: i64, isize: i64, osize: i64, info: *mut c_char, len: c_int) -> c_int;
    fn mxh3_aten_reflection_pad3d_f32(stream: *mut c_void, y: DevPtr, x: DevPtr, n: i64, c: i64, d: i64, h: i64, w: i64, pads: *const i64, info: *mut c_char, len: c_int) -> c_int;
    fn mxh3_loops_copy_f32(stream: *mut c_void, dst: DevPtr, src: DevPtr, ndim: c_int, sizes: *const i64, strides: *const i64, info: *mut c_char, len: c_int) -> c_int;
    fn mxh3_loops_add_f32(stream: *mut c_void, y: DevPtr, a: DevPtr, b: DevPtr, alpha: f32, ndim: c_int, sizes: *const i64, strides: *const i64, info: *mut c_char, len: c_int) -> c_int;
    fn mxh3_loops_silu_f32(stream: *mut c_void, y: DevPtr, x: DevPtr, ndim: c_int, sizes: *const i64, strides: *const i64, info: *mut c_char, len: c_int) -> c_int;
}

/// R3 G8b C-2: ATen's elementwise launch templates for the video-VAE encoder's glue (cuda/h3-aten-loops.cu,
/// reports/mxh3/r3/g8b/C2-GATE.md). The host half of the TensorIterator is here: [`iter_layout`] reorders and
/// coalesces the operands' dims as TensorIterator does (vendor/pytorch-5c4886908584/aten/src/ATen/TensorIterator.cpp:
/// compute_strides :1246-1267 broadcast strides, reorder_dimensions :231-306, coalesce_dimensions :607-655), the glue
/// takes the result. Every wrapper rechecks the launch geometry (crate::launch::loops) before the call.
pub mod loops {
    use super::{backend, call, DevPtr};
    use std::ffi::c_int;

    /// TensorIterator.cpp's MAX_DIMS for CUDA (OffsetCalculator.cuh:17).
    pub const MAX_DIMS: usize = 25;
    pub const F32: i64 = 4;

    /// The iterator after reorder + coalesce: sizes (dim 0 fastest) and, per operand (output first), byte strides.
    #[derive(Clone, Debug, PartialEq, Eq)]
    pub struct Layout {
        pub sizes: Vec<i64>,
        pub strides: Vec<Vec<i64>>,
    }

    impl Layout {
        pub fn numel(&self) -> i64 {
            self.sizes.iter().product()
        }
        /// TensorIterator.cpp:775-783 (has_contiguous_first_dim: every operand's stride == its element size).
        pub fn is_contiguous(&self, elem: i64) -> bool {
            self.numel() == 1 || (self.sizes.len() == 1 && self.strides.iter().all(|s| s[0] == elem))
        }
        /// TensorIterator.cpp:1269-1283.
        pub fn can_use_32bit_indexing(&self) -> bool {
            let max = i32::MAX as i64;
            self.numel() <= max && self.strides.iter().all(|st| {
                1 + self.sizes.iter().zip(st).map(|(&n, &s)| (n - 1) * s).sum::<i64>() <= max
            })
        }
        fn flat(&self) -> Vec<i64> {
            self.strides.iter().flatten().copied().collect()
        }
    }

    /// TensorIterator's layout for operands of logical `shape` (outermost first, as torch writes it); `strides[a]`
    /// is operand a's element strides over its own shape `shapes[a]` (output first; an input of size 1 where
    /// `shape` is larger broadcasts: byte stride 0, compute_strides). `elem` = element size in bytes.
    pub fn iter_layout(shape: &[i64], shapes: &[&[i64]], strides: &[&[i64]], elem: i64) -> Result<Layout, String> {
        let nd = shape.len();
        if nd == 0 || nd > MAX_DIMS || shapes.len() != strides.len() || shapes.is_empty() {
            return Err(format!("iter_layout: {nd} dims / {} shapes / {} strides", shapes.len(), strides.len()));
        }
        // compute_strides: right-aligned broadcast; a size-1 operand dim under a larger shape gets stride 0
        let mut sb: Vec<Vec<i64>> = Vec::new();
        for (sh, st) in shapes.iter().zip(strides) {
            if sh.len() != st.len() || sh.len() > nd {
                return Err("iter_layout: operand rank".into());
            }
            let off = nd - sh.len();
            let mut v = vec![0i64; nd];
            for i in 0..sh.len() {
                if sh[i] == shape[off + i] {
                    v[off + i] = st[i] * elem;
                } else if sh[i] == 1 {
                    v[off + i] = 0;
                } else {
                    return Err(format!("iter_layout: operand shape {sh:?} does not broadcast to {shape:?}"));
                }
            }
            sb.push(v);
        }
        // reorder_dimensions: perm starts as n-1, ..., 0 (fastest first for C order), insertion sort by should_swap
        let mut perm: Vec<usize> = (0..nd).rev().collect();
        if nd > 1 {
            let should_swap = |d0: usize, d1: usize| -> i32 {
                for st in &sb {
                    let (s0, s1) = (st[d0], st[d1]);
                    if s0 == 0 || s1 == 0 {
                        continue;
                    } else if s0 < s1 {
                        return -1;
                    } else if s0 > s1 {
                        return 1;
                    } else if shape[d0] > shape[d1] {
                        return 1;
                    }
                }
                0
            };
            for i in 1..nd {
                let mut d1 = i;
                let mut d0 = i as isize - 1;
                while d0 >= 0 {
                    let c = should_swap(perm[d0 as usize], perm[d1]);
                    if c > 0 {
                        perm.swap(d0 as usize, d1);
                        d1 = d0 as usize;
                    } else if c < 0 {
                        break;
                    }
                    d0 -= 1;
                }
            }
        }
        let mut sizes: Vec<i64> = perm.iter().map(|&d| shape[d]).collect();
        let mut st: Vec<Vec<i64>> = sb.iter().map(|v| perm.iter().map(|&d| v[d]).collect()).collect();
        // coalesce_dimensions
        if nd > 1 {
            let mut prev = 0usize;
            for dim in 1..nd {
                let can = sizes[prev] == 1 || sizes[dim] == 1
                    || st.iter().all(|s| sizes[prev] * s[prev] == s[dim]);
                if can {
                    if sizes[prev] == 1 {
                        for s in st.iter_mut() {
                            s[prev] = s[dim];
                        }
                    }
                    sizes[prev] *= sizes[dim];
                } else {
                    prev += 1;
                    if prev != dim {
                        for s in st.iter_mut() {
                            s[prev] = s[dim];
                        }
                        sizes[prev] = sizes[dim];
                    }
                }
            }
            sizes.truncate(prev + 1);
            for s in st.iter_mut() {
                s.truncate(prev + 1);
            }
        }
        Ok(Layout { sizes, strides: st })
    }

    /// Contiguous element strides of `shape` (torch's default strides, size-1 dims included).
    pub fn contiguous(shape: &[i64]) -> Vec<i64> {
        let mut v = vec![1i64; shape.len()];
        for i in (0..shape.len().saturating_sub(1)).rev() {
            v[i] = v[i + 1] * shape[i + 1];
        }
        v
    }

    fn launch_check(what: &str, l: &Layout) -> Result<(), String> {
        if !l.can_use_32bit_indexing() {
            return Err(format!("{what}: the iterator needs 64-bit indexing (not reproduced)"));
        }
        Ok(())
    }

    /// `dst.copy_(src)` (Copy.cu): contiguous -> cudaMemcpyAsync, else the legacy unrolled kernel.
    pub fn copy_f32(s: DevPtr, dst: DevPtr, src: DevPtr, l: &Layout) -> Result<(), String> {
        if l.strides.len() != 2 {
            return Err("loops copy: two operands".into());
        }
        if !l.is_contiguous(F32) {
            launch_check("loops copy", l)?;
            crate::launch::loops::legacy("loops copy", "copy", l.numel())?;
        }
        let f = l.flat();
        call("loops copy", |i, n| unsafe {
            backend::mxh3_loops_copy_f32(s, dst, src, l.sizes.len() as c_int, l.sizes.as_ptr(), f.as_ptr(), i, n)
        })
    }

    /// `y = a + alpha * b` (ufunc add, CUDAFunctor_add): contiguous -> vectorized, else legacy.
    pub fn add_f32(s: DevPtr, y: DevPtr, a: DevPtr, b: DevPtr, alpha: f32, l: &Layout) -> Result<(), String> {
        if l.strides.len() != 3 {
            return Err("loops add: three operands".into());
        }
        launch_check("loops add", l)?;
        if l.is_contiguous(F32) {
            crate::launch::loops::vectorized("loops add", "add", l.numel(), &[y, a, b])?;
        } else {
            crate::launch::loops::legacy("loops add", "add", l.numel())?;
        }
        let f = l.flat();
        call("loops add", |i, n| unsafe {
            backend::mxh3_loops_add_f32(s, y, a, b, alpha, l.sizes.len() as c_int, l.sizes.as_ptr(), f.as_ptr(), i, n)
        })
    }

    /// `y = silu(x)` (ActivationSiluKernel.cu): contiguous -> vectorized, else legacy.
    pub fn silu_f32(s: DevPtr, y: DevPtr, x: DevPtr, l: &Layout) -> Result<(), String> {
        if l.strides.len() != 2 {
            return Err("loops silu: two operands".into());
        }
        launch_check("loops silu", l)?;
        if l.is_contiguous(F32) {
            crate::launch::loops::vectorized("loops silu", "silu", l.numel(), &[y, x])?;
        } else {
            crate::launch::loops::legacy("loops silu", "silu", l.numel())?;
        }
        let f = l.flat();
        call("loops silu", |i, n| unsafe {
            backend::mxh3_loops_silu_f32(s, y, x, l.sizes.len() as c_int, l.sizes.as_ptr(), f.as_ptr(), i, n)
        })
    }

    /// The contiguous n-element layout of `ops` operands (silu / residual add over whole buffers).
    pub fn flat(n: i64, ops: usize) -> Layout {
        Layout { sizes: vec![n], strides: vec![vec![F32]; ops] }
    }

    #[cfg(test)]
    mod tests {
        use super::*;

        fn lay(shape: &[i64], ops: &[(&[i64], &[i64])]) -> Layout {
            let shapes: Vec<&[i64]> = ops.iter().map(|o| o.0).collect();
            let strides: Vec<&[i64]> = ops.iter().map(|o| o.1).collect();
            iter_layout(shape, &shapes, &strides, F32).unwrap()
        }

        #[test]
        fn merge_time_to_batch_copy() {
            // x [1, C, T, H, W] contiguous; x.permute(0, 2, 1, 3, 4).contiguous(): out [1, T, C, H, W]
            let (c, t, h, w) = (128i64, 17, 32, 32);
            let xs = contiguous(&[1, c, t, h, w]);
            let in_st = [xs[0], xs[2], xs[1], xs[3], xs[4]];
            let out = [1, t, c, h, w];
            let l = lay(&out, &[(&out, &contiguous(&out)), (&out, &in_st)]);
            assert_eq!(l.sizes, vec![h * w, c, t]);
            assert_eq!(l.strides, vec![vec![4, 4 * h * w, 4 * c * h * w], vec![4, 4 * t * h * w, 4 * h * w]]);
            assert!(!l.is_contiguous(F32));
            // split back: view [1, T, C, H, W].permute(0, 2, 1, 3, 4).contiguous(): out [1, C, T, H, W]
            let ys = contiguous(&[1, t, c, h, w]);
            let in2 = [ys[0], ys[2], ys[1], ys[3], ys[4]];
            let out2 = [1, c, t, h, w];
            let l2 = lay(&out2, &[(&out2, &contiguous(&out2)), (&out2, &in2)]);
            assert_eq!(l2.sizes, vec![h * w, t, c]);
            assert_eq!(l2.strides, vec![vec![4, 4 * h * w, 4 * t * h * w], vec![4, 4 * c * h * w, 4 * h * w]]);
        }

        #[test]
        fn one_pixel_planes_and_one_frame() {
            // H = W = 1: the plane dims coalesce away (size 1)
            let (c, t) = (1024i64, 5);
            let xs = contiguous(&[1, c, t, 1, 1]);
            let out = [1, t, c, 1, 1];
            let l = lay(&out, &[(&out, &contiguous(&out)), (&out, &[xs[0], xs[2], xs[1], xs[3], xs[4]])]);
            assert_eq!(l.sizes, vec![c, t]);
            assert_eq!(l.strides, vec![vec![4, 4 * c], vec![4 * t, 4]]);
            // T = 1: permute of a size-1 dim is contiguous
            let xs = contiguous(&[1, c, 1, 8, 8]);
            let out = [1, 1, c, 8, 8];
            let l = lay(&out, &[(&out, &contiguous(&out)), (&out, &[xs[0], xs[2], xs[1], xs[3], xs[4]])]);
            assert_eq!(l, flat(c * 64, 2));
            assert!(l.is_contiguous(F32));
        }

        #[test]
        fn causal_zero_frames_copy() {
            // constant_pad_nd(pad [1, C, T, Hp, Wp], (0,0,0,0,2,0)): out[:, :, 2:].copy_(pad)
            let (c, t, hp, wp) = (256i64, 9, 66, 66);
            let full = contiguous(&[1, c, t + 2, hp, wp]);
            let shape = [1, c, t, hp, wp];
            let l = lay(&shape, &[(&shape, &full), (&shape, &contiguous(&shape))]);
            let p = hp * wp;
            assert_eq!(l.sizes, vec![t * p, c]);
            assert_eq!(l.strides, vec![vec![4, 4 * (t + 2) * p], vec![4, 4 * t * p]]);
        }

        #[test]
        fn conv_bias_add() {
            // output.add_(bias.reshape(1, C, 1, 1, 1)): operands (out, out, bias)
            let (c, t, h, w) = (512i64, 5, 16, 16);
            let shape = [1, c, t, h, w];
            let cs = contiguous(&shape);
            let bshape = [1, c, 1, 1, 1];
            let l = lay(&shape, &[(&shape, &cs), (&shape, &cs), (&bshape, &contiguous(&bshape))]);
            assert_eq!(l.sizes, vec![t * h * w, c]);
            assert_eq!(l.strides, vec![vec![4, 4 * t * h * w], vec![4, 4 * t * h * w], vec![0, 4]]);
            // one output pixel per channel (1 x 1 x 1 planes): bias is no longer broadcast, all contiguous
            let shape = [1, c, 1, 1, 1];
            let l = lay(&shape, &[(&shape, &contiguous(&shape)), (&shape, &contiguous(&shape)),
                                  (&bshape, &contiguous(&bshape))]);
            assert_eq!(l, flat(c, 3));
        }

        #[test]
        fn contiguous_and_32bit() {
            let shape = [1, 128, 17, 256, 256];
            let cs = contiguous(&shape);
            let l = lay(&shape, &[(&shape, &cs), (&shape, &cs)]);
            assert_eq!(l, flat(128 * 17 * 256 * 256, 2));
            assert!(l.can_use_32bit_indexing());
            let big = Layout { sizes: vec![(1 << 29) + 1], strides: vec![vec![4], vec![4]] };
            assert!(!big.can_use_32bit_indexing());
            assert!(iter_layout(&[2, 3], &[&[2, 4]], &[&[4, 1]], 4).is_err());
        }
    }
}

/// R1 S4c: SGLang 0.5.23's FA4 (CuTe DSL) forward for the Qwen3-VL text encoder's causal GQA attention
/// (q [1, L, 8, 128], k/v [1, L, 1, 128] per TP8 rank), as the exported tvm-ffi objects SGLang's
/// JITPersistentCache writes (vendor/sglang-0.5.23/cute; regenerated on the CPU host byte for byte,
/// PROVENANCE.md). build.rs links each object into a shared object that is embedded here and loaded from
/// a memfd by `cuda/h3-sgl-fa4-glue.cpp`, which calls the exported `__tvm_ffi_func` the way tvm-ffi does.
pub mod fa4 {
    use super::{backend, call, DevPtr};
    use std::ffi::{c_char, c_void, CString};

    #[cfg(all(feature = "sgl-kernels", not(ig_no_cuda)))]
    const Q_STAGE1: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/libfa4_fwd_907ca6ac97dc.so"));
    #[cfg(all(feature = "sgl-kernels", not(ig_no_cuda)))]
    const Q_STAGE2: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/libfa4_fwd_c64cf2ab0279.so"));
    #[cfg(not(all(feature = "sgl-kernels", not(ig_no_cuda))))]
    const Q_STAGE1: &[u8] = &[];
    #[cfg(not(all(feature = "sgl-kernels", not(ig_no_cuda))))]
    const Q_STAGE2: &[u8] = &[];
    // R3-1: the non-causal objects of the DiT attention fallback (PROVENANCE.md, R3-1 section).
    #[cfg(all(feature = "sgl-kernels", not(ig_no_cuda)))]
    const NC_SHORT: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/libfa4_fwd_1d3edaa2a071.so"));
    #[cfg(all(feature = "sgl-kernels", not(ig_no_cuda)))]
    const NC_2CTA: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/libfa4_fwd_0432cb64c8ef.so"));
    #[cfg(not(all(feature = "sgl-kernels", not(ig_no_cuda))))]
    const NC_SHORT: &[u8] = &[];
    #[cfg(not(all(feature = "sgl-kernels", not(ig_no_cuda))))]
    const NC_2CTA: &[u8] = &[];

    /// The longest sequence whose object choice was regenerated and checked: cute/AOT-REPORT.json to 512 (R1
    /// S4c), cute/AOT-REPORT-4096.json to 4096 (R3 G2a, scripts/mxh3/s4/fa4_regen.py --max-len 4096: the same
    /// two objects, regenerated byte-identical; covers fl2va text rows up to 2,616), cute/AOT-REPORT-170000.json to
    /// 170,000 (R3 G8a, --max-len 170000: the same two objects again; covers ref2va text rows, at most 165,934 in the
    /// H0a-2 request 2).
    pub const MAX_SEQ: i64 = 170_000;
    /// FA4's m tile on sm100 (FwdConfig(128, 128, ...)); q_stage = 2 when seq * (hq / hkv) > TILE_M.
    pub const TILE_M: i64 = 128;

    /// The vendored object SGLang's compile key selects for this shape: (label, q_stage).
    /// The key depends on the sequence length only through q_stage (causal: no 2-CTA, no split-KV).
    pub fn object_for(seq: i64, hq: i64, hkv: i64) -> (&'static str, u8) {
        if seq * (hq / hkv) > TILE_M {
            ("fa4_fwd_c64cf2ab0279", 2)
        } else {
            ("fa4_fwd_907ca6ac97dc", 1)
        }
    }

    /// Both objects, loaded for `device`.
    pub struct Fa4 {
        device: i32,
        stage1: *mut c_void,
        stage2: *mut c_void,
    }

    // The handles are read-only after open; the tvm-ffi env stream is per thread and set on every call.
    unsafe impl Send for Fa4 {}
    unsafe impl Sync for Fa4 {}

    impl Drop for Fa4 {
        fn drop(&mut self) {
            if crate::fake::enabled() {
                return;
            }
            unsafe {
                backend::mxh3_fa4_close(self.stage1);
                backend::mxh3_fa4_close(self.stage2);
            }
        }
    }

    fn load(image: &[u8], label: &str) -> Result<*mut c_void, String> {
        let name = CString::new(label).map_err(|e| e.to_string())?;
        let mut h = std::ptr::null_mut();
        call("mxh3_fa4_open", |i, l| unsafe {
            backend::mxh3_fa4_open(image.as_ptr() as *const c_void, image.len() as i64, name.as_ptr() as *const c_char,
                                   &mut h, i, l)
        })?;
        Ok(h)
    }

    impl Fa4 {
        pub fn open(device: i32) -> Result<Fa4, String> {
            if !cfg!(all(feature = "sgl-kernels", not(ig_no_cuda))) && !crate::fake::enabled() {
                return Err(super::NO_BACKEND_REASON.to_string());
            }
            let stage1 = load(Q_STAGE1, "fa4_fwd_907ca6ac97dc")?;
            let stage2 = match load(Q_STAGE2, "fa4_fwd_c64cf2ab0279") {
                Ok(h) => h,
                Err(e) => {
                    unsafe { backend::mxh3_fa4_close(stage1) };
                    return Err(e);
                }
            };
            Ok(Fa4 { device, stage1, stage2 })
        }

        /// Causal attention, q/o [1, seq, hq, d], k/v [1, seq, hkv, d] bf16 contiguous, on `stream`.
        /// Returns the q_stage of the object that ran.
        #[allow(clippy::too_many_arguments)]
        pub fn causal(&self, stream: DevPtr, q: DevPtr, k: DevPtr, v: DevPtr, o: DevPtr, seq: i64, hq: i64, hkv: i64,
                      d: i64, scale: f64) -> Result<u8, String> {
            if seq < 1 || seq > MAX_SEQ || hkv < 1 || hq % hkv != 0 {
                return Err(format!("fa4: unsupported shape seq={seq} hq={hq} hkv={hkv} (seq 1..={MAX_SEQ})"));
            }
            let (_, q_stage) = object_for(seq, hq, hkv);
            let h = if q_stage == 2 { self.stage2 } else { self.stage1 };
            call("fa4 causal", |i, l| unsafe {
                backend::mxh3_fa4_fwd(h, self.device, stream, q, k, v, o, 1, seq, hq, hkv, d, scale, i, l)
            })?;
            Ok(q_stage)
        }
    }

    /// The non-causal object SGLang's compile key selects for an equal-head [1, seq, h, 128] call with no
    /// varlen arguments (interface.py: q_stage = 2 when seq > TILE_M; 2-CTA when seq > 2 * TILE_M), or None for
    /// the lengths in between (q_stage 2 without 2-CTA: not vendored, the DiT fallback never sees them; its
    /// segments are the 1-row pad segment and main segments of 37711.. rows).
    pub fn noncausal_object_for(seq: i64) -> Option<&'static str> {
        if seq >= 1 && seq <= TILE_M {
            Some("fa4_fwd_1d3edaa2a071")
        } else if seq > 2 * TILE_M {
            Some("fa4_fwd_0432cb64c8ef")
        } else {
            None
        }
    }

    /// R3-1: SGLang's FlashAttentionImpl (fa_ver 4, non-causal, softmax_scale 128**-0.5) on the DiT's segment
    /// views, the path its DynamicCudnnSDPAImpl falls back to (sdpa.py:375-400).
    pub struct NonCausal {
        device: i32,
        short: *mut c_void,
        two_cta: *mut c_void,
    }

    unsafe impl Send for NonCausal {}
    unsafe impl Sync for NonCausal {}

    impl Drop for NonCausal {
        fn drop(&mut self) {
            if crate::fake::enabled() {
                return;
            }
            unsafe {
                backend::mxh3_fa4_close(self.short);
                backend::mxh3_fa4_close(self.two_cta);
            }
        }
    }

    impl NonCausal {
        pub fn open(device: i32) -> Result<NonCausal, String> {
            if !cfg!(all(feature = "sgl-kernels", not(ig_no_cuda))) && !crate::fake::enabled() {
                return Err(super::NO_BACKEND_REASON.to_string());
            }
            let short = load(NC_SHORT, "fa4_fwd_1d3edaa2a071")?;
            let two_cta = match load(NC_2CTA, "fa4_fwd_0432cb64c8ef") {
                Ok(h) => h,
                Err(e) => {
                    unsafe { backend::mxh3_fa4_close(short) };
                    return Err(e);
                }
            };
            Ok(NonCausal { device, short, two_cta })
        }

        /// q/k/v: [1, seq, h, d] views sharing `qkv_stride` (elements, [b, s, h, d] order); o: `o_stride`.
        /// Returns the label of the object that ran.
        #[allow(clippy::too_many_arguments)]
        pub fn forward(&self, stream: DevPtr, q: DevPtr, k: DevPtr, v: DevPtr, o: DevPtr, seq: i64, h: i64, d: i64,
                       qkv_stride: [i64; 4], o_stride: [i64; 4], scale: f64) -> Result<&'static str, String> {
            let label = noncausal_object_for(seq)
                .ok_or(format!("fa4 non-causal: no vendored object for seq={seq} (have 1..={TILE_M} and >{})",
                               2 * TILE_M))?;
            let handle = if label == "fa4_fwd_1d3edaa2a071" { self.short } else { self.two_cta };
            call("fa4 non-causal", |i, l| unsafe {
                backend::mxh3_fa4_fwd_strided(handle, self.device, stream, q, k, v, o, 1, seq, h, d, qkv_stride.as_ptr(),
                                              o_stride.as_ptr(), scale, i, l)
            })?;
            Ok(label)
        }
    }

    #[cfg(test)]
    mod tests {
        use super::*;

        #[test]
        fn noncausal_choice_matches_the_r3_regeneration() {
            // cute/AOT-REPORT-R3.json: pad length 1 -> 1d3edaa2, main segments of L = 49 mod 64 -> 0432cb64.
            let report = include_str!("../vendor/sglang-0.5.23/cute/AOT-REPORT-R3.json");
            assert!(report.contains("\"1\": \"1d3edaa2a071"), "pad length 1 in the report");
            for l in (49..=512).step_by(64) {
                let used = l + 37710;
                assert!(report.contains(&format!("\"{used}\": \"0432cb64c8ef")), "main {used} in the report");
                assert_eq!(noncausal_object_for(used), Some("fa4_fwd_0432cb64c8ef"));
            }
            // refiner check in the same report: 1 / 77 -> 1d3edaa2 (seq <= 128)
            assert!(report.contains("\"77\": \"1d3edaa2a071"));
            assert_eq!(noncausal_object_for(1), Some("fa4_fwd_1d3edaa2a071"));
            assert_eq!(noncausal_object_for(128), Some("fa4_fwd_1d3edaa2a071"));
            assert_eq!(noncausal_object_for(129), None);
            assert_eq!(noncausal_object_for(256), None);
            assert_eq!(noncausal_object_for(257), Some("fa4_fwd_0432cb64c8ef"));
            assert_eq!(noncausal_object_for(0), None);
        }

        #[test]
        fn object_choice_matches_the_regenerated_ranges() {
            // cute/AOT-REPORT.json: L 1..=16 -> 907ca6ac (q_stage 1), 17..=512 -> c64cf2ab (q_stage 2).
            let report = include_str!("../vendor/sglang-0.5.23/cute/AOT-REPORT.json");
            assert!(report.contains("\"L_from\": 1,\n   \"L_to\": 16,\n   \"hash\": \"907ca6ac97dc"), "report ranges");
            assert!(report.contains("\"L_from\": 17,\n   \"L_to\": 512,\n   \"hash\": \"c64cf2ab0279"), "report ranges");
            let long = include_str!("../vendor/sglang-0.5.23/cute/AOT-REPORT-4096.json");
            assert!(long.contains("\"L_from\": 1,\n   \"L_to\": 16,\n   \"hash\": \"907ca6ac97dc"), "4096 report ranges");
            assert!(long.contains("\"L_from\": 17,\n   \"L_to\": 4096,\n   \"hash\": \"c64cf2ab0279"), "4096 report ranges");
            assert!(long.contains("\"max_len\": 4096"));
            let r3 = include_str!("../vendor/sglang-0.5.23/cute/AOT-REPORT-170000.json");
            assert!(r3.contains("\"L_from\": 1,\n   \"L_to\": 16,\n   \"hash\": \"907ca6ac97dc"), "170000 report ranges");
            assert!(r3.contains("\"L_from\": 17,\n   \"L_to\": 170000,\n   \"hash\": \"c64cf2ab0279"), "170000 report ranges");
            assert!(r3.contains("\"max_len\": 170000"));
            assert_eq!(r3.matches("\"object_identical\": true").count(), 2, "170000 report objects");
            assert_eq!(r3.matches("\"cubin_identical\": true").count(), 2, "170000 report cubins");
            for seq in 1..=MAX_SEQ {
                let want = if seq <= 16 { "fa4_fwd_907ca6ac97dc" } else { "fa4_fwd_c64cf2ab0279" };
                assert_eq!(object_for(seq, 8, 1).0, want, "seq {seq}");
            }
        }

        #[test]
        fn open_refuses_by_name_without_a_backend() {
            if !cfg!(all(feature = "sgl-kernels", not(ig_no_cuda))) {
                assert_eq!(Fa4::open(0).err().as_deref(), Some(super::super::NO_BACKEND_REASON));
            }
        }
    }
}

/// The ATen-semantics kernels of the denoise loop outside the blocks (R1 S3a, `cuda/h3-aten-kernels.cu`).
/// Stateless: every entry takes the stream. Null `DevPtr` index arguments mean "row r".
pub mod aten {
    use super::{backend, call, DevPtr};
    use std::ffi::c_int;

    const NULL: DevPtr = std::ptr::null_mut();

    /// torch.rms_norm on [rows, n] bf16 with a bf16 weight (vectorized_layer_norm_kernel, rms_norm=true).
    pub fn rms_norm_bf16(s: DevPtr, y: DevPtr, x: DevPtr, gamma: DevPtr, rows: i64, n: i64, eps: f32) -> Result<(), String> {
        crate::launch::aten::rms_norm_bf16("aten rms_norm", rows, n)?;
        call("aten rms_norm", |i, l| unsafe { backend::mxh3_aten_rms_norm_bf16(s, y, x, gamma, rows, n, eps, i, l) })
    }
    pub fn cast_bf16_f32(s: DevPtr, dst: DevPtr, src: DevPtr, n: i64) -> Result<(), String> {
        crate::launch::aten::elementwise("aten cast bf16->f32", "cast_bf16_f32", n)?;
        call("aten cast bf16->f32", |i, l| unsafe { backend::mxh3_aten_cast_bf16_f32(s, dst, src, n, i, l) })
    }
    pub fn cast_f32_bf16(s: DevPtr, dst: DevPtr, src: DevPtr, n: i64) -> Result<(), String> {
        crate::launch::aten::elementwise("aten cast f32->bf16", "cast_f32_bf16", n)?;
        call("aten cast f32->bf16", |i, l| unsafe { backend::mxh3_aten_cast_f32_bf16(s, dst, src, n, i, l) })
    }
    /// silu on float; `to_bf16` rounds the float result to bf16 (silu(x).to(bf16)).
    pub fn silu_f32(s: DevPtr, dst: DevPtr, src: DevPtr, n: i64, to_bf16: bool) -> Result<(), String> {
        crate::launch::aten::elementwise("aten silu", "silu_f32", n)?;
        call("aten silu", |i, l| unsafe { backend::mxh3_aten_silu_f32(s, dst, src, n, to_bf16 as c_int, i, l) })
    }
    pub fn time_freqs(s: DevPtr, freqs: DevPtr, half: i32, neg_log_base: f32, inv_half: f32) -> Result<(), String> {
        crate::launch::aten::time_freqs("aten time freqs", half)?;
        call("aten time freqs", |i, l| unsafe { backend::mxh3_aten_time_freqs(s, freqs, half, neg_log_base, inv_half, i, l) })
    }
    pub fn time_sincos(s: DevPtr, out: DevPtr, t: DevPtr, freqs: DevPtr, m: i32, half: i32) -> Result<(), String> {
        crate::launch::aten::time_sincos("aten time sincos", m, half)?;
        call("aten time sincos", |i, l| unsafe { backend::mxh3_aten_time_sincos(s, out, t, freqs, m, half, i, l) })
    }
    /// out = a + b on bf16 (torch add, float opmath); out may alias a.
    pub fn add_bf16(s: DevPtr, out: DevPtr, a: DevPtr, b: DevPtr, n: i64) -> Result<(), String> {
        crate::launch::aten::elementwise("aten add bf16", "add_bf16", n)?;
        call("aten add bf16", |i, l| unsafe { backend::mxh3_aten_add_bf16(s, out, a, b, n, i, l) })
    }
    /// CUDA's limit on gridDim.y / gridDim.z (gridDim.x goes to 2^31 - 1): [`crate::launch::GRID_YZ_MAX`].
    pub const GRID_YZ_MAX: i64 = crate::launch::GRID_YZ_MAX;

    /// The launch-configuration refusal of a kernel with `y` / `z` on gridDim.y / z, as `report` words the
    /// cudaErrorInvalidConfiguration the launch would return ("<what>: <glue name>: invalid argument"). The Rust
    /// copy of a check the fake device never sees (G8a E1 rerun: rope_table with 67,160 rows per rank); delegates
    /// to [`crate::launch::check`], which every wrapper now calls with its glue's full launch geometry.
    pub fn grid_yz_check(what: &str, glue: &str, y: i64, z: i64) -> Result<(), String> {
        crate::launch::check(what, glue, &crate::launch::Launch::new([1, y, z], [1, 1, 1], 0))
    }

    /// The launches of [`rope_table`]: (first row, rows) with at most [`GRID_YZ_MAX`] rows each (the kernel puts
    /// the row on blockIdx.y). Every row is computed on its own, so the pieces give the same bytes as one launch.
    pub fn rope_table_chunks(rows: i32) -> Vec<(i64, i32)> {
        let mut v = Vec::new();
        let mut r0 = 0i64;
        while r0 < rows as i64 {
            let n = (rows as i64 - r0).min(GRID_YZ_MAX);
            v.push((r0, n as i32));
            r0 += n;
        }
        v
    }

    /// rope_cache[0] of `rows` positions ([rows, 3] f32) with `nf` inverse frequencies: [rows, 6 * nf] bf16.
    /// More than [`GRID_YZ_MAX`] rows run as several launches of the same kernel over row ranges.
    pub fn rope_table(s: DevPtr, out: DevPtr, pos: DevPtr, inv_freq: DevPtr, rows: i32, nf: i32) -> Result<(), String> {
        if rows <= 0 || nf <= 0 {
            return Err(format!("aten rope table: rope_table: bad shape (rows {rows}, nf {nf})"));
        }
        for (r0, n) in rope_table_chunks(rows) {
            crate::launch::aten::rope_table("aten rope table", n, nf)?;
            let (pos_r, out_r) = (pos.wrapping_byte_add((r0 * 3 * 4) as usize),
                                  out.wrapping_byte_add((r0 * 6 * nf as i64 * 2) as usize));
            call("aten rope table", |i, l| unsafe { backend::mxh3_aten_rope_table(s, out_r, pos_r, inv_freq, n, nf, i, l) })?;
        }
        Ok(())
    }
    #[allow(clippy::too_many_arguments)]
    pub fn euler_f32(s: DevPtr, state: DevPtr, v: DevPtr, n: i64, sigma_t: f32, one_minus_ratio: f32, ratio: f32,
                     update: bool) -> Result<(), String> {
        crate::launch::aten::elementwise("aten euler", "euler_f32", n)?;
        call("aten euler", |i, l| unsafe {
            backend::mxh3_aten_euler_f32(s, state, v, n, sigma_t, one_minus_ratio, ratio, update as c_int, i, l)
        })
    }
    /// dst[dst_idx[r] | r, :width] = src[src_idx[r] | r, :width] (strides in elements; elem_bytes 2 or 4).
    #[allow(clippy::too_many_arguments)]
    pub fn copy_rows(s: DevPtr, elem_bytes: i32, dst: DevPtr, dst_stride: i64, dst_idx: Option<DevPtr>, src: DevPtr,
                     src_stride: i64, src_idx: Option<DevPtr>, rows: i64, width: i64) -> Result<(), String> {
        crate::launch::aten::copy_rows("aten copy_rows", elem_bytes, rows, width)?;
        call("aten copy_rows", |i, l| unsafe {
            backend::mxh3_aten_copy_rows(s, elem_bytes, dst, dst_stride, dst_idx.unwrap_or(NULL), src, src_stride,
                src_idx.unwrap_or(NULL), rows, width, i, l)
        })
    }
    pub fn zero(s: DevPtr, dst: DevPtr, bytes: i64) -> Result<(), String> {
        call("aten zero", |i, l| unsafe { backend::mxh3_aten_zero(s, dst, bytes, i, l) })
    }

    // ---- R1 S4c: the Qwen3-VL text encoder (cuda/h3-aten-encoder.cu) ----

    /// sglang RMSNorm.forward_native (cast_x_before_out_mul) on contiguous [rows, n] bf16: float, pow 2,
    /// torch mean(dim=-1) (Reduce.cuh order), + eps, rsqrt, mul, to bf16, weight * x. `y` may alias `x`.
    #[allow(clippy::too_many_arguments)]
    pub fn rmsnorm_native_bf16(s: DevPtr, y: DevPtr, x: DevPtr, w: DevPtr, rows: i64, n: i64, eps: f32) -> Result<(), String> {
        crate::launch::enc::rmsnorm_native("aten rmsnorm_native", rows, n)?;
        call("aten rmsnorm_native", |i, l| unsafe { backend::mxh3_aten_rmsnorm_native_bf16(s, y, x, w, rows, n, eps, i, l) })
    }
    /// RotaryEmbedding._compute_cos_sin_cache rows 0..rows on the device: [rows, 128] f32 = cat(cos, sin).
    pub fn mrope_table(s: DevPtr, out: DevPtr, rows: i32, base: f32) -> Result<(), String> {
        crate::launch::enc::mrope_table("aten mrope_table", rows)?;
        call("aten mrope_table", |i, l| unsafe { backend::mxh3_aten_mrope_table(s, out, rows, base, i, l) })
    }
    /// MRoPE forward_native (text-only positions = token index) + NeoX apply_rotary_emb, in place on
    /// [tokens, heads, 128] bf16 with row stride `stride` elements; `table` from [`mrope_table`].
    pub fn mrope_neox_bf16(s: DevPtr, x: DevPtr, table: DevPtr, tokens: i32, heads: i32, stride: i64) -> Result<(), String> {
        crate::launch::enc::mrope_neox("aten mrope_neox", tokens, heads)?;
        call("aten mrope_neox", |i, l| unsafe { backend::mxh3_aten_mrope_neox_bf16(s, x, table, tokens, heads, stride, i, l) })
    }
    /// out = bf16(silu(gate)) * up, bf16 (nn.SiLU then torch mul); strides in elements.
    #[allow(clippy::too_many_arguments)]
    pub fn silu_mul_bf16(s: DevPtr, out: DevPtr, gate: DevPtr, up: DevPtr, rows: i64, width: i64, s_out: i64, s_gate: i64,
                         s_up: i64) -> Result<(), String> {
        crate::launch::enc::rows_width("aten silu_mul", "silu_mul", rows, width)?;
        call("aten silu_mul", |i, l| unsafe {
            backend::mxh3_aten_silu_mul_bf16(s, out, gate, up, rows, width, s_out, s_gate, s_up, i, l)
        })
    }
    /// nn.Embedding forward: out[r] = table[ids[r]] (ids int64 on the device), bf16 rows of `width`.
    pub fn embedding_bf16(s: DevPtr, out: DevPtr, table: DevPtr, ids: DevPtr, rows: i64, width: i64) -> Result<(), String> {
        crate::launch::enc::rows_width("aten embedding", "embedding", rows, width)?;
        call("aten embedding", |i, l| unsafe { backend::mxh3_aten_embedding_bf16(s, out, table, ids, rows, width, i, l) })
    }
    /// The (block_width, block_height) torch's Reduce.cuh picks for mean(dim=-1) of a contiguous float
    /// [rows, n]; None when the config needs a warp or CTA split (not replicated).
    pub fn mean_lastdim_config(rows: i64, n: i64) -> Option<(i32, i32)> {
        if !cfg!(all(feature = "sgl-kernels", not(ig_no_cuda))) {
            return mean_lastdim_config_host(rows, n);
        }
        let (mut bw, mut bh) = (0, 0);
        let rc = unsafe { backend::mxh3_aten_mean_lastdim_config(rows, n, &mut bw, &mut bh) };
        (rc == 0).then_some((bw, bh))
    }
    /// Host mirror of the same rule (for CPU tests and for checking the device copy).
    pub fn mean_lastdim_config_host(rows: i64, n: i64) -> Option<(i32, i32)> {
        let last_pow2 = |v: i64| -> i64 { let mut p = 1; while p * 2 <= v { p *= 2; } p };
        let max = 512i64;
        let dim0 = n / 4;
        let dim0_pow2 = if dim0 < max { last_pow2(dim0) } else { max };
        let dim1_pow2 = if rows < max { last_pow2(rows) } else { max };
        let mut w = dim0_pow2.min(32);
        let h = dim1_pow2.min(max / w);
        w = dim0_pow2.min(max / h);
        let vpt = (n + w - 1) / w;
        let threshold = (h * 16).min(256);
        if n < 128 || n % 4 != 0 || vpt >= threshold { None } else { Some((w as i32, h as i32)) }
    }

    // ---- R3 G2 A1: the Qwen3-VL vision tower (cuda/h3-aten-vision.cu, N1-N5) ----

    /// N1: nn.LayerNorm forward on contiguous [rows, n] bf16 with bf16 weight / bias = ATen
    /// vectorized_layer_norm_kernel<BFloat16, float> (Welford, float math, one RNE). Refuses shapes that
    /// would take ATen's other path (needs n % 4 == 0, n <= 2^24, x / y / gamma / beta 8-byte aligned).
    /// Used with n = 1152 and 4608. `y` may alias `x` (same bits; torch itself writes a new tensor).
    #[allow(clippy::too_many_arguments)]
    pub fn layer_norm_bf16(s: DevPtr, y: DevPtr, x: DevPtr, gamma: DevPtr, beta: DevPtr, rows: i64, n: i64, eps: f32)
                           -> Result<(), String> {
        crate::launch::vision::layer_norm_bf16("aten layer_norm_bf16", rows)?;
        call("aten layer_norm_bf16", |i, l| unsafe {
            backend::mxh3_aten_layer_norm_bf16(s, y, x, gamma, beta, rows, n, eps, i, l)
        })
    }
    /// N2: F.gelu(x, approximate="tanh") on contiguous bf16 [n] (GeluCUDAKernelImpl Tanh); `out` may alias `x`.
    pub fn gelu_tanh_bf16(s: DevPtr, out: DevPtr, x: DevPtr, n: i64) -> Result<(), String> {
        crate::launch::vision::gelu("aten gelu_tanh_bf16", "gelu_tanh_bf16", n)?;
        call("aten gelu_tanh_bf16", |i, l| unsafe { backend::mxh3_aten_gelu_tanh_bf16(s, out, x, n, i, l) })
    }
    /// N3: nn.GELU() (approximate="none", erf) on contiguous bf16 [n]; `out` may alias `x`.
    pub fn gelu_erf_bf16(s: DevPtr, out: DevPtr, x: DevPtr, n: i64) -> Result<(), String> {
        crate::launch::vision::gelu("aten gelu_erf_bf16", "gelu_erf_bf16", n)?;
        call("aten gelu_erf_bf16", |i, l| unsafe { backend::mxh3_aten_gelu_erf_bf16(s, out, x, n, i, l) })
    }
    /// N4: SGLang's vision rotary (q.float(); q * cos + rotate_half(q) * sin; .to(bf16)) for x
    /// [tokens, heads, d] bf16 with row stride `x_row_stride` elements (heads * d contiguous in a row),
    /// cos / sin [tokens, d] f32 broadcast over heads; `out` contiguous [tokens, heads, d] bf16, must not
    /// overlap `x`. Float math, the two products rounded separately, one final RNE.
    #[allow(clippy::too_many_arguments)]
    pub fn vision_rotary_bf16(s: DevPtr, out: DevPtr, x: DevPtr, x_row_stride: i64, cos: DevPtr, sin: DevPtr,
                              tokens: i64, heads: i32, d: i32) -> Result<(), String> {
        crate::launch::vision::rotary("aten vision_rotary_bf16", tokens, heads, d, x_row_stride)?;
        call("aten vision_rotary_bf16", |i, l| unsafe {
            backend::mxh3_aten_vision_rotary_bf16(s, out, x, x_row_stride, cos, sin, tokens, heads, d, i, l)
        })
    }
    /// N5: Qwen3VLVisionRotaryEmbedding on the device, then cos / sin: out [rows, dim] f32 =
    /// cat(cos(freqs), sin(freqs)), freqs = outer(arange(rows), 1 / (base ** (arange(0, dim, 2) / dim)))
    /// with ATen's device ops (dim = 36, base = 1e4 for fl2va).
    pub fn vision_rope_table(s: DevPtr, out: DevPtr, rows: i32, dim: i32, base: f32) -> Result<(), String> {
        crate::launch::vision::rope_table("aten vision_rope_table", rows, dim)?;
        call("aten vision_rope_table", |i, l| unsafe { backend::mxh3_aten_vision_rope_table(s, out, rows, dim, base, i, l) })
    }
}

/// Run a glue call that reports through an info buffer.
/// With the fake device on (`crate::fake`, no-CUDA rehearsals only) nothing runs: the call is counted and succeeds.
fn call(what: &str, f: impl FnOnce(*mut std::ffi::c_char, std::ffi::c_int) -> std::ffi::c_int) -> Result<(), String> {
    if crate::fake::enabled() {
        crate::fake::count_launch();
        return Ok(());
    }
    let mut info = vec![0u8; 512];
    let rc = f(info.as_mut_ptr() as *mut std::ffi::c_char, info.len() as std::ffi::c_int);
    if rc == 0 {
        return Ok(());
    }
    let end = info.iter().position(|&b| b == 0).unwrap_or(info.len());
    Err(format!("{what}: {}", String::from_utf8_lossy(&info[..end])))
}

/// Loaded SGLang kernels plus the cuBLAS / cuBLASLt handles the two GEMM forms use.
pub struct Sgl {
    ctx: *mut std::ffi::c_void,
}

impl Drop for Sgl {
    fn drop(&mut self) {
        if !crate::fake::enabled() {
            unsafe { backend::mxh3_sgl_close(self.ctx) };
        }
    }
}

impl Sgl {
    /// Load the vendored images on `device` (the current context of that device). A build without
    /// the glue refuses here by name; that is the only way the stand-in ABI stays unreachable.
    pub fn open(device: i32) -> Result<Sgl, String> {
        if !cfg!(all(feature = "sgl-kernels", not(ig_no_cuda))) && !crate::fake::enabled() {
            return Err(NO_BACKEND_REASON.to_string());
        }
        let images: Vec<*const std::ffi::c_void> = IMAGES.iter().map(|(_, b)| b.as_ptr() as *const _).collect();
        let mut ctx = std::ptr::null_mut();
        call("mxh3_sgl_open", |i, l| unsafe { backend::mxh3_sgl_open(device, images.as_ptr(), images.len() as std::ffi::c_int, &mut ctx, i, l) })?;
        Ok(Sgl { ctx })
    }

    /// (SM count, occupancy of the qk-norm+RoPE kernel per SM): the persistent-grid inputs.
    pub fn launch_info(&self) -> (i32, i32) {
        let (mut sm, mut qk) = (0, 0);
        if crate::fake::enabled() {
            return (148, 1); // B200's SM count; any positive occupancy (values are not checked on the fake device)
        }
        unsafe { backend::mxh3_sgl_launch_info(self.ctx, &mut sm, &mut qk) };
        (sm, qk)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn rmsnorm_indexed_scale_shift(&self, stream: DevPtr, y: DevPtr, x: DevPtr, w: DevPtr, scale: DevPtr,
                                       shift: DevPtr, idx: DevPtr, rows: i64, dim: i64, mod_row_stride: i64)
                                       -> Result<(), String> {
        crate::launch::sgl::rmsnorm_indexed_scale_shift("rmsnorm_indexed_scale_shift", rows)?;
        call("rmsnorm_indexed_scale_shift", |i, l| unsafe {
            backend::mxh3_sgl_rmsnorm_indexed_scale_shift(self.ctx, stream, y, x, w, scale, shift, idx, rows, dim,
                                                          mod_row_stride, i, l)
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub fn indexed_gate_bf16(&self, stream: DevPtr, out: DevPtr, x: DevPtr, gate: DevPtr, other: DevPtr,
                             idx: DevPtr, rows: i64, hidden: i64, strides: [i64; 4]) -> Result<(), String> {
        crate::launch::sgl::indexed_rows_tiles("indexed_gate_bf16", "indexed_gate", rows, hidden)?;
        call("indexed_gate_bf16", |i, l| unsafe {
            backend::mxh3_sgl_indexed_gate_bf16(self.ctx, stream, out, x, gate, other, idx, rows, hidden, strides[0],
                                                strides[1], strides[2], strides[3], i, l)
        })
    }

    /// out = x * (1 + scale[idx[r]]) + shift[idx[r]] per row (SGLang's final-layer modulation, in place
    /// when out == x). `strides` = [x row, shift row, scale row] in elements.
    #[allow(clippy::too_many_arguments)]
    pub fn indexed_scale_shift_bf16(&self, stream: DevPtr, out: DevPtr, x: DevPtr, shift: DevPtr, scale: DevPtr,
                                    idx: DevPtr, rows: i64, hidden: i64, strides: [i64; 3]) -> Result<(), String> {
        crate::launch::sgl::indexed_rows_tiles("indexed_scale_shift_bf16", "indexed_scale_shift", rows, hidden)?;
        call("indexed_scale_shift_bf16", |i, l| unsafe {
            backend::mxh3_sgl_indexed_scale_shift_bf16(self.ctx, stream, out, x, shift, scale, idx, rows, hidden,
                                                       strides[0], strides[1], strides[2], i, l)
        })
    }

    /// `row_head_strides` = [q_row, q_head, k_row, k_head, v_row, v_head] in elements.
    #[allow(clippy::too_many_arguments)]
    pub fn pack_qkv(&self, stream: DevPtr, out: DevPtr, q: DevPtr, k: DevPtr, v: DevPtr, rows: i64, heads: i64,
                    head_size: i64, world: i64, s: [i64; 6]) -> Result<(), String> {
        crate::launch::sgl::pack_qkv("pack_qkv", rows, heads, head_size, world, s)?;
        call("pack_qkv", |i, l| unsafe {
            backend::mxh3_sgl_pack_qkv(self.ctx, stream, out, q, k, v, rows, heads, head_size, world, s[0], s[1],
                                       s[2], s[3], s[4], s[5], i, l)
        })
    }

    /// In place on q and k. Strides in elements: [q_row, k_row, head].
    #[allow(clippy::too_many_arguments)]
    pub fn qknorm_rope(&self, stream: DevPtr, q: DevPtr, k: DevPtr, q_weight: DevPtr, k_weight: DevPtr,
                       cos_sin: DevPtr, positions: DevPtr, tokens: i64, qo_heads: i64, kv_heads: i64,
                       strides: [i64; 3], eps: f32) -> Result<(), String> {
        crate::launch::sgl::qknorm_rope("qknorm_rope", tokens, qo_heads, kv_heads)?;
        call("qknorm_rope", |i, l| unsafe {
            backend::mxh3_sgl_qknorm_rope(self.ctx, stream, q, k, q_weight, k_weight, cos_sin, positions, tokens,
                                          qo_heads, kv_heads, strides[0], strides[1], strides[2], eps, i, l)
        })
    }

    /// In place on q and k (head_dim 128, no RoPE): SGLang's fused_inplace_qknorm. Row strides in elements.
    #[allow(clippy::too_many_arguments)]
    pub fn qknorm(&self, stream: DevPtr, q: DevPtr, k: DevPtr, q_weight: DevPtr, k_weight: DevPtr, tokens: i64,
                  qo_heads: i64, kv_heads: i64, q_stride: i64, k_stride: i64, eps: f32) -> Result<(), String> {
        crate::launch::sgl::qknorm("qknorm", tokens, qo_heads, kv_heads)?;
        call("qknorm", |i, l| unsafe {
            backend::mxh3_sgl_qknorm(self.ctx, stream, q, k, q_weight, k_weight, tokens, qo_heads, kv_heads, q_stride,
                                     k_stride, eps, i, l)
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub fn usp_merge_heads(&self, stream: DevPtr, out: DevPtr, x: DevPtr, world: i64, seq: i64, batch: i64,
                           local_heads: i64, head_dim: i64) -> Result<(), String> {
        crate::launch::sgl::usp_merge_heads("usp_merge_heads", world, seq, batch, local_heads, head_dim)?;
        call("usp_merge_heads", |i, l| unsafe {
            backend::mxh3_sgl_usp_merge_heads(self.ctx, stream, out, x, world, seq, batch, local_heads, head_dim, i, l)
        })
    }

    /// In place: x[:, :hidden] = silu(x[:, :hidden]) * x[:, hidden:] with SGLang's two roundings.
    pub fn silu_and_mul_inplace(&self, stream: DevPtr, x: DevPtr, tokens: i64, hidden: i64) -> Result<(), String> {
        crate::launch::sgl::act_and_mul("silu_and_mul_inplace", "silu_and_mul", tokens, hidden)?;
        call("silu_and_mul_inplace", |i, l| unsafe {
            backend::mxh3_sgl_silu_and_mul_inplace(self.ctx, stream, x, tokens, hidden, i, l)
        })
    }

    /// out[m, n] = x[m, k] (row stride ldx) @ w[n, k]^T, bf16 (torch F.linear without bias).
    #[allow(clippy::too_many_arguments)]
    pub fn linear(&self, stream: DevPtr, out: DevPtr, x: DevPtr, w: DevPtr, m: i64, n: i64, k: i64, ldx: i64)
                  -> Result<(), String> {
        call("linear", |i, l| unsafe { backend::mxh3_sgl_linear(self.ctx, stream, out, x, w, m, n, k, ldx, i, l) })
    }

    /// One cuDNN SDPA segment as torch runs it for SGLang (non-causal, bf16, no stats): dims
    /// [b, h, s, d], q/k/v share `qkv_stride`, both strides in elements in [b, h, s, d] order.
    /// Returns the cuDNN plan name (engine + knobs) so the caller can pin it to SGLang's.
    #[allow(clippy::too_many_arguments)]
    pub fn sdpa_bf16(&self, stream: DevPtr, q: DevPtr, k: DevPtr, v: DevPtr, o: DevPtr, dims: [i64; 4],
                     qkv_stride: [i64; 4], o_stride: [i64; 4], scale: f32) -> Result<String, String> {
        let mut plan = vec![0u8; 256];
        call("sdpa", |i, l| unsafe {
            backend::mxh3_sgl_sdpa_bf16(stream, q, k, v, o, dims[0], dims[1], dims[2], dims[3], qkv_stride.as_ptr(),
                o_stride.as_ptr(), scale, plan.as_mut_ptr() as *mut std::ffi::c_char, plan.len() as std::ffi::c_int, i, l)
        })?;
        let end = plan.iter().position(|&b| b == 0).unwrap_or(plan.len());
        Ok(String::from_utf8_lossy(&plan[..end]).into_owned())
    }

    /// R3 G2 A1: [`Sgl::sdpa_bf16`] with V on its own strides (the vision tower: Q/K [B,2,L,72] stride
    /// [L*144,72,144,1], V stride [L*432,72,432,1], O like Q). Same graph (V's tensor takes `v_stride`); a plan
    /// that needs a workspace (the STREAM_K=1 plans) gets one allocated per cached graph, as torch does.
    #[allow(clippy::too_many_arguments)]
    pub fn sdpa_bf16_v(&self, stream: DevPtr, q: DevPtr, k: DevPtr, v: DevPtr, o: DevPtr, dims: [i64; 4],
                       qk_stride: [i64; 4], v_stride: [i64; 4], o_stride: [i64; 4], scale: f32)
                       -> Result<String, String> {
        let mut plan = vec![0u8; 256];
        call("sdpa_v", |i, l| unsafe {
            backend::mxh3_sgl_sdpa_bf16_v(stream, q, k, v, o, dims[0], dims[1], dims[2], dims[3], qk_stride.as_ptr(),
                v_stride.as_ptr(), o_stride.as_ptr(), scale, plan.as_mut_ptr() as *mut std::ffi::c_char,
                plan.len() as std::ffi::c_int, i, l)
        })?;
        let end = plan.iter().position(|&b| b == 0).unwrap_or(plan.len());
        Ok(String::from_utf8_lossy(&plan[..end]).into_owned())
    }

    /// G8b N2: [`Sgl::sdpa_bf16_v`] on the caller's workspace (`ws`, `ws_bytes`: one buffer of a fixed bound for
    /// every call of the caller; calls in order on one stream). A plan needing more than `ws_bytes` is refused;
    /// nothing is allocated per graph.
    #[allow(clippy::too_many_arguments)]
    pub fn sdpa_bf16_vw(&self, stream: DevPtr, q: DevPtr, k: DevPtr, v: DevPtr, o: DevPtr, dims: [i64; 4],
                        qk_stride: [i64; 4], v_stride: [i64; 4], o_stride: [i64; 4], scale: f32, ws: DevPtr,
                        ws_bytes: usize) -> Result<String, String> {
        let mut plan = vec![0u8; 256];
        call("sdpa_vw", |i, l| unsafe {
            backend::mxh3_sgl_sdpa_bf16_vw(stream, q, k, v, o, dims[0], dims[1], dims[2], dims[3], qk_stride.as_ptr(),
                v_stride.as_ptr(), o_stride.as_ptr(), scale, ws, ws_bytes as i64,
                plan.as_mut_ptr() as *mut std::ffi::c_char, plan.len() as std::ffi::c_int, i, l)
        })?;
        let end = plan.iter().position(|&b| b == 0).unwrap_or(plan.len());
        Ok(String::from_utf8_lossy(&plan[..end]).into_owned())
    }

    /// G8b N2: the plan name and workspace bytes of [`Sgl::sdpa_bf16_vw`]'s graph for a shape, built and cached
    /// without running (the fake device: an empty name and 0).
    pub fn sdpa_bf16_v_plan(&self, dims: [i64; 4], qk_stride: [i64; 4], v_stride: [i64; 4], o_stride: [i64; 4])
                            -> Result<(String, usize), String> {
        let mut plan = vec![0u8; 256];
        let mut ws = 0i64;
        call("sdpa_v_plan", |i, l| unsafe {
            backend::mxh3_sgl_sdpa_bf16_v_plan(dims[0], dims[1], dims[2], dims[3], qk_stride.as_ptr(),
                v_stride.as_ptr(), o_stride.as_ptr(), &mut ws, plan.as_mut_ptr() as *mut std::ffi::c_char,
                plan.len() as std::ffi::c_int, i, l)
        })?;
        let end = plan.iter().position(|&b| b == 0).unwrap_or(plan.len());
        Ok((String::from_utf8_lossy(&plan[..end]).into_owned(), ws.max(0) as usize))
    }

    /// G8b N2: the workspaces [`Sgl::sdpa_bf16_v`] graphs own so far (count, bytes; the fake device: 0, 0).
    pub fn sdpa_own_ws(&self) -> (u64, u64) {
        if crate::fake::enabled() {
            return (0, 0);
        }
        let (mut n, mut b) = (0i64, 0i64);
        unsafe { backend::mxh3_sgl_sdpa_own_ws(&mut n, &mut b) };
        (n.max(0) as u64, b.max(0) as u64)
    }

    /// The fp16 form of [`Sgl::sdpa_bf16`] (R1 S3b: the video-VAE ViT attention under fp16 autocast).
    #[allow(clippy::too_many_arguments)]
    pub fn sdpa_f16(&self, stream: DevPtr, q: DevPtr, k: DevPtr, v: DevPtr, o: DevPtr, dims: [i64; 4],
                    qkv_stride: [i64; 4], o_stride: [i64; 4], scale: f32) -> Result<String, String> {
        let mut plan = vec![0u8; 256];
        call("sdpa_f16", |i, l| unsafe {
            backend::mxh3_sgl_sdpa_f16(stream, q, k, v, o, dims[0], dims[1], dims[2], dims[3], qkv_stride.as_ptr(),
                o_stride.as_ptr(), scale, plan.as_mut_ptr() as *mut std::ffi::c_char, plan.len() as std::ffi::c_int, i, l)
        })?;
        let end = plan.iter().position(|&b| b == 0).unwrap_or(plan.len());
        Ok(String::from_utf8_lossy(&plan[..end]).into_owned())
    }

    /// The fp32 form of [`Sgl::linear_bias`] (torch addmm on fp32 tensors, TF32 off).
    #[allow(clippy::too_many_arguments)]
    pub fn linear_bias_f32(&self, stream: DevPtr, out: DevPtr, x: DevPtr, w: DevPtr, bias: DevPtr, m: i64, n: i64,
                           k: i64, ldx: i64) -> Result<(), String> {
        call("linear_bias_f32", |i, l| unsafe {
            backend::mxh3_sgl_linear_bias_f32(self.ctx, stream, out, x, w, bias, m, n, k, ldx, i, l)
        })
    }

    /// torch gemm_and_bias in fp16 (`f16`) or fp32 (R1 S3b video ViT). Returns the executed algo's
    /// [ID, TILE_ID, STAGES_ID, CUSTOM_OPTION, CLUSTER_SHAPE_ID] (cublasLt.h enum values).
    #[allow(clippy::too_many_arguments)]
    pub fn linear_bias_cfg(&self, stream: DevPtr, f16: bool, out: DevPtr, x: DevPtr, w: DevPtr, bias: DevPtr, m: i64,
                           n: i64, k: i64, ldx: i64) -> Result<[i64; 5], String> {
        let mut cfg = [0i64; 5];
        call("linear_bias_cfg", |i, l| unsafe {
            backend::mxh3_sgl_linear_bias_cfg(self.ctx, stream, f16 as std::ffi::c_int, out, x, w, bias, m, n, k, ldx,
                                              cfg.as_mut_ptr(), i, l)
        })?;
        Ok(cfg)
    }

    /// cublasSgemmStridedBatched as torch's fp32 bmm issues it (column-major; `dims` = [m, n, k, batch],
    /// `a` / `b` / `c` = (ld, stride) in elements; alpha 1, beta 0).
    #[allow(clippy::too_many_arguments)]
    pub fn sgemm_strided_batched(&self, stream: DevPtr, trans: (bool, bool), dims: [i64; 4], a: DevPtr, a_ld: (i64, i64),
                                 b: DevPtr, b_ld: (i64, i64), c: DevPtr, c_ld: (i64, i64)) -> Result<(), String> {
        call("sgemm_strided_batched", |i, l| unsafe {
            backend::mxh3_sgl_sgemm_strided_batched(self.ctx, stream, trans.0 as std::ffi::c_int,
                                                    trans.1 as std::ffi::c_int, dims[0], dims[1], dims[2], a, a_ld.0,
                                                    a_ld.1, b, b_ld.0, b_ld.1, c, c_ld.0, c_ld.1, dims[3], i, l)
        })
    }

    /// One cublasSgemm as torch's at::cuda::blas::gemm<float> issues it (default backend cuBLAS, column-major;
    /// `dims` = [m, n, k], `lda` / `ldb` / `ldc` already through cublasAdjustLdLevel3). R3 G8a A2: the conv
    /// fallbacks' per-batch GEMM (alpha 1, beta 1).
    #[allow(clippy::too_many_arguments)]
    pub fn sgemm_f32(&self, stream: DevPtr, trans: (bool, bool), dims: [i64; 3], alpha: f32, a: DevPtr, lda: i64,
                     b: DevPtr, ldb: i64, beta: f32, c: DevPtr, ldc: i64) -> Result<(), String> {
        call("sgemm_f32", |i, l| unsafe {
            backend::mxh3_sgl_sgemm_f32(self.ctx, stream, trans.0 as std::ffi::c_int, trans.1 as std::ffi::c_int,
                                        dims[0], dims[1], dims[2], alpha, a, lda, b, ldb, beta, c, ldc, i, l)
        })
    }

    /// out[m, n] = x[m, k] @ w[n, k]^T + bias[n], bf16 (torch F.linear with bias: cuBLASLt epilogue).
    #[allow(clippy::too_many_arguments)]
    pub fn linear_bias(&self, stream: DevPtr, out: DevPtr, x: DevPtr, w: DevPtr, bias: DevPtr, m: i64, n: i64,
                       k: i64, ldx: i64) -> Result<(), String> {
        call("linear_bias", |i, l| unsafe {
            backend::mxh3_sgl_linear_bias(self.ctx, stream, out, x, w, bias, m, n, k, ldx, i, l)
        })
    }
}

/// R2 FP8 step 1: the MXFP8 producer kernels SGLang runs under `--quantization mxfp8`, in the image order
/// `mxh3_mx_open` expects (`kVariants` in cuda/h3-sgl-mxfp8-glue.cpp). Byte-identical to SGLang's runtime
/// builds (vendor/sglang-0.5.23/triton/AOT-REPORT-mxfp8.json).
pub const MX_IMAGES: [(&str, &[u8]); 14] = [
    ("triton/_mxfp8_quant_kernel.F7J33T6Z2V.cubin",
     include_bytes!(concat!(env!("OUT_DIR"), "/prebuilt/ig-kernels/vendor/sglang-0.5.23/triton/_mxfp8_quant_kernel.F7J33T6Z2V.cubin"))),
    ("triton/_mxfp8_quant_kernel.MONNTZOTUN.cubin",
     include_bytes!(concat!(env!("OUT_DIR"), "/prebuilt/ig-kernels/vendor/sglang-0.5.23/triton/_mxfp8_quant_kernel.MONNTZOTUN.cubin"))),
    ("triton/_mxfp8_quant_kernel.O6ZBUVWYDE.cubin",
     include_bytes!(concat!(env!("OUT_DIR"), "/prebuilt/ig-kernels/vendor/sglang-0.5.23/triton/_mxfp8_quant_kernel.O6ZBUVWYDE.cubin"))),
    ("triton/_mxfp8_quant_kernel.ONPTVB5EAJ.cubin",
     include_bytes!(concat!(env!("OUT_DIR"), "/prebuilt/ig-kernels/vendor/sglang-0.5.23/triton/_mxfp8_quant_kernel.ONPTVB5EAJ.cubin"))),
    ("triton/_mxfp8_quant_kernel.PCJS66ETRD.cubin",
     include_bytes!(concat!(env!("OUT_DIR"), "/prebuilt/ig-kernels/vendor/sglang-0.5.23/triton/_mxfp8_quant_kernel.PCJS66ETRD.cubin"))),
    ("triton/_mxfp8_quant_kernel.ZDIE6ZMJA2.cubin",
     include_bytes!(concat!(env!("OUT_DIR"), "/prebuilt/ig-kernels/vendor/sglang-0.5.23/triton/_mxfp8_quant_kernel.ZDIE6ZMJA2.cubin"))),
    ("triton/_indexed_scale_shift_mxfp8_kernel.JIDMAEEPXF.cubin",
     include_bytes!(concat!(env!("OUT_DIR"), "/prebuilt/ig-kernels/vendor/sglang-0.5.23/triton/_indexed_scale_shift_mxfp8_kernel.JIDMAEEPXF.cubin"))),
    ("triton/_indexed_scale_shift_mxfp8_kernel.O7MM5NWWS7.cubin",
     include_bytes!(concat!(env!("OUT_DIR"), "/prebuilt/ig-kernels/vendor/sglang-0.5.23/triton/_indexed_scale_shift_mxfp8_kernel.O7MM5NWWS7.cubin"))),
    ("triton/_silu_mul_mxfp8_kernel.GEJEIGIUEA.cubin",
     include_bytes!(concat!(env!("OUT_DIR"), "/prebuilt/ig-kernels/vendor/sglang-0.5.23/triton/_silu_mul_mxfp8_kernel.GEJEIGIUEA.cubin"))),
    ("triton/_silu_mul_mxfp8_kernel.HWWA5REFBT.cubin",
     include_bytes!(concat!(env!("OUT_DIR"), "/prebuilt/ig-kernels/vendor/sglang-0.5.23/triton/_silu_mul_mxfp8_kernel.HWWA5REFBT.cubin"))),
    ("triton/_silu_mul_mxfp8_kernel.EX7667UHJZ.cubin",
     include_bytes!(concat!(env!("OUT_DIR"), "/prebuilt/ig-kernels/vendor/sglang-0.5.23/triton/_silu_mul_mxfp8_kernel.EX7667UHJZ.cubin"))),
    ("triton/_mxfp8_quant_kernel.X0AC786052.cubin",
     include_bytes!(concat!(env!("OUT_DIR"), "/prebuilt/ig-kernels/vendor/sglang-0.5.23/triton/_mxfp8_quant_kernel.X0AC786052.cubin"))),
    ("triton/_silu_mul_mxfp8_kernel.XCFAC6FC51.cubin",
     include_bytes!(concat!(env!("OUT_DIR"), "/prebuilt/ig-kernels/vendor/sglang-0.5.23/triton/_silu_mul_mxfp8_kernel.XCFAC6FC51.cubin"))),
    ("triton/_silu_mul_mxfp8_kernel.X2E414A8B8.cubin",
     include_bytes!(concat!(env!("OUT_DIR"), "/prebuilt/ig-kernels/vendor/sglang-0.5.23/triton/_silu_mul_mxfp8_kernel.X2E414A8B8.cubin"))),
];

/// Loaded MXFP8 producers plus the cuBLASLt handle and workspace of the block-scaled GEMM (R2 FP8 step 1).
pub struct Mx {
    ctx: *mut std::ffi::c_void,
}

impl Drop for Mx {
    fn drop(&mut self) {
        if !self.ctx.is_null() && !crate::fake::enabled() {
            unsafe { backend::mxh3_mx_close(self.ctx) };
        }
    }
}

impl Mx {
    /// `lt_workspace_bytes`: the cuBLASLt workspace torch gives scaled_mm in SGLang's process.
    pub fn open(device: i32, lt_workspace_bytes: i64) -> Result<Mx, String> {
        if !cfg!(all(feature = "sgl-kernels", not(ig_no_cuda))) && !crate::fake::enabled() {
            return Err(NO_BACKEND_REASON.to_string());
        }
        let images: Vec<*const std::ffi::c_void> = MX_IMAGES.iter().map(|(_, b)| b.as_ptr() as *const _).collect();
        let mut ctx = std::ptr::null_mut();
        call("mxh3_mx_open", |i, l| unsafe {
            backend::mxh3_mx_open(device, images.as_ptr(), images.len() as std::ffi::c_int, lt_workspace_bytes, &mut ctx, i, l)
        })?;
        Ok(Mx { ctx })
    }

    /// Bytes of the swizzled E8M0 scales of a `[rows, k]` operand (`_scale_numel`: rows padded to 128,
    /// scale columns to 4). Host arithmetic, mirrored from the glue.
    pub fn scale_bytes(rows: i64, k: i64) -> i64 {
        let cdiv = |a: i64, b: i64| (a + b - 1) / b;
        cdiv(rows, 128) * 128 * (cdiv(k / 32, 4) * 4)
    }

    /// `mxfp8_quantize_swizzled(x)`: x `[rows, k]` bf16 (row stride `stride_x`) -> `q` `[rows, k]` e4m3 and
    /// the swizzled scales `s` (zeroed once by the caller: SGLang zero-allocates them).
    #[allow(clippy::too_many_arguments)]
    pub fn quant(&self, stream: DevPtr, x: DevPtr, q: DevPtr, s: DevPtr, rows: i64, k: i64, stride_x: i64)
                 -> Result<(), String> {
        crate::launch::mx::quant("mx_quant", rows, k, stride_x)?;
        call("mx_quant", |i, l| unsafe { backend::mxh3_mx_quant(self.ctx, stream, x, q, s, rows, k, stride_x, i, l) })
    }

    /// `indexed_scale_shift_mxfp8_(x, shift, scale, idx, keep_bf16)`: modulate + quant; with `keep_bf16`
    /// the modulated bf16 rows are also written back into `x`.
    #[allow(clippy::too_many_arguments)]
    pub fn scale_shift(&self, stream: DevPtr, x: DevPtr, q: DevPtr, s: DevPtr, shift: DevPtr, scale: DevPtr, idx: DevPtr,
                       rows: i64, hidden: i64, strides: [i64; 4], keep_bf16: bool) -> Result<(), String> {
        crate::launch::mx::scale_shift("mx_scale_shift", rows, keep_bf16)?;
        call("mx_scale_shift", |i, l| unsafe {
            backend::mxh3_mx_scale_shift(self.ctx, stream, x, q, s, shift, scale, idx, rows, hidden, strides[0], strides[1],
                strides[2], strides[3], keep_bf16 as std::ffi::c_int, i, l)
        })
    }

    /// `silu_mul_mxfp8(x)`: x `[rows, 2n]` bf16 (gate | up, row stride `stride_row`) -> quantized
    /// `silu(gate) * up` (`q` `[rows, n]`, scales written by the kernel including the padding).
    #[allow(clippy::too_many_arguments)]
    pub fn silu_mul(&self, stream: DevPtr, x: DevPtr, q: DevPtr, s: DevPtr, rows: i64, n: i64, stride_row: i64)
                    -> Result<(), String> {
        crate::launch::mx::silu_mul("mx_silu_mul", rows, n, stride_row)?;
        call("mx_silu_mul", |i, l| unsafe { backend::mxh3_mx_silu_mul(self.ctx, stream, x, q, s, rows, n, stride_row, i, l) })
    }

    /// `mxfp8_scaled_mm`: out `[m, n]` bf16 = x `[m, k]` e4m3 @ w `[n, k]`^T e4m3 (+ bias `[n]` bf16, null for
    /// none), each with its swizzled block-32 E8M0 scales; torch scaled_mm's cuBLASLt descriptor, heuristic
    /// top-1. With `cfg` the executed algo's [ID, TILE, STAGES, CUSTOM_OPTION, CLUSTER_SHAPE, SPLITK_NUM].
    #[allow(clippy::too_many_arguments)]
    pub fn gemm(&self, stream: DevPtr, out: DevPtr, x: DevPtr, x_scale: DevPtr, w: DevPtr, w_scale: DevPtr, bias: DevPtr,
                m: i64, n: i64, k: i64, cfg: Option<&mut [i64; 6]>) -> Result<(), String> {
        let cfg = cfg.map_or(std::ptr::null_mut(), |c| c.as_mut_ptr());
        call("mx_gemm", |i, l| unsafe {
            backend::mxh3_mx_gemm(self.ctx, stream, out, x, x_scale, w, w_scale, bias, m, n, k, cfg, i, l)
        })
    }
}

/// R2 FP8 step 2: SGLang's per-tensor FP8 quantizer (`_per_tensor_quant_fp8_kernel`, aiter.py), one cubin per
/// Triton key of its `gen` argument, in the order `mxh3_fa8_open` expects (`kEntry` in
/// cuda/h3-sgl-fp8attn-glue.cpp): gen == 1, gen div16, gen any (vendor/sglang-0.5.23/triton/AOT-REPORT-ptfp8.json).
pub const FA8_IMAGES: [(&str, &[u8]); 3] = [
    ("triton/_per_tensor_quant_fp8_kernel.X45C2D74A4.cubin",
     include_bytes!(concat!(env!("OUT_DIR"), "/prebuilt/ig-kernels/vendor/sglang-0.5.23/triton/_per_tensor_quant_fp8_kernel.X45C2D74A4.cubin"))),
    ("triton/_per_tensor_quant_fp8_kernel.X4EE5C5507.cubin",
     include_bytes!(concat!(env!("OUT_DIR"), "/prebuilt/ig-kernels/vendor/sglang-0.5.23/triton/_per_tensor_quant_fp8_kernel.X4EE5C5507.cubin"))),
    ("triton/_per_tensor_quant_fp8_kernel.X551F49EC2.cubin",
     include_bytes!(concat!(env!("OUT_DIR"), "/prebuilt/ig-kernels/vendor/sglang-0.5.23/triton/_per_tensor_quant_fp8_kernel.X551F49EC2.cubin"))),
];

/// Loaded per-tensor FP8 quantizer with its barrier / amax scratch (R2 FP8 step 2). One context per stream.
pub struct Fa8 {
    ctx: *mut std::ffi::c_void,
}

impl Drop for Fa8 {
    fn drop(&mut self) {
        if !self.ctx.is_null() && !crate::fake::enabled() {
            unsafe { backend::mxh3_fa8_close(self.ctx) };
        }
    }
}

impl Fa8 {
    pub fn open(device: i32) -> Result<Fa8, String> {
        if !cfg!(all(feature = "sgl-kernels", not(ig_no_cuda))) && !crate::fake::enabled() {
            return Err(NO_BACKEND_REASON.to_string());
        }
        let images: Vec<*const std::ffi::c_void> = FA8_IMAGES.iter().map(|(_, b)| b.as_ptr() as *const _).collect();
        let mut ctx = std::ptr::null_mut();
        call("mxh3_fa8_open", |i, l| unsafe {
            backend::mxh3_fa8_open(device, images.as_ptr(), images.len() as std::ffi::c_int, &mut ctx, i, l)
        })?;
        Ok(Fa8 { ctx })
    }

    /// `_per_tensor_quant_fp8(x)`: x `[n]` bf16 contiguous -> y `[n]` e4m3, `scale[0]` = amax(|x|) / 448 (fp32,
    /// the descale the attention takes). n a multiple of 16, pointers 16-byte aligned.
    pub fn quant(&self, stream: DevPtr, x: DevPtr, y: DevPtr, scale: DevPtr, n: i64) -> Result<(), String> {
        crate::launch::fa8::quant("fa8_quant", n)?;
        call("fa8_quant", |i, l| unsafe { backend::mxh3_fa8_quant(self.ctx, stream, x, y, scale, n, i, l) })
    }

    /// R2 FP8 step 3: `dst[r, :width] = src[r * src_pitch, :width]` for `r < rows` (bytes), cudaMemcpy2DAsync.
    pub fn gather(&self, stream: DevPtr, src: DevPtr, src_pitch: i64, dst: DevPtr, width: i64, rows: i64)
        -> Result<(), String> {
        call("fa8_gather", |i, l| unsafe { backend::mxh3_fa8_gather(stream, src, src_pitch, dst, width, rows, i, l) })
    }
}

/// cuDNN FP8 SDPA forward on one segment (R2 FP8 step 2): e4m3 q/k/v sharing `qkv_stride`, bf16 `o`, dims and
/// strides in elements in [b, h, s, d] order; `scales` = device fp32 [descale_q, descale_k, descale_v,
/// descale_s, scale_s, scale_o]. Returns the cuDNN plan name.
#[allow(clippy::too_many_arguments)]
pub fn sdpa_fp8(stream: DevPtr, q: DevPtr, k: DevPtr, v: DevPtr, o: DevPtr, dims: [i64; 4], qkv_stride: [i64; 4],
                o_stride: [i64; 4], scale: f32, scales: [DevPtr; 6]) -> Result<String, String> {
    if !cfg!(all(feature = "sgl-kernels", not(ig_no_cuda))) {
        return Err(NO_BACKEND_REASON.to_string());
    }
    let mut plan = vec![0u8; 256];
    call("sdpa_fp8", |i, l| unsafe {
        backend::mxh3_sgl_sdpa_fp8(stream, q, k, v, o, dims[0], dims[1], dims[2], dims[3], qkv_stride.as_ptr(),
            o_stride.as_ptr(), scale, scales.as_ptr(), plan.as_mut_ptr() as *mut std::ffi::c_char,
            plan.len() as std::ffi::c_int, i, l)
    })?;
    let end = plan.iter().position(|&b| b == 0).unwrap_or(plan.len());
    Ok(String::from_utf8_lossy(&plan[..end]).into_owned())
}

/// The mxfp8 variant table of the glue, readable on the host (no device): which Triton specializations are
/// vendored. R3-1 varlen: the server refuses (HTTP 400) a prompt length whose block shapes have none, instead
/// of failing on the device.
pub mod mx_table {
    /// The glue's mxfp8 variant table (kVariants), parsed from its source: (family, entry, key, store_bf16,
    /// block_r). Key slots: 0 any, 1 div16, 2 one (Triton's int specialization).
    pub fn mx_variants() -> Vec<(String, String, Vec<u8>, i64, i64)> {
        let glue = include_str!("../cuda/h3-sgl-mxfp8-glue.cpp");
        let mut out = Vec::new();
        for line in glue.lines().map(str::trim).filter(|l| l.starts_with("{kQuant") || l.starts_with("{kScaleShift")
            || l.starts_with("{kSiluMul")) {
            let fam = line[1..line.find(',').unwrap()].to_string();
            let entry = line.split('"').nth(1).unwrap().to_string();
            let key_txt = &line[line.find("{k").unwrap() + 1..];
            let key_txt = &key_txt[key_txt.find('{').unwrap() + 1..key_txt.find('}').unwrap()];
            let key: Vec<u8> = key_txt.split(',').map(|t| match t.trim() { "kAny" => 0, "kDiv16" => 1, "kOne" => 2,
                other => panic!("key token {other}") }).collect();
            let tail: Vec<i64> = line[line.find('}').unwrap() + 2..].trim_end_matches("},").split(',')
                .map(|t| t.trim().parse().unwrap()).collect();
            // tail: n_ints, store_bf16, block_r, warps, shared
            assert_eq!(tail[0] as usize, key.len(), "{entry}: n_ints vs key length");
            out.push((fam, entry, key, tail[1], tail[2]));
        }
        out
    }

    pub fn spec(v: i64) -> u8 {
        if v == 1 { 2 } else if v % 16 == 0 { 1 } else { 0 }
    }

    pub fn mx_pick(table: &[(String, String, Vec<u8>, i64, i64)], fam: &str, ints: &[i64], store_bf16: i64, block_r: i64)
        -> Option<String> {
        table.iter().find(|(f, _, key, sb, br)| {
            f == fam && key.len() == ints.len() && (fam != "kScaleShift" || *sb == store_bf16)
                && (fam != "kSiluMul" || *br == block_r) && key.iter().zip(ints).all(|(k, &v)| *k == spec(v))
        }).map(|v| v.1.clone())
    }

    /// Whether every mxfp8 activation kernel a DiT block issues at `rows` own rows has a vendored
    /// specialization: out_proj input quant [rows, 7168] and fc2 input silu_mul [rows, 14336] (BLOCK_R 4 up to
    /// 1024 rows, else 16, as SGLang's launcher picks it); the scale/shift kernel's key has no row count.
    pub fn block_rows_covered(rows: i64) -> bool {
        let t = mx_variants();
        let (k, n) = (7168i64, 14336i64);
        let (gk, gn) = (k / 32, n / 32);
        let br = if rows <= 1024 { 4 } else { 16 };
        mx_pick(&t, "kQuant", &[rows, k, gk, (gk + 3) / 4, k], 0, 32).is_some()
            && mx_pick(&t, "kSiluMul", &[rows, n, gn, (gn + 3) / 4, 2 * n, 0], 0, br).is_some()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use super::mx_table::*;

    /// The kernel asset is not installed (no IG_MXH3_PREBUILT, as in public CI): the embedded
    /// images are empty placeholders, so the tests that check their bytes skip.
    fn asset_absent() -> bool {
        if cfg!(mxh3_no_prebuilt) {
            eprintln!("skipped: the mxh3 kernel asset is not installed (set IG_MXH3_PREBUILT)");
        }
        cfg!(mxh3_no_prebuilt)
    }

    fn find(hay: &[u8], needle: &[u8]) -> bool {
        hay.windows(needle.len()).any(|w| w == needle)
    }

    #[test]
    fn a2_encoder_knobs_are_in_the_conv_glue_table_and_gn_scratch_is_four_f32_arrays() {
        // R3 G2 A2: every knob name of the 19 encoder plans (conv-ledger-a2.json) must be accepted by the glue.
        let glue = include_str!("../cuda/h3-cudnn-conv.cpp");
        let table = &glue[glue.find("const KnobName kKnobs[] = {").expect("kKnobs")..];
        let table = &table[..table.find("};").expect("end of kKnobs")];
        for name in ["LDGA", "LDGC", "CTA_COUNT", "SPLIT_K_SLC", "TILE_CGA_N", "STAGES", "TILEK", "TILE_SIZE",
                     "STREAM_K", "TILE_CGA_M", "TILE_M", "TILE_N", "WORKSPACE"] {
            assert!(table.contains(&format!("{{\"{name}\", CUDNN_KNOB_TYPE_{name}}}")), "{name} not in kKnobs");
        }
        assert!(glue.contains("CUDNN_KNOB_TYPE_LDGA == 6 && CUDNN_KNOB_TYPE_LDGC == 22 && CUDNN_KNOB_TYPE_CTA_COUNT == 37"));
        // n*g mean + n*g rstd + n*c a + n*c b, f32
        assert_eq!(dec::group_norm_scratch_bytes(1, 128, 32), (32 + 32 + 128 + 128) * 4);
        assert_eq!(dec::group_norm_scratch_bytes(2, 1024, 32), (64 + 64 + 2048 + 2048) * 4);
        // P-TILE: the shared tile-assembly kernel takes up to 12 tiles per axis.
        assert!(include_str!("../cuda/h3-aten-decode.cu").contains("constexpr int kMaxTileAxis = 12;"));
    }

    #[test]
    fn rope_table_splits_rows_at_the_grid_y_limit() {
        // the two launches with a shape-dependent gridDim.y (h3-aten-kernels.cu) are the ones guarded
        let glue = include_str!("../cuda/h3-aten-kernels.cu");
        assert!(glue.contains("const dim3 grid((3 * nf + 127) / 128, rows, 1);") && glue.contains("const int r = blockIdx.y;"));
        assert!(glue.contains("const dim3 grid((half + 127) / 128, m, 1);"));
        assert_eq!(aten::rope_table_chunks(1), vec![(0, 1)]);
        assert_eq!(aten::rope_table_chunks(65535), vec![(0, 65535)]);
        assert_eq!(aten::rope_table_chunks(65536), vec![(0, 65535), (65535, 1)]);
        assert_eq!(aten::rope_table_chunks(131070), vec![(0, 65535), (65535, 65535)]);
        assert_eq!(aten::rope_table_chunks(131071), vec![(0, 65535), (65535, 65535), (131070, 1)]);
        for rows in [1, 65534, 65535, 65536, 67160, 131070, 131071, 170000] {
            let c = aten::rope_table_chunks(rows);
            assert_eq!(c.iter().map(|x| x.1 as i64).sum::<i64>(), rows as i64, "{rows}");
            assert!(c.windows(2).all(|w| w[0].0 + w[0].1 as i64 == w[1].0), "{rows}: contiguous");
            assert!(c.iter().all(|x| x.1 >= 1 && x.1 as i64 <= aten::GRID_YZ_MAX), "{rows}");
            assert_eq!(c.len() == 1, rows as i64 <= aten::GRID_YZ_MAX, "{rows}: one launch iff it fits");
        }
        assert_eq!(aten::rope_table_chunks(67160), vec![(0, 65535), (65535, 1625)]);
        let c = aten::rope_table_chunks(170000);
        assert_eq!(c, vec![(0, 65535), (65535, 65535), (131070, 38930)]);
        assert_eq!(c.iter().map(|x| x.1 as i64).sum::<i64>(), 170000);
        aten::grid_yz_check("aten rope table", "rope_table", 65535, 1).unwrap();
        assert_eq!(aten::grid_yz_check("aten rope table", "rope_table", 67160, 1).unwrap_err(),
                   "aten rope table: rope_table: invalid argument (gridDim.y 67160, gridDim.z 1 outside 1..65535)");
        // the pieces land where one launch would write: row r at pos + 12 r bytes, out + 12 nf r bytes
        let (pos, out) = (0x1000usize as DevPtr, 0x10_0000usize as DevPtr);
        for (r0, _) in c {
            assert_eq!(pos.wrapping_byte_add((r0 * 3 * 4) as usize) as usize, 0x1000 + 12 * r0 as usize);
            assert_eq!(out.wrapping_byte_add((r0 * 6 * 32 * 2) as usize) as usize, 0x10_0000 + 12 * 32 * r0 as usize);
        }
    }

    #[test]
    fn conv_knob_and_group_norm_checks_copy_the_glue() {
        // CONV_KNOBS is kKnobs, in order
        let glue = include_str!("../cuda/h3-cudnn-conv.cpp");
        let table = &glue[glue.find("const KnobName kKnobs[] = {").expect("kKnobs")..];
        let table = &table[..table.find("};").expect("end of kKnobs")];
        let names: Vec<&str> = table.split("{\"").skip(1).map(|t| &t[..t.find('"').expect("name")]).collect();
        assert_eq!(names, dec::CONV_KNOBS);
        for k in dec::CONV_KNOBS {
            assert!(table.contains(&format!("{{\"{k}\", CUDNN_KNOB_TYPE_{k}}}")), "{k}");
        }
        assert!(glue.contains("err = \"unknown knob '\" + name + \"'\";") && glue.contains("err = \"bad knob '\" + item + \"'\";")
                && glue.contains("set_info(info, len, \"conv: \" + err);"));
        dec::conv_knobs_check("").unwrap();
        dec::conv_knobs_check("CTA_COUNT=1,SPLIT_K_SLC=1,STREAM_K=0,TILEK=2,TILE_CGA_M=2,TILE_CGA_N=1,TILE_M=4,TILE_N=3,LDGA=-1").unwrap();
        // R3 G8a: engine 41's knobs of the small reference-image tiles are in the table
        dec::conv_knobs_check("IDX_MODE=0,LDGC=0,REDUCTION_MODE=0,SPECFILT=0,SPLIT_K_BUF=11,SPLIT_K_SLC=22,STAGES=4,TILEK=1,TILE_SIZE=8")
            .unwrap();
        assert!(glue.contains("CUDNN_KNOB_TYPE_SPLIT_K_BUF == 12 && CUDNN_KNOB_TYPE_REDUCTION_MODE == 15"));
        assert_eq!(dec::conv_knobs_check("IDX_MODE=0,SWIZZLE=1").unwrap_err(), "cudnn conv: conv: unknown knob 'SWIZZLE'");
        assert_eq!(dec::conv_knobs_check("TILEK").unwrap_err(), "cudnn conv: conv: bad knob 'TILEK'");
        // group_norm_check: the glue's texts, in the glue's order
        let gn = include_str!("../cuda/h3-aten-vae-enc.cu");
        // D * HxW < 512 runs (ATen's 32-thread launch of the same kernel, R3 G8a)
        for (args, what) in [((1, 128, 128, 32), None), ((1, 128, 64, 32), None), ((1, 512, 16, 32), None), ((1, 512, 4, 32), None),
                             ((1, 512, 32, 32), None),
                             ((5, 512, 1, 32), Some("hxw == 1 takes ATen's GroupNorm1dForward (not replicated)")),
                             ((1, 100, 64, 32), Some("bad shape (n, c, hxw, groups > 0 and c % groups == 0)")),
                             ((5, 1024, 1 << 19, 32), Some("tensor too large for the 32-bit iterator path"))] {
            let r = dec::group_norm_check(args.0, args.1, args.2, args.3);
            match what {
                None => r.unwrap(),
                Some(w) => {
                    assert_eq!(r.unwrap_err(), format!("group_norm_f32: group_norm_f32: {w}"));
                    assert!(gn.contains(&format!("\"group_norm_f32: {w}\"")), "{w}");
                }
            }
        }
        assert!(gn.contains("const int moments_threads = d * hxw < kCUDABlockReduceNumThreads ? 32 : kCUDABlockReduceNumThreads;")
                && gn.contains("<<<static_cast<unsigned>(n * groups), moments_threads, 0, s>>>")
                && gn.contains("if (blockDim.x <= C10_WARP_SIZE) {") && !gn.contains("WarpReduce branch (not replicated)"));
    }

    /// tile_assemble_f32_kernel (h3-aten-decode.cu) on the CPU, no axis limit: blend_rn = k * rcp_rn(n), then
    /// a * (1 - w) + b * w, each op rounded once (f32 IEEE round-to-nearest, as the __*_rn intrinsics).
    #[allow(clippy::too_many_arguments)]
    fn ref_tile_assemble(tiles: &[f32], tile: (i32, i32), y0: &[i32], x0: &[i32], yov: &[i32], xov: &[i32],
                         slot: &[i64], planes: usize) -> Vec<f32> {
        let (rows, cols) = (y0.len(), x0.len());
        let (th, tw) = (tile.0 as usize, tile.1 as usize);
        let (oh, ow) = (y0[rows - 1] as usize + th, x0[cols - 1] as usize + tw);
        let blend = |a: f32, b: f32, k: usize, n: usize| -> f32 {
            let w = (k as f32) * (1.0f32 / n as f32);
            a * (1.0f32 - w) + b * w
        };
        let mut out = vec![0f32; planes * oh * ow];
        for pl in 0..planes {
            for y in 0..oh {
                for x in 0..ow {
                    let (mut i, mut j) = (0, 0);
                    while i + 1 < rows && y0[i + 1] as usize <= y { i += 1; }
                    while j + 1 < cols && x0[j + 1] as usize <= x { j += 1; }
                    let (ty, tx) = (y - y0[i] as usize, x - x0[j] as usize);
                    let t = |ii: usize, jj: usize, yy: usize, xx: usize| {
                        tiles[slot[ii * cols + jj] as usize + pl * th * tw + yy * tw + xx]
                    };
                    let mut v = t(i, j, ty, tx);
                    if i > 0 {
                        let ey = (yov[i - 1] as usize).min(th);
                        if ty < ey { v = blend(t(i - 1, j, th - ey + ty, tx), v, ty, ey); }
                    }
                    if j > 0 {
                        let ex = (xov[j - 1] as usize).min(tw);
                        if tx < ex { v = blend(t(i, j - 1, ty, tw - ex + tx), v, tx, ex); }
                    }
                    out[(pl * oh + y) * ow + x] = v;
                }
            }
        }
        out
    }

    /// `dec::tile_assemble_blocked_f32` on the CPU with `own` owned tiles per block (blocks executed by the
    /// reference kernel above, owned parts copied plane by plane as copy_rows does).
    #[allow(clippy::too_many_arguments)]
    fn ref_blocked(tiles: &[f32], tile: (i32, i32), y0: &[i32], x0: &[i32], yov: &[i32], xov: &[i32], slot: &[i64],
                   planes: usize, own: usize) -> Vec<f32> {
        let (oh, ow) = ((y0[y0.len() - 1] + tile.0) as usize, (x0[x0.len() - 1] + tile.1) as usize);
        let mut out = vec![f32::NAN; planes * oh * ow];
        for b in dec::tile_blocks(tile, y0, x0, yov, xov, slot, own).unwrap() {
            if b.y0.len() <= dec::TILE_AXIS_MAX && b.x0.len() <= dec::TILE_AXIS_MAX {
                dec::tile_grid_check(tile, &b.y0, &b.x0, &b.yov, &b.xov, &b.slot).unwrap();
            }
            let tmp = ref_tile_assemble(tiles, tile, &b.y0, &b.x0, &b.yov, &b.xov, &b.slot, planes);
            assert_eq!(tmp.len(), planes * b.out_h * b.out_w);
            for p in 0..planes {
                for r in 0..b.yb - b.ya {
                    for c in 0..b.xb - b.xa {
                        let d = &mut out[(p * oh + b.dy + r) * ow + b.dx + c];
                        assert!(d.is_nan(), "output written twice at plane {p} ({}, {})", b.dy + r, b.dx + c);
                        *d = tmp[(p * b.out_h + b.ya + r) * b.out_w + b.xa + c];
                    }
                }
            }
        }
        out
    }

    /// A grid of `n` tiles of length `t` along one axis with the given overlaps (cycled; the last may differ).
    fn axis(n: usize, t: i32, ov: &[i32], last_ov: i32) -> (Vec<i32>, Vec<i32>) {
        let o: Vec<i32> = (0..n.saturating_sub(1)).map(|i| if i + 2 == n { last_ov } else { ov[i % ov.len()] }).collect();
        let mut s = vec![0i32];
        for i in 0..n - 1 { s.push(s[i] + t - o[i]); }
        (s, o)
    }

    fn lcg_tiles(n: usize, seed: u64) -> Vec<f32> {
        let mut x = seed;
        (0..n).map(|_| {
            x = x.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((x >> 40) as f32 / (1u64 << 24) as f32) * 8.0 - 4.0
        }).collect()
    }

    /// K2: the blocked assembly is the single call bit for bit. Grids of up to 12 tiles per
    /// axis forced through blocks of every size against the single call (the path `tile_assemble_blocked_f32`
    /// keeps for them); grids beyond 12 against the full-grid reference; halo seams, partial last blocks,
    /// differing last overlaps, gathered (permuted) slots and several planes covered.
    #[test]
    fn blocked_tile_assembly_is_the_single_call_bit_for_bit() {
        let bits = |v: &[f32]| v.iter().map(|f| f.to_bits()).collect::<Vec<u32>>();
        let cases: &[(usize, usize, i32, i32, &[i32], i32, &[i32], i32, usize)] = &[
            // rows, cols, tile_h, tile_w, y overlaps, last y overlap, x overlaps, last x overlap, planes
            (1, 1, 6, 5, &[2], 2, &[2], 2, 2),
            (5, 7, 8, 8, &[2], 3, &[2, 3], 1, 3),
            (12, 12, 7, 9, &[3], 5, &[4], 2, 2),
            (11, 43, 8, 8, &[2], 6, &[2], 4, 2),
            (43, 11, 6, 7, &[3, 2], 1, &[1], 5, 1),
            (13, 25, 5, 5, &[2], 4, &[3], 0, 2),
        ];
        for (ci, &(rows, cols, th, tw, yo, ly, xo, lx, planes)) in cases.iter().enumerate() {
            let (y0, yov) = axis(rows, th, yo, ly);
            let (x0, xov) = axis(cols, tw, xo, lx);
            let n = rows * cols;
            let per = planes * (th * tw) as usize;
            // gathered order as sgl_vae_enc's all_gather leaves it (k -> (k % 8) * tasks + k / 8)
            let tasks = n.div_ceil(8);
            let slot: Vec<i64> = (0..n).map(|k| (((k % 8) * tasks + k / 8) * per) as i64).collect();
            let tiles = lcg_tiles(8 * tasks * per, 17 + ci as u64);
            let full = ref_tile_assemble(&tiles, (th, tw), &y0, &x0, &yov, &xov, &slot, planes);
            if rows <= dec::TILE_AXIS_MAX && cols <= dec::TILE_AXIS_MAX {
                dec::tile_grid_check((th, tw), &y0, &x0, &yov, &xov, &slot).unwrap();
                for own in 1..dec::TILE_AXIS_MAX {
                    let b = ref_blocked(&tiles, (th, tw), &y0, &x0, &yov, &xov, &slot, planes, own);
                    assert_eq!(bits(&b), bits(&full), "case {ci} own {own}");
                }
            } else {
                assert_eq!(dec::tile_grid_check((th, tw), &y0, &x0, &yov, &xov, &slot).unwrap_err(),
                           "tile_assemble: tile_assemble: grid outside 1..12");
                let b = ref_blocked(&tiles, (th, tw), &y0, &x0, &yov, &xov, &slot, planes, dec::TILE_AXIS_MAX - 1);
                assert_eq!(bits(&b), bits(&full), "case {ci}");
                // and with smaller blocks (more seams)
                let b = ref_blocked(&tiles, (th, tw), &y0, &x0, &yov, &xov, &slot, planes, 4);
                assert_eq!(bits(&b), bits(&full), "case {ci} own 4");
            }
        }
        // the Rust copies of the kernel's other checks (texts as the glue reports them)
        let (y0, yov) = axis(3, 8, &[2], 2);
        let (x0, xov) = axis(2, 8, &[2], 2);
        let slot = vec![0i64; 6];
        assert_eq!(dec::tile_grid_check((8, 8), &y0, &x0, &[3, 2], &xov, &slot).unwrap_err(),
                   "tile_assemble: tile_assemble: row starts and overlaps disagree");
        assert_eq!(dec::tile_grid_check((8, 8), &y0, &x0, &yov, &[1], &slot).unwrap_err(),
                   "tile_assemble: tile_assemble: column starts and overlaps disagree");
        let shifted: Vec<i32> = y0.iter().map(|v| v + 1).collect();
        assert_eq!(dec::tile_grid_check((8, 8), &shifted, &x0, &yov, &xov, &slot).unwrap_err(),
                   "tile_assemble: tile_assemble: first tile must start at 0");
        assert_eq!(dec::tile_grid_check((8, 8), &y0, &x0, &yov, &xov, &slot[..5]).unwrap_err(),
                   "tile_assemble: grid arrays disagree");
    }

    #[test]
    fn fa8_images_follow_the_glue_order_and_hold_the_sglang_kernel() {
        if asset_absent() {
            return;
        }
        let glue = include_str!("../cuda/h3-sgl-fp8attn-glue.cpp");
        let line = glue.lines().find(|l| l.contains("kEntry[] = {")).expect("kEntry");
        let entries: Vec<&str> = line.split('"').skip(1).step_by(2).collect();
        assert_eq!(entries.len(), FA8_IMAGES.len());
        for ((name, bytes), entry) in FA8_IMAGES.iter().zip(&entries) {
            assert!(name.contains(entry), "{name} vs {entry}");
            assert_eq!(&bytes[..4], b"\x7fELF");
            assert!(find(bytes, b"_per_tensor_quant_fp8_kernel"), "{name}");
        }
        // gen's Triton key order in the glue: ==1, div16, any.
        assert!(glue.contains("gen == 1 ? kGenOne : (gen % 16 == 0 ? kGenDiv16 : kGenAny)"));
    }

    #[test]
    fn block_rows_coverage_follows_the_vendored_table() {
        // R3-1 varlen: the block rows of prompts 1..512 tokens are 4720..4784 in steps of 8; silu_mul BLOCK_R 16
        // has HWWA5REFBT for multiples of 16 and X2E414A8B8 (J4) for the others.
        for rows in (4720..=4784).step_by(8) {
            assert!(block_rows_covered(rows), "rows {rows}");
        }
        let t = mx_variants();
        let silu = |rows: i64| mx_pick(&t, "kSiluMul", &[rows, 14336, 448, 112, 28672, 0], 0, 16).unwrap();
        assert_eq!(silu(4720), "HWWA5REFBT");
        assert_eq!(silu(4728), "X2E414A8B8");
    }

    #[test]
    fn every_mxfp8_shape_the_model_issues_has_a_vendored_specialization() {
        let t = mx_variants();
        assert_eq!(t.len(), MX_IMAGES.len(), "one table row per image, in image order");
        for ((_, entry, ..), (name, _)) in t.iter().zip(MX_IMAGES.iter()) {
            assert!(name.contains(entry.as_str()), "table row {entry} vs image {name}");
        }
        let quant = |rows: i64, k: i64| {
            let ng = k / 32;
            mx_pick(&t, "kQuant", &[rows, k, ng, (ng + 3) / 4, k], 0, 32)
                .unwrap_or_else(|| panic!("no quant specialization for rows {rows} k {k}"))
        };
        let silu = |rows: i64, n: i64| {
            let ng = n / 32;
            let br = if rows <= 1024 { 4 } else { 16 };
            mx_pick(&t, "kSiluMul", &[rows, n, ng, (ng + 3) / 4, 2 * n, 0], 0, br)
                .unwrap_or_else(|| panic!("no silu_mul specialization for rows {rows} n {n}"))
        };
        // weights at load ([n, k] of every quantized linear: blocks, refiner, condition_proj, final AdaLN)
        for (n, k) in [(96768, 2688), (21504, 5376), (5376, 7168), (28672, 5376), (5376, 14336), (5376, 5120),
                       (10752, 2688)] {
            quant(n, k);
        }
        // block activations: AdaLN / final AdaLN (1 or 2 unique timesteps), out_proj, fc2 (4720 own rows)
        for m in [1, 2] {
            quant(m, 2688);
        }
        quant(4720, 7168);
        silu(4720, 14336);
        for keep in [1, 0] {
            let hs = 5376;
            assert!(mx_pick(&t, "kScaleShift", &[hs, hs / 32, (hs / 32 + 3) / 4, hs, 6 * hs, 6 * hs, 1], keep, 0)
                .is_some(), "scale_shift keep_bf16 {keep}");
        }
        // refiner: every prompt length the server accepts (MAX_TEXT 512 rows)
        for r in 1..=512 {
            for k in [5120, 5376, 7168] {
                quant(r, k);
            }
            silu(r, 14336);
        }
    }

    #[test]
    fn mx_images_carry_their_kernel_symbols() {
        if asset_absent() {
            return;
        }
        for (name, bytes) in MX_IMAGES {
            let sym = ["_mxfp8_quant_kernel", "_indexed_scale_shift_mxfp8_kernel", "_silu_mul_mxfp8_kernel"]
                .into_iter().find(|s| name.contains(s)).expect("family");
            assert!(find(bytes, sym.as_bytes()), "{name} lacks {sym}");
        }
        assert_eq!(Mx::scale_bytes(4720, 5376), 4736 * 168);
        assert_eq!(Mx::scale_bytes(2, 7168), 128 * 224);
        assert_eq!(Mx::scale_bytes(4720, 14336), 4736 * 448);
    }

    #[test]
    fn mean_config_matches_reduce_cuh_for_the_encoder_shapes() {
        // Worked by hand from Reduce.cuh setReduceConfig (vectorize_input, 512 threads max).
        let cases = [((1, 5120), (512, 1)), ((2, 5120), (256, 2)), ((3, 5120), (256, 2)), ((4, 5120), (128, 4)),
                     ((15, 5120), (64, 8)), ((16, 5120), (32, 16)), ((512, 5120), (32, 16)), ((8, 128), (32, 8)),
                     ((16, 128), (32, 16)), ((4096, 128), (32, 16)), ((1, 128), (32, 1)), ((2, 128), (32, 2))];
        for ((rows, n), want) in cases {
            assert_eq!(aten::mean_lastdim_config_host(rows, n), Some(want), "rows {rows} n {n}");
        }
        for rows in 1..=512 {
            assert!(aten::mean_lastdim_config_host(rows, 5120).is_some(), "rows {rows} n 5120");
            assert!(aten::mean_lastdim_config_host(rows * 8, 128).is_some(), "rows {rows} n 128 (q)");
            assert!(aten::mean_lastdim_config_host(rows, 128).is_some(), "rows {rows} n 128 (k)");
        }
    }

    #[test]
    fn open_refuses_by_name_without_a_backend() {
        if !cfg!(all(feature = "sgl-kernels", not(ig_no_cuda))) {
            assert_eq!(Sgl::open(0).err().as_deref(), Some(NO_BACKEND_REASON));
        }
    }

    #[test]
    fn every_image_is_an_elf_cubin_carrying_its_symbol() {
        if asset_absent() {
            return;
        }
        for ((name, image), symbol) in IMAGES.iter().zip(SYMBOLS.iter()) {
            assert_eq!(&image[..4], b"\x7fELF", "{name} is not an ELF cubin");
            assert!(find(image, symbol.as_bytes()), "{name} lacks symbol {symbol}");
        }
    }

    #[test]
    fn glue_looks_up_the_same_symbols() {
        let glue = include_str!("../cuda/h3-sgl-glue.cpp");
        // The glue splits long names across adjacent string literals; compare with literal joins removed.
        let joined: String = glue.replace("\"\n    \"", "");
        for symbol in SYMBOLS {
            assert!(joined.contains(symbol), "glue does not look up {symbol}");
        }
    }

    #[test]
    fn vendored_images_match_the_provenance_table() {
        if asset_absent() {
            return;
        }
        let table = include_str!("../vendor/sglang-0.5.23/PROVENANCE.md");
        for (name, image) in IMAGES {
            let row = table.lines().find(|l| l.contains(name)).unwrap_or_else(|| panic!("{name} not in PROVENANCE"));
            assert!(row.contains(&sha256_hex(image)), "{name}: sha256 differs from PROVENANCE.md");
        }
    }

    #[test]
    fn vae_images_match_the_provenance_table() {
        if asset_absent() {
            return;
        }
        let table = include_str!("../vendor/sglang-0.5.23/PROVENANCE.md");
        for (image, symbol) in super::vae::IMAGES {
            assert!(table.contains(&sha256_hex(image)), "vae image of {symbol}: sha256 not in PROVENANCE.md");
        }
    }

    #[test]
    fn audio_bmm_outer_cubin_is_the_pinned_one() {
        if asset_absent() {
            return;
        }
        let image = super::aenc::BMM_OUTER_CUBIN;
        assert_eq!(&image[..4], b"\x7fELF");
        assert_eq!(sha256_hex(image), "5b602865076db12e3f04d2444f2111c16bf3b5d33c73302569b8528682330c1c");
        let prov = include_str!("../vendor/torch-2.14.1-triton/PROVENANCE.md");
        assert!(prov.contains("5b602865076db12e3f04d2444f2111c16bf3b5d33c73302569b8528682330c1c"));
        assert!(find(image, b"_bmm_outer_product_kernel"));
        let glue = include_str!("../cuda/h3-nnc-glue.cpp");
        assert!(glue.contains("\"_bmm_outer_product_kernel\""));
    }

    // Minimal SHA-256 (FIPS 180-4) so the check needs no crate.
    fn sha256_hex(data: &[u8]) -> String {
        const K: [u32; 64] = [
            0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
            0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
            0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
            0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
            0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
            0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
            0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
            0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
        ];
        let mut h: [u32; 8] =
            [0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19];
        let mut msg = data.to_vec();
        let bits = (data.len() as u64) * 8;
        msg.push(0x80);
        while msg.len() % 64 != 56 {
            msg.push(0);
        }
        msg.extend_from_slice(&bits.to_be_bytes());
        for chunk in msg.chunks(64) {
            let mut w = [0u32; 64];
            for i in 0..16 {
                w[i] = u32::from_be_bytes([chunk[4 * i], chunk[4 * i + 1], chunk[4 * i + 2], chunk[4 * i + 3]]);
            }
            for i in 16..64 {
                let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
                let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
                w[i] = w[i - 16].wrapping_add(s0).wrapping_add(w[i - 7]).wrapping_add(s1);
            }
            let mut v = h;
            for i in 0..64 {
                let s1 = v[4].rotate_right(6) ^ v[4].rotate_right(11) ^ v[4].rotate_right(25);
                let ch = (v[4] & v[5]) ^ (!v[4] & v[6]);
                let t1 = v[7].wrapping_add(s1).wrapping_add(ch).wrapping_add(K[i]).wrapping_add(w[i]);
                let s0 = v[0].rotate_right(2) ^ v[0].rotate_right(13) ^ v[0].rotate_right(22);
                let maj = (v[0] & v[1]) ^ (v[0] & v[2]) ^ (v[1] & v[2]);
                let t2 = s0.wrapping_add(maj);
                v = [t1.wrapping_add(t2), v[0], v[1], v[2], v[3].wrapping_add(t1), v[4], v[5], v[6]];
            }
            for i in 0..8 {
                h[i] = h[i].wrapping_add(v[i]);
            }
        }
        h.iter().map(|x| format!("{x:08x}")).collect()
    }
}

/// R1 S3b decode: cuDNN convolution replay, torch's NNC snakebeta, and the ATen-semantics decode
/// kernels (cuda/h3-cudnn-conv.cpp, h3-nnc-glue.cpp, h3-aten-decode.cu).
pub mod dec {
    use super::{backend, call, DevPtr};
    use std::ffi::{c_char, c_int, CString};

    /// NNC's snakebeta CUBIN (vendor/torch-2.14.1-nnc/PROVENANCE.md).
    pub const SNAKEBETA_CUBIN: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/prebuilt/ig-kernels/vendor/torch-2.14.1-nnc/snakebeta.cubin"));

    /// `Conv::dtype` code of bf16 tensors (= CUDNN_DATA_BFLOAT16; compute stays float as torch's Conv_v8 sets
    /// it). R3 G2 A1: the vision patch-embed Conv3d.
    pub const CONV_BF16: i32 = 9;
    /// `Conv::dtype` codes of the S3b decode convolutions (CUDNN_DATA_FLOAT / CUDNN_DATA_HALF).
    pub const CONV_F32: i32 = 0;
    pub const CONV_F16: i32 = 2;

    /// One convolution as the cuDNN ledger recorded it: op 0 forward / 1 backward-data, dtype 0 f32 /
    /// 2 f16 / 9 bf16 ([`CONV_BF16`]), dims and strides in elements, `knobs` as "NAME=v,...". Returns the plan tag.
    pub struct Conv<'a> {
        pub op: i32,
        pub dtype: i32,
        pub x: (&'a [i64], &'a [i64]),
        pub w: (&'a [i64], &'a [i64]),
        pub y: (&'a [i64], &'a [i64]),
        pub pad: &'a [i64],
        pub stride: &'a [i64],
        pub dilation: &'a [i64],
        pub engine: i64,
        pub knobs: &'a str,
    }

    /// The knob names `parse_knobs` of h3-cudnn-conv.cpp accepts (its kKnobs table, in order; a test keeps the two
    /// equal). FAKE-SKIP-CHECKS A25 / A26: the Rust copy of the glue's knob check, so the fake device refuses too.
    pub const CONV_KNOBS: &[&str] = &["TILE_SIZE", "USE_TEX", "WORKSPACE", "KERNEL_CFG", "SPLIT_K", "TILE_M", "TILE_N",
                                      "STREAM_K", "TILE_CGA_M", "TILEK", "STAGES", "IDX_MODE", "SPECFILT", "LDGA",
                                      "LDGC", "CTA_COUNT", "SPLIT_K_SLC", "TILE_CGA_N", "SPLIT_K_BUF",
                                      "REDUCTION_MODE"];

    /// `parse_knobs` (h3-cudnn-conv.cpp) on the host: the same refusals with the same text as [`conv`] reports them.
    pub fn conv_knobs_check(knobs: &str) -> Result<(), String> {
        for item in knobs.split(',').filter(|i| !i.is_empty()) {
            let Some((name, value)) = item.split_once('=') else {
                return Err(format!("cudnn conv: conv: bad knob '{item}'"));
            };
            if value.parse::<i64>().is_err() {
                return Err(format!("cudnn conv: conv: bad knob '{item}'"));
            }
            if !CONV_KNOBS.contains(&name) {
                return Err(format!("cudnn conv: conv: unknown knob '{name}'"));
            }
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn conv(s: DevPtr, c: &Conv, x: DevPtr, w: DevPtr, y: DevPtr, ws: DevPtr, ws_bytes: i64)
                -> Result<(String, i64), String> {
        conv_knobs_check(c.knobs)?;
        let nd = c.x.0.len() as c_int;
        let knobs = CString::new(c.knobs).map_err(|e| e.to_string())?;
        let mut plan = vec![0 as c_char; 256];
        let mut need = 0i64;
        call("cudnn conv", |i, l| unsafe {
            backend::mxh3_cudnn_conv(s, c.op, c.dtype, nd, c.x.0.as_ptr(), c.x.1.as_ptr(), c.w.0.as_ptr(), c.w.1.as_ptr(),
                                     c.y.0.as_ptr(), c.y.1.as_ptr(), c.pad.as_ptr(), c.stride.as_ptr(),
                                     c.dilation.as_ptr(), 32, c.engine, knobs.as_ptr(), x, w, y, ws, ws_bytes,
                                     &mut need, plan.as_mut_ptr(), plan.len() as c_int, i, l)
        })?;
        let tag = unsafe { std::ffi::CStr::from_ptr(plan.as_ptr()) }.to_string_lossy().into_owned();
        Ok((tag, need))
    }
    #[allow(clippy::too_many_arguments)]
    pub fn snakebeta(s: DevPtr, x: DevPtr, alpha: DevPtr, beta: DevPtr, out: DevPtr, batch: i64, channels: i64,
                     len: i64, x_stride: i64) -> Result<(), String> {
        crate::launch::nnc::snakebeta("nnc snakebeta", batch, channels, len)?;
        call("nnc snakebeta", |i, l| unsafe {
            backend::mxh3_nnc_snakebeta(SNAKEBETA_CUBIN.as_ptr().cast(), s, x, alpha, beta, out, batch, channels, len,
                                        x_stride, i, l)
        })
    }
    pub fn weight_norm(s: DevPtr, w: DevPtr, v: DevPtr, g: DevPtr, rows: i64, row_size: i64) -> Result<(), String> {
        crate::launch::dec::weight_norm("weight_norm", rows, row_size)?;
        call("weight_norm", |i, l| unsafe { backend::mxh3_dec_weight_norm_f32(s, w, v, g, rows, row_size, i, l) })
    }
    #[allow(clippy::too_many_arguments)]
    pub fn replication_pad1d(s: DevPtr, out: DevPtr, input: DevPtr, planes: i64, in_len: i64, in_stride: i64,
                             pad_l: i32, pad_r: i32) -> Result<(), String> {
        crate::launch::dec::elementwise("replication_pad1d", "replication_pad1d",
            in_len.saturating_add(pad_l as i64 + pad_r as i64).saturating_mul(planes))?;
        call("replication_pad1d", |i, l| unsafe {
            backend::mxh3_dec_replication_pad1d_f32(s, out, input, planes, in_len, in_stride, pad_l, pad_r, i, l)
        })
    }
    #[allow(clippy::too_many_arguments)]
    pub fn depthwise_conv1d(s: DevPtr, out: DevPtr, input: DevPtr, w: DevPtr, batch: i64, channels: i64, in_w: i64,
                            k: i64, stride: i64) -> Result<(), String> {
        crate::launch::dec::depthwise_conv1d("depthwise_conv1d", batch, channels, in_w, k, stride)?;
        call("depthwise_conv1d", |i, l| unsafe {
            backend::mxh3_dec_depthwise_conv1d_f32(s, out, input, w, batch, channels, in_w, k, stride, i, l)
        })
    }
    pub fn add_channel(s: DevPtr, y: DevPtr, x: DevPtr, b: DevPtr, total: i64, channels: i64, len: i64)
                       -> Result<(), String> {
        crate::launch::dec::elementwise("add_channel", "add_channel", total)?;
        call("add_channel", |i, l| unsafe { backend::mxh3_dec_add_channel_f32(s, y, x, b, total, channels, len, i, l) })
    }
    pub fn add_channel_f16(s: DevPtr, y: DevPtr, x: DevPtr, b: DevPtr, total: i64, channels: i64, len: i64)
                           -> Result<(), String> {
        crate::launch::dec::elementwise("add_channel_f16", "add_channel_f16", total)?;
        call("add_channel_f16", |i, l| unsafe { backend::mxh3_dec_add_channel_f16(s, y, x, b, total, channels, len, i, l) })
    }
    pub fn mul_scalar(s: DevPtr, y: DevPtr, x: DevPtr, n: i64, k: f32) -> Result<(), String> {
        crate::launch::dec::elementwise("mul_scalar", "mul_scalar", n)?;
        call("mul_scalar", |i, l| unsafe { backend::mxh3_dec_mul_scalar_f32(s, y, x, n, k, i, l) })
    }
    pub fn add(s: DevPtr, y: DevPtr, a: DevPtr, b: DevPtr, n: i64) -> Result<(), String> {
        crate::launch::dec::elementwise("add", "add", n)?;
        call("add", |i, l| unsafe { backend::mxh3_dec_add_f32(s, y, a, b, n, i, l) })
    }
    pub fn clamp(s: DevPtr, x: DevPtr, n: i64, lo: f32, hi: f32) -> Result<(), String> {
        crate::launch::dec::elementwise("clamp", "clamp", n)?;
        call("clamp", |i, l| unsafe { backend::mxh3_dec_clamp_f32(s, x, n, lo, hi, i, l) })
    }
    pub fn exp(s: DevPtr, y: DevPtr, x: DevPtr, n: i64) -> Result<(), String> {
        crate::launch::dec::elementwise("exp", "exp", n)?;
        call("exp", |i, l| unsafe { backend::mxh3_dec_exp_f32(s, y, x, n, i, l) })
    }
    pub fn cast_f32_f16(s: DevPtr, y: DevPtr, x: DevPtr, n: i64) -> Result<(), String> {
        crate::launch::dec::elementwise("cast f32->f16", "cast_f32_f16", n)?;
        call("cast f32->f16", |i, l| unsafe { backend::mxh3_dec_cast_f32_f16(s, y, x, n, i, l) })
    }
    pub fn cast_f16_f32(s: DevPtr, y: DevPtr, x: DevPtr, n: i64) -> Result<(), String> {
        crate::launch::dec::elementwise("cast f16->f32", "cast_f16_f32", n)?;
        call("cast f16->f32", |i, l| unsafe { backend::mxh3_dec_cast_f16_f32(s, y, x, n, i, l) })
    }
    /// The ViT RoPE cache: out[r] = [half(cos(a[r, :half])) | half(sin(a[r, :half]))].
    pub fn cos_sin_f16(s: DevPtr, out: DevPtr, angles: DevPtr, rows: i64, half: i64) -> Result<(), String> {
        crate::launch::dec::elementwise("cos_sin_f16", "cos_sin_f16", rows.saturating_mul(half))?;
        call("cos_sin_f16", |i, l| unsafe { backend::mxh3_dec_cos_sin_f16(s, out, angles, rows, half, i, l) })
    }
    /// dst (contiguous, shape `sizes`) = src read through `strides` (elements), up to 8 dims.
    pub fn permute_copy_f32(s: DevPtr, dst: DevPtr, src: DevPtr, sizes: &[i64], strides: &[i64]) -> Result<(), String> {
        if sizes.len() != strides.len() {
            return Err("permute_copy: sizes / strides length differ".into());
        }
        crate::launch::dec::permute_copy("permute_copy", sizes)?;
        call("permute_copy", |i, l| unsafe {
            backend::mxh3_dec_permute_copy_f32(s, dst, src, sizes.len() as c_int, sizes.as_ptr(), strides.as_ptr(), i, l)
        })
    }
    /// y = x * k[c] over [.., channels, len] (ATen mul with a channel-broadcast tensor).
    pub fn mul_channel(s: DevPtr, y: DevPtr, x: DevPtr, k: DevPtr, total: i64, channels: i64, len: i64)
                       -> Result<(), String> {
        crate::launch::dec::elementwise("mul_channel", "mul_channel", total)?;
        call("mul_channel", |i, l| unsafe { backend::mxh3_dec_mul_channel_f32(s, y, x, k, total, channels, len, i, l) })
    }
    /// CudaVideoEncoder.write's uint8 conversion: `x` [3, t, h, w] f32 (strides cs, ts, hs, 1) ->
    /// `out` [t, h, w, 3] u8.
    #[allow(clippy::too_many_arguments)]
    pub fn frames_u8(s: DevPtr, out: DevPtr, x: DevPtr, t: i64, h: i64, w: i64, strides: (i64, i64, i64))
                     -> Result<(), String> {
        crate::launch::dec::elementwise("frames_u8", "frames_u8", crate::launch::prod(&[t, h, w, 3]))?;
        call("frames_u8", |i, l| unsafe { backend::mxh3_dec_frames_u8(s, out, x, t, h, w, strides.0, strides.1, strides.2, i, l) })
    }
    /// klvae._assemble_tiles: spatial blend (vertical, then horizontal, each against the original
    /// neighbour) + crop of a rows x cols tile grid. `y0` / `x0`: tile starts (= output offsets),
    /// `yov` / `xov`: overlap after each tile but the last, `slot[i * cols + j]`: element offset of that
    /// tile ([planes, tile_h, tile_w] contiguous) in `tiles`. `out`: [planes, out_h, out_w].
    #[allow(clippy::too_many_arguments)]
    pub fn tile_assemble_f32(s: DevPtr, out: DevPtr, tiles: DevPtr, tile: (i32, i32), y0: &[i32], x0: &[i32],
                             yov: &[i32], xov: &[i32], slot: &[i64], planes: i64) -> Result<(), String> {
        let (rows, cols) = (y0.len(), x0.len());
        tile_grid_check(tile, y0, x0, yov, xov, slot)?;
        let (yov, xov): (Vec<c_int>, Vec<c_int>) = ([yov, &[0]].concat(), [xov, &[0]].concat());
        crate::launch::dec::elementwise("tile_assemble", "tile_assemble",
            crate::launch::prod(&[planes, y0[rows - 1] as i64 + tile.0 as i64, x0[cols - 1] as i64 + tile.1 as i64]))?;
        call("tile_assemble", |i, l| unsafe {
            backend::mxh3_dec_tile_assemble_f32(s, out, tiles, rows as c_int, cols as c_int, tile.0, tile.1, y0.as_ptr(),
                                                x0.as_ptr(), yov.as_ptr(), xov.as_ptr(), slot.as_ptr(), planes, i, l)
        })
    }
    /// The tile-assembly kernel's grid limit per axis (h3-aten-decode.cu kMaxTileAxis).
    pub const TILE_AXIS_MAX: usize = 12;

    /// The argument checks of `mxh3_dec_tile_assemble_f32` (h3-aten-decode.cu), in its order and with its texts as
    /// `call` reports them, made here as well so the fake device refuses what the kernel refuses.
    pub fn tile_grid_check(tile: (i32, i32), y0: &[i32], x0: &[i32], yov: &[i32], xov: &[i32], slot: &[i64])
                           -> Result<(), String> {
        let (rows, cols) = (y0.len(), x0.len());
        if yov.len() + 1 != rows || xov.len() + 1 != cols || slot.len() != rows * cols {
            return Err("tile_assemble: grid arrays disagree".into());
        }
        let fail = |what: &str| Err(format!("tile_assemble: tile_assemble: {what}"));
        if rows > TILE_AXIS_MAX || cols > TILE_AXIS_MAX {
            return fail("grid outside 1..12");
        }
        for i in 0..rows - 1 {
            if y0[i + 1] as i64 != y0[i] as i64 + tile.0 as i64 - yov[i] as i64 {
                return fail("row starts and overlaps disagree");
            }
        }
        for j in 0..cols - 1 {
            if x0[j + 1] as i64 != x0[j] as i64 + tile.1 as i64 - xov[j] as i64 {
                return fail("column starts and overlaps disagree");
            }
        }
        if y0[0] != 0 || x0[0] != 0 {
            return fail("first tile must start at 0");
        }
        Ok(())
    }

    /// One call of a blocked tile assembly: a sub-grid (its own starts from 0, overlaps and slots) assembled into
    /// a temporary [planes, out_h, out_w], of which rows [ya, yb) x columns [xa, xb) are copied to (dy, dx) of the
    /// full output.
    #[derive(Clone, Debug, PartialEq, Eq)]
    pub struct TileBlock {
        pub y0: Vec<i32>,
        pub x0: Vec<i32>,
        pub yov: Vec<i32>,
        pub xov: Vec<i32>,
        pub slot: Vec<i64>,
        pub out_h: usize,
        pub out_w: usize,
        pub ya: usize,
        pub yb: usize,
        pub xa: usize,
        pub xb: usize,
        pub dy: usize,
        pub dx: usize,
    }

    /// The blocks of a tile grid: at most `own` owned tile rows / columns each, plus the tile row above and the
    /// tile column to the left (halo). The kernel blends tile (i, j) only with the ORIGINAL tiles (i - 1, j) and
    /// (i, j - 1) and assigns output row y to the last tile starting at or before y, so the owned part of a block
    /// -- output rows [y0[first owned row], y0[first row after the block]) (to the end for the last block), the
    /// same for columns -- is element for element the full assembly's. The full grid's arrays must pass
    /// `tile_grid_check` apart from the axis limit.
    pub fn tile_blocks(tile: (i32, i32), y0: &[i32], x0: &[i32], yov: &[i32], xov: &[i32], slot: &[i64], own: usize)
                       -> Result<Vec<TileBlock>, String> {
        let (rows, cols) = (y0.len(), x0.len());
        if yov.len() + 1 != rows || xov.len() + 1 != cols || slot.len() != rows * cols || rows == 0 || cols == 0 {
            return Err("tile_assemble: grid arrays disagree".into());
        }
        if own == 0 || own + 1 > TILE_AXIS_MAX {
            return Err(format!("tile_assemble: {own} owned tiles per block (1..={})", TILE_AXIS_MAX - 1));
        }
        if (0..rows - 1).any(|i| y0[i + 1] <= y0[i] || y0[i + 1] != y0[i] + tile.0 - yov[i])
            || (0..cols - 1).any(|j| x0[j + 1] <= x0[j] || x0[j + 1] != x0[j] + tile.1 - xov[j])
            || y0[0] != 0 || x0[0] != 0
        {
            return Err("tile_assemble: blocked grid needs increasing starts that agree with the overlaps".into());
        }
        let (full_h, full_w) = (y0[rows - 1] + tile.0, x0[cols - 1] + tile.1);
        let spans = |n: usize| -> Vec<(usize, usize)> { (0..n).step_by(own).map(|a| (a, (a + own).min(n))).collect() };
        let mut out = Vec::new();
        for &(ra, rb) in &spans(rows) {
            for &(ca, cb) in &spans(cols) {
                let (r0, c0) = (ra.saturating_sub(1), ca.saturating_sub(1));
                let (yend, xend) = (if rb == rows { full_h } else { y0[rb] }, if cb == cols { full_w } else { x0[cb] });
                out.push(TileBlock {
                    y0: y0[r0..rb].iter().map(|v| v - y0[r0]).collect(),
                    x0: x0[c0..cb].iter().map(|v| v - x0[c0]).collect(),
                    yov: yov[r0..rb - 1].to_vec(),
                    xov: xov[c0..cb - 1].to_vec(),
                    slot: (r0..rb).flat_map(|i| (c0..cb).map(move |j| slot[i * cols + j])).collect(),
                    out_h: (y0[rb - 1] - y0[r0] + tile.0) as usize,
                    out_w: (x0[cb - 1] - x0[c0] + tile.1) as usize,
                    ya: (y0[ra] - y0[r0]) as usize,
                    yb: (yend - y0[r0]) as usize,
                    xa: (x0[ca] - x0[c0]) as usize,
                    xb: (xend - x0[c0]) as usize,
                    dy: y0[ra] as usize,
                    dx: x0[ca] as usize,
                });
            }
        }
        Ok(out)
    }

    /// Floats of the temporary `tile_assemble_blocked_f32` needs for blocks of up to TILE_AXIS_MAX tiles per axis.
    pub fn tile_blocked_tmp_floats(tile: (usize, usize), planes: usize) -> usize {
        planes * TILE_AXIS_MAX * tile.0 * TILE_AXIS_MAX * tile.1
    }

    /// `tile_assemble_f32` for any grid: up to TILE_AXIS_MAX tiles per axis it is that single call (unchanged);
    /// a larger grid goes through `tile_blocks` (TILE_AXIS_MAX - 1 owned tiles per block): each block assembled by
    /// the same kernel into `tmp`, its owned part copied to `out` plane by plane (aten copy_rows).
    #[allow(clippy::too_many_arguments)]
    pub fn tile_assemble_blocked_f32(s: DevPtr, out: DevPtr, tiles: DevPtr, tile: (i32, i32), y0: &[i32], x0: &[i32],
                                     yov: &[i32], xov: &[i32], slot: &[i64], planes: i64, tmp: DevPtr,
                                     tmp_floats: usize) -> Result<(), String> {
        if y0.len() <= TILE_AXIS_MAX && x0.len() <= TILE_AXIS_MAX {
            return tile_assemble_f32(s, out, tiles, tile, y0, x0, yov, xov, slot, planes);
        }
        let (rows, cols) = (y0.len(), x0.len());
        let (full_h, full_w) = ((y0[rows - 1] + tile.0) as usize, (x0[cols - 1] + tile.1) as usize);
        let off = |base: DevPtr, floats: usize| unsafe { (base as *mut u8).add(floats * 4) as DevPtr };
        for b in tile_blocks(tile, y0, x0, yov, xov, slot, TILE_AXIS_MAX - 1)? {
            let need = planes as usize * b.out_h * b.out_w;
            if need > tmp_floats {
                return Err(format!("tile_assemble: blocked temporary of {tmp_floats} floats < {need}"));
            }
            tile_assemble_f32(s, tmp, tiles, tile, &b.y0, &b.x0, &b.yov, &b.xov, &b.slot, planes)?;
            for p in 0..planes as usize {
                let src = off(tmp, (p * b.out_h + b.ya) * b.out_w + b.xa);
                let dst = off(out, (p * full_h + b.dy) * full_w + b.dx);
                super::aten::copy_rows(s, 4, dst, full_w as i64, None, src, b.out_w as i64, None, (b.yb - b.ya) as i64,
                                       (b.xb - b.xa) as i64)?;
            }
        }
        Ok(())
    }

    /// gamma / beta may be null.
    #[allow(clippy::too_many_arguments)]
    pub fn layer_norm(s: DevPtr, y: DevPtr, x: DevPtr, gamma: DevPtr, beta: DevPtr, rows: i64, n: i64, eps: f32)
                      -> Result<(), String> {
        crate::launch::dec::layer_norm("layer_norm", rows, n)?;
        call("layer_norm", |i, l| unsafe { backend::mxh3_dec_layer_norm_f32(s, y, x, gamma, beta, rows, n, eps, i, l) })
    }

    // ---- R3 G2 A2: the video-VAE encoder (cuda/h3-aten-vae-enc.cu, N-GN / N-PAD) ----

    /// scratch bytes for group_norm_f32: n*g mean, n*g rstd, n*c a, n*c b (f32)
    pub fn group_norm_scratch_bytes(n: i64, c: i64, groups: i64) -> usize {
        ((2 * n * groups + 2 * n * c) * 4) as usize
    }
    /// The shape refusals of mxh3_aten_group_norm_f32 (h3-aten-vae-enc.cu) on the host, same order and text as
    /// [`group_norm_f32`] reports them. FAKE-SKIP-CHECKS A43: the Rust copy, so the fake device refuses too.
    pub fn group_norm_check(n: i64, c: i64, hxw: i64, groups: i64) -> Result<(), String> {
        let fail = |what: &str| Err(format!("group_norm_f32: group_norm_f32: {what}"));
        if n <= 0 || c <= 0 || hxw <= 0 || groups <= 0 || c % groups != 0 {
            return fail("bad shape (n, c, hxw, groups > 0 and c % groups == 0)");
        }
        if hxw == 1 {
            return fail("hxw == 1 takes ATen's GroupNorm1dForward (not replicated)");
        }
        if n * c * hxw > i32::MAX as i64 || n * groups > i32::MAX as i64 {
            return fail("tensor too large for the 32-bit iterator path");
        }
        Ok(())
    }

    /// ATen F.group_norm forward, fp32, x / y contiguous [n, c, hxw] (y must not alias x); gamma / beta [c].
    /// N-GN: RowwiseMomentsCUDAKernel<float, float> (512 threads, Welford + BlockReduce, rsqrtf),
    /// ComputeFusedParamsCUDAKernel, then y = a * x + b (legacy elementwise_kernel<128, 2>, one FFMA). Refuses
    /// shapes ATen would run differently: hxw == 1, numel > i32::MAX. (c / groups) * hxw < 512 launches the moments
    /// kernel with 32 threads, as ATen does.
    #[allow(clippy::too_many_arguments)]
    pub fn group_norm_f32(s: DevPtr, y: DevPtr, x: DevPtr, gamma: DevPtr, beta: DevPtr, n: i64, c: i64, hxw: i64,
                          groups: i64, eps: f32, scratch: DevPtr) -> Result<(), String> {
        crate::launch::vae_enc::group_norm("group_norm_f32", n, c, hxw, groups)?; // group_norm_check, then the 3 launches
        call("group_norm_f32", |i, l| unsafe {
            backend::mxh3_aten_group_norm_f32(s, y, x, gamma, beta, n, c, hxw, groups, eps, scratch, i, l)
        })
    }
    /// ATen reflection_pad3d: x contiguous [n, c, d, h, w] -> y contiguous [n, c, d+front+back, h+top+bottom, w+left+right];
    /// pads = [left, right, top, bottom, front, back]
    /// N-PAD: reflection_pad3d_out_kernel (pure data movement); all-zero pads give a plain copy through the same
    /// kernel (SGLang's zero-width reflect pads). Each pad must be >= 0 and < the input size of its axis.
    #[allow(clippy::too_many_arguments)]
    pub fn reflection_pad3d_f32(s: DevPtr, y: DevPtr, x: DevPtr, n: i64, c: i64, d: i64, h: i64, w: i64, pads: [i64; 6])
                                -> Result<(), String> {
        crate::launch::vae_enc::reflection_pad3d("reflection_pad3d_f32", n, c, d, h, w, pads)?;
        call("reflection_pad3d_f32", |i, l| unsafe {
            backend::mxh3_aten_reflection_pad3d_f32(s, y, x, n, c, d, h, w, pads.as_ptr(), i, l)
        })
    }
}

/// R3 G8a A2: the audio-VAE encoder's ATen-semantics kernels (cuda/h3-aten-audio-enc.cu) and torch's Triton outer-product bmm (vendor/torch-2.14.1-triton, h3-nnc-glue.cpp).
/// All tensors fp32 and contiguous unless a stride is passed.
pub mod aenc {
    use super::{backend, call, DevPtr};

    /// torch 2.14.1's Triton `_bmm_outer_product_kernel`, AOT for the T = 1 shape (PROVENANCE.md; sha256 pinned in
    /// the test below).
    pub const BMM_OUTER_CUBIN: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/prebuilt/ig-kernels/vendor/torch-2.14.1-triton/_bmm_outer_product_kernel.cubin"));

    /// out [batch, m, n] = a [batch, m, 1] * b [batch, 1, n] (the aten::bmm override for K = 1). Only the AOT shape:
    /// batch 16, m 1, n 256, a batch stride 1, b batch stride 256, out strides (256, 256, 1).
    #[allow(clippy::too_many_arguments)]
    pub fn bmm_outer(s: DevPtr, a: DevPtr, b: DevPtr, out: DevPtr, batch: i64, m: i64, n: i64, stride_ab: i64,
                     stride_bb: i64, stride_ob: i64, stride_om: i64) -> Result<(), String> {
        call("triton bmm_outer", |i, l| unsafe {
            backend::mxh3_triton_bmm_outer_f32(BMM_OUTER_CUBIN.as_ptr().cast(), s, a, b, out, batch, m, n, stride_ab,
                                               stride_bb, stride_ob, stride_om, i, l)
        })
    }
    /// im2col_kernel<float> with height 1: columns [channels * kw, width_col] of one batch element [channels, width].
    #[allow(clippy::too_many_arguments)]
    pub fn im2col(s: DevPtr, col: DevPtr, im: DevPtr, channels: i64, width: i64, width_col: i64, kw: i64, pad: i64,
                  stride: i64, dilation: i64) -> Result<(), String> {
        crate::launch::aenc::im2col("aenc im2col", channels, width_col)?;
        call("aenc im2col", |i, l| unsafe {
            backend::mxh3_aenc_im2col_f32(s, col, im, channels, width, width_col, kw, pad, stride, dilation, i, l)
        })
    }
    /// out [batch, channels, len] = bias [channels] (the conv fallbacks' bias copy).
    pub fn bias_fill(s: DevPtr, out: DevPtr, bias: DevPtr, batch: i64, channels: i64, len: i64) -> Result<(), String> {
        crate::launch::aenc::elementwise("aenc bias_fill", "bias_fill", crate::launch::prod(&[batch, channels, len]))?;
        call("aenc bias_fill", |i, l| unsafe { backend::mxh3_aenc_bias_fill_f32(s, out, bias, batch, channels, len, i, l) })
    }
    /// y = x + 1 * other (CUDAFunctorOnSelf_add with a CPU scalar).
    pub fn add_scalar(s: DevPtr, y: DevPtr, x: DevPtr, n: i64, other: f32) -> Result<(), String> {
        crate::launch::aenc::elementwise("aenc add_scalar", "add_scalar", n)?;
        call("aenc add_scalar", |i, l| unsafe { backend::mxh3_aenc_add_scalar_f32(s, y, x, n, other, i, l) })
    }
    pub fn reciprocal(s: DevPtr, y: DevPtr, x: DevPtr, n: i64) -> Result<(), String> {
        crate::launch::aenc::elementwise("aenc reciprocal", "reciprocal", n)?;
        call("aenc reciprocal", |i, l| unsafe { backend::mxh3_aenc_reciprocal_f32(s, y, x, n, i, l) })
    }
    pub fn sin(s: DevPtr, y: DevPtr, x: DevPtr, n: i64) -> Result<(), String> {
        crate::launch::aenc::elementwise("aenc sin", "sin", n)?;
        call("aenc sin", |i, l| unsafe { backend::mxh3_aenc_sin_f32(s, y, x, n, i, l) })
    }
    /// pow(x, 2) = x * x
    pub fn square(s: DevPtr, y: DevPtr, x: DevPtr, n: i64) -> Result<(), String> {
        crate::launch::aenc::elementwise("aenc square", "square", n)?;
        call("aenc square", |i, l| unsafe { backend::mxh3_aenc_square_f32(s, y, x, n, i, l) })
    }
    pub fn mul(s: DevPtr, y: DevPtr, a: DevPtr, b: DevPtr, n: i64) -> Result<(), String> {
        crate::launch::aenc::elementwise("aenc mul", "mul", n)?;
        call("aenc mul", |i, l| unsafe { backend::mxh3_aenc_mul_f32(s, y, a, b, n, i, l) })
    }
    pub fn gelu_tanh(s: DevPtr, y: DevPtr, x: DevPtr, n: i64) -> Result<(), String> {
        crate::launch::aenc::elementwise("aenc gelu_tanh", "gelu_tanh", n)?;
        call("aenc gelu_tanh", |i, l| unsafe { backend::mxh3_aenc_gelu_tanh_f32(s, y, x, n, i, l) })
    }
    /// attn [batch, rows, cols] += mask [rows, cols] (in place).
    pub fn add_mask(s: DevPtr, attn: DevPtr, mask: DevPtr, batch: i64, rows: i64, cols: i64) -> Result<(), String> {
        crate::launch::aenc::elementwise("aenc add_mask", "add_mask", crate::launch::prod(&[batch, rows, cols]))?;
        call("aenc add_mask", |i, l| unsafe { backend::mxh3_aenc_add_mask_f32(s, attn, mask, batch, rows, cols, i, l) })
    }
    /// out = _safe_softmax(inp, -1) over [rows, cols], cols 1..=1024; out must not alias inp.
    pub fn safe_softmax(s: DevPtr, out: DevPtr, inp: DevPtr, rows: i64, cols: i64) -> Result<(), String> {
        crate::launch::aenc::safe_softmax("aenc safe_softmax", rows, cols)?;
        call("aenc safe_softmax", |i, l| unsafe { backend::mxh3_aenc_safe_softmax_f32(s, out, inp, rows, cols, i, l) })
    }
    /// out [batch, seq, dim] = mean over h of inp[b, n, h, d] at b * s_b + n * s_n + h * s_h + d.
    #[allow(clippy::too_many_arguments)]
    pub fn mean_heads(s: DevPtr, out: DevPtr, inp: DevPtr, batch: i64, seq: i64, heads: i64, dim: i64, s_b: i64,
                      s_n: i64, s_h: i64) -> Result<(), String> {
        crate::launch::aenc::elementwise("aenc mean_heads", "mean_heads", crate::launch::prod(&[batch, seq, dim]))?;
        call("aenc mean_heads", |i, l| unsafe {
            backend::mxh3_aenc_mean_heads_f32(s, out, inp, batch, seq, heads, dim, s_b, s_n, s_h, i, l)
        })
    }
    /// out [planes, osize] = adaptive_avg_pool1d(inp [planes, isize], osize).
    pub fn adaptive_avg_pool1d(s: DevPtr, out: DevPtr, inp: DevPtr, planes: i64, isize: i64, osize: i64)
                               -> Result<(), String> {
        crate::launch::aenc::adaptive_avg_pool1d("aenc adaptive_avg_pool1d", planes, isize, osize)?;
        call("aenc adaptive_avg_pool1d", |i, l| unsafe {
            backend::mxh3_aenc_adaptive_avg_pool1d_f32(s, out, inp, planes, isize, osize, i, l)
        })
    }
}

/// SGLang 0.5.23 kernels of the MiniMax-H3 video-VAE ViT decoder (R1 S3b), launched by
/// `cuda/h3-sgl-vae-glue.cpp`. The cubins are SGLang's own builds (vendor/sglang-0.5.23, byte-identical;
/// scripts/mxh3/s3/triton_aot_vae.py and jit_aot_vae.py).
pub mod vae {
    use super::{backend, call, DevPtr, NO_BACKEND_REASON};
    use std::ffi::{c_char, c_int, c_void, CString};

    /// (image, kernel symbol) in the glue's Kernel order.
    const OUTPUT_CUBIN: &[u8] =
        include_bytes!(concat!(env!("OUT_DIR"), "/prebuilt/ig-kernels/vendor/sglang-0.5.23/jit/sgl_kernel_jit_diffusion_minimax_h3_vae_output_true.sm_100a.cubin"));

    pub const IMAGES: [(&[u8], &str); 12] = [
        (include_bytes!(concat!(env!("OUT_DIR"), "/prebuilt/ig-kernels/vendor/sglang-0.5.23/triton/_rmsnorm_kernel.cubin")), "_rmsnorm_kernel"),
        (include_bytes!(concat!(env!("OUT_DIR"), "/prebuilt/ig-kernels/vendor/sglang-0.5.23/triton/_scale_add_rmsnorm_kernel.cubin")), "_scale_add_rmsnorm_kernel"),
        (include_bytes!(concat!(env!("OUT_DIR"), "/prebuilt/ig-kernels/vendor/sglang-0.5.23/triton/_fused_scaled_residual_add_exact_kernel.b4.cubin")),
         "_fused_scaled_residual_add_exact_kernel"),
        (include_bytes!(concat!(env!("OUT_DIR"), "/prebuilt/ig-kernels/vendor/sglang-0.5.23/triton/_fused_scaled_residual_add_exact_kernel.b3.cubin")),
         "_fused_scaled_residual_add_exact_kernel"),
        // QKNormRopeKernel<64,48,true,true,fp16,fp16,true,false,true>::kernel<int64_t> (full-warp form)
        (include_bytes!(concat!(env!("OUT_DIR"), "/prebuilt/ig-kernels/vendor/sglang-0.5.23/jit/sgl_kernel_jit_qknorm_rope_64_48_true_true_fp16_t_fp16_t_true_false_true.sm_100a.cubin")),
         "_ZN6sglang22fused_qknorm_rope_warpILl64ELl48ELb1ELb1E6__halfS1_Lb1ELb0ELb0ElLb0EEEvNSt11conditionalIXT6_ENS_22QKNormRopePackKVParamsENS2_IXT9_ENS_26QKNormRopeOutOfPlaceParamsENS_16QKNormRopeParamsEE4typeEE4typeE"),
        // act_and_mul_kernel<half, kSiLU, PDL=1, FilterExpert=0, Round=1, Reuse=0, Clamp=0, Sorted=0>
        (include_bytes!(concat!(env!("OUT_DIR"), "/prebuilt/ig-kernels/vendor/sglang-0.5.23/jit/sgl_kernel_jit_rounded_activation_fp16_t_true.sm_100a.cubin")),
         "_ZN6sglang18act_and_mul_kernelI6__halfLNS_14ActivationKindE0ELb1ELb0ELb1ELb0ELb0ELb0EEEvNS_16ActivationParamsE"),
        // minimax_h3_vae_output::temporal_blend_write_kernel<true> / denorm_clamp_kernel<true>
        (OUTPUT_CUBIN,
         "_ZN6sglang21minimax_h3_vae_output27temporal_blend_write_kernelILb1EEEvPKfS3_PfNS0_6LayoutILi5EEES6_S6_jjjj"),
        (OUTPUT_CUBIN,
         "_ZN6sglang21minimax_h3_vae_output19denorm_clamp_kernelILb1EEEvPKfPfNS0_6LayoutILi5EEENS0_12ChannelStatsEj"),
        // R3 G1: the residual-add builds of the other tile batches the accepted canvases select (b = 1, 2, 6)
        (include_bytes!(concat!(env!("OUT_DIR"), "/prebuilt/ig-kernels/vendor/sglang-0.5.23/triton/_fused_scaled_residual_add_exact_kernel.b1.cubin")),
         "_fused_scaled_residual_add_exact_kernel"),
        (include_bytes!(concat!(env!("OUT_DIR"), "/prebuilt/ig-kernels/vendor/sglang-0.5.23/triton/_fused_scaled_residual_add_exact_kernel.b2.cubin")),
         "_fused_scaled_residual_add_exact_kernel"),
        (include_bytes!(concat!(env!("OUT_DIR"), "/prebuilt/ig-kernels/vendor/sglang-0.5.23/triton/_fused_scaled_residual_add_exact_kernel.b6.cubin")),
         "_fused_scaled_residual_add_exact_kernel"),
        // R3 G2: tile batch 5 (released after E1: SGLang's runtime build is the same cubin, the MP4 byte-identical)
        (include_bytes!(concat!(env!("OUT_DIR"), "/prebuilt/ig-kernels/vendor/sglang-0.5.23/triton/_fused_scaled_residual_add_exact_kernel.b5.cubin")),
         "_fused_scaled_residual_add_exact_kernel"),
    ];

    /// A [B, C, T, H, W] f32 view: data, sizes, element strides.
    pub type View5<'v> = (DevPtr, &'v [i64; 5], &'v [i64; 5]);

    pub struct Vae {
        ctx: *mut c_void,
    }

    impl Drop for Vae {
        fn drop(&mut self) {
            if !crate::fake::enabled() {
                unsafe { backend::mxh3_vae_close(self.ctx) };
            }
        }
    }

    impl Vae {
        pub fn open(device: i32) -> Result<Vae, String> {
            if !cfg!(all(feature = "sgl-kernels", not(ig_no_cuda))) && !crate::fake::enabled() {
                return Err(NO_BACKEND_REASON.to_string());
            }
            let images: Vec<*const c_void> = IMAGES.iter().map(|(b, _)| b.as_ptr() as *const c_void).collect();
            let names: Vec<CString> = IMAGES.iter().map(|(_, n)| CString::new(*n).unwrap()).collect();
            let ptrs: Vec<*const c_char> = names.iter().map(|n| n.as_ptr()).collect();
            let mut ctx = std::ptr::null_mut();
            call("mxh3_vae_open", |i, l| unsafe {
                backend::mxh3_vae_open(device, images.as_ptr(), ptrs.as_ptr(), images.len() as c_int, &mut ctx, i, l)
            })?;
            Ok(Vae { ctx })
        }
        pub fn rmsnorm(&self, s: DevPtr, out: DevPtr, x: DevPtr, w: DevPtr, rows: i64, eps: f32) -> Result<(), String> {
            crate::launch::vae::rmsnorm("vae rmsnorm", "vae rmsnorm", rows, 32)?;
            call("vae rmsnorm", |i, l| unsafe { backend::mxh3_vae_rmsnorm(self.ctx, s, out, x, w, rows, eps, i, l) })
        }
        #[allow(clippy::too_many_arguments)]
        pub fn scale_add_rmsnorm(&self, s: DevPtr, res_in: DevPtr, update: DevPtr, res_out: DevPtr, out: DevPtr,
                                 scale: DevPtr, w: DevPtr, rows: i64, eps: f32) -> Result<(), String> {
            crate::launch::vae::rmsnorm("vae scale_add_rmsnorm", "vae scale_add_rmsnorm", rows, 8192)?;
            call("vae scale_add_rmsnorm", |i, l| unsafe {
                backend::mxh3_vae_scale_add_rmsnorm(self.ctx, s, res_in, update, res_out, out, scale, w, rows, eps, i, l)
            })
        }
        pub fn scaled_residual_add(&self, s: DevPtr, out: DevPtr, residual: DevPtr, x: DevPtr, scale: DevPtr, numel: i64)
                                   -> Result<(), String> {
            crate::launch::vae::scaled_residual_add("vae scaled_residual_add", numel)?;
            call("vae scaled_residual_add", |i, l| unsafe {
                backend::mxh3_vae_scaled_residual_add(self.ctx, s, out, residual, x, scale, numel, i, l)
            })
        }
        #[allow(clippy::too_many_arguments)]
        pub fn qknorm_rope(&self, s: DevPtr, q: DevPtr, k: DevPtr, qw: DevPtr, kw: DevPtr, cos_sin: DevPtr,
                           positions: DevPtr, tokens: i64, qo_heads: i64, kv_heads: i64, q_stride: i64, k_stride: i64,
                           head_stride: i64, eps: f32) -> Result<(), String> {
            crate::launch::vae::qknorm_rope("vae qknorm_rope", tokens, qo_heads, kv_heads)?;
            call("vae qknorm_rope", |i, l| unsafe {
                backend::mxh3_vae_qknorm_rope(self.ctx, s, q, k, qw, kw, cos_sin, positions, tokens, qo_heads, kv_heads,
                                              q_stride, k_stride, head_stride, eps, i, l)
            })
        }
        pub fn silu_and_mul(&self, s: DevPtr, out: DevPtr, x: DevPtr, tokens: i64, hidden: i64) -> Result<(), String> {
            crate::launch::sgl::act_and_mul("vae silu_and_mul", "vae silu_and_mul", tokens, hidden)?;
            call("vae silu_and_mul", |i, l| unsafe { backend::mxh3_vae_silu_and_mul(self.ctx, s, out, x, tokens, hidden, i, l) })
        }
        /// SGLang `minimax_h3_vae_temporal_blend_write` (vectorized path): writes `count` frames of `part`
        /// to `out[:, :, start..]`, the first `extent` blended with the trailing frames of `overlap`.
        pub fn temporal_blend_write(&self, s: DevPtr, part: View5, overlap: View5, out: View5, start: i64, count: i64,
                                    extent: i64) -> Result<(), String> {
            crate::launch::vae::temporal_blend_write("vae temporal_blend_write", part.1, overlap.1, out.1, start, count, extent)?;
            call("vae temporal_blend_write", |i, l| unsafe {
                backend::mxh3_vae_temporal_blend_write(self.ctx, s, part.0, part.1.as_ptr(), part.2.as_ptr(), overlap.0,
                                                       overlap.1.as_ptr(), overlap.2.as_ptr(), out.0, out.1.as_ptr(),
                                                       out.2.as_ptr(), start, count, extent, i, l)
            })
        }
        /// SGLang `minimax_h3_vae_denorm_clamp` (vectorized path) into a fresh contiguous `out`.
        pub fn denorm_clamp(&self, s: DevPtr, value: View5, out: DevPtr, mean: [f64; 3], std: [f64; 3])
                            -> Result<(), String> {
            crate::launch::vae::denorm_clamp("vae denorm_clamp", value.1)?;
            call("vae denorm_clamp", |i, l| unsafe {
                backend::mxh3_vae_denorm_clamp(self.ctx, s, value.0, value.1.as_ptr(), value.2.as_ptr(), out,
                                               mean.as_ptr(), std.as_ptr(), i, l)
            })
        }
    }
}

/// R1 S4: the CUDA runtime pieces of CudaVideoEncoder's hand-over (pinned staging, side copy stream,
/// event after the uint8 conversion). The handles are plain runtime objects, usable from any thread
/// once that thread has called `set_device`.
pub mod rt {
    use super::{backend, call, DevPtr};
    use std::ffi::c_void;

    pub fn set_device(device: i32) -> Result<(), String> {
        call("set_device", |i, l| unsafe { backend::mxh3_rt_set_device(device, i, l) })
    }

    /// Page-locked host memory (cudaHostAlloc). On the fake device (no-CUDA rehearsals) plain heap memory.
    pub struct Pinned {
        ptr: *mut c_void,
        bytes: usize,
        fake: bool,
    }
    unsafe impl Send for Pinned {}

    impl Pinned {
        pub fn new(bytes: usize) -> Result<Pinned, String> {
            if crate::fake::enabled() {
                crate::fake::count_launch();
                let b: Box<[u8]> = vec![0u8; bytes.max(1)].into_boxed_slice();
                return Ok(Pinned { ptr: Box::into_raw(b) as *mut u8 as *mut c_void, bytes, fake: true });
            }
            let mut ptr = std::ptr::null_mut();
            call("host_alloc", |i, l| unsafe { backend::mxh3_rt_host_alloc(&mut ptr, bytes as i64, i, l) })?;
            Ok(Pinned { ptr, bytes, fake: false })
        }
        pub fn as_mut_ptr(&mut self) -> *mut c_void {
            self.ptr
        }
        pub fn bytes(&self) -> usize {
            self.bytes
        }
        /// The first `n` bytes (call only after the copy that filled them has completed).
        pub fn slice(&self, n: usize) -> &[u8] {
            assert!(n <= self.bytes);
            unsafe { std::slice::from_raw_parts(self.ptr as *const u8, n) }
        }
        /// The first `n` bytes for writing (call only once no enqueued copy still reads them).
        pub fn slice_mut(&mut self, n: usize) -> &mut [u8] {
            assert!(n <= self.bytes);
            unsafe { std::slice::from_raw_parts_mut(self.ptr as *mut u8, n) }
        }
    }

    impl Drop for Pinned {
        fn drop(&mut self) {
            if self.fake {
                let n = self.bytes.max(1);
                drop(unsafe { Box::from_raw(std::ptr::slice_from_raw_parts_mut(self.ptr as *mut u8, n)) });
                return;
            }
            unsafe { backend::mxh3_rt_host_free(self.ptr) }
        }
    }

    /// Page-locks host memory the caller mapped itself, in place (cudaHostRegister, flags 0): the staging form of
    /// SGLang's CudaVideoEncoder (a memfd mapping). The caller keeps `p` .. `p + bytes` mapped until
    /// `host_unregister(p)` (the runtime refuses a range that is not mapped). On the fake device nothing to lock.
    ///
    /// # Safety
    /// `p .. p + bytes` must be host memory the caller has mapped and keeps mapped until `host_unregister(p)`.
    pub unsafe fn host_register(p: *mut c_void, bytes: usize) -> Result<(), String> {
        if crate::fake::enabled() {
            crate::fake::count_launch();
            return Ok(());
        }
        call("host_register", |i, l| unsafe { backend::mxh3_rt_host_register(p, bytes as i64, i, l) })
    }

    /// Undoes `host_register` (before the caller unmaps `p`, once no enqueued copy still uses it).
    ///
    /// # Safety
    /// `p` must have been registered with `host_register` and no enqueued copy may still use it.
    pub unsafe fn host_unregister(p: *mut c_void) {
        if !crate::fake::enabled() {
            unsafe { backend::mxh3_rt_host_unregister(p) }
        }
    }

    pub struct Stream(*mut c_void);
    unsafe impl Send for Stream {}

    impl Stream {
        pub fn new() -> Result<Stream, String> {
            let mut s = std::ptr::null_mut();
            call("stream_create", |i, l| unsafe { backend::mxh3_rt_stream_create(&mut s, i, l) })?;
            Ok(Stream(s))
        }
        pub fn wait(&self, e: &Event) -> Result<(), String> {
            call("stream_wait_event", |i, l| unsafe { backend::mxh3_rt_stream_wait_event(self.0, e.0, i, l) })
        }
        /// Enqueues a device-to-host copy of `bytes` from `src` into `dst`.
        ///
        /// # Safety
        /// `dst .. dst + bytes` must be writable host memory (page-locked for an asynchronous copy) that stays
        /// valid, and is not read, until the copy has completed on this stream.
        pub unsafe fn copy_d2h(&self, dst: *mut c_void, src: DevPtr, bytes: usize) -> Result<(), String> {
            call("copy_d2h_async", |i, l| unsafe { backend::mxh3_rt_copy_d2h_async(self.0, dst, src, bytes as i64, i, l) })
        }
        pub fn sync(&self) -> Result<(), String> {
            call("stream_sync", |i, l| unsafe { backend::mxh3_rt_stream_sync(self.0, i, l) })
        }
        /// The raw stream, for the glue calls that take one.
        pub fn ptr(&self) -> DevPtr {
            self.0
        }
    }

    /// R4: `stream` (a raw stream, e.g. the ops stream) waits for the work recorded by `e`.
    pub fn stream_wait(stream: DevPtr, e: &Event) -> Result<(), String> {
        call("stream_wait_event", |i, l| unsafe { backend::mxh3_rt_stream_wait_event(stream, e.0, i, l) })
    }

    impl Drop for Stream {
        fn drop(&mut self) {
            if !crate::fake::enabled() {
                unsafe { backend::mxh3_rt_stream_destroy(self.0) }
            }
        }
    }

    /// An event recorded on `stream` at creation (torch.cuda.Event() + record: timing disabled).
    pub struct Event(*mut c_void);
    unsafe impl Send for Event {}

    impl Event {
        /// R3 G4: whether the work enqueued before this event has completed (cudaEventQuery; never waits).
        pub fn done(&self) -> Result<bool, String> {
            if crate::fake::enabled() {
                return Ok(true); // nothing is enqueued on the fake device
            }
            match unsafe { backend::mxh3_rt_event_query(self.0) } {
                1 => Ok(true),
                0 => Ok(false),
                _ => Err("cudaEventQuery failed".into()),
            }
        }

        /// G8b M: waits on the host until the work enqueued before this event has completed
        /// (cudaEventSynchronize). The fake device enqueues nothing: returns at once.
        pub fn sync(&self) -> Result<(), String> {
            call("event_sync", |i, l| unsafe { backend::mxh3_rt_event_sync(self.0, i, l) })
        }

        /// R4: an event created once (timing disabled) and recorded again with [`Event::record_on`].
        pub fn new() -> Result<Event, String> {
            let mut e = std::ptr::null_mut();
            call("event_create", |i, l| unsafe { backend::mxh3_rt_event_create(&mut e, i, l) })?;
            Ok(Event(e))
        }

        /// R4 (diagnostics): an event that keeps a timestamp ([`Event::elapsed_since`]).
        pub fn new_timed() -> Result<Event, String> {
            let mut e = std::ptr::null_mut();
            call("event_create_timed", |i, l| unsafe { backend::mxh3_rt_event_create_timed(&mut e, i, l) })?;
            Ok(Event(e))
        }

        /// R4 (diagnostics): milliseconds from `start` to this event, both timed and completed (the fake
        /// device: 0).
        pub fn elapsed_since(&self, start: &Event) -> Result<f32, String> {
            let mut ms = 0f32;
            call("event_elapsed", |i, l| unsafe { backend::mxh3_rt_event_elapsed(start.0, self.0, &mut ms, i, l) })?;
            Ok(ms)
        }

        /// R4: records this event on `stream` (cudaEventRecord: a later wait sees this recording).
        pub fn record_on(&self, stream: DevPtr) -> Result<(), String> {
            call("event_record", |i, l| unsafe { backend::mxh3_rt_event_record_on(self.0, stream, i, l) })
        }

        pub fn record(stream: DevPtr) -> Result<Event, String> {
            let mut e = std::ptr::null_mut();
            let r = call("event_record", |i, l| unsafe { backend::mxh3_rt_event_record(stream, &mut e, i, l) });
            let ev = Event(e);
            r.map(|_| ev)
        }
    }

    impl Drop for Event {
        fn drop(&mut self) {
            if !crate::fake::enabled() {
                unsafe { backend::mxh3_rt_event_destroy(self.0) }
            }
        }
    }
}
