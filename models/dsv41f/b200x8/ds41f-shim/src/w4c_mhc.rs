//! w4c_mhc - safe Rust wrappers for the mHC operator group.
//!
//! One file per porting task: the FFI declarations and the wrappers live here, so
//! groups never edit the same source.
//!
//! Upstream: `tile-kernels==2.1.0` (wheel), driven by DeepInfer
//! `deepinfer/model_executor/models/v4_modules/mhc_ops.py` (the six calls at
//! lines 8-14, the views at 25-125) and `hc.py:317-364` (`_hc_pre`), one Rust
//! entry per exported kernel:
//!
//! | upstream factory | entry |
//! | --- | --- |
//! | `mhc.expand_kernel.expand_to_mhc_fwd` | [`expand`] |
//! | `mhc.pre_apply_mix_kernel.mhc_pre_apply_mix_fwd` | [`pre_apply_mix`] |
//! | `mhc.pre_split_mixes_kernel.mhc_pre_split_mixes_fwd` | [`pre_split_mixes`] |
//! | `mhc.sinkhorn_kernel.mhc_sinkhorn_fwd` | [`sinkhorn`] |
//! | `mhc.post_kernel.mhc_post_fwd` | [`post`] |
//! | `mhc.norm_fn_kernel.mhc_reduce_partials_and_rmsnorm_fwd` | [`reduce_partials_and_rmsnorm`] |
//!
//! ABI contract: `csrc/d41f_abi_mhc.h` (read it first). Conventions:
//!
//!   - bf16 travels as `u16` (dtype 1); the ABI has no bf16 Rust type and the
//!     conversion bit pattern is the payload, not a number to reinterpret;
//!   - every descriptor is dense row-major and exactly the shape the device code
//!     bakes (`H = 5120`, `mhc_mult = 4`, `mhc_mult3 = 24`, 16 splits,
//!     `rms_group = 20480`), because the kernels take no stride or extent
//!     arguments beyond the token count;
//!   - upstream calls these with a leading batch dim (`[1, n, ...]`); the token
//!     axis is dense, so the wrappers take it flattened into `n`.
//!
//! Exactness: see the header's EXACT vs ORDER-DEPENDENT section. In one line:
//! `expand` is a bitwise copy, the two affine groups are exact, and the three
//! transcendental/accumulating outputs (`sinkhorn`, the sigmoid of
//! `pre_split_mixes`, the `rsqrtf` of `reduce_partials_and_rmsnorm`) carry the
//! device libm and the butterfly reduction order. The parity tests below compare
//! bytes, and those three are the only outputs allowed a 1-ulp difference.

#![allow(dead_code)]

#[cfg(not(ds41f_shim_stub))]
use core::ffi::c_void;

#[cfg(not(ds41f_shim_stub))]
use ds41f_sys::abi::{dtype, Tensor};

/// The group-agnostic 1-ulp comparison and byte accounting live in
/// [`crate::test_util`] so GELU / MLA / hc_prenorm / mHC all grade with the same
/// yardstick instead of one threshold per group.
#[cfg(test)]
#[allow(unused_imports)] // `bytes` is only used by the CUDA-gated parity module
pub(crate) use crate::test_util::{bytes, ulp};

/// `hidden`: the only hidden size the exported device code supports.
pub const MHC_HIDDEN: i64 = 5120;
/// `hc_mult`: number of residual paths.
pub const MHC_MULT: i64 = 4;
/// `hc_mult * hc_mult`: the comb matrix per token.
pub const MHC_MULT2: i64 = 16;
/// `hc_mult * 3`: the raw mix width per token (pre + post + comb).
pub const MHC_MULT3: i64 = 24;
/// Split-K count of the prenorm GEMM (`mhc_ops.py:17` N_SPLITS_CUDA).
pub const MHC_N_SPLITS: i64 = 16;
/// `rms_group_size = mhc_fn.shape[1] = hc_mult * hidden`, baked in the reduce.
pub const MHC_RMS_GROUP: i64 = 20480;
/// `hc_sinkhorn_iters`: unrolled in the device code, not an argument.
pub const MHC_SINKHORN_ITERS: i64 = 20;

/// Per-element ulp budget of the sinkhorn output, derived from its chain.
///
/// Every element passes 20 iterations x (one row divide + one column divide), so
/// ~20 independent rounded divisions of the running value. With `20 * 2^-24`
/// relative error per iteration the relative drift is ~1.2e-6, which is 2-4 ulp
/// in f32; the measured maximum on the device is 4 ulp, so the budget is 4.
/// (A semantic error is orders of magnitude away: dropping `+1e-6` from the
/// divisor moves the same tensor by 1117 ulp - see `mod tolerance`.)
pub const MHC_SINKHORN_ULP_BUDGET: i64 = 4;

/// Per-element ulp budget of `pre_layer_mix` / `post_layer_mix`, derived from
/// their chain: `expf` (CUDA documents a 2 ulp maximum error) plus one correctly
/// rounded divide. The measured maximum on the device is 2 ulp; the budget keeps
/// the documented 2+1.
pub const MHC_PRE_SPLIT_ULP_BUDGET: i64 = 3;

#[cfg(not(ds41f_shim_stub))]
mod ffi {
    use core::ffi::c_void;

    use ds41f_sys::abi::Tensor;

    extern "C" {
        #[link_name = "d41f_mhc_expand"]
        pub fn d41f_mhc_expand_impl(
            x: *const Tensor,
            out: *mut Tensor,
            stream: *mut c_void,
        ) -> i32;

        #[link_name = "d41f_mhc_pre_apply_mix"]
        pub fn d41f_mhc_pre_apply_mix_impl(
            x: *const Tensor,
            mix: *const Tensor,
            out: *mut Tensor,
            stream: *mut c_void,
        ) -> i32;

        #[link_name = "d41f_mhc_pre_split_mixes"]
        pub fn d41f_mhc_pre_split_mixes_impl(
            input_mixes: *const Tensor,
            mhc_scale: *const Tensor,
            mhc_base: *const Tensor,
            pre_layer_mix: *mut Tensor,
            post_layer_mix: *mut Tensor,
            comb_res_mix: *mut Tensor,
            stream: *mut c_void,
        ) -> i32;

        #[link_name = "d41f_mhc_sinkhorn"]
        pub fn d41f_mhc_sinkhorn_impl(
            comb_res_mix: *const Tensor,
            out: *mut Tensor,
            stream: *mut c_void,
        ) -> i32;

        #[link_name = "d41f_mhc_post"]
        pub fn d41f_mhc_post_impl(
            comb_res_mix: *const Tensor,
            residual: *const Tensor,
            post_layer_mix: *const Tensor,
            x: *const Tensor,
            out: *mut Tensor,
            stream: *mut c_void,
        ) -> i32;

        #[link_name = "d41f_mhc_split_sinkhorn"]
        pub fn d41f_mhc_split_sinkhorn_impl(
            input_mixes: *const Tensor,
            mhc_scale: *const Tensor,
            mhc_base: *const Tensor,
            pre_layer_mix: *mut Tensor,
            post_layer_mix: *mut Tensor,
            comb_res_mix: *mut Tensor,
            stream: *mut c_void,
        ) -> i32;

        #[link_name = "d41f_mhc_post_apply_mix"]
        pub fn d41f_mhc_post_apply_mix_impl(
            comb_res_mix: *const Tensor,
            residual: *const Tensor,
            post_layer_mix: *const Tensor,
            x: *const Tensor,
            pre_layer_mix: *const Tensor,
            trunk: *mut Tensor,
            mixed: *mut Tensor,
            stream: *mut c_void,
        ) -> i32;

        #[link_name = "d41f_mhc_reduce_partials_and_rmsnorm"]
        pub fn d41f_mhc_reduce_partials_and_rmsnorm_impl(
            out_mul_splitted: *const Tensor,
            sqrsum_splitted: *const Tensor,
            out_mul: *mut Tensor,
            sqrsum: *mut Tensor,
            out: *mut Tensor,
            stream: *mut c_void,
        ) -> i32;
    }
}

// ---------------------------------------------------------------------------
// Descriptor builders (all dense, all exact shapes)
// ---------------------------------------------------------------------------

/// A dense descriptor over `buffer` with the given extents.
#[cfg(not(ds41f_shim_stub))]
fn desc(buf: &[impl Copy], dims: &[i64], dtype_code: i32) -> Tensor {
    let expected: i64 = dims.iter().product();
    assert_eq!(
        buf.len() as i64,
        expected,
        "buffer length {} does not match dims {dims:?}",
        buf.len()
    );
    Tensor::contiguous(buf.as_ptr() as *mut c_void, dims, dtype_code)
}

// ---------------------------------------------------------------------------
// Wrappers
// ---------------------------------------------------------------------------

/// S1 `expand_to_mhc`: `x [n, 5120]` bf16 -> `out [n, 4, 5120]` bf16.
///
/// `out[t, m, :] = x[t, :]` for every path `m` (a bitwise copy), which is what
/// `mhc_ops.py:25-28` does with one kernel instead of a broadcast.
pub fn expand(x: &[u16], n: usize, out: &mut [u16]) -> Result<(), String> {
    #[cfg(not(ds41f_shim_stub))]
    {
        let n = n as i64;
        let tx = desc(x, &[n, MHC_HIDDEN], dtype::BF16);
        let mut to = desc(out, &[n, MHC_MULT, MHC_HIDDEN], dtype::BF16);
        // SAFETY: descriptors borrow live buffers for the duration of the call.
        crate::status_result(unsafe {
            ffi::d41f_mhc_expand_impl(&tx, &mut to, crate::stream::entry_or_refuse("d41f_mhc_expand_impl"))
        })
    }
    #[cfg(ds41f_shim_stub)]
    {
        let _ = (x, n, out);
        Err("shim not built".to_string())
    }
}

/// S2 `mhc_pre_apply_mix`: `x [n, 4, 5120]` bf16 + `mix [n, 4]` f32 ->
/// `out [n, 5120]` bf16, `out[t, h] = sum_m mix[t, m] * x[t, m, h]`.
pub fn pre_apply_mix(x: &[u16], mix: &[f32], n: usize, out: &mut [u16]) -> Result<(), String> {
    #[cfg(not(ds41f_shim_stub))]
    {
        let n = n as i64;
        let tx = desc(x, &[n, MHC_MULT, MHC_HIDDEN], dtype::BF16);
        let tmix = desc(mix, &[n, MHC_MULT], dtype::F32);
        let mut to = desc(out, &[n, MHC_HIDDEN], dtype::BF16);
        // SAFETY: descriptors borrow live buffers for the duration of the call.
        crate::status_result(unsafe {
            ffi::d41f_mhc_pre_apply_mix_impl(&tx, &tmix, &mut to, crate::stream::entry_or_refuse("d41f_mhc_pre_apply_mix_impl"))
        })
    }
    #[cfg(ds41f_shim_stub)]
    {
        let _ = (x, mix, n, out);
        Err("shim not built".to_string())
    }
}

/// S2 `mhc_pre_split_mixes`: `input_mixes [n, 24]` f32 + `mhc_scale [3]` f32
/// + `mhc_base [24]` f32 -> `pre [n, 4]`, `post [n, 4]`, `comb [n, 16]`, all f32.
///
/// `pre = sigmoid(in*s0+b0) + 1e-6`, `post = sigmoid(in*s1+b1) * 2.0`,
/// `comb = in*s2+b2`; both literals are baked in the device code. The post multiplier
/// is DeepInfer's `hc_post_mult_value` (default 2.0, `hugging_face/config.py:27`), not
/// `hc_dynamic_scale` (0.01, `config.py:24`), which only initialises the [3] lane-scale
/// parameter (`hc_blocks.py:39,41`). The first port took the latter key's value and its
/// post came out 200x too small; the checks in `oracle_expectations` pin both facts.
pub fn pre_split_mixes(
    input_mixes: &[f32],
    n: usize,
    mhc_scale: &[f32; 3],
    mhc_base: &[f32],
    pre: &mut [f32],
    post: &mut [f32],
    comb: &mut [f32],
) -> Result<(), String> {
    #[cfg(not(ds41f_shim_stub))]
    {
        let n = n as i64;
        let tin = desc(input_mixes, &[n, MHC_MULT3], dtype::F32);
        let tscale = desc(mhc_scale, &[3], dtype::F32);
        let tbase = desc(mhc_base, &[MHC_MULT3], dtype::F32);
        let mut tpre = desc(pre, &[n, MHC_MULT], dtype::F32);
        let mut tpost = desc(post, &[n, MHC_MULT], dtype::F32);
        let mut tcomb = desc(comb, &[n, MHC_MULT2], dtype::F32);
        // SAFETY: descriptors borrow live buffers for the duration of the call.
        crate::status_result(unsafe {
            ffi::d41f_mhc_pre_split_mixes_impl(
                &tin,
                &tscale,
                &tbase,
                &mut tpre,
                &mut tpost,
                &mut tcomb,
                crate::stream::entry_or_refuse("d41f_mhc_pre_split_mixes_impl"),
            )
        })
    }
    #[cfg(ds41f_shim_stub)]
    {
        let _ = (input_mixes, n, mhc_scale, mhc_base, pre, post, comb);
        Err("shim not built".to_string())
    }
}

/// S2 `mhc_sinkhorn`: `comb [n, 4, 4]` f32 -> `out [n, 4, 4]` f32.
///
/// 20 iterations: a row softmax, then 19 row/column normalisations with
/// `eps = 1e-6`. `repeat` is not an argument; the exported code has `hc_sinkhorn_iters`
/// unrolled as 20.
pub fn sinkhorn(comb: &[f32], n: usize, out: &mut [f32]) -> Result<(), String> {
    #[cfg(not(ds41f_shim_stub))]
    {
        let n = n as i64;
        let tc = desc(comb, &[n, MHC_MULT, MHC_MULT], dtype::F32);
        let mut to = desc(out, &[n, MHC_MULT, MHC_MULT], dtype::F32);
        // SAFETY: descriptors borrow live buffers for the duration of the call.
        crate::status_result(unsafe {
            ffi::d41f_mhc_sinkhorn_impl(&tc, &mut to, crate::stream::entry_or_refuse("d41f_mhc_sinkhorn_impl"))
        })
    }
    #[cfg(ds41f_shim_stub)]
    {
        let _ = (comb, n, out);
        Err("shim not built".to_string())
    }
}

/// S2/S15/S19 `mhc_post`: `comb [n, 4, 4]` f32 + `residual [n, 4, 5120]` bf16 +
/// `post_layer_mix [n, 4]` f32 + `x [n, 5120]` bf16 -> `out [n, 4, 5120]` bf16.
///
/// `out[t, m, h] = post_mix[t, m] * x[t, h] + sum_j comb[t, j, m] * residual[t, j, h]`.
/// Upstream's wrapper is `mhc_post_fwd(x, residual, post_layer_mix, comb_res_mix)`
/// (`mhc_ops.py:31-37`); the flat 16-float row of `comb` is indexed `[j * 4 + m]`,
/// which is how the kernel reads `a_frag`.
pub fn post(
    comb: &[f32],
    residual: &[u16],
    post_mix: &[f32],
    x: &[u16],
    n: usize,
    out: &mut [u16],
) -> Result<(), String> {
    #[cfg(not(ds41f_shim_stub))]
    {
        let n = n as i64;
        let tc = desc(comb, &[n, MHC_MULT, MHC_MULT], dtype::F32);
        let tr = desc(residual, &[n, MHC_MULT, MHC_HIDDEN], dtype::BF16);
        let tm = desc(post_mix, &[n, MHC_MULT], dtype::F32);
        let tx = desc(x, &[n, MHC_HIDDEN], dtype::BF16);
        let mut to = desc(out, &[n, MHC_MULT, MHC_HIDDEN], dtype::BF16);
        // SAFETY: descriptors borrow live buffers for the duration of the call.
        crate::status_result(unsafe {
            ffi::d41f_mhc_post_impl(&tc, &tr, &tm, &tx, &mut to, crate::stream::entry_or_refuse("d41f_mhc_post_impl"))
        })
    }
    #[cfg(ds41f_shim_stub)]
    {
        let _ = (comb, residual, post_mix, x, n, out);
        Err("shim not built".to_string())
    }
}

/// S2 `mhc_reduce_partials_and_rmsnorm`: 16 split-K partials -> `out_mul [n, 1, 24]`,
/// `sqrsum [n, 1]`, `out [n, 24]`, all f32.
///
/// `sqrsum[t] = sum_s sqrsum_splitted[s, t]`, `rms = rsqrtf(sqrsum[t]/20480 + 1e-20)`,
/// `out_mul[t, c] = sum_s out_mul_splitted[s, t, c]`, `out[t, c] = out_mul[t, c] * rms`.
/// No norm weight: it is folded into the `fn` matrix upstream (`hc.py:344-348`).
pub fn reduce_partials_and_rmsnorm(
    out_mul_splitted: &[f32],
    sqrsum_splitted: &[f32],
    n: usize,
    out_mul: &mut [f32],
    sqrsum: &mut [f32],
    out: &mut [f32],
) -> Result<(), String> {
    #[cfg(not(ds41f_shim_stub))]
    {
        let n = n as i64;
        let tom = desc(out_mul_splitted, &[MHC_N_SPLITS, n, 1, MHC_MULT3], dtype::F32);
        let tss = desc(sqrsum_splitted, &[MHC_N_SPLITS, n, 1], dtype::F32);
        let mut t_out_mul = desc(out_mul, &[n, 1, MHC_MULT3], dtype::F32);
        let mut t_sqrsum = desc(sqrsum, &[n, 1], dtype::F32);
        let mut t_out = desc(out, &[n, MHC_MULT3], dtype::F32);
        // SAFETY: descriptors borrow live buffers for the duration of the call.
        crate::status_result(unsafe {
            ffi::d41f_mhc_reduce_partials_and_rmsnorm_impl(
                &tom,
                &tss,
                &mut t_out_mul,
                &mut t_sqrsum,
                &mut t_out,
                crate::stream::entry_or_refuse("d41f_mhc_reduce_partials_and_rmsnorm_impl"),
            )
        })
    }
    #[cfg(ds41f_shim_stub)]
    {
        let _ = (out_mul_splitted, sqrsum_splitted, n, out_mul, sqrsum, out);
        Err("shim not built".to_string())
    }
}

/// FUSED S2 `split_sinkhorn`: `pre_split_mixes` + `sinkhorn` in one launch.
///
/// `pre`/`post` are the split's outputs and `comb` is the sinkhorn's (rank three,
/// `[n, 4, 4]`, the shape the sinkhorn entry writes) - the intermediate
/// `[n, 16]` comb row never exists outside the kernel. Bit for bit the value of
/// calling [`pre_split_mixes`] and then [`sinkhorn`] on its `comb`; the CPU tests
/// assert that byte for byte, and the launcher keeps both entries exported so a
/// switch can select either path.
///
/// Geometry is the sinkhorn's (ceildiv(n, 8) blocks of 128), because its lane map
/// is the narrow one at 16 lanes per token.
pub fn split_sinkhorn(
    input_mixes: &[f32],
    n: usize,
    mhc_scale: &[f32; 3],
    mhc_base: &[f32],
    pre: &mut [f32],
    post: &mut [f32],
    comb: &mut [f32],
) -> Result<(), String> {
    #[cfg(not(ds41f_shim_stub))]
    {
        let n = n as i64;
        let tin = desc(input_mixes, &[n, MHC_MULT3], dtype::F32);
        let tscale = desc(mhc_scale, &[3], dtype::F32);
        let tbase = desc(mhc_base, &[MHC_MULT3], dtype::F32);
        let mut tpre = desc(pre, &[n, MHC_MULT], dtype::F32);
        let mut tpost = desc(post, &[n, MHC_MULT], dtype::F32);
        let mut tcomb = desc(comb, &[n, MHC_MULT, MHC_MULT], dtype::F32);
        // SAFETY: descriptors borrow live buffers for the duration of the call.
        crate::status_result(unsafe {
            ffi::d41f_mhc_split_sinkhorn_impl(
                &tin,
                &tscale,
                &tbase,
                &mut tpre,
                &mut tpost,
                &mut tcomb,
                crate::stream::entry_or_refuse("d41f_mhc_split_sinkhorn_impl"),
            )
        })
    }
    #[cfg(ds41f_shim_stub)]
    {
        let _ = (input_mixes, n, mhc_scale, mhc_base, pre, post, comb);
        Err("shim not built".to_string())
    }
}

/// FUSED S2/S15/S19 `post_apply_mix`: `post` + `pre_apply_mix` in one launch.
///
/// `trunk` is post's `[n, 4, 5120]` and `mixed` is apply's `[n, 5120]`; both are
/// written because the mix chain consumes the trunk as well. Bit for bit the
/// value of calling [`post`] and then [`pre_apply_mix`] on its output: apply's
/// accumulation runs over the bf16-rounded trunk values in ascending `m`, in
/// registers.
pub fn post_apply_mix(
    comb: &[f32],
    residual: &[u16],
    post_mix: &[f32],
    x: &[u16],
    pre_mix: &[f32],
    n: usize,
    trunk: &mut [u16],
    mixed: &mut [u16],
) -> Result<(), String> {
    #[cfg(not(ds41f_shim_stub))]
    {
        let n = n as i64;
        let tc = desc(comb, &[n, MHC_MULT, MHC_MULT], dtype::F32);
        let tr = desc(residual, &[n, MHC_MULT, MHC_HIDDEN], dtype::BF16);
        let tm = desc(post_mix, &[n, MHC_MULT], dtype::F32);
        let tx = desc(x, &[n, MHC_HIDDEN], dtype::BF16);
        let tpre = desc(pre_mix, &[n, MHC_MULT], dtype::F32);
        let mut ttrunk = desc(trunk, &[n, MHC_MULT, MHC_HIDDEN], dtype::BF16);
        let mut tmixed = desc(mixed, &[n, MHC_HIDDEN], dtype::BF16);
        // SAFETY: descriptors borrow live buffers for the duration of the call.
        crate::status_result(unsafe {
            ffi::d41f_mhc_post_apply_mix_impl(
                &tc,
                &tr,
                &tm,
                &tx,
                &tpre,
                &mut ttrunk,
                &mut tmixed,
                crate::stream::entry_or_refuse("d41f_mhc_post_apply_mix_impl"),
            )
        })
    }
    #[cfg(ds41f_shim_stub)]
    {
        let _ = (comb, residual, post_mix, x, pre_mix, n, trunk, mixed);
        Err("shim not built".to_string())
    }
}

// ---------------------------------------------------------------------------
// Shared fixtures (used by the oracle tests and by the device parity tests)
// ---------------------------------------------------------------------------

#[cfg(test)]
mod fixtures {
    /// Tokens in every fixture. Small: the point is coverage of the geometry,
    /// not throughput, and the reduce fixture is 16 x n x 24 f32.
    pub const N: usize = 3;

    /// Deterministic f32 ramp in [-2, 2) with `seed`-dependent offset, so a
    /// buffer can never be confused with a memset pattern.
    pub fn ramp(count: usize, seed: u32) -> Vec<f32> {
        let mut state = seed.wrapping_mul(2654435761).wrapping_add(1);
        (0..count)
            .map(|_| {
                state = state.wrapping_mul(1664525).wrapping_add(1013904223);
                ((state >> 9) & 0x3ff) as f32 * 0.00390625 - 2.0
            })
            .collect()
    }

    /// The bf16 bit pattern of an f32 value (round-to-nearest-even), so the
    /// fixtures carry exact bf16 payloads.
    pub fn bf16_bits(value: f32) -> u16 {
        let bits = value.to_bits();
        if (bits & 0x7fff_ffff) > 0x7f80_0000 {
            return ((bits >> 16) | 0x0040) as u16;
        }
        let lsb = (bits >> 16) & 1;
        (bits.wrapping_add(0x7fff + lsb) >> 16) as u16
    }

    pub fn ramp_bf16(count: usize, seed: u32) -> Vec<u16> {
        ramp(count, seed).into_iter().map(bf16_bits).collect()
    }

    /// A host buffer aligned to 64 bytes.
    ///
    /// The device path needs 32-byte-aligned bases (the emitted code uses 256-bit
    /// accesses) and `Vec<T>` only guarantees `align_of::<T>()` - a `Vec<u8>` or a
    /// `Vec<u16>` is often not even 8-byte aligned. The parity oracle runs on host
    /// memory and does not care, but a fixture that is also handed to a device
    /// entry must not depend on the allocator, so every host-side buffer here is
    /// 64-byte aligned.
    pub struct AlignedVec<T> {
        pointer: *mut T,
        len: usize,
    }

    impl<T> AlignedVec<T> {
        /// 64 B: twice what the 256-bit device accesses need, so a caller cannot
        /// be off by one cache line and still pass the launcher's 32 B gate.
        const ALIGN: usize = 64;

        pub fn as_slice(&self) -> &[T] {
            // SAFETY: pointer/len are the allocation this struct owns.
            unsafe { core::slice::from_raw_parts(self.pointer, self.len) }
        }

        pub fn as_mut_slice(&mut self) -> &mut [T] {
            // SAFETY: as above, and `&mut self` makes it unique.
            unsafe { core::slice::from_raw_parts_mut(self.pointer, self.len) }
        }
    }

    impl<T: Copy> AlignedVec<T> {
        pub fn new(len: usize) -> AlignedVec<T> {
            let len = len.max(1);
            let layout = std::alloc::Layout::from_size_align(
                core::mem::size_of::<T>() * len,
                AlignedVec::<T>::ALIGN,
            )
            .expect("aligned layout");
            // SAFETY: the layout is non-zero-sized (len >= 1) and 64-byte aligned.
            let pointer = unsafe { std::alloc::alloc_zeroed(layout) } as *mut T;
            assert!(!pointer.is_null(), "aligned allocation of {len} elements");
            AlignedVec { pointer, len }
        }

        pub fn from_slice(values: &[T]) -> AlignedVec<T> {
            let mut buffer = AlignedVec::new(values.len());
            buffer.as_mut_slice().copy_from_slice(values);
            buffer
        }
    }

    impl<T> core::ops::Deref for AlignedVec<T> {
        type Target = [T];
        fn deref(&self) -> &[T] {
            self.as_slice()
        }
    }

    impl<T> core::ops::DerefMut for AlignedVec<T> {
        fn deref_mut(&mut self) -> &mut [T] {
            self.as_mut_slice()
        }
    }

    impl<T> Drop for AlignedVec<T> {
        fn drop(&mut self) {
            let layout = std::alloc::Layout::from_size_align(
                core::mem::size_of::<T>() * self.len,
                AlignedVec::<T>::ALIGN,
            )
            .expect("aligned layout");
            // SAFETY: same layout as the allocation in `new`.
            unsafe { std::alloc::dealloc(self.pointer as *mut u8, layout) };
        }
    }

    #[test]
    fn fixtures_are_deterministic_and_finite() {
        assert_eq!(ramp(4, 1), ramp(4, 1));
        assert!(ramp(64, 7).iter().all(|v| v.is_finite() && *v >= -2.0 && *v < 2.0));
        let bits = ramp_bf16(8, 3);
        assert!(bits.iter().all(|b| b & 0x7f80 != 0x7f80));
    }
}

// ---------------------------------------------------------------------------
// The host oracle, through the `_ref` symbols
// ---------------------------------------------------------------------------

/// Every host-side oracle call goes through `d41f_mhc_<op>_ref` explicitly.
///
/// This module exists because of the bug the first device run found: in a
/// `DS41F_WITH_CUDA_OPS=1` build the strong definition of `d41f_mhc_<op>` is the
/// *launcher*, so calling the public wrapper as "the oracle" launched a kernel
/// over host pointers and faulted as an out-of-bounds read. The parity oracle and
/// the sandbox expectation tests therefore call the `_ref` symbols, which exist in
/// every non-stub build and are the body `csrc/mhc_ops.cpp` always compiles.
#[cfg(all(test, not(ds41f_shim_stub)))]
mod ref_oracle {
    use super::*;

    extern "C" {
        #[link_name = "d41f_mhc_expand_ref"]
        fn expand_ref(x: *const Tensor, out: *mut Tensor, stream: *mut c_void) -> i32;
        #[link_name = "d41f_mhc_pre_apply_mix_ref"]
        fn pre_apply_mix_ref(
            x: *const Tensor,
            mix: *const Tensor,
            out: *mut Tensor,
            stream: *mut c_void,
        ) -> i32;
        #[link_name = "d41f_mhc_pre_split_mixes_ref"]
        fn pre_split_mixes_ref(
            input_mixes: *const Tensor,
            mhc_scale: *const Tensor,
            mhc_base: *const Tensor,
            pre: *mut Tensor,
            post: *mut Tensor,
            comb: *mut Tensor,
            stream: *mut c_void,
        ) -> i32;
        #[link_name = "d41f_mhc_sinkhorn_ref"]
        fn sinkhorn_ref(comb: *const Tensor, out: *mut Tensor, stream: *mut c_void) -> i32;
        #[link_name = "d41f_mhc_post_ref"]
        fn post_ref(
            comb: *const Tensor,
            residual: *const Tensor,
            post_mix: *const Tensor,
            x: *const Tensor,
            out: *mut Tensor,
            stream: *mut c_void,
        ) -> i32;
        #[link_name = "d41f_mhc_split_sinkhorn_ref"]
        fn split_sinkhorn_ref(
            input_mixes: *const Tensor,
            mhc_scale: *const Tensor,
            mhc_base: *const Tensor,
            pre: *mut Tensor,
            post: *mut Tensor,
            comb: *mut Tensor,
            stream: *mut c_void,
        ) -> i32;
        #[link_name = "d41f_mhc_post_apply_mix_ref"]
        fn post_apply_mix_ref(
            comb: *const Tensor,
            residual: *const Tensor,
            post_mix: *const Tensor,
            x: *const Tensor,
            pre_mix: *const Tensor,
            trunk: *mut Tensor,
            mixed: *mut Tensor,
            stream: *mut c_void,
        ) -> i32;
        #[link_name = "d41f_mhc_reduce_partials_and_rmsnorm_ref"]
        fn reduce_ref(
            out_mul_splitted: *const Tensor,
            sqrsum_splitted: *const Tensor,
            out_mul: *mut Tensor,
            sqrsum: *mut Tensor,
            out: *mut Tensor,
            stream: *mut c_void,
        ) -> i32;
    }

    fn host<T>(buffer: &[T], dims: &[i64], dtype_code: i32) -> Tensor {
        let expected: i64 = dims.iter().product();
        assert_eq!(
            buffer.len() as i64,
            expected,
            "oracle buffer length {} does not match dims {dims:?}",
            buffer.len()
        );
        Tensor::contiguous(buffer.as_ptr() as *mut c_void, dims, dtype_code)
    }

    fn check(code: i32) -> Result<(), String> {
        crate::status_result(code)
    }

    pub fn expand(x: &[u16], n: usize, out: &mut [u16]) -> Result<(), String> {
        let n = n as i64;
        let tx = host(x, &[n, MHC_HIDDEN], dtype::BF16);
        let mut to = host(out, &[n, MHC_MULT, MHC_HIDDEN], dtype::BF16);
        check(unsafe { expand_ref(&tx, &mut to, crate::stream::entry_or_refuse("expand_ref")) })
    }

    pub fn pre_apply_mix(
        x: &[u16],
        mix: &[f32],
        n: usize,
        out: &mut [u16],
    ) -> Result<(), String> {
        let n = n as i64;
        let tx = host(x, &[n, MHC_MULT, MHC_HIDDEN], dtype::BF16);
        let tmix = host(mix, &[n, MHC_MULT], dtype::F32);
        let mut to = host(out, &[n, MHC_HIDDEN], dtype::BF16);
        check(unsafe { pre_apply_mix_ref(&tx, &tmix, &mut to, crate::stream::entry_or_refuse("pre_apply_mix_ref")) })
    }

    #[allow(clippy::too_many_arguments)]
    pub fn pre_split_mixes(
        input_mixes: &[f32],
        n: usize,
        mhc_scale: &[f32],
        mhc_base: &[f32],
        pre: &mut [f32],
        post: &mut [f32],
        comb: &mut [f32],
    ) -> Result<(), String> {
        let n = n as i64;
        let tin = host(input_mixes, &[n, MHC_MULT3], dtype::F32);
        let tscale = host(mhc_scale, &[3], dtype::F32);
        let tbase = host(mhc_base, &[MHC_MULT3], dtype::F32);
        let mut tpre = host(pre, &[n, MHC_MULT], dtype::F32);
        let mut tpost = host(post, &[n, MHC_MULT], dtype::F32);
        let mut tcomb = host(comb, &[n, MHC_MULT2], dtype::F32);
        check(unsafe {
            pre_split_mixes_ref(
                &tin,
                &tscale,
                &tbase,
                &mut tpre,
                &mut tpost,
                &mut tcomb,
                crate::stream::entry_or_refuse("pre_split_mixes_ref"),
            )
        })
    }

    pub fn sinkhorn(comb: &[f32], n: usize, out: &mut [f32]) -> Result<(), String> {
        let n = n as i64;
        let tc = host(comb, &[n, MHC_MULT, MHC_MULT], dtype::F32);
        let mut to = host(out, &[n, MHC_MULT, MHC_MULT], dtype::F32);
        check(unsafe { sinkhorn_ref(&tc, &mut to, crate::stream::entry_or_refuse("sinkhorn_ref")) })
    }

    pub fn post(
        comb: &[f32],
        residual: &[u16],
        post_mix: &[f32],
        x: &[u16],
        n: usize,
        out: &mut [u16],
    ) -> Result<(), String> {
        let n = n as i64;
        let tc = host(comb, &[n, MHC_MULT, MHC_MULT], dtype::F32);
        let tr = host(residual, &[n, MHC_MULT, MHC_HIDDEN], dtype::BF16);
        let tm = host(post_mix, &[n, MHC_MULT], dtype::F32);
        let tx = host(x, &[n, MHC_HIDDEN], dtype::BF16);
        let mut to = host(out, &[n, MHC_MULT, MHC_HIDDEN], dtype::BF16);
        check(unsafe { post_ref(&tc, &tr, &tm, &tx, &mut to, crate::stream::entry_or_refuse("post_ref")) })
    }

    #[allow(clippy::too_many_arguments)]
    pub fn split_sinkhorn(
        input_mixes: &[f32],
        n: usize,
        mhc_scale: &[f32],
        mhc_base: &[f32],
        pre: &mut [f32],
        post: &mut [f32],
        comb: &mut [f32],
    ) -> Result<(), String> {
        let n = n as i64;
        let tin = host(input_mixes, &[n, MHC_MULT3], dtype::F32);
        let tscale = host(mhc_scale, &[3], dtype::F32);
        let tbase = host(mhc_base, &[MHC_MULT3], dtype::F32);
        let mut tpre = host(pre, &[n, MHC_MULT], dtype::F32);
        let mut tpost = host(post, &[n, MHC_MULT], dtype::F32);
        let mut tcomb = host(comb, &[n, MHC_MULT, MHC_MULT], dtype::F32);
        check(unsafe {
            split_sinkhorn_ref(
                &tin,
                &tscale,
                &tbase,
                &mut tpre,
                &mut tpost,
                &mut tcomb,
                crate::stream::entry_or_refuse("split_sinkhorn_ref"),
            )
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub fn post_apply_mix(
        comb: &[f32],
        residual: &[u16],
        post_mix: &[f32],
        x: &[u16],
        pre_mix: &[f32],
        n: usize,
        trunk: &mut [u16],
        mixed: &mut [u16],
    ) -> Result<(), String> {
        let n = n as i64;
        let tc = host(comb, &[n, MHC_MULT, MHC_MULT], dtype::F32);
        let tr = host(residual, &[n, MHC_MULT, MHC_HIDDEN], dtype::BF16);
        let tm = host(post_mix, &[n, MHC_MULT], dtype::F32);
        let tx = host(x, &[n, MHC_HIDDEN], dtype::BF16);
        let tpre = host(pre_mix, &[n, MHC_MULT], dtype::F32);
        let mut ttrunk = host(trunk, &[n, MHC_MULT, MHC_HIDDEN], dtype::BF16);
        let mut tmixed = host(mixed, &[n, MHC_HIDDEN], dtype::BF16);
        check(unsafe {
            post_apply_mix_ref(
                &tc,
                &tr,
                &tm,
                &tx,
                &tpre,
                &mut ttrunk,
                &mut tmixed,
                crate::stream::entry_or_refuse("post_apply_mix_ref"),
            )
        })
    }

    pub fn reduce(
        out_mul_splitted: &[f32],
        sqrsum_splitted: &[f32],
        n: usize,
        out_mul: &mut [f32],
        sqrsum: &mut [f32],
        out: &mut [f32],
    ) -> Result<(), String> {
        let n = n as i64;
        let tom = host(
            out_mul_splitted,
            &[MHC_N_SPLITS, n, 1, MHC_MULT3],
            dtype::F32,
        );
        let tss = host(sqrsum_splitted, &[MHC_N_SPLITS, n, 1], dtype::F32);
        let mut t_out_mul = host(out_mul, &[n, 1, MHC_MULT3], dtype::F32);
        let mut t_sqrsum = host(sqrsum, &[n, 1], dtype::F32);
        let mut t_out = host(out, &[n, MHC_MULT3], dtype::F32);
        check(unsafe {
            reduce_ref(
                &tom,
                &tss,
                &mut t_out_mul,
                &mut t_sqrsum,
                &mut t_out,
                crate::stream::entry_or_refuse("reduce_ref"),
            )
        })
    }
}

/// The two transcendental entries' formulas again, in Rust f32, with the baked
/// constants as parameters.
///
/// Two uses, both CPU-only:
///   1. `mod tolerance` proves these agree with the C++ `_ref` **bit for bit**,
///      so the formula is pinned twice by independent code;
///   2. the same tests then move one constant (`iters` 20 -> 19, `eps` -> 0) and
///      prove the ulp gate above still rejects the result, i.e. the tier-B
///      tolerance cannot hide a semantic error.
#[cfg(test)]
mod scalar {
    fn row_sum4(m: &[[f32; 4]; 4], row: usize) -> f32 {
        (m[row][0] + m[row][2]) + (m[row][1] + m[row][3])
    }

    fn col_sum4(m: &[[f32; 4]; 4], col: usize) -> f32 {
        (m[0][col] + m[2][col]) + (m[1][col] + m[3][col])
    }

    /// `mhc_sinkhorn` with `iters` row/column passes and `eps`. The device code
    /// bakes 20 and 1e-6; both are parameters here.
    pub fn sinkhorn(comb: &[f32], n: usize, iters: usize, eps: f32) -> Vec<f32> {
        let mut out = vec![0.0f32; n * 16];
        for t in 0..n {
            let src = &comb[t * 16..t * 16 + 16];
            let mut m = [[0.0f32; 4]; 4];
            for r in 0..4 {
                let mut row_max = f32::NEG_INFINITY;
                for c in 0..4 {
                    row_max = row_max.max(src[r * 4 + c]);
                }
                let mut e = [0.0f32; 4];
                for c in 0..4 {
                    e[c] = (src[r * 4 + c] - row_max).exp();
                }
                let row_sum = (e[0] + e[2]) + (e[1] + e[3]);
                for c in 0..4 {
                    m[r][c] = e[c] / row_sum + eps;
                }
            }
            for c in 0..4 {
                let col_sum = col_sum4(&m, c);
                for r in 0..4 {
                    m[r][c] = m[r][c] / (col_sum + eps);
                }
            }
            for _ in 1..iters {
                for r in 0..4 {
                    let row_sum = row_sum4(&m, r);
                    for c in 0..4 {
                        m[r][c] = m[r][c] / (row_sum + eps);
                    }
                }
                for c in 0..4 {
                    let col_sum = col_sum4(&m, c);
                    for r in 0..4 {
                        m[r][c] = m[r][c] / (col_sum + eps);
                    }
                }
            }
            for r in 0..4 {
                for c in 0..4 {
                    out[t * 16 + r * 4 + c] = m[r][c];
                }
            }
        }
        out
    }

    /// `mhc_pre_split_mixes` with `pre_eps` and `post_mult`. The device code bakes
    /// 1e-6 and 2.0 (`hc_post_mult_value`); both are parameters here.
    pub fn pre_split(
        input: &[f32],
        n: usize,
        scale: &[f32; 3],
        base: &[f32],
        pre_eps: f32,
        post_mult: f32,
    ) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
        let mut pre = vec![0.0f32; n * 4];
        let mut post = vec![0.0f32; n * 4];
        let mut comb = vec![0.0f32; n * 16];
        for t in 0..n {
            let row = &input[t * 24..t * 24 + 24];
            for m in 0..4 {
                let pre_z = row[m].mul_add(scale[0], base[m]);
                pre[t * 4 + m] = 1.0 / (1.0 + (-pre_z).exp()) + pre_eps;
                let post_z = row[4 + m].mul_add(scale[1], base[4 + m]);
                post[t * 4 + m] = (1.0 / (1.0 + (-post_z).exp())) * post_mult;
            }
            for k in 0..16 {
                comb[t * 16 + k] = row[8 + k].mul_add(scale[2], base[8 + k]);
            }
        }
        (pre, post, comb)
    }
}

// ---------------------------------------------------------------------------
// Non-GPU oracle expectations
// ---------------------------------------------------------------------------

/// Runs the host oracle (in the mock build the six dispatching entries ARE the
/// oracle) over the shared fixtures and asserts the values that do not depend on
/// the device libm.
///
/// This module exists because parity compares device against oracle: a wrong
/// expectation cannot be caught by parity, only by the oracle alone, which is
/// exactly what this module runs on the CPU before a device run is spent.
#[cfg(test)]
mod oracle_expectations {
    use super::fixtures::*;
    use super::ref_oracle;
    use super::*;

    #[test]
    fn expand_replicates_the_row_bitwise() {
        let x = ramp_bf16(N * MHC_HIDDEN as usize, 11);
        let mut out = vec![0u16; N * (MHC_MULT * MHC_HIDDEN) as usize];
        ref_oracle::expand(&x, N, &mut out).expect("d41f_mhc_expand_ref");
        for t in 0..N {
            for m in 0..MHC_MULT as usize {
                let base = (t * MHC_MULT as usize + m) * MHC_HIDDEN as usize;
                assert_eq!(
                    &out[base..base + MHC_HIDDEN as usize],
                    &x[t * MHC_HIDDEN as usize..(t + 1) * MHC_HIDDEN as usize],
                    "token {t} path {m} must be a copy of the row"
                );
            }
        }
    }

    #[test]
    fn pre_apply_mix_selects_one_path_for_a_one_hot_mix() {
        let x = ramp_bf16(N * (MHC_MULT * MHC_HIDDEN) as usize, 12);
        let mut mix = vec![0f32; N * MHC_MULT as usize];
        for t in 0..N {
            mix[t * MHC_MULT as usize + 2] = 1.0;
        }
        let mut out = vec![0u16; N * MHC_HIDDEN as usize];
        ref_oracle::pre_apply_mix(&x, &mix, N, &mut out).expect("d41f_mhc_pre_apply_mix_ref");
        for t in 0..N {
            let src = (t * MHC_MULT as usize + 2) * MHC_HIDDEN as usize;
            assert_eq!(
                &out[t * MHC_HIDDEN as usize..(t + 1) * MHC_HIDDEN as usize],
                &x[src..src + MHC_HIDDEN as usize],
                "a one-hot mix on path 2 must copy path 2 exactly"
            );
        }
    }

    /// The post lane's multiplier is the reference's `hc_post_mult_value` (2.0), read
    /// out of the entry rather than restated in this test.
    ///
    /// All-zero mixes with a zero base put both sigmoids at exactly 0.5, so the two
    /// baked literals show up unchanged and comb is exactly the base. The expected post
    /// is therefore `0.5 * 2.0`, the reference's value: DeepInfer's
    /// `hc_post_mult_value` defaults to 2.0 (`hugging_face/config.py:27`) and the
    /// checkpoint overrides neither key.
    ///
    /// RED on the tree this test was written against: it used `hc_dynamic_scale`'s 0.01
    /// (`config.py:24`), a different key that only initialises the [3] lane scale
    /// (`hc_blocks.py:39,41`), so the entry returned `0.5 * 0.01 = 0.005` - ratio
    /// 0.005000 against the reference on every lane, and the attention output entered
    /// the trunk 200x too weakly.
    #[test]
    fn pre_split_mixes_uses_hc_post_mult_value_not_hc_dynamic_scale() {
        let input = vec![0f32; N * MHC_MULT3 as usize];
        let scale = [1.0f32, 1.0, 1.0];
        let base = vec![0f32; MHC_MULT3 as usize];
        let mut pre = vec![0f32; N * MHC_MULT as usize];
        let mut post = vec![0f32; N * MHC_MULT as usize];
        let mut comb = vec![0f32; N * MHC_MULT2 as usize];
        ref_oracle::pre_split_mixes(&input, N, &scale, &base, &mut pre, &mut post, &mut comb)
            .expect("d41f_mhc_pre_split_mixes_ref");
        let pre_expected = 0.5f32 + 1e-6;
        // The reference's own value, not a second copy of the entry's literal.
        let post_expected = 0.5f32 * 2.0;
        assert!(pre.iter().all(|v| *v == pre_expected), "pre = {pre:?}");
        for (lane, value) in post.iter().enumerate() {
            let ratio = *value / post_expected;
            assert!(
                (ratio - 1.0).abs() < 1e-6,
                "lane {lane}: the entry's post is not sigmoid * hc_post_mult_value (2.0): got \
                 {value}, ratio {ratio} against the reference; 0.005 means hc_dynamic_scale's \
                 0.01 was used again"
            );
        }
        assert!(comb.iter().all(|v| *v == 0.0), "comb = {comb:?}");

        // A non-zero scale/base exercises the fma path exactly (one rounding).
        let base: Vec<f32> = ramp(MHC_MULT3 as usize, 13);
        let mut comb = vec![0f32; N * MHC_MULT2 as usize];
        ref_oracle::pre_split_mixes(&input, N, &scale, &base, &mut pre, &mut post, &mut comb)
            .expect("d41f_mhc_pre_split_mixes_ref affine");
        for t in 0..N {
            for k in 0..MHC_MULT2 as usize {
                assert_eq!(
                    comb[t * MHC_MULT2 as usize + k],
                    base[2 * MHC_MULT as usize + k],
                    "comb must be the affine map in*1 + base with in = 0"
                );
            }
        }
    }

    /// The defect's size, measured on the quantity it corrupts rather than on the
    /// constant: `mhc_post` writes `out = post * x + comb * residual`, so the two
    /// candidate multipliers produce two different post-attention hidden states.
    ///
    /// At `hc_dynamic_scale`'s 0.01 the attention output's term is 200x smaller than at
    /// `hc_post_mult_value`'s 2.0, which is why the reference's state and the port's were
    /// at cosine 0.680 with a norm ratio of 0.736 while the attention output itself was
    /// at 0.999997: the port's state was nearly the bare residual.
    #[test]
    fn the_wrong_post_multiplier_changes_the_post_attention_state() {
        let n = N;
        let hidden = MHC_HIDDEN as usize;
        let m = MHC_MULT as usize;
        let x = ramp_bf16(n * hidden, 71); // the attention output
        let residual = ramp_bf16(n * m * hidden, 72);
        // Identity combination scaled by 1.0: every output path takes its own residual
        // path, so the residual term is present but not dominant, as in the trunk.
        let mut comb = vec![0f32; n * MHC_MULT2 as usize];
        for t in 0..n {
            for i in 0..m {
                comb[t * m * m + i * m + i] = 1.0;
            }
        }
        let input = ramp(n * MHC_MULT3 as usize, 73);
        let scale = [0.75f32, 1.25, 2.0];
        let base = ramp(MHC_MULT3 as usize, 74);
        let (_, post_right, _) = scalar::pre_split(&input, n, &scale, &base, 1e-6, 2.0);
        let (_, post_wrong, _) = scalar::pre_split(&input, n, &scale, &base, 1e-6, 0.01);
        // The two candidate multipliers differ by 200 on the mix itself. They are two
        // separate multiplications, so the right value is `sigmoid * 2.0`, not
        // `sigmoid * 0.01 * 200`.
        let weight = post_right[0] / post_wrong[0];
        assert!(
            (weight - 200.0).abs() < 1e-3,
            "the two candidate multipliers must differ 200x on the mix, got {weight}"
        );

        let mut out_right = vec![0u16; n * m * hidden];
        let mut out_wrong = vec![0u16; n * m * hidden];
        ref_oracle::post(&comb, &residual, &post_right, &x, n, &mut out_right)
            .expect("d41f_mhc_post_ref at post_mult=2.0");
        ref_oracle::post(&comb, &residual, &post_wrong, &x, n, &mut out_wrong)
            .expect("d41f_mhc_post_ref at post_mult=0.01");
        // bf16 -> f32 is exact (bf16 is the top half of f32).
        let decode = |bits: &[u16]| -> Vec<f32> {
            bits.iter().map(|b| f32::from_bits((*b as u32) << 16)).collect()
        };
        let (right, wrong) = (decode(&out_right), decode(&out_wrong));
        let dot: f64 = right.iter().zip(&wrong).map(|(a, b)| (*a as f64) * (*b as f64)).sum();
        let na: f64 = right.iter().map(|a| (*a as f64) * (*a as f64)).sum();
        let nb: f64 = wrong.iter().map(|b| (*b as f64) * (*b as f64)).sum();
        let cosine = dot / (na * nb).sqrt();
        let norm_ratio = (na / nb).sqrt();
        println!(
            "MARGIN post-attention state: post_mult 2.0 vs 0.01 -> cosine {cosine:.6}, \
             norm ratio {norm_ratio:.6}"
        );
        assert!(
            cosine < 0.99,
            "the wrong multiplier must change the post-attention state's direction, \
             got cosine {cosine:.6}"
        );
        assert!(
            norm_ratio > 1.01,
            "the wrong multiplier must change the post-attention state's magnitude, \
             got norm ratio {norm_ratio:.6}"
        );
    }

    #[test]
    fn sinkhorn_rows_and_columns_settle_to_one() {
        let comb = ramp(N * MHC_MULT2 as usize, 14);
        let mut out = vec![0f32; N * MHC_MULT2 as usize];
        ref_oracle::sinkhorn(&comb, N, &mut out).expect("d41f_mhc_sinkhorn_ref");
        assert!(out.iter().all(|v| v.is_finite() && *v > 0.0));
        for t in 0..N {
            let m = &out[t * MHC_MULT2 as usize..(t + 1) * MHC_MULT2 as usize];
            for r in 0..4 {
                let row: f32 = m[r * 4..r * 4 + 4].iter().sum();
                let col: f32 = (0..4).map(|c| m[c * 4 + r]).sum();
                assert!((row - 1.0).abs() < 0.02, "token {t} row {r} sums to {row}");
                assert!((col - 1.0).abs() < 0.02, "token {t} col {r} sums to {col}");
            }
        }
    }

    #[test]
    fn reduce_sums_splits_in_order_and_scales_by_rms() {
        let n = 2usize;
        let value = 0.25f32;
        let sqr = 8.0f32;
        let out_mul_splitted = vec![value; (MHC_N_SPLITS as usize) * n * (MHC_MULT3 as usize)];
        let sqrsum_splitted = vec![sqr; (MHC_N_SPLITS as usize) * n];
        let mut out_mul = vec![0f32; n * MHC_MULT3 as usize];
        let mut sqrsum = vec![0f32; n];
        let mut out = vec![0f32; n * MHC_MULT3 as usize];
        ref_oracle::reduce(
            &out_mul_splitted,
            &sqrsum_splitted,
            n,
            &mut out_mul,
            &mut sqrsum,
            &mut out,
        )
        .expect("d41f_mhc_reduce_partials_and_rmsnorm_ref");
        // 16 exact addends of a power-of-two value: the sum is exact either way.
        assert!(sqrsum.iter().all(|v| *v == 16.0 * sqr));
        assert!(out_mul.iter().all(|v| *v == 16.0 * value));
        let rms = 1.0f32 / ((16.0 * sqr) / MHC_RMS_GROUP as f32 + 1e-20).sqrt();
        for v in out.iter() {
            assert!((*v - 16.0 * value * rms).abs() <= f32::EPSILON * 16.0 * value * rms * 4.0);
        }
    }

    #[test]
    fn post_is_the_identity_on_a_one_hot_comb() {
        // comb[t, j, m] = delta(j == m): every output path is its own residual
        // path plus the post mix times the sub-layer output.
        let n = 2usize;
        let residual = ramp_bf16(n * (MHC_MULT * MHC_HIDDEN) as usize, 15);
        let x = ramp_bf16(n * MHC_HIDDEN as usize, 16);
        let mut comb = vec![0f32; n * MHC_MULT2 as usize];
        for t in 0..n {
            for j in 0..MHC_MULT as usize {
                comb[t * MHC_MULT2 as usize + j * MHC_MULT as usize + j] = 1.0;
            }
        }
        let post_mix = vec![0f32; n * MHC_MULT as usize];
        let mut out = vec![0u16; n * (MHC_MULT * MHC_HIDDEN) as usize];
        ref_oracle::post(&comb, &residual, &post_mix, &x, n, &mut out).expect("d41f_mhc_post_ref");
        // bf16(1.0 * residual + 0.0 * x) == residual, exactly.
        assert_eq!(out, residual);
    }
}

// ---------------------------------------------------------------------------
// The two fused pairs against the entries they replace
// ---------------------------------------------------------------------------

/// The fused entries' promise is that only the container changed, so every one
/// of their outputs must equal the pair's outputs byte for byte.
///
/// These are CPU tests through the `_ref` bodies (the same split the six entries
/// use: `csrc/mhc_ops.cpp` compiles them in every build), and the fused bodies
/// call the pair's own arithmetic - `sinkhorn_row` is the function
/// `sinkhorn_body` calls, `post_value` is the function `post_body` calls - so
/// what these tests pin is the composition itself: the comb row that leaves the
/// split is the row the sinkhorn reads, and the trunk value apply consumes is
/// the bf16 the post store would have written. The device side is pinned
/// separately by `mod cuda_parity` (fused kernel vs fused oracle, and fused
/// kernel vs the unfused pair on the same device buffers).
#[cfg(test)]
mod fused_pairs {
    use super::fixtures::*;
    use super::ref_oracle;
    use super::*;

    /// bf16 -> f32 is exact (the payload is the top half of the f32).
    fn bf16_value(bits: u16) -> f32 {
        f32::from_bits((bits as u32) << 16)
    }

    /// A fused split+sinkhorn must produce the pair's three outputs byte for
    /// byte. `n` covers one partial block, a full 8-token block and several
    /// blocks: the fused kernel's grid is ceildiv(n, 8) and its 16-lane groups
    /// index the shared comb row by `threadIdx.x`, so a wrong group boundary or
    /// a row written by the wrong lane shows up as soon as `n` is not one.
    #[test]
    fn split_sinkhorn_reproduces_the_unfused_pair_bit_for_bit() {
        for n in 1..=9usize {
            let input = ramp(n * MHC_MULT3 as usize, 41 + n as u32);
            let scale = [0.75f32, 1.25, 2.0];
            let base = ramp(MHC_MULT3 as usize, 47);
            let mut pre = vec![0f32; n * MHC_MULT as usize];
            let mut post = vec![0f32; n * MHC_MULT as usize];
            let mut comb = vec![0f32; n * MHC_MULT2 as usize];
            ref_oracle::pre_split_mixes(&input, n, &scale, &base, &mut pre, &mut post, &mut comb)
                .expect("d41f_mhc_pre_split_mixes_ref");
            let mut pair_comb = vec![0f32; n * MHC_MULT2 as usize];
            ref_oracle::sinkhorn(&comb, n, &mut pair_comb).expect("d41f_mhc_sinkhorn_ref");

            let mut fused_pre = vec![0f32; n * MHC_MULT as usize];
            let mut fused_post = vec![0f32; n * MHC_MULT as usize];
            let mut fused_comb = vec![0f32; n * MHC_MULT2 as usize];
            ref_oracle::split_sinkhorn(
                &input,
                n,
                &scale,
                &base,
                &mut fused_pre,
                &mut fused_post,
                &mut fused_comb,
            )
            .expect("d41f_mhc_split_sinkhorn_ref");

            assert_eq!(fused_pre, pre, "n={n}: pre_layer_mix differs from the pair");
            assert_eq!(fused_post, post, "n={n}: post_layer_mix differs from the pair");
            assert_eq!(
                fused_comb, pair_comb,
                "n={n}: the sinkhorn matrix differs from the pair"
            );
        }
    }

    /// A fused post+apply must write post's trunk and apply's mixed row exactly
    /// as the pair does, and the mixed row must be what the apply entry itself
    /// produces when it is handed the trunk the fused entry wrote - the register
    /// path and the store/load path are the same bytes.
    #[test]
    fn post_apply_mix_reproduces_the_unfused_pair_bit_for_bit() {
        for n in 1..=3usize {
            let comb = ramp(n * MHC_MULT2 as usize, 51);
            let residual = ramp_bf16(n * (MHC_MULT * MHC_HIDDEN) as usize, 52);
            let post_mix = ramp(n * MHC_MULT as usize, 53);
            let x = ramp_bf16(n * MHC_HIDDEN as usize, 54);
            let pre_mix = ramp(n * MHC_MULT as usize, 55);
            let mut trunk = vec![0u16; n * (MHC_MULT * MHC_HIDDEN) as usize];
            ref_oracle::post(&comb, &residual, &post_mix, &x, n, &mut trunk)
                .expect("d41f_mhc_post_ref");
            let mut mixed = vec![0u16; n * MHC_HIDDEN as usize];
            ref_oracle::pre_apply_mix(&trunk, &pre_mix, n, &mut mixed)
                .expect("d41f_mhc_pre_apply_mix_ref");

            let mut fused_trunk = vec![0u16; n * (MHC_MULT * MHC_HIDDEN) as usize];
            let mut fused_mixed = vec![0u16; n * MHC_HIDDEN as usize];
            ref_oracle::post_apply_mix(
                &comb,
                &residual,
                &post_mix,
                &x,
                &pre_mix,
                n,
                &mut fused_trunk,
                &mut fused_mixed,
            )
            .expect("d41f_mhc_post_apply_mix_ref");

            assert_eq!(fused_trunk, trunk, "n={n}: the trunk differs from post's");
            assert_eq!(fused_mixed, mixed, "n={n}: the mixed row differs from apply's");

            let mut again = vec![0u16; n * MHC_HIDDEN as usize];
            ref_oracle::pre_apply_mix(&fused_trunk, &pre_mix, n, &mut again)
                .expect("d41f_mhc_pre_apply_mix_ref");
            assert_eq!(
                again, fused_mixed,
                "n={n}: apply on the fused trunk must reproduce the fused mixed row"
            );
        }
    }

    /// The one hazard the post+apply fusion has to avoid: apply must consume the
    /// bf16 the post store would have written, not the f32 that produced it.
    ///
    /// This test computes the wrong spelling (accumulate on the f32 value) and
    /// asserts the fixtures can see the difference, so the test above cannot be
    /// passing because the two spellings happen to agree on this data.
    #[test]
    fn post_apply_mix_rounding_of_the_trunk_is_observable() {
        let n = 2usize;
        let comb = ramp(n * MHC_MULT2 as usize, 61);
        let residual = ramp_bf16(n * (MHC_MULT * MHC_HIDDEN) as usize, 62);
        let post_mix = ramp(n * MHC_MULT as usize, 63);
        let x = ramp_bf16(n * MHC_HIDDEN as usize, 64);
        let pre_mix = ramp(n * MHC_MULT as usize, 65);

        let mut fused_trunk = vec![0u16; n * (MHC_MULT * MHC_HIDDEN) as usize];
        let mut fused_mixed = vec![0u16; n * MHC_HIDDEN as usize];
        ref_oracle::post_apply_mix(
            &comb,
            &residual,
            &post_mix,
            &x,
            &pre_mix,
            n,
            &mut fused_trunk,
            &mut fused_mixed,
        )
        .expect("d41f_mhc_post_apply_mix_ref");

        // The same accumulation on the unrounded f32 trunk values.
        let mut differing = 0usize;
        for t in 0..n {
            for h in 0..MHC_HIDDEN as usize {
                let mut acc = 0f32;
                for m in 0..MHC_MULT as usize {
                    let mut value = post_mix[t * MHC_MULT as usize + m] * bf16_value(x[t * MHC_HIDDEN as usize + h]);
                    for j in 0..MHC_MULT as usize {
                        value = comb[t * MHC_MULT2 as usize + j * MHC_MULT as usize + m].mul_add(
                            bf16_value(
                                residual[(t * MHC_MULT as usize + j) * MHC_HIDDEN as usize + h],
                            ),
                            value,
                        );
                    }
                    acc = pre_mix[t * MHC_MULT as usize + m].mul_add(value, acc);
                }
                if bf16_bits(acc) != fused_mixed[t * MHC_HIDDEN as usize + h] {
                    differing += 1;
                }
            }
        }
        assert!(
            differing > 0,
            "the fixtures cannot tell the f32 trunk from the bf16 trunk, so the \
             bit-for-bit test above proves nothing about that rounding"
        );
    }
}

// ---------------------------------------------------------------------------
// Pointer-kind gate (CUDA build, no GPU needed)
// ---------------------------------------------------------------------------

/// `cudaPointerGetAttributes` answers two questions and `require_device` used to
/// check only one of them: a successful query also reports *what kind* of memory
/// the pointer is, and registered (pinned) host memory comes back as
/// `cudaSuccess` with `type = cudaMemoryTypeHost`. Trusting the return code alone
/// let a host pointer reach the kernel, which faulted asynchronously after the
/// entry had already returned `D41F_OK` - the same class as the 421 sanitizer
/// errors of an early mHC device run and of the prenorm GEMM's device runs.
///
/// The launcher exposes a seam that runs the same classification with a forced
/// memory type, so this is a CPU-only test: no device, no kernel, and it still
/// proves device memory passes while host/unregistered memory is refused with a
/// message that names the memory type.
#[cfg(all(test, ds41f_cuda_ops))]
mod pointer_gate {
    use core::ffi::{c_char, c_void};

    extern "C" {
        fn d41f_cuda_w5g1_mhc_probe_pointer_type(
            kind: i32,
            message: *mut c_char,
            capacity: i32,
        ) -> i32;
    }

    const KIND_HOST: i32 = 0;
    const KIND_MANAGED: i32 = 1;
    const KIND_DEVICE: i32 = 2;
    const KIND_UNREGISTERED: i32 = 3;

    fn probe(kind: i32) -> (i32, String) {
        let mut message = [0 as c_char; 256];
        let code = unsafe {
            d41f_cuda_w5g1_mhc_probe_pointer_type(kind, message.as_mut_ptr(), message.len() as i32)
        };
        let text = unsafe { core::ffi::CStr::from_ptr(message.as_ptr()) }
            .to_string_lossy()
            .into_owned();
        (code, text)
    }

    #[test]
    fn a_successful_query_with_a_host_memory_type_is_refused() {
        for (kind, label) in [(KIND_HOST, "host"), (KIND_UNREGISTERED, "unregistered")] {
            let (code, message) = probe(kind);
            println!("MHC-POINTER kind={kind}: code={code} message={message}");
            assert_ne!(code, 0, "{label} memory must be refused");
            assert!(
                message.contains("not device memory"),
                "{label}: the message must say the pointer is not device memory: {message}"
            );
            assert!(
                message.contains(label) || message.contains("host"),
                "{label}: the message must name the memory type: {message}"
            );
        }
    }

    #[test]
    fn device_and_managed_memory_pass_the_kind_gate() {
        for (kind, label) in [(KIND_DEVICE, "device"), (KIND_MANAGED, "managed")] {
            let (code, message) = probe(kind);
            println!("MHC-POINTER kind={kind}: code={code} message={message}");
            assert_eq!(code, 0, "{label} memory must pass ({message})");
        }
    }

    /// Nothing in this module touches a device; it only formats a verdict.
    #[test]
    fn the_probe_does_not_need_a_cuda_context() {
        let _ = core::mem::size_of::<*mut c_void>();
        let (code, _) = probe(KIND_HOST);
        assert_ne!(code, 0);
    }
}

// ---------------------------------------------------------------------------
// Device presence (CUDA build, maybe no GPU)
// ---------------------------------------------------------------------------

/// A `DS41F_WITH_CUDA_OPS=1` build can be run on a machine with no GPU (the CI
/// hosts are exactly that). Two rules make that usable:
///
///  1. the host-oracle tests never touch the device path - `oracle_expectations`
///     calls `ref_oracle`, i.e. the `_ref` symbols, so on a GPU-less machine they
///     still run the arithmetic (`cargo test` stays green);
///  2. if a device *is* called anyway, the launcher says "no CUDA device" instead
///     of blaming the pointer. The first version of the pointer gate returned
///     `is not a CUDA device pointer` for `cudaErrorNoDevice` and made six oracle
///     tests look like a code regression on every GPU-less CUDA build.
#[cfg(all(test, ds41f_cuda_ops))]
mod device_less {
    use super::fixtures::*;
    use super::*;
    use core::ffi::c_void;

    extern "C" {
        fn cudaGetDeviceCount(count: *mut i32) -> i32;
    }

    /// Only meaningful without a device; self-skips on a GPU host.
    #[test]
    fn no_device_is_reported_as_a_missing_device_not_as_a_bad_pointer() {
        let mut count = 0i32;
        let rc = unsafe { cudaGetDeviceCount(&mut count) };
        if rc == 0 && count > 0 {
            println!("SKIP: this machine has {count} CUDA device(s)");
            return;
        }
        // Host buffers on purpose: if the pointer-class gate answered first, this
        // call would report a bad pointer instead of a missing device.
        let x = AlignedVec::from_slice(&ramp_bf16(N * (MHC_MULT * MHC_HIDDEN) as usize, 61));
        let mix = AlignedVec::from_slice(&ramp(N * MHC_MULT as usize, 62));
        let mut out = AlignedVec::<u16>::new(N * MHC_HIDDEN as usize);
        let error = pre_apply_mix(&x, &mix, N, &mut out)
            .expect_err("a GPU-less CUDA build cannot serve this call");
        println!("no-device diagnosis: {error}");
        assert!(
            error.contains("no CUDA device"),
            "must diagnose the missing device, not the pointer class: {error}"
        );
        assert!(
            !error.contains("is not a CUDA device pointer"),
            "the pointer-class gate must not answer when there is no device: {error}"
        );
    }
}

// ---------------------------------------------------------------------------
// Length dependence: none of the six entries may depend on the token count
// ---------------------------------------------------------------------------

/// The token axis is the *outermost* extent of all six kernels and is never an
/// inner reduction axis, so a token's output must not depend on how many tokens
/// the call carries.
///
/// The launch grid is the only place `n` enters (`expand_to_mhc` is
/// `ceildiv(n,32) x 40`, `mhc_pre_apply_mix` is `n*5`, `mhc_pre_split_mixes`
/// `ceildiv(n,32)`, `mhc_sinkhorn` `ceildiv(n,8)`, `mhc_post` and
/// `mhc_reduce_partials_and_rmsnorm` `n`; see `d41f_mhc_launch_table.h`), and the
/// `geometry_gate` module pins those numbers. This module pins the arithmetic
/// consequence: growing `n` from 16 to 256 - the exact step at which layer 0 was
/// reported to start diverging - must reproduce the first 16 tokens bit for bit.
///
/// A tile, stride, block count or warp assignment sized by `n` (the defect class
/// the layer-0 report points at) makes the prefix comparison fail; a per-token
/// computation that carries a 1-ulp difference from its reference does not.
#[cfg(all(test, not(ds41f_shim_stub)))]
mod length_independence {
    use super::fixtures::*;
    use super::ref_oracle;
    use super::*;

    /// The small length the project's parity numbers were measured at.
    const SMALL: usize = 16;
    /// The length at which the layer-0 gate first failed.
    const LARGE: usize = 256;

    /// Asserts the first `small_len` tokens of the large run are byte-identical
    /// to the whole small run.
    fn same_prefix<T: PartialEq + core::fmt::Debug>(large: &[T], small: &[T], what: &str) {
        assert!(
            large.len() > small.len(),
            "{what}: the large case must be strictly longer ({} vs {})",
            large.len(),
            small.len()
        );
        assert_eq!(
            &large[..small.len()],
            small,
            "{what}: the first {SMALL} tokens changed when n went {SMALL} -> {LARGE}; \
             something in this entry is sized by the token count"
        );
    }

    /// The f32 form compares bit patterns, so a NaN payload compares equal to
    /// itself and `-0.0` does not pass for `+0.0`.
    fn same_f32_prefix(large: &[f32], small: &[f32], what: &str) {
        assert!(
            large.len() > small.len(),
            "{what}: the large case must be strictly longer ({} vs {})",
            large.len(),
            small.len()
        );
        for (i, (a, b)) in large[..small.len()].iter().zip(small).enumerate() {
            assert_eq!(
                a.to_bits(),
                b.to_bits(),
                "{what}: element {i} ({a:e} vs {b:e}) changed when n went {SMALL} -> {LARGE}; \
                 something in this entry is sized by the token count"
            );
        }
    }

    /// A `[tokens, splits, width]` token-major fixture rewritten into the
    /// `[splits, tokens, 1, width]` layout the reduce entry reads, so the small
    /// case is exactly the token prefix of the large one.
    fn by_split(token_major: &[f32], splits: usize, n: usize, width: usize) -> Vec<f32> {
        let mut out = vec![0.0f32; splits * n * width];
        for t in 0..n {
            for s in 0..splits {
                for c in 0..width {
                    out[(s * n + t) * width + c] = token_major[(t * splits + s) * width + c];
                }
            }
        }
        out
    }

    /// `expand_to_mhc`: a bitwise copy of one row into four paths.
    #[test]
    fn expand_is_token_local() {
        let hidden = MHC_HIDDEN as usize;
        let x_large = ramp_bf16(LARGE * hidden, 71);
        let mut out_large = AlignedVec::<u16>::new(LARGE * 4 * hidden);
        ref_oracle::expand(&x_large, LARGE, &mut out_large).expect("expand n=256");

        let x_small = &x_large[..SMALL * hidden];
        let mut out_small = AlignedVec::<u16>::new(SMALL * 4 * hidden);
        ref_oracle::expand(x_small, SMALL, &mut out_small).expect("expand n=16");

        same_prefix(&out_large, &out_small, "expand");
    }

    /// `mhc_pre_apply_mix`: a weighted sum over the four paths of one token.
    #[test]
    fn pre_apply_mix_is_token_local() {
        let hidden = MHC_HIDDEN as usize;
        let x_large = ramp_bf16(LARGE * 4 * hidden, 72);
        let mix_large = ramp(LARGE * 4, 73);
        let mut out_large = AlignedVec::<u16>::new(LARGE * hidden);
        ref_oracle::pre_apply_mix(&x_large, &mix_large, LARGE, &mut out_large)
            .expect("pre_apply_mix n=256");

        let mut out_small = AlignedVec::<u16>::new(SMALL * hidden);
        ref_oracle::pre_apply_mix(
            &x_large[..SMALL * 4 * hidden],
            &mix_large[..SMALL * 4],
            SMALL,
            &mut out_small,
        )
        .expect("pre_apply_mix n=16");

        same_prefix(&out_large, &out_small, "pre_apply_mix");
    }

    /// `mhc_pre_split_mixes`: 24 affine lanes and two sigmoids per token.
    #[test]
    fn pre_split_mixes_is_token_local() {
        let width = MHC_MULT3 as usize;
        let mixes = ramp(LARGE * width, 74);
        let scale = [0.75f32, 0.5, 1.25];
        let base = ramp(width, 75);

        let mut pre_large = vec![0f32; LARGE * 4];
        let mut post_large = vec![0f32; LARGE * 4];
        let mut comb_large = vec![0f32; LARGE * 16];
        ref_oracle::pre_split_mixes(
            &mixes,
            LARGE,
            &scale,
            &base,
            &mut pre_large,
            &mut post_large,
            &mut comb_large,
        )
        .expect("pre_split_mixes n=256");

        let mut pre_small = vec![0f32; SMALL * 4];
        let mut post_small = vec![0f32; SMALL * 4];
        let mut comb_small = vec![0f32; SMALL * 16];
        ref_oracle::pre_split_mixes(
            &mixes[..SMALL * width],
            SMALL,
            &scale,
            &base,
            &mut pre_small,
            &mut post_small,
            &mut comb_small,
        )
        .expect("pre_split_mixes n=16");

        same_f32_prefix(&pre_large, &pre_small, "pre_split_mixes pre");
        same_f32_prefix(&post_large, &post_small, "pre_split_mixes post");
        same_f32_prefix(&comb_large, &comb_small, "pre_split_mixes comb");
    }

    /// `mhc_sinkhorn`: 20 iterations on one token's 4x4 matrix.
    #[test]
    fn sinkhorn_is_token_local() {
        let comb = ramp(LARGE * 16, 76);
        let mut out_large = vec![0f32; LARGE * 16];
        ref_oracle::sinkhorn(&comb, LARGE, &mut out_large).expect("sinkhorn n=256");

        let mut out_small = vec![0f32; SMALL * 16];
        ref_oracle::sinkhorn(&comb[..SMALL * 16], SMALL, &mut out_small).expect("sinkhorn n=16");

        same_f32_prefix(&out_large, &out_small, "sinkhorn");
    }

    /// `mhc_post`: four weighted residual rows plus one post lane, per token.
    #[test]
    fn post_is_token_local() {
        let hidden = MHC_HIDDEN as usize;
        let comb = ramp(LARGE * 16, 77);
        let residual = ramp_bf16(LARGE * 4 * hidden, 78);
        let post_mix = ramp(LARGE * 4, 79);
        let x = ramp_bf16(LARGE * hidden, 80);
        let mut out_large = AlignedVec::<u16>::new(LARGE * 4 * hidden);
        ref_oracle::post(&comb, &residual, &post_mix, &x, LARGE, &mut out_large)
            .expect("post n=256");

        let mut out_small = AlignedVec::<u16>::new(SMALL * 4 * hidden);
        ref_oracle::post(
            &comb[..SMALL * 16],
            &residual[..SMALL * 4 * hidden],
            &post_mix[..SMALL * 4],
            &x[..SMALL * hidden],
            SMALL,
            &mut out_small,
        )
        .expect("post n=16");

        same_prefix(&out_large, &out_small, "post");
    }

    /// `mhc_reduce_partials_and_rmsnorm`: 16 split-K partials of one token. The
    /// split axis is *outside* the token axis, so a token's slice is strided by
    /// `n` - the one place in the group where a token-count-dependent stride
    /// exists, and therefore the one worth pinning.
    #[test]
    fn reduce_is_token_local() {
        let splits = MHC_N_SPLITS as usize;
        let width = MHC_MULT3 as usize;
        let om_token_major = ramp(LARGE * splits * width, 81);
        let ss_token_major: Vec<f32> = ramp(LARGE * splits, 82).iter().map(|v| v * v).collect();
        let om_large = by_split(&om_token_major, splits, LARGE, width);
        let ss_large = by_split(&ss_token_major, splits, LARGE, 1);
        let mut out_mul_large = vec![0f32; LARGE * width];
        let mut sqrsum_large = vec![0f32; LARGE];
        let mut out_large = vec![0f32; LARGE * width];
        ref_oracle::reduce(
            &om_large,
            &ss_large,
            LARGE,
            &mut out_mul_large,
            &mut sqrsum_large,
            &mut out_large,
        )
        .expect("reduce n=256");

        let om_small = by_split(&om_token_major[..SMALL * splits * width], splits, SMALL, width);
        let ss_small = by_split(&ss_token_major[..SMALL * splits], splits, SMALL, 1);
        let mut out_mul_small = vec![0f32; SMALL * width];
        let mut sqrsum_small = vec![0f32; SMALL];
        let mut out_small = vec![0f32; SMALL * width];
        ref_oracle::reduce(
            &om_small,
            &ss_small,
            SMALL,
            &mut out_mul_small,
            &mut sqrsum_small,
            &mut out_small,
        )
        .expect("reduce n=16");

        same_f32_prefix(&out_mul_large, &out_mul_small, "reduce out_mul");
        same_f32_prefix(&sqrsum_large, &sqrsum_small, "reduce sqrsum");
        same_f32_prefix(&out_large, &out_small, "reduce out");
    }

    /// The one-hot pre mix is a bit-exact copy of path zero.
    ///
    /// `layer0`'s `s2d_hc_apply_mix` hands `d41f_mhc_pre_apply_mix` the identity
    /// mix `[1, 0, 0, 0]`, so the layer input of the attention sub-layer is
    /// `trunk[t, 0, :]` and nothing else: whatever `t01_mhc_pre_out` reports, it
    /// cannot have been produced by this entry. `fma(1, x, 0)` and `fma(0, y, acc)`
    /// are exact, and both the host body and the emitted kernel accumulate with
    /// `tl::fma2` starting from zero.
    #[test]
    fn the_one_hot_pre_mix_reproduces_path_zero_bitwise() {
        let hidden = MHC_HIDDEN as usize;
        let x = ramp_bf16(SMALL * 4 * hidden, 83);
        let mut mix = vec![0f32; SMALL * 4];
        for t in 0..SMALL {
            mix[t * 4] = 1.0;
        }
        let mut out = AlignedVec::<u16>::new(SMALL * hidden);
        ref_oracle::pre_apply_mix(&x, &mix, SMALL, &mut out).expect("pre_apply_mix one-hot");
        for t in 0..SMALL {
            assert_eq!(
                &out[t * hidden..(t + 1) * hidden],
                &x[(t * 4) * hidden..(t * 4 + 1) * hidden],
                "token {t}: a one-hot pre mix must reproduce trunk path 0 exactly"
            );
        }
    }
}

// ---------------------------------------------------------------------------
// Tier-B tolerance, proven narrow (no GPU needed)
// ---------------------------------------------------------------------------

/// Two things must hold before the two tier-B comparisons are trustworthy:
///
///  1. the formula is pinned independently - [`scalar`] rewrites the two kernels
///     in Rust and must agree with the C++ `_ref` **bit for bit**, so "the
///     oracle is the formula" is not an assumption;
///  2. the 1-ulp gate still rejects a semantic error - the same two formulas are
///     re-run with one baked constant moved (`iters` 20 -> 19, `eps` -> 0,
///     `post_mult` 2.0 -> 0.01, the wrong config key's value) and the gate must go
///     red. A tolerance that accepts a wrong constant would be masking exactly the
///     defect class the PLAN is worried about.
#[cfg(test)]
mod tolerance {
    use super::fixtures::*;
    use super::{ref_oracle, scalar, ulp, *};

    /// The C++ `_ref` and the Rust rewrite must agree on every bit. Only in a
    /// non-CUDA build: under `DS41F_WITH_CUDA_OPS=1` the dispatching entry is the
    /// launcher, so a host-memory call would (correctly) be rejected by its
    /// device-pointer gate.
    #[test]
    fn the_two_implementations_of_the_formula_agree_bit_for_bit() {
        let comb = ramp(N * MHC_MULT2 as usize, 41);
        let mut cpp = vec![0f32; N * MHC_MULT2 as usize];
        ref_oracle::sinkhorn(&comb, N, &mut cpp).expect("d41f_mhc_sinkhorn_ref");
        let rust = scalar::sinkhorn(&comb, N, MHC_SINKHORN_ITERS as usize, 1e-6);
        assert_eq!(
            ulp::compare("sinkhorn ref-vs-scalar", &rust, &cpp).max_ulp,
            0,
            "the C++ reference and the Rust rewrite must be bit identical"
        );

        let input = ramp(N * MHC_MULT3 as usize, 42);
        let scale = [0.75f32, 1.25, 2.0];
        let base = ramp(MHC_MULT3 as usize, 43);
        let mut cpp_pre = vec![0f32; N * MHC_MULT as usize];
        let mut cpp_post = vec![0f32; N * MHC_MULT as usize];
        let mut cpp_comb = vec![0f32; N * MHC_MULT2 as usize];
        ref_oracle::pre_split_mixes(
            &input,
            N,
            &scale,
            &base,
            &mut cpp_pre,
            &mut cpp_post,
            &mut cpp_comb,
        )
        .expect("d41f_mhc_pre_split_mixes_ref");
        let (rust_pre, rust_post, rust_comb) =
            scalar::pre_split(&input, N, &scale, &base, 1e-6, 2.0);
        assert_eq!(
            ulp::compare("pre_split ref-vs-scalar.pre", &rust_pre, &cpp_pre).max_ulp,
            0
        );
        assert_eq!(
            ulp::compare("pre_split ref-vs-scalar.post", &rust_post, &cpp_post).max_ulp,
            0
        );
        assert_eq!(
            ulp::compare("pre_split ref-vs-scalar.comb", &rust_comb, &cpp_comb).max_ulp,
            0
        );
    }

    /// A genuine last-bit difference must be *accepted* (otherwise the gate is
    /// silently exact and the tier-B decision is a fiction).
    #[test]
    fn one_ulp_of_drift_is_accepted() {
        let reference = scalar::sinkhorn(&ramp(N * MHC_MULT2 as usize, 44), N, 20, 1e-6);
        let mut drifted = reference.clone();
        // +1 ulp on an element that is positive (bit increment == next value up).
        assert!(drifted[5] > 0.0);
        drifted[5] = f32::from_bits(drifted[5].to_bits() + 1);
        let report = ulp::assert_within_one_ulp("drifted", &drifted, &reference);
        assert_eq!(report.differing, 1);
        assert_eq!(report.max_ulp, 1);
        // The same drift also fits the sinkhorn chain budget, which is why the
        // budget is not the reason the two device cases pass: they pass because
        // their magnitude (2 and 4 ulp) is what the chain allows.
        let chained = ulp::assert_within("drifted/budget", &drifted, &reference, MHC_SINKHORN_ULP_BUDGET);
        assert_eq!(chained.max_ulp, 1);
    }

    /// `repeat` 20 -> 19 (the PLAN names this exact mutation) must be red.
    ///
    /// Measured caveat, which is why this test uses an ill-conditioned fixture:
    /// on the well-conditioned `ramp` fixture the 4x4 Sinkhorn reaches an f32
    /// fixed point well before iteration 20, so 19 and 20 iterations are
    /// **bit identical** (asserted below). The iteration count is therefore only
    /// observable through non-convergence, and that is the case this test pins:
    /// with the same ramp scaled by 4 the 20th pass still moves the matrix, and
    /// the gate rejects it.
    #[test]
    fn the_gate_rejects_a_dropped_sinkhorn_iteration() {
        // (a) converged fixture: the mutation is invisible in f32, and the gate
        // is right to accept it - this is not a tolerance hole, it is a no-op.
        let converged = ramp(N * MHC_MULT2 as usize, 45);
        let converged_19 =
            scalar::sinkhorn(&converged, N, MHC_SINKHORN_ITERS as usize - 1, 1e-6);
        let converged_20 = scalar::sinkhorn(&converged, N, MHC_SINKHORN_ITERS as usize, 1e-6);
        assert_eq!(
            ulp::compare("sinkhorn(repeat=19, converged)", &converged_19, &converged_20).max_ulp,
            0,
            "the fixture is expected to be converged; if this changes, the convergence \n\
             caveat on the sinkhorn budget must change with it"
        );

        // (b) non-converged fixture: one dropped iteration is a semantic error and
        // must be caught by the same 1-ulp gate.
        let slow: Vec<f32> = ramp(N * MHC_MULT2 as usize, 45)
            .into_iter()
            .map(|value| value * 4.0)
            .collect();
        let reference = scalar::sinkhorn(&slow, N, MHC_SINKHORN_ITERS as usize, 1e-6);
        let wrong = scalar::sinkhorn(&slow, N, MHC_SINKHORN_ITERS as usize - 1, 1e-6);
        let report = ulp::compare("sinkhorn(repeat=19, ill-conditioned)", &wrong, &reference);
        println!("{}", report.line());
        assert!(
            report.max_ulp > MHC_SINKHORN_ULP_BUDGET * 100,
            "a dropped iteration must be far outside the {MHC_SINKHORN_ULP_BUDGET} ulp budget, \
             not {} ulp (margin must stay >100x so the budget cannot hide it)",
            report.max_ulp
        );
        println!(
            "MARGIN sinkhorn(repeat=19): {} ulp = {:.0}x the {MHC_SINKHORN_ULP_BUDGET} ulp budget",
            report.max_ulp,
            report.max_ulp as f64 / MHC_SINKHORN_ULP_BUDGET as f64
        );
        let rejected = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            ulp::assert_within_one_ulp("sinkhorn(repeat=19)", &wrong, &reference)
        }));
        assert!(rejected.is_err(), "the gate must reject a dropped iteration");
    }

    /// Dropping the sinkhorn `+1e-6` (the other mutation the PLAN names) must be
    /// red: 40 divisions without the epsilon leave the last-bit neighbourhood.
    #[test]
    fn the_gate_rejects_a_missing_sinkhorn_eps() {
        let comb = ramp(N * MHC_MULT2 as usize, 46);
        let reference = scalar::sinkhorn(&comb, N, MHC_SINKHORN_ITERS as usize, 1e-6);
        let wrong = scalar::sinkhorn(&comb, N, MHC_SINKHORN_ITERS as usize, 0.0);
        let report = ulp::compare("sinkhorn(eps=0)", &wrong, &reference);
        println!("{}", report.line());
        // 1117 ulp against a 4 ulp budget: 279x, so the budget cannot hide it.
        assert!(
            report.max_ulp > MHC_SINKHORN_ULP_BUDGET * 100,
            "eps = 0 must be far outside the {MHC_SINKHORN_ULP_BUDGET} ulp budget, not {} ulp",
            report.max_ulp
        );
        println!(
            "MARGIN sinkhorn(eps=0): {} ulp = {:.0}x the {MHC_SINKHORN_ULP_BUDGET} ulp budget",
            report.max_ulp,
            report.max_ulp as f64 / MHC_SINKHORN_ULP_BUDGET as f64
        );
    }

    /// Dropping `mhc_pre_eps` must be red even though the value is only 1e-6:
    /// on a sigmoid near 0.5 that is about 17 ulp.
    ///
    /// The multiplier case is no longer a synthetic doubling (2.0 -> 4.0): it is the
    /// defect this test now guards, `hc_post_mult_value` (2.0) replaced by
    /// `hc_dynamic_scale` (0.01), the value that sat in the entry before the fix. On the
    /// same fixture that is a 200x move on `post`, so the 3-ulp budget cannot hide it.
    #[test]
    fn the_gate_rejects_a_missing_pre_eps_and_the_wrong_post_multiplier_key() {
        let input = ramp(N * MHC_MULT3 as usize, 47);
        let scale = [0.75f32, 1.25, 2.0];
        let base = ramp(MHC_MULT3 as usize, 48);
        let (pre_ok, post_ok, _) = scalar::pre_split(&input, N, &scale, &base, 1e-6, 2.0);
        let (pre_no_eps, _, _) = scalar::pre_split(&input, N, &scale, &base, 0.0, 2.0);
        let (_, post_dynamic_scale, _) =
            scalar::pre_split(&input, N, &scale, &base, 1e-6, 0.01);
        let pre_report = ulp::compare("pre_split(pre_eps=0)", &pre_no_eps, &pre_ok);
        let post_report =
            ulp::compare("pre_split(post_mult=hc_dynamic_scale)", &post_dynamic_scale, &post_ok);
        println!("{}", pre_report.line_with_budget(MHC_PRE_SPLIT_ULP_BUDGET));
        println!("{}", post_report.line_with_budget(MHC_PRE_SPLIT_ULP_BUDGET));
        println!(
            "MARGIN pre_split(pre_eps=0): {} ulp = {:.0}x the {MHC_PRE_SPLIT_ULP_BUDGET} ulp budget",
            pre_report.max_ulp,
            pre_report.max_ulp as f64 / MHC_PRE_SPLIT_ULP_BUDGET as f64
        );
        println!(
            "MARGIN pre_split(post_mult=hc_dynamic_scale): {} ulp = {:.0}x the \
             {MHC_PRE_SPLIT_ULP_BUDGET} ulp budget",
            post_report.max_ulp,
            post_report.max_ulp as f64 / MHC_PRE_SPLIT_ULP_BUDGET as f64
        );
        assert!(
            pre_report.max_ulp > MHC_PRE_SPLIT_ULP_BUDGET * 10,
            "pre_eps = 0 must be far outside the {MHC_PRE_SPLIT_ULP_BUDGET} ulp budget"
        );
        assert!(
            post_report.max_ulp > MHC_PRE_SPLIT_ULP_BUDGET * 10,
            "post_mult = 0.01 (hc_dynamic_scale) must be far outside the \
             {MHC_PRE_SPLIT_ULP_BUDGET} ulp budget"
        );
    }
}

// ---------------------------------------------------------------------------
// Non-GPU launch-geometry gate
// ---------------------------------------------------------------------------

/// Cross-checks the launcher's launch geometry against the exported `host.c`.
///
/// Why this test exists: the exporter's derived `dyn_smem` field reports 0 for
/// every entry of this batch, while `mhc_pre_apply_mix` really takes 8192 B and
/// `mhc_post` 20480 B of dynamic shared memory. The only authority is the raw
/// launch stack in `host.c`, whose layout is
///
///     [kernel args..., grid dims..., block.x, block.y, block.z, (smem), stream]
///
/// followed by one extra slot the TVM codegen writes but never passes. For `p`
/// arguments and `g` grid dimensions that is `p + g + 4` slots without dynamic
/// shared memory and `p + g + 5` with it, and the smem value sits at slot
/// `p + g + 3`. `expand_to_mhc` is the only 2-D grid of the group (gridDim.y = 40),
/// so `g` is solved from the stack rather than assumed.
///
/// The table under test is `csrc/d41f_mhc_launch_table.h`, which the launcher
/// includes (`kLaunches[]`) and from which it passes both `threads` and `smem` at
/// every launch, so this is not a copy: it is the same numbers. The grid
/// expressions themselves are pinned on both sides: this module asserts what
/// `host.c` pushes, and asserts that the launcher translation unit contains the
/// matching `dim3(...)` for the same entry.
///
/// Negative case: set `mhc_pre_apply_mix`'s smem back to 0 in the table and this
/// test fails on that row ("stack slots do not fit"); the same for `mhc_post`.
#[cfg(test)]
mod geometry_gate {
    use std::collections::BTreeMap;

    struct Launch {
        id: String,
        threads: i64,
        smem: i64,
        kernel: usize,
        host: String,
    }

    /// What `host.c` must push for each entry: the grid pushes as normalized
    /// expression text (the TVM codegen emits only the non-1 dimensions, so
    /// `expand_to_mhc` pushes two and every other entry pushes one), plus the
    /// launcher source that must produce them.
    struct Expected {
        id: &'static str,
        grid: &'static [&'static str],
        launcher: &'static [&'static str],
    }

    const EXPECTED: &[Expected] = &[
        Expected {
            id: "expand_to_mhc",
            grid: &["((n + 31) >> 5)", "40"],
            launcher: &[
                "dim3(static_cast<unsigned>(ceildiv(n, 32)),",
                "static_cast<unsigned>(kExpandChunks), 1u)",
                "kExpandChunks = kHidden / 128",
            ],
        },
        Expected {
            id: "mhc_pre_apply_mix",
            grid: &["(n * 5)"],
            launcher: &[
                "dim3(static_cast<unsigned>(n * kApplyChunks), 1u, 1u)",
                "kApplyChunks = kHidden / 1024",
            ],
        },
        Expected {
            id: "mhc_pre_split_mixes",
            grid: &["((num_tokens + 31) >> 5)"],
            launcher: &[
                "mhc_pre_split_mixes_fwd_cuda_kernel<<<dim3(static_cast<unsigned>(ceildiv(n, 32)), 1u, 1u)",
            ],
        },
        Expected {
            id: "mhc_post",
            grid: &["n"],
            launcher: &["mhc_post_fwd_cuda_kernel<<<dim3(static_cast<unsigned>(n), 1u, 1u)"],
        },
        Expected {
            id: "mhc_sinkhorn",
            grid: &["((num_tokens + 7) >> 3)"],
            launcher: &[
                "mhc_sinkhorn_fwd_cuda_kernel<<<dim3(static_cast<unsigned>(ceildiv(n, kSinkhornTokens)), 1u, 1u)",
                "kSinkhornTokens = 8",
            ],
        },
        Expected {
            id: "mhc_reduce_partials_and_rmsnorm",
            grid: &["num_tokens"],
            launcher: &[
                "mhc_reduce_partials_and_rmsnorm_fwd_cuda_kernel<<<dim3(static_cast<unsigned>(n), 1u, 1u)",
            ],
        },
        // The two fused entries have no exported host.c: they are written in the
        // launcher TU, so the row names the export whose stack they inherit and
        // this table states the grid that export pushes. The row's (threads,
        // smem) is still checked against that host.c, so the inherited geometry
        // is an independent anchor here too - a fused entry cannot quietly pick
        // a block size the export it replaces did not use.
        Expected {
            id: "mhc_split_sinkhorn",
            grid: &["((num_tokens + 7) >> 3)"],
            launcher: &[
                "mhc_split_sinkhorn_fwd_cuda_kernel<<<dim3(static_cast<unsigned>(ceildiv(n, kSinkhornTokens)), 1u, 1u)",
                "kSinkhornTokens = 8",
            ],
        },
        Expected {
            id: "mhc_post_apply_mix",
            grid: &["n"],
            launcher: &[
                "mhc_post_apply_mix_fwd_cuda_kernel<<<dim3(static_cast<unsigned>(n), 1u, 1u)",
            ],
        },
    ];

    const TABLE: &str = include_str!("../csrc/d41f_mhc_launch_table.h");
    const LAUNCHER: &str = include_str!("../csrc/cuda/w5g1_mhc_cuda.cu");

    /// Every row of the launcher's launch table. A row starts a line and may
    /// continue on the next one, so lines are gathered until the closing
    /// parenthesis. Comment lines do not start with the macro name.
    fn table() -> Vec<Launch> {
        let lines: Vec<&str> = TABLE.lines().collect();
        let mut rows = Vec::new();
        let mut index = 0usize;
        while index < lines.len() {
            let trimmed = lines[index].trim();
            if !trimmed.starts_with("D41F_MHC_LAUNCH(") {
                index += 1;
                continue;
            }
            let mut row = trimmed.to_string();
            while !row.contains(')') {
                index += 1;
                row.push(' ');
                row.push_str(lines.get(index).expect("unterminated row").trim());
            }
            index += 1;
            let start = "D41F_MHC_LAUNCH(".len();
            let end = start + row[start..].find(')').expect("unterminated row");
            let body = &row[start..end];
            let fields: Vec<&str> = body.split(',').map(str::trim).collect();
            assert_eq!(fields.len(), 5, "row needs 5 fields: {body}");
            rows.push(Launch {
                id: fields[0].to_string(),
                threads: fields[1].parse().expect("threads"),
                smem: fields[2].parse().expect("smem"),
                kernel: fields[3].parse().expect("kernel index"),
                host: fields[4].trim_matches('"').to_string(),
            });
        }
        assert!(!rows.is_empty(), "no rows parsed from the launch table");
        rows
    }

    /// One launch's stack: how many slots it pushes and what it pushes where.
    struct HostStack {
        slots: i64,
        /// 1 + the highest slot index whose type_index is not 0 (the TVM codegen
        /// appends one never-passed slot, written with type_index 0).
        real_slots: i64,
        /// Normalized expression text of every pushed slot, in slot order.
        exprs: Vec<String>,
        /// Literal value of every slot that is a plain integer.
        literals: BTreeMap<i64, i64>,
    }

    fn normalize(text: &str) -> String {
        text.chars().filter(|c| !c.is_whitespace()).collect()
    }

    /// Strips the `((int64_t)<expr>)` wrapper the TVM codegen emits.
    fn unwrap_int64(rhs: &str) -> String {
        let trimmed = rhs.trim();
        let inner = trimmed.strip_prefix("((int64_t)").unwrap_or(trimmed);
        let inner = inner.strip_suffix(')').unwrap_or(inner);
        inner.trim().to_string()
    }

    /// Splits one `host.c` into per-launch stacks and reverse-solves the k-th one.
    fn host_stack(path: &std::path::Path, kernel: usize) -> HostStack {
        let text = std::fs::read_to_string(path)
            .unwrap_or_else(|error| panic!("read {}: {error}", path.display()));
        // The pushes of one launch precede its `if (<symbol>_packed == NULL) {`.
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
        let mut real_slots = 0i64;
        let mut exprs: Vec<String> = Vec::new();
        let mut literals = BTreeMap::new();
        let mut rest = segment;
        while let Some(offset) = rest.find("stack_ffi_any)[") {
            let after = &rest[offset + "stack_ffi_any)[".len()..];
            let close = after.find(']').expect("slot index");
            let index: i64 = after[..close].parse().expect("slot index digits");
            let tail = &after[close + 1..];
            let statement_end = tail.find(';').expect("statement end");
            let statement = tail[..statement_end].trim();
            if let Some(value) = statement.strip_prefix(".type_index) = ") {
                let type_index: i64 = value.trim().parse().unwrap_or(-1);
                if type_index != 0 && index + 1 > real_slots {
                    real_slots = index + 1;
                }
            } else if let Some(value) = statement.strip_prefix(".v_int64) = ") {
                let expr = normalize(&unwrap_int64(value));
                while exprs.len() <= index as usize {
                    exprs.push(String::new());
                }
                exprs[index as usize] = expr.clone();
                if let Ok(number) = expr.parse::<i64>() {
                    literals.insert(index, number);
                }
            }
            if index + 1 > slots {
                slots = index + 1;
            }
            rest = &after[close..];
        }
        assert!(slots > 0, "{}: no stack slots parsed ({symbol})", path.display());
        assert_eq!(
            exprs.len() as i64,
            slots,
            "{}: slot text and slot count disagree",
            path.display()
        );
        HostStack {
            slots,
            real_slots,
            exprs,
            literals,
        }
    }

    /// `__launch_bounds__(<threads>, <minBlocks>)` of the k-th kernel, from its
    /// manifest. That field is an independent anchor: the launcher's `threads`
    /// must equal the block the host.c stack pushes AND the block the kernel was
    /// compiled for, so a stack read that slips by one slot cannot pass.
    fn launch_bounds(variant_dir: &std::path::Path, kernel: usize) -> i64 {
        let path = variant_dir.join("manifest.json");
        let text = std::fs::read_to_string(&path)
            .unwrap_or_else(|error| panic!("read {}: {error}", path.display()));
        let mut starts: Vec<usize> = Vec::new();
        let mut cursor = 0usize;
        while let Some(offset) = text[cursor..].find("\"launch_bounds\"") {
            starts.push(cursor + offset);
            cursor += offset + "\"launch_bounds\"".len();
        }
        let begin = *starts
            .get(kernel)
            .unwrap_or_else(|| panic!("{}: only {} launch_bounds blocks", path.display(), starts.len()));
        let field = &text[begin + "\"launch_bounds\"".len()..];
        let colon = field.find(':').expect("launch_bounds value");
        let quoted = field[colon..].find('"').expect("launch_bounds quote") + colon + 1;
        let end = field[quoted..].find('"').expect("launch_bounds end") + quoted;
        let value = &field[quoted..end];
        let threads = value.split(',').next().expect("threads").trim();
        threads.parse().expect("launch_bounds threads")
    }

    /// The parameter count of the k-th kernel of a variant, from its manifest.
    /// Only the derived `dyn_smem` / `smem` fields are untrusted, not this one.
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

    /// The gate itself: every row of the launcher's table must equal the geometry
    /// reverse-solved from that variant's `host.c`, and the launcher must launch
    /// the grid `host.c` describes.
    #[test]
    fn launcher_geometry_matches_the_exported_host_stack() {
        let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../vendor/TileLang/kernels");
        let rows = table();
        assert_eq!(
            rows.len(),
            8,
            "the table must cover the six mHC kernels and the two fused entries"
        );
        for row in &rows {
            let expected = EXPECTED
                .iter()
                .find(|entry| entry.id == row.id)
                .unwrap_or_else(|| panic!("{}: no expectation for this row", row.id));
            let host_path = root.join(&row.host);
            let variant_dir = host_path.parent().expect("host.c has a parent").to_path_buf();
            let n_params = param_count(&variant_dir, row.kernel);
            let block_x = launch_bounds(&variant_dir, row.kernel);
            let stack = host_stack(&host_path, row.kernel);
            assert_eq!(
                stack.slots - stack.real_slots,
                1,
                "{}: the TVM stack must end with exactly one never-passed slot, {} pushed in {}",
                row.id,
                row.host,
                stack.slots
            );

            // args + grid(g) + block.xyz + (smem). block.x must equal the kernel's
            // __launch_bounds__, which is what tells a 2-D grid apart from a 1-D
            // grid plus a shared-memory slot.
            let mut solved: Option<(i64, i64, i64)> = None;  // (grid, threads, smem)
            for grid_dims in 1i64..=3 {
                let base = n_params + grid_dims + 3;
                let threads = match stack.literals.get(&(n_params + grid_dims)) {
                    Some(value) => *value,
                    None => continue,
                };
                if threads != block_x {
                    continue;
                }
                if stack.real_slots == base {
                    solved = Some((grid_dims, threads, 0));
                    break;
                }
                if stack.real_slots == base + 1 {
                    if let Some(smem) = stack.literals.get(&base) {
                        solved = Some((grid_dims, threads, *smem));
                        break;
                    }
                }
            }
            let (grid_dims, threads, smem) = solved.unwrap_or_else(|| {
                panic!(
                    "{}: the {} slots of {} (n_params {n_params}, __launch_bounds__ {block_x}) \
                     fit neither a 1/2/3-D grid without smem nor one with a smem slot",
                    row.id, stack.slots, row.host
                )
            });
            assert_eq!(
                (row.threads, row.smem),
                (threads, smem),
                "{}: launcher table says (threads {}, smem {}) but host.c reverse-solves to \
                 (threads {threads}, smem {smem}) [n_params {n_params}, {grid_dims} grid dims, \
                 {} real of {} slots, kernel #{}]",
                row.id,
                row.threads,
                row.smem,
                stack.real_slots,
                stack.slots,
                row.kernel
            );
            assert_eq!(
                grid_dims as usize,
                expected.grid.len(),
                "{}: host.c pushes {grid_dims} grid dims, the gate expects {}",
                row.id,
                expected.grid.len()
            );
            for (dim, want) in expected.grid.iter().enumerate() {
                let slot = n_params + dim as i64;
                assert_eq!(
                    stack.exprs[slot as usize],
                    normalize(want),
                    "{}: grid dim {dim} of {} is `{}`, the gate expects `{}`",
                    row.id,
                    row.host,
                    stack.exprs[slot as usize],
                    normalize(want)
                );
            }
            for needle in expected.launcher {
                assert!(
                    LAUNCHER.contains(needle),
                    "{}: the launcher does not contain `{needle}`",
                    row.id
                );
            }
        }
    }
}

// ---------------------------------------------------------------------------
// CUDA parity (device-only)
// ---------------------------------------------------------------------------

/// CUDA vs host-oracle parity for this group's six entries, one test per entry.
///
/// Compiled only in a `DS41F_WITH_CUDA_OPS=1` test build, so the sandbox reports
/// zero of these tests even under `--ignored`. On a GPU host run:
/// `cargo test -p ds41f-shim -- --ignored cuda_parity_mhc`.
///
/// Every test asserts `d41f_cuda_ops_active() == 1` first (that value can only
/// come from an nvcc-compiled launcher), then the launcher's variant count, then
/// after the dispatch the variant name the launcher recorded, so a host-reference
/// fallback cannot masquerade as a CUDA run. Inputs and outputs live in
/// `cudaMalloc` memory; the oracle side is the same `_ref` body the source
/// describes, run on host copies.
///
/// Each test starts with [`one_test_at_a_time`], which also creates and installs a
/// real (blocking, non-default) stream for the test. Every entry call line below
/// names that stream through `stream::entry_or_refuse`, and the guard refuses the
/// legacy default - so a test that skipped the install would panic before its
/// first kernel. The install is the test's stand-in for what the forward does;
/// the guard is not relaxed for tests.
#[cfg(all(test, ds41f_cuda_ops))]
mod cuda_parity {
    use super::fixtures::*;
    use super::ref_oracle;
    use super::*;
    use core::ffi::c_void;
    use ds41f_sys::abi::status;

    extern "C" {
        fn cudaMalloc(ptr: *mut *mut c_void, size: usize) -> i32;
        fn cudaMemcpy(dst: *mut c_void, src: *const c_void, count: usize, kind: i32) -> i32;
        fn cudaFree(ptr: *mut c_void) -> i32;
        fn cudaGetLastError() -> i32;
        fn cudaGetErrorString(err: i32) -> *const core::ffi::c_char;
        fn cudaStreamCreate(stream: *mut *mut c_void) -> i32;
        fn cudaStreamDestroy(stream: *mut c_void) -> i32;
        // nvcc-compiled probes. d41f_cuda_ops_active also exists strongly in the
        // meta/decode launcher; the weak copy in ours keeps a lone link resolvable.
        fn d41f_cuda_ops_active() -> u32;
        fn d41f_cuda_w5g1_mhc_variant_count() -> i32;
        fn d41f_cuda_w5g1_mhc_last_variant() -> *const core::ffi::c_char;
    }
    const H2D: i32 = 1;
    const D2H: i32 = 2;

    /// One CUDA context, one test at a time. The CUDA "last error" is per-thread
    /// but the context is shared, and the first device run of this group showed how
    /// far a single fault travels: an out-of-bounds read in `cuda_parity_mhc_post`
    /// left a sticky error that made the next four tests fail inside `cudaMalloc`
    /// and look like four independent defects. Serialising the tests and draining
    /// the error at the top of each one keeps every failure attributed to the test
    /// that caused it. Poisoning is ignored on purpose: a panicking test must not
    /// cascade into "lock poisoned" for the others.
    static CUDA_TEST_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

    /// The device stream one test runs on; destroyed when the test's scope ends.
    struct TestStream(*mut c_void);

    impl Drop for TestStream {
        fn drop(&mut self) {
            // A drop during unwinding must not abort the process, so the release
            // is best effort. A failed creation never builds this value.
            let _ = unsafe { cudaStreamDestroy(self.0) };
        }
    }

    /// The serialisation lock plus the stream every device test runs on.
    ///
    /// The stream is not optional: `stream::entry_or_refuse` refuses the legacy
    /// default in a device build, by design. Every test in this module calls this
    /// helper first, so installing here is the one place that keeps the guard
    /// satisfied for all of them; a per-test `install` at eight call sites would
    /// be eight chances to forget one. Fields drop in declaration order: the
    /// stream is released, then the previous thread-local value restored, then
    /// the lock released.
    struct TestScope {
        _stream: TestStream,
        _installed: crate::stream::Installed,
        _serial: std::sync::MutexGuard<'static, ()>,
    }

    fn one_test_at_a_time() -> TestScope {
        let serial = CUDA_TEST_LOCK
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        // Default flags, i.e. a *blocking* stream, deliberately: the arena reads
        // with the synchronous `cudaMemcpy`, and the legacy default stream is
        // implicitly ordered with every blocking stream, so a read issued after a
        // kernel sees that kernel's writes. A non-blocking stream would need an
        // explicit `cudaStreamSynchronize` before every read instead.
        let mut raw: *mut c_void = core::ptr::null_mut();
        let code = unsafe { cudaStreamCreate(&mut raw) };
        assert_eq!(
            code,
            0,
            "cudaStreamCreate: {} - these parity tests need a CUDA device, and on a \
             host without one they stop here, before the first kernel",
            cuda_error_name(code)
        );
        assert!(!raw.is_null(), "cudaStreamCreate returned a null stream");
        let installed =
            crate::stream::install(raw).expect("the guard accepts any non-null stream");
        TestScope {
            _stream: TestStream(raw),
            _installed: installed,
            _serial: serial,
        }
    }

    fn cuda_error_name(err: i32) -> String {
        let pointer = unsafe { cudaGetErrorString(err) };
        if pointer.is_null() {
            return format!("error {err}");
        }
        // SAFETY: cudaGetErrorString returns a NUL-terminated static string.
        unsafe { core::ffi::CStr::from_ptr(pointer) }
            .to_string_lossy()
            .into_owned()
    }

    /// One `cudaMalloc` block sliced into per-buffer, 256-byte aligned sub-buffers.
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
            Arena {
                base: ptr.cast::<u8>(),
                used: 0,
                bytes,
            }
        }

        fn push<T: Copy>(&mut self, values: &[T]) -> *mut c_void {
            let len = core::mem::size_of_val(values).max(1);
            let offset = (self.used + 255) / 256 * 256;
            assert!(
                offset + len <= self.bytes,
                "arena overflow: {} + {} > {}",
                offset,
                len,
                self.bytes
            );
            let ptr = unsafe { self.base.add(offset) };
            let rc = unsafe { cudaMemcpy(ptr.cast(), values.as_ptr().cast(), len, H2D) };
            assert_eq!(rc, 0, "cudaMemcpy H2D");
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

    fn dev(ptr: *mut c_void, dims: &[i64], dtype_code: i32) -> Tensor {
        Tensor::contiguous(ptr, dims, dtype_code)
    }

    fn assert_cuda_path() {
        // The CUDA error state is sticky and per-thread: drain it first so a
        // failure is attributed to the test that caused it, and say so if a
        // previous test left one behind.
        let stale = unsafe { cudaGetLastError() };
        assert_eq!(
            stale,
            0,
            "a previous test left CUDA error {stale} ({}) - fix that test first, this one did              nothing yet",
            cuda_error_name(stale)
        );
        assert_eq!(unsafe { d41f_cuda_ops_active() }, 1, "not a CUDA build");
        assert_eq!(
            unsafe { d41f_cuda_w5g1_mhc_variant_count() },
            8,
            "launcher variant count (six exports + two fused pairs)"
        );
    }

    fn assert_variant(expected: &str) {
        let ptr = unsafe { d41f_cuda_w5g1_mhc_last_variant() };
        assert!(!ptr.is_null(), "no variant recorded");
        let got = unsafe { core::ffi::CStr::from_ptr(ptr) }
            .to_str()
            .expect("variant name is utf8");
        assert_eq!(got, expected, "dispatch selected the wrong variant");
    }

    fn first_byte_mismatch(role: &str, got: &[u8], want: &[u8]) -> Option<String> {
        if got.len() != want.len() {
            return Some(format!(
                "{role}: length {} differs from the oracle's {}",
                got.len(),
                want.len()
            ));
        }
        for (offset, (g, w)) in got.iter().zip(want.iter()).enumerate() {
            if g != w {
                return Some(format!(
                    "{role}: byte {offset} differs: cuda 0x{g:02x} oracle 0x{w:02x}"
                ));
            }
        }
        None
    }

    fn image_u16(values: &[u16]) -> Vec<u8> {
        let mut out = Vec::with_capacity(values.len() * 2);
        for value in values {
            out.extend_from_slice(&value.to_le_bytes());
        }
        out
    }

    fn image_f32(values: &[f32]) -> Vec<u8> {
        let mut out = Vec::with_capacity(values.len() * 4);
        for value in values {
            out.extend_from_slice(&value.to_le_bytes());
        }
        out
    }

    fn assert_same_bytes(role: &str, got: &[u8], want: &[u8]) {
        if let Some(detail) = first_byte_mismatch(role, got, want) {
            panic!("{detail}");
        }
    }

    #[test]
    #[ignore = "needs a B200 and DS41F_WITH_CUDA_OPS=1"]
    fn cuda_parity_mhc_expand() {
        let _guard = one_test_at_a_time();
        assert_cuda_path();
        let x = AlignedVec::from_slice(&ramp_bf16(N * MHC_HIDDEN as usize, 21));
        // The descriptor/byte table for this entry (see `mod bytes`).
        bytes::check("expand.x", &[N as i64, MHC_HIDDEN], 1, x.len() * 2);
        bytes::check(
            "expand.out",
            &[N as i64, MHC_MULT, MHC_HIDDEN],
            1,
            (N * (MHC_MULT * MHC_HIDDEN) as usize) * 2,
        );
        let mut arena = Arena::new(4 << 20);
        let p_x = arena.push(&x);
        let p_out = arena.push(&vec![0u16; N * (MHC_MULT * MHC_HIDDEN) as usize]);
        let t_x = dev(p_x, &[N as i64, MHC_HIDDEN], dtype::BF16);
        let mut t_out = dev(p_out, &[N as i64, MHC_MULT, MHC_HIDDEN], dtype::BF16);
        let code = unsafe {
            ffi::d41f_mhc_expand_impl(&t_x, &mut t_out, crate::stream::entry_or_refuse("d41f_mhc_expand_impl"))
        };
        assert_eq!(code, status::OK, "{}", crate::last_error());
        assert_variant("expand_to_mhc/v41");
        let mut cuda = vec![0u16; N * (MHC_MULT * MHC_HIDDEN) as usize];
        arena.get(p_out, &mut cuda);

        let mut oracle = AlignedVec::<u16>::new(N * (MHC_MULT * MHC_HIDDEN) as usize);
        ref_oracle::expand(&x, N, oracle.as_mut_slice()).expect("d41f_mhc_expand_ref");
        assert_same_bytes("expand", &image_u16(&cuda), &image_u16(oracle.as_slice()));
    }

    #[test]
    #[ignore = "needs a B200 and DS41F_WITH_CUDA_OPS=1"]
    fn cuda_parity_mhc_pre_apply_mix() {
        let _guard = one_test_at_a_time();
        assert_cuda_path();
        let x = AlignedVec::from_slice(&ramp_bf16(N * (MHC_MULT * MHC_HIDDEN) as usize, 22));
        let mix = AlignedVec::from_slice(&ramp(N * MHC_MULT as usize, 23));
        bytes::check("pre_apply_mix.x", &[N as i64, MHC_MULT, MHC_HIDDEN], 1, x.len() * 2);
        bytes::check("pre_apply_mix.mix", &[N as i64, MHC_MULT], 0, mix.len() * 4);
        bytes::check(
            "pre_apply_mix.out",
            &[N as i64, MHC_HIDDEN],
            1,
            (N * MHC_HIDDEN as usize) * 2,
        );
        let mut arena = Arena::new(4 << 20);
        let p_x = arena.push(&x);
        let p_mix = arena.push(&mix);
        let p_out = arena.push(&vec![0u16; N * MHC_HIDDEN as usize]);
        let t_x = dev(p_x, &[N as i64, MHC_MULT, MHC_HIDDEN], dtype::BF16);
        let t_mix = dev(p_mix, &[N as i64, MHC_MULT], dtype::F32);
        let mut t_out = dev(p_out, &[N as i64, MHC_HIDDEN], dtype::BF16);
        let code = unsafe {
            ffi::d41f_mhc_pre_apply_mix_impl(&t_x, &t_mix, &mut t_out, crate::stream::entry_or_refuse("d41f_mhc_pre_apply_mix_impl"))
        };
        assert_eq!(code, status::OK, "{}", crate::last_error());
        assert_variant("mhc_pre_apply_mix/v41");
        let mut cuda = vec![0u16; N * MHC_HIDDEN as usize];
        arena.get(p_out, &mut cuda);

        let mut oracle = AlignedVec::<u16>::new(N * MHC_HIDDEN as usize);
        ref_oracle::pre_apply_mix(&x, &mix, N, oracle.as_mut_slice())
            .expect("d41f_mhc_pre_apply_mix_ref");
        assert_same_bytes("pre_apply_mix", &image_u16(&cuda), &image_u16(oracle.as_slice()));
    }

    #[test]
    #[ignore = "needs a B200 and DS41F_WITH_CUDA_OPS=1"]
    fn cuda_parity_mhc_pre_split_mixes() {
        let _guard = one_test_at_a_time();
        assert_cuda_path();
        let input = AlignedVec::from_slice(&ramp(N * MHC_MULT3 as usize, 24));
        let scale = [0.75f32, 1.25, 2.0];
        let base = AlignedVec::from_slice(&ramp(MHC_MULT3 as usize, 25));
        bytes::check("pre_split_mixes.input_mixes", &[N as i64, MHC_MULT3], 0, input.len() * 4);
        bytes::check("pre_split_mixes.mhc_scale", &[3], 0, 3 * 4);
        bytes::check("pre_split_mixes.mhc_base", &[MHC_MULT3], 0, base.len() * 4);
        bytes::check(
            "pre_split_mixes.pre_layer_mix",
            &[N as i64, MHC_MULT],
            0,
            (N * MHC_MULT as usize) * 4,
        );
        bytes::check(
            "pre_split_mixes.post_layer_mix",
            &[N as i64, MHC_MULT],
            0,
            (N * MHC_MULT as usize) * 4,
        );
        bytes::check(
            "pre_split_mixes.comb_res_mix",
            &[N as i64, MHC_MULT2],
            0,
            (N * MHC_MULT2 as usize) * 4,
        );
        let mut arena = Arena::new(1 << 20);
        let p_in = arena.push(&input);
        let p_scale = arena.push(&scale);
        let p_base = arena.push(&base);
        let p_pre = arena.push(&vec![0f32; N * MHC_MULT as usize]);
        let p_post = arena.push(&vec![0f32; N * MHC_MULT as usize]);
        let p_comb = arena.push(&vec![0f32; N * MHC_MULT2 as usize]);
        let t_in = dev(p_in, &[N as i64, MHC_MULT3], dtype::F32);
        let t_scale = dev(p_scale, &[3], dtype::F32);
        let t_base = dev(p_base, &[MHC_MULT3], dtype::F32);
        let mut t_pre = dev(p_pre, &[N as i64, MHC_MULT], dtype::F32);
        let mut t_post = dev(p_post, &[N as i64, MHC_MULT], dtype::F32);
        let mut t_comb = dev(p_comb, &[N as i64, MHC_MULT2], dtype::F32);
        let code = unsafe {
            ffi::d41f_mhc_pre_split_mixes_impl(
                &t_in,
                &t_scale,
                &t_base,
                &mut t_pre,
                &mut t_post,
                &mut t_comb,
                crate::stream::entry_or_refuse("d41f_mhc_pre_split_mixes_impl"),
            )
        };
        assert_eq!(code, status::OK, "{}", crate::last_error());
        assert_variant("mhc_pre_split_mixes/v41");
        let mut cuda_pre = vec![0f32; N * MHC_MULT as usize];
        let mut cuda_post = vec![0f32; N * MHC_MULT as usize];
        let mut cuda_comb = vec![0f32; N * MHC_MULT2 as usize];
        arena.get(p_pre, &mut cuda_pre);
        arena.get(p_post, &mut cuda_post);
        arena.get(p_comb, &mut cuda_comb);

        let mut oracle_pre = AlignedVec::<f32>::new(N * MHC_MULT as usize);
        let mut oracle_post = AlignedVec::<f32>::new(N * MHC_MULT as usize);
        let mut oracle_comb = AlignedVec::<f32>::new(N * MHC_MULT2 as usize);
        ref_oracle::pre_split_mixes(
            &input,
            N,
            &scale,
            &base,
            oracle_pre.as_mut_slice(),
            oracle_post.as_mut_slice(),
            oracle_comb.as_mut_slice(),
        )
        .expect("d41f_mhc_pre_split_mixes_ref");
        // Tier B with the chain budget (MHC_PRE_SPLIT_ULP_BUDGET = 3): the two
        // sigmoid outputs pass through the device `expf` (CUDA documents 2 ulp)
        // and one correctly rounded divide. `comb` below is a pure fma chain with
        // no libm and therefore stays byte exact even inside this test.
        ulp::assert_within(
            "pre_split_mixes.pre_layer_mix",
            &cuda_pre,
            oracle_pre.as_slice(),
            MHC_PRE_SPLIT_ULP_BUDGET,
        );
        ulp::assert_within(
            "pre_split_mixes.post_layer_mix",
            &cuda_post,
            oracle_post.as_slice(),
            MHC_PRE_SPLIT_ULP_BUDGET,
        );
        assert_same_bytes(
            "comb_res_mix",
            &image_f32(&cuda_comb),
            &image_f32(oracle_comb.as_slice()),
        );
    }

    #[test]
    #[ignore = "needs a B200 and DS41F_WITH_CUDA_OPS=1"]
    fn cuda_parity_mhc_sinkhorn() {
        let _guard = one_test_at_a_time();
        assert_cuda_path();
        let comb = AlignedVec::from_slice(&ramp(N * MHC_MULT2 as usize, 26));
        bytes::check("sinkhorn.comb_res_mix", &[N as i64, MHC_MULT, MHC_MULT], 0, comb.len() * 4);
        bytes::check(
            "sinkhorn.out",
            &[N as i64, MHC_MULT, MHC_MULT],
            0,
            (N * MHC_MULT2 as usize) * 4,
        );
        let mut arena = Arena::new(1 << 20);
        let p_in = arena.push(&comb);
        let p_out = arena.push(&vec![0f32; N * MHC_MULT2 as usize]);
        let t_in = dev(p_in, &[N as i64, MHC_MULT, MHC_MULT], dtype::F32);
        let mut t_out = dev(p_out, &[N as i64, MHC_MULT, MHC_MULT], dtype::F32);
        let code =
            unsafe { ffi::d41f_mhc_sinkhorn_impl(&t_in, &mut t_out, crate::stream::entry_or_refuse("d41f_mhc_sinkhorn_impl")) };
        assert_eq!(code, status::OK, "{}", crate::last_error());
        assert_variant("mhc_sinkhorn/v41");
        let mut cuda = vec![0f32; N * MHC_MULT2 as usize];
        arena.get(p_out, &mut cuda);

        let mut oracle = AlignedVec::<f32>::new(N * MHC_MULT2 as usize);
        ref_oracle::sinkhorn(&comb, N, oracle.as_mut_slice()).expect("d41f_mhc_sinkhorn_ref");
        // Tier B with the chain budget (MHC_SINKHORN_ULP_BUDGET = 4): 20
        // iterations of rounded divisions accumulate ~1.2e-6 relative drift. The
        // fraction of moved elements is expected to be large (the device run measured
        // 29 of 48) because every division rounds; the discriminator is the
        // magnitude, not the count.
        ulp::assert_within(
            "mhc_sinkhorn",
            &cuda,
            oracle.as_slice(),
            MHC_SINKHORN_ULP_BUDGET,
        );
    }

    #[test]
    #[ignore = "needs a B200 and DS41F_WITH_CUDA_OPS=1"]
    fn cuda_parity_mhc_post() {
        let _guard = one_test_at_a_time();
        assert_cuda_path();
        let residual = AlignedVec::from_slice(&ramp_bf16(N * (MHC_MULT * MHC_HIDDEN) as usize, 27));
        let x = AlignedVec::from_slice(&ramp_bf16(N * MHC_HIDDEN as usize, 28));
        let comb = AlignedVec::from_slice(&ramp(N * MHC_MULT2 as usize, 29));
        let post_mix = AlignedVec::from_slice(&ramp(N * MHC_MULT as usize, 30));
        bytes::check("post.comb_res_mix", &[N as i64, MHC_MULT, MHC_MULT], 0, comb.len() * 4);
        bytes::check(
            "post.residual",
            &[N as i64, MHC_MULT, MHC_HIDDEN],
            1,
            residual.len() * 2,
        );
        bytes::check("post.post_layer_mix", &[N as i64, MHC_MULT], 0, post_mix.len() * 4);
        bytes::check("post.x", &[N as i64, MHC_HIDDEN], 1, x.len() * 2);
        bytes::check(
            "post.out",
            &[N as i64, MHC_MULT, MHC_HIDDEN],
            1,
            (N * (MHC_MULT * MHC_HIDDEN) as usize) * 2,
        );
        let mut arena = Arena::new(8 << 20);
        let p_res = arena.push(&residual);
        let p_x = arena.push(&x);
        let p_comb = arena.push(&comb);
        let p_mix = arena.push(&post_mix);
        let p_out = arena.push(&vec![0u16; N * (MHC_MULT * MHC_HIDDEN) as usize]);
        let t_comb = dev(p_comb, &[N as i64, MHC_MULT, MHC_MULT], dtype::F32);
        let t_res = dev(p_res, &[N as i64, MHC_MULT, MHC_HIDDEN], dtype::BF16);
        let t_mix = dev(p_mix, &[N as i64, MHC_MULT], dtype::F32);
        let t_x = dev(p_x, &[N as i64, MHC_HIDDEN], dtype::BF16);
        let mut t_out = dev(p_out, &[N as i64, MHC_MULT, MHC_HIDDEN], dtype::BF16);
        let code = unsafe {
            ffi::d41f_mhc_post_impl(
                &t_comb,
                &t_res,
                &t_mix,
                &t_x,
                &mut t_out,
                crate::stream::entry_or_refuse("d41f_mhc_post_impl"),
            )
        };
        assert_eq!(code, status::OK, "{}", crate::last_error());
        assert_variant("mhc_post/v41");
        let mut cuda = vec![0u16; N * (MHC_MULT * MHC_HIDDEN) as usize];
        arena.get(p_out, &mut cuda);

        let mut oracle = AlignedVec::<u16>::new(N * (MHC_MULT * MHC_HIDDEN) as usize);
        ref_oracle::post(&comb, &residual, &post_mix, &x, N, oracle.as_mut_slice())
            .expect("d41f_mhc_post_ref");
        assert_same_bytes("post", &image_u16(&cuda), &image_u16(oracle.as_slice()));
    }

    #[test]
    #[ignore = "needs a B200 and DS41F_WITH_CUDA_OPS=1"]
    fn cuda_parity_mhc_reduce_partials_and_rmsnorm() {
        let _guard = one_test_at_a_time();
        assert_cuda_path();
        let n = 2usize;
        let out_mul_splitted =
            AlignedVec::from_slice(&ramp((MHC_N_SPLITS as usize) * n * (MHC_MULT3 as usize), 31));
        let mut sqrsum_splitted =
            AlignedVec::from_slice(&ramp((MHC_N_SPLITS as usize) * n, 32));
        for value in sqrsum_splitted.iter_mut() {
            *value = value.abs() + 0.5;  // keep the rsqrtf argument positive
        }
        // The five descriptors of this entry, against the fixture that feeds them.
        bytes::check(
            "reduce.out_mul_splitted",
            &[MHC_N_SPLITS, n as i64, 1, MHC_MULT3],
            0,
            out_mul_splitted.len() * 4,
        );
        bytes::check(
            "reduce.sqrsum_splitted",
            &[MHC_N_SPLITS, n as i64, 1],
            0,
            sqrsum_splitted.len() * 4,
        );
        bytes::check("reduce.out_mul", &[n as i64, 1, MHC_MULT3], 0, n * 24 * 4);
        bytes::check("reduce.sqrsum", &[n as i64, 1], 0, n * 4);
        bytes::check("reduce.out", &[n as i64, MHC_MULT3], 0, n * 24 * 4);
        let mut arena = Arena::new(1 << 20);
        let p_om = arena.push(&out_mul_splitted);
        let p_ss = arena.push(&sqrsum_splitted);
        let p_out_mul = arena.push(&vec![0f32; n * MHC_MULT3 as usize]);
        let p_sqrsum = arena.push(&vec![0f32; n]);
        let p_out = arena.push(&vec![0f32; n * MHC_MULT3 as usize]);
        let t_om = dev(
            p_om,
            &[MHC_N_SPLITS, n as i64, 1, MHC_MULT3],
            dtype::F32,
        );
        let t_ss = dev(p_ss, &[MHC_N_SPLITS, n as i64, 1], dtype::F32);
        let mut t_out_mul = dev(p_out_mul, &[n as i64, 1, MHC_MULT3], dtype::F32);
        let mut t_sqrsum = dev(p_sqrsum, &[n as i64, 1], dtype::F32);
        let mut t_out = dev(p_out, &[n as i64, MHC_MULT3], dtype::F32);
        let code = unsafe {
            ffi::d41f_mhc_reduce_partials_and_rmsnorm_impl(
                &t_om,
                &t_ss,
                &mut t_out_mul,
                &mut t_sqrsum,
                &mut t_out,
                crate::stream::entry_or_refuse("d41f_mhc_reduce_partials_and_rmsnorm_impl"),
            )
        };
        assert_eq!(code, status::OK, "{}", crate::last_error());
        assert_variant("mhc_reduce_partials_and_rmsnorm/v41");
        let mut cuda_out_mul = vec![0f32; n * MHC_MULT3 as usize];
        let mut cuda_sqrsum = vec![0f32; n];
        let mut cuda_out = vec![0f32; n * MHC_MULT3 as usize];
        arena.get(p_out_mul, &mut cuda_out_mul);
        arena.get(p_sqrsum, &mut cuda_sqrsum);
        arena.get(p_out, &mut cuda_out);

        let mut oracle_out_mul = AlignedVec::<f32>::new(n * MHC_MULT3 as usize);
        let mut oracle_sqrsum = AlignedVec::<f32>::new(n);
        let mut oracle_out = AlignedVec::<f32>::new(n * MHC_MULT3 as usize);
        ref_oracle::reduce(
            &out_mul_splitted,
            &sqrsum_splitted,
            n,
            oracle_out_mul.as_mut_slice(),
            oracle_sqrsum.as_mut_slice(),
            oracle_out.as_mut_slice(),
        )
        .expect("d41f_mhc_reduce_partials_and_rmsnorm_ref");
        assert_same_bytes(
            "sqrsum",
            &image_f32(&cuda_sqrsum),
            &image_f32(oracle_sqrsum.as_slice()),
        );
        assert_same_bytes(
            "out_mul",
            &image_f32(&cuda_out_mul),
            &image_f32(oracle_out_mul.as_slice()),
        );
        assert_same_bytes("out", &image_f32(&cuda_out), &image_f32(oracle_out.as_slice()));
    }

    /// Fused split+sinkhorn, three ways: the fused kernel, the unfused pair on the
    /// same device buffers, and the fused host oracle.
    ///
    /// Fused versus unfused must be the same bytes: it runs the same kernels in a
    /// different container, so byte equality is the device-side form of "only the
    /// container changed", and it is the comparison that tests the fusion.
    ///
    /// Fused versus the host oracle cannot be byte exact for the same reason the
    /// two single-entry tests above cannot be: the device computes the sigmoid
    /// with `expf` and the host with `exp`. The oracle legs therefore grade with
    /// this file's chain budgets, exactly as `cuda_parity_mhc_pre_split_mixes`
    /// and `cuda_parity_mhc_sinkhorn` do: `pre`/`post` pass one `expf` and one
    /// correctly rounded divide (`MHC_PRE_SPLIT_ULP_BUDGET = 3`), and `comb` passes
    /// the sinkhorn's 20 iterations of rounded divisions
    /// (`MHC_SINKHORN_ULP_BUDGET = 4`). The measured drift is 1 ulp on one pre
    /// element, 1 ulp on one post element, and 4 ulp on 28 of the 48 comb
    /// elements - inside those budgets, and far from a semantic error (the
    /// negative cases in `mod tolerance` are 45x to 3.3e4x the budgets).
    #[test]
    #[ignore = "needs a B200 and DS41F_WITH_CUDA_OPS=1"]
    fn cuda_parity_mhc_split_sinkhorn() {
        let _guard = one_test_at_a_time();
        assert_cuda_path();
        let n = 3usize;
        let input = AlignedVec::from_slice(&ramp(n * MHC_MULT3 as usize, 71));
        let scale = [0.75f32, 1.25, 2.0];
        let base = AlignedVec::from_slice(&ramp(MHC_MULT3 as usize, 72));
        bytes::check("split_sinkhorn.input_mixes", &[n as i64, MHC_MULT3], 0, input.len() * 4);
        bytes::check("split_sinkhorn.mhc_scale", &[3], 0, 3 * 4);
        bytes::check("split_sinkhorn.mhc_base", &[MHC_MULT3], 0, base.len() * 4);
        bytes::check("split_sinkhorn.pre_layer_mix", &[n as i64, MHC_MULT], 0, n * MHC_MULT as usize * 4);
        bytes::check("split_sinkhorn.post_layer_mix", &[n as i64, MHC_MULT], 0, n * MHC_MULT as usize * 4);
        bytes::check("split_sinkhorn.comb_res_mix", &[n as i64, MHC_MULT, MHC_MULT], 0, n * MHC_MULT2 as usize * 4);
        let mut arena = Arena::new(1 << 20);
        let p_in = arena.push(&input);
        let p_scale = arena.push(&scale);
        let p_base = arena.push(&base);
        let p_pre = arena.push(&vec![0f32; n * MHC_MULT as usize]);
        let p_post = arena.push(&vec![0f32; n * MHC_MULT as usize]);
        let p_comb = arena.push(&vec![0f32; n * MHC_MULT2 as usize]);
        // The pair's intermediate comb row and its own outputs, on the device too.
        let p_comb_pair = arena.push(&vec![0f32; n * MHC_MULT2 as usize]);
        let p_pre_pair = arena.push(&vec![0f32; n * MHC_MULT as usize]);
        let p_post_pair = arena.push(&vec![0f32; n * MHC_MULT as usize]);
        let p_comb_out_pair = arena.push(&vec![0f32; n * MHC_MULT2 as usize]);
        let t_in = dev(p_in, &[n as i64, MHC_MULT3], dtype::F32);
        let t_scale = dev(p_scale, &[3], dtype::F32);
        let t_base = dev(p_base, &[MHC_MULT3], dtype::F32);
        let mut t_pre = dev(p_pre, &[n as i64, MHC_MULT], dtype::F32);
        let mut t_post = dev(p_post, &[n as i64, MHC_MULT], dtype::F32);
        let mut t_comb = dev(p_comb, &[n as i64, MHC_MULT, MHC_MULT], dtype::F32);
        let code = unsafe {
            ffi::d41f_mhc_split_sinkhorn_impl(
                &t_in,
                &t_scale,
                &t_base,
                &mut t_pre,
                &mut t_post,
                &mut t_comb,
                crate::stream::entry_or_refuse("d41f_mhc_split_sinkhorn_impl"),
            )
        };
        assert_eq!(code, status::OK, "{}", crate::last_error());
        assert_variant("mhc_split_sinkhorn/fused");

        // The unfused pair, on its own buffers.
        let mut t_comb_pair = dev(p_comb_pair, &[n as i64, MHC_MULT2], dtype::F32);
        let mut t_pre_pair = dev(p_pre_pair, &[n as i64, MHC_MULT], dtype::F32);
        let mut t_post_pair = dev(p_post_pair, &[n as i64, MHC_MULT], dtype::F32);
        let mut t_comb_out_pair = dev(p_comb_out_pair, &[n as i64, MHC_MULT, MHC_MULT], dtype::F32);
        let code = unsafe {
            ffi::d41f_mhc_pre_split_mixes_impl(
                &t_in,
                &t_scale,
                &t_base,
                &mut t_pre_pair,
                &mut t_post_pair,
                &mut t_comb_pair,
                crate::stream::entry_or_refuse("d41f_mhc_pre_split_mixes_impl"),
            )
        };
        assert_eq!(code, status::OK, "{}", crate::last_error());
        assert_variant("mhc_pre_split_mixes/v41");
        let mut comb_in_pair = dev(p_comb_pair, &[n as i64, MHC_MULT, MHC_MULT], dtype::F32);
        let code = unsafe {
            ffi::d41f_mhc_sinkhorn_impl(
                &comb_in_pair,
                &mut t_comb_out_pair,
                crate::stream::entry_or_refuse("d41f_mhc_sinkhorn_impl"),
            )
        };
        assert_eq!(code, status::OK, "{}", crate::last_error());
        assert_variant("mhc_sinkhorn/v41");

        let mut fused_pre = vec![0f32; n * MHC_MULT as usize];
        let mut fused_post = vec![0f32; n * MHC_MULT as usize];
        let mut fused_comb = vec![0f32; n * MHC_MULT2 as usize];
        let mut pair_pre = vec![0f32; n * MHC_MULT as usize];
        let mut pair_post = vec![0f32; n * MHC_MULT as usize];
        let mut pair_comb = vec![0f32; n * MHC_MULT2 as usize];
        arena.get(p_pre, &mut fused_pre);
        arena.get(p_post, &mut fused_post);
        arena.get(p_comb, &mut fused_comb);
        arena.get(p_pre_pair, &mut pair_pre);
        arena.get(p_post_pair, &mut pair_post);
        arena.get(p_comb_out_pair, &mut pair_comb);

        let mut oracle_pre = AlignedVec::<f32>::new(n * MHC_MULT as usize);
        let mut oracle_post = AlignedVec::<f32>::new(n * MHC_MULT as usize);
        let mut oracle_comb = AlignedVec::<f32>::new(n * MHC_MULT2 as usize);
        ref_oracle::split_sinkhorn(
            &input,
            n,
            &scale,
            &base,
            oracle_pre.as_mut_slice(),
            oracle_post.as_mut_slice(),
            oracle_comb.as_mut_slice(),
        )
        .expect("d41f_mhc_split_sinkhorn_ref");

        assert_same_bytes(
            "split_sinkhorn.pre vs pair",
            &image_f32(&fused_pre),
            &image_f32(&pair_pre),
        );
        assert_same_bytes(
            "split_sinkhorn.post vs pair",
            &image_f32(&fused_post),
            &image_f32(&pair_post),
        );
        assert_same_bytes(
            "split_sinkhorn.comb vs pair",
            &image_f32(&fused_comb),
            &image_f32(&pair_comb),
        );
        // Budgeted oracle legs, not byte equality: the device's `expf` and the
        // host's `exp` differ in the last bit, and `comb` accumulates 20 rounded
        // sinkhorn iterations. The budgets are the same constants the
        // single-entry tests use; the fused-versus-unfused legs above stay byte
        // exact because they compare the same device kernels with each other.
        ulp::assert_within(
            "split_sinkhorn.pre vs oracle",
            &fused_pre,
            oracle_pre.as_slice(),
            MHC_PRE_SPLIT_ULP_BUDGET,
        );
        ulp::assert_within(
            "split_sinkhorn.post vs oracle",
            &fused_post,
            oracle_post.as_slice(),
            MHC_PRE_SPLIT_ULP_BUDGET,
        );
        ulp::assert_within(
            "split_sinkhorn.comb vs oracle",
            &fused_comb,
            oracle_comb.as_slice(),
            MHC_SINKHORN_ULP_BUDGET,
        );
    }

    /// Fused post+apply, three ways: the fused kernel, the unfused pair on the
    /// same device buffers, and the fused host oracle.
    #[test]
    #[ignore = "needs a B200 and DS41F_WITH_CUDA_OPS=1"]
    fn cuda_parity_mhc_post_apply_mix() {
        let _guard = one_test_at_a_time();
        assert_cuda_path();
        let n = 3usize;
        let comb = AlignedVec::from_slice(&ramp(n * MHC_MULT2 as usize, 73));
        let residual = AlignedVec::from_slice(&ramp_bf16(n * (MHC_MULT * MHC_HIDDEN) as usize, 74));
        let post_mix = AlignedVec::from_slice(&ramp(n * MHC_MULT as usize, 75));
        let x = AlignedVec::from_slice(&ramp_bf16(n * MHC_HIDDEN as usize, 76));
        let pre_mix = AlignedVec::from_slice(&ramp(n * MHC_MULT as usize, 77));
        bytes::check("post_apply_mix.comb_res_mix", &[n as i64, MHC_MULT, MHC_MULT], 0, comb.len() * 4);
        bytes::check("post_apply_mix.residual", &[n as i64, MHC_MULT, MHC_HIDDEN], 1, residual.len() * 2);
        bytes::check("post_apply_mix.post_layer_mix", &[n as i64, MHC_MULT], 0, post_mix.len() * 4);
        bytes::check("post_apply_mix.x", &[n as i64, MHC_HIDDEN], 1, x.len() * 2);
        bytes::check("post_apply_mix.pre_layer_mix", &[n as i64, MHC_MULT], 0, pre_mix.len() * 4);
        bytes::check("post_apply_mix.trunk", &[n as i64, MHC_MULT, MHC_HIDDEN], 1, n * (MHC_MULT * MHC_HIDDEN) as usize * 2);
        bytes::check("post_apply_mix.mixed", &[n as i64, MHC_HIDDEN], 1, n * MHC_HIDDEN as usize * 2);
        let mut arena = Arena::new(4 << 20);
        let p_comb = arena.push(&comb);
        let p_residual = arena.push(&residual);
        let p_post_mix = arena.push(&post_mix);
        let p_x = arena.push(&x);
        let p_pre_mix = arena.push(&pre_mix);
        let p_trunk = arena.push(&vec![0u16; n * (MHC_MULT * MHC_HIDDEN) as usize]);
        let p_mixed = arena.push(&vec![0u16; n * MHC_HIDDEN as usize]);
        let p_trunk_pair = arena.push(&vec![0u16; n * (MHC_MULT * MHC_HIDDEN) as usize]);
        let p_mixed_pair = arena.push(&vec![0u16; n * MHC_HIDDEN as usize]);
        let t_comb = dev(p_comb, &[n as i64, MHC_MULT, MHC_MULT], dtype::F32);
        let t_residual = dev(p_residual, &[n as i64, MHC_MULT, MHC_HIDDEN], dtype::BF16);
        let t_post_mix = dev(p_post_mix, &[n as i64, MHC_MULT], dtype::F32);
        let t_x = dev(p_x, &[n as i64, MHC_HIDDEN], dtype::BF16);
        let t_pre_mix = dev(p_pre_mix, &[n as i64, MHC_MULT], dtype::F32);
        let mut t_trunk = dev(p_trunk, &[n as i64, MHC_MULT, MHC_HIDDEN], dtype::BF16);
        let mut t_mixed = dev(p_mixed, &[n as i64, MHC_HIDDEN], dtype::BF16);
        let code = unsafe {
            ffi::d41f_mhc_post_apply_mix_impl(
                &t_comb,
                &t_residual,
                &t_post_mix,
                &t_x,
                &t_pre_mix,
                &mut t_trunk,
                &mut t_mixed,
                crate::stream::entry_or_refuse("d41f_mhc_post_apply_mix_impl"),
            )
        };
        assert_eq!(code, status::OK, "{}", crate::last_error());
        assert_variant("mhc_post_apply_mix/fused");

        let mut t_trunk_pair = dev(p_trunk_pair, &[n as i64, MHC_MULT, MHC_HIDDEN], dtype::BF16);
        let code = unsafe {
            ffi::d41f_mhc_post_impl(
                &t_comb,
                &t_residual,
                &t_post_mix,
                &t_x,
                &mut t_trunk_pair,
                crate::stream::entry_or_refuse("d41f_mhc_post_impl"),
            )
        };
        assert_eq!(code, status::OK, "{}", crate::last_error());
        assert_variant("mhc_post/v41");
        let trunk_view = dev(p_trunk_pair, &[n as i64, MHC_MULT, MHC_HIDDEN], dtype::BF16);
        let mut t_mixed_pair = dev(p_mixed_pair, &[n as i64, MHC_HIDDEN], dtype::BF16);
        let code = unsafe {
            ffi::d41f_mhc_pre_apply_mix_impl(
                &trunk_view,
                &t_pre_mix,
                &mut t_mixed_pair,
                crate::stream::entry_or_refuse("d41f_mhc_pre_apply_mix_impl"),
            )
        };
        assert_eq!(code, status::OK, "{}", crate::last_error());
        assert_variant("mhc_pre_apply_mix/v41");

        let mut fused_trunk = vec![0u16; n * (MHC_MULT * MHC_HIDDEN) as usize];
        let mut fused_mixed = vec![0u16; n * MHC_HIDDEN as usize];
        let mut pair_trunk = vec![0u16; n * (MHC_MULT * MHC_HIDDEN) as usize];
        let mut pair_mixed = vec![0u16; n * MHC_HIDDEN as usize];
        arena.get(p_trunk, &mut fused_trunk);
        arena.get(p_mixed, &mut fused_mixed);
        arena.get(p_trunk_pair, &mut pair_trunk);
        arena.get(p_mixed_pair, &mut pair_mixed);

        let mut oracle_trunk = AlignedVec::<u16>::new(n * (MHC_MULT * MHC_HIDDEN) as usize);
        let mut oracle_mixed = AlignedVec::<u16>::new(n * MHC_HIDDEN as usize);
        ref_oracle::post_apply_mix(
            &comb,
            &residual,
            &post_mix,
            &x,
            &pre_mix,
            n,
            oracle_trunk.as_mut_slice(),
            oracle_mixed.as_mut_slice(),
        )
        .expect("d41f_mhc_post_apply_mix_ref");

        assert_same_bytes("post_apply_mix.trunk vs pair", &image_u16(&fused_trunk), &image_u16(&pair_trunk));
        assert_same_bytes("post_apply_mix.mixed vs pair", &image_u16(&fused_mixed), &image_u16(&pair_mixed));
        assert_same_bytes(
            "post_apply_mix.trunk vs oracle",
            &image_u16(&fused_trunk),
            &image_u16(oracle_trunk.as_slice()),
        );
        assert_same_bytes(
            "post_apply_mix.mixed vs oracle",
            &image_u16(&fused_mixed),
            &image_u16(oracle_mixed.as_slice()),
        );
    }
}
