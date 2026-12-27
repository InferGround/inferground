//! Host FFI and CPU reference for Hy4f iHC (`hidden=3072, mult=4`) and sandwich RMSNorm.

use std::ffi::c_void;

#[cfg(not(hy4f_no_cuda))]
use crate::error::check_rt;
use crate::error::Result;
use crate::fp8::{bf16_to_f32, f32_to_bf16_rne};
use crate::host::Stream;

pub const IHC_HIDDEN: usize = 3072;
pub const IHC_MULT: usize = 4;
pub const IHC_DIM: usize = IHC_HIDDEN * IHC_MULT;
pub const IHC_RMS_EPS: f32 = 1e-5;
pub const IHC_EPS: f32 = 1e-6;
pub const IHC_MAGNITUDE: f32 = 2.0;

#[cfg(not(hy4f_no_cuda))]
extern "C" {
    fn hy4f_ihc3072_pre(
        h_streams: *const c_void,
        hc_fn: *const f32,
        hc_scale: *const f32,
        hc_base: *const f32,
        x_in: *mut c_void,
        post_w_out: *mut f32,
        part_buf: *mut f32,
        num_tokens: i32,
        stream: *mut c_void,
    ) -> i32;

    fn hy4f_ihc3072_post(
        h_streams: *mut c_void,
        branch_out: *const c_void,
        post_w: *const f32,
        sandwich_norm_w: *const c_void,
        num_tokens: i32,
        stream: *mut c_void,
    ) -> i32;

    fn hy4f_ihc3072_head(
        h_streams: *const c_void,
        hc_head_fn: *const f32,
        hc_head_scale: *const f32,
        hc_head_base: *const f32,
        out_hidden: *mut c_void,
        part_buf: *mut f32,
        num_tokens: i32,
        stream: *mut c_void,
    ) -> i32;

    fn hy4f_rmsnorm3072_bf16(
        in_x: *const c_void,
        weight: *const c_void,
        out_x: *mut c_void,
        num_tokens: i32,
        eps: f32,
        stream: *mut c_void,
    ) -> i32;

    fn hy4f_sigmoid_mul_bf16(
        out: *mut c_void,
        x: *const c_void,
        gate: *const c_void,
        count: usize,
        stream: *mut c_void,
    ) -> i32;

    fn hy4f_ihc3072_post_pre_norm(
        h_streams: *mut c_void,
        branch_out: *const c_void,
        post_w_prev: *const f32,
        sandwich_w: *const c_void,
        next_hc_fn: *const f32,
        next_hc_scale: *const f32,
        next_hc_base: *const f32,
        ln_w: *const c_void,
        out_norm: *mut c_void,
        next_post_w_out: *mut f32,
        part_buf: *mut f32,
        inv_rms_buf: *mut f32,
        num_tokens: i32,
        ln_eps: f32,
        stream: *mut c_void,
    ) -> i32;

    fn hy4f_build_swa_window(
        row_desc: *const i32,
        flat_blocks: *const u32,
        out_indices: *mut i32,
        out_lengths: *mut i32,
        num_tokens: i32,
        stream: *mut c_void,
    ) -> i32;
}

/// Launch `hy4f_ihc3072_pre`.
///
/// # Safety
/// All pointers must be valid device buffers matching `[num_tokens, 4, 3072]` / `[8, 12288]`.
#[allow(clippy::too_many_arguments)]
pub unsafe fn launch_ihc3072_pre(
    h_streams: *const c_void,
    hc_fn: *const f32,
    hc_scale: *const f32,
    hc_base: *const f32,
    x_in: *mut c_void,
    post_w_out: *mut f32,
    part_buf: *mut f32,
    num_tokens: i32,
    stream: &Stream,
) -> Result<()> {
    #[cfg(not(hy4f_no_cuda))]
    {
        check_rt(
            hy4f_ihc3072_pre(h_streams, hc_fn, hc_scale, hc_base, x_in, post_w_out, part_buf, num_tokens, stream.as_raw()),
            "hy4f_ihc3072_pre",
        )
    }
    #[cfg(hy4f_no_cuda)]
    {
        let _ = (h_streams, hc_fn, hc_scale, hc_base, x_in, post_w_out, part_buf, num_tokens, stream);
        Ok(())
    }
}

/// Launch `hy4f_ihc3072_post` (optionally fusing a sandwich RMSNorm when `sandwich_norm_w` is non-null).
///
/// # Safety
/// All non-null pointers must be valid device buffers for `num_tokens` rows.
pub unsafe fn launch_ihc3072_post(
    h_streams: *mut c_void,
    branch_out: *const c_void,
    post_w: *const f32,
    sandwich_norm_w: *const c_void,
    num_tokens: i32,
    stream: &Stream,
) -> Result<()> {
    #[cfg(not(hy4f_no_cuda))]
    {
        check_rt(
            hy4f_ihc3072_post(h_streams, branch_out, post_w, sandwich_norm_w, num_tokens, stream.as_raw()),
            "hy4f_ihc3072_post",
        )
    }
    #[cfg(hy4f_no_cuda)]
    {
        let _ = (h_streams, branch_out, post_w, sandwich_norm_w, num_tokens, stream);
        Ok(())
    }
}

/// Launch `hy4f_ihc3072_head`.
///
/// # Safety
/// Device pointers must be valid for `num_tokens` rows.
#[allow(clippy::too_many_arguments)]
pub unsafe fn launch_ihc3072_head(
    h_streams: *const c_void,
    hc_head_fn: *const f32,
    hc_head_scale: *const f32,
    hc_head_base: *const f32,
    out_hidden: *mut c_void,
    part_buf: *mut f32,
    num_tokens: i32,
    stream: &Stream,
) -> Result<()> {
    #[cfg(not(hy4f_no_cuda))]
    {
        check_rt(
            hy4f_ihc3072_head(
                h_streams,
                hc_head_fn,
                hc_head_scale,
                hc_head_base,
                out_hidden,
                part_buf,
                num_tokens,
                stream.as_raw(),
            ),
            "hy4f_ihc3072_head",
        )
    }
    #[cfg(hy4f_no_cuda)]
    {
        let _ = (h_streams, hc_head_fn, hc_head_scale, hc_head_base, out_hidden, part_buf, num_tokens, stream);
        Ok(())
    }
}

/// Launch `hy4f_rmsnorm3072_bf16`.
///
/// # Safety
/// Device pointers must be valid for `[num_tokens, 3072]` BF16.
pub unsafe fn launch_rmsnorm3072_bf16(
    in_x: *const c_void,
    weight: *const c_void,
    out_x: *mut c_void,
    num_tokens: i32,
    eps: f32,
    stream: &Stream,
) -> Result<()> {
    #[cfg(not(hy4f_no_cuda))]
    {
        check_rt(
            hy4f_rmsnorm3072_bf16(in_x, weight, out_x, num_tokens, eps, stream.as_raw()),
            "hy4f_rmsnorm3072_bf16",
        )
    }
    #[cfg(hy4f_no_cuda)]
    {
        let _ = (in_x, weight, out_x, num_tokens, eps, stream);
        Ok(())
    }
}

/// Launch `hy4f_ihc3072_post_pre_norm`: fused iHC post (with optional sandwich RMSNorm),
/// next iHC pre, and next layer RMSNorm in a single kernel (`out_norm == branch_out` allowed).
///
/// # Safety
/// All non-null device pointers must be valid for `num_tokens` rows.
#[allow(clippy::too_many_arguments)]
pub unsafe fn launch_ihc3072_post_pre_norm(
    h_streams: *mut c_void,
    branch_out: *const c_void,
    post_w_prev: *const f32,
    sandwich_w: *const c_void,
    next_hc_fn: *const f32,
    next_hc_scale: *const f32,
    next_hc_base: *const f32,
    ln_w: *const c_void,
    out_norm: *mut c_void,
    next_post_w_out: *mut f32,
    part_buf: *mut f32,
    inv_rms_buf: *mut f32,
    num_tokens: i32,
    ln_eps: f32,
    stream: &Stream,
) -> Result<()> {
    #[cfg(not(hy4f_no_cuda))]
    {
        check_rt(
            hy4f_ihc3072_post_pre_norm(
                h_streams,
                branch_out,
                post_w_prev,
                sandwich_w,
                next_hc_fn,
                next_hc_scale,
                next_hc_base,
                ln_w,
                out_norm,
                next_post_w_out,
                part_buf,
                inv_rms_buf,
                num_tokens,
                ln_eps,
                stream.as_raw(),
            ),
            "hy4f_ihc3072_post_pre_norm",
        )
    }
    #[cfg(hy4f_no_cuda)]
    {
        let _ = (
            h_streams,
            branch_out,
            post_w_prev,
            sandwich_w,
            next_hc_fn,
            next_hc_scale,
            next_hc_base,
            ln_w,
            out_norm,
            next_post_w_out,
            part_buf,
            inv_rms_buf,
            num_tokens,
            ln_eps,
            stream,
        );
        Ok(())
    }
}

/// Launch `hy4f_build_swa_window`: build `[num_tokens, 512]` physical SWA indices and lengths on GPU.
///
/// # Safety
/// Device pointers must be valid for `num_tokens` rows.
pub unsafe fn launch_build_swa_window(
    row_desc: *const i32,
    flat_blocks: *const u32,
    out_indices: *mut i32,
    out_lengths: *mut i32,
    num_tokens: i32,
    stream: &Stream,
) -> Result<()> {
    #[cfg(not(hy4f_no_cuda))]
    {
        check_rt(
            hy4f_build_swa_window(row_desc, flat_blocks, out_indices, out_lengths, num_tokens, stream.as_raw()),
            "hy4f_build_swa_window",
        )
    }
    #[cfg(hy4f_no_cuda)]
    {
        let _ = (row_desc, flat_blocks, out_indices, out_lengths, num_tokens, stream);
        Ok(())
    }
}

/// Launch `hy4f_sigmoid_mul_bf16`: `out[i] = BF16(float(x[i]) * sigmoid(float(gate[i])))`.
///
/// # Safety
/// Device pointers must be valid for `count` BF16 elements (`out == x` allowed).
pub unsafe fn launch_sigmoid_mul_bf16(
    out: *mut c_void,
    x: *const c_void,
    gate: *const c_void,
    count: usize,
    stream: &Stream,
) -> Result<()> {
    #[cfg(not(hy4f_no_cuda))]
    {
        check_rt(
            hy4f_sigmoid_mul_bf16(out, x, gate, count, stream.as_raw()),
            "hy4f_sigmoid_mul_bf16",
        )
    }
    #[cfg(hy4f_no_cuda)]
    {
        let _ = (out, x, gate, count, stream);
        Ok(())
    }
}

/// CPU reference for `hy4f_ihc3072_pre` on one token (`h_streams`: 12288 BF16).
pub fn ihc3072_pre_host(
    h_streams: &[u16],
    hc_fn: &[f32],
    hc_scale: [f32; 2],
    hc_base: [f32; 8],
) -> (Vec<u16>, [f32; IHC_MULT]) {
    assert_eq!(h_streams.len(), IHC_DIM);
    assert_eq!(hc_fn.len(), 8 * IHC_DIM);
    let hf: Vec<f32> = h_streams.iter().map(|&b| bf16_to_f32(b)).collect();
    let sum_sq: f32 = hf.iter().map(|&x| x * x).sum();
    let inv_rms = (sum_sq / (IHC_DIM as f32) + IHC_RMS_EPS).sqrt().recip();
    let sigmoid = |x: f32| 1.0f32 / (1.0f32 + (-x).exp());
    let mut pre_w = [0.0f32; IHC_MULT];
    let mut post_w = [0.0f32; IHC_MULT];
    for r in 0..IHC_MULT {
        let dot_pre: f32 = hf.iter().zip(&hc_fn[r * IHC_DIM..(r + 1) * IHC_DIM]).map(|(a, b)| a * b).sum();
        pre_w[r] = sigmoid((dot_pre * inv_rms) * hc_scale[0] + hc_base[r]) + IHC_EPS;
        let dot_post: f32 = hf.iter().zip(&hc_fn[(4 + r) * IHC_DIM..(5 + r) * IHC_DIM]).map(|(a, b)| a * b).sum();
        post_w[r] = IHC_MAGNITUDE * sigmoid((dot_post * inv_rms) * hc_scale[1] + hc_base[4 + r]) + IHC_EPS;
    }
    let mut x_in = vec![0u16; IHC_HIDDEN];
    for d in 0..IHC_HIDDEN {
        let mut acc = 0.0f32;
        for c in 0..IHC_MULT {
            acc += pre_w[c] * hf[c * IHC_HIDDEN + d];
        }
        x_in[d] = f32_to_bf16_rne(acc);
    }
    (x_in, post_w)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ihc3072_pre_matches_identity_when_fn_zero() {
        let h = vec![f32_to_bf16_rne(1.0); IHC_DIM];
        let hc_fn = vec![0.0f32; 8 * IHC_DIM];
        let (x_in, post_w) = ihc3072_pre_host(&h, &hc_fn, [1.0, 1.0], [0.0; 8]);
        // sigmoid(0) = 0.5 -> sum of 4 streams * 0.5 = 2.0; post_w = 2.0 * 0.5 + 1e-6 = 1.000001
        for &b in &x_in {
            assert!((bf16_to_f32(b) - 2.0).abs() < 1e-2);
        }
        for &w in &post_w {
            assert!((w - (1.0 + IHC_EPS)).abs() < 1e-6);
        }
    }
}
