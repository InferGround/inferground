//! Safe Rust wrappers for GLM-5.3-Flash 24-layer `Glm5NextVisionModel` CUDA kernels.
use crate::host::{DeviceBuf, Stream};
use crate::{Error, Result};
#[cfg(all(target_os = "linux", not(glm53f_no_cuda)))]
use std::ffi::c_void;

#[cfg(all(target_os = "linux", not(glm53f_no_cuda)))]
unsafe extern "C" {
    fn glm53f_vit_patchify_bf16(
        stream: *mut c_void,
        rgb_u8: *const c_void,
        out_bf16: *mut c_void,
        height: i32,
        width: i32,
        rescale: f32,
        m0: f32,
        m1: f32,
        m2: f32,
        s0: f32,
        s1: f32,
        s2: f32,
    ) -> i32;
    fn glm53f_vit_build_rope_2d(
        stream: *mut c_void,
        cos_out: *mut f32,
        sin_out: *mut f32,
        gh: i32,
        gw: i32,
        rope_theta: f32,
    ) -> i32;
    fn glm53f_vit_rmsnorm_bf16(
        stream: *mut c_void,
        x: *const c_void,
        w: *const c_void,
        out: *mut c_void,
        rows: i32,
        dim: i32,
        eps: f32,
    ) -> i32;
    fn glm53f_vit_bias_add_bf16(
        stream: *mut c_void,
        x: *mut c_void,
        bias: *const c_void,
        rows: i32,
        cols: i32,
    ) -> i32;
    fn glm53f_vit_qkv_norm_rope(
        stream: *mut c_void,
        qkv: *const c_void,
        qkv_bias: *const c_void,
        q_norm_w: *const c_void,
        k_norm_w: *const c_void,
        rope_cos: *const f32,
        rope_sin: *const f32,
        q_out: *mut c_void,
        k_out: *mut c_void,
        v_out: *mut c_void,
        num_tokens: i32,
        eps: f32,
    ) -> i32;
    fn glm53f_vit_attn_fwd(
        stream: *mut c_void,
        q: *const c_void,
        k: *const c_void,
        v: *const c_void,
        out: *mut c_void,
        num_tokens: i32,
    ) -> i32;
    fn glm53f_vit_residual_add_bf16(
        stream: *mut c_void,
        dst: *mut c_void,
        src: *const c_void,
        count: usize,
    ) -> i32;
    fn glm53f_vit_clamped_swiglu_bf16(
        stream: *mut c_void,
        gate: *const c_void,
        bias_g: *const c_void,
        up: *const c_void,
        bias_u: *const c_void,
        out: *mut c_void,
        rows: i32,
        dim: i32,
        limit: f32,
    ) -> i32;
    fn glm53f_vit_layernorm_gelu_bf16(
        stream: *mut c_void,
        x: *const c_void,
        w: *const c_void,
        b: *const c_void,
        out: *mut c_void,
        rows: i32,
        dim: i32,
        eps: f32,
    ) -> i32;
}

#[cfg(all(target_os = "linux", not(glm53f_no_cuda)))]
fn check_ok(rc: i32, op: &'static str) -> Result<()> {
    if rc == 1 {
        Ok(())
    } else {
        Err(Error(op))
    }
}

#[allow(clippy::too_many_arguments)]
pub fn vit_patchify_bf16(
    stream: &Stream,
    rgb_u8: &DeviceBuf,
    out_bf16: &mut DeviceBuf,
    height: usize,
    width: usize,
    rescale: f32,
    mean: [f32; 3],
    std: [f32; 3],
) -> Result<()> {
    #[cfg(all(target_os = "linux", not(glm53f_no_cuda)))]
    {
        let rc = unsafe {
            glm53f_vit_patchify_bf16(
                stream.as_raw(),
                rgb_u8.ptr().cast(),
                out_bf16.ptr_mut().cast(),
                height as i32,
                width as i32,
                rescale,
                mean[0],
                mean[1],
                mean[2],
                std[0],
                std[1],
                std[2],
            )
        };
        check_ok(rc, "glm53f_vit_patchify_bf16")
    }
    #[cfg(not(all(target_os = "linux", not(glm53f_no_cuda))))]
    {
        let _ = (stream, rgb_u8, out_bf16, height, width, rescale, mean, std);
        Err(Error("vit_ops requires CUDA build"))
    }
}

pub fn vit_build_rope_2d(
    stream: &Stream,
    cos_out: &mut DeviceBuf,
    sin_out: &mut DeviceBuf,
    gh: usize,
    gw: usize,
    rope_theta: f32,
) -> Result<()> {
    #[cfg(all(target_os = "linux", not(glm53f_no_cuda)))]
    {
        let rc = unsafe {
            glm53f_vit_build_rope_2d(
                stream.as_raw(),
                cos_out.ptr_mut().cast(),
                sin_out.ptr_mut().cast(),
                gh as i32,
                gw as i32,
                rope_theta,
            )
        };
        check_ok(rc, "glm53f_vit_build_rope_2d")
    }
    #[cfg(not(all(target_os = "linux", not(glm53f_no_cuda))))]
    {
        let _ = (stream, cos_out, sin_out, gh, gw, rope_theta);
        Err(Error("vit_ops requires CUDA build"))
    }
}

pub fn vit_rmsnorm_bf16(
    stream: &Stream,
    x: &DeviceBuf,
    w: &DeviceBuf,
    out: &mut DeviceBuf,
    rows: usize,
    dim: usize,
    eps: f32,
) -> Result<()> {
    #[cfg(all(target_os = "linux", not(glm53f_no_cuda)))]
    {
        let rc = unsafe {
            glm53f_vit_rmsnorm_bf16(
                stream.as_raw(),
                x.ptr().cast(),
                w.ptr().cast(),
                out.ptr_mut().cast(),
                rows as i32,
                dim as i32,
                eps,
            )
        };
        check_ok(rc, "glm53f_vit_rmsnorm_bf16")
    }
    #[cfg(not(all(target_os = "linux", not(glm53f_no_cuda))))]
    {
        let _ = (stream, x, w, out, rows, dim, eps);
        Err(Error("vit_ops requires CUDA build"))
    }
}

pub fn vit_bias_add_bf16(
    stream: &Stream,
    x: &mut DeviceBuf,
    bias: &DeviceBuf,
    rows: usize,
    cols: usize,
) -> Result<()> {
    #[cfg(all(target_os = "linux", not(glm53f_no_cuda)))]
    {
        let rc = unsafe {
            glm53f_vit_bias_add_bf16(
                stream.as_raw(),
                x.ptr_mut().cast(),
                bias.ptr().cast(),
                rows as i32,
                cols as i32,
            )
        };
        check_ok(rc, "glm53f_vit_bias_add_bf16")
    }
    #[cfg(not(all(target_os = "linux", not(glm53f_no_cuda))))]
    {
        let _ = (stream, x, bias, rows, cols);
        Err(Error("vit_ops requires CUDA build"))
    }
}

#[allow(clippy::too_many_arguments)]
pub fn vit_qkv_norm_rope(
    stream: &Stream,
    qkv: &DeviceBuf,
    qkv_bias: &DeviceBuf,
    q_norm_w: &DeviceBuf,
    k_norm_w: &DeviceBuf,
    rope_cos: &DeviceBuf,
    rope_sin: &DeviceBuf,
    q_out: &mut DeviceBuf,
    k_out: &mut DeviceBuf,
    v_out: &mut DeviceBuf,
    num_tokens: usize,
    eps: f32,
) -> Result<()> {
    #[cfg(all(target_os = "linux", not(glm53f_no_cuda)))]
    {
        let rc = unsafe {
            glm53f_vit_qkv_norm_rope(
                stream.as_raw(),
                qkv.ptr().cast(),
                qkv_bias.ptr().cast(),
                q_norm_w.ptr().cast(),
                k_norm_w.ptr().cast(),
                rope_cos.ptr().cast(),
                rope_sin.ptr().cast(),
                q_out.ptr_mut().cast(),
                k_out.ptr_mut().cast(),
                v_out.ptr_mut().cast(),
                num_tokens as i32,
                eps,
            )
        };
        check_ok(rc, "glm53f_vit_qkv_norm_rope")
    }
    #[cfg(not(all(target_os = "linux", not(glm53f_no_cuda))))]
    {
        let _ = (
            stream, qkv, qkv_bias, q_norm_w, k_norm_w, rope_cos, rope_sin, q_out, k_out, v_out,
            num_tokens, eps,
        );
        Err(Error("vit_ops requires CUDA build"))
    }
}

pub fn vit_attn_fwd(
    stream: &Stream,
    q: &DeviceBuf,
    k: &DeviceBuf,
    v: &DeviceBuf,
    out: &mut DeviceBuf,
    num_tokens: usize,
) -> Result<()> {
    #[cfg(all(target_os = "linux", not(glm53f_no_cuda)))]
    {
        let rc = unsafe {
            glm53f_vit_attn_fwd(
                stream.as_raw(),
                q.ptr().cast(),
                k.ptr().cast(),
                v.ptr().cast(),
                out.ptr_mut().cast(),
                num_tokens as i32,
            )
        };
        check_ok(rc, "glm53f_vit_attn_fwd")
    }
    #[cfg(not(all(target_os = "linux", not(glm53f_no_cuda))))]
    {
        let _ = (stream, q, k, v, out, num_tokens);
        Err(Error("vit_ops requires CUDA build"))
    }
}

pub fn vit_residual_add_bf16(
    stream: &Stream,
    dst: &mut DeviceBuf,
    src: &DeviceBuf,
    count: usize,
) -> Result<()> {
    #[cfg(all(target_os = "linux", not(glm53f_no_cuda)))]
    {
        let rc = unsafe {
            glm53f_vit_residual_add_bf16(stream.as_raw(), dst.ptr_mut().cast(), src.ptr().cast(), count)
        };
        check_ok(rc, "glm53f_vit_residual_add_bf16")
    }
    #[cfg(not(all(target_os = "linux", not(glm53f_no_cuda))))]
    {
        let _ = (stream, dst, src, count);
        Err(Error("vit_ops requires CUDA build"))
    }
}

#[allow(clippy::too_many_arguments)]
pub fn vit_clamped_swiglu_bf16(
    stream: &Stream,
    gate: &DeviceBuf,
    bias_g: Option<&DeviceBuf>,
    up: &DeviceBuf,
    bias_u: Option<&DeviceBuf>,
    out: &mut DeviceBuf,
    rows: usize,
    dim: usize,
    limit: f32,
) -> Result<()> {
    #[cfg(all(target_os = "linux", not(glm53f_no_cuda)))]
    {
        let rc = unsafe {
            glm53f_vit_clamped_swiglu_bf16(
                stream.as_raw(),
                gate.ptr().cast(),
                bias_g.map_or(std::ptr::null(), |b| b.ptr().cast()),
                up.ptr().cast(),
                bias_u.map_or(std::ptr::null(), |b| b.ptr().cast()),
                out.ptr_mut().cast(),
                rows as i32,
                dim as i32,
                limit,
            )
        };
        check_ok(rc, "glm53f_vit_clamped_swiglu_bf16")
    }
    #[cfg(not(all(target_os = "linux", not(glm53f_no_cuda))))]
    {
        let _ = (stream, gate, bias_g, up, bias_u, out, rows, dim, limit);
        Err(Error("vit_ops requires CUDA build"))
    }
}

#[allow(clippy::too_many_arguments)]
pub fn vit_layernorm_gelu_bf16(
    stream: &Stream,
    x: &DeviceBuf,
    w: &DeviceBuf,
    b: &DeviceBuf,
    out: &mut DeviceBuf,
    rows: usize,
    dim: usize,
    eps: f32,
) -> Result<()> {
    #[cfg(all(target_os = "linux", not(glm53f_no_cuda)))]
    {
        let rc = unsafe {
            glm53f_vit_layernorm_gelu_bf16(
                stream.as_raw(),
                x.ptr().cast(),
                w.ptr().cast(),
                b.ptr().cast(),
                out.ptr_mut().cast(),
                rows as i32,
                dim as i32,
                eps,
            )
        };
        check_ok(rc, "glm53f_vit_layernorm_gelu_bf16")
    }
    #[cfg(not(all(target_os = "linux", not(glm53f_no_cuda))))]
    {
        let _ = (stream, x, w, b, out, rows, dim, eps);
        Err(Error("vit_ops requires CUDA build"))
    }
}
